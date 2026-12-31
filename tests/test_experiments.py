"""Each paid experiment from start to finish on offline stand-ins, so none of them can fail for a
simple mistake after money has been spent."""

import asyncio
import contextlib
import dataclasses
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from looper_cookbook.sandboxes.local import LocalSandbox

import fakes
import train
from lab import overlap, recheck, repeat, screen

RIGHT = "```python\nprint(input())\n```"
WRONG = "```python\nprint('no')\n```"
CHECKPOINT = "00000000-0000-4000-8000-000000000000"
MODULES = (overlap, recheck, repeat, screen)


def alternating(number, params):
    return RIGHT if number % 2 else WRONG


async def no_canary(sandbox):
    return train.unmetered


class ExperimentTest(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        stack.enter_context(contextlib.chdir(stack.enter_context(tempfile.TemporaryDirectory())))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        self.service = fakes.Service(lambda: fakes.Sampler(alternating))

        async def connect(name, runtime=None):
            return self.service

        stand_ins = dict(
            connect=connect,
            chat_formatter=lambda model: fakes.FORMATTER,
            docker_sandbox=lambda image=None: LocalSandbox.Config(),
            canary_load=no_canary,
        )
        for module in MODULES:
            for name, stand_in in stand_ins.items():
                if hasattr(module, name):
                    stack.enter_context(patch.object(module, name, stand_in))
        stack.enter_context(patch.dict(os.environ, LOOPER_API_KEY="stand-in"))

        Path("results").mkdir()
        Path("problems").mkdir()
        self.write("train-100", [fakes.problem(f"Train on number {i}.") for i in range(12)])
        self.write("train-mixed", [fakes.problem(f"Train on number {i}.") for i in range(12)])
        self.write("livecodebench", [fakes.problem(f"Measure number {i}.") for i in range(6)])

    def write(self, name, problems):
        fields = [dataclasses.asdict(problem) for problem in problems]
        Path(f"problems/{name}.json").write_text(json.dumps(fields))

    def result(self, name):
        return json.loads(Path(f"results/{name}.json").read_text())

    def test_overlap_runs_its_four_arms_in_order(self):
        small = ["--batch-size", "2", "--group-size", "2", "--sandbox-start", "on-demand"]
        args = train.arguments(small)
        with patch.object(train, "arguments", lambda given: args):
            overlap.main(["run"])
        arms = self.result("overlap")["arms"]
        self.assertEqual([arm["lag"] for arm in arms], [0, 1, 1, 0])
        self.assertEqual([len(arm["step_ends"]) for arm in arms], [overlap.STEPS] * 4)
        self.assertEqual(overlap.compare(arms)["seconds_a_step"].keys(), {0, 1})
        with self.assertRaisesRegex(SystemExit, "Move it away"):
            overlap.main(["run"])

    def recheck(self, report):
        Path("report.json").write_text(json.dumps(report))
        with patch.object(sys, "argv", ["recheck", "report.json", "--limits", "2048"]):
            asyncio.run(recheck.main())

    def test_recheck_grades_both_models_on_every_problem(self):
        self.recheck(dict(checkpoint=CHECKPOINT, checkpoint_step=3, steps=3))
        rows = self.result("recheck")["rows"]
        self.assertEqual(sorted(r["model"] for r in rows), ["base"] * 6 + ["trained"] * 6)
        found = recheck.compare(rows, 2048)
        self.assertEqual((found["problems"], found["base"], found["trained"]), (6, 3, 3))

    def test_recheck_refuses_other_problems_than_the_reports(self):
        other = train.made_with([], [fakes.problem("Something else.")])
        report = dict(checkpoint=CHECKPOINT, checkpoint_step=3, steps=3, made_with=other)
        with self.assertRaisesRegex(SystemExit, "held_out_sha256"):
            self.recheck(report)

    def test_screen_compares_the_two_prompts(self):
        with patch.object(sys, "argv", ["screen", "compare", "--problems", "3"]):
            asyncio.run(screen.main())
        arms = self.result("screen_compare")["arms"]
        self.assertEqual([arm["attempts"] for arm in arms.values()], [12, 12])

    def test_screen_keeps_the_problems_solved_sometimes(self):
        with patch.object(sys, "argv", ["screen", "select"]):
            asyncio.run(screen.main())
        found = self.result("screen_select")
        self.assertEqual((found["screened"], len(found["kept"])), (12, 12))
        self.assertEqual(len(json.loads(Path("problems/train-mixed.json").read_text())), 12)

    def test_repeat_compares_two_rounds(self):
        self.service.new_sampler = lambda: fakes.Sampler(lambda number, params: RIGHT)
        asyncio.run(repeat.main())
        found = self.result("repeat")
        self.assertEqual((found["prompts"], found["identical"]), (6, 6))


if __name__ == "__main__":
    unittest.main()
