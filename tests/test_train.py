"""The training script: run() on offline stand-ins, and main() from its flags to a checkpoint."""

import asyncio
import contextlib
import csv
import dataclasses
import io
import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import looper_sdk
import transformers
from looper_cookbook.message_formatters import models
from looper_cookbook.sandboxes.docker import DockerSandbox
from looper_cookbook.sandboxes.local import LocalSandbox

import fakes
import train

SMALL = ["--batch-size", "2", "--group-size", "4"]


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class RunTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.starts = []
        self.trainer = fakes.Trainer()
        self.sampler = fakes.Sampler(self.reply)
        self.train_tasks = [fakes.task(f"train {i}", self.starts) for i in range(12)]
        self.held_out = [fakes.task(f"test {i}", self.starts) for i in range(10)]

    def reply(self, number, params):
        """Right on every other training attempt, and on held-out problems once a step trained."""
        greedy = params.temperature == 0
        right = self.trainer.step > 0 if greedy else number % 2
        return "yes" if right else "no"

    def go(self, *flags, out="run", **options):
        with quiet():
            return asyncio.run(
                train.run(
                    train.arguments([*SMALL, *flags]),
                    self.trainer,
                    self.sampler,
                    fakes.FORMATTER,
                    self.train_tasks,
                    self.held_out,
                    self.folder / out,
                    fakes.unwatched,
                    **options,
                )
            )

    def rows(self, out="run"):
        with open(self.folder / out / "steps.csv") as f:
            return list(csv.DictReader(f))

    def test_trains_measures_and_records_every_step(self):
        report = self.go("--steps", "4")
        self.assertEqual((report["steps"], report["stopped"]), (4, "finished"))
        self.assertEqual((report["solved_before"], report["solved_after"]), (0, 10))
        self.assertEqual(report["newly_solved"], 10)
        self.assertAlmostEqual(report["p_value"], 2 / 1024)
        self.assertEqual(len(list((self.folder / "run").glob("step0*.json"))), 4)

        rows = self.rows()
        self.assertEqual([r["on_demand"] for r in rows], ["False", "True", "True", "False"])
        self.assertEqual(len(self.starts), 16)  # only the two steps that start sandboxes first
        self.assertEqual(len(self.trainer.sent), 32)
        for row in rows:
            self.assertAlmostEqual(float(row["cached_prompt_share"]), 0.5, delta=0.02)
        trained = sum(sum(datum.weights) for datum in self.trainer.sent)
        self.assertEqual(sum(int(r["tokens"]) for r in rows), trained)

    def test_the_report_names_the_checkpoint_the_benchmark_measured(self):
        report = self.go("--steps", "3", "--save-every", "2")
        self.assertEqual((report["steps"], report["checkpoint_step"]), (3, 3))
        self.assertEqual(report["checkpoint"], "run-step-3")
        self.assertEqual(self.trainer.saved, ["run-step-2", "run-step-3"])

    def test_a_step_that_already_saved_is_not_saved_twice(self):
        report = self.go("--steps", "2", "--save-every", "2")
        self.assertEqual(report["checkpoint"], "run-step-2")
        self.assertEqual(self.trainer.saved, ["run-step-2"])

    def test_a_slow_machine_has_its_zeros_graded_again_before_training(self):
        seen = {}

        def fails_the_first_time(messages):
            key = id(messages[0])
            seen[key] = seen.get(key, 0) + 1
            return seen[key] > 1 and fakes.says_yes(messages)

        @contextlib.asynccontextmanager
        async def busy():
            yield [3.0]

        self.train_tasks = [
            fakes.task(f"flaky {i}", self.starts, fails_the_first_time) for i in range(12)
        ]
        self.go("--batch-size", "1", "--steps", "1", load=busy)
        (row,) = self.rows()
        trace = json.loads((self.folder / "run/step001.json").read_text())
        self.assertGreater(int(row["regraded"]), 0)
        self.assertEqual(float(row["canary_slowdown"]), 3.0)
        changed = sum("first_reward" in a for a in trace["attempts"])
        self.assertEqual(changed, int(row["regraded"]))
        self.assertEqual(sum(a["reward"] for a in trace["attempts"]), float(row["correct"]))

    def test_stops_early_and_stays_inside_the_budget(self):
        full = self.go("--steps", "4")
        self.trainer.step = 0
        report = self.go("--steps", "4", "--token-budget", str(full["tokens_used"]), out="short")
        self.assertLess(report["steps"], 4)
        self.assertLessEqual(report["tokens_used"], full["tokens_used"])
        self.assertIn("token budget", report["stopped"])

    def test_a_budget_too_small_for_one_step_trains_nothing(self):
        report = self.go("--token-budget", "1")
        self.assertEqual((report["steps"], self.trainer.step, self.trainer.saved), (0, 0, []))
        self.assertFalse((self.folder / "run/steps.csv").exists())

    def test_a_crash_keeps_the_first_benchmark_and_finished_steps(self):
        real_step = self.trainer.optim_step

        async def fails_on_the_third():
            if self.trainer.step == 2:
                raise RuntimeError("lost the trainer")
            return await real_step()

        self.trainer.optim_step = fails_on_the_third
        with self.assertRaises(RuntimeError):
            self.go("--steps", "4")
        report = json.loads((self.folder / "run/report.json").read_text())
        self.assertEqual((report["stopped"], report["held_out"]), ("unfinished", 10))
        self.assertEqual(len(report["rewards_before"]), 10)
        self.assertEqual(len(self.rows()), 2)

    def test_resume_continues_the_saved_run_and_keeps_its_first_benchmark(self):
        first = self.go("--save-every", "2", "--steps", "2", out="a")
        self.assertEqual((first["checkpoint"], first["checkpoint_step"]), ("run-step-2", 2))

        longer = train.arguments([*SMALL, "--save-every", "2", "--steps", "4"])
        earlier = train.resumption(self.folder / "a", longer)
        with self.assertRaisesRegex(SystemExit, "seed"):
            train.resumption(self.folder / "a", train.arguments([*SMALL, "--seed", "1"]))

        self.trainer.step = 0  # a resumed run may count its own steps from 0 again
        report = self.go("--save-every", "2", "--steps", "4", out="b", resumed=earlier)
        self.assertEqual((report["steps"], report["resumed_from"]), (4, "run-step-2"))
        self.assertEqual([r["step"] for r in self.rows("b")], ["3", "4"])
        self.assertEqual(report["rewards_before"], first["rewards_before"])
        self.assertEqual((report["checkpoint"], report["checkpoint_step"]), ("run-step-2", 4))
        self.assertGreater(report["tokens_used"], first["checkpoint_tokens_used"])


class MainTest(unittest.TestCase):
    """main() itself, with stand-ins for Looper, Docker and the dataset."""

    @contextlib.contextmanager
    def patched(self, flags, build, problems):
        class Client:
            Runtime = looper_sdk.ServiceClient.Runtime

            class Config:
                def __init__(self, **_):
                    pass

                async def build(self, runtime=None):
                    return build(runtime)

        replaced = [
            patch.object(sys, "argv", ["train.py", *flags]),
            patch.dict(os.environ, LOOPER_API_KEY="stand-in"),
            patch.object(looper_sdk, "ServiceClient", Client),
            patch.object(train.data, "problems", problems),
            patch.object(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None),
            patch.object(models, "message_formatter", lambda *a, **k: fakes.FORMATTER),
            patch.object(DockerSandbox, "Config", lambda **_: LocalSandbox.Config()),
        ]
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(contextlib.chdir(folder))
            for replacement in replaced:
                stack.enter_context(replacement)
            yield

    def test_runs_from_flags_to_a_saved_checkpoint(self):
        runtimes = []
        service = fakes.Service(
            lambda: fakes.Sampler(lambda number, params: "yes" if number % 2 else "no")
        )

        def build(runtime):
            runtimes.append(runtime)
            return service

        def problems(split, **_):
            return [fakes.problem(f"{split} problem {i}") for i in range(3)]

        async def one_second(_):
            return 1.0

        real_run = train.run

        async def run_unwatched(*args, **options):
            return await real_run(*args, **options, watching=fakes.unwatched)

        flags = [*SMALL, "--steps", "1", "--problems", "3", "--eval-problems", "2"]
        printed = io.StringIO()
        with (
            self.patched(flags, build, problems),
            patch.object(train, "run", run_unwatched),
            patch.object(train, "timed", one_second),
            patch.object(train, "metered", lambda *_: train.unmetered),
            contextlib.redirect_stdout(printed),
        ):
            asyncio.run(train.main())
            report = json.loads(next(Path("runs").glob("*/report.json")).read_text())
            self.assertTrue(next(Path("runs").glob("*/trace.html")).exists())
        self.assertEqual((report["stopped"], report["steps"]), ("finished", 1))
        self.assertIn("checkpoint ready", printed.getvalue())
        self.assertEqual(service.waited, [report["checkpoint"]])
        self.assertEqual(runtimes[0].transport._pool._max_connections, 512)

    def test_states_the_limit_and_trains_on_a_chosen_file(self):
        asked = []

        class Stop(Exception):
            pass

        def build(runtime):
            raise Stop

        def fitting(problems, formatter, *, room):
            asked.append([p.question for p in problems])
            return problems

        def held_out(split, **_):
            return [fakes.problem("held out question")]

        flags = ["--state-limit", "--train-file", "chosen.json", "--eval-problems", "1"]
        with (
            self.patched(flags, build, held_out),
            patch.object(train, "fitting", fitting),
            quiet(),
        ):
            chosen = [dataclasses.asdict(fakes.problem("chosen training question"))]
            Path("chosen.json").write_text(json.dumps(chosen))
            with self.assertRaises(Stop):
                asyncio.run(train.main())
        (training,), (measured,) = asked
        self.assertTrue(training.startswith("chosen training question"))
        self.assertTrue(measured.startswith("held out question"))
        self.assertIn("cut off at 2,048 tokens", training)
        self.assertIn("cut off at 2,048 tokens", measured)


class ProblemFileTest(unittest.TestCase):
    def test_problems_are_read_once(self):
        made, reads = [fakes.problem("q", ("1", "2"))], []

        def read():
            reads.append(1)
            return made

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "x" / "p.json"
            self.assertEqual(train.saved(path, read), made)
            self.assertEqual(train.saved(path, read), made)
        self.assertEqual(len(reads), 1)

    def test_changed_problem_files_are_refused(self):
        problems, changed = [fakes.problem("q")], [fakes.problem("another q")]
        earlier = dict(made_with=train.made_with(problems, problems))
        train.check_same_problems(earlier, train.made_with(problems, problems))
        with self.assertRaisesRegex(SystemExit, "held_out_sha256"):
            train.check_same_problems(earlier, train.made_with(problems, changed))

    def test_a_report_without_fingerprints_only_warns(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            train.check_same_problems({}, train.made_with([], []))
        self.assertIn("no problem fingerprints", printed.getvalue())


class StatisticsTest(unittest.TestCase):
    def test_sign_test(self):
        for wins, losses, expected in ((0, 0, 1.0), (5, 5, 1.0), (1, 0, 1.0), (9, 1, 22 / 1024)):
            self.assertAlmostEqual(train.sign_test(wins, losses), expected)

    def test_interval_is_for_the_change_problem_by_problem(self):
        before = [0.0] * 60 + [1.0] * 40
        self.assertEqual(train.interval(before, before), [0.0, 0.0])
        after = [1.0] * 10 + before[10:]  # ten newly solved, none lost
        low, high = train.interval(after, before)
        self.assertTrue(3 < low < 10 < high < 17, (low, high))

    def test_each_turn_counts_the_conversation_again(self):
        def turn(read, wrote):
            sequence = types.SimpleNamespace(token_ids=[0] * wrote)
            return types.SimpleNamespace(context=[0] * read, sequence=sequence)

        episode = types.SimpleNamespace(turns=[turn(100, 10), turn(5, 20)])
        self.assertEqual(train.spent([episode]), 110 + 135)


class FlagTest(unittest.TestCase):
    def test_the_defaults_are_the_recipes(self):
        loop = train.loop_config(train.arguments([]))
        self.assertEqual((type(loop.loss).__name__, loop.length_penalty), ("Grpo", None))

    def test_the_loss_and_length_penalty_flags(self):
        dapo = train.loop_config(train.arguments(["--loss", "dapo", "--length-penalty", "0.5"]))
        self.assertEqual(dapo.loss.clip_high, 0.28)
        self.assertEqual(dapo.length_penalty.max_tokens, 2048)
        self.assertEqual(dapo.length_penalty.buffer_tokens, 512)
        undivided = train.loop_config(train.arguments(["--loss", "dr-grpo"]))
        self.assertFalse(undivided.loss.scale_by_std)


if __name__ == "__main__":
    unittest.main()
