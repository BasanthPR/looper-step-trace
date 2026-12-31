"""The tracer, driven through the cookbook's own rollout()."""

import asyncio
import json
import unittest
from collections import Counter

from looper_cookbook.environments.coding import TOOLS
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
from looper_sdk import SamplingParams

import fakes
from step_trace import record
from step_trace.lazy import LazyEnvironment
from step_trace.record import Recorder, Traced
from step_trace.summarize import summary


def seconds(recorder, stage):
    return [s["end"] - s["start"] for s in recorder.spans if s["stage"] == stage]


class RecordingTest(unittest.TestCase):
    def run_batch(self, lazy):
        """Three attempts at one problem. The first calls the tool once; the others just answer."""
        starts = []
        environment = fakes.Tool.Config(starts, start_s=0.05, run_s=0.03)
        if lazy:
            environment = LazyEnvironment.Config(environment, TOOLS)
        task = AgentSession.Config(
            messages=[dict(role="user", content="q")],
            environment=environment,
            verifier=fakes.Grader.Config(lambda messages: 1.0, seconds=0.04),
            max_turns=2,
            max_episode_tokens=8192,
        )
        sampler = fakes.Sampler(
            lambda number, params: fakes.TOOL_CALL if number == 1 else "done", seconds=0.1
        )
        runtime = EpisodeSession.Runtime(
            formatter=fakes.FORMATTER, params=SamplingParams(max_tokens=64, temperature=1.0)
        )
        recorder = Recorder()
        attempts = [Traced(task, recorder, "p")] * 3
        episodes = asyncio.run(rollout(attempts, runtime, sampler))
        self.assertEqual([e.reward for e in episodes], [1.0] * 3)
        return recorder, len(starts)

    def test_times_every_stage(self):
        recorder, starts = self.run_batch(lazy=False)
        self.assertEqual(starts, 3)
        self.assertEqual(
            Counter(s["stage"] for s in recorder.spans),
            dict(environment=3, submit=4, sample=4, tool=1, verify=3, cleanup=3),
        )
        self.assertGreaterEqual(min(seconds(recorder, "sample")), 0.09)
        trace = json.loads(json.dumps(recorder.trace()))
        self.assertGreater(summary(trace)["last_first_request_s"], 0.04)

    def test_a_lazy_sandbox_starts_only_for_the_attempt_that_calls_the_tool(self):
        recorder, starts = self.run_batch(lazy=True)
        self.assertEqual(starts, 1)
        self.assertGreater(max(seconds(recorder, "environment")), 0.045)
        # The 0.05 s start is not counted as part of the 0.03 s tool run.
        self.assertLess(max(seconds(recorder, "tool")), 0.075)

    def test_one_grader_at_a_time_never_overlaps(self):
        recorder = Recorder(graders=1)
        grader = fakes.Grader(lambda messages: 1.0, seconds=0.02)

        async def grade_three():
            verifiers = [record._Verifier(grader, recorder, i, None) for i in range(3)]
            await asyncio.gather(*(v.verify([], None) for v in verifiers))

        asyncio.run(grade_three())
        runs = sorted((s["start"], s["end"]) for s in recorder.spans if s["stage"] == "verify")
        for (_, end), (start, _) in zip(runs, runs[1:]):
            self.assertLessEqual(end, start)
        self.assertEqual(len(seconds(recorder, "grade_wait")), 3)


if __name__ == "__main__":
    unittest.main()
