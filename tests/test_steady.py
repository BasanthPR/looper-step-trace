"""The steady-rate test, against a stand-in sampler that accepts one request at a time."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from fake_sampler import LimitedSampler

from lab import steady
from lab.common import read_rows

FANOUT = [dict(test="fanout", mode="one request"), dict(test="fanout", mode="eight requests")]


class SteadyTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    async def run_all(self, trials, out="rows.jsonl", **options):
        def render(trial, i):
            return [trial, i]

        out = self.folder / out
        with contextlib.redirect_stdout(io.StringIO()):
            await steady.run_all(
                LimitedSampler(), 32, 2048, render, out=out, trials=trials, **options
            )
        return read_rows(out)

    def test_arrivals_have_the_asked_rate_and_repeat(self):
        times = steady.due(6, 6000, seed=1)
        self.assertEqual(times, steady.due(6, 6000, seed=1))
        self.assertAlmostEqual(6000 / times[-1], 6, delta=0.3)

    async def test_time_counts_from_when_a_request_was_due(self):
        fake = LimitedSampler()  # accepts at most 200 requests a second
        slow = await steady.window(fake, 16, 2048, [[1, 2]] * 200, rate=1000, seed=0)
        calm = await steady.window(fake, 16, 2048, [[1, 2]] * 20, rate=20, seed=0)
        self.assertGreater(slow["accept_s"][1], 0.5)
        self.assertLess(calm["accept_s"][1], 0.1)
        self.assertEqual((slow["requests"], slow["prompt_tokens"]), (200, 400))
        self.assertEqual(slow["generated_tokens"], 3200)

    async def test_every_trial_is_saved_and_reported(self):
        trials = [dict(test="steady", rate=50, count=10, seed=1), *FANOUT]
        rows = await self.run_all(trials, cap=10)
        self.assertEqual([r["requests"] for r in rows], [10, 8, 64])
        self.assertIn("| eight requests |", steady.report(rows))

    async def test_the_cap_stops_the_run(self):
        with self.assertRaises(SystemExit):
            await self.run_all(FANOUT, cap=0.0101)

    async def test_the_pool_trials_switch_connections_in_order(self):
        order = [trial["pool"] for trial in steady.pool_plan()]
        self.assertEqual(order, ["sdk", "wide", "wide", "sdk"])
        used = []
        trials = [dict(test="steady", rate=50, count=5, seed=1, pool=p) for p in ("sdk", "wide")]
        rows = await self.run_all(trials, cap=10, switch=used.append)
        self.assertEqual(used, ["sdk", "wide"])
        self.assertEqual([r["pool"] for r in rows], ["sdk", "wide"])


if __name__ == "__main__":
    unittest.main()
