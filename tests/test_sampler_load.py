"""The load tests themselves, against a stand-in sampler with a known connection limit."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from fake_sampler import LimitedSampler

from lab import sampler as load
from lab import submit
from lab.common import read_rows


def encode(text):
    return list(text.encode()[: len(text) // 4 + 1])


def params_for(longest):
    return longest


class SamplerLoadTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "rows.jsonl"

    async def run_all(self, fake, **options):
        def use(arm):
            fake.arm = arm

        with contextlib.redirect_stdout(io.StringIO()):
            await load.run_all(fake, params_for, encode, use, "t", out=self.out, **options)

    async def test_a_short_request_waits_only_past_the_connection_limit(self):
        fake = LimitedSampler()
        found = {}
        for fill, arm in load.POOL:
            fake.arm = arm
            trial = dict(test="pool", fill=fill, arm=arm)
            found[fill, arm] = await load.run_trial(
                fake, params_for, trial, f"{fill}{arm}", encode, settle=0.1
            )
        self.assertGreater(found[110, "shipped"]["short_submit_s"], 0.2)
        for setting in ((90, "shipped"), (90, "wide"), (110, "wide")):
            self.assertLess(found[setting]["short_submit_s"], 0.1, setting)
        self.assertEqual(found[110, "shipped"]["requests"], 111)

    async def test_every_trial_is_saved_and_reported(self):
        await self.run_all(LimitedSampler(speed=8), cap=10, settle=0.05)
        rows = read_rows(self.out)
        self.assertEqual(len(rows), len(load.TRIALS))
        one = next(r for r in rows if r.get("mode") == "one request")
        eight = next(r for r in rows if r.get("mode") == "eight requests")
        self.assertEqual((one["requests"], one["answers"]), (16, 128))
        self.assertEqual((eight["requests"], eight["answers"]), (128, 128))
        self.assertEqual(eight["prompt_tokens"], 8 * one["prompt_tokens"])
        self.assertIn("| 256 |", load.report(rows))

    async def test_the_cap_stops_the_run(self):
        with self.assertRaises(SystemExit):
            await self.run_all(LimitedSampler(speed=8), cap=0.0105, settle=0.05)

    async def test_bursts_tell_slow_submission_from_slow_connections(self):
        with contextlib.redirect_stdout(io.StringIO()):
            await submit.admission(
                LimitedSampler(), params_for, [1, 2], fresh=lambda: None, out=self.out
            )
        rows = read_rows(self.out)
        self.assertEqual(len(rows), 8)
        status = [r["per_s"] for r in rows if r["kind"] == "status"]
        submitted = [r["per_s"] for r in rows if r["kind"] == "submit"]
        self.assertGreater(min(status), 3 * max(submitted))


if __name__ == "__main__":
    unittest.main()
