"""The load test itself, against a stand-in sampler whose connections are limited the way the hypothesis says."""
import asyncio, json, sys, tempfile, types, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab import sampler as load
from lab import submit as follow_up


class Fake:
    """Every HTTP call holds a connection. A submit is quick; an await holds one until the answer is ready."""

    def __init__(self):
        self.limits = dict(shipped=asyncio.Semaphore(100), wide=asyncio.Semaphore(1024))
        self.arm = "shipped"
        self.admission = asyncio.Lock()                                  # submissions are accepted one at a time

    async def status(self):
        async with self.limits[self.arm]:
            await asyncio.sleep(0.01)

    async def sample(self, prompt, params, n):
        async with self.limits[self.arm]:
            async with self.admission:
                await asyncio.sleep(0.005)
        ready = asyncio.get_running_loop().time() + params / 1536          # 2048 tokens take 1.3 s
        fake = self

        class Operation:
            async def result(self, timeout_s):
                async with fake.limits[fake.arm]:
                    await asyncio.sleep(max(0, ready - asyncio.get_running_loop().time()))
                return types.SimpleNamespace(sequences=[types.SimpleNamespace(token_ids=[id(self), i]) for i in range(n)])

            async def usage(self):
                return types.SimpleNamespace(num_prompt_tokens=len(prompt), num_generated_tokens=n * params, num_cached_tokens=0)

        return Operation()


def encode(text):
    return list(text.encode()[: len(text) // 4 + 1])


class Harness(unittest.IsolatedAsyncioTestCase):
    async def test_short_request_waits_only_past_the_connection_limit(self):
        fake, rows = Fake(), {}
        for fill, arm in load.POOL:
            fake.arm = arm
            rows[fill, arm] = await load.run_trial(fake, lambda longest: longest, dict(test="pool", fill=fill, arm=arm), f"{fill}{arm}", encode, settle=0.1)
        self.assertGreater(rows[110, "shipped"]["short_submit_s"], 0.2)
        for key in ((90, "shipped"), (90, "wide"), (110, "wide")):
            self.assertLess(rows[key]["short_submit_s"], 0.1, key)
        self.assertEqual(rows[110, "shipped"]["requests"], 111)

    async def test_every_trial_runs_is_saved_and_reported(self):
        fake = Fake()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "rows.jsonl"
            await load.run_all(fake, lambda longest: longest, encode, lambda arm: setattr(fake, "arm", arm), "t", out=out, cap=10, settle=0.05)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(rows), len(load.TRIALS))
        one, eight = (next(r for r in rows if r.get("mode") == m) for m in ("one request", "eight requests"))
        self.assertEqual((one["requests"], eight["requests"], one["answers"], eight["answers"]), (16, 128, 128, 128))
        self.assertEqual(eight["prompt_tokens"], 8 * one["prompt_tokens"])
        self.assertIn("| 256 |", load.report(rows))

    async def test_bursts_separate_slow_submission_from_status(self):
        fake = Fake()
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "a.jsonl"
            await follow_up.admission(fake, lambda longest: longest, [1, 2], lambda: None, out)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual(len(rows), 8)
        rate = lambda kind: min(r["per_s"] for r in rows if r["kind"] == kind)
        self.assertGreater(rate("status"), 3 * max(r["per_s"] for r in rows if r["kind"] == "submit"))

    async def test_the_cap_stops_the_run(self):
        fake = Fake()
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(SystemExit):
            await load.run_all(fake, lambda longest: longest, encode, lambda arm: None, "t", out=Path(folder) / "r.jsonl", cap=0.0105, settle=0.05)


if __name__ == "__main__":
    unittest.main()
