"""The steady-rate test against the stand-in sampler, whose submissions are accepted one at a time."""
import json, sys, tempfile, unittest
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from lab import steady
from step_trace import connections
from test_sampler_load import Fake


class Steady(unittest.IsolatedAsyncioTestCase):
    def test_arrivals_have_the_asked_rate_and_repeat(self):
        times = steady.due(6, 6000, seed=1)
        self.assertEqual(times, steady.due(6, 6000, seed=1))
        self.assertAlmostEqual(6000 / times[-1], 6, delta=0.3)

    async def test_time_counts_from_when_a_request_was_due(self):
        fake = Fake()                               # accepts 200 submissions a second at most
        slow = await steady.window(fake, 16, 2048, [[1, 2]] * 200, rate=1000, seed=0)
        calm = await steady.window(fake, 16, 2048, [[1, 2]] * 20, rate=20, seed=0)
        self.assertGreater(slow["accept_s"][1], 0.5)      # the queue at the door shows, though each call was quick once in
        self.assertLess(calm["accept_s"][1], 0.1)
        self.assertEqual((slow["requests"], slow["prompt_tokens"], slow["generated_tokens"]), (200, 400, 3200))

    async def test_every_trial_is_saved_reported_and_capped(self):
        fake, trials = Fake(), [dict(test="steady", rate=50, count=10, seed=1), dict(test="fanout", mode="one request"), dict(test="fanout", mode="eight requests")]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "r.jsonl"
            await steady.run_all(fake, 32, 2048, lambda t, i: [t, i], out=out, trials=trials, cap=10)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
            with self.assertRaises(SystemExit):
                await steady.run_all(fake, 32, 2048, lambda t, i: [t, i], out=Path(folder) / "s.jsonl", trials=trials, cap=0.0101)
        self.assertEqual([r["requests"] for r in rows], [10, 8, 64])
        self.assertIn("| eight requests |", steady.report(rows))


    async def test_the_pool_trials_switch_connections_in_order(self):
        self.assertEqual([t["pool"] for t in steady.pool_plan()], ["sdk", "wide", "wide", "sdk"])
        used, trials = [], [dict(test="steady", rate=50, count=5, seed=1, pool=p) for p in ("sdk", "wide")]
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "r.jsonl"
            await steady.run_all(Fake(), 32, 2048, lambda t, i: [t, i], out=out, trials=trials, cap=10, switch=used.append)
            rows = [json.loads(line) for line in out.read_text().splitlines()]
        self.assertEqual((used, [r["pool"] for r in rows]), (["sdk", "wide"], ["sdk", "wide"]))


class Connections(unittest.TestCase):
    def test_the_recipe_gets_room_for_more_than_a_step_of_requests(self):
        runtime = connections.roomy()
        self.assertEqual(runtime.transport._pool._max_connections, 512)
        self.assertGreater(512, 16 * 8)                                  # Code RL's default attempts a step


if __name__ == "__main__":
    unittest.main()
