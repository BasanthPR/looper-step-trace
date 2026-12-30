"""Step metrics on a hand-made trace whose answers are known, and the two GRPO flags."""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step_trace import summarize


def span(attempt, stage, start, end):
    return dict(attempt=attempt, stage=stage, start=start, end=end)


def attempt(n, task, reward, stop, tokens):
    return dict(attempt=n, task=task, start=0.0, reward=reward, stop=stop, turn_tokens=[tokens])


TRACE = dict(
    attempts=[attempt(0, "a", 1.0, "end_turn", 100), attempt(1, "a", 0.0, "max_turn_tokens", 2048),
              attempt(2, "b", 0.0, "max_turn_tokens", 2048), attempt(3, "b", 0.0, "end_turn", 100)],
    spans=[span(0, "sample", 0.0, 4.0), span(1, "sample", 0.0, 10.0), span(2, "sample", 4.0, 10.0), span(3, "sample", 4.0, 6.0),
           span(0, "submit", 0.0, 0.5), span(1, "submit", 0.0, 3.0)],
    tokens=dict(prompt=1_000_000, cached=500_000, generated=1_000_000, requests=4))


class Metrics(unittest.TestCase):
    def test_inference_and_grpo_numbers(self):
        s = summarize.summary(TRACE)
        self.assertEqual((s["request_p50_s"], s["request_p95_s"], s["accept_p95_s"]), (6.0, 10.0, 3.0))
        self.assertEqual(s["peak_in_flight"], 3)                      # one ending at 4.0 as two start there is not four
        self.assertEqual((s["truncated"], s["cut_off_scored_wrong"]), (2, 1))   # group b cannot teach, so its cut answer trains nothing
        self.assertAlmostEqual(s["sampling_usd"], 0.5 * 0.15 + 0.5 * 0.03 + 0.41)
        self.assertAlmostEqual(s["usd_per_mixed_group"], s["sampling_usd"])

    def test_unread_token_counts_give_no_price(self):
        self.assertIsNone(summarize.summary(dict(TRACE, tokens={}))["sampling_usd"])


class Flags(unittest.TestCase):
    def test_the_loss_and_length_penalty_flags(self):
        import train
        shipped = train.loop_config(train.arguments([]))
        self.assertEqual((type(shipped.loss).__name__, shipped.length_penalty), ("Grpo", None))
        changed = train.loop_config(train.arguments(["--loss", "dapo", "--length-penalty", "0.5"]))
        self.assertEqual((changed.loss.clip_high, changed.length_penalty.max_tokens, changed.length_penalty.buffer_tokens), (0.28, 2048, 512))
        self.assertFalse(train.loop_config(train.arguments(["--loss", "dr-grpo"])).loss.scale_by_std)


if __name__ == "__main__":
    unittest.main()
