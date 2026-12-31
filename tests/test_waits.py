import unittest

from step_trace import waits


def span(attempt, stage, start, end):
    return dict(attempt=attempt, stage=stage, start=start, end=end)


class WaitsTest(unittest.TestCase):
    def test_reads_a_step(self):
        trace = dict(
            about=dict(step=1, train_and_publish_s=5.0),
            attempts=[
                dict(attempt=0, task=0, reward=0.0, stop="max_turn_tokens", turn_tokens=[10]),
                dict(attempt=1, task=0, reward=0.0, stop="answer", turn_tokens=[5, 5]),
            ],
            spans=[
                span(0, "sample", 0, 4),
                span(1, "sample", 0, 6),
                span(1, "tool", 6, 7),
                span(1, "verify", 7, 9),
                span(1, "cleanup", 9, 20),
            ],
        )
        found = waits.step(trace)
        self.assertEqual((found["rollout"], found["train"]), (9, 5.0))
        self.assertEqual((found["last_sampling"], found["last_grading"]), (6, 3))
        self.assertEqual((found["used_tool"], found["cut_off"]), (1, 1))
        self.assertEqual(found["flat_tokens"], 20)


if __name__ == "__main__":
    unittest.main()
