import unittest

from lab import overlap
from step_trace import waits


class OverlapTest(unittest.TestCase):
    def test_in_turns_a_step_costs_its_slowest_group_and_its_training(self):
        ends, stale = overlap.replay([([10, 30], 20)] * 4, lag=0)
        self.assertEqual((ends, stale), ([50, 100, 150, 200], 0))

    def test_overlapped_steps_cost_the_longer_half_when_training_is_longer(self):
        ends, _ = overlap.replay([([10, 10], 20)] * 6, lag=1)
        self.assertEqual(overlap.pace(ends), 20)

    def test_a_group_two_steps_old_is_dropped(self):
        ends, stale = overlap.replay([([1, 90], 20), ([1, 1], 20), ([1, 1], 20), ([1, 1], 20), ([1, 1], 20), ([1, 1], 20)], lag=1)
        self.assertEqual(stale, 1)

    def test_a_short_step_does_not_borrow_the_next_steps_groups(self):
        ends, _ = overlap.replay([([10, 10], 5), ([10], 5), ([40, 40], 5)], lag=0)
        self.assertEqual(ends, [15, 30, 75])

    def test_the_budget_holds_on_a_first_run_and_on_a_resumed_one(self):
        self.assertTrue(overlap.affordable([], 0.0, 4.5))
        self.assertFalse(overlap.affordable([1, 2, 3], 4.0, 4.5))
        self.assertTrue(overlap.affordable([1, 2, 3], 4.0, 6.0))

    def test_an_unread_cost_stops_the_run(self):
        full = dict(prompt=1_000_000, generated=1_000_000, cached=0, requests=2, unread=0)
        self.assertAlmostEqual(overlap.dollars(dict(tokens=full)), 0.15 + 0.41 + 1.5)
        for tokens in ({}, full | dict(unread=1)):
            with self.assertRaises(SystemExit): overlap.dollars(dict(tokens=tokens))

    def test_only_a_clean_split_counts(self):
        arm = lambda lag, s: dict(lag=lag, step_ends=[s * i for i in range(1, 6)])
        self.assertEqual(overlap.compare([arm(0, 50), arm(1, 30), arm(1, 20), arm(0, 50)]), dict(seconds_a_step={0: [50, 50], 1: [30, 20]}, speedup=2.0, clean_split=True))
        self.assertFalse(overlap.compare([arm(0, 50), arm(1, 30), arm(1, 60), arm(0, 50)])["clean_split"])

    def test_waits_reads_a_step(self):
        span = lambda a, stage, s, e: dict(attempt=a, stage=stage, start=s, end=e)
        trace = dict(about=dict(step=1, train_and_publish_s=5.0), spans=[span(0, "sample", 0, 4), span(1, "sample", 0, 6), span(1, "tool", 6, 7), span(1, "verify", 7, 9), span(1, "cleanup", 9, 20)],
                     attempts=[dict(attempt=0, task=0, reward=0.0, stop="max_turn_tokens", turn_tokens=[10]), dict(attempt=1, task=0, reward=0.0, stop="answer", turn_tokens=[5, 5])])
        found = waits.step(trace)
        self.assertEqual({k: found[k] for k in ("rollout", "last_sampling", "last_grading", "used_tool", "cut_off", "flat_tokens")}, dict(rollout=9, last_sampling=6, last_grading=3, used_tool=1, cut_off=1, flat_tokens=20))
