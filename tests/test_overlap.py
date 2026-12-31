import json
import tempfile
import unittest
from pathlib import Path

from lab import overlap

USED = dict(prompt=1_000_000, generated=1_000_000, cached=0, requests=2, unread=0)


def arm(lag, seconds_a_step):
    return dict(lag=lag, step_ends=[seconds_a_step * i for i in range(1, 6)])


class ReplayTest(unittest.TestCase):
    def test_in_turns_a_step_costs_its_slowest_group_and_its_training(self):
        ends, dropped = overlap.replay([([10, 30], 20)] * 4, lag=0)
        self.assertEqual((ends, dropped), ([50, 100, 150, 200], 0))

    def test_overlapped_steps_cost_the_longer_half_when_training_is_longer(self):
        ends, _ = overlap.replay([([10, 10], 20)] * 6, lag=1)
        self.assertEqual(overlap.pace(ends), 20)

    def test_a_group_two_steps_old_is_dropped(self):
        steps = [([1, 90], 20)] + [([1, 1], 20)] * 5
        _, dropped = overlap.replay(steps, lag=1)
        self.assertEqual(dropped, 1)

    def test_a_short_step_does_not_borrow_the_next_steps_groups(self):
        ends, _ = overlap.replay([([10, 10], 5), ([10], 5), ([40, 40], 5)], lag=0)
        self.assertEqual(ends, [15, 30, 75])


class CompareTest(unittest.TestCase):
    def test_only_a_clean_split_counts(self):
        found = overlap.compare([arm(0, 50), arm(1, 30), arm(1, 20), arm(0, 50)])
        expected = dict(seconds_a_step={0: [50, 50], 1: [30, 20]}, speedup=2.0, clean_split=True)
        self.assertEqual(found, expected)
        mixed = overlap.compare([arm(0, 50), arm(1, 30), arm(1, 60), arm(0, 50)])
        self.assertFalse(mixed["clean_split"])


class BudgetTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "overlap.json"
        self.part = self.out.with_suffix(".part")

    def test_the_limit_holds_on_a_first_run_and_on_a_resumed_one(self):
        self.assertTrue(overlap.affordable([], 0.0, 4.5))
        self.assertFalse(overlap.affordable([1, 2, 3], 4.0, 4.5))
        self.assertTrue(overlap.affordable([1, 2, 3], 4.0, 6.0))

    def test_an_unread_cost_stops_the_run(self):
        self.assertAlmostEqual(overlap.dollars(dict(tokens=USED)), 0.15 + 0.41 + 1.5)
        for tokens in ({}, USED | dict(unread=1), USED | dict(requests=0)):
            with self.assertRaises(SystemExit):
                overlap.dollars(dict(tokens=tokens))

    def test_a_finished_arm_is_saved_with_its_cost(self):
        arms = []
        spent = overlap.keep(arm(0, 50) | dict(tokens=USED), arms, 1.0, out=self.out)
        self.assertAlmostEqual(spent, 3.06)
        self.assertEqual(json.loads(self.out.read_text())["arms"], arms)
        self.assertFalse(self.part.exists())
        overlap.refuse_unpriced(self.out)

    def test_an_arm_that_could_not_be_priced_blocks_the_next_run(self):
        arms = []
        with self.assertRaises(SystemExit):
            overlap.keep(arm(0, 50) | dict(tokens={}), arms, 0.0, out=self.out)
        self.assertEqual((arms, self.out.exists()), ([], False))
        self.assertEqual(json.loads(self.part.read_text())["lag"], 0)
        with self.assertRaisesRegex(SystemExit, "could not be read"):
            overlap.refuse_unpriced(self.out)


if __name__ == "__main__":
    unittest.main()
