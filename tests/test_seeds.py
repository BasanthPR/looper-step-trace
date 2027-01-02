import unittest

from lab import seeds


class SeedsTest(unittest.TestCase):
    def test_each_setup_takes_each_place_once(self):
        order = seeds.order()
        self.assertEqual(len(set(order)), 9)
        for place in range(3):
            self.assertEqual({order[3 * i + place][0] for i in range(3)}, set(seeds.SETUPS))

    def test_a_third_turn_adds_its_own_tokens(self):
        self.assertEqual(seeds.episode_tokens(2048, 2), 8192)
        self.assertEqual(seeds.episode_tokens(2048, 3), 10240)

    def test_tool_use_is_read_in_the_order_attempts_started(self):
        attempts = [dict(start=i, turn_tokens=[5, 5] if i < 320 else [5]) for i in range(640)]
        self.assertEqual(seeds.tool_use(attempts[::-1]), (1.0, 0.0))

    def test_runs_that_agree_give_a_narrow_interval_and_runs_that_differ_a_wide_one(self):
        flat = [[1, 0] * 50] * 3
        better = [[1, 1] * 50] * 3
        change, low, high = seeds.difference(better, flat, draws=500)
        self.assertEqual(change, 50)
        self.assertGreater(low, 35)
        mixed = [[1, 1] * 50, [1, 0] * 50, [0, 0] * 50]
        change, low, high = seeds.difference(mixed, flat, draws=500)
        self.assertEqual(change, 0)
        self.assertLess(low, -20)
        self.assertGreater(high, 20)


if __name__ == "__main__":
    unittest.main()
