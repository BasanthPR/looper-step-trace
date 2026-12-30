import unittest

from lab import recheck


class RecheckTest(unittest.TestCase):
    def test_compares_the_two_models_on_shared_problems(self):
        row = lambda model, problem, reward, cut: dict(model=model, limit=2048, problem=problem, reward=reward, cut_off=cut)
        rows = [row("base", 0, 0.0, True), row("trained", 0, 1.0, False), row("base", 1, 1.0, False), row("trained", 1, 1.0, False),
                row("base", 2, 0.0, False)]          # problem 2 has no trained attempt and is left out
        found = recheck.compare(rows, 2048)
        self.assertEqual((found["problems"], found["base"], found["trained"], found["base_cut_off"], found["trained_cut_off"]), (2, 1, 2, 1, 0))
        self.assertEqual((found["change_points"], found["newly_solved"], found["newly_failed"]), (50.0, 1, 0))
