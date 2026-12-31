import unittest

from lab import recheck


def row(model, problem, reward, cut_off):
    return dict(model=model, limit=2048, problem=problem, reward=reward, cut_off=cut_off)


ROWS = [
    row("base", 0, 0.0, True),
    row("trained", 0, 1.0, False),
    row("base", 1, 1.0, False),
    row("trained", 1, 1.0, False),
]


class RecheckTest(unittest.TestCase):
    def test_compares_the_two_models_problem_by_problem(self):
        found = recheck.compare(ROWS, 2048)
        self.assertEqual((found["problems"], found["base"], found["trained"]), (2, 1, 2))
        self.assertEqual((found["base_cut_off"], found["trained_cut_off"]), (1, 0))
        self.assertEqual(found["change_points"], 50.0)
        self.assertEqual((found["newly_solved"], found["newly_failed"]), (1, 0))

    def test_refuses_problems_only_one_model_attempted(self):
        with self.assertRaisesRegex(ValueError, "only one model attempted"):
            recheck.compare([*ROWS, row("base", 2, 0.0, False)], 2048)

    def test_refuses_a_problem_graded_twice(self):
        with self.assertRaisesRegex(ValueError, "twice"):
            recheck.compare([*ROWS, row("base", 1, 0.0, False)], 2048)

    def test_refuses_a_checkpoint_the_benchmark_did_not_measure(self):
        report = dict(checkpoint="run-step-15", checkpoint_step=15, steps=17)
        with self.assertRaisesRegex(SystemExit, "step 15"):
            recheck.checkpoint_of(report)
        self.assertEqual(recheck.checkpoint_of(report | dict(steps=15)), "run-step-15")


if __name__ == "__main__":
    unittest.main()
