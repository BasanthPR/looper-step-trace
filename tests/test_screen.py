import unittest

from fakes import problem

from lab import screen
from step_trace.prompt import stating_limit


def attempt(task, reward, stop, *turn_tokens):
    return dict(task=task, reward=reward, stop=stop, turn_tokens=list(turn_tokens))


class ScreenTest(unittest.TestCase):
    def test_keeps_only_problems_a_group_can_learn_from(self):
        self.assertTrue(screen.keep([0.0, 1.0, 0.0, 0.0]))
        self.assertFalse(screen.keep([0.0, 0.0, 0.0, 0.0]))
        self.assertFalse(screen.keep([1.0, 1.0, 1.0, 1.0]))

    def test_counts_one_arm(self):
        found = screen.arm_row(
            [
                attempt(0, 1.0, "answer", 100, 400),
                attempt(0, 0.0, "max_turn_tokens", 500),
                attempt(2, 0.0, "max_turns", 100, 100),
                attempt(2, 0.0, "answer", 800),
            ]
        )
        self.assertEqual((found["attempts"], found["problems"]), (4, 2))
        self.assertEqual((found["cut_off"], found["right"], found["mixed"]), (1, 1, 1))
        self.assertEqual((found["generated"], found["right_per_million"]), (2000, 500))

    def test_the_limit_is_stated_after_the_problem(self):
        asked = stating_limit(problem("Add two numbers."), 2048).question
        self.assertTrue(asked.startswith("Add two numbers.\n\n"))
        self.assertIn("cut off at 2,048 tokens", asked)


if __name__ == "__main__":
    unittest.main()
