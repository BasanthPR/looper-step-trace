import unittest

from lab import screen
from looper_cookbook.recipes.code_rl import tasks as deepcoder
from step_trace.prompt import stating_limit


class ScreenTest(unittest.TestCase):
    def test_keeps_only_problems_a_group_can_learn_from(self):
        self.assertTrue(screen.keep([0.0, 1.0, 0.0, 0.0]))
        self.assertFalse(screen.keep([0.0, 0.0, 0.0, 0.0]))
        self.assertFalse(screen.keep([1.0, 1.0, 1.0, 1.0]))

    def test_counts_one_arm(self):
        attempt = lambda task, reward, stop, tokens: dict(task=task, reward=reward, stop=stop, turn_tokens=tokens)
        row = screen.arm_row([attempt(0, 1.0, "answer", [100, 400]), attempt(0, 0.0, "max_turn_tokens", [500]),
                              attempt(2, 0.0, "max_turns", [100, 100]), attempt(2, 0.0, "answer", [800])])
        self.assertEqual((row["attempts"], row["problems"], row["cut_off"], row["right"], row["mixed"]), (4, 2, 1, 1, 1))
        self.assertEqual((row["generated"], row["right_per_million"]), (2000, 500))

    def test_the_limit_is_stated_after_the_problem(self):
        problem = deepcoder.Problem(question="Add two numbers.", tests=())
        asked = stating_limit(problem, 2048).question
        self.assertTrue(asked.startswith("Add two numbers.\n\n"))
        self.assertIn("cut off at 2,048 tokens", asked)
