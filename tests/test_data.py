import unittest
from unittest.mock import patch

from fakes import problem
from looper_cookbook.recipes.code_rl import tasks as deepcoder

from step_trace import data


def asked(words, *tests):
    return problem(deepcoder.question(words, None), *tests)


THREE_TESTS = (("1", "1"), ("2", "2"), ("3", "3"))


class DataTest(unittest.TestCase):
    def test_finds_training_problems_that_repeat_a_held_out_one(self):
        words = "Given an array of integers, return the largest sum of any contiguous run of it."
        held_out = [asked(words, *THREE_TESTS)]
        train = [
            asked(words.replace("largest", " LARGEST").replace("it.", "it!"), ("9", "9")),
            asked("Count the vowels in a line of text and print how many of them there are."),
            asked("A quite different wording of the same task.", *THREE_TESTS),
            asked("Add two numbers and print their total."),
        ]
        # The instructions every problem shares do not count as a match.
        self.assertEqual(data.leaks(train, held_out), [0, 2])

    def test_a_statement_leaves_out_the_shared_instructions(self):
        made = asked("Add two numbers and print their total.")
        found = " ".join(data.statement(made.question))
        self.assertEqual(found, "add two numbers and print their total")

    def test_takes_the_first_usable_rows_of_each_subset(self):
        def read(subset, split):
            return iter([dict(problem=words) for words in (" ", "Task 1", "Task 2", "Task 3")])

        def usable(row, **_):
            return row["problem"].strip() or None

        with patch.object(data.deepcoder, "problem", usable):
            found = data.problems("train", subsets=["a", "b"], limit=2, read=read)
        self.assertEqual(found, ["Task 1", "Task 2"] * 2)


if __name__ == "__main__":
    unittest.main()
