import unittest

from lab.lengths import submitted, table

TOOL_CALL = (
    "<tool_call>\n<function=check_solution>\n<parameter=code>\nprint(1)\n</parameter>\n"
    "</function>\n</tool_call>"
)


class LengthsTest(unittest.TestCase):
    def test_a_limit_loses_the_right_answers_longer_than_it(self):
        rows = [
            dict(tokens=900, reward=1.0),
            dict(tokens=3000, reward=1.0),
            dict(tokens=3000, reward=0.0),
            dict(tokens=6144, reward=0.0),
        ]
        low, high = table(rows, limits=(1024, 4096))
        self.assertEqual(low, dict(limit=1024, cut_off=3, right=1, right_lost=1))
        self.assertEqual(high, dict(limit=4096, cut_off=1, right=2, right_lost=0))

    def test_a_code_block_is_graded_before_a_tool_call(self):
        block = "```python\nprint(2)\n```"
        self.assertEqual(submitted(TOOL_CALL), "```python\nprint(1)\n```")
        self.assertEqual(submitted(block), block)

    def test_a_tool_call_that_was_cut_off_is_not_graded(self):
        cut = "<parameter=code>\nprint(3)"
        self.assertEqual(submitted(cut), cut)


if __name__ == "__main__":
    unittest.main()
