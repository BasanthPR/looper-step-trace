import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lab.lengths import submitted, table


class Limits(unittest.TestCase):
    def test_a_limit_loses_the_right_answers_longer_than_it(self):
        rows = [dict(tokens=900, reward=1.0), dict(tokens=3000, reward=1.0), dict(tokens=3000, reward=0.0), dict(tokens=6144, reward=0.0)]
        self.assertEqual(table(rows, (1024, 4096)), [dict(limit=1024, cut_off=3, right=1, right_lost=1), dict(limit=4096, cut_off=1, right=2, right_lost=0)])


    def test_grades_the_tool_call_when_there_is_no_code_block(self):
        call = "<tool_call>\n<function=check_solution>\n<parameter=code>\nprint(1)\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(submitted(call), "```python\nprint(1)\n```")
        self.assertEqual(submitted("```python\nprint(2)\n```"), "```python\nprint(2)\n```")
        self.assertEqual(submitted("<parameter=code>\nprint(3)"), "<parameter=code>\nprint(3)")     # cut off: nothing to grade


if __name__ == "__main__":
    unittest.main()
