import unittest

from lab import repeat


class RepeatTest(unittest.TestCase):
    def test_reports_where_replies_part(self):
        first = [[1, 2, 3], [4, 5], [6]]
        second = [[1, 2, 3], [4, 9], [6, 7]]
        self.assertEqual(
            repeat.compare(first, second),
            dict(prompts=3, identical=1, first_difference_at=[1, 1]),
        )


if __name__ == "__main__":
    unittest.main()
