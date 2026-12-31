import unittest

from lab import figures


class FiguresTest(unittest.TestCase):
    def test_the_figures_in_docs_match_the_raw_results(self):
        for name, draw in figures.FIGURES.items():
            self.assertEqual((figures.OUT / f"{name}.svg").read_text(), draw(), name)

    def test_the_numbers_quoted_beside_them(self):
        solved = [figures.solved_at(limit) for limit in (2048, 6144, 16384)]
        self.assertEqual([s["base"] for s in solved], [79, 107, 121])
        self.assertEqual([s["trained"] for s in solved], [111, 116, 114])
        self.assertLess(max(figures.tool_share()[15:]), 5)


if __name__ == "__main__":
    unittest.main()
