"""The trace page, from a hand-made trace whose answer is known."""
import json, sys, tempfile, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from step_trace import view


def span(attempt, stage, start, end):
    return dict(attempt=attempt, stage=stage, start=start, end=end)


TRACE = dict(about=dict(train_and_publish_s=4.0, regraded=0), attempts=[
    dict(attempt=0, task=7, start=0.0, reward=1.0, stop="end_turn", turn_tokens=[10]),
    dict(attempt=1, task=7, start=0.0, reward=0.0, stop="max_turn_tokens", turn_tokens=[2048])],
    spans=[span(0, "submit", 0.0, 1.0), span(0, "sample", 0.0, 3.0), span(1, "submit", 0.0, 2.0), span(1, "sample", 0.0, 9.0), span(1, "verify", 9.0, 10.0)])


class View(unittest.TestCase):
    def test_splits_a_sample_where_it_was_accepted(self):
        drawn = {(s["attempt"], s["stage"]): (s["start"], s["end"]) for s in view.segments(TRACE["spans"])}
        self.assertEqual(drawn[1, "generate"], (2.0, 9.0))
        self.assertEqual(drawn[1, "submit"], (0.0, 2.0))

    def test_names_what_the_step_waited_for(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "step001.json").write_text(json.dumps(TRACE))
            text = view.write(folder).read_text()
        self.assertIn("Step 1: waited for attempt 1, mostly generating (7.0 s of its 10.0 s)", text)
        self.assertIn("<b>1 of 1</b><span>problems that can teach</span>", text)
        self.assertEqual(text.count("<rect "), 5)
        self.assertIn("<b>1</b><span>cut off</span>", text)
        out_of_turns = dict(TRACE, attempts=[TRACE["attempts"][0], dict(TRACE["attempts"][1], stop="max_turns")])
        self.assertIn("<b>0</b><span>cut off</span>", view.page([("1", out_of_turns)], "t"))   # ran out of turns, not tokens


if __name__ == "__main__":
    unittest.main()
