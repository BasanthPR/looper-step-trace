"""The trace page, from a hand-made trace whose answer is known."""

import json
import tempfile
import unittest
from pathlib import Path

from step_trace import view


def span(attempt, stage, start, end):
    return dict(attempt=attempt, stage=stage, start=start, end=end)


def attempt(number, reward, stop, tokens):
    return dict(attempt=number, task=7, start=0.0, reward=reward, stop=stop, turn_tokens=[tokens])


SPANS = [
    span(0, "submit", 0.0, 1.0),
    span(0, "sample", 0.0, 3.0),
    span(1, "submit", 0.0, 2.0),
    span(1, "sample", 0.0, 9.0),
    span(1, "verify", 9.0, 10.0),
]


def trace(second_stop):
    return dict(
        about=dict(train_and_publish_s=4.0, regraded=0),
        attempts=[attempt(0, 1.0, "end_turn", 10), attempt(1, 0.0, second_stop, 2048)],
        spans=SPANS,
    )


class ViewTest(unittest.TestCase):
    def test_splits_a_sample_where_it_was_accepted(self):
        drawn = {(s["attempt"], s["stage"]): (s["start"], s["end"]) for s in view.segments(SPANS)}
        self.assertEqual(drawn[1, "submit"], (0.0, 2.0))
        self.assertEqual(drawn[1, "generate"], (2.0, 9.0))

    def test_names_what_the_step_waited_for(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "step001.json").write_text(json.dumps(trace("max_turn_tokens")))
            page = view.write(folder).read_text()
        title = "Step 1: waited for attempt 1, mostly generating (7.0 s of its 10.0 s)"
        self.assertIn(title, page)
        self.assertIn("<b>1 of 1</b><span>problems that can teach</span>", page)
        self.assertEqual(page.count("<rect "), 5)

    def test_running_out_of_turns_is_not_being_cut_off(self):
        for stop, count in (("max_turn_tokens", 1), ("max_turns", 0)):
            page = view.page([("1", trace(stop))], "t")
            self.assertIn(f"<b>{count}</b><span>cut off</span>", page)


if __name__ == "__main__":
    unittest.main()
