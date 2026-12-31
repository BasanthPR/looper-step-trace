import unittest

from step_trace.summarize import summary


def spans(attempt, *stages):
    return [dict(attempt=attempt, stage=s, start=start, end=end) for s, start, end in stages]


def attempt(number, task, reward, stop, *turn_tokens):
    return dict(
        attempt=number,
        task=task,
        start=0.0,
        reward=reward,
        stop=stop,
        turn_tokens=list(turn_tokens),
    )


# Attempt 1 finishes last because of its tool call and its tests, not because its answer is long.
ROLLOUT = dict(
    attempts=[
        attempt(0, "p", 1.0, "answer", 3000),
        attempt(1, "p", 0.0, "answer", 500, 400),
        attempt(2, "q", 0.0, "max_turn_tokens", 1500),
    ],
    spans=[
        *spans(
            0,
            ("environment", 0, 2),
            ("sample", 2, 52),
            ("verify", 52, 55),
            ("cleanup", 55, 56),
        ),
        *spans(
            1,
            ("environment", 0, 4),
            ("sample", 4, 24),
            ("tool", 24, 30),
            ("sample", 30, 40),
            ("verify", 40, 59),
            ("cleanup", 59, 60),
        ),
        *spans(2, ("environment", 0, 3), ("sample", 3, 33), ("cleanup", 33, 34)),
    ],
)

# Two problems with two attempts each. Only problem "a" has mixed scores.
REQUESTS = dict(
    attempts=[
        attempt(0, "a", 1.0, "end_turn", 100),
        attempt(1, "a", 0.0, "max_turn_tokens", 2048),
        attempt(2, "b", 0.0, "max_turn_tokens", 2048),
        attempt(3, "b", 0.0, "end_turn", 100),
    ],
    spans=[
        *spans(0, ("submit", 0.0, 0.5), ("sample", 0.0, 4.0)),
        *spans(1, ("submit", 0.0, 3.0), ("sample", 0.0, 10.0)),
        *spans(2, ("sample", 4.0, 10.0)),
        *spans(3, ("sample", 4.0, 6.0)),
    ],
    tokens=dict(prompt=1_000_000, cached=500_000, generated=1_000_000, requests=4),
)


class RolloutTest(unittest.TestCase):
    def test_names_what_held_the_rollout(self):
        found = summary(ROLLOUT)
        self.assertEqual((found["rollout_s"], found["last_attempt"]), (60, 1))
        self.assertEqual(found["wait_after_last_sample_s"], 8)
        self.assertEqual(found["last_first_request_s"], 4)
        self.assertFalse(found["last_is_longest_answer"])
        self.assertEqual(
            found["last_attempt_stages"],
            dict(environment=4, sample=30, tool=6, grade_wait=0, verify=19, cleanup=1),
        )

    def test_another_attempt_takes_over_when_a_stage_is_instant(self):
        saved = summary(ROLLOUT)["saved_if_instant_s"]
        self.assertEqual(saved["verify"], 7)  # attempt 0 then ends last, at 53
        self.assertEqual(saved["tool"], 4)  # attempt 0 again, at 56

    def test_counts_outcomes(self):
        found = summary(ROLLOUT)
        self.assertEqual((found["correct"], found["mixed_groups"]), (1, 1))
        self.assertEqual((found["truncated"], found["tokens"]), (1, 5400))
        self.assertEqual(found["correct_exposed"], {1024: 1, 2048: 1})
        self.assertEqual(found["correct_per_min"], 1)


class RequestTest(unittest.TestCase):
    def test_latency_and_requests_in_flight(self):
        found = summary(REQUESTS)
        self.assertEqual((found["request_p50_s"], found["request_p95_s"]), (6.0, 10.0))
        self.assertEqual(found["accept_p95_s"], 3.0)
        # One request ends at 4.0 just as two start, so four are never open at once.
        self.assertEqual(found["peak_in_flight"], 3)

    def test_a_cut_off_answer_counts_against_training_only_in_a_mixed_group(self):
        found = summary(REQUESTS)
        self.assertEqual((found["truncated"], found["cut_off_scored_wrong"]), (2, 1))

    def test_cached_tokens_are_priced_apart(self):
        found = summary(REQUESTS)
        self.assertAlmostEqual(found["sampling_usd"], 0.5 * 0.15 + 0.5 * 0.03 + 0.41)
        self.assertAlmostEqual(found["usd_per_mixed_group"], found["sampling_usd"])

    def test_unread_token_counts_give_no_price(self):
        self.assertIsNone(summary(dict(REQUESTS, tokens={}))["sampling_usd"])


if __name__ == "__main__":
    unittest.main()
