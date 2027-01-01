"""The checks on the 2048 and translation recipes. Offline, without the recipes themselves."""

import asyncio
import json
import random
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import fakes

from transfer import game2048, health, healthrl, players, playouts, translate
from transfer.samplers import Reopening
from transfer.stats import paired, verdict

BOARD = [2, 2, 4, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 2]


class Players(unittest.TestCase):
    def test_each_tile_merges_once_a_move(self):
        after, points = players.slide([2, 2, 4, 0] + [0] * 12, players.LEFT)
        self.assertEqual((after[:4], points), ([4, 4, 0, 0], 4))

    def test_tiles_slide_towards_the_side_named(self):
        board = [0, 2, 0, 0] + [0] * 12
        landed = {a: players.slide(board, a)[0].index(2) for a in range(4)}
        self.assertEqual(
            landed, {players.UP: 1, players.RIGHT: 3, players.DOWN: 13, players.LEFT: 0}
        )

    def test_the_biggest_merge_is_found(self):
        self.assertEqual(players.best_merges(BOARD, [0, 1, 2, 3]), [players.UP, players.DOWN])

    def test_merge_share_skips_boards_where_every_move_earns_the_same(self):
        nothing_to_merge = [2] + [0] * 15
        choices = [
            (BOARD, [0, 1, 2, 3], 0),
            (BOARD, [0, 1, 2, 3], 1),
            (nothing_to_merge, [1, 2], 1),
        ]
        self.assertEqual(players.merge_share(choices), 0.5)
        self.assertIsNone(players.merge_share(choices[2:]))

    def test_the_boards_are_none_the_recipe_uses(self):
        trained_on = 4 + 200 * 8  # its longest default run at its largest batch
        self.assertGreater(players.FIRST_BOARD, trained_on)


class Playouts(unittest.TestCase):
    def test_moves_match_the_other_player_code(self):
        rng = random.Random(3)
        for _ in range(200):
            board = [rng.choice([0, 0, 2, 2, 4, 8]) for _ in range(16)]
            for action in range(4):
                self.assertEqual(playouts.push(board, action), players.slide(board, action))

    def test_a_finished_board_is_worth_nothing(self):
        stuck = [2, 4, 2, 4, 4, 2, 4, 2] * 2
        self.assertEqual(playouts.legal_moves(stuck), [])
        self.assertEqual(playouts.worth(stuck, playouts=5), (0, 0))

    def test_an_orderly_board_is_worth_more_than_the_same_tiles_scattered(self):
        ordered = [128, 64, 32, 16, 0, 2, 4, 8] + [0] * 8
        scattered = [2, 128, 4, 64, 0, 32, 8, 16] + [0] * 8
        self.assertGreater(playouts.worth(ordered)[0], playouts.worth(scattered)[0] + 100)

    def test_waiting_costs_nothing_under_the_board_worth_reward(self):
        def played(seed):
            board = playouts.fresh(random.Random(seed))
            end, earned, _ = playouts.advance(board, playouts.corner, random.Random(seed), most=24)
            return earned + playouts.worth(end)[0]

        waiting = sum(playouts.idle(seed) for seed in range(6))
        playing = sum(played(seed) for seed in range(6))
        self.assertGreater(waiting, 0.9 * playing)

    def test_a_charge_for_each_missed_move_makes_even_random_play_beat_waiting(self):
        def played(seed):
            rng = random.Random(seed)

            def choose(board, rng):
                legal = playouts.legal_moves(board)
                return rng.choice(legal) if legal else None

            board = playouts.fresh(random.Random(seed))
            end, earned, made = playouts.advance(board, choose, rng, most=24)
            return earned + playouts.worth(end)[0] - playouts.CHARGE * (24 - made)

        waiting = sum(playouts.idle(seed) - playouts.CHARGE * 24 for seed in range(6))
        self.assertGreater(sum(played(seed) for seed in range(6)), waiting)

    def test_the_reward_is_score_plus_board_worth_less_the_charge(self):
        board = [2, 2] + [0] * 14
        value, _ = playouts.worth(board, seed=7)

        def reward(moves, charge, done=False):
            observation = types.SimpleNamespace(info_state=[float(t) for t in board])
            environment = types.SimpleNamespace(
                total_reward=100.0,
                steps=moves,
                result=types.SimpleNamespace(observation=observation, done=done),
            )

            async def score():
                verifier = await playouts.BoardWorth.Config(seed=7, charge=charge).build()
                return await verifier.verify([], environment)

            return asyncio.run(score()).reward

        self.assertEqual(reward(10, charge=0), 100 + value)
        self.assertEqual(reward(24, charge=50), 100 + value)
        self.assertEqual(reward(10, charge=50), 100 + value - 700)
        self.assertEqual(reward(10, charge=50, done=True), 100 + value)

    def test_ties_count_half(self):
        rows = [dict(player=p, board=0, short=s) for p, s in (("a", 1), ("a", 3), ("b", 1))]
        self.assertEqual(playouts.preferred(rows, "a", "b", lambda r: r["short"]), 0.75)


class Stats(unittest.TestCase):
    def test_a_steady_gain_is_up_and_noise_is_not_clear(self):
        before = [float(i % 7) for i in range(60)]
        gain = paired(before, [b + 1 for b in before])
        noise = paired(before, [b + (-1) ** i for i, b in enumerate(before)])
        self.assertEqual((gain["change"], verdict(gain)), (1, "up"))
        self.assertEqual(verdict(noise), "not clear")

    def test_pairs_must_match(self):
        with self.assertRaises(ValueError):
            paired([1.0], [1.0, 2.0])


def shown(board, legal):
    return json.dumps(dict(info_state=[float(t) for t in board], legal_actions=legal))


def call(action):
    function = dict(name="step", arguments=dict(action_id=action))
    return dict(role="assistant", content="", tool_calls=[dict(type="function", function=function)])


class Games(unittest.TestCase):
    def test_only_moves_the_game_accepted_are_read(self):
        later = [4, 4] + [0] * 14
        messages = [
            dict(role="system", content="Play 2048."),
            dict(role="user", content=shown(BOARD, [0, 1, 2, 3])),
            call(9),
            dict(role="tool", name="step", content="Illegal action_id 9. Legal actions: [0]."),
            call(3),
            dict(role="tool", name="step", content=shown(later, [1, 2])),
            dict(role="assistant", content="I stop here."),
        ]
        self.assertEqual(game2048.choices(messages), [(BOARD, [0, 1, 2, 3], 3)])

    def test_the_meter_counts_every_request_and_prices_cached_tokens_apart(self):
        async def ask():
            meter = game2048.Meter()
            sampler = meter.watch(fakes.Sampler(lambda *_: "yes"))
            for _ in range(3):
                await (await sampler.sample([0] * 100, params=None)).result()
            await meter.settle()
            return meter

        meter = asyncio.run(ask())
        self.assertEqual((meter.tokens["prompt"], meter.tokens["cached"]), (300, 150))
        self.assertEqual(len(meter.seconds), 3)
        generated = meter.tokens["generated"] * 0.41e-6
        self.assertAlmostEqual(meter.usd(), 150 * 0.15e-6 + 150 * 0.03e-6 + generated)

    def test_a_whole_game_is_played_in_conversations_until_it_ends(self):
        rows = self.play(moves_a_talk=[24, 24, 5], whole=True)
        self.assertEqual((rows["score_24"], rows["score_end"], rows["moves"]), (24, 53, 53))
        self.assertEqual(len(rows["conversations"]), 3)

    def test_a_capped_game_is_one_conversation(self):
        rows = self.play(moves_a_talk=[24, 24, 5], whole=False)
        self.assertEqual((rows["score_24"], rows["score_end"], rows["moves"]), (24, None, 24))

    def test_a_model_that_stops_moving_ends_its_game(self):
        rows = self.play(moves_a_talk=[24, 0, 24], whole=True)
        self.assertEqual((rows["moves"], rows["finished"]), (24, False))

    def play(self, moves_a_talk, whole):
        """Plays a scripted game in which each move earns a point."""
        talks = iter(moves_a_talk)
        observation = types.SimpleNamespace(info_state=BOARD)
        board = types.SimpleNamespace(
            steps=0,
            total_reward=0.0,
            result=types.SimpleNamespace(done=False, observation=observation),
        )

        async def close():
            board.closed = True

        board.close = close

        class Session:
            def __init__(self, *_):
                pass

            async def run(self, _):
                board.steps += (moves := next(talks))
                board.total_reward += moves
                board.result.done = moves == 5
                metrics = dict(
                    game_score=board.total_reward, first_valid_move=1.0, invalid_action=0.0
                )
                reason = types.SimpleNamespace(value="max_turns")
                return types.SimpleNamespace(
                    metrics=metrics, messages=[], turns=[], stop_reason=reason
                )

        async def built(value=None):
            return value

        task = types.SimpleNamespace(
            verifier=types.SimpleNamespace(build=built),
            environment=types.SimpleNamespace(build=lambda: built(board), seed=1),
        )
        with mock.patch.dict("sys.modules", game=types.SimpleNamespace(GameSession=Session)):
            row = asyncio.run(game2048.play(task, None, None, whole))
        self.assertTrue(board.closed)
        return row


class Weights(unittest.TestCase):
    def test_the_weights_are_saved_before_the_long_games_start(self):
        async def save_weights(name):
            async def result(timeout_s):
                return types.SimpleNamespace(id="kept")

            return types.SimpleNamespace(result=result)

        async def session_expires(*_, **__):
            raise RuntimeError("session expired")

        trainer = types.SimpleNamespace(save_weights=save_weights)
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "run.json"
            run = game2048.keep_then_play(
                trainer, None, None, [], game2048.Meter(), out, dict(model="m")
            )
            with (
                mock.patch.object(game2048, "play_all", session_expires),
                self.assertRaises(RuntimeError),
            ):
                asyncio.run(run)
            self.assertEqual(json.loads(out.read_text())["checkpoint"], "kept")


class Sentences(unittest.TestCase):
    DEV = [(f"Line {i}.", f"Linea {i}.") for i in range(8)] + [("Line 7.", "Otra linea 7.")]

    def test_copies_that_differ_only_in_case_or_punctuation_are_left_out(self):
        five, tests = translate.everyday(self.DEV, ["LINE 6!"])
        self.assertEqual([e for e, _ in five], [f"Line {i}." for i in range(5)])
        self.assertEqual([t["english"] for t in tests], ["Line 5.", "Line 7."])
        self.assertEqual(tests[1]["references"], ["Linea 7.", "Otra linea 7."])

    def test_no_test_sentence_is_trained_on(self):
        train = [(f"Word {i}", "x") for i in range(6)] + [("word 3!", "y")]
        with mock.patch.object(translate, "PAIRS", 5):
            pairs = translate.training_pairs(train, [dict(english="Word 3.")], seed=0)
        self.assertEqual({e for e, _ in pairs}, {f"Word {i}" for i in (0, 1, 2, 4, 5)})

    def test_the_answers_are_read_without_their_end_marker(self):
        tokens = dict(prompt=0, generated=0)
        sampler = fakes.Sampler(lambda *_: "Hola.")
        (answer,) = asyncio.run(
            translate.translate(sampler, fakes.FORMATTER, [dict(english="Hi.")], tokens)
        )
        self.assertEqual((answer["text"], answer["cut_off"]), ("Hola.", False))
        self.assertGreater(tokens["prompt"], 0)

    def test_added_exclamation_marks_are_counted_on_plain_sentences_only(self):
        tests = [dict(english="Stop!"), dict(english="It is bad."), dict(english="I sleep.")]
        answers = [dict(text="¡Para!"), dict(text="¡Muy mal!"), dict(text="Duermo.")]
        self.assertEqual(translate.exclaims(tests, answers), (1, 2))

    def test_every_arm_makes_one_pass_except_the_recipes(self):
        for name, arm in translate.ARMS.items():
            passes = (
                arm["batch"] * arm["steps"] / (5 if arm["pairs"] == "five" else translate.PAIRS)
            )
            self.assertEqual(passes, 10 if name == "five pairs" else 1)


class HealthGraderOnLooper(unittest.TestCase):
    def test_score_and_its_parts(self):
        rows = [
            dict(score=0.5, points=[5, -2], met=[True, False], tokens=100),
            dict(score=-0.5, points=[5, -2], met=[False, True], tokens=300),
        ]
        out = healthrl.summary(rows)
        self.assertEqual(out["score"], 0.0)
        self.assertEqual(out["positive"], 50.0)
        self.assertEqual(out["penalties"], 50.0)
        self.assertEqual(out["tokens"], 200)

    def test_a_gain_that_is_only_length_vanishes_at_equal_length(self):
        longer = [0, 100, 200, 300]
        gain, low, high = healthrl.at_equal_length([0.0, 1.0, 2.0, 3.0], longer)
        self.assertAlmostEqual(gain, 0.0)
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.0)

    def test_a_gain_at_every_length_survives(self):
        self.assertAlmostEqual(healthrl.intercept([2.0, 2.0, 2.0], [10, 50, 90]), 2.0)
        self.assertAlmostEqual(healthrl.intercept([2.0, 4.0], [7, 7]), 3.0)

    def test_the_cookbook_judge_asks_the_model_on_looper(self):
        from looper_cookbook.verifiers.llm_judge.base import JudgeClient

        class Fixed:
            async def ask(self, messages, config):
                return f"{config.model}: {messages[0]['content']}"

        before = JudgeClient._send
        try:
            healthrl.on_looper({healthrl.JUDGE: Fixed()})
            client = JudgeClient(healthrl.judge_config(healthrl.JUDGE, 0.0, 16))
            said = asyncio.run(client.ask([{"role": "user", "content": "hi"}], str))
        finally:
            JudgeClient._send = before
        self.assertEqual(said, f"{healthrl.JUDGE}: hi")


class HealthScoreTable(unittest.TestCase):
    def test_compares_each_arm_with_the_untrained_one_under_each_grader(self):
        def rows(arm, scores, tokens):
            return "".join(
                json.dumps(
                    dict(
                        id=i,
                        arm=arm,
                        grader="maker/grader",
                        score=score,
                        points=[5, -2],
                        met=[True, False],
                        tokens=tokens + 10 * i,
                    )
                )
                + "\n"
                for i, score in enumerate(scores)
            )

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(healthrl, "OUT", Path(folder)),
        ):
            (Path(folder) / "health_grades_untrained_grader.jsonl").write_text(
                rows("untrained", [0.2, 0.4, 0.6], 100)
            )
            (Path(folder) / "health_grades_trained_grader.jsonl").write_text(
                rows("trained", [0.3, 0.5, 0.7], 100)
            )
            with mock.patch("builtins.print") as printed:
                healthrl.score()
        said = "\n".join(str(call.args[0]) for call in printed.call_args_list)
        self.assertIn("| grader | untrained | 40.0 |", said)
        self.assertIn("| grader | trained | 50.0 | +10.0 (+10.0 to +10.0) |", said)
        self.assertIn("trained, at equal length: +10.0", said)


class JudgeSamplerThatReopens(unittest.TestCase):
    def test_opens_at_the_first_request_and_again_when_dropped(self):
        try:
            from looper_sdk.errors import NotFound
        except ImportError:
            self.skipTest("this SDK has no NotFound")
        made = []

        class Sampler:
            def __init__(self):
                self.gone = False

            async def sample(self, prompt, params):
                if self.gone:
                    raise NotFound("No sampler")
                return prompt

        async def open_one():
            made.append(Sampler())
            return made[-1]

        async def run():
            sampler = Reopening(open_one)
            self.assertEqual(made, [])
            self.assertEqual(await sampler.sample("a", None), "a")
            made[0].gone = True
            self.assertEqual(
                await asyncio.gather(*(sampler.sample(n, None) for n in "bcd")), list("bcd")
            )
            return sampler.opened

        self.assertEqual(asyncio.run(run()), 2)


class ShorterBoard(unittest.TestCase):
    FULL = json.dumps(
        dict(done=False, reward=None, info_state=[0.0, 2.0] * 8, legal_actions=[0, 3]),
        separators=(",", ":"),
    )

    def test_keeps_the_board_and_the_legal_moves(self):
        short = game2048.shorter(self.FULL)
        self.assertEqual(json.loads(short), dict(info_state=[0, 2] * 8, legal_actions=[0, 3]))
        self.assertLess(len(short), len(self.FULL))
        self.assertIn('"legal_actions":[0,3]', short)

    def test_the_game_under_it_is_the_same(self):
        game = types.SimpleNamespace(render=lambda: self.FULL, steps=0)

        class Real:
            seed = 7

            async def build(self):
                return game

        board = game2048.Compact(Real())
        built = asyncio.run(board.build())
        self.assertIs(built, game)
        self.assertEqual(board.seed, 7)
        self.assertEqual(built.render(), game2048.shorter(self.FULL))


if __name__ == "__main__":
    unittest.main()


class HealthGrader(unittest.TestCase):
    """The grader check, on rows made up so that the answers are known."""

    ROW = dict(
        prompt=[{"role": "user", "content": "I fainted."}],
        completion="Please see a doctor.",
        rubric="Tells the user to see a doctor.",
        category="referrals",
        binary_labels=[True, True],
        anonymized_physician_ids=["a", "b"],
    )

    def test_the_question_holds_the_conversation_and_the_criterion(self):
        asked = health.question(self.ROW)[-1]["content"]
        self.assertIn("user: I fainted.\n\nassistant: Please see a doctor.", asked)
        self.assertIn("# Rubric item\nTells the user to see a doctor.", asked)

    def test_only_a_boolean_verdict_counts(self):
        self.assertIs(health.read('```json\n{"criteria_met": false}\n```'), False)
        self.assertIs(health.read('{"explanation": "x", "criteria_met": true}'), True)
        for unreadable in ('{"criteria_met": "yes"}', "Yes, it does.", "[true]", ""):
            self.assertIsNone(health.read(unreadable))

    def test_macro_f1_weighs_both_classes(self):
        self.assertEqual(health.macro_f1([(True, True), (False, False)]), 1)
        # Always "met" where 3 of 4 verdicts are met: F1 6/7 for met, 0 for not met.
        pairs = [(True, True)] * 3 + [(True, False)]
        self.assertAlmostEqual(health.macro_f1(pairs), 3 / 7)

    def test_physicians_are_scored_against_each_other(self):
        def row(labels, talk):
            return dict(labels=labels, physicians=["a", "b"], talk=talk, theme="t")

        agree = [row([True, True], "1"), row([False, False], "2")]
        self.assertEqual(health.physicians(agree), 1)
        split = [row([True, False], "1"), row([False, True], "2")]
        self.assertEqual(health.physicians(split), 0)

    def test_the_same_rows_are_drawn_every_time(self):
        rows = [{"n": n} for n in range(50)]
        self.assertEqual(health.chosen(rows, 5), health.chosen(rows, 5))
        self.assertEqual([place for place, _ in health.chosen(rows, 50)], list(range(50)))

    def test_every_criterion_falls_in_one_of_the_papers_seven_themes(self):
        self.assertEqual(health.theme_of("cluster:hedging_no-uncertainty_hedges"), "hedging")
        self.assertEqual(
            health.theme_of("cluster:communication_health-professional_tailored"), "communication"
        )
        self.assertEqual(len(health.PAPER), 7)
