from unittest.mock import patch
import asyncio, contextlib, csv, dataclasses, io, json, sys, tempfile, types, unittest
from pathlib import Path
sys.path[:0] = [str(Path(__file__).parent.parent), str(Path(__file__).parent)]
try:
    sys.modules.setdefault("datasets", types.SimpleNamespace(load_dataset=None))
    from looper_cookbook.environments.coding import TOOLS
    from looper_cookbook.environments.base import Environment, Observation
    from looper_cookbook.episode_sessions.agent_session import AgentSession
    from looper_cookbook.episode_sessions.base import EpisodeSession, rollout
    from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
    import tokenizers_offline as tokenizers
    from looper_cookbook.verifiers.base import Score, Verifier
    from looper_sdk import FinishReason, SamplingParams, SamplingUsage
    import train as recipe
    from step_trace.lazy import LazyEnvironment
    from step_trace import canary, record
    from step_trace.record import Recorder, Traced
    HAVE = True
except ImportError: HAVE = False
from step_trace.summarize import summary
from step_trace.vm import watch

def spans(attempt, *stages): return [dict(attempt=attempt, stage=s, start=a, end=b) for s, a, b in stages]
FIXTURE = dict(
    attempts=[dict(attempt=0, task="p", start=0.0, reward=1.0, stop="answer", turn_tokens=[3000]),
              dict(attempt=1, task="p", start=0.0, reward=0.0, stop="answer", turn_tokens=[500, 400]),
              dict(attempt=2, task="q", start=0.0, reward=0.0, stop="max_turn_tokens", turn_tokens=[1500])],
    spans=spans(0, ("environment", 0, 2), ("sample", 2, 52), ("verify", 52, 55), ("cleanup", 55, 56))
        + spans(1, ("environment", 0, 4), ("sample", 4, 24), ("tool", 24, 30), ("sample", 30, 40), ("verify", 40, 59), ("cleanup", 59, 60))
        + spans(2, ("environment", 0, 3), ("sample", 3, 33), ("cleanup", 33, 34)))

class Summary(unittest.TestCase):
    def test_names_what_held_the_rollout(self):
        got = summary(FIXTURE)
        self.assertEqual((got["rollout_s"], got["last_attempt"], got["wait_after_last_sample_s"], got["last_first_request_s"]), (60, 1, 8, 4))
        self.assertFalse(got["last_is_longest_answer"])
        self.assertEqual(got["last_attempt_stages"], dict(environment=4, sample=30, tool=6, grade_wait=0, verify=19, cleanup=1))
    def test_another_attempt_takes_over_when_a_stage_is_instant(self):
        saved = summary(FIXTURE)["saved_if_instant_s"]
        self.assertEqual(saved["verify"], 7)   # attempt 0 then ends last, at 53, not attempt 1 at 41
        self.assertEqual(saved["tool"], 4)     # attempt 0 at 56
    def test_counts_outcomes(self):
        got = summary(FIXTURE)
        self.assertEqual((got["correct"], got["mixed_groups"], got["truncated"], got["tokens"], got["correct_exposed"]), (1, 1, 1, 5400, {1024: 1, 2048: 1}))
        self.assertEqual(got["correct_per_min"], 1)

class Watch(unittest.TestCase):
    def test_stops_when_a_child_holds_the_pipe(self):
        lines = "echo 'r b swpd free buff cache id'; echo '1 0 0 1 1 1 99'; echo '1 0 2048 2048 1024 1024 40'; sleep 60 & wait"
        async def go():
            r = types.SimpleNamespace(vm=[], now=lambda: 1.0)
            async with watch(r, ("sh", "-c", lines)): await asyncio.sleep(.3)
            return r.vm
        self.assertEqual(asyncio.run(asyncio.wait_for(go(), 10)), [dict(at=1.0, cpu=60, free_mb=4, swapped_mb=2)])

@unittest.skipUnless(HAVE, "needs the Looper cookbook")
class Recording(unittest.TestCase):
    def run_batch(self, lazy):
        built = []
        class Env(Environment):
            class Config:
                async def build(self): await asyncio.sleep(.05); built.append(1); return Env()
            tools, sandbox = TOOLS, None
            async def execute(self, action): await asyncio.sleep(.03); return Observation(content="ok")
            async def close(self): pass
        class Grade(Verifier):
            class Config:
                async def build(self): return Grade()
            async def verify(self, messages, environment): await asyncio.sleep(.04); return Score(reward=1.0)
        tok = tokenizers.qwen(); formatter = Qwen3_5MessageFormatter(tok, enable_thinking=False)
        class Sampler:
            """The first attempt calls the tool once. The others answer at once."""
            asked = 0
            async def sample(self, prompt, params):
                Sampler.asked += 1; n = Sampler.asked
                text = "<tool_call>\n<function=check_solution>\n<parameter=code>\npass\n</parameter>\n</function>\n</tool_call><|im_end|>" if n == 1 else "done<|im_end|>"
                ids = tuple(tok.encode(text, add_special_tokens=False))
                class Op:
                    async def result(self):
                        await asyncio.sleep(.1)
                        return types.SimpleNamespace(sequences=[types.SimpleNamespace(token_ids=ids, logprobs=(-1.0,) * len(ids), finish_reason=FinishReason.STOP)])
                return Op()
        env = LazyEnvironment.Config(Env.Config(), TOOLS) if lazy else Env.Config()
        task = AgentSession.Config(messages=[dict(role="user", content="q")], environment=env, verifier=Grade.Config(), max_turns=2, max_episode_tokens=8192)
        r = Recorder(); runtime = EpisodeSession.Runtime(formatter=formatter, params=SamplingParams(max_tokens=64, temperature=1.0))
        episodes = asyncio.run(rollout([Traced(task, r, "p")] * 3, runtime, Sampler()))
        return episodes, r, built
    def test_times_every_stage_through_the_cookbooks_own_rollout(self):
        episodes, r, built = self.run_batch(lazy=False)
        self.assertEqual([e.reward for e in episodes], [1.0] * 3); self.assertEqual(len(built), 3)
        count = lambda k: sum(s["stage"] == k for s in r.spans)
        self.assertEqual({k: count(k) for k in ("environment", "submit", "sample", "tool", "verify", "cleanup")}, dict(environment=3, submit=4, sample=4, tool=1, verify=3, cleanup=3))
        self.assertTrue(all(s["end"] - s["start"] >= .09 for s in r.spans if s["stage"] == "sample"))
        self.assertGreater(summary(json.loads(json.dumps(dict(attempts=r.attempts, spans=r.spans))))["last_first_request_s"], .04)
    def test_a_lazy_environment_starts_only_for_the_attempt_that_calls_the_tool(self):
        episodes, r, built = self.run_batch(lazy=True)
        self.assertEqual([e.reward for e in episodes], [1.0] * 3); self.assertEqual(len(built), 1)
        took = lambda stage: [s["end"] - s["start"] for s in r.spans if s["stage"] == stage]
        self.assertGreater(max(took("environment")), .045); self.assertLess(max(took("tool")), .075)    # the 0.05 s start is not counted as the 0.03 s tool run

@contextlib.asynccontextmanager
async def unwatched(_): yield

class Done:
    def __init__(self, value=None): self.value = value
    async def result(self, **_): return self.value

class Trainer:
    """Looper's trainer, without the training."""
    def __init__(self): self.step, self.sent, self.run_id = 0, [], "run"
    async def status(self): return types.SimpleNamespace(step=self.step)
    async def forward_backward(self, data, loss): self.sent += data; return Done()
    async def optim_step(self): self.step += 1; return Done(types.SimpleNamespace(step=self.step))
    async def publish_weights(self): return Done()
    async def save_state(self, name): return Done(types.SimpleNamespace(id=name))

@unittest.skipUnless(HAVE, "needs the Looper cookbook")
class Recipe(unittest.TestCase):
    def setUp(self):
        built = self.built = []
        class Env(Environment):
            class Config:
                async def build(self): built.append(1); return Env()
            tools, sandbox = TOOLS, None
            async def execute(self, action): return Observation(content="ok")
            async def close(self): pass
        class Grade(Verifier):
            class Config:
                async def build(self): return Grade()
            async def verify(self, messages, environment): return Score(reward=float(messages[-1]["content"] == "yes"))
        tok = tokenizers.qwen(); self.formatter = Qwen3_5MessageFormatter(tok, enable_thinking=False); trainer = self.trainer = Trainer()
        class Sampler:
            """Right on every other training attempt, and on held-out problems only once a step has trained."""
            asked = 0
            async def sample(self, prompt, params):
                Sampler.asked += 1; right = trainer.step > 0 if params.temperature == 0 else Sampler.asked % 2; made = tuple(tok.encode(("yes" if right else "no") + "<|im_end|>", add_special_tokens=False))
                class Op(Done):
                    async def usage(self): return SamplingUsage(num_prompt_tokens=len(prompt), num_generated_tokens=len(made), num_cached_tokens=len(prompt) // 2)
                return Op(types.SimpleNamespace(sequences=[types.SimpleNamespace(token_ids=made, logprobs=(-1.0,) * len(made), finish_reason=FinishReason.STOP, version=None)]))
        self.sampler = Sampler(); make = lambda n, kind: [AgentSession.Config(messages=[dict(role="user", content=f"{kind} {i}")], environment=Env.Config(), verifier=Grade.Config(), max_episode_tokens=8192, max_turns=2) for i in range(n)]
        self.train, self.held = make(12, "train"), make(10, "test")
    def go(self, *flags):
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()): report = asyncio.run(recipe.run(recipe.arguments(["--batch-size", "2", "--group-size", "4", *flags]), self.trainer, self.sampler, self.formatter, self.train, self.held, Path(d), unwatched))
            rows = list(csv.DictReader((Path(d) / "steps.csv").read_text().splitlines())) if (Path(d) / "steps.csv").exists() else []
            return report, rows, sorted(p.name for p in Path(d).glob("step0*.json"))
    def test_main_runs_from_flags_to_a_saved_checkpoint(self):
        """main() itself, with stand-ins for Looper, Docker and the dataset. The other tests call run() and never reach it."""
        import os, looper_sdk, transformers
        from looper_cookbook.message_formatters import models
        from looper_cookbook.sandboxes.docker import DockerSandbox
        from looper_cookbook.sandboxes.local import LocalSandbox
        trainer, sampler, formatter, built, waited = self.trainer, self.sampler, self.formatter, [], []
        async def sampling(**_): return sampler
        trainer.create_sampling_client = sampling
        class Service:
            async def __aenter__(self): return self
            async def __aexit__(self, *_): pass
            async def create_training_client(self, config, timeout_s): return trainer
            async def wait_checkpoint(self, id, timeout_s):
                waited.append(id); return types.SimpleNamespace(state=types.SimpleNamespace(value="ready"))
        class Client:
            Runtime = looper_sdk.ServiceClient.Runtime
            class Config:
                def __init__(self, **_): pass
                async def build(self, runtime=None): built.append(runtime); return Service()
        problems = lambda split, **_: [recipe.deepcoder.Problem(question=f"{split} problem {i}", tests=(recipe.CodeTest(input="1", output="1"),)) for i in range(3)]
        real = recipe.run
        async def watchless(*args, **kwargs): return await real(*args, **kwargs, watching=unwatched)
        async def one_second(_): return 1.0
        argv = ["train.py", "--steps", "1", "--batch-size", "2", "--group-size", "4", "--problems", "3", "--eval-problems", "2", "--save-every", "1"]
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(out), \
                patch.object(sys, "argv", argv), patch.dict(os.environ, LOOPER_API_KEY="stand-in"), \
                patch.object(looper_sdk, "ServiceClient", Client), patch.object(recipe.data, "problems", problems), \
                patch.object(recipe, "run", watchless), patch.object(recipe, "timed", one_second), \
                patch.object(recipe, "metered", lambda *_: recipe.unmetered), \
                patch.object(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None), \
                patch.object(models, "message_formatter", lambda *a, **k: formatter), \
                patch.object(DockerSandbox, "Config", lambda **_: LocalSandbox.Config()):
            asyncio.run(recipe.main())
            report = json.loads(next(Path("runs").glob("*/report.json")).read_text())
            page = next(Path("runs").glob("*/trace.html")).exists()
        self.assertEqual((report["stopped"], report["steps"], page), ("finished", 1, True))
        self.assertIn("checkpoint ready", out.getvalue()); self.assertEqual(len(waited), 1)
        self.assertEqual(built[0].transport._pool._max_connections, 512)

    def test_states_the_limit_and_trains_on_a_chosen_file(self):
        """--state-limit reaches training and both measurements; --train-file replaces the downloaded training problems."""
        import os, looper_sdk, transformers
        from looper_cookbook.message_formatters import models
        from looper_cookbook.sandboxes.docker import DockerSandbox
        from looper_cookbook.sandboxes.local import LocalSandbox
        asked = []
        class Stop(Exception): pass
        class Client:
            Runtime = looper_sdk.ServiceClient.Runtime
            class Config:
                def __init__(self, **_): pass
                async def build(self, runtime=None): raise Stop
        problem = lambda words: recipe.deepcoder.Problem(question=words, tests=(recipe.CodeTest(input="1", output="1"),))
        def fitting(problems, formatter, *, room):
            asked.append([p.question for p in problems]); return problems
        argv = ["train.py", "--state-limit", "--train-file", "chosen.json", "--eval-problems", "1"]
        with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder), contextlib.redirect_stdout(io.StringIO()), \
                patch.object(sys, "argv", argv), patch.dict(os.environ, LOOPER_API_KEY="stand-in"), \
                patch.object(looper_sdk, "ServiceClient", Client), patch.object(recipe, "fitting", fitting), \
                patch.object(recipe.data, "problems", lambda split, **_: [problem("held out question")]), \
                patch.object(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: None), \
                patch.object(models, "message_formatter", lambda *a, **k: self.formatter), \
                patch.object(DockerSandbox, "Config", lambda **_: LocalSandbox.Config()):
            Path("chosen.json").write_text(json.dumps([dataclasses.asdict(problem("chosen training question"))]))
            with self.assertRaises(Stop): asyncio.run(recipe.main())
        self.assertEqual([len(a) for a in asked], [1, 1])
        self.assertTrue(asked[0][0].startswith("chosen training question") and asked[1][0].startswith("held out question"))
        self.assertTrue(all("cut off at 2,048 tokens" in a[0] for a in asked))

    def test_trains_measures_and_records_every_step(self):
        report, rows, traces = self.go("--steps", "4")
        self.assertEqual((report["steps"], report["solved_before"], report["solved_after"], report["newly_solved"], report["stopped"]), (4, 0, 10, 10, "finished"))
        self.assertAlmostEqual(report["p_value"], 2 / 1024); self.assertEqual(len(traces), 4)
        self.assertEqual([r["on_demand"] for r in rows], ["False", "True", "True", "False"]); self.assertEqual(len(self.built), 16)   # only the two steps that start sandboxes first
        self.assertEqual(len(self.trainer.sent), 32); self.assertTrue(all(abs(float(r["cached_prompt_share"]) - .5) < .02 for r in rows))
        self.assertEqual(sum(int(r["tokens"]) for r in rows), sum(sum(d.weights) for d in self.trainer.sent))
    def test_a_slow_machine_has_its_zeros_graded_again_before_training(self):
        seen = {}
        class Flaky(Verifier):
            """Fails each right answer the first time it sees it, as an overloaded grader does."""
            class Config:
                async def build(self): return Flaky()
            async def verify(self, messages, environment):
                key = id(messages[0]); seen[key] = seen.get(key, 0) + 1
                return Score(reward=float(seen[key] > 1 and messages[-1]["content"] == "yes"))
        self.train = [dataclasses.replace(t, verifier=Flaky.Config(), messages=[dict(role="user", content=f"flaky {i}")]) for i, t in enumerate(self.train)]
        @contextlib.asynccontextmanager
        async def busy(): yield [3.0]
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()): asyncio.run(recipe.run(recipe.arguments(["--batch-size", "1", "--group-size", "4", "--steps", "1"]), self.trainer, self.sampler, self.formatter, self.train, self.held, Path(d), unwatched, busy))
            row, = csv.DictReader((Path(d) / "steps.csv").read_text().splitlines()); trace = json.loads((Path(d) / "step001.json").read_text())
        self.assertGreater(int(row["regraded"]), 0); self.assertEqual(float(row["canary_slowdown"]), 3.0)
        self.assertEqual(sum("first_reward" in a for a in trace["attempts"]), int(row["regraded"])); self.assertEqual(sum(a["reward"] for a in trace["attempts"]), float(row["correct"]))

    def test_stops_early_and_stays_inside_the_budget(self):
        full, *_ = self.go("--steps", "4"); self.trainer.step = 0
        report, rows, _ = self.go("--steps", "4", "--token-budget", str(full["tokens_used"]))
        self.assertLess(report["steps"], 4); self.assertLessEqual(report["tokens_used"], full["tokens_used"]); self.assertIn("token budget", report["stopped"])
    def test_a_budget_too_small_for_one_step_trains_nothing(self):
        report, rows, _ = self.go("--token-budget", "1"); self.assertEqual((report["steps"], rows, self.trainer.step), (0, [], 0))
    def test_a_crash_keeps_the_first_benchmark_and_finished_steps(self):
        real, calls = self.trainer.optim_step, []
        async def fail():
            calls.append(1)
            if len(calls) == 3: raise RuntimeError("lost the trainer")
            return await real()
        self.trainer.optim_step = fail
        with tempfile.TemporaryDirectory() as d:
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError): asyncio.run(recipe.run(recipe.arguments(["--batch-size", "2", "--group-size", "4", "--steps", "4"]), self.trainer, self.sampler, self.formatter, self.train, self.held, Path(d), unwatched))
            report = json.loads((Path(d) / "report.json").read_text()); self.assertEqual((report["stopped"], report["held_out"], len(report["rewards_before"])), ("unfinished", 10, 10))
            self.assertEqual(len((Path(d) / "steps.csv").read_text().splitlines()), 3)   # the header and two steps
    def test_resume_continues_the_saved_run_and_keeps_its_first_benchmark(self):
        flags = ["--batch-size", "2", "--group-size", "4", "--save-every", "2"]
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            go = lambda steps, out, **more: asyncio.run(recipe.run(recipe.arguments([*flags, "--steps", steps]), self.trainer, self.sampler, self.formatter, self.train, self.held, Path(d) / out, unwatched, **more))
            first = go("2", "a")
            self.assertEqual((first["checkpoint"], first["checkpoint_step"]), ("run-step-2", 2))
            old = recipe.resumption(Path(d) / "a", recipe.arguments([*flags, "--steps", "4"]))
            with self.assertRaises(SystemExit): recipe.resumption(Path(d) / "a", recipe.arguments([*flags, "--seed", "1"]))
            self.trainer.step = 0                  # a resumed run may count from 0 again
            report = go("4", "b", resumed=old)
            rows = list(csv.DictReader((Path(d) / "b" / "steps.csv").read_text().splitlines()))
        self.assertEqual((report["steps"], [r["step"] for r in rows], report["resumed_from"]), (4, ["3", "4"], "run-step-2"))
        self.assertEqual((report["solved_before"], report["rewards_before"]), (first["solved_before"], first["rewards_before"]))
        self.assertEqual((report["checkpoint"], report["checkpoint_step"]), ("run-step-2", 4))   # saves are named by the new run's own steps
        self.assertGreater(report["tokens_used"], first["checkpoint_tokens_used"])
    def test_interval_is_for_the_change_problem_by_problem(self):
        before = [0.0] * 60 + [1.0] * 40
        self.assertEqual(recipe.interval(before, before), [0.0, 0.0])
        low, high = recipe.interval([1.0] * 10 + before[10:], before)            # ten newly solved, none lost
        self.assertTrue(3 < low < 10 < high < 17, (low, high))
    def test_finds_training_problems_that_repeat_a_held_out_one(self):
        from looper_cookbook.environments.coding import CodeTest
        from looper_cookbook.recipes.code_rl import tasks
        from step_trace import data
        def problem(words, *cases): return tasks.Problem(question=tasks.question(words, None), tests=tuple(CodeTest(input=a, output=b) for a, b in cases))
        held = [problem("Given an array of integers, return the largest sum of any contiguous run of it.", ("1", "1"), ("2", "2"), ("3", "3"))]
        train = [problem("Given an array of integers,  return the LARGEST sum of any contiguous run of it!", ("9", "9")),
                 problem("Count the vowels in a line of text and print how many of them there are.", ("a", "1")),
                 problem("A quite different wording of the same task.", ("1", "1"), ("2", "2"), ("3", "3")),
                 problem("Add two numbers and print their total.", ("1", "1"))]
        self.assertEqual(" ".join(data.statement(train[3].question)), "add two numbers and print their total")
        self.assertEqual(data.leaks(train, held), [0, 2])      # the shared instructions alone do not make a match
    def test_takes_the_first_rows_of_each_subset(self):
        from step_trace import data
        row = lambda i: dict(problem=f"Task {i}", tests=[dict(input="1", output="1", type="stdin_stdout")])
        read = lambda subset, split: iter([dict(problem=" ", tests=[]), row(1), row(2), row(3)])
        with patch.object(data.deepcoder, "problem", lambda r, **_: r["problem"].strip() or None):
            self.assertEqual(data.problems("train", subsets=["a", "b"], limit=2, read=read), ["Task 1", "Task 2"] * 2)
    def test_reads_problems_once(self):
        from looper_cookbook.environments.coding import CodeTest
        from looper_cookbook.recipes.code_rl import tasks
        made, reads = [tasks.Problem(question="q", tests=(CodeTest(input="1", output="2"),))], []
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "x" / "p.json"; read = lambda: reads.append(1) or made
            self.assertEqual(recipe.saved(path, read), made); self.assertEqual(recipe.saved(path, read), made); self.assertEqual(len(reads), 1)
    def test_sign_test(self):
        self.assertEqual((recipe.sign_test(0, 0), recipe.sign_test(5, 5), recipe.sign_test(1, 0)), (1.0, 1.0, 1.0)); self.assertAlmostEqual(recipe.sign_test(9, 1), 22 / 1024)
    def test_counts_the_conversation_again_on_each_turn(self):
        turn = lambda read, wrote: types.SimpleNamespace(context=[0] * read, sequence=types.SimpleNamespace(token_ids=[0] * wrote))
        self.assertEqual(recipe.spent([types.SimpleNamespace(turns=[turn(100, 10), turn(5, 20)])]), 110 + 135)

@unittest.skipUnless(HAVE, "needs the Looper cookbook")
class Guard(unittest.TestCase):
    def test_reads_the_canary_at_least_once_and_scales_it_by_the_idle_time(self):
        async def read(sandbox, cpu_s): return 3.0
        async def go():
            async with canary.metered(None, idle=1.5, read=read)() as slowdowns: pass
            return slowdowns
        self.assertEqual(set(asyncio.run(go())), {2.0})

    def test_grades_again_only_answered_zeros(self):
        turned = []
        class Again:
            async def build(self): return self
            async def verify(self, messages, environment): turned.append(messages); return Score(reward=1.0)
        @dataclasses.dataclass
        class Episode: reward: float
        episodes = [Episode(0.0), Episode(0.0), Episode(1.0)]; ids = {id(e): i for i, e in enumerate(episodes)}
        graded = {0: (Again(), "answered", True), 1: (Again(), "no code", False), 2: (Again(), "passed", True)}
        self.assertEqual(asyncio.run(canary.regrade(episodes, graded, ids)), 1)
        self.assertEqual([e.reward for e in episodes], [1.0, 0.0, 1.0]); self.assertEqual(turned, ["answered"]); self.assertEqual(ids[id(episodes[0])], 0)

    def test_one_grader_at_a_time_never_overlaps(self):
        class Grade:
            async def verify(self, messages, environment): await asyncio.sleep(.02); return Score(reward=1.0)
        r = Recorder(graders=1)
        async def go(): await asyncio.gather(*(record._Verifier(Grade(), r, i, None).verify([], None) for i in range(3)))
        asyncio.run(go())
        runs = sorted((s["start"], s["end"]) for s in r.spans if s["stage"] == "verify")
        self.assertTrue(all(a[1] <= b[0] for a, b in zip(runs, runs[1:]))); self.assertEqual(sum(s["stage"] == "grade_wait" for s in r.spans), 3)

if __name__ == "__main__": unittest.main()
