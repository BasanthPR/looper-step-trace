"""Stand-ins for Looper, Docker and the model, so that the tests run offline."""

import asyncio
import contextlib
import types

from looper_cookbook.environments.base import Environment, Observation
from looper_cookbook.environments.coding import TOOLS, CodeTest
from looper_cookbook.episode_sessions.agent_session import AgentSession
from looper_cookbook.message_formatters.qwen3_5 import Qwen3_5MessageFormatter
from looper_cookbook.recipes.code_rl import tasks as deepcoder
from looper_cookbook.verifiers.base import Score, Verifier
from looper_sdk import FinishReason, SamplingUsage
from looper_sdk.values import Version

import tokenizers_offline

TOKENIZER = tokenizers_offline.qwen()
FORMATTER = Qwen3_5MessageFormatter(TOKENIZER, enable_thinking=False)
TOOL_CALL = (
    "<tool_call>\n<function=check_solution>\n<parameter=code>\npass\n</parameter>\n"
    "</function>\n</tool_call>"
)


class Done:
    """An operation that has already finished."""

    def __init__(self, value=None):
        self.value = value

    async def result(self, **_):
        return self.value


class Tool(Environment):
    """A tool sandbox. `starts` records each one that is built."""

    tools = TOOLS
    sandbox = None

    class Config:
        def __init__(self, starts, start_s=0.0, run_s=0.0):
            self.starts = starts
            self.start_s = start_s
            self.run_s = run_s

        async def build(self):
            await asyncio.sleep(self.start_s)
            self.starts.append(1)
            return Tool(self.run_s)

    def __init__(self, run_s):
        self.run_s = run_s

    async def execute(self, action):
        await asyncio.sleep(self.run_s)
        return Observation(content="ok")

    async def close(self):
        pass


class Grader(Verifier):
    """Scores a conversation with `score(messages)`, after `seconds`."""

    class Config:
        def __init__(self, score, seconds=0.0):
            self.score = score
            self.seconds = seconds

        async def build(self):
            return Grader(self.score, self.seconds)

    def __init__(self, score, seconds=0.0):
        self.score = score
        self.seconds = seconds

    async def verify(self, messages, environment):
        await asyncio.sleep(self.seconds)
        return Score(reward=float(self.score(messages)))


def says_yes(messages):
    return messages[-1]["content"] == "yes"


class Sampler:
    """Answers each request with the text `reply(request number, params)` returns."""

    def __init__(self, reply, seconds=0.0):
        self.reply = reply
        self.seconds = seconds
        self.asked = 0
        self.trainer = None  # whose weights it samples from, when a trainer made it

    async def sample(self, prompt, params, n=1):
        self.asked += 1
        text = self.reply(self.asked, params) + "<|im_end|>"
        tokens = tuple(TOKENIZER.encode(text, add_special_tokens=False))
        version = None
        if self.trainer:
            version = Version(run_id=self.trainer.run_id, epoch=0, step=self.trainer.step)
        return Answer(prompt, tokens, n, self.seconds, version)

    async def stop(self):
        pass


class Answer:
    def __init__(self, prompt, tokens, n, seconds, version):
        self.version = version
        self.prompt = prompt
        self.tokens = tokens
        self.n = n
        self.seconds = seconds

    async def result(self, **_):
        await asyncio.sleep(self.seconds)
        sequence = types.SimpleNamespace(
            token_ids=self.tokens,
            logprobs=(-1.0,) * len(self.tokens),
            finish_reason=FinishReason.STOP,
            version=self.version,
        )
        return types.SimpleNamespace(sequences=[sequence] * self.n)

    async def usage(self):
        return SamplingUsage(
            num_prompt_tokens=len(self.prompt),
            num_generated_tokens=self.n * len(self.tokens),
            num_cached_tokens=len(self.prompt) // 2,
        )


class Trainer:
    """Looper's trainer, without the training. `sampler` is what create_sampling_client() gives."""

    run_id = "run"

    def __init__(self, sampler=None):
        self.step = 0
        self.sent = []
        self.saved = []
        self.sampler = sampler

    async def create_sampling_client(self, **_):
        self.sampler.trainer = self
        return self.sampler

    async def status(self):
        return types.SimpleNamespace(step=self.step)

    async def forward_backward(self, data, loss):
        self.sent += data
        return Done()

    async def optim_step(self):
        self.step += 1
        return Done(types.SimpleNamespace(step=self.step))

    async def publish_weights(self):
        return Done()

    async def save_state(self, name):
        self.saved.append(name)
        return Done(types.SimpleNamespace(id=name))


class Service:
    """A Looper session. `new_sampler` makes the sampler of each client it creates."""

    def __init__(self, new_sampler):
        self.new_sampler = new_sampler
        self.waited = []
        self.trainers = []
        self.trained_len = {}  # by checkpoint; Looper loads one only at the length it trained with

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        pass

    async def create_training_client(self, config, timeout_s):
        trained_len = self.trained_len.get(config.init_checkpoint_id, config.max_seq_len)
        if config.max_seq_len != trained_len:
            raise ValueError(f"trained with {trained_len}, resumed with {config.max_seq_len}")
        self.trainers.append(Trainer(self.new_sampler()))
        self.trainers[-1].config = config
        return self.trainers[-1]

    async def create_sampling_client(self, config, timeout_s):
        return self.new_sampler()

    async def wait_checkpoint(self, checkpoint, timeout_s):
        self.waited.append(checkpoint)
        return types.SimpleNamespace(state=types.SimpleNamespace(value="ready"))


@contextlib.asynccontextmanager
async def unwatched(_):
    yield


def task(question, starts, score=says_yes, **options):
    return AgentSession.Config(
        messages=[dict(role="user", content=question)],
        environment=Tool.Config(starts),
        verifier=Grader.Config(score),
        max_episode_tokens=8192,
        max_turns=2,
        **options,
    )


def problem(question, *tests):
    cases = tests or (("1", "1"),)
    return deepcoder.Problem(
        question=question, tests=tuple(CodeTest(input=a, output=b) for a, b in cases)
    )
