"""Times every stage of every attempt in a Looper cookbook rollout, without changing the recipe.

Wrap a batch's tasks in Traced and pass them to the cookbook's own rollout(). Spans stay in memory
and are written once at the end, so recording does not hold up the event loop that sends Looper's
heartbeat.

Stages, in the order an attempt meets them:
    environment   the tool's sandbox starts
    submit        the request is sent, until the sampler accepts it
    sample        the request is sent, until its answer is back. This covers queueing, network and
                  GPU time, which a client cannot tell apart
    grade_wait    waiting for a free grader, when their number is limited
    tool          the model's check_solution call runs
    verify        the final tests run, including the grader's sandbox
    cleanup       the tool's sandbox is removed
"""

import asyncio
import contextlib
import dataclasses
import itertools
import json
import time

from looper_cookbook.environments.base import Environment, refusal
from looper_cookbook.verifiers.base import Verifier

from step_trace.lazy import LazyEnvironment

# The session's heartbeats share the connections these calls use. Asking about 2,000 requests at
# once starved them, and the session expired.
USAGE_CALLS = 32


class Recorder:
    """Holds one rollout's spans, attempts and token counts.

    `graders` limits how many sandboxes run tests at once.
    """

    def __init__(self, graders=None):
        self.spans = []
        self.attempts = []
        self.vm = []
        self.operations = []
        self.tokens = {}
        self.lags = []
        self.graded = {}  # kept in memory only, for grading again
        self.attempt_of = {}
        self.gate = asyncio.Semaphore(graders) if graders else None
        self._ids = itertools.count()
        self._zero = time.monotonic()

    def now(self):
        return time.monotonic() - self._zero

    def add(self, attempt, stage, start, end):
        self.spans.append(dict(attempt=attempt, stage=stage, start=start, end=end))

    @contextlib.contextmanager
    def span(self, attempt, stage):
        start = self.now()
        try:
            yield
        finally:
            self.add(attempt, stage, start, self.now())

    @contextlib.asynccontextmanager
    async def turn(self, attempt):
        """Holds a grader for this attempt."""
        if self.gate is None:
            yield
            return
        with self.span(attempt, "grade_wait"):
            await self.gate.acquire()
        try:
            yield
        finally:
            self.gate.release()

    async def usage(self):
        """Reads what each request was billed for. One call a request, so do it after the rollout.

        A count that can't be read is reported as unread. It does not stop the run.
        """
        slots = asyncio.Semaphore(USAGE_CALLS)

        async def ask(operation):
            async with slots:
                return await operation.usage()

        asked = [ask(op) for op in self.operations if hasattr(op, "usage")]
        answers = await asyncio.gather(*asked, return_exceptions=True)
        read = [u for u in answers if u is not None and not isinstance(u, BaseException)]
        self.tokens = dict(
            prompt=sum(u.num_prompt_tokens for u in read),
            generated=sum(u.num_generated_tokens for u in read),
            cached=sum(u.num_cached_tokens for u in read),
            requests=len(read),
            unread=len(self.operations) - len(read),
        )

    def trace(self, **about):
        return dict(
            about=about,
            attempts=self.attempts,
            spans=self.spans,
            vm=self.vm,
            tokens=self.tokens,
        )

    def save(self, path, **about):
        with open(path, "w") as f:
            json.dump(self.trace(**about), f)


@contextlib.asynccontextmanager
async def lagging(recorder, every=0.05):
    """Records how late the event loop wakes a sleeper.

    A stage shorter than this lag was not really timed.
    """

    async def probe():
        while True:
            due = time.monotonic() + every
            await asyncio.sleep(every)
            recorder.lags.append(time.monotonic() - due)

    task = asyncio.create_task(probe())
    try:
        yield
    finally:
        task.cancel()


class Traced:
    """A task whose attempts are timed. Takes the place of its AgentSession.Config in a batch."""

    def __init__(self, task, recorder, name):
        self.task = task
        self.recorder = recorder
        self.name = name

    async def build(self, runtime):
        recorder = self.recorder
        attempt = next(recorder._ids)
        began = recorder.now()
        environment = self.task.environment
        if environment is not None:
            environment = _EnvironmentConfig(environment, recorder, attempt)
        task = dataclasses.replace(
            self.task,
            environment=environment,
            verifier=_VerifierConfig(self.task.verifier, recorder, attempt),
        )
        return _Session(await task.build(runtime), recorder, attempt, self.name, began)


class _Session:
    def __init__(self, inner, recorder, attempt, name, began):
        self.inner = inner
        self.recorder = recorder
        self.attempt = attempt
        self.name = name
        self.began = began

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def run(self, client):
        episode = await self.inner.run(_Sampler(client, self.recorder, self.attempt))
        self.recorder.attempt_of[id(episode)] = self.attempt
        self.recorder.attempts.append(
            dict(
                attempt=self.attempt,
                task=self.name,
                start=self.began,
                reward=episode.reward,
                stop=str(episode.stop_reason.value),
                turn_tokens=[len(turn.sequence.token_ids) for turn in episode.turns],
            )
        )
        return episode

    async def close(self):
        with self.recorder.span(self.attempt, "cleanup"):
            await self.inner.close()


class _Sampler:
    """Times submit and sample from the same start, because sample() returns on acceptance."""

    def __init__(self, inner, recorder, attempt):
        self.inner = inner
        self.recorder = recorder
        self.attempt = attempt

    async def sample(self, *args, **kwargs):
        start = self.recorder.now()
        operation = await self.inner.sample(*args, **kwargs)
        self.recorder.add(self.attempt, "submit", start, self.recorder.now())
        return _Operation(operation, self.recorder, self.attempt, start)


class _Operation:
    def __init__(self, inner, recorder, attempt, start):
        self.inner = inner
        self.recorder = recorder
        self.attempt = attempt
        self.start = start

    async def result(self, *args, **kwargs):
        try:
            return await self.inner.result(*args, **kwargs)
        finally:
            self.recorder.add(self.attempt, "sample", self.start, self.recorder.now())
            self.recorder.operations.append(self.inner)


@dataclasses.dataclass(frozen=True)
class _EnvironmentConfig:
    inner: object
    recorder: Recorder
    attempt: int

    async def build(self):
        with self.recorder.span(self.attempt, "environment"):
            return _Environment(await self.inner.build(), self.recorder, self.attempt)


class _Environment(Environment):
    def __init__(self, inner, recorder, attempt):
        self.inner = inner
        self.recorder = recorder
        self.attempt = attempt

    @property
    def tools(self):
        return self.inner.tools

    @property
    def sandbox(self):
        return self.inner.sandbox

    async def execute(self, action):
        return await self.inner.execute(action)

    async def step(self, action):
        # A lazy sandbox starts before the attempt queues for a grader, so the start neither
        # holds a grader nor counts as tool time.
        waiting_to_start = isinstance(self.inner, LazyEnvironment) and self.inner.inner is None
        if waiting_to_start and refusal(action, self.tools) is None:
            with self.recorder.span(self.attempt, "environment"):
                await self.inner.start()
        async with self.recorder.turn(self.attempt):
            with self.recorder.span(self.attempt, "tool"):
                return await self.inner.step(action)

    async def close(self):
        await self.inner.close()


@dataclasses.dataclass(frozen=True)
class _VerifierConfig:
    inner: object
    recorder: Recorder
    attempt: int

    async def build(self):
        return _Verifier(await self.inner.build(), self.recorder, self.attempt, self.inner)


class _Verifier(Verifier):
    def __init__(self, inner, recorder, attempt, config):
        self.inner = inner
        self.recorder = recorder
        self.attempt = attempt
        self.config = config

    async def verify(self, messages, environment):
        if isinstance(environment, _Environment):
            environment = environment.inner
        async with self.recorder.turn(self.attempt):
            with self.recorder.span(self.attempt, "verify"):
                score = await self.inner.verify(messages, environment)
        answered = bool(score.metrics.get("answered", 1.0))
        self.recorder.graded[self.attempt] = (self.config, list(messages), answered)
        return score
