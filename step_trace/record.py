"""Times every stage of every attempt in a Looper cookbook rollout, without changing the recipe's logic.

Wrap a batch's tasks in Traced and pass them to the cookbook's own rollout(). Spans use a monotonic clock, stay in
memory, and are written once at the end, so recording does not hold up the event loop that sends Looper's heartbeat.

Stages: grade_wait (for a free grader, when their number is limited), environment (the tool's sandbox starts), submit (the request is accepted), sample (from the request until its
result is back, so it covers queueing, network and GPU time, which a client cannot tell apart), tool, verify (starting
the grader's sandbox, its tests and its removal), cleanup (the tool's sandbox is removed).

A sampler that can look inside itself may add queue, prefill and decode spans: its operation carries them as `server_spans`,
on this machine's monotonic clock. Looper reports token counts instead, prefix-cache hits included; call usage() for them.
"""
import asyncio, contextlib, dataclasses, itertools, json, time
from contextlib import contextmanager
from looper_cookbook.environments.base import Environment, refusal
from step_trace.lazy import LazyEnvironment
from looper_cookbook.verifiers.base import Verifier

class Recorder:
    def __init__(self, graders=None):
        self.spans, self.attempts, self.vm, self.operations, self.tokens = [], [], [], [], {}
        self.gate = asyncio.Semaphore(graders) if graders else None   # how many sandboxes may run tests at once
        self.lags = []
        self.graded, self.attempt_of = {}, {}   # kept in memory only, to grade again
        self._ids, self._zero = itertools.count(), time.monotonic()
    def now(self): return time.monotonic() - self._zero
    def add(self, attempt, stage, start, end): self.spans.append(dict(attempt=attempt, stage=stage, start=start, end=end))
    @contextmanager
    def span(self, attempt, stage):
        start = self.now()
        try: yield
        finally: self.add(attempt, stage, start, self.now())
    @contextlib.asynccontextmanager
    async def turn(self, attempt):
        """A free grader for this attempt's tests."""
        if self.gate is None: yield; return
        with self.span(attempt, "grade_wait"): await self.gate.acquire()
        try: yield
        finally: self.gate.release()
    async def usage(self):
        """Asks the sampler what each request cost. One small call a request, so make it after the rollout, not during it."""
        read = await asyncio.gather(*(op.usage() for op in self.operations if hasattr(op, "usage")), return_exceptions=True)
        read = [u for u in read if u is not None and not isinstance(u, BaseException)]   # a lost count must not stop a run
        self.tokens = dict(prompt=sum(u.num_prompt_tokens for u in read), generated=sum(u.num_generated_tokens for u in read), cached=sum(u.num_cached_tokens for u in read), requests=len(read), unread=len(self.operations) - len(read))
    def trace(self, **about): return dict(about=about, attempts=self.attempts, spans=self.spans, vm=self.vm, tokens=self.tokens)
    def save(self, path, **about):
        with open(path, "w") as f: json.dump(self.trace(**about), f)

@contextlib.asynccontextmanager
async def lagging(recorder, every=0.05):
    """How late the event loop wakes a sleeper: a stage shorter than this lag was not really timed. Added to recorder.lags."""
    async def probe():
        while True:
            due = time.monotonic() + every; await asyncio.sleep(every); recorder.lags.append(time.monotonic() - due)
    task = asyncio.create_task(probe())
    try: yield
    finally: task.cancel()

class Traced:
    """A task whose attempts are timed. Takes the place of its AgentSession.Config in a batch."""
    def __init__(self, task, recorder, name): self.task, self.recorder, self.name = task, recorder, name
    async def build(self, runtime):
        r, me = self.recorder, next(self.recorder._ids); began = r.now()
        environment = _EnvironmentConfig(self.task.environment, r, me) if self.task.environment is not None else None
        task = dataclasses.replace(self.task, environment=environment, verifier=_VerifierConfig(self.task.verifier, r, me))
        return _Session(await task.build(runtime), r, me, self.name, began)

class _Session:
    def __init__(self, inner, recorder, me, name, began): self.inner, self.r, self.me, self.name, self.began = inner, recorder, me, name, began
    async def __aenter__(self): return self
    async def __aexit__(self, *_): await self.close()
    async def run(self, client):
        episode = await self.inner.run(_Sampler(client, self.r, self.me))
        self.r.attempt_of[id(episode)] = self.me
        self.r.attempts.append(dict(attempt=self.me, task=self.name, start=self.began, reward=episode.reward, stop=str(episode.stop_reason.value),
                                    turn_tokens=[len(t.sequence.token_ids) for t in episode.turns]))
        return episode
    async def close(self):
        with self.r.span(self.me, "cleanup"): await self.inner.close()

class _Sampler:
    """sample() returns once a request is accepted, and its result comes later, so both are timed from the same start."""
    def __init__(self, inner, recorder, me): self.inner, self.r, self.me = inner, recorder, me
    async def sample(self, *args, **kwargs):
        start = self.r.now(); operation = await self.inner.sample(*args, **kwargs); self.r.add(self.me, "submit", start, self.r.now())
        return _Operation(operation, self.r, self.me, start)

class _Operation:
    def __init__(self, inner, recorder, me, start): self.inner, self.r, self.me, self.start = inner, recorder, me, start
    async def result(self, *args, **kwargs):
        try: return await self.inner.result(*args, **kwargs)
        finally:
            self.r.add(self.me, "sample", self.start, self.r.now()); self.r.operations.append(self.inner)
            for stage, start, end in getattr(self.inner, "server_spans", ()): self.r.add(self.me, stage, start - self.r._zero, end - self.r._zero)

@dataclasses.dataclass(frozen=True)
class _EnvironmentConfig:
    inner: object; recorder: Recorder; me: int
    async def build(self):
        with self.recorder.span(self.me, "environment"): return _Environment(await self.inner.build(), self.recorder, self.me)

class _Environment(Environment):
    def __init__(self, inner, recorder, me): self.inner, self.r, self.me = inner, recorder, me
    @property
    def tools(self): return self.inner.tools
    @property
    def sandbox(self): return self.inner.sandbox
    async def execute(self, action): return await self.inner.execute(action)
    async def step(self, action):
        if isinstance(self.inner, LazyEnvironment) and self.inner.inner is None and refusal(action, self.tools) is None:
            with self.r.span(self.me, "environment"): await self.inner.start()      # a start, so it neither holds a grader nor counts as tool time
        async with self.r.turn(self.me):
            with self.r.span(self.me, "tool"): return await self.inner.step(action)
    async def close(self): await self.inner.close()

@dataclasses.dataclass(frozen=True)
class _VerifierConfig:
    inner: object; recorder: Recorder; me: int
    async def build(self): return _Verifier(await self.inner.build(), self.recorder, self.me, self.inner)

class _Verifier(Verifier):
    def __init__(self, inner, recorder, me, config): self.inner, self.r, self.me, self.config = inner, recorder, me, config
    async def verify(self, messages, environment):
        environment = environment.inner if isinstance(environment, _Environment) else environment
        async with self.r.turn(self.me):
            with self.r.span(self.me, "verify"): score = await self.inner.verify(messages, environment)
        self.r.graded[self.me] = (self.config, list(messages), bool(score.metrics.get("answered", 1.0)))
        return score
