"""A stand-in for the hosted sampler with the limits the load tests look for."""

import asyncio
import types


class LimitedSampler:
    """Every HTTP call holds a connection, and requests are accepted one at a time.

    Submitting is quick. Waiting for an answer holds a connection until the answer is ready.
    `speed` divides every delay.
    """

    def __init__(self, speed=1):
        self.speed = speed
        self.arm = "shipped"
        self.connections = dict(shipped=asyncio.Semaphore(100), wide=asyncio.Semaphore(1024))
        self.admission = asyncio.Lock()

    async def status(self):
        async with self.connections[self.arm]:
            await asyncio.sleep(0.01 / self.speed)

    async def sample(self, prompt, params, n):
        async with self.connections[self.arm]:
            async with self.admission:
                await asyncio.sleep(0.005 / self.speed)
        generating_s = params / 1536 / self.speed  # 2,048 tokens take 1.3 s
        return Generation(self, len(prompt), params, n, generating_s)


class Generation:
    def __init__(self, sampler, prompt_tokens, answer_tokens, n, seconds):
        self.sampler = sampler
        self.prompt_tokens = prompt_tokens
        self.answer_tokens = answer_tokens
        self.n = n
        self.ready = asyncio.get_running_loop().time() + seconds

    async def result(self, timeout_s):
        async with self.sampler.connections[self.sampler.arm]:
            await asyncio.sleep(max(0, self.ready - asyncio.get_running_loop().time()))
        sequences = [types.SimpleNamespace(token_ids=[id(self), i]) for i in range(self.n)]
        return types.SimpleNamespace(sequences=sequences)

    async def usage(self):
        return types.SimpleNamespace(
            num_prompt_tokens=self.prompt_tokens,
            num_generated_tokens=self.n * self.answer_tokens,
            num_cached_tokens=0,
        )
