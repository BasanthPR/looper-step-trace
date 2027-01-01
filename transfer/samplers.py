"""A sampler that survives Looper dropping it."""

import asyncio


class Reopening:
    """A sampler started at the first request, and started again if Looper has dropped it.

    A judge's sampler opened while the training recipe was still starting was gone by its first
    request, and the 2048 test lost one about a minute into a run.
    """

    def __init__(self, open_one):
        self.open_one = open_one
        self.sampler = None
        self.lock = asyncio.Lock()
        self.opened = 0

    async def current(self, dropped=None):
        async with self.lock:
            if self.sampler is None or self.sampler is dropped:
                self.sampler = await self.open_one()
                self.opened += 1
            return self.sampler

    async def sample(self, prompt, params):
        from looper_sdk.errors import NotFound

        sampler = await self.current()
        try:
            return await sampler.sample(prompt, params=params)
        except NotFound:
            return await (await self.current(dropped=sampler)).sample(prompt, params=params)

    async def stop(self):
        if self.sampler is not None:
            await self.sampler.stop()
