"""An environment that starts its sandbox at the model's first tool call.

The recipe starts every attempt's sandbox before it asks the model for anything, so an attempt that
never calls the tool still waits for a container.
"""

import dataclasses

from looper_cookbook.environments.base import Environment


class LazyEnvironment(Environment):
    @dataclasses.dataclass(frozen=True)
    class Config:
        inner: object
        tools: tuple  # needed before the sandbox exists, because the prompt lists them

        async def build(self):
            return LazyEnvironment(self.inner, self.tools)

    def __init__(self, config, tools):
        self._config = config
        self._tools = tools
        self.inner = None

    @property
    def tools(self):
        return self._tools

    @property
    def sandbox(self):
        return self.inner.sandbox if self.inner else None

    async def start(self):
        """Starts the sandbox if it is not running."""
        if self.inner is None:
            self.inner = await self._config.build()

    async def execute(self, action):
        await self.start()
        return await self.inner.execute(action)

    async def close(self):
        if self.inner is not None:
            await self.inner.close()
