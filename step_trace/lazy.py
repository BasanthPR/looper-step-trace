"""An environment that starts its sandbox at the model's first tool call, not before its first turn.

The recipe starts every attempt's sandbox before it asks the model for anything. An attempt that never calls the tool
then waits for a container it does not use. The tool list must be known up front, since the prompt shows it.
"""
import dataclasses
from looper_cookbook.environments.base import Environment

class LazyEnvironment(Environment):
    @dataclasses.dataclass(frozen=True)
    class Config:
        inner: object
        tools: tuple
        async def build(self): return LazyEnvironment(self.inner, self.tools)
    def __init__(self, config, tools): self._config, self._tools, self.inner = config, tools, None
    @property
    def tools(self): return self._tools
    @property
    def sandbox(self): return self.inner.sandbox if self.inner else None
    async def start(self):
        """Starts the sandbox if it is not running. The tracer calls this first, so that a start is timed as a start."""
        if self.inner is None: self.inner = await self._config.build()
    async def execute(self, action):
        await self.start()
        return await self.inner.execute(action)
    async def close(self):
        if self.inner is not None: await self.inner.close()
