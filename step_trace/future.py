"""Grades programs that start with `from __future__ import ...` fairly.

The recipe puts its own imports above every program, which turns a __future__ import into a syntax
error, so the program scores 0 even when it is right. The Code RL docs list this as a known gap.
This verifier moves those lines above the recipe's imports and then grades as the recipe does. The
model's own check_solution tool is unchanged.
"""

import dataclasses
import re

from looper_cookbook.verifiers.base import Verifier
from looper_cookbook.verifiers.code_tests import last_code_block

FUTURE = re.compile(r"^from[ \t]+__future__[ \t]+import[ \t]+[^\n(]+(?:\n|$)", re.M)


def hoist(prelude, code):
    """The prelude and the program, with the program's __future__ lines moved to the very top."""
    lines = dict.fromkeys(line.rstrip("\n") + "\n" for line in FUTURE.findall(code))
    return "".join(lines) + prelude, FUTURE.sub("", code)


def last_reply(messages):
    """The index of the model's last message, or None."""
    found = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    return found[-1] if found else None


def needs_hoisting(messages):
    """The submitted program if it has a __future__ import, else None."""
    at = last_reply(messages)
    content = messages[at]["content"] if at is not None else None
    if not isinstance(content, str):
        return None
    code = last_code_block(content)
    return code if code is not None and FUTURE.search(code) else None


class Hoisting(Verifier):
    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        inner: object  # the recipe's CodeTestsVerifier.Config

        async def build(self):
            return Hoisting(self.inner)

    def __init__(self, inner):
        self.inner = inner

    async def verify(self, messages, environment):
        config = self.inner
        code = needs_hoisting(messages)
        if code is not None:
            prelude, code = hoist(config.prelude, code)
            config = dataclasses.replace(config, prelude=prelude)
            at = last_reply(messages)
            fixed = {**messages[at], "content": f"```python\n{code}\n```"}
            messages = [*messages[:at], fixed, *messages[at + 1 :]]
        verifier = await config.build()
        return await verifier.verify(messages, environment)
