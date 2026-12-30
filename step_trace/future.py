"""The recipe writes its imports before every program, so one that starts `from __future__ import ...` is a syntax
error and scores 0 however right it is (the Code RL docs list this under "What is not here yet"). This verifier moves
those lines above the recipe's imports, then grades as the recipe's own verifier does. The model's check_solution tool
is left as it is."""
import dataclasses, re

from looper_cookbook.verifiers.base import Score, Verifier
from looper_cookbook.verifiers.code_tests import last_code_block

FUTURE = re.compile(r"^from[ \t]+__future__[ \t]+import[ \t]+[^\n(]+(?:\n|$)", re.M)


def hoist(prelude, code):
    """The prelude and program with the program's __future__ lines moved to the very top."""
    lines = dict.fromkeys(line.rstrip("\n") + "\n" for line in FUTURE.findall(code))
    return "".join(lines) + prelude, FUTURE.sub("", code)


def reply(messages):
    """The index of the model's last message."""
    return max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)


def needs_hoisting(messages):
    at = reply(messages)
    content = messages[at]["content"] if at is not None else None
    code = last_code_block(content) if isinstance(content, str) else None
    return code if code is not None and FUTURE.search(code) else None


class Hoisting(Verifier):
    @dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
    class Config:
        inner: object      # the recipe's CodeTestsVerifier.Config

        async def build(self):
            return Hoisting(self.inner)

    def __init__(self, inner):
        self.inner = inner

    async def verify(self, messages, environment):
        config, code = self.inner, needs_hoisting(messages)
        if code is not None:
            prelude, code = hoist(config.prelude, code)
            config, at = dataclasses.replace(config, prelude=prelude), reply(messages)
            messages = [*messages[:at], {**messages[at], "content": f"```python\n{code}\n```"}, *messages[at + 1:]]
        score: Score = await (await config.build()).verify(messages, environment)
        return score
