"""The __future__ fix, running real programs (written here) with the cookbook's own verifier."""

import sys
import unittest

from looper_cookbook.environments.coding import CodeTest
from looper_cookbook.recipes.code_rl import tasks
from looper_cookbook.sandboxes.local import LocalSandbox
from looper_cookbook.verifiers.code_tests import CodeTestsVerifier

from step_trace.future import Hoisting, hoist, needs_hoisting

PLUS_ONE = """from __future__ import annotations

def f(x: int) -> int:
    return x + 1

print(f(int(input())))
"""


def said(code):
    return [
        dict(role="user", content="add one"),
        dict(role="assistant", content=f"Here.\n```python\n{code}```"),
    ]


class FutureTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.recipe = CodeTestsVerifier.Config(
            tests=(CodeTest(input="1\n", output="2\n"),),
            sandbox=LocalSandbox.Config(),
            timeout_s=20.0,
            python=sys.executable,
            prelude=tasks.LIVE_CODE_BENCH_IMPORTS,
        )

    async def score(self, config, code):
        verifier = await config.build()
        return (await verifier.verify(said(code), None)).reward

    def test_moves_only_the_future_lines_to_the_top(self):
        program = "from __future__ import annotations\nimport os\n  # from __future__ import x\n"
        prelude, code = hoist("import math\n", program)
        self.assertEqual(prelude, "from __future__ import annotations\nimport math\n")
        self.assertEqual(code, "import os\n  # from __future__ import x\n")

    def test_a_future_import_inside_a_string_is_left_alone(self):
        self.assertIsNone(needs_hoisting(said("print('from __future__ import annotations')\n")))

    async def test_the_recipe_fails_a_right_program_and_the_fix_does_not(self):
        fixed = Hoisting.Config(inner=self.recipe)
        self.assertEqual(await self.score(self.recipe, PLUS_ONE), 0.0)
        self.assertEqual(await self.score(fixed, PLUS_ONE), 1.0)

    async def test_the_fix_changes_nothing_else(self):
        fixed = Hoisting.Config(inner=self.recipe)
        self.assertEqual(await self.score(fixed, PLUS_ONE.replace("x + 1", "x + 2")), 0.0)
        self.assertEqual(await self.score(fixed, "print(int(input()) + 1)\n"), 1.0)


if __name__ == "__main__":
    unittest.main()
