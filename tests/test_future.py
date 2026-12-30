"""The __future__ fix, running real programs (these ones, written here) with the cookbook's own verifier."""
import sys, unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from looper_cookbook.environments.coding import CodeTest
from looper_cookbook.recipes.code_rl import tasks
from looper_cookbook.sandboxes.local import LocalSandbox
from looper_cookbook.verifiers.code_tests import CodeTestsVerifier
from step_trace.future import Hoisting, hoist, needs_hoisting

PLUS_ONE = "from __future__ import annotations\n\ndef f(x: int) -> int:\n    return x + 1\n\nprint(f(int(input())))\n"


def said(code):
    return [dict(role="user", content="add one"), dict(role="assistant", content=f"Here.\n```python\n{code}```")]


def verifier(prelude=tasks.LIVE_CODE_BENCH_IMPORTS):
    return CodeTestsVerifier.Config(tests=(CodeTest(input="1\n", output="2\n"),), sandbox=LocalSandbox.Config(), timeout_s=20.0,
                                    python=sys.executable, prelude=prelude)


class Future(unittest.IsolatedAsyncioTestCase):
    def test_moves_only_the_future_lines_to_the_top(self):
        prelude, code = hoist("import math\n", "from __future__ import annotations\nimport os\n  # from __future__ import x\n")
        self.assertTrue(prelude.startswith("from __future__ import annotations\nimport math\n"))
        self.assertEqual(code, "import os\n  # from __future__ import x\n")
        self.assertIsNone(needs_hoisting(said("print('from __future__ import annotations')\n")))

    async def score(self, config, code):
        return (await (await config.build()).verify(said(code), None)).reward

    async def test_a_right_program_stops_scoring_zero_and_a_wrong_one_does_not_start_scoring(self):
        ours = Hoisting.Config(inner=verifier())
        self.assertEqual(await self.score(verifier(), PLUS_ONE), 0.0)            # the recipe's verifier, as shipped
        self.assertEqual(await self.score(ours, PLUS_ONE), 1.0)
        self.assertEqual(await self.score(ours, PLUS_ONE.replace("x + 1", "x + 2")), 0.0)
        self.assertEqual(await self.score(ours, "print(int(input()) + 1)\n"), 1.0)


if __name__ == "__main__":
    unittest.main()
