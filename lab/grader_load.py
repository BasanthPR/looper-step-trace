"""How many graders can share this machine before right answers start to fail?

Grades copies of one right program that needs CPU_S seconds of CPU, and one wrong one, through the
cookbook's own verifier at rising concurrency, with the canary beside them.

    uv run python -m lab.grader_load    free: needs Docker, not Looper
"""

import asyncio
import time
from pathlib import Path

from looper_cookbook.environments.coding import CodeTest
from looper_cookbook.verifiers.code_tests import CodeTestsVerifier

from lab.common import docker_sandbox
from step_trace.canary import PROGRAM, meter, timed

CPU_S = 2.0
LIMIT_S = 6.0
LEVELS = (8, 16, 24, 32, 48)
BURN = PROGRAM.format(cpu_s=CPU_S)
RIGHT = BURN + "print(int(input()) ** 2)"
WRONG = BURN + "print(int(input()) * 2)"


def reply(code):
    return [dict(role="assistant", content=f"```python\n{code}\n```")]


async def main():
    from train import write_csv

    sandbox = docker_sandbox()
    grader = await CodeTestsVerifier.Config(
        sandbox=sandbox, tests=[CodeTest(input="3\n", output="9")], timeout_s=LIMIT_S
    ).build()
    idle = sorted([await timed(sandbox) for _ in range(3)])[1]
    rows = []
    # Up and then down, so a drift favours no level.
    for round_number, levels in enumerate((LEVELS, LEVELS[::-1]), 1):
        for n in levels:
            programs = [WRONG] + [RIGHT] * (n - 1)
            began = time.monotonic()
            async with meter(sandbox, pause_s=0.5) as readings:
                scores = await asyncio.gather(
                    *(grader.verify(reply(program), None) for program in programs)
                )
            wrong, *right = [score.reward for score in scores]
            rows.append(
                dict(
                    round=round_number,
                    graders=n,
                    right_answers=n - 1,
                    failed_right=sum(reward == 0 for reward in right),
                    passed_wrong=int(wrong == 1),
                    wall_s=round(time.monotonic() - began, 1),
                    canary_slowdown=round(max(readings) / idle, 2),
                )
            )
            print(rows[-1], flush=True)
    write_csv(Path("results/grader_load.csv"), rows)
    print(f"canary on an idle machine: {idle:.2f} s")


if __name__ == "__main__":
    asyncio.run(main())
