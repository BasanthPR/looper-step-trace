"""How many graders can share this machine before right answers start to fail? Free: Docker only, no Looper.

Grades copies of one right program, which needs CPU_S seconds of CPU, and one wrong one, through the cookbook's own
verifier at rising concurrency, with the canary beside them. Usage: python -m lab.grader_load
"""
import asyncio, csv, time
from pathlib import Path

from looper_cookbook.environments.coding import CodeTest
from looper_cookbook.sandboxes.docker import DockerSandbox
from looper_cookbook.verifiers.code_tests import CodeTestsVerifier
from step_trace.canary import meter, timed

CPU_S, LIMIT_S, LEVELS = 2.0, 6.0, (8, 16, 24, 32, 48)
BURN = f"import time\nend = time.process_time() + {CPU_S}\nwhile time.process_time() < end: pass\n"
RIGHT, WRONG = BURN + "print(int(input()) ** 2)", BURN + "print(int(input()) * 2)"


def reply(code):
    return [dict(role="assistant", content=f"```python\n{code}\n```")]


async def main():
    sandbox = DockerSandbox.Config(image="python:3.12-slim", memory_mb=1024, cpus=1.0)
    grader = await CodeTestsVerifier.Config(sandbox=sandbox, tests=[CodeTest(input="3\n", output="9")], timeout_s=LIMIT_S).build()
    idle = sorted([await timed(sandbox) for _ in range(3)])[1]
    rows, out = [], Path("results") / "grader_load.csv"
    for round_, levels in enumerate((LEVELS, LEVELS[::-1]), 1):   # up then down, so a drift favours no level
        for n in levels:
            began = time.monotonic()
            async with meter(sandbox, pause_s=0.5) as readings:
                scores = await asyncio.gather(*(grader.verify(reply(WRONG if i == 0 else RIGHT), None) for i in range(n)))
            rows.append(dict(round=round_, graders=n, right_answers=n - 1, failed_right=sum(s.reward == 0 for s in scores[1:]),
                             passed_wrong=int(scores[0].reward == 1), wall_s=round(time.monotonic() - began, 1),
                             canary_slowdown=round(max(readings) / idle, 2)))
            print(rows[-1], flush=True)
    with open(out, "w", newline="") as f: w = csv.DictWriter(f, rows[0]); w.writeheader(); w.writerows(rows)
    print(f"canary on an idle machine: {idle:.2f} s")


if __name__ == "__main__":
    asyncio.run(main())
