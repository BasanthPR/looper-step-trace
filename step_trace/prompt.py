"""One optional line added to every problem: that a reply has a length limit.

The base model writes long answers (median 3,561 tokens in `results/lengths.md`) and the recipe scores a reply that hits
the limit as wrong without running it. The model is never told there is a limit.
"""
import dataclasses

LINE = "Your reply is cut off at {limit:,} tokens, and a cut-off reply scores zero. Think briefly, then write the program."


def stating_limit(problem, limit):
    return dataclasses.replace(problem, question=f"{problem.question}\n\n{LINE.format(limit=limit)}")
