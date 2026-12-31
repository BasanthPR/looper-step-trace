"""An optional line that tells the model its reply has a length limit.

The recipe scores a reply that reaches the limit as wrong without running it, and never says so to
the model.
"""

import dataclasses

LINE = (
    "Your reply is cut off at {limit:,} tokens, and a cut-off reply scores zero. "
    "Think briefly, then write the program."
)


def stating_limit(problem, limit):
    question = f"{problem.question}\n\n{LINE.format(limit=limit)}"
    return dataclasses.replace(problem, question=question)
