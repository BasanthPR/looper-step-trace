"""Paired comparisons: the same boards or sentences, before and after."""

import random
import statistics as st


def paired(before, after, draws=10_000, seed=0):
    """The mean change and its 95% bootstrap interval over the pairs."""
    changes = [b - a for a, b in zip(before, after, strict=True)]
    rng = random.Random(seed)
    means = sorted(st.fmean(rng.choices(changes, k=len(changes))) for _ in range(draws))
    return dict(
        before=st.fmean(before),
        after=st.fmean(after),
        change=st.fmean(changes),
        interval_95=(means[int(0.025 * draws)], means[int(0.975 * draws) - 1]),
        pairs=len(changes),
    )


def verdict(result):
    low, high = result["interval_95"]
    return "up" if low > 0 else "down" if high < 0 else "not clear"
