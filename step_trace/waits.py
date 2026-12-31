"""What each training step waited for, and two small models of its time.

    python -m step_trace.waits results/long_run

Reads a run's saved traces and writes waits.md and waits.json beside them. Free.
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from step_trace.summarize import cut_off, duration

# The tool, the tests and the wait for a grader share one queue for one set of CPUs.
GRADING = ("grade_wait", "tool", "verify")

COLUMNS = (
    "Steps",
    "Rollout",
    "Median attempt done",
    "Train and publish",
    "Last attempt: sampling",
    "Last attempt: grading, with its queue",
    "Attempts using the tool",
    "Out of turns",
    "Cut off",
)


def step(trace):
    """When a step's attempts finished, what the last one was doing, and the training time."""
    stages = defaultdict(lambda: defaultdict(float))
    ends = defaultdict(float)
    for span in trace["spans"]:
        if span["stage"] == "cleanup":
            continue
        stages[span["attempt"]][span["stage"]] += duration(span)
        ends[span["attempt"]] = max(ends[span["attempt"]], span["end"])
    last = max(ends, key=ends.get)

    about, attempts = trace["about"], trace["attempts"]
    tokens = [sum(a["turn_tokens"]) for a in attempts]
    rewards = defaultdict(set)
    for a in attempts:
        rewards[a["task"]].add(a["reward"])
    # GRPO learns nothing from a problem whose attempts all scored the same.
    flat_tokens = sum(n for a, n in zip(attempts, tokens) if len(rewards[a["task"]]) == 1)
    return dict(
        step=about["step"],
        rollout=ends[last],
        median=st.median(ends.values()),
        train=about["train_and_publish_s"],
        last_sampling=stages[last]["sample"],
        last_grading=sum(stages[last][k] for k in GRADING),
        on_demand=about.get("on_demand"),
        tokens=sum(tokens),
        longest=max(tokens),
        flat_tokens=flat_tokens,
        attempts=len(attempts),
        right=sum(a["reward"] == 1 for a in attempts),
        used_tool=len({s["attempt"] for s in trace["spans"] if s["stage"] == "tool"}),
        out_of_turns=sum(a["stop"] == "max_turns" for a in attempts),
        cut_off=sum(map(cut_off, attempts)),
    )


def line(xs, ys):
    """Least squares: the intercept and the slope."""
    mean_x, mean_y = st.mean(xs), st.mean(ys)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    slope /= sum((x - mean_x) ** 2 for x in xs)
    return mean_y - slope * mean_x, slope


def forecast(steps, x, y, fit_on):
    """Fits y on x over steps 2 to fit_on and scores the fit on the later steps.

    Step 1 is left out because it pays a start-up cost.
    """
    seen = [s for s in steps if 1 < s["step"] <= fit_on]
    new = [s for s in steps if s["step"] > fit_on]
    fixed, per_token = line([s[x] for s in seen], [s[y] for s in seen])
    errors = [(fixed + per_token * s[x] - s[y]) / s[y] for s in new]
    return dict(
        fixed_s=round(fixed, 2),
        per_token_s=per_token,
        fitted_on=f"2-{fit_on}",
        tested_on=f"{fit_on + 1}-{steps[-1]['step']}",
        median_error=round(st.median(map(abs, errors)), 3),
        bias=round(st.mean(errors), 3),
    )


def total(steps, key):
    return sum(s[key] for s in steps)


def report(steps):
    warm = [s for s in steps if s["step"] > 1]
    in_turns = total(warm, "rollout") + total(warm, "train")
    overlapped = sum(max(s["rollout"], s["train"]) for s in warm)
    return dict(
        rollout_s=round(total(steps, "rollout"), 1),
        train_s=round(total(steps, "train"), 1),
        warm_rollout_share=round(total(warm, "rollout") / in_turns, 3),
        straggler_s=round(st.median(s["rollout"] - s["median"] for s in warm), 1),
        straggler_share=round(st.median(1 - s["median"] / s["rollout"] for s in warm), 3),
        sampling_longest=sum(s["last_sampling"] > s["last_grading"] for s in steps),
        overlap_bound=round(in_turns / overlapped, 2),
        flat_token_share=round(total(steps, "flat_tokens") / total(steps, "tokens"), 3),
    )


def table(steps, width=5):
    rows = [f"| {' | '.join(COLUMNS)} |", "|---" * len(COLUMNS) + "|"]
    for i in range(0, len(steps), width):
        some = steps[i : i + width]
        cells = [f"{some[0]['step']}-{some[-1]['step']}"]
        for key in ("rollout", "median", "train", "last_sampling", "last_grading"):
            cells.append(f"{st.mean(s[key] for s in some):.1f} s")
        for key in ("used_tool", "out_of_turns", "cut_off"):
            cells.append(f"{total(some, key)} of {total(some, 'attempts')}")
        rows.append(f"| {' | '.join(cells)} |")
    return "\n".join(rows)


def main(folder):
    folder = Path(folder)
    traces = [json.loads(p.read_text()) for p in sorted(folder.glob("step[0-9]*.json"))]
    steps = [step(trace) for trace in traces]
    found = dict(report=report(steps), steps=steps)
    if len(steps) >= 12:
        half = len(steps) // 2
        found["training_model"] = forecast(steps, "tokens", "train", half)
        found["rollout_model"] = forecast(steps, "longest", "rollout", half)
    (folder / "waits.json").write_text(json.dumps(found, indent=1))
    (folder / "waits.md").write_text(table(steps) + "\n")
    print(table(steps))
    print(json.dumps({k: v for k, v in found.items() if k != "steps"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
