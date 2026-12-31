"""What each training step waited for, and two small models of its time, from the traces a run saved.

    python -m step_trace.waits results/long_run        free; writes waits.md and waits.json beside the traces
"""
import json, statistics as st, sys
from collections import defaultdict
from pathlib import Path

GRADING = ("grade_wait", "tool", "verify")     # one queue for one set of CPUs, so they are counted together


def step(trace):
    """One step: when attempts finished, what the last one spent its time on, and how long training took."""
    stages, ends = defaultdict(lambda: defaultdict(float)), defaultdict(float)
    for s in trace["spans"]:
        if s["stage"] == "cleanup": continue
        stages[s["attempt"]][s["stage"]] += s["end"] - s["start"]; ends[s["attempt"]] = max(ends[s["attempt"]], s["end"])
    last, attempts = max(ends, key=ends.get), trace["attempts"]
    tokens, groups = [sum(a["turn_tokens"]) for a in attempts], defaultdict(list)
    for a in attempts: groups[a["task"]].append(a)
    flat = sum(sum(a["turn_tokens"]) for g in groups.values() if len({a["reward"] for a in g}) == 1 for a in g)
    return dict(step=trace["about"]["step"], rollout=ends[last], median=st.median(ends.values()), train=trace["about"]["train_and_publish_s"],
                last_sampling=stages[last]["sample"], last_grading=sum(stages[last][k] for k in GRADING), on_demand=trace["about"].get("on_demand"),
                tokens=sum(tokens), longest=max(tokens), flat_tokens=flat, attempts=len(attempts), right=sum(a["reward"] == 1 for a in attempts),
                used_tool=len({s["attempt"] for s in trace["spans"] if s["stage"] == "tool"}), out_of_turns=sum(a["stop"] == "max_turns" for a in attempts),
                cut_off=sum(a["stop"] in ("max_turn_tokens", "max_episode_tokens") for a in attempts))


def line(xs, ys):
    """Least squares: the intercept and the slope."""
    mx, my = st.mean(xs), st.mean(ys); slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - slope * mx, slope


def forecast(steps, x, y, fit_on):
    """Fits y on x over the first fit_on steps and scores it on the steps after them. Step 1 is left out: it pays a start-up cost."""
    seen, new = [s for s in steps if 1 < s["step"] <= fit_on], [s for s in steps if s["step"] > fit_on]
    a, b = line([s[x] for s in seen], [s[y] for s in seen]); off = [(a + b * s[x] - s[y]) / s[y] for s in new]
    return dict(fixed_s=round(a, 2), per_token_s=b, fitted_on=f"2-{fit_on}", tested_on=f"{fit_on + 1}-{steps[-1]['step']}",
                median_error=round(st.median(map(abs, off)), 3), bias=round(st.mean(off), 3))


def report(steps):
    warm = [s for s in steps if s["step"] > 1]; total = lambda rows, k: sum(s[k] for s in rows)
    turns = total(warm, "rollout") + total(warm, "train"); overlap = sum(max(s["rollout"], s["train"]) for s in warm)
    return dict(rollout_s=round(total(steps, "rollout"), 1), train_s=round(total(steps, "train"), 1), warm_rollout_share=round(total(warm, "rollout") / turns, 3),
                straggler_s=round(st.median(s["rollout"] - s["median"] for s in warm), 1), straggler_share=round(st.median(1 - s["median"] / s["rollout"] for s in warm), 3),
                sampling_longest=sum(s["last_sampling"] > s["last_grading"] for s in steps), overlap_bound=round(turns / overlap, 2),
                flat_token_share=round(total(steps, "flat_tokens") / total(steps, "tokens"), 3))


def table(steps, width=5):
    out = ["| Steps | Rollout | Median attempt done | Train and publish | Last attempt: sampling | Last attempt: grading, with its queue | Attempts using the tool | Out of turns | Cut off |", "|---|---|---|---|---|---|---|---|---|"]
    for i in range(0, len(steps), width):
        r = steps[i:i + width]; mean = lambda k: f"{st.mean(s[k] for s in r):.1f} s"; share = lambda k: f"{sum(s[k] for s in r)} of {sum(s['attempts'] for s in r)}"
        out.append(f"| {r[0]['step']}-{r[-1]['step']} | " + " | ".join([*map(mean, ("rollout", "median", "train", "last_sampling", "last_grading")), *map(share, ("used_tool", "out_of_turns", "cut_off"))]) + " |")
    return "\n".join(out)


def main(folder):
    folder = Path(folder); steps = [step(json.loads(p.read_text())) for p in sorted(folder.glob("step[0-9]*.json"))]
    found = dict(report=report(steps), steps=steps)
    if len(steps) >= 12:
        half = len(steps) // 2
        found |= dict(training_model=forecast(steps, "tokens", "train", half), rollout_model=forecast(steps, "longest", "rollout", half))
    (folder / "waits.json").write_text(json.dumps(found, indent=1)); (folder / "waits.md").write_text(table(steps) + "\n")
    print(table(steps)); print(json.dumps({k: v for k, v in found.items() if k != "steps"}, indent=1))


if __name__ == "__main__": main(sys.argv[1])
