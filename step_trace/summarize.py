"""What held up a recorded rollout, and what it produced.

    python -m step_trace.summarize TRACE [TRACE ...]

Stage times of different attempts overlap, so they are never added up and called step time.
"""

import json
import sys
from collections import defaultdict

STAGES = ("environment", "sample", "tool", "grade_wait", "verify", "cleanup")

# Dollars per million tokens for Qwen3.5-9B, from Looper's Billing page (results/prices.md).
PRICE = dict(prompt=0.15, cached=0.03, generated=0.41)


def quantile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None


def duration(span):
    return span["end"] - span["start"]


def cut_off(attempt):
    return attempt["stop"] in ("max_turn_tokens", "max_episode_tokens")


def peak(spans):
    """The most spans open at once. One ending as another starts is not an overlap."""
    changes = [(s["start"], 1) for s in spans] + [(s["end"], -1) for s in spans]
    open_now = most = 0
    for _, change in sorted(changes):
        open_now += change
        most = max(most, open_now)
    return most


def cost(used):
    """Dollars a rollout's sampling cost, or None if the token counts were not read."""
    if not used.get("requests"):
        return None
    return (
        PRICE["prompt"] * (used["prompt"] - used["cached"])
        + PRICE["cached"] * used["cached"]
        + PRICE["generated"] * used["generated"]
    ) / 1e6


def timing(attempts, spans):
    """When the rollout ended, which attempt it waited for, and what that attempt was doing."""
    begin = min(a["start"] for a in attempts)
    own = defaultdict(lambda: dict.fromkeys(STAGES, 0.0))
    end = defaultdict(float)
    for span in spans:
        attempt = span["attempt"]
        end[attempt] = max(end[attempt], span["end"])
        if span["stage"] in STAGES:
            own[attempt][span["stage"]] += duration(span)
    last = max(end, key=end.get)
    total = end[last] - begin

    # The rollout's time if one stage took none in any attempt and nothing else changed. This is
    # a rough bound, because real stages share a machine.
    saved = {stage: total - (max(end[a] - own[a][stage] for a in end) - begin) for stage in STAGES}

    samples = [s for s in spans if s["stage"] == "sample"]
    first_request = {}
    for s in samples:
        first_request[s["attempt"]] = min(s["start"], first_request.get(s["attempt"], s["start"]))
    longest = max(attempts, key=lambda a: sum(a["turn_tokens"]))["attempt"]
    return dict(
        rollout_s=total,
        last_first_request_s=max(first_request.values()) - begin,
        wait_after_last_sample_s=end[last] - max(s["end"] for s in samples),
        last_attempt=last,
        last_attempt_stages={k: round(v, 3) for k, v in own[last].items()},
        last_is_longest_answer=last == longest,
        saved_if_instant_s={k: round(v, 3) for k, v in saved.items()},
    )


def summary(trace, limits=(1024, 2048)):
    attempts, spans = trace["attempts"], trace["spans"]
    times = timing(attempts, spans)
    total = times["rollout_s"]
    minutes = total / 60

    samples = [s for s in spans if s["stage"] == "sample"]
    submits = [s for s in spans if s["stage"] == "submit"]
    generated = sum(sum(a["turn_tokens"]) for a in attempts)
    right = [a for a in attempts if a["reward"] == 1.0]

    rewards = defaultdict(list)
    for a in attempts:
        rewards[a["task"]].append(a["reward"])
    mixed = {task for task, scores in rewards.items() if len(set(scores)) > 1}

    used = trace.get("tokens") or {}
    dollars = cost(used)
    readings = trace.get("vm", ())
    return dict(
        attempts=len(attempts),
        problems=len(rewards),
        **times,
        request_p50_s=quantile(map(duration, samples), 0.5),
        request_p95_s=quantile(map(duration, samples), 0.95),
        accept_p95_s=quantile(map(duration, submits), 0.95),
        peak_in_flight=peak(samples),
        generated_per_s=generated / total,
        sampling_usd=dollars,
        usd_per_mixed_group=dollars / len(mixed) if dollars is not None and mixed else None,
        # These train as wrong answers although they were never finished.
        cut_off_scored_wrong=sum(cut_off(a) and a["task"] in mixed for a in attempts),
        correct=len(right),
        solved=sum(max(scores) == 1.0 for scores in rewards.values()),
        mixed_groups=len(mixed),
        correct_per_min=len(right) / minutes,
        mixed_groups_per_min=len(mixed) / minutes,
        truncated=sum(map(cut_off, attempts)),
        used_tool=len({s["attempt"] for s in spans if s["stage"] == "tool"}),
        tokens=generated,
        cached_prompt_share=used["cached"] / used["prompt"] if used.get("prompt") else None,
        correct_exposed={n: sum(max(a["turn_tokens"]) > n for a in right) for n in limits},
        vm_cpu_peak=max((r["cpu"] for r in readings), default=None),
        vm_free_mb_low=min((r["free_mb"] for r in readings), default=None),
    )


def main(paths):
    summaries = []
    for path in paths:
        with open(path) as f:
            summaries.append(summary(json.load(f)))
    for key in summaries[0]:
        values = [s[key] for s in summaries]
        shown = [f"{v:.2f}" if isinstance(v, float) else v for v in values]
        print(f"{key:26}", *shown, sep="  ")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
