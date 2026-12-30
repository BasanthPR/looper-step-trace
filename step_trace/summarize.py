"""Says what held up a recorded rollout, and what it produced. Usage: python -m step_trace.summarize TRACE [TRACE ...]

Stage times of different attempts overlap, so they are never added up and called step time.
"""
import json, sys
from collections import defaultdict
STAGES = ("environment", "sample", "tool", "grade_wait", "verify", "cleanup")
SERVER = ("queue", "prefill", "decode")   # inside "sample", when the sampler reports them

def summary(trace, limits=(1024, 2048)):
    spans, attempts = trace["spans"], {a["attempt"]: a for a in trace["attempts"]}
    begin, own, end = min(a["start"] for a in attempts.values()), defaultdict(lambda: dict.fromkeys(STAGES, 0.0)), defaultdict(float)
    for s in spans:
        end[s["attempt"]] = max(end[s["attempt"]], s["end"])
        if s["stage"] in STAGES: own[s["attempt"]][s["stage"]] += s["end"] - s["start"]
    last = max(end, key=end.get); total = end[last] - begin
    samples = [s for s in spans if s["stage"] == "sample"]; inside = {k: sum(s["end"] - s["start"] for s in spans if s["stage"] == k and s["attempt"] == last) for k in SERVER}; used = trace.get("tokens") or {}
    # If one stage took no time in any attempt and nothing else changed. A rough bound: real stages share a machine.
    instant = {k: total - (max(end[a] - own[a][k] for a in end) - begin) for k in STAGES}
    groups = defaultdict(list)
    for a in attempts.values(): groups[a["task"]].append(a["reward"])
    right = [a for a in attempts.values() if a["reward"] == 1.0]; minutes = total / 60
    mixed = sum(len(set(g)) > 1 for g in groups.values())
    longest = max(attempts.values(), key=lambda a: sum(a["turn_tokens"]))["attempt"]
    return dict(attempts=len(attempts), problems=len(groups), rollout_s=total,
        last_first_request_s=max(min(s["start"] for s in samples if s["attempt"] == a) for a in {s["attempt"] for s in samples}) - begin,
        wait_after_last_sample_s=end[last] - max(s["end"] for s in samples),
        last_attempt=last, last_attempt_stages={k: round(v, 3) for k, v in own[last].items()}, last_is_longest_answer=last == longest,
        last_attempt_server={k: round(v, 3) for k, v in inside.items()} if any(inside.values()) else None,
        saved_if_instant_s={k: round(v, 3) for k, v in instant.items()},
        correct=len(right), solved=sum(max(g) == 1.0 for g in groups.values()), mixed_groups=mixed,
        correct_per_min=len(right) / minutes, mixed_groups_per_min=mixed / minutes,
        truncated=sum(a["stop"] in ("max_turn_tokens", "max_episode_tokens") for a in attempts.values()),
        tokens=sum(sum(a["turn_tokens"]) for a in attempts.values()),
        cached_prompt_share=used["cached"] / used["prompt"] if used.get("prompt") else None,
        correct_exposed={n: sum(max(a["turn_tokens"]) > n for a in right) for n in limits},
        vm_cpu_peak=max((v["cpu"] for v in trace.get("vm", ())), default=None), vm_free_mb_low=min((v["free_mb"] for v in trace.get("vm", ())), default=None))

def chrome(trace):
    """The trace as Chrome trace events, one row per attempt, to open in Perfetto."""
    return dict(traceEvents=[dict(name=s["stage"], ph="X", pid=0, tid=s["attempt"], ts=s["start"] * 1e6, dur=(s["end"] - s["start"]) * 1e6) for s in trace["spans"]])

if __name__ == "__main__":
    made = [summary(json.load(open(p))) for p in sys.argv[1:]]
    for key in made[0]: print(f"{key:26}", *(f"{v:.2f}" if isinstance(v := m[key], float) else v for m in made), sep="  ")
