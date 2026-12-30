"""One self-contained page from a run's traces: what each training step waited for.

    python -m step_trace.view runs/1229-1800          writes runs/1229-1800/trace.html

A row per attempt, in the order they finished; the bottom row is the one the step waited for. "waiting to be accepted"
is the time from sending a request until the sampler took it, and "generating" from then until the answer arrived.
"""
import html, json, sys
from pathlib import Path

from step_trace.summarize import summary

# The stages in the order an attempt meets them, with colours checked for colour blindness in this order: light, dark.
STAGES = (("environment", "sandbox start", "#257de0", "#338ced"), ("submit", "waiting to be accepted", "#f47230", "#e76624"),
          ("generate", "generating", "#00b894", "#00a888"), ("tool", "tool run", "#f2a600", "#d28e05"),
          ("grade_wait", "waiting for a grader", "#ee7fac", "#e24d8b"), ("verify", "grading", "#008a17", "#0aac23"),
          ("cleanup", "cleanup", "#6a4ce2", "#9887ef"))
LEFT, WIDE, ROW = 92, 860, 9


def segments(spans):
    """The spans as they are drawn: a sample is split at the moment its request was accepted."""
    accepted = {(s["attempt"], s["start"]): s["end"] for s in spans if s["stage"] == "submit"}
    found = []
    for s in spans:
        if s["stage"] == "sample":
            found.append(dict(s, stage="generate", start=accepted.get((s["attempt"], s["start"]), s["start"])))
        elif any(s["stage"] == name for name, *_ in STAGES):
            found.append(s)
    return found


def step(trace, number):
    attempts, spans = trace["attempts"], segments(trace["spans"])
    begin = min(a["start"] for a in attempts)
    end = {a["attempt"]: max((s["end"] for s in spans if s["attempt"] == a["attempt"]), default=a["start"]) for a in attempts}
    order = sorted(attempts, key=lambda a: end[a["attempt"]])
    total = max(end.values()) - begin or 1e-9
    last = order[-1]
    own = {name: sum(s["end"] - s["start"] for s in spans if s["attempt"] == last["attempt"] and s["stage"] == name) for name, *_ in STAGES}
    worst = max(own, key=own.get)
    label = dict((name, words) for name, words, *_ in STAGES)
    groups = {}
    for a in attempts:
        groups.setdefault(a["task"], []).append(a["reward"])
    about = trace.get("about", {})
    tiles = [("rollout", f"{total:.1f} s"), ("train and publish", f"{about['train_and_publish_s']:.1f} s" if "train_and_publish_s" in about else "–"),
             ("attempts right", f"{sum(a['reward'] == 1 for a in attempts)} of {len(attempts)}"),
             ("problems that can teach", f"{sum(len(set(g)) > 1 for g in groups.values())} of {len(groups)}"),
             ("cut off", str(sum(a["stop"] in ("max_turn_tokens", "max_episode_tokens") for a in attempts))), ("graded again", str(about.get("regraded", "–")))]
    if any(s["stage"] == "sample" for s in trace["spans"]):
        s = summary(trace)
        tiles += [("request p50 / p95", f"{s['request_p50_s']:.1f} / {s['request_p95_s']:.1f} s"), ("most in flight", str(s["peak_in_flight"])),
                  ("sampling cost", f"${s['sampling_usd']:.3f}" if s["sampling_usd"] is not None else "–")]
    x = lambda t: LEFT + WIDE * (t - begin) / total
    height = len(order) * ROW + 24
    marks = []
    for i in range(6):
        t = begin + total * i / 5
        marks.append(f'<line x1="{x(t):.1f}" y1="0" x2="{x(t):.1f}" y2="{height - 18}" class="grid"/>'
                     f'<text x="{x(t):.1f}" y="{height - 5}" text-anchor="middle">{total * i / 5:.0f} s</text>')
    row_of = {a["attempt"]: i for i, a in enumerate(order)}
    for s in spans:
        wide = max(x(s["end"]) - x(s["start"]) - 1, 0.6)          # a one-pixel gap between segments
        marks.append(f'<rect x="{x(s["start"]):.1f}" y="{row_of[s["attempt"]] * ROW}" width="{wide:.1f}" height="{ROW - 2}" class="{s["stage"]}">'
                     f'<title>attempt {s["attempt"]}: {label[s["stage"]]}, {s["end"] - s["start"]:.2f} s</title></rect>')
    marks.append(f'<text x="{LEFT - 6}" y="{(len(order) - 1) * ROW + 7}" text-anchor="end" class="strong">waited for</text>')
    rows = "".join(
        f"<tr><td>{a['attempt']}</td><td>{html.escape(str(a['task']))}</td><td>{'right' if a['reward'] == 1 else 'wrong'}</td><td>{html.escape(a['stop'])}</td>"
        + "".join(f"<td>{sum(s['end'] - s['start'] for s in spans if s['attempt'] == a['attempt'] and s['stage'] == name):.2f}</td>" for name, *_ in STAGES)
        + "</tr>" for a in order)
    return (f"<section><h2>Step {number}: waited for attempt {last['attempt']}, mostly {label[worst]} ({own[worst]:.1f} s of its {end[last['attempt']] - begin:.1f} s)</h2>"
            + '<div class="tiles">' + "".join(f"<div><b>{v}</b><span>{k}</span></div>" for k, v in tiles) + "</div>"
            + f'<svg viewBox="0 0 {LEFT + WIDE + 16} {height}" role="img" aria-label="Timeline of each attempt in step {number}">{"".join(marks)}</svg>'
            + "<details><summary>Every attempt as a table (seconds)</summary><table><tr><th>attempt</th><th>problem</th><th>result</th><th>stopped by</th>"
            + "".join(f"<th>{words}</th>" for _, words, *_ in STAGES) + f"</tr>{rows}</table></details></section>")


def page(traces, title):
    light = "".join(f".{n}{{fill:{a}}}.k-{n}{{background:{a}}}" for n, _, a, _ in STAGES)
    dark = "".join(f".{n}{{fill:{b}}}.k-{n}{{background:{b}}}" for n, _, _, b in STAGES)
    legend = "".join(f'<span><i class="k-{n}"></i>{words}</span>' for n, words, *_ in STAGES)
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>
body{{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1000px;padding:0 16px;background:#fff;color:#191919}}
h1{{font-size:20px}} h2{{font-size:15px;margin:28px 0 8px}} .legend span{{margin-right:14px;white-space:nowrap}} .legend i{{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}}
.tiles{{display:flex;flex-wrap:wrap;gap:20px;margin:6px 0 10px}} .tiles b{{display:block;font-size:18px}} .tiles span{{color:#666}}
svg{{width:100%;height:auto}} svg text{{font-size:10px;fill:#666}} svg .strong{{fill:#191919;font-weight:600}} .grid{{stroke:#e5e5e5}}
details{{margin-top:6px}} table{{border-collapse:collapse;font-size:12px}} td,th{{padding:2px 8px;border-bottom:1px solid #e5e5e5;text-align:right}}
{light}
@media (prefers-color-scheme: dark){{body{{background:#191919;color:#efefef}} .tiles span,svg text{{color:#9c9c9c;fill:#9c9c9c}} svg .strong{{fill:#efefef}} .grid,td,th{{stroke:#333;border-color:#333}} {dark}}}
</style><h1>{html.escape(title)}</h1>
<p>One row per attempt, in the order they finished; a step cannot train until the bottom row is done. Hover a bar for its time.
The SDK returns no per-request server timings, so queueing inside the sampler is part of "generating"; Looper's Performer page gives queue percentiles for a whole run.</p>
<p class="legend">{legend}</p>
{"".join(step(t, n) for n, t in traces)}</html>"""


def write(run):
    run = Path(run)
    traces = [(p.stem.removeprefix("step").lstrip("0"), json.loads(p.read_text())) for p in sorted(run.glob("step[0-9]*.json"))]
    out = run / "trace.html"
    out.write_text(page(traces, f"What each Code RL step waited for: run {run.name}"))
    return out


if __name__ == "__main__":
    print(write(sys.argv[1]))
