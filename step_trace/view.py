"""One self-contained page from a run's traces: what each training step waited for.

    python -m step_trace.view runs/1229-1800      writes runs/1229-1800/trace.html

Each row is an attempt, in the order they finished. The bottom row is the one the step waited for.
"""

import html
import json
import sys
from pathlib import Path

from step_trace.summarize import cut_off, duration, summary

# Name, label, light colour and dark colour, in the order an attempt meets the stages. The colours
# were checked for colour blindness in this order.
STAGES = (
    ("environment", "sandbox start", "#257de0", "#338ced"),
    ("submit", "waiting to be accepted", "#f47230", "#e76624"),
    ("generate", "generating", "#00b894", "#00a888"),
    ("tool", "tool run", "#f2a600", "#d28e05"),
    ("grade_wait", "waiting for a grader", "#ee7fac", "#e24d8b"),
    ("verify", "grading", "#008a17", "#0aac23"),
    ("cleanup", "cleanup", "#6a4ce2", "#9887ef"),
)
LABEL = {name: label for name, label, *_ in STAGES}
LEFT, WIDTH, ROW = 92, 860, 9

STYLE = """
body{font:14px/1.45 system-ui,sans-serif;margin:24px auto;max-width:1000px;padding:0 16px;background:#fff;color:#191919}
h1{font-size:20px} h2{font-size:15px;margin:28px 0 8px}
.legend span{margin-right:14px;white-space:nowrap}
.legend i{display:inline-block;width:10px;height:10px;margin-right:5px;border-radius:2px}
.tiles{display:flex;flex-wrap:wrap;gap:20px;margin:6px 0 10px} .tiles b{display:block;font-size:18px} .tiles span{color:#666}
svg{width:100%;height:auto} svg text{font-size:10px;fill:#666} svg .strong{fill:#191919;font-weight:600} .grid{stroke:#e5e5e5}
details{margin-top:6px} table{border-collapse:collapse;font-size:12px}
td,th{padding:2px 8px;border-bottom:1px solid #e5e5e5;text-align:right}
"""
DARK_STYLE = (
    "body{background:#191919;color:#efefef} .tiles span,svg text{color:#9c9c9c;fill:#9c9c9c} "
    "svg .strong{fill:#efefef} .grid,td,th{stroke:#333;border-color:#333} "
)
INTRO = """One row per attempt, in the order they finished; a step cannot train until the bottom row is done.
Hover a bar for its time. The SDK returns no per-request server timings, so queueing inside the sampler is part of
"generating"; Looper's Performer page gives queue percentiles for a whole run."""


def segments(spans):
    """The spans as they are drawn: a sample is split at the moment its request was accepted."""
    accepted = {(s["attempt"], s["start"]): s["end"] for s in spans if s["stage"] == "submit"}
    found = []
    for span in spans:
        if span["stage"] == "sample":
            start = accepted.get((span["attempt"], span["start"]), span["start"])
            found.append(dict(span, stage="generate", start=start))
        elif span["stage"] in LABEL:
            found.append(span)
    return found


def tiles(trace, total):
    """The headline numbers above a step's timeline."""
    attempts, about = trace["attempts"], trace.get("about", {})
    rewards = {}
    for a in attempts:
        rewards.setdefault(a["task"], set()).add(a["reward"])
    right = sum(a["reward"] == 1 for a in attempts)
    mixed = sum(len(scores) > 1 for scores in rewards.values())
    train = about.get("train_and_publish_s")
    found = [
        ("rollout", f"{total:.1f} s"),
        ("train and publish", "n/a" if train is None else f"{train:.1f} s"),
        ("attempts right", f"{right} of {len(attempts)}"),
        ("problems that can teach", f"{mixed} of {len(rewards)}"),
        ("cut off", str(sum(map(cut_off, attempts)))),
        ("graded again", str(about.get("regraded", "n/a"))),
    ]
    if any(s["stage"] == "sample" for s in trace["spans"]):
        s = summary(trace)
        dollars = s["sampling_usd"]
        found += [
            ("request p50 / p95", f"{s['request_p50_s']:.1f} / {s['request_p95_s']:.1f} s"),
            ("most in flight", str(s["peak_in_flight"])),
            ("sampling cost", "n/a" if dollars is None else f"${dollars:.3f}"),
        ]
    return "".join(f"<div><b>{value}</b><span>{name}</span></div>" for name, value in found)


def timeline(order, spans, begin, total, number):
    """The step's timeline as an SVG, one row per attempt."""

    def x(seconds):
        return LEFT + WIDTH * (seconds - begin) / total

    height = len(order) * ROW + 24
    marks = []
    for i in range(6):
        at = x(begin + total * i / 5)
        marks.append(
            f'<line x1="{at:.1f}" y1="0" x2="{at:.1f}" y2="{height - 18}" class="grid"/>'
            f'<text x="{at:.1f}" y="{height - 5}" text-anchor="middle">{total * i / 5:.0f} s</text>'
        )
    row_of = {a["attempt"]: i for i, a in enumerate(order)}
    for s in spans:
        wide = max(x(s["end"]) - x(s["start"]) - 1, 0.6)  # leaves a one-pixel gap
        marks.append(
            f'<rect x="{x(s["start"]):.1f}" y="{row_of[s["attempt"]] * ROW}" '
            f'width="{wide:.1f}" height="{ROW - 2}" class="{s["stage"]}">'
            f'<title>attempt {s["attempt"]}: {LABEL[s["stage"]]}, {duration(s):.2f} s</title></rect>'
        )
    marks.append(
        f'<text x="{LEFT - 6}" y="{(len(order) - 1) * ROW + 7}" '
        'text-anchor="end" class="strong">waited for</text>'
    )
    return (
        f'<svg viewBox="0 0 {LEFT + WIDTH + 16} {height}" role="img" '
        f'aria-label="Timeline of each attempt in step {number}">{"".join(marks)}</svg>'
    )


def attempt_table(order, seconds):
    head = "".join(f"<th>{label}</th>" for label in LABEL.values())
    rows = []
    for a in order:
        times = "".join(f"<td>{seconds(a['attempt'], stage):.2f}</td>" for stage in LABEL)
        result = "right" if a["reward"] == 1 else "wrong"
        rows.append(
            f"<tr><td>{a['attempt']}</td><td>{html.escape(str(a['task']))}</td>"
            f"<td>{result}</td><td>{html.escape(a['stop'])}</td>{times}</tr>"
        )
    return (
        "<details><summary>Every attempt as a table (seconds)</summary><table><tr>"
        f"<th>attempt</th><th>problem</th><th>result</th><th>stopped by</th>{head}</tr>"
        f"{''.join(rows)}</table></details>"
    )


def step(trace, number):
    attempts, spans = trace["attempts"], segments(trace["spans"])
    begin = min(a["start"] for a in attempts)
    end = {a["attempt"]: a["start"] for a in attempts}
    for s in spans:
        end[s["attempt"]] = max(end[s["attempt"]], s["end"])
    order = sorted(attempts, key=lambda a: end[a["attempt"]])
    last = order[-1]["attempt"]
    total = max(end.values()) - begin or 1e-9

    def seconds(attempt, stage):
        return sum(duration(s) for s in spans if (s["attempt"], s["stage"]) == (attempt, stage))

    own = {stage: seconds(last, stage) for stage in LABEL}
    worst = max(own, key=own.get)
    title = (
        f"Step {number}: waited for attempt {last}, mostly {LABEL[worst]} "
        f"({own[worst]:.1f} s of its {end[last] - begin:.1f} s)"
    )
    return (
        f'<section><h2>{title}</h2><div class="tiles">{tiles(trace, total)}</div>'
        f"{timeline(order, spans, begin, total, number)}{attempt_table(order, seconds)}</section>"
    )


def page(traces, title):
    title = html.escape(title)
    light = "".join(f".{n}{{fill:{c}}}.k-{n}{{background:{c}}}" for n, _, c, _ in STAGES)
    dark = "".join(f".{n}{{fill:{c}}}.k-{n}{{background:{c}}}" for n, _, _, c in STAGES)
    legend = "".join(f'<span><i class="k-{n}"></i>{label}</span>' for n, label in LABEL.items())
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{title}</title><style>{STYLE}{light}\n"
        f"@media (prefers-color-scheme: dark){{{DARK_STYLE}{dark}}}\n</style>"
        f'<h1>{title}</h1>\n<p>{INTRO}</p>\n<p class="legend">{legend}</p>\n'
        f"{''.join(step(trace, number) for number, trace in traces)}</html>"
    )


def write(run):
    run = Path(run)
    traces = [
        (path.stem.removeprefix("step").lstrip("0"), json.loads(path.read_text()))
        for path in sorted(run.glob("step[0-9]*.json"))
    ]
    out = run / "trace.html"
    out.write_text(page(traces, f"What each Code RL step waited for: run {run.name}"))
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(write(sys.argv[1]))
