"""Draws the README's figures from the raw results. Free.

python -m lab.figures
"""

import json
from html import escape
from pathlib import Path

RESULTS = Path("results")
OUT = Path("docs/figures")
BLUE, ORANGE = "#0072B2", "#D55E00"  # from the Okabe-Ito palette, chosen for colour-blind readers
INK, MUTED, RULE = "#1f2328", "#57606a", "#d8dee4"
WIDTH = 860


def text(x, y, words, size=13, anchor="start", colour=INK, weight=400):
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
        f'fill="{colour}" font-weight="{weight}" stroke="#ffffff" stroke-width="4" '
        f'paint-order="stroke">{escape(words)}</text>'
    )


def box(x, y, width, height, colour):
    return (
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'fill="{colour}"/>'
    )


def line(x1, y1, x2, y2, colour=RULE, width=1):
    return (
        f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
        f'stroke="{colour}" stroke-width="{width}"/>'
    )


def picture(height, title, description, parts):
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" role="img" '
            f'aria-label="{escape(description)}" '
            'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
            f'<rect width="{WIDTH}" height="{height}" rx="8" fill="#ffffff"/>',
            text(24, 32, title, size=16, weight=600),
            *parts,
            "</svg>\n",
        ]
    )


def key(y, *entries):
    parts, x = [], 24
    for colour, words in entries:
        parts += [box(x, y - 11, 12, 12, colour), text(x + 18, y, words, colour=MUTED)]
        x += 40 + 7.2 * len(words)
    return parts


def overlap():
    """Steps 3 to 7 of the first arm at each policy lag, on one clock."""
    arms = json.loads((RESULTS / "overlap.json").read_text())["arms"]
    left, scale = 130, (WIDTH - 130 - 60) / 270
    parts = key(
        58, (BLUE, "trainer waiting for attempts"), (ORANGE, "training and publishing weights")
    )
    for second in range(0, 271, 30):
        x = left + second * scale
        parts += [line(x, 76, x, 196), text(x, 214, f"{second} s", 12, "middle", MUTED)]
    for lag, y in ((0, 88), (1, 144)):
        arm = next(a for a in arms if a["lag"] == lag)
        ends, reports = arm["step_ends"], arm["reports"]
        parts.append(text(24, y + 24, f"Policy lag {lag}", weight=600))
        for i in range(2, len(ends)):
            trained_from = ends[i] - ends[1] - reports[i]["time/train_s"]
            waited = reports[i]["time/wait_s"]
            x = left + trained_from * scale
            parts.append(box(x - waited * scale, y, waited * scale, 38, BLUE))
            parts.append(box(x, y, reports[i]["time/train_s"] * scale - 2, 38, ORANGE))
        total = ends[-1] - ends[1]
        parts.append(text(left + total * scale + 6, y + 24, f"{total:.0f} s", weight=600))
    return picture(
        232,
        "Where the trainer's time went, steps 3 to 7",
        "Timeline of steps 3 to 7. With a policy lag of 0 the trainer waits for attempts before "
        "every update. With a lag of 1 it hardly waits and finishes much sooner.",
        parts,
    )


def solved_at(limit):
    name = "recheck_16k" if limit == 16384 else "recheck"
    rows = json.loads((RESULTS / f"{name}.json").read_text())["rows"]
    return {
        model: sum(r["reward"] for r in rows if r["limit"] == limit and r["model"] == model)
        for model in ("base", "trained")
    }


def limits():
    """Problems solved by each model at three token limits."""
    solved = {limit: solved_at(limit) for limit in (2048, 6144, 16384)}
    xs = dict(zip(solved, (150, 430, 710)))

    def height(problems):
        return 262 - (problems - 70) * 3.2

    parts = key(58, (BLUE, "base model"), (ORANGE, "after 20 training steps"))
    for problems in (80, 100, 120):
        y = height(problems)
        parts += [line(90, y, 780, y), text(80, y + 4, str(problems), 12, "end", MUTED)]
    for model, colour in (("base", BLUE), ("trained", ORANGE)):
        points = [(xs[limit], height(found[model])) for limit, found in solved.items()]
        for start, end in zip(points, points[1:]):
            parts.append(line(*start, *end, colour, 2.5))
        for (x, y), found in zip(points, solved.values()):
            above = found[model] == max(found.values())
            parts.append(f'<circle cx="{x}" cy="{y:.1f}" r="5" fill="{colour}"/>')
            label = f"{found[model]:.0f}"
            parts.append(text(x, y - 12 if above else y + 22, label, 13, "middle", weight=600))
    for limit, x in xs.items():
        parts.append(text(x, 290, f"{limit:,} tokens a turn", 12, "middle", MUTED))
    return picture(
        308,
        "LiveCodeBench problems solved, of 279, by token limit (axis starts at 70)",
        "The trained model leads 111 to 79 at 2,048 tokens and 116 to 107 at 6,144, and trails "
        "114 to 121 at 16,384.",
        parts,
    )


def tool_share():
    """The share of each step's attempts that ran their program with the testing tool."""
    shares = []
    for path in sorted((RESULTS / "long_run").glob("step*.json")):
        trace = json.loads(path.read_text())
        users = {span["attempt"] for span in trace["spans"] if span["stage"] == "tool"}
        shares.append(100 * len(users) / len(trace["attempts"]))
    return shares


def tool_use():
    shares = tool_share()
    slot = (WIDTH - 80 - 40) / len(shares)
    parts = []
    for percent in (0, 25, 50, 75):
        y = 206 - percent * 1.9
        parts += [line(74, y, WIDTH - 30, y), text(66, y + 4, f"{percent}%", 12, "end", MUTED)]
    for i, share in enumerate(shares):
        x = 80 + i * slot
        parts.append(box(x + 3, 206 - share * 1.9, slot - 6, share * 1.9, BLUE))
        parts.append(text(x + slot / 2, 226, str(i + 1), 12, "middle", MUTED))
    return picture(
        244,
        "Attempts that called the testing tool, by training step",
        "Share of attempts that called the testing tool at each of 20 training steps. It starts "
        "near half and is almost zero by the end.",
        parts,
    )


FIGURES = dict(overlap=overlap, token_limits=limits, tool_use=tool_use)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        (OUT / f"{name}.svg").write_text(draw())


if __name__ == "__main__":
    main()
