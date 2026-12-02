#!/usr/bin/env python3
"""Draw the teaching figures of the Software Engineering book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/software_engineering.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/software-engineering", salt="openlearn-software-eng")
figure = BOOK.figure


# ---------- shared drawing helpers ----------


def plain_number(value, _position=None) -> str:
    return f"{value:g}".replace("-", "\N{MINUS SIGN}")


def canvas(height: float = 3.4, width: float = WIDTH, **kwargs):
    fig, axes = plt.subplots(figsize=(width, height), layout="constrained", **kwargs)
    for ax in np.atleast_1d(axes).flat:
        ax.xaxis.set_major_formatter(plain_number)
        ax.yaxis.set_major_formatter(plain_number)
    return fig, axes


def tint(color: str, alpha: float = 0.2):
    return matplotlib.colors.to_rgba(color, alpha)


def note(ax, text, xy, offset=(0, 0), color=None, ha="center", va="center", **kw):
    return ax.annotate(
        text,
        xy,
        xytext=offset,
        textcoords="offset points",
        color=color,
        ha=ha,
        va=va,
        annotation_clip=False,
        **kw,
    )


def dot(ax, x, y, color, size=5.0, **kw):
    ax.plot([x], [y], "o", ms=size, color=color, clip_on=False, zorder=6, **kw)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


# ---------- 03 testing: benchmarks and perf gates ----------


@figure("03-testing", "bench-minimum")
def bench_minimum(c):
    fig, ax = canvas(2.9)
    rows = {
        "base": [8.0, 8.1, 12.7, 8.0, 8.3],
        "head": [8.2, 8.1, 8.4, 8.2, 8.3],
    }
    for y, (name, runs) in zip((1.5, 0), rows.items()):
        ax.axhline(y, color=c.rule, lw=0.8, zorder=0)
        seen: dict[float, int] = {}
        for t in runs:
            k = seen.get(t, 0)
            seen[t] = k + 1
            dot(ax, t, y + 0.13 * k, c.ink, 5.5)
        mean, low = sum(runs) / len(runs), min(runs)
        ax.plot([mean, mean], [y - 0.24, y + 0.24], color=c.muted, lw=1.4)
        ax.plot([low, low], [y - 0.24, y + 0.24], color=c.green, lw=2.2)
        note(ax, f"min {low:.1f}", (low, y - 0.24), (0, -8), color=c.green, va="top")
        note(
            ax, f"mean {mean:.2f}", (mean, y + 0.24), (0, 7), color=c.muted, va="bottom"
        )
    note(ax, "background job", (12.7, 1.5), (0, -11), color=c.muted, va="top")
    ax.set(xlim=(7.6, 13.2), ylim=(-0.65, 2.25))
    ax.set_yticks([1.5, 0], ["base", "head"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([8, 9, 10, 11, 12, 13])
    ax.set_xlabel("time per call (ms), five repetitions")
    return fig


@figure("03-testing", "gate-budget")
def gate_budget(c):
    fig, ax = canvas(2.7)
    base, beta = 8.0, 0.25
    bound = base * (1 + beta)
    heads = [9.6, 16.0, 10.0, 10.01]
    labels = ["9.6", "16.0", "10.0", "10.01"]
    for i, head in enumerate(heads):
        y = len(heads) - 1 - i
        bad = head > bound
        ax.barh(y, head, height=0.56, color=c.gold if bad else c.green)
        verdict = "regressed" if bad else "ok"
        note(ax, f"{labels[i]} ms: {verdict}", (max(head, bound), y), (6, 0), ha="left")
    ax.axvline(base, color=c.muted, lw=1, ls=(0, (3, 3)))
    ax.axvline(bound, color=c.ink, lw=1.2)
    note(ax, "base 8.0", (base, 3.62), (-3, 0), color=c.muted, ha="right")
    note(ax, "bound 10.0", (bound, 3.62), (3, 0), ha="left")
    ax.set(xlim=(0, 21), ylim=(-0.5, 3.9))
    ax.set_yticks(range(4), ["head 4", "head 3", "head 2", "head 1"])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 4, 8, 12, 16, 20])
    ax.set_xlabel(r"head time (ms); fails when head > base $\times$ 1.25")
    return fig


# ---------- 05 lessons from practice ----------


@figure("05-lessons-from-practice", "run-success")
def run_success(c):
    fig, ax = canvas(3.2)
    n = 2084
    p = np.linspace(0, 0.002, 400)
    ax.axhline(0.5, color=c.rule, lw=1)
    ax.plot(p * 100, (1 - p) ** n, color=c.gold, lw=1.8)
    ax.plot(p * 100, (1 - p**3) ** n, color=c.green, lw=1.8)
    at = 0.0005
    hit = (1 - at) ** n
    guide(ax, [at * 100, at * 100], [0, hit], c)
    dot(ax, at * 100, hit, c.ink)
    note(ax, f"0.05%: {hit:.0%} of runs finish", (at * 100, hit), (8, 4), ha="left")
    note(
        ax,
        "no error handling",
        (0.13, (1 - 0.0013) ** n),
        (6, 8),
        color=c.gold,
        ha="left",
    )
    note(
        ax, "bounded retry, 3 attempts", (0.2, 1), (-2, -10), color=c.green, ha="right"
    )
    note(ax, "even odds", (0.2, 0.5), (-2, 7), color=c.muted, ha="right")
    ax.set(xlim=(0, 0.2), ylim=(0, 1.05))
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2], ["0", "0.05%", "0.1%", "0.15%", "0.2%"])
    ax.set_yticks([0, 0.5, 1], ["0", "50%", "100%"])
    ax.set_xlabel("failure rate of one request")
    ax.set_ylabel("2,084-request runs that finish")
    return fig


# ---------- 06 code review and CI ----------


@figure("06-code-review-and-ci", "push-range")
def push_range(c):
    fig, ax = canvas(2.8)
    bare(ax)
    names = "ABCDE"
    rows = [
        (1.25, "push: before = C, sha = E", {"D", "E"}),
        (0.0, "first push: before = 40 zeros", set(names)),
    ]
    for y, title, linted in rows:
        note(ax, title, (-0.3, y + 0.42), ha="left")
        ax.plot([0, 4], [y, y], color=c.line, lw=1.4, zorder=1)
        for x, name in enumerate(names):
            on = name in linted
            ax.add_patch(
                plt.Circle(
                    (x, y),
                    0.2,
                    fc=c.green if on else c.paper,
                    ec=c.green if on else c.line,
                    lw=1.4,
                    zorder=3,
                )
            )
            note(ax, name, (x, y), color=c.paper if on else c.ink, zorder=4)
        first = names.index(min(linted))
        ax.plot([first - 0.25, 4.25], [y - 0.3, y - 0.3], color=c.green, lw=1.2)
        note(ax, "linted", (4.25, y - 0.3), (6, 0), color=c.green, ha="left")
    note(ax, "already on the server", (1, 1.25), (0, -22), color=c.muted)
    ax.set(xlim=(-0.4, 5.1), ylim=(-0.55, 1.85), aspect="equal")
    return fig


# ---------- 08 maintenance ----------


@figure("08-maintenance", "fp8-ties")
def fp8_ties(c):
    fig, ax = canvas(2.5)
    grid = [v for v in range(104, 128, 8)]
    grid += [v for v in range(128, 256, 16)]
    grid += [v for v in range(256, 449, 32)]
    ax.axhline(0, color=c.line, lw=1, zorder=1)
    for v in grid:
        ax.plot([v, v], [-0.08, 0.08], color=c.muted, lw=1, zorder=2)
    codes = {112: "0x6e", 224: "0x76", 320: "0x7a", 352: "0x7b", 448: "0x7e"}
    for v, code in codes.items():
        note(ax, f"{v}\n{code}", (v, -0.1), (0, -4), va="top", size=9.5)
    for value, lands in ((112, 112), (224, 224), (336, 320), (448, 448)):
        ax.annotate(
            "",
            xy=(lands, 0.1),
            xytext=(value, 0.72),
            arrowprops={"arrowstyle": "-|>", "color": c.green, "lw": 1.3},
        )
        dot(ax, value, 0.78, c.ink)
        note(ax, f"{value}", (value, 0.78), (0, 9), va="bottom")
    note(ax, "tie: to the\neven code", (392, 0.42), color=c.green)
    note(ax, "K slab × 448/4", (168, 0.42), color=c.muted)
    ax.set(xlim=(96, 470), ylim=(-0.75, 1.15))
    bare(ax)
    return fig


@figure("08-maintenance", "regression-rule")
def regression_rule(c):
    fig, ax = canvas(3.4)
    base = np.linspace(0, 60, 400)
    edge = np.maximum(0.15 * base, 3)
    ax.fill_between(base, edge, 15, color=tint(c.gold, 0.3), lw=0)
    ax.plot(base, edge, color=c.gold, lw=1.6)
    guide(ax, [0, 60], [3, 3], c)
    guide(ax, [0, 60], [0, 9], c)
    dot(ax, 41, 9, c.ink, 6)
    note(
        ax, "head: 41 to 50 ms\n+9 ms, +22%", (41, 9), (-8, 4), ha="right", va="bottom"
    )
    dot(ax, 2, 0.3, c.ink, 5)
    ax.annotate(
        "15% of 2 ms is 0.3 ms: noise",
        xy=(2, 0.3),
        xytext=(24, 1.2),
        va="center",
        arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
    )
    note(ax, "regression", (50, 13), color=c.ink)
    note(ax, "> 3 ms", (10, 3), (0, 8), color=c.muted)
    note(ax, r"$\geq$ 15%", (54, 8.1), (0, -12), color=c.muted)
    ax.set(xlim=(0, 60), ylim=(0, 15))
    ax.set_xticks([0, 10, 20, 30, 41, 50, 60])
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("base median TTFT (ms)")
    ax.set_ylabel("increase at head (ms)")
    return fig


# ---------- 10 authorization: rate limiting ----------


@figure("10-authorization", "token-bucket-steps")
def token_bucket_steps(c):
    fig, ax = canvas(3.3)
    steps = [
        ("start\nt = 0", 1000, c.line),
        ("reserve\n300", 700, c.line),
        ("settle\n+180", 880, c.line),
        ("needs 900:\n429, wait\n1.2 s", 880, c.gold),
        ("t = 1.2 s\n+20", 900, c.line),
        ("admit\n900", 0, c.green),
    ]
    for x, (label, level, color) in enumerate(steps):
        ax.bar(x, level, width=0.6, color=color)
        note(ax, f"{level:g}", (x, level), (0, 6), va="bottom")
    ax.axhline(900, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "next request\nneeds 900", (5.45, 900), (0, -7), ha="right", va="top")
    ax.set(xlim=(-0.5, 5.5), ylim=(0, 1150))
    ax.set_xticks(range(len(steps)), [s[0] for s in steps], fontsize=9.5)
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 300, 600, 900, 1000])
    ax.set_ylabel("token bucket level")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
