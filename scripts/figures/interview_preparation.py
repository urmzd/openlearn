#!/usr/bin/env python3
"""Draw the teaching figures of the Interview Preparation book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Figures show a structure the lesson teaches, never the answer to a practice
question. Diagrams of boxes and arrows are D2 sources in the lessons'
diagrams/ folders instead.

Labels use Instrument Sans through brand.py; see scripts/figures/brand.py for
the font download. Run:

    uv run --group figures python scripts/figures/interview_preparation.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/interview-preparation", salt="openlearn-interview-prep")
figure = BOOK.figure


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


@figure("02-big-tech-and-ai-labs/01-anthropic", "hour-budget")
def hour_budget(c):
    fig, ax = plt.subplots(figsize=(WIDTH, 1.9), layout="constrained")
    parts = [
        (5, "clarify", c.line),
        (10, "high-level\narchitecture", c.muted),
        (30, "deep dive", c.green),
        (10, "operations", c.gold),
        (5, "your\nquestions", c.line),
    ]
    left = 0
    for minutes, label, color in parts:
        ax.barh(0, minutes, left=left, height=0.6, color=color)
        inside = minutes >= 10
        note(
            ax,
            f"{minutes}" if not inside else f"{minutes} min",
            (left + minutes / 2, 0),
            color=c.on_gold
            if color == c.gold
            else c.paper
            if color in (c.muted, c.green)
            else c.ink,
        )
        note(ax, label, (left + minutes / 2, -0.3), (0, -5), va="top", size=9.5)
        left += minutes
    ax.set(xlim=(0, 60), ylim=(-1.25, 0.45))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([0, 15, 30, 45, 60])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    return fig


@figure("04-quantitative-trading-firms/04-hrt", "latency-ladder")
def latency_ladder(c):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout="constrained")
    rows = [
        ("register", 0.3, 0.3, c.green),
        ("L1 cache", 1, 1, c.green),
        ("L2 cache", 4, 4, c.green),
        ("L3 cache", 10, 40, c.green),
        ("DRAM", 100, 100, c.green),
        ("FPGA on the NIC", 100, 500, c.gold),
        ("kernel bypass", 1_000, 5_000, c.gold),
        ("kernel network stack", 10_000, 50_000, c.gold),
    ]
    for i, (label, low, high, color) in enumerate(rows):
        y = len(rows) - 1 - i
        if high > low:
            ax.plot([low, high], [y, y], color=color, lw=7, solid_capstyle="butt")
        else:
            ax.plot([low], [y], "o", ms=8, color=color)
    ax.set_xscale("log")
    ax.set(xlim=(0.1, 100_000), ylim=(-0.6, len(rows) - 0.4))
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ticks = [0.1, 1, 10, 100, 1_000, 10_000, 100_000]
    names = [
        "0.1 ns",
        "1 ns",
        "10 ns",
        "100 ns",
        r"1 $\mu$s",
        r"10 $\mu$s",
        r"100 $\mu$s",
    ]
    ax.set_xticks(ticks, names)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    for x in ticks:
        ax.axvline(x, color=c.rule, lw=0.8, zorder=0)
    note(ax, "memory", (100_000, 6), (0, 0), color=c.green, ha="right")
    note(ax, "network path", (100_000, 1.6), (0, 0), color=c.gold, ha="right")
    ax.set_xlabel("latency, log scale")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
