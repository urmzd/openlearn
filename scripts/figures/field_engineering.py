#!/usr/bin/env python3
"""Draw the teaching figures of the Field Engineering book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces. Diagrams of boxes and arrows are D2 sources in the lessons'
diagrams/ folders instead.

Labels use Instrument Sans through brand.py; see scripts/figures/brand.py for
the font download. Run:

    uv run --group figures python scripts/figures/field_engineering.py \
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

BOOK = Book("content/courses/field-engineering", salt="openlearn-field-eng")
figure = BOOK.figure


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


# ---------- 02 qualification and sizing ----------


@figure("02-qualification-and-sizing", "prefill-compute")
def prefill_compute(c):
    fig, ax = canvas(2.5)
    rows = [("with the\nprefix cache", 5.6), ("without it", 14.0)]
    decode = 2.1
    for y, (label, prefill) in zip((1, 0), rows):
        ax.barh(y, prefill, height=0.5, color=c.gold)
        ax.barh(y, decode, left=prefill, height=0.5, color=c.green)
        total = prefill + decode
        gpus = round(total / 0.8)
        note(ax, f"{total:.1f}: about {gpus} GPUs", (total, y), (6, 0), ha="left")
        note(ax, f"prefill {prefill:g}", (prefill / 2, y), color=c.on_gold)
    note(ax, "green: decode 2.1", (15.05, 0), (0, -20), color=c.green)
    ax.set(xlim=(0, 24), ylim=(-0.5, 1.6))
    ax.set_yticks([1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24])
    ax.set_xlabel("PFLOP/s at peak; one GPU gives about 0.8")
    return fig


@figure("02-qualification-and-sizing", "decode-step")
def decode_step(c):
    fig, ax = canvas(2.9)
    ax.barh(3, 7.5, height=0.5, color=c.line)
    ax.barh(3, 8, left=7.5, height=0.5, color=c.muted)
    note(ax, "weights 7.5 + KV 8", (15.5, 3), (6, 0), ha="left")
    ax.barh(2, 9, height=0.5, color=tint(c.ink, 0.25))
    note(ax, "compute 9, overlaps memory", (9, 2), (6, 0), ha="left")
    ax.barh(1, 4, left=16, height=0.5, color=c.ink)
    note(ax, "step 16 to 20", (20, 1), (6, 0), ha="left")
    ax.barh(0, 10, left=25, height=0.5, color=c.green)
    note(ax, "25 to 35", (25, 0), (-6, 0), ha="right")
    ax.axvline(40, color=c.gold, lw=1.8)
    note(ax, "TPOT target 40", (40, 3.55), (-4, 0), ha="right")
    ax.set(xlim=(0, 44), ylim=(-0.5, 3.75))
    ax.set_yticks(
        [3, 2, 1, 0], ["memory reads", "compute", "decode step", "TPOT with\nprefill"]
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("milliseconds per step, TP4 replica, 200 sequences")
    return fig


# ---------- 08 mock engagement ----------


@figure("08-mock-engagement", "run-shape")
def run_shape(c):
    fig, ax = canvas(2.6)
    t = [0, 10, 30, 30]
    load = [0, 1, 1, 0]
    ax.axvspan(10, 30, color=tint(c.green, 0.18), lw=0)
    ax.axvspan(30, 35, color=tint(c.muted, 0.12), lw=0)
    ax.plot(t, load, color=c.green, lw=2)
    ax.plot([30, 35], [0, 0], color=c.green, lw=2)
    note(ax, "ramp\n10 min", (2.6, 0.82))
    note(ax, "steady window, 20 min:\nthe only part of the verdict", (20, 0.55))
    note(ax, "drain\n5 min", (32.5, 0.55), color=c.muted)
    ax.set(xlim=(0, 35), ylim=(0, 1.15))
    ax.set_xticks([0, 10, 20, 30, 35])
    ax.set_yticks([0, 1], ["0", "peak"])
    ax.set_xlabel("minutes into the run")
    ax.set_ylabel("offered load")
    return fig


@figure("08-mock-engagement", "rollout-stages")
def rollout_stages(c):
    fig, ax = canvas(3.2)
    stages = [
        (0, 1, 0.0, ""),
        (1, 3, 0.01, ""),
        (3, 6, 0.10, "2: 10%\n3 days"),
        (6, 11, 0.50, "3: 50%\n5 days"),
    ]
    for start, end, share, label in stages:
        ax.plot([start, end], [share, share], color=c.green, lw=2.2)
        if start:
            ax.plot([start, start], [prev, share], color=c.green, lw=1)
        if share >= 0.1:
            note(ax, label, ((start + end) / 2, share), (0, 7), va="bottom", size=9.5)
        prev = share
    ax.plot([11, 11], [0.5, 0.5], color=c.green)
    ax.plot([11, 15], [0.5, 1.0], color=c.green, lw=2.2, ls=(0, (4, 3)))
    note(
        ax,
        "4: default,\ngradual, 1 day\nor more per step",
        (13, 0.75),
        (8, -6),
        ha="left",
        va="top",
        size=9.5,
    )
    for label, x, y, end in (
        ("0: shadow, 1 day", 0.5, 0.46, 0.0),
        ("1: 5 users, 2 days", 2.0, 0.34, 0.01),
    ):
        ax.annotate(
            label,
            xy=(x, end),
            xytext=(0.2, y),
            ha="left",
            va="center",
            size=9.5,
            arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
        )
    for day in (1, 3, 6, 11):
        ax.plot([day], [-0.06], marker="D", ms=6, color=c.gold, clip_on=False)
    note(ax, "gates", (11, -0.06), (8, 0), color=c.muted, ha="left")
    ax.set(xlim=(0, 16), ylim=(-0.1, 1.15))
    ax.set_xticks([0, 1, 3, 6, 11, 15])
    ax.set_yticks([0, 0.1, 0.5, 1], ["0", "10%", "50%", "100%"])
    ax.set_xlabel("days from the start of stage 0")
    ax.set_ylabel("customer requests served")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
