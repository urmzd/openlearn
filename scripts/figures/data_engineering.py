#!/usr/bin/env python3
"""Draw the teaching figures of the Data Engineering book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of boxes and arrows
are D2 files beside their lessons instead; scripts/figures/d2.py renders them.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/data_engineering.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/data-engineering", salt="openlearn-data-engineering")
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


def note(ax, text, xy, offset=(0, 0), color=None, ha="center", va="center", size=None):
    return ax.annotate(
        text,
        xy,
        xytext=offset,
        textcoords="offset points",
        color=color,
        ha=ha,
        va=va,
        fontsize=size,
        annotation_clip=False,
    )


def arrow(ax, tail, head, color, width=1.4, style="-|>", head_size=10):
    ax.annotate(
        "",
        xy=head,
        xytext=tail,
        arrowprops={
            "arrowstyle": style,
            "color": color,
            "lw": width,
            "shrinkA": 0,
            "shrinkB": 0,
            "mutation_scale": head_size,
        },
        annotation_clip=False,
    )


def dot(ax, x, y, color, size=5.0, marker="o"):
    ax.plot([x], [y], marker, ms=size, color=color, clip_on=False, zorder=6)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


def bar(ax, x0, x1, y, color, height=0.5, edge=None):
    ax.add_patch(
        Rectangle(
            (x0, y - height / 2),
            x1 - x0,
            height,
            facecolor=color,
            edgecolor=edge or "none",
            lw=0.8,
            zorder=3,
        )
    )


# ---------- 01 Foundations ----------


@figure("01-foundations", "row-vs-column")
def row_vs_column(c):
    """Revenue by month needs 2 of 5 columns; only a column store skips the rest."""
    fig, axes = canvas(3.3, ncols=2)
    w = 1.3  # column pitch, so the headers do not touch
    columns = ["id", "cust", "status", "amount", "date"]
    needed = {3, 4}
    rows = 6
    for ax, (title, columnar) in zip(
        axes, (("row-oriented", False), ("column-oriented", True))
    ):
        bare(ax)
        ax.set_aspect("equal")
        for j, name in enumerate(columns):
            note(ax, name, (j * w + 0.5, rows + 0.35), size=8.5, color=c.muted)
            for i in range(rows):
                read = (not columnar) or j in needed
                colour = c.green if j in needed else c.gold
                ax.add_patch(
                    Rectangle(
                        (j * w + 0.06, rows - 1 - i + 0.06),
                        0.88,
                        0.88,
                        facecolor=colour if read else "none",
                        edgecolor=c.line,
                        lw=0.6,
                    )
                )
        if columnar:
            for j in range(len(columns)):
                arrow(
                    ax,
                    (j * w + 0.5, rows - 0.25),
                    (j * w + 0.5, 0.25),
                    c.ink if j in needed else c.line,
                    0.9,
                    head_size=7,
                )
        else:
            for i in range(rows):
                y = rows - 1 - i + 0.5
                arrow(
                    ax,
                    (0.25, y),
                    ((len(columns) - 1) * w + 0.75, y),
                    c.ink,
                    0.9,
                    head_size=7,
                )
        mid = (len(columns) - 1) * w / 2 + 0.5
        note(ax, title, (mid, rows + 1.0), size=10.5)
        read = 30 if not columnar else 12
        note(ax, f"reads {read} of 30 values", (mid, -0.45), size=9.5)
        ax.set(xlim=(-0.1, (len(columns) - 1) * w + 1.1), ylim=(-1.8, rows + 1.4))
    for ax, (colour, text) in zip(
        axes, ((c.green, "needed: amount, date"), (c.gold, "read, not needed"))
    ):
        ax.add_patch(
            Rectangle((0.1, -1.55), 0.35, 0.35, facecolor=colour, edgecolor="none")
        )
        note(ax, text, (0.6, -1.375), ha="left", size=9)
    return fig


# ---------- 03 Batch and streaming ----------


@figure("03-batch-streaming", "event-time-watermark")
def event_time_watermark(c):
    """Events plotted by when they happened against when they were processed."""
    fig, ax = canvas(3.8)
    # (processing minute, event minute) after 10:00
    events = [
        (0.6, 0.2),
        (1.3, 0.9),
        (2.1, 1.2),
        (2.6, 2.3),
        (3.4, 2.8),
        (4.0, 3.6),
        (4.9, 4.1),
        (5.6, 4.6),
        (6.2, 5.3),
        (7.0, 6.1),
        (7.8, 6.6),
        (8.5, 7.4),
        (9.2, 8.3),
    ]
    late = (8.8, 3.2)
    p = np.linspace(0, 10, 200)
    watermark = np.clip(p - 1.5, 0, None)
    ax.axhspan(0, 5, color=tint(c.green, 0.1), lw=0)
    ax.plot([0, 10], [0, 10], color=c.line, lw=0.8, ls=(0, (2, 3)))
    note(ax, "no delay", (9.3, 9.3), (-4, 6), ha="right", color=c.muted, size=9)
    ax.plot(p, watermark, color=c.gold, lw=2)
    note(
        ax,
        "watermark",
        (9.7, 7.0),
        (0, -8),
        ha="right",
        va="top",
        color=c.ink,
        size=9.5,
    )
    for x, y in events:
        dot(ax, x, y, c.green if y < 5 else c.ink, 5)
    dot(ax, *late, c.gold, 8, marker="D")
    note(
        ax,
        "late: event time 10:03,\nseen after the window closed",
        late,
        (-8, 0),
        ha="right",
        size=9.5,
    )
    close = 6.5
    guide(ax, [close, close], [0, 5], c, c.ink)
    dot(ax, close, 5, c.ink, 4)
    note(
        ax,
        "watermark passes 10:05:\nthe 10:00 to 10:05 window closes",
        (close, 5),
        (6, 0),
        ha="left",
        va="top",
        size=9.5,
    )
    note(ax, "window 10:00 to 10:05", (0.2, 4.7), ha="left", color=c.green, size=9.5)
    ticks = [0, 2, 4, 6, 8, 10]
    labels = [f"10:{t:02d}" for t in ticks]
    ax.set_xticks(ticks, labels)
    ax.set_yticks([0, 5, 10], ["10:00", "10:05", "10:10"])
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.set_xlabel("processing time")
    ax.set_ylabel("event time")
    return fig


@figure("03-batch-streaming", "window-shapes")
def window_shapes(c):
    """Tumbling, sliding and session windows over the same events."""
    fig, ax = canvas(3.3)
    events = [0.7, 1.4, 2.2, 3.1, 6.9, 7.4, 8.3, 12.6, 13.2]
    rows = {
        "tumbling, 5 min": 3,
        "sliding, 5 min\nevery 1 min": 1.9,
        "session, gap\n3 min": 0.6,
    }
    y = rows["tumbling, 5 min"]
    for i, s in enumerate((0, 5, 10)):
        bar(ax, s + 0.05, s + 4.95, y, tint(c.green, 0.35 if i % 2 == 0 else 0.6), 0.42)
    y = rows["sliding, 5 min\nevery 1 min"]
    for k, s in enumerate(range(0, 6)):
        bar(ax, s, s + 5, y + 0.36 - k * 0.14, tint(c.green, 0.45), 0.1)
    note(ax, "\N{HORIZONTAL ELLIPSIS}", (10.6, y - 0.3), color=c.muted)
    y = rows["session, gap\n3 min"]
    sessions = [(0.7, 3.1), (6.9, 8.3), (12.6, 13.2)]
    for a, b in sessions:
        bar(ax, a - 0.15, b + 0.15, y, tint(c.gold, 0.8), 0.42)
    note(ax, "idle 3.8 min: new session", (5.0, y), (0, -16), color=c.muted, size=9)
    for label, yy in rows.items():
        dot_y = yy - 0.5 if label.startswith("sliding") else yy
        for e in events:
            dot(ax, e, dot_y, c.ink, 3.5)
        note(ax, label, (0, yy), (-8, 0), ha="right", size=9.5)
    ax.set(xlim=(0, 15), ylim=(-0.1, 3.5))
    ax.set_xticks([0, 5, 10, 15], ["10:00", "10:05", "10:10", "10:15"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("event time (dots are events)")
    return fig


# ---------- 04 Orchestration ----------


@figure("04-orchestration-modeling", "retry-backoff")
def retry_backoff(c):
    """Three retries: fixed 2 min against exponential 2, 4, 8 min."""
    fig, ax = canvas(2.6)
    cases = [
        ("fixed 2 min", [0, 2, 4, 6], 1),
        ("exponential:\n2, 4, 8 min", [0, 2, 6, 14], 0),
    ]
    for label, times, y in cases:
        ax.plot([0, 15], [y, y], color=c.line, lw=0.8)
        for a, b in zip(times, times[1:]):
            bar(ax, a, b, y, tint(c.green, 0.25 if y == 1 else 0.45), 0.34)
            note(ax, f"{b - a} min", ((a + b) / 2, y), size=9)
        for k, t in enumerate(times):
            dot(ax, t, y, c.ink, 6)
        note(ax, label, (0, y), (-10, 0), ha="right", size=9.5)
    note(
        ax,
        "the last retry at 6 min:\nthe dependency had no time",
        (6, 1),
        (8, 0),
        ha="left",
        va="center",
        color=c.muted,
        size=9,
    )
    guide(ax, [15, 15], [-0.4, 1.4], c, c.ink)
    note(
        ax,
        "max_retry_delay: 15 min",
        (15, 1.4),
        (0, 4),
        ha="right",
        va="bottom",
        size=9,
    )
    ax.set(xlim=(0, 15.3), ylim=(-0.5, 1.6))
    ax.set_xticks([0, 2, 4, 6, 14])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("minutes after the first failure (dots are attempts)")
    return fig


# ---------- 05 Corpus pipeline ----------


@figure("05-corpus-pipeline", "bloom-rate")
def bloom_rate(c):
    """p = exp(-8B (ln 2)^2): the false-positive rate per filter byte per item."""
    fig, ax = canvas(3.2)
    b = np.linspace(0.05, 11, 400)
    p = np.exp(-8 * b * math.log(2) ** 2)
    ax.semilogy(b, p, color=c.green, lw=1.8)
    points = [(0.25, "0.38"), (1, "0.021"), (10, "2.0 $\\times 10^{-17}$")]
    for x, text in points:
        y = math.exp(-8 * x * math.log(2) ** 2)
        dot(ax, x, y, c.ink, 5)
        below = x == 1
        note(
            ax,
            f"$B = {x:g}$: $p \\approx$ {text}",
            (x, y),
            (8, -4 if below else 4),
            ha="left",
            va="top" if below else "bottom",
            size=9.5,
        )
    ax.set(xlim=(0, 11.2), ylim=(1e-18, 2))
    ax.set_xticks(
        [0, 0.25, 1, 2, 4, 6, 8, 10], ["0", "", "1", "2", "4", "6", "8", "10"]
    )
    ax.set_yticks([1, 1e-4, 1e-8, 1e-12, 1e-16])
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.set_xlabel("filter bytes per paragraph, $B$")
    ax.set_ylabel("false-positive rate, $p$")
    return fig


@figure("05-corpus-pipeline", "lsh-s-curve")
def lsh_s_curve(c):
    """p(s) = 1 - (1 - s^8)^16: the candidate probability for b = 16, r = 8."""
    fig, ax = canvas(3.4)
    s = np.linspace(0, 1, 400)
    p = 1 - (1 - s**8) ** 16
    ax.plot(s, p, color=c.green, lw=1.9)
    knee = (1 / 16) ** (1 / 8)
    guide(ax, [knee, knee], [0, 1.02], c)
    note(
        ax,
        "steepest near\n$(1/16)^{1/8} = 0.7071$",
        (knee, 0.62),
        (-6, 0),
        ha="right",
        size=9.5,
    )
    ax.axvline(0.8, color=c.gold, lw=1.6)
    note(ax, "confirm at $t = 0.8$", (0.8, 0.12), (6, 0), ha="left", size=9.5)
    for x, y, text in (
        (0.8, 0.947, "$p(0.8) = 0.947$"),
        (0.5, 0.0607, "$p(0.5) = 0.061$"),
    ):
        dot(ax, x, y, c.ink, 5.5)
        note(ax, text, (x, y), (-8, 8), ha="right", size=9.5)
    ax.set(xlim=(0, 1), ylim=(0, 1.05))
    ax.set_xticks([0, 0.2, 0.4, 0.5, 0.6, 0.8, 1])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("true Jaccard similarity of a pair, $s$")
    ax.set_ylabel("chance it becomes a candidate")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
