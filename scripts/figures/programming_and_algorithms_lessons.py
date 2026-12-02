#!/usr/bin/env python3
"""Draw the lesson figures of the Programming and Algorithms book.

The chapter figures are in programming_and_algorithms.py; this script draws the figures that
belong to single lessons. Every figure uses the numbers of its lesson and is
written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/programming_and_algorithms_lessons.py \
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

BOOK = Book(
    "content/courses/programming-and-algorithms",
    salt="openlearn-programming-and-algorithms-lessons",
)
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


# ---------- 01 language primers (agent A) ----------

PRIMERS = "01-language-primers"


def lp_board(xlim, ylim, width: float = WIDTH):
    """A bare figure whose data units keep their aspect: one unit, one cell."""
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    fig = plt.figure(figsize=(width, width * dy / dx))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    return fig, ax


def lp_cell(ax, c, x, y, label="", kind="plain", w=1.0, h=1.0, size=None):
    """A cell with its lower-left corner at (x, y)."""
    fill, edge, ink = {
        "plain": ("none", c.muted, c.ink),
        "green": (tint(c.green, 0.26), c.green, c.ink),
        "gold": (tint(c.gold, 0.5), c.gold, c.ink),
        "faint": (tint(c.muted, 0.14), c.muted, c.ink),
    }[kind]
    ax.add_patch(
        matplotlib.patches.Rectangle((x, y), w, h, fc=fill, ec=edge, lw=0.9, zorder=2)
    )
    if label:
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            color=ink,
            ha="center",
            va="center",
            fontsize=size,
            zorder=3,
        )


def lp_brace(ax, c, x0, x1, y, label, size=9.5, drop=0.18):
    """A bracket under cells x0..x1 at height y, with a label below it."""
    ax.plot(
        [x0 + 0.06, x0 + 0.06, x1 - 0.06, x1 - 0.06],
        [y + drop, y, y, y + drop],
        color=c.muted,
        lw=0.8,
    )
    ax.text(
        (x0 + x1) / 2,
        y - 0.2,
        label,
        color=c.muted,
        ha="center",
        va="top",
        fontsize=size,
        linespacing=1.25,
    )


def lp_lanes(ax, c, labels, xmax):
    """Timeline axes: lanes from top to bottom, each titled above its bar."""
    ax.set_ylim(-0.6, len(labels) - 0.2)
    ax.set_xlim(0, xmax)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    for i, label in enumerate(labels):
        y = len(labels) - 1 - i
        ax.text(
            0,
            y + 0.3,
            label,
            color=c.ink,
            ha="left",
            va="bottom",
            fontsize=10,
            zorder=5,
            bbox={"fc": c.paper, "ec": "none", "pad": 1.5},
        )


@figure(PRIMERS, "trap-wait-timeline")
def trap_wait_timeline(c):
    fig, ax = canvas(2.9)
    lp_lanes(ax, c, ["sleep 30 in the foreground", "sleep 30 &, then wait $!"], 36)
    bar = {"height": 0.32, "zorder": 2}
    # Foreground: the trap is postponed until sleep ends.
    ax.barh(1, 30, left=0, color=tint(c.green, 0.3), edgecolor=c.green, **bar)
    ax.barh(1, 20, left=10, color=tint(c.gold, 0.55), edgecolor=c.gold, **bar)
    note(ax, "trap waits", (20, 1), color=c.ink, fontsize=9.5)
    dot(ax, 30, 1, c.ink, 6)
    note(ax, "stop 143", (30, 1), (4, 0), ha="left", fontsize=9.5)
    # Background: wait returns at once, the trap kills the sleep.
    ax.barh(0, 10, left=0, color=tint(c.green, 0.3), edgecolor=c.green, **bar)
    ax.barh(0, 20, left=10, color="none", edgecolor=c.muted, ls=(0, (2.5, 2)), **bar)
    note(ax, "sleep killed by stop", (20, 0), color=c.muted, fontsize=9.5)
    dot(ax, 10, 0, c.ink, 6)
    note(ax, "stop 143", (10, 0), (-4, -13), ha="right", fontsize=9.5)
    # SIGTERM and the 3 s budget.
    ax.axvline(10, color=c.ink, lw=1.1, zorder=1)
    note(ax, "SIGTERM", (10, 1.72), (3, 0), ha="left", fontsize=9.5)
    guide(ax, [13, 13], [-0.6, 1.4], c)
    note(ax, "3 s limit", (13, -0.42), (3, 0), ha="left", color=c.muted, fontsize=9)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("seconds since the last tick")
    return fig


@figure(PRIMERS, "content-length-bytes")
def content_length_bytes(c):
    fig, ax = lp_board((-0.3, 14.3), (-2.9, 2.0))
    labels = ["{", '"', "t", "e", "x", "t", '"', ":", '"', "h", "c3", "a9", '"', "}"]
    for i, label in enumerate(labels):
        lp_cell(ax, c, i, 0, label, "gold" if i in (10, 11) else "plain", size=11)
    note(ax, "é = 2 bytes", (11, 1.45), color=c.ink, fontsize=9.5)
    ax.plot([10.06, 10.06, 11.94, 11.94], [1.05, 1.2, 1.2, 1.05], color=c.muted, lw=0.8)
    for x0, x1, label in (
        (0, 1, "1"),
        (1, 7, '"text"  6'),
        (7, 8, "1"),
        (8, 13, '"hé"  5'),
        (13, 14, "1"),
    ):
        lp_brace(ax, c, x0, x1, -0.15, label)
    note(
        ax,
        "1 + 6 + 1 + 5 + 1 = 14 bytes, so Content-Length: 14",
        (7, -2.15),
        color=c.ink,
        fontsize=10,
    )
    return fig


@figure(PRIMERS, "proxy-deadline-timeline")
def proxy_deadline_timeline(c):
    fig, ax = canvas(3.1)
    lp_lanes(
        ax,
        c,
        [
            "dots the client receives",
            "deadline: set once at 0 ms",
            "idle timeout: restarts at every dot",
        ],
        340,
    )
    ticks = np.arange(20, 281, 20)
    for t in ticks:
        dot(ax, t, 2, c.green, 5)
    ax.plot([300], [2], "o", ms=6, mfc="none", mec=c.gold, mew=1.6, zorder=6)
    note(ax, "races", (300, 2), (6, 0), ha="left", color=c.muted, fontsize=9)
    ax.barh(
        1,
        300,
        left=0,
        height=0.32,
        color=tint(c.green, 0.3),
        edgecolor=c.green,
        zorder=2,
    )
    for t in np.arange(0, 300, 20):
        ax.barh(
            0,
            20,
            left=t,
            height=0.32,
            color=tint(c.gold, 0.5),
            edgecolor=c.gold,
            lw=0.8,
            zorder=2,
        )
    note(
        ax,
        "longest gap 20 ms: never fires",
        (300, 0),
        (6, 0),
        ha="left",
        color=c.muted,
        fontsize=9,
    )
    ax.axvline(300, color=c.ink, lw=1.1, zorder=1)
    note(ax, "fires", (300, 1), (6, 0), ha="left", color=c.ink, fontsize=9)
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("ms since the handler started")
    return fig


@figure(PRIMERS, "semaphore-bounded-run")
def semaphore_bounded_run(c):
    fig, ax = canvas(3.7)
    for task in range(1, 13):
        start = 0.05 * ((task - 1) // 3)
        y = 12 - task
        if start:
            ax.barh(
                y,
                start,
                left=0,
                height=0.62,
                color=tint(c.muted, 0.14),
                edgecolor=c.muted,
                lw=0.6,
                ls=(0, (2.5, 2)),
                zorder=2,
            )
        ax.barh(
            y,
            0.05,
            left=start,
            height=0.62,
            color=tint(c.green, 0.35),
            edgecolor=c.green,
            lw=0.8,
            zorder=2,
        )
    ax.set_yticks(range(12), [f"task {12 - y}" for y in range(12)], fontsize=9)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 0.2)
    ax.set_ylim(-0.6, 11.6)
    ax.set_xticks([0, 0.05, 0.1, 0.15, 0.2])
    ax.set_xlabel("seconds, limit = 3")
    note(ax, "holds a permit", (0.025, 12.15), color=c.ink, fontsize=9.5)
    note(ax, "waits in async with sem", (0.075, 1), color=c.muted, fontsize=9.5)
    return fig


@figure(PRIMERS, "protobuf-record-bytes")
def protobuf_record_bytes(c):
    gap = 1.3
    fig, ax = lp_board((-0.5, 8 + 2 * gap + 0.5), (-2.4, 1.9))
    records = [
        (
            0,
            ["0a", "01", "68"],
            ["green", "faint", "plain"],
            [(0, 1, "tag"), (1, 2, "len"), (2, 3, "value")],
            'field 1, LEN\nhandle_id = "h"',
        ),
        (
            3 + gap,
            ["18", "02"],
            ["green", "plain"],
            [(0, 1, "tag"), (1, 2, "value")],
            "field 3, VARINT\nblock_index = 2",
        ),
        (
            5 + 2 * gap,
            ["98", "06", "07"],
            ["gold", "gold", "gold"],
            [(0, 2, "tag"), (2, 3, "value")],
            "field 99, VARINT\nunknown: kept",
        ),
    ]
    for x, bytes_, kinds, roles, label in records:
        for i, (b, kind) in enumerate(zip(bytes_, kinds)):
            lp_cell(ax, c, x + i, 0, b, kind, size=11)
        for r0, r1, role in roles:
            note(ax, role, (x + (r0 + r1) / 2, 1.35), color=c.muted, fontsize=9)
        lp_brace(ax, c, x, x + len(bytes_), -0.15, label)
    return fig


@figure(PRIMERS, "usage-hour-buckets")
def usage_hour_buckets(c):
    fig, ax = canvas(2.9)
    ax.set_xlim(0, 120)
    ax.set_ylim(-1.35, 1.75)
    ax.axvspan(0, 60, color=tint(c.green, 0.1), lw=0, zorder=0)
    ax.axvline(60, color=c.muted, lw=0.9, zorder=1)
    rows = [
        ("r1", 5, 1, True),
        ("r2", 20, 1, True),
        ("r3", 40, 1, False),
        ("r4", 70, 1, True),
        ("r5", 75, 0, True),
        ("r6", 110, 1, False),
    ]
    for name, minute, y, ok in rows:
        if ok:
            dot(ax, minute, y, c.green, 8)
        else:
            ax.plot([minute], [y], "o", ms=8, mfc="none", mec=c.gold, mew=1.8, zorder=6)
        note(ax, name, (minute, y), (0, 11), fontsize=9.5)
    ax.set_yticks([0, 1], ["globex", "acme"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for x, label in (
        (30, "[12:00, 13:00)\nhour_ms 1790856000000"),
        (90, "[13:00, 14:00)\nhour_ms 1790859600000"),
    ):
        note(ax, label, (x, -0.85), color=c.muted, fontsize=9, linespacing=1.3)
    ax.set_xticks([0, 30, 60, 90, 120], ["12:00", "12:30", "13:00", "13:30", "14:00"])
    note(
        ax,
        "open ring: an error (status 429, 503)",
        (120, 1.62),
        ha="right",
        color=c.muted,
        fontsize=9,
    )
    return fig


# (end of section: 01 language primers (agent A))


# ---------- 02 type systems, 15, 16 (agent B) ----------


def topk_slot(ax, c, x, y, label, kind, w=1.5, h=0.9):
    """One heap slot with its lower-left corner at (x, y); None is empty."""
    fc, ec, tc, ls = {
        "plain": ("none", c.muted, c.ink, "-"),
        "root": (tint(c.green, 0.26), c.green, c.ink, "-"),
        "new": (tint(c.gold, 0.5), c.gold, c.ink, "-"),
        "done": (tint(c.muted, 0.14), c.muted, c.muted, "-"),
        "out": (tint(c.green, 0.26), c.green, c.ink, "-"),
        "empty": ("none", c.muted, c.muted, (0, (2.5, 2))),
    }[kind]
    ax.add_patch(
        matplotlib.patches.Rectangle(
            (x, y), w, h, fc=fc, ec=ec, lw=0.9, ls=ls, zorder=2
        )
    )
    if label:
        ax.text(x + w / 2, y + h / 2, label, color=tc, ha="center", va="center")


@figure("15-systems-data-structures", "topk-heap-trace")
def topk_heap_trace(c):
    # x = [1, 3, 2, 3, -1], k = 3: the heap lives in the k output slots.
    rows = [
        ("i = 0: (1, 0)", [("(1, 0)", "new"), None, None], "append at 0"),
        (
            "i = 1: (3, 1)",
            [("(1, 0)", "root"), ("(3, 1)", "new"), None],
            "append at 1; no swap",
        ),
        (
            "i = 2: (2, 2)",
            [("(1, 0)", "root"), ("(3, 1)", "plain"), ("(2, 2)", "new")],
            "append at 2; no swap",
        ),
        (
            "i = 3: (3, 3)",
            [("(2, 2)", "root"), ("(3, 1)", "plain"), ("(3, 3)", "new")],
            "replace root (1, 0), sift down",
        ),
        (
            "i = 4: (\N{MINUS SIGN}1, 4)",
            [("(2, 2)", "root"), ("(3, 1)", "plain"), ("(3, 3)", "plain")],
            "root (2, 2) not worse: drop",
        ),
        None,
        (
            "swap 0 and 2",
            [("(3, 3)", "root"), ("(3, 1)", "plain"), ("(2, 2)", "done")],
            "sift down: no swap",
        ),
        (
            "swap 0 and 1",
            [("(3, 1)", "out"), ("(3, 3)", "out"), ("(2, 2)", "out")],
            "idx = {1, 3, 2}, val = {3, 3, 2}",
        ),
    ]
    x0, w, h, step = 2.9, 1.5, 0.9, 1.15
    top = 0.0
    bottom = -step * len(rows) - 0.2
    fig = plt.figure(figsize=(WIDTH, WIDTH * (top + 0.75 - bottom) / 14.0))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=(-0.2, 13.8), ylim=(bottom, top + 0.75))
    for p, head in enumerate(["0: root", "1", "2"]):
        ax.text(x0 + p * w + w / 2, 0.2, head, color=c.muted, ha="center")
    ax.text(x0 - 0.25, 0.2, "slot", color=c.muted, ha="right")
    for r, item in enumerate(rows):
        y = -step * (r + 1)
        if item is None:
            ax.plot([x0, 13.7], [y + h / 2] * 2, color=c.muted, lw=0.8, ls=":")
            ax.text(
                x0 - 0.25,
                y + h / 2,
                "heap sort",
                color=c.muted,
                ha="right",
                va="center",
            )
            continue
        label, slots, action = item
        ax.text(x0 - 0.25, y + h / 2, label, color=c.ink, ha="right", va="center")
        for p, slot in enumerate(slots):
            text, kind = slot if slot else ("", "empty")
            topk_slot(ax, c, x0 + p * w, y, text, kind, w, h)
        ax.text(x0 + 3 * w + 0.3, y + h / 2, action, color=c.muted, va="center")
    return fig


# (end of section: 02 type systems, 15, 16 (agent B))


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
