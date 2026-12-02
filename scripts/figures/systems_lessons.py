#!/usr/bin/env python3
"""Draw the lesson figures of the Systems Engineering book.

The chapter figures live in scripts/figures/systems.py. This script draws one
figure for each teaching lesson whose worked example a plot can show, with the
numbers of that lesson, and writes it twice beside the lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and arrows
are D2 files beside their lessons instead; scripts/figures/d2.py renders them.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/systems_lessons.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/systems", salt="openlearn-systems-lessons")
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


def bar(ax, x0, x1, y, c, color, height=0.5, hatch=None, edge=None):
    ax.add_patch(
        Rectangle(
            (x0, y - height / 2),
            x1 - x0,
            height,
            facecolor=color,
            edgecolor=edge or "none",
            hatch=hatch,
            lw=0.8,
            zorder=3,
        )
    )


def cell(ax, x, y, w, h, c, fill=None, edge=None, text=None, color=None, size=9.5):
    """A rounded box with an optional centred label, in data coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.06",
            facecolor=fill or "none",
            edgecolor=edge or c.line,
            lw=0.9,
            zorder=3,
        )
    )
    if text is not None:
        note(ax, text, (x + w / 2, y + h / 2), color=color or c.ink, size=size)


def lanes(ax, names, c, size=9.5):
    """Name the rows of a timeline from the top: returns name -> y."""
    ys = list(range(len(names)))[::-1]
    ax.set_yticks(ys, names)
    ax.tick_params(axis="y", length=0, labelsize=size)
    ax.spines["left"].set_visible(False)
    return dict(zip(names, ys))


# ---------- 07 Durable orchestration ----------


@figure("07-durable-orchestration", "wal-record-recovery")
def wal_record_recovery(c):
    """The 48-byte record of the hand example, and the torn tail at 98."""
    fig, (top, low) = canvas(3.5, nrows=2, height_ratios=[1, 1.15])
    fields = [
        (0, 4, "L = 32", tint(c.green, 0.3), c.ink),
        (4, 8, "c", tint(c.green, 0.3), c.ink),
        (8, 16, "s = 1", tint(c.green, 0.3), c.ink),
        (16, 48, "payload P, 32 bytes", c.green, c.paper),
    ]
    for x0, x1, text, fill, ink in fields:
        bar(top, x0, x1, 0, c, fill, height=0.8, edge=c.paper)
        note(top, text, ((x0 + x1) / 2, 0), color=ink, size=9.5)
    note(top, "header, 16 bytes", (8, 0.4), (0, 4), va="bottom", color=c.muted, size=9)
    note(top, "c = CRC-32C of s, then P", (28, 0.4), (0, 4), va="bottom", size=9)
    top.set(xlim=(0, 48), ylim=(-0.5, 0.95))
    top.set_xticks([0, 4, 8, 16, 48])
    top.set_yticks([])
    top.spines["left"].set_visible(False)
    top.set_xlabel("byte offset in the record", labelpad=2)

    for x0, x1, text in ((0, 49, "seq 1, 49 B"), (49, 98, "seq 2, 49 B")):
        bar(low, x0, x1, 0, c, c.green, height=0.8, edge=c.paper)
        note(low, text, ((x0 + x1) / 2, 0), color=c.paper, size=9.5)
    bar(low, 98, 118, 0, c, c.gold, height=0.8, edge=c.paper)
    bar(low, 118, 149, 0, c, "none", height=0.8, edge=c.muted, hatch="////")
    note(
        low,
        "seq 3: 20 of 51 B written",
        (98, 0.4),
        (0, 4),
        ha="left",
        va="bottom",
        size=9,
    )
    guide(low, [98, 98], [-0.6, 0.45], c, c.ink)
    note(
        low,
        "Open truncates to 98;\nthe next append is seq 3 at 98",
        (98, -0.55),
        (0, -2),
        ha="center",
        va="top",
        size=9,
    )
    low.set(xlim=(0, 149), ylim=(-1.45, 0.95))
    low.set_xticks([0, 49, 98, 118, 149])
    low.set_yticks([])
    low.spines["left"].set_visible(False)
    low.set_xlabel("byte offset in the last segment", labelpad=2)
    return fig


@figure("07-durable-orchestration", "task-protocol-history")
def task_protocol_history(c):
    """Echo("hi"): the eleven events, grouped by the call that appended them."""
    fig, ax = canvas(4.7)
    bare(ax)
    wt, act, run = tint(c.green, 0.28), tint(c.gold, 0.4), "none"
    events = [
        ("started", run),
        ("wt_scheduled", wt),
        ("wt_started{scheduled 2}", wt),
        ("wt_completed{2, 3}", wt),
        ("act_scheduled{id 1, Upper}", act),
        ("act_started{attempt 1, lease 2}", act),
        ('act_completed{"HI"}', act),
        ("wt_scheduled", wt),
        ("wt_started{scheduled 8}", wt),
        ("wt_completed{8, 9}", wt),
        ('completed{"HI"}', run),
    ]
    # A gap between events 5 and 6 holds step 4, which appends nothing.
    y = {i: 11.8 - i - (0.8 if i > 5 else 0) for i in range(1, 12)}
    for i, (name, fill) in enumerate(events, start=1):
        cell(ax, 0, y[i] - 0.42, 5.0, 0.84, c, fill=fill, edge=c.line)
        note(ax, str(i), (0.35, y[i]), color=c.muted, size=9.5)
        note(ax, name, (0.75, y[i]), ha="left", size=9.5)
    calls = [
        (1, 2, "1. StartWorkflow"),
        (3, 3, "2. PollWorkflowTask"),
        (4, 5, "3. CompleteWorkflowTask"),
        (6, 8, "5. CompleteActivityTask"),
        (9, 9, "6. PollWorkflowTask"),
        (10, 11, "7. CompleteWorkflowTask"),
    ]
    for first, last, text in calls:
        top, bottom = y[first] + 0.36, y[last] - 0.36
        ax.plot([5.2, 5.35, 5.35, 5.2], [top, top, bottom, bottom], color=c.ink, lw=1)
        note(ax, text, (5.5, (top + bottom) / 2), ha="left", size=9.5)
    gap = (y[5] + y[6]) / 2
    dot(ax, 5.35, gap, c.gold, 8, marker="D")
    note(ax, "4. PollActivityTask:", (5.5, gap), (0, 5), ha="left", size=9.5)
    note(ax, "appends nothing", (5.5, gap), (0, -6), ha="left", color=c.muted, size=9)
    legend = [(wt, "workflow task"), (act, "activity"), (run, "run")]
    for k, (fill, text) in enumerate(legend):
        x = 0.1 + k * 2.6
        cell(ax, x, -1.45, 0.45, 0.4, c, fill=fill, edge=c.line)
        note(ax, text, (x + 0.6, -1.25), ha="left", color=c.muted, size=9)
    ax.set(xlim=(0, 9.4), ylim=(-1.6, 11.3))
    return fig


@figure("07-durable-orchestration", "backoff-jitter-schedule")
def backoff_jitter_schedule(c):
    """b0 = 1 s, r = 2, cap 10 s: the backoff, its jitter window, and U = 0.5."""
    fig, ax = canvas(3.3)
    n = np.arange(1, 7)
    raw = 1.0 * 2.0 ** (n - 1)
    capped = np.minimum(raw, 10)
    for k, d in zip(n, capped):
        bar(ax, k - 0.3, k + 0.3, d / 2, c, tint(c.green, 0.3), height=d)
        ax.plot([k - 0.3, k + 0.3], [d, d], color=c.green, lw=2, zorder=4)
        dot(ax, k, d / 2, c.gold, 7, marker="D")
    ax.plot(n[:5], raw[:5], color=c.muted, lw=1, ls=(0, (3, 2)), marker="o", ms=4)
    arrow(ax, (5.5, 16), (6, 17.6), c.muted, 1, head_size=8)
    note(ax, "32 s", (6, 17.6), (6, -2), ha="left", color=c.muted, size=9)
    note(
        ax,
        "$b_0 r^{n-1}$, uncapped",
        (5, 16),
        (-6, 0),
        ha="right",
        color=c.muted,
        size=9.5,
    )
    guide(ax, [0.5, 6.5], [10, 10], c, c.ink)
    note(ax, "cap $b_{\\max}$ = 10 s", (0.6, 10), (0, 7), ha="left", size=9.5)
    swatch = Rectangle((0.7, 14.3), 0.25, 1.1, facecolor=tint(c.green, 0.3), lw=0)
    ax.add_patch(swatch)
    ax.plot([0.7, 0.95], [15.4, 15.4], color=c.green, lw=2)
    note(ax, "full jitter draws in $[0, d_n)$", (1.1, 14.85), ha="left", size=9.5)
    dot(ax, 0.82, 12.6, c.gold, 7, marker="D")
    note(ax, "the draw at U = 0.5: $d_n / 2$", (1.1, 12.6), ha="left", size=9.5)
    ax.set(xlim=(0.5, 6.6), ylim=(0, 18))
    ax.set_xticks(n)
    ax.set_yticks([0, 2, 4, 8, 10, 16])
    ax.set_xlabel("failed attempt $n$")
    ax.set_ylabel("seconds before the next attempt")
    return fig


@figure("07-durable-orchestration", "replay-task-windows")
def replay_task_windows(c):
    """Sequence(2): which events each task replays, and which event it matches."""
    fig, ax = canvas(3.3)
    bare(ax)
    rows = [
        ("past task 1", 3, range(1, 3), 5, 'deliver 1, 2; command "1" matches event 5'),
        (
            "past task 2",
            9,
            range(3, 9),
            11,
            'deliver 3 to 8; command "2" matches event 11',
        ),
        (
            "current task",
            15,
            range(9, 15),
            None,
            "deliver 9 to 14; new command CompleteWorkflow",
        ),
    ]
    for r, (name, started, new, match, caption) in enumerate(rows):
        top = 6.4 - r * 2.3
        for e in range(1, 16):
            if e in new:
                fill = tint(c.green, 0.7)
            elif e < new.start:
                fill = tint(c.green, 0.25)
            elif e == match:
                fill = c.gold
            else:
                fill = "none"
            edge = c.ink if e == started else c.line
            ax.add_patch(
                Rectangle(
                    (e - 0.45, top),
                    0.9,
                    0.9,
                    facecolor=fill,
                    edgecolor=edge,
                    lw=1.6 if e == started else 0.7,
                )
            )
            if r == 0:
                note(ax, str(e), (e, 7.65), color=c.muted, size=9)
        note(ax, name, (0.4, top + 0.45), ha="right", size=9.5)
        note(ax, caption, (0.55, top - 0.1), ha="left", va="top", size=9)
    note(ax, "event id", (0.4, 7.65), ha="right", color=c.muted, size=9)
    legend = [
        (tint(c.green, 0.25), c.line, "seen before"),
        (tint(c.green, 0.7), c.line, "delivered now"),
        ("none", c.ink, "its wt_started"),
        (c.gold, c.line, "matched"),
    ]
    for k, (fill, edge, text) in enumerate(legend):
        x = -2.8 + k * 4.6
        ax.add_patch(
            Rectangle((x, -0.75), 0.5, 0.5, facecolor=fill, edgecolor=edge, lw=1)
        )
        note(ax, text, (x + 0.7, -0.5), ha="left", color=c.muted, size=9)
    ax.set(xlim=(-3.2, 15.6), ylim=(-0.9, 8))
    return fig


def b_heap_tree(ax, c, x0, entries, path, caption):
    """A binary heap drawn as a tree over its array, the moved entry's path in gold."""
    spots = {0: (x0, 5.0), 1: (x0 - 1.25, 3.75), 2: (x0 + 1.25, 3.75)}
    spots[3] = (x0 - 1.9, 2.5)
    spots[4] = (x0 - 0.6, 2.5)
    w, h = 1.15, 0.8
    for i in range(1, len(entries)):
        parent = (i - 1) // 2
        (x1, y1), (x2, y2) = spots[parent], spots[i]
        on = (parent, i) in path
        ax.plot(
            [x1, x2],
            [y1, y2],
            color=c.gold if on else c.line,
            lw=3.2 if on else 1.0,
            zorder=1,
            solid_capstyle="round",
        )
    for i, (key, t, seq) in enumerate(entries):
        x, y = spots[i]
        root = i == 0
        cell(
            ax,
            x - w / 2,
            y - h / 2,
            w,
            h,
            c,
            fill=c.green if root else c.card,
            edge=c.green if root else c.line,
        )
        ink = c.paper if root else c.ink
        note(ax, f"{key}  {t} s", (x, y), (0, 5), color=ink, size=10)
        note(ax, f"seq {seq}", (x, y), (0, -7), color=ink, size=9)
    # The same entries as the array the heap keeps.
    cw = 0.9
    left = x0 - cw * 2.5
    for i in range(5):
        x = left + i * cw
        if i < len(entries):
            cell(ax, x, 0.75, cw, 0.6, c, text=entries[i][0], size=10)
        else:
            cell(ax, x, 0.75, cw, 0.6, c, edge=tint(c.line, 0.5))
        note(ax, str(i), (x + cw / 2, 0.75), (0, -8), color=c.muted, size=9)
    note(ax, "array", (left, 1.05), (-5, 0), ha="right", color=c.muted, size=9)
    note(ax, caption, (x0, 6.0), size=10)


@figure("07-durable-orchestration", "timer-heap")
def timer_heap(c):
    """The worked heap after push e(1), then after one pop."""
    fig, ax = canvas(3.5)
    bare(ax)
    pushed = [("e", 1, 5), ("b", 3, 2), ("c", 8, 3), ("a", 5, 1), ("d", 3, 4)]
    popped = [("b", 3, 2), ("d", 3, 4), ("c", 8, 3), ("a", 5, 1)]
    b_heap_tree(ax, c, 2.6, pushed, {(0, 1), (1, 4)}, "after push e(1)")
    b_heap_tree(ax, c, 8.0, popped, {(0, 1)}, "after pop: e fires")
    ax.set(xlim=(-0.2, 10.4), ylim=(0.1, 6.3))
    return fig


@figure("07-durable-orchestration", "saga-unwind")
def saga_unwind(c):
    """The booking saga: three steps forward, then compensations newest first."""
    fig, ax = canvas(2.9)
    bare(ax)
    xs = [0.2, 3.6, 7.0]
    w, h = 2.8, 0.8
    forward = ["gpu.reserve", "data.copy", "job.start"]
    undo = ["gpu.release", "data.delete", "job.stop"]
    for i, (x, name) in enumerate(zip(xs, forward)):
        fill = c.card
        cell(ax, x, 2.2, w, h, c, fill=fill, text=f"$T_{i + 1}$  {name}", size=10)
    for i, (x, name) in enumerate(zip(xs, undo)):
        cell(ax, x, 0.6, w, h, c, fill=c.green_low, edge=c.green)
        note(ax, f"$C_{i + 1}$  {name}", (x + w / 2, 1.0), size=10)
        note(
            ax,
            f"book-1/compensate-{i + 1}",
            (x + w / 2, 0.6),
            (0, -9),
            color=c.muted,
            size=9,
        )
    # Execution order: right along the top, then back left along the bottom.
    for a, b in ((0, 1), (1, 2)):
        arrow(ax, (xs[a] + w + 0.05, 2.6), (xs[b] - 0.05, 2.6), c.ink, 1.2)
    for a, b in ((2, 1), (1, 0)):
        arrow(ax, (xs[a] - 0.05, 1.0), (xs[b] + w + 0.05, 1.0), c.green, 1.6)
    arrow(ax, (xs[2] + w / 2, 2.15), (xs[2] + w / 2, 1.45), c.green, 1.6)
    dot(ax, xs[2] + w - 0.25, 2.6, c.gold, 9, marker="X")
    note(
        ax,
        "fails: QuotaExceeded",
        (xs[2] + w / 2, 1.8),
        (8, 0),
        ha="left",
        size=9,
    )
    order = [(xs[0], 3.0), (xs[1], 3.0), (xs[2], 3.0)]
    order += [(xs[2], 1.4), (xs[1], 1.4), (xs[0], 1.4)]
    for k, (x, y) in enumerate(order, 1):
        note(ax, str(k), (x, y), (2, 7), ha="left", color=c.muted, size=9)
    note(ax, "forward", (0.2, 3.55), ha="left", color=c.muted, size=9.5)
    note(
        ax,
        "compensations, newest first, on Detached()",
        (0.2, -0.05),
        (0, -6),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(0, 10.0), ylim=(-0.4, 3.7))
    return fig


@figure("07-durable-orchestration/09-subprocess-activities", "runner-stop-timeline")
def runner_stop_timeline(c):
    """One drained attempt: periodic beats, a fresh checkpoint, SIGTERM, a flush."""
    fig, ax = canvas(3.0)
    y = lanes(
        ax, ["child process group", "progress.jsonl", "heartbeat details"], c, 9.5
    )
    child, prog, beat = y.values()
    bar(ax, 0, 240, child, c, c.green, height=0.36)
    bar(ax, 200, 240, child, c, c.paper, height=0.36, hatch="////", edge=c.green)
    note(
        ax,
        "SIGTERM to $-$pgid",
        (200, child),
        (-4, 10),
        ha="right",
        va="bottom",
        size=9,
    )
    note(ax, "exit 130", (240, child), (5, 0), ha="left", size=9)
    guide(ax, [200, 200], [beat - 0.55, child + 0.3], c, c.ink)
    note(
        ax,
        "ctx ends: worker drain",
        (200, beat - 0.55),
        (-4, 0),
        ha="right",
        va="top",
        size=9,
    )
    for t, text, ha, dx in (
        (120, "ckpt step-001000", "right", -4),
        (230, "exit ckpt", "left", 6),
    ):
        dot(ax, t, prog, c.gold, 8, marker="D")
        note(ax, text, (t, prog), (dx, 9), ha=ha, size=9)
    old = [0, 50, 100]
    new = [125, 175]
    for t in old:
        dot(ax, t, beat, c.muted, 6)
    for t in new:
        dot(ax, t, beat, c.green, 6)
    dot(ax, 250, beat, c.ink, 7, marker="s")
    note(ax, "step-000500, seeded", (0, beat), (-2, -11), ha="left", size=9)
    note(
        ax,
        "fresh: beat at once",
        (125, beat),
        (-2, 10),
        ha="left",
        size=9,
        color=c.muted,
    )
    note(ax, "flush on\nWithoutCancel", (250, beat), (6, 0), ha="left", size=9)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set(xlim=(-6, 318), ylim=(beat - 1.0, child + 0.55))
    ax.set_xlabel("ms since the attempt started; a beat at least every h = 50 ms")
    return fig


@figure("07-durable-orchestration/09-subprocess-activities", "resume-across-attempts")
def resume_across_attempts(c):
    """The worked activity train-1/3: the resume point carries attempt 1 into 2."""
    fig, ax = canvas(3.2)
    names = ["attempt 1", "attempt 2", "attempt 3", "server's details"]
    y = lanes(ax, names, c, 9.5)
    a1, a2, a3, srv = (y[n] for n in names)
    bar(ax, 0, 3.4, a1, c, c.green, height=0.34)
    dot(ax, 1.6, a1, c.gold, 8, marker="D")
    note(ax, "ckpt step-000500", (1.6, a1), (4, -10), ha="left", va="top", size=9)
    dot(ax, 3.4, a1, c.ink, 8, marker="X")
    note(ax, "exit 75: OOM", (3.4, a1), (6, 0), ha="left", size=9)
    bar(ax, 3.9, 8.2, a2, c, c.green, height=0.34)
    note(ax, "--resume step-000500", (3.9, a2), (0, -10), ha="left", va="top", size=9)
    dot(ax, 7.0, a2, c.gold, 8, marker="D")
    note(ax, "ckpt step-001000", (7.0, a2), (-4, 10), ha="right", va="bottom", size=9)
    note(ax, "DONE.json,\nexit 0", (8.2, a2), (5, 0), ha="left", size=9)
    bar(ax, 8.6, 9.6, a3, c, "none", height=0.34, edge=c.green)
    note(
        ax,
        "finds DONE.json:\nexit 0, no training",
        (8.6, a3),
        (-8, 0),
        ha="right",
        size=9,
    )
    for x0, x1, text, fill, ink in (
        (0, 1.6, "none", tint(c.muted, 0.15), c.muted),
        (1.6, 7.0, "step-000500", c.gold, c.on_gold),
        (7.0, 10, "step-001000", c.green, c.paper),
    ):
        bar(ax, x0, x1, srv, c, fill, height=0.42)
        note(ax, text, ((x0 + x1) / 2, srv), color=ink, size=9.5)
    for x in (1.6, 7.0):
        guide(ax, [x, x], [srv + 0.22, a1 + 0.2], c)
    note(
        ax,
        "every beat of attempt 2 repeats it until a newer one exists",
        (4.3, srv),
        (0, -15),
        color=c.muted,
        size=9,
    )
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set(xlim=(0, 10), ylim=(srv - 0.75, a1 + 0.75))
    return fig


@figure("07-durable-orchestration", "raft-figure-eight")
def raft_figure_eight(c):
    """Figure 8 in three nodes: index 2 of term 2 commits only with the term-4 no-op."""
    fig, ax = canvas(2.6)
    bare(ax)
    t1, t2, t3, t4 = "$t_1$", "$t_2$", "$t_3$", "$t_4$"
    panels = [
        ("saved, term 3", [[t1, t2], [t1], [t1, t3]], 0, "commit 0"),
        ("step 2", [[t1, t2, t4], [t1, t2], [t1, t3]], 0, "commit 0"),
        ("step 4", [[t1, t2, t4], [t1, t2, t4], [t1, t3]], 3, "commit 3"),
    ]
    w, h, gap = 0.82, 0.62, 0.55
    for p, (title, logs, commit, verdict) in enumerate(panels):
        x0 = 1.2 + p * (3 * w + gap)
        note(ax, title, (x0 + 1.5 * w, 3.15), size=10)
        for i in range(3):
            note(ax, str(i + 1), (x0 + (i + 0.5) * w, 2.75), color=c.muted, size=9)
        for row, log in enumerate(logs):
            yb = 2.0 - row * 0.8
            cut = row == 2
            for i, term in enumerate(log):
                committed = i < commit and not cut
                noop = term == t4 and not committed
                fill = c.green if committed else (c.gold if noop else c.card)
                ink = c.paper if committed else (c.on_gold if noop else c.ink)
                if cut:
                    ink = c.muted
                cell(
                    ax,
                    x0 + i * w + 0.04,
                    yb,
                    w - 0.08,
                    h,
                    c,
                    fill=fill,
                    edge=fill if fill != c.card else c.line,
                )
                note(ax, term, (x0 + (i + 0.5) * w, yb + h / 2), color=ink, size=10)
        note(ax, verdict, (x0 + 1.5 * w, -0.2), size=10)
    for row, name in enumerate(["node 1", "node 2", "node 3"]):
        note(
            ax,
            name,
            (1.1, 2.0 - row * 0.8 + h / 2),
            ha="right",
            color=c.muted if row == 2 else c.ink,
            size=9.5,
        )
    note(ax, "cut off", (1.1, 0.4 + h / 2), (0, -12), ha="right", color=c.muted, size=9)
    ax.set(xlim=(0, 1.2 + 3 * (3 * w + gap)), ylim=(-0.5, 3.35))
    return fig


@figure("07-durable-orchestration", "trainrun-segments")
def trainrun_segments(c):
    """Segments(1200, 500) with one eval each, and a kill at step 740."""
    fig, ax = canvas(3.0)
    names = ["segments", "attempt 1", "attempt 2"]
    y = lanes(ax, names, c, 9.5)
    seg, a1, a2 = (y[n] for n in names)
    for x0, x1 in ((0, 500), (500, 1000), (1000, 1200)):
        bar(ax, x0 + 4, x1 - 4, seg, c, c.green, height=0.36)
        ha, at = ("right", x1) if x1 == 1200 else ("center", (x0 + x1) / 2)
        note(ax, f"train-{x1:06d}", (at, seg), (0, 12), ha=ha, size=9)
        dot(ax, x1, seg, c.gold, 9, marker="D")
    for x in (500, 1000):
        note(ax, "eval, then\n30 s timer", (x, seg), (0, -12), va="top", size=9)
    note(ax, "eval", (1200, seg), (0, -12), va="top", size=9)
    bar(ax, 500, 740, a1, c, c.green, height=0.34)
    dot(ax, 740, a1, c.ink, 8, marker="X")
    note(ax, "killed at 740", (740, a1), (7, 0), ha="left", size=9)
    guide(ax, [700, 700], [a2, a1], c, c.ink)
    dot(ax, 700, a1, c.gold, 8, marker="D")
    note(ax, "ckpt 700", (700, a1), (0, 12), size=9)
    bar(ax, 700, 1000, a2, c, c.green, height=0.34)
    bar(ax, 700, 740, a2, c, c.paper, height=0.34, hatch="////", edge=c.green)
    note(ax, "--resume step-000700", (700, a2), (0, -13), ha="left", size=9)
    note(ax, "701 to 740 redone", (700, a2), (-4, 0), ha="right", size=9)
    ax.set_xticks([0, 500, 1000, 1200])
    ax.set(xlim=(-10, 1260), ylim=(a2 - 0.7, seg + 0.6))
    ax.set_xlabel("optimizer step, spec steps = 1200, eval_every = 500")
    return fig


@figure("07-durable-orchestration", "release-canary-burn")
def release_canary_burn(c):
    """Share of route tinystories on v2: canary 0.1, bake 600 s, then the burn check."""
    fig, ax = canvas(3.2)
    ax.axvspan(0, 600, color=tint(c.green, 0.1), lw=0)
    ax.plot([-120, 0, 0, 600], [0, 0, 0.1, 0.1], color=c.green, lw=2)
    ax.plot([600, 600, 720], [0.1, 1, 1], color=c.green, lw=2)
    ax.plot([600, 600, 720], [0.1, 0, 0], color=c.ink, lw=1.4, ls=(0, (4, 2)))
    dot(ax, 600, 0.1, c.gold, 9, marker="D")
    note(
        ax,
        "approve, then canary PUT\nIf-Match routes-7",
        (0, 0.1),
        (5, 26),
        ha="left",
        size=9,
    )
    note(ax, "v1 0.9, v2 0.1", (300, 0.1), (0, -10), va="top", size=9, color=c.muted)
    note(ax, "bake: durable timer, T = 600 s", (300, 0.5), size=9.5, color=c.muted)
    note(ax, "burn query at\n$t_0$ + 600 s", (600, 0.1), (-6, 22), ha="right", size=9)
    note(ax, "B = 0.8 $\\leq$ 14.4:\npromote", (600, 1), (6, -16), ha="left", size=9)
    note(ax, "B = 20.5 > 14.4:\nrestore snapshot", (600, 0), (6, 16), ha="left", size=9)
    ax.set(xlim=(-120, 800), ylim=(-0.04, 1.08))
    ax.set_xticks([0, 200, 400, 600])
    ax.set_yticks([0, 0.1, 0.5, 1], ["0", "0.1", "0.5", "1"])
    ax.set_xlabel("seconds after approval at $t_0$")
    ax.set_ylabel("share of tinystories on v2")
    return fig


# ---------- 10 Containers and Kubernetes ----------


@figure("10-containers-kubernetes", "healthcheck-timeline")
def healthcheck_timeline(c):
    """The gateway HEALTHCHECK: i = 10 s, s = 5 s, r = 3, a hang just after 40 s."""
    fig, ax = canvas(3.1)
    y = lanes(ax, ["checks", "health status"], c)
    # The start period, when a failure would not count.
    ax.axvspan(0, 5, color=tint(c.muted, 0.18), lw=0)
    note(ax, "start\nperiod", (2.5, 1.62), color=c.muted, size=9, va="bottom")
    for t in (10, 20, 30, 40):
        dot(ax, t, y["checks"], c.green, 7)
    for t in (50, 60, 70):
        bar(ax, t, t + 3, y["checks"], c, tint(c.gold, 0.55), height=0.28)
        dot(ax, t, y["checks"], c.ink, 7, marker="x")
    note(
        ax,
        "each fails after\na 3 s timeout",
        (61.5, y["checks"]),
        (0, 11),
        va="bottom",
        size=9,
        color=c.muted,
    )
    bar(ax, 0, 10, y["health status"], c, tint(c.muted, 0.35))
    bar(ax, 10, 73, y["health status"], c, c.green)
    bar(ax, 73, 84, y["health status"], c, c.gold)
    note(ax, "starting", (5, y["health status"]), size=9)
    note(ax, "healthy", (26, y["health status"]), color=c.paper, size=9.5)
    note(
        ax,
        "unhealthy",
        (84, y["health status"]),
        (0, 17),
        ha="right",
        va="bottom",
        size=9.5,
    )
    guide(ax, [41, 41], [-0.45, 1.5], c, c.ink)
    note(ax, "the gateway hangs", (41, 1.5), (0, 4), va="bottom", size=9)
    arrow(ax, (41, -0.52), (73, -0.52), c.ink, 1.0, style="<|-|>", head_size=7)
    note(ax, "about 3 $\\times$ 10 = 30 s", (57, -0.52), (0, -9), size=9)
    ax.set(xlim=(0, 84), ylim=(-0.85, 1.95))
    ax.set_xticks([0, 5, 10, 20, 30, 40, 50, 60, 73])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("seconds after the gateway starts")
    return fig


@figure("10-containers-kubernetes", "pdb-evictions")
def pdb_evictions(c):
    """a = min(u, r) for the gateway with u = 1 and u = 0, and decode with r = 2."""
    fig, ax = canvas(2.6)
    bare(ax)
    rows = [
        (
            "gateway",
            "r = 1, u = 1",
            ["evict"],
            "a = min(1, 1) = 1",
            "the drain evicts it: a short outage",
        ),
        (
            "gateway",
            "r = 1, u = 0",
            ["stay"],
            "a = min(0, 1) = 0",
            "no eviction allowed: the drain hangs",
        ),
        (
            "decode engine",
            "r = 2, u = 1",
            ["evict", "stay"],
            "a = min(1, 2) = 1",
            "one moves, the other keeps serving",
        ),
    ]
    for i, (name, params, pods, formula, outcome) in enumerate(rows):
        y = 2 - i
        note(ax, name, (0, y + 0.13), ha="left", size=9.5)
        note(ax, params, (0, y - 0.17), ha="left", color=c.muted, size=9)
        for k, pod in enumerate(pods):
            x = 2.35 + k * 0.62
            evicted = pod == "evict"
            cell(
                ax,
                x,
                y - 0.24,
                0.5,
                0.48,
                c,
                fill=c.gold if evicted else c.green,
                edge=c.gold if evicted else c.green,
            )
        note(ax, formula, (3.8, y + 0.13), ha="left", size=9.5)
        note(ax, outcome, (3.8, y - 0.17), ha="left", color=c.muted, size=9)
    for k, (fill, text) in enumerate(((c.gold, "evicted"), (c.green, "keeps running"))):
        x = 3.8 + k * 1.75
        cell(ax, x, 2.62, 0.22, 0.2, c, fill=fill, edge=fill)
        note(ax, text, (x + 0.32, 2.72), ha="left", size=9)
    ax.set(xlim=(0, 8.4), ylim=(-0.4, 2.95))
    return fig


@figure("10-containers-kubernetes", "tilt-two-paths")
def tilt_two_paths(c):
    """Save to running: the Go live update takes 2.7 s, the Rust rebuild 82 s."""
    fig, ax = canvas(2.5)
    y = lanes(ax, ["gateway.go edit", "sched.rs edit"], c)
    go, rust = y["gateway.go edit"], y["sched.rs edit"]
    bar(ax, 0, 2.1, go, c, c.green)
    bar(ax, 2.1, 2.7, go, c, c.gold)
    note(
        ax,
        "go build 2.1 s, then sync and restart 0.6 s: about 3 s",
        (2.7, go),
        (5, 0),
        ha="left",
        size=9,
    )
    bar(ax, 0, 70, rust, c, c.green)
    bar(ax, 70, 82, rust, c, c.gold)
    note(ax, "docker build 70 s", (35, rust), (0, 16), va="bottom", size=9)
    note(ax, "load, new Pod,\nreadiness 12 s", (76, rust), (0, -14), va="top", size=9)
    ax.set(xlim=(0, 90), ylim=(-0.95, 1.4))
    ax.set_xticks([0, 10, 20, 30, 40, 50, 60, 70, 82])
    ax.set_xlabel("seconds from save to the new code serving")
    return fig


@figure("10-containers-kubernetes", "ci-job-timeline")
def ci_job_timeline(c):
    """The platform workflow on a pull request: kind-e2e waits on images and unit."""
    fig, ax = canvas(3.0)
    y = lanes(ax, ["lint", "unit", "images", "kind-e2e", "perf-gate"], c)
    bar(ax, 0, 2, y["lint"], c, c.green)
    bar(ax, 0, 6, y["unit"], c, c.green)
    bar(ax, 0, 9, y["images"], c, c.green)
    bar(ax, 0, 9, y["kind-e2e"], c, "none", edge=c.line, hatch="////")
    bar(ax, 9, 18, y["kind-e2e"], c, c.green)
    bar(ax, 18, 22, y["kind-e2e"], c, c.gold)
    note(
        ax,
        "waits on images, unit",
        (4.5, y["kind-e2e"]),
        (0, -13),
        size=8.5,
        color=c.muted,
    )
    note(ax, "tilt ci 9 min", (13.5, y["kind-e2e"]), (0, 12), size=9)
    note(ax, "smoke 4", (20.5, y["kind-e2e"]), (0, 12), size=9)
    note(
        ax,
        "skipped: not a push to main",
        (0, y["perf-gate"]),
        (2, 0),
        ha="left",
        size=9,
        color=c.muted,
    )
    for name, end in (("lint", 2), ("unit", 6), ("images", 9)):
        note(ax, f"pass at {end}", (end, y[name]), (5, 0), ha="left", size=9)
    arrow(
        ax, (9, y["images"] - 0.27), (9, y["kind-e2e"] + 0.3), c.ink, 1.0, head_size=8
    )
    guide(ax, [22, 22], [-0.5, 4.5], c, c.ink)
    note(ax, "wall time 22 min", (22, 4.5), (-3, 0), ha="right", size=9)
    ax.set(xlim=(0, 24), ylim=(-0.5, 4.6))
    ax.set_xticks([0, 2, 6, 9, 18, 22])
    ax.set_xlabel("minutes after the push")
    return fig


@figure("10-containers-kubernetes", "keda-replicas")
def keda_replicas(c):
    """KEDA's replica count for t = 4 between 1 and 6, at d = 17 and d = 3."""
    fig, ax = canvas(3.1)
    ds = list(range(0, 25))
    rs = [min(max(-(-d // 4), 1), 6) for d in ds]
    ax.step(ds, rs, where="mid", color=c.green, lw=1.8)
    for d, r in zip(ds, rs):
        dot(ax, d, r, c.green, 3.5)
    for r, text, x, ha in (
        (1, "$r_{\\min} = 1$", 24, "right"),
        (6, "$r_{\\max} = 6$", 0, "left"),
    ):
        guide(ax, [0, 24], [r, r], c)
        note(ax, text, (x, r), (0, 7), ha=ha, color=c.muted, size=9)
    dot(ax, 17, 5, c.gold, 10, marker="D")
    note(
        ax,
        "burst: $d$ = 17, $\\lceil 17/4 \\rceil$ = 5",
        (17, 5),
        (-8, 6),
        ha="right",
        va="bottom",
        size=9.5,
    )
    dot(ax, 3, 1, c.gold, 10, marker="D")
    note(ax, "drained: $d$ = 3, 1 worker", (3, 1), (10, -12), ha="left", size=9.5)
    ax.set(xlim=(-0.5, 24.5), ylim=(0, 7))
    ax.set_xticks([0, 4, 8, 12, 16, 17, 20, 24])
    ax.set_yticks(range(0, 7))
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("pending activity tasks on queue data, $d$")
    ax.set_ylabel("worker replicas, $r$")
    return fig


# ---------- 11 Observability ----------


@figure("11-observability", "one-trace-spans")
def one_trace_spans(c):
    """The two spans of the worked request, in trace 4bf92f35, nested in time."""
    fig, ax = canvas(2.8)
    names = [
        "client span 00f067aa",
        "gateway.proxy b7ad6b71",
        "POST /v1/completions 5fb1c0a2",
    ]
    y = lanes(ax, names, c, size=9)
    bar(ax, -1.2, 13.6, y[names[0]], c, c.paper, edge=c.line)
    note(
        ax, "the caller, outside the system", (6.2, y[names[0]]), color=c.muted, size=9
    )
    bar(ax, 0, 12.4, y[names[1]], c, c.green)
    note(ax, "CLIENT, forge-gateway", (6.2, y[names[1]]), color=c.paper, size=9)
    bar(ax, 0.6, 11.9, y[names[2]], c, c.gold)
    note(ax, "SERVER, forge-engine", (6.2, y[names[2]]), color=c.on_gold, size=9)
    for x0, x1, label, ha in (
        (0, 0.6, "0.6 ms", "left"),
        (11.9, 12.4, "0.5 ms", "right"),
    ):
        guide(ax, [x1 if ha == "left" else x0] * 2, [-0.4, 1.3], c)
        note(ax, label, ((x0 + x1) / 2, -0.55), size=8.5, color=c.muted)
    ax.set(xlim=(-1.4, 13.8), ylim=(-0.75, 2.45))
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12.4])
    ax.set_xlabel("ms after the request arrives")
    return fig


@figure("11-observability", "trace-ratio-sampling")
def trace_ratio_sampling(c):
    """TraceIDRatioBased for trace 4bf92f35: x / 2^63 = 0.640 against r = 0.25, 0.75."""
    fig, ax = canvas(2.3)
    bare(ax)
    for i, (r, verdict) in enumerate(((0.25, "dropped"), (0.75, "kept"))):
        y = 1 - i
        ax.add_patch(
            Rectangle((0, y - 0.2), 1, 0.4, facecolor="none", edgecolor=c.line, lw=0.8)
        )
        ax.add_patch(
            Rectangle(
                (0, y - 0.2), r, 0.4, facecolor=tint(c.green, 0.55), edgecolor="none"
            )
        )
        note(ax, f"$r$ = {r:g}", (0, y), (-6, 0), ha="right", size=9.5)
        note(ax, verdict, (1, y), (6, 0), ha="left", size=9.5)
    ax.plot([0.640, 0.640], [-0.45, 1.45], color=c.gold, lw=2.2)
    note(
        ax,
        "this trace: $x / 2^{63} \\approx$ 0.640",
        (0.640, 1.45),
        (0, 4),
        va="bottom",
        size=9.5,
    )
    for v in (0, 0.25, 0.5, 0.75, 1):
        note(ax, f"{v:g}", (v, -0.45), (0, -6), va="top", color=c.muted, size=9)
    note(
        ax,
        "keep when $x / 2^{63}$ falls in the shaded part, below $r$",
        (0.5, -0.95),
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(-0.22, 1.18), ylim=(-1.15, 1.8))
    return fig


@figure("11-observability", "ttft-cumulative-buckets")
def ttft_cumulative_buckets(c):
    """Four requests in the TTFT buckets: C(0.5) = 3 of 4, exact at the bound."""
    fig, ax = canvas(3.3)
    bounds = [0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75]
    counts = [0, 1, 1, 2, 2, 2, 3, 4]
    ax.set_xscale("log")
    for b, n in zip(bounds, counts):
        colour = c.gold if b == 0.5 else c.green
        ax.add_patch(
            Rectangle((b / 1.06, 0), b * (1.06 - 1 / 1.06), n, facecolor=colour, lw=0)
        )
        note(ax, f"{n}", (b, n), (0, 7), size=9)
    note(ax, "requests:", (0.017, 5.0), ha="left", size=9, color=c.muted)
    for v in (0.03, 0.07, 0.30, 0.60):
        dot(ax, v, 5.0, c.ink, 7, marker="v")
        note(ax, f"{v:.2f} s", (v, 5.0), (0, 8), size=8.5, va="bottom")
    note(
        ax,
        "$C_{0.5} / C_{+\\infty}$ = 3/4 = 0.75,\nexact because 0.5 is a bound",
        (0.5, 3),
        (-12, 6),
        ha="right",
        va="bottom",
        size=9.5,
    )
    ax.set(xlim=(0.017, 0.85), ylim=(0, 5.7))
    ax.set_xticks(bounds, [f"{b:g}" for b in bounds])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_yticks(range(5))
    ax.set_xlabel("bucket bound le, s")
    ax.set_ylabel("$C_i$: requests $\\leq$ le")
    return fig


@figure("11-observability", "schedule-to-start-p95")
def schedule_to_start_p95(c):
    """Queue data, 100 tasks: the 95th falls in (1, 5], interpolated to 4.11 s."""
    fig, ax = canvas(3.1)
    les = [0, 0.1, 0.5, 1, 5, 10]
    counts = [0, 40, 70, 88, 97, 100]
    ax.plot(les, counts, color=c.green, lw=1.6)
    for x, n in zip(les[1:], counts[1:]):
        dot(ax, x, n, c.green, 6)
    ax.add_patch(Rectangle((1, 88), 4, 9, facecolor=tint(c.gold, 0.35), lw=0))
    p95 = 1 + 4 * 7 / 9
    guide(ax, [0, p95], [95, 95], c, c.ink)
    guide(ax, [p95, p95], [0, 95], c, c.ink)
    dot(ax, p95, 95, c.gold, 9, marker="D")
    note(ax, "95th task", (0, 95), (3, 6), ha="left", size=9)
    note(
        ax,
        "p95 = 1 + 4 $\\times$ 7/9 $\\approx$ 4.11 s",
        (p95, 40),
        (6, 0),
        ha="left",
        size=9.5,
    )
    note(
        ax,
        "bucket (1, 5]:\n88 to 97 tasks",
        (5, 88),
        (6, -14),
        ha="left",
        size=9,
        color=c.muted,
    )
    ax.set(xlim=(0, 10.3), ylim=(0, 106))
    ax.set_xticks([0, 1, 4.11, 5, 10], ["0", "1", "4.11", "5", "10"])
    ax.set_yticks([0, 40, 70, 88, 100])
    ax.tick_params(axis="y", labelsize=9)
    ax.set_xlabel("schedule-to-start bound le, s")
    ax.set_ylabel("tasks $\\leq$ le (cumulative)")
    return fig


# ---------- 12 Incident response and chaos ----------


def d_clock(seconds) -> str:
    """Seconds after 10:00:00 as a clock label."""
    seconds = int(round(seconds))
    return f"10:{seconds // 60:02d}:{seconds % 60:02d}"


@figure("12-incident-response-and-chaos", "decode-kill-detection")
def decode_kill_detection(c):
    """A third of requests slow from the kill until the queue drains: when
    the drill windows and the prod 1 h window cross 0.144."""
    fig, ax = canvas(3.5)
    t = np.linspace(0, 360, 3601)
    kill, ready, drained = 30, 190, 210
    slow = np.where((t >= kill) & (t < drained), 0.33, 0.0)
    step = t[1] - t[0]
    cum = np.concatenate([[0], np.cumsum(slow[1:] * step)])

    def window(w):
        lagged = np.interp(t - w, t, cum, left=0)
        return (cum - lagged) / w

    threshold = 0.144
    ax.axhline(threshold, color=c.gold, lw=1.6)
    ax.plot(t, window(3600), color=c.muted, lw=1.3, ls=(0, (4, 2)))
    ax.plot(t, window(25), color=c.green, lw=1.8)
    ax.plot(t, window(300), color=c.ink, lw=1.6)
    cross = kill + threshold * 300 / 0.33
    dot(ax, cross, threshold, c.ink, 6)
    note(
        ax,
        "0.144 = 14.4 $\\times$ 0.01",
        (327, threshold),
        (0, 3),
        ha="right",
        va="bottom",
        size=9,
    )
    note(ax, "$e$(25 s)", (120, 0.33), (0, 8), color=c.ink, size=10)
    note(ax, "$e$(5 min)", (290, 0.2), (0, 9), color=c.ink, size=10)
    note(
        ax,
        "prod $e$(1 h) < 0.02",
        (84, 0.017),
        (0, 3),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9,
    )
    note(
        ax,
        f"pages at about\n{d_clock(cross)}",
        (cross, threshold),
        (-6, 5),
        ha="right",
        va="bottom",
        size=9.5,
    )
    for x, label in ((kill, "kill"), (ready, "replacement\nReady")):
        guide(ax, [x, x], [0, 0.42], c)
        note(ax, label, (x, 0.42), (0, 3), va="bottom", color=c.muted, size=9)
    deadline = kill + 300
    guide(ax, [deadline, deadline], [0, 0.42], c, c.ink)
    note(ax, "300 s budget", (deadline, 0.42), (0, 3), va="bottom", size=9)
    ax.set(xlim=(0, 360), ylim=(0, 0.42))
    ticks = [0, 120, 240, 360]
    ax.set_xticks(ticks, [d_clock(x)[:5] for x in ticks])
    ax.set_yticks([0, 0.144, 0.33], ["0", "0.144", "0.33"])
    ax.set_xlabel("drill time, a third of requests slow from the kill")
    ax.set_ylabel("slow share over the window")
    return fig


@figure("12-incident-response-and-chaos", "kill9-redeliveries")
def kill9_redeliveries(c):
    """Five kills 30 s apart; each kill's leases come back about V = 30 s
    later, and the 2-minute increase passes 5 at 80 s."""
    fig, (top, ax) = canvas(
        3.6, nrows=2, sharex=True, gridspec_kw={"height_ratios": [1, 3.4]}
    )
    kills = [20, 50, 80, 110, 140]
    bare(top)
    for i, k in enumerate(kills):
        bar(top, k, k + 8, 0, c, c.gold, height=0.7)
        note(top, f"kill {i + 1}", (k + 4, 0.35), (0, 3), va="bottom", size=9)
    note(top, "down 8 s", (150, 0), (0, 0), ha="left", color=c.muted, size=9)
    top.set(ylim=(-0.5, 1.4))
    arrivals = [50, 80, 110, 140, 170]
    adds = [3, 3, 3, 2, 3]
    totals = np.cumsum(adds)
    xs = [0] + arrivals + [185]
    ys = [0] + list(totals) + [totals[-1]]
    ax.step(xs, ys, where="post", color=c.green, lw=1.8)
    for x, add, total in zip(arrivals, adds, totals):
        note(ax, f"+{add}", (x, total), (-4, 6), ha="right", size=9.5)
    ax.axhline(5, color=c.gold, lw=1.4, ls=(0, (4, 2)))
    note(ax, "alert: more than 5 in 2 min", (0, 5), (4, 8), ha="left", size=9.5)
    arrow(ax, (20, 1.4), (50, 1.4), c.muted, 1.0, style="<|-|>", head_size=7)
    note(ax, "V = 30 s", (35, 1.4), (0, 8), color=c.muted, size=9)
    guide(ax, [80, 100], [6, 6], c, c.ink)
    dot(ax, 100, 6, c.ink, 7, marker="D")
    note(
        ax, "for 20 s: page at 100 s", (100, 6), (6, -16), ha="left", va="top", size=9.5
    )
    ax.set(xlim=(0, 185), ylim=(0, 15.5))
    ax.set_xticks([0, 20, 50, 80, 100, 140, 170])
    ax.set_yticks([0, 3, 5, 6, 9, 11, 14])
    ax.set_xlabel("seconds after the drill starts")
    ax.set_ylabel("redeliveries")
    return fig


@figure("12-incident-response-and-chaos", "poison-retry-schedule")
def poison_retry_schedule(c):
    """Five panics with waits of 1, 2, 4 and 8 s, the dead letter at 15 s,
    and the page at most 45 s after the first failure."""
    fig, ax = canvas(2.9)
    y = lanes(ax, ["attempts", "dead-letter queue", "page"], c)
    attempts = [0, 1, 3, 7, 15]
    for a, b in zip(attempts, attempts[1:]):
        bar(ax, a, b, y["attempts"], c, tint(c.muted, 0.3), height=0.36)
    for b, a in zip([4, 8], [3, 7]):
        note(
            ax,
            f"wait {b} s",
            (a + b / 2, y["attempts"]),
            (0, -12),
            size=9,
            color=c.muted,
        )
    for a in attempts:
        dot(ax, a, y["attempts"], c.ink, 7, marker="X")
    note(
        ax, "5 attempts, each panics", (15, y["attempts"]), (10, 0), ha="left", size=9.5
    )
    bar(ax, 15, 48, y["dead-letter queue"], c, c.gold, height=0.36)
    note(
        ax,
        "A = 5 reached: 1 dead letter at 15 s",
        (15, y["dead-letter queue"]),
        (0, 12),
        ha="left",
        size=9.5,
    )
    bar(ax, 30, 45, y["page"], c, tint(c.green, 0.3), height=0.36)
    note(ax, "scrape sees it\nby 30 s", (30, y["page"]), (-6, 0), ha="right", size=9)
    dot(ax, 45, y["page"], c.green, 9, marker="D")
    note(ax, "for 15 s: fires\nby 45 s", (45, y["page"]), (-8, 15), ha="right", size=9)
    ax.set(xlim=(-1.5, 48), ylim=(-0.6, 2.75))
    ax.set_xticks([0, 3, 7, 15, 30, 45])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_xlabel("seconds after attempt 1 (backoff without jitter)")
    return fig


@figure("12-incident-response-and-chaos", "kv-v2-compatibility")
def kv_v2_compatibility(c):
    """Which reader reads which block format: a v1-only reader refuses v2."""
    fig, ax = canvas(2.8)
    bare(ax)
    ax.set_aspect("equal")
    w, h = 2.4, 0.9
    cols = ["v1 block\nf16", "v2 block\nE4M3 + scale"]
    rows = ["v2 reader", "v1-only reader"]
    for j, label in enumerate(cols):
        note(
            ax,
            label,
            (j * (w + 0.15) + w / 2, 2 * (h + 0.12) + 0.05),
            va="bottom",
            size=9.5,
        )
    for i, label in enumerate(rows):
        note(ax, label, (-0.15, i * (h + 0.12) + h / 2), ha="right", size=9.5)
    for i in range(2):
        for j in range(2):
            fails = i == 1 and j == 1
            cell(
                ax,
                j * (w + 0.15),
                i * (h + 0.12),
                w,
                h,
                c,
                fill=tint(c.gold, 0.45) if fails else tint(c.green, 0.22),
                edge=c.gold if fails else c.green,
                text="FAILED_PRECONDITION" if fails else "reads",
                size=9.5,
            )
    note(
        ax,
        "same block hash in both formats",
        (w + 0.075, -0.3),
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-2.0, 2 * w + 0.2), ylim=(-0.5, 2.6))
    return fig


@figure("12-incident-response-and-chaos", "api-v2-cohort-average")
def api_v2_cohort_average(c):
    """A 5% failure in a 10% cohort is a 0.5% blip over all traffic."""
    fig, ax = canvas(2.9)
    ax.add_patch(
        Rectangle((90, 0), 10, 5, facecolor=c.gold, edgecolor="none", zorder=3)
    )
    ax.add_patch(
        Rectangle(
            (0, 0), 100, 0.5, facecolor=tint(c.green, 0.25), edgecolor="none", zorder=2
        )
    )
    ax.plot([0, 100], [0.5, 0.5], color=c.green, lw=1.6, zorder=4)
    guide(ax, [90, 90], [0, 5.6], c)
    note(ax, "v2 cohort: 5% fail", (90, 5), (-6, -2), ha="right", va="top", size=9.5)
    note(ax, "averaged over all traffic: 0.5%", (45, 0.5), (0, 8), size=9.5)
    note(ax, "same area: the same failed requests", (45, 2.6), color=c.muted, size=9.5)
    ax.set(xlim=(0, 100), ylim=(0, 5.6))
    ax.set_xticks([0, 45, 95], ["0", "v1 cohort, 90%", "v2, 10%"])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.5, 5], ["0", "0.5", "5"])
    ax.set_xlabel("share of traffic")
    ax.set_ylabel("failed requests, %")
    return fig


@figure("12-incident-response-and-chaos", "bisect-halving")
def bisect_halving(c):
    """git bisect over 200 commits: each measurement halves the range."""
    fig, ax = canvas(3.5)
    bad_at = 137
    lo, hi = 0, 200
    rows = [(lo, hi, None)]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if mid >= bad_at:
            hi = mid
        else:
            lo = mid
        rows.append((lo, hi, mid))
    names = ["start"] + [f"measure {i}" for i in range(1, len(rows))]
    y = lanes(ax, names, c, size=9)
    for name, (a, b, mid) in zip(names, rows):
        ax.plot([0, 200], [y[name]] * 2, color=c.rule, lw=1, zorder=1)
        bar(ax, a, b, y[name], c, c.green, height=0.5)
        if b - a > 1:
            note(ax, f"{b - a}", (b, y[name]), (5, 0), ha="left", size=9)
        if mid is not None:
            dot(ax, mid, y[name] + 0.42, c.ink, 4, marker="v")
    last = rows[-1][1]
    dot(ax, last, y[names[-1]], c.gold, 9, marker="D")
    note(ax, "first bad commit", (last, y[names[-1]]), (-10, 0), ha="right", size=9.5)
    note(
        ax,
        f"{len(rows) - 1} measurements, about $\\log_2 200 = 7.6$",
        (0, y["start"]),
        (0, 19),
        ha="left",
        size=9.5,
    )
    ax.set(xlim=(0, 215), ylim=(-0.6, len(rows) + 0.3))
    ax.set_xticks([0, 200], ["known good", "known bad"])
    ax.set_xlabel("200 commits; the bar is the range still suspect")
    return fig


@figure("12-incident-response-and-chaos", "runaway-agent-trace")
def runaway_agent_trace(c):
    """A looping run in its trace: the same tool fails each iteration until
    max_iterations = 8 stops the run."""
    fig, ax = canvas(2.8)
    y = lanes(ax, ["agent.run", "agent.llm_call", "agent.tool"], c)
    n = 8
    bar(ax, 0, n, y["agent.run"], c, tint(c.green, 0.3), height=0.42)
    note(ax, "tl.agent.iterations = 8", (n / 2, y["agent.run"]), size=9.5)
    for i in range(n):
        bar(ax, i + 0.04, i + 0.56, y["agent.llm_call"], c, c.green, height=0.42)
        bar(ax, i + 0.6, i + 0.96, y["agent.tool"], c, c.muted, height=0.42)
        dot(ax, i + 0.78, y["agent.tool"] - 0.42, c.gold, 6, marker="X")
    note(
        ax,
        "same tool, same arguments; outcome error",
        (n / 2, y["agent.tool"]),
        (0, -24),
        color=c.muted,
        size=9.5,
    )
    guide(ax, [n, n], [-0.9, 2.5], c, c.ink)
    note(
        ax,
        "stopped:\nmax_iterations",
        (n, 2.5),
        (-4, 0),
        ha="right",
        va="bottom",
        size=9.5,
    )
    ax.set(xlim=(0, 8.3), ylim=(-1.1, 3.15))
    ax.set_xticks([i + 0.5 for i in range(n)], [str(i + 1) for i in range(n)])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("iteration")
    return fig


@figure("12-incident-response-and-chaos", "wal-quota")
def wal_quota(c):
    """WAL bytes climb past the 80% alert to the 2 GiB quota; appends are
    rejected while reads work, until the cap is raised."""
    fig, ax = canvas(3.2)
    quota, alert, raised, volume = 2.0, 1.6, 2.5, 3.1
    full_at, raise_at, end = 4.5, 9.5, 12.0
    t1 = np.linspace(0, full_at, 50)
    ax.plot(t1, 1.0 + (quota - 1.0) * t1 / full_at, color=c.green, lw=1.8)
    ax.plot([full_at, raise_at], [quota, quota], color=c.green, lw=1.8)
    ax.plot([raise_at, end], [quota, quota + 0.33], color=c.green, lw=1.8)
    ax.plot([0, raise_at], [quota, quota], color=c.ink, lw=1.2)
    ax.plot([raise_at, raise_at, end], [quota, raised, raised], color=c.ink, lw=1.2)
    ax.axhline(alert, color=c.gold, lw=1.4, ls=(0, (4, 2)))
    ax.axhline(volume, color=c.muted, lw=1.0, ls=(0, (2, 2)))
    cross = full_at * (alert - 1.0) / (quota - 1.0)
    dot(ax, cross, alert, c.gold, 8, marker="D")
    note(ax, "alert at 80%: 1.6 GiB", (end, alert), (0, -9), ha="right", size=9.5)
    note(ax, "wal_max_bytes 2 GiB", (0.1, quota), (0, 7), ha="left", size=9.5)
    note(ax, "volume size", (end, volume), (0, 7), ha="right", color=c.muted, size=9)
    for x in np.linspace(full_at + 0.5, raise_at - 0.5, 5):
        dot(ax, x, quota + 0.12, c.ink, 6, marker="x")
    note(
        ax,
        "appends rejected:\nRESOURCE_EXHAUSTED",
        ((full_at + raise_at) / 2, quota + 0.2),
        (0, 2),
        va="bottom",
        size=9,
    )
    note(
        ax,
        "reads still work",
        ((full_at + raise_at) / 2, quota),
        (0, -9),
        va="top",
        color=c.muted,
        size=9,
    )
    note(
        ax,
        "cap raised:\nwrites resume",
        (raise_at, raised),
        (4, 6),
        ha="left",
        va="bottom",
        size=9,
    )
    note(
        ax,
        "tl_durable_wal_bytes",
        (3.0, 1.0 + 3.0 / full_at),
        (8, -8),
        ha="left",
        va="top",
        size=9.5,
    )
    ax.set(xlim=(0, end), ylim=(0.8, 3.35))
    ax.set_xticks([])
    ax.set_yticks([1.0, 1.6, 2.0], ["1", "1.6", "2"])
    ax.set_xlabel("time")
    ax.set_ylabel("WAL size, GiB")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
