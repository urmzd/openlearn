#!/usr/bin/env python3
"""Draw the teaching figures of the Systems Engineering book.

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

    uv run --group figures python scripts/figures/systems.py \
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
from matplotlib.patches import Circle, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/systems", salt="openlearn-systems")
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


# ---------- 01 System design ----------


@figure("01-system-design", "consistent-hashing")
def consistent_hashing(c):
    """Four nodes own three keys each; node E takes two of the twelve."""
    fig, ax = canvas(4.2)
    bare(ax)
    ax.set_aspect("equal")

    def xy(deg, r=1.0):
        t = math.radians(deg)
        return r * math.sin(t), r * math.cos(t)

    ax.add_patch(Circle((0, 0), 1, fill=False, ec=c.line, lw=1.2))
    nodes = {"A": 30, "B": 120, "C": 210, "D": 300}
    keys = [320, 345, 10, 50, 75, 100, 140, 165, 190, 230, 255, 280]
    new = 90
    moved = [k for k in keys if 30 < k < new]
    # The arc that E takes over, from A to E.
    arc = np.linspace(30, new, 60)
    ax.plot(*np.array([xy(d) for d in arc]).T, color=c.gold, lw=5, alpha=0.9, zorder=2)
    for k in keys:
        colour = c.gold if k in moved else c.muted
        dot(ax, *xy(k), colour, 6.5 if k in moved else 5)
    for name, deg in nodes.items():
        dot(ax, *xy(deg), c.green, 11)
        note(ax, name, xy(deg, 1.2), color=c.ink, size=12)
    dot(ax, *xy(new), c.ink, 11, marker="D")
    note(ax, "E (new)", xy(new, 1.27), color=c.ink, size=12, ha="left")
    note(ax, "12 keys, 4 nodes", (0, 0.18), color=c.ink)
    note(ax, "adding E moves only", (0, -0.06), color=c.muted)
    note(ax, "the 2 gold keys, from B", (0, -0.24), color=c.muted)
    note(ax, "a key belongs to the next node clockwise", (0, -1.42), color=c.muted)
    ax.set(xlim=(-1.55, 1.75), ylim=(-1.55, 1.42))
    return fig


@figure("01-system-design", "ttft-budget")
def ttft_budget(c):
    """The itemised TTFT budget of the model design: 366 ms of 500."""
    fig, ax = canvas(2.6)
    parts = [
        ("gateway", 2, c.ink),
        ("prefill queueing (p95)", 200, c.gold),
        ("prefill", 128, c.green),
        ("KV push", 6, c.ink),
        ("first decode step", 30, c.muted),
    ]
    x = 0
    # Label side (above or below the bar) and alignment for each part.
    places = [(-1, "left"), (1, "center"), (-1, "center"), (1, "center"), (-1, "left")]
    for (name, ms, colour), (side, ha) in zip(parts, places):
        bar(ax, x, x + ms, 0, c, colour, height=0.6)
        mid = x + ms / 2
        ax.plot([mid, mid], [0.3 * side, 0.55 * side], color=c.line, lw=0.7)
        anchor = x if ha == "left" else mid
        note(
            ax,
            f"{name}\n{ms} ms",
            (anchor, 0.6 * side),
            (0, 2 * side),
            ha=ha,
            va="bottom" if side > 0 else "top",
            size=9.5,
        )
        x += ms
    guide(ax, [500, 500], [-0.45, 1.3], c, c.ink)
    guide(ax, [366, 366], [-0.45, 0.45], c)
    note(ax, "objective 500 ms", (500, 1.3), (0, 3), ha="right", va="bottom", size=9.5)
    note(ax, "headroom\n134 ms", (433, 0), color=c.muted, size=9.5)
    ax.set(xlim=(-8, 510), ylim=(-1.45, 1.6))
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 100, 200, 300, 366, 500])
    ax.set_xlabel("time to first token, ms")
    return fig


# ---------- 03 RPC and protocols ----------


@figure("03-rpc-and-protocols", "grpc-call-types")
def grpc_call_types(c):
    """The four gRPC call shapes as messages between client and server."""
    fig, axes = canvas(4.4, nrows=4, sharex=True)
    shapes = [
        ("Unary", [0.5], [1.6]),
        ("Server streaming", [0.5], [1.4, 2.2, 3.0, 3.8]),
        ("Client streaming", [0.5, 1.3, 2.1, 2.9], [3.8]),
        ("Bidirectional", [0.5, 1.7, 2.9], [1.1, 2.3, 3.5]),
    ]
    for ax, (name, requests, responses) in zip(axes, shapes):
        bare(ax)
        for y in (1, 0):
            ax.plot([0, 4.6], [y, y], color=c.line, lw=0.8)
        note(ax, "client", (0, 1), (-6, 0), ha="right", color=c.muted, size=9)
        note(ax, "server", (0, 0), (-6, 0), ha="right", color=c.muted, size=9)
        note(ax, name, (-0.75, 0.5), ha="right", size=10.5)
        for t in requests:
            arrow(ax, (t, 1), (t + 0.35, 0), c.green, 1.6)
        for t in responses:
            arrow(ax, (t, 0), (t + 0.35, 1), c.ink, 1.2)
        ax.set(xlim=(-2.6, 4.7), ylim=(-0.2, 1.2))
    note(axes[0], "request", (3.0, 1.0), (0, 9), color=c.green, size=9)
    note(axes[0], "response", (4.0, 1.0), (0, 9), color=c.ink, size=9)
    arrow(axes[-1], (-0.1, -0.5), (4.6, -0.5), c.muted, 0.8)
    note(axes[-1], "time", (4.6, -0.5), (0, -8), ha="right", color=c.muted, size=9)
    return fig


# ---------- 06 Distributed data and caching ----------


@figure("06-distributed-data-and-caching", "quorum-overlap")
def quorum_overlap(c):
    """With N = 5, R + W > N forces a shared replica; R + W <= N does not."""
    fig, axes = canvas(3.3, nrows=2)
    cases = [
        ("W = 3, R = 3: 6 > 5, the read meets the write", [0, 1, 2], [2, 3, 4]),
        ("W = 2, R = 2: 4 $\\leq$ 5, the read can miss it", [0, 1], [3, 4]),
    ]
    for ax, (title, writes, reads) in zip(axes, cases):
        bare(ax)
        ax.set_aspect("equal")
        for i in range(5):
            for row, chosen, colour in ((1, writes, c.green), (0, reads, c.gold)):
                on = i in chosen
                ax.add_patch(
                    Rectangle(
                        (i * 1.2, row * 1.0),
                        0.9,
                        0.75,
                        facecolor=colour if on else "none",
                        edgecolor=colour if on else c.line,
                        lw=1,
                    )
                )
            note(ax, f"r{i + 1}", (i * 1.2 + 0.45, -0.25), color=c.muted, size=9)
        both = set(writes) & set(reads)
        for i in both:
            ax.add_patch(
                Rectangle(
                    (i * 1.2 - 0.12, -0.1),
                    1.14,
                    1.95,
                    fill=False,
                    ec=c.ink,
                    lw=1.4,
                    ls=(0, (3, 2)),
                )
            )
        note(ax, "write acks", (0, 1.375), (-8, 0), ha="right", size=9.5)
        note(ax, "read asks", (0, 0.375), (-8, 0), ha="right", size=9.5)
        note(ax, title, (2.85, 2.2), size=10)
        ax.set(xlim=(-2.2, 6.2), ylim=(-0.5, 2.5))
    return fig


# ---------- 07 Durable orchestration ----------


@figure("07-durable-orchestration", "lease-timeline")
def lease_timeline(c):
    """Task a in queue data, V = 30 s, M = 3: the worked table as lanes."""
    fig, ax = canvas(3.4)
    lanes = [
        "attempt 1, token 1",
        "waiting to retry",
        "attempt 2, token 3",
        "attempt 3, token 4",
        "after redrive: attempt 1, token 5",
    ]
    ys = list(range(len(lanes)))[::-1]
    y = dict(zip(lanes, ys))
    bar(ax, 0, 10, y[lanes[0]], c, c.green)
    note(ax, "Fail at 10", (10, y[lanes[0]]), (5, 0), ha="left", size=9)
    bar(ax, 10, 15, y[lanes[1]], c, tint(c.muted, 0.35))
    note(ax, "visible at 15", (15, y[lanes[1]]), (5, 0), ha="left", size=9)
    bar(ax, 15, 45, y[lanes[2]], c, c.green)
    note(
        ax, "late Complete: ErrLeaseLost", (45, y[lanes[2]]), (14, 0), ha="left", size=9
    )
    dot(ax, 45, y[lanes[2]], c.ink, 7, marker="x")
    bar(ax, 45, 75, y[lanes[3]], c, c.green)
    dot(ax, 75, y[lanes[3]], c.gold, 9, marker="D")
    note(ax, "3 $\\geq$ M: dead-lettered", (75, y[lanes[3]]), (9, 0), ha="left", size=9)
    bar(ax, 75, 105, y[lanes[4]], c, c.green)
    for x in (45, 75):
        guide(ax, [x, x], [-0.6, 4.6], c)
        note(ax, "expiry", (x, 4.6), (0, 6), color=c.muted, size=9)
    ax.set_yticks(ys, lanes)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 128), ylim=(-0.6, 4.95))
    ax.set_xticks([0, 15, 45, 75, 105])
    ax.set_xlabel("seconds, fake clock")
    return fig


# ---------- 08 Search and indexing ----------


@figure("08-search-and-indexing", "bm25-saturation")
def bm25_saturation(c):
    """The BM25 TF factor saturates at k1 + 1; raw TF grows without bound."""
    fig, ax = canvas(3.4)
    f = np.linspace(0, 20, 400)
    ax.plot(f, f, color=c.muted, lw=1.2)
    note(ax, "raw TF: $f$", (3.9, 3.9), (-6, 4), ha="right", color=c.muted)
    for k1, colour in ((2.0, c.ink), (1.2, c.green)):
        ax.plot(f, f * (k1 + 1) / (f + k1), color=colour, lw=1.8)
        guide(ax, [0, 20], [k1 + 1, k1 + 1], c)
        note(
            ax,
            f"$k_1 = {k1:g}$: ceiling {k1 + 1:g}",
            (20, k1 + 1),
            (0, 7),
            ha="right",
            color=colour,
        )
    fb = np.arange(1, 21)
    ax.step(
        np.concatenate([[0], fb]),
        np.concatenate([[0], np.ones(20)]),
        where="post",
        color=c.gold,
        lw=1.6,
    )
    note(
        ax,
        "$k_1 = 0$: present or absent",
        (20, 1),
        (0, -9),
        ha="right",
        color=c.ink,
        size=9.5,
    )
    for x in (1, 2):
        dot(ax, x, x * 2.2 / (x + 1.2), c.green, 5)
    note(
        ax,
        "2nd occurrence: 1 $\\rightarrow$ 1.38",
        (2, 2 * 2.2 / 3.2),
        (8, -10),
        ha="left",
        size=9.5,
    )
    dot(ax, 20, 20 * 2.2 / 21.2, c.green, 5)
    note(ax, "20th: + 0.006", (20, 20 * 2.2 / 21.2), (-4, -11), ha="right", size=9.5)
    ax.set(xlim=(0, 20.5), ylim=(0, 4))
    ax.set_xticks([0, 1, 2, 5, 10, 15, 20])
    ax.set_yticks([0, 1, 2, 2.2, 3, 4])
    ax.set_xlabel("term count in the document, $f(q, D)$")
    ax.set_ylabel("TF factor, $|D| = $ avgdl")
    return fig


# ---------- 09 Cloud native ----------


@figure("09-cloud-native", "release-strategies")
def release_strategies(c):
    """Share of traffic on the new version: canary steps against a switch."""
    fig, ax = canvas(3.0)
    t = [0, 1, 1, 3, 3, 5, 5, 7]
    canary = [0, 0, 10, 10, 50, 50, 100, 100]
    ax.plot(t, canary, color=c.green, lw=2)
    ax.plot([0, 4, 4, 7], [0, 0, 100, 100], color=c.ink, lw=1.4, ls=(0, (4, 2)))
    note(
        ax,
        "canary: 10%, watch,\nthen widen",
        (1.1, 10),
        (6, 12),
        ha="left",
        color=c.green,
        va="bottom",
    )
    note(
        ax,
        "blue-green: all traffic\nswitches at once",
        (4, 70),
        (6, 0),
        ha="left",
        color=c.ink,
    )
    for x0, x1 in ((1, 3), (3, 5)):
        note(ax, "metrics hold?", ((x0 + x1) / 2, 0), (0, -9), color=c.muted, size=9)
    ax.set(xlim=(0, 7), ylim=(-12, 108))
    ax.set_xticks([])
    ax.set_yticks([0, 10, 50, 100])
    ax.set_xlabel("time")
    ax.set_ylabel("traffic on the new version, %")
    return fig


# ---------- 10 Containers and Kubernetes ----------


@figure("10-containers-kubernetes", "rolling-update")
def rolling_update(c):
    """maxSurge 1, maxUnavailable 0 on one replica: surge, wait, then stop."""
    fig, axes = canvas(3.6, nrows=2, sharex=True)
    cases = [
        ("new Pod becomes ready", True),
        ("new Pod never becomes ready", False),
    ]
    for ax, (title, ready) in zip(axes, cases):
        bare(ax)
        note(ax, "old Pod", (0, 1), (-6, 0), ha="right", size=9.5)
        note(ax, "new Pod", (0, 0), (-6, 0), ha="right", size=9.5)
        note(ax, title, (0, 1.6), ha="left", size=10.5)
        if ready:
            bar(ax, 0, 6, 1, c, c.green)
            bar(ax, 2, 4, 0, c, "none", edge=c.green, hatch="////")
            bar(ax, 4, 10, 0, c, c.green)
            guide(ax, [4, 4], [-0.3, 1.3], c)
            note(
                ax,
                "surge: +1 Pod",
                (2, 0.5),
                (-4, 0),
                ha="right",
                color=c.muted,
                size=9,
            )
            note(ax, "ready: old Pod stops", (4, 0.5), (4, 0), ha="left", size=9)
        else:
            bar(ax, 0, 10, 1, c, c.green)
            bar(ax, 2, 10, 0, c, "none", edge=c.muted, hatch="////")
            note(
                ax,
                "not ready: the rollout stalls, the old Pod keeps serving",
                (2, 0.5),
                (4, 0),
                ha="left",
                color=c.muted,
                size=9,
            )
        guide(ax, [2, 2], [-0.3, 1.3], c)
        ax.set(xlim=(-1.6, 10.2), ylim=(-0.4, 1.85))
    legend = [(c.green, None, "serving"), ("none", "////", "not ready")]
    for i, (fc, hatch, text) in enumerate(legend):
        x = 6.6 + i * 1.9
        axes[0].add_patch(
            Rectangle(
                (x, 1.48),
                0.4,
                0.24,
                facecolor=fc,
                edgecolor=c.green,
                hatch=hatch,
                lw=0.8,
            )
        )
        note(axes[0], text, (x + 0.5, 1.6), ha="left", size=9)
    return fig


# ---------- 11 Observability ----------


def window_ratio(t, start, end, w):
    """Fraction of the window (t - w, t] that falls in the outage [start, end)."""
    lo = np.maximum(t - w, start)
    hi = np.minimum(t, end)
    return np.clip(hi - lo, 0, None) / w


@figure("11-observability", "burn-rate-outage")
def burn_rate_outage(c):
    """Total outage 10:00 to 11:00 at o = 0.995: both windows against 0.072."""
    fig, ax = canvas(3.5)
    t = np.linspace(-10, 130, 2801)
    long = window_ratio(t, 0, 60, 60)
    short = window_ratio(t, 0, 60, 5)
    threshold = 14.4 * 0.005
    fires, clears, long_clears = 0.072 * 60, 60 + 5 * (1 - 0.072), 60 + 60 * (1 - 0.072)
    ax.axvspan(fires, clears, color=tint(c.green, 0.13), lw=0)
    ax.plot(t, short, color=c.green, lw=1.8)
    ax.plot(t, long, color=c.ink, lw=1.6)
    ax.axhline(threshold, color=c.gold, lw=1.6)
    note(
        ax, "threshold 14.4 $\\times$ 0.005 = 0.072", (39, threshold), (0, 8), size=9.5
    )
    note(ax, "$e$(5 min)", (30, 1), (0, 8), color=c.green)
    note(ax, "$e$(1 h)", (66, 0.92), (8, 0), ha="left", color=c.ink)
    note(ax, "page fires\n10:04:20", (fires, 0.75), (5, 0), ha="left", size=9.5)
    note(ax, "page clears\n11:05", (clears, 0.3), (5, 0), ha="left", size=9.5)
    guide(ax, [long_clears, long_clears], [0, 0.42], c)
    note(
        ax,
        "a 1 h window alone\nwould page until 11:56",
        (long_clears, 0.42),
        (0, 4),
        va="bottom",
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(-10, 130), ylim=(0, 1.12))
    ax.set_xticks([0, 30, 60, 90, 120], ["10:00", "10:30", "11:00", "11:30", "12:00"])
    ax.set_yticks([0, 0.072, 0.5, 1], ["0", "0.072", "0.5", "1"])
    ax.set_xlabel("outage from 10:00 to 11:00")
    ax.set_ylabel("error ratio over the window")
    return fig


@figure("11-observability", "heatmap-column")
def heatmap_column(c):
    """One minute of TTFT buckets: correct cells against stacked cumulative rates."""
    fig, ax = canvas(3.6)
    bare(ax)
    rows = [
        "$\\leq$ 0.1",
        "0.1 to 0.25",
        "0.25 to 0.5",
        "0.5 to 0.75",
        "0.75 to 1.0",
        "> 1.0",
    ]
    cells = [5.0, 4.0, 0.5, 0.0, 0.4, 0.1]
    stacked = [5.0, 9.0, 9.5, 9.5, 9.9, 10.0]
    for col, (values, title) in enumerate(
        ((cells, "format: heatmap"), (stacked, "format: time series"))
    ):
        x = 2.4 + col * 3.9
        note(ax, title, (x + 1, 6.25), size=10)
        for i, v in enumerate(values):
            ax.add_patch(
                Rectangle(
                    (x, i),
                    2,
                    0.92,
                    facecolor=tint(c.green, 0.06 + 0.84 * v / 10),
                    edgecolor=c.line,
                    lw=0.6,
                )
            )
            ink = c.paper if v >= 6 else c.ink
            note(ax, f"{v:.1f}", (x + 1, i + 0.46), color=ink, size=10)
    for i, label in enumerate(rows):
        note(ax, label, (2.2, i + 0.46), ha="right", size=9.5)
    note(ax, "TTFT bucket, s", (0.5, 6.25), size=9.5, color=c.muted)
    ax.plot([2.3, 4.5], [3, 3], color=c.gold, lw=2.2)
    note(ax, "p95 = 0.5 s", (4.5, 3), (2, 7), ha="left", size=9.5)
    ax.plot([4.55, 4.7, 4.7, 4.55], [4.05, 4.05, 5.87, 5.87], color=c.ink, lw=1)
    note(ax, "second mode", (4.7, 5.35), (3, 0), ha="left", size=9)
    note(ax, "0.5 per s (5%)", (4.7, 4.75), (3, 0), ha="left", size=9)
    note(ax, "requests per second in each cell", (5.35, -0.45), color=c.muted, size=9.5)
    ax.set(xlim=(0, 8.5), ylim=(-0.8, 6.6))
    return fig


# ---------- 12 Incident response ----------


@figure("12-incident-response-and-chaos", "crashloop-backoff")
def crashloop_backoff(c):
    """CrashLoopBackOff with r = 2 s: waits double from 10 s and cap at 300 s."""
    fig, ax = canvas(3.4)
    starts = [0, 12, 34, 76, 158, 320, 622]
    waits = [10, 20, 40, 80, 160, 300]
    xs = starts + [650]
    ax.step(xs, list(range(len(starts))) + [6], where="post", color=c.green, lw=1.8)
    for k, s in enumerate(starts):
        dot(ax, s, k, c.ink, 4.5)
    for k, (s, d) in enumerate(zip(starts[:-1], waits)):
        if d >= 160:
            note(ax, f"wait {d} s", (s + 2 + d / 2, k), (0, 7), size=9.5)
    note(
        ax,
        "waits double from 10 s:\n10, 20, 40, 80, 160,\nthen the 300 s cap",
        (14, 5.9),
        ha="left",
        va="top",
        size=9.5,
    )
    guide(ax, [180, 180], [0, 4], c, c.gold)
    dot(ax, 180, 4, c.gold, 8)
    note(ax, "10:03:00: RESTARTS 4", (180, 4), (6, -8), ha="left", va="top", size=9.5)
    ax.set(xlim=(0, 650), ylim=(0, 6.6))
    ax.set_xticks([0, 76, 180, 320, 622])
    ax.tick_params(axis="x", labelsize=9)
    ax.set_yticks(range(7))
    ax.set_xlabel("seconds after the fault (each attempt runs 2 s)")
    ax.set_ylabel("RESTARTS")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
