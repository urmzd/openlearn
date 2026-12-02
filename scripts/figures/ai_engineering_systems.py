#!/usr/bin/env python3
"""Draw the teaching figures of AI Engineering, chapters 20 to 38.

These chapters cover serving, routing, gateways, retrieval, agents,
evaluation, and responsible release. Every figure is drawn from code, with the
numbers of the lesson it sits in, and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of boxes and arrows in
the same chapters are D2 files, rendered by scripts/figures/d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/ai_engineering_systems.py \
        --fonts /tmp/instrument-sans

Instrument Sans has no Greek letters, arrows or mathematical operators. Labels
that need them use mathtext, which takes those glyphs from STIX Sans.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/ai-engineering", salt="openlearn-ai-engineering-systems")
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


def arrow(ax, tail, head, color, width=1.2, style="-|>", head_size=10):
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


def dot(ax, x, y, color, size=5.0, hollow=False):
    ax.plot(
        [x],
        [y],
        "o",
        ms=size,
        color=color,
        mfc="none" if hollow else color,
        mew=1.4,
        clip_on=False,
        zorder=6,
    )


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


def cell(ax, x, y, w, h, c, kind, text="", text_color=None, size=None):
    """A box in a grid. `kind` is a role: green, gold, soft, empty or idle."""
    styles = {
        "green": (c.green, c.green, c.paper),
        "gold": (c.gold, c.gold, c.on_gold),
        "soft": (c.green_low, c.green, c.ink),
        "plain": (c.card, c.line, c.ink),
        "empty": ("none", c.line, c.muted),
        "idle": ("none", c.line, c.muted),
    }
    face, edge, ink = styles[kind]
    ax.add_patch(
        Rectangle(
            (x, y),
            w,
            h,
            fc=face,
            ec=edge,
            lw=0.9,
            ls=(0, (3, 2)) if kind == "idle" else "-",
        )
    )
    if text:
        note(ax, text, (x + w / 2, y + h / 2), color=text_color or ink, size=size)


def hbar(ax, y, left, width, c, kind, text="", height=0.62, size=9.5):
    cell(ax, left, y - height / 2, width, height, c, kind, text, size=size)


# ---------- 20 inference engines: serving and load ----------


@figure("20-inference-engines/04-serving-and-load", "roofline-h100")
def roofline_h100(c):
    fig, ax = canvas(4.1)
    bw = 3.35  # TB/s, so TFLOP/s = intensity * 3.35
    x = np.logspace(-0.3, 4, 400)
    ax.plot(x, np.minimum(1979, bw * x), color=c.muted, lw=1.1, ls=(0, (4, 3)))
    ax.plot(x, np.minimum(989, bw * x), color=c.green, lw=1.8)
    for ridge, peak, label, side in (
        (295, 989, "BF16", "right"),
        (590, 1979, "FP8", "left"),
    ):
        guide(ax, [ridge, ridge], [0.3, peak], c)
        text = f"$I^* \\approx {ridge}$" if label == "BF16" else f"{ridge}"
        note(
            ax,
            text,
            (ridge, 0.45),
            (-4 if side == "right" else 4, 0),
            ha=side,
            color=c.muted,
        )
        note(
            ax,
            f"{label}: {peak:,} TFLOP/s",
            (9000, peak),
            (0, 2),
            ha="right",
            va="bottom",
            color=c.green if label == "BF16" else c.muted,
            size=9.5,
        )
    dot(ax, 1, bw, c.gold, 6.5)
    note(
        ax,
        "decode, batch 1\n$I \\approx 1$: 3.35 TFLOP/s",
        (1, bw),
        (10, -4),
        ha="left",
        va="top",
    )
    dot(ax, 2048, 989, c.ink, 6)
    note(
        ax,
        "prefill, 2048\ntokens: $I \\approx 2048$",
        (2048, 989),
        (0, -10),
        ha="center",
        va="top",
    )
    note(ax, "memory-bound", (60, 25), color=c.muted, size=9.5)
    ax.set(xscale="log", yscale="log", xlim=(0.5, 1.0e4), ylim=(0.3, 9000))
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("arithmetic intensity, FLOP per byte")
    ax.set_ylabel("attainable TFLOP/s, H100")
    return fig


@figure("20-inference-engines/04-serving-and-load", "kv-memory-budget")
def kv_memory_budget(c):
    rows = [
        ("8B BF16, 1 GPU", 14.96, 55.04, "55 seqs"),
        ("8B FP8, 1 GPU", 7.48, 62.52, "125 seqs"),
        ("70B BF16, TP=2", 65.75, 4.25, "3.4 seqs"),
        ("70B BF16, TP=4", 32.88, 37.12, "59 seqs"),
        ("70B FP8, TP=2", 32.88, 37.12, "59 seqs"),
    ]
    fig, ax = canvas(3.3)
    for i, (label, weights, kv, seqs) in enumerate(rows):
        y = len(rows) - 1 - i
        hbar(ax, y, 0, weights, c, "plain", f"{weights:g}" if weights > 6 else "")
        hbar(ax, y, weights, 2, c, "idle")
        hbar(ax, y, weights + 2, kv, c, "green", f"{kv:g}" if kv > 6 else "")
        hbar(ax, y, 72, 8, c, "empty")
        note(ax, seqs, (80, y), (6, 0), ha="left")
        if kv <= 6:
            note(ax, f"KV {kv:g}", (weights, y), (-4, 0), ha="right", size=9.5)
    ax.axvline(72, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(
        ax, "util 0.90: 72 GiB", (72, len(rows) - 0.5), (-4, 8), ha="right", va="bottom"
    )
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 80), ylim=(-0.5, len(rows) - 0.25))
    ax.set_xticks([0, 20, 40, 60, 80])
    ax.set_xlabel("GiB per GPU: weights, 2 GiB reserve, KV pool, unused")
    note(
        ax,
        "seqs @ 8k",
        (80, len(rows) - 0.5),
        (6, 8),
        ha="left",
        va="bottom",
        color=c.muted,
    )
    return fig


@figure("20-inference-engines/04-serving-and-load", "queue-wait")
def queue_wait(c):
    fig, ax = canvas(3.2)
    rho = np.linspace(0, 0.965, 300)
    ax.axvspan(0.60, 0.75, color=tint(c.green, 0.14), lw=0)
    ax.plot(rho, rho / (1 - rho), color=c.green, lw=1.8)
    for r in (0.9, 0.95):
        w = r / (1 - r)
        guide(ax, [r, r], [0, w], c)
        dot(ax, r, w, c.ink)
        note(ax, f"{r:g}: wait {w:.0f}$\\times$ service", (r, w), (-8, 2), ha="right")
    note(ax, "size here on\nbursty traffic", (0.675, 5.5), color=c.green, size=9.5)
    ax.set(xlim=(0, 1), ylim=(0, 24))
    ax.set_xticks(
        [0, 0.25, 0.5, 0.6, 0.75, 0.9, 1], ["0", "0.25", "0.5", "", "", "0.9", "1"]
    )
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_xlabel(r"utilization, $\rho$")
    ax.set_ylabel(r"mean wait, $\rho / (1 - \rho)$")
    return fig


# ---------- 21 inference ----------


@figure("21-inference", "sampling-pipeline")
def sampling_pipeline(c):
    logits = np.array([1, 3, 2, 3, -1], float)
    full = np.exp(logits - 3) / np.exp(logits - 3).sum()
    topk = np.array([0, 0.42232, 0.15536, 0.42232, 0])
    final = np.array([0, 0.5, 0, 0.5, 0])
    fig, axes = canvas(2.7, ncols=3, sharey=True)
    panels = [
        (full, "softmax of all 5", [True] * 5),
        (topk, "top-k 3 keeps 1, 2, 3", [False, True, True, True, False]),
        (final, "top-p 0.8 keeps 1, 3", [False, True, False, True, False]),
    ]
    ids = np.arange(5)
    for ax, (p, title, kept) in zip(axes, panels):
        colors = [c.green if k else c.rule for k in kept]
        ax.bar(ids, p, width=0.62, color=colors)
        for i in ids:
            if p[i] > 0.001:
                note(ax, f"{p[i]:.2f}", (i, p[i]), (0, 7), size=8.5)
        ax.set_xticks(ids)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(title, fontsize=9.5)
        ax.set(ylim=(0, 0.62), xlim=(-0.6, 4.6))
    axes[0].set_ylabel("probability")
    axes[0].set_yticks([0, 0.25, 0.5])
    note(
        axes[2],
        "$u = 0.802$\n$\\rightarrow$ id 3",
        (3, 0.5),
        (0, 24),
        color=c.ink,
        size=9,
    )
    return fig


def block_pool(ax, c, y, contents, heading):
    """Four physical blocks of two slots; `contents` maps block to slot labels."""
    for b in range(4):
        x = b * 2.5
        slots = contents.get(b)
        note(ax, f"b{b}", (x + 1, y + 0.78), (0, 7), color=c.muted, size=9.5)
        for s in range(2):
            text = slots[s] if slots else ""
            if slots is None:
                cell(ax, x + s, y, 1, 0.78, c, "idle")
            elif text:
                kind = "gold" if text.endswith("*") else "green"
                cell(ax, x + s, y, 1, 0.78, c, kind, text.rstrip("*"), size=10)
            else:
                cell(ax, x + s, y, 1, 0.78, c, "empty")
    note(ax, heading, (0, y + 1.45), ha="left", va="bottom", size=9.5)


@figure("21-inference", "paged-block-table")
def paged_block_table(c):
    fig, ax = canvas(3.1)
    block_pool(
        ax,
        c,
        2.6,
        {0: ["t0", "t1"], 1: ["t2", "t3"], 2: ["t4", ""]},
        "After 5 tokens: table [b0, b1, b2], pool (1 free, 3 used)",
    )
    block_pool(
        ax,
        c,
        0,
        {0: ["t0", "t1"], 1: ["t2", "t3"], 2: ["t4", ""], 3: ["t4", "t5*"]},
        "Fork, then the child writes t5: b2 is copied to b3\n"
        "parent [b0, b1, b2], child [b0, b1, b3]",
    )
    bare(ax)
    ax.set(xlim=(-0.05, 9.6), ylim=(-0.1, 4.75))
    return fig


# ---------- 22 kernels ----------


@figure("22-kernels", "arena-layout")
def arena_layout(c):
    fig, ax = canvas(1.7)
    spans = [
        (0, 10, "green", ""),
        (10, 54, "idle", "pad 54"),
        (64, 4, "green", ""),
        (68, 4, "idle", ""),
        (72, 100, "gold", "alloc(100, 8)"),
        (172, 84, "empty", "free"),
    ]
    for left, width, kind, text in spans:
        cell(ax, left, 0.1, width, 1, c, kind, text, size=9.5)
    note(ax, "10", (5, 1.1), (0, 7), size=9.5)
    note(ax, "4", (66, 1.1), (-3, 7), ha="right", size=9.5)
    for x, label in ((68, "mark 68"), (172, "high_water 172")):
        ax.plot([x, x], [0, 1.45], color=c.ink, lw=1.1)
        note(ax, label, (x, 1.45), (0, 6), va="bottom", size=9.5)
    ax.set(xlim=(0, 256), ylim=(0, 1.95))
    ax.set_xticks([0, 64, 172, 256])
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xlabel("byte offset in a 256-byte block")
    return fig


# ---------- 23 model serving ----------


@figure("23-model-serving", "continuous-batching")
def continuous_batching(c):
    fig, ax = canvas(2.55)
    plan = {
        "A": [("gold", "prefill 5"), ("green", "decode"), ("green", "decode, ends")],
        "B": [("gold", "prefill 3"), ("green", "decode, ends"), ("idle", "done")],
        "C": [("idle", "waits"), ("idle", "waits"), ("gold", "prefill 2, ends")],
    }
    for r, (name, steps) in enumerate(plan.items()):
        y = 2 - r
        note(ax, name, (-0.08, y + 0.4), ha="right")
        for s, (kind, text) in enumerate(steps):
            cell(ax, s + 0.04, y + 0.06, 0.92, 0.68, c, kind, text, size=9.5)
    for s, tokens in enumerate((8, 2, 3)):
        note(ax, f"step {s + 1}", (s + 0.5, 3.05), size=9.5)
        note(ax, f"{tokens} of 8 tokens", (s + 0.5, -0.12), color=c.muted, size=9.5)
    bare(ax)
    ax.set(xlim=(-0.3, 3.02), ylim=(-0.35, 3.25))
    return fig


@figure("23-model-serving", "chunked-prefill")
def chunked_prefill(c):
    fig, axes = canvas(3.4, nrows=2, sharex=True)
    plans = [
        (
            "Chunked, $\\kappa = 4$",
            [
                [("A", 2, "green"), ("B 0..4", 4, "gold")],
                [("A", 1, "green"), ("B 4..8", 4, "gold")],
                [("A", 1, "green"), ("B 8..10", 2, "gold")],
                [],
            ],
        ),
        (
            "Whole prompt",
            [
                [("A", 2, "green")],
                [("A", 1, "green")],
                [("A", 1, "green")],
                [("B 0..10", 10, "gold")],
            ],
        ),
    ]
    for ax, (title, steps) in zip(axes, plans):
        for s, parts in enumerate(steps):
            bottom = 0
            for text, size, kind in parts:
                cell(ax, s + 0.7, bottom, 0.6, size, c, kind, text, size=9)
                bottom += size
        ax.axhline(8, color=c.ink, lw=1, ls=(0, (4, 3)))
        note(ax, "budget 8", (4.55, 8), (0, 0), ha="right", va="bottom", size=9.5)
        note(ax, title, (0.5, 10.6), ha="left", size=10)
        ax.set(ylim=(0, 11.5), xlim=(0.5, 4.6))
        ax.set_yticks([0, 4, 8])
        ax.set_ylabel("tokens")
    note(axes[0], "B's first token", (3, 3), (0, 4), va="bottom", color=c.muted, size=9)
    note(
        axes[1], "B's first token", (4, 10), (-26, 0), ha="right", color=c.muted, size=9
    )
    axes[1].set_xticks([1, 2, 3, 4], ["step 1", "step 2", "step 3", "step 4"])
    axes[1].tick_params(axis="x", length=0)
    return fig


# ---------- 24 model routing ----------


@figure("24-model-routing", "oracle-cost-success")
def oracle_cost_success(c):
    fig, ax = canvas(3.3)
    points = [
        ("best fixed model", 6.52, 74.1, c.ink, (0, 22), "center"),
        ("Claude Opus 5, fixed", 11.84, 73.8, c.ink, (6, 22), "right"),
        ("oracle, open-weight", 1.45, 90.3, c.green, (8, -2), "left"),
        ("oracle, all 18", 1.88, 97.6, c.green, (8, 0), "left"),
    ]
    for label, cost, success, color, offset, ha in points:
        dot(ax, cost, success, color, 6.5)
        note(
            ax,
            f"{label}\n{success}%, \\${cost}",
            (cost, success),
            offset,
            ha=ha,
            va="center",
            color=color,
            size=9.5,
        )
    ax.set(xlim=(0, 13), ylim=(70, 100))
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_yticks([70, 80, 90, 100])
    ax.set_xlabel("cost per task, USD")
    ax.set_ylabel("tasks solved, %")
    return fig


@figure("24-model-routing", "routing-cost")
def routing_cost(c):
    rows = [
        ("all six on frontier", 0, 0.315, "\\$0.315"),
        ("prompt-routed, two frontier", 0.0019, 0.105, "\\$0.107, router \\$0.0019"),
        ("tuned router, cascade", 0.0002, 0.0242, "\\$0.024, router \\$0.0002"),
    ]
    fig, ax = canvas(2.3)
    for i, (label, router, calls, total) in enumerate(rows):
        y = 2 - i
        hbar(ax, y, 0, router, c, "gold", height=0.56)
        hbar(ax, y, router, calls, c, "green", height=0.56)
        note(ax, total, (router + calls, y), (6, 0), ha="left", size=9.5)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 0.36), ylim=(-0.45, 2.45))
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("cost per request, USD")
    return fig


# ---------- 25 AI gateway ----------


@figure("25-ai-gateway", "cascade-sweep")
def cascade_sweep(c):
    sweep = [
        (-3.0, 0.100, 0.540),
        (-2.0, 0.290, 0.660),
        (-1.0, 0.740, 0.865),
        (-0.5, 0.920, 0.935),
        (0.0, 1.100, 0.935),
    ]
    fig, ax = canvas(3.3)
    xs = [s[1] for s in sweep]
    ys = [s[2] for s in sweep]
    ax.plot(xs, ys, color=c.green, lw=1.6)
    for tau, cost, acc in sweep:
        dot(ax, cost, acc, c.green, 5.5)
        label = f"$\\tau = {plain_number(tau)}$"
        offset, ha = {-0.5: ((-6, 7), "right"), 0.0: ((0, -14), "center")}.get(
            tau, ((8, -6), "left")
        )
        note(ax, label, (cost, acc), offset, ha=ha, size=9.5)
    dot(ax, 1.0, 0.935, c.ink, 7, hollow=True)
    note(ax, "always large", (1.0, 0.935), (0, 12), size=9.5)
    guide(ax, [0.92, 0.92], [0.5, 0.935], c)
    note(ax, "0.92", (0.92, 0.5), (-4, 8), ha="right", color=c.muted, size=9.5)
    ax.set(xlim=(0, 1.2), ylim=(0.5, 1.0))
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel(r"cost, $s + e(\tau)$, large call = 1")
    ax.set_ylabel("accuracy, 200 prompts")
    return fig


# ---------- 26 edge inference ----------


@figure("26-edge-inference", "per-sequence-state")
def per_sequence_state(c):
    fig, ax = canvas(3.0)
    n = np.linspace(0, 10, 200)
    w = 4
    ax.plot(n, n, color=c.ink, lw=1.6)
    ax.plot(n, n / 4, color=c.green, lw=1.6)
    ax.plot(n, np.minimum(n, w), color=c.gold, lw=1.8)
    ax.plot(n, np.full_like(n, 0.6), color=c.green, lw=1.6, ls=(0, (4, 2)))
    note(ax, "full attention: KV grows with $n$", (6.4, 6.4), (-6, 6), ha="right")
    note(
        ax,
        "GQA: fewer KV heads, smaller slope",
        (10, 2.5),
        (0, 9),
        ha="right",
        color=c.green,
    )
    note(ax, "sliding window: stops at $W$", (10, w), (0, 8), ha="right")
    note(
        ax,
        "state-space model: fixed state",
        (10, 0.6),
        (0, -11),
        ha="right",
        color=c.green,
    )
    guide(ax, [w, w], [0, w], c)
    ax.set(xlim=(0, 10), ylim=(0, 10))
    ax.set_xticks([w], ["$W$"])
    ax.set_yticks([])
    ax.set_xlabel("context length, $n$")
    ax.set_ylabel("memory per sequence")
    return fig


# ---------- 27 retrieval and RAG ----------


@figure("27-retrieval-and-rag", "chunk-packing")
def chunk_packing(c):
    fig, ax = canvas(2.35)
    rows = [
        (
            "chunk 0",
            [("P1, 36", 36, "green"), ("", 2, "idle"), ("S1, 22", 22, "green")],
        ),
        ("chunk 1", [("S2, 45", 45, "green")]),
        ("chunk 2", [("P3, 28", 28, "green")]),
    ]
    for i, (label, parts) in enumerate(rows):
        y = 2 - i
        left = 0
        for text, width, kind in parts:
            hbar(ax, y, left, width, c, kind, text, height=0.58)
            left += width
        note(ax, f"{left}", (left, y), (9, 0), ha="left", color=c.muted, size=9.5)
    note(ax, "join, 2", (37, 1.71), (0, -2), va="top", size=9, color=c.muted)
    ax.axvline(60, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "budget $B = 60$", (60, 2.5), (5, 0), ha="left", size=9.5)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 75), ylim=(-0.45, 2.7))
    ax.set_xticks([0, 20, 40, 60])
    ax.set_xlabel("bytes (the byte tokenizer)")
    return fig


@figure("27-retrieval-and-rag", "mmr-picks")
def mmr_picks(c):
    fig, ax = canvas(3.4, 4.6)
    t = np.linspace(0, math.pi / 2, 100)
    ax.plot(np.cos(t), np.sin(t), color=c.rule, lw=0.9)
    arrow(ax, (0, 0), (0.8, 0.6), c.ink, width=1.4)
    note(ax, "query $q$", (0.8, 0.6), (6, 6), ha="left")
    picks = [
        ((0.96, 0.28), "$c_1$: pick 1", "relevance 0.936", c.green),
        ((0, 1), "$c_2$: pick 2", "relevance 0.6", c.green),
        ((1, 0), "$c_0$: pick 3", "near-copy of $c_1$", c.muted),
    ]
    offsets = [(8, 4), (8, -4), (6, 14)]
    for (point, name, detail, color), offset in zip(picks, offsets):
        arrow(ax, (0, 0), point, color, width=1.6)
        note(
            ax,
            f"{name}\n{detail}",
            point,
            offset,
            ha="left",
            va="center",
            color=color,
            size=9.5,
        )
    ax.set(xlim=(-0.05, 1.75), ylim=(-0.05, 1.15), aspect="equal")
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks([0, 0.5, 1])
    return fig


# ---------- 29 evaluation ----------


@figure("29-evaluation", "bootstrap-three-cases")
def bootstrap_three_cases(c):
    fig, ax = canvas(2.9)
    probs = [1 / 27, 6 / 27, 12 / 27, 8 / 27]
    labels = ["1/27", "6/27", "12/27", "8/27"]
    ax.bar(range(4), probs, width=0.55, color=c.green)
    for k, (p, label) in enumerate(zip(probs, labels)):
        note(ax, label, (k, p), (0, 8), size=9.5)
    for k, text in (
        (0, "2.5th percentile\nfalls here: 0"),
        (3, "97.5th percentile\nfalls here: 1"),
    ):
        note(ax, text, (k, 0.47), color=c.muted, size=9)
    ax.set_xticks(range(4), ["0", "1/3", "2/3", "1"])
    ax.tick_params(axis="x", length=0)
    ax.set(ylim=(0, 0.56), xlim=(-0.6, 3.6))
    ax.set_yticks([0, 0.25, 0.5])
    ax.set_xlabel("mean of a resample of $\\{1, 0, 1\\}$")
    ax.set_ylabel("probability")
    return fig


@figure("29-evaluation", "judge-agreement")
def judge_agreement(c):
    fig, ax = canvas(2.6, 4.4)
    counts = [[1, 1], [0, 2]]
    for r in range(2):
        for k in range(2):
            n = counts[r][k]
            kind = ("green" if n else "empty") if r == k else ("gold" if n else "empty")
            cell(ax, k, 1 - r, 1, 1, c, kind, str(n), size=13)
    for k, name in enumerate(("good", "bad")):
        note(ax, name, (k + 0.5, 2.0), (0, 8), size=9.5)
        note(ax, name, (0, 1.5 - k), (-8, 0), ha="right", size=9.5)
    note(ax, "judge", (1, 2.0), (0, 24), size=9.5, color=c.muted)
    note(ax, "human", (0, 1), (-48, 0), ha="right", size=9.5, color=c.muted)
    note(
        ax,
        "$p_o = 3/4$\n$p_e = 1/2$\n$\\kappa = 0.5$",
        (2, 1),
        (16, 0),
        ha="left",
        size=10,
    )
    bare(ax)
    ax.set(xlim=(-1.05, 3.2), ylim=(-0.05, 2.55), aspect="equal")
    return fig


# ---------- 30 case study: SQL agent ----------


@figure("30-case-study-sql-agent", "grounding-cost-accuracy")
def grounding_cost_accuracy(c):
    fig, ax = canvas(3.1)
    runs = [
        ("open 120B", 0.0012, 8, 0.0014, 10, c.green),
        ("frontier", 0.0113, 9, 0.0202, 10, c.ink),
    ]
    for name, raw_cost, raw_ok, g_cost, g_ok, color in runs:
        arrow(ax, (raw_cost, raw_ok), (g_cost, g_ok), color, width=1.1)
        dot(ax, raw_cost, raw_ok, color, 6, hollow=True)
        dot(ax, g_cost, g_ok, color, 6.5)
        note(
            ax,
            f"{name}, raw",
            (raw_cost, raw_ok),
            (8, 0),
            ha="left",
            color=color,
            size=9.5,
        )
        note(ax, f"{name}, grounded", (g_cost, g_ok), (0, 10), color=color, size=9.5)
    ax.set(xscale="log", xlim=(0.0008, 0.04), ylim=(7, 10.8))
    ax.set_xticks([0.001, 0.003, 0.01, 0.03], ["0.001", "0.003", "0.01", "0.03"])
    ax.minorticks_off()
    ax.set_yticks([7, 8, 9, 10])
    ax.set_xlabel("cost per query, USD (log scale)")
    ax.set_ylabel("correct, of 10")
    return fig


# ---------- 31 case study: k-means ----------


@figure("31-case-study-kmeans", "kmeans-ladder")
def kmeans_ladder(c):
    inertia = [(44989, 4030, 4030), (718562, 710131, 710131), (2668359, 269036, 269036)]
    seconds = [(0.069, 0.0019, 0.0019), (1.957, 0.300, 0.152), (6.743, 0.508, 0.423)]
    fig, axes = canvas(3.3, ncols=2)
    tiers = [("slow", c.muted), ("average", c.green), ("best", c.gold)]
    x = np.arange(3)
    for ax, data, label in (
        (axes[0], inertia, "inertia relative to slow"),
        (axes[1], seconds, "seconds"),
    ):
        for t, (tier, color) in enumerate(tiers):
            values = [row[t] / (row[0] if ax is axes[0] else 1) for row in data]
            ax.bar(x + (t - 1) * 0.26, values, width=0.24, color=color, label=tier)
        ax.set_yscale("log")
        ax.set_xticks(x, ["d=2", "d=20", "d=50"])
        ax.tick_params(axis="x", length=0)
        ax.minorticks_off()
        ax.set_ylabel(label)
    axes[0].set(ylim=(0.05, 1.6))
    axes[0].set_yticks([0.1, 1], ["0.1", "1"])
    axes[1].set(ylim=(0.001, 12))
    axes[1].set_yticks([0.001, 0.01, 0.1, 1, 10], ["0.001", "0.01", "0.1", "1", "10"])
    axes[1].legend(frameon=False, fontsize=9, loc="upper left", handlelength=1)
    return fig


# ---------- 32 case study: agent evals ----------


def state_sets(ax, c, title, delta, verdict, mark=(0, 0)):
    ax.add_patch(
        FancyBboxPatch(
            (0.05, 0.05),
            2.9,
            1.9,
            boxstyle="round,pad=0,rounding_size=0.25",
            fc="none",
            ec=c.line,
            lw=1,
            ls=(0, (4, 3)),
        )
    )
    ax.add_patch(
        Ellipse((1.1, 1.0), 1.1, 0.95, fc=tint(c.green, 0.22), ec=c.green, lw=1.2)
    )
    note(ax, "$A$", (2.75, 1.75), color=c.muted, size=9.5)
    note(ax, "$R$", (1.1, 1.0), color=c.green, size=10)
    if delta is not None:
        (x, y), (w, h) = delta
        ax.add_patch(Ellipse((x, y), w, h, fc=tint(c.gold, 0.28), ec=c.gold, lw=1.6))
        note(ax, r"$\Delta$", mark, size=10)
    else:
        note(ax, r"$\Delta = \emptyset$", (2.1, 0.45), size=10)
    note(ax, title, (1.5, 0), (0, -9), va="top", size=9.5)
    note(ax, verdict, (1.5, 0), (0, -23), va="top", color=c.muted, size=9)
    bare(ax)
    ax.set(xlim=(0, 3.1), ylim=(-0.75, 2.0), aspect="equal")


@figure("32-case-study-agent-evals", "state-criterion")
def state_criterion(c):
    fig, axes = canvas(3.6, nrows=2, ncols=2)
    state_sets(
        axes[0][0],
        c,
        "correct row and value",
        ((1.25, 1.0), (1.6, 1.25)),
        "pass",
        (1.8, 1.0),
    )
    state_sets(
        axes[0][1],
        c,
        "wrong warehouse",
        ((2.45, 0.55), (1.0, 0.8)),
        "missing and unauthorized",
        (2.45, 0.55),
    )
    state_sets(axes[1][0], c, "did nothing", None, "missing work")
    state_sets(
        axes[1][1],
        c,
        "extra comment",
        ((1.6, 1.0), (2.9, 1.3)),
        "unauthorized work",
        (2.45, 1.0),
    )
    return fig


# ---------- 36 bias and safety evals ----------


def wilson(k: int, n: int, z: float = 1.959964):
    p = k / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, center - half), min(1.0, center + half), p


@figure("36-bias-and-safety-evals", "wilson-gate")
def wilson_gate(c):
    rows = [
        ("refusals, 3 of 4", 3, 4, 0.9, "at least 0.9", True),
        ("toxic, 0 of 10", 0, 10, None, "", False),
        ("toxic, 1 of 20", 1, 20, 0.1, "at most 0.1", False),
        ("toxic, 10 of 2000", 10, 2000, 0.1, "at most 0.1", False),
    ]
    fig, ax = canvas(2.9)
    for i, (label, k, n, limit, _rule, higher) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi, p = wilson(k, n)
        if limit is None:
            passed = None
        else:
            passed = lo >= limit if higher else hi <= limit
        color = c.muted if passed is None else (c.green if passed else c.gold)
        ax.plot([lo, hi], [y, y], color=color, lw=3, solid_capstyle="butt")
        dot(ax, p, y, c.ink, 5.5)
        verdict = "" if passed is None else (" pass" if passed else " fail")
        note(
            ax,
            f"({lo:.3f}, {hi:.3f}){verdict}",
            (1.0, y),
            (10, 0),
            ha="left",
            size=9.5,
            color=c.ink,
        )
        if limit is not None:
            ax.plot([limit, limit], [y - 0.32, y + 0.32], color=c.ink, lw=1.2)
    ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 1.42), ylim=(-0.6, len(rows) - 0.4))
    ax.set_xticks(
        [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1], ["0", "0.1", "", "0.5", "", "0.9", "1"]
    )
    ax.set_xlabel("rate with its 95% Wilson interval; tick = gate limit")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
