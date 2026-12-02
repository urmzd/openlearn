#!/usr/bin/env python3
"""Draw the lesson figures of AI Engineering, chapter 20 and chapters 23 to 38.

Each teaching lesson in these chapters gets one figure drawn from its own
worked example: quantization, model loading, serving, routing, gateways,
retrieval, agents, evaluation, and responsible release. Every figure is drawn
from code, with the numbers of the lesson it sits in, and is written twice
beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of boxes and arrows in
the same lessons are D2 files, rendered by scripts/figures/d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/ai_engineering_lessons_c.py \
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

BOOK = Book(
    "content/courses/ai-engineering", salt="openlearn-ai-engineering-lessons-c"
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


# ---------- FIGURES ----------


# ---------- 25 AI gateway and 27 retrieval (group g5) ----------


@figure("25-ai-gateway", "proxy-flush-timeline")
def proxy_flush_timeline(c):
    # 48 tokens, one every 50 ms (r = 20 per second), 160-byte events,
    # a 4096-byte response buffer: without a flush, 26 events fill it.
    times = 0.05 * np.arange(1, 49)
    fig, ax = canvas(3.0)
    ax.step(
        np.concatenate([[0], times, [2.6]]),
        np.concatenate([[0], np.arange(1, 49), [48]]),
        where="post",
        color=c.green,
        lw=1.6,
    )
    ax.step(
        [0, 1.3, 2.4, 2.6], [0, 26, 48, 48], where="post", color=c.ink, lw=1.6
    )
    dot(ax, 1.3, 26, c.ink, 5)
    note(ax, "flush every write", (0.75, 15), (-6, 8), ha="right", size=9.5)
    note(ax, "no flush", (0.75, 0), (0, 8), size=9.5)
    note(ax, "26 tokens at once", (1.4, 26), (0, -6), ha="left", va="top", size=9.5)
    guide(ax, [1.3, 1.3], [0, 26], c)
    ax.set(xlim=(0, 2.6), ylim=(0, 50))
    ax.set_xticks([0, 0.5, 1, 1.3, 2, 2.4])
    ax.set_yticks([0, 12, 24, 36, 48])
    ax.set_xlabel("seconds since the engine started")
    ax.set_ylabel("tokens the client has")
    return fig


@figure("25-ai-gateway", "sse-read-boundaries")
def sse_read_boundaries(c):
    events = [("role", 163), ("Hel", 147), ("lo", 148), ("usage", 156), ("", 14)]
    fig, ax = canvas(2.3)
    left = 0
    ends = []
    for text, width in events:
        cell(ax, left, 1.0, width, 0.6, c, "soft", text, size=9.5)
        left += width
        ends.append(left)
    note(ax, "[DONE]", (621, 1.6), (0, 4), va="bottom", size=9)
    marks = {1: "green", 5: "gold", 8: "gold", 12: "gold", 16: "gold"}
    for i in range(16):
        start = 40 * i
        width = min(40, 628 - start)
        kind = marks.get(i + 1, "plain")
        cell(ax, start, 0, width, 0.6, c, kind, str(i + 1) if kind != "plain" else "", size=9)
    for end in ends[:-1]:
        guide(ax, [end, end], [0.6, 1.0], c)
    note(ax, "first byte", (0, 0), (0, -4), ha="left", va="top", size=9.5)
    for x in (180, 300, 460):
        note(ax, "OnChunk", (x, 0), (0, -4), va="top", size=9.5)
    note(ax, "OnChunk $\\times 2$", (628, 0), (0, -4), ha="right", va="top", size=9.5)
    ax.set_yticks([1.3, 0.3], ["events", "reads"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([])
    ax.set(xlim=(0, 630), ylim=(-0.55, 1.85))
    return fig


@figure("25-ai-gateway", "meter-usage-chunk")
def meter_usage_chunk(c):
    fig, ax = canvas(3.5)
    bare(ax)
    ax.set(xlim=(0, 10), ylim=(0, 7.2))
    w, h = 2.6, 0.55
    lx, rx = 0.1, 7.3
    note(ax, "client", (lx + w / 2, 6.9), color=c.muted, size=9.5)
    note(ax, "meter", (5, 6.9), color=c.muted, size=9.5)
    note(ax, "engine", (rx + w / 2, 6.9), color=c.muted, size=9.5)
    # the request: the meter adds include_usage
    y = 5.9
    cell(ax, lx, y, w, h, c, "plain", "stream: true", size=9.5)
    cell(ax, rx, y, w, h, c, "plain", "+ include_usage", size=9.5)
    arrow(ax, (lx + w, y + h / 2), (rx, y + h / 2), c.muted)
    # the answer, chunk by chunk, from the engine back to the client
    rows = [("content 1", True), ("content 2", True), ("content 3", True),
            ("usage 12 / 30", False), ("[DONE]", True)]
    for i, (text, passes) in enumerate(rows):
        y = 4.6 - 0.95 * i
        kind = "plain" if passes else "gold"
        cell(ax, rx, y, w, h, c, kind, text, size=9.5)
        if passes:
            cell(ax, lx, y, w, h, c, "plain", text, size=9.5)
            arrow(ax, (rx, y + h / 2), (lx + w, y + h / 2), c.muted)
        else:
            cell(ax, 3.55, y - 0.2, 2.9, h + 0.4, c, "green", "ledger row\nreq-1: 12 / 30", size=9.5)
            arrow(ax, (rx, y + h / 2), (6.45, y + h / 2), c.green)
            note(ax, "not sent", (lx + w / 2, y + h / 2), color=c.muted, size=9.5)
    return fig


@figure("25-ai-gateway", "policy-softmax-threshold")
def policy_softmax_threshold(c):
    z = np.linspace(-1, 5, 300)
    p = 1 / (1 + np.exp(-z))
    fig, ax = canvas(3.0)
    ax.plot(z, p, color=c.green, lw=1.6)
    for level, label in ((0.9, "threshold 0.9: allow"), (0.85, "threshold 0.85: deny")):
        ax.axhline(level, color=c.muted, lw=0.8, ls=(0, (3, 3)))
        note(ax, label, (-0.9, level), (0, 3 if level == 0.9 else -3),
             ha="left", va="bottom" if level == 0.9 else "top", size=9.5)
    dot(ax, 2, 0.881, c.ink, 6)
    note(ax, "logit 2: $p = 0.881$", (2, 0.881), (8, -6), ha="left", va="top", size=9.5)
    guide(ax, [2, 2], [0.25, 0.881], c)
    ax.set(xlim=(-1, 5), ylim=(0.25, 1.0))
    ax.set_xticks([-1, 0, 1, 2, 3, 4, 5])
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_xlabel(r"logit of unsafe (safe $= 0$)")
    ax.set_ylabel(r"$p$(unsafe)")
    return fig


@figure("27-retrieval-and-rag", "context-skip-packing")
def context_skip_packing(c):
    fig, ax = canvas(2.4)
    rows = [
        ("rank 1", [("[1] a.md", 6, "green")], "6, keep"),
        ("rank 2", [("[1]", 6, "soft"), ("[2] b.md", 10, "idle")], "16, skip"),
        ("rank 3", [("[1]", 6, "soft"), ("[2] c.md", 4, "green")], "10, keep"),
    ]
    for i, (_, parts, verdict) in enumerate(rows):
        y = 2 - i
        left = 0
        for text, width, kind in parts:
            hbar(ax, y, left, width, c, kind, height=0.58)
            note(ax, text, (left + min(width, 6) / 2, y), color=c.paper if kind == "green" else c.ink, size=9.5)
            left += width
        note(ax, verdict, (16.4, y), ha="left", color=c.muted, size=9.5)
    ax.axvline(12, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "budget $B = 12$", (12, 2.5), (5, 0), ha="left", size=9.5)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 22), ylim=(-0.45, 2.7))
    ax.set_xticks([0, 4, 8, 12, 16])
    ax.set_xlabel("words in the whole context")
    return fig


# ---------- 23 model serving: endpoint, runner, prefix cache, disaggregation ----------


@figure("23-model-serving", "safetensors-data-offset")
def safetensors_data_offset(c):
    fig, ax = canvas(2.5)
    bare(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.2)
    top, h = 2.9, 0.9
    cell(ax, 0, top, 1.1, h, c, "soft", "N = 120", size=9.5)
    cell(ax, 1.1, top, 2.3, h, c, "plain", "JSON header\n113 + 7 bytes", size=9.5)
    cell(ax, 3.4, top, 6.6, h, c, "green", "", size=9.5)
    note(ax, r"data buffer: $256 \times 256$ f32", (8.0, top + h / 2), color=c.paper, size=9.5)
    for x, label, ha in ((0, "0", "left"), (1.1, "8", "center"), (3.4, "128", "center"),
                         (10, "262,272", "right")):
        ax.plot([x, x], [top - 0.12, top], color=c.muted, lw=0.8)
        note(ax, label, (x, top - 0.16), ha=ha, va="top", color=c.muted, size=9)
    # W[97,98] sits 38% of the way into the data buffer
    mark = 3.4 + 6.6 * 99720 / 262144
    ax.plot([mark, mark], [top, top + h], color=c.gold, lw=2.2)
    good = (5.3, 0.1, 4.7, 1.45)
    bad = (0, 0.1, 4.7, 1.45)
    guide(ax, [mark, mark], [top - 0.55, good[1] + good[3]], c)
    cell(ax, *good, c, "gold", "128 + 99,720 = 99,848\nW[97, 98] = 2.0", size=9.5)
    cell(ax, *bad, c, "idle", "99,720 from the file start\nW[97, 66] = 0", size=9.5)
    return fig


@figure("23-model-serving", "sampler-topk-topp-walk")
def sampler_topk_topp_walk(c):
    fig, ax = canvas(2.9)
    bare(ax)
    ax.set_xlim(0, 7.1)
    ax.set_ylim(-0.3, 4.6)
    x0, w = 2.05, 0.92
    probs = [0.054, 0.397, 0.146, 0.397, 0.007]
    rows = (
        (3.2, "softmax", [f"{p:.2f}" for p in probs], ["plain"] * 5),
        (2.3, "top-k 3", ["", "0.42", "0.16", "0.42", ""],
         ["idle", "soft", "soft", "soft", "idle"]),
        (1.4, "top-p 0.8", ["", "0.50", "", "0.50", ""],
         ["idle", "green", "idle", "green", "idle"]),
    )
    for i in range(5):
        note(ax, f"id {i}", (x0 + i + w / 2, 4.1), color=c.muted, size=9.5)
    for y, label, texts, kinds in rows:
        note(ax, label, (x0 - 0.15, y + 0.35), ha="right", size=9.5)
        for i, (text, kind) in enumerate(zip(texts, kinds)):
            cell(ax, x0 + i, y, w, 0.7, c, kind, text, size=9.5)
    # the cumulative walk over the kept ids, in ascending id order
    left, span, y = x0, 5 - (1 - w), 0.2
    note(ax, "walk ids", (x0 - 0.15, y + 0.3), ha="right", size=9.5)
    cell(ax, left, y, span / 2, 0.6, c, "soft", "id 1", size=9.5)
    cell(ax, left + span / 2, y, span / 2, 0.6, c, "green", "id 3", size=9.5)
    u = left + span * 0.80209
    ax.plot([u, u], [y - 0.12, y + 0.72], color=c.gold, lw=2.4, solid_capstyle="butt")
    note(ax, "u = 0.802", (u, y - 0.14), ha="center", va="top", size=9.5)
    note(ax, "0", (left, y - 0.14), ha="center", va="top", color=c.muted, size=9)
    note(ax, "1", (left + span, y - 0.14), ha="center", va="top", color=c.muted, size=9)
    return fig


@figure("23-model-serving", "prefix-cache-block-hits")
def prefix_cache_block_hits(c):
    fig, ax = canvas(2.75)
    bare(ax)
    ax.set_xlim(0, 16.6)
    ax.set_ylim(-1.2, 5.0)
    x0, step, w = 1.0, 4.3, 0.9
    # (name, tokens, cached tokens); D continues past its first block
    rows = (
        ("A", list(range(1, 11)), 0),
        ("B", list(range(1, 9)) + [99, 98, 97], 8),
        ("C", list(range(1, 9)), 4),
        ("D", [5, 6, 7, 8], 0),
    )
    for b in range(3):
        note(ax, f"block {b}", (x0 + b * step + 2, 4.55), color=c.muted, size=9)
    for r, (name, tokens, cached) in enumerate(rows):
        y = 3.4 - r * 1.05
        note(ax, name, (x0 - 0.35, y + 0.4), ha="right", size=10)
        for j, t in enumerate(tokens):
            x = x0 + (j // 4) * step + j % 4
            kind = "gold" if j < cached else "green"
            cell(ax, x, y, w, 0.8, c, kind, str(t), size=9)
        if name == "D":
            note(ax, "...", (x0 + step + 0.3, y + 0.4), ha="left", color=c.muted, size=10)
        note(ax, f"{cached} cached", (x0 + 2 * step + 4.3, y + 0.4), ha="left", size=9.5)
    for k, (kind, label) in enumerate((("gold", "read from the cache"),
                                       ("green", "computed by prefill"))):
        x = x0 + k * 7.2
        cell(ax, x, -1.0, 0.9, 0.55, c, kind)
        note(ax, label, (x + 1.2, -0.72), ha="left", size=9.5)
    return fig


@figure("23-model-serving", "kv-transfer-dedup-bytes")
def kv_transfer_dedup_bytes(c):
    fig, ax = canvas(2.7)
    bare(ax)
    ax.set_xlim(0, 15.4)
    ax.set_ylim(-0.9, 5.0)
    x0, step = 2.4, 4.4
    heads = ("$h_0$", "$h_1$", "tail: hash 0")
    on_d = (("gold", "cached"), ("idle", "missing"), ("idle", "not asked"))
    sent = (("plain", "hash only, 0 B"), ("green", "172 B"), ("green", "172 B"))
    labels = ((3.35, "prompt"), (2.15, "on D"), (0.95, "pushed"))
    for y, label in labels:
        note(ax, label, (x0 - 0.3, y + 0.4), ha="right", size=9.5)
    for b in range(3):
        x = x0 + b * step
        note(ax, heads[b], (x + 2, 4.55), color=c.muted, size=9.5)
        for s in range(4):
            pos = 4 * b + s
            if pos < 9:
                cell(ax, x + s, 3.35, 0.9, 0.8, c, "soft", str(pos), size=9)
            else:
                cell(ax, x + s, 3.35, 0.9, 0.8, c, "idle")
        cell(ax, x, 2.15, 3.9, 0.8, c, on_d[b][0], on_d[b][1], size=9.5)
        cell(ax, x, 0.95, 3.9, 0.8, c, sent[b][0], sent[b][1], size=9.5)
    note(ax, r"$(2 - 1 + 1) \cdot 172 = 344$ bytes on the wire", (x0 + 1.5 * step - 0.25, 0.25),
         va="top", size=9.5)
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
