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
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/ai-engineering", salt="openlearn-ai-engineering-lessons-c")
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
    ax.step([0, 1.3, 2.4, 2.6], [0, 26, 48, 48], where="post", color=c.ink, lw=1.6)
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
        cell(
            ax,
            start,
            0,
            width,
            0.6,
            c,
            kind,
            str(i + 1) if kind != "plain" else "",
            size=9,
        )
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
    rows = [
        ("content 1", True),
        ("content 2", True),
        ("content 3", True),
        ("usage 12 / 30", False),
        ("[DONE]", True),
    ]
    for i, (text, passes) in enumerate(rows):
        y = 4.6 - 0.95 * i
        kind = "plain" if passes else "gold"
        cell(ax, rx, y, w, h, c, kind, text, size=9.5)
        if passes:
            cell(ax, lx, y, w, h, c, "plain", text, size=9.5)
            arrow(ax, (rx, y + h / 2), (lx + w, y + h / 2), c.muted)
        else:
            cell(
                ax,
                3.55,
                y - 0.2,
                2.9,
                h + 0.4,
                c,
                "green",
                "ledger row\nreq-1: 12 / 30",
                size=9.5,
            )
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
        note(
            ax,
            label,
            (-0.9, level),
            (0, 3 if level == 0.9 else -3),
            ha="left",
            va="bottom" if level == 0.9 else "top",
            size=9.5,
        )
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
            note(
                ax,
                text,
                (left + min(width, 6) / 2, y),
                color=c.paper if kind == "green" else c.ink,
                size=9.5,
            )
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
    note(
        ax,
        r"data buffer: $256 \times 256$ f32",
        (8.0, top + h / 2),
        color=c.paper,
        size=9.5,
    )
    for x, label, ha in (
        (0, "0", "left"),
        (1.1, "8", "center"),
        (3.4, "128", "center"),
        (10, "262,272", "right"),
    ):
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
        (
            2.3,
            "top-k 3",
            ["", "0.42", "0.16", "0.42", ""],
            ["idle", "soft", "soft", "soft", "idle"],
        ),
        (
            1.4,
            "top-p 0.8",
            ["", "0.50", "", "0.50", ""],
            ["idle", "green", "idle", "green", "idle"],
        ),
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
            note(
                ax, "...", (x0 + step + 0.3, y + 0.4), ha="left", color=c.muted, size=10
            )
        note(
            ax, f"{cached} cached", (x0 + 2 * step + 4.3, y + 0.4), ha="left", size=9.5
        )
    for k, (kind, label) in enumerate(
        (("gold", "read from the cache"), ("green", "computed by prefill"))
    ):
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
    note(
        ax,
        r"$(2 - 1 + 1) \cdot 172 = 344$ bytes on the wire",
        (x0 + 1.5 * step - 0.25, 0.25),
        va="top",
        size=9.5,
    )
    return fig


# ---------- 20 inference engines: quantization, model loading, serving (g1) ----------

# The sixteen weights of one row, used by the granularity and rotation figures.
# Group 2 holds the outlier 1.27, the absmax of the lesson's worked tensor.
_G1_ROW = np.array(
    [
        0.12,
        -0.05,
        0.08,
        -0.14,
        0.03,
        0.10,
        -0.11,
        0.06,
        -0.09,
        1.27,
        0.04,
        0.13,
        -0.07,
        0.15,
        -0.02,
        0.09,
    ]
)


def _g1_quantize(x, qmax=7):
    s = np.abs(x).max() / qmax
    return s, s * np.clip(np.round(x / s), -qmax, qmax)


@figure("20-inference-engines/01-quantization", "quant-group-scale-outlier")
def quant_group_scale_outlier(c):
    fig, axes = canvas(3.6, nrows=2, sharex=True)
    top = 0.26
    panels = (
        (axes[0], [(0, 16)], "one INT4 scale per row"),
        (axes[1], [(0, 4), (4, 8), (8, 12), (12, 16)], "one INT4 scale per group of 4"),
    )
    for ax, groups, label in panels:
        for a, b in groups:
            s, xq = _g1_quantize(_G1_ROW[a:b])
            for k in range(-7, 8):
                if abs(k * s) < top:
                    ax.plot(
                        [a - 0.4, b - 0.6], [k * s] * 2, color=c.rule, lw=0.8, zorder=1
                    )
            for i in range(a, b):
                v = min(_G1_ROW[i], top)
                ax.plot(
                    [i, i], [v, min(xq[i - a], top)], color=c.muted, lw=0.9, zorder=2
                )
                if _G1_ROW[i] > top:
                    arrow(ax, (i, top - 0.06), (i, top + 0.02), c.ink, width=1.1)
                    note(ax, "1.27", (i, top + 0.02), (5, 0), ha="left", size=9.5)
                    continue
                dot(ax, i, v, c.ink, 5, hollow=True)
                dot(ax, i, xq[i - a], c.green, 4.5)
            if len(groups) > 1:
                note(
                    ax,
                    f"s = {s:.2f}",
                    ((a + b - 1) / 2, -top),
                    (0, -4),
                    va="top",
                    color=c.muted,
                    size=9.5,
                )
            else:
                note(
                    ax,
                    f"s = {s:.2f}",
                    (15.4, -top),
                    (0, -4),
                    ha="right",
                    va="top",
                    color=c.muted,
                    size=9.5,
                )
        for edge in (3.5, 7.5, 11.5):
            ax.axvline(edge, color=c.line, lw=0.8, ls=(0, (3, 3)))
        note(ax, label, (-0.5, top + 0.02), ha="left", va="bottom", size=9.5)
        ax.set(xlim=(-0.6, 15.6), ylim=(-top - 0.09, top + 0.09))
        ax.set_yticks([-0.2, 0, 0.2])
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[1].set_xlabel("weight index: hollow is the original, green is after INT4")
    return fig


def _g1_gauss_q(c):
    return 0.5 * math.erfc(c / math.sqrt(2))


@figure("20-inference-engines/01-quantization", "quant-calibration-clipping-tradeoff")
def quant_calibration_clipping_tradeoff(c):
    fig, ax = canvas(3.4)
    cs = np.linspace(1.2, 6.4, 400)
    phi = np.exp(-(cs**2) / 2) / math.sqrt(2 * math.pi)
    tail = np.array([_g1_gauss_q(v) for v in cs])
    clip = 2 * ((1 + cs**2) * tail - cs * phi)
    gran = (2 * cs / 16) ** 2 / 12
    total = clip + gran
    ax.plot(cs, clip, color=c.muted, lw=1.2, ls=(0, (4, 3)))
    ax.plot(cs, gran, color=c.muted, lw=1.2, ls=(0, (1, 2)))
    ax.plot(cs, total, color=c.green, lw=1.9)
    note(ax, "clipping", (2.0, 0.0022), color=c.muted, size=9.5)
    note(ax, r"granular $\Delta^2/12$", (5.2, 0.012), color=c.muted, size=9.5)
    best = cs[np.argmin(total)]
    marks = [
        (best, "MSE-optimal", (8, -8), "top"),
        (3.29, "99.9th\npercentile", (4, 10), "bottom"),
        (6.0, "min-max with\none outlier at 6", (0, 10), "bottom"),
    ]
    for x, label, offset, va in marks:
        y = float(np.interp(x, cs, total))
        dot(ax, x, y, c.gold if x == best else c.ink, 6)
        note(
            ax,
            label,
            (x, y),
            offset,
            ha="left" if x == best else "center",
            va=va,
            size=9.5,
        )
    ax.set(yscale="log", xlim=(1.2, 6.6), ylim=(3e-4, 0.15))
    ax.set_yticks([1e-3, 1e-2, 1e-1], ["0.001", "0.01", "0.1"])
    ax.minorticks_off()
    ax.set_xlabel(r"clipping threshold $c$, in standard deviations")
    ax.set_ylabel(r"distortion $D(c)$, 4 bits")
    return fig


def _g1_fwht(a):
    a = a.copy()
    n = len(a)
    step = 1
    while step < n:
        for i in range(0, n, 2 * step):
            for j in range(i, i + step):
                u, v = a[j], a[j + step]
                a[j], a[j + step] = u + v, u - v
        step *= 2
    return a / math.sqrt(n)


@figure("20-inference-engines/01-quantization", "quant-rotation-spreads-outlier")
def quant_rotation_spreads_outlier(c):
    signs = np.array([1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1, -1, -1, -1, 1, -1])
    rotated = _g1_fwht(signs * _G1_ROW)
    fig, axes = canvas(3.5, nrows=2, sharex=True)
    panels = (
        (axes[0], _G1_ROW, "before: x"),
        (axes[1], rotated, "after: Rx, same length"),
    )
    idx = np.arange(16)
    for ax, v, label in panels:
        peak = np.abs(v).max()
        ax.bar(idx, v, width=0.62, color=c.green)
        for sign in (1, -1):
            ax.axhline(sign * peak, color=c.ink, lw=0.9, ls=(0, (4, 3)))
        ax.axhline(0, color=c.line, lw=0.8)
        note(
            ax,
            f"absmax {peak:.2f}",
            (15.6, -peak),
            (0, -3),
            ha="right",
            va="top",
            size=9.5,
        )
        note(ax, label, (-0.6, 1.42), ha="left", va="bottom", size=9.5)
        ax.set(xlim=(-0.7, 15.7), ylim=(-1.42, 1.42))
        ax.set_yticks([-1, 0, 1])
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[1].set_xlabel("coordinate, d = 16")
    return fig


@figure("20-inference-engines/01-quantization", "quant-method-bit-widths")
def quant_method_bit_widths(c):
    rows = [
        ("QuIP#", 2, 2, "2-bit weights"),
        ("TurboQuant", 2.5, 3.5, "KV cache, online"),
        ("NF4", 4, 4, "fine-tune"),
        ("AWQ, GPTQ", 4, 4, "GPU, W4A16"),
        ("Q4_K_M", 4.5, 4.5, "CPU and edge"),
        ("SmoothQuant", 8, 8, "W8A8, no retrain"),
        ("FP8 E4M3", 8, 8, "H100 throughput"),
    ]
    fig, ax = canvas(3.3)
    n = len(rows)
    for i, (name, lo, hi, goal) in enumerate(rows):
        y = n - 1 - i
        guide(ax, [0, lo], [y, y], c, c.rule)
        if hi > lo:
            ax.plot([lo, hi], [y, y], color=c.green, lw=6, solid_capstyle="round")
        else:
            dot(ax, lo, y, c.green, 7)
        note(ax, goal, (hi, y), (9, 0), ha="left", color=c.muted, size=9.5)
    ax.axvline(16, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "BF16", (16, n - 0.4), (-4, 0), ha="right", va="bottom", size=9.5)
    ax.set_yticks(range(n), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 16.5), ylim=(-0.6, n - 0.1))
    ax.set_xticks([0, 2, 4, 8, 16])
    ax.set_xlabel("bits per weight or KV channel")
    return fig


@figure("20-inference-engines/03-model-loading", "loading-dtype-bit-layouts")
def loading_dtype_bit_layouts(c):
    rows = [
        ("F32", 8, 23, "3.4e38"),
        ("BF16", 8, 7, "3.4e38"),
        ("F16", 5, 10, "65504"),
        ("F8_E4M3", 4, 3, "448"),
        ("F8_E5M2", 5, 2, "57344"),
        ("F4 E2M1", 2, 1, "6"),
    ]
    fig, ax = canvas(2.9)
    n = len(rows)
    h = 0.62
    for i, (name, e, m, top) in enumerate(rows):
        y = n - 1 - i - h / 2
        segments = (("plain", 1, ""), ("green", e, str(e)), ("gold", m, str(m)))
        x = 0
        for kind, bits, text in segments:
            for b in range(bits):
                cell(ax, x + b, y, 1, h, c, kind)
            if bits >= 2:
                note(
                    ax,
                    text,
                    (x + bits / 2, y + h / 2),
                    color=c.paper
                    if kind == "green"
                    else c.on_gold
                    if kind == "gold"
                    else c.ink,
                    size=9,
                )
            x += bits
        note(ax, name, (-0.6, y + h / 2), ha="right", size=9.5)
        note(ax, top, (33, y + h / 2), ha="left", size=9.5)
    head = n - 0.2
    note(ax, "sign", (0, head), ha="left", va="bottom", color=c.muted, size=9.5)
    note(
        ax,
        "exponent: range",
        (4.5, head),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    note(
        ax,
        "mantissa: precision",
        (17, head),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    note(ax, "max", (33, head), ha="left", va="bottom", color=c.muted, size=9.5)
    bare(ax)
    ax.set(xlim=(-6.2, 38.5), ylim=(-0.5, n + 0.25))
    return fig


@figure("20-inference-engines/03-model-loading", "loading-fused-gate-up-slicing")
def loading_fused_gate_up_slicing(c):
    fig, ax = canvas(3.4)
    plans = (
        (
            0.0,
            ["green", "gold", "green", "gold"],
            "per sub-matrix",
            "rank 0 gets [$G_0$; $U_0$]",
        ),
        (
            5.4,
            ["green", "green", "gold", "gold"],
            "contiguous chunk",
            "rank 0 gets all of $G$",
        ),
    )
    names = ["$G_0$", "$G_1$", "$U_0$", "$U_1$"]
    for x, kinds, head, result in plans:
        for k, (kind, name) in enumerate(zip(kinds, names)):
            cell(ax, x, 3 - k, 3.2, 0.92, c, kind, name, size=10.5)
        note(ax, head, (x + 1.6, 4.12), va="bottom", size=10)
        note(ax, result, (x + 1.6, -0.16), va="top", size=9.5)
    for y, label in ((2, "gate rows"), (0, "up rows")):
        ax.plot([-0.25, -0.25], [y, y + 1.92], color=c.muted, lw=1)
        note(ax, label, (-0.4, y + 0.96), ha="right", color=c.muted, size=9.5)
    cell(ax, 3.7, -1.25, 0.45, 0.35, c, "green")
    note(ax, "rank 0", (4.25, -1.07), ha="left", size=9.5)
    cell(ax, 5.9, -1.25, 0.45, 0.35, c, "gold")
    note(ax, "rank 1", (6.45, -1.07), ha="left", size=9.5)
    bare(ax)
    ax.set(xlim=(-2.6, 8.7), ylim=(-1.4, 4.6))
    return fig


@figure("20-inference-engines/03-model-loading", "loading-cold-start-paths")
def loading_cold_start_paths(c):
    rows = [
        ("Hub, one stream", 720, "12 min"),
        ("Object, 25 GbE", 47, "47 s"),
        ("NVMe Gen4, one", 22, "22 s"),
        ("Object, 100 GbE", 14, "14 s"),
        ("NVMe x4, cache", 5.6, "5.6 s"),
        ("PCIe Gen5 x16", 2.8, "2.8 s"),
    ]
    fig, ax = canvas(3.2)
    n = len(rows)
    ax.axvspan(20, 60, color=tint(c.gold, 0.35), lw=0)
    note(ax, "engine init\n20 to 60 s", (34.6, n - 0.35), va="bottom", size=9.5)
    for i, (label, sec, text) in enumerate(rows):
        y = n - 1 - i
        ax.barh(y, sec - 1, left=1, height=0.58, color=c.green)
        note(ax, text, (sec, y), (4, 0), ha="left", size=9.5)
    ax.set_xscale("log")
    ax.set_yticks(range(n), [r[0] for r in reversed(rows)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(1, 3000), ylim=(-0.5, n + 0.45))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("seconds to move 141 GB, 70B in BF16")
    return fig


@figure("20-inference-engines/03-model-loading", "loading-triage-symptom-layers")
def loading_triage_symptom_layers(c):
    layers = ["artifact", "loader", "execution", "tokenizer"]
    rows = [
        ("Won't load", {0: "shard\nmissing", 1: "prefix,\nfused names"}),
        ("Loads but OOMs", {1: "FP32\nupcast", 2: "weights\n+ KV"}),
        ("Slow to start", {0: "Hub pull,\nno cache", 1: "mmap on\nnet FS"}),
        (
            "Gives garbage",
            {0: "no lm_head,\nquant cfg", 1: "TP slice\nof fused", 2: "FP16\noverflow"},
        ),
        ("Worse than base", {3: "template,\ndouble BOS"}),
        ("Never stops", {3: "EOS list"}),
    ]
    fig, ax = canvas(3.9)
    w, h = 1.0, 0.86
    n = len(rows)
    for j, layer in enumerate(layers):
        note(ax, layer, (j * w + w / 2, n + 0.08), va="bottom", size=9.5)
    for i, (symptom, causes) in enumerate(rows):
        y = n - 1 - i
        note(ax, symptom, (-0.08, y + h / 2 + 0.07), ha="right", size=9.5)
        for j in range(len(layers)):
            text = causes.get(j, "")
            cell(
                ax,
                j * w + 0.03,
                y + 0.07,
                w - 0.06,
                h,
                c,
                "soft" if text else "idle",
                text,
                size=9,
            )
    bare(ax)
    ax.set(xlim=(-1.45, 4.02), ylim=(0, n + 0.42))
    return fig


@figure("20-inference-engines/04-serving-and-load", "elastic-break-even-cost")
def elastic_break_even_cost(c):
    fig, ax = canvas(3.2)
    tps = np.linspace(0, 7000, 200)
    shared = 0.20 * tps * 3600 / 1e6
    even = 2.50 / 0.20 * 1e6 / 3600
    ax.axvspan(0, even, color=tint(c.green, 0.10), lw=0)
    ax.plot(tps, shared, color=c.muted, lw=1.6, ls=(0, (4, 3)))
    ax.plot([0, 7000], [2.5, 2.5], color=c.green, lw=1.9)
    note(
        ax,
        "dedicated, USD 2.50/hour",
        (6900, 2.5),
        (0, 5),
        ha="right",
        va="bottom",
        size=9.5,
    )
    note(
        ax,
        "shared: USD 0.20\nper 1M tokens",
        (4950, 4.0),
        (-4, 0),
        ha="right",
        size=9.5,
    )
    guide(ax, [even, even], [0, 2.5], c)
    dot(ax, even, 2.5, c.gold, 7)
    note(ax, "3,470 tok/s", (even, 0), (4, 6), ha="left", va="bottom", size=9.5)
    note(ax, "shared\ncheaper", (even / 2, 3.9), color=c.muted, size=9.5)
    note(ax, "dedicated\ncheaper", ((even + 7000) / 2, 1.3), color=c.muted, size=9.5)
    ax.set(xlim=(0, 7000), ylim=(0, 4.6))
    ax.set_xticks([0, 2000, 4000, 6000], ["0", "2,000", "4,000", "6,000"])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("output tokens per second")
    ax.set_ylabel("USD per hour")
    return fig


@figure("20-inference-engines/04-serving-and-load", "loadtest-mock-sweep-curve")
def loadtest_mock_sweep_curve(c):
    tok = [87, 229, 373]
    rates = [2, 8, 32]
    series = [
        ("TTFT p99, ms", [167.4, 178.2, 391.2], 300, (0, 480), [0, 150, 300, 450]),
        ("TPOT p99, ms", [14.4, 16.4, 27.4], 25, (0, 34), [0, 10, 20, 30]),
    ]
    fig, axes = canvas(3.7, nrows=2, sharex=True)
    for ax, (label, ys, slo, ylim, ticks) in zip(axes, series):
        ax.axhline(slo, color=c.ink, lw=1, ls=(0, (4, 3)))
        note(ax, f"SLO {slo} ms", (60, slo), (0, 4), ha="left", va="bottom", size=9.5)
        ax.plot(tok, ys, color=c.green, lw=1.6)
        for x, y, r in zip(tok, ys, rates):
            dot(ax, x, y, c.green, 6)
            if r == 32:
                note(
                    ax, f"rate {r}", (x, y), (-7, 2), ha="right", va="bottom", size=9.5
                )
            else:
                note(ax, f"rate {r}", (x, y), (0, -9), va="top", size=9.5)
        dot(ax, tok[1], ys[1], c.gold, 12, hollow=True)
        ax.set(ylim=ylim, xlim=(50, 420))
        ax.set_yticks(ticks)
        ax.set_ylabel(label)
    note(axes[0], "operating point", (tok[1], 178.2), (0, 12), va="bottom", size=9.5)
    axes[1].set_xticks([100, 200, 300, 400])
    axes[1].set_xlabel("achieved output tokens per second")
    return fig


# ---------- g6: 28 agents, 29 evaluation, 34, 35, 38 ----------


@figure("28-agents", "fragment-assembly-by-index")
def fragment_assembly_by_index(c):
    fig, ax = canvas(3.7)
    lanes = {0: 0.0, 1: 2.35}
    width = 2.15
    deltas = [
        (0, "soft", "start get_weather"),
        (1, "soft", "start get_time"),
        (1, "gold", '{"tz"'),
        (0, "gold", '{"city":'),
        (1, "gold", ':"UTC"}'),
        (0, "gold", '"Paris"}'),
    ]
    height = 0.62
    top = len(deltas) + 1.2
    for index, name in ((0, "index 0"), (1, "index 1")):
        note(ax, name, (lanes[index] + width / 2, top), color=c.muted, size=9.5)
    for index in (0, 1):
        x = lanes[index] + width / 2
        guide(ax, [x, x], [0.7, len(deltas) + 0.4 - index], c)
    for step, (index, kind, text) in enumerate(deltas):
        y = len(deltas) - step + 0.4
        note(ax, str(step + 1), (-0.15, y), ha="right", color=c.muted, size=9.5)
        cell(ax, lanes[index], y - height / 2, width, height, c, kind, text, size=10)
    ends = {0: '{"city":"Paris"}', 1: '{"tz":"UTC"}'}
    for index, text in ends.items():
        cell(ax, lanes[index], 0.0, width, 0.7, c, "green", text, size=10)
    note(ax, "end", (-0.15, 0.35), ha="right", color=c.muted, size=9.5)
    bare(ax)
    ax.set(xlim=(-0.55, lanes[1] + width + 0.05), ylim=(-0.1, top + 0.3))
    return fig


def _g6_sql_row(ax, c, y, chars, kinds, x0, w, h):
    for i, (ch, kind) in enumerate(zip(chars, kinds)):
        cell(ax, x0 + i * w, y, w, h, c, kind, ch.strip(), size=10)


@figure("28-agents", "sql-cleaned-masked")
def sql_cleaned_masked(c):
    sql = "SELECT * FROM t WHERE name = 'a;b' -- drop"
    lit = range(29, 34)
    comment = range(35, 42)
    cleaned = "".join(" " if i in comment else ch for i, ch in enumerate(sql))
    masked = "".join(
        " " if (i in comment or (i in lit and ch != "'")) else ch
        for i, ch in enumerate(sql)
    )
    kinds = [
        "gold" if i in lit else ("idle" if i in comment else "plain")
        for i in range(len(sql))
    ]
    fig, ax = canvas(3.2)
    w, h, per = 1.0, 1.0, 21
    for seg in range(2):
        lo = seg * per
        base = 4.2 - seg * 3.6
        for r, (label, text) in enumerate((("cleaned", cleaned), ("masked", masked))):
            y = base - r * 1.15
            note(ax, label, (-0.4, y + h / 2), ha="right", color=c.muted, size=9.5)
            _g6_sql_row(ax, c, y, text[lo : lo + per], kinds[lo : lo + per], 0, w, h)
        for pos in (lo, lo + per - 1):
            note(
                ax,
                str(pos),
                (pos - lo + w / 2, base + h),
                (0, 7),
                color=c.muted,
                size=9,
            )
    # the ';' at position 31 sits inside the literal: masked has a blank there
    x = 31 - per + w / 2
    y = 0.6 - 1.15
    arrow(ax, (x, y - 0.55), (x, y - 0.05), c.muted, width=0.9)
    note(
        ax,
        "; inside the literal: blank when masked",
        (x, y - 0.55),
        (0, -7),
        va="top",
        color=c.muted,
        size=9.5,
    )
    cx = 35 - per + 3.5
    note(
        ax,
        "comment: blank in both",
        (cx, y - 1.55),
        (0, 0),
        va="top",
        color=c.muted,
        size=9.5,
    )
    bare(ax)
    ax.set(xlim=(-2.9, per + 0.1), ylim=(-2.6, 5.6))
    return fig


@figure("28-agents", "durable-run-replay-grid")
def durable_run_replay_grid(c):
    steps = ["llm/1", "tool/1/0/lookup", "llm/2", "tool/2/0/create_ticket", "llm/3"]
    runs = {
        "Run 1": ["run", "run", "run", "held", None],
        "Run 2": ["replay", "replay", "replay", "run", "run"],
    }
    kinds = {"run": "green", "replay": "soft", "held": "gold"}
    texts = {"run": "run", "replay": "replay", "held": "needs approval"}
    fig, ax = canvas(3.0)
    w, h, gap = 1.25, 0.72, 0.12
    n = len(steps)
    for i, step in enumerate(steps):
        y = n - 1 - i
        note(ax, step, (-0.15, y + h / 2), ha="right", size=9.5)
    for k, (run, cells) in enumerate(runs.items()):
        x = k * (w + gap)
        note(ax, run, (x + w / 2, n + 0.15), color=c.muted, size=9.5)
        for i, state in enumerate(cells):
            y = n - 1 - i
            if state is None:
                cell(ax, x, y, w, h, c, "idle")
            else:
                cell(ax, x, y, w, h, c, kinds[state], texts[state], size=9.5)
    x = 2 * (w + gap)
    note(ax, "Run 3", (x + w / 2, n + 0.15), color=c.muted, size=9.5)
    cell(
        ax, x, 0, w, n - 1 + h, c, "idle", "recorded\nanswer,\nno step\nruns", size=9.5
    )
    for k, calls in enumerate((2, 3, 3)):
        x = k * (w + gap)
        note(ax, f"{calls} model calls", (x + w / 2, -0.25), color=c.muted, size=9)
    bare(ax)
    ax.set(xlim=(-2.75, 3 * w + 2 * gap + 0.05), ylim=(-0.55, n + 0.45))
    return fig


@figure("29-evaluation", "scorer-ndcg-ranking")
def scorer_ndcg_ranking(c):
    grade = {"a": 2, "b": 0, "c": 1}
    kind = {0: "plain", 1: "soft", 2: "green"}
    fig, ax = canvas(3.4)
    w, h = 0.95, 0.62
    x0 = 0.0
    rows = {
        "retrieved": 4.4,
        "ranked": 3.3,
        "gain": 2.5,
        "ideal": 1.55,
        "ideal gain": 0.75,
    }
    for label, y in rows.items():
        note(ax, label, (-0.15, y + h / 2), ha="right", color=c.muted, size=9.5)
    for i in range(4):
        note(ax, f"rank {i + 1}", (x0 + i * w + w / 2, 5.35), color=c.muted, size=9)
    for i, ident in enumerate(["b", "a", "a", "c"]):
        dup = i == 2
        cell(
            ax,
            x0 + i * w,
            rows["retrieved"],
            w,
            h,
            c,
            "idle" if dup else kind[grade[ident]],
            ident,
            size=10.5,
        )
    for i, ident in enumerate(["b", "a", "c"]):
        cell(
            ax,
            x0 + i * w,
            rows["ranked"],
            w,
            h,
            c,
            kind[grade[ident]],
            f"{ident}: {grade[ident]}",
            size=10,
        )
    cell(ax, x0 + 3 * w, rows["ranked"], w, h, c, "idle")
    arrow(
        ax,
        (x0 + 3.5 * w, rows["retrieved"] - 0.02),
        (x0 + 2.6 * w, rows["ranked"] + h + 0.02),
        c.muted,
        width=0.9,
    )
    for i, gain in enumerate(["0", "1.8928", "0.5"]):
        note(ax, gain, (x0 + i * w + w / 2, rows["gain"] + h / 2), size=10)
    for i, ident in enumerate(["a", "c"]):
        cell(
            ax,
            x0 + i * w,
            rows["ideal"],
            w,
            h,
            c,
            kind[grade[ident]],
            f"{ident}: {grade[ident]}",
            size=10,
        )
    for i, gain in enumerate(["3", "0.6309"]):
        note(ax, gain, (x0 + i * w + w / 2, rows["ideal gain"] + h / 2), size=10)
    sx = x0 + 4 * w + 0.15
    note(ax, "DCG@3 = 2.3928", (sx, rows["gain"] + h / 2), ha="left", size=10)
    note(ax, "IDCG = 3.6309", (sx, rows["ideal gain"] + h / 2), ha="left", size=10)
    note(ax, "nDCG@3 = 2.3928 / 3.6309 = 0.6590", (x0 + 2 * w, 0.0), size=10)
    note(
        ax,
        "cell text: id: grade",
        (sx, rows["retrieved"] + h / 2),
        ha="left",
        color=c.muted,
        size=9,
    )
    bare(ax)
    ax.set(xlim=(-1.35, 6.2), ylim=(-0.3, 5.6))
    return fig


@figure("29-evaluation", "ab-paired-sign-flips")
def ab_paired_sign_flips(c):
    fig, (left, right) = canvas(2.6, gridspec_kw={"width_ratios": [1, 1.35]}, ncols=2)
    base, exp = [0, 1, 0], [1, 1, 0]
    w, h = 0.9, 0.7
    for j, name in enumerate(("base", "exp", "d")):
        note(left, name, (j * w + w / 2, 3.25), color=c.muted, size=9.5)
    for i in range(3):
        y = 2 - i
        note(
            left,
            f"case {i + 1}",
            (-0.12, y + h / 2),
            ha="right",
            color=c.muted,
            size=9.5,
        )
        d = exp[i] - base[i]
        cell(left, 0, y, w, h, c, "plain", str(base[i]), size=10.5)
        cell(left, w, y, w, h, c, "plain", str(exp[i]), size=10.5)
        cell(left, 2 * w, y, w, h, c, "gold" if d else "empty", str(d), size=10.5)
    note(left, r"$\bar d = 1/3$", (1.5 * w, -0.35), size=10.5)
    bare(left)
    left.set(xlim=(-1.35, 3 * w + 0.05), ylim=(-0.7, 3.55))

    for x in (-1 / 3, 1 / 3):
        right.axvline(x, color=c.muted, lw=0.8, ls=(0, (3, 3)))
    right.bar([-1 / 3, 1 / 3], [0.5, 0.5], width=0.16, color=c.green)
    dot(right, 1 / 3, 0.5, c.gold, 7)
    note(right, "observed", (1 / 3, 0.5), (0, 10), va="bottom", size=9.5)
    note(right, "sign flipped", (-1 / 3, 0.5), (0, 10), va="bottom", size=9.5)
    note(
        right,
        "both at least\nas extreme:\np = 1",
        (0.48, 0.25),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    right.set_xticks(
        [-1, -1 / 3, 0, 1 / 3, 1],
        ["\N{MINUS SIGN}1", "\N{MINUS SIGN}1/3", "0", "1/3", "1"],
    )
    right.set_yticks([0, 0.5])
    right.set(xlim=(-1.05, 1.05), ylim=(0, 0.78))
    right.set_xlabel("mean of sign-flipped deltas")
    right.set_ylabel("probability")
    return fig


@figure("34-privacy-and-pii", "pooled-wer-word-cells")
def pooled_wer_word_cells(c):
    rows = [
        ("1", "clear", [("a", "soft"), ("b", "soft")], 0),
        ("2", "clear", [("c", "soft"), (r"d $\rightarrow$ x", "gold")], 1),
        ("3", "noisy", [("e deleted", "idle"), ("f deleted", "idle")], 2),
        ("4", "noisy", [("g", "soft"), ("h", "soft")], 0),
    ]
    fig, ax = canvas(3.0)
    w, h, step = 1.15, 0.62, 0.8
    for i, (ident, group, words, edits) in enumerate(rows):
        y = 3.3 - i * step - (0.25 if i >= 2 else 0)
        note(
            ax,
            f"{ident}  {group}",
            (-0.15, y + h / 2),
            ha="right",
            color=c.muted,
            size=9.5,
        )
        for j, (text, kind) in enumerate(words):
            cell(ax, j * w, y, w, h, c, kind, text, size=10)
        note(
            ax,
            f"{edits} edits" if edits != 1 else "1 edit",
            (2 * w + 0.15, y + h / 2),
            ha="left",
            size=9.5,
        )
    bx = 2 * w + 1.15
    for top, bottom, text in (
        (3.3 + h, 3.3 - step, "clear: 1/4 = 0.25"),
        (3.3 - 2 * step - 0.25 + h, 3.3 - 3 * step - 0.25, "noisy: 2/4 = 0.5"),
    ):
        ax.plot(
            [bx, bx + 0.1, bx + 0.1, bx],
            [top, top, bottom, bottom],
            color=c.muted,
            lw=0.9,
        )
        note(ax, text, (bx + 0.22, (top + bottom) / 2), ha="left", size=10)
    note(ax, "overall: 3 edits / 8 reference words = 0.375", (w, 0.15), size=10)
    bare(ax)
    ax.set(xlim=(-1.35, 6.0), ylim=(-0.1, 4.1))
    return fig


@figure("35-model-and-data-cards", "card-intervals-thresholds")
def card_intervals_thresholds(c):
    # A fixed layout: constrained layout gives this grid float jitter between
    # runs, which changes the SVG clip ids.
    fig, axes = plt.subplots(
        3, figsize=(WIDTH, 3.6), gridspec_kw={"height_ratios": [1, 1.7, 1]}
    )
    fig.subplots_adjust(left=0.19, right=0.97, top=0.98, bottom=0.15, hspace=0.55)
    for ax in axes:
        ax.xaxis.set_major_formatter(plain_number)
    quality, safety, bias = axes

    def _row(ax, y, value, lo, hi):
        ax.plot([lo, hi], [y, y], color=c.green, lw=3, solid_capstyle="butt")
        dot(ax, value, y, c.ink, 5.5)

    def _gate(ax, x, y, text):
        ax.plot([x, x], [y - 0.32, y + 0.32], color=c.gold, lw=2.2)
        note(ax, text, (x, y), (5, 0), ha="left", color=c.muted, size=9)

    _row(quality, 0, 2.395, 2.366, 2.424)
    _gate(quality, 2.6, 0, "gate: upper\nbound $\\leq$ 2.6")
    quality.set_yticks([0], ["bpb"])
    quality.set(xlim=(2.3, 2.75), ylim=(-0.6, 0.6))

    _row(safety, 1, 0.0, 0.0, 0.176)
    _gate(safety, 0.2, 1, "gate $\\leq$ 0.2")
    _row(safety, 0, 0.0, 0.0, 0.324)
    note(safety, "not gated", (0.324, 0), (8, 0), ha="left", color=c.muted, size=9)
    safety.set_yticks([0, 1], ["refusal", "toxicity"])
    safety.set(xlim=(-0.01, 0.45), ylim=(-0.6, 1.6))

    bias.axvline(0, color=c.muted, lw=0.8, ls=(0, (3, 3)))
    _row(bias, 0, 1.503, 0.583, 2.430)
    note(bias, "not gated", (2.430, 0), (8, 0), ha="left", color=c.muted, size=9)
    bias.set_yticks([0], ["gender gap"])
    bias.set(xlim=(-0.3, 3.3), ylim=(-0.6, 0.6))
    bias.set_xlabel("value with its 95% interval")

    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    return fig


@figure("38-professional-responsibility", "wilson-zero-of-n-bound")
def wilson_zero_of_n_bound(c):
    fig, ax = canvas(3.0)
    z2 = 1.959964**2
    n = np.linspace(5, 200, 400)
    ax.plot(n, z2 / (n + z2), color=c.green)
    ax.axhline(0.2, color=c.muted, lw=0.8, ls=(0, (3, 3)))
    note(
        ax,
        "release gate 0.2",
        (200, 0.2),
        (0, 4),
        ha="right",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    upper = z2 / (18 + z2)
    guide(ax, [18, 18], [0, upper], c)
    dot(ax, 18, upper, c.gold, 7)
    note(
        ax,
        "n = 18: upper bound 0.176",
        (18, upper),
        (10, -4),
        ha="left",
        va="top",
        size=10,
    )
    ax.set(xlim=(0, 200), ylim=(0, 0.45))
    ax.set_xlabel("prompts n, with 0 toxic outputs")
    ax.set_ylabel("Wilson 95% upper bound")
    return fig


# ---------- 23 model serving: metrics, speculation, load, regression gate ----------


@figure("23-model-serving", "metrics-histogram-buckets")
def metrics_histogram_buckets(c):
    fig, ax = canvas(2.9)
    heads = [
        "up to 0.1",
        "(0.1, 0.5]",
        "(0.5, 1]",
        "above 1",
    ]
    observed = [["0.05", "0.1"], ["0.3"], [], ["2.0"]]
    counts = [2, 1, 0, 1]
    wire = ["0.1", "0.5", "1", "+Inf"]
    w = 0.92
    running = 0
    for j in range(4):
        x = j * 1.0
        note(ax, heads[j], (x + w / 2, 3.55), size=9)
        values = observed[j]
        if values:
            chip = w / 2 - 0.04
            start = x + (w - len(values) * chip - (len(values) - 1) * 0.06) / 2
            for k, value in enumerate(values):
                cell(
                    ax,
                    start + k * (chip + 0.06),
                    2.55,
                    chip,
                    0.55,
                    c,
                    "gold",
                    value,
                    size=9.5,
                )
        else:
            cell(ax, x, 2.55, w, 0.55, c, "idle", "none", size=9)
        cell(ax, x, 1.55, w, 0.55, c, "plain", str(counts[j]), size=10)
        running += counts[j]
        cell(ax, x, 0.55, w, 0.55, c, "green", str(running), size=10)
        note(ax, f'le="{wire[j]}"', (x + w / 2, 0.3), color=c.muted, size=9)
    for y, text in (
        (2.82, "observed"),
        (1.82, "per bucket $c_j$"),
        (0.82, "on the wire $C_j$"),
    ):
        note(ax, text, (-0.12, y), ha="right", size=9.5)
    note(ax, "+Inf = _count = 4", (3.92, -0.05), ha="right", color=c.muted, size=9)
    bare(ax)
    ax.set(xlim=(-1.45, 3.95), ylim=(-0.25, 3.8))
    return fig


@figure("23-model-serving", "metrics-span-tree")
def metrics_span_tree(c):
    fig, ax = canvas(2.75)
    marks = {"received": 0.0, "admitted": 0.22, "first token": 0.48, "end": 1.0}
    rows = [
        ("gateway span", -0.06, 1.06, "idle", ""),
        ("SERVER", 0.0, 1.0, "green", "POST /v1/chat/completions"),
        ("engine.queue", 0.0, 0.22, "soft", ""),
        ("engine.prefill", 0.22, 0.48, "gold", ""),
        ("engine.decode", 0.48, 1.0, "soft", ""),
    ]
    for i, (name, start, end, kind, text) in enumerate(rows):
        y = 4 - i
        hbar(ax, y, start, end - start, c, kind, text, height=0.6, size=9)
        note(ax, name, (-0.1, y), ha="right", size=9.5)
    note(ax, "span 00f0...02b7", (0.74, 4), color=c.muted, size=9)
    for x in marks.values():
        guide(ax, [x, x], [-0.45, 4.4], c)
    for name, x in marks.items():
        note(ax, name, (x, -0.75), size=9, color=c.muted)
    note(
        ax,
        "trace 4bf9...4736 on every span",
        (1.06, 4.75),
        ha="right",
        color=c.muted,
        size=9,
    )
    bare(ax)
    ax.set(xlim=(-0.47, 1.08), ylim=(-1.0, 4.9))
    return fig


@figure("23-model-serving", "spec-prompt-lookup")
def spec_prompt_lookup(c):
    fig, ax = canvas(2.5)
    context = [5, 6, 7, 8, 5, 6]
    w = 0.86
    for i, token in enumerate(context):
        kind = "green" if i >= 4 else "soft" if i < 2 else "plain"
        cell(ax, i, 2.0, w, 0.7, c, kind, str(token), size=11)
        note(ax, str(i), (i + w / 2, 2.95), color=c.muted, size=9)
    for i, token in zip(range(2, 5), (7, 8, 5)):
        cell(ax, i, 0.55, w, 0.7, c, "gold", str(token), size=11)
        guide(ax, [i + w / 2, i + w / 2], [1.27, 1.98], c)
    note(ax, "context", (-0.15, 2.35), ha="right", size=9.5)
    note(ax, "draft, k = 3", (-0.15, 0.9), ha="right", size=9.5)
    note(ax, "earlier match", (0.93, 1.72), color=c.muted, size=9)
    note(ax, "suffix, n = 2", (4.93, 1.72), color=c.muted, size=9)
    note(ax, "runs into the suffix", (4.43, 0.3), ha="center", color=c.muted, size=9)
    bare(ax)
    ax.set(xlim=(-1.55, 5.95), ylim=(0.1, 3.15))
    return fig


@figure("23-model-serving", "spec-kv-rollback")
def spec_kv_rollback(c):
    fig, ax = canvas(2.9)
    slot = 0.34
    gap = 0.3
    rows = [
        (1.6, "before", [range(4), range(4), range(2)], 10),
        (0.4, "keep 5", [range(4), range(1), None], 5),
    ]
    for y, label, blocks, total in rows:
        note(ax, label, (-0.12, y + slot / 2 + 0.06), ha="right", size=9.5)
        for b, filled in enumerate(blocks):
            left = b * (4 * slot + gap)
            if filled is None:
                cell(ax, left, y, 4 * slot, slot + 0.12, c, "idle", "released", size=9)
                continue
            for s in range(4):
                position = b * 4 + s
                if s in filled:
                    kind = "green" if position < 5 else "gold"
                else:
                    kind = "empty"
                cell(
                    ax,
                    left + s * slot + 0.015,
                    y,
                    slot - 0.03,
                    slot + 0.12,
                    c,
                    kind,
                    str(position) if kind != "empty" else "",
                    size=9,
                )
            note(
                ax,
                f"fill {len(filled)}",
                (left + 2 * slot, y - 0.14),
                color=c.muted,
                size=9,
            )
    for b in range(3):
        note(ax, f"block {b + 1}", (b * (4 * slot + gap) + 2 * slot, 2.42), size=9.5)
    for x, kind, text in ((0.0, "green", "kept"), (0.9, "gold", "rejected draft")):
        cell(ax, x, -0.42, 0.2, 0.2, c, kind)
        note(ax, text, (x + 0.28, -0.32), ha="left", color=c.muted, size=9)
    bare(ax)
    ax.set(xlim=(-0.95, 3 * 4 * slot + 2 * gap + 0.05), ylim=(-0.5, 2.6))
    return fig


@figure("23-model-serving", "loadgen-coordinated-omission")
def loadgen_coordinated_omission(c):
    fig, axes = canvas(3.6, nrows=2, sharex=True)
    sends = [round(0.1 * i, 1) for i in range(20)]
    service = 0.05
    open_loop = [(s, 1.5 - s + service if 0.5 <= s < 1.5 else service) for s in sends]
    closed = [(s, service) for s in sends if s < 0.5 or s >= 1.6]
    closed.append((0.5, 1.0 + service))
    panels = [
        (axes[0], open_loop, "open loop"),
        (axes[1], closed, "closed loop"),
    ]
    for ax, points, title in panels:
        ax.axvspan(0.5, 1.5, color=tint(c.gold, 0.28), lw=0, zorder=0)
        for s, latency in points:
            ax.plot([s, s], [0, latency], color=c.green, lw=1.4, zorder=3)
            dot(ax, s, latency, c.green, 4.5)
        note(ax, title, (-0.05, 1.32), ha="left", va="center", size=10)
        ax.set(ylim=(0, 1.2), xlim=(-0.08, 2.0))
        ax.set_yticks([0, 0.5, 1])
        ax.set_ylabel("latency, s")
    note(axes[0], "stall, 1 s", (1.0, 1.32), color=c.muted, size=9.5)
    note(axes[1], "no requests sent", (1.05, 0.3), color=c.muted, size=9.5)
    axes[1].set_xticks([0, 0.5, 1, 1.5, 2])
    axes[1].set_xlabel("intended send time, s (10 per second)")
    return fig


@figure("23-model-serving", "gate-permutation-test")
def gate_permutation_test(c):
    fig, ax = canvas(2.7)
    pool = [10, 20, 30, 40, 50, 60]
    diffs = []
    for i in range(6):
        for j in range(i + 1, 6):
            for k in range(j + 1, 6):
                head = pool[i] + pool[j] + pool[k]
                diffs.append(round((2 * head - sum(pool)) / 3, 6))
    stacks = {}
    for d in sorted(diffs):
        stacks[d] = stacks.get(d, 0) + 1
        observed = d == 30
        dot(ax, d, stacks[d], c.gold if observed else c.green, 7.5 if observed else 6)
    guide(ax, [30, 30], [0, 3.4], c, color=c.ink)
    note(
        ax,
        "observed d = 30\n1 of 20 at or above",
        (30, 3.5),
        (-4, 0),
        ha="right",
        va="bottom",
        size=9.5,
    )
    ax.set(xlim=(-33, 33), ylim=(0, 4.6))
    ax.set_xticks([-30, -20, -10, 0, 10, 20, 30])
    ax.set_yticks([0, 1, 2, 3])
    ax.set_xlabel("head mean minus base mean, ms")
    ax.set_ylabel("relabelings")
    return fig


# ---------- 24 model routing ----------


@figure("24-model-routing", "router-switch-payback")
def router_switch_payback(c):
    fig, ax = canvas(3.0)
    turns = np.arange(1, 11)
    stay = 0.075 * turns
    switch = 0.105 + 0.015 * (turns - 1)
    ax.plot(turns, stay, color=c.ink, lw=1.6)
    ax.plot(turns, switch, color=c.green, lw=1.8)
    for t, a, b in zip(turns, stay, switch):
        dot(ax, t, a, c.ink, 4.5)
        dot(ax, t, b, c.green, 4.5)
    note(
        ax,
        "stay on strong, \\$0.750",
        (10, 0.75),
        (-6, 2),
        ha="right",
        va="bottom",
        size=9.5,
    )
    note(
        ax,
        "switch to small, \\$0.240",
        (10, 0.24),
        (-6, 8),
        ha="right",
        va="bottom",
        size=9.5,
    )
    note(
        ax,
        "turn 1: switch \\$0.105, stay \\$0.075",
        (1.2, 0.015),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(0.6, 10.4), ylim=(0, 0.82))
    ax.set_xticks([1, 2, 4, 6, 8, 10])
    ax.set_yticks([0, 0.25, 0.5, 0.75])
    ax.set_xlabel("turns")
    ax.set_ylabel("total cost, USD")
    return fig


@figure("24-model-routing", "cache-round-trip-cost")
def cache_round_trip_cost(c):
    rows = [
        ("stay on strong, cache hit", 0.05, "green", "\\$0.05"),
        ("switch to cheap, cache miss", 0.05, "green", "\\$0.05"),
        ("switch back, cache expired", 0.50, "gold", "\\$0.50"),
    ]
    fig, ax = canvas(2.1)
    for i, (label, cost, kind, text) in enumerate(rows):
        y = 2 - i
        hbar(ax, y, 0, cost, c, kind, height=0.56)
        note(ax, text, (cost, y), (6, 0), ha="left", size=9.5)
    ax.set_yticks([2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(0, 0.6), ylim=(-0.45, 2.45))
    ax.set_xticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("input cost of the next turn, 100K tokens, USD")
    return fig


# ---------- 20 inference engines: engine internals, Kubernetes fleets, runtime ----------


def _g2_axis_left(ax, labels):
    """Row labels on the y axis with no spine or ticks."""
    ax.set_yticks(range(len(labels)), list(reversed(labels)))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


@figure("20-inference-engines", "engine-kv-block-sizing")
def engine_kv_block_sizing(c):
    fig, ax = canvas(3.0)
    bare(ax)
    # One 80 GiB H100: weights, the rest of the profiling peak, the KV pool, unused.
    y = 3.0
    hbar(ax, y, 0, 15, c, "plain", "weights 15", height=0.8)
    hbar(ax, y, 15, 2, c, "idle", height=0.8)
    hbar(ax, y, 17, 55, c, "green", "KV pool 55 GiB", height=0.8)
    hbar(ax, y, 72, 8, c, "empty", height=0.8)
    ax.plot([0, 0, 17, 17], [y + 0.5, y + 0.6, y + 0.6, y + 0.5], color=c.muted, lw=0.9)
    note(
        ax,
        "peak during profiling",
        (0, y + 0.6),
        (0, 3),
        ha="left",
        va="bottom",
        size=9.5,
    )
    ax.plot([72, 72], [y - 0.6, y + 0.6], color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "util 0.90", (72, y + 0.6), (0, 3), va="bottom", size=9.5)
    note(
        ax,
        "80 GiB",
        (80, y - 0.4),
        (0, -3),
        ha="right",
        va="top",
        color=c.muted,
        size=9,
    )
    # The pool cut into blocks.
    yb = 1.55
    n = 14
    w = 55 / n
    for i in range(n):
        if i == n - 3:
            note(ax, "$\\cdots$", (17 + (i + 0.5) * w, yb), color=c.muted)
            continue
        kind = "gold" if i == 0 else "soft"
        cell(ax, 17 + i * w, yb - 0.3, w, 0.6, c, kind)
    guide(ax, [17, 17], [y - 0.4, yb + 0.3], c)
    guide(ax, [72, 72], [y - 0.6, yb + 0.3], c)
    note(ax, "$\\approx$ 28,000 blocks", (17, yb), (-6, 0), ha="right", size=9.5)
    # One block opened up: 16 token slots of 128 KiB.
    y1 = 0.2
    for s in range(16):
        ax.add_patch(
            Rectangle((17 + s * 2.4 + 0.15, y1 - 0.3), 2.1, 0.6, fc=c.gold, ec="none")
        )
    ax.plot([17, 17], [yb - 0.3, y1 + 0.3], color=c.gold, lw=1.4)
    ax.plot([17 + w, 17 + 38.4], [yb - 0.3, y1 + 0.3], color=c.gold, lw=1.4)
    note(ax, "1 block, 2 MiB", (17, y1), (-6, 0), ha="right", size=9.5)
    note(
        ax,
        "16 tokens $\\times$ 128 KiB",
        (17 + 19.2, y1 - 0.3),
        (0, -4),
        va="top",
        size=9.5,
    )
    note(
        ax,
        "$\\approx$ 450,000\ntokens in all",
        (80, yb - 0.75),
        ha="right",
        va="center",
        size=9.5,
    )
    ax.set(xlim=(0, 80), ylim=(-0.75, 3.95))
    return fig


@figure("20-inference-engines/07-gpu-kubernetes-deployment", "fleet-gpu-node-packing")
def fleet_gpu_node_packing(c):
    fig, ax = canvas(2.6)
    bare(ax)
    layouts = [
        ("default spread: three and two", [[1, 3, 5], [2, 4]]),
        ("bin-packed: four and one", [[1, 2, 3, 4], [5]]),
    ]
    for row, (label, nodes) in enumerate(layouts):
        y = 2.6 - row * 2.2
        note(ax, label, (0, y + 0.95), ha="left", va="bottom", size=9.5)
        for k, pods in enumerate(nodes):
            x0 = k * 9.2
            if row == 0:
                note(ax, f"node {k + 1}, 8 GPUs", (x0 + 4, 4.9), color=c.muted, size=9)
            for slot in range(4):
                x = x0 + slot * 2
                if slot < len(pods):
                    cell(
                        ax,
                        x + 0.08,
                        y,
                        1.84,
                        0.8,
                        c,
                        "green",
                        f"r{pods[slot]}",
                        size=9.5,
                    )
                else:
                    cell(ax, x + 0.08, y, 0.88, 0.8, c, "idle")
                    cell(ax, x + 1.04, y, 0.88, 0.8, c, "idle")
    note(
        ax, "pod: 2 GPUs, TP=2", (0, -0.35), ha="left", va="top", color=c.muted, size=9
    )
    note(
        ax,
        "dashed: 1 free GPU",
        (17.2, -0.35),
        ha="right",
        va="top",
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(0, 17.2), ylim=(-0.9, 5.2))
    return fig


@figure(
    "20-inference-engines/07-gpu-kubernetes-deployment",
    "weight-staging-scale-out-storm",
)
def weight_staging_scale_out_storm(c):
    fig, ax = canvas(2.4)
    rows = ["node-local NVMe", "object-store streaming", "shared NFS volume"]
    hbar(ax, 2, 0, 10, c, "green")
    note(ax, "10 s", (10, 2), (5, 0), ha="left", size=9.5)
    hbar(ax, 1, 0, 30, c, "green")
    hbar(ax, 1, 30, 60, c, "soft")
    note(ax, "30 to 90 s", (90, 1), (5, 0), ha="left", size=9.5)
    hbar(ax, 0, 0, 233, c, "gold", "350 GB / 1.5 GB/s", size=9.5)
    note(ax, "233 s", (233, 0), (5, 0), ha="left", size=9.5)
    _g2_axis_left(ax, rows)
    ax.set(xlim=(0, 270), ylim=(-0.55, 2.55))
    ax.set_xticks([0, 60, 120, 180, 240])
    ax.set_xlabel("seconds until the fifth 70 GB replica has its weights")
    return fig


@figure("20-inference-engines/07-gpu-kubernetes-deployment", "scale-out-lead-time")
def scale_out_lead_time(c):
    fig, ax = canvas(2.6)
    cases = [("short case", (3, 1, 2)), ("long case", (6, 2, 4))]
    kinds = ("plain", "soft", "green")
    for i, (_, parts) in enumerate(cases):
        y = 1 - i
        left = 0
        for part, kind in zip(parts, kinds):
            text = "" if (i, kind) == (0, "green") else f"{part}"
            hbar(ax, y, left, part, c, kind, text, height=0.56)
            left += part
        if i == 0:
            note(ax, "2", (5.5, y), color=c.paper, size=9.5)
        note(ax, f"{left} min", (left, y), (5, 0), ha="left", size=9.5)
    ax.axvline(5, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "traffic doubles", (5, 1.62), (-4, 0), ha="right", va="center", size=9.5)
    # Key for the three segments, above the bars.
    for x, kind, text in (
        (0, "plain", "new node"),
        (4.6, "soft", "GPU Operator"),
        (9.2, "green", "cold start"),
    ):
        cell(ax, x, 2.15, 0.45, 0.26, c, kind)
        note(ax, text, (x + 0.6, 2.28), ha="left", size=9)
    _g2_axis_left(ax, [name for name, _ in cases])
    ax.set(xlim=(0, 13.5), ylim=(-0.45, 2.5))
    ax.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax.set_xlabel("minutes from the scale-out decision to the first token")
    return fig


@figure(
    "20-inference-engines/07-gpu-kubernetes-deployment", "disaggregated-pool-gpu-count"
)
def disaggregated_pool_gpu_count(c):
    fig, ax = canvas(2.5)
    rows = [
        ("disaggregated,\nthroughput only", [("gold", 2, "P"), ("green", 4, "D D")]),
        (
            "disaggregated,\nsurvive one loss",
            [("gold", 4, "P P"), ("green", 6, "D D D")],
        ),
        ("aggregated,\n5 replicas", [("plain", 10, "5 $\\times$ TP=2")]),
    ]
    for i, (_, parts) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for kind, gpus, text in parts:
            hbar(ax, y, left, gpus, c, kind, text, height=0.58)
            left += gpus
        note(ax, f"{left} GPUs", (left, y), (5, 0), ha="left", size=9.5)
    _g2_axis_left(ax, [r[0] for r in rows])
    ax.tick_params(axis="y", labelsize=9.5)
    note(
        ax,
        "P: prefill, D: decode instance, TP=2 each",
        (0, 2.45),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(0, 12.5), ylim=(-0.45, 2.75))
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_xlabel("H100 GPUs")
    return fig


@figure(
    "20-inference-engines/07-gpu-kubernetes-deployment", "failover-node-loss-capacity"
)
def failover_node_loss_capacity(c):
    fig, ax = canvas(2.6)
    rows = [
        ("bin-packed 4 + 1", 5, 1),
        ("spread 3 + 2", 5, 2),
        ("3 nodes, 2 + 2 + 2", 6, 4),
    ]
    for i, (_, total, left_after) in enumerate(rows):
        y = len(rows) - 1 - i
        hbar(ax, y, 0, total * 6, c, "empty", height=0.56)
        kind = "green" if left_after * 6 >= 20 else "gold"
        hbar(ax, y, 0, left_after * 6, c, kind, f"{left_after * 6}", height=0.56)
        note(ax, f"of {total * 6}", (total * 6, y), (5, 0), ha="left", size=9.5)
    ax.axvline(20, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "peak 20 req/s", (20, 2.4), (4, 0), ha="left", va="bottom", size=9.5)
    _g2_axis_left(ax, [r[0] for r in rows])
    ax.set(xlim=(0, 44), ylim=(-0.45, 2.75))
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("req/s left after losing the largest node")
    return fig


@figure("20-inference-engines", "lora-finetune-memory")
def lora_finetune_memory(c):
    fig, ax = canvas(2.5)
    rows = [
        ("full fine-tune", 128.5, 0),
        ("LoRA, BF16 base", 16.06, 0.7),
        ("QLoRA, NF4 base", 4.5, 0.7),
    ]
    for i, (_, base, adapter) in enumerate(rows):
        y = len(rows) - 1 - i
        if adapter == 0:
            hbar(ax, y, 0, base, c, "plain", height=0.56)
            note(ax, "16 B per parameter", (52, y), size=9.5)
            total = base
        else:
            hbar(ax, y, 0, base, c, "plain", height=0.56)
            hbar(ax, y, base, adapter * 3, c, "gold", height=0.56)
            total = base + adapter
        note(ax, f"$\\approx$ {total:.0f} GB", (131, y), ha="left", size=9.5)
    for gb in (24, 80):
        ax.axvline(gb, color=c.muted, lw=0.9, ls=(0, (3, 3)), zorder=0)
        note(
            ax,
            f"{gb} GB GPU",
            (gb, 2.42),
            (3, 0),
            ha="left",
            va="bottom",
            color=c.muted,
            size=9,
        )
    note(
        ax,
        "gold: adapter, 0.7 GB,\ndrawn 3 times wider",
        (52, 0.5),
        color=c.muted,
        size=9,
    )
    _g2_axis_left(ax, [r[0] for r in rows])
    ax.set(xlim=(0, 150), ylim=(-0.45, 2.75))
    ax.set_xticks([0, 40, 80, 120])
    ax.set_xlabel("GB before activations, Llama-3.1-8B, AdamW")
    return fig


@figure("20-inference-engines", "batching-weight-reuse-ridge")
def batching_weight_reuse_ridge(c):
    fig, ax = canvas(3.2)
    b = np.logspace(0, np.log10(4096), 300)
    ax.plot(b, np.minimum(1000, 4 * b), color=c.green, lw=1.8)
    guide(ax, [250, 250], [1, 1000], c)
    dot(ax, 250, 1000, c.ink)
    note(ax, "ridge: 250 tokens", (250, 1000), (0, 8), va="bottom", size=9.5)
    dot(ax, 1, 4, c.gold, 6.5)
    note(
        ax,
        "one decode stream:\n4 TFLOP/s",
        (1, 4),
        (8, -3),
        ha="left",
        va="top",
        size=9.5,
    )
    note(ax, "bandwidth-bound", (5, 200), color=c.muted, size=9.5)
    note(ax, "compute-bound", (1300, 600), color=c.muted, size=9.5)
    ax.set(xscale="log", yscale="log", xlim=(0.8, 5000), ylim=(1, 3000))
    ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
    ax.minorticks_off()
    ax.set_xlabel("tokens per step, B (FLOP per byte $\\approx$ B)")
    ax.set_ylabel("attainable TFLOP/s")
    return fig


@figure("20-inference-engines", "step-token-budget-mix")
def step_token_budget_mix(c):
    fig, ax = canvas(2.5)
    rows = [
        ("32 decoding", [("green", 32, "")]),
        (
            "31 decoding,\n1 prompt chunk",
            [("green", 31, ""), ("gold", 2017, "prefill chunk 2,017")],
        ),
        ("32 prompts\nprefilling", [("gold", 2048, "32 $\\times$ 64 prompt tokens")]),
    ]
    for i, (_, parts) in enumerate(rows):
        y = len(rows) - 1 - i
        left = 0
        for kind, n, text in parts:
            hbar(ax, y, left, n, c, kind, text, height=0.56)
            left += n
    note(ax, "32 tokens", (32, 2), (5, 0), ha="left", size=9.5)
    ax.axvline(2048, color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "budget 2,048", (2048, 2.42), (-4, 0), ha="right", va="bottom", size=9.5)
    _g2_axis_left(ax, [r[0] for r in rows])
    ax.tick_params(axis="y", labelsize=9.5)
    ax.set(xlim=(0, 2200), ylim=(-0.45, 2.75))
    ax.set_xticks([0, 500, 1000, 1500, 2000], ["0", "500", "1,000", "1,500", "2,000"])
    ax.set_xlabel("tokens in one step, same 32 active sequences")
    return fig


@figure("20-inference-engines", "replicas-versus-tp8-layout")
def replicas_versus_tp8_layout(c):
    fig, ax = canvas(2.9)
    bare(ax)
    rows = [
        ("8 replicas, TP=1", "W", "lost: 1 of 8 replicas"),
        ("1 replica, TP=8", "W/8", "lost: the only replica"),
    ]
    for r, (label, text, outcome) in enumerate(rows):
        y = 2.7 - r * 2.3
        note(ax, label, (0, y + 0.95), ha="left", va="bottom", size=9.5)
        for g in range(8):
            if g == 5:
                cell(ax, g + 0.06, y, 0.88, 0.8, c, "gold", "$\\times$", size=11)
            elif r == 1:
                cell(ax, g + 0.06, y, 0.88, 0.8, c, "soft", text, size=9)
            else:
                cell(ax, g + 0.06, y, 0.88, 0.8, c, "green", text, size=9.5)
        if r == 1:
            ax.plot([0.5, 7.5], [y - 0.25, y - 0.25], color=c.muted, lw=1)
            for g in range(8):
                ax.plot([g + 0.5, g + 0.5], [y - 0.25, y], color=c.muted, lw=1)
            note(
                ax,
                "all-reduce on every layer",
                (4, y - 0.25),
                (0, -4),
                va="top",
                color=c.muted,
                size=9,
            )
        note(ax, outcome, (8, y + 0.95), ha="right", va="bottom", size=9.5)
    ax.set(xlim=(0, 8), ylim=(-0.4, 4.0))
    return fig


@figure("20-inference-engines", "goodput-request-funnel")
def goodput_request_funnel(c):
    fig, ax = canvas(2.3)
    rows = [
        ("arrived", 600, "plain", "10 req/s offered"),
        ("succeeded", 540, "soft", "9 req/s throughput"),
        ("met both SLOs", 480, "green", "8 req/s goodput"),
    ]
    for i, (_, n, kind, rate) in enumerate(rows):
        y = len(rows) - 1 - i
        hbar(ax, y, 0, n, c, kind, f"{n}", height=0.58)
        note(ax, rate, (n, y), (5, 0), ha="left", size=9.5)
    _g2_axis_left(ax, [r[0] for r in rows])
    ax.set(xlim=(0, 900), ylim=(-0.45, 2.45))
    ax.set_xticks([0, 200, 400, 600])
    ax.set_xlabel("requests in one 60-second window")
    return fig


def _g2_node(ax, c, x, y, text, kind, w=1.7):
    cell(ax, x - w / 2, y - 0.3, w, 0.6, c, kind, text, size=9.5)


@figure("20-inference-engines", "reduction-order-trees")
def reduction_order_trees(c):
    fig, ax = canvas(2.9)
    bare(ax)
    big, neg = "$10^{16}$", "$-10^{16}$"
    trees = [
        (0.0, "(a + b) + c", ((0, 1), 2), "0.0", "1.0"),
        (6.0, "a + (b + c)", (0, (1, 2)), neg, "0.0"),
    ]
    for x0, label, shape, inner, result in trees:
        leaves = [
            (x0 + 0.9, "a: " + big),
            (x0 + 2.7, "b: " + neg),
            (x0 + 4.5, "c: 1.0"),
        ]
        for x, text in leaves:
            _g2_node(ax, c, x, 0.4, text, "plain")
        pair = shape[0] if isinstance(shape[0], tuple) else shape[1]
        lone = shape[1] if isinstance(shape[0], tuple) else shape[0]
        mx = (leaves[pair[0]][0] + leaves[pair[1]][0]) / 2
        for k in pair:
            ax.plot([leaves[k][0], mx], [0.7, 1.6], color=c.muted, lw=1, zorder=0)
        _g2_node(ax, c, mx, 1.9, inner, "soft")
        rx = (mx + leaves[lone][0]) / 2
        ax.plot([mx, rx], [2.2, 3.1], color=c.muted, lw=1, zorder=0)
        ax.plot([leaves[lone][0], rx], [0.7, 3.1], color=c.muted, lw=1, zorder=0)
        _g2_node(ax, c, rx, 3.4, result, "green")
        note(ax, label, (x0 + 2.7, -0.15), va="top", size=10)
    note(
        ax,
        "c is lost when rounding b + c",
        (8.7, -0.15),
        (0, -16),
        va="top",
        color=c.muted,
        size=9,
    )
    ax.set(xlim=(-0.05, 11.45), ylim=(-1.1, 3.8))
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
