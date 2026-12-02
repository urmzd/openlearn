#!/usr/bin/env python3
"""Draw the lesson figures of AI Engineering, second set.

This set covers vision, speech, training frameworks and scale, post-training,
training methods, inference, kernels, the capstones and the two book maps.
Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of boxes and arrows in
the same lessons are D2 files, rendered by scripts/figures/d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/ai_engineering_lessons_b.py \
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
from matplotlib.patches import FancyBboxPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/ai-engineering", salt="openlearn-ai-engineering-lessons-b")
figure = BOOK.figure


# ---------- shared drawing helpers ----------


def plain_number(value, _position=None) -> str:
    return f"{value:g}".replace("-", "\N{MINUS SIGN}")


def canvas(height: float = 3.4, width: float = WIDTH, **kwargs):
    """A figure in the book's width. Axes format numbers with a true minus."""
    fig, axes = plt.subplots(figsize=(width, height), layout="constrained", **kwargs)
    for ax in np.atleast_1d(axes).flat:
        ax.xaxis.set_major_formatter(plain_number)
        ax.yaxis.set_major_formatter(plain_number)
    return fig, axes


def board(height: float = 3.4, width: float = WIDTH, xlim=(0, 10), ylim=(0, 6)):
    """A figure with one bare axes in data units, for grids and layouts."""
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_axis_off()
    return fig, ax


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


def cell(ax, x, y, w, h, c, kind, text="", text_color=None, size=None):
    """A box in a grid. `kind` is a role: green, gold, soft, plain, empty or idle."""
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


def card(ax, x, y, w, h, c, kind="plain", text="", size=None, radius=0.08):
    """A rounded box with centred text, in the same roles as `cell`."""
    styles = {
        "green": (c.green, c.green, c.paper),
        "gold": (c.gold, c.gold, c.on_gold),
        "soft": (c.green_low, c.green, c.ink),
        "plain": (c.card, c.line, c.ink),
        "idle": ("none", c.line, c.muted),
    }
    face, edge, ink = styles[kind]
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={radius}",
            fc=face,
            ec=edge,
            lw=0.9,
            ls=(0, (3, 2)) if kind == "idle" else "-",
        )
    )
    if text:
        note(ax, text, (x + w / 2, y + h / 2), color=ink, size=size)


def hbar(ax, y, left, width, c, kind, text="", height=0.62, size=9.5):
    cell(ax, left, y - height / 2, width, height, c, kind, text, size=size)


# Silence "imported but unused" for helpers that only some figures need.
_ = (math, tint)


# ---------- figures ----------


# ---------- 22 kernels ----------


@figure("22-kernels", "parallel-for-ranges")
def parallel_for_ranges(c):
    fig, ax = board(3.0, xlim=(-0.1, 10.1), ylim=(0, 6.0))
    ranges = ((0, 4, "green"), (4, 8, "soft"), (8, 10, "gold"))
    note(
        ax,
        "n = 10, g = 4: R = 3 ranges, fixed by n and g alone",
        (0, 5.8),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    for k, (lo, hi, kind) in enumerate(ranges):
        for i in range(lo, hi):
            cell(ax, i + 0.04, 4.0, 0.92, 0.8, c, kind, str(i), size=10)
        note(
            ax,
            f"k = {k}: [{lo}, {hi})",
            ((lo + hi) / 2, 4.8),
            (0, 3),
            va="bottom",
            size=9.5,
        )
    runs = (
        (
            "p = NULL: the caller runs every range",
            ("worker 0", "worker 0", "worker 0"),
            2.75,
        ),
        (
            "4-thread pool, one possible run",
            ("caller (worker 0)", "worker 2", "worker 1"),
            0.95,
        ),
    )
    for title, workers, y in runs:
        note(ax, title, (0, y + 0.72), ha="left", color=c.muted, size=9.5)
        for (lo, hi, kind), who in zip(ranges, workers):
            cell(ax, lo + 0.04, y - 0.4, hi - lo - 0.08, 0.7, c, kind, who, size=9.5)
    note(
        ax,
        "worker 3 reads next = 3, which is not below R, and takes nothing",
        (0, 0.1),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure("22-kernels", "packed-micro-tile")
def packed_micro_tile(c):
    fig, ax = board(3.1, xlim=(-0.2, 19.9), ylim=(-1.6, 8.6))
    a_panel = ((1, 2, 3), (4, 5, 6), (None, None, None), (None, None, None))
    b_panel = ((7, 8), (9, 10), (11, 12))
    acc = {(0, 0): 58, (0, 1): 64, (1, 0): 139, (1, 1): 154}
    left, top = 3.7, 4.0  # accumulator: columns from `left`, rows below `top`
    # pack_b: 3 rows of 16, two real columns, 14 zeros.
    for k in range(3):
        for j in range(16):
            value = b_panel[k][j] if j < 2 else None
            cell(
                ax,
                left + j,
                top + 0.4 + (2 - k),
                1,
                1,
                c,
                "soft" if value else "empty",
                "" if value is None else str(value),
                size=9,
            )
        note(
            ax,
            f"k = {k}",
            (left - 0.15, top + 0.9 + (2 - k)),
            ha="right",
            color=c.muted,
            size=9,
        )
    note(
        ax,
        "pack_b: 3 rows of 16, 14 zeros of padding per row",
        (left + 16, top + 3.75),
        ha="right",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    # pack_a: 4 rows by 3 k values, rows 2 and 3 zero.
    for r in range(4):
        for k in range(3):
            value = a_panel[r][k]
            cell(
                ax,
                k,
                top - 1 - r,
                1,
                1,
                c,
                "soft" if value else "empty",
                "" if value is None else str(value),
                size=9,
            )
    note(ax, "pack_a: 4 × 3", (1.5, top - 4.25), va="top", color=c.muted, size=9.5)
    # The 4 x 16 accumulator; the store writes the 2 x 2 corner.
    for r in range(4):
        for j in range(16):
            value = acc.get((r, j))
            cell(
                ax,
                left + j,
                top - 1 - r,
                1,
                1,
                c,
                "green" if value else "empty",
                "" if value is None else str(value),
                size=8.5 if value and value > 99 else 9,
            )
    note(
        ax,
        "accumulator 4 × 16: the store writes only the 2 × 2 corner into C",
        (left + 16, top - 4.25),
        ha="right",
        va="top",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure("22-kernels", "online-softmax-steps")
def online_softmax_steps(c):
    fig, ax = canvas(3.2)
    e1, e2 = math.exp(-1), math.exp(-2)
    steps = (
        ("j = 0, x = 1\nm = 1, s = 1", (1.0,)),
        ("j = 1, x = 2\nm = 2, s = 1.3678794", (e1, 1.0)),
        ("j = 2, x = 3\nm = 3, s = 1.5032147", (e2, e1, 1.0)),
    )
    width = 0.5
    for x, (label, terms) in enumerate(steps):
        bottom = 0.0
        for i, term in enumerate(terms):
            newest = i == len(terms) - 1
            ax.bar(
                x,
                term,
                width,
                bottom=bottom,
                color=c.green if newest else c.green_low,
                edgecolor=c.green,
                lw=0.9,
            )
            text = "1" if newest else f"{term:.3f}"
            if term > 0.2:
                note(
                    ax,
                    text,
                    (x, bottom + term / 2),
                    color=c.paper if newest else c.ink,
                    size=9.5,
                )
            else:
                note(
                    ax,
                    text,
                    (x + width / 2, bottom + term / 2),
                    (5, 0),
                    ha="left",
                    color=c.muted,
                    size=9.5,
                )
            bottom += term
        if x:
            arrow(
                ax,
                (x - 1 + width / 2 + 0.04, sum(steps[x - 1][1]) * 0.55),
                (x - width / 2 - 0.04, sum(steps[x - 1][1]) * 0.55 * e1),
                c.muted,
                1.0,
            )
            note(
                ax,
                r"$\times\, e^{-1}$",
                (x - 0.5, sum(steps[x - 1][1]) * 0.55),
                (0, 9),
                color=c.muted,
                size=9.5,
            )
    s = 1.5032147
    guide(ax, [-0.4, 2.4], [s, s], c)
    note(
        ax,
        "three-pass s = 1.5032147",
        (-0.4, s),
        (0, 4),
        ha="left",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    ax.set_xticks(range(3), [label for label, _ in steps])
    ax.tick_params(axis="x", length=0)
    ax.set_xlim(-0.45, 2.55)
    ax.set_ylim(0, 1.75)
    ax.set_ylabel(r"terms $e^{x_i - m}$, stacked to s")
    return fig


@figure("22-kernels", "flash-tile-walk")
def flash_tile_walk(c):
    fig, ax = board(3.0, xlim=(0, 10), ylim=(0, 6.2))
    keys = (
        (0, "s = 1", "weight 1"),
        (1, "s = 0", "weight 0.3678794"),
        (2, "s = 1", "weight 1"),
    )
    for t in range(2):
        x0 = 0.2 + t * 5
        cell(ax, x0 - 0.1, 3.75, 4.8, 2.05, c, "idle")
        note(
            ax,
            f"key tile {t}: positions [{2 * t}, {2 * t + 2})",
            (x0, 5.55),
            ha="left",
            color=c.muted,
            size=9.5,
        )
    for j, score, weight in keys:
        x = 0.2 + (j // 2) * 5 + (j % 2) * 2.3
        cell(ax, x, 4.0, 2.2, 1.2, c, "soft", f"key {j}: {score}\n{weight}", size=9.5)
    cell(ax, 0.2 + 5 + 2.3, 4.0, 2.2, 1.2, c, "idle", "no key 3", size=9.5)
    states = (
        (r"$m' = 1,\ \alpha = 0$", r"$\ell$ = 1.3678794", "a = [2.1036383, 3.4715177]"),
        (r"$m' = 1,\ \alpha = 1$", r"$\ell$ = 2.3678794", "a = [7.1036383, 9.4715177]"),
    )
    for t, lines in enumerate(states):
        x0 = 0.1 + t * 5
        cell(ax, x0, 1.3, 4.8, 1.8, c, "plain")
        for row, text in enumerate(lines):
            note(ax, text, (x0 + 0.2, 2.8 - row * 0.55), ha="left", size=9.5)
        arrow(ax, (x0 + 2.4, 3.7), (x0 + 2.4, 3.15), c.muted, 1.0)
    note(
        ax,
        r"o = a / $\ell$ = [3, 4],   lse = 1.8619948",
        (5, 0.55),
        color=c.ink,
        size=10,
    )
    cell(ax, 1.6, 0.15, 6.8, 0.8, c, "idle")
    return fig


@figure("22-kernels", "paged-decode-blocks")
def paged_decode_blocks(c):
    fig, ax = board(2.9, xlim=(0, 10), ylim=(0, 6))
    note(
        ax,
        "logical blocks of the sequence (b = 2, n = 3)",
        (0.1, 5.7),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    logical = ((0, ("pos 0", "pos 1")), (1, ("pos 2", None)))
    for index, slots in logical:
        x0 = 0.6 + index * 5
        for s, text in enumerate(slots):
            cell(
                ax,
                x0 + s * 1.8,
                4.3,
                1.8,
                0.9,
                c,
                "green" if text else "empty",
                text or "empty",
                size=9.5,
            )
        note(ax, f"logical {index}", (x0 + 1.8, 4.3), (0, -9), color=c.muted, size=9)
    note(
        ax,
        "pool of 4 physical blocks; table = [3, 1]",
        (0.1, 2.35),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    pool = {3: ("pos 0", "pos 1"), 1: ("pos 2", None)}
    for block in range(4):
        x0 = 0.1 + block * 2.5
        slots = pool.get(block)
        for s in range(2):
            text = slots[s] if slots else None
            kind = "green" if text else ("empty" if slots else "idle")
            cell(ax, x0 + s * 1.1, 0.75, 1.1, 0.9, c, kind, text or "", size=9.5)
        note(ax, f"block {block}", (x0 + 1.1, 0.75), (0, -9), color=c.muted, size=9)
    arrow(ax, (2.4, 3.45), (0.1 + 3 * 2.5 + 1.1, 1.75), c.ink, 1.1)
    arrow(ax, (7.4, 3.45), (0.1 + 1 * 2.5 + 1.1, 1.75), c.ink, 1.1)
    note(ax, "walked 1st", (2.4, 3.3), (-8, 0), ha="right", color=c.muted, size=9)
    note(ax, "walked 2nd", (7.4, 3.3), (8, 0), ha="left", color=c.muted, size=9)
    return fig


@figure("22-kernels", "int4-nibble-layout")
def int4_nibble_layout(c):
    fig, ax = board(3.1, xlim=(0, 10), ylim=(0, 6.2))
    # Row 0 of the worked example: bytes 0xE1 and 0x83, bits 7 to 0.
    rows = (("0xE1", "1110", "0001", 14, 1), ("0x83", "1000", "0011", 8, 3))
    codes = (1, -2, 3, -8)
    w = 0.52
    for b, (name, high, low, hv, lv) in enumerate(rows):
        x0 = 0.3 + b * 5
        note(ax, f"byte {b} = {name}", (x0, 5.85), ha="left", color=c.muted, size=9.5)
        for i, bit in enumerate(high + low):
            cell(
                ax,
                x0 + i * w,
                4.75,
                w,
                0.7,
                c,
                "soft" if i < 4 else "green",
                bit,
                size=9.5,
            )
        note(ax, f"high: {hv}", (x0 + 2 * w, 4.75), (0, -9), color=c.muted, size=9)
        note(ax, f"low: {lv}", (x0 + 6 * w, 4.75), (0, -9), color=c.muted, size=9)
    # Codes in column order: the low nibble is the even column.
    for k, code in enumerate(codes):
        x = 0.6 + k * 2.3
        b, odd = divmod(k, 2)
        cell(
            ax,
            x,
            2.05,
            1.6,
            0.8,
            c,
            "soft" if odd else "green",
            f"q = {code}".replace("-", "\N{MINUS SIGN}"),
            size=9.5,
        )
        note(ax, f"column {k}", (x + 0.8, 2.85), (0, 7), color=c.muted, size=9)
        source = 0.3 + b * 5 + (2 if odd else 6) * w
        arrow(ax, (source, 3.95), (x + 0.8, 3.25), c.muted, 0.9)
    groups = (
        ("group 0, s = 0.5", "partial = 1·1 + 2·(\N{MINUS SIGN}2) = \N{MINUS SIGN}3"),
        ("group 1, s = 2", "partial = 3·3 + 4·(\N{MINUS SIGN}8) = \N{MINUS SIGN}23"),
    )
    for g, (head, body) in enumerate(groups):
        x0 = 0.6 + g * 4.6
        ax.plot([x0, x0 + 3.9], [1.75, 1.75], color=c.ink, lw=1.0)
        note(ax, head, (x0 + 1.95, 1.75), (0, -9), size=9.5)
        note(ax, body, (x0 + 1.95, 1.75), (0, -24), color=c.muted, size=9)
    note(
        ax,
        "$y_0$ = 0.5 · (\N{MINUS SIGN}3) + 2 · (\N{MINUS SIGN}23) = \N{MINUS SIGN}47.5   (x = [1, 2, 3, 4])",
        (5, 0.05),
        size=9.5,
    )
    return fig


@figure("22-kernels", "rope-pair-layouts")
def rope_pair_layouts(c):
    fig, ax = board(2.9, xlim=(0, 10), ylim=(0, 6.1))
    layouts = (
        (
            r"layout 0, half: pairs ($x_0$, $x_2$) and ($x_1$, $x_3$)",
            ((0, 2), (1, 3)),
            3.35,
        ),
        (
            r"layout 1, interleaved: pairs ($x_0$, $x_1$) and ($x_2$, $x_3$)",
            ((0, 1), (2, 3)),
            0.25,
        ),
    )
    w = 1.5
    for title, pairs, y in layouts:
        note(ax, title, (0.2, y + 2.35), ha="left", color=c.muted, size=9.5)
        for i in range(4):
            cell(
                ax,
                1.5 + i * w,
                y,
                w,
                0.75,
                c,
                "plain",
                f"$x_{i}$ = {i + 1}",
                size=9.5,
            )
        for p, (a, b) in enumerate(pairs):
            xa, xb = 1.5 + (a + 0.5) * w, 1.5 + (b + 0.5) * w
            rise = 0.45 + 0.35 * (b - a - 1) + 0.1 * p
            color = c.green if p == 0 else c.gold
            ax.plot(
                [xa, xa, xb, xb],
                [y + 0.8, y + 0.8 + rise, y + 0.8 + rise, y + 0.8],
                color=color,
                lw=2.0,
                solid_capstyle="butt",
            )
            label = r"pair 0, $\theta$ = 1" if p == 0 else r"pair 1, $\theta$ = 0.01"
            if p == 0:
                note(ax, label, (1.45, y + 0.8 + rise), (-4, 0), ha="right", size=9)
            else:
                note(ax, label, (7.55, y + 0.8 + rise), (4, 0), ha="left", size=9)
    return fig


# ---------- 14 vision ----------


@figure("14-vision", "mrope-position-square")
def mrope_position_square(c):
    fig, ax = canvas(3.5)
    ax.set_xlim(-0.6, 6.8)
    ax.set_ylim(6.7, -0.6)
    ax.set_aspect("equal")
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xlabel("column id $w$")
    ax.set_ylabel("row id $h$")
    ax.xaxis.set_label_position("top")
    ax.xaxis.tick_top()
    ax.spines["top"].set_visible(True)
    ax.spines["bottom"].set_visible(False)
    guide(ax, [-0.4, 6.4], [-0.4, 6.4], c)
    for token, p in (("5", 0), ("6", 1), ("8", 4), ("9", 5)):
        dot(ax, p, p, c.green, 8)
        note(ax, f"token {token}: ({p}, {p}, {p})", (p, p), (9, 0), ha="left", size=9.5)
    for h in (2, 3):
        for w in (2, 3):
            cell(ax, w - 0.42, h - 0.42, 0.84, 0.84, c, "gold", "IMG", size=9)
    note(ax, "image: $s = 2$, $t = 2$", (3.5, 2.5), (14, 0), ha="left", size=9.5)
    note(ax, "rows and columns 2 to 3", (3.5, 2.5), (14, -14), ha="left", size=9.5)
    dot(ax, 6, 6, c.muted, 8, hollow=True)
    note(
        ax,
        "token 8 if counted by\nimage tokens: 6",
        (6, 6),
        (-10, 0),
        ha="right",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure("14-vision", "block-major-order")
def block_major_order(c):
    fig, ax = board(2.3, xlim=(-0.2, 10.4), ylim=(-0.9, 2.9))
    note(ax, "row-major, (2, 3)", (0, 2.55), ha="left", color=c.muted)
    for n in range(6):
        h, w = divmod(n, 3)
        cell(ax, w * 1.0, 1.0 - h * 1.0, 1.0, 1.0, c, "plain", str(n))
    note(ax, "block-major, (2, 4), $m = 2$", (4.4, 2.55), ha="left", color=c.muted)
    order = [(0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3)]
    for n, (h, w) in enumerate(order):
        kind = "soft" if w < 2 else "plain"
        cell(ax, 4.4 + w * 1.4, 1.0 - h * 1.0, 1.4, 1.0, c, kind, str(n))
    for b in range(2):
        ax.add_patch(
            Rectangle(
                (4.4 + b * 2.8, 0.0), 2.8, 2.0, fc="none", ec=c.green, lw=2.0, zorder=5
            )
        )
        note(ax, f"block {b}", (4.4 + b * 2.8 + 1.4, -0.45), color=c.muted, size=9.5)
    note(ax, "number = row of the table", (1.5, -0.45), color=c.muted, size=9.5)
    return fig


@figure("14-vision", "bucketed-position-ids")
def bucketed_position_ids(c):
    fig, ax = board(2.9, xlim=(-0.8, 10.2), ylim=(-0.4, 4.9))
    ids = [[0, 2], [4, 6], [8, 10]]
    note(ax, "patch grid, 3 by 2 real", (0, 4.55), ha="left", color=c.muted)
    for r in range(4):
        for col in range(4):
            x, y = col, 3 - r
            if r < 3 and col < 2:
                cell(ax, x, y, 1, 1, c, "soft", str(ids[r][col]))
            else:
                cell(ax, x, y, 1, 1, c, "idle", "0", size=9.5)
    note(ax, "padded patches get 0", (2.0, -0.25), color=c.muted, size=9.5)
    used = {0, 2, 4, 6, 8, 10}
    note(ax, "position table, $n = 4$", (5.6, 4.55), ha="left", color=c.muted)
    for k in range(16):
        r, col = divmod(k, 4)
        x, y = 5.6 + col, 3 - r
        cell(ax, x, y, 1, 1, c, "green" if k in used else "plain", str(k))
    note(ax, "rows read by the image", (7.6, -0.25), color=c.muted, size=9.5)
    arrow(ax, (4.2, 2.0), (5.4, 2.0), c.muted)
    return fig


@figure("14-vision", "smolvlm-tile-grid")
def smolvlm_tile_grid(c):
    fig, ax = board(3.1, xlim=(-330, 2900), ylim=(-430, 1700))
    rows, cols, t = 3, 4, 512
    for r in range(rows):
        for col in range(cols):
            x, y = col * t, (rows - 1 - r) * t
            cell(ax, x, y, t, t, c, "soft")
            label = f"row {r + 1}\ncol {col + 1}"
            note(ax, label, (x + t / 2, y + 0.6 * t), size=9)
    guide(ax, [0, 2048], [1536 - 1366, 1536 - 1366], c, c.ink)
    note(ax, "1366", (0, 1536 - 1366), (-4, 0), ha="right", size=9.5)
    note(ax, "0", (0, 1536), (-4, 0), ha="right", size=9.5)
    note(ax, "1536", (0, 0), (-4, 0), ha="right", size=9.5)
    note(ax, "2048", (2048, 0), (0, -4), va="top", size=9.5)
    cell(ax, 2048 + 180, 1536 - t, t, t, c, "gold", "global\n512", size=9)
    note(
        ax,
        "(12 tiles + 1 global) $\\times$ 64 = 832 tokens",
        (1024, -300),
        color=c.ink,
    )
    return fig


@figure("14-vision", "siglip-pair-costs")
def siglip_pair_costs(c):
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), layout="constrained", width_ratios=[1, 1.25]
    )
    left.set_xlim(-0.25, 1.35)
    left.set_ylim(-0.25, 1.25)
    left.set_aspect("equal")
    left.set_axis_off()
    theta = np.linspace(0, np.pi / 2, 60)
    left.plot(np.cos(theta), np.sin(theta), color=c.rule, lw=1.0)
    for (x, y), color, label, off, ha in (
        ((1, 0), c.green, "$v_1 = u_1$", (0, -10), "center"),
        ((0, 1), c.green, "$v_2$", (8, 0), "left"),
        ((0.6, 0.8), c.ink, "$u_2$", (6, 4), "left"),
    ):
        arrow(left, (0, 0), (x, y), color, width=1.6)
        note(left, label, (x, y), off, ha=ha, size=10)
    note(left, "images green, texts ink", (0.55, -0.2), color=c.muted, size=9)
    right.set_xlim(-0.75, 2.05)
    right.set_ylim(-0.45, 2.45)
    right.set_axis_off()
    costs = [[(2, 0.126928), (3, 0.048587)], [(0, 0.693147), (1, 0.313262)]]
    for i in range(2):
        for j in range(2):
            z, cost = costs[i][j]
            kind = "gold" if (i, j) == (1, 0) else ("soft" if i == j else "plain")
            cell(
                right,
                j,
                1 - i,
                1,
                1,
                c,
                kind,
                f"$z\\ell$ = {z}\n{cost:.3f}",
                size=9.5,
            )
        note(right, f"$u_{i + 1}$", (-0.05, 1.5 - i), ha="right", size=10)
    for j in range(2):
        note(right, f"$v_{j + 1}$", (j + 0.5, 2.05), va="bottom", size=10)
    note(right, "sum 1.182, / 2 = 0.591", (1.0, -0.25), color=c.muted, size=9.5)
    return fig


# ---------- 15 speech ----------


@figure("15-speech", "whisper-sinusoid-table")
def whisper_sinusoid_table(c):
    channels = 384
    half = channels // 2
    inc = math.log(10000.0) / (half - 1)
    i = np.arange(half)
    omega = np.exp(-inc * i)
    fig, ax = canvas(3.0)
    ax.plot(i, omega, color=c.green, lw=1.8)
    ax.plot(i + half, omega, color=c.green, lw=1.8)
    ax.axvline(half - 0.5, color=c.muted, lw=0.9, ls=(0, (3, 3)))
    ax.set_yscale("log")
    ax.set_ylim(5e-5, 2.5)
    ax.set_xlim(0, channels)
    ax.set_xticks([0, 96, 191, 288, 383])
    ax.set_yticks([1, 1e-2, 1e-4], ["1", "$10^{-2}$", "$10^{-4}$"])
    ax.minorticks_off()
    ax.set_xlabel("channel of the position row")
    ax.set_ylabel(r"frequency $\omega_i$")
    for x, label in (
        (96, r"sin($p\,\omega_i$), i = 0 to 191"),
        (288, r"cos($p\,\omega_i$), i = 0 to 191"),
    ):
        note(ax, label, (x, 2.5), (0, 2), va="bottom", size=9.5)
    dot(ax, half - 1, omega[-1], c.gold, 6)
    dot(ax, channels - 1, omega[-1], c.gold, 6)
    note(
        ax,
        r"$\omega_{191} = 10^{-4}$ exactly",
        (half - 1, omega[-1]),
        (-6, 0),
        ha="right",
        size=9.5,
    )
    return fig


@figure("15-speech", "whisper-cached-decode")
def whisper_cached_decode(c):
    fig, ax = board(2.9, xlim=(-1.6, 9.0), ylim=(-1.75, 3.6))
    note(ax, "call 1: offset 0, rows 0 and 1", (-1.5, 3.25), ha="left", color=c.muted)
    cols = ["sot", "lang"]
    for j, name in enumerate(cols):
        note(ax, name, (j + 0.5, 2.25), va="bottom", size=9.5)
    for i in range(2):
        note(ax, cols[i], (-0.1, 1.5 - i), ha="right", size=9.5)
        for j in range(2):
            ok = j <= i
            cell(ax, j, 1 - i, 1, 1, c, "soft" if ok else "idle")
    note(ax, "call 2: offset 2, row 2", (4.4, 3.25), ha="left", color=c.muted)
    for j, name in enumerate(["sot", "lang", "new"]):
        note(ax, name, (5.0 + j + 0.5, 2.25), va="bottom", size=9.5)
        cell(ax, 5.0 + j, 1, 1, 1, c, "soft")
    note(ax, "new", (4.9, 1.5), ha="right", size=9.5)
    note(ax, "self cache: 2 rows", (1.0, -0.12), va="top", color=c.muted, size=9.5)
    note(ax, "self cache: 3 rows", (6.5, 0.6), va="top", color=c.muted, size=9.5)
    cell(
        ax,
        -1.5,
        -1.6,
        10.4,
        0.7,
        c,
        "gold",
        "cross K, V: 1500 audio positions, projected once, reused by both calls",
        size=9.5,
    )
    return fig


@figure("15-speech", "long-form-seek")
def long_form_seek(c):
    fig, ax = board(2.6, xlim=(-1.4, 10.6), ylim=(-2.4, 2.4))
    tokens = [
        ("100", "0.00 s", "soft"),
        ("7", "text", "green"),
        ("102", "0.04 s", "soft"),
        ("102", "0.04 s", "soft"),
        ("8", "text", "idle"),
    ]
    note(ax, "generated", (-1.3, 1.45), ha="left", color=c.muted, size=9.5)
    for k, (tok, meaning, kind) in enumerate(tokens):
        x = 1.0 + k * 1.8
        cell(ax, x, 1.1, 1.6, 0.7, c, kind, tok, size=10)
        note(ax, meaning, (x + 0.8, 2.0), va="bottom", color=c.muted, size=9)
    note(ax, "completed segment", (2.8, 0.9), va="top", color=c.ink, size=9.5)
    note(ax, "unfinished", (8.8, 0.9), va="top", color=c.muted, size=9.5)
    y = -1.1
    ax.plot([0.6, 10.2], [y, y], color=c.muted, lw=0.8)
    scale = 1.5  # axis units per 10 ms frame
    for f in range(7):
        x = 0.6 + f * scale
        ax.plot([x, x], [y - 0.1, y + 0.1], color=c.muted, lw=0.8)
        note(ax, f"{f * 10}", (x, y - 0.18), va="top", color=c.muted, size=9)
    note(ax, "ms", (10.2, y - 0.18), (4, 0), ha="left", va="top", color=c.muted, size=9)
    hbar(ax, y + 0.45, 0.6, 4 * scale, c, "green", "text 7 over [0, 0.04]", 0.5, 9.5)
    arrow(ax, (0.6, y - 1.05), (0.6 + 4 * scale, y - 1.05), c.ink)
    note(ax, "seek 4 frames", (0.6 + 2 * scale, y - 1.05), (0, 3), va="bottom", size=9)
    hbar(
        ax,
        y + 0.45,
        0.6 + 4 * scale + 0.1,
        3.4,
        c,
        "idle",
        "next window: 8 again",
        0.5,
        9,
    )
    return fig


@figure("15-speech", "wer-alignment-table")
def wer_alignment_table(c):
    ref = "the cat sat on the mat".split()
    hyp = "the bat sat the mat too now".split()
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
                d[i - 1, j] + 1,
                d[i, j - 1] + 1,
            )
    path, edits = {(n, m)}, {}
    i, j = n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            if ref[i - 1] != hyp[j - 1]:
                edits[(i, j)] = "S"
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            edits[(i, j)] = "D"
            i -= 1
        else:
            edits[(i, j)] = "I"
            j -= 1
        path.add((i, j))
    fig, ax = board(3.6, xlim=(-1.5, m + 1.1), ylim=(-n - 1.6, 1.5))
    for j in range(m + 1):
        label = hyp[j - 1] if j else ""
        note(ax, label, (j + 0.5, 0.15), va="bottom", size=9.5)
    for i in range(n + 1):
        label = ref[i - 1] if i else ""
        note(ax, label, (-0.1, -i + 0.5 - 1), ha="right", size=9.5)
        for j in range(m + 1):
            kind = "plain"
            if (i, j) in edits:
                kind = "gold"
            elif (i, j) in path:
                kind = "soft"
            text = str(d[i, j])
            if (i, j) in edits:
                text = f"{d[i, j]} {edits[(i, j)]}"
            cell(ax, j, -i - 1, 1, 1, c, kind, text, size=9)
    note(ax, "hypothesis", (m + 1.0, 1.0), ha="right", color=c.muted, size=9.5)
    note(ax, "reference", (-0.1, -n - 1.35), ha="right", color=c.muted, size=9.5)
    return fig


# ---------- 17 training at scale ----------


@figure("17-training-at-scale", "recovery-experiment")
def recovery_experiment(c):
    fig, ax = board(2.7, xlim=(-5.4, 21.0), ylim=(-1.2, 3.9))
    rows = [
        (3.0, "uninterrupted"),
        (1.8, "save at 10, restore"),
        (0.6, "interrupted save"),
    ]
    for y, label in rows:
        note(ax, label, (-0.3, y), ha="right", size=9.5)
    for step in range(20):
        cell(ax, step + 0.05, 2.7, 0.9, 0.6, c, "plain")
        cell(ax, step + 0.05, 1.5, 0.9, 0.6, c, "plain" if step < 10 else "soft")
        if step < 14:
            cell(ax, step + 0.05, 0.3, 0.9, 0.6, c, "plain" if step < 10 else "idle")
    for y in (1.8, 0.6):
        ax.plot([10, 10], [y - 0.45, y + 0.45], color=c.green, lw=2.4, zorder=6)
    note(ax, "complete checkpoint", (10, 1.2), size=9)
    ax.plot([14.2, 14.2], [0.15, 1.05], color=c.muted, lw=1.6, ls=(0, (2, 2)))
    note(ax, "save incomplete:", (14.6, 0.75), ha="left", color=c.muted, size=9)
    note(ax, "restore from 10", (14.6, 0.4), ha="left", color=c.muted, size=9)
    arrow(ax, (14.0, 0.05), (10.15, 0.05), c.muted, width=1.0)
    for tick in (0, 10, 20):
        note(ax, str(tick), (tick, 3.45), va="bottom", color=c.muted, size=9)
    note(ax, "update", (-0.3, 3.45), ha="right", va="bottom", color=c.muted, size=9)
    note(
        ax,
        "after the restore, compare example IDs, schedule, optimizer\n"
        "state, losses and parameters with the uninterrupted run",
        (10, -0.3),
        va="top",
        color=c.muted,
        size=9,
    )
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
