#!/usr/bin/env python3
"""Draw the teaching figures of the AI Engineering book, chapters 1 to 19.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of parts and
connections in these chapters are D2 files instead, rendered by d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/ai_engineering_foundations.py \
        --fonts /tmp/instrument-sans

Instrument Sans has no Greek letters or mathematical operators. Labels that
need them use mathtext, which takes those glyphs from STIX Sans.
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

BOOK = Book(
    "content/courses/ai-engineering", salt="openlearn-ai-engineering-foundations"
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


def dot(ax, x, y, color, size=5.0):
    ax.plot([x], [y], "o", ms=size, color=color, clip_on=False, zorder=6)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


def box(ax, x, y, w, h, c, text="", fill=None, edge=None, color=None, size=None):
    """A rounded card with centred text, in data coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=fill if fill is not None else c.card,
            ec=edge or c.line,
            lw=0.9,
        )
    )
    if text:
        note(ax, text, (x + w / 2, y + h / 2), color=color or c.ink, size=size)


def grid(ax, values, x0, y0, c, cell=1.0, fmt="{:g}", shade=None, size=None):
    """A matrix of cells, row 0 on top. `shade` maps a cell to a face colour."""
    rows, cols = np.shape(values)
    for i in range(rows):
        for j in range(cols):
            face = shade(i, j) if shade else c.card
            x, y = x0 + j * cell, y0 + (rows - 1 - i) * cell
            ax.add_patch(Rectangle((x, y), cell, cell, fc=face, ec=c.line, lw=0.8))
            text = values[i][j]
            if not isinstance(text, str):
                text = fmt.format(text).replace("-", "\N{MINUS SIGN}")
            note(ax, text, (x + cell / 2, y + cell / 2), size=size)


# ---------- 01 statistical learning ----------

# Noisy data from a cubic, the lesson's example. The inputs are fixed and only
# the noise changes between training sets, so bias and variance are exact
# averages over many redrawn sets.
CUBIC_X = np.linspace(-1.2, 1.2, 20)
CUBIC_SIGMA = 0.15


def cubic(x):
    return x**3 - x


def cubic_fit(x, y, degree):
    return np.polynomial.Polynomial.fit(x, y, degree)


@figure("01-statistical-learning", "bias-variance-tradeoff")
def bias_variance_tradeoff(c):
    rng = np.random.default_rng(3)
    grid_x = np.linspace(-1.2, 1.2, 200)
    degrees = (1, 5, 15)
    rows = []
    for degree in degrees:
        fits = np.array(
            [
                cubic_fit(
                    CUBIC_X, cubic(CUBIC_X) + rng.normal(0, CUBIC_SIGMA, 20), degree
                )(grid_x)
                for _ in range(500)
            ]
        )
        bias = np.mean((fits.mean(0) - cubic(grid_x)) ** 2)
        rows.append((bias, np.mean(fits.var(0)), CUBIC_SIGMA**2))
    fig, ax = canvas(2.6)
    colors = (c.gold, c.green, c.line)
    for k, parts in enumerate(rows):
        y = len(rows) - 1 - k
        left = 0.0
        for value, color in zip(parts, colors):
            ax.barh(y, value, left=left, height=0.56, color=color, lw=0)
            left += value
        note(ax, f"{left:.3f}", (left, y), (6, 0), ha="left")
    ax.set_yticks([2, 1, 0], [f"degree {d}" for d in degrees])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 0.3), ylim=(-0.5, 3.1))
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("expected squared test error")
    for x, text, color in (
        (0.0, r"bias$^2$", c.gold),
        (0.075, "variance", c.green),
        (0.165, r"noise, Var$(\varepsilon)$", c.muted),
    ):
        ax.add_patch(Rectangle((x, 2.72), 0.012, 0.22, fc=color, lw=0))
        note(ax, text, (x + 0.016, 2.83), ha="left", size=10)
    return fig


@figure("01-statistical-learning", "polynomial-fits")
def polynomial_fits(c):
    rng = np.random.default_rng(11)
    y = cubic(CUBIC_X) + rng.normal(0, CUBIC_SIGMA, 20)
    test_x = np.linspace(-1.2, 1.2, 400)
    fig, axes = canvas(2.5, ncols=3, sharey=True)
    for ax, degree, label in zip(
        axes, (1, 5, 15), ("high bias", "balanced", "high variance")
    ):
        fit = cubic_fit(CUBIC_X, y, degree)
        test_y = cubic(test_x) + rng.normal(0, CUBIC_SIGMA, test_x.size)
        error = np.mean((fit(test_x) - test_y) ** 2)
        ax.plot(test_x, cubic(test_x), color=c.muted, lw=1, ls=(0, (3, 3)))
        ax.plot(CUBIC_X, y, "o", ms=3.4, color=c.ink, zorder=5)
        ax.plot(test_x, fit(test_x), color=c.green, lw=1.7)
        ax.set_title(f"degree {degree}\n{label}", fontsize=10.5, color=c.ink)
        note(ax, f"test MSE {error:.3f}", (0, -0.92), color=c.muted, size=9.5)
        ax.set(xlim=(-1.3, 1.3), ylim=(-1.05, 0.95), xticks=[], yticks=[])
    return fig


# ---------- 03 neural architectures ----------


@figure("03-neural-architectures", "xor-two-lines")
def xor_two_lines(c):
    fig, ax = canvas(3.6, 4.2)
    xs = np.linspace(-0.35, 1.5, 200)
    ax.fill_between(
        xs,
        np.clip(0.5 - xs, -0.35, 1.5),
        np.clip(1.5 - xs, -0.35, 1.5),
        color=tint(c.green, 0.16),
        lw=0,
    )
    ax.plot(xs, 0.5 - xs, color=c.green, lw=1.6)
    ax.plot(xs, 1.5 - xs, color=c.gold, lw=1.6)
    for x, y in ((0, 0), (1, 1)):
        ax.plot([x], [y], "o", ms=9, mfc="none", mec=c.ink, mew=1.6, zorder=6)
    for x, y in ((0, 1), (1, 0)):
        ax.plot([x], [y], "o", ms=9, color=c.green, zorder=6)
    note(ax, "(0, 0)", (0, 0), (-10, -12), ha="right")
    note(ax, "(1, 1)", (1, 1), (10, 12), ha="left")
    note(ax, "(0, 1)", (0, 1), (-10, 12), ha="right")
    note(ax, "(1, 0)", (1, 0), (10, -12), ha="left")
    for text, at, color, shift, va in (
        ("$h_1$: $x_1 + x_2 = 0.5$, OR", (0.25, 0.25), c.green, (5, 5), "bottom"),
        ("$h_2$: $x_1 + x_2 = 1.5$, AND", (0.75, 0.75), c.gold, (-5, -5), "top"),
    ):
        ax.annotate(
            text,
            at,
            xytext=shift,
            textcoords="offset points",
            rotation=-45,
            rotation_mode="anchor",
            ha="center",
            va=va,
            color=color,
            size=9.5,
        )
    note(ax, "$y = 1$", (0.5, 0.5), (0, 0), color=c.green)
    ax.set(xlim=(-0.35, 1.5), ylim=(-0.35, 1.5), aspect="equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    return fig


# ---------- 04 reinforcement learning ----------


@figure("04-reinforcement-learning", "sarsa-and-q-learning-targets")
def sarsa_and_q_learning_targets(c):
    fig, ax = canvas(2.3)
    ax.barh([1, 0], [1, 3], height=0.5, color=[c.green, c.gold], lw=0)
    note(ax, "taken by the agent: SARSA target $0 + 1 = 1$", (1, 1), (8, 0), ha="left")
    note(
        ax,
        "greedy: Q-learning target $0 + 3 = 3$",
        (3, 0),
        (-8, 0),
        ha="right",
        color=c.on_gold,
    )
    ax.set_yticks([1, 0], ["first action", "second action"])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 4.6), ylim=(-0.5, 1.5))
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_xlabel("value Q(s', a) of each next action, with R = 0 and $\gamma = 1$")
    return fig


# ---------- 06 numerics and autograd ----------


@figure("06-numerics-and-autograd", "byte-bigram-table")
def byte_bigram_table(c):
    fig, ax = canvas(3.3)
    bare(ax)
    text = "abbacab"
    for k, ch in enumerate(text):
        box(ax, 0.9 + k * 1.0, 5.2, 0.8, 0.8, c, ch, size=12)
    for k in range(6):
        x0, x1 = 1.3 + k, 2.3 + k
        y = 6.15 + (0.35 if k % 2 else 0)
        ax.plot([x0, x0, x1, x1], [6.05, y, y, 6.05], color=c.muted, lw=0.9)
    labels = ["a", "b", "c"]
    counts = [[0, 2, 1], [1, 1, 0], [1, 0, 0]]
    probs = [["1/6", "3/6", "2/6"], ["2/5", "2/5", "1/5"], ["2/4", "1/4", "1/4"]]
    pv = [[1 / 6, 3 / 6, 2 / 6], [2 / 5, 2 / 5, 1 / 5], [2 / 4, 1 / 4, 1 / 4]]
    grid(
        ax,
        counts,
        1.0,
        0.2,
        c,
        shade=lambda i, j: tint(c.green, 0.12 + 0.3 * counts[i][j]),
    )
    grid(
        ax,
        probs,
        5.6,
        0.2,
        c,
        shade=lambda i, j: tint(c.green, 0.1 + 1.1 * pv[i][j]),
        size=10,
    )
    for k, ch in enumerate(labels):
        note(ax, ch, (1.5 + k, 3.45), color=c.muted)
        note(ax, ch, (0.7, 2.7 - k), color=c.muted)
        note(ax, ch, (6.1 + k, 3.45), color=c.muted)
        note(ax, ch, (5.3, 2.7 - k), color=c.muted)
    note(ax, "counts", (2.5, 4.15))
    note(ax, r"add one, $P(\mathrm{next} \mid \mathrm{current})$", (7.1, 4.15))
    note(ax, "next", (2.5, -0.35), color=c.muted, size=9.5)
    note(ax, "next", (7.1, -0.35), color=c.muted, size=9.5)
    ax.set(xlim=(0, 9.2), ylim=(-0.6, 7.0), aspect="equal")
    return fig


# ---------- 07 tokenizers ----------


def symbols(ax, c, pieces, x, y, cell=0.42, gap=0.05, hit=None, size=11):
    """Draw one pre-token as a row of symbol boxes; `hit` marks a pair."""
    for k, piece in enumerate(pieces):
        width = cell * max(1, len(piece) * 0.62 + 0.4)
        chosen = hit is not None and k in (hit, hit + 1)
        box(
            ax,
            x,
            y,
            width,
            cell,
            c,
            piece,
            fill=tint(c.gold, 0.55) if chosen else c.card,
            edge=c.gold if chosen else c.line,
            size=size,
        )
        x += width + gap
    return x


@figure("07-tokenizers", "bpe-merges")
def bpe_merges(c):
    fig, ax = canvas(3.9)
    bare(ax)
    steps = [
        (
            [["h", "u", "g"], ["p", "u", "g"], ["h", "u", "g", "s"]],
            [1, 1, 1],
            "(u, g) 4: ug = 256",
        ),
        (
            [["h", "ug"], ["p", "ug"], ["h", "ug", "s"]],
            [0, None, 0],
            "(h, ug) 3: hug = 257",
        ),
        (
            [["hug"], ["p", "ug"], ["hug", "s"]],
            [None, 0, None],
            "(p, ug) 1, tie won: pug = 258",
        ),
        ([["hug"], ["pug"], ["hug", "s"]], [None, None, None], ""),
    ]
    counts = ["\N{MULTIPLICATION SIGN}2", "", ""]
    for row, (words, hits, merge) in enumerate(steps):
        y = 3 - row
        label = f"step {row + 1}" if merge else "after"
        note(ax, label, (0, y + 0.21), ha="left", color=c.muted, size=10.5)
        x = 0.95
        for word, hit, count in zip(words, hits, counts):
            x = symbols(ax, c, word, x, y, hit=hit)
            if count:
                note(
                    ax, count, (x, y + 0.21), (1, 0), ha="left", color=c.muted, size=10
                )
                x += 0.28
            x += 0.32
        if merge:
            note(ax, merge, (0.95, y - 0.14), ha="left", va="center", size=10.5)
    ax.set(xlim=(0, 6.7), ylim=(-0.35, 3.55))
    return fig


# ---------- 11 transformer ----------


def mask_panel(ax, c, mask, title, rows=None, size=9.5):
    mask = np.asarray(mask)
    n_rows, n_cols = mask.shape
    for i in range(n_rows):
        for j in range(n_cols):
            open_ = mask[i, j] == 1
            ax.add_patch(
                Rectangle(
                    (j, n_rows - 1 - i),
                    1,
                    1,
                    fc=c.green if open_ else "none",
                    ec=c.line,
                    lw=0.8,
                )
            )
    if rows:
        lo, hi = rows
        ax.add_patch(
            Rectangle(
                (-0.08, n_rows - 1 - hi - 0.08 + 0),
                n_cols + 0.16,
                hi - lo + 1.16,
                fc="none",
                ec=c.gold,
                lw=2.2,
            )
        )
    for i in range(n_rows):
        note(ax, str(i), (-0.45, n_rows - 0.5 - i), color=c.muted, size=size)
    for j in range(n_cols):
        note(ax, str(j), (j + 0.5, n_rows + 0.4), color=c.muted, size=size)
    ax.set_title(title, fontsize=10.5, color=c.ink, pad=14)
    ax.set(xlim=(-0.9, 5.2), ylim=(-0.2, 5.8), aspect="equal")
    bare(ax)


@figure("11-transformer", "attention-masks")
def attention_masks(c):
    fig, axes = canvas(2.8, ncols=3)
    causal = np.tril(np.ones((5, 5), int))
    mask_panel(
        axes[0], c, causal, "causal, T = 5;\ndecode chunk: rows 3, 4", rows=(3, 4)
    )
    window = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]])
    mask_panel(axes[1], c, window, "sliding window,\nW = 2")
    padded = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    mask_panel(axes[2], c, padded, "causal and padding,\nlengths (3, 1): seq 1")
    fig.supxlabel(
        "rows are queries, columns are keys; green is open", fontsize=10, color=c.muted
    )
    return fig


# ---------- 08 statistical language models ----------


@figure("08-statistical-language-models", "kneser-ney-unigram")
def kneser_ney_unigram(c):
    fig, ax = canvas(2.9)
    tokens = np.arange(3)
    raw = [4 / 11, 4 / 11, 3 / 11]
    kn = [1 / 2, 1 / 6, 1 / 3]
    raw_text = ["4/11", "4/11", "3/11"]
    kn_text = ["1/2", "1/6", "1/3"]
    ax.bar(tokens - 0.19, raw, width=0.36, color=c.line, lw=0)
    ax.bar(tokens + 0.19, kn, width=0.36, color=c.green, lw=0)
    for k in tokens:
        note(ax, raw_text[k], (k - 0.19, raw[k]), (0, 8), color=c.muted, size=10)
        note(ax, kn_text[k], (k + 0.19, kn[k]), (0, 8), color=c.green, size=10)
    labels = [
        "a\nraw 4, 3 contexts",
        "b\nraw 4, 1 context",
        "c\nraw 3, 2 contexts",
    ]
    ax.set_xticks(tokens, labels)
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.6, 2.6), ylim=(0, 0.62), yticks=[0, 0.25, 0.5])
    ax.set_ylabel("unigram probability")
    ax.add_patch(Rectangle((1.42, 0.565), 0.07, 0.035, fc=c.line, lw=0))
    note(ax, "raw counts", (1.53, 0.582), ha="left", size=10)
    ax.add_patch(Rectangle((1.42, 0.505), 0.07, 0.035, fc=c.green, lw=0))
    note(ax, "Kneser-Ney, $p_1$", (1.53, 0.522), ha="left", size=10)
    return fig


# ---------- 13 decoder block ----------


@figure("13-decoder-block", "pre-ln-block")
def pre_ln_block(c):
    fig, ax = canvas(4.4, 4.6)
    bare(ax)
    stream = 0.9
    ax.plot([stream, stream], [0.75, 6.05], color=c.green, lw=2.6, zorder=1)
    arrow(ax, (stream, 1.0), (stream, 0.62), c.green, width=2.2)
    note(ax, "residual stream $x$", (0.1, 6.75), ha="left")
    note(
        ax,
        "never normalized",
        (0.1, 6.75),
        (0, -14),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    for top, name in ((5.6, "attention $F_1$"), (3.4, "MLP $F_2$")):
        add_y = top - 1.25
        ax.plot([stream, 1.65], [top, top], color=c.line, lw=1.2)
        box(ax, 1.65, top - 0.27, 1.35, 0.54, c, "RMSNorm")
        arrow(ax, (3.0, top), (3.35, top), c.line, width=1.2)
        box(ax, 3.35, top - 0.27, 1.6, 0.54, c, name, fill=c.green_low, edge=c.green)
        ax.plot(
            [4.15, 4.15, stream + 0.2], [top - 0.27, add_y, add_y], color=c.line, lw=1.2
        )
        arrow(ax, (stream + 0.4, add_y), (stream + 0.2, add_y), c.line, width=1.2)
        ax.add_patch(
            matplotlib.patches.Circle(
                (stream, add_y), 0.2, fc=c.gold, ec=c.gold, zorder=3
            )
        )
        note(ax, "+", (stream, add_y), color=c.on_gold, size=13)
    box(ax, 1.65, 0.6, 1.75, 0.54, c, "final RMSNorm")
    arrow(ax, (3.4, 0.87), (3.75, 0.87), c.line, width=1.2)
    box(ax, 3.75, 0.6, 1.2, 0.54, c, "lm_head")
    ax.plot([stream, 1.65], [0.87, 0.87], color=c.line, lw=1.2)
    note(
        ax,
        "after the last block",
        (1.65, 0.42),
        ha="left",
        va="top",
        color=c.muted,
        size=9.5,
    )
    note(
        ax,
        "each block: $x + F(\\mathrm{norm}(x))$",
        (2.6, 6.75),
        ha="left",
        color=c.muted,
        size=10,
    )
    ax.set(xlim=(0, 5.2), ylim=(0, 7.0), aspect="equal")
    return fig


@figure("13-decoder-block", "sink-window-mask")
def sink_window_mask(c):
    fig, ax = canvas(2.7, 3.2)
    mask = [
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 1, 1, 0, 0],
        [1, 0, 1, 1, 0],
        [1, 0, 0, 1, 1],
    ]
    for i in range(5):
        for j in range(5):
            face = "none"
            if mask[i][j]:
                face = c.gold if j == 0 else c.green
            ax.add_patch(Rectangle((j, 4 - i), 1, 1, fc=face, ec=c.line, lw=0.8))
        note(ax, f"q{i}", (-0.45, 4.5 - i), color=c.muted, size=10)
        note(ax, f"k{i}", (i + 0.5, 5.4), color=c.muted, size=10)
    note(ax, "sink", (5.25, 0.5), ha="left", color=c.gold, size=10)
    note(ax, "window,", (5.25, 2.6), ha="left", color=c.green, size=10)
    note(ax, "$W = 2$", (5.25, 2.1), ha="left", color=c.green, size=10)
    ax.add_patch(Rectangle((5.1, 0.3), 0.1, 0.4, fc=c.gold, lw=0))
    ax.add_patch(Rectangle((5.1, 2.15), 0.1, 0.4, fc=c.green, lw=0))
    ax.set(xlim=(-0.9, 6.9), ylim=(-0.2, 5.8), aspect="equal")
    bare(ax)
    return fig


# ---------- 14 vision ----------


@figure("14-vision", "pooling-windows")
def pooling_windows(c):
    fig, ax = canvas(2.6)
    bare(ax)
    image = [[1, 4, 2, 2], [3, 2, 0, 1], [0, 3, 5, 1], [1, 2, 4, 1]]
    winners = {(0, 1), (0, 2), (2, 1), (2, 2)}

    def shade(i, j):
        alternate = (i // 2 + j // 2) % 2
        return tint(c.green, 0.28 if alternate else 0.1)

    grid(ax, image, 0, 0, c, shade=shade)
    for i, j in winners:
        ax.add_patch(
            Rectangle(
                (j + 0.07, 3 - i + 0.07), 0.86, 0.86, fc="none", ec=c.gold, lw=2.2
            )
        )
    for x in (2,):
        ax.plot([x, x], [0, 4], color=c.ink, lw=1.4)
        ax.plot([0, 4], [x, x], color=c.ink, lw=1.4)
    grid(ax, [[4, 2], [3, 5]], 5.4, 1, c, shade=lambda i, j: tint(c.gold, 0.5))
    grid(
        ax,
        [[2.5, 1.25], [1.5, 2.75]],
        8.4,
        1,
        c,
        shade=lambda i, j: tint(c.green, 0.2),
        size=10,
    )
    note(ax, "$X$, 4 by 4", (2, 4.45))
    note(ax, "max", (6.4, 3.45))
    note(ax, "mean", (9.4, 3.45))
    arrow(ax, (4.2, 2), (5.2, 2), c.line)
    note(
        ax,
        "gold: the max of each window;\n(0, 2) wins the tie with (0, 3)",
        (5.4, 0.35),
        ha="left",
        va="top",
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-0.1, 10.5), ylim=(-1.0, 4.8), aspect="equal")
    return fig


# ---------- 16 training frameworks ----------


@figure("16-training-frameworks", "parallelism-axes")
def parallelism_axes(c):
    fig, ax = canvas(3.9)
    bare(ax)
    rows = [
        (
            "DDP",
            ["batch 0", "batch 1", "batch 2", "batch 3"],
            "full model on each; all-reduce gradients each step",
        ),
        (
            "TP",
            ["W cols 0", "W cols 1", "W cols 2", "W cols 3"],
            "each weight matrix split; all-reduce per layer",
        ),
        (
            "PP",
            ["layers 1/4", "layers 2/4", "layers 3/4", "layers 4/4"],
            "layers in stages; activations stage to stage",
        ),
        (
            "EP",
            ["experts A", "experts B", "experts C", "experts D"],
            "MoE experts split; all-to-all token routing",
        ),
    ]
    for k, (name, parts, comm) in enumerate(rows):
        y = 3 - k
        note(ax, name, (0, y + 0.3), ha="left", size=11.5)
        for g, part in enumerate(parts):
            box(
                ax,
                0.9 + g * 1.22,
                y + 0.06,
                1.1,
                0.48,
                c,
                part,
                fill=c.green_low,
                edge=c.green,
                size=9.5,
            )
        if name == "PP":
            for g in range(3):
                arrow(
                    ax,
                    (2.0 + g * 1.22, y + 0.3),
                    (2.12 + g * 1.22, y + 0.3),
                    c.ink,
                    width=1,
                )
        note(ax, comm, (0.9, y - 0.08), ha="left", va="top", color=c.muted, size=9.5)
    for g in range(4):
        note(ax, f"GPU {g}", (1.45 + g * 1.22, 4.0), color=c.muted, size=9.5)
    ax.set(xlim=(0, 5.8), ylim=(-0.45, 4.2))
    return fig


# ---------- 17 training at scale ----------


@figure("17-training-at-scale", "ring-all-reduce")
def ring_all_reduce(c):
    states = [
        ("start", [[1, 2, 3], [10, 20, 30], [100, 200, 300]], []),
        (
            "RS 0",
            [[1, 202, 3], [10, 20, 33], [110, 200, 300]],
            [(0, 1), (1, 2), (2, 0)],
        ),
        (
            "RS 1",
            [[111, 202, 3], [10, 222, 33], [110, 200, 333]],
            [(0, 0), (1, 1), (2, 2)],
        ),
        (
            "AG 0",
            [[111, 202, 333], [111, 222, 33], [110, 222, 333]],
            [(0, 2), (1, 0), (2, 1)],
        ),
        (
            "AG 1",
            [[111, 222, 333], [111, 222, 333], [111, 222, 333]],
            [(0, 1), (1, 2), (2, 0)],
        ),
    ]
    fig, ax = canvas(3.9)
    bare(ax)
    cell, gap = 0.5, 0.32
    for row, (name, ranks, changed) in enumerate(states):
        y = 4 - row
        note(ax, name, (0, y + cell / 2), ha="left", color=c.muted, size=10)
        for r, values in enumerate(ranks):
            x0 = 0.75 + r * (3 * cell + gap)
            for k, value in enumerate(values):
                face = c.card
                if (r, k) in changed:
                    face = tint(c.gold, 0.6)
                if name == "AG 1" or (name == "RS 1" and k == r):
                    face = tint(c.green, 0.35) if (r, k) not in changed else face
                ax.add_patch(
                    Rectangle(
                        (x0 + k * cell, y), cell, cell * 0.8, fc=face, ec=c.line, lw=0.8
                    )
                )
                note(ax, str(value), (x0 + (k + 0.5) * cell, y + cell * 0.4), size=9)
    for r in range(3):
        x0 = 0.75 + r * (3 * cell + gap)
        note(ax, f"rank {r}", (x0 + 1.5 * cell, 4.75), size=10)
        for k in range(3):
            note(ax, f"$c_{k}$", (x0 + (k + 0.5) * cell, 4.48), color=c.muted, size=9)
    note(
        ax,
        "gold: the chunk that changed; each rank sends to the next, 0 to 1 to 2 to 0",
        (0, -0.12),
        ha="left",
        va="top",
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-0.05, 6.0), ylim=(-0.45, 5.0))
    return fig


@figure("17-training-at-scale", "dynamic-loss-scaling")
def dynamic_loss_scaling(c):
    fig, (top, bottom) = canvas(3.6, nrows=2, sharex=True)
    steps = [1, 2, 3, 4, 5]
    scale = [8, 4, 4, 8, 8]
    weight = [-0.5, -0.5, -1.0, -2.0, -3.0]
    top.step([0.5] + steps, [8] + scale, where="post", color=c.green)
    for x, y in zip(steps, scale):
        dot(top, x, y, c.green, 4.5)
    note(
        top,
        "overflow: skip, halve",
        (2, 4),
        (6, -11),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    note(
        top,
        "2 good steps: double",
        (4, 8),
        (-6, 9),
        ha="right",
        color=c.muted,
        size=9.5,
    )
    top.plot([2], [4], "x", ms=8, mew=2, color=c.gold, zorder=7)
    top.set(ylim=(2.5, 10.5), yticks=[4, 8])
    top.set_ylabel("loss scale $S$")
    bottom.plot(steps, weight, color=c.ink, marker="o", ms=4.5)
    bottom.set(ylim=(-3.4, 0.2), yticks=[0, -1, -2, -3])
    bottom.set_ylabel("weight $w$")
    bottom.set_xlabel("step")
    bottom.set_xticks(steps)
    note(bottom, "unchanged", (2, -0.5), (0, 9), color=c.muted, size=9.5)
    return fig


@figure("17-training-at-scale", "pipeline-bubble")
def pipeline_bubble(c):
    p, m = 4, 16
    slots = m + p - 1
    fig, ax = canvas(2.3)
    for stage in range(p):
        y = p - 1 - stage
        for t in range(slots):
            busy = stage <= t < stage + m
            ax.add_patch(
                Rectangle(
                    (t, y + 0.1),
                    0.92,
                    0.8,
                    fc=c.green if busy else "none",
                    ec=c.green if busy else c.line,
                    lw=0.7,
                    hatch=None if busy else "////",
                )
            )
        note(ax, f"stage {stage}", (-0.3, y + 0.5), ha="right", color=c.muted, size=9.5)
    note(
        ax,
        f"{p} stages, {m} micro-batches: idle slots are $3/19 \\approx 15.8\\%$",
        (0, -0.25),
        ha="left",
        va="top",
        size=10,
    )
    ax.set(xlim=(-2.6, slots + 0.1), ylim=(-1.0, p + 0.1))
    bare(ax)
    return fig


@figure("17-training-at-scale", "zero-memory")
def zero_memory(c):
    rows = [
        ("one process", (80, 80, 160)),
        ("stage 1, rank 0", (80, 104, 72)),
        ("stage 2, rank 0", (80, 24, 72)),
        ("stage 3, rank 0", (24, 24, 48)),
    ]
    colors = (c.green, c.gold, c.line)
    fig, ax = canvas(2.7)
    for k, (name, parts) in enumerate(rows):
        y = len(rows) - 1 - k
        left = 0
        for value, color in zip(parts, colors):
            ax.barh(y, value, left=left, height=0.58, color=color, lw=0)
            left += value
        note(ax, f"{left} B", (left, y), (5, 0), ha="left", size=10)
    ax.set_yticks(range(len(rows) - 1, -1, -1), [name for name, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 370), ylim=(-0.5, 4.1))
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xlabel("bytes held after the step, float64, n = 10, p = 4")
    for x, text, color in (
        (150, "params", c.green),
        (215, "grads", c.gold),
        (270, "optimizer", c.line),
    ):
        ax.add_patch(Rectangle((x, 3.62), 9, 0.24, fc=color, lw=0))
        note(ax, text, (x + 13, 3.74), ha="left", size=10)
    return fig


# ---------- 18 post-training ----------


@figure("18-post-training", "dpo-and-ipo-losses")
def dpo_and_ipo_losses(c):
    beta = 0.1
    z = np.linspace(-10, 20, 400)
    fig, (left, right) = canvas(2.8, ncols=2)
    left.plot(z, np.logaddexp(0, -beta * z), color=c.green)
    dot(left, 1, np.log1p(np.exp(-0.1)), c.ink)
    dot(left, 0, np.log(2), c.muted, 4)
    note(left, "$z = 1$: 0.6444", (1, 0.6444), (6, 8), ha="left", size=10)
    note(
        left,
        "keeps falling",
        (16, np.logaddexp(0, -1.6)),
        (0, 16),
        color=c.muted,
        size=9.5,
    )
    left.set(ylim=(0, 2.1), yticks=[0, 0.69, 2], xticks=[-10, 0, 10, 20])
    left.set_title("DPO, $-\\log\\sigma(\\beta z)$", fontsize=10.5, color=c.ink)
    left.set_xlabel("margin $z$")
    right.plot(z, (z - 5) ** 2, color=c.gold)
    dot(right, 1, 16, c.ink)
    dot(right, 5, 0, c.muted, 4)
    note(right, "$z = 1$: 16", (1, 16), (6, 6), ha="left", size=10)
    note(
        right,
        "target $1/(2\\beta) = 5$",
        (5, 0),
        (6, 9),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    right.set(ylim=(0, 60), yticks=[0, 16, 50], xticks=[-10, 0, 5, 10, 20])
    right.set_title("IPO, $(z - 5)^2$", fontsize=10.5, color=c.ink)
    right.set_xlabel("margin $z$")
    return fig


@figure("18-post-training", "grpo-advantages-and-clipping")
def grpo_advantages_and_clipping(c):
    fig, (left, right) = canvas(2.9, ncols=2, gridspec_kw={"width_ratios": [1, 1.35]})
    rewards = np.array([0, 1, 1])
    adv = (rewards - rewards.mean()) / rewards.std()
    left.axhline(0, color=c.muted, lw=0.8)
    left.bar([0, 1, 2], adv, width=0.55, color=[c.gold, c.green, c.green], lw=0)
    for k, a in enumerate(adv):
        note(
            left,
            f"{a:+.3f}".replace("-", "\N{MINUS SIGN}"),
            (k, a),
            (0, 9 if a > 0 else -12),
            size=10,
        )
    left.set_xticks([0, 1, 2], ["r = 0", "r = 1", "r = 1"])
    left.tick_params(axis="x", length=0)
    left.set(ylim=(-1.8, 1.2), yticks=[-1, 0, 1])
    left.set_ylabel("advantage $A$")
    q = np.linspace(0, 2.5, 300)
    eps = 0.2
    for a, color in ((1, c.green), (-1, c.gold)):
        right.plot(q, np.minimum(q * a, np.clip(q, 1 - eps, 1 + eps) * a), color=color)
    right.axvspan(0.8, 1.2, color=tint(c.muted, 0.12), lw=0)
    dot(right, 2, 1.2, c.ink)
    dot(right, 0.5, -0.8, c.ink)
    note(right, "$q = 2$: 1.2", (2, 1.2), (0, 10), size=10)
    note(right, "$q = 0.5$: $-0.8$", (0.5, -0.8), (0, 11), size=10)
    note(right, "$A = +1$", (0.25, 0.25), (0, 10), color=c.green, size=10)
    note(right, "$A = -1$", (2.2, -1.2), (0, 10), color=c.gold, size=10)
    right.axhline(0, color=c.muted, lw=0.8)
    right.set(
        xlim=(0, 2.5), ylim=(-2.6, 1.8), xticks=[0, 0.8, 1.2, 2], yticks=[-2, -1, 0, 1]
    )
    right.set_xlabel("ratio $q$")
    right.set_ylabel("clipped objective")
    return fig


# ---------- 19 training methods ----------


@figure("19-training-methods", "lora-memory")
def lora_memory(c):
    rows = [
        ("8B full FT", 132, c.muted),
        ("8B LoRA", 20.5, c.green),
        ("8B QLoRA", 8.6, c.green),
        ("70B full FT", 1138, c.muted),
        ("70B LoRA", 153, c.green),
        ("70B QLoRA", 48.3, c.green),
    ]
    fig, ax = canvas(3.0)
    for k, (name, gb, color) in enumerate(rows):
        y = len(rows) - 1 - k - (0.4 if k >= 3 else 0)
        ax.barh(y, gb, height=0.6, color=color, lw=0)
        note(ax, f"{gb:,g} GB", (gb, y), (5, 0), ha="left", size=10)
    ys = [len(rows) - 1 - k - (0.4 if k >= 3 else 0) for k in range(len(rows))]
    ax.set_yticks(ys, [name for name, _, _ in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xscale("log")
    ax.axvline(80, color=c.gold, lw=1.4)
    note(ax, "one H100, 80 GB", (80, 6.3), (4, 0), ha="left", color=c.ink, size=9.5)
    ax.set(xlim=(4, 6000), ylim=(-0.9, 6.6))
    ax.set_xticks([10, 100, 1000], ["10", "100", "1,000"])
    ax.set_xlabel("states plus activations, GB (log scale)")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
