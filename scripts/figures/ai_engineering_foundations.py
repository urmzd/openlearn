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


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
