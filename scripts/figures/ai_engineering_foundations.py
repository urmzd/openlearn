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


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
