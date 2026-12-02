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


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
