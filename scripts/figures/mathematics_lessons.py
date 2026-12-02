#!/usr/bin/env python3
"""Draw the lesson figures of the Mathematics book.

The chapter figures are in mathematics.py; this script draws the figures that
belong to single lessons. Every figure uses the numbers of its lesson and is
written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/mathematics_lessons.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/mathematics", salt="openlearn-mathematics-lessons")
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


def note(ax, text, xy, offset=(0, 0), color=None, ha="center", va="center", **kw):
    return ax.annotate(
        text,
        xy,
        xytext=offset,
        textcoords="offset points",
        color=color,
        ha=ha,
        va=va,
        annotation_clip=False,
        **kw,
    )


def dot(ax, x, y, color, size=5.0, **kw):
    ax.plot([x], [y], "o", ms=size, color=color, clip_on=False, zorder=6, **kw)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


# ---------- 05 community event ----------


@figure(".", "event-budget-stress")
def event_budget_stress(c):
    """Cost of serving all 30 registrants as larger packs replace standard ones."""
    fig, ax = canvas(3.4)
    ell = np.array([0, 30])
    ax.axhline(200, color=c.gold, lw=1.6)
    ax.plot(ell, 210 + 2 * ell, color=c.muted, lw=1.4, ls=(0, (5, 3)))
    ax.plot(ell, 180 + 2 * ell, color=c.muted, lw=1.2)
    ax.plot([0, 10], [180, 200], color=c.green, lw=2.6)
    dot(ax, 10, 200, c.ink, 5.5)
    dot(ax, 0, 210, c.ink, 5.5)
    note(ax, "budget 200", (30, 200), (0, -5), ha="right", va="top", fontsize=10)
    note(
        ax,
        "$(s, \\ell) = (20, 10)$\ncosts 200",
        (10, 200),
        (6, -7),
        ha="left",
        va="top",
        fontsize=10,
    )
    note(
        ax,
        "room 60: $180 + 2\\ell$",
        (24, 228),
        (6, -2),
        ha="left",
        va="top",
        fontsize=10,
    )
    note(
        ax,
        "room 90: $210 + 2\\ell$",
        (12, 234),
        (-6, 2),
        ha="right",
        va="bottom",
        fontsize=10,
    )
    ax.set(xlim=(0, 30), ylim=(170, 275))
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([180, 210, 240, 270])
    ax.set_xlabel("larger packs, $\\ell$ (standard packs $s = 30 - \\ell$)")
    ax.set_ylabel("total cost")
    return fig


# (end of section: 05 community event)


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
