#!/usr/bin/env python3
"""Draw the lesson figures of the Data Engineering book.

The chapter figures are in data_engineering.py; this script draws the figures that
belong to single lessons. Every figure uses the numbers of its lesson and is
written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/data_engineering_lessons.py \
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

BOOK = Book(
    "content/courses/data-engineering", salt="openlearn-data-engineering-lessons"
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


# ---------- 05 corpus pipeline ----------


def cell(ax, x0, x1, y, c, fill=None, edge=None, height=0.56, dashed=False):
    """One box from x0 to x1 on row y: filled, outlined, or dashed."""
    ax.barh(
        y,
        x1 - x0,
        left=x0,
        height=height,
        color=fill or "none",
        edgecolor=edge or (c.muted if fill is None else "none"),
        linewidth=0.9,
        linestyle=(0, (3, 2)) if dashed else "-",
        zorder=3,
    )


@figure("05-corpus-pipeline", "range-resume-bytes")
def range_resume_bytes(c):
    """The tiny source: 54 bytes, cut after 20, resumed with Range: bytes=20-."""
    fig, ax = canvas(3.0)
    rows = [
        (2, "step 1: GET, 200, cut after 20 bytes"),
        (1, "step 3: Range: bytes=20-, 206, bytes 20-53/54"),
        (0, "tiny.jsonl.part: 20 + 34 = 54 = T, renamed"),
    ]
    cell(ax, 0, 20, 2, c, fill=c.green)
    cell(ax, 20, 54, 2, c, dashed=True)
    note(ax, "never arrived", (37, 2), color=c.muted, fontsize=9.5)
    cell(ax, 20, 54, 1, c, fill=c.gold)
    cell(ax, 0, 20, 0, c, fill=c.green)
    cell(ax, 20, 54, 0, c, fill=c.gold)
    for y, text in rows:
        note(ax, text, (0, y + 0.3), (0, 4), ha="left", va="bottom", fontsize=10)
    note(ax, "line #1", (0, -0.3), (2, -4), color=c.muted, ha="left", va="top")
    note(ax, "line #2", (32, -0.3), (2, -4), color=c.muted, ha="left", va="top")
    ax.plot([32, 32], [-0.28, 0.28], color=c.ink, lw=1, zorder=4)
    ax.set(xlim=(0, 54), ylim=(-0.75, 2.75))
    ax.set_xticks([0, 20, 32, 54])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("byte offset in tiny.jsonl")
    return fig


@figure("05-corpus-pipeline", "repeated-trigram-coverage")
def repeated_trigram_coverage(c):
    """The five trigrams of "the cat sat the cat sat down"; one repeats."""
    words = "the cat sat the cat sat down".split()
    gap = 1.0
    starts, x = [], 0.0
    for w in words:
        starts.append(x)
        x += len(w) + gap
    ends = [s + len(w) for s, w in zip(starts, words)]
    fig, ax = canvas(3.3)
    top = 6
    for i, w in enumerate(words):
        covered = i <= 5
        cell(
            ax, starts[i], ends[i], top, c, fill=tint(c.gold, 0.45) if covered else None
        )
        note(ax, w, ((starts[i] + ends[i]) / 2, top), fontsize=10.5)
    for i in range(len(words) - 2):
        y = top - 1 - i
        repeat = i in (0, 3)
        cell(
            ax,
            starts[i],
            ends[i + 2],
            y,
            c,
            fill=c.green if repeat else None,
            height=0.42,
        )
        label = f"$g_{i}$"
        note(ax, label, (starts[i], y), (-5, 0), ha="right", fontsize=10)
        if repeat:
            note(ax, "repeated", (ends[i + 2], y), (5, 0), ha="left", fontsize=9.5)
    note(
        ax,
        "covered: 6 words, 18 of 22 characters, $f_3 = 18/22 \\approx 0.818$",
        (0, 0.2),
        ha="left",
        fontsize=10,
    )
    ax.set(xlim=(-2.2, ends[-1] + 1), ylim=(-0.1, top + 0.6))
    bare(ax)
    return fig


@figure("05-corpus-pipeline", "pii-span-offsets")
def pii_span_offsets(c):
    """Spans in the original line and where the placeholders land."""
    fig, ax = canvas(3.2)
    original = [("email", 5, 20), ("phone", 29, 43), ("card", 50, 69)]
    redacted = [("<EMAIL>", 5, 12), ("<PHONE>", 21, 28), ("<CARD>", 35, 41)]
    y0, y1 = 1.6, 0.0
    cell(ax, 0, 70, y0, c, height=0.5)
    cell(ax, 0, 42, y1, c, height=0.5)
    for (kind, s, e), (ph, rs, re_) in zip(original, redacted):
        cell(ax, s, e, y0, c, fill=tint(c.gold, 0.55), height=0.5)
        cell(ax, rs, re_, y1, c, fill=c.green, height=0.5)
        ax.fill(
            [s, e, re_, rs],
            [y0 - 0.25, y0 - 0.25, y1 + 0.25, y1 + 0.25],
            color=tint(c.muted, 0.12),
            lw=0,
            zorder=1,
        )
        note(ax, kind, ((s + e) / 2, y0), fontsize=10)
        note(
            ax,
            f"[{s}, {e})",
            ((s + e) / 2, y0 + 0.25),
            (0, 3),
            va="bottom",
            fontsize=9.5,
        )
        note(
            ax,
            f"{ph}\n{rs}",
            ((rs + re_) / 2, y1 - 0.25),
            (0, -3),
            va="top",
            color=c.muted,
            fontsize=9.5,
        )
    note(
        ax,
        "original line, 70 code points: the audit offsets",
        (0, y0 + 0.75),
        (0, 6),
        ha="left",
        va="bottom",
        fontsize=10,
    )
    note(
        ax,
        "redacted line, 42 code points: later offsets shift",
        (0, y1 - 1.0),
        (0, -2),
        ha="left",
        va="top",
        fontsize=10,
    )
    ax.set(xlim=(0, 70), ylim=(-1.45, 2.8))
    bare(ax)
    return fig


@figure("05-corpus-pipeline", "hash-split-line")
def hash_split_line(c):
    """u(d) mod 1000 against val_permille 300 for the three documents."""
    fig, ax = canvas(2.4)
    ax.axvspan(0, 300, color=tint(c.green, 0.22), lw=0)
    ax.axvline(300, color=c.green, lw=1.6)
    note(ax, "val: below 300", (150, 0.9), fontsize=10)
    note(ax, "train: 300 and above", (650, 0.9), fontsize=10)
    docs = [("books:0", 248), ("web:2", 697), ("web:10", 826)]
    for name, u in docs:
        dot(ax, u, 0.35, c.ink, 6)
        note(ax, f"{name}\n{u}", (u, 0.35), (0, -9), va="top", fontsize=9.5)
    ax.set(xlim=(0, 1000), ylim=(-0.45, 1.15))
    ax.set_xticks([0, 300, 1000])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("first 8 bytes of SHA-256, mod 1000")
    return fig


@figure("05-corpus-pipeline", "llmc-bin-layout")
def llmc_bin_layout(c):
    """train-00000.bin: a 1024-byte header, then four uint16 ids."""
    fig, ax = canvas(3.0)
    header = [
        ("magic", "20240520", 0),
        ("version", "1", 4),
        ("n", "4", 8),
        ("V", "256", 12),
    ]
    w = 1.0
    for i, (name, value, off) in enumerate(header):
        cell(ax, i * w, (i + 1) * w, 2, c, fill=tint(c.gold, 0.45))
        note(ax, value, ((i + 0.5) * w, 2), fontsize=10)
        note(
            ax,
            name,
            ((i + 0.5) * w, 2.28),
            (0, 3),
            va="bottom",
            color=c.muted,
            fontsize=9.5,
        )
        note(ax, f"{off}", (i * w, 1.72), (0, -3), va="top", color=c.muted, fontsize=9)
    cell(ax, 4, 6, 2, c, dashed=True)
    note(ax, "252 zero int32", (5, 2), fontsize=9.5)
    note(ax, "16", (4, 1.72), (0, -3), va="top", color=c.muted, fontsize=9)
    note(ax, "1024", (6, 1.72), (0, -3), va="top", color=c.muted, fontsize=9)
    ids = [72, 105, 111, 107]
    for i, v in enumerate(ids):
        x0 = i * 0.75
        cell(ax, x0, x0 + 0.75, 0.6, c, fill=tint(c.green, 0.35))
        note(ax, f"{v}", (x0 + 0.375, 0.6), fontsize=10)
        note(
            ax,
            f"{1024 + 2 * i}",
            (x0, 0.32),
            (0, -3),
            va="top",
            color=c.muted,
            fontsize=9,
        )
    note(ax, "1032", (3, 0.32), (0, -3), va="top", color=c.muted, fontsize=9)
    note(
        ax,
        "header: 256 little-endian int32, 1024 bytes",
        (0, 2.75),
        (0, 6),
        ha="left",
        va="bottom",
        fontsize=10,
    )
    note(
        ax,
        "ids: $n = 4$ as uint16, 8 bytes",
        (0, 0.9),
        (0, 4),
        ha="left",
        va="bottom",
        fontsize=10,
    )
    note(
        ax,
        "file size $1024 + 4 \\cdot 2 = 1032$ bytes",
        (6, 0.6),
        ha="right",
        fontsize=10,
    )
    ax.set(xlim=(0, 6), ylim=(-0.2, 3.3))
    bare(ax)
    return fig


# (end of section: 05 corpus pipeline)


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
