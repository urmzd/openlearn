#!/usr/bin/env python3
"""Draw the lesson figures of the Field Engineering book.

The chapter figures are in field_engineering.py; this script draws the figures that
belong to single lessons. Every figure uses the numbers of its lesson and is
written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/field_engineering_lessons.py \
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
    "content/courses/field-engineering", salt="openlearn-field-engineering-lessons"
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


# ---------- 08 mock engagement ----------


@figure("08-mock-engagement", "northstar-kv-concurrency")
def northstar_kv_concurrency(c):
    # 12 req/s, 1,500 tokens per sequence, 98,304 KV bytes per token.
    per_second = 12 * 1500 * 98_304 / 1e9  # GB of KV per second in the system
    fig, ax = canvas(3.0)
    t = np.linspace(0, 4, 50)
    ax.plot(t, per_second * t, color=c.green, lw=2)
    guide(ax, [1, 1], [0, per_second], c)
    guide(ax, [0, 1], [per_second, per_second], c)
    dot(ax, 1, per_second, c.gold, size=7)
    note(
        ax,
        "1 s per request: 12 in flight,\n1.77 GB (1.65 GiB) of KV",
        (1, per_second),
        (12, -6),
        ha="left",
        va="top",
    )
    note(
        ax,
        "slower requests:\nmore in flight, more KV",
        (3.2, per_second * 3.2),
        (-8, 4),
        ha="right",
        va="bottom",
        color=c.muted,
    )
    ax.set(xlim=(0, 4), ylim=(0, 7.5))
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 1.77, 3.54, 5.31, 7.08], ["0", "1.77", "3.54", "5.31", "7.08"])
    ax.set_xlabel("seconds each request spends in the system")
    ax.set_ylabel("KV memory, GB")
    top = ax.secondary_xaxis("top", functions=(lambda s: 12 * s, lambda n: n / 12))
    top.set_xticks([0, 12, 24, 36, 48])
    top.xaxis.set_major_formatter(plain_number)
    top.set_xlabel("sequences in flight at 12 req/s")
    return fig


@figure("08-mock-engagement", "poc-strata-gates")
def poc_strata_gates(c):
    fig, ax = canvas(2.9)
    rows = [
        (
            "routine order\nlookups, 120",
            120,
            108,
            "at least 108 rated\ncorrect by both",
        ),
        ("policy\nquestions, 40", 40, 40, "no critical error,\nblocking"),
        ("ambiguous\nrequests, 20", 20, None, "scored, no gate\nof its own"),
        ("must refuse or\nescalate, 20", 20, 20, "all 20 correct,\nblocking"),
    ]
    for y, (_, count, gate, text) in zip((3, 2, 1, 0), rows):
        if gate is None:
            ax.barh(y, count, height=0.55, color=tint(c.muted, 0.25))
        else:
            ax.barh(y, gate, height=0.55, color=c.green)
            if gate < count:
                ax.barh(y, count - gate, left=gate, height=0.55, color=tint(c.green))
            ax.plot([gate], [y + 0.38], "v", ms=7, color=c.gold, clip_on=False)
        note(ax, text, (count, y), (8, 0), ha="left", size=10)
    ax.set(xlim=(0, 200), ylim=(-0.5, 3.55))
    ax.set_yticks([3, 2, 1, 0], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 40, 80, 120, 160, 200])
    ax.set_xlabel("cases in the frozen held-out set, 200 in all")
    return fig


@figure("08-mock-engagement", "questionnaire-evidence")
def questionnaire_evidence(c):
    fig, ax = canvas(2.9)
    columns = [
        "threat\nmodel",
        "usage\npolicy",
        "SBOMs,\nallowlists",
        "incident\nrunbook",
    ]
    rows = [
        ("data stored\nand retained", [0, 1], "Priya approves"),
        ("access and\nsecrets", [0], "Northstar IAM owner"),
        ("dependencies", [2], "Alex; security\nsigns exceptions"),
        ("incidents", [3], "contacts, timing:\nin the contract"),
        ("subprocessors", [], "procurement\nand security"),
    ]
    for y in np.arange(len(rows) + 1) - 0.5:
        ax.plot([-0.5, 6.2], [y, y], color=c.rule, lw=0.8, clip_on=False)
    for x, label in enumerate(columns):
        note(ax, label, (x, 4.6), va="bottom", color=c.muted, size=9.5)
    note(ax, "open: who closes it", (3.75, 4.6), ha="left", va="bottom", size=9.5)
    for y, (_, hits, owner) in zip(range(4, -1, -1), rows):
        for x in hits:
            dot(ax, x, y, c.green, size=9)
        if not hits:
            note(ax, "no artifact yet", (1.5, y), color=c.muted, size=10)
        note(ax, owner, (3.75, y), ha="left", size=10)
    ax.set(xlim=(-0.5, 6.2), ylim=(-0.5, 4.5))
    ax.set_yticks(range(4, -1, -1), [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    return fig


@figure("08-mock-engagement", "capstone-artifacts")
def capstone_artifacts(c):
    names = [
        "Discovery notes",
        "Model shortlist",
        "Checkpoint report",
        "Sizing",
        "Benchmark plan and dry run",
        "Eval plan",
        "Fine-tune decision",
        "POC plan",
        "Migration plan",
        "TCO and security brief",
        "Escalation drill",
    ]
    readout = {1, 4, 5, 8, 10}
    fig, ax = canvas(3.6)
    bare(ax)
    for n, name in enumerate(names, start=1):
        if n in readout:
            dot(ax, 0, -n, c.green, size=8)
        else:
            ax.plot([0], [-n], "o", ms=7, mfc="none", mec=c.muted, mew=1.2)
        note(ax, f"{n}. {name}", (0, -n), (9, 0), ha="left", size=10)

    def link(a, b, x, width):
        s = np.linspace(0, 1, 40)
        xs = x + width * np.sin(np.pi * s)
        ys = -a + (a - b) * s
        ax.plot(xs[:-1], ys[:-1], color=c.muted, lw=1.1)
        ax.annotate(
            "",
            xy=(xs[-1], ys[-1]),
            xytext=(xs[-4], ys[-4]),
            arrowprops={"arrowstyle": "-|>", "color": c.muted, "lw": 1.1},
        )

    right = 3.3
    for a, b in ((2, 3), (3, 4), (4, 8), (5, 8), (6, 8), (8, 9)):
        link(a, b, right, 0.22 * (b - a))
    link(1, 10, -0.2, -0.75)
    note(ax, "each shortlisted model", (right + 0.35, -2.5), ha="left", size=9.5)
    note(ax, "KV bytes per token", (right + 0.35, -3.5), ha="left", size=9.5)
    note(ax, "success criteria", (right + 1.0, -6), ha="left", size=9.5)
    note(ax, "missing CISO", (-1.2, -5.5), rotation=90, color=c.muted, size=9.5)
    note(
        ax,
        "filled: the five artifacts\nof the 20-minute readout",
        (right + 0.35, -10.5),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-1.45, 6.2), ylim=(-11.5, -0.5))
    return fig


# (end of section: 08 mock engagement)


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
