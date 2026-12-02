#!/usr/bin/env python3
"""Draw the teaching figures of the Interface Design book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Layout figures are diagrams of boxes, grids and distances in the reader
palette, drawn to the scale of the lesson's pixel values. None of them
recreates a real product. Diagrams of flows are D2 sources in the lessons'
diagrams/ folders instead.

Labels use Instrument Sans through brand.py; see scripts/figures/brand.py for
the font download. Run:

    uv run --group figures python scripts/figures/interface_design.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import functools
import math
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import FAMILY, WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/interface-design", salt="openlearn-interface-design")
figure = BOOK.figure

PT_PER_PX = 0.75  # one CSS pixel is 0.75 points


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


def dot(ax, x, y, color, size=5.0):
    ax.plot([x], [y], "o", ms=size, color=color, clip_on=False, zorder=6)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def page(ax, width, height):
    """Pixel coordinates with y growing down, as on a screen."""
    ax.set(xlim=(0, width), ylim=(height, 0), aspect="equal")
    ax.set_axis_off()


def box(ax, x, y, w, h, c, face=None, edge=None, lw=1.0, **kw):
    ax.add_patch(
        Rectangle((x, y), w, h, fc=face or "none", ec=edge or c.line, lw=lw, **kw)
    )


def gap(ax, c, x, y, w, h, label, side="right", lx=None):
    """A gold band for a distance, with its value in pixels."""
    ax.add_patch(Rectangle((x, y), w, h, fc=tint(c.gold, 0.55), ec="none", zorder=2))
    if side == "right":
        note(ax, label, (lx if lx is not None else x + w, y + h / 2), (5, 0), ha="left")
    elif side == "below":
        note(ax, label, (x + w / 2, y + h), (0, -3), va="top")
    else:
        note(ax, label, (x, y + h / 2), (-5, 0), ha="right")


@functools.cache
def semibold_file() -> str:
    """A static 600-weight cut of the registered variable Instrument Sans.

    Matplotlib reads one weight from a variable font, so a semibold label
    needs its own file, cut the same way scripts/figures/d2.py does it.
    """
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    from matplotlib import font_manager

    source = next(
        f.fname
        for f in font_manager.fontManager.ttflist
        if f.name == FAMILY and f.style == "normal"
    )
    font = instantiateVariableFont(TTFont(source), {"wght": 600, "wdth": 100})
    # A name of its own: the SVG writer keys glyph outlines by font name, and
    # a shared name would mix regular and semibold glyphs in one figure.
    for record in font["name"].names:
        if record.nameID in (1, 3, 4, 6, 16):
            name = record.toUnicode().replace("Instrument Sans", "Instrument Sans SB")
            record.string = name.replace("InstrumentSans", "InstrumentSansSB")
    target = Path(tempfile.mkdtemp(prefix="openlearn-fonts-")) / "semibold.ttf"
    font.save(target)
    return str(target)


def semibold(size: float):
    from matplotlib.font_manager import FontProperties

    return FontProperties(fname=semibold_file(), size=size)


def text(ax, x, y, s, px, c, weight="normal", color=None, **kw):
    if weight == "semibold":
        kw["fontproperties"] = semibold(px * PT_PER_PX)
    else:
        kw["fontsize"] = px * PT_PER_PX
    ax.text(x, y, s, color=color or c.ink, va="top", **kw)


# ---------- 01 the work and the bar ----------


@figure("01-the-work-and-the-bar", "pay-by-level")
def pay_by_level(c):
    fig, ax = canvas(3.0)
    rows = [
        ("Meta IC4\nmid", 259, None),
        ("Google L5\nsenior", 315, 205),
        ("Meta IC5\nsenior", 320, 214),
        ("Google L6\nstaff", 454, 243),
    ]
    for x, (label, total, base) in enumerate(rows):
        ax.bar(x, total, width=0.56, color=tint(c.green, 0.35))
        if base:
            ax.bar(x, base, width=0.56, color=c.green)
            note(ax, f"base {base}", (x, base / 2), color=c.paper, size=9.5)
        if base:
            note(ax, f"{total}", (x, total), (0, 5), va="bottom")
        else:
            note(ax, f"{total}", (x, total), (0, -6), va="top")
    ax.axhline(300, color=c.gold, lw=1.6)
    note(ax, "the $300k marker", (-0.42, 300), (0, 7), ha="left", va="bottom")
    ax.set(xlim=(-0.5, 3.5), ylim=(0, 500))
    ax.set_xticks(range(4), [r[0] for r in rows])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 100, 200, 300, 400, 500])
    ax.set_ylabel("average total pay, $ thousands")
    return fig


# ---------- 02 how people see and decide ----------


@figure("02-how-people-see-and-decide", "proximity")
def proximity(c):
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    for ax, (above, below, title) in zip(
        axes, ((16, 16, "16 above, 16 below"), (24, 6, "24 above, 6 below"))
    ):
        page(ax, 190, 220)
        note(ax, title, (8, 0), (0, 4), ha="left", va="bottom", color=c.muted)
        y = 8
        for i in range(3):
            if i:
                gap(ax, c, 8, y, 150, above, f"{above}")
                y += above
            text(ax, 8, y, "Label", 14, c, color=c.muted)
            y += 16
            gap(ax, c, 8, y, 150, below, f"{below}")
            y += below
            box(ax, 8, y, 150, 28, c, face=c.paper)
            y += 28
    return fig


@figure("02-how-people-see-and-decide", "fitts")
def fitts(c):
    fig, ax = canvas(3.1)
    w = np.linspace(8, 120, 300)
    ax.plot(w, np.log2(600 / w + 1), color=c.green)
    for width in (24, 48):
        bits = math.log2(600 / width + 1)
        guide(ax, [width, width, 0], [0, bits, bits], c)
        dot(ax, width, bits, c.ink)
        note(
            ax,
            f"{width} px: {bits:.2f} bits",
            (width, bits),
            (7, 5) if width == 24 else (9, 3),
            ha="left",
            va="bottom",
        )
    ax.annotate(
        "",
        xy=(36, math.log2(26)),
        xytext=(36, math.log2(13.5)),
        arrowprops={"arrowstyle": "<->", "color": c.gold, "lw": 1.4},
    )
    note(ax, "0.95 bits, about 140 ms\nper tap at b = 150 ms/bit", (62, 5.4), ha="left")
    ax.set(xlim=(0, 120), ylim=(2, 6.5))
    ax.set_xticks([0, 24, 48, 72, 96, 120])
    ax.set_yticks([2, 3, 3.75, 4.7, 6])
    ax.set_xlabel("target width W (px), 600 px away")
    ax.set_ylabel("index of difficulty (bits)")
    return fig


# ---------- 03 research and problem framing ----------


@figure("03-research-and-problem-framing", "methods-map")
def methods_map(c):
    fig, ax = canvas(3.3)
    page(ax, 400, 250)
    cells = {
        (0, 0): ("Interview", "reasons, vocabulary", c.green_low),
        (1, 0): ("Observation,\nusability test", "steps, workarounds", c.green_low),
        (0, 1): ("Survey", "size, frequency", None),
        (1, 1): ("Analytics, records,\nA/B test", "size, a measured\ndifference", None),
    }
    for (col, row), (name, gives, face) in cells.items():
        x, y = 70 + col * 165, 30 + row * 105
        box(ax, x, y, 155, 95, c, face=face or c.card)
        text(ax, x + 10, y + 10, name, 15, c, weight="semibold")
        text(ax, x + 10, y + 62, gives, 12, c, color=c.muted)
    note(ax, "people say", (147, 30), (0, 4), va="bottom", color=c.muted)
    note(ax, "people do", (312, 30), (0, 4), va="bottom", color=c.muted)
    note(ax, "why\nfew, in depth", (64, 77), ha="right", color=c.muted)
    note(ax, "how many\nmany, shallow", (64, 182), ha="right", color=c.muted)
    return fig


# ---------- 04 layout, type and color ----------


@figure("04-layout-type-and-color", "spacing-scale")
def spacing_scale(c):
    fig, ax = canvas(2.7)
    scale = [
        ("space-1", 4),
        ("space-2", 8),
        ("space-3", 12),
        ("space-4", 16),
        ("space-6", 24),
        ("space-8", 32),
        ("space-12", 48),
    ]
    for i, (name, px) in enumerate(scale):
        y = len(scale) - 1 - i
        ax.barh(y, px, height=0.62, color=c.gold)
        note(ax, f"{px} px", (px, y), (6, 0), ha="left")
    ax.set(xlim=(0, 56), ylim=(-0.6, len(scale) - 0.4))
    ax.set_yticks(range(len(scale)), [s[0] for s in reversed(scale)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 8, 16, 24, 32, 40, 48])
    ax.set_xlabel("pixels, a 4 px base")
    return fig


def appointment_card(ax, c, top):
    """Fernhill's card at its pixel sizes; returns the card's height."""
    x, w = 0, 320
    y = top + 16
    rows = []
    text(ax, x + 16, y, "9:40", 20, c, weight="semibold")
    y += 24
    rows.append((y, 4, "4"))
    y += 4
    text(ax, x + 16, y, "Dana Okafor", 16, c)
    y += 20
    rows.append((y, 12, "12"))
    y += 12
    text(ax, x + 16, y, "Follow-up, 30 min", 13, c, color=c.muted)
    y += 18
    rows.append((y, 16, "16"))
    y += 16
    box(ax, x + 16, y, 110, 34, c, face=c.paper)
    box(ax, x + 134, y, 80, 34, c, face=c.paper)
    gap(ax, c, x + 126, y, 8, 34, "", side="none")
    note(ax, "8", (x + 130, y), (0, 2), va="bottom", size=9)
    text(ax, x + 71, y + 9, "Reschedule", 13, c, ha="center")
    text(ax, x + 174, y + 9, "Cancel", 13, c, ha="center")
    y += 34
    height = y + 16 - top
    box(ax, x, top, w, height, c, face=tint(c.ink, 0.03), zorder=0)
    for gy, gh, label in rows:
        gap(ax, c, x + 16, gy, 200, gh, label, lx=w)
    gap(ax, c, x, top, 16, height, "", side="none")
    return height


@figure("04-layout-type-and-color", "card-spacing")
def card_spacing(c):
    fig, ax = canvas(4.0)
    h = appointment_card(ax, c, 0)
    gap(ax, c, 0, h, 320, 24, "24 between cards", lx=320)
    appointment_card(ax, c, h + 24)
    note(ax, "16 padding", (0, 0), (0, 3), ha="left", va="bottom", size=9)
    page(ax, 420, 2 * h + 24 + 2)
    ax.set(xlim=(-4, 420), ylim=(2 * h + 26, -16))
    return fig


@figure("04-layout-type-and-color", "type-scale")
def type_scale(c):
    fig, ax = canvas(3.0)
    page(ax, 420, 175)
    rows = [
        (31, "+3", "page title, desktop"),
        (25, "+2", "page title, phone"),
        (20, "+1", "card title"),
        (16, "0", "body"),
        (13, "\N{MINUS SIGN}1", "caption"),
    ]
    y = 4
    for px, step, role in rows:
        text(
            ax,
            0,
            y,
            "Choose a time",
            px,
            c,
            weight="semibold" if px >= 20 else "normal",
        )
        note(
            ax,
            f"{step}  {px} px  {role}",
            (250, y + px * 0.6),
            color=c.muted,
            ha="left",
        )
        y += px * 1.25 + 4
    return fig


def luminance(channel: float) -> float:
    s = channel / 255
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


@figure("04-layout-type-and-color", "contrast-gray")
def contrast_gray(c):
    fig, ax = canvas(3.1)
    v = np.arange(0, 256)
    ratio = [(1 + 0.05) / (luminance(x) + 0.05) for x in v]
    ax.axhline(4.5, color=c.ink, lw=1)
    ax.axhline(3, color=c.muted, lw=1, ls=(0, (4, 3)))
    ax.plot(v, ratio, color=c.green)
    ax.axvspan(119, 255, color=tint(c.gold, 0.25), lw=0)
    dot(ax, 118, (1.05) / (luminance(118) + 0.05), c.ink)
    note(ax, "body text 4.5", (250, 4.5), (0, 6), ha="right", va="bottom")
    ax.annotate(
        "#767676: 4.54",
        xy=(118, 4.54),
        xytext=(150, 8),
        ha="left",
        va="center",
        arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
    )
    note(ax, "large text 3", (20, 3), (0, -5), ha="left", va="top", color=c.muted)
    note(ax, "lighter grays fail\nfor body text", (190, 12), ha="center")
    ax.set(xlim=(0, 255), ylim=(1, 21))
    ax.set_xticks(
        [0, 64, 118, 192, 255], ["#000", "#404040", "#767676", "#c0c0c0", "#fff"]
    )
    ax.set_yticks([1, 3, 4.5, 7, 14, 21])
    ax.set_xlabel("gray text on white")
    ax.set_ylabel("contrast ratio")
    return fig


@figure("04-layout-type-and-color", "contrast-pairs")
def contrast_pairs(c):
    fig, ax = canvas(2.9)
    pairs = [
        ("text-primary on surface", 17.85),
        ("text-secondary on surface", 4.76),
        ("#94a3b8 on surface", 2.56),
        ("white on accent", 5.47),
        ("white on danger", 6.47),
    ]
    for i, (label, ratio) in enumerate(pairs):
        y = len(pairs) - 1 - i
        ok = ratio >= 4.5
        ax.barh(y, ratio, height=0.58, color=c.green if ok else c.gold)
        note(
            ax,
            f"{ratio:.2f} {'pass' if ok else 'fail'}",
            (max(ratio, 4.5), y),
            (6, 0),
            ha="left",
        )
    ax.axvline(4.5, color=c.ink, lw=1.2)
    note(ax, "4.5", (4.5, len(pairs) - 0.45), (3, 0), ha="left", va="bottom")
    ax.set(xlim=(0, 23), ylim=(-0.5, len(pairs)))
    ax.set_yticks(range(len(pairs)), [p[0] for p in reversed(pairs)])
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([0, 4.5, 10, 15, 20])
    ax.set_xlabel("contrast ratio, Fernhill light theme")
    return fig


@figure("04-layout-type-and-color", "slot-screen")
def slot_screen(c):
    fig, ax = canvas(4.4)
    w = 360
    box(ax, 0, 0, w, 330, c, face=tint(c.ink, 0.02))
    gap(ax, c, 0, 0, 16, 330, "", side="none")
    gap(ax, c, w - 16, 0, 16, 330, "", side="none")
    note(ax, "16", (8, 330), (0, -3), va="top")
    note(ax, "16", (w - 8, 330), (0, -3), va="top")
    text(ax, 16, 16, "Practitioner, once at the top", 13, c, color=c.muted)
    y = 48
    bw = (w - 32 - 16) / 3
    for day in range(2):
        text(ax, 16, y, f"Day {day + 1}", 20, c, weight="semibold")
        y += 24
        gap(ax, c, 16, y, 200, 12, "12", lx=w)
        y += 12
        for k in range(3):
            x = 16 + k * (bw + 8)
            chosen = day == 0 and k == 1
            box(
                ax,
                x,
                y,
                bw,
                44,
                c,
                face=c.green if chosen else c.paper,
                edge=c.green if chosen else c.line,
            )
            text(
                ax,
                x + bw / 2,
                y + 13,
                "time",
                16,
                c,
                color=c.paper if chosen else c.ink,
                ha="center",
            )
            if k < 2:
                gap(
                    ax,
                    c,
                    x + bw,
                    y,
                    8,
                    44,
                    "",
                    side="none",
                )
        note(ax, "8", (16 + bw + 4, y), (0, 3), va="bottom", size=9)
        note(ax, "44", (w, y + 22), (5, 0), ha="left")
        y += 44
        if day == 0:
            gap(ax, c, 16, y, 200, 32, "32", lx=w)
            y += 32
    y += 24
    box(ax, 16, y, w - 32, 44, c, face=c.green, edge=c.green)
    text(
        ax,
        w / 2,
        y + 13,
        "Continue",
        16,
        c,
        color=c.paper,
        ha="center",
        weight="semibold",
    )
    page(ax, 400, 345)
    ax.set_xlim(-2, 400)
    return fig


# ---------- 06 accessibility ----------


@figure("06-accessibility", "target-size")
def target_size(c):
    fig, ax = canvas(2.6)
    page(ax, 420, 130)

    def target(x, y, s, face):
        box(ax, x - s / 2, y - s / 2, s, s, c, face=face, edge=c.green, lw=1.2)

    target(40, 50, 44, c.green_low)
    note(ax, "44 × 44\nAAA, phone\nminimum", (40, 78), (0, -2), va="top")
    target(130, 50, 24, c.green_low)
    note(ax, "24 × 24\nAA floor", (130, 78), (0, -2), va="top")
    for k, (x0, step, ok) in enumerate(((200, 26, True), (320, 16, False))):
        for i in range(3):
            x = x0 + i * step
            ax.add_patch(
                Circle(
                    (x, 50),
                    12,
                    fc="none",
                    lw=1,
                    ec=c.muted if ok else c.gold,
                    ls=(0, (2, 2)),
                )
            )
            target(x, 50, 12, c.green_low)
        label = (
            "smaller, but 24 px\ncircles do not\noverlap: AA"
            if ok
            else ("circles overlap:\nfails AA")
        )
        note(ax, label, (x0 + step, 78), (0, -2), va="top", color=None if ok else c.ink)
    return fig


# ---------- 07 the design process ----------


@figure("07-the-design-process", "double-diamond")
def double_diamond(c):
    fig, ax = canvas(2.6)
    ax.set_axis_off()
    for x0, face in ((0, tint(c.green, 0.18)), (4, tint(c.gold, 0.3))):
        ax.add_patch(
            Polygon(
                [(x0, 0), (x0 + 2, 1), (x0 + 4, 0), (x0 + 2, -1)],
                fc=face,
                ec=c.green if x0 == 0 else c.gold,
                lw=1.4,
            )
        )
        ax.plot([x0 + 2, x0 + 2], [-1, 1], color=c.line, lw=0.8, ls=(0, (3, 3)))
    for x, name, sub in (
        (1, "Discover", "research"),
        (3, "Define", "the brief"),
        (5, "Develop", "options"),
        (7, "Deliver", "one design,\nbuilt"),
    ):
        note(ax, name, (x, 0.12), fontproperties=semibold(11.5))
        note(ax, sub, (x, -0.1), color=c.muted, size=9.5, va="top")
    for x, label in ((2, "PROBLEM"), (6, "SOLUTION")):
        note(ax, label, (x, 1), (0, 8), va="bottom", color=c.muted)
    for x, label in ((1, "widen"), (3, "narrow"), (5, "widen"), (7, "narrow")):
        note(ax, label, (x, -1), (0, -4), va="top", color=c.muted, size=9.5)
    ax.set(xlim=(-0.1, 8.1), ylim=(-1.35, 1.35))
    return fig


# ---------- 10 testing designs ----------


@figure("10-testing-designs", "problems-found")
def problems_found(c):
    fig, ax = canvas(3.2)
    n = np.arange(0, 16)
    for share, color in ((0.31, c.green), (0.1, c.gold)):
        ax.plot(n, 1 - (1 - share) ** n, color=color, marker="o", ms=3.5)
    for k in (1, 3, 5, 8):
        found = 1 - 0.69**k
        note(ax, f"{found:.0%}", (k, found), (-4, 7), ha="right", va="bottom")
    note(ax, "41%", (5, 1 - 0.9**5), (6, -8), ha="left", va="top")
    note(ax, "L = 0.31", (12, 1 - 0.69**12), (0, -12), color=c.green)
    note(ax, "L = 0.1", (12, 1 - 0.9**12), (0, -12), color=c.gold)
    ax.set(xlim=(0, 15), ylim=(0, 1.05))
    ax.set_xticks([0, 1, 3, 5, 8, 10, 15])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("participants, n")
    ax.set_ylabel("share of problems found")
    return fig


@figure("10-testing-designs", "ab-sample-size")
def ab_sample_size(c):
    fig, ax = canvas(3.1)
    d = np.linspace(0.02, 0.15, 300)
    n = 16 * 0.4 * 0.6 / d**2
    ax.plot(d * 100, n, color=c.green)
    for delta in (0.05, 0.025):
        value = 16 * 0.4 * 0.6 / delta**2
        guide(ax, [delta * 100, delta * 100], [100, value], c)
        dot(ax, delta * 100, value, c.ink)
        note(
            ax,
            f"{delta * 100:g} points: {value:,.0f} per group",
            (delta * 100, value),
            (8, 2),
            ha="left",
        )
    ax.set_yscale("log")
    ax.set(xlim=(0, 15), ylim=(100, 20000))
    ax.set_yticks([100, 1000, 10000], ["100", "1,000", "10,000"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks([0, 2.5, 5, 10, 15])
    ax.set_xlabel("smallest difference worth detecting (percentage points)")
    ax.set_ylabel("users per group, p = 0.4")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
