#!/usr/bin/env python3
"""Draw the teaching figures of the Mathematics book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts.

Labels use Instrument Sans, the reader's text face. The font is not committed.
Download it once (SIL Open Font License) and pass the folder:

    mkdir -p /tmp/instrument-sans && cd /tmp/instrument-sans
    base=https://raw.githubusercontent.com/google/fonts/main/ofl/instrumentsans
    curl -fsSL -o 'InstrumentSans[wdth,wght].ttf' \
        "$base/InstrumentSans%5Bwdth%2Cwght%5D.ttf"
    curl -fsSL -o 'InstrumentSans-Italic[wdth,wght].ttf' \
        "$base/InstrumentSans-Italic%5Bwdth%2Cwght%5D.ttf"

    uv run --group figures python scripts/figures/mathematics.py \
        --fonts /tmp/instrument-sans

The script stops if the font is missing, and treats every matplotlib warning
as an error, so a figure never falls back to another face without notice.
Instrument Sans has no Greek letters or mathematical operators. Labels that
need them use mathtext, which takes those glyphs from STIX Sans.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Arc, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "content/courses/mathematics"
FAMILY = "Instrument Sans"
WIDTH = 5.4  # inches; 518 CSS pixels, so labels stay readable at 360 pixels


def oklch(lightness: float, chroma: float, hue: float) -> str:
    """Convert a CSS oklch() colour to an sRGB hex string."""
    a = chroma * math.cos(math.radians(hue))
    b = chroma * math.sin(math.radians(hue))
    l_ = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    linear = (
        4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
        -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
        -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
    )

    def encode(x: float) -> int:
        x = min(1.0, max(0.0, x))
        x = 12.92 * x if x <= 0.0031308 else 1.055 * x ** (1 / 2.4) - 0.055
        return round(255 * x)

    return "#" + "".join(f"{encode(x):02x}" for x in linear)


# The --book-* tokens of apps/web/src/styles/custom.css, light and dark.
PALETTES = {
    "light": SimpleNamespace(
        ink=oklch(0.145, 0, 0),
        muted=oklch(0.46, 0, 0),
        rule=oklch(0.922, 0, 0),
        green=oklch(0.5, 0.15, 145),
        gold=oklch(0.84, 0.18, 87),
    ),
    "dark": SimpleNamespace(
        ink=oklch(0.985, 0, 0),
        muted=oklch(0.708, 0, 0),
        rule="#282828",
        green=oklch(0.72, 0.15, 145),
        gold=oklch(0.86, 0.18, 87),
    ),
}

FIGURES: list[tuple[str, str, object]] = []


def figure(folder: str, name: str):
    """Register a figure: `folder` is the lesson folder inside the book."""

    def register(draw):
        FIGURES.append((folder, name, draw))
        return draw

    return register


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


def arrow(ax, tail, head, color, width=1.6, style="-|>", head_size=11):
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


def cross_axes(ax, c):
    """Axes through the origin, for geometry in the plane."""
    for side in ("left", "bottom"):
        ax.spines[side].set_position("zero")
    ax.tick_params(length=3)


def bare(ax):
    ax.set_axis_off()


def right_angle(ax, corner, along, size, color):
    """A small square at `corner`; `along` is one side's direction."""
    u = np.asarray(along, float)
    u = u / np.hypot(*u) * size
    n = np.array([-u[1], u[0]])
    p = np.asarray(corner, float)
    pts = np.array([p + u, p + u + n, p + n])
    ax.plot(pts[:, 0], pts[:, 1], color=color, lw=0.8)


# ---------- mathematical intuition ----------


@figure(".", "cost-line")
def cost_line(c):
    fig, ax = canvas(3.3)
    n = np.array([0, 35])
    ax.plot(n, 60 + 4 * n, color=c.green)
    guide(ax, [20, 20, 0], [0, 140, 140], c)
    dot(ax, 0, 60, c.ink)
    dot(ax, 20, 140, c.ink)
    note(ax, "room cost 60", (0, 60), (9, -9), ha="left")
    note(ax, "$C(20) = 140$", (20, 140), (-7, 9), ha="right")
    note(ax, "$C(n) = 60 + 4n$", (29, 176), (8, -10), color=c.green, ha="left")
    ax.set(xlim=(0, 35), ylim=(0, 210))
    ax.set_xlabel("attendees, $n$")
    ax.set_ylabel("cost, $C(n)$")
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 60, 140, 200])
    return fig


def steps(ax, c, xs, ys, fmt):
    for i in range(len(xs) - 1):
        guide(ax, [xs[i], xs[i + 1]], [ys[i], ys[i]], c)
        ax.plot([xs[i + 1]] * 2, [ys[i], ys[i + 1]], color=c.green, lw=2)
        note(
            ax,
            fmt.format(ys[i + 1] - ys[i]),
            (xs[i + 1], (ys[i] + ys[i + 1]) / 2),
            (-6, 0),
            color=c.green,
            ha="right",
        )
    for x, y in zip(xs, ys):
        dot(ax, x, y, c.ink)


@figure(".", "addition-and-multiplication")
def addition_and_multiplication(c):
    fig, (left, right) = canvas(3.1, ncols=2)
    xs = [0, 1, 2, 3]
    steps(left, c, xs, [60, 64, 68, 72], "+{}")
    left.set(xlim=(-0.3, 3.3), ylim=(58, 74.5), yticks=[60, 64, 68, 72], xticks=xs)
    left.set_xlabel("attendees, $n$")
    note(left, "$C(n) = 60 + 4n$", (-0.15, 73.6), ha="left")
    steps(right, c, xs, [10, 20, 40, 80], "+{}")
    right.set(xlim=(-0.3, 3.3), ylim=(0, 90), yticks=[10, 20, 40, 80], xticks=xs)
    right.set_xlabel("rounds, $r$")
    note(right, r"$R(r) = 10 \times 2^r$", (-0.15, 85), ha="left")
    return fig


@figure(".", "pack-plans")
def pack_plans(c):
    fig, ax = canvas(4.0)
    s = np.array([0, 25])
    ax.fill_between(s, (100 - 4 * s) / 6, color=tint(c.gold, 0.28), lw=0)
    ax.plot(s, (100 - 4 * s) / 6, color=c.gold, lw=1.4)
    ax.plot([0, 20], [20, 0], color=c.muted, lw=1)
    ax.plot([10, 20], [10, 0], color=c.green, lw=2.2)
    whole = np.arange(10, 21)
    ax.plot(whole, 20 - whole, "o", ms=4, color=c.green, zorder=5)
    dot(ax, 10, 10, c.ink, 5.5)
    dot(ax, 12, 8, c.ink, 5.5)
    note(ax, "$(10, 10)$ costs 160", (10, 10), (8, 7), ha="left")
    note(ax, "$(12, 8)$ costs 156", (12, 8), (8, 7), ha="left")
    note(ax, r"$s + \ell = 20$", (3, 17), (8, 6), color=c.muted, ha="left")
    note(ax, "within budget:", (1, 6.6), ha="left")
    note(ax, r"$60 + 4s + 6\ell \leq 160$", (1, 4.4), ha="left")
    ax.set(xlim=(0, 26), ylim=(0, 22))
    ax.set_xlabel("standard packs, $s$")
    ax.set_ylabel(r"larger packs, $\ell$")
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([0, 5, 10, 15, 20])
    return fig


@figure(".", "two-registrants")
def two_registrants(c):
    fig, ax = canvas(3.2)
    probabilities = [0.0625, 0.375, 0.5625]
    ax.bar([0, 1, 2], probabilities, width=0.5, color=c.green)
    for k, p in enumerate(probabilities):
        note(ax, f"{p}", (k, p), (0, 9))
    ax.plot([1.5, 1.5], [0, 0.62], color=c.ink, lw=1, ls=(0, (4, 3)))
    note(ax, "expected 1.5", (1.5, 0.62), (0, 9))
    ax.set(xlim=(-0.6, 2.6), ylim=(0, 0.72), yticks=[0, 0.25, 0.5])
    ax.set_xticks([0, 1, 2], ["0\nneither", "1\nexactly one", "2\nboth"])
    ax.set_xlabel("attendance")
    ax.set_ylabel("probability")
    ax.tick_params(axis="x", length=0)
    return fig


# ---------- precalculus ----------


@figure("06-precalculus", "exp-and-log")
def exp_and_log(c):
    fig, ax = canvas(4.7, 4.8)
    cross_axes(ax, c)
    ax.plot([-2.6, 9], [-2.6, 9], color=c.muted, lw=0.8, ls=(0, (3, 3)))
    x = np.linspace(-2.6, math.log2(9), 200)
    ax.plot(x, 2**x, color=c.green)
    ax.plot(2**x, x, color=c.ink)
    dot(ax, 3, 8, c.gold, 6)
    dot(ax, 8, 3, c.gold, 6)
    note(ax, "$(3, 8)$", (3, 8), (9, -2), ha="left")
    note(ax, "$(8, 3)$", (8, 3), (0, -12))
    note(ax, "$y = 2^x$", (2.2, 2**2.2), (-8, 4), color=c.green, ha="right")
    note(ax, r"$y = \log_2 x$", (5.2, math.log2(5.2)), (4, -12), ha="left")
    note(ax, "$y = x$", (6.4, 6.4), (8, -4), color=c.muted, ha="left")
    ax.set(xlim=(-2.6, 9.2), ylim=(-2.6, 9.2), aspect="equal")
    ax.set_xticks([-2, 2, 4, 6, 8])
    ax.set_yticks([-2, 2, 4, 6, 8])
    return fig


@figure("06-precalculus", "unit-circle")
def unit_circle(c):
    fig, ax = canvas(4.5, 4.7)
    cross_axes(ax, c)
    theta = math.pi / 3
    px, py = math.cos(theta), math.sin(theta)
    t = np.linspace(0, 2 * math.pi, 300)
    ax.plot(np.cos(t), np.sin(t), color=c.muted, lw=1)
    ax.plot([0, px], [0, py], color=c.ink)
    ax.plot([0, px], [0, 0], color=c.green, lw=2.6, solid_capstyle="butt")
    ax.plot([px, px], [0, py], color=c.gold, lw=2.6, solid_capstyle="butt")
    ax.add_patch(Arc((0, 0), 0.44, 0.44, theta1=0, theta2=60, color=c.ink, lw=0.9))
    dot(ax, px, py, c.ink)
    dot(ax, 1, 0, c.ink, 4)
    label = r"$(\cos\theta, \sin\theta) = (1/2, \sqrt{3}/2)$"
    note(ax, label, (px, py), (-4, 9), ha="left", va="bottom")
    note(ax, r"$\theta = \pi/3$", (px, py), (-4, 28), ha="left", va="bottom")
    note(ax, r"$\theta$", (0.2, 0.12), (8, 2), ha="left")
    note(ax, "1", (px / 2, py / 2), (-9, 4))
    note(ax, r"$\cos\theta$", (px / 2, 0), (0, -11), color=c.green)
    note(ax, r"$\sin\theta$", (px, py / 2), (7, 0), ha="left")
    note(ax, "$(1, 0)$", (1, 0), (6, -11), ha="left")
    ax.set(xlim=(-1.3, 1.65), ylim=(-1.3, 1.4), aspect="equal")
    ax.set_xticks([])
    ax.set_yticks([])
    return fig


@figure("06-precalculus", "rotate-pair")
def rotate_pair(c):
    fig, ax = canvas(3.5)
    cross_axes(ax, c)
    t0 = math.degrees(math.atan2(4, 3))
    t = np.linspace(0, math.pi, 200)
    ax.plot(5 * np.cos(t), 5 * np.sin(t), color=c.muted, lw=0.8, ls=(0, (3, 3)))
    arrow(ax, (0, 0), (3, 4), c.ink)
    arrow(ax, (0, 0), (-1.4, 4.8), c.green)
    ax.add_patch(Arc((0, 0), 3, 3, theta1=t0, theta2=2 * t0, color=c.ink, lw=0.9))
    note(ax, "$(3, 4)$", (3, 4), (8, 4), ha="left")
    note(ax, "$(-1.4, 4.8)$", (-1.4, 4.8), (-6, 9), color=c.green, ha="right")
    mid = math.radians(1.5 * t0)
    note(ax, r"$t_0 \approx 53.13°$", (3.5 * math.cos(mid), 3.5 * math.sin(mid)))
    ax.spines["left"].set_visible(False)
    note(ax, "length 5", (4.33, 2.5), (8, 2), color=c.muted, ha="left")
    ax.set(xlim=(-6.2, 7.6), ylim=(-0.9, 6.1), aspect="equal")
    ax.set_xticks([-5, 5])
    ax.set_yticks([])
    return fig


@figure("06-precalculus", "geometric-sum")
def geometric_sum(c):
    fig, ax = canvas(1.75)
    left = 0.0
    for j, label in enumerate(["1", "1/2", "1/4", "1/8", "", ""]):
        width = 0.5**j
        face = tint(c.green, 0.28 if j % 2 == 0 else 0.1)
        ax.add_patch(Rectangle((left, 0), width, 1, fc=face, ec=c.green, lw=0.9))
        if label:
            note(ax, label, (left + width / 2, 0.5))
        left += width
    ax.plot([2, 2], [-0.12, 1.12], color=c.ink, lw=1)
    note(ax, "$S_4 = 1.875$", (1.875, 1), (-4, 13), ha="right")
    ax.plot([1.875, 1.875], [1, 1.2], color=c.ink, lw=0.8, clip_on=False)
    ax.set(xlim=(-0.02, 2.06), ylim=(0, 1.05))
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 1.5, 1.75, 2], ["0", "1", "1.5", "1.75", "2"])
    return fig


# ---------- calculus 1 ----------


@figure("07-calculus-1", "secant-to-tangent")
def secant_to_tangent(c):
    fig, ax = canvas(3.7)
    x = np.linspace(0, 2.3, 200)
    ax.plot(x, x**2, color=c.ink)
    end = np.array([0.45, 2.3])
    ax.plot(end, 3 * end - 2, color=c.muted, lw=1.1)
    ax.plot(end, 2.5 * end - 1.5, color=c.muted, lw=1.1, ls=(0, (5, 3)))
    ax.plot(end, 2 * end - 1, color=c.green, lw=1.8)
    dot(ax, 2, 4, c.muted, 4.5)
    dot(ax, 1.5, 2.25, c.muted, 4.5)
    dot(ax, 1, 1, c.ink)
    note(ax, "$h = 1$: slope 3", (2.3, 4.9), (6, 0), color=c.muted, ha="left")
    note(ax, "$h = 0.5$: slope 2.5", (2.3, 4.25), (6, 0), color=c.muted, ha="left")
    note(ax, "tangent: slope 2", (2.3, 3.6), (6, 0), color=c.green, ha="left")
    note(ax, "$f(x) = x^2$", (0.5, 0.25), (-4, 14), ha="center")
    note(ax, "$(1, 1)$", (1, 1), (8, -9), ha="left")
    ax.set(xlim=(0, 3.55), ylim=(-0.5, 5.4))
    ax.set_xticks([0, 1, 1.5, 2])
    ax.set_yticks([0, 1, 2.25, 4])
    ax.set_xlabel("$x$")
    return fig


@figure("07-calculus-1", "central-difference-error")
def central_difference_error(c):
    fig, ax = canvas(3.7)
    eps = 2.0**-52
    h = 10.0 ** -np.arange(1, 13)
    error = np.abs((np.exp(1 + h) - np.exp(1 - h)) / (2 * h) - math.e)
    best = eps ** (1 / 3)
    trunc = np.array([1e-7, 1e-1])
    ax.plot(trunc, math.e / 6 * trunc**2, color=c.muted, lw=1, ls=(0, (4, 3)))
    rounding = np.array([1e-12, 1e-4])
    ax.plot(rounding, eps * math.e / rounding, color=c.muted, lw=1, ls=(0, (1, 2)))
    ax.axvline(best, color=c.gold, lw=1.4)
    ax.plot(h, error, "o-", color=c.green, ms=4.5)
    ax.set(xscale="log", yscale="log", xlim=(3e-13, 3e-1), ylim=(3e-15, 3e-2))
    note(ax, "truncation: slope 2", (2.5e-1, 3e-13), ha="right")
    note(ax, "rounding: slope $-1$", (1e-10, eps * math.e * 1e10), (6, 10), ha="left")
    note(ax, r"$h^\star \approx 6.1 \times 10^{-6}$", (best, 3e-3), (-6, 0), ha="right")
    ax.set_xticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    ax.set_yticks([1e-14, 1e-11, 1e-8, 1e-5, 1e-2])
    ax.minorticks_off()
    ax.set_xlabel("step, $h$")
    ax.set_ylabel("error of $D_0(h)$")
    return fig


@figure("07-calculus-1", "newton-step")
def newton_step(c):
    fig, ax = canvas(3.6)
    x = np.linspace(0.88, 1.66, 200)
    ax.axhline(0, color=c.muted, lw=0.8)
    ax.plot(x, x**2 - 2, color=c.ink)
    ax.plot([1, 1.5], [-1, 0], color=c.green, lw=1.8)
    ax.plot([1.5, 17 / 12], [0.25, 0], color=c.green, lw=1.8)
    guide(ax, [1, 1], [0, -1], c)
    guide(ax, [1.5, 1.5], [0, 0.25], c)
    dot(ax, 1, -1, c.ink)
    dot(ax, 1.5, 0.25, c.ink)
    dot(ax, 1, 0, c.green, 4.5)
    dot(ax, 1.5, 0, c.green, 4.5)
    dot(ax, 17 / 12, 0, c.gold, 5.5)
    note(ax, "$x_0 = 1$", (1, 0), (0, 11))
    note(ax, "$x_1 = 1.5$", (1.5, 0), (7, -11), ha="left")
    note(ax, "$x_2 = 17/12$", (17 / 12, 0), (-5, 11), ha="right")
    note(ax, "$f(x) = x^2 - 2$", (1.6, 0.56), (-8, 8), ha="right")
    note(ax, "tangent at $x_0$", (1.25, -0.5), (8, -6), color=c.green, ha="left")
    ax.set(xlim=(0.86, 1.68), ylim=(-1.35, 0.95))
    ax.set_xticks([1, 1.25, 1.5])
    ax.set_yticks([-1, 0, 0.25])
    ax.set_xlabel("$x$")
    return fig


@figure("07-calculus-1", "sigmoid-and-tanh")
def sigmoid_and_tanh(c):
    fig, ax = canvas(3.2)
    x = np.linspace(-6, 6, 300)
    for y in (-1, 0, 1):
        ax.axhline(y, color=c.rule, lw=0.8)
    ax.plot(x, np.tanh(x), color=c.ink)
    ax.plot(x, 1 / (1 + np.exp(-x)), color=c.green, lw=1.8)
    dot(ax, 0, 0.5, c.green)
    note(ax, r"$\sigma(0) = 1/2$", (0, 0.5), (-8, 9), color=c.green, ha="right")
    note(ax, r"$\sigma(x)$", (-3.2, 0.04), (0, 12), color=c.green)
    note(ax, r"$\tanh x$", (-1.1, -0.8), (-8, 0), ha="right")
    ax.set(xlim=(-6, 6), ylim=(-1.15, 1.15))
    ax.set_xticks([-6, -3, 0, 3, 6])
    ax.set_yticks([-1, 0, 0.5, 1])
    ax.set_xlabel("$x$")
    return fig


@figure("07-calculus-1", "riemann-sum")
def riemann_sum(c):
    fig, ax = canvas(3.5)
    n, h = 8, 0.25
    mid = (np.arange(n) + 0.5) * h
    ax.bar(mid, mid**3, width=h, color=tint(c.green, 0.22), ec=c.green, lw=0.9)
    x = np.linspace(0, 2, 200)
    ax.plot(x, x**3, color=c.ink)
    arrow(ax, (1.5, 0.75), (1.75, 0.75), c.ink, 0.9, "<|-|>")
    note(ax, "$h$", (1.625, 0.75), (0, 9))
    note(ax, "$f(x) = x^3$", (1.2, 1.2**3), (-8, 12), ha="right")
    ax.set(xlim=(0, 2.08), ylim=(0, 8.3))
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 4, 8])
    ax.set_xlabel("$x$")
    return fig


@figure("07-calculus-1", "trapezoid-rule")
def trapezoid_rule(c):
    fig, axes = canvas(3.1, ncols=2, sharey=True)
    x = np.linspace(0, 2, 200)
    for ax, n, value in zip(axes, (2, 4), ("5", "4.25")):
        nodes = np.linspace(0, 2, n + 1)
        outline = [(0, 0), *zip(nodes, nodes**3), (2, 0)]
        ax.add_patch(Polygon(outline, fc=tint(c.green, 0.22), ec=c.green, lw=1.2))
        for node in nodes[1:-1]:
            ax.plot([node, node], [0, node**3], color=c.green, lw=0.9)
        ax.plot(x, x**3, color=c.ink)
        ax.plot(nodes, nodes**3, "o", ms=4.5, color=c.ink, clip_on=False, zorder=6)
        note(ax, f"$n = {n}$, $h = {2 / n:g}$", (0.08, 7.6), ha="left")
        note(ax, f"$T = {value}$", (0.08, 6.5), ha="left", color=c.green)
        ax.set(xlim=(0, 2.08), ylim=(0, 8.3))
        ax.set_xticks(nodes, [f"{node:g}" for node in nodes])
        ax.set_xlabel("$x$")
    axes[0].set_yticks([0, 1, 8])
    return fig


# ---------- calculus 2 ----------


@figure("08-calculus-2", "taylor-exp")
def taylor_exp(c):
    fig, ax = canvas(3.7)
    x = np.linspace(-3, 2.2, 200)
    ax.axhline(0, color=c.rule, lw=0.8)
    ax.plot(x, 1 + x, color=c.muted, lw=1.1, ls=(0, (1, 2)))
    ax.plot(x, 1 + x + x**2 / 2, color=c.muted, lw=1.1, ls=(0, (5, 3)))
    ax.plot(x, 1 + x + x**2 / 2 + x**3 / 6, color=c.green, lw=1.8)
    ax.plot(x, np.exp(x), color=c.ink, lw=1.8)
    dot(ax, 0, 1, c.ink)
    for name, y, color in (
        ("$e^x$", math.exp(2.2), c.ink),
        ("$p_3$", 1 + 2.2 + 2.42 + 2.2**3 / 6, c.green),
        ("$p_2$", 1 + 2.2 + 2.42, c.muted),
        ("$p_1$", 3.2, c.muted),
    ):
        note(ax, name, (2.2, y), (7, 0), color=color, ha="left")
    note(ax, "$a = 0$", (0, 1), (-7, 9), ha="right")
    ax.set(xlim=(-3, 2.75), ylim=(-2.4, 9.6))
    ax.set_xticks([-3, -2, -1, 0, 1, 2])
    ax.set_yticks([0, 1, 4, 8])
    ax.set_xlabel("$x$")
    return fig


@figure("08-calculus-2", "ema-weights")
def ema_weights(c):
    fig, ax = canvas(3.3)
    beta = 0.9
    back = np.arange(30)
    ax.bar(back, (1 - beta) * beta**back, width=0.72, color=c.green)
    half_life = math.log(0.5) / math.log(beta)
    ax.plot([half_life] * 2, [0, 0.082], color=c.gold, lw=1.6)
    ax.plot([-0.5, 9.5, 9.5], [0.1, 0.1, 0], color=c.ink, lw=0.9, ls=(0, (4, 3)))
    ax.annotate(
        "half-life 6.6 steps",
        (half_life, 0.07),
        xytext=(11.5, 0.07),
        va="center",
        arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
    )
    note(ax, r"window $1/(1 - \beta) = 10$ steps", (9.5, 0.1), (7, 2), ha="left")
    note(ax, r"$1 - \beta = 0.1$", (0, 0.1), (-2, 11), ha="left")
    ax.set(xlim=(-0.8, 29.8), ylim=(0, 0.118))
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([0, 0.05, 0.1])
    ax.set_xlabel("steps back in time")
    ax.set_ylabel("weight")
    return fig


# ---------- linear algebra ----------


def grid(ax, c, origin, rows, lit=()):
    """Draw a matrix as a grid of cells; `lit` lists highlighted (row, col)."""
    x0, y0 = origin
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            on = (i, j) in lit
            face = tint(c.green, 0.28) if on else "none"
            edge = c.green if on else c.muted
            xy = (x0 + j, y0 - i - 1)
            ax.add_patch(Rectangle(xy, 1, 1, fc=face, ec=edge, lw=1.3 if on else 0.8))
            ax.text(x0 + j + 0.5, y0 - i - 0.5, str(value), ha="center", va="center")


@figure("09-linear-algebra", "matmul-row-times-column")
def matmul_row_times_column(c):
    fig, ax = canvas(2.75)
    bare(ax)
    grid(ax, c, (0, 2.5), [[1, 2, 3], [4, 5, 6]], {(0, 0), (0, 1), (0, 2)})
    grid(ax, c, (4, 3), [[7, 8], [9, 10], [11, 12]], {(0, 0), (1, 0), (2, 0)})
    grid(ax, c, (7.2, 2.5), [[58, 64], [139, 154]], {(0, 0)})
    ax.text(6.6, 1.5, "=", ha="center", va="center", fontsize=13)
    for x, name in ((1.5, "A"), (5, "B"), (8.2, "C")):
        ax.text(x, 3.45, name, ha="center", va="center", color=c.muted)
    ax.text(
        4.6,
        -0.75,
        r"$1 \times 7 + 2 \times 9 + 3 \times 11 = 58$",
        ha="center",
        va="center",
        color=c.green,
    )
    ax.set(xlim=(-0.1, 9.3), ylim=(-1.15, 3.8), aspect="equal")
    return fig


@figure("09-linear-algebra", "householder-reflection")
def householder_reflection(c):
    fig, ax = canvas(3.7)
    cross_axes(ax, c)
    ax.plot([0.4, -2.75], [-0.8, 5.5], color=c.muted, lw=1, ls=(0, (4, 3)))
    ax.plot([-5, 3], [0, 4], color=c.gold, lw=1.4)
    right_angle(ax, (-1, 2), (2, 1), 0.3, c.muted)
    arrow(ax, (0, 0), (3, 4), c.ink)
    arrow(ax, (0, 0), (-5, 0), c.green, 2)
    note(ax, "$x = (3, 4)$", (3, 4), (8, 2), ha="left")
    note(ax, "$Hx = (-5, 0)$", (-5, 0), (0, -13), color=c.green, ha="left")
    note(ax, r"$x - \alpha e_1 = (8, 4)$", (-2.6, 1.2), (-4, 9), ha="right")
    note(ax, "mirror", (-2.75, 5.5), (-7, -4), color=c.muted, ha="right")
    ax.set(xlim=(-6.6, 7.6), ylim=(-1.3, 5.9), aspect="equal")
    ax.set_xticks([3])
    ax.set_yticks([4])
    return fig


@figure("09-linear-algebra", "power-iteration")
def power_iteration(c):
    fig, ax = canvas(3.6)
    t = np.linspace(0, math.pi / 2, 100)
    ax.plot(np.cos(t), np.sin(t), color=c.muted, lw=0.8, ls=(0, (3, 3)))
    ax.plot([0, 0.86], [0, 0.86], color=c.green, lw=1.4, ls=(0, (5, 3)))
    vectors = [(1, 0), (2, 1), (5, 4), (14, 13)]
    for step, (x, y) in enumerate(vectors):
        length = math.hypot(x, y)
        tip = (x / length, y / length)
        arrow(ax, (0, 0), tip, c.ink, 1.3, head_size=8)
        offset = [(9, 1), (9, 0), (10, -5), (8, 9)][step]
        note(ax, f"$t = {step}$: $({x}, {y})$", tip, offset, ha="left")
    note(ax, "eigenvector $(1, 1)$", (0.86, 0.86), (4, 9), color=c.green, ha="left")
    ax.set(xlim=(-0.03, 1.72), ylim=(-0.05, 1.08), aspect="equal")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    return fig


@figure("09-linear-algebra", "svd-circle-to-ellipse")
def svd_circle_to_ellipse(c):
    fig, ax = canvas(4.7, 4.8)
    cross_axes(ax, c)
    a = np.array([[3.0, 0.0], [4.0, 5.0]])
    t = np.linspace(0, 2 * math.pi, 300)
    circle = np.vstack([np.cos(t), np.sin(t)])
    image = a @ circle
    ax.plot(circle[0], circle[1], color=c.muted, lw=1)
    ax.plot(image[0], image[1], color=c.ink, lw=1.4)
    r = math.sqrt(0.5)
    arrow(ax, (0, 0), (r, r), c.green, 1.4)
    arrow(ax, (0, 0), (r, -r), c.gold, 1.4)
    arrow(ax, (0, 0), tuple(a @ [r, r]), c.green, 2)
    arrow(ax, (0, 0), tuple(a @ [r, -r]), c.gold, 2)
    note(ax, r"$\sigma_1 u_1$", tuple(a @ [r, r]), (9, 2), ha="left")
    note(ax, r"$\sigma_2 u_2$", tuple(a @ [r, -r]), (9, -5), ha="left")
    note(ax, "$v_1$", (r, r), (7, 3), ha="left")
    note(ax, "$v_2$", (r, -r), (-4, -11))
    ax.annotate(
        "unit circle",
        (-0.9, 0.44),
        xytext=(-7, 2.4),
        color=c.muted,
        arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
    )
    note(ax, "its image under $A$", (1.45, -3), (10, 0), ha="left")
    ax.set(xlim=(-7.3, 7.3), ylim=(-7.3, 7.3), aspect="equal")
    ax.set_xticks([-6, -3, 3, 6])
    ax.set_yticks([-6, -3, 3, 6])
    return fig


@figure("09-linear-algebra", "least-squares-line")
def least_squares_line(c):
    fig, ax = canvas(3.4)
    t = np.array([-0.25, 2.3])
    ax.plot(t, 7 / 6 + t / 2, color=c.green, lw=1.8)
    points = [(0, 1, "$-1/6$"), (1, 2, "$1/3$"), (2, 2, "$-1/6$")]
    for x, y, residual in points:
        fit = 7 / 6 + x / 2
        ax.plot([x, x], [fit, y], color=c.gold, lw=2.6, solid_capstyle="butt")
        note(ax, residual, (x, (fit + y) / 2), (9, 0), ha="left")
        dot(ax, x, y, c.ink, 5.5)
    label = "$x_0 + x_1 t = 7/6 + t/2$"
    note(ax, label, (1.45, 7 / 6 + 0.725), (6, -13), color=c.green, ha="left")
    ax.set(xlim=(-0.3, 2.9), ylim=(0.75, 2.6))
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([1, 2])
    ax.set_xlabel("$t$")
    return fig


@figure("09-linear-algebra", "projection-onto-a-line")
def projection_onto_a_line(c):
    fig, ax = canvas(4.0)
    cross_axes(ax, c)
    ax.plot([3.84, 3], [2.88, 4], color=c.gold, lw=2)
    right_angle(ax, (3.84, 2.88), (-4, -3), 0.22, c.muted)
    arrow(ax, (0, 0), (4, 3), c.muted, 1.2)
    arrow(ax, (0, 0), (3.84, 2.88), c.green, 2.2)
    arrow(ax, (0, 0), (3, 4), c.ink)
    note(ax, "$a = (3, 4)$", (3, 4), (-4, 10))
    note(ax, "$b = (4, 3)$", (4, 3), (12, -3), color=c.muted, ha="left")
    proj = r"$\mathrm{proj}_b\, a = (3.84, 2.88)$"
    note(ax, proj, (3.84, 2.88), (2, -19), color=c.green, ha="left")
    note(ax, "residual $(-0.84, 1.12)$", (3.42, 3.44), (10, 10), ha="left")
    ax.set(xlim=(-0.3, 7.6), ylim=(-0.3, 4.7), aspect="equal")
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_yticks([1, 2, 3, 4])
    return fig


# ---------- calculus 3 ----------


@figure("10-calculus-3", "gradient-and-level-curves")
def gradient_and_level_curves(c):
    fig, ax = canvas(4.3, 4.8)
    x, y = np.meshgrid(np.linspace(-1.6, 3.4, 300), np.linspace(0, 4.4, 300))
    f = x**2 * y + 3 * y
    ax.contour(x, y, f, levels=[2, 4, 6, 10, 12, 14], colors=c.muted, linewidths=0.8)
    ax.contour(x, y, f, levels=[8], colors=c.ink, linewidths=1.4)
    arrow(ax, (1, 2), (2, 3), c.green, 2)
    dot(ax, 1, 2, c.ink)
    note(ax, r"$\nabla f = (4, 4)$", (2, 3), (6, 7), color=c.green, ha="left")
    note(ax, "$(1, 2)$", (1, 2), (-9, 1), ha="right")
    note(ax, "$f = 8$", (3.4, 8 / (3.4**2 + 3)), (5, 0), ha="left")
    ax.set(xlim=(-1.6, 3.4), ylim=(0, 4.4), aspect="equal")
    ax.set_xticks([-1, 0, 1, 2, 3])
    ax.set_yticks([0, 1, 2, 3, 4])
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    return fig


# ---------- probability and statistics ----------


@figure("13-probability-statistics", "standard-normal")
def standard_normal(c):
    fig, ax = canvas(3.1)
    z = np.linspace(-4, 4, 400)
    density = np.exp(-(z**2) / 2) / math.sqrt(2 * math.pi)
    for limit, color, alpha in ((3, c.gold, 0.3), (1, c.green, 0.35)):
        inside = np.abs(z) <= limit
        ax.fill_between(z[inside], density[inside], color=tint(color, alpha), lw=0)
    ax.plot(z, density, color=c.ink)
    note(ax, "68%", (0, 0.17))
    note(ax, "within 1", (0, 0.12), size=10)
    ax.annotate(
        "99.7% within 3",
        (2.1, 0.03),
        xytext=(2.0, 0.24),
        ha="left",
        arrowprops={"arrowstyle": "-", "color": c.muted, "lw": 0.8},
    )
    ax.set(xlim=(-4, 4), ylim=(0, 0.43))
    ax.set_xticks(range(-3, 4))
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_xlabel("$z$")
    ax.set_ylabel("density")
    return fig


@figure("13-probability-statistics", "inverse-cdf")
def inverse_cdf(c):
    fig, ax = canvas(2.1)
    edges = [0, 0.1, 0.3, 0.6, 1.0]
    for i in range(4):
        face = tint(c.green, 0.28 if i % 2 == 0 else 0.1)
        width = edges[i + 1] - edges[i]
        ax.add_patch(Rectangle((edges[i], 0), width, 1, fc=face, ec=c.green, lw=0.9))
        note(ax, f"id {i}", ((edges[i] + edges[i + 1]) / 2, 0.5))
    for k, u in enumerate([0.05, 0.10, 0.25, 0.35, 0.99]):
        rise = 1.75 if k % 2 else 1.3
        ax.plot([u, u], [1.0, rise - 0.12], color=c.ink, lw=0.8, clip_on=False)
        ax.plot([u], [1.03], "v", ms=5, color=c.gold, mec=c.ink, mew=0.6, clip_on=False)
        note(ax, f"{u:.2f}", (u, rise), (0, 4))
    note(ax, "uniform draws $u$", (0.67, 1.52))
    ax.set(xlim=(-0.01, 1.02), ylim=(0, 2.05))
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.set_xticks(edges, ["0", "0.1", "0.3", "0.6", "1.0"])
    ax.set_xlabel("running sums $F_i$")
    return fig


@figure("13-probability-statistics", "roc-staircase")
def roc_staircase(c):
    fig, ax = canvas(4.1, 4.5)
    fpr = [0, 0, 0.5, 0.5, 0.5, 1]
    tpr = [0, 1 / 3, 1 / 3, 2 / 3, 1, 1]
    ax.fill_between(fpr, tpr, color=tint(c.green, 0.2), lw=0)
    ax.plot([0, 1], [0, 1], color=c.muted, lw=0.8, ls=(0, (3, 3)))
    ax.plot(fpr, tpr, color=c.green, lw=2, clip_on=False)
    labels = ["", "0.9", "0.7", "0.6", "0.4", "0.3"]
    offsets = [(0, 0), (9, -9), (9, -9), (9, 0), (-9, -10), (0, 10)]
    for x, y, label, offset in zip(fpr, tpr, labels, offsets):
        dot(ax, x, y, c.ink, 4.5)
        ha = "left" if offset[0] > 0 else "right" if offset[0] < 0 else "center"
        if label:
            note(ax, label, (x, y), offset, ha=ha)
    note(ax, "AUC $= 2/3$", (0.75, 0.38))
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal")
    ax.set_xticks([0, 0.5, 1], ["0", "1/2", "1"])
    ax.set_yticks([0, 1 / 3, 2 / 3, 1], ["0", "1/3", "2/3", "1"])
    ax.set_xlabel("FPR")
    ax.set_ylabel("TPR")
    return fig


def cells(ax, squares, **style):
    """Draw many unit squares as one path, to keep the SVG small."""
    verts, codes = [], []
    side = 0.78
    for col, row in squares:
        x, y = col, -row
        verts += [(x, y), (x + side, y), (x + side, y - side), (x, y - side), (x, y)]
        codes += [MplPath.MOVETO, *[MplPath.LINETO] * 3, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), **style))


@figure("13-probability-statistics", "spam-base-rate")
def spam_base_rate(c):
    fig, ax = canvas(3.5)
    bare(ax)
    rows = range(20)
    spam = [(col, row) for col in range(5) for row in rows]
    good = [(col + 6, row) for col in range(45) for row in rows]
    groups = [
        ("80 spam, flagged", [s for s in spam if s[1] < 16], c.green, c.green),
        ("20 spam, missed", [s for s in spam if s[1] >= 16], "none", c.green),
        ("18 good, flagged", good[:18], c.gold, c.gold),
        ("882 good, passed", good[18:], c.rule, c.rule),
    ]
    for _, squares, face, edge in groups:
        cells(ax, squares, lw=0.7, fc=face, ec=edge)
    ax.text(2.4, 1.3, "100 spam", ha="center", va="bottom")
    ax.text(28.4, 1.3, "900 good", ha="center", va="bottom")
    for k, (label, _, face, edge) in enumerate(groups):
        x, y = (0, 26)[k % 2], -22.2 - 2.3 * (k // 2)
        cells(ax, [(x, -y)], lw=0.7, fc=face, ec=edge)
        ax.text(x + 1.5, y - 0.45, label, ha="left", va="center")
    ax.set(xlim=(-0.3, 51.1), ylim=(-26.3, 3.6), aspect="equal")
    return fig


# ---------- numerical methods ----------


@figure("15-numerical-methods-and-floating-point", "float-spacing")
def float_spacing(c):
    fig, ax = canvas(1.8)
    values = [1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8]
    ax.plot([1, 8], [0, 0], color=c.muted, lw=0.8)
    for v in values:
        power = v in (1, 2, 4, 8)
        ax.plot(
            [v, v], [0, 0.5 if power else 0.28], color=c.ink, lw=1.4 if power else 0.9
        )
        dot(ax, v, 0, c.green, 4.5 if power else 3.5)
    for lo, hi, ulp in ((1, 2, "ulp 1/4"), (2, 4, "ulp 1/2"), (4, 8, "ulp 1")):
        ax.plot([lo + 0.06, hi - 0.06], [0.75, 0.75], color=c.gold, lw=1.6)
        note(ax, ulp, ((lo + hi) / 2, 0.75), (0, 9))
    ax.set(xlim=(0.8, 8.2), ylim=(-0.08, 1.25))
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(axis="x", length=0)
    ax.set_xticks([1, 2, 3, 4, 5, 6, 7, 8])
    return fig


# ---------- optimization ----------


@figure("16-optimization", "gradient-descent-valley")
def gradient_descent_valley(c):
    fig, axes = canvas(4.3, nrows=2, sharex=True)
    x1, x2 = np.meshgrid(np.linspace(-0.6, 13.5, 400), np.linspace(-2.4, 2.4, 200))
    f = 0.5 * (x1**2 + 10 * x2**2)
    stable = np.array([(10 * 0.9**t, 1.0 if t == 0 else 0.0) for t in range(7)])
    unstable = np.array([(10 * 0.79**t, (-1.1) ** t) for t in range(7)])
    runs = (
        (stable, c.green, r"$\eta = 0.1$"),
        (unstable, c.gold, r"$\eta = 0.21$"),
    )
    for ax, (path, color, label) in zip(axes, runs):
        levels = [2, 8, 18, 32, 55]
        ax.contour(x1, x2, f, levels=levels, colors=c.muted, linewidths=0.8)
        ax.plot(path[:, 0], path[:, 1], "o-", color=color, lw=1.8, ms=4)
        dot(ax, 10, 1, c.ink, 5.5)
        note(ax, label, (13.4, 1.95), ha="right")
        ax.set(xlim=(-0.6, 13.5), ylim=(-2.4, 2.4), aspect="equal")
        ax.set_yticks([-2, 0, 2])
        ax.set_ylabel("$x_2$")
    note(axes[0], "$x_0 = (10, 1)$", (10, 1), (9, -1), ha="left")
    axes[1].set_xticks([0, 2, 4, 6, 8, 10])
    axes[1].set_xlabel("$x_1$")
    return fig


@figure("16-optimization", "cosine-schedule")
def cosine_schedule(c):
    fig, ax = canvas(3.3)

    def rate(t):
        if t < 2:
            return t / 2
        if t > 6:
            return 0.1
        return 0.1 + 0.9 * (1 + math.cos(math.pi * (t - 2) / 4)) / 2

    t = np.linspace(0, 7, 300)
    ax.axhline(0.1, color=c.rule, lw=0.8)
    guide(ax, [2, 2], [0, 1.12], c)
    guide(ax, [6, 6], [0, 1.12], c)
    ax.plot(t, [rate(v) for v in t], color=c.green, lw=1.8)
    for step in range(8):
        dot(ax, step, rate(step), c.ink, 4.5)
    note(ax, "0.5", (1, 0.5), (-8, 4), ha="right")
    for step, label in ((3, "0.868"), (4, "0.55"), (5, "0.232")):
        note(ax, label, (step, rate(step)), (8, 4), ha="left")
    note(ax, "$W = 2$", (2, 1.12), (0, 7))
    note(ax, "$T = 6$", (6, 1.12), (0, 7))
    note(ax, "warmup", (0.75, 0.84), color=c.muted)
    note(ax, "cosine decay", (4.9, 0.84), color=c.muted)
    ax.set(xlim=(-0.3, 7.4), ylim=(0, 1.22))
    ax.set_xticks(range(8))
    ax.set_yticks([0, 0.1, 0.5, 1])
    ax.set_xlabel("step, $t$")
    ax.set_ylabel(r"rate, $\eta(t)$")
    return fig


# ---------- rendering ----------


def load_fonts(folder: Path) -> str:
    files = sorted(folder.glob("InstrumentSans*.ttf"))
    if not files:
        sys.exit(
            f"No InstrumentSans*.ttf in {folder}. See the top of this file for "
            "the download commands."
        )
    for file in files:
        font_manager.fontManager.addfont(str(file))
    found = font_manager.findfont(FAMILY, fallback_to_default=False)
    italic = font_manager.findfont(f"{FAMILY}:italic", fallback_to_default=False)
    for file in (found, italic):
        if Path(file).resolve().parent != folder.resolve():
            sys.exit(f"{FAMILY} resolved to {file}, not to a file in {folder}")
    if "Italic" not in Path(italic).name:
        sys.exit(f"No italic {FAMILY} in {folder}; mathtext variables need it")
    return f"{found}\nfont: {italic}"


def style(c) -> dict:
    return {
        "font.family": [FAMILY],
        "font.size": 11,
        "mathtext.fontset": "custom",
        "mathtext.rm": FAMILY,
        "mathtext.it": f"{FAMILY}:italic",
        "mathtext.bf": FAMILY,
        "mathtext.bfit": f"{FAMILY}:italic",
        "mathtext.sf": FAMILY,
        "mathtext.tt": FAMILY,
        "mathtext.cal": FAMILY,
        "mathtext.fallback": "stixsans",
        "svg.fonttype": "path",
        "svg.hashsalt": "openlearn-mathematics",
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "savefig.facecolor": "none",
        "text.color": c.ink,
        "axes.edgecolor": c.muted,
        "axes.labelcolor": c.muted,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10.5,
        "xtick.color": c.muted,
        "ytick.color": c.muted,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.dash_capstyle": "butt",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--fonts",
        type=Path,
        default=os.environ.get("OPENLEARN_FIGURE_FONTS"),
        help="folder with the Instrument Sans TTF files (or OPENLEARN_FIGURE_FONTS)",
    )
    parser.add_argument("--only", action="append", help="draw only this figure name")
    parser.add_argument("--out", type=Path, default=BOOK, help="book folder to write")
    args = parser.parse_args()
    if not args.fonts:
        parser.error("pass --fonts DIR; see the top of this file")
    warnings.simplefilter("error")
    print(f"font: {load_fonts(Path(args.fonts))}")
    names = [name for _, name, _ in FIGURES]
    if len(set(names)) != len(names):
        sys.exit("figure names must be unique")
    for unknown in set(args.only or []) - set(names):
        sys.exit(f"unknown figure: {unknown}")
    count = 0
    for folder, name, draw in FIGURES:
        if args.only and name not in args.only:
            continue
        target = args.out / folder / "figures"
        target.mkdir(parents=True, exist_ok=True)
        for theme, palette in PALETTES.items():
            suffix = "-dark" if theme == "dark" else ""
            with plt.rc_context(style(palette)):
                fig = draw(palette)
                fig.savefig(
                    target / f"{name}{suffix}.svg",
                    format="svg",
                    transparent=True,
                    metadata={"Date": None},
                )
                plt.close(fig)
        count += 1
    print(f"drew {count} figures, light and dark")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
