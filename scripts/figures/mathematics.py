#!/usr/bin/env python3
"""Draw the teaching figures of the Mathematics book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/mathematics.py \
        --fonts /tmp/instrument-sans

Instrument Sans has no Greek letters or mathematical operators. Labels that
need them use mathtext, which takes those glyphs from STIX Sans.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MplPath

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/mathematics", salt="openlearn-mathematics")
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


def signed(value) -> str:
    """A number as text, with a true minus sign."""
    text = value if isinstance(value, str) else f"{value:g}"
    return text.replace("-", "\N{MINUS SIGN}")


def strip(ax):
    """Hide the axes frame but keep the data limits."""
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])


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


@figure("06-precalculus", "small-root-cancellation")
def small_root_cancellation(c):
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    fig, ax = canvas(3.4)
    bs = np.logspace(1, 9, 81)
    textbook, stable = [], []
    for b in bs:
        exact = 2 / (Decimal(b) + (Decimal(b) ** 2 - 4).sqrt())
        root = float(b)
        naive = (root - math.sqrt(root * root - 4)) / 2
        q = (root + math.sqrt(root * root - 4)) / 2
        for out, value in ((textbook, naive), (stable, 1 / q)):
            error = abs((Decimal(value) - exact) / exact)
            out.append(max(float(error), 1e-17))
    ax.axhline(2.0**-53, color=c.rule, lw=0.8)
    ax.plot(bs, textbook, color=c.gold, lw=1.6)
    ax.plot(bs, stable, color=c.green, lw=1.6)
    dot(ax, 1e8, textbook[70], c.ink)
    note(ax, "$b = 10^8$: 25% wrong", (1e8, textbook[70]), (-8, 4), ha="right")
    note(ax, "textbook $(-b + \\sqrt{D})/2a$", (16, 1e-4), ha="left")
    note(ax, "stable $c/q$", (1e7, 1e-13), color=c.green)
    note(ax, "$u$", (1.3e9, 2.0**-53), (4, 0), color=c.muted, ha="left")
    ax.set(xscale="log", yscale="log", xlim=(10, 1e9), ylim=(3e-18, 3))
    ax.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9])
    ax.set_yticks([1e-16, 1e-12, 1e-8, 1e-4, 1])
    ax.minorticks_off()
    ax.set_xlabel("$b$ in $x^2 - bx + 1$")
    ax.set_ylabel("relative error, small root")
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


def grid(ax, c, origin, rows, lit=(), color=None):
    """Draw a matrix as a grid of cells; `lit` lists highlighted (row, col)."""
    x0, y0 = origin
    color = color or c.green
    for i, row in enumerate(rows):
        for j, value in enumerate(row):
            on = (i, j) in lit
            face = tint(color, 0.28) if on else "none"
            edge = color if on else c.muted
            xy = (x0 + j, y0 - i - 1)
            ax.add_patch(Rectangle(xy, 1, 1, fc=face, ec=edge, lw=1.3 if on else 0.8))
            text = (
                str(value) if isinstance(value, int) and value >= 0 else signed(value)
            )
            ax.text(x0 + j + 0.5, y0 - i - 0.5, text, ha="center", va="center")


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


@figure("09-linear-algebra", "lu-elimination")
def lu_elimination(c):
    fig, ax = canvas(3.9)
    bare(ax)
    pa = [[4, -6, 0], [2, 1, 1], [-2, 7, 2]]
    after0 = [[4, -6, 0], [0, 4, 1], [0, 4, 2]]
    u = [[4, -6, 0], [0, 4, 1], [0, 0, 1]]
    grid(ax, c, (0, 3), pa, {(0, 0)}, c.gold)
    grid(ax, c, (5.5, 3), after0, {(1, 0), (2, 0)})
    ax.add_patch(Rectangle((6.5, 1), 1, 1, fc="none", ec=c.gold, lw=1.6))
    grid(ax, c, (11, 3), u, {(2, 1)})
    lower = [[1, 0, 0], ["0.5", 1, 0], ["-0.5", 1, 1]]
    grid(ax, c, (5.5, -1.2), lower, {(1, 0), (2, 0), (2, 1)})
    for x, text in ((1.5, "$PA$"), (7, "after column 0"), (12.5, "$U$")):
        ax.text(x, 3.35, text, ha="center", va="bottom", color=c.muted)
    ax.text(5.1, -2.7, "$L$", ha="right", va="center", color=c.muted)
    arrow(ax, (3.2, 1.5), (5.3, 1.5), c.ink, 1.2)
    arrow(ax, (8.7, 1.5), (10.8, 1.5), c.ink, 1.2)
    note(ax, r"$\ell = 0.5$", (4.25, 1.5), (0, 19), size=10)
    note(ax, r"$\ell = -0.5$", (4.25, 1.5), (0, 8), size=10)
    note(ax, r"$\ell = 1$", (9.75, 1.5), (0, 8), size=10)
    ax.text(
        9,
        -2.7,
        "each multiplier sits\nwhere it was used",
        ha="left",
        va="center",
        color=c.green,
    )
    ax.text(
        1.5,
        -0.35,
        "rows 0 and 1\nswapped",
        ha="center",
        va="center",
        color=c.muted,
        size=10,
    )
    ax.set(xlim=(-0.1, 14.1), ylim=(-4.4, 4.0), aspect="equal")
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


@figure("10-calculus-3", "jacobian-linear-map")
def jacobian_linear_map(c):
    fig, (left, right) = canvas(3.4, ncols=2, gridspec_kw={"width_ratios": [1, 1.5]})

    def f(x, y):
        return x**2 * y, 5 * x + np.sin(y)

    h = 0.5
    side = np.linspace(0, h, 50)
    zero, full = np.zeros_like(side), np.full_like(side, h)
    edge_x = 1 + np.concatenate([side, full, side[::-1], zero])
    edge_y = 2 + np.concatenate([zero, side, full, side[::-1]])
    left.fill(edge_x, edge_y, fc=tint(c.green, 0.18), ec=c.green, lw=1.2)
    arrow(left, (1, 2), (1 + h, 2), c.ink, 1.4)
    arrow(left, (1, 2), (1, 2 + h), c.gold, 1.6)
    dot(left, 1, 2, c.ink)
    note(left, "$(1, 2)$", (1, 2), (-6, -9), ha="right")
    note(left, "$0.5\\,e_1$", (1 + h, 2), (0, -11), ha="right")
    note(left, "$0.5\\,e_2$", (1, 2 + h), (6, -8), ha="left")
    left.set(xlim=(0.8, 1.6), ylim=(1.8, 2.6), aspect="equal")
    left.set_xticks([1, 1.5])
    left.set_yticks([2, 2.5])
    left.set_xlabel("$x$")
    left.set_ylabel("$y$")

    u, v = f(edge_x, edge_y)
    right.fill(u, v, fc=tint(c.green, 0.18), ec=c.green, lw=1.2)
    j = np.array([[4.0, 1.0], [5.0, math.cos(2)]])
    p = np.array(f(1.0, 2.0))
    corners = np.array(
        [p, p + h * j[:, 0], p + h * (j[:, 0] + j[:, 1]), p + h * j[:, 1], p]
    )
    right.plot(corners[:, 0], corners[:, 1], color=c.ink, lw=1, ls=(0, (4, 3)))
    arrow(right, tuple(p), tuple(p + h * j[:, 0]), c.ink, 1.4)
    arrow(right, tuple(p), tuple(p + h * j[:, 1]), c.gold, 1.6)
    dot(right, *p, c.ink)
    note(right, "$0.5\\,(4, 5)$", tuple(p + h * j[:, 0]), (-6, 4), ha="right")
    note(right, "$0.5\\,(1, -0.42)$", tuple(p + h * j[:, 1]), (4, -12), ha="left")
    note(right, "$f(1, 2)$", tuple(p), (-4, 10), ha="right")
    right.set(xlim=(1.0, 6.0), ylim=(5.4, 8.9), aspect="equal")
    right.set_xticks([2, 4, 6])
    right.set_yticks([6, 7, 8])
    right.set_xlabel("$x^2 y$")
    right.set_ylabel("$5x + \\sin y$")
    return fig


# ---------- discrete math ----------


def stacked_bar(ax, c, parts, total):
    """One horizontal bar split into parts. Each part is (name, value, place):
    place is "in" for a label inside, or an x offset in points for a label
    below the bar."""
    left = 0
    for k, (name, value, place) in enumerate(parts):
        face = tint(c.green, 0.3 if k % 2 == 0 else 0.1)
        ax.barh(0, value, left=left, height=0.62, color=face, ec=c.green, lw=1)
        middle = left + value / 2
        if place == "in":
            ax.text(middle, 0.07, name, ha="center", va="bottom", size=10)
            ax.text(middle, -0.05, f"{value}", ha="center", va="top", size=10)
        else:
            ax.text(middle, 0, f"{value}", ha="center", va="center", size=10)
            ax.plot([middle, middle], [-0.31, -0.45], color=c.muted, lw=0.8)
            note(ax, name, (middle, -0.45), (place, -7), ha="center", size=10)
        left += value
    strip(ax)
    ax.set(xlim=(0, total), ylim=(-0.85, 0.55))


@figure("11-discrete-math-1", "tiny-model-counts")
def tiny_model_counts(c):
    fig, (top, bottom) = canvas(3.0, nrows=2)
    params = [
        ("embedding", 40, 8),
        ("attention", 96, "in"),
        ("MLP", 144, "in"),
        ("norms", 20, -10),
        ("head", 40, 8),
    ]
    memory = [
        ("weights", 1360, "in"),
        ("grads", 1360, "in"),
        ("AdamW", 2720, "in"),
        ("activations", 1512, "in"),
    ]
    stacked_bar(top, c, params, 340)
    stacked_bar(bottom, c, memory, 6952)
    top.text(0, 0.42, "parameters: 340", ha="left", va="bottom", color=c.muted)
    bottom.text(0, 0.42, "training bytes: 6952", ha="left", va="bottom", color=c.muted)
    return fig


@figure("11-discrete-math-1", "gpt2-byte-map")
def gpt2_byte_map(c):
    fig, ax = canvas(2.6)
    strip(ax)
    ax.plot([0, 256], [0, 0], color=c.muted, lw=0.8)
    ax.plot([0, 324], [1, 1], color=c.muted, lw=0.8)
    for lo, hi in ((0x21, 0x7F), (0xA1, 0xAD), (0xAE, 0x100)):
        shape = [(lo, 0), (hi, 0), (hi, 1), (lo, 1)]
        ax.add_patch(Polygon(shape, fc=tint(c.green, 0.25), ec=c.green, lw=0.8))
    for lo, hi, to in ((0, 0x21, 256), (0x7F, 0xA1, 289), (0xAD, 0xAE, 323)):
        top = to + hi - lo
        shape = [(lo, 0), (hi, 0), (top, 1), (to, 1)]
        ax.add_patch(Polygon(shape, fc=tint(c.gold, 0.45), ec=c.gold, lw=0.8))
    ax.plot([0x20 + 0.5, 0x120 + 0.5], [0, 1], color=c.ink, lw=1.2)
    note(ax, "space", (0x20 + 0.5, 0), (0, -10), size=10)
    note(ax, "Ġ", (0x120 + 0.5, 1), (0, 9), size=10)
    for x, label in ((0x7F, "0x7F"), (0xAD, "0xAD"), (0x100, "0xFF")):
        note(ax, label, (x, 0), (0, -10), color=c.muted, size=10)
    note(ax, "bytes", (262, 0), (0, 0), color=c.muted, ha="left")
    note(ax, "characters", (330, 1), (0, 0), color=c.muted, ha="left")
    note(ax, "68 moved to\nU+0100 to\nU+0143", (330, 0.45), (0, 0), ha="left", size=10)
    note(ax, "188 kept", (80, 0.5), color=c.green)
    ax.set(xlim=(-2, 395), ylim=(-0.3, 1.3))
    return fig


@figure("12-discrete-math-2", "trie-walk")
def trie_walk(c):
    fig, ax = canvas(2.7)
    bare(ax)
    rows = {
        1.7: ("able", {1: 5, 4: 4}),
        0.0: ("unbeliev", {2: 1, 4: 2, 8: 3}),
    }
    box = 0.62
    ax.text(0, 0.85, "root", ha="center", va="center", color=c.muted, size=10)
    for y, (word, values) in rows.items():
        ax.plot([0.42, 1 - box / 2], [0.85, y], color=c.muted, lw=0.9)
        for depth, char in enumerate(word, start=1):
            value = values.get(depth)
            best = y == 0 and depth == 8
            if best:
                face, edge = c.gold, c.gold
            elif value is not None:
                face, edge = c.green, c.green
            elif y == 0:
                face, edge = tint(c.green, 0.15), c.green
            else:
                face, edge = "none", c.muted
            ax.add_patch(
                Rectangle(
                    (depth - box / 2, y - box / 2), box, box, fc=face, ec=edge, lw=1
                )
            )
            on_green = value is not None and not best
            ax.text(
                depth,
                y,
                char,
                ha="center",
                va="center",
                color=c.paper if on_green else c.ink,
            )
            if value is not None:
                ax.text(
                    depth,
                    y - 0.45,
                    f"{word[:depth]} → {value}",
                    ha="center",
                    va="top",
                    size=10,
                )
            if depth < len(word):
                ax.plot(
                    [depth + box / 2, depth + 1 - box / 2],
                    [y, y],
                    color=c.muted,
                    lw=0.9,
                )
    note(ax, "no edge 'a': stop", (8, 0), (0, 16), size=10)
    ax.set(xlim=(-0.45, 9.0), ylim=(-0.95, 2.15), aspect="equal")
    return fig


@figure("12-discrete-math-2", "modulo-bias")
def modulo_bias(c):
    fig, axes = canvas(3.0, ncols=2)
    for ax, reject in zip(axes, (False, True)):
        strip(ax)
        for k in range(4):
            dropped = reject and k == 0
            face = "none" if dropped else tint(c.green if k < 3 else c.gold, 0.32)
            edge = c.muted if dropped else (c.green if k < 3 else c.gold)
            ax.add_patch(
                Rectangle(
                    (k, 1.6),
                    1,
                    0.5,
                    fc=face,
                    ec=edge,
                    lw=1,
                    ls="--" if dropped else "-",
                )
            )
            if not dropped:
                target = k % 3
                shape = [
                    (k + 0.1, 1.6),
                    (k + 0.9, 1.6),
                    (target + 0.9, 0.9),
                    (target + 0.1, 0.9),
                ]
                ax.add_patch(Polygon(shape, fc=tint(edge, 0.2), ec="none"))
        probs = ["1/3"] * 3 if reject else ["1/2", "1/4", "1/4"]
        for k, prob in enumerate(probs):
            ax.add_patch(Rectangle((k, 0.4), 1, 0.5, fc="none", ec=c.ink, lw=1))
            ax.text(k + 0.5, 0.65, prob, ha="center", va="center")
        ax.text(
            0,
            2.25,
            "$r$, in units of $2^{30}$",
            ha="left",
            va="bottom",
            color=c.muted,
            size=10,
        )
        ax.text(0, 0.3, "$r$ mod $n$", ha="left", va="top", color=c.muted, size=10)
        if reject:
            ax.text(
                0.5, 1.4, "reject", ha="center", va="center", color=c.muted, size=10
            )
        ax.set(xlim=(-0.05, 4.05), ylim=(-0.1, 2.6))
    note(axes[0], "plain remainder", (2, -0.1), (0, 0))
    note(axes[1], "reject $r < t$ first", (2, -0.1), (0, 0))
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


@figure("13-probability-statistics", "smoothing-estimates")
def smoothing_estimates(c):
    fig, ax = canvas(3.2)
    words = ["a", "b", "c", "d", "e"]
    estimates = [
        ("MLE", [1 / 2, 1 / 3, 1 / 6, 0, 0], c.muted),
        (r"Laplace, $\alpha = 1$", [4 / 11, 3 / 11, 2 / 11, 1 / 11, 1 / 11], c.green),
        ("absolute, $d = 1/2$", [7 / 15, 3 / 10, 2 / 15, 1 / 20, 1 / 20], c.gold),
    ]
    x = np.arange(5)
    for k, (name, values, color) in enumerate(estimates):
        ax.bar(x + (k - 1) * 0.26, values, width=0.24, color=color, label=name)
    for i in (3, 4):
        note(ax, "0", (i - 0.26, 0), (0, 6), color=c.muted, size=10)
    ax.legend(frameon=False, loc="upper right", fontsize=10, handlelength=1.2)
    ax.set_xticks(x, ["a: 3", "b: 2", "c: 1", "d: 0", "e: unseen"])
    ax.tick_params(axis="x", length=0)
    ax.set(xlim=(-0.6, 4.6), ylim=(0, 0.55))
    ax.set_yticks([0, 0.25, 0.5])
    ax.set_xlabel("word: count")
    ax.set_ylabel("estimated probability")
    return fig


@figure("13-probability-statistics", "variance-through-depth")
def variance_through_depth(c):
    fig, ax = canvas(3.3)
    layers = np.arange(1, 21)
    runs = (
        ("$\\sigma^2 = 4/n$, too large by 2", 2.0, c.muted, (2, 2.0**14)),
        ("Kaiming, $\\sigma^2 = 2/n$", 1.0, c.green, (9, 2.0**-4)),
        ("Xavier, $\\sigma^2 = 1/n$", 0.5, c.gold, (2, 2.0**-14)),
    )
    for name, factor, color, where in runs:
        values = factor ** (layers - 1.0)
        ax.plot(layers, values, "o-", color=color, ms=3.5, lw=1.6)
        exponent = round(math.log2(values[-1]))
        end = "1" if exponent == 0 else f"$2^{{{exponent}}}$".replace("-", "-")
        note(ax, end, (20, values[-1]), (5, 0), ha="left")
        note(ax, name, where, ha="left", color=color, size=10)
    ax.set(yscale="log", xlim=(0.5, 23), ylim=(2.0**-22, 2.0**22))
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_yticks(
        [2.0**-16, 2.0**-8, 1, 2.0**8, 2.0**16],
        ["$2^{-16}$", "$2^{-8}$", "1", "$2^{8}$", "$2^{16}$"],
    )
    ax.minorticks_off()
    ax.set_xlabel("ReLU layer")
    ax.set_ylabel("mean square of the signal")
    return fig


def t_cdf(t: float, nu: int) -> float:
    """Student's t CDF for integer nu, from the closed forms in the lesson."""
    theta = math.atan(abs(t) / math.sqrt(nu))
    cos2 = math.cos(theta) ** 2
    if nu % 2 == 0:
        term, total = 1.0, 1.0
        for k in range(1, (nu - 2) // 2 + 1):
            term *= (2 * k - 1) / (2 * k) * cos2
            total += term
        a = math.sin(theta) * total
    else:
        term, total = math.cos(theta), 0.0
        if nu > 1:
            total = term
            for k in range(1, (nu - 3) // 2 + 1):
                term *= (2 * k) / (2 * k + 1) * cos2
                total += term
        a = 2 / math.pi * (theta + math.sin(theta) * total)
    return 0.5 + 0.5 * math.copysign(a, t)


def t_quantile(p: float, nu: int) -> float:
    low, high = 0.0, 1.0
    while t_cdf(high, nu) < p:
        high *= 2
    for _ in range(200):
        mid = (low + high) / 2
        if t_cdf(mid, nu) < p:
            low = mid
        else:
            high = mid
    return high


@figure("13-probability-statistics", "t-interval-width")
def t_interval_width(c):
    fig, (top, bottom) = canvas(4.4, nrows=2, gridspec_kw={"height_ratios": [1, 2.2]})
    data = [2, 4, 4, 5, 7, 8]
    strip(top)
    top.plot([0, 10], [0, 0], color=c.muted, lw=0.8)
    for value, count in ((2, 1), (4, 2), (5, 1), (7, 1), (8, 1)):
        for k in range(count):
            dot(top, value, 0.32 * k, c.ink, 5)
    top.plot(
        [2.700802, 7.299198], [-0.75, -0.75], color=c.green, lw=3, solid_capstyle="butt"
    )
    top.plot(
        [3.246955, 6.753045], [-1.35, -1.35], color=c.muted, lw=3, solid_capstyle="butt"
    )
    top.plot([5, 5], [-1.6, 0.6], color=c.ink, lw=0.8, ls=(0, (3, 3)))
    for value in (2, 4, 7, 8):
        note(top, f"{value}", (value, 0), (0, -9), color=c.muted, size=10)
    note(
        top,
        "$t_5$: [2.70, 7.30]",
        (7.3, -0.75),
        (6, 0),
        ha="left",
        color=c.green,
        size=10,
    )
    note(
        top,
        "normal: [3.25, 6.75]",
        (6.75, -1.35),
        (6, 0),
        ha="left",
        color=c.muted,
        size=10,
    )
    note(top, "mean 5", (5, 0.6), (0, 7), size=10)
    top.set(xlim=(0, 10.5), ylim=(-1.7, 1.1))

    s = 2.19089
    n = np.arange(2, 41)
    z = 1.959964
    t_half = [t_quantile(0.975, int(k) - 1) * s / math.sqrt(k) for k in n]
    bottom.plot(n, z * s / np.sqrt(n), color=c.muted, lw=1.6)
    bottom.plot(n, t_half, color=c.green, lw=1.8)
    dot(bottom, 6, 2.299198, c.green)
    dot(bottom, 6, z * s / math.sqrt(6), c.muted)
    note(bottom, "2.30", (6, 2.299198), (7, 3), ha="left", color=c.green)
    note(bottom, "1.75", (6, z * s / math.sqrt(6)), (-7, -8), ha="right", color=c.muted)
    note(
        bottom, "$t_{n-1}$ quantile", (16, t_half[14]), (4, 9), ha="left", color=c.green
    )
    note(bottom, "normal 1.96", (28, z * s / math.sqrt(28)), (0, -12), color=c.muted)
    bottom.set(xlim=(2, 40), ylim=(0, 4.2))
    bottom.set_xticks([2, 6, 10, 20, 30, 40])
    bottom.set_yticks([0, 1, 2, 3, 4])
    bottom.set_xlabel("sample size $n$, with $s = 2.19$")
    bottom.set_ylabel("half-width")
    return fig


@figure("13-probability-statistics", "mcnemar-null")
def mcnemar_null(c):
    fig, ax = canvas(3.1)
    k = np.arange(9)
    probs = np.array([math.comb(8, int(i)) for i in k]) / 256
    tail = (k <= 1) | (k >= 7)
    ax.bar(
        k[~tail], probs[~tail], width=0.7, color=tint(c.green, 0.35), ec=c.green, lw=0.9
    )
    ax.bar(k[tail], probs[tail], width=0.7, color=c.gold, ec=c.gold, lw=0.9)
    for i in k:
        note(ax, f"{math.comb(8, int(i))}", (i, probs[i]), (0, 7), size=10)
    note(ax, "observed\n$b_{01} = 1$", (1, probs[1] + 0.035), (0, 16), size=10)
    note(ax, "$p = 2 \\cdot 9/256 = 0.0703$", (6.2, 0.25), (0, 0), ha="center")
    ax.set(xlim=(-0.6, 8.6), ylim=(0, 0.33))
    ax.set_xticks(k)
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("$b_{01}$ out of 8 disagreements, under $H_0$")
    ax.set_ylabel("probability")
    return fig


@figure("13-probability-statistics", "accept-or-residual")
def accept_or_residual(c):
    fig, ax = canvas(3.2)
    p = np.array([1 / 2, 1 / 4, 1 / 4, 0])
    q = np.array([1 / 4, 1 / 2, 0, 1 / 4])
    kept = np.minimum(p, q)
    rest = np.maximum(0, p - q)
    x = np.arange(4)
    ax.bar(x - 0.17, kept, width=0.3, color=c.green, label="kept: min($p$, $q$)")
    ax.bar(
        x - 0.17, rest, width=0.3, bottom=kept, color=c.gold, label="from the residual"
    )
    ax.bar(x + 0.17, q, width=0.3, color="none", ec=c.ink, lw=1.1, label="draft $q$")
    for i in x:
        if p[i] > 0:
            note(
                ax,
                f"$p = {['1/2', '1/4', '1/4'][i]}$",
                (i - 0.17, p[i]),
                (0, 8),
                size=10,
            )
    note(ax, "$p = 0$", (3 - 0.17, 0), (0, 8), size=10)
    ax.legend(frameon=False, loc="upper right", fontsize=10, handlelength=1.2)
    ax.set(xlim=(-0.6, 3.6), ylim=(0, 0.72))
    ax.set_xticks(x, ["id 0", "id 1", "id 2", "id 3"])
    ax.set_yticks([0, 0.25, 0.5])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("probability")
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


# ---------- matrix calculus and autodiff ----------


@figure("14-matrix-calculus-and-autodiff", "matmul-gradients")
def matmul_gradients(c):
    fig, ax = canvas(3.3)
    bare(ax)
    grid(ax, c, (0, 5), [[1, 2], [3, 4]], {(0, 0), (0, 1)})
    grid(ax, c, (5, 5), [[1, 2], [0, 0]], {(0, 0), (0, 1)}, c.gold)
    grid(ax, c, (0, 1.6), [[1, 0], [2, 1]], {(0, 0), (1, 0)})
    grid(ax, c, (5, 1.6), [[1, 0], [2, 0]], {(0, 0), (1, 0)}, c.gold)
    grid(ax, c, (9.6, 5), [[1, 0], [0, 0]], {(0, 0)}, c.muted)
    for y, name, grad in (
        (4, "$A$", r"$\bar A = G B^\top$"),
        (0.6, "$B$", r"$\bar B = A^\top G$"),
    ):
        arrow(ax, (2.3, y), (4.7, y), c.ink, 1.1)
        ax.text(-0.25, y, name, ha="right", va="center", color=c.muted)
        ax.text(6, y + 1.35, grad, ha="center", va="bottom", color=c.muted)
    ax.text(10.6, 5.35, "$GB$: wrong", ha="center", va="bottom", color=c.muted)
    ax.text(
        10.6,
        2.3,
        "right shape,\nwrong values",
        ha="center",
        va="center",
        color=c.muted,
        size=10,
    )
    ax.text(
        0, 6.4, r"$L = Y_{11} = a_{11} b_{11} + a_{12} b_{21}$", ha="left", va="bottom"
    )
    ax.set(xlim=(-1.1, 12), ylim=(-0.6, 7.2), aspect="equal")
    return fig


@figure("14-matrix-calculus-and-autodiff", "checkpoint-schedules")
def checkpoint_schedules(c):
    fig, ax = canvas(3.3)
    bare(ax)
    schedules = [
        ([0], 6, 0),
        ([0, 1, 2, 3, 4, 5], 6, 5),
        ([0, 2, 4], 4, 4),
        ([0, 3, 5], 3, 5),
        ([0, 3], 4, 3),
    ]
    for row, (starts, peak, recomputed) in enumerate(schedules):
        y = -row * 1.3
        bounds = [*starts, 6]
        for k in range(len(starts)):
            lo, hi = bounds[k], bounds[k + 1]
            last = k == len(starts) - 1
            for layer in range(lo, hi):
                kept = last or layer == lo
                face = (
                    tint(c.green, 0.35)
                    if last
                    else (tint(c.muted, 0.35) if kept else "none")
                )
                edge = c.green if last else c.muted
                ax.add_patch(Rectangle((layer, y), 0.9, 0.9, fc=face, ec=edge, lw=0.9))
            ax.plot([lo - 0.05, hi - 0.15], [y - 0.15, y - 0.15], color=c.ink, lw=1.2)
        label = "[" + ", ".join(str(v) for v in starts) + "]"
        ax.text(-0.3, y + 0.45, label, ha="right", va="center", size=10)
        best = row in (3, 4)
        ax.text(
            6.4,
            y + 0.45,
            f"peak {peak}",
            ha="left",
            va="center",
            color=c.green if best else c.ink,
        )
        ax.text(
            8.6,
            y + 0.45,
            f"recompute {recomputed}",
            ha="left",
            va="center",
            color=c.muted,
        )
    ax.text(-0.3, 1.4, "starts", ha="right", va="center", color=c.muted, size=10)
    ax.text(0, 1.4, "layers 0 to 5", ha="left", va="center", color=c.muted, size=10)
    legend = (
        ("kept", tint(c.green, 0.35), c.green, -3.4),
        ("saved input", tint(c.muted, 0.35), c.muted, 0.6),
        ("rerun in backward", "none", c.muted, 5.6),
    )
    for name, face, edge, x in legend:
        ax.add_patch(Rectangle((x, -6.9), 0.6, 0.6, fc=face, ec=edge, lw=0.9))
        ax.text(x + 0.85, -6.6, name, ha="left", va="center", size=10)
    ax.set(xlim=(-3.6, 12), ylim=(-7.2, 1.8), aspect="equal")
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


@figure("15-numerical-methods-and-floating-point", "summation-error-bounds")
def summation_error_bounds(c):
    fig, ax = canvas(3.3)
    u = 2.0**-24
    n = np.logspace(1, 9, 200)
    ax.plot(n, (n - 1) * u, color=c.gold, lw=1.8)
    ax.plot(n, np.ceil(np.log2(n)) * u, color=c.ink, lw=1.6)
    ax.plot(n, np.full_like(n, 2 * u), color=c.green, lw=1.8)
    ax.axvline(1e7, color=c.rule, lw=0.8)
    dot(ax, 1e7, (1e7 - 1) * u, c.ink)
    dot(ax, 1e7, 24 * u, c.ink)
    note(ax, "0.6", (1e7, (1e7 - 1) * u), (-7, 3), ha="right")
    note(ax, "$24u$", (1e7, 24 * u), (-7, 7), ha="right")
    note(ax, "left to right: $(n - 1)\\,u$", (14, 1e-2), ha="left")
    note(ax, "pairwise: $\\lceil \\log_2 n \\rceil\\, u$", (30, 4e-6), ha="left")
    note(ax, "Kahan: $2u$", (30, 2 * u), (0, -12), ha="left", color=c.green)
    note(ax, "$n = 10^7$", (1e7, 30), (0, 0), color=c.muted, size=10)
    ax.set(xscale="log", yscale="log", xlim=(10, 1e9), ylim=(1e-8, 60))
    ax.set_xticks([1e1, 1e3, 1e5, 1e7, 1e9])
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1, 10])
    ax.minorticks_off()
    ax.set_xlabel("number of float32 terms, $n$")
    ax.set_ylabel("relative error bound")
    return fig


@figure("15-numerical-methods-and-floating-point", "nearly-parallel-lines")
def nearly_parallel_lines(c):
    fig, (top, bottom) = canvas(
        4.4, nrows=2, sharex=True, gridspec_kw={"height_ratios": [1, 1.5]}
    )
    x = np.array([-0.6, 1.6])
    lines = (
        ("$x + y = 2$", lambda t: 2 - t, c.muted),
        ("$b = (2, 2.0001)$", lambda t: (2.0001 - t) / 1.0001, c.ink),
        ("$b = (2, 2.0002)$", lambda t: (2.0002 - t) / 1.0001, c.green),
    )
    for _, f, color in lines:
        top.plot(x, f(x), color=color, lw=1.4)
    for ax, ys in ((top, (1, 2)), (bottom, (0, 0))):
        dot(ax, 1, ys[0], c.ink)
        dot(ax, 0, ys[1], c.green)
    note(top, "$(1, 1)$", (1, 1), (8, 4), ha="left")
    note(top, "$(0, 2)$", (0, 2), (8, 4), ha="left", color=c.green)
    note(
        top,
        "all three lines, true scale",
        (1.6, 2.5),
        ha="right",
        color=c.muted,
        size=10,
    )
    top.set(ylim=(0.2, 2.8))
    top.set_yticks([1, 2])
    top.set_ylabel("$y$")
    for name, f, color in lines:
        gap = (f(x) - (2 - x)) * 1e4
        bottom.plot(x, gap, color=color, lw=1.6)
    note(bottom, "$b = (2, 2.0001)$", (1.6, 0.6 / 1.0001), (-4, 9), ha="right")
    note(
        bottom,
        "$b = (2, 2.0002)$",
        (1.6, 1.6 / 1.0001),
        (-4, 9),
        ha="right",
        color=c.green,
    )
    note(bottom, "$x + y = 2$", (-0.6, 0), (4, -9), ha="left", color=c.muted)
    bottom.set(xlim=(-0.6, 1.6), ylim=(-1.8, 2))
    bottom.set_xticks([0, 1])
    bottom.set_yticks([-1, 0, 1])
    bottom.set_xlabel("$x$")
    bottom.set_ylabel("$10^4$ × height\nabove $x + y = 2$")
    return fig


@figure("15-numerical-methods-and-floating-point", "fp4-block-rounding")
def fp4_block_rounding(c):
    fig, ax = canvas(2.1)
    strip(ax)
    grid_values = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    ax.plot([-6.4, 6.4], [0, 0], color=c.muted, lw=0.8)
    for v in grid_values:
        for value in {v, -v}:
            ax.plot([value, value], [-0.12, 0.12], color=c.ink, lw=1)
            low = v in (0.5, 1.5)
            note(
                ax,
                signed(f"{value:g}"),
                (value, 0),
                (0, -27 if low else -13),
                color=c.muted,
                size=10,
            )
    block = [(0.3, 0.5), (-1.7, -1.5), (5.0, 4.0), (0.04, 0.0)]
    heights = [0.95, 0.95, 0.95, 1.7]
    for (value, rounded), height in zip(block, heights):
        dot(ax, value, height, c.gold, 6)
        note(ax, signed(f"{value:g}"), (value, height), (0, 9), size=10)
        arrow(ax, (value, height - 0.12), (rounded, 0.16), c.green, 1.2, head_size=8)
    note(ax, "tie: to 4, the even code", (5.0, 0.95), (0, 23), size=10, color=c.green)
    ax.set(xlim=(-6.6, 6.6), ylim=(-1.05, 2.4))
    return fig


@figure("15-numerical-methods-and-floating-point", "rsqrt-convergence")
def rsqrt_convergence(c):
    fig, (left, right) = canvas(3.2, ncols=2)
    y = np.linspace(0.4, 0.6, 200)
    left.plot(y, y, color=c.muted, lw=0.8, ls=(0, (3, 3)))
    left.plot(y, y * (1.5 - 2 * y**2), color=c.ink, lw=1.6)
    y0, y1 = 0.48310754, 0.49915358
    left.plot([y0, y0, y1], [0.4, y1, y1], color=c.green, lw=1.4)
    dot(left, y0, 0.4, c.gold)
    dot(left, 0.5, 0.5, c.ink)
    note(left, "$y_0$", (y0, 0.4), (-4, 8), ha="right")
    note(left, "$y_1$", (y1, y1), (7, -9), ha="left", color=c.green)
    note(left, "$g$ is flat\nat $r = 0.5$", (0.525, 0.43), ha="left", size=10)
    left.set(xlim=(0.4, 0.6), ylim=(0.4, 0.6), aspect="equal")
    left.set_xticks([0.4, 0.5, 0.6])
    left.set_yticks([0.4, 0.5, 0.6])
    left.set_xlabel("$y$")
    left.set_ylabel("$g(y) = y\\,(1.5 - 2y^2)$")
    errors = [0.0338, 1.69e-3, 4.35e-6, 2.8e-11]
    right.axhline(2.0**-24, color=c.rule, lw=0.8)
    right.plot(range(4), errors, "o-", color=c.green, ms=5)
    for step, error in enumerate(errors):
        label = f"{error:.3g}".replace("e-0", "e-").replace("e-", "e\N{MINUS SIGN}")
        note(right, label, (step, error), (7, 3), ha="left", size=10)
    note(
        right,
        "float32 rounding",
        (0, 2.0**-24),
        (0, -9),
        ha="left",
        color=c.muted,
        size=10,
    )
    right.set(yscale="log", xlim=(-0.3, 3.9), ylim=(1e-12, 1))
    right.set_xticks(range(4), ["guess", "1", "2", "3 (f64)"])
    right.set_yticks([1e-11, 1e-8, 1e-5, 1e-2])
    right.minorticks_off()
    right.set_xlabel("Newton step")
    right.set_ylabel("relative error")
    return fig


@figure("15-numerical-methods-and-floating-point", "expf-taylor-error")
def expf_taylor_error(c):
    fig, ax = canvas(3.2)
    half = math.log(2) / 2
    r = np.linspace(-half, half, 401)
    for degree, color in ((6, c.gold), (7, c.green)):
        tail = np.zeros_like(r)
        for j in range(degree + 1, degree + 12):
            tail += r**j / math.factorial(j)
        error = np.abs(tail) / np.exp(r)
        ax.plot(r, np.maximum(error, 1e-14), color=color, lw=1.8)
        note(ax, f"degree {degree}", (half, error[-1]), (6, 0), ha="left", color=color)
    ax.axhline(2.0**-24, color=c.ink, lw=0.9, ls=(0, (4, 3)))
    note(ax, "$u = 2^{-24}$", (0, 2.0**-24), (0, 8))
    ax.set(yscale="log", xlim=(-half, half), ylim=(1e-12, 1e-5))
    ax.set_xticks([-half, 0, half], ["$-\\ln 2/2$", "0", "$\\ln 2/2$"])
    ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6])
    ax.minorticks_off()
    ax.set_xlabel("reduced argument $r$")
    ax.set_ylabel("relative error of $p_n(r)$")
    fig.get_layout_engine().set(w_pad=0.2)
    return fig


@figure("15-numerical-methods-and-floating-point", "e4m3-rounding")
def e4m3_rounding(c):
    fig, ax = canvas(1.9)
    strip(ax)
    ax.plot([0.25, 0.5], [0, 0], color=c.muted, lw=0.8)
    for k in range(8, 17):
        value = k / 32
        lit = k == 10
        ax.plot(
            [value, value],
            [-0.15, 0.15],
            color=c.green if lit else c.ink,
            lw=1.8 if lit else 1,
        )
        note(
            ax, f"{k}", (value, 0), (0, -13), color=c.green if lit else c.muted, size=10
        )
    dot(ax, 0.3, 0.55, c.gold, 6)
    arrow(ax, (0.3, 0.45), (0.3125, 0.18), c.green, 1.2, head_size=8)
    note(ax, "0.3 = 9.6 steps", (0.3, 0.55), (8, 0), ha="left")
    note(
        ax,
        "rounds to 10: 0.3125, code 0x2A",
        (0.3125, 0),
        (0, -30),
        color=c.green,
        size=10,
    )
    note(
        ax,
        "steps of $2^{-5}$ = 0.03125 in $[0.25, 0.5)$",
        (0.5, 0.55),
        (0, 0),
        ha="right",
        color=c.muted,
        size=10,
    )
    ax.set(xlim=(0.24, 0.51), ylim=(-1.1, 0.85))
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


@figure("16-optimization", "momentum-trajectories")
def momentum_trajectories(c):
    fig, ax = canvas(3.3)
    steps = 30
    plain, heavy, nesterov = [1.0], [1.0], [1.0]
    v = w = 0.0
    for _ in range(steps):
        plain.append(plain[-1] - 0.1 * plain[-1])
        v = 0.9 * v + heavy[-1]
        heavy.append(heavy[-1] - 0.1 * v)
        g = nesterov[-1]
        w = 0.9 * w + g
        nesterov.append(nesterov[-1] - 0.1 * (g + 0.9 * w))
    t = np.arange(steps + 1)
    ax.axhline(0, color=c.rule, lw=0.8)
    ax.plot(
        t, plain, "o-", color=c.muted, ms=3, lw=1.4, label="plain: 0.9, 0.81, 0.729"
    )
    ax.plot(
        t, heavy, "o-", color=c.green, ms=3, lw=1.6, label="momentum: 0.9, 0.72, 0.486"
    )
    ax.plot(
        t, nesterov, "o-", color=c.gold, ms=3, lw=1.4, label="Nesterov: 0.81, 0.5751"
    )
    ax.legend(frameon=False, loc="upper right", fontsize=10, handlelength=1.6)
    ax.set(xlim=(-0.5, 30.5), ylim=(-0.75, 1.1))
    ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax.set_yticks([-0.5, 0, 0.5, 1])
    ax.set_xlabel("step, $t$")
    ax.set_ylabel("$x_t$")
    return fig


@figure("16-optimization", "adam-bias-correction")
def adam_bias_correction(c):
    fig, ax = canvas(3.2)
    t = np.logspace(0, 4, 300)
    ax.plot(t, 1 - 0.9**t, color=c.green, lw=1.8)
    ax.plot(t, 1 - 0.999**t, color=c.gold, lw=1.8)
    for step, value, color in (
        (1, 0.1, c.green),
        (2, 0.19, c.green),
        (1, 0.001, c.gold),
    ):
        dot(ax, step, value, color)
    note(ax, "0.1", (1, 0.1), (6, 2), ha="left", size=10)
    note(ax, "0.001", (1, 0.001), (6, 4), ha="left", size=10)
    note(
        ax,
        r"$1 - \beta_1^t$, $\beta_1 = 0.9$",
        (12, 1 - 0.9**12),
        (6, -10),
        ha="left",
        color=c.green,
    )
    note(
        ax,
        r"$1 - \beta_2^t$, $\beta_2 = 0.999$",
        (700, 1 - 0.999**700),
        (6, -4),
        ha="left",
    )
    ax.set(xscale="log", xlim=(1, 1e4), ylim=(0, 1.05))
    ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1000", "10000"])
    ax.set_yticks([0, 0.5, 1])
    ax.minorticks_off()
    ax.set_xlabel("step, $t$")
    ax.set_ylabel("correction divisor")
    return fig


# ---------- information theory ----------


@figure("17-information-theory", "cross-entropy-split")
def cross_entropy_split(c):
    fig, (left, right) = canvas(3.2, ncols=2, gridspec_kw={"width_ratios": [1.2, 1]})
    p = [0.5, 0.25, 0.25]
    q = [0.25, 0.25, 0.5]
    x = np.arange(3)
    left.bar(x - 0.18, p, width=0.34, color=c.green, label="$p$")
    left.bar(x + 0.18, q, width=0.34, color="none", ec=c.ink, lw=1.1, label="$q$")
    left.legend(
        frameon=False, loc="upper center", fontsize=10, handlelength=1.2, ncols=2
    )
    left.set(xlim=(-0.6, 2.6), ylim=(0, 0.7))
    left.set_xticks(x, ["1", "2", "3"])
    left.set_yticks([0, 0.25, 0.5])
    left.tick_params(axis="x", length=0)
    left.set_xlabel("outcome")
    left.set_ylabel("probability")

    own = [0.5, 0.5, 0.5]
    cross = [1.0, 0.5, 0.25]
    for xpos, parts in ((0, own), (1, cross)):
        bottom = 0.0
        for k, part in enumerate(parts):
            face = tint(c.green, 0.35 if k % 2 == 0 else 0.15)
            right.bar(
                xpos, part, bottom=bottom, width=0.6, color=face, ec=c.green, lw=0.9
            )
            right.text(
                xpos, bottom + part / 2, f"{part:g}", ha="center", va="center", size=10
            )
            bottom += part
    right.plot([0.3, 0.75], [1.5, 1.5], color=c.ink, lw=0.8, ls=(0, (3, 3)))
    right.add_patch(Rectangle((0.7, 1.5), 0.6, 0.25, fc=c.gold, ec=c.gold))
    note(right, "KL 0.25", (1.0, 1.75), (0, 8), size=10)
    note(right, "1.5", (0, 1.5), (0, 8))
    right.set(xlim=(-0.5, 1.5), ylim=(0, 2.05))
    right.set_xticks([0, 1], ["$H(p)$", "$H(p, q)$"])
    right.set_yticks([0, 0.5, 1, 1.5])
    right.tick_params(axis="x", length=0)
    right.set_ylabel("bits")
    return fig


@figure("17-information-theory", "bits-per-byte")
def bits_per_byte(c):
    fig, ax = canvas(3.0)
    tokens = [("the", 3, 2), (" cat", 4, 1), (" sat", 4, 3), (".", 1, 1)]
    left = 0
    for k, (name, size, bits) in enumerate(tokens):
        height = bits / size
        face = tint(c.green, 0.35 if k % 2 == 0 else 0.15)
        ax.add_patch(Rectangle((left, 0), size, height, fc=face, ec=c.green, lw=1))
        label = f"{bits} bit" + ("s" if bits > 1 else "")
        ax.text(left + size / 2, height / 2, label, ha="center", va="center", size=10)
        left += size
    ax.axhline(
        7 / 12,
        color=c.ink,
        lw=1.2,
        ls=(0, (5, 3)),
        label="BPE model: 7 bits / 12 bytes = 0.583",
    )
    ax.axhline(0.7, color=c.gold, lw=1.6, label="byte model: 0.7")
    ax.legend(frameon=False, loc="upper left", fontsize=10, handlelength=2)
    ax.set(xlim=(0, 12), ylim=(0, 1.45))
    ax.set_xticks([1.5, 5, 9, 11.5], ['"the"', '" cat"', '" sat"', '"."'])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.set_xlabel("the 12 bytes of the text, one token per block")
    ax.set_ylabel("bits per byte")
    return fig


@figure("17-information-theory", "pmi-observed-vs-chance")
def pmi_observed_vs_chance(c):
    fig, ax = canvas(3.2)
    pairs = [
        ("cat\npet", 0.2, 0.16, "0.22"),
        ("cat\nbark", 0.0, 0.16, "$-\\infty$"),
        ("cat\nmeow", 0.2, 0.08, "0.92"),
        ("dog\npet", 0.2, 0.24, "$-0.18$"),
        ("dog\nbark", 0.4, 0.24, "0.51"),
        ("dog\nmeow", 0.0, 0.12, "$-\\infty$"),
    ]
    x = np.arange(len(pairs))
    observed = [pair[1] for pair in pairs]
    chance = [pair[2] for pair in pairs]
    ax.bar(x - 0.17, observed, width=0.32, color=c.green, label="$P(w, c)$")
    ax.bar(
        x + 0.17, chance, width=0.32, color="none", ec=c.ink, lw=1.1, label="$P(w)P(c)$"
    )
    for i, (_, obs, ch, pmi) in enumerate(pairs):
        color = c.green if obs > ch else c.muted
        note(ax, pmi, (i, max(obs, ch)), (0, 9), color=color, size=10)
    note(ax, "number: PMI", (5.6, 0.585), ha="right", color=c.muted, size=10)
    ax.legend(frameon=False, loc="upper left", fontsize=10, handlelength=1.2, ncols=2)
    ax.set(xlim=(-0.6, 5.6), ylim=(0, 0.62))
    ax.set_xticks(x, [pair[0] for pair in pairs])
    ax.tick_params(axis="x", length=0)
    ax.set_yticks([0, 0.2, 0.4])
    ax.set_ylabel("probability")
    return fig


# ---------- signals and images ----------


@figure("18-signals-and-images", "conv-window")
def conv_window(c):
    fig, ax = canvas(2.9)
    bare(ax)
    x = [[1, 2, 0, 1], [0, 1, 3, 1], [2, 1, 0, 0], [1, 0, 1, 2]]
    y = [[0, -1, -1], [-1, 1, 3], [2, 0, -2]]
    grid(ax, c, (0, 4), x, {(0, 1), (0, 2), (1, 1), (1, 2)})
    grid(ax, c, (5.6, 3), [[1, 0], [0, -1]], {(0, 0), (0, 1), (1, 0), (1, 1)}, c.gold)
    grid(ax, c, (9.2, 3.5), y, {(0, 1)})
    ax.text(4.8, 2, "$\\star$", ha="center", va="center", size=14)
    ax.text(8.4, 2, "=", ha="center", va="center", size=14)
    for xpos, name in ((2, "$x$"), (6.6, "$w$"), (10.7, "$y$")):
        ax.text(xpos, 4.35, name, ha="center", va="bottom", color=c.muted)
    ax.text(
        6.1,
        -0.6,
        "$2 \\cdot 1 + 0 \\cdot 0 + 1 \\cdot 0 + 3 \\cdot (-1) = -1$",
        ha="center",
        va="center",
        color=c.green,
    )
    ax.set(xlim=(-0.1, 12.3), ylim=(-1.1, 4.9), aspect="equal")
    return fig


@figure("18-signals-and-images", "layouts-in-memory")
def layouts_in_memory(c):
    fig, ax = canvas(3.4)
    bare(ax)
    for block, (name, order, strides) in enumerate(
        (
            (
                "CHW",
                [(ch, pix) for ch in range(2) for pix in range(12)],
                "$st_C = 48$, $st_H = 16$, $st_W = 4$ bytes",
            ),
            (
                "HWC",
                [(ch, pix) for pix in range(12) for ch in range(2)],
                "$st_C = 4$, $st_H = 32$, $st_W = 8$ bytes",
            ),
        )
    ):
        top = -block * 4.6
        ax.text(0, top + 0.35, name, ha="left", va="bottom")
        ax.text(
            12, top + 0.35, strides, ha="right", va="bottom", color=c.muted, size=10
        )
        for k, (ch, pix) in enumerate(order):
            row, col = divmod(k, 12)
            color = c.green if ch == 0 else c.gold
            face = tint(color, 0.35)
            ax.add_patch(
                Rectangle((col, top - row - 1), 0.92, 0.92, fc=face, ec=color, lw=0.9)
            )
            ax.text(
                col + 0.46,
                top - row - 0.54,
                f"{pix}",
                ha="center",
                va="center",
                size=10,
            )
    for x, name, color in ((0, "channel 0", c.green), (4.5, "channel 1", c.gold)):
        ax.add_patch(
            Rectangle((x, -9.6), 0.6, 0.6, fc=tint(color, 0.35), ec=color, lw=0.9)
        )
        ax.text(x + 0.85, -9.3, name, ha="left", va="center", size=10)
    ax.text(12, -9.3, "number: pixel", ha="right", va="center", color=c.muted, size=10)
    ax.set(xlim=(-0.1, 12.1), ylim=(-9.9, 1.2), aspect="equal")
    return fig


@figure("18-signals-and-images", "antialias-weights")
def antialias_weights(c):
    fig, ax = canvas(3.2)
    t = np.linspace(-1.0, 3.0, 400)
    wide = np.maximum(0, 1 - np.abs(t - 1.0) / 2)
    narrow = np.maximum(0, 1 - np.abs(t - 1.0))
    inside = t >= 0
    ax.plot(t[~inside], wide[~inside], color=c.muted, lw=1.2, ls=(0, (3, 3)))
    ax.plot(
        t[inside], wide[inside], color=c.green, lw=1.8, label="antialiased, support 2"
    )
    ax.plot(
        t, narrow, color=c.ink, lw=1.1, ls=(0, (5, 3)), label="no antialias, support 1"
    )
    ax.legend(frameon=False, loc="upper right", fontsize=10, handlelength=2)
    ax.axvline(0, color=c.ink, lw=0.8)
    ax.axvline(1.0, color=c.rule, lw=0.8)
    for j, (raw, final) in enumerate(((0.75, "3/7"), (0.75, "3/7"), (0.25, "1/7"))):
        center = j + 0.5
        ax.plot([center, center], [0, raw], color=c.green, lw=2.2)
        dot(ax, center, raw, c.green, 5)
        side = (5, "left") if j < 2 else (-5, "right")
        note(ax, final, (center, 0.1), (side[0], 0), ha=side[1], size=10, color=c.green)
    for j, value in enumerate((10, 20, 30, 40)):
        ax.add_patch(
            Rectangle((j + 0.04, -0.34), 0.92, 0.22, fc="none", ec=c.muted, lw=0.9)
        )
        ax.text(j + 0.5, -0.23, f"{value}", ha="center", va="center", size=10)
    note(ax, "cut at the\nborder", (-0.5, 0.7), (0, 0), color=c.muted, size=10)
    note(ax, "$c_0 = 1$", (1.0, 1.0), (0, 8), size=10)
    ax.set(xlim=(-1.05, 4.05), ylim=(-0.4, 1.3))
    ax.set_xticks([0, 1, 2, 3, 4])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("input position (pixel $j$ is centered at $j + 0.5$)")
    ax.set_ylabel("kernel weight")
    return fig


@figure("18-signals-and-images", "dft-of-four-samples")
def dft_of_four_samples(c):
    fig, (left, right) = canvas(3.1, ncols=2, gridspec_kw={"width_ratios": [1.5, 1]})
    t = np.linspace(0, 4, 300)
    wave = 0.5 + 0.5 * (np.cos(np.pi * t / 2) + 3 * np.sin(np.pi * t / 2))
    left.axhline(0, color=c.rule, lw=0.8)
    left.axhline(0.5, color=c.muted, lw=0.9, ls=(0, (3, 3)))
    left.plot(t, wave, color=c.green, lw=1.6)
    samples = [1, 2, 0, -1]
    left.vlines(range(4), 0, samples, color=c.ink, lw=1.4)
    left.plot(range(4), samples, "o", color=c.ink, ms=6, zorder=6)
    note(
        left,
        "dashed: mean $X[0]/4 = 0.5$",
        (4.1, 2.3),
        (0, 0),
        ha="right",
        color=c.muted,
        size=10,
    )
    left.set(xlim=(-0.3, 4.1), ylim=(-1.5, 2.4))
    left.set_xticks([0, 1, 2, 3])
    left.set_yticks([-1, 0, 1, 2])
    left.set_xlabel("$j$")
    left.set_ylabel("$x[j]$")
    magnitude = [2, math.sqrt(10), 0, math.sqrt(10)]
    right.bar(
        range(4),
        magnitude,
        width=0.55,
        color=[c.muted, c.green, c.muted, tint(c.green, 0.35)],
    )
    for k, label in enumerate(["2", "$1 - 3i$", "0", "$1 + 3i$"]):
        note(right, label, (k, magnitude[k]), (0, 8), size=10)
    right.set(xlim=(-0.6, 3.6), ylim=(0, 4.2))
    right.set_xticks(range(4))
    right.set_yticks([0, 1, 2, 3])
    right.tick_params(axis="x", length=0)
    right.set_xlabel("bin $k$")
    right.set_ylabel("$|X[k]|$")
    return fig


@figure("18-signals-and-images", "aliasing-5k-at-8k")
def aliasing_5k_at_8k(c):
    fig, ax = canvas(2.9)
    t = np.linspace(0, 1, 800)
    ax.axhline(0, color=c.rule, lw=0.8)
    ax.plot(t, np.cos(2 * np.pi * 5 * t), color=c.muted, lw=1.2)
    ax.plot(t, np.cos(2 * np.pi * 3 * t), color=c.green, lw=1.8)
    j = np.arange(9) / 8
    ax.plot(
        j,
        np.cos(2 * np.pi * 3 * j),
        "o",
        color=c.gold,
        mec=c.ink,
        mew=0.8,
        ms=7,
        zorder=6,
    )
    note(
        ax,
        "5 kHz",
        (0.6, math.cos(2 * math.pi * 5 * 0.6)),
        (0, 10),
        color=c.muted,
        size=10,
    )
    note(
        ax,
        "3 kHz",
        (0.33, math.cos(2 * math.pi * 3 * 0.33)),
        (0, 10),
        color=c.green,
        size=10,
    )
    ax.set(xlim=(-0.02, 1.02), ylim=(-1.25, 1.35))
    ax.set_xticks(j, ["0", "", "", "", "0.5", "", "", "", "1"])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("time in ms, one sample every 1/8 ms")
    return fig


@figure("18-signals-and-images", "mel-scale-and-filters")
def mel_scale_and_filters(c):
    fig, (top, bottom) = canvas(4.4, nrows=2, sharex=True)

    def mel(f):
        f = np.asarray(f, float)
        return np.where(
            f < 1000,
            f / (200 / 3),
            15 + np.log(np.maximum(f, 1e-9) / 1000) / (math.log(6.4) / 27),
        )

    def hz(m):
        m = np.asarray(m, float)
        return np.where(
            m < 15, m * 200 / 3, 1000 * np.exp((m - 15) * math.log(6.4) / 27)
        )

    f = np.linspace(0, 8000, 400)
    top.plot(f, mel(f), color=c.green, lw=1.8)
    top.axvline(1000, color=c.rule, lw=0.8)
    for freq, value, label in ((500, 7.5, "7.5"), (1000, 15, "15"), (6400, 42, "42")):
        dot(top, freq, value, c.ink)
        note(top, f"{freq} Hz: {label}", (freq, value), (7, -6), ha="left", size=10)
    note(
        top, "linear below 1 kHz", (1000, 30), (5, 0), ha="left", color=c.muted, size=10
    )
    top.set(ylim=(0, 50))
    top.set_yticks([0, 15, 30, 45])
    top.set_ylabel("mel")
    edges = hz(np.linspace(0, float(mel(8000)), 10))
    for i in range(8):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        color = c.green if i % 2 == 0 else c.ink
        bottom.plot([lo, mid, hi], [0, 1, 0], color=color, lw=1.4)
    bottom.set(xlim=(0, 8000), ylim=(0, 1.15))
    bottom.set_xticks([0, 1000, 2000, 4000, 6000, 8000])
    bottom.set_yticks([0, 1])
    bottom.set_xlabel("frequency, Hz")
    bottom.set_ylabel("filter weight")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
