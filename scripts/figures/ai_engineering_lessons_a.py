#!/usr/bin/env python3
"""Draw the lesson figures of the AI Engineering book, chapters 4 to 13.

ai_engineering_foundations.py draws one figure per chapter. This script adds
one to each teaching lesson of chapters 4 to 13 that had none, drawn from the
lesson's own worked example, and writes it twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts. Diagrams of parts and
connections in these lessons are D2 files instead, rendered by d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/ai_engineering_lessons_a.py \
        --fonts /tmp/instrument-sans

Instrument Sans has no Greek letters, subscripts or mathematical operators.
Labels that need them use mathtext, which takes those glyphs from STIX Sans.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book("content/courses/ai-engineering", salt="openlearn-ai-engineering-lessons-a")
figure = BOOK.figure

MINUS = "\N{MINUS SIGN}"


# ---------- shared drawing helpers ----------


def plain_number(value, _position=None) -> str:
    return f"{value:g}".replace("-", MINUS)


def signed(value, fmt="{:g}") -> str:
    """A number as text, with a true minus sign."""
    text = value if isinstance(value, str) else fmt.format(value)
    return text.replace("-", MINUS)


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


def dot(ax, x, y, color, size=6.0, hollow=False):
    if hollow:
        ax.plot(
            [x], [y], "o", ms=size, mfc="none", mec=color, mew=1.4, clip_on=False, zorder=6
        )
    else:
        ax.plot([x], [y], "o", ms=size, color=color, clip_on=False, zorder=6)


def guide(ax, xs, ys, c, color=None):
    ax.plot(xs, ys, color=color or c.muted, lw=0.8, ls=(0, (3, 3)), zorder=1)


def bare(ax):
    ax.set_axis_off()


def box(
    ax,
    x,
    y,
    w,
    h,
    c,
    text="",
    fill=None,
    edge=None,
    color=None,
    size=None,
    dashed=False,
    lw=0.9,
):
    """A rounded card with centred text, in data coordinates."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.06",
            fc=fill if fill is not None else c.card,
            ec=edge or c.line,
            lw=lw,
            ls=(0, (3, 2)) if dashed else "-",
        )
    )
    if text:
        note(ax, text, (x + w / 2, y + h / 2), color=color or c.ink, size=size)


def cell(ax, x, y, w, h, c, text="", fill=None, edge=None, color=None, size=None):
    """A square-cornered cell of a table or a token strip."""
    ax.add_patch(
        Rectangle((x, y), w, h, fc=fill if fill is not None else c.card, ec=edge or c.line, lw=0.8)
    )
    if text != "":
        note(ax, text, (x + w / 2, y + h / 2), color=color or c.ink, size=size)


def matrix(ax, values, x0, y0, c, cw=1.0, ch=1.0, fill=None, size=None):
    """A matrix of cells, row 0 on top, lower left corner at (x0, y0)."""
    rows = len(values)
    for i, row in enumerate(values):
        for j, value in enumerate(row):
            text = value if isinstance(value, str) else signed(value)
            face = fill(i, j) if callable(fill) else fill
            cell(ax, x0 + j * cw, y0 + (rows - 1 - i) * ch, cw, ch, c, text, fill=face, size=size)


def swatch(ax, x, y, color, text, c, size=10, w=0.12, h=0.1, hatch=None):
    """A legend entry: a small filled square and its label, in data units."""
    ax.add_patch(
        Rectangle((x, y - h / 2), w, h, fc=color, ec=c.line if hatch else color, lw=0.6, hatch=hatch)
    )
    note(ax, text, (x + w * 1.6, y), ha="left", size=size)


def frac_text(num, den):
    return signed(f"{num}/{den}")


# ---------- 04 reinforcement learning ----------


@figure("04-reinforcement-learning", "ucb-bonus")
def ucb_bonus(c):
    t, scale = 100, 1.0
    arms = [("arm 1", 80, 0.60), ("arm 2", 15, 0.50), ("arm 3", 5, 0.30)]
    fig, ax = canvas(2.6)
    for k, (name, n, q) in enumerate(arms):
        y = 2 - k
        bonus = scale * math.sqrt(math.log(t) / n)
        ax.barh(y, q, height=0.52, color=c.green, lw=0)
        ax.barh(y, bonus, left=q, height=0.52, color=c.gold, lw=0)
        total = q + bonus
        note(ax, f"{q:.2f} + {bonus:.2f} = {total:.2f}", (total, y), (6, 0), ha="left", size=10)
    ax.set_yticks([2, 1, 0], [f"{name}\nN(a) = {n}" for name, n, _ in arms])
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 2.0), ylim=(-0.5, 3.05))
    ax.set_xticks([0, 0.5, 1, 1.5])
    ax.set_xlabel(r"UCB score at $t = 100$, with $c = 1$")
    swatch(ax, 0.02, 2.75, c.green, "estimated value Q(a)", c, w=0.05, h=0.14)
    swatch(ax, 0.82, 2.75, c.gold, r"bonus $c\sqrt{\ln t / N(a)}$", c, w=0.05, h=0.14)
    return fig


# ---------- 05 foundation models ----------


@figure("05-foundation-models", "kv-cache-by-attention")
def kv_cache_by_attention(c):
    heads, head_dim, layers, bytes_per = 9, 64, 30, 2
    rows = [("MHA", 9), ("GQA", 3), ("MQA", 1)]
    fig, ax = canvas(2.5)
    for k, (name, kv) in enumerate(rows):
        y = 2 - k
        kib = 2 * kv * head_dim * layers * bytes_per / 1024
        ax.barh(y, kib, height=0.52, color=c.green if name == "GQA" else c.line, lw=0)
        note(ax, f"{kib:g} KiB", (kib, y), (6, 0), ha="left", size=10)
    ax.set_yticks(
        [2, 1, 0],
        [f"{name}, {kv} kv head{'s' if kv > 1 else ''}" for name, kv in rows],
    )
    ax.tick_params(axis="y", length=0)
    ax.set(xlim=(0, 82), ylim=(-0.5, 2.5))
    ax.set_xlabel("KV cache per token, BF16, 30 layers")
    note(
        ax,
        f"{heads} query heads of width {head_dim} in every row",
        (82, -0.42),
        ha="right",
        va="bottom",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure("05-foundation-models", "noise-schedules")
def noise_schedules(c):
    steps = 1000
    beta = np.linspace(1e-4, 0.02, steps)
    alpha_bar = np.cumprod(1 - beta)
    t = np.arange(1, steps + 1) / steps
    fig, ax = canvas(3.0)
    ax.plot(t, np.sqrt(alpha_bar), color=c.green, lw=1.8, label=r"DDPM signal $\sqrt{\bar\alpha_t}$")
    ax.plot(t, np.sqrt(1 - alpha_bar), color=c.gold, lw=1.8, label=r"DDPM noise $\sqrt{1 - \bar\alpha_t}$")
    s = np.linspace(0, 1, 50)
    ax.plot(s, 1 - s, color=c.green, lw=1.4, ls=(0, (4, 3)), label="flow matching signal $1 - t$")
    ax.plot(s, s, color=c.gold, lw=1.4, ls=(0, (4, 3)), label="flow matching noise $t$")
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9.5,
        handlelength=2.2,
        columnspacing=1.2,
    )
    ax.set(xlim=(0, 1), ylim=(0, 1.02))
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "250", "500", "750", "1000"])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("step t of T = 1000 (flow matching: t from 0 to 1)")
    ax.set_ylabel("coefficient")
    return fig


# ---------- 06 numerics and autograd ----------


def bar_panel(ax, c, values, labels, color, ylim, texts=None, ticks=None):
    xs = np.arange(len(values))
    ax.bar(xs, values, width=0.6, color=color, lw=0)
    ax.axhline(0, color=c.muted, lw=0.8)
    for x, v, text in zip(xs, values, texts or [signed(v, "{:.2f}") for v in values]):
        note(ax, text, (x, v), (0, 7 if v >= 0 else -7), va="bottom" if v >= 0 else "top", size=10)
    ax.set_xticks(xs, labels)
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set_ylim(*ylim)
    ax.set_yticks(ticks if ticks is not None else [])
    if ticks is None:
        ax.spines["left"].set_visible(False)


@figure("06-numerics-and-autograd", "softmax-vjp")
def softmax_vjp(c):
    fig, axes = canvas(2.6, ncols=3, sharey=False)
    labels = ["0", "1", "2"]
    panels = [
        ([1 / 6, 2 / 6, 3 / 6], ["1/6", "2/6", "3/6"], c.line, r"$y = \mathrm{softmax}(x)$"),
        (
            [5 / 6, -1 / 6, -1 / 6],
            ["5/6", frac_text(-1, 6), frac_text(-1, 6)],
            c.gold,
            r"$\bar y - \langle \bar y, y \rangle$",
        ),
        (
            [5 / 36, -2 / 36, -3 / 36],
            ["5/36", frac_text(-2, 36), frac_text(-3, 36)],
            c.green,
            r"$\bar x = y \odot (\bar y - \langle \bar y, y \rangle)$",
        ),
    ]
    limits = [(0, 0.68), (-0.42, 1.08), (-0.13, 0.19)]
    for ax, (values, texts, color, title), ylim in zip(axes, panels, limits):
        bar_panel(ax, c, values, labels, color, ylim, texts)
        ax.set_title(title, fontsize=10.5, color=c.ink, pad=6)
    fig.supxlabel(
        r"entry $i$ of $x = (0, \ln 2, \ln 3)$, with $\bar y = (1, 0, 0)$",
        fontsize=10,
        color=c.muted,
    )
    return fig


@figure("06-numerics-and-autograd", "cross-entropy-gradients")
def cross_entropy_gradients(c):
    fig, (left, right) = canvas(2.9, ncols=2)
    xs = np.arange(3)
    p = np.array([1 / 6, 1 / 3, 1 / 2])
    onehot = np.array([0, 0, 1.0])
    q = np.array([0.1, 0.1, 0.8])
    left.bar(xs - 0.25, p, width=0.24, color=c.green, lw=0)
    left.bar(xs, onehot, width=0.24, fc="none", ec=c.ink, lw=1.0)
    left.bar(xs + 0.25, q, width=0.24, color=c.gold, lw=0)
    left.set(ylim=(0, 1.32), yticks=[0, 0.5, 1])
    left.set_xticks(xs, ["0", "1", "2"])
    left.tick_params(axis="x", length=0)
    left.set_xlabel("class; the target is 2")
    swatch(left, -0.4, 1.25, c.green, "p, the softmax", c, w=0.14, h=0.06, size=9.5)
    swatch(left, -0.4, 1.15, "none", r"one-hot $e_2$", c, w=0.14, h=0.06, size=9.5)
    left.add_patch(Rectangle((-0.4, 1.12), 0.14, 0.06, fc="none", ec=c.ink, lw=1.0))
    swatch(left, -0.4, 1.05, c.gold, r"smoothed q, $\varepsilon = 0.3$", c, w=0.14, h=0.06, size=9.5)
    g_hard = p - onehot
    g_soft = p - q
    right.bar(xs - 0.17, g_hard, width=0.32, color=c.line, lw=0)
    right.bar(xs + 0.17, g_soft, width=0.32, color=c.gold, lw=0)
    right.axhline(0, color=c.muted, lw=0.8)
    hard_text = ["1/6", "1/3", frac_text(-1, 2)]
    soft_text = ["1/15", "7/30", frac_text(-3, 10)]
    for x, gh, gs, th, ts in zip(xs, g_hard, g_soft, hard_text, soft_text):
        for dx, v, text in ((-0.17, gh, th), (0.17, gs, ts)):
            note(
                right,
                text,
                (x + dx, v),
                (0, 6 if v >= 0 else -6),
                va="bottom" if v >= 0 else "top",
                size=9,
            )
    right.set(ylim=(-0.72, 0.52), yticks=[-0.5, 0, 0.5])
    right.set_xticks(xs, ["0", "1", "2"])
    right.tick_params(axis="x", length=0)
    right.spines["bottom"].set_visible(False)
    right.set_xlabel("gradient on the logits of row 0")
    swatch(right, -0.45, -0.45, c.line, r"$p - e_2$", c, w=0.14, h=0.05, size=9.5)
    swatch(right, -0.45, -0.57, c.gold, "$p - q$", c, w=0.14, h=0.05, size=9.5)
    return fig


@figure("06-numerics-and-autograd", "linear-forward-backward")
def linear_forward_backward(c):
    fig, ax = canvas(3.0)
    bare(ax)
    green = tint(c.green, 0.22)
    gold = tint(c.gold, 0.45)
    # Forward: x W^T + b = y.
    y0 = 4.6
    matrix(ax, [[1, 1]], 0.6, y0 + 0.5, c)
    note(ax, "x", (1.6, y0 + 1.85), color=c.muted)
    matrix(ax, [[1, 3, 5], [2, 4, 6]], 3.2, y0, c)
    note(ax, r"$W^\top$", (4.7, y0 + 2.35), color=c.muted)
    note(ax, "+", (6.75, y0 + 1.0))
    matrix(ax, [["0.5", "-0.5", "1"]], 7.3, y0 + 0.5, c, cw=1.25, size=10)
    note(ax, "b", (9.2, y0 + 1.85), color=c.muted)
    note(ax, "=", (11.5, y0 + 1.0))
    matrix(ax, [["3.5", "6.5", "12"]], 12.0, y0 + 0.5, c, cw=1.25, fill=green, size=10)
    note(ax, "y", (13.9, y0 + 1.85), color=c.muted)
    note(ax, "forward", (0.6, y0 + 2.35), ha="left", color=c.muted, size=10)
    # Backward: x_bar = y_bar W.
    y1 = 0.0
    matrix(ax, [[1, 1, 1]], 0.6, y1 + 1.0, c)
    note(ax, r"$\bar y$", (2.1, y1 + 2.35), color=c.muted)
    matrix(ax, [[1, 2], [3, 4], [5, 6]], 4.5, y1, c)
    note(ax, "W", (5.5, y1 + 3.35), color=c.muted)
    note(ax, "=", (7.25, y1 + 1.5))
    matrix(ax, [[9, 12]], 7.9, y1 + 1.0, c, fill=gold)
    note(ax, r"$\bar x$", (8.9, y1 + 2.35), color=c.muted)
    note(ax, "backward", (0.6, y1 + 3.35), ha="left", color=c.muted, size=10)
    ax.plot([0.6, 15.8], [3.95, 3.95], color=c.rule, lw=0.8)
    note(
        ax,
        "9 = 1 + 3 + 5: input 0\nfeeds all three outputs",
        (10.4, y1 + 1.5),
        ha="left",
        color=c.muted,
        size=10,
    )
    ax.set(xlim=(0.4, 16.0), ylim=(-0.2, 7.2), aspect="equal")
    return fig


def adam_bigram_curve(ids, vocab, lr, steps):
    """Full-batch Adam, no weight decay, on a zero-initialized bigram table."""
    x, y = np.array(ids[:-1]), np.array(ids[1:])
    w = np.zeros((vocab, vocab))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    losses = []
    for step in range(1, steps + 1):
        z = w[x]
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        losses.append(-logp[np.arange(len(y)), y].mean())
        grad_rows = np.exp(logp)
        grad_rows[np.arange(len(y)), y] -= 1
        grad = np.zeros_like(w)
        np.add.at(grad, x, grad_rows / len(y))
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad**2
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
    return np.array(losses)


@figure("06-numerics-and-autograd", "bigram-descent-to-the-counts")
def bigram_descent_to_the_counts(c):
    steps = 60
    losses = adam_bigram_curve([0, 1, 1, 0, 2, 0, 1], 3, 0.5, steps + 1)
    floor = 3 * math.log(3) / 6
    fig, ax = canvas(3.0)
    ax.set_yscale("log")
    ax.plot(np.arange(steps + 1), losses - floor, color=c.green, lw=1.8, marker="o", ms=3)
    for level, text, up in (
        (math.log(3) - floor, r"step 0: uniform rows, $\ln 3 = 1.0986$", True),
        (0.8351 - floor, "add-one counts, 0.8351", False),
        (1e-3, "within $10^{-3}$ nats of the floor", True),
    ):
        guide(ax, [0, steps], [level, level], c)
        note(
            ax,
            text,
            (steps, level),
            (0, 4 if up else -4),
            ha="right",
            va="bottom" if up else "top",
            size=10,
            color=c.muted,
        )
    ax.set(xlim=(0, steps), ylim=(1e-5, 1.5))
    ax.set_xticks([0, 20, 40, 60])
    ax.set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1], ["0.0001", "0.001", "0.01", "0.1", "1"])
    ax.minorticks_off()
    ax.set_xlabel("full-batch AdamW steps on abbacab, learning rate 0.5")
    ax.set_ylabel("NLL above the floor 0.5493, nats")
    return fig


@figure("06-numerics-and-autograd", "token-stream-windows")
def token_stream_windows(c):
    fig, ax = canvas(3.1)
    bare(ax)
    for k in range(10):
        cell(ax, k, 0, 1, 1, c, str(10 + k), size=10.5)
        note(ax, str(k), (k + 0.5, -0.4), color=c.muted, size=9.5)
    note(ax, "offset", (-0.25, -0.4), ha="right", color=c.muted, size=9.5)
    note(ax, "ids", (-0.25, 0.5), ha="right", color=c.muted, size=10)

    def window(start, level, color):
        y = 1.35 + level * 0.8
        ax.add_patch(Rectangle((start + 0.05, y), 3.9, 0.55, fc=tint(color, 0.3), ec=color, lw=1.0))
        ax.add_patch(Rectangle((start + 3.0, y), 0.95, 0.55, fc=tint(color, 0.75), ec=color, lw=1.0))
        note(ax, f"at {start}", (start + 1.5, y + 0.275), size=10)

    window(0, 0, c.gold)
    window(3, 1, c.gold)
    window(1, 2, c.green)
    window(4, 3, c.green)
    note(ax, "pass 2,\nphase 0", (-0.25, 2.1), ha="right", color=c.muted, size=10)
    note(ax, "pass 1,\nphase 1", (-0.25, 3.7), ha="right", color=c.muted, size=10)
    ax.add_patch(
        Rectangle((6.05, 1.35), 3.9, 0.55, fc="none", ec=c.gold, lw=1.0, ls=(0, (3, 2)))
    )
    note(ax, "cursor: next at 6", (8.0, 1.625), size=10)
    note(
        ax,
        "a window is T + 1 = 4 ids; its last id (darker) is the next window's first",
        (5.0, -1.1),
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-2.2, 10.2), ylim=(-1.5, 5.0), aspect="equal")
    return fig


# ---------- 07 tokenizers ----------


def piece(ax, x, y, w, h, c, text, fill=None, edge=None, size=11, dashed=False, color=None):
    """A token box. A leading U+2581 (the Metaspace mark, which the face lacks)
    is drawn as a short bar at the baseline instead of set as text."""
    box(ax, x, y, w, h, c, fill=fill, edge=edge, dashed=dashed)
    mid = x + w / 2
    if text.startswith("\N{LOWER ONE EIGHTH BLOCK}"):
        rest = text[1:]
        shift = 0.13 if rest else 0.0
        bar = 0.09 * size / 11
        ax.plot(
            [mid - shift - bar, mid - shift + bar],
            [y + h * 0.3, y + h * 0.3],
            color=color or c.ink,
            lw=1.6,
            solid_capstyle="butt",
        )
        if rest:
            note(ax, rest, (mid + shift, y + h / 2), color=color or c.ink, size=size)
    else:
        note(ax, text, (mid, y + h / 2), color=color or c.ink, size=size)


@figure("07-tokenizers", "char-and-byte-ids")
def char_and_byte_ids(c):
    fig, ax = canvas(3.3)
    bare(ax)
    gold = tint(c.gold, 0.55)
    green = tint(c.green, 0.2)
    vocab = ["<unk>", "<bos>", "<eos>", "e", "h", "i", "l", "o"]
    note(ax, "char vocabulary", (0, 7.35), ha="left", color=c.muted, size=10)
    for k, text in enumerate(vocab):
        cell(ax, k * 1.2, 6.2, 1.2, 0.8, c, text, fill=gold if k == 0 else None, size=10)
        note(ax, str(k), (k * 1.2 + 0.6, 5.9), color=c.muted, size=9.5)

    def encode(x0, y, chars, ids, unknown=()):
        for k, (ch, i) in enumerate(zip(chars, ids)):
            fill = gold if k in unknown else None
            cell(ax, x0 + k, y + 1.0, 1, 0.8, c, ch, fill=fill, size=10.5)
            cell(ax, x0 + k, y, 1, 0.8, c, str(i), fill=fill if fill else green, size=10.5)

    note(ax, "encode", (0, 4.85), ha="left", color=c.muted, size=10)
    encode(0, 2.9, "hello", [4, 3, 6, 6, 7])
    encode(6.0, 2.9, "hi!", [4, 5, 0], unknown=(2,))
    note(ax, "! was never seen", (9.2, 3.3), ha="left", color=c.muted, size=9.5)
    note(ax, "byte tokenizer", (0, 1.95), ha="left", color=c.muted, size=10)
    cell(ax, 0, 1.0, 1, 0.8, c, "h", size=10.5)
    cell(ax, 1, 1.0, 2, 0.8, c, "\N{LATIN SMALL LETTER E WITH ACUTE}", size=10.5)
    for k, (hexa, i) in enumerate((("68", 104), ("c3", 195), ("a9", 169))):
        cell(ax, k, 0.0, 1, 0.8, c, str(i), fill=green, size=10.5)
        note(ax, hexa, (k + 0.5, -0.3), color=c.muted, size=9.5)
    note(ax, "one character, two UTF-8 bytes, two ids", (3.3, 0.9), ha="left", color=c.muted, size=9.5)
    ax.set(xlim=(-0.1, 9.7), ylim=(-0.6, 7.6), aspect="equal")
    return fig


@figure("07-tokenizers", "wordpiece-longest-match")
def wordpiece_longest_match(c):
    fig, ax = canvas(2.6)
    bare(ax)
    word = "unaffable"
    for k, ch in enumerate(word):
        cell(ax, k, 0, 1, 0.9, c, ch, size=11)
        note(ax, str(k), (k + 0.5, -0.3), color=c.muted, size=9.5)
    taken = [(0, 2, "un, id 6"), (2, 5, "##aff, id 7"), (5, 9, "##able, id 8")]
    for start, end, text in taken:
        box(ax, start + 0.05, 1.15, end - start - 0.1, 0.7, c, text, fill=tint(c.green, 0.25), edge=c.green, size=10)
    note(ax, "longest match", (-0.2, 1.5), ha="right", color=c.muted, size=10)
    for start, end, text in ((0, 1, "u"), (2, 3, "##a")):
        box(ax, start + 0.05, -1.45, end - start - 0.1, 0.7, c, text, fill=c.paper, edge=c.line, dashed=True, color=c.muted, size=10)
    note(ax, "shorter, not taken", (-0.2, -1.1), ha="right", color=c.muted, size=10)
    note(
        ax,
        "##a would leave ffable,\nwhich no ## entry starts:\nthe word becomes [UNK]",
        (3.2, -1.1),
        ha="left",
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-3.4, 9.2), ylim=(-2.0, 2.0), aspect="equal")
    return fig


@figure("07-tokenizers", "unigram-segmentations")
def unigram_segmentations(c):
    meta = "\N{LOWER ONE EIGHTH BLOCK}"
    rows = [
        ([meta, "a", "b", "c"], 0.0001),
        ([meta + "a", "b", "c"], 0.002),
        ([meta, "ab", "c"], 0.0015),
        ([meta, "a", "bc"], 0.0015),
        ([meta + "a", "bc"], 0.03),
        ([meta + "ab", "c"], 0.01),
    ]
    best = max(p for _, p in rows)
    fig, ax = canvas(3.4)
    bare(ax)
    scale = 4.6 / best
    x_bar = 4.6
    for k, (pieces, p) in enumerate(rows):
        y = (len(rows) - 1 - k) * 1.0
        x = 0.0
        win = p == best
        for text in pieces:
            w = 0.75 + 0.32 * (len(text) - 1)
            piece(
                ax,
                x,
                y,
                w,
                0.75,
                c,
                text,
                fill=tint(c.green, 0.25) if win else None,
                edge=c.green if win else None,
                size=11,
            )
            x += w + 0.1
        ax.add_patch(
            Rectangle(
                (x_bar, y + 0.1),
                max(p * scale, 0.03),
                0.55,
                fc=c.green if win else c.line,
                lw=0,
            )
        )
        label = f"{p:g}" + (", Viterbi" if win else "")
        note(ax, label, (x_bar + p * scale, y + 0.375), (5, 0), ha="left", size=10.5)
    ax.plot([x_bar, x_bar], [-0.1, 5.85], color=c.muted, lw=0.8)
    note(
        ax,
        "P(s), the product of its piece probabilities;\nthe six sum to Z = 0.0451",
        (x_bar, -0.35),
        ha="left",
        va="top",
        color=c.muted,
        size=10,
    )
    ax.set(xlim=(-0.1, 11.4), ylim=(-1.4, 5.95), aspect="equal")
    return fig


@figure("07-tokenizers", "lazy-heap-merges")
def lazy_heap_merges(c):
    fig, ax = canvas(3.0)
    bare(ax)
    gold = tint(c.gold, 0.55)
    rows = [
        ("start", ["a", "a", "a", "a"], (0, 1), ["(0, 0)", "(0, 1)", "(0, 2)"], 0, None, ""),
        ("pop (0, 0)", ["aa", "a", "a"], (1, 2), ["(0, 1)", "(0, 2)"], 1, 0, "(0, 1) removed"),
        ("pop (0, 2)", ["aa", "aa"], (0, 1), ["(1, 0)"], 0, None, "(1, 0) pushed"),
        ("pop (1, 0)", ["aaaa"], None, [], None, None, ""),
    ]
    for r, (label, symbols, hit, heap, next_pop, removed, text) in enumerate(rows):
        y = (len(rows) - 1 - r) * 1.0
        note(ax, label, (0, y + 0.3), ha="left", color=c.muted, size=10)
        x = 2.0
        for k, sym in enumerate(symbols):
            w = 0.5 + 0.3 * (len(sym) - 1)
            chosen = hit is not None and k in hit
            box(
                ax,
                x,
                y,
                w,
                0.6,
                c,
                sym,
                fill=gold if chosen else None,
                edge=c.gold if chosen else None,
                size=10.5,
            )
            x += w + 0.08
        if not heap:
            note(ax, "one token, id 257; the heap is empty", (x + 0.2, y + 0.3), ha="left", size=10)
        hx = 6.2
        for k, entry in enumerate(heap):
            gone = k == removed
            box(
                ax,
                hx,
                y + 0.05,
                1.0,
                0.5,
                c,
                entry,
                fill=c.paper if gone else None,
                edge=c.gold if k == next_pop else None,
                dashed=gone,
                color=c.muted if gone else c.ink,
                size=10,
                lw=1.6 if k == next_pop else 0.9,
            )
            if gone:
                ax.plot([hx + 0.08, hx + 0.92], [y + 0.3, y + 0.3], color=c.muted, lw=1.0)
            hx += 1.1
        if text:
            note(ax, text, (hx + 0.05, y + 0.3), ha="left", color=c.muted, size=9.5)
    note(ax, "symbols", (2.0, 4.0), ha="left", color=c.muted, size=10)
    note(ax, "heap of (rank, position)", (6.2, 4.0), ha="left", color=c.muted, size=10)
    ax.set(xlim=(-0.1, 11.4), ylim=(-0.2, 4.3), aspect="equal")
    return fig


@figure("07-tokenizers", "byte-and-char-tokens")
def byte_and_char_tokens(c):
    fig, ax = canvas(3.0)
    bare(ax)
    gold = tint(c.gold, 0.55)
    chars = [("n", 1), ("a", 1), ("\N{LATIN SMALL LETTER I WITH DIAERESIS}", 2), ("v", 1), ("e", 1), ("space", 1), ("c", 1), ("a", 1), ("f", 1), ("\N{LATIN SMALL LETTER E WITH ACUTE}", 2)]
    hexes = ["6e", "61", "c3", "af", "76", "65", "20", "63", "61", "66", "c3", "a9"]
    x = 0
    for text, width in chars:
        note(ax, text, (x + width / 2, 4.75), color=c.muted if text == "space" else c.ink, size=10 if text == "space" else 11)
        ax.plot([x + 0.08, x + width - 0.08], [4.45, 4.45], color=c.line, lw=0.8)
        x += width
    note(ax, "byte tokenizer: 12 tokens, 1.0 bytes per token, fallback 4/12", (0, 3.75), ha="left", color=c.muted, size=9.5)
    for k, h in enumerate(hexes):
        cell(ax, k, 2.75, 1, 0.75, c, h, fill=gold if k in (2, 3, 10, 11) else None, size=10)
    note(ax, "char tokenizer trained on na\N{LATIN SMALL LETTER I WITH DIAERESIS}ve: 10 tokens, 1.2 bytes per token, fallback 4/10", (0, 1.95), ha="left", color=c.muted, size=9.5)
    x = 0
    for text, width in chars:
        unknown = text in ("space", "c", "f", "\N{LATIN SMALL LETTER E WITH ACUTE}")
        cell(ax, x, 0.95, width, 0.75, c, "<unk>" if unknown else text, fill=gold if unknown else None, size=9.5 if unknown else 10.5)
        x += width
    note(ax, "gold: a fallback token", (0, 0.45), ha="left", color=c.muted, size=9.5)
    ax.set(xlim=(-0.05, 12.05), ylim=(0.2, 5.1), aspect="equal")
    return fig


# ---------- 08 statistical language models ----------


@figure("08-statistical-language-models", "nplm-window-logits")
def nplm_window_logits(c):
    t = math.tanh(1)
    groups = [
        ("window (a, c)", [1 + t, 0.5, -1 - t], c.green),
        ("window (c, a)", [-1 - t, 0.5, 1 + t], c.gold),
        ("(a, c), no direct path", [t, 0.5, -t], c.line),
    ]
    fig, ax = canvas(3.1)
    xs = np.arange(3)
    for k, (label, values, color) in enumerate(groups):
        dx = (k - 1) * 0.27
        ax.bar(xs + dx, values, width=0.25, color=color, lw=0, label=label)
        for x, v in zip(xs, values):
            if x == 1:
                continue
            note(
                ax,
                signed(v, "{:.2f}"),
                (x + dx, v),
                (0, 4 if v >= 0 else -4),
                va="bottom" if v >= 0 else "top",
                size=9.5,
            )
    note(ax, "0.5 in all three", (1, 0.5), (0, 5), va="bottom", size=9.5)
    ax.axhline(0, color=c.muted, lw=0.8)
    ax.set_xticks(xs, ["logit of a", "logit of b", "logit of c"])
    ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
    ax.set(ylim=(-2.3, 2.9), yticks=[-2, -1, 0, 1, 2])
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        frameon=False,
        fontsize=9.5,
        handlelength=1.0,
        ncol=2,
        columnspacing=1.2,
    )
    return fig


@figure("08-statistical-language-models", "sgns-dynamic-windows")
def sgns_dynamic_windows(c):
    fig, ax = canvas(2.9, 4.4)
    bare(ax)
    radius = [2, 1, 1, 2]
    for center in range(4):
        y = 3 - center
        for ctx in range(4):
            distance = abs(ctx - center)
            if ctx == center:
                cell(ax, ctx, y, 1, 1, c, "center", fill=tint(c.gold, 0.55), size=9)
            elif distance <= radius[center]:
                cell(ax, ctx, y, 1, 1, c, "", fill=c.green)
            elif distance <= 2:
                cell(ax, ctx, y, 1, 1, c, "", fill="none")
                ax.add_patch(
                    Rectangle(
                        (ctx + 0.12, y + 0.12), 0.76, 0.76, fc="none", ec=c.line, lw=0.9, ls=(0, (3, 2))
                    )
                )
            else:
                cell(ax, ctx, y, 1, 1, c, "", fill="none")
        note(ax, f"{center}", (-0.35, y + 0.5), color=c.muted, size=10)
        note(ax, f"r = {radius[center]}", (4.25, y + 0.5), ha="left", size=10)
        note(ax, f"{center}", (center + 0.5, 4.35), color=c.muted, size=10)
    note(ax, "context id", (2.0, 4.95), color=c.muted, size=10)
    note(ax, "center", (-0.35, 4.35), color=c.muted, size=10)
    note(
        ax,
        "green: a pair; dashed: within L = 2 but past r",
        (2.0, -0.45),
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-1.0, 5.6), ylim=(-0.8, 5.2), aspect="equal")
    return fig


# ---------- 09 recurrent networks ----------


@figure("09-recurrent-networks", "gru-interpolation")
def gru_interpolation(c):
    h, n, z = 0.5, math.tanh(0.75), 0.75
    new = (1 - z) * n + z * h
    swapped = z * n + (1 - z) * h
    fig, ax = canvas(2.3)
    ax.plot([0.36, 0.9], [0, 0], color=c.line, lw=1.0)
    ax.plot([h, n], [0, 0], color=c.green, lw=3.0, solid_capstyle="butt")
    for x, text, color, y, ha in (
        (h, "old state h = 0.5", c.ink, -0.45, "right"),
        (n, "candidate n = tanh 0.75 = 0.6351", c.ink, 0.4, "left"),
        (new, "new state h' = 0.5338", c.green, 0.8, "right"),
        (swapped, "gates swapped: 0.6014", c.muted, -0.45, "left"),
        (math.tanh(1.25), "Cho's n = 0.8483", c.muted, 0.8, "right"),
    ):
        hollow = color == c.muted
        ax.plot([x, x], [0, y * 0.82], color=c.line, lw=0.7)
        dot(ax, x, 0, color, size=7, hollow=hollow)
        note(ax, text, (x, y), ha=ha, color=color, size=10)
    note(
        ax,
        "z = 0.75 keeps three quarters of h: h' sits a quarter of the way to n",
        (0.63, -1.0),
        color=c.muted,
        size=9.5,
    )
    bare(ax)
    ax.set(xlim=(0.32, 0.94), ylim=(-1.15, 1.0))
    return fig


@figure("09-recurrent-networks", "bidirectional-reversal")
def bidirectional_reversal(c):
    fig, axes = canvas(2.6, ncols=3)
    batches = [
        ("padded batch", [["a", "d", "e"], ["b", ".", "f"], ["c", ".", "."]]),
        ("reversal_index", [["c", "d", "f"], ["b", ".", "e"], ["a", ".", "."]]),
        ("x[::-1], wrong", [["c", ".", "."], ["b", ".", "f"], ["a", "d", "e"]]),
    ]
    for ax, (title, rows) in zip(axes, batches):
        bare(ax)
        for t, row in enumerate(rows):
            for b, ch in enumerate(row):
                pad = ch == "."
                wrong = title.startswith("x") and not pad and (b > 0)
                fill = c.paper if pad else (tint(c.gold, 0.5) if wrong else tint(c.green, 0.2))
                cell(ax, b, 2 - t, 1, 1, c, "" if pad else ch, fill=fill, size=11)
            note(ax, f"t = {t}", (-0.15, 2.5 - t), ha="right", color=c.muted, size=9)
        for b in range(3):
            note(ax, f"{b}", (b + 0.5, 3.3), color=c.muted, size=9)
        ax.set_title(title, fontsize=10.5, color=c.ink, pad=16)
        ax.set(xlim=(-1.3, 3.1), ylim=(-0.1, 3.6), aspect="equal")
    fig.supxlabel(
        "columns are sequences of lengths 3, 1, 2; blank cells are padding",
        fontsize=9.5,
        color=c.muted,
    )
    return fig


@figure("09-recurrent-networks", "scalarmix-plane")
def scalarmix_plane(c):
    fig, ax = canvas(3.4, 4.4)
    r0, r1 = np.array([1, 2]), np.array([5, 6])
    mix = 0.25 * r0 + 0.75 * r1
    out = 2 * mix
    raw = 2 * math.log(3) * r1
    ax.plot([r0[0], r1[0]], [r0[1], r1[1]], color=c.line, lw=1.2)
    guide(ax, [0, out[0]], [0, out[1]], c)
    arrow(ax, mix, out, c.green, width=1.4)
    for point, text, color, offset, ha in (
        (r0, "$R^0 = (1, 2)$, weight 1/4", c.ink, (10, -6), "left"),
        (r1, "$R^1 = (5, 6)$, weight 3/4", c.ink, (8, -6), "left"),
        (mix, "mix (4, 5)", c.gold, (-8, 6), "right"),
        (out, r"$\gamma = 2$: (8, 10)", c.green, (-8, 4), "right"),
        (raw, "raw scalars as weights,\ntimes 2: (10.99, 13.18)", c.muted, (-8, 0), "right"),
    ):
        dot(ax, *point, color, size=7, hollow=color == c.muted)
        note(ax, text, point, offset, ha=ha, va="center", color=c.ink if color == c.gold else color, size=10)
    ax.set(xlim=(0, 14), ylim=(0, 14.5), aspect="equal")
    ax.set_xticks([0, 4, 8, 12])
    ax.set_yticks([0, 4, 8, 12])
    return fig


@figure("09-recurrent-networks", "tbptt-lanes")
def tbptt_lanes(c):
    fig, ax = canvas(2.5)
    bare(ax)
    shades = [tint(c.green, 0.3), tint(c.gold, 0.5), tint(c.green, 0.3)]
    for lane in range(2):
        y = (1 - lane) * 1.6
        note(ax, f"lane {lane}", (-0.3, y + 0.45), ha="right", color=c.muted, size=10)
        for k in range(10):
            window = min(k // 3, 2)
            target_only = k == 9
            fill = c.paper if target_only else shades[window]
            cell(ax, k, y, 1, 0.9, c, str(lane * 10 + k), fill=fill, size=10.5)
        for w in range(3):
            x0 = 3 * w
            ax.plot(
                [x0 + 0.1, x0 + 0.1, x0 + 3.9, x0 + 3.9],
                [y + 1.0, y + 1.15, y + 1.15, y + 1.0],
                color=c.muted,
                lw=0.8,
            )
            if lane == 0:
                note(ax, f"window {w}", (x0 + 2.0, y + 1.38), color=c.muted, size=9.5)
    note(
        ax,
        "fill: the k = 3 inputs of each window; it reads 4 tokens, and 9 and 19 are only targets",
        (5.0, -0.4),
        color=c.muted,
        size=9.5,
    )
    ax.set(xlim=(-1.6, 10.2), ylim=(-0.7, 3.2), aspect="equal")
    return fig

if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
