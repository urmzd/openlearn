#!/usr/bin/env python3
"""Draw the teaching figures of the Programming and Algorithms book.

Every figure is drawn from code, with the numbers of the lesson it sits in,
and is written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Text is converted to paths,
so the SVG does not depend on installed fonts.

Most figures here are boards of cells: arrays, bit strings, hash slots, DP
tables and small trees, laid out in data units of one cell. Diagrams of boxes
and arrows whose layout D2 can choose live in `diagrams/*.d2` beside their
lessons and are rendered by scripts/figures/d2.py.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/programming_and_algorithms.py \
        --fonts /tmp/instrument-sans
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("svg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import WIDTH, Book  # noqa: E402

BOOK = Book(
    "content/courses/programming-and-algorithms",
    salt="openlearn-programming-and-algorithms",
)
figure = BOOK.figure
MINUS = "\N{MINUS SIGN}"


# ---------- shared drawing helpers ----------


def plain_number(value, _position=None) -> str:
    return f"{value:g}".replace("-", MINUS)


def canvas(height: float = 3.4, width: float = WIDTH, **kwargs):
    fig, axes = plt.subplots(figsize=(width, height), layout="constrained", **kwargs)
    for ax in np.atleast_1d(axes).flat:
        ax.xaxis.set_major_formatter(plain_number)
        ax.yaxis.set_major_formatter(plain_number)
    return fig, axes


def board(xlim, ylim, width: float = WIDTH):
    """A bare figure whose data units keep their aspect: one unit, one cell."""
    dx, dy = xlim[1] - xlim[0], ylim[1] - ylim[0]
    fig = plt.figure(figsize=(width, width * dy / dx))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_axis_off()
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    return fig, ax


def tint(color: str, alpha: float = 0.2):
    return matplotlib.colors.to_rgba(color, alpha)


def text(ax, x, y, s, color=None, ha="center", va="center", size=None, **kw):
    return ax.text(x, y, s, color=color, ha=ha, va=va, fontsize=size, **kw)


def arrow(ax, tail, head, color, width=1.3, style="-|>", head_size=10, rad=0.0, **kw):
    ax.add_patch(
        FancyArrowPatch(
            tail,
            head,
            arrowstyle=style,
            mutation_scale=head_size,
            color=color,
            lw=width,
            shrinkA=0,
            shrinkB=0,
            connectionstyle=f"arc3,rad={rad}",
            **kw,
        )
    )


def kind_style(c, kind: str) -> dict:
    """Fill, edge and text colour for one cell role."""
    return {
        "plain": {"fc": "none", "ec": c.muted, "tc": c.ink, "ls": "-"},
        "green": {"fc": tint(c.green, 0.26), "ec": c.green, "tc": c.ink, "ls": "-"},
        "gold": {"fc": tint(c.gold, 0.5), "ec": c.gold, "tc": c.ink, "ls": "-"},
        "solid": {"fc": c.green, "ec": c.green, "tc": c.paper, "ls": "-"},
        "muted": {"fc": "none", "ec": c.muted, "tc": c.muted, "ls": (0, (2.5, 2))},
        "faint": {"fc": tint(c.muted, 0.14), "ec": c.muted, "tc": c.muted, "ls": "-"},
    }[kind]


def cell(ax, c, x, y, label="", kind="plain", w=1.0, h=1.0, size=None, lw=0.9):
    """A cell with its lower-left corner at (x, y)."""
    s = kind_style(c, kind)
    ax.add_patch(
        Rectangle((x, y), w, h, fc=s["fc"], ec=s["ec"], lw=lw, ls=s["ls"], zorder=2)
    )
    if label != "":
        text(ax, x + w / 2, y + h / 2, str(label), color=s["tc"], size=size, zorder=3)


def row(ax, c, x, y, labels, kinds=None, w=1.0, h=1.0, size=None):
    for i, label in enumerate(labels):
        kind = kinds[i] if kinds else "plain"
        cell(ax, c, x + i * w, y, label, kind, w, h, size)


def node(ax, c, x, y, label, kind="plain", r=0.42, size=None):
    s = kind_style(c, kind)
    ax.add_patch(
        Circle((x, y), r, fc=s["fc"], ec=s["ec"], lw=1.0, ls=s["ls"], zorder=3)
    )
    text(ax, x, y, label, color=s["tc"], size=size, zorder=4)


def link(ax, a, b, color, r=0.42, lw=1.0, ls="-", head=False):
    """A line between two node centres, trimmed to the circles."""
    (x0, y0), (x1, y1) = a, b
    d = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    tail = (x0 + ux * r, y0 + uy * r)
    tip = (x1 - ux * r, y1 - uy * r)
    if head:
        arrow(ax, tail, tip, color, lw, head_size=9, ls=ls)
    else:
        ax.plot(*zip(tail, tip), color=color, lw=lw, ls=ls, zorder=1)


# ---------- language primers ----------


@figure("01-language-primers", "numpy-strides")
def numpy_strides(c):
    fig, ax = board((-1.6, 12.4), (-6.6, 2.5))
    buffer_kinds = ["plain"] * 12
    buffer_kinds[1] = "gold"
    row(ax, c, 0, 0.6, range(12), buffer_kinds)
    for i in range(12):
        text(ax, i + 0.5, 0.25, str(4 * i), color=c.muted, size=8.5)
    text(ax, -0.2, 1.1, "buffer", color=c.muted, ha="right", size=10)
    text(ax, -0.2, 0.25, "byte", color=c.muted, ha="right", size=8.5)
    text(ax, 6, 2.0, "12 float32 values, 4 bytes each", color=c.muted, size=10)

    xs = np.arange(12).reshape(3, 4)
    for i in range(3):
        kinds = ["gold" if (i, j) == (0, 1) else "plain" for j in range(4)]
        row(ax, c, 0, -1.9 - i, xs[i], kinds)
    text(ax, 2, -5.3, "x: shape (3, 4)", size=10.5)
    text(ax, 2, -6.0, "strides (16, 4)", color=c.muted, size=10)
    for i in range(4):
        kinds = ["gold" if (i, j) == (1, 0) else "plain" for j in range(3)]
        row(ax, c, 7, -1.9 - i, xs.T[i], kinds)
    text(ax, 8.5, -5.3, "x.T: shape (4, 3)", size=10.5)
    text(ax, 8.5, -6.0, "strides (4, 16)", color=c.muted, size=10)
    text(ax, 5.5, -2.5, "x[0, 1]", color=c.muted, size=9.5)
    text(ax, 5.5, -3.1, "x.T[1, 0]", color=c.muted, size=9.5)
    text(ax, 5.5, -3.7, "both at byte 4", color=c.muted, size=9.5)
    return fig


@figure("01-language-primers", "struct-padding")
def struct_padding(c):
    fig, ax = board((-0.4, 16.4), (-1.6, 2.7))
    for start, end, kind in ((0, 4, "green"), (4, 8, "muted"), (8, 16, "gold")):
        cell(ax, c, start, 0, "", kind, w=end - start)
    for b in range(1, 16):
        if b not in (4, 8):
            for y0, y1 in ((0, 0.16), (0.84, 1)):
                ax.plot([b, b], [y0, y1], color=c.muted, lw=0.7, zorder=3)
    for start, end, label in (
        (0, 4, "int32_t id"),
        (4, 8, "padding"),
        (8, 16, "double score"),
    ):
        color = c.muted if label == "padding" else c.ink
        text(ax, (start + end) / 2, 0.5, label, color=color, size=10.5)
        ax.plot([start + 0.05, end - 0.05], [1.35, 1.35], color=c.muted, lw=0.8)
        ax.plot([start + 0.05] * 2, [1.2, 1.35], color=c.muted, lw=0.8)
        ax.plot([end - 0.05] * 2, [1.2, 1.35], color=c.muted, lw=0.8)
        text(
            ax, (start + end) / 2, 1.75, f"{end - start} bytes", color=c.muted, size=9.5
        )
    for offset in (0, 4, 8, 16):
        text(ax, offset, -0.45, str(offset), color=c.ink, size=10)
    for offset in (0, 8, 16):
        ax.plot([offset, offset], [-0.15, 2.3], color=c.ink, lw=1.2, zorder=4)
    text(
        ax,
        8,
        -1.15,
        "offset in bytes; dark lines are multiples of 8",
        color=c.muted,
        size=9.5,
    )
    return fig


# ---------- arrays and hashing ----------


@figure("03-arrays-hashing", "product-except-self")
def product_except_self(c):
    fig, ax = board((-4.2, 5.4), (-4.9, 1.6))
    rows = [
        ("nums", [1, 2, 3, 4], "plain"),
        ("product left", [1, 1, 2, 6], "green"),
        ("product right", [24, 12, 4, 1], "green"),
        ("answer", [24, 12, 8, 6], "plain"),
    ]
    for r, (label, values, kind) in enumerate(rows):
        y = -r * 1.5
        kinds = [kind] * 4
        if r in (1, 2, 3):
            kinds[2] = "gold"
        row(ax, c, 0, y, values, kinds)
        text(ax, -0.25, y + 0.5, label, ha="right", size=10.5)
    arrow(ax, (0.1, -0.35), (3.9, -0.35), c.muted, 1.0, head_size=8)
    text(ax, 4.15, -0.35, "pass 1", color=c.muted, ha="left", size=9)
    arrow(ax, (3.9, -1.85), (0.1, -1.85), c.muted, 1.0, head_size=8)
    text(ax, 4.15, -1.85, "pass 2", color=c.muted, ha="left", size=9)
    text(ax, 4.15, -3.85, "2 × 4 = 8", color=c.ink, ha="left", size=10)
    return fig


# ---------- two pointers ----------


@figure("04-two-pointers-sliding-window", "container-pointers")
def container_pointers(c):
    heights = [1, 8, 6, 2, 5, 4, 8, 3, 7]
    steps = [
        (0, 8, "move left: 1 < 7"),
        (1, 8, "best so far"),
        (1, 7, "move right: 3 < 8"),
    ]
    fig, axes = plt.subplots(
        3, 1, figsize=(WIDTH, 4.6), layout="constrained", sharex=True
    )
    for ax, (left, right, why) in zip(axes, steps):
        level = min(heights[left], heights[right])
        area = level * (right - left)
        ax.add_patch(
            Rectangle((left, 0), right - left, level, fc=tint(c.green, 0.22), ec="none")
        )
        for i, h in enumerate(heights):
            on = i in (left, right)
            ax.bar(
                i,
                h,
                width=0.42,
                color=c.ink if on else c.muted,
                alpha=1 if on else 0.45,
            )
        ax.set(ylim=(0, 9.8), xlim=(-0.6, 8.6), yticks=[])
        ax.spines["left"].set_visible(False)
        ax.set_xticks(range(9))
        ax.tick_params(axis="x", length=0)
        best = area == 49
        ax.text(
            -0.5,
            9.6,
            f"left {left}, right {right}:  {level} × {right - left} = {area}",
            ha="left",
            va="top",
            color=c.green if best else c.ink,
            fontsize=10.5,
        )
        ax.text(8.5, 9.6, why, ha="right", va="top", color=c.muted, fontsize=10)
    axes[-1].set_xlabel("index")
    return fig


# ---------- binary search ----------


@figure("05-binary-search", "rotated-search")
def rotated_search(c):
    arr = [4, 5, 6, 7, 0, 1, 2]
    steps = [
        (0, 6, 3, (0, 3), "4 to 7 sorted, 0 not in it: go right"),
        (4, 6, 5, (4, 5), "0 to 1 sorted, 0 in it: go left"),
        (4, 4, 4, (4, 4), "arr[4] = 0: found"),
    ]
    fig, ax = board((-0.4, 13.2), (-6.3, 1.9))
    for i in range(7):
        text(ax, i + 0.5, 1.45, str(i), color=c.muted, size=9)
    for r, (lo, hi, mid, (s0, s1), note) in enumerate(steps):
        y = -r * 2.4
        for i, v in enumerate(arr):
            if i < lo or i > hi:
                kind = "muted"
            elif i == mid:
                kind = "gold"
            elif s0 <= i <= s1:
                kind = "green"
            else:
                kind = "plain"
            cell(ax, c, i, y, v, kind)
        text(ax, 7.4, y + 0.72, f"left {lo}, mid {mid}, right {hi}", ha="left", size=10)
        text(ax, 7.4, y + 0.2, note, color=c.muted, ha="left", size=9.5)
    return fig


# ---------- linked lists ----------


def list_node(ax, c, x, y, value, kind="plain", flipped=False):
    """A list node, 1.6 by 0.8: a value box and a next box. A flipped node
    has its next box on the left, so a pointer to the left leaves straight."""
    nx, vx = (x, x + 0.6) if flipped else (x + 1.0, x)
    cell(ax, c, vx, y, value, kind, w=1.0, h=0.8)
    cell(ax, c, nx, y, "", kind, w=0.6, h=0.8)
    return (nx + 0.3, y + 0.4)


@figure("06-linked-lists", "list-reversal")
def list_reversal(c):
    fig, ax = board((-1.9, 12.6), (-6.65, 2.25))
    xs = [1.4 + 2.6 * i for i in range(4)]
    states = [("start", 0), ("after two steps", 2), ("done", 4)]
    for r, (label, done) in enumerate(states):
        y = -r * 3.15
        text(ax, -1.8, y + 1.95, label, ha="left", color=c.muted, size=10)
        none_left = (-0.9, y + 0.4)
        text(ax, *none_left, "None", color=c.muted, size=9.5)
        none_right = (xs[-1] + 2.5, y + 0.4)
        for i, x in enumerate(xs):
            reversed_ = i < done
            mid = list_node(
                ax, c, x, y, i + 1, "green" if reversed_ else "plain", reversed_
            )
            if reversed_:
                head = (
                    (xs[i - 1] + 1.6, y + 0.4) if i else (none_left[0] + 0.45, y + 0.4)
                )
                arrow(ax, mid, head, c.green, 1.2, head_size=8)
            else:
                target = (
                    (xs[i + 1], y + 0.4) if i < 3 else (none_right[0] - 0.45, y + 0.4)
                )
                arrow(ax, mid, target, c.ink, 1.1, head_size=8)
        if done < 4:
            text(ax, *none_right, "None", color=c.muted, size=9.5)
        pointers = {
            0: [("curr", 0)],
            2: [("prev", 1), ("curr", 2)],
            4: [("prev, the new head", 3)],
        }[done]
        for name, i in pointers:
            x = xs[i] + 0.5
            color = c.gold if name.startswith("prev") else c.ink
            text(ax, x, y + 1.45, name, color=color, size=10)
            arrow(ax, (x, y + 1.2), (x, y + 0.85), color, 1.1, head_size=7)
        if done == 0:
            text(ax, none_left[0], y + 1.45, "prev", color=c.gold, size=10)
            arrow(
                ax,
                (none_left[0], y + 1.2),
                (none_left[0], y + 0.7),
                c.gold,
                1.1,
                head_size=7,
            )
    return fig


# ---------- trees ----------


def tree(
    ax, c, positions, edges, labels, kinds=None, r=0.42, size=None, edge_kinds=None
):
    for a, b in edges:
        style = (edge_kinds or {}).get((a, b), "plain")
        color = {"plain": c.muted, "green": c.green, "muted": c.muted}[style]
        ls = (0, (2.5, 2)) if style == "muted" else "-"
        link(
            ax,
            positions[a],
            positions[b],
            color,
            r,
            lw=1.4 if style == "green" else 1.0,
            ls=ls,
        )
    for key, (x, y) in positions.items():
        node(ax, c, x, y, labels[key], (kinds or {}).get(key, "plain"), r, size)


@figure("07-trees", "avl-double-rotation")
def avl_double_rotation(c):
    fig, ax = board((-0.6, 13.2), (-3.7, 1.25))
    panels = [
        (
            0.9,
            {1: (0, 0), 9: (1, -1.25), 2: (0.3, -2.5)},
            [(1, 9), (9, 2)],
            {1: "−2", 9: "+1", 2: "0"},
        ),
        (
            5.5,
            {1: (0, 0), 2: (0.9, -1.25), 9: (1.8, -2.5)},
            [(1, 2), (2, 9)],
            {1: "−2", 2: "−1", 9: "0"},
        ),
        (
            10.9,
            {2: (0, 0), 1: (-1.0, -1.25), 9: (1.0, -1.25)},
            [(2, 1), (2, 9)],
            {2: "0", 1: "0", 9: "0"},
        ),
    ]
    for p, (x0, pos, edges, bf) in enumerate(panels):
        shifted = {k: (x0 + x, y) for k, (x, y) in pos.items()}
        kinds = {k: "gold" for k in bf if bf[k].startswith("−2")}
        if p == 2:
            kinds = {2: "green"}
        tree(ax, c, shifted, edges, {k: str(k) for k in pos}, kinds)
        for k, (x, y) in shifted.items():
            text(ax, x + 0.55, y + 0.35, bf[k], color=c.muted, size=9, ha="left")
    arrow(ax, (3.15, -0.9), (4.95, -0.9), c.ink, 1.1, head_size=8)
    text(ax, 4.05, -0.45, "rotate right", size=9.5)
    text(ax, 4.05, -1.35, "at 9", size=9.5)
    arrow(ax, (7.95, -0.9), (9.45, -0.9), c.ink, 1.1, head_size=8)
    text(ax, 8.7, -0.45, "rotate left", size=9.5)
    text(ax, 8.7, -1.35, "at 1", size=9.5)
    text(
        ax,
        6.3,
        -3.35,
        "small numbers: balance factor, left height minus right height",
        color=c.muted,
        size=9.5,
    )
    return fig


# ---------- graphs ----------

GRAPH_POS = {
    "A": (2.0, 0.0),
    "B": (1.0, -1.3),
    "C": (3.0, -1.3),
    "D": (0.3, -2.6),
    "E": (1.7, -2.6),
    "F": (3.3, -2.6),
    "G": (2.5, -3.9),
}
GRAPH_EDGES = [
    ("A", "B"),
    ("A", "C"),
    ("B", "D"),
    ("B", "E"),
    ("C", "F"),
    ("E", "G"),
    ("F", "G"),
]


@figure("08-graphs", "bfs-and-dfs")
def bfs_and_dfs(c):
    fig, ax = board((-1.0, 9.8), (-5.4, 1.1))
    bfs = {"A": 0, "B": 1, "C": 1, "D": 2, "E": 2, "F": 2, "G": 3}
    bfs_tree = {("A", "B"), ("A", "C"), ("B", "D"), ("B", "E"), ("C", "F"), ("E", "G")}
    dfs_order = ["A", "B", "D", "E", "G", "F", "C"]
    dfs_tree = {("A", "B"), ("B", "D"), ("B", "E"), ("E", "G"), ("F", "G"), ("C", "F")}

    def panel(x0, labels, tree_edges, kinds, caption):
        pos = {k: (x0 + x, y) for k, (x, y) in GRAPH_POS.items()}
        for a, b in GRAPH_EDGES:
            on = (a, b) in tree_edges
            link(
                ax,
                pos[a],
                pos[b],
                c.green if on else c.muted,
                0.36,
                1.6 if on else 0.9,
                "-" if on else (0, (2.5, 2)),
            )
        for k, (x, y) in pos.items():
            node(ax, c, x, y, k, kinds.get(k, "plain"), 0.36)
            text(ax, x + 0.5, y + 0.32, labels[k], color=c.muted, size=9.5, ha="left")
        text(ax, x0 + 1.8, -4.85, caption, size=10)

    panel(
        0,
        {k: str(v) for k, v in bfs.items()},
        bfs_tree,
        {"A": "green"},
        "BFS: distance from A",
    )
    panel(
        5.4,
        {k: str(dfs_order.index(k) + 1) for k in GRAPH_POS},
        dfs_tree,
        {"A": "green"},
        "DFS: visit order",
    )
    return fig


# ---------- dynamic programming ----------


@figure("09-dynamic-programming", "fibonacci-calls")
def fibonacci_calls(c):
    positions, labels, edges, kinds = {}, {}, [], {}
    seen = set()
    leaf_x = [0]

    def build(n, depth, path, covered):
        key = path
        labels[key] = f"f({n})"
        repeat = n in seen and n > 1
        if covered:
            kinds[key] = "muted"
        elif repeat:
            kinds[key] = "gold"
        seen.add(n)
        if n <= 1:
            x = leaf_x[0]
            leaf_x[0] += 1
        else:
            left = build(n - 1, depth + 1, path + "L", covered or repeat)
            right = build(n - 2, depth + 1, path + "R", covered or repeat)
            edges.extend([(key, path + "L"), (key, path + "R")])
            x = (positions[path + "L"][0] + positions[path + "R"][0]) / 2
        positions[key] = (x, -depth * 1.15)
        return key

    build(5, 0, "", False)
    fig, ax = board((-0.7, 7.7), (-5.7, 0.6))
    edge_kinds = {(a, b): "muted" for a, b in edges if kinds.get(b) == "muted"}
    tree(ax, c, positions, edges, labels, kinds, r=0.4, size=9.5, edge_kinds=edge_kinds)
    text(
        ax,
        3.5,
        -5.35,
        "gold: a call made before; dashed: work memoization skips",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure("09-dynamic-programming", "edit-distance-table")
def edit_distance_table(c):
    a, b = "horse", "ros"
    m = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            if i == 0 or j == 0:
                m[i][j] = i + j
            else:
                m[i][j] = min(
                    m[i - 1][j] + 1,
                    m[i][j - 1] + 1,
                    m[i - 1][j - 1] + (a[i - 1] != b[j - 1]),
                )
    fig, ax = board((-1.3, 8.2), (-6.5, 1.3))
    for j, ch in enumerate(" " + b):
        text(ax, j + 0.5, 0.45, ch if ch != " " else "", size=11)
    for i, ch in enumerate(" " + a):
        text(ax, -0.4, -i - 0.5, ch if ch != " " else "", size=11)
    for i in range(len(a) + 1):
        for j in range(len(b) + 1):
            kind = "plain"
            if i == 0 or j == 0:
                kind = "faint"
            if (i, j) == (2, 2):
                kind = "green"
            if (i, j) == (len(a), len(b)):
                kind = "gold"
            cell(ax, c, j, -i - 1, m[i][j], kind)
    for tail, head in (
        ((1.75, -1.75), (2.15, -2.15)),
        ((2.5, -1.75), (2.5, -2.08)),
        ((1.75, -2.5), (2.08, -2.5)),
    ):
        arrow(ax, tail, head, c.green, 1.1, head_size=7)
    text(ax, 4.6, -1.7, "o matches o:", ha="left", size=10)
    text(ax, 4.6, -2.3, "take the diagonal, 0 + 0", ha="left", color=c.muted, size=9.5)
    text(ax, 4.6, -5.3, "distance 3", ha="left", size=10)
    text(ax, 4.6, -5.9, "fill row by row", ha="left", color=c.muted, size=9.5)
    return fig


# ---------- greedy ----------


@figure("10-greedy", "interval-schedule")
def interval_schedule(c):
    intervals = [(1, 4), (3, 5), (0, 6), (5, 7), (3, 9), (5, 9), (6, 10), (8, 11)]
    intervals.sort(key=lambda iv: iv[1])
    fig, ax = canvas(3.3)
    end = -math.inf
    for r, (s, f) in enumerate(intervals):
        y = len(intervals) - 1 - r
        take = s >= end
        if take:
            end = f
            ax.axvline(f, color=c.green, lw=0.8, ls=(0, (3, 3)), zorder=0)
        ax.barh(
            y,
            f - s,
            left=s,
            height=0.56,
            color=tint(c.green, 0.85) if take else tint(c.muted, 0.28),
            edgecolor=c.green if take else c.muted,
            lw=0.8,
        )
        ax.text(
            f + 0.15,
            y,
            f"({s}, {f})",
            va="center",
            ha="left",
            fontsize=9.5,
            color=c.ink if take else c.muted,
        )
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set(xlim=(-0.2, 12.6), xticks=range(0, 13, 2))
    ax.set_xlabel("time; sorted by end, earliest end at the top")
    return fig


# ---------- math and bits ----------


@figure("12-math-bit", "lowest-set-bit")
def lowest_set_bit(c):
    rows = [
        ("x", 12),
        ("x − 1", 11),
        ("x & (x − 1)", 8),
        ("−x", -12),
        ("x & (−x)", 4),
    ]
    fig, ax = board((-3.9, 10.4), (-5.5, 1.5))
    for b in range(8):
        text(ax, b + 0.5, 1.05, str(7 - b), color=c.muted, size=9)
    for r, (label, value) in enumerate(rows):
        y = -r * 1.1 - 0.15
        bits = format(value & 0xFF, "08b")
        for b, bit in enumerate(bits):
            kind = "gold" if b == 5 else "plain"
            if bit == "1" and b != 5:
                kind = "green"
            cell(ax, c, b, y, bit, kind, h=0.9)
        text(ax, -0.25, y + 0.45, label, ha="right", size=10.5)
        shown = str(value).replace("-", MINUS)
        text(ax, 8.3, y + 0.45, shown, ha="left", size=10.5)
    text(
        ax,
        3.2,
        -5.2,
        "bit 2, the lowest set bit of 12, in gold; low 8 bits shown",
        color=c.muted,
        size=9.5,
    )
    return fig


# ---------- recursion ----------


@figure("13-recursion-divide-conquer", "merge-sort-levels")
def merge_sort_levels(c):
    fig, ax = board((-1.3, 12.6), (-6.5, 1.0))
    labels = ["n", "n/2", "n/4", "n/8"]
    work = ["n", "2 · n/2 = n", "4 · n/4 = n", "8 · n/8 = n"]
    for level in range(4):
        parts = 2**level
        w = 8 / parts
        y = -level * 1.25
        for p in range(parts):
            cell(
                ax,
                c,
                p * w + 0.04,
                y,
                labels[level],
                "green" if level == 0 else "plain",
                w=w - 0.08,
                h=0.8,
                size=9.5 if level < 3 else 8.5,
            )
        text(ax, 8.4, y + 0.4, work[level], ha="left", size=10)
    y = -5.55
    for p in range(32):
        cell(ax, c, p * 0.25 + 0.02, y, "", "faint", w=0.21, h=0.8)
    text(ax, 8.4, y + 0.4, "n · 1 = n", ha="left", size=10)
    text(ax, 4, -4.3, "…", color=c.muted, size=12)
    ax.plot([-0.45, -0.45], [0.8, -5.55], color=c.muted, lw=0.9)
    text(ax, -0.85, -2.4, r"$\log_2 n$ levels", rotation=90, color=c.muted, size=10)
    return fig


# ---------- probabilistic structures ----------


@figure("14-probabilistic-structures", "bloom-false-positive-rate")
def bloom_false_positive_rate(c):
    fig, ax = canvas(3.2)
    k = np.linspace(1, 14, 300)
    p = (1 - np.exp(-k / 10)) ** k * 100
    ax.plot(k, p, color=c.green)
    ks = np.arange(1, 15)
    ax.plot(ks, (1 - np.exp(-ks / 10)) ** ks * 100, "o", ms=3.5, color=c.ink, zorder=5)
    best = 10 * math.log(2)
    pb = (1 - math.exp(-best / 10)) ** best * 100
    ax.axvline(best, color=c.muted, lw=0.8, ls=(0, (3, 3)))
    ax.text(
        best + 0.25,
        3.4,
        r"$k = \frac{m}{n} \ln 2 \approx 6.9$" "\n" r"$p \approx 0.82\%$",
        ha="left",
        va="center",
        fontsize=10,
    )
    ax.plot([best], [pb], "o", ms=6, color=c.gold, zorder=6)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10])
    ax.set_yticklabels(["0.5%", "1%", "2%", "5%", "10%"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set(xlim=(0.5, 14.5), ylim=(0.5, 12))
    ax.set_xticks([1, 2, 4, 6, 7, 8, 10, 12, 14])
    ax.set_xlabel("hash functions, $k$ (with $m/n = 10$ bits per element)")
    ax.set_ylabel("false-positive rate, $p$")
    return fig


# ---------- systems data structures ----------

SYSTEMS = "15-systems-data-structures"


@figure(SYSTEMS, "vec-growth-copies")
def vec_growth_copies(c):
    n = np.arange(0, 65)

    def copies(step):
        total, cap, out = 0, 0, []
        for push in range(1, 65):
            length = push - 1
            if length == cap:
                total += length
                cap = 4 if cap == 0 else step(cap)
            out.append(total)
        return np.array([0] + out)

    doubling = copies(lambda cap: 2 * cap)
    constant = copies(lambda cap: cap + 4)
    fig, ax = canvas(3.3)
    ax.plot(n, 2 * n, color=c.muted, lw=1.0, ls=(0, (3, 3)))
    ax.step(n, constant, where="post", color=c.gold, lw=1.8)
    ax.step(n, doubling, where="post", color=c.green, lw=1.8)
    ax.text(
        44,
        400,
        "constant step of 4: 480",
        color=c.ink,
        va="center",
        ha="right",
        fontsize=10,
    )
    ax.text(
        64,
        doubling[-1] - 12,
        "doubling from 4: 60",
        color=c.green,
        va="top",
        ha="right",
        fontsize=10,
    )
    ax.text(40, 2 * 40 + 14, "$2n$", color=c.muted, ha="right", fontsize=10)
    ax.set(xlim=(0, 66), ylim=(0, 520))
    ax.set_xticks([0, 5, 9, 17, 33, 64])
    ax.set_yticks([0, 60, 128, 240, 480])
    ax.set_xlabel("pushes, $n$")
    ax.set_ylabel("element copies so far")
    return fig


@figure(SYSTEMS, "swiss-swar-match")
def swiss_swar_match(c):
    w = ["2A", "80", "13", "2A", "FE", "05", "2A", "80"]
    fig, ax = board((-3.6, 8.3), (-4.0, 1.6))
    for i in range(8):
        text(ax, i + 0.5, 1.2, str(i), color=c.muted, size=9)
    kinds = []
    for byte in w:
        kinds.append({"80": "muted", "FE": "faint"}.get(byte, "plain"))
    row(ax, c, 0, 0, w, kinds)
    text(ax, -0.25, 0.5, "control bytes", ha="right", size=10)
    match = ["gold" if b == "2A" else "plain" for b in w]
    row(ax, c, 0, -1.3, ["80" if b == "2A" else "00" for b in w], match)
    text(ax, -0.25, -0.8, r"match $H_2$ = 2A", ha="right", size=10)
    empty = ["green" if b == "80" else "plain" for b in w]
    row(ax, c, 0, -2.6, ["80" if b == "80" else "00" for b in w], empty)
    text(ax, -0.25, -2.1, "EMPTY", ha="right", size=10)
    text(
        ax,
        2.35,
        -3.4,
        "dashed: EMPTY (80); shaded: DELETED (FE)",
        color=c.muted,
        size=9.5,
    )
    return fig


@figure(SYSTEMS, "robin-hood-insert")
def robin_hood_insert(c):
    fig, ax = board((-4.3, 8.4), (-4.7, 1.75))
    for i in range(8):
        text(ax, i + 0.5, 1.35, str(i), color=c.muted, size=9)
    states = [
        ("A, B, C in", ["", "", "A(0)", "B(1)", "C(1)", "", "", ""], {}),
        (
            "D, Robin Hood",
            ["", "", "A(0)", "B(1)", "D(2)", "C(2)", "", ""],
            {4: "green", 5: "gold"},
        ),
        (
            "D, plain probing",
            ["", "", "A(0)", "B(1)", "C(1)", "D(3)", "", ""],
            {5: "gold"},
        ),
    ]
    for r, (label, slots, marks) in enumerate(states):
        y = -r * 1.9
        for i, s in enumerate(slots):
            kind = marks.get(i, "plain" if s else "muted")
            cell(ax, c, i, y, s, kind, size=9.5)
        text(ax, -0.25, y + 0.5, label, ha="right", size=10)
    text(
        ax,
        0,
        -1.9 - 0.4,
        "longest probe reads 3 slots",
        color=c.ink,
        size=9.5,
        ha="left",
    )
    text(
        ax,
        0,
        -3.8 - 0.4,
        "longest probe reads 4 slots",
        color=c.muted,
        size=9.5,
        ha="left",
    )
    arrow(ax, (4.75, -1.9 + 1.0), (5.3, -1.9 + 1.0), c.gold, 1.0, head_size=7, rad=-0.6)
    return fig


@figure(SYSTEMS, "heap-as-array")
def heap_as_array(c):
    values = [1, 3, 2, 5, 9, 8]
    pos = {
        0: (3.5, 0),
        1: (1.75, -1.2),
        2: (5.25, -1.2),
        3: (0.85, -2.4),
        4: (2.65, -2.4),
        5: (4.35, -2.4),
    }
    fig, ax = board((-1.4, 8.4), (-6.4, 0.6))
    edges = [(0, 1), (0, 2), (1, 3), (1, 4), (2, 5)]
    tree(ax, c, pos, edges, {i: str(v) for i, v in enumerate(values)}, {0: "green"})
    for i, (x, y) in pos.items():
        text(ax, x, y - 0.66, str(i), color=c.muted, size=8.5)
    kinds = ["green"] + ["plain"] * 5
    kinds[1] = "gold"
    kinds[3] = kinds[4] = "faint"
    row(ax, c, 1, -4.9, values, kinds)
    for i in range(6):
        text(ax, i + 1.5, -5.2, str(i), color=c.muted, size=9)
    text(ax, 0.75, -4.4, "array", ha="right", color=c.muted, size=10)
    arrow(ax, (2.5, -3.9), (4.4, -3.9), c.gold, 1.0, head_size=7, rad=-0.45)
    arrow(ax, (2.5, -3.9), (5.4, -3.9), c.gold, 1.0, head_size=7, rad=-0.45)
    text(
        ax,
        3.5,
        -5.95,
        "children of index 1: 2 × 1 + 1 = 3 and 2 × 1 + 2 = 4",
        size=9.5,
        color=c.muted,
    )
    return fig


@figure(SYSTEMS, "bloom-bits")
def bloom_bits(c):
    fig, ax = board((-0.6, 20.6), (-4.0, 3.0))
    cat, dog, bird = (11, 14, 17), (13, 0, 3), (14, 7, 16)
    for i in range(20):
        kind = "green" if i in cat else "gold" if i in dog else "plain"
        cell(ax, c, i, 0, "1" if kind != "plain" else "0", kind, size=9)
        if i % 2 == 0 or i == 19:
            text(ax, i + 0.5, -0.35, str(i), color=c.muted, size=8)
    for b in (0, 8, 16):
        ax.plot([b, b], [-0.1, 1.25], color=c.ink, lw=1.3, zorder=4)
    for label, bits, color, x in (
        ("cat", cat, c.green, 14.5),
        ("dog", dog, c.gold, 6.0),
    ):
        text(ax, x, 2.55, label, color=c.ink, size=10.5)
        for bit in bits:
            arrow(ax, (x, 2.25), (bit + 0.5, 1.08), color, 1.0, head_size=7)
    text(ax, 10.5, -2.95, "bird", size=10.5)
    for bit in bird:
        arrow(
            ax,
            (10.5, -2.65),
            (bit + 0.5, -0.6),
            c.ink if bit == 7 else c.muted,
            0.9,
            head_size=7,
        )
    text(
        ax,
        10.5,
        -3.6,
        "bird probes 14, 7, 16; bit 7 is 0, so bird is absent",
        color=c.muted,
        size=9.5,
    )
    for start, byte in ((0, "09"), (8, "68"), (16, "02")):
        width = 8 if start < 16 else 4
        text(ax, start + width / 2, -1.0, f"byte {byte}", color=c.muted, size=9)
    return fig


@figure(SYSTEMS, "hash-ring")
def hash_ring(c):
    fig, ax = board((-2.25, 2.25), (-1.95, 1.75), width=4.4)
    colors = {"a": c.green, "b": c.gold, "c": c.ink}

    def at(pos, radius=1.0):
        angle = math.pi / 2 - 2 * math.pi * pos / 100
        return radius * math.cos(angle), radius * math.sin(angle)

    t = np.linspace(0, 2 * math.pi, 300)
    ax.plot(np.cos(t), np.sin(t), color=c.muted, lw=1.0)
    for p in (0, 25, 50, 75):
        x, y = at(p, 0.86)
        text(ax, x, y, str(p), color=c.muted, size=8.5)
    for label, pos in (
        ("a#0", 10),
        ("b#0", 30),
        ("c#0", 50),
        ("a#1", 60),
        ("b#1", 80),
        ("c#1", 95),
    ):
        x, y = at(pos)
        ax.plot([x], [y], "o", ms=9, color=colors[label[0]], zorder=5)
        lx, ly = at(pos, 1.32)
        text(ax, lx, ly, f"{label}: {pos}", size=9.5)
    for key, h, owner in (
        ("k1", 5, 10),
        ("k2", 55, 60),
        ("k3", 85, 95),
        ("k4", 97, 110),
        ("k5", 30, 30),
    ):
        x, y = at(h, 0.72)
        ax.plot([x], [y], "o", ms=4.5, color=c.ink, mfc="none", zorder=5)
        lx, ly = at(h, 0.52)
        text(ax, lx, ly, key, size=9)
        if owner != h:
            steps = np.linspace(h, owner, 30)
            pts = np.array([at(s, 0.72 + 0.26 * (s - h) / (owner - h)) for s in steps])
            ax.plot(pts[:-3, 0], pts[:-3, 1], color=c.muted, lw=0.9)
            arrow(ax, tuple(pts[-4]), at(owner % 100, 0.95), c.muted, 0.9, head_size=6)
    text(
        ax,
        0,
        -1.72,
        r"each key goes clockwise to the first point $\geq h$",
        color=c.muted,
        size=9,
    )
    return fig


@figure(SYSTEMS, "lru-sentinel")
def lru_sentinel(c):
    fig, ax = board((-0.6, 11.6), (-2.6, 2.4))
    names = ["head", "B", "C", "A"]
    xs = [0, 3, 6, 9]
    for x, name in zip(xs, names):
        kind = "muted" if name == "head" else "plain"
        cell(ax, c, x, 0, name, kind, w=2.0, h=1.0, size=10.5)
    for i in range(3):
        arrow(ax, (xs[i] + 2.0, 0.72), (xs[i + 1], 0.72), c.ink, 1.1, head_size=8)
        arrow(ax, (xs[i + 1], 0.28), (xs[i] + 2.0, 0.28), c.muted, 1.0, head_size=7)
    text(ax, 5.5, 1.05, "next", color=c.ink, size=9)
    text(ax, 5.5, -0.05, "prev", color=c.muted, size=9)
    arrow(ax, (10.0, 1.0), (1.0, 1.0), c.ink, 1.1, head_size=8, rad=0.28)
    arrow(ax, (1.0, 0.0), (10.0, 0.0), c.muted, 1.0, head_size=7, rad=0.28)
    text(ax, 4.0, -1.55, "head.next: B, the oldest", color=c.ink, size=10)
    text(ax, 4.0, -2.15, "head.prev: A, the most recent", color=c.ink, size=10)
    return fig


# ---------- C and C++ ----------


@figure("18-c/02-hash-map", "tombstone-probe")
def tombstone_probe(c):
    fig, ax = board((-4.3, 8.4), (-3.6, 2.2))
    for i in range(8):
        text(ax, i + 0.5, 1.85, str(i), color=c.muted, size=9)
    rows = [
        (
            "delete B by clearing",
            ["", "", "A", "", "C", "", "", ""],
            {3: "muted"},
            "lookup C stops at 3: lost",
        ),
        (
            "delete B by tombstone",
            ["", "", "A", "TOMB", "C", "", "", ""],
            {3: "faint", 4: "green"},
            "lookup C passes 3: found",
        ),
    ]
    for r, (label, slots, marks, note) in enumerate(rows):
        y = -r * 2.6
        for i, s in enumerate(slots):
            kind = marks.get(i, "plain" if s else "muted")
            cell(ax, c, i, y, s, kind, size=9.5 if s == "TOMB" else None)
        text(ax, -0.25, y + 0.5, label, ha="right", size=10)
        stop = 3 if r == 0 else 4
        for i in range(2, stop):
            arrow(
                ax,
                (i + 0.55, y + 1.12),
                (i + 1.45, y + 1.12),
                c.gold if r == 0 else c.green,
                1.0,
                head_size=7,
                rad=-0.5,
            )
        text(ax, 2.5, y - 0.4, note, color=c.ink, size=9.5, ha="left")
    return fig


@figure("19-cpp/10-pool-allocator", "pool-free-list")
def pool_free_list(c):
    fig, ax = board((-1.6, 13.0), (-2.4, 2.6))
    for i in range(6):
        used = i < 2
        cell(
            ax,
            c,
            i * 2,
            0,
            "in use" if used else "next",
            "green" if used else "plain",
            w=2.0,
            h=1.0,
            size=9.5,
        )
        text(ax, i * 2 + 1, -0.35, f"block {i}", color=c.muted, size=8.5)
    for i in range(2, 5):
        arrow(
            ax,
            (i * 2 + 1.4, 1.0),
            (i * 2 + 2.6, 1.0),
            c.ink,
            1.0,
            head_size=7,
            rad=-0.55,
        )
    arrow(ax, (11.4, 1.0), (12.4, 1.75), c.ink, 1.0, head_size=7, rad=-0.4)
    text(ax, 12.45, 2.05, "null", color=c.muted, size=9.5)
    text(ax, 3.4, 2.1, "head", color=c.gold, size=10.5, ha="right")
    arrow(ax, (3.5, 2.05), (4.9, 1.05), c.gold, 1.2, head_size=8)
    text(
        ax,
        6,
        -1.35,
        "one chunk; each free block stores the address of the next",
        color=c.muted,
        size=9.5,
    )
    text(
        ax,
        6,
        -1.95,
        "allocate: pop the head; free: push the block",
        color=c.muted,
        size=9.5,
    )
    return fig


# ---------- order book ----------


@figure("27-case-study-order-book", "order-book-sweep")
def order_book_sweep(c):
    fig, axes = plt.subplots(
        1, 2, figsize=(WIDTH, 2.7), layout="constrained", sharey=True
    )
    prices = [8, 9, 10]
    books = [
        ("before order 3", {10: ("ask", 60, "#1"), 9: ("ask", 40, "#2")}),
        ("after orders 3 and 4", {10: ("ask", 20, "#1"), 8: ("bid", 50, "#4")}),
    ]
    for ax, (title, levels) in zip(axes, books):
        ax.axvline(0, color=c.muted, lw=0.8)
        for price in prices:
            if price not in levels:
                continue
            side, qty, oid = levels[price]
            sign = 1 if side == "ask" else -1
            color = c.gold if side == "ask" else c.green
            ax.barh(
                price,
                sign * qty,
                height=0.55,
                color=tint(color, 0.85),
                edgecolor=color,
                lw=0.8,
            )
            ax.text(
                sign * (qty + 4),
                price,
                f"{qty} {oid}",
                va="center",
                ha="left" if sign > 0 else "right",
                fontsize=9.5,
            )
        ax.set(xlim=(-75, 85), xticks=[-50, 0, 50])
        ax.set_xticklabels(["50", "0", "50"])
        ax.set_title(title, fontsize=10, color=c.ink)
        ax.text(-72, 10.55, "bids", color=c.green, fontsize=9.5, ha="left")
        ax.text(82, 10.55, "asks", color=c.gold, fontsize=9.5, ha="right")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(prices)
    axes[0].set_ylim(7.5, 10.9)
    axes[0].set_ylabel("price")
    for ax in axes:
        ax.set_xlabel("quantity")
    return fig


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
