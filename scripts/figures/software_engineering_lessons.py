#!/usr/bin/env python3
"""Draw the lesson figures of the Software Engineering book.

The chapter figures are in software_engineering.py; this script draws the figures that
belong to single lessons. Every figure uses the numbers of its lesson and is
written twice beside that lesson:

    <lesson dir>/figures/<name>.svg       for light surfaces
    <lesson dir>/figures/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces (see apps/web/scripts/figures.mjs). Diagrams of boxes and
arrows are D2 sources in the lessons' diagrams/ folders instead.

Labels use Instrument Sans, the reader's text face, through brand.py; see
scripts/figures/brand.py for the font download. Run:

    uv run --group figures python scripts/figures/software_engineering_lessons.py \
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
    "content/courses/software-engineering",
    salt="openlearn-software-engineering-lessons",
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


# ---------- 03 testing (agent A) ----------


def cell(ax, x, y, text, c, w=0.9, h=0.62, fill=None, edge=None, color=None, **kw):
    """A labelled box centred on (x, y), for the grids of this section."""
    ax.add_patch(
        plt.Rectangle(
            (x - w / 2, y - h / 2),
            w,
            h,
            fc=fill or "none",
            ec=edge or c.line,
            lw=kw.pop("lw", 1.1),
            ls=kw.pop("ls", "-"),
            zorder=2,
        )
    )
    note(ax, text, (x, y), color=color or c.ink, zorder=3, **kw)


@figure("03-testing", "mutant-nth-evaluations")
def mutant_nth_evaluations(c):
    fig, ax = canvas(2.6)
    bare(ax)
    rows = [
        (1.0, "correct", [False, True, False, False]),
        (0.0, "mutant n < nth", [False, True, True, True]),
    ]
    for x in range(4):
        note(ax, f"{x + 1}", (x, 1.5), color=c.muted)
    note(ax, "evaluation", (-0.55, 1.5), color=c.muted, ha="right")
    for y, name, fired in rows:
        note(ax, name, (-0.55, y), ha="right")
        for x, on in enumerate(fired):
            wrong = on != rows[0][2][x]
            cell(
                ax,
                x,
                y,
                str(on),
                c,
                fill=c.green if on else None,
                edge=c.gold if wrong else (c.green if on else c.line),
                color=c.paper if on else c.ink,
                lw=2.6 if wrong else 1.1,
            )
    for y, x1, color, label in (
        (-0.72, 1, c.muted, "weak test, evaluations 1 to 2: survives"),
        (-1.22, 3, c.green, "full test, evaluations 1 to 4: killed"),
    ):
        ax.plot([-0.45, x1 + 0.45], [y, y], color=color, lw=1.6)
        note(ax, label, (-0.45, y), (0, -9), color=color, ha="left")
    ax.set(xlim=(-2.75, 3.55), ylim=(-1.75, 1.75), aspect="equal")
    return fig


@figure("03-testing", "roundtrip-blind-merge")
def roundtrip_blind_merge(c):
    fig, ax = canvas(2.7)
    bare(ax)
    rows = [
        (2.0, "bytes of aaa", [(0, 1, "97"), (1, 1, "97"), (2, 1, "97")], None),
        (1.0, "leftmost tie", [(0, 2, "259"), (2, 1, "97")], "model: same ids"),
        (0.0, "rightmost tie", [(0, 1, "97"), (1, 2, "259")], "model: differs"),
    ]
    for y, name, tokens, verdict in rows:
        note(ax, name, (-0.15, y), ha="right")
        for start, width, text in tokens:
            merged = width == 2
            fill = None
            if merged:
                fill = c.green if verdict == "model: same ids" else c.gold
            cell(
                ax,
                start + width / 2,
                y,
                text,
                c,
                w=width - 0.1,
                fill=fill,
                edge=fill or c.line,
                color=c.paper if fill == c.green else (c.on_gold if fill else c.ink),
            )
        if verdict:
            note(ax, "decodes to aaa", (3.2, y), (0, 7), ha="left")
            note(ax, verdict, (3.2, y), (0, -8), ha="left", color=c.muted)
    ax.set(xlim=(-2.2, 5.2), ylim=(-0.5, 2.5), aspect="equal")
    return fig


@figure("03-testing", "gradcheck-step-error")
def gradcheck_step_error(c):
    fig, ax = canvas(3.3)
    u = 1.1e-16
    eps = np.logspace(-10, -2, 400)
    ax.loglog(eps, eps**2, color=c.muted, lw=1, ls=(0, (3, 3)))
    ax.loglog(eps, u / eps, color=c.muted, lw=1, ls=(0, (3, 3)))
    ax.loglog(eps, eps**2 + u / eps, color=c.green, lw=1.8)
    ax.axhline(1e-6, color=c.ink, lw=1.1)
    note(ax, r"tolerance $10^{-6}$", (1e-8, 1e-6), (0, 6), ha="left", va="bottom")
    note(ax, r"truncation $\epsilon^2$", (1.2e-7, 1e-13), color=c.muted, ha="right")
    note(ax, r"rounding $u/\epsilon$", (2e-10, 1e-9), color=c.muted, ha="left")
    at = 1e-6
    err = at**2 + u / at
    guide(ax, [at, at], [1e-15, err], c)
    dot(ax, at, err, c.ink)
    note(
        ax,
        r"$\epsilon = 10^{-6}$: error near $10^{-10}$",
        (at, err),
        (-8, -12),
        ha="right",
    )
    ax.set(xlim=(1e-10, 1e-2), ylim=(1e-15, 1e-3))
    ax.set_xticks([1e-10, 1e-8, 1e-6, 1e-4, 1e-2])
    ax.set_yticks([1e-15, 1e-12, 1e-9, 1e-6, 1e-3])
    ax.xaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.yaxis.set_major_formatter(matplotlib.ticker.LogFormatterMathtext())
    ax.minorticks_off()
    ax.set_xlabel(r"central-difference step $\epsilon$ (float64)")
    ax.set_ylabel("error of the quotient")
    return fig


@figure("03-testing", "survivor-verdicts")
def survivor_verdicts(c):
    fig, ax = canvas(3.5)
    bare(ax)
    columns = [
        (
            0.0,
            "equivalent: an invariant",
            [
                ("s01", "penalty is 1 either way"),
                ("s03", "domain: higher orders are 0"),
                ("s05", "dead write of the same value"),
                ("s08", "caller: n rows per resample"),
                ("s10", "domain: sum never below 0"),
            ],
        ),
        (
            1.0,
            "killable: an input",
            [
                ("s02", "tie: references of 9 and 5"),
                ("s04", "entity: &amp;"),
                ("s06", "tie: chrF of aa and acab"),
                ("s07", r"a line ending in -\n"),
                ("s09", "a pooled corpus of two"),
            ],
        ),
    ]
    w, h = 0.96, 0.8
    for x, title, rows in columns:
        killable = x > 0
        note(ax, title, (x - w / 2, 0.75), ha="left", color=c.muted)
        for i, (sid, reason) in enumerate(rows):
            y = -i
            ax.add_patch(
                plt.Rectangle(
                    (x - w / 2, y - h / 2),
                    w,
                    h,
                    fc=c.green_low if killable else "none",
                    ec=c.green if killable else c.line,
                    lw=1.1,
                    ls="-" if killable else (0, (3, 2)),
                )
            )
            note(ax, sid, (x - w / 2 + 0.03, y), ha="left")
            note(ax, reason, (x - w / 2 + 0.17, y), ha="left", color=c.muted, size=9.5)
    ax.set(xlim=(-0.5, 1.5), ylim=(-4.45, 1.0))
    return fig


@figure("03-testing", "crash-replay-timeline")
def crash_replay_timeline(c):
    fig, ax = canvas(3.2)
    lanes = {"w1": 2.0, "w2": 1.0, "effect t1": 0.0}
    for y in lanes.values():
        ax.axhline(y, color=c.rule, lw=0.8, zorder=0)
    for y, start, end in ((lanes["w1"], 0, 30), (lanes["w2"], 31, 58)):
        ax.add_patch(
            plt.Rectangle(
                (start, y - 0.22),
                end - start,
                0.44,
                fc=c.green_low,
                ec=c.green,
                lw=1.1,
                zorder=2,
            )
        )
    crash = 12
    ax.axvline(crash, color=c.gold, lw=2.2, zorder=1)
    note(ax, "power loss", (crash, 2.75), (4, 0), ha="left", color=c.muted)
    note(ax, "token 1", (6, lanes["w1"]), size=9.5, zorder=4)
    note(ax, "replayed", (21, lanes["w1"]), color=c.muted, size=9.5, zorder=4)
    note(ax, "token 2, from 31 s", (32, lanes["w2"]), ha="left", size=9.5, zorder=4)
    dot(ax, 54, lanes["w2"], c.ink)
    note(ax, "Complete", (54, lanes["w2"]), (0, -12), va="top", size=9.5)
    ax.plot([54], [lanes["w1"]], "x", ms=7, mew=2, color=c.gold, zorder=6)
    note(
        ax,
        "zombie Complete, token 1:\nErrLeaseLost",
        (60, lanes["w1"]),
        (0, 9),
        ha="right",
        va="bottom",
        size=9.5,
    )
    dot(ax, 6, lanes["effect t1"], c.green, 6.5)
    note(ax, "applied, delivery 1", (6, 0), (-6, -10), va="top", ha="left", size=9.5)
    ax.plot(
        [37],
        [0],
        "o",
        ms=6.5,
        mfc=c.paper,
        mec=c.green,
        mew=1.4,
        zorder=6,
        clip_on=False,
    )
    note(ax, "delivery 2: same key, kept", (37, 0), (0, -10), va="top", size=9.5)
    ax.set(xlim=(-2, 60), ylim=(-0.75, 3.0))
    ax.set_yticks(list(lanes.values()), list(lanes))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([0, 30])
    ax.set_xlabel("seconds after t0; one lease is 30 s")
    return fig


@figure("03-testing", "sign-flip-candidates")
def sign_flip_candidates(c):
    fig, ax = canvas(3.0)
    rows = [
        (2.6, "A", [0.03] * 5, "p = 1/32: regressed", True),
        (1.3, "B", [0.03] * 4 + [-0.01], "p = 2/32: not", False),
        (0.0, "C", [0.01] * 5, "mean below margin: not", False),
    ]
    for y, _name, diffs, verdict, bad in rows:
        ax.axhline(y, color=c.rule, lw=0.8, zorder=0, xmax=0.6)
        seen: dict[float, int] = {}
        for d in diffs:
            k = seen.get(d, 0)
            seen[d] = k + 1
            dot(ax, d, y + 0.17 * k, c.ink, 5.5)
        mean = sum(diffs) / len(diffs)
        ax.plot(
            [mean, mean],
            [y - 0.3, y - 0.08],
            color=c.green if bad else c.muted,
            lw=2.2,
        )
        note(ax, verdict, (0.045, y), (0, 0), ha="left", color=None if bad else c.muted)
    ax.axvline(0, color=c.muted, lw=0.8)
    ax.axvline(0.02, color=c.ink, lw=1.1, ymax=0.9)
    note(ax, r"margin $\delta$ = 0.02", (0.02, 3.55), (0, 0), va="bottom")
    ax.set(xlim=(-0.02, 0.1), ylim=(-0.5, 3.7))
    ax.spines["bottom"].set_bounds(-0.02, 0.04)
    ax.set_xticks([-0.01, 0, 0.01, 0.02, 0.03, 0.04])
    ax.set_yticks([2.6, 1.3, 0], ["A", "B", "C"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(r"$d_s$: candidate minus baseline bpb, five seeds")
    return fig


@figure("03-testing", "bootstrap-three-diffs")
def bootstrap_three_diffs(c):
    fig, ax = canvas(3.0)
    means = [0, 1 / 3, 2 / 3, 1]
    probs = [8 / 27, 12 / 27, 6 / 27, 1 / 27]
    labels = ["8/27", "12/27", "6/27", "1/27"]
    floor = 0.01
    for m, p, label in zip(means, probs, labels):
        edge = m in (0, 1)
        ax.plot([m, m], [floor, p], color=c.green if edge else c.muted, lw=2.2)
        dot(ax, m, p, c.green if edge else c.muted, 7)
        note(ax, label, (m, p), (0, 8), va="bottom")
    ax.axhline(0.025, color=c.ink, lw=1.1)
    note(ax, "2.5% tail", (0.5, 0.025), (0, -5), va="top")
    note(ax, "95% interval [0, 1]: contains 0", (0.5, 2.6), color=c.muted, va="top")
    ax.set_yscale("log")
    ax.set(xlim=(-0.15, 1.15), ylim=(floor, 3))
    ax.set_yticks([0.01, 0.025, 0.1, 1], ["1%", "2.5%", "10%", "100%"])
    ax.minorticks_off()
    ax.set_xticks(means, ["0", "1/3", "2/3", "1"])
    ax.set_xlabel("mean of one resample of [0, 1, 0]")
    ax.set_ylabel("probability")
    return fig


# (end of section: 03 testing (agent A))


# ---------- 07 to 12 (agent B) ----------


@figure("07-releases-and-deprecation", "deprecation-exit-clock")
def deprecation_exit_clock(c):
    fig, ax = canvas(3.3)
    last, window, quiet = 75, 90, 30
    removal = max(window, last + quiet)
    days = np.linspace(0, last, 200)
    use = 1.55 + 1.25 * (1 - days / last) ** 1.6
    ax.fill_between(days, 1.55, use, color=tint(c.gold, 0.35), lw=0)
    ax.plot(days, use, color=c.ink, lw=1.4)
    ax.plot([last, 125], [1.55, 1.55], color=c.ink, lw=1.4)
    note(ax, "v1 requests per day", (4, 2.8), (2, 4), ha="left", va="bottom")
    dot(ax, last, 1.55, c.ink)
    note(ax, "last v1 request", (last, 1.55), (5, 8), ha="left", va="bottom")
    bars = [
        (0.85, 0, window, f"{window}-day minimum window"),
        (0.25, last, last + quiet, f"zero v1 requests, {quiet} days"),
    ]
    for y, start, end, label in bars:
        ax.barh(y, end - start, left=start, height=0.4, color=tint(c.green, 0.3))
        ax.plot([end, end], [y - 0.2, y + 0.2], color=c.green, lw=2)
        if start:
            note(ax, label, (start, y), (-5, 0), ha="right")
        else:
            note(ax, label, (start, y), (5, 0), ha="left")
    ax.axvline(removal, color=c.ink, lw=1.2, ymax=0.93)
    note(ax, f"remove v1:\nday {removal}", (removal, 2.25), (5, 0), ha="left")
    ax.set(xlim=(0, 125), ylim=(-0.05, 3.15))
    ax.set_xticks([0, 30, 60, last, window, removal, 120])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("days since the first release with Deprecation and Sunset")
    return fig


@figure("09-security", "revocation-window")
def revocation_window(c):
    fig, ax = canvas(2.7)
    cached, revoked, expires, end = -1, 0, 29, 36
    rows = [
        (
            2.0,
            "cache entry",
            [
                (
                    cached,
                    expires,
                    tint(c.green, 0.3),
                    "cached at t \N{MINUS SIGN} 1, TTL 30 s",
                )
            ],
        ),
        (
            1.0,
            "keys file",
            [(-8, revoked, c.rule, "valid"), (revoked, end, c.rule, "revoked")],
        ),
        (
            0.0,
            "answer",
            [
                (-8, revoked, c.rule, "accepted"),
                (revoked, expires, tint(c.gold, 0.55), "accepted from the cache"),
                (expires, end, tint(c.green, 0.3), "rejected"),
            ],
        ),
    ]
    for y, name, spans in rows:
        note(ax, name, (-8, y), (-6, 0), ha="right", color=c.muted)
        for start, stop, color, label in spans:
            ax.barh(y, stop - start, left=start, height=0.56, color=color, lw=0)
            if label:
                note(ax, label, (start, y), (5, 0), ha="left")
    for x in (revoked, expires):
        guide(ax, [x, x], [-0.4, 2.4], c, color=c.ink)
    ax.set(xlim=(-8, end), ylim=(-0.45, 2.45))
    ax.set_xticks([revoked, expires], ["t", "t + 29"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("seconds; the key is revoked at t")
    return fig


@figure("10-authorization", "api-key-anatomy")
def api_key_anatomy(c):
    fig, ax = canvas(2.9)
    bare(ax)
    parts = [
        (0, 3, "tl_", c.card, ""),
        (3, 15, "demo2key7abc", tint(c.green, 0.3), "id: 12 of [a-z2-7]"),
        (15, 16, "_", c.card, ""),
        (
            16,
            48,
            "S3cretS3cretS3cretS3cretS3cret01",
            tint(c.gold, 0.45),
            "secret s: 32 of [A-Za-z0-9]",
        ),
    ]
    for start, stop, text, fill, label in parts:
        ax.add_patch(
            plt.Rectangle((start, 2), stop - start, 1, fc=fill, ec=c.line, lw=1)
        )
        note(ax, text, ((start + stop) / 2, 2.5), size=10)
        if label:
            note(ax, label, ((start + stop) / 2, 3), (0, 6), va="bottom", size=10)
    for start, stop, *_ in parts:
        width = str(stop - start)
        note(ax, width, ((start + stop) / 2, 2), (0, -3), va="top", color=c.muted)
    note(ax, "= 48", (48, 2), (0, -3), ha="right", va="top", color=c.muted)
    arrows = [
        (9, "one map lookup by id:\nthe record for acme"),
        (
            32,
            "HMAC-SHA256(pepper-demo, s)\n= 94f4a20c\N{HORIZONTAL ELLIPSIS}6729506\n"
            "equals the stored hmac",
        ),
    ]
    for x, label in arrows:
        ax.annotate(
            "",
            xy=(x, 0.55),
            xytext=(x, 1.55),
            arrowprops={"arrowstyle": "-|>", "color": c.muted, "lw": 1.1},
        )
        note(ax, label, (x, 0.5), va="top", size=10)
    ax.set(xlim=(-0.5, 48.5), ylim=(-0.9, 3.9))
    return fig


# (end of section: 07 to 12 (agent B))


if __name__ == "__main__":
    raise SystemExit(BOOK.main(__doc__.split("\n\n")[0]))
