"""The reader's palette and face, shared by every figure script.

Figures follow the web reader, which follows urmzd.com: Instrument Sans for
labels, achromatic ink and rules, a green accent and a gold highlight. The
values below are the --book-* tokens of apps/web/src/styles/custom.css. Change
a value there first, then here.

A book's figure script imports this module, registers its figures with
`Book.figure`, and calls `Book.main()`. Diagrams of boxes and arrows are D2
files instead; scripts/figures/d2.py renders them with the same palette.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
FAMILY = "Instrument Sans"
WIDTH = 5.4  # inches; 518 CSS pixels, so labels stay readable at 360 pixels
FONT_HELP = """\
Labels use Instrument Sans, the reader's text face. The font is not committed.
Download it once (SIL Open Font License) and pass the folder with --fonts or
OPENLEARN_FIGURE_FONTS:

    mkdir -p /tmp/instrument-sans && cd /tmp/instrument-sans
    base=https://raw.githubusercontent.com/google/fonts/main/ofl/instrumentsans
    curl -fsSL -o 'InstrumentSans[wdth,wght].ttf' \\
        "$base/InstrumentSans%5Bwdth%2Cwght%5D.ttf"
    curl -fsSL -o 'InstrumentSans-Italic[wdth,wght].ttf' \\
        "$base/InstrumentSans-Italic%5Bwdth%2Cwght%5D.ttf"
"""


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
# Plots use ink, muted, rule, green and gold. Diagrams also need the surfaces:
# paper (the page), card (a box), panel (a group) and the text on gold.
PALETTES = {
    "light": SimpleNamespace(
        ink=oklch(0.145, 0, 0),
        muted=oklch(0.46, 0, 0),
        rule=oklch(0.922, 0, 0),
        green=oklch(0.5, 0.15, 145),
        gold=oklch(0.84, 0.18, 87),
        paper="#ffffff",
        card="#fafafa",
        panel=oklch(0.97, 0, 0),
        line=oklch(0.708, 0, 0),
        green_low=oklch(0.95, 0.04, 145),
        on_gold=oklch(0.2, 0.04, 87),
    ),
    "dark": SimpleNamespace(
        ink=oklch(0.985, 0, 0),
        muted=oklch(0.708, 0, 0),
        rule="#282828",
        green=oklch(0.72, 0.15, 145),
        gold=oklch(0.86, 0.18, 87),
        paper=oklch(0.145, 0, 0),
        card="#101010",
        panel=oklch(0.205, 0, 0),
        line=oklch(0.556, 0, 0),
        green_low=oklch(0.3, 0.06, 145),
        on_gold=oklch(0.2, 0.04, 87),
    ),
}


def load_fonts(folder: Path) -> str:
    """Register Instrument Sans with matplotlib; stop if it would fall back."""
    from matplotlib import font_manager

    files = sorted(folder.glob("InstrumentSans*.ttf"))
    if not files:
        sys.exit(f"No InstrumentSans*.ttf in {folder}.\n\n{FONT_HELP}")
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


def style(c, salt: str) -> dict:
    """Matplotlib settings for one palette. `salt` keeps SVG ids stable."""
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
        "svg.hashsalt": salt,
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


class Book:
    """The figures of one book, each drawn for a light and a dark surface.

    Every figure is written beside its lesson:

        <book>/<folder>/figures/<name>.svg       for light surfaces
        <book>/<folder>/figures/<name>-dark.svg  for dark surfaces
    """

    def __init__(self, folder: str, salt: str):
        self.folder = ROOT / folder
        self.salt = salt
        self.figures: list[tuple[str, str, object]] = []

    def figure(self, folder: str, name: str):
        """Register a figure: `folder` is the lesson folder inside the book."""

        def register(draw):
            self.figures.append((folder, name, draw))
            return draw

        return register

    def main(self, description: str) -> int:
        import matplotlib

        matplotlib.use("svg")
        import matplotlib.pyplot as plt

        parser = argparse.ArgumentParser(description=description)
        parser.add_argument(
            "--fonts",
            type=Path,
            default=os.environ.get("OPENLEARN_FIGURE_FONTS"),
            help="folder with the Instrument Sans TTF files (or OPENLEARN_FIGURE_FONTS)",
        )
        parser.add_argument(
            "--only", action="append", help="draw only this figure name"
        )
        parser.add_argument(
            "--out", type=Path, default=self.folder, help="book folder to write"
        )
        args = parser.parse_args()
        if not args.fonts:
            parser.error("pass --fonts DIR\n\n" + FONT_HELP)
        warnings.simplefilter("error")
        print(f"font: {load_fonts(Path(args.fonts))}")
        names = [name for _, name, _ in self.figures]
        if len(set(names)) != len(names):
            sys.exit("figure names must be unique")
        for unknown in set(args.only or []) - set(names):
            sys.exit(f"unknown figure: {unknown}")
        count = 0
        for folder, name, draw in self.figures:
            if args.only and name not in args.only:
                continue
            target = args.out / folder / "figures"
            target.mkdir(parents=True, exist_ok=True)
            for theme, palette in PALETTES.items():
                suffix = "-dark" if theme == "dark" else ""
                with plt.rc_context(style(palette, self.salt)):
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


def mermaid_theme(c) -> dict:
    """Mermaid's base theme in this palette. The web reader builds the same
    map from the CSS tokens (apps/web/src/scripts/reader.mjs); the PDF build
    reads scripts/figures/mermaid.json, which `python brand.py` writes."""
    return {
        "theme": "base",
        "themeVariables": {
            "fontFamily": f"{FAMILY}, ui-sans-serif, system-ui, sans-serif",
            "background": c.paper,
            "primaryColor": c.card,
            "primaryTextColor": c.ink,
            "primaryBorderColor": c.line,
            "secondaryColor": c.green_low,
            "secondaryTextColor": c.ink,
            "secondaryBorderColor": c.green,
            "tertiaryColor": c.panel,
            "tertiaryTextColor": c.ink,
            "tertiaryBorderColor": c.line,
            "lineColor": c.line,
            "textColor": c.ink,
            "mainBkg": c.card,
            "nodeBorder": c.line,
            "clusterBkg": c.panel,
            "clusterBorder": c.line,
            "titleColor": c.ink,
            "edgeLabelBackground": c.paper,
            "noteBkgColor": c.gold,
            "noteTextColor": c.on_gold,
            "noteBorderColor": c.gold,
            "actorBkg": c.card,
            "actorBorder": c.line,
            "actorTextColor": c.ink,
            "signalColor": c.ink,
            "signalTextColor": c.ink,
            "labelBoxBkgColor": c.card,
            "labelBoxBorderColor": c.line,
            "labelTextColor": c.ink,
            "activationBkgColor": c.green_low,
            "activationBorderColor": c.green,
        },
    }


if __name__ == "__main__":
    import json

    target = Path(__file__).with_name("mermaid.json")
    target.write_text(json.dumps(mermaid_theme(PALETTES["light"]), indent=2) + "\n")
    print(f"wrote {target.relative_to(ROOT)}")
