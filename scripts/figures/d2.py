#!/usr/bin/env python3
"""Render D2 diagrams in the reader's palette, for a light and a dark surface.

A diagram of boxes and arrows is a `.d2` file beside its lesson. This script
renders it twice, next to the source:

    <dir>/<name>.svg       for light surfaces
    <dir>/<name>-dark.svg  for dark surfaces

Markdown references the light file. The web reader shows the dark file on
dark surfaces, the same as for the plotted figures.

The source holds structure, not colour. Give a shape a role with `class:` and
this script supplies the colours, so every diagram matches the reader:

    accent     the subject of the diagram: a person, the system in focus
    soft       a secondary emphasis: hardware, a controller
    highlight  what moves between parts: a queue, a topic, a message
    muted      outside the system, idle or free: drawn dashed
    boundary   a group or system boundary: no fill, dashed outline

A shape without a class is a plain card. C4 names map onto the roles (person,
system, container, component, store, queue, external), and a diagram may also
keep its own class names: list them in ROLES below. Set `shape:` (cylinder,
queue, person) and `stroke-dash` in the source as usual, but no `fill`,
`stroke` or `font-color`: --check rejects a colour in a source file.

Labels use Instrument Sans. See scripts/figures/brand.py for the download.

    uv run --group figures python scripts/figures/d2.py --fonts /tmp/instrument-sans
    uv run --group figures python scripts/figures/d2.py --fonts DIR path/to/x.d2
    uv run --group figures python scripts/figures/d2.py --check
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from brand import FONT_HELP, PALETTES, ROOT  # noqa: E402

# Class names used in the diagrams, by role.
ROLES = {
    "accent": ["accent", "person", "system", "focus"],
    "soft": ["soft", "gpu", "ctrl", "control"],
    "highlight": ["highlight", "queue", "partition", "comm", "shared", "topic"],
    "muted": ["muted", "external", "ext", "idle", "free"],
    "boundary": ["boundary", "group"],
    "plain": [
        "plain",
        "container",
        "component",
        "store",
        "sts",
        "consumer",
        "pod",
        "data",
        "logical",
        "phys",
        "tablerow",
        "node",
    ],
}
COLOUR = re.compile(r"\b(fill|stroke|font-color)\s*:\s*\"?#[0-9a-fA-F]{3,8}\"?")


def prelude(c) -> str:
    """D2 config and classes for one palette, prepended to each source."""
    overrides = {
        # Text and the page.
        "N1": c.ink,
        "N2": c.ink,
        "N3": c.muted,
        "N4": c.muted,
        "N5": c.line,
        "N6": c.rule,
        "N7": c.paper,
        # Shapes: B1 outlines and arrows, B4 and B5 groups, B6 boxes.
        "B1": c.line,
        "B2": c.line,
        "B3": c.rule,
        "B4": c.panel,
        "B5": c.panel,
        "B6": c.card,
        "AA2": c.green,
        "AA4": c.green_low,
        "AA5": c.panel,
        "AB4": c.gold,
        "AB5": c.panel,
    }
    styles = {
        "accent": f'fill: "{c.green}"; stroke: "{c.green}"; font-color: "{c.paper}"',
        "soft": f'fill: "{c.green_low}"; stroke: "{c.green}"; font-color: "{c.ink}"',
        "highlight": f'fill: "{c.gold}"; stroke: "{c.gold}"; font-color: "{c.on_gold}"',
        "muted": f'fill: "{c.paper}"; stroke: "{c.line}"; font-color: "{c.muted}"; stroke-dash: 3',
        "boundary": f'fill: "transparent"; stroke: "{c.line}"; font-color: "{c.ink}"; stroke-dash: 4; font-size: 16; bold: true',
        "plain": f'fill: "{c.card}"; stroke: "{c.line}"; font-color: "{c.ink}"',
    }
    lines = ["vars: {", "  d2-config: {", "    theme-overrides: {"]
    lines += [f'      {key}: "{value}"' for key, value in overrides.items()]
    lines += ["    }", "  }", "}", "classes: {"]
    # A group's title sits at its top left, clear of the arrows that enter it.
    extra = {"boundary": "label.near: top-left; "}
    for role, names in ROLES.items():
        for name in names:
            lines.append(
                f"  {name}: {{ {extra.get(role, '')}style: {{ {styles[role]} }} }}"
            )
    lines.append("}")
    return "\n".join(lines) + "\n"


def static_fonts(folder: Path, out: Path) -> dict[str, Path]:
    """D2 takes static TTF files; cut them from the variable Instrument Sans."""
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    roman = next(iter(sorted(folder.glob("InstrumentSans[[]*.ttf"))), None)
    italic = next(iter(sorted(folder.glob("InstrumentSans-Italic*.ttf"))), None)
    if not roman or not italic:
        sys.exit(f"No Instrument Sans in {folder}.\n\n{FONT_HELP}")
    fonts = {}
    for key, source, weight in (
        ("regular", roman, 400),
        ("semibold", roman, 600),
        ("bold", roman, 700),
        ("italic", italic, 400),
    ):
        font = instantiateVariableFont(
            TTFont(source, recalcTimestamp=False), {"wght": weight, "wdth": 100}
        )
        fonts[key] = out / f"{key}.ttf"
        font.save(fonts[key])
    return fonts


def render(source: Path, fonts: dict[str, Path], work: Path) -> None:
    body = source.read_text()
    for theme, palette in PALETTES.items():
        staged = work / f"{source.stem}-{theme}.d2"
        staged.write_text(prelude(palette) + body)
        target = source.with_name(
            f"{source.stem}{'-dark' if theme == 'dark' else ''}.svg"
        )
        command = [
            "d2",
            "--pad=16",
            f"--font-regular={fonts['regular']}",
            f"--font-semibold={fonts['semibold']}",
            f"--font-bold={fonts['bold']}",
            f"--font-italic={fonts['italic']}",
            str(staged),
            str(target),
        ]
        # D2 resolves imports and paths against the working directory.
        result = subprocess.run(
            command, cwd=source.parent, capture_output=True, text=True
        )
        if result.returncode != 0:
            sys.exit(f"{source}: d2 failed\n{result.stderr}")


def tracked() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "*.d2"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [ROOT / line for line in out.stdout.split()]


def check(files: list[Path]) -> int:
    problems = []
    for source in files:
        rel = source.relative_to(ROOT)
        for number, line in enumerate(source.read_text().splitlines(), 1):
            if not line.lstrip().startswith("#") and COLOUR.search(line):
                problems.append(
                    f"{rel}:{number}: a colour belongs in a class role, not in the source"
                )
        for suffix in ("", "-dark"):
            if not source.with_name(f"{source.stem}{suffix}.svg").exists():
                problems.append(
                    f"{rel}: no {source.stem}{suffix}.svg; render it with scripts/figures/d2.py"
                )
    print(
        "\n".join(problems)
        or f"ok   {len(files)} D2 sources use roles and have both SVG files"
    )
    return 1 if problems else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "files", nargs="*", type=Path, help="D2 files (default: every tracked one)"
    )
    parser.add_argument(
        "--fonts", type=Path, default=os.environ.get("OPENLEARN_FIGURE_FONTS")
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="check sources and SVG files, render nothing",
    )
    args = parser.parse_args()
    files = [path.resolve() for path in args.files] or tracked()
    if args.check:
        return check(files)
    if not args.fonts:
        parser.error("pass --fonts DIR\n\n" + FONT_HELP)
    if check(files) and any(COLOUR.search(path.read_text()) for path in files):
        return 1
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        fonts = static_fonts(Path(args.fonts), work)
        for source in files:
            render(source, fonts, work)
            print(f"rendered {source.relative_to(ROOT)}")
    print(f"rendered {len(files)} diagrams, light and dark")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
