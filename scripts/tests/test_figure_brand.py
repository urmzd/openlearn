"""The shared figure palette: D2 roles and the Mermaid theme."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))

import d2  # noqa: E402
from brand import PALETTES, mermaid_theme  # noqa: E402


def test_every_role_name_gets_colours_in_both_themes():
    for palette in PALETTES.values():
        text = d2.prelude(palette)
        for names in d2.ROLES.values():
            for name in names:
                line = next(l for l in text.splitlines() if l.startswith(f"  {name}: "))
                assert "style: { fill:" in line
        assert "  boundary: { label.near: top-left; style:" in text
        assert palette.paper in text


def test_a_colour_in_a_source_is_caught():
    assert d2.COLOUR.search('a: { style: { fill: "#438dd5" } }')
    assert not d2.COLOUR.search('a: { style: { stroke-dash: 4; fill: "transparent" } }')


def test_mermaid_theme_uses_the_light_palette():
    theme = mermaid_theme(PALETTES["light"])
    assert theme["theme"] == "base"
    assert theme["themeVariables"]["primaryTextColor"] == PALETTES["light"].ink
    committed = (Path(d2.__file__).with_name("mermaid.json")).read_text()
    assert PALETTES["light"].ink in committed
