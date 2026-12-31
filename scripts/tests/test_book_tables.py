"""Text in a PDF table stays inside its own column."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

FILTER = Path(__file__).resolve().parents[1] / "table-widths.lua"
pytestmark = pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")


def latex(table: str) -> str:
    return subprocess.run(
        ["pandoc", "--from=gfm", "--to=latex", f"--lua-filter={FILTER}"],
        input=table,
        capture_output=True,
        text=True,
        check=True,
    ).stdout


def widths(tex: str) -> list[float]:
    return [float(w) for w in re.findall(r"\\real\{([\d.]+)\}", tex)][:3]


def row(*cells: str) -> str:
    return f"| {' | '.join(cells)} |\n"


def test_a_column_has_room_for_its_longest_word():
    tex = latex(
        row("Step", "Action", "Done")
        + row("---", "---", "---")
        + row("**Production**", "a long sentence " * 12, "yes")
    )
    # The bold word is 6.2em wide on a line of 44.5em.
    assert widths(tex)[0] > 0.14
    assert sum(widths(tex)) == pytest.approx(1, abs=0.01)
    assert "\\allowbreak" not in tex


def test_code_breaks_only_when_the_line_has_no_room():
    path = "`tests/assert_daily_revenue_is_sane_for_each_region.sql`"
    fits = latex(row("Path", "Why") + row("---", "---") + row(path, "one check"))
    assert "\\allowbreak" not in fits
    tight = latex(
        row("Path", "Copy", "Why") + row("---", "---", "---") + row(path, path, "x")
    )
    assert "\\texttt{tests/}\\allowbreak{}\\texttt{assert\\_}" in tight
    assert sum(widths(tight)) == pytest.approx(1, abs=0.01)
