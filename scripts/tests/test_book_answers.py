"""The PDF prints every hidden answer, under a label that names it."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assemble_book import KEEP_WITH_NEXT, open_answers

ANSWER = f"**Answer**{KEEP_WITH_NEXT}"

BLOCK = """1. Why?

   <details><summary>Answer</summary>

   Because.

   </details>

2. How?"""

ONE_LINE = """1. Why?

   <details><summary>Answer</summary>`x*` has <code>a &lt; b_c</code>.</details>

2. How?"""


def paragraphs(text: str) -> list[str]:
    return [line for line in text.split("\n") if line.strip()]


def test_summary_becomes_a_label_in_its_own_paragraph():
    out = open_answers(BLOCK)
    # The indent keeps the label and the answer inside the list item.
    assert paragraphs(out) == [
        "1. Why?",
        f"   {ANSWER}",
        "   Because.",
        "2. How?",
    ]
    assert f"   {ANSWER}\n\n" in out


def test_answer_on_the_summary_line_is_markdown_again():
    assert paragraphs(open_answers(ONE_LINE)) == [
        "1. Why?",
        f"   {ANSWER}",
        "   `x*` has `a < b_c`.",
        "2. How?",
    ]


def test_every_summary_wording_and_html_paragraphs():
    text = "<details>\n<summary>Worked answer</summary>\n<p>One.</p>\n<p>Two.</p>\n</details>"
    out = open_answers(text)
    assert paragraphs(out) == [f"**Worked answer**{KEEP_WITH_NEXT}", "One.", "Two."]
    assert "One.\n\n" in out


def test_code_blocks_and_prose_keep_their_tags():
    fenced = "````\n```\n<details><summary>Answer</summary>x</details>\n```\n````"
    assert open_answers(fenced) == fenced
    prose = "Use a `<details>` block with a `<summary>`."
    assert open_answers(prose) == prose


@pytest.mark.skipif(not shutil.which("pandoc"), reason="needs pandoc")
def test_label_and_answer_reach_the_latex():
    latex = subprocess.run(
        ["pandoc", "--from=gfm+raw_attribute", "--to=latex"],
        input=open_answers(ONE_LINE),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    label = latex.index("\\textbf{Answer}\\nopagebreak")
    assert latex.index("Why?") < label < latex.index("b\\_c") < latex.index("How?")
