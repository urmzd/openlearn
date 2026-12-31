"""Every figure in a course reaches its PDF."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assemble_book import IMAGE_RE, assemble_course, rewrite_images
from course_catalog import ROOT, catalog


def prose(body: str) -> str:
    """The document without its code, where `![` is not an image."""
    kept, fence = [], ""
    for line in body.split("\n"):
        marker = line.lstrip()[:3]
        if fence:
            fence = "" if marker == fence else fence
        elif marker in ("```", "~~~"):
            fence = marker
        else:
            kept.append(re.sub(r"`[^`]*`", "", line))
    return "\n".join(kept)


@pytest.mark.parametrize(
    "alt", ["plain", "x = [1, 3, 2] with k = 3", "[a] and [b]", ""]
)
def test_alt_text_may_hold_brackets(alt):
    out = rewrite_images(f"![{alt}](figures/x.svg)", ROOT)
    assert out == f"![{alt}]({ROOT}/figures/x.svg)"


@pytest.mark.parametrize("manifest", catalog(ROOT), ids=lambda m: m["id"])
def test_every_figure_is_a_file_that_pandoc_can_find(manifest):
    body, _ = assemble_course(ROOT, manifest, concepts={})
    lost = []
    text = prose(body)
    for start in re.finditer(r"!\[", text):
        image = IMAGE_RE.match(text, start.start())
        # No match means that the alt text has a bracket without its partner:
        # Markdown then prints the source of the image instead of the figure.
        if not image:
            lost.append(text[start.start() : start.start() + 80])
        elif "://" not in image[2]:
            path = Path(image[2])
            if not (path.is_absolute() and path.exists()):
                lost.append(image[2])
    assert lost == []
