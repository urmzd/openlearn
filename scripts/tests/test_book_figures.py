"""Every figure in a course reaches its PDF."""

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assemble_book import assemble_course, rewrite_images
from course_catalog import ROOT, catalog

TARGET = re.compile(r"\]\(([^)\s]+\.(?:svg|png|jpe?g|gif))(?:\s[^)]*)?\)", re.I)


@pytest.mark.parametrize(
    "alt", ["plain", "x = [1, 3, 2] with k = 3", "the interval [0, 1)", "[a] and [b]"]
)
def test_alt_text_may_hold_brackets(alt):
    out = rewrite_images(f"![{alt}](figures/x.svg)", ROOT)
    assert out == f"![{alt}]({ROOT}/figures/x.svg)"


@pytest.mark.parametrize("manifest", catalog(ROOT), ids=lambda m: m["id"])
def test_every_figure_is_a_file_that_pandoc_can_find(manifest):
    body, _ = assemble_course(ROOT, manifest, concepts={})
    local = [t for t in TARGET.findall(body) if "://" not in t]
    assert [t for t in local if not Path(t).is_absolute()] == []
    assert [t for t in local if not Path(t).exists()] == []
