#!/usr/bin/env bash
# check_diagrams.sh: fail when a D2 diagram's rendered SVG is missing or stale.
#
# Diagrams are committed twice: the .d2 source and the .svg it renders to,
# side by side (GitHub and the PDF book show the SVG, people edit the D2).
# Nothing re-renders in CI, so the only thing that can go wrong is someone
# editing the source and forgetting to re-render. Catch that two ways:
#
#   committed:   the SVG's last commit must be no older than the D2's
#   working tree: a D2 with uncommitted edits needs an edited SVG too
#
# The committed check needs history, so CI checks out with fetch-depth: 0.
# Each D2 renders twice, x.svg and x-dark.svg, in the reader's palette:
#   uv run --group figures python scripts/figures/d2.py --fonts DIR path/x.d2
# A source holds no colour; scripts/figures/d2.py assigns colours by class role.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)" || exit 1

rc=0
fail() { echo "FAIL $*"; rc=1; }

while IFS= read -r d2; do
  [[ -f "$d2" ]] || continue  # A tracked diagram may have been moved or deleted.
  if grep -vE '^[[:space:]]*#' "$d2" | grep -qE '(fill|stroke|font-color)[[:space:]]*:[[:space:]]*"?#[0-9a-fA-F]{3,8}'; then
    fail "$d2: has a colour; give the shape a class role instead (scripts/figures/d2.py)"
  fi
  for svg in "${d2%.d2}.svg" "${d2%.d2}-dark.svg"; do
    if [[ ! -f "$svg" ]]; then fail "$d2: no rendered $svg"; continue; fi
    if ! git ls-files --error-unmatch "$svg" >/dev/null 2>&1; then
      git ls-files --error-unmatch "$d2" >/dev/null 2>&1 && fail "$d2: $svg is not committed"
      continue
    fi
    d2_time="$(git log -1 --format=%ct -- "$d2")"
    svg_time="$(git log -1 --format=%ct -- "$svg")"
    if [[ -n "$d2_time" && -n "$svg_time" && "$svg_time" -lt "$d2_time" ]]; then
      fail "$d2: changed after $svg was last rendered"
    fi
    if ! git diff --quiet HEAD -- "$d2" && git diff --quiet HEAD -- "$svg"; then
      fail "$d2: has uncommitted edits but $svg does not"
    fi
  done
done < <(git ls-files --cached --others --exclude-standard '*.d2')

[[ $rc -eq 0 ]] && echo "ok   every D2 diagram has up-to-date light and dark SVG files"
exit $rc
