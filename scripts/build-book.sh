#!/usr/bin/env bash
set -euo pipefail

# build-book.sh — Build a single PDF of the entire supersource curriculum.
#
# Concatenates every track/topic README (in learning order) into one book and
# renders it with pandoc + xelatex. Architecture SVGs are embedded via librsvg;
# Mermaid fenced blocks are rendered with mermaid-filter when available, and
# fall back to code blocks if rendering fails. The build then reports
# status=success-no-mermaid, or stops with --require-mermaid.
#
# Usage:
#   ./scripts/build-book.sh [options]
#
# Options:
#   --output-dir DIR   Output directory for the PDF (default: outputs)
#   --skip-mermaid     Leave Mermaid blocks as code (no headless browser needed)
#   --require-mermaid  Fail when a Mermaid diagram would print as code (CI)
#   --no-toc           Omit the table of contents
#   --manifest FILE    Write a build manifest JSON to FILE
#   --path NAME        Build one path (content/courses/ai-engineering/paths/NAME/path.tsv) instead of the
#                      whole curriculum; writes supersource-NAME.pdf
#   --course ID       Build a course from its manifest
#   --help             Show this help
#
# Requirements: pandoc, a LaTeX engine (xelatex), python3.
# Recommended:  librsvg (rsvg-convert) for SVG, mermaid-filter for Mermaid.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

OUTPUT_DIR="$ROOT_DIR/outputs"
TITLE="Openlearn: The Complete Curriculum"
SUBTITLE="Free, self-paced study from foundations to Staff+ depth"
SKIP_MERMAID=false
REQUIRE_MERMAID=false
WITH_TOC=true
MANIFEST=""
LEARN_PATH=""
COURSE_ID=""

# Font candidates (Unicode-capable serif/sans cover the math glyphs the
# curriculum uses: → ≠ ∝ σ Σ · etc).
# shellcheck disable=SC2034
SERIF_CANDIDATES=("DejaVu Serif" "Liberation Serif" "STIX Two Text" "Palatino")
# shellcheck disable=SC2034
SANS_CANDIDATES=("DejaVu Sans" "Liberation Sans" "Helvetica" "Arial")
# shellcheck disable=SC2034
MONO_CANDIDATES=("DejaVu Sans Mono" "Liberation Mono" "Menlo" "Courier New")

die() { echo "[error] $*" >&2; exit 1; }
info() { echo "[info] $*"; }
# POSIX BRE interval (\{0,1\}) instead of GNU \? so this works in BSD sed too.
usage() { sed -n '4,/^$/s/^# \{0,1\}//p' "$0"; exit 0; }

find_font() {
  local -n candidates=$1
  command -v fc-list >/dev/null 2>&1 || return 1
  local available
  available="$(fc-list --format '%{family}\n' 2>/dev/null)" || return 1
  for candidate in "${candidates[@]}"; do
    # here-string (not a pipe): `grep -q` short-circuiting under `pipefail`
    # would otherwise SIGPIPE the upstream and make a match look like a miss.
    if grep -qiF "$candidate" <<<"$available"; then
      echo "$candidate"; return 0
    fi
  done
  return 1
}

# --- argument parsing -------------------------------------------------------

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --skip-mermaid) SKIP_MERMAID=true; shift ;;
    --require-mermaid) REQUIRE_MERMAID=true; shift ;;
    --no-toc) WITH_TOC=false; shift ;;
    --manifest) MANIFEST="$2"; shift 2 ;;
    --path) LEARN_PATH="$2"; shift 2 ;;
    --course) COURSE_ID="$2"; shift 2 ;;
    --help|-h) usage ;;
    -*) die "Unknown option: $1" ;;
    *) die "Unexpected argument: $1" ;;
  esac
done

[[ -z "$LEARN_PATH" || -z "$COURSE_ID" ]] || die "choose --course or --path"

if $SKIP_MERMAID && $REQUIRE_MERMAID; then
  die "choose --skip-mermaid or --require-mermaid"
fi

# --- preflight --------------------------------------------------------------

command -v pandoc >/dev/null 2>&1 || die "pandoc is required (e.g. brew install pandoc)."
command -v python3 >/dev/null 2>&1 || die "python3 is required."
command -v rsvg-convert >/dev/null 2>&1 || info "rsvg-convert not found — SVG diagrams may not embed (install librsvg)."

# --- assemble ---------------------------------------------------------------

WORK_DIR="$(mktemp -d)"
PUPPETEER_CFG="$ROOT_DIR/.puppeteer.json"   # mermaid-filter reads this from cwd
CREATED_PUPPETEER=false
cleanup() {
  rm -rf "$WORK_DIR"
  rm -f "$ROOT_DIR/mermaid-filter.err"
  # An `if`, because a false `&&` here would become the script's exit status.
  if $CREATED_PUPPETEER; then rm -f "$PUPPETEER_CFG"; fi
}
trap cleanup EXIT
COMBINED_MD="$WORK_DIR/supersource-book.md"

info "Assembling curriculum into one document..."
assemble_args=(--root "$ROOT_DIR" --out "$COMBINED_MD")
PDF_NAME="supersource-curriculum.pdf"
if [[ -n "$COURSE_ID" ]]; then
  COURSE_ID="$(python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["manifest"]["id"])' < <(python3 "$SCRIPT_DIR/course_catalog.py" index --course "$COURSE_ID"))"
  assemble_args+=(--course "$COURSE_ID")
  PDF_NAME="openlearn-$COURSE_ID.pdf"
  TITLE="$(python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["manifest"]["title"])' < <(python3 "$SCRIPT_DIR/course_catalog.py" index --course "$COURSE_ID"))"
  SUBTITLE="An OpenLearn course"
elif [[ -n "$LEARN_PATH" ]]; then
  assemble_args+=(--path "$LEARN_PATH")
  PDF_NAME="supersource-$LEARN_PATH.pdf"
  # The path's README H1 is its title, e.g. "Forward Deployed Engineer, ...".
  TITLE="$(sed -n 's/^# //p' "$ROOT_DIR/content/courses/ai-engineering/paths/$LEARN_PATH/README.md" | head -1)"
  SUBTITLE="An Openlearn course path"
fi
python3 "$SCRIPT_DIR/assemble_book.py" "${assemble_args[@]}"

# --- render -----------------------------------------------------------------

mkdir -p "$OUTPUT_DIR"
PDF_PATH="$OUTPUT_DIR/$PDF_NAME"
BUILD_DATE="$(date -u +%Y-%m-%d)"

base_cmd=(
  pandoc "$COMBINED_MD" -o "$PDF_PATH"
  --from=gfm+raw_attribute
  --pdf-engine=xelatex
  --top-level-division=chapter
  --number-sections
  -V secnumdepth=0
  --resource-path="$ROOT_DIR"
  --lua-filter="$SCRIPT_DIR/table-widths.lua"
  -V documentclass=report
  -V geometry:margin=1in
  -V colorlinks=true -V linkcolor=RoyalBlue -V urlcolor=RoyalBlue -V toccolor=black
  -V "title=$TITLE"
  -V "subtitle=$SUBTITLE"
  -V "author=github.com/urmzd/openlearn"
  -V "date=$BUILD_DATE"
)
$WITH_TOC && base_cmd+=(--toc --toc-depth=2)

# Fonts (best-effort; pandoc uses LaTeX defaults if none found).
mf="$(find_font SERIF_CANDIDATES)" && base_cmd+=(-V "mainfont=$mf")
sf="$(find_font SANS_CANDIDATES)" && base_cmd+=(-V "sansfont=$sf")
cf="$(find_font MONO_CANDIDATES)" && base_cmd+=(-V "monofont=$cf")

# Puppeteer looks only for its own Chromium download. When that is absent, use
# the Chrome that is already installed.
find_chrome() {
  local candidate
  for candidate in google-chrome google-chrome-stable chromium chromium-browser \
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" \
    "/Applications/Chromium.app/Contents/MacOS/Chromium"; do
    command -v "$candidate" 2>/dev/null && return 0
  done
  return 1
}

# Diagrams will print as code: stop if the caller needs them, else say so.
status="success"
mermaid_as_code() {
  if $REQUIRE_MERMAID; then
    die "$1; $diagrams Mermaid diagram(s) would print as code."
  fi
  info "[warn] $1; $diagrams Mermaid diagram(s) will print as code."
  status="success-no-mermaid"
}

# Mermaid: render via mermaid-filter if present, else leave as code blocks.
diagrams="$(grep -cE '^[[:space:]]*`{3,}[[:space:]]*mermaid' "$COMBINED_MD" || true)"
mermaid_used=false
cmd=("${base_cmd[@]}")
if [[ "$diagrams" -eq 0 ]]; then
  info "No Mermaid diagrams in this book."
elif $SKIP_MERMAID; then
  mermaid_as_code "--skip-mermaid is set"
elif ! command -v mermaid-filter >/dev/null 2>&1; then
  mermaid_as_code "mermaid-filter not found"
else
  # mermaid-filter reads .puppeteer.json from the cwd (ROOT_DIR). Create one
  # (so headless Chromium can run as root in CI) unless the repo ships its own.
  if [[ ! -f "$PUPPETEER_CFG" ]]; then
    echo '{"args":["--no-sandbox","--disable-setuid-sandbox"]}' > "$PUPPETEER_CFG"
    CREATED_PUPPETEER=true
  fi
  # Vector output: a PNG is at most 800 pixels wide, so the text of a wide
  # diagram is unreadable at any zoom. The filter leaves its PDF files in TMPDIR.
  export MERMAID_FILTER_FORMAT="${MERMAID_FILTER_FORMAT:-pdf}"
  export TMPDIR="$WORK_DIR"
  # Diagrams use the reader's palette; scripts/figures/brand.py writes it. That
  # config sets the "base" theme, which mmdc accepts only from the config file:
  # it rejects `-t base`. The config wins over the flag, so pass a valid name.
  export MERMAID_FILTER_THEME=default
  export MERMAID_FILTER_MERMAID_CONFIG="${MERMAID_FILTER_MERMAID_CONFIG:-$SCRIPT_DIR/figures/mermaid.json}"
  if [[ -z "${PUPPETEER_EXECUTABLE_PATH:-}" ]] && chrome="$(find_chrome)"; then
    export PUPPETEER_EXECUTABLE_PATH="$chrome"
  fi
  cmd+=(--filter mermaid-filter)
  mermaid_used=true
  info "Rendering $diagrams Mermaid diagram(s)..."
fi

if ! ( cd "$ROOT_DIR" && "${cmd[@]}" ); then
  if $mermaid_used; then
    mermaid_as_code "Mermaid rendering failed"
    mermaid_used=false
    ( cd "$ROOT_DIR" && "${base_cmd[@]}" ) || die "pandoc failed."
  else
    die "pandoc failed."
  fi
fi

# mermaid-filter leaves an error log in cwd on partial failures; tidy it up.
rm -f "$ROOT_DIR/mermaid-filter.err"

SIZE="$(wc -c < "$PDF_PATH" | tr -d ' ')"
info "Done: $PDF_PATH (${SIZE} bytes, status=$status)"

# --- manifest ---------------------------------------------------------------

if [[ -n "$MANIFEST" || -d "$OUTPUT_DIR" ]]; then
  manifest_file="${MANIFEST:-$OUTPUT_DIR/build-manifest.json}"
  cat > "$manifest_file" <<EOF
{"build_date":"$BUILD_DATE","output_file":"$PDF_PATH","bytes":$SIZE,"status":"$status","mermaid":$mermaid_used}
EOF
  info "Wrote manifest: $manifest_file"
fi
