#!/usr/bin/env bash
# Build the submission zip (and an HTML copy of the user manual).
#
#   ./make_submission.sh
#
# Excludes .venv, caches and scratch files. Run it from the project folder.
set -euo pipefail

cd "$(dirname "$0")"
NAME="AirCanvas_Rajnish_2547143"
STAGE=".submission/$NAME"
PY="./.venv/bin/python"

echo "==> checking the project is in a submittable state"
if [ ! -x "$PY" ]; then
  echo "    ERROR: .venv not found. Run:  python3.11 -m venv .venv && ./.venv/bin/pip install -r requirements.txt"
  exit 1
fi

$PY -m pytest tests/ -q || { echo "    ERROR: tests failed - fix before submitting"; exit 1; }

if [ ! -f docs/figures/01_input_raw_frame.png ]; then
  echo "    WARNING: no figures captured yet. Run:  python make_figures.py"
fi

echo "==> running the user manual (embeds the figures and fresh outputs)"
# The committed notebook is clean source with no outputs, so that the public
# repository carries no photographs. Executing it here is what puts the real
# figures back into the copy that goes to the university.
$PY -m jupyter nbconvert --to notebook --execute --inplace User_Manual.ipynb \
    --ExecutePreprocessor.kernel_name=aircanvas \
    --ExecutePreprocessor.timeout=300 >/dev/null 2>&1 \
  && echo "    User_Manual.ipynb executed" \
  || echo "    WARNING: could not execute the notebook - check the kernel"

echo "==> exporting the user manual to HTML (easier for a marker to open)"
$PY -m jupyter nbconvert --to html User_Manual.ipynb \
    --output-dir docs --output User_Manual.html >/dev/null 2>&1 \
  && echo "    docs/User_Manual.html" \
  || echo "    (skipped - nbconvert not installed)"

echo "==> staging files"
rm -rf .submission
mkdir -p "$STAGE"

# source and docs
cp -R aircanvas tests docs "$STAGE"/
cp main.py make_figures.py calibrate_auto.py rules.json requirements.txt \
   README.md NOTICE.md User_Manual.ipynb .gitignore "$STAGE"/ 2>/dev/null || true

# a few sample outputs as evidence, but not the whole scratch folder
mkdir -p "$STAGE/outputs"
find outputs -maxdepth 1 -type f \( -name '*.png' -o -name '*.pdf' \) \
  | head -6 | while read -r f; do cp "$f" "$STAGE/outputs/"; done
[ -z "$(ls -A "$STAGE/outputs")" ] && rmdir "$STAGE/outputs" || true

# strip caches that cp -R may have carried in
find "$STAGE" -name '__pycache__' -type d -prune -exec rm -rf {} + 2>/dev/null || true
find "$STAGE" -name '*.pyc' -delete 2>/dev/null || true
find "$STAGE" -name '.DS_Store' -delete 2>/dev/null || true
rm -rf "$STAGE/.pytest_cache" 2>/dev/null || true

echo "==> zipping"
rm -f "$NAME.zip"
(cd .submission && zip -rq "../$NAME.zip" "$NAME")
rm -rf .submission

echo "==> clearing notebook outputs again"
# Executing the notebook above embedded the photographs into it. Leaving them
# there would mean the next `git commit` quietly publishes the author's face to
# the public repository. The archive already has its copy, so strip them now and
# leave the working tree in the same clean state the repository expects.
$PY -m jupyter nbconvert --clear-output --inplace User_Manual.ipynb \
    >/dev/null 2>&1 && echo "    User_Manual.ipynb is clean source again" \
  || echo "    WARNING: could not clear notebook outputs - do NOT commit it"

echo
echo "Done:  $NAME.zip  ($(du -h "$NAME.zip" | cut -f1))"
echo
unzip -l "$NAME.zip" | tail -n +4 | head -40
