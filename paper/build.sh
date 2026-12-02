#!/usr/bin/env bash
# Build the manuscript, its supplementary material and the response letter.
set -eu
cd "$(dirname "$0")"
run() { pdflatex -interaction=nonstopmode "$1.tex" > "$1.build.log" 2>&1; }
# main and supplement cross-reference each other (xr): alternate until both .aux files are current
run supplement; bibtex supplement >> supplement.build.log 2>&1; run main; bibtex main >> main.build.log 2>&1; run main; run supplement; run main; run supplement
documents=(main supplement)
if [[ -f response.tex ]]; then
  run response; run response
  documents+=(response)
fi
grep -E "Warning: (Reference|Citation)|undefined" main.log supplement.log | sort -u | head -20 || true
for f in "${documents[@]}"; do echo "$f: $(pdfinfo $f.pdf 2>/dev/null | grep Pages)"; done
