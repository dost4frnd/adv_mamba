#!/usr/bin/env bash
# Build the PDF from whatever is currently in results/:
#   figures -> LaTeX tables/macros -> compile -> paper/main.pdf
# Re-run this any time results change; the PDF regenerates with the new numbers.
set -e
cd "$(dirname "$0")/.."
python -m figures.make_figures --results results --out figures
python paper/build_tables.py --results results --figures figures --paper paper
cd paper
if command -v latexmk >/dev/null 2>&1; then
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  latexmk -c >/dev/null 2>&1 || true   # tidy aux files, keep main.pdf
else
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  bibtex main >/dev/null 2>&1 || true
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
fi
echo "paper built -> paper/main.pdf"
