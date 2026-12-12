#!/bin/sh
# Render every diagram: SVG, vector PDF, PNG at 300 dpi. Local only (Graphviz, Inkscape).
cd "$(dirname "$0")"
for f in *.dot; do
  n=${f%.dot}
  dot -Tsvg "$f" -o "$n.svg" && dot -Tpdf "$f" -o "$n.pdf" && dot -Tpng -Gdpi=300 "$f" -o "$n.png" || echo "FAILED $f"
done
for f in g_signin_sequence.svg; do
  n=${f%.svg}
  inkscape "$f" --export-type=pdf --export-filename="$n.pdf" 2>/dev/null
  inkscape "$f" --export-type=png --export-dpi=300 --export-filename="$n.png" 2>/dev/null
done
