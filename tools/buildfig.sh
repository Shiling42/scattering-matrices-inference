#!/bin/zsh
# Build figures of the Letter as stand-alone PDFs:  tools/buildfig.sh scattering nested   (sources: tikz/<name>.tex)
# Each figure is drawn at its final size (8.6 cm for one column, 17.8 cm for two), so the type is 8 pt in print.
# A PNG preview at 300 dpi is written to figs/.build/<name>.png when pdftoppm (poppler) is installed, and an SVG
# copy of the figure to figs/<name>.svg when pdftocairo (poppler) is installed.
export PATH="/Library/TeX/texbin:$PATH:/opt/homebrew/bin:/usr/local/bin"
cd "$(dirname "$0")/.."
mkdir -p figs/.build
for name in "$@"; do
  cat > "figs/.build/$name.tex" <<TEX
\documentclass[border=1pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\usepackage[scaled=0.9]{helvet}
\renewcommand{\familydefault}{\sfdefault}
\usepackage[helvet]{sfmath}
\usepackage{xcolor,graphicx}
\usepackage{tikz}
\usetikzlibrary{arrows.meta,calc,decorations.pathreplacing,positioning,backgrounds}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\input{tikz/letterstyle}
\begin{document}
\input{tikz/$name}
\end{document}
TEX
  # a figure that does not finish in two minutes is stopped (a macro that calls itself would run forever)
  if perl -e 'alarm 120; exec @ARGV' pdflatex -interaction=nonstopmode -halt-on-error -output-directory figs/.build "figs/.build/$name.tex" > "figs/.build/$name.out" 2>&1; then
    cp "figs/.build/$name.pdf" "figs/$name.pdf"
    command -v pdftoppm > /dev/null && pdftoppm -r 300 -png -singlefile "figs/$name.pdf" "figs/.build/$name"
    command -v pdftocairo > /dev/null && pdftocairo -svg "figs/$name.pdf" "figs/$name.svg"
    echo "ok   $name  $(pdfinfo figs/$name.pdf 2>/dev/null | grep 'Page size')"
  else
    echo "FAIL $name"; grep -n -A6 "^!" "figs/.build/$name.log" | head -30
  fi
done
