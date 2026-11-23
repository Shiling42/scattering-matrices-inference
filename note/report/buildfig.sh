#!/bin/zsh
# Build one or more TikZ figures as stand-alone PDFs:  ./buildfig.sh name1 name2 ...   (sources: tikz/<name>.tex)
# The figure language (figstyle2.tex) is loaded here only, after figstyle and before doorglyphs; the note itself does
# not load it. A PNG preview at 200 dpi is written to figs/.build/<name>.png when pdftoppm (poppler) is installed.
export PATH="/Library/TeX/texbin:$PATH:/opt/homebrew/bin:/usr/local/bin"
cd "$(dirname "$0")"
mkdir -p figs/.build
for name in "$@"; do
  cat > "figs/.build/$name.tex" <<TEX
\documentclass[border=4pt]{standalone}
\usepackage[T1]{fontenc}
\usepackage{amsmath,amssymb}
\input{fonts}
\usepackage{xcolor}
\input{figstyle}
\input{figstyle2}
\usepackage{doorglyphs}
\renewcommand\vgscale{1}
\begin{document}
\sffamily
\input{tikz/$name}
\end{document}
TEX
  if pdflatex -interaction=nonstopmode -halt-on-error -output-directory figs/.build "figs/.build/$name.tex" > "figs/.build/$name.out" 2>&1; then
    cp "figs/.build/$name.pdf" "figs/$name.pdf"
    command -v pdftoppm > /dev/null && pdftoppm -r 200 -png -singlefile "figs/$name.pdf" "figs/.build/$name"
    echo "ok   $name"
  else
    echo "FAIL $name"; grep -n -A6 "^!" "figs/.build/$name.log" | head -30
  fi
done
