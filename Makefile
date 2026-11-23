# Letter and Supplemental Material.
#   make            builds letter.pdf and supplement.pdf and removes the by-products of LaTeX
#   make checks     runs the exact checks of every statement (about half a minute)
#   make figures    recomputes the data and rebuilds the six figures (PDF and SVG)
#   make count      length of the Letter by the APS rules
#   The note that the Letter condenses is in note/, with its own Makefile.
PY = python3
TEX = latexmk -pdf -interaction=nonstopmode -halt-on-error
FIGS = scattering nested plane levels mixture circuit
all: letter.pdf supplement.pdf
letter.pdf: letter.tex refs.bib $(FIGS:%=figs/%.pdf)
	$(TEX) letter.tex
	latexmk -c letter.tex
	rm -f letter.bbl letterNotes.bib
supplement.pdf: supplement.tex refs.bib
	$(TEX) supplement.tex
	latexmk -c supplement.tex
	rm -f supplement.bbl supplementNotes.bib
figures:
	cd code && $(PY) make_figdata.py
	tools/buildfig.sh $(FIGS)
	rm -rf figs/.build
checks:
	cd code && $(PY) check_letter.py
count:
	$(PY) tools/count_words.py
.PHONY: all figures checks count
