# Reproduces the note and every number that it quotes from a computation.
#
#   make all       the six numerical checks (about 15 minutes), the numbers that the note quotes, their
#                  comparison with the reference outputs, the figures, and the note
#   make checks    run the checks: code/<name>_output.json and code/<name>_log.txt
#   make numbers   write report/numbers.tex from the outputs (asserts every statement that the note quotes)
#   make verify    compare the outputs and report/numbers.tex with code/reference/
#   make figures   build the 17 figures from report/tikz/ into report/figs/
#   make note      build report/main.pdf and copy it to scattering_matrices_note.pdf
#   make clean     remove the auxiliary files of LaTeX and the outputs of the checks
#
# Needs: Python 3 with the modules of requirements.txt; TeX Live with latexmk.
# On macOS, if make stops with a message about the Xcode licence, run
#   export DEVELOPER_DIR=/Library/Developer/CommandLineTools
SHELL  := /bin/bash
PYTHON ?= python3
LATEXMK := latexmk -g -pdf -interaction=nonstopmode -halt-on-error
FIGURES := fig_branches fig_calculus fig_circuit fig_coarse_graining fig_contacts fig_cost fig_count fig_depth \
           fig_door fig_door_anatomy fig_example fig_mixture fig_plane fig_rooms fig_state_diagram fig_tenstate fig_visit

.PHONY: all checks numbers verify figures note clean

all: checks numbers verify figures note

checks:
	cd code && $(PYTHON) check_pictograms.py    > check_pictograms_log.txt
	cd code && $(PYTHON) check_words.py         > /dev/null
	cd code && $(PYTHON) check_lp_dominates.py  > check_lp_dominates_log.txt
	cd code && $(PYTHON) check_path_exact.py    > check_path_exact_log.txt
	cd code && $(PYTHON) check_ring_branches.py > check_ring_branches_log.txt
	cd code && $(PYTHON) check_force_general.py > check_force_general_log.txt

numbers:
	cd code && $(PYTHON) make_numbers.py > /dev/null

verify:
	cd code && $(PYTHON) compare_outputs.py

figures:
	cd report && ./buildfig.sh $(FIGURES)

note:
	cd report && { $(LATEXMK) main.tex > build.log 2>&1 || { tail -n 30 build.log; exit 1; }; }
	@if grep -E 'LaTeX Warning: (Reference|Citation) .* undefined' report/main.log; then echo 'note: undefined references or citations'; exit 1; fi
	cp report/main.pdf scattering_matrices_note.pdf

clean:
	-cd report && latexmk -C main.tex > /dev/null 2>&1
	rm -rf report/figs/.build report/build.log
	rm -f code/*_output.json code/*_log.txt
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
