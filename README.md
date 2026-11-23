# Thermodynamic inference from the scattering matrices of coarse-grained states

Mingqian Bian and Shiling Liang

A Letter with its Supplemental Material, the code that computes all figures and checks every statement,
and the longer note from which the Letter was condensed.

- [`letter.pdf`](letter.pdf): the Letter (8 pages, with End Matter)
- [`supplement.pdf`](supplement.pdf): the Supplemental Material (16 pages)
- [`note/scattering_matrices_note.pdf`](note/scattering_matrices_note.pdf): the note of 14 November 2026 (77 pages)

## Question and results

Experiments often resolve only coarse-grained states. A Markov jump process is observed through a
partition of its microstates into sets, and the observer records the order in which the sets are
visited. Two successive jumps form a visit to a set. The rates of the visits, sorted by the neighbor of
entry and the neighbor of exit, form the scattering matrix of the set. Each set is compared with its
reference, a single microstate with the same fluxes.

1. **Entropy production, for any partition** (Eq. (5) of the Letter). A set that reflects fewer visits
   than its reference implies dissipation, even if all net currents vanish. The bound is in closed form,
   and has the form of the entropy production itself, with boundaries between sets in place of edges and
   effective currents in place of currents.
2. **Maximum affinity, for sets that form a ring** (Eq. (8)). A set that reflects more than its reference
   transmits less, and carries a net current only under a larger force. The excess forces of such sets
   add to the affinity of the coarse-grained cycle.
3. **Optimality.** On a ring of sets, the first bound is the best one that the scattering matrices allow
   if every set reflects less than its reference, and the second if none does.

The Supplemental Material proves every statement that the Letter cites from it, and defines the networks
behind the figures.

## Contents

| path | contents |
|---|---|
| `letter.tex`, `letter.pdf` | the Letter: main text, references, End Matter with Appendices A to D |
| `supplement.tex`, `supplement.pdf` | the Supplemental Material; its Table S1 maps each statement of the Letter to its proof |
| `refs.bib` | bibliography |
| `figs/`, `tikz/` | the six figures (PDF and SVG) with the data they read (`figs/data/`), and their TikZ sources |
| `code/` | `models.py` (networks, bounds, circuit, ensembles), `make_figdata.py` (data behind the figures), `check_letter.py` (exact checks); `code/lib/` holds the modules shared with the note |
| `tools/` | `buildfig.sh` (builds a figure), `count_words.py` (length of the Letter) |
| `note/` | the note *Scattering matrices of coarse-grained sets*: PDF, LaTeX source, its own code and checks, with its own `README.md` and `Makefile` |

## Reproducing

Needs Python 3 with the modules of `requirements.txt`, and TeX Live with `latexmk` and REVTeX 4.2.

```sh
make checks     # 19 exact checks, about half a minute
make figures    # recomputes the data and rebuilds the six figures
make            # letter.pdf and supplement.pdf
```

`code/check_letter.py` tests every equation of the Letter, every lemma and proposition of the
Supplemental Material, and every number that either quotes. All tests are exact linear algebra on
explicit networks drawn with fixed seeds; no trajectory is sampled. The header of the file lists which
function tests which statement.

The note is rebuilt in `note/` (`cd note && make all`, about 15 minutes).

## How the Letter relates to the note

The note develops the results at length, for words of any number of sets and with a calculus of
pictograms. The Letter keeps two results, tells them through scattering and an electrical circuit, and
adds the reference of a set, the ensembles of Fig. 4 and several proofs. Some names differ:

| Letter | note |
|---|---|
| reflection, transmission | return, passage |
| effective current | demand |
| transmission force, excess force | passage force, excess passage force |
| Eq. (5) | door bound |

## Status

Unpublished work. All rights reserved. The text and the proofs were written with an AI system and
tested numerically.
