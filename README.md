# Scattering matrices of coarse-grained sets

*Thermodynamic inference from the order of visits.*

Mingqian Bian and Shiling Liang, 14 November 2026.

The note, its LaTeX source, and the code that reproduces every number it quotes.

The note is [`scattering_matrices_note.pdf`](scattering_matrices_note.pdf) (77 pages, SHA-256
`3467642276d4f0d0dcdda8e7b394895841906fec3618b142622f64a470209dd2`).

## Question and results

A Markov jump process is observed through a partition of its states, and only the order in which
the sets are visited is recorded. The note asks how much of the entropy production, and of the
cycle affinities, of every hidden network that reproduces this order can be inferred from it.

1. **The scattering matrix of a set.** The rates of the visits to a set, sorted by the neighboring
   set through which a visit enters (row) and the one through which it leaves (column), form the
   scattering matrix of the set. Time reversal transposes it. Every set can be replaced by a mixture
   of memoryless microstates that has the same order of visits and no larger entropy production.
   The edges of the set therefore dissipate at least the cost of the cheapest mixture with its
   scattering matrix, which is explicit for a set with two neighbors.
2. **Equilibrium.** The scattering matrices are compatible with equilibrium if and only if each is
   symmetric and completely positive.
3. **A lower bound on the entropy production for any partition.** Two neighboring sets constrain
   the same edges, so each boundary is counted once, with the larger of the two lower bounds. The
   resulting door bound has the form of the microscopic entropy production, with boundaries in place
   of edges, and equals it when every set is a single microstate. It equals the least entropy
   production compatible with the scattering matrices on every path of sets and, under an explicit
   condition, on every ring of sets.
4. **A lower bound on the cycle affinity.** On a ring of sets with a net current, the same matrices
   bound the largest cycle affinity per winding.

The note extends these results to words of more than three labels, both as the scattering matrix of
a region of merged sets and as tables of any depth for one set. It writes all results in a calculus
of pictograms with three rules.

The proofs (Appendix A of the note) were written with an AI system and tested numerically
(Appendix B). They have not yet been checked by a person. Section 10 of the note describes the use
of AI.

## Contents

| path | contents |
|---|---|
| `scattering_matrices_note.pdf` | the note, a copy of `report/main.pdf` |
| `report/` | the LaTeX source: one file per section in `sections/`, the TikZ sources of the 17 figures in `tikz/` and the built figures in `figs/`, the numbers written by the code in `numbers.tex`, and the pictogram package `doorglyphs.sty` |
| `code/` | the six numerical checks of Appendix B, the reference outputs in `reference/`, and the scripts behind three figures. See `code/README.md` |
| `requirements.txt`, `versions.txt` | the Python modules and the tools used, with their versions |
| `Makefile` | one command per step |

## Reproducing

The code needs Python 3 with numpy, scipy, mpmath and networkx (`pip install -r requirements.txt`).
The note needs a TeX Live installation with `latexmk`.

```sh
make all
```

runs, in order, `make checks` (about 15 minutes), `make numbers`, `make verify`, `make figures` and
`make note`. `make verify` compares the outputs of the checks and `report/numbers.tex` with
`code/reference/` and prints `REPRODUCED` if they agree to a relative difference of 1e-6. The random
ensembles use the seed 20261113. On macOS, if `make` stops with a message about the Xcode licence,
run `export DEVELOPER_DIR=/Library/Developer/CommandLineTools` first.

## Status

Unpublished work. All rights reserved.
