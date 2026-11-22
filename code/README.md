# Numerical checks

The six scripts test the statements of the note on explicit networks by solving linear equations. No
trajectory is simulated. Appendix B of the note lists, for each script and part, the statement that it
tests and the outcome.

| script | subject | time |
|---|---|---|
| `check_pictograms.py` | the three rules of the pictograms, every identity written with them, the numbers of the running example and of the figures, the constructions of Appendix A, sets with three or more doors | 2 min |
| `check_words.py` | words of any length: products, cuts, series law, tables of any depth, irreversibility of words, the ten-state example | 30 s |
| `check_lp_dominates.py` | the linear program of the packing bound against the door bound and against the best packing with the costs of the net currents in place of the door costs | 5 s |
| `check_path_exact.py` | paths of sets: the network of the proof attains the door bound | 5 s |
| `check_ring_branches.py` | the two forms of the ring force; the driven ring with reversible branches | 15 s |
| `check_force_general.py` | force bounds for coarse graphs that are not rings | 11 min |
| `make_numbers.py` | writes `../report/numbers.tex` from the outputs and asserts each quoted statement | |
| `compare_outputs.py` | compares the outputs and `numbers.tex` with `reference/` | |

Each check writes `<name>_output.json`. Run them with `make checks numbers verify` in the folder above,
or one by one in this folder with `python3 <script>`.

Conventions: `W[i, j]` is the rate of the jump from i to j and `phi[i, j]` its stationary flux. Random
ensembles use the seed 20261113 (`common.py`).

Other folders:

- `r11/`: `visits.py`, `affinity.py`, `examples.py`, unchanged copies of the modules of the report
  "Thermodynamic inference from visits" (12 November 2026), which compute the record, the bounds and
  the examples. `common.py` puts this folder on the module path.
- `referee_v2/`: `rv2_relay.py` and `rv2_common.py`, the literal implementation of the construction in the
  proof of the reduction to relays, written by an AI referee. `check_words.py` imports it.
- `reference/`: the outputs and `numbers.tex` as shipped, for `compare_outputs.py`.
- `figures/`: the scripts behind three figures whose numbers are no longer printed in the drawings.
  `coarse_graining_network.py` computes the network of the figures on coarse-graining and on what a
  door hides (fluxes, the scattering matrix of Z, landing shares, exit distributions).
  `rooms_matrices.py` lists the five matrices of the figure of five sets with their derived
  quantities. `state_diagram_check.py` tests the identities behind the state diagram of a set with two
  doors and computes its marked points. Each writes the `.txt` file next to it. They are not part of
  `make checks`; run them one by one with `python3 figures/<script>`.
