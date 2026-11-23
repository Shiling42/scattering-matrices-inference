"""Network behind fig_coarse_graining and fig_door_anatomy.

A stationary Markov jump process on 15 microstates in four sets X, Y, Z, W.  The script computes
the fluxes, the jumps between sets n_XY, the scattering matrix N^Z of the set Z from
    n_XZY = sum_{c in Z} e_X(c) P_{c->Y},   e_X(c) = sum_{i in X} phi_ic,
with P_{c->Y} from the exit equations of Z, checks the margins, cross-checks N^Z with
code/r11/visits.py of note 13 and with a simulated trajectory, and prints everything that the
figures show.  Run:  python3 coarse_graining_network.py > coarse_graining_numbers.txt
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
NOTE13 = HERE.parent / "r11"

SETS = ["X", "Y", "Z", "W"]
# microstate: (set, drawing coordinates in panel 1 of fig_coarse_graining, in cm)
MS = {
    "x1": ("X", (0.40, 3.55)), "x2": ("X", (1.25, 3.75)), "x3": ("X", (0.55, 2.80)), "x4": ("X", (1.40, 2.95)),
    "y1": ("Y", (3.05, 3.75)), "y2": ("Y", (3.95, 3.55)), "y3": ("Y", (2.90, 2.95)), "y4": ("Y", (3.75, 2.80)),
    "z1": ("Z", (1.45, 1.62)), "z2": ("Z", (2.12, 1.85)), "z5": ("Z", (2.80, 1.62)),
    "z3": ("Z", (1.62, 0.72)), "z4": ("Z", (2.75, 0.80)),
    "w1": ("W", (0.38, 1.20)), "w2": ("W", (0.55, 0.55)),
}
NAMES = list(MS)
IDX = {n: k for k, n in enumerate(NAMES)}
LAB = np.array([SETS.index(MS[n][0]) for n in NAMES])

# edges with rates (forward i->j, backward j->i)
EDGES = [
    # inside X, Y, W: fast and reversible
    ("x1", "x2", 2.0, 2.0), ("x1", "x3", 2.0, 2.0), ("x2", "x4", 2.0, 2.0), ("x3", "x4", 2.0, 2.0),
    ("y1", "y2", 2.0, 2.0), ("y1", "y3", 2.0, 2.0), ("y2", "y4", 2.0, 2.0), ("y3", "y4", 2.0, 2.0),
    ("w1", "w2", 2.0, 2.0),
    # inside Z: a ring z1 -> z2 -> z5 -> z4 -> z3 -> z1, driven clockwise
    ("z1", "z2", 3.0, 0.5), ("z2", "z5", 3.0, 0.5), ("z5", "z4", 3.0, 0.5),
    ("z4", "z3", 3.0, 0.5), ("z3", "z1", 3.0, 0.5),
    # boundary X-Z: three strands from x3, x4 landing on z1, z2 (biased into Z)
    ("x3", "z1", 1.5, 0.6), ("x4", "z1", 1.5, 0.6), ("x4", "z2", 1.5, 0.6),
    # boundary Y-Z: three strands from y3, y4 landing on z5, z4 (biased out of Z)
    ("y3", "z5", 0.6, 1.0), ("y4", "z5", 0.6, 1.0), ("y4", "z4", 0.6, 1.0),
    # boundary W-Z: two strands from w1, w2 landing on z3
    ("w1", "z3", 1.0, 1.0), ("w2", "z3", 1.0, 1.0),
    # boundary X-Y: one strand
    ("x2", "y1", 0.4, 1.5),
]


def rate_matrix():
    n = len(NAMES)
    W = np.zeros((n, n))
    for a, b, f, r in EDGES:
        W[IDX[a], IDX[b]] = f
        W[IDX[b], IDX[a]] = r
    return W


def stationary(W):
    Q = W - np.diag(W.sum(axis=1))
    A = Q.T.copy()
    A[-1, :] = 1.0
    rhs = np.zeros(len(W))
    rhs[-1] = 1.0
    return np.linalg.solve(A, rhs)


def main():
    W = rate_matrix()
    pi = stationary(W)
    phi = pi[:, None] * W                     # phi[i, j] = flux i -> j
    lam = phi.sum(axis=0)                      # visit rate of each microstate
    assert np.allclose(phi.sum(axis=0), phi.sum(axis=1))
    # time unit: rescale so that the visit rate of Z is 1 (a common factor of all rates)
    idx = {S: np.where(LAB == k)[0] for k, S in enumerate(SETS)}
    nu_Z_raw = sum(phi[np.ix_(idx[S], idx["Z"])].sum() for S in "XYW")
    scale = 1.0 / nu_Z_raw * 10.0              # visit rate of Z = 10 visits per time unit
    W = W * scale
    phi = phi * scale
    lam = lam * scale

    n = {(A, B): phi[np.ix_(idx[A], idx[B])].sum() for A in SETS for B in SETS if A != B}
    doors = ["X", "Y", "W"]                    # doors of Z, in the order of rows and columns
    Zs = idx["Z"]
    Q = W - np.diag(W.sum(axis=1))
    out = np.stack([W[np.ix_(Zs, idx[Y])].sum(axis=1) for Y in doors], axis=1)
    P = np.linalg.solve(-Q[np.ix_(Zs, Zs)], out)                 # P[c, y] = P_{c -> y}
    assert np.allclose(P.sum(axis=1), 1.0)
    E = np.stack([phi[np.ix_(idx[X], Zs)].sum(axis=0) for X in doors], axis=0)  # E[x, c] = e_X(c)
    N = E @ P
    nu = N.sum()

    # margins
    for a, X in enumerate(doors):
        assert np.isclose(N[a].sum(), n[(X, "Z")])
        assert np.isclose(N[:, a].sum(), n[("Z", X)])
    assert np.isclose(nu, sum(n[(X, "Z")] for X in doors))
    assert np.linalg.matrix_rank(N, tol=1e-9) == 3

    # cross-check 1: code of note 13
    sys.dont_write_bytecode = True             # note 13 is read-only
    sys.path.insert(0, str(NOTE13))
    import visits
    rec = visits.record(W, LAB)
    nb = [SETS[k] for k in rec["nbrs"][2]]
    perm = [nb.index(X) for X in doors]
    N13 = rec["N"][2][np.ix_(perm, perm)]
    assert np.allclose(N, N13), (N, N13)

    # cross-check 2: a simulated trajectory
    rng = np.random.default_rng(20261114)
    out_rates = W.sum(axis=1)
    cum = np.cumsum(W / out_rates[:, None], axis=1)
    njumps = 1_500_000
    s = IDX["x1"]
    T = 0.0
    labs = [LAB[s]]
    tchange = [0.0]                            # times at which the label changes
    us = rng.random(njumps)
    ts = rng.exponential(1.0, njumps)
    for k in range(njumps):
        T += ts[k] / out_rates[s]
        s = int(np.searchsorted(cum[s], us[k]))
        if LAB[s] != labs[-1]:
            labs.append(LAB[s])
            tchange.append(T)
    labs = np.array(labs)
    tchange = np.array(tchange)
    zi, di = SETS.index("Z"), [SETS.index(X) for X in doors]
    Nsim = np.zeros((3, 3))
    mid = np.where(labs[1:-1] == zi)[0] + 1
    for m in mid:
        Nsim[di.index(labs[m - 1]), di.index(labs[m + 1])] += 1
    Nsim /= T
    count = Nsim * T
    err = np.sqrt(np.maximum(count, 1)) / T
    assert np.all(np.abs(Nsim - N) < 5 * err), (Nsim, N)

    # a stretch of the label sequence for panel 3: passage XZY, one jump, return XZX
    seq = "".join(SETS[k] for k in labs)
    # among the stretches of this form, take the one whose dwell times are most even (readable strip)
    target, best = None, 0.0
    for a in range(len(seq) - 8):
        w = seq[a:a + 8]
        if w[0:3] == "XZY" and w[5:8] == "XZX" and "Z" not in w[3:5]:
            d = np.diff(tchange[a:a + 9])
            if d.min() / d.sum() > best:
                target, best = (a, w), d.min() / d.sum()
    assert target is not None

    # relay with the same jump rates as Z (fig_door_anatomy, right)
    ein = np.array([n[(X, "Z")] for X in doors])
    eout = np.array([n[("Z", X)] for X in doors])
    Nrelay = np.outer(ein, eout) / ein.sum()

    f2 = lambda v: f"{v:#.2g}" if abs(v) < 10 else f"{v:.0f}"
    pr = print
    pr("Network of fig_coarse_graining / fig_door_anatomy (generated by network.py; do not edit)")
    pr(f"time unit chosen so that the visit rate of Z is nu_Z = {nu:.4f}")
    pr("\nmicrostates: name set x y  stationary probability  visit rate lambda")
    for k, nm in enumerate(NAMES):
        S, (x, y) = MS[nm]
        pr(f"  {nm} {S}  ({x:.2f},{y:.2f})  pi={pi[k]:.4f}  lambda={lam[k]:.4f}")
    pr("\nedges: i j  W_ij W_ji  phi_ij phi_ji  (rates in the rescaled time unit)")
    for a, b, f, r in EDGES:
        i, j = IDX[a], IDX[b]
        pr(f"  {a}-{b}  {W[i, j]:.4f} {W[j, i]:.4f}  {phi[i, j]:.4f} {phi[j, i]:.4f}")
    pr("\njumps between sets n_AB (words of two labels)")
    for (A, B), v in n.items():
        if v > 0:
            pr(f"  n_{A}{B} = {v:.4f}")
    pr("\nboundaries: strands, traffic K = n_AB + n_BA, net current J = n_AB - n_BA")
    for A, B in [("X", "Z"), ("Y", "Z"), ("W", "Z"), ("X", "Y")]:
        strands = [(a, b) for a, b, *_ in EDGES if {MS[a][0], MS[b][0]} == {A, B}]
        pr(f"  {A}{B}: {len(strands)} strands {strands}  K={n[(A, B)] + n[(B, A)]:.4f}  "
           f"J={n[(A, B)] - n[(B, A)]:.4f}")
    pr("\nentry fluxes e_D(c) into the microstates of Z, and shares e_D(c)/n_DZ")
    zn = [NAMES[k] for k in Zs]
    for a, X in enumerate(doors):
        pr(f"  door {X}: " + "  ".join(f"{zn[c]}: {E[a, c]:.4f} ({E[a, c] / ein[a]:.3f})"
                                       for c in range(len(Zs)) if E[a, c] > 0))
    pr("\nexit probabilities P_{c->D} (rows c in Z, columns D = X, Y, W)")
    for c in range(len(Zs)):
        pr(f"  {zn[c]}: " + "  ".join(f"{P[c, b]:.4f}" for b in range(3)))
    pr("\nscattering matrix N^Z (rows: in from X, Y, W; columns: out to X, Y, W)")
    for a, X in enumerate(doors):
        pr(f"  {X}: " + "  ".join(f"{N[a, b]:.4f}" for b in range(3))
           + "    printed: " + "  ".join(f2(N[a, b]) for b in range(3)))
    pr(f"  row sums  = n_XZ, n_YZ, n_WZ = " + ", ".join(f"{v:.4f}" for v in N.sum(axis=1)))
    pr(f"  col sums  = n_ZX, n_ZY, n_ZW = " + ", ".join(f"{v:.4f}" for v in N.sum(axis=0)))
    pr(f"  total     = nu_Z = {nu:.4f};  singular values " + ", ".join(f"{v:.3f}" for v in np.linalg.svd(N)[1]))
    pr("  exit distributions (row / row sum):")
    for a, X in enumerate(doors):
        pr(f"    in from {X}: " + "  ".join(f"{N[a, b] / ein[a]:.3f}" for b in range(3)))
    pr("  passage currents n_XZY - n_YZX: " + ", ".join(
        f"{doors[a]}{doors[b]}: {N[a, b] - N[b, a]:.4f}" for a in range(3) for b in range(a + 1, 3)))
    pr("\ncross-check: visits.record of note 13 agrees (max diff "
       f"{np.abs(N - N13).max():.1e}); simulation, {njumps} jumps, time {T:.0f}:")
    for a, X in enumerate(doors):
        pr(f"  {X}: " + "  ".join(f"{Nsim[a, b]:.4f}+-{err[a, b]:.4f}" for b in range(3)))
    pr(f"\nlabel sequence for panel 3 (simulation, labels {target[0]}..{target[0] + 7}): {target[1]}")
    pr("  context: " + seq[target[0] - 6:target[0] + 14])
    a0 = target[0]
    dwell = tchange[a0 + 1:a0 + 9] - tchange[a0:a0 + 8]
    pr("  dwell times: " + "  ".join(f"{v:.4f}" for v in dwell))
    pr("  dwell shares of the stretch: " + "  ".join(f"{v / dwell.sum():.3f}" for v in dwell))
    pr("\nrelay c with the same jump rates as Z: n_XcY = n_Xc n_cY / lambda_c, lambda_c = nu_Z")
    pr("  entry fluxes n_Xc, n_Yc, n_Wc = " + ", ".join(f"{v:.4f} ({f2(v)})" for v in ein))
    pr("  exit fluxes  n_cX, n_cY, n_cW = " + ", ".join(f"{v:.4f} ({f2(v)})" for v in eout))
    for a, X in enumerate(doors):
        pr(f"  {X}: " + "  ".join(f"{Nrelay[a, b]:.4f}" for b in range(3))
           + "    printed: " + "  ".join(f2(Nrelay[a, b]) for b in range(3)))
    pr("  exit distribution of every row: " + "  ".join(f"{v / ein.sum():.3f}" for v in eout))


if __name__ == "__main__":
    main()
