"""The linear program of the packing bound Sigma_2 dominates both closed forms.

Sigma_2 (the packing bound of the note, Theorem "Packing bound"; note 11, Theorem 5.5): minimise sum_b s_b subject to
    s_b >= Psi(D_b, K_b) for every boundary,   sum_{b at Z} s_b >= local cost of Z for every set.
Closed form of note 12 (Statement 5.2, which that note calls its packing bound):
    Sigma_1 + max_w sum_Z w_Z (local cost of Z - cost of the net currents on its boundaries),
    w >= 0, w_X + w_Y <= 1 for neighbouring sets.
Door bound: sum_b Psi(D_b, K_b).
With the same local costs, Sigma_2 >= max(closed form of note 12, door bound); the script checks this on random
networks and random partitions and counts how often the inequality is strict.
"""
import json
import os

import numpy as np
from scipy.optimize import linprog

from common import HERE, SEED, V


def packing(rec, floors):
    n, Phi = rec["n"], rec["Phi"]
    walls = [(X, Y) for X in range(n) for Y in range(X + 1, n) if Phi[X, Y] + Phi[Y, X] > 0]
    psi = {b: V.ep_pair(Phi[b[0], b[1]], Phi[b[1], b[0]]) for b in walls}
    q = np.array([floors[Z] - sum(psi[(min(Z, X), max(Z, X))] for X in rec["nbrs"][Z]) for Z in range(n)])
    Aub = np.zeros((len(walls), n))
    for k, (X, Y) in enumerate(walls):
        Aub[k, X] = Aub[k, Y] = 1.0
    res = linprog(-q, A_ub=Aub, b_ub=np.ones(len(walls)), bounds=[(0, None)] * n, method="highs")
    return sum(psi.values()) - res.fun


def main(trials=1500):
    rng = np.random.default_rng(SEED)
    out = dict(cases=0, equilibrium_networks=0, below=0, strictly_above=0, largest_gain_over_sigma=0.0, above_sigma=0)
    for _ in range(trials):
        ns = int(rng.integers(5, 11))
        W = V.random_network(ns, rng)
        n = int(rng.integers(3, min(ns, 7) + 1))
        rec = V.record(W, V.random_partition(ns, n, rng))
        floors = [V.local_floor(N) for N in rec["N"]]
        two = V.sigma_two(rec, floors=floors)
        door, _ = V.sigma_door(rec)
        best = max(door, packing(rec, floors))
        sigma = V.epr(rec["phi"])
        tol = 1e-10 * rec["phi"].sum()            # differences are judged against the total flux
        out["cases"] += 1
        out["equilibrium_networks"] += int(sigma < tol)      # random trees: every bound must vanish
        out["below"] += int(two < best - tol)
        out["above_sigma"] += int(two > sigma + tol)
        if sigma > tol and two > best + 1e-6 * sigma:
            out["strictly_above"] += 1
            out["largest_gain_over_sigma"] = max(out["largest_gain_over_sigma"], float((two - best) / sigma))
    json.dump(out, open(os.path.join(HERE, "check_lp_dominates_output.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
