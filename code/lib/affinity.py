"""Affinity side: conductance of the log-mean circuit and observable bounds for rings of sets."""
import itertools
import math

import numpy as np
import networkx as nx

import visits as V


def ring_order(rec):
    """Cyclic order of the sets if the coarse graph is a single ring (every set has two neighbours)."""
    n = rec["n"]
    if any(len(nb) != 2 for nb in rec["nbrs"]):
        return None
    order = [0, rec["nbrs"][0][0]]
    while len(order) < n:
        a, b = rec["nbrs"][order[-1]]
        order.append(b if a == order[-2] else a)
    return order if set(order) == set(range(n)) else None


def ring_quantities(rec):
    """J, G, alpha_b, beta_Z and the observable force F_ring for a ring of sets."""
    order = ring_order(rec)
    if order is None:
        raise ValueError("coarse graph is not a ring")
    n = rec["n"]
    Phi = rec["Phi"]
    J = Phi[order[0], order[1]] - Phi[order[1], order[0]]
    if abs(J) < 1e-12 * Phi.sum():            # no net circulation (in particular: no cycle winds around the ring)
        J = 0.0
    circ = V.circulation(rec)
    G = J * J / circ["circ"] if (J != 0.0 and circ["circ"] > 0) else math.inf
    j = abs(J)
    alpha, beta = [], []
    for k in range(n):
        X, Y = order[k], order[(k + 1) % n]
        alpha.append(math.atanh(j / (Phi[X, Y] + Phi[Y, X])))          # boundary k: between order[k], order[k+1]
    for k in range(n):
        Z = order[k]
        N = rec["N"][Z]
        Kp = N[0, 1] + N[1, 0]
        beta.append(math.atanh(j / Kp) if Kp > 0 else 0.0)        # a set without passages carries no current
    # independent sets of ring nodes: set k touches boundaries k-1 and k
    best = 2.0 * sum(alpha)                                              # empty set: apparent ring affinity
    arg = ()
    for r in range(1, n // 2 + 1):
        for I in itertools.combinations(range(n), r):
            if any(((b - a) % n in (1, n - 1)) for a, b in itertools.combinations(I, 2)):
                continue
            touched = set()
            for k in I:
                touched.update({k, (k - 1) % n})
            val = 2.0 * sum(beta[k] for k in I) + 2.0 * sum(alpha[b] for b in range(n) if b not in touched)
            if val > best:
                best, arg = val, I
    joint = sum(beta)
    F = max(best, joint)
    return dict(J=J, G=G, JoverG=j / G, alpha=alpha, beta=beta, apparent=2.0 * sum(alpha), joint=joint,
                indep=best, indep_set=arg, F=F, order=order, sigma_circ=circ["circ"])


def max_winding_affinity(rec):
    """Largest |affinity| over simple cycles that wind around a ring of sets (small networks only)."""
    order = ring_order(rec)
    W, lab = rec["W"], rec["lab"]
    posn = {Z: k for k, Z in enumerate(order)}
    n = rec["n"]
    Gd = nx.DiGraph()
    for i, j in V.edge_list(rec["phi"]):
        Gd.add_edge(i, j)
        Gd.add_edge(j, i)
    best = 0.0
    for cyc in nx.simple_cycles(Gd):
        if len(cyc) < 3:
            continue
        aff, wind = 0.0, 0
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            aff += math.log(W[a, b] / W[b, a])
            d = (posn[lab[b]] - posn[lab[a]]) % n
            wind += 1 if d == 1 else (-1 if d == n - 1 else 0)
        if wind != 0 and wind % n == 0:
            best = max(best, abs(aff) / abs(wind // n))
    return best
