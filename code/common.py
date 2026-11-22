"""Shared helpers for the checks of the synthesis note.

The record, the bounds and the ring quantities are computed by the modules of the report R11
("Thermodynamic inference from visits", 12 November 2026): visits.py, affinity.py and examples.py.
This package carries unchanged copies of them in the folder r11/.
Convention: W[i, j] = rate i -> j, phi[i, j] = stationary flux i -> j.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
NOTE11 = os.path.join(HERE, "r11")
if NOTE11 not in sys.path:
    sys.path.append(NOTE11)          # appended, so that scripts of this folder take precedence

import numpy as np  # noqa: E402

import affinity as A  # noqa: E402,F401
import visits as V  # noqa: E402,F401

SEED = 20261113


def rates_from_fluxes(phi):
    """Rates of a Markov chain with uniform occupations and the given balanced stationary fluxes."""
    phi = np.array(phi, dtype=float)
    out, inn = phi.sum(axis=1), phi.sum(axis=0)
    assert np.allclose(out, inn, rtol=1e-9, atol=1e-12 * phi.sum()), "fluxes are not balanced"
    return phi * phi.shape[0]


def connected(phi):
    adj = (phi + phi.T) > 0
    n = adj.shape[0]
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in np.nonzero(adj[i])[0]:
            if j not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == n


def cyclomatic_number(phi):
    adj = np.triu((phi + phi.T) > 0, 1)
    return int(adj.sum()) - phi.shape[0] + 1


def record_from_fluxes(phi, lab, digits=40):
    """Record (rates of the words of two and three labels) computed directly from balanced stationary fluxes, in multiprecision.

    Same output convention as visits.record (Phi, nbrs, N), but without solving for the stationary law:
    the exit probabilities of a set depend on the fluxes only.  Used for networks whose fluxes span many
    orders of magnitude, where the double-precision solve of visits.record loses accuracy.
    """
    import mpmath as mp

    mp.mp.dps = digits
    phi = np.array(phi, dtype=float)
    lab = np.asarray(lab)
    n = int(lab.max()) + 1
    idx = [np.where(lab == X)[0] for X in range(n)]
    Phi = np.zeros((n, n))
    for X in range(n):
        for Y in range(n):
            if X != Y:
                Phi[X, Y] = phi[np.ix_(idx[X], idx[Y])].sum()
    nbrs, N = [], []
    for Z in range(n):
        nb = [X for X in range(n) if X != Z and (Phi[X, Z] > 0 or Phi[Z, X] > 0)]
        iz = list(idx[Z])
        m = len(iz)
        M = mp.zeros(m, m)
        for a, i in enumerate(iz):
            M[a, a] = mp.fsum(mp.mpf(float(x)) for x in phi[i, :])
            for b, j in enumerate(iz):
                if a != b:
                    M[a, b] = -mp.mpf(float(phi[i, j]))
        table = np.zeros((len(nb), len(nb)))
        for y, Y in enumerate(nb):
            rhs = mp.matrix([mp.fsum(mp.mpf(float(phi[i, j])) for j in idx[Y]) for i in iz])
            h = mp.lu_solve(M, rhs)                      # h[c] = P(exit to Y | at c)
            for x, X in enumerate(nb):
                table[x, y] = float(mp.fsum(mp.mpf(float(phi[k, i])) * h[a]
                                            for a, i in enumerate(iz) for k in idx[X]))
        nbrs.append(nb)
        N.append(table)
    return dict(n=n, Phi=Phi, nbrs=nbrs, N=N, lab=lab, idx=idx, phi=phi)
