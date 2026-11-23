"""Referee v2: independent helpers (written for this audit; nothing imported from the author's code).

Convention: phi[i, j] = stationary flux of the jump i -> j (balanced: row sums = column sums).
lab[i] = label of the set of microstate i.
"""
import itertools
import math

import numpy as np

SEED = 7102611


# ----------------------------------------------------------------------------- networks
def random_fluxes(ns, rng, p_edge=0.6, spread=1.2):
    """Balanced stationary fluxes of a random connected network with reversible edges."""
    while True:
        adj = np.triu(rng.random((ns, ns)) < p_edge, 1)
        adj = adj | adj.T
        if is_connected(adj):
            break
    W = np.exp(spread * rng.standard_normal((ns, ns))) * adj
    return fluxes_from_rates(W)


def fluxes_from_rates(W):
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    n = W.shape[0]
    Q = W - np.diag(W.sum(axis=1))
    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    pi = np.linalg.solve(A, b)
    return pi[:, None] * W


def is_connected(adj):
    adj = np.asarray(adj) > 0
    n = adj.shape[0]
    seen = {0}
    stack = [0]
    while stack:
        i = stack.pop()
        for j in np.nonzero(adj[i] | adj[:, i])[0]:
            j = int(j)
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return len(seen) == n


def balanced(phi, tol=1e-10):
    return np.allclose(phi.sum(axis=0), phi.sum(axis=1), rtol=tol, atol=tol * phi.sum())


def random_labels(ns, n, rng):
    while True:
        lab = rng.integers(0, n, ns)
        if len(set(lab.tolist())) == n:
            return lab


# ----------------------------------------------------------------------------- thermodynamics
def ep_pair(x, y):
    if x <= 0 and y <= 0:
        return 0.0
    if x <= 0 or y <= 0:
        return math.inf
    return (x - y) * math.log(x / y)


def epr(phi):
    n = phi.shape[0]
    return sum(ep_pair(phi[i, j], phi[j, i]) for i in range(n) for j in range(i + 1, n))


def Psi(D, K):
    if D <= 0:
        return 0.0
    if D >= K:
        return math.inf
    return 2.0 * D * math.atanh(D / K)


def psi(t):
    return 2.0 * t * math.atanh(t)


def logmean(x, y):
    if x <= 0 or y <= 0:
        return 0.0
    if abs(x - y) < 1e-13 * max(x, y):
        return 0.5 * (x + y)
    return (x - y) / (math.log(x) - math.log(y))


# ----------------------------------------------------------------------------- words
def word_rate(phi, lab, word):
    """Exact rate of a word of labels (Rule 1 + Rule 2), by a transfer-matrix sum over the hidden paths."""
    lab = np.asarray(lab)
    lam = phi.sum(axis=1)
    P = phi / lam[:, None]
    idx = [np.where(lab == Z)[0] for Z in range(int(lab.max()) + 1)]
    for a, b in zip(word[:-1], word[1:]):
        if a == b:
            return 0.0
    if len(word) == 1:
        raise ValueError("one-letter word: use visit_rate")
    v = phi[np.ix_(idx[word[0]], idx[word[1]])].sum(axis=0)
    for k in range(1, len(word) - 1):
        iz, nx = idx[word[k]], idx[word[k + 1]]
        inside = np.linalg.inv(np.eye(len(iz)) - P[np.ix_(iz, iz)])
        v = v @ inside @ P[np.ix_(iz, nx)]
    return float(v.sum())


def record(phi, lab):
    """One-step rates Phi[X, Y] and visit tables N[Z][x, y] over nbrs[Z]."""
    lab = np.asarray(lab)
    n = int(lab.max()) + 1
    lam = phi.sum(axis=1)
    P = phi / lam[:, None]
    idx = [np.where(lab == Z)[0] for Z in range(n)]
    Phi = np.zeros((n, n))
    for X in range(n):
        for Y in range(n):
            if X != Y:
                Phi[X, Y] = phi[np.ix_(idx[X], idx[Y])].sum()
    nbrs, N = [], []
    for Z in range(n):
        nb = [X for X in range(n) if X != Z and (Phi[X, Z] > 0 or Phi[Z, X] > 0)]
        iz = idx[Z]
        inside = np.linalg.inv(np.eye(len(iz)) - P[np.ix_(iz, iz)])
        E = np.stack([phi[np.ix_(idx[X], iz)].sum(axis=0) for X in nb], axis=0)
        H = np.stack([inside @ P[np.ix_(iz, idx[Y])].sum(axis=1) for Y in nb], axis=1)
        nbrs.append(nb)
        N.append(E @ H)
    return dict(n=n, Phi=Phi, nbrs=nbrs, N=N, idx=idx, lab=lab, phi=phi)


def door_demand(rec, Z, X):
    nb = rec["nbrs"][Z]
    N = rec["N"][Z]
    x = nb.index(X)
    nu = N.sum()
    K = rec["Phi"][X, Z] + rec["Phi"][Z, X]
    J = rec["Phi"][X, Z] - rec["Phi"][Z, X]
    return math.sqrt(max(J * J, K * K - 4 * nu * N[x, x]))


def sigma_door(rec):
    n = rec["n"]
    tot = 0.0
    per = {}
    for X in range(n):
        for Y in range(X + 1, n):
            if Y in rec["nbrs"][X]:
                K = rec["Phi"][X, Y] + rec["Phi"][Y, X]
                D = max(door_demand(rec, X, Y), door_demand(rec, Y, X))
                per[(X, Y)] = (D, K)
                tot += Psi(D, K)
    return tot, per


def sigma_one(rec):
    n = rec["n"]
    return sum(ep_pair(rec["Phi"][X, Y], rec["Phi"][Y, X]) for X in range(n) for Y in range(X + 1, n))


def twodoor_cost(N):
    K = N[0, 1] + N[1, 0]
    J = N[0, 1] - N[1, 0]
    D = math.sqrt(max(J * J, K * K - 4 * N[0, 0] * N[1, 1]))
    return Psi(D, K), D, K


def has_internal_edges(phi, lab):
    lab = np.asarray(lab)
    same = lab[:, None] == lab[None, :]
    return bool(((phi > 0) & same).any())


def ring_order(rec):
    n = rec["n"]
    if n < 3 or any(len(nb) != 2 for nb in rec["nbrs"]):
        return None
    order = [0, rec["nbrs"][0][0]]
    while len(order) < n:
        a, b = rec["nbrs"][order[-1]]
        order.append(b if a == order[-2] else a)
    return order if len(set(order)) == n else None


def path_order(rec):
    n = rec["n"]
    deg = [len(nb) for nb in rec["nbrs"]]
    if sorted(deg) != [1, 1] + [2] * (n - 2):
        return None
    start = deg.index(1)
    order = [start, rec["nbrs"][start][0]]
    while len(order) < n:
        a, b = rec["nbrs"][order[-1]]
        order.append(b if a == order[-2] else a)
    return order if len(set(order)) == n else None
