"""Model networks of the Letter and the quantities computed from their scattering matrices.

Everything is exact linear algebra on explicit networks; no trajectory is simulated.
The record (fluxes between sets and scattering matrices) is computed with the modules in lib/, which are
unchanged copies of the modules of the authors' synthesis note of 14 November 2026.

Conventions (those of lib/visits.py): W[i, j] is the rate of the jump i -> j, lab[i] the set of i.
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.path.join(HERE, "lib")
if LIB not in sys.path:
    sys.path.append(LIB)

import affinity as A  # noqa: E402
import visits as V  # noqa: E402


# ----------------------------------------------------------------------------------- Appendix A of the Letter
def remove_inner_edges(phi, lab, Z):
    """Replace the set Z by microstates without edges between them (Appendix A of the Letter).

    phi[i, j] is the stationary flux of the jump i -> j (balanced at every microstate), lab[i] the set of i.
    Returns the new fluxes and labels.  One microstate s of Z with a neighbor in Z is removed per step:
    every passage i -> s -> k becomes a direct jump, except the passages between two neighbors outside Z,
    which go through a new microstate s' of Z that is joined to these neighbors only.
    """
    phi = np.array(phi, dtype=float)
    lab = list(lab)
    while True:
        n = phi.shape[0]
        members = [i for i in range(n) if lab[i] == Z]
        s = next((i for i in members if any(phi[i, j] > 0 or phi[j, i] > 0 for j in members if j != i)), None)
        if s is None:
            return phi, np.array(lab)
        x, y = phi[:, s].copy(), phi[s, :].copy()          # fluxes into s and out of s
        lam = x.sum()
        nbrs = [i for i in range(n) if i != s and (x[i] > 0 or y[i] > 0)]
        outside = [i for i in nbrs if lab[i] != Z]
        phi[s, :] = 0.0
        phi[:, s] = 0.0
        for i in nbrs:
            for k in nbrs:
                if i != k and (lab[i] == Z or lab[k] == Z):
                    phi[i, k] += x[i] * y[k] / lam
        if outside:
            xo, yo = x[outside].sum(), y[outside].sum()
            # the freed index s is reused for the new microstate s'
            for i in outside:
                phi[i, s] = x[i] * yo / lam
                phi[s, i] = y[i] * xo / lam
        else:                                              # s had no neighbor outside Z: drop the index
            keep = [i for i in range(n) if i != s]
            phi = phi[np.ix_(keep, keep)]
            lab = [lab[i] for i in keep]


def mixture_of_set(phi, lab, Z, neighbors):
    """Terms (lambda_c, p_c, q_c) of the scattering matrix of Z in a network without edges inside Z."""
    lab = np.asarray(lab)
    terms = []
    for c in np.where(lab == Z)[0]:
        lam = phi[:, c].sum()
        if lam <= 0:
            continue
        p = np.array([phi[np.where(lab == X)[0], c].sum() for X in neighbors]) / lam
        q = np.array([phi[c, np.where(lab == X)[0]].sum() for X in neighbors]) / lam
        terms.append((lam, p, q))
    return terms


def record_from_phi(phi, lab):
    """Record of a network given by balanced stationary fluxes (uniform occupations are assumed for the rates)."""
    phi = np.array(phi, dtype=float)
    return V.record(phi * phi.shape[0], lab)


# ----------------------------------------------------------------------------------- fast record for ensembles
def fast_record(W, lab):
    """Fluxes between sets and scattering matrices, by one matrix inversion per set.

    A visit to Z that enters at the microstate c leaves to the set Y with the probability
    h_Y(c) = sum_k G_ck sum_{j in Y} W_kj, where G is the inverse of minus the generator restricted to Z.
    With the entry fluxes e_X(c) = sum_{i in X} phi_ic, the rate of visits is n_XZY = sum_c e_X(c) h_Y(c).
    Returns the same keys as visits.record (n, Phi, N, nbrs, phi, W, lab); it is checked against that function
    in check_letter.py and is used for the ensembles of Fig. 4, for which visits.record is slow.
    """
    W = np.asarray(W, dtype=float)
    lab = np.asarray(lab)
    _, phi = V.fluxes(W)
    n = int(lab.max()) + 1
    Q = W - np.diag(W.sum(axis=1))
    idx = [np.where(lab == Z)[0] for Z in range(n)]
    Phi = np.zeros((n, n))
    for X in range(n):
        for Y in range(n):
            if X != Y:
                Phi[X, Y] = phi[np.ix_(idx[X], idx[Y])].sum()
    N, nbrs = [], []
    for Z in range(n):
        S = idx[Z]
        nb = [X for X in range(n) if X != Z and (Phi[X, Z] > 0 or Phi[Z, X] > 0)]
        G = np.linalg.inv(-Q[np.ix_(S, S)])
        E = np.array([phi[np.ix_(idx[X], S)].sum(axis=0) for X in nb])           # entry fluxes, one row per neighbor
        H = np.array([G @ W[np.ix_(S, idx[Y])].sum(axis=1) for Y in nb]).T        # exit probabilities, one column each
        N.append(E @ H)
        nbrs.append(nb)
    return dict(n=n, Phi=Phi, N=N, nbrs=nbrs, phi=phi, W=W, lab=lab)


def entropy_production(phi):
    """Entropy production rate of the fluxes phi."""
    m = (phi > 0) & (phi.T > 0)
    return 0.5 * float(((phi - phi.T)[m] * np.log(phi[m] / phi.T[m])).sum())


def apparent_and_bound(rec):
    """Apparent entropy production and the bound of Eq. (5), from fluxes between sets and reflections only."""
    Phi, n = rec["Phi"], rec["n"]
    nu = [N.sum() for N in rec["N"]]

    def delta(Z, X):
        x = rec["nbrs"][Z].index(X)
        N = rec["N"][Z]
        return nu[Z] * N[x, x] - N[x, :].sum() * N[:, x].sum()

    app = bound = 0.0
    for X in range(n):
        for Y in range(X + 1, n):
            K, J = Phi[X, Y] + Phi[Y, X], Phi[X, Y] - Phi[Y, X]
            if K <= 0:
                continue
            D = math.sqrt(J * J + 4.0 * max(0.0, -delta(X, Y), -delta(Y, X)))
            app += 2.0 * J * math.atanh(J / K) if abs(J) > 0 else 0.0
            bound += 2.0 * D * math.atanh(min(D / K, 1.0 - 1e-16)) if D > 0 else 0.0
    return app, bound


def bound_of_set(N):
    """Eq. (7): least dissipation of the edges with an end in a set with two neighbors, from its 2 x 2 scattering matrix."""
    assert N.shape == (2, 2), "Eq. (7) is for a set with two neighbors"
    J, K = N[0, 1] - N[1, 0], N[0, 1] + N[1, 0]
    D = math.sqrt(J * J + 4.0 * max(0.0, N[0, 1] * N[1, 0] - N[0, 0] * N[1, 1]))
    return 2.0 * D * math.atanh(min(D / K, 1.0 - 1e-16)) if D > 0 else 0.0


def largest_weighted_sum_on_ring(h):
    """max of sum_Z w_Z h_Z over w_Z >= 0 with w_Z + w_Z' <= 1 for neighbors on a ring (h in the order of the ring).

    The largest value is attained by the weight one on sets that are pairwise not neighbors or by 1/2 on every set.
    """
    n = len(h)
    hp = [max(x, 0.0) for x in h]

    def best_path(vals):
        take, skip = 0.0, 0.0
        for v in vals:
            take, skip = skip + v, max(take, skip)
        return max(take, skip)
    indep = max(best_path(hp[1:]), hp[0] + (best_path(hp[2:n - 1]) if n > 3 else 0.0))
    return max(indep, 0.5 * sum(h), 0.0)


def bounds_with_single_sets_on_ring(rec):
    """For sets with two neighbors each that form a ring: Eq. (5), half the sum of the bounds of single sets
    (Eq. (7); Section S4 of the Supplemental Material), and the largest combination of the two over the weights
    (not used in the Letter).

    The combination is Eq. (5) plus the largest weighted sum of the excesses
    e_Z = sigma*_Z - Psi(D_b, A_b) - Psi(D_b', A_b') of the sets over their two boundaries.
    """
    order = A.ring_order(rec)
    if order is None:
        raise ValueError("the sets do not form a ring")
    n, Phi = rec["n"], rec["Phi"]
    nu = [N.sum() for N in rec["N"]]

    def delta(Z, X):
        x = rec["nbrs"][Z].index(X)
        N = rec["N"][Z]
        return nu[Z] * N[x, x] - N[x, :].sum() * N[:, x].sum()

    term = []                                            # boundary k joins order[k] and order[k+1]
    for k in range(n):
        X, Y = order[k], order[(k + 1) % n]
        K, J = Phi[X, Y] + Phi[Y, X], Phi[X, Y] - Phi[Y, X]
        D = math.sqrt(J * J + 4.0 * max(0.0, -delta(X, Y), -delta(Y, X)))
        term.append(2.0 * D * math.atanh(min(D / K, 1.0 - 1e-16)) if D > 0 else 0.0)
    single = [bound_of_set(rec["N"][Z]) for Z in order]
    excess = [single[k] - term[k - 1] - term[k] for k in range(n)]
    eq5 = sum(term)
    return eq5, 0.5 * sum(single), eq5 + largest_weighted_sum_on_ring(excess)


def ring_affinity_bounds(rec):
    """Apparent affinity and the bound F of Eq. (8) for sets that form a ring with a net current.

    Returns (apparent, F, J); F is the largest value over the weights, which on a ring is attained either by
    weights one on sets that are pairwise not neighbors or by the weight 1/2 on every set.
    """
    import itertools
    order = A.ring_order(rec)
    if order is None:
        raise ValueError("the sets do not form a ring")
    n, Phi = rec["n"], rec["Phi"]
    J = Phi[order[0], order[1]] - Phi[order[1], order[0]]
    if abs(J) < 1e-12 * Phi.sum():                 # no cycle winds around the ring: nothing to bound
        return 0.0, 0.0, 0.0
    s = 1.0 if J > 0 else -1.0
    fb = [s * math.log(Phi[order[k], order[(k + 1) % n]] / Phi[order[(k + 1) % n], order[k]]) for k in range(n)]
    fZ = []
    for k in range(n):
        Z = order[k]
        nb, N = rec["nbrs"][Z], rec["N"][Z]
        i, j = nb.index(order[k - 1]), nb.index(order[(k + 1) % n])
        fZ.append(s * math.log(N[i, j] / N[j, i]))
    h = [fZ[k] - fb[k - 1] - fb[k] for k in range(n)]
    hp = [max(x, 0.0) for x in h]
    # largest weight of an independent set on the cycle of sets (dynamic programming over the two cases of set 0)
    def best_path(vals):
        take, skip = 0.0, 0.0
        for v in vals:
            take, skip = skip + v, max(take, skip)
        return max(take, skip)
    indep = max(best_path(hp[1:]), hp[0] + (best_path(hp[2:n - 1]) if n > 3 else 0.0))
    extra = max(indep, 0.5 * sum(h))
    return sum(fb), sum(fb) + max(extra, 0.0), abs(J)


def max_affinity_per_winding(rec):
    """Maximum affinity of a ring of sets: the largest affinity per winding among the simple cycles that wind
    around the ring, with the windings counted in the direction of the net current (small networks only).

    The ratio affinity / windings of a cycle does not depend on the direction in which the cycle is run, but
    its sign depends on the direction in which the windings are counted.  A cycle that is driven against the
    net current therefore has a negative ratio and does not enter the maximum.  (max_winding_affinity of
    note 13 takes absolute values and can be larger.)
    """
    import networkx as nx
    order = A.ring_order(rec)
    if order is None:
        raise ValueError("the sets do not form a ring")
    W, lab, n = rec["W"], rec["lab"], rec["n"]
    Phi = rec["Phi"]
    s = 1.0 if Phi[order[0], order[1]] > Phi[order[1], order[0]] else -1.0
    posn = {Z: k for k, Z in enumerate(order)}
    G = nx.Graph()
    for i, j in zip(*np.nonzero(np.triu((W > 0) | (W.T > 0), 1))):
        G.add_edge(int(i), int(j))
    best = -math.inf
    for cyc in nx.simple_cycles(G):
        if len(cyc) < 3:
            continue
        aff, wind = 0.0, 0
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            aff += math.log(W[a, b] / W[b, a])
            d = (posn[lab[b]] - posn[lab[a]]) % n
            wind += 1 if d == 1 else (-1 if d == n - 1 else 0)
        if wind != 0:
            assert wind % n == 0
            best = max(best, s * aff / (wind // n))
    return best


def edge_conductances(phi):
    """Conductance of every edge: the logarithmic mean of its two stationary fluxes (zero where there is no edge)."""
    g = np.zeros_like(phi)
    mask = (phi > 0) & (phi.T > 0)
    diff = phi - phi.T
    close = mask & (np.abs(diff) <= 1e-12 * (phi + phi.T))
    far = mask & ~close
    g[far] = diff[far] / np.log(phi[far] / phi.T[far])
    g[close] = phi[close]
    return g


def logmean(x, y):
    """Logarithmic mean of two positive numbers."""
    return x if abs(x - y) <= 1e-12 * (x + y) else (x - y) / math.log(x / y)


def conductance_of_boundary(rec, X, Y):
    """Conductance of the edges between the sets X and Y, which are resistors in parallel (Appendix D)."""
    lab = np.asarray(rec["lab"])
    g = edge_conductances(rec["phi"])
    return float(g[np.ix_(np.where(lab == X)[0], np.where(lab == Y)[0])].sum())


def conductance_of_set(rec, Z):
    """Conductance of the edges with an end in the set Z between its two neighbors, each taken as one terminal.

    The microstates of one neighbor are held at the potential 1, those of the other at 0, and the potentials of
    the microstates of Z are free; the power dissipated on the edges with an end in Z is the conductance.
    Appendix D of the Letter states that it is at most the logarithmic mean of the two transmission rates.
    """
    lab = np.asarray(rec["lab"])
    nb = rec["nbrs"][Z]
    if len(nb) != 2:
        raise ValueError("the set must have two neighbors")
    g = edge_conductances(rec["phi"])
    S, iX, iY = (np.where(lab == k)[0] for k in (Z, nb[0], nb[1]))
    gSS, gSX, gSY = g[np.ix_(S, S)], g[np.ix_(S, iX)].sum(axis=1), g[np.ix_(S, iY)].sum(axis=1)
    A = np.diag(gSS.sum(axis=1) + gSX + gSY) - gSS
    V = np.linalg.solve(A, gSX)
    power = float((gSX * (1.0 - V) ** 2).sum() + (gSY * V ** 2).sum()
                  + 0.5 * (gSS * (V[:, None] - V[None, :]) ** 2).sum())
    return power


def ring_conductance(rec, boundary=0):
    """Conductance G of a ring of sets and the currents of the minimizer (Appendix D).

    G is the least power of a unit electromotive force placed on one boundary,
    G = min_v sum_e g_e (d_e - v_j + v_i)^2, with the conductance g_e of an edge equal to the logarithmic mean of
    its two stationary fluxes and d_e = 1 on the edges of that boundary in the direction of the net current.  The
    boundary is the one between the sets order[boundary] and order[boundary + 1] of the ring.  The minimizer solves
    a linear system with the weighted Laplacian of the network.
    Returns (G, currents of the minimizer as an antisymmetric matrix, conductances g_e, net current J > 0).
    """
    order = A.ring_order(rec)
    if order is None:
        raise ValueError("the sets do not form a ring")
    phi, lab, Phi = rec["phi"], np.asarray(rec["lab"]), rec["Phi"]
    J = Phi[order[0], order[1]] - Phi[order[1], order[0]]
    sgn = 1.0 if J > 0 else -1.0
    n = len(phi)
    g = edge_conductances(phi)
    mask = g > 0
    d = np.zeros((n, n))
    X, Y = order[boundary % len(order)], order[(boundary + 1) % len(order)]
    ix, iy = np.where(lab == X)[0], np.where(lab == Y)[0]
    d[np.ix_(ix, iy)] = sgn
    d[np.ix_(iy, ix)] = -sgn
    d *= mask
    L = np.diag(g.sum(axis=1)) - g
    b = -(g * d).sum(axis=1)
    v = np.zeros(n)
    v[1:] = np.linalg.solve(L[1:, 1:], b[1:])                 # the potential of microstate 0 is set to zero
    cur = g * (d - v[None, :] + v[:, None])                   # currents of the minimizer, antisymmetric
    assert np.abs(cur.sum(axis=1)).max() <= 1e-9 * np.abs(cur).max(), "the currents of the minimizer are conserved"
    G = 0.5 * (cur * d).sum()
    return G, cur, g, abs(J)


def current_over_conductance(rec):
    """J / G for sets that form a ring: the net current around the ring times the resistance of the ring."""
    G, _, _, J = ring_conductance(rec)
    return J / G


# ----------------------------------------------------------------------------------- ensembles of Fig. 4
def random_graph(n, rng, deg, drive, spread):
    """Connected random graph; rates exp(b + a/2) and exp(b - a/2), b ~ N(0, spread), a ~ drive N(0, 1)."""
    import networkx as nx
    while True:
        Adj = np.triu(rng.random((n, n)) < deg / (n - 1), 1)
        if nx.is_connected(nx.from_numpy_array((Adj + Adj.T).astype(int))):
            break
    W = np.zeros((n, n))
    for i, j in zip(*np.where(Adj)):
        b, a = rng.normal(0, spread), drive * rng.normal()
        W[i, j], W[j, i] = math.exp(b + a / 2), math.exp(b - a / 2)
    return W


def merge_neighbors(W, targets, rng):
    """Nested partitions into connected sets: merge the two adjacent sets of smallest joint size until each
    target number of sets is reached (ties broken at random).  Returns {number of sets: labels}."""
    n = len(W)
    Adj = (W > 0) | (W.T > 0)
    lab = np.arange(n)
    out, k = {}, n
    while k > min(targets):
        pairs = sorted({(min(lab[i], lab[j]), max(lab[i], lab[j])) for i, j in zip(*np.where(np.triu(Adj, 1)))
                        if lab[i] != lab[j]})
        size = np.bincount(lab, minlength=n)
        score = np.array([size[a] + size[b] for a, b in pairs], float) + 1e-3 * rng.random(len(pairs))
        a, b = pairs[int(np.argmin(score))]
        lab[lab == b] = a
        k -= 1
        if k in targets:
            out[k] = np.unique(lab, return_inverse=True)[1]
    return out


def two_lanes(L, rng, f, ratio, w, noise=0.5, spread=0.5):
    """Two lanes around a ring of L positions with opposite biases and random rates.

    Microstates 2r (lane 0) and 2r + 1 (lane 1) at the position r.  Rates exp(b + a/2) forward and exp(b - a/2)
    backward with b ~ N(0, spread); a = f + noise N(0, 1) on lane 0, a = -ratio f + noise N(0, 1) on lane 1, and
    a = noise N(0, 1) on the edges between the lanes, whose rates are multiplied by w.
    """
    n = 2 * L
    W = np.zeros((n, n))
    for r in range(L):
        nxt = (r + 1) % L
        for i, j, a0, scale in ((2 * r, 2 * r + 1, 0.0, w), (2 * r, 2 * nxt, f, 1.0), (2 * r + 1, 2 * nxt + 1, -ratio * f, 1.0)):
            b, a = rng.normal(0, spread), a0 + noise * rng.normal()
            W[i, j], W[j, i] = scale * math.exp(b + a / 2), scale * math.exp(b - a / 2)
    return W, np.repeat(np.arange(L), 2)


def one_force(L, m, rng, f, sE=1.0, sB=1.0, p_in=0.7, p_out=0.5):
    """L columns of m microstates on a ring, driven by one force: rates exp(-B_ij) exp[(E_i - E_j + f d_ij)/2].

    E_i ~ N(0, sE), B_ij = B_ji ~ N(0, sB); d_ij = +1 on an edge from a column to the next one, -1 backward, and 0
    inside a column.  Two microstates of one column are joined with the probability p_in, two of consecutive
    columns with p_out.  Every cycle has the affinity f L times the number of its windings around the ring.
    """
    n = L * m
    col = np.repeat(np.arange(L), m)
    while True:
        E = sE * rng.standard_normal(n)
        W = np.zeros((n, n))
        for z in range(L):
            for i in range(m):
                a = z * m + i
                for j in range(i + 1, m):
                    if rng.random() < p_in:
                        b = z * m + j
                        k = math.exp(-sB * rng.standard_normal())
                        W[a, b], W[b, a] = k * math.exp((E[a] - E[b]) / 2), k * math.exp((E[b] - E[a]) / 2)
                for j in range(m):
                    if rng.random() < p_out:
                        b = ((z + 1) % L) * m + j
                        k = math.exp(-sB * rng.standard_normal())
                        W[a, b], W[b, a] = k * math.exp((E[a] - E[b] + f) / 2), k * math.exp((E[b] - E[a] - f) / 2)
        # The network must be connected and some cycle must wind around the ring (otherwise no current flows).
        # Heights: +1 for a step to the next column, -1 for a step back.  A cycle winds if and only if some
        # edge is inconsistent with the heights found by a search from one microstate.
        Adj = (W > 0) | (W.T > 0)
        height, stack, winds = {0: 0}, [0], False
        while stack:
            i = stack.pop()
            for j in np.nonzero(Adj[i])[0]:
                j = int(j)
                d = (col[j] - col[i]) % L
                step = 1 if d == 1 else (-1 if d == L - 1 else 0)
                if j not in height:
                    height[j] = height[i] + step
                    stack.append(j)
                elif height[j] != height[i] + step:
                    winds = True
        if len(height) == n and winds:
            return W, col
