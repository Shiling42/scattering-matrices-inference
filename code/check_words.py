"""Numerical check of the statements on words of any length (tables of depth k, word irreversibility).

Part 1   words as products of flux blocks and propagators; closing, reversal, scattering matrix
Part 2   Dyson equation for the merging of two neighbouring sets
Part 3   cuts: factorization at a single microstate and at a rank-one boundary; rank of word tables
Part 4   series law for two sets joined by a single edge; the junction of two edges
Part 5   reduction to relays: tables of depth k are mixtures of the same relays; equilibrium
Part 6   the bound of depth k
Part 7   irreversibility of words; the double winding
Part 8   the ten-state example
Part 9   the running example
Part 10  equilibrium conductance of a two-door set; durations

Exact linear algebra on explicit networks.  Convention: phi[i, j] = stationary flux of the jump i -> j.
Output: check_words_output.json, log: check_words_log.txt
"""
import itertools
import json
import math
import os
import sys
import time

import numpy as np

from common import SEED, V, connected, rates_from_fluxes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "referee_v2"))
import check_pictograms as CP  # noqa: E402
import rv2_relay as RL  # noqa: E402

rng = np.random.default_rng(SEED)
OUT = {}
LOG = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.append(s)


# ----------------------------------------------------------------------------------------- basics
def sigma(phi):
    s = 0.0
    n = phi.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if phi[i, j] > 0 or phi[j, i] > 0:
                s += (phi[i, j] - phi[j, i]) * math.log(phi[i, j] / phi[j, i])
    return s


def Psi(D, K):
    if D <= 0:
        return 0.0
    if D >= K:
        return math.inf
    return 2 * D * math.atanh(D / K)


def pairwise_bound(M):
    d = M.shape[0]
    tot = 0.0
    for a in range(d):
        for b in range(a + 1, d):
            K = M[a, b] + M[b, a]
            if K <= 0:
                continue
            D2 = max((M[a, b] - M[b, a]) ** 2, K * K - 4 * M[a, a] * M[b, b])
            tot += Psi(math.sqrt(max(D2, 0.0)), K)
    return tot


def certificate_bound(M):
    if M.shape[0] < 2:
        return 0.0
    S = 0.5 * (M + M.T)
    w, U = np.linalg.eigh(S)
    g = U[:, 0] / np.abs(U[:, 0]).max()
    return max(0.0, -4.0 * float(g @ M @ g))


def Delta(p, q, tol=1e-14):
    tot = 0.0
    for a, b in zip(p, q):
        if a > tol and b > tol:
            tot += (a - b) * math.log(a / b)
        elif (a > tol) != (b > tol):
            return math.inf
    return tot


def numrank(M, rtol=1e-9):
    if M.size == 0:
        return 0
    s = np.linalg.svd(M, compute_uv=False)
    return int((s > rtol * s[0]).sum()) if s[0] > 0 else 0


class Net:
    """Flux blocks, propagators and word rates of a network observed through the partition lab."""

    def __init__(self, phi, lab, transpose=True):
        self.phi = np.array(phi, float)
        self.lab = np.asarray(lab)
        self.n = int(self.lab.max()) + 1
        self.idx = [np.where(self.lab == Z)[0] for Z in range(self.n)]
        self.lam = self.phi.sum(axis=1)
        self.scale = self.phi.sum()
        self.tol = 1e-12 * self.scale
        self.G = [np.linalg.inv(np.diag(self.lam[iz]) - self.phi[np.ix_(iz, iz)]) for iz in self.idx]
        self.B = {}
        for X in range(self.n):
            for Y in range(self.n):
                if X != Y:
                    b = self.phi[np.ix_(self.idx[X], self.idx[Y])]
                    if b.sum() > 0:
                        self.B[(X, Y)] = b
        self.nbr = [[Y for Y in range(self.n) if (Z, Y) in self.B] for Z in range(self.n)]
        self._T = Net(self.phi.T, self.lab, transpose=False) if transpose else None

    @property
    def T(self):
        return self._T

    def rate(self, w):
        """n_w = 1^T Phi_{Z0 Z1} Gamma_{Z1} Phi_{Z1 Z2} ... Phi_{Z(m-1) Zm} 1."""
        if any((w[a], w[a + 1]) not in self.B for a in range(len(w) - 1)):
            return 0.0
        v = self.B[(w[0], w[1])].sum(axis=0)
        for a in range(1, len(w) - 1):
            v = v @ self.G[w[a]] @ self.B[(w[a], w[a + 1])]
        return float(v.sum())

    def all_words(self, m):
        """Rates of all words of 2 to m labels along adjacent sets (dict word -> rate)."""
        out = {}

        def rec(w, v):
            out[w] = float(v.sum())
            if len(w) == m:
                return
            vg = v @ self.G[w[-1]]
            for Y in self.nbr[w[-1]]:
                rec(w + (Y,), vg @ self.B[(w[-1], Y)])
        for (X, Y), b in self.B.items():
            rec((X, Y), b.sum(axis=0))
        return out

    def exits(self, Z, k):
        """R_v = Phi_{Z v1} Gamma_{v1} ... Phi_{v(k-1) vk} 1 (vector over Z) for all sequences v of k labels."""
        out = {}

        def rec(seq, M):
            if len(seq) == k:
                out[tuple(seq)] = M.sum(axis=1)
                return
            MG = M @ self.G[seq[-1]]
            for Y in self.nbr[seq[-1]]:
                rec(seq + [Y], MG @ self.B[(seq[-1], Y)])
        for Y in self.nbr[Z]:
            rec([Y], self.B[(Z, Y)])
        return out

    def table(self, Z, k):
        """Table of depth k: N[u, v] = n_{ubar Z v} over the doors of depth k (empty doors removed)."""
        R = self.exits(Z, k)
        L = self.T.exits(Z, k)                       # L_u = R_u of the transposed network
        doors = [v for v in R if R[v].sum() > self.tol and L[v].sum() > self.tol]
        if not doors:
            return doors, np.zeros((0, 0))
        Rm = np.array([R[v] for v in doors])
        Lm = np.array([L[v] for v in doors])
        return doors, Lm @ self.G[Z] @ Rm.T

    def Xi(self, m, words=None):
        words = self.all_words(m) if words is None else words
        tot = 0.0
        for w, a in words.items():
            if len(w) != m:
                continue
            b = words.get(w[::-1], 0.0)
            if a > self.tol and b > self.tol:
                tot += a * math.log(a / b)
        return tot

    def Bk(self, k):
        pw = ce = mx = 0.0
        for Z in range(self.n):
            _, M = self.table(Z, k)
            a, b = pairwise_bound(M), certificate_bound(M)
            pw, ce, mx = pw + a, ce + b, mx + max(a, b)
        return pw / (2 * k), ce / (2 * k), mx / (2 * k)


def random_case(eq=False, ns_range=(7, 10), n_range=(3, 5)):
    ns = int(rng.integers(ns_range[0], ns_range[1] + 1))
    n = int(rng.integers(n_range[0], min(n_range[1], ns - 1) + 1))
    W = V.random_network(ns, rng)
    lab = V.random_partition(ns, n, rng)
    if eq:
        S = np.exp(1.5 * rng.standard_normal((ns, ns)))
        phi = 0.5 * (S + S.T) * (W > 0)
        np.fill_diagonal(phi, 0.0)
        W = rates_from_fluxes(phi)
    else:
        phi = V.fluxes(W)[1]
    return phi, lab, W


def fluxes_on_edges(ns, edges, eq):
    phi = np.zeros((ns, ns))
    if eq:
        for i, j in edges:
            phi[i, j] = phi[j, i] = math.exp(1.5 * rng.standard_normal())
        return phi
    W = np.zeros((ns, ns))
    for i, j in edges:
        W[i, j] = math.exp(1.5 * rng.standard_normal())
        W[j, i] = math.exp(1.5 * rng.standard_normal())
    return V.fluxes(W)[1]


def random_words(net, m, count):
    out = []
    for _ in range(count):
        w = [int(rng.integers(net.n))]
        while len(w) < m:
            w.append(int(rng.choice(net.nbr[w[-1]])))
        out.append(tuple(w))
    return out


# ========================================================================================= Part 1
def part1(ncase=300):
    err = dict(product_vs_rules=0.0, product_vs_rules_rel=0.0, enumeration=0.0, gamma_exit=0.0, gamma_entry=0.0,
               closing_last=0.0, closing_first=0.0, reversal=0.0, visit_table=0.0)
    cnt = dict(words=0, closing=0, reversal=0, tables=0)
    for c in range(ncase):
        phi, lab, W = random_case(eq=(c % 4 == 3))
        net = Net(phi, lab)
        sc = net.scale
        words = net.all_words(6)
        test = [w for w in words if len(w) <= 4] + random_words(net, 5, 40) + random_words(net, 6, 40)
        for w in test:
            r = net.rate(w)
            r2 = CP.word_rate(phi, lab, list(w))
            err["product_vs_rules"] = max(err["product_vs_rules"], abs(r - r2) / sc)
            if r2 > net.tol:
                err["product_vs_rules_rel"] = max(err["product_vs_rules_rel"], abs(r - r2) / r2)
            err["enumeration"] = max(err["enumeration"], abs(words[w] - r) / sc)
            cnt["words"] += 1
        for Z in range(net.n):
            iz = net.idx[Z]
            out = np.setdiff1d(np.arange(phi.shape[0]), iz)
            o = phi[np.ix_(iz, out)].sum(axis=1)
            e = phi[np.ix_(out, iz)].sum(axis=0)
            err["gamma_exit"] = max(err["gamma_exit"], np.abs(net.G[Z] @ o - 1).max())
            err["gamma_entry"] = max(err["gamma_entry"], np.abs(e @ net.G[Z] - 1).max())
        for w, r in words.items():
            if len(w) > 5:
                continue
            last = sum(words[w + (Y,)] for Y in net.nbr[w[-1]])
            first = sum(words[(X,) + w] for X in net.nbr[w[0]])
            err["closing_last"] = max(err["closing_last"], abs(last - r) / sc)
            err["closing_first"] = max(err["closing_first"], abs(first - r) / sc)
            cnt["closing"] += 1
        wt = net.T.all_words(6)
        for w, r in words.items():
            err["reversal"] = max(err["reversal"], abs(words[w[::-1]] - wt[w]) / sc)
            cnt["reversal"] += 1
        rec = V.record(W, lab)
        for Z in range(net.n):
            nb = rec["nbrs"][Z]
            assert nb == net.nbr[Z]
            iz = net.idx[Z]
            ev = [phi[np.ix_(net.idx[X], iz)].sum(axis=0) for X in nb]
            ov = [phi[np.ix_(iz, net.idx[Y])].sum(axis=1) for Y in nb]
            T = np.array([[ev[x] @ net.G[Z] @ ov[y] for y in range(len(nb))] for x in range(len(nb))])
            err["visit_table"] = max(err["visit_table"], np.abs(T - rec["N"][Z]).max() / sc)
            cnt["tables"] += 1
    viol = sum(v > 1e-9 for v in err.values())
    OUT["part1"] = dict(cases=ncase, counts=cnt, max_errors=err, violations=int(viol))
    log("part1", OUT["part1"])


# ========================================================================================= Part 2
def part2(ncase=300):
    e1 = e2 = 0.0
    tests = 0
    for c in range(ncase):
        phi, lab, W = random_case(eq=(c % 4 == 3))
        net = Net(phi, lab)
        for (Z1, Z2) in net.B:
            i1, i2 = net.idx[Z1], net.idx[Z2]
            iw = np.concatenate([i1, i2])
            GW = np.linalg.inv(np.diag(net.lam[iw]) - phi[np.ix_(iw, iw)])
            m = len(i1)
            G11, G12 = GW[:m, :m], GW[:m, m:]
            G1, G2 = net.G[Z1], net.G[Z2]
            P12, P21 = phi[np.ix_(i1, i2)], phi[np.ix_(i2, i1)]
            sc = np.abs(G11).max()
            e1 = max(e1, np.abs(G11 - (G1 + G1 @ P12 @ G2 @ P21 @ G11)).max() / sc)
            e2 = max(e2, np.abs(G12 - G11 @ P12 @ G2).max() / sc)
            tests += 1
    OUT["part2"] = dict(cases=ncase, merges=tests, max_rel_error_11=e1, max_rel_error_12=e2,
                        violations=int(e1 > 1e-9) + int(e2 > 1e-9))
    log("part2", OUT["part2"])


# ========================================================================================= Part 3
def labels_with_singleton(ns, n):
    while True:
        lab = np.empty(ns, int)
        s = int(rng.integers(ns))
        rest = [i for i in range(ns) if i != s]
        lab[s] = n - 1
        lab[rest] = rng.integers(0, n - 1, ns - 1)
        if len(set(lab[rest])) == n - 1:
            return lab


def prefixes(net, X, length):
    """Sequences u (read forward, ending next to X) of the given length such that (u, X) is a word."""
    seqs = [list(s) for s in net.exits(X, length)]          # (X, s1, ..., sL) -> reversed gives u
    return [tuple(reversed(s)) for s in seqs]


def suffixes(net, Y, length):
    return list(net.exits(Y, length))


def part3(ncase=300):
    # (a) a single microstate
    ea, ta = 0.0, 0
    for c in range(ncase):
        ns = int(rng.integers(7, 11))
        n = int(rng.integers(3, 6))
        W = V.random_network(ns, rng)
        lab = labels_with_singleton(ns, n)
        phi = V.fluxes(W)[1] if c % 4 != 3 else fluxes_on_edges(ns, [(i, j) for i in range(ns) for j in range(i + 1, ns) if W[i, j] > 0], True)
        net = Net(phi, lab)
        for Z in range(net.n):
            if len(net.idx[Z]) != 1:
                continue
            nu = sum(net.B[(X, Z)].sum() for X in net.nbr[Z])
            for lu in (1, 2):
                for lv in (1, 2):
                    for u in prefixes(net, Z, lu):
                        for v in suffixes(net, Z, lv):
                            lhs = net.rate(u + (Z,) + v) * nu
                            rhs = net.rate(u + (Z,)) * net.rate((Z,) + v)
                            ea = max(ea, abs(lhs - rhs) / net.scale ** 2)
                            ta += 1
    # (b) a rank-one boundary
    eb, tb, rank_one = 0.0, {"single_edge": 0, "one_target": 0}, 0
    for c in range(ncase):
        mode = "single_edge" if c % 2 == 0 else "one_target"
        while True:
            ns = int(rng.integers(7, 11))
            n = int(rng.integers(3, 6))
            W = V.random_network(ns, rng)
            lab = V.random_partition(ns, n, rng)
            pairs = [(X, Y) for X in range(n) for Y in range(n) if X != Y
                     and (W[np.ix_(lab == X, lab == Y)] > 0).any()]
            X, Y = pairs[int(rng.integers(len(pairs)))]
            xy = [(i, j) for i in np.where(lab == X)[0] for j in np.where(lab == Y)[0] if W[i, j] > 0]
            if mode == "single_edge":
                keep = [xy[int(rng.integers(len(xy)))]]
            else:
                y0 = xy[int(rng.integers(len(xy)))][1]
                keep = [e for e in xy if e[1] == y0]
            W2 = W.copy()
            for (i, j) in xy:
                if (i, j) not in keep:
                    W2[i, j] = W2[j, i] = 0.0
            if connected(W2):
                break
        phi = V.fluxes(W2)[1] if c % 4 < 2 else fluxes_on_edges(
            ns, [(i, j) for i in range(ns) for j in range(i + 1, ns) if W2[i, j] > 0], True)
        net = Net(phi, lab)
        rank_one += int(numrank(net.B[(X, Y)]) == 1)
        nXY = net.rate((X, Y))
        for lu in (1, 2):
            for lv in (1, 2):
                for u in prefixes(net, X, lu):
                    for v in suffixes(net, Y, lv):
                        lhs = net.rate(u + (X, Y) + v) * nXY
                        rhs = net.rate(u + (X, Y)) * net.rate((X, Y) + v)
                        eb = max(eb, abs(lhs - rhs) / net.scale ** 2)
                        tb[mode] += 1
    # (c) rank of the word tables
    rz = dict(tables=0, exceed=0, attained=0, attained_min=0)
    rxy = dict(tables=0, exceed=0, attained=0)
    for c in range(ncase):
        phi, lab, W = random_case(eq=(c % 4 == 3))
        net = Net(phi, lab)
        for Z in range(net.n):
            R = net.exits(Z, 2)
            L = net.T.exits(Z, 2)
            doors = list(R)
            M = np.array([L[u] for u in doors]) @ net.G[Z] @ np.array([R[v] for v in doors]).T
            r, m = numrank(M), len(net.idx[Z])
            rz["tables"] += 1
            rz["exceed"] += int(r > m)
            rz["attained"] += int(r == m)
            rz["attained_min"] += int(r == min(m, len(doors)))
        for (X, Y) in net.B:
            L = net.T.exits(X, 2)
            R = net.exits(Y, 2)
            core = net.G[X] @ net.B[(X, Y)] @ net.G[Y]
            M = np.array([L[u] for u in L]) @ core @ np.array([R[v] for v in R]).T
            r, rb = numrank(M), numrank(net.B[(X, Y)])
            rxy["tables"] += 1
            rxy["exceed"] += int(r > rb)
            rxy["attained"] += int(r == rb)
    OUT["part3"] = dict(cases_each=ncase,
                        a_single_microstate=dict(tests=ta, max_error=ea),
                        b_rank_one=dict(tests=tb, max_error=eb, boundary_rank_one=rank_one),
                        c_rank_Z=rz, c_rank_XY=rxy,
                        violations=int(ea > 1e-9) + int(eb > 1e-9) + rz["exceed"] + rxy["exceed"] + (ncase - rank_one))
    log("part3", OUT["part3"])


# ========================================================================================= Part 4
def series_network(eq, njunction):
    sx, s1, s2, sy = (int(rng.integers(1, 3)), int(rng.integers(2, 5)), int(rng.integers(2, 5)), int(rng.integers(1, 3)))
    lab = np.array([0] * sx + [1] * s1 + [2] * s2 + [3] * sy)
    ns = len(lab)
    g = [list(np.where(lab == k)[0]) for k in range(4)]
    edges = set()
    for grp in (g[1], g[2]):
        for k in range(1, len(grp)):
            edges.add((grp[int(rng.integers(k))], grp[k]))
        for a, b in itertools.combinations(grp, 2):
            if rng.random() < 0.4:
                edges.add((a, b))
    for grp in (g[0], g[3]):
        if len(grp) == 2 and rng.random() < 0.5:
            edges.add((grp[0], grp[1]))
    for A_, B_ in ((g[0], g[1]), (g[3], g[2])):
        for a in A_:
            edges.add((a, B_[int(rng.integers(len(B_)))]))
            for b in B_:
                if rng.random() < 0.3:
                    edges.add((a, b))
    a = rng.permutation(g[1])[:njunction]
    b = rng.permutation(g[2])[:njunction]
    for i, j in zip(a, b):
        edges.add((int(i), int(j)))
    if rng.random() < 0.5:
        edges.add((g[0][int(rng.integers(sx))], g[3][int(rng.integers(sy))]))
    edges = {(min(i, j), max(i, j)) for i, j in edges}
    return fluxes_on_edges(ns, sorted(edges), eq), lab


def part4(ncase=300):
    X, Z1, Z2, Y = 0, 1, 2, 3
    err = dict(series_fwd=0.0, series_bwd=0.0, alternating=0.0, forces=0.0, resistance=0.0)
    cnt = dict(noneq=0, eq=0)
    two = dict(force=[], resistance=[], resistance_normalized=[])
    for c in range(4 * ncase):
        eq = c % 2 == 1
        nj = 1 if c < 2 * ncase else 2
        phi, lab = series_network(eq, nj)
        net = Net(phi, lab)
        coarse = Net(phi, np.array([0, 1, 1, 2])[lab])
        assert sorted(net.nbr[X]) in ([Z1], [Z1, Y]) and sorted(net.nbr[Y]) in ([Z2], [X, Z2])
        assert numrank(net.B[(Z1, Z2)]) == nj
        r = net.rate
        nf, nb = coarse.rate((0, 1, 2)), coarse.rate((2, 1, 0))
        f1 = math.log(r((X, Z1, Z2)) / r((Z2, Z1, X)))
        f2 = math.log(r((Z1, Z2, Y)) / r((Y, Z2, Z1)))
        fb = math.log(r((Z1, Z2)) / r((Z2, Z1)))
        if nj == 1:
            pf = r((X, Z1, Z2)) * r((Z1, Z2, Y)) / (r((Z1, Z2)) - r((Z1, Z2, Z1)) * r((Z2, Z1, Z2)) / r((Z2, Z1)))
            pb = r((Y, Z2, Z1)) * r((Z2, Z1, X)) / (r((Z2, Z1)) - r((Z2, Z1, Z2)) * r((Z1, Z2, Z1)) / r((Z1, Z2)))
            err["series_fwd"] = max(err["series_fwd"], abs(pf - nf) / nf)
            err["series_bwd"] = max(err["series_bwd"], abs(pb - nb) / nb)
            rho2 = r((Z1, Z2, Z1)) / r((Z1, Z2))
            rho1 = r((Z2, Z1, Z2)) / r((Z2, Z1))
            for k in range(3):
                w = (X, Z1) + (Z2, Z1) * k + (Z2, Y)
                pred = r((X, Z1, Z2)) * (rho1 * rho2) ** k * r((Z1, Z2, Y)) / r((Z1, Z2))
                err["alternating"] = max(err["alternating"], abs(r(w) - pred) / pred)
            err["forces"] = max(err["forces"], abs(math.log(nf / nb) - (f1 + f2 - fb)))
            if eq:
                rhs = 1 / r((X, Z1, Z2)) + 1 / r((Z1, Z2, Y)) - 1 / r((Z1, Z2))
                err["resistance"] = max(err["resistance"], abs(1 / nf - rhs) * nf)
            cnt["eq" if eq else "noneq"] += 1
        else:
            if eq:
                rhs = 1 / r((X, Z1, Z2)) + 1 / r((Z1, Z2, Y)) - 1 / r((Z1, Z2))
                two["resistance"].append(1 / nf - rhs)
                two["resistance_normalized"].append((1 / nf - rhs) * nf)
            else:
                two["force"].append(math.log(nf / nb) - (f1 + f2 - fb))
    rng_of = lambda a: dict(n=len(a), min=float(min(a)), max=float(max(a)),
                            positive=int(sum(x > 1e-12 for x in a)), negative=int(sum(x < -1e-12 for x in a)))
    OUT["part4"] = dict(single_edge_cases=cnt, max_errors=err,
                        violations=int(sum(v > 1e-9 for v in err.values())),
                        two_edge_force_lhs_minus_rhs=rng_of(two["force"]),
                        two_edge_resistance_lhs_minus_rhs=rng_of(two["resistance"]),
                        two_edge_resistance_times_nXWY=rng_of(two["resistance_normalized"]))
    log("part4", OUT["part4"])


# ========================================================================================= Part 5
def relay_dists(phi, lab, c, doors):
    """q_c(v) and p_c(u) in a network without internal edges, by enumerating paths of k jumps."""
    lam = phi.sum(axis=1)
    P = phi / lam[:, None]
    Pb = phi.T / lam[:, None]                       # backward: P(previous = i | at c) = phi[i, c] / lam_c
    idx = {Z: np.where(lab == Z)[0] for Z in set(lab.tolist())}
    q, p = np.zeros(len(doors)), np.zeros(len(doors))
    for a, v in enumerate(doors):
        for M, out in ((P, q), (Pb, p)):
            x = M[c, idx[v[0]]]
            for t in range(1, len(v)):
                x = x @ M[np.ix_(idx[v[t - 1]], idx[v[t]])]
            out[a] = x.sum()
    return p, q


def part5(ncase=300):
    err = dict(word_rates=0.0, mixture=0.0, eq_asymmetry=0.0, eq_p_minus_q=0.0)
    min_eig = 0.0
    sig_increase = 0
    cnt = dict(noneq=0, eq=0, tables=0, relays=0)
    for c in range(ncase):
        eq = c % 2 == 1
        phi, lab, W = random_case(eq=eq)
        net = Net(phi, lab)
        phr, labr = RL.reduce_all(phi.copy(), lab.copy(), rng)
        red = Net(phr, labr)
        for Z in range(red.n):
            iz = red.idx[Z]
            assert not (phr[np.ix_(iz, iz)] > 0).any()
        if sigma(phr) > sigma(phi) * (1 + 1e-12):
            sig_increase += 1
        w0, w1 = net.all_words(5), red.all_words(5)
        for w in set(w0) | set(w1):
            err["word_rates"] = max(err["word_rates"], abs(w0.get(w, 0.0) - w1.get(w, 0.0)) / net.scale)
        lamr = phr.sum(axis=1)
        for Z in range(net.n):
            for k in (1, 2, 3):
                doors, N = net.table(Z, k)
                mix = np.zeros_like(N)
                for cc in red.idx[Z]:
                    p, q = relay_dists(phr, labr, int(cc), doors)
                    mix += lamr[cc] * np.outer(p, q)
                    if eq:
                        err["eq_p_minus_q"] = max(err["eq_p_minus_q"], np.abs(p - q).max())
                    cnt["relays"] += 1
                err["mixture"] = max(err["mixture"], np.abs(mix - N).max() / net.scale)
                cnt["tables"] += 1
                if eq and len(doors):
                    err["eq_asymmetry"] = max(err["eq_asymmetry"], np.abs(N - N.T).max() / np.abs(N).max())
                    ev = np.linalg.eigvalsh(0.5 * (N + N.T))
                    min_eig = min(min_eig, ev[0] / np.abs(ev).max())
        cnt["eq" if eq else "noneq"] += 1
    viol = int(sum(v > 1e-9 for v in err.values())) + sig_increase + int(min_eig < -1e-10)
    OUT["part5"] = dict(cases=ncase, counts=cnt, max_errors=err, eq_min_eig_relative=min_eig,
                        sigma_increased=sig_increase, violations=viol)
    log("part5", OUT["part5"])


# ========================================================================================= Part 6
def part6(ncase=300, nsingle=100):
    ratios = {k: dict(pairwise=[], certificate=[], larger=[]) for k in (1, 2, 3)}
    viol = 0
    relay_ratio = {k: [] for k in (1, 2, 3)}
    for c in range(ncase):
        phi, lab, W = random_case()
        net = Net(phi, lab)
        s = sigma(phi)
        for k in (1, 2, 3):
            b = net.Bk(k)
            for name, x in zip(("pairwise", "certificate", "larger"), b):
                ratios[k][name].append(x / s)
                viol += int(x > s * (1 + 1e-9))
        phr, labr = RL.reduce_all(phi.copy(), lab.copy(), rng)
        red = Net(phr, labr)
        sr = sigma(phr)
        lamr = phr.sum(axis=1)
        for k in (1, 2, 3):
            tot = 0.0
            for Z in range(red.n):
                doors = list(red.exits(Z, k))
                for cc in red.idx[Z]:
                    p, q = relay_dists(phr, labr, int(cc), doors)
                    tot += lamr[cc] * Delta(p, q)
            relay_ratio[k].append(tot / (2 * k * sr))
            viol += int(tot > 2 * k * sr * (1 + 1e-9))
    single_err = 0.0
    for c in range(nsingle):
        ns = int(rng.integers(6, 9))
        W = V.random_network(ns, rng)
        phi = V.fluxes(W)[1]
        net = Net(phi, np.arange(ns))
        s = sigma(phi)
        for k in (1, 2, 3):
            tot = 0.0
            for Z in range(ns):
                doors, N = net.table(Z, k)
                lz = net.lam[Z]
                tot += lz * Delta(N.sum(axis=1) / lz, N.sum(axis=0) / lz)
            single_err = max(single_err, abs(tot / (2 * k) - s) / s)
    viol += int(single_err > 1e-9)
    summ = lambda a: dict(median=float(np.median(a)), min=float(np.min(a)), max=float(np.max(a)))
    OUT["part6"] = dict(cases=ncase, singleton_cases=nsingle,
                        B_over_sigma={str(k): {nm: summ(v) for nm, v in ratios[k].items()} for k in (1, 2, 3)},
                        min_slack_rel={str(k): float(1 - max(ratios[k]["larger"])) for k in (1, 2, 3)},
                        relay_sum_over_2k_sigma_reduced={str(k): summ(relay_ratio[k]) for k in (1, 2, 3)},
                        singleton_equality_max_rel_error=single_err, violations=viol)
    log("part6", OUT["part6"])


# ========================================================================================= Part 7
def part7(ncase=300):
    worst = {m: 0.0 for m in range(2, 7)}
    viol = 0
    plug_nets, plug_max = 0, 0.0
    for c in range(ncase):
        phi, lab, W = random_case()
        net = Net(phi, lab)
        s = sigma(phi)
        words = net.all_words(6)
        xi = {m: net.Xi(m, words) for m in range(2, 7)}
        hit = False
        for m in range(2, 7):
            worst[m] = max(worst[m], xi[m] / ((m - 1) * s))
            viol += int(xi[m] > (m - 1) * s * (1 + 1e-9))
            if m > 2:
                inc = (xi[m] - xi[m - 1]) / s
                plug_max = max(plug_max, inc)
                hit = hit or inc > 1 + 1e-9
        plug_nets += int(hit)
    # the double winding
    phi = np.zeros((6, 6))
    for a in range(6):
        b = (a + 1) % 6
        phi[a, b], phi[b, a] = (2.0, 1.0) if a % 2 == 0 else (5.0, 4.0)
    net = Net(phi, [0, 1, 2, 0, 1, 2])
    s = sigma(phi)
    words = net.all_words(9)
    xi = {m: net.Xi(m, words) for m in range(2, 10)}
    dw = dict(sigma=s, sigma_expected=3 * math.log(2.5), Xi2=xi[2], Xi2_expected=6 * math.log(1.4),
              Xi3=xi[3], Xi3_expected=6 * math.log(2.5), inc3=xi[3] - xi[2], inc3_expected=6 * math.log(25 / 14),
              inc3_over_sigma=(xi[3] - xi[2]) / s,
              Xi_over_m1_sigma={str(m): xi[m] / ((m - 1) * s) for m in range(2, 10)},
              increment_over_sigma={str(m): (xi[m] - xi[m - 1]) / s for m in range(3, 10)},
              B_over_sigma={str(k): [x / s for x in net.Bk(k)] for k in (1, 2, 3)})
    dw_err = max(abs(dw["sigma"] - dw["sigma_expected"]), abs(dw["Xi2"] - dw["Xi2_expected"]),
                 abs(dw["Xi3"] - dw["Xi3_expected"]))
    dw["max_error_vs_expected"] = dw_err
    OUT["part7"] = dict(cases=ncase, worst_ratio={str(m): worst[m] for m in worst}, violations=viol + int(dw_err > 1e-9),
                        increment_above_sigma_networks=plug_nets, largest_increment_over_sigma=plug_max,
                        double_winding=dw)
    log("part7", OUT["part7"])


# ========================================================================================= Part 8
def part8():
    names = ["x", "a+", "b+", "y", "b-", "a-", "ta+", "tb+", "tb-", "ta-"]
    ix = {s: i for i, s in enumerate(names)}
    phi = np.zeros((10, 10))
    cyc = ["x", "a+", "b+", "y", "b-", "a-"]
    for a in range(6):
        i, j = ix[cyc[a]], ix[cyc[(a + 1) % 6]]
        phi[i, j], phi[j, i] = 4.0, 1.0
    for s_, t in (("a+", "ta+"), ("b+", "tb+"), ("b-", "tb-"), ("a-", "ta-")):
        phi[ix[s_], ix[t]] = phi[ix[t], ix[s_]] = 7.0
    fine = np.zeros(10, int)                              # X = 0, Z1 = 1, Z2 = 2, Y = 3
    for s_ in ("a+", "a-", "tb+", "tb-"):
        fine[ix[s_]] = 1
    for s_ in ("b+", "b-", "ta+", "ta-"):
        fine[ix[s_]] = 2
    fine[ix["y"]] = 3
    coarse = np.array([0, 1, 1, 2])[fine]
    net = Net(phi, fine)
    s = sigma(phi)
    words = net.all_words(7)
    xi = {str(m): net.Xi(m, words) for m in range(2, 8)}
    B = {str(k): [x / s for x in net.Bk(k)] for k in (1, 2, 3, 4)}
    doors, N = net.table(1, 2)
    ev = np.linalg.eigvalsh(0.5 * (N + N.T))
    rc = V.record(rates_from_fluxes(phi), coarse)
    sdoor = V.sigma_door(rc)[0]
    expected_door = 2 * Psi(math.sqrt(500 / 21), 10.0)
    netc = Net(phi, coarse)
    res = dict(sigma=s, sigma_expected=18 * math.log(4), Xi_fine=xi, B_over_sigma_fine=B,
               Z1_depth2_doors=[list(map(int, d)) for d in doors], Z1_depth2_table=N.tolist(),
               Z1_depth2_asymmetry=float(np.abs(N - N.T).max()), Z1_depth2_eigs=ev.tolist(),
               Z1_depth2_min_eig=float(ev[0]), coarse_door_bound=sdoor, coarse_door_expected=expected_door,
               coarse_door_over_sigma=sdoor / s, coarse_B1_pairwise_over_sigma=netc.Bk(1)[0] / s,
               coarse_visit_table_times21=(rc["N"][1] * 21).tolist())
    viol = int(abs(s - 18 * math.log(4)) > 1e-9) + int(max(abs(x) for x in xi.values()) > 1e-9) + \
        int(abs(B["1"][2]) > 1e-12) + int(abs(sdoor - expected_door) > 1e-9)
    res["violations"] = viol
    OUT["part8"] = res
    log("part8", res)


# ========================================================================================= Part 9
def part9():
    phi = np.zeros((6, 6))
    for a in range(3):
        b = (a + 1) % 3
        phi[a, b], phi[b, a] = 4.0, 1.0
        phi[3 + a, 3 + b], phi[3 + b, 3 + a] = 1.0, 2.0
        phi[a, 3 + a] = phi[3 + a, a] = 1.0
    net = Net(phi, [0, 1, 2, 0, 1, 2])
    s = sigma(phi)
    words = net.all_words(8)
    res = dict(sigma=s, sigma_expected=21 * math.log(2),
               B_over_sigma={str(k): [x / s for x in net.Bk(k)] for k in (1, 2, 3, 4)},
               Xi_over_m1_sigma={str(m): net.Xi(m, words) / ((m - 1) * s) for m in range(2, 9)},
               increment_over_sigma={str(m): (net.Xi(m, words) - net.Xi(m - 1, words)) / s for m in range(3, 9)})
    res["violations"] = int(abs(s - 21 * math.log(2)) > 1e-9) + int(any(
        x[2] > 1 + 1e-9 for x in res["B_over_sigma"].values()))
    OUT["part9"] = res
    log("part9", res)


# ========================================================================================= Part 10
def part10(ncase=300):
    # (a) equilibrium conductance of a two-door set
    ea, sets, tries = 0.0, 0, 0
    while sets < ncase:
        tries += 1
        phi, lab, W = random_case(eq=True)
        net = Net(phi, lab)
        for Z in range(net.n):
            if len(net.nbr[Z]) != 2:
                continue
            X, Y = net.nbr[Z]
            iz, ixx, iy = net.idx[Z], net.idx[X], net.idx[Y]
            m = len(iz)
            # resistor network on Z + {X merged} + {Y merged}, edges touching Z only, conductance phi_ij
            C = np.zeros((m + 2, m + 2))
            C[:m, :m] = phi[np.ix_(iz, iz)]
            C[:m, m] = phi[np.ix_(iz, ixx)].sum(axis=1)
            C[:m, m + 1] = phi[np.ix_(iz, iy)].sum(axis=1)
            C = np.triu(C, 1) + np.triu(C, 1).T
            L = np.diag(C.sum(axis=1)) - C
            d = np.zeros(m + 2)
            d[m], d[m + 1] = 1.0, -1.0
            Reff = float(d @ np.linalg.pinv(L) @ d)
            n_xzy = net.rate((X, Z, Y))
            ea = max(ea, abs(1 / Reff - n_xzy) / n_xzy)
            sets += 1
    # (b) durations
    eb, emean, tb = 0.0, 0.0, 0
    for c in range(ncase):
        phi, lab, W = random_case()
        net = Net(phi, lab)
        pi = V.fluxes(W)[0]                         # stationary distribution; phi = pi[:, None] * W
        assert np.allclose(pi[:, None] * W, phi)
        Q = W - np.diag(W.sum(axis=1))
        for Z in range(net.n):
            iz = net.idx[Z]
            e = {X: phi[np.ix_(net.idx[X], iz)].sum(axis=0) for X in net.nbr[Z]}
            o = {Y: phi[np.ix_(iz, net.idx[Y])].sum(axis=1) for Y in net.nbr[Z]}
            wout = {Y: W[np.ix_(iz, net.idx[Y])].sum(axis=1) for Y in net.nbr[Z]}
            for s_ in (0.1, 1.0, 10.0):
                Gs = np.linalg.inv(np.diag(net.lam[iz]) + s_ * np.diag(pi[iz]) - phi[np.ix_(iz, iz)])
                R = np.linalg.inv(s_ * np.eye(len(iz)) - Q[np.ix_(iz, iz)])
                for X in net.nbr[Z]:
                    for Y in net.nbr[Z]:
                        lhs = e[X] @ Gs @ o[Y]
                        rhs = e[X] @ R @ wout[Y]
                        # structurally impossible passages (a set split into pieces) give 0 on both sides
                        eb = max(eb, abs(lhs - rhs) / max(rhs, net.tol))
                        assert np.isfinite(lhs) and np.isfinite(rhs)
                        tb += 1
            G0 = net.G[Z]
            deriv = sum(e[X] @ G0 @ np.diag(pi[iz]) @ G0 @ o[Y] for X in net.nbr[Z] for Y in net.nbr[Z])
            nu = sum(e[X].sum() for X in net.nbr[Z])
            etot = sum(e.values())
            mean_direct = float(etot @ np.linalg.solve(-Q[np.ix_(iz, iz)], np.ones(len(iz)))) / nu
            mean_formula = pi[iz].sum() / nu
            emean = max(emean, abs(deriv / nu - mean_formula) / mean_formula, abs(mean_direct - mean_formula) / mean_formula)
    OUT["part10"] = dict(a_two_door_sets=sets, a_networks=tries, a_max_rel_error=ea,
                         b_networks=ncase, b_tests=tb, b_max_rel_error=eb, b_mean_duration_max_rel_error=emean,
                         violations=int(ea > 1e-9) + int(eb > 1e-9) + int(emean > 1e-9))
    log("part10", OUT["part10"])



# ----------------------------------------------------------------------------- Part 4b and 7b (added)
def part4b(ncase=300):
    """Series with a junction of rank one in ONE direction: Phi_{Z1Z2} = xi eta^T, Phi_{Z2Z1} generic.
    Every alternating word is then geometric with the ratio n_{Z1Z2Z1Z2} / n_{Z1Z2}, which differs from rho1 rho2."""
    X, Z1, Z2, Y = 0, 1, 2, 3
    lab = np.array([0, 1, 1, 2, 2, 3])            # x | a1 a2 | b1 b2 | y
    err, diff = 0.0, []
    for _ in range(ncase):
        F = np.outer(np.exp(rng.normal(size=2)), np.exp(rng.normal(size=2)))      # a_i -> b_j, rank one
        Bk = np.exp(rng.normal(size=(2, 2)))                                      # b_j -> a_i, generic
        phi = np.zeros((6, 6))
        phi[1:3, 3:5] = F
        phi[3:5, 1:3] = Bk
        for i in range(2):                         # edges x - a_i, balance at a_i
            need = F[i].sum() - Bk[:, i].sum()     # phi(x->a_i) - phi(a_i->x)
            u = abs(need) + float(np.exp(rng.normal()))
            phi[1 + i, 0], phi[0, 1 + i] = u, u + need
        for j in range(2):                         # edges b_j - y, balance at b_j
            need = Bk[j].sum() - F[:, j].sum()     # phi(y->b_j) - phi(b_j->y)
            v = abs(need) + float(np.exp(rng.normal()))
            phi[3 + j, 5], phi[5, 3 + j] = v, v + need
        net_current = F.sum() - Bk.sum()           # from Z1 to Z2; it returns through the edge y - x
        w = abs(net_current) + float(np.exp(rng.normal()))
        phi[5, 0], phi[0, 5] = w + net_current, w
        assert np.allclose(phi.sum(0), phi.sum(1)) and (phi[phi > 0] > 0).all()
        net = Net(phi, lab)
        assert numrank(net.B[(Z1, Z2)]) == 1 and numrank(net.B[(Z2, Z1)]) == 2
        r = net.rate
        ratio = r((Z1, Z2, Z1, Z2)) / r((Z1, Z2))
        for k in range(3):
            wk = (X, Z1) + (Z2, Z1) * k + (Z2, Y)
            pred = r((X, Z1, Z2)) * ratio ** k * r((Z1, Z2, Y)) / r((Z1, Z2))
            err = max(err, abs(r(wk) - pred) / pred)
        rho = (r((Z1, Z2, Z1)) / r((Z1, Z2))) * (r((Z2, Z1, Z2)) / r((Z2, Z1)))
        diff.append(abs(ratio - rho) / ratio)
    OUT["part4b"] = dict(cases=ncase, max_error=err, median_relative_difference_from_rho1rho2=float(np.median(diff)),
                         max_relative_difference_from_rho1rho2=float(max(diff)), violations=int(err > 1e-9))
    log("part4b", OUT["part4b"])


def part7b(ncase=200):
    """On a ring of sets with two doors each: Xi_3 - Xi_2 = J (sum_b f_b + sum_Z h_Z),  Xi_3 / 2 = J (sum_b f_b + sum_Z h_Z / 2)."""
    err = 0.0
    for _ in range(ncase):
        n = int(rng.integers(4, 7))
        m = int(rng.integers(2, 4))
        ns = n * m
        lab = np.repeat(np.arange(n), m)
        Wm = np.zeros((ns, ns))
        for i in range(ns):
            for j in range(ns):
                d = (lab[i] - lab[j]) % n
                if i != j and d in (0, 1, n - 1) and rng.random() < 0.8:
                    Wm[i, j] = np.exp(1.2 * rng.normal())
        Wm = Wm * ((Wm > 0) & (Wm.T > 0))
        if not connected(Wm):
            continue
        phi = V.fluxes(Wm)[1]
        net = Net(phi, lab)
        r = net.rate
        if any(((Z + 1) % n not in net.nbr[Z]) for Z in range(n)):
            continue
        J = r((0, 1)) - r((1, 0))
        fb = sum(math.log(r((Z, (Z + 1) % n)) / r(((Z + 1) % n, Z))) for Z in range(n))
        fz, ok = 0.0, True
        for Z in range(n):
            a, b = r(((Z - 1) % n, Z, (Z + 1) % n)), r(((Z + 1) % n, Z, (Z - 1) % n))
            if a <= net.tol or b <= net.tol:
                ok = False
                break
            fz += math.log(a / b)
        if not ok:
            continue
        h = fz - 2 * fb
        xi2 = sum((r((Z, (Z + 1) % n)) - r(((Z + 1) % n, Z))) * math.log(r((Z, (Z + 1) % n)) / r(((Z + 1) % n, Z))) for Z in range(n))
        xi3 = 0.0
        for Z in range(n):
            a, b = r(((Z - 1) % n, Z, (Z + 1) % n)), r(((Z + 1) % n, Z, (Z - 1) % n))
            xi3 += (a - b) * math.log(a / b)
        scale = abs(J) * (abs(fb) + abs(h)) + 1e-300
        err = max(err, abs((xi3 - xi2) - J * (fb + h)) / scale, abs(xi3 / 2 - J * (fb + h / 2)) / scale)
    OUT["part7b"] = dict(cases=ncase, max_relative_error=err, violations=int(err > 1e-8))
    log("part7b", OUT["part7b"])


if __name__ == "__main__":
    t0 = time.time()
    for f in (part1, part2, part3, part4, part5, part6, part7, part8, part9, part10, part4b, part7b):   # the two added parts run last, so that the random stream of parts 1-10 is unchanged
        t = time.time()
        f()
        log("  %s: %.1f s" % (f.__name__, time.time() - t))
    OUT["total_violations"] = int(sum(OUT[k]["violations"] for k in OUT if k.startswith("part")))
    OUT["run_time_s"] = time.time() - t0
    log("total violations", OUT["total_violations"], " run time %.1f s" % OUT["run_time_s"])
    with open(os.path.join(HERE, "check_words_output.json"), "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
    with open(os.path.join(HERE, "check_words_log.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
