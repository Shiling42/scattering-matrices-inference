"""Rings of sets with non-negative door covariances: one driven ring with reversible branches approaches
both the least entropy production |J| F_ring and the least strongest-cycle affinity F_ring.

Part 1  F_ring (enumeration over independent sets, note 11) equals the packing form
        sum_b m_b + max_w sum_Z w_Z h_Z (note 12), for arbitrary signs of h_Z.
Part 2  For random ring records with all door covariances >= 0, the network of the proof
        (driven ring, reversible pair on every boundary attached through an edge of flux eps)
        has the prescribed record, a single cycle, sigma = |J| A_ring, and A_ring -> F_ring.
"""
import itertools
import json
import math
import os

import numpy as np
from scipy.optimize import linprog

from common import A, HERE, SEED, V, connected, cyclomatic_number, rates_from_fluxes, record_from_fluxes


def f_ring_enumeration(alpha, beta):
    """max{ sum beta, max over independent sets I of 2 sum_{Z in I} beta_Z + 2 sum_{b not touching I} alpha_b }.

    Set k touches the boundaries k-1 and k (boundary k lies between sets k and k+1)."""
    n = len(alpha)
    best = 2.0 * sum(alpha)
    for r in range(1, n // 2 + 1):
        for I in itertools.combinations(range(n), r):
            if any(((b - a) % n in (1, n - 1)) for a, b in itertools.combinations(I, 2)):
                continue
            touched = set()
            for k in I:
                touched.update({k, (k - 1) % n})
            best = max(best, 2.0 * sum(beta[k] for k in I) + 2.0 * sum(alpha[b] for b in range(n) if b not in touched))
    return max(best, sum(beta))


def packing_lp(q):
    """max sum_Z w_Z q_Z  subject to  w >= 0,  w_Z + w_{Z+1} <= 1 around the ring."""
    n = len(q)
    Aub = np.zeros((n, n))
    for i in range(n):
        Aub[i, i] = Aub[i, (i + 1) % n] = 1.0
    res = linprog(-np.asarray(q), A_ub=Aub, b_ub=np.ones(n), bounds=[(0, None)] * n, method="highs")
    return -res.fun


def allocation_lp(q):
    """max sum_b t_b  subject to  t >= 0,  t_{Z-1} + t_Z <= q_Z  (boundaries Z-1 and Z touch set Z)."""
    n = len(q)
    Aub = np.zeros((n, n))
    for i in range(n):
        Aub[i, i] = Aub[i, (i - 1) % n] = 1.0
    res = linprog(-np.ones(n), A_ub=Aub, b_ub=np.asarray(q), bounds=[(0, None)] * n, method="highs")
    return res.x


def ring_with_branches(J, K, k, eps):
    """The network of the proof.  K[i]: traffic of boundary i (set i -> set i+1); k[i]: passage traffic of set i."""
    n = len(K)
    alpha = np.array([math.atanh(J / K[i]) for i in range(n)])
    beta = np.array([math.atanh(J / k[i]) for i in range(n)])
    q = np.array([beta[i] - alpha[i - 1] - alpha[i] for i in range(n)])
    assert q.min() > -1e-12
    t = allocation_lp(np.maximum(q, 0.0))
    t[t < 1e-9] = 0.0                           # solver noise: an unused boundary keeps its full traffic
    u = alpha + t
    kb = np.where(t > 0, J / np.tanh(u), K)     # traffic of the ring edge on boundary i
    delta = np.maximum(K - kb, 0.0)             # traffic left for the reversible pair
    r = np.where(delta > 0, eps * (delta / 2) / (eps + delta / 2), 0.0)
    v = np.array([beta[i] - u[i - 1] - math.atanh(J / (kb[i] + 2 * r[i])) for i in range(n)])
    assert v.min() > -1e-9
    v[v < 1e-9] = 0.0                           # ports are merged below (changes the record by less than 1e-8)
    names, lab = [], []

    def state(name, s):
        names.append(name)
        lab.append(s)
        return len(names) - 1

    port_in, port_out = [], []
    for i in range(n):
        a = state(("in", i), i)
        port_in.append(a)
        port_out.append(state(("out", i), i) if v[i] > 0 else a)
    edges = []                                   # (i, j, flux i -> j, flux j -> i)
    for i in range(n):
        if port_out[i] != port_in[i]:
            c = J / math.tanh(v[i])
            edges.append((port_in[i], port_out[i], (c + J) / 2, (c - J) / 2))
        edges.append((port_out[i], port_in[(i + 1) % n], (kb[i] + J) / 2, (kb[i] - J) / 2))
        if delta[i] > 0:
            x = state(("x", i), i)
            y = state(("y", i), (i + 1) % n)
            edges.append((port_out[i], x, eps, eps))
            edges.append((x, y, delta[i] / 2, delta[i] / 2))
    m = len(names)
    phi = np.zeros((m, m))
    for i, j, f, g in edges:
        phi[i, j] += f
        phi[j, i] += g
    A_ring = 2.0 * (u.sum() + v.sum())
    F_limit = 2.0 * (alpha.sum() + q.sum() - t.sum())
    return phi, np.array(lab), A_ring, F_limit, alpha, beta


def target_record(J, K, k):
    n = len(K)
    Phi = np.zeros((n, n))
    N = []
    for i in range(n):
        nxt, prv = (i + 1) % n, (i - 1) % n
        Phi[i, nxt] += (K[i] + J) / 2
        Phi[nxt, i] += (K[i] - J) / 2
        nb = sorted({prv, nxt})
        T = np.zeros((2, 2))
        ip, ix = nb.index(prv), nb.index(nxt)
        T[ip, ix] = (k[i] + J) / 2
        T[ix, ip] = (k[i] - J) / 2
        T[ip, ip] = (K[prv] - k[i]) / 2            # boundary prv lies between set i-1 and set i
        T[ix, ix] = (K[i] - k[i]) / 2
        N.append(T)
    return Phi, N


def main():
    rng = np.random.default_rng(SEED)
    out = {}
    # ---- part 1: two forms of F_ring
    worst = 0.0
    for _ in range(4000):
        n = int(rng.integers(3, 10))
        alpha = rng.uniform(0.05, 1.5, n)
        beta = np.array([max(0.01, alpha[i - 1] + alpha[i] + rng.normal(0, 0.8)) for i in range(n)])
        q = np.array([beta[i] - alpha[i - 1] - alpha[i] for i in range(n)])
        f1 = f_ring_enumeration(alpha, beta)
        f2 = 2.0 * alpha.sum() + 2.0 * packing_lp(q)
        worst = max(worst, abs(f1 - f2) / f1)
    out["part1_cases"] = 4000
    out["part1_max_relative_difference"] = float(worst)
    # ---- part 2: the driven ring with reversible branches
    stats = dict(records=0, max_record_error=0.0, max_sigma_minus_JA=0.0, single_cycle=0,
                 max_Fring_formula_error=0.0, min_A_minus_F=math.inf, max_gap_eps2=0.0, max_gap_eps4=0.0,
                 max_gap_eps6=0.0, max_winding_affinity_checked=0, max_winding_affinity_error=0.0,
                 max_JoverG_minus_A=0.0)
    for trial in range(600):
        n = int(rng.integers(3, 8))
        J = 1.0
        K = J * (1.0 + np.exp(rng.normal(0.3, 0.8, n)))
        alpha = np.arctanh(J / K)
        q = np.where(rng.random(n) < 0.25, 0.0, rng.exponential(0.5, n))
        beta = np.array([alpha[i - 1] + alpha[i] + q[i] for i in range(n)])
        k = J / np.tanh(beta)
        Phi_t, N_t = target_record(J, K, k)
        stats["records"] += 1
        for eps, key in ((1e-2, "max_gap_eps2"), (1e-4, "max_gap_eps4"), (1e-6, "max_gap_eps6")):
            phi, lab, A_ring, F_limit, al, be = ring_with_branches(J, K, k, eps)
            assert connected(phi)
            rates_from_fluxes(phi)                       # asserts that the constructed fluxes are balanced
            rec = record_from_fluxes(phi, lab)           # exact fluxes, multiprecision exit probabilities
            err = np.max(np.abs(rec["Phi"] - Phi_t)) / Phi_t.max()
            for i in range(n):
                err = max(err, np.max(np.abs(rec["N"][i] - N_t[i])) / N_t[i].max())
            stats["max_record_error"] = max(stats["max_record_error"], float(err))
            sigma = V.epr(phi)
            stats["max_sigma_minus_JA"] = max(stats["max_sigma_minus_JA"], abs(sigma - J * A_ring) / sigma)
            F = f_ring_enumeration(al, be)
            stats["max_Fring_formula_error"] = max(stats["max_Fring_formula_error"], abs(F - F_limit) / F)
            stats["min_A_minus_F"] = min(stats["min_A_minus_F"], float((A_ring - F) / F))
            stats[key] = max(stats[key], float((A_ring - F) / F))
            if eps == 1e-4:
                stats["single_cycle"] += int(cyclomatic_number(phi) == 1)
                rec_d = V.record(rates_from_fluxes(phi), lab)      # double precision is enough at this eps
                qr = A.ring_quantities(rec_d)
                assert abs(qr["F"] - F) < 1e-6 * F
                stats["max_JoverG_minus_A"] = max(stats["max_JoverG_minus_A"], abs(qr["JoverG"] - A_ring) / A_ring)
                if phi.shape[0] <= 16:
                    amax = A.max_winding_affinity(rec_d)
                    stats["max_winding_affinity_checked"] += 1
                    stats["max_winding_affinity_error"] = max(stats["max_winding_affinity_error"],
                                                              abs(amax - A_ring) / A_ring)
    out.update({"part2_" + a: b for a, b in stats.items()})
    json.dump(out, open(os.path.join(HERE, "check_ring_branches_output.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
