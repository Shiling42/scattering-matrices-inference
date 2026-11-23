"""Force side for an arbitrary coarse graph (sets with any number of doors).

T1  Joule heat of a set: every current pattern that is conserved inside a set Z and carries the door
    currents I dissipates, on the edges touching Z, at least
        E_Z(I) = sup_gamma (gamma . I)^2 / Phi_Z(gamma),
        Phi_Z(gamma) = sum_{X != Y} n_XZY (exp(gamma_X - gamma_Y) - 1 - (gamma_X - gamma_Y)).
T2  Network: the least Joule heat of the coarse currents I is at least
        E_w(I) = sum_b (1 - w_X - w_Y) I_b^2 / Lambda_b + sum_Z w_Z E_Z(I),   w a packing.
T3  sigma >= sigma_circ >= max_w E_w(J) >= Sigma_1.
T4  Response to a unit electromotive force on one boundary b:  G_b <= G_b^M (coarse log-mean circuit),
    and, on small networks, some cycle with positive winding w_c through b has A_c / w_c >= J_b / G_b.
"""
import itertools
import json
import math
import os

import networkx as nx
import numpy as np
from scipy.optimize import linprog, minimize

from common import HERE, SEED, V, cyclomatic_number


# ------------------------------------------------------------------ microscopic circuit
def circuit(rec):
    phi, lab = rec["phi"], rec["lab"]
    edges = V.edge_list(phi)
    m, ns = len(edges), phi.shape[0]
    bnd = sorted({(min(lab[i], lab[j]), max(lab[i], lab[j])) for i, j in edges if lab[i] != lab[j]})
    bi = {b: k for k, b in enumerate(bnd)}
    ell, f, jc = np.zeros(m), np.zeros(m), np.zeros(m)
    B = np.zeros((m, ns))                      # edge e = (i -> j): +1 at j, -1 at i
    Dm = np.zeros((m, len(bnd)))               # +1 if the edge runs from the lower to the higher label
    for e, (i, j) in enumerate(edges):
        x, y = phi[i, j], phi[j, i]
        ell[e], f[e], jc[e] = V.logmean(x, y), math.log(x / y), x - y
        B[e, j], B[e, i] = 1.0, -1.0
        if lab[i] != lab[j]:
            Dm[e, bi[(min(lab[i], lab[j]), max(lab[i], lab[j]))]] = 1.0 if lab[i] < lab[j] else -1.0
    return dict(edges=edges, ell=ell, f=f, j=jc, B=B, Dm=Dm, bnd=bnd, bi=bi)


def least_heat(ell, C, c):
    """min sum_e i_e^2 / ell_e subject to C i = c (consistent constraints)."""
    M = (C * ell[None, :]) @ C.T
    lam = np.linalg.lstsq(M, c, rcond=None)[0]
    return float(c @ lam)


def heat_network(cir, I):
    C = np.vstack([cir["B"].T, cir["Dm"].T])
    return least_heat(cir["ell"], C, np.concatenate([np.zeros(cir["B"].shape[1]), I]))


def heat_set(rec, cir, Z, Idoor):
    """Least heat on the edges touching Z of a pattern conserved in Z with net current Idoor[x] INTO Z through door x."""
    lab = rec["lab"]
    sel = [e for e, (i, j) in enumerate(cir["edges"]) if lab[i] == Z or lab[j] == Z]
    rows = [cir["B"][sel, v] for v in rec["idx"][Z]]              # conservation at the microstates of Z
    rhs = [0.0] * len(rows)
    for x, X in enumerate(rec["nbrs"][Z]):
        row = np.zeros(len(sel))
        for a, e in enumerate(sel):
            i, j = cir["edges"][e]
            if lab[i] == X and lab[j] == Z:
                row[a] = 1.0
            elif lab[i] == Z and lab[j] == X:
                row[a] = -1.0
        rows.append(row)
        rhs.append(Idoor[x])
    return least_heat(cir["ell"][sel], np.array(rows), np.array(rhs))


# ------------------------------------------------------------------ observable bound for one set
def expm1mx(d):
    """exp(d) - 1 - d without cancellation for small |d| (series below 1e-2) and without overflow."""
    d = np.clip(np.asarray(d, dtype=float), -700.0, 700.0)
    small = np.abs(d) < 1e-2
    series = d * d * (0.5 + d * (1.0 / 6 + d * (1.0 / 24 + d * (1.0 / 120 + d / 720))))
    return np.where(small, series, np.expm1(d) - d)


def phi_table(N, g):
    d = g[:, None] - g[None, :]
    return float((N * expm1mx(d)).sum())


def e_set_quadratic(N, I):
    """Second-order version: circuit with conductance (n_XZY + n_YZX) / 2 between the doors X, Y."""
    S = 0.5 * (N + N.T)
    np.fill_diagonal(S, 0.0)
    L = np.diag(S.sum(axis=1)) - S
    return float(I @ np.linalg.pinv(L) @ I)


def e_set(N, I, rng):
    """sup_gamma (gamma . I)^2 / Phi(gamma), by local optimisation from several starting points (any value is a valid bound)."""
    d = len(I)
    if d < 2 or np.max(np.abs(I)) <= 0:
        return 0.0
    I = I - I.mean()                 # door currents of a conserved pattern sum to zero; remove round-off
    S = 0.5 * (N + N.T)
    np.fill_diagonal(S, 0.0)
    L = np.diag(S.sum(axis=1)) - S
    g0 = np.linalg.pinv(L) @ I
    best = e_set_quadratic(N, I)

    def neg(g):
        if not np.all(np.isfinite(g)) or np.ptp(g) > 60.0:       # search a bounded region; any gamma is admissible
            return 0.0
        g = g - g.mean()             # a common shift of the potentials changes nothing
        p = phi_table(N, g)
        return -((g @ I) ** 2) / p if p > 1e-300 else 0.0

    starts = [s * g0 * sgn for s in (0.3, 1.0, 3.0) for sgn in (1, -1)]
    starts += [rng.normal(0, 1, d) for _ in range(2)]
    for g in starts:
        res = minimize(neg, g, method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=4000))
        if np.all(np.isfinite(res.x)) and -res.fun > best:
            best = -res.fun
    return float(best)


def door_currents(rec, cir, I, Z):
    """Net current into Z through each of its doors, for coarse currents I (indexed like cir['bnd'])."""
    out = []
    for X in rec["nbrs"][Z]:
        b = (min(X, Z), max(X, Z))
        s = 1.0 if X < Z else -1.0               # I_b > 0 means flow from the lower to the higher label
        out.append(s * I[cir["bi"][b]])
    return np.array(out)


def logmean_boundary(rec, b):
    return V.logmean(rec["Phi"][b[0], b[1]], rec["Phi"][b[1], b[0]])


def e_w(rec, cir, I, w, ez):
    val = 0.0
    for k, b in enumerate(cir["bnd"]):
        val += (1.0 - w[b[0]] - w[b[1]]) * I[k] ** 2 / logmean_boundary(rec, b)
    return val + float(np.dot(w, ez))


def best_packing(rec, cir, I, ez):
    n = rec["n"]
    gain = np.array(ez, dtype=float)
    for k, b in enumerate(cir["bnd"]):
        c = I[k] ** 2 / logmean_boundary(rec, b)
        gain[b[0]] -= c
        gain[b[1]] -= c
    Aub = np.zeros((len(cir["bnd"]), n))
    for k, b in enumerate(cir["bnd"]):
        Aub[k, b[0]] = Aub[k, b[1]] = 1.0
    res = linprog(-gain, A_ub=Aub, b_ub=np.ones(len(cir["bnd"])), bounds=[(0, None)] * n, method="highs")
    return res.x


# ------------------------------------------------------------------ response to an emf on one boundary
def response(ell, B, d):
    """G(d) = min_u sum_e ell_e (d_e - (B u)_e)^2."""
    w = np.sqrt(ell)
    u = np.linalg.lstsq(B * w[:, None], d * w, rcond=None)[0]
    r = d - B @ u
    return float(np.sum(ell * r * r)), ell * r


def coarse_response(rec, cir, k):
    n = rec["n"]
    lam = np.array([logmean_boundary(rec, b) for b in cir["bnd"]])
    Bc = np.zeros((len(cir["bnd"]), n))
    for a, b in enumerate(cir["bnd"]):
        Bc[a, b[1]], Bc[a, b[0]] = 1.0, -1.0
    d = np.zeros(len(cir["bnd"]))
    d[k] = 1.0
    return response(lam, Bc, d)[0]


def best_cycle_ratio(rec, cir, k):
    """max over simple cycles with positive winding through boundary k of affinity / winding."""
    phi, lab = rec["phi"], rec["lab"]
    X, Y = cir["bnd"][k]
    Gd = nx.DiGraph()
    for i, j in cir["edges"]:
        Gd.add_edge(i, j)
        Gd.add_edge(j, i)
    best = -math.inf
    for cyc in nx.simple_cycles(Gd):
        if len(cyc) < 3:
            continue
        aff, wind = 0.0, 0
        for a, b in zip(cyc, cyc[1:] + cyc[:1]):
            aff += math.log(phi[a, b] / phi[b, a])
            if lab[a] == X and lab[b] == Y:
                wind += 1
            elif lab[a] == Y and lab[b] == X:
                wind -= 1
        if wind > 0:
            best = max(best, aff / wind)
    return best


def main(trials=300):
    rng = np.random.default_rng(SEED)
    st = dict(networks=0, networks_without_cycle=0, sets_tested=0, sets_three_or_more_doors=0, T1_min_slack=math.inf,
              T2_tests=0, T2_min_slack=math.inf, T3_tests=0, T3_violations=0, T4_boundaries=0,
              T4_min_slack_G=math.inf, T4_cycle_tests=0, T4_cycle_min_slack=math.inf)
    tight_multi, tight_quad, share_one, share_two, force_one = [], [], [], [], []
    for _ in range(trials):
        ns = int(rng.integers(6, 11))
        W = V.random_network(ns, rng)
        n = int(rng.integers(3, 6))
        lab = V.random_partition(ns, n, rng)
        rec = V.record(W, lab)
        cir = circuit(rec)
        nb = len(cir["bnd"])
        if nb - n + 1 < 1:                       # coarse graph without a cycle: no coarse currents
            continue
        if cyclomatic_number(rec["phi"]) == 0:   # a tree: no conserved current at all, nothing to test
            st["networks_without_cycle"] += 1
            continue
        st["networks"] += 1
        flux = rec["phi"].sum()
        noise = 1e-9 * flux                      # currents below this level are rounding errors
        J = cir["Dm"].T @ cir["j"]
        sigma = float(np.sum(cir["j"] * cir["f"]))
        # coarse current patterns: the true one and the coarse currents of random conserved microscopic patterns
        patterns = [J]
        P = cir["B"] @ np.linalg.pinv(cir["B"])                # projector onto gradients; (1 - P) g is conserved
        for _ in range(3):
            g = rng.normal(0, 1, len(cir["edges"])) * cir["ell"]
            patterns.append(cir["Dm"].T @ (g - P @ g))
        for I in patterns:
            if np.max(np.abs(I)) <= noise:
                continue
            ez = []
            for Z in range(n):
                Id = door_currents(rec, cir, I, Z)
                if np.max(np.abs(Id)) <= noise:
                    ez.append(0.0)
                    continue
                val = e_set(rec["N"][Z], Id, rng)
                ez.append(val)
                true = heat_set(rec, cir, Z, Id)
                st["sets_tested"] += 1
                st["T1_min_slack"] = min(st["T1_min_slack"], (true - val) / true)
                if len(Id) >= 3:
                    st["sets_three_or_more_doors"] += 1
                    if I is J:
                        tight_multi.append(val / true)
                        tight_quad.append(e_set_quadratic(rec["N"][Z], Id - Id.mean()) / true)
            emin = heat_network(cir, I)
            ws = [np.zeros(n), np.full(n, 0.5), best_packing(rec, cir, I, ez)] + [np.eye(n)[Z] for Z in range(n)]
            for w in ws:
                st["T2_tests"] += 1
                st["T2_min_slack"] = min(st["T2_min_slack"], (emin - e_w(rec, cir, I, w, ez)) / emin)
            if I is J:
                one = V.sigma_one_step(rec)
                two = max(e_w(rec, cir, I, w, ez) for w in ws)
                tol = 1e-9 * sigma
                st["T3_tests"] += 1
                st["T3_violations"] += int(not (sigma >= emin - tol and emin >= two - tol and two >= one - tol))
                share_one.append(one / emin)
                share_two.append(two / emin)
        # response to a unit emf on one boundary
        for k in range(nb):
            if abs(J[k]) <= noise:
                continue
            G, _ = response(cir["ell"], cir["B"], cir["Dm"][:, k])
            GM = coarse_response(rec, cir, k)
            st["T4_boundaries"] += 1
            st["T4_min_slack_G"] = min(st["T4_min_slack_G"], (GM - G) / GM)
            force_one.append(G / GM)
            if ns <= 7:
                if J[k] > 0:
                    ratio = best_cycle_ratio(rec, cir, k)
                else:                                         # reverse all fluxes: the current through k changes sign
                    rev = dict(rec, phi=rec["phi"].T)
                    ratio = best_cycle_ratio(rev, circuit(rev), k)
                st["T4_cycle_tests"] += 1
                st["T4_cycle_min_slack"] = min(st["T4_cycle_min_slack"], (ratio - abs(J[k]) / G) / (abs(J[k]) / G))
    q = lambda a: [float(x) for x in np.quantile(a, [0.1, 0.5, 0.9])] if len(a) else None
    st["tightness_set_three_or_more_doors_q10_q50_q90"] = q(tight_multi)
    st["tightness_quadratic_version_q10_q50_q90"] = q(tight_quad)
    st["share_of_sigma_circ_one_step_q10_q50_q90"] = q(share_one)
    st["share_of_sigma_circ_two_step_q10_q50_q90"] = q(share_two)
    st["one_step_force_over_true_force_q10_q50_q90"] = q(force_one)
    st = {a: (float(b) if isinstance(b, (np.floating, float)) else b) for a, b in st.items()}
    json.dump(st, open(os.path.join(HERE, "check_force_general_output.json"), "w"), indent=1)
    print(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
