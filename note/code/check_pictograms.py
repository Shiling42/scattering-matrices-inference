"""Numerical check of the pictogram calculus and of every identity that the note writes with pictograms.

Part 1  the three rules and their consequences (Section 2.4, Table "rules")
Part 2  identities and inequalities of Sections 2-6 written with pictograms
Part 3  the numbers of the running example and of the figures
Part 4  the constructions of Appendix A that are new in version 2: range of the passage traffic
        (Lemma "Range"), sufficiency of the ring criterion (Theorem "Paths and rings" (b)),
        the non-monotone example, and the commute-time identity of Section 7
Part 5  the lower bounds for three or more doors (Proposition "Any number of doors" (b)) against
        explicit mixtures of relays, and the frustrated table of five doors with its network

Records and bounds come from the code of note 11 (visits.py, affinity.py); word rates of any length are
computed here, independently, from Rule 1 and Rule 2.  Output: check_pictograms_output.json
"""
import itertools
import json
import math
import os

import numpy as np

from common import SEED, A, V, connected, record_from_fluxes
import examples as EX

HERE = os.path.dirname(os.path.abspath(__file__))
rng = np.random.default_rng(SEED)
OUT = {}


def psi_cost(D, K):
    return V.force_cost(D, K)


# ----------------------------------------------------------------------------------------- word rates
def word_rate(phi, lab, word):
    """Rate of a word of labels: the sum over all microscopic words that it contains (Rules 1 and 2)."""
    idx = [np.where(lab == Z)[0] for Z in range(int(lab.max()) + 1)]
    lam = phi.sum(axis=1)
    P = phi / lam[:, None]
    v = phi[np.ix_(idx[word[0]], idx[word[1]])].sum(axis=0)          # entry flux into the microstates of word[1]
    for k in range(1, len(word) - 1):
        iz, nxt = idx[word[k]], idx[word[k + 1]]
        inside = np.linalg.inv(np.eye(len(iz)) - P[np.ix_(iz, iz)])   # all paths inside the set
        v = v @ inside @ P[np.ix_(iz, nxt)]
    return float(v.sum())


def random_case(ns_range=(7, 11), n_range=(3, 6)):
    ns = int(rng.integers(ns_range[0], ns_range[1] + 1))
    n = int(rng.integers(n_range[0], min(n_range[1], ns - 1) + 1))
    W = V.random_network(ns, rng)
    lab = V.random_partition(ns, n, rng)
    rec = V.record(W, lab)
    return W, lab, rec


# ========================================================================================= Part 1
def part1(ncase=300):
    err = dict(rule12_two=0.0, rule12_three=0.0, closing_last=0.0, closing_first=0.0, factorization=0.0,
               forces_add=0.0, gluing=0.0, series_example=0.0)
    count = dict(words3=0, closing=0, micro=0, micro_words=0, merges=0)
    for _ in range(ncase):
        W, lab, rec = random_case()
        phi, n = rec["phi"], rec["n"]
        scale = phi.sum()
        # Rules 1 and 2 against the record of note 11 (which solves the first-exit problem of every set)
        for X in range(n):
            for Y in range(n):
                if X != Y and rec["Phi"][X, Y] > 0:
                    err["rule12_two"] = max(err["rule12_two"], abs(word_rate(phi, lab, [X, Y]) - rec["Phi"][X, Y]) / scale)
        for Z in range(n):
            nb = rec["nbrs"][Z]
            for x, Xs in enumerate(nb):
                for y, Ys in enumerate(nb):
                    err["rule12_three"] = max(err["rule12_three"],
                                              abs(word_rate(phi, lab, [Xs, Z, Ys]) - rec["N"][Z][x, y]) / scale)
                    count["words3"] += 1
        # closing: sum over the last or the first letter of a four-letter word
        for _k in range(6):
            Z = int(rng.integers(n))
            nb = rec["nbrs"][Z]
            Xs, Ys = int(rng.choice(nb)), int(rng.choice(nb))
            base = word_rate(phi, lab, [Xs, Z, Ys])
            last = sum(word_rate(phi, lab, [Xs, Z, Ys, Ws]) for Ws in rec["nbrs"][Ys])
            first = sum(word_rate(phi, lab, [Ws, Xs, Z, Ys]) for Ws in rec["nbrs"][Xs])
            err["closing_last"] = max(err["closing_last"], abs(last - base) / scale)
            err["closing_first"] = max(err["closing_first"], abs(first - base) / scale)
            count["closing"] += 1
        # factorization at a microstate, and additivity of forces along a microscopic word
        ns = phi.shape[0]
        single = np.arange(ns)
        recs = V.record(W, single)
        lam = phi.sum(axis=1)
        for c in range(ns):
            nb = recs["nbrs"][c]
            N = recs["N"][c]
            for x, i in enumerate(nb):
                for y, j in enumerate(nb):
                    err["factorization"] = max(err["factorization"], abs(N[x, y] * lam[c] - phi[i, c] * phi[c, j]) / scale ** 2)
            count["micro"] += 1
        for _k in range(10):
            # a random microscopic word of four to six letters along edges
            path = [int(rng.integers(ns))]
            while len(path) < int(rng.integers(4, 7)):
                nxt = [j for j in range(ns) if phi[path[-1], j] > 0 and j != path[-1]]
                path.append(int(rng.choice(nxt)))
            if any(path[k] == path[k + 1] for k in range(len(path) - 1)):
                continue
            fw = word_rate(phi, single, path)
            bw = word_rate(phi, single, path[::-1])
            rule1 = np.prod([phi[path[k], path[k + 1]] for k in range(len(path) - 1)]) / np.prod([lam[i] for i in path[1:-1]])
            force = sum(math.log(phi[path[k], path[k + 1]] / phi[path[k + 1], path[k]]) for k in range(len(path) - 1))
            err["rule12_three"] = max(err["rule12_three"], abs(fw - rule1) / scale)
            err["forces_add"] = max(err["forces_add"], abs(math.log(fw / bw) - force))
            count["micro_words"] += 1
        # gluing: merge two neighbouring sets and resum the bounces between them
        if n >= 4:
            pairs = [(Z1, Z2) for Z1 in range(n) for Z2 in rec["nbrs"][Z1] if Z1 < Z2]
            Z1, Z2 = pairs[int(rng.integers(len(pairs)))]
            groups = [[Z1, Z2]] + [[Z] for Z in range(n) if Z not in (Z1, Z2)]
            labm = V.coarsen_labels(lab, groups)
            recm = V.record(W, labm)
            new_of = {Z: k for k, g in enumerate(groups) for Z in g}
            nbm = recm["nbrs"][0]
            old_of = {new_of[Z]: Z for Z in range(n) if Z not in (Z1, Z2)}
            for x, Xm in enumerate(nbm):
                for y, Ym in enumerate(nbm):
                    Xs, Ys = old_of[Xm], old_of[Ym]
                    # the series, term by term: words with m letters from {Z1, Z2}; terms of one parity can
                    # vanish for lack of adjacency, so the sum stops after two consecutive negligible terms
                    total, small = 0.0, 0
                    for m in range(1, 20000):
                        seqs = [[(Z1, Z2)[(k + s) % 2] for k in range(m)] for s in (0, 1)]
                        term = sum(word_rate(phi, lab, [Xs] + seq + [Ys]) for seq in seqs)
                        total += term
                        small = small + 1 if term < 1e-17 * scale else 0
                        if m > 3 and small >= 2:
                            break
                    err["gluing"] = max(err["gluing"], abs(total - recm["N"][0][x, y]) / scale)
                    count["glue_terms"] = max(count.get("glue_terms", 0), m)
            count["merges"] += 1
    # the worked example of Section 2.4: two microstates in series between two doors
    for _ in range(200):
        g0, g1, g2 = rng.uniform(0.2, 3.0, size=3)
        J = rng.uniform(0.1, 2.0)
        f0, f1, f2 = g0 + J, g1 + J, g2 + J
        # microstates: 0 = x (door X), 1 = c1, 2 = c2, 3 = y (door Y); a direct edge y -> x closes the cycle
        phi = np.zeros((4, 4))
        phi[0, 1], phi[1, 0] = f0, g0
        phi[1, 2], phi[2, 1] = f1, g1
        phi[2, 3], phi[3, 2] = f2, g2
        r = rng.uniform(0.2, 3.0)
        phi[3, 0], phi[0, 3] = r + J, r
        lab = np.array([0, 1, 1, 2])
        lam1, lam2 = phi[1].sum(), phi[2].sum()
        formula = f0 * f1 * f2 / (lam1 * lam2 - f1 * g1)
        rate = word_rate(phi, lab, [0, 1, 2])
        back = word_rate(phi, lab, [2, 1, 0])
        err["series_example"] = max(err["series_example"], abs(rate - formula) / phi.sum(),
                                    abs(math.log(rate / back) - math.log(f0 * f1 * f2 / (g0 * g1 * g2))),
                                    abs(rate + back - J / math.tanh(sum(math.atanh(J / (f + g)) for f, g in ((f0, g0), (f1, g1), (f2, g2))))) / phi.sum())
    OUT["part1"] = dict(cases=ncase, counts=count, max_errors=err)
    assert max(err.values()) < 1e-9, err


# ========================================================================================= Part 2
def part2(ncase=600):
    err = dict(margins=0.0, kappa_det=0.0, demand_forms=0.0, demand_two_doors=0.0, lanes_split=0.0)
    viol = dict(chain=0, hidden_force_sign=0, equality_door_one=0, mixture_cost=0, ends=0)
    count = dict(sets=0, two_door_sets=0, lane_sets=0, pocket_sets=0, rings=0, mixtures=0, neg_kappa_records=0)
    for it in range(ncase):
        W, lab, rec = random_case()
        phi, n, Phi = rec["phi"], rec["n"], rec["Phi"]
        scale = phi.sum()
        dr = V.doors(rec)
        neg = False
        for Z in range(n):
            nb, N = rec["nbrs"][Z], rec["N"][Z]
            nu = N.sum()
            count["sets"] += 1
            for x, Xs in enumerate(nb):
                # closing (margins): return + passages = jump in / jump out
                err["margins"] = max(err["margins"], abs(N[x, :].sum() - Phi[Xs, Z]) / scale, abs(N[:, x].sum() - Phi[Z, Xs]) / scale)
                K, J, R = Phi[Xs, Z] + Phi[Z, Xs], Phi[Xs, Z] - Phi[Z, Xs], N[x, x]
                kappa = R / nu - Phi[Xs, Z] * Phi[Z, Xs] / nu ** 2
                neg = neg or kappa < -1e-12
                d1 = max(J * J, K * K - 4 * nu * R)
                d2 = J * J + 4 * nu ** 2 * max(-kappa, 0.0)
                err["demand_forms"] = max(err["demand_forms"], abs(d1 - d2) / scale ** 2, abs(math.sqrt(d1) - dr[(Z, Xs)]["D"]) / scale)
            if len(nb) == 2:
                count["two_door_sets"] += 1
                rX, rY, t, tp = N[0, 0], N[1, 1], N[0, 1], N[1, 0]
                KZ, J = t + tp, t - tp
                kap = rX / nu - Phi[nb[0], Z] * Phi[Z, nb[0]] / nu ** 2
                err["kappa_det"] = max(err["kappa_det"], abs(nu ** 2 * kap - (rX * rY - t * tp)) / scale ** 2)
                DZ = math.sqrt(max(J * J, KZ * KZ - 4 * rX * rY))
                err["demand_two_doors"] = max(err["demand_two_doors"], abs(DZ - dr[(Z, nb[0])]["D"]) / scale, abs(DZ - dr[(Z, nb[1])]["D"]) / scale)
                a, b = 2 * rX + KZ, 2 * rY + KZ
                if kap < -1e-9:
                    count["lane_sets"] += 1
                    err["lanes_split"] = max(err["lanes_split"], abs(psi_cost(DZ, KZ) - psi_cost(DZ, a) - psi_cost(DZ, b)) / scale)
                if abs(J) > 1e-9 * scale and abs(kap) > 1e-9:
                    hidden = 2 * math.atanh(abs(J) / KZ) - 2 * math.atanh(abs(J) / a) - 2 * math.atanh(abs(J) / b)
                    if (hidden > 0) != (kap > 0):
                        viol["hidden_force_sign"] += 1
                    count["pocket_sets"] += kap > 0
        # the chain of values
        b = V.bounds(rec)
        sig = V.epr(phi)
        tol = 1e-9 * scale
        if not (b["one"] <= b["door"] + tol and b["door"] <= b["two"] + tol and b["two"] <= sig + tol):
            viol["chain"] += 1
        count["neg_kappa_records"] += neg
        if neg != (b["door"] > b["one"] + 1e-10 * scale):
            viol["equality_door_one"] += 1
    # the visit cost of a set with two doors: random mixtures never cost less than the closed form
    for _ in range(3000):
        m = int(rng.integers(1, 5))
        N = np.zeros((2, 2))
        cost = 0.0
        for _c in range(m):
            lamc = rng.uniform(0.1, 2.0)
            p = rng.dirichlet([1, 1])
            q = rng.dirichlet([1, 1])
            N += lamc * np.outer(p, q)
            cost += lamc * sum((p[k] - q[k]) * math.log(p[k] / q[k]) for k in range(2))
        if cost < V.local_two_doors(N) - 1e-10:
            viol["mixture_cost"] += 1
        count["mixtures"] += 1
    # the two ends, as the pictogram equations of Section 6 state them
    for _ in range(100):
        W, lab, rec = random_case()
        ns = W.shape[0]
        scale = rec["phi"].sum()
        two = V.record(W, (np.arange(ns) < ns // 2).astype(int))
        for Z in range(2):
            N = two["N"][Z]                                   # one door: the table is one number
            nu = N.sum()
            K = two["Phi"][Z, 1 - Z] + two["Phi"][1 - Z, Z]
            # return = visit rate;  traffic of the door = 2 x visit rate;  hence demand = 0
            if (abs(N[0, 0] - nu) > 1e-12 * scale or abs(K - 2 * nu) > 1e-12 * scale
                    or abs(V.doors(two)[(Z, 1 - Z)]["D"]) > 1e-7 * scale):
                viol["ends"] += 1
        single = V.record(W, np.arange(ns))
        for Z in range(single["n"]):                          # visit rate x return = jump in x jump out
            nb, N = single["nbrs"][Z], single["N"][Z]
            nu = N.sum()
            for x, Xs in enumerate(nb):
                lhs = nu * N[x, x]
                rhs = single["Phi"][Xs, Z] * single["Phi"][Z, Xs]
                err["ends_single"] = max(err.get("ends_single", 0.0), abs(lhs - rhs) / scale ** 2)
        bs = V.bounds(single)
        sig = V.epr(single["phi"])
        if max(abs(bs["one"] - sig), abs(bs["door"] - sig), abs(bs["two"] - sig)) > 1e-9 * sig + 1e-12:
            viol["ends"] += 1
    OUT["part2"] = dict(cases=ncase, counts={k: int(v) for k, v in count.items()}, max_errors=err, violations=viol)
    assert max(err.values()) < 1e-9, err
    assert sum(viol.values()) == 0, viol


# ========================================================================================= Part 3
def part3():
    W, pos = EX.lane_ring(3, 4.0, 1.0, 2.0, 1.0, w=1.0)
    pi, phi = V.fluxes(W)
    sig = V.epr(phi)
    ex = dict(sigma=sig, sigma_over_ln2=sig / math.log(2))
    P2 = np.array([0, 1, 1, 0, 1, 1]); P3 = pos.copy(); P4 = np.array([0, 2, 3, 1, 2, 3]); P6 = np.arange(6)
    for name, lab in (("two", P2), ("three", P3), ("four", P4), ("six", P6)):
        b = V.bounds(V.record(W, lab))
        ex["share_one_" + name] = b["one"] / sig
        ex["share_door_" + name] = b["door"] / sig
        ex["share_two_" + name] = b["two"] / sig
    rec = V.record(W, P3)
    N = rec["N"][1]
    assert np.allclose(N * 23, [[37, 78], [32, 37]])
    nu = N.sum()
    kappa = N[0, 0] / nu - (5 / 8) * (3 / 8)
    assert abs(kappa + 49 / 1472) < 1e-12 and abs(nu - 8) < 1e-12
    KZ, J = N[0, 1] + N[1, 0], N[0, 1] - N[1, 0]
    D = math.sqrt(KZ ** 2 - 4 * N[0, 0] * N[1, 1])
    q = A.ring_quantities(rec)
    ex.update(passage_traffic=KZ, demand=D, visit_cost=psi_cost(D, KZ), sigma_Z=V.truth(rec)["E"][1],
              lane_plus_share=(1 + J / D) / 2, lane_force=2 * math.atanh(D / KZ),
              door_cost_per_traffic=psi_cost(D, 8.0) / 8, one_cost_per_traffic=psi_cost(2.0, 8.0) / 8,
              true_boundary_per_traffic=float(max(V.truth(rec)["sig_b"][0, 1], V.truth(rec)["sig_b"][1, 0])) / 8,
              ring_force=q["F"], ring_force_expected=3 * math.log(5 / 3), outer_lane_affinity=3 * math.log(4),
              boundary_force=math.log(5 / 3), passage_force=math.log(78 / 32),
              hidden_force=math.log(78 / 32) - 2 * math.log(5 / 3),
              criterion_lhs=math.log(78 / 32), criterion_rhs=4 * math.atanh(D / 8))
    assert abs(q["F"] - 3 * math.log(5 / 3)) < 1e-12
    assert ex["criterion_lhs"] <= ex["criterion_rhs"]
    # Figure "contacts"
    psi = lambda t: 2 * t * math.atanh(t)
    ex.update(contacts_X=psi(0.8) + psi(0.4), contacts_Y=psi(0.5) + psi(0.1), contacts_one=2 * psi(0.2),
              cost_apart=(psi(0.2) + psi(0.8)) / 2, cost_merged=psi(0.5))
    OUT["part3"] = ex


# ========================================================================================= Part 4
def ring_network(n, m, rng):
    """A random network whose coarse graph is a ring of n sets with m microstates each."""
    ns = n * m
    lab = np.repeat(np.arange(n), m)
    W = np.zeros((ns, ns))
    for i in range(ns):
        for j in range(i + 1, ns):
            d = (lab[j] - lab[i]) % n
            if d in (0, 1, n - 1) and (lab[i] == lab[j] or rng.random() < 0.7):
                W[i, j], W[j, i] = np.exp(rng.normal(0, 1.2, size=2))
    return W, lab


def ring_record(rec):
    """Orientation with J >= 0, boundary traffics and demands, two-door tables in that orientation."""
    order = A.ring_order(rec)
    n, Phi = rec["n"], rec["Phi"]
    if Phi[order[0], order[1]] < Phi[order[1], order[0]]:
        order = [order[0]] + order[:0:-1]
    J = Phi[order[0], order[1]] - Phi[order[1], order[0]]
    dr = V.doors(rec)
    K = [Phi[order[i], order[(i + 1) % n]] + Phi[order[(i + 1) % n], order[i]] for i in range(n)]
    D = [max(dr[(order[i], order[(i + 1) % n])]["D"], dr[(order[(i + 1) % n], order[i])]["D"]) for i in range(n)]
    tables = []
    for i in range(n):
        Z, Xp, Yn = order[i], order[i - 1], order[(i + 1) % n]
        nb = rec["nbrs"][Z]
        x, y = nb.index(Xp), nb.index(Yn)
        N = rec["N"][Z]
        tables.append(np.array([[N[x, x], N[x, y]], [N[y, x], N[y, y]]]))
    return order, J, K, D, tables


def range_mixture(a, b, J, t1, t2, k):
    """Relays (inX, outX, inY, outY) of a mixture with boundary traffics a, b, current J and passage traffic k
    whose contact biases are within t1 and t2 (Lemma 'Range of the passage traffic')."""
    kmin = J / math.tanh(math.atanh(t1) + math.atanh(t2)) if J > 0 else 0.0
    Dm = min(t1 * a, t2 * b)
    kmax = (a * b + Dm ** 2) / (a + b)
    assert kmin - 1e-12 <= k <= kmax + 1e-12, (kmin, k, kmax)
    s = 0.0 if kmax == kmin else min(1.0, max(0.0, (kmax - k) / (kmax - kmin)))
    relays = []
    if s > 0:
        if J > 0:
            k1, k2 = J / t1, J / t2
            relays.append(s * np.array([(k1 + J) / 2, (k1 - J) / 2, (k2 - J) / 2, (k2 + J) / 2]))
            relays.append(s * np.array([(a - k1) / 2, (a - k1) / 2, 0.0, 0.0]))
            relays.append(s * np.array([0.0, 0.0, (b - k2) / 2, (b - k2) / 2]))
        else:
            relays.append(s * np.array([a / 2, a / 2, 0.0, 0.0]))
            relays.append(s * np.array([0.0, 0.0, b / 2, b / 2]))
    if s < 1:
        if Dm > 0:
            for sg in (1, -1):
                w = (1 - s) * (1 + sg * J / Dm) / 2
                relays.append(w * np.array([(a + sg * Dm) / 2, (a - sg * Dm) / 2, (b - sg * Dm) / 2, (b + sg * Dm) / 2]))
        else:
            relays.append((1 - s) * np.array([a / 2, a / 2, b / 2, b / 2]))
    return [r for r in relays if r.sum() > 1e-300], (kmin, kmax)


def mixture_table(relays):
    N = np.zeros((2, 2))
    for inX, outX, inY, outY in relays:
        lam = inX + inY
        N += np.outer([inX, inY], [outX, outY]) / lam
    return N


def glue_ring(K, J, theta, mixtures, eps):
    """Fill every boundary of a ring with edges of biases +-theta (Lemma 'Gluing' (a)), regularised with eps (b)."""
    n = len(mixtures)
    offs = np.cumsum([0] + [len(mx) for mx in mixtures])
    ns = int(offs[-1])
    phi = np.zeros((ns, ns))
    lab = np.concatenate([np.full(len(mx), i) for i, mx in enumerate(mixtures)])
    for i in range(n):
        nxt = (i + 1) % n
        left = [(offs[i] + c, r[3] + r[2], r[3] - r[2]) for c, r in enumerate(mixtures[i]) if r[3] + r[2] > 0]       # traffic, current toward i+1
        right = [(offs[nxt] + c, r[0] + r[1], r[0] - r[1]) for c, r in enumerate(mixtures[nxt]) if r[0] + r[1] > 0]
        atoms = []                                   # (bias, weight of the allocation)
        if theta[i] > 0:
            atoms += [(theta[i], 1 - eps), (-theta[i], 1 - eps)]
        else:
            atoms += [(0.0, 1 - eps)]
        if eps > 0:
            t0 = (theta[i] + 1) / 2
            atoms += [(t0, eps), (-t0, eps)]
        for eta, wgt in atoms:
            def alloc(m, cur):
                if eta == 0.0:
                    return wgt * m
                return wgt * 0.5 * (m + cur / eta)
            mass = alloc(K[i], J)
            if mass <= 0:
                continue
            for (u, mu, cu) in left:
                pu = alloc(mu, cu)
                if pu <= 0:
                    continue
                for (v, mv, cv) in right:
                    qv = alloc(mv, cv)
                    if qv <= 0:
                        continue
                    tr = pu * qv / mass
                    phi[u, v] += tr * (1 + eta) / 2
                    phi[v, u] += tr * (1 - eta) / 2
    return phi, lab


def part4(ncase=400):
    res = dict(ring_records=0, criterion_holds=0, record_error=0.0, cost_error_eps0=0.0, connected_eps=0,
               cost_gap_eps=0.0, range_checks=0, range_error=0.0, range_bias_violations=0)
    # Lemma "Range": every value of the interval is realised within the bias limits
    for _ in range(2000):
        a, b = rng.uniform(1.0, 5.0, size=2)
        J = rng.uniform(0, 0.8) * min(a, b) if rng.random() < 0.8 else 0.0
        t1 = rng.uniform(J / a, 0.97) if J > 0 else rng.uniform(0.0, 0.97)
        t2 = rng.uniform(J / b, 0.97) if J > 0 else rng.uniform(0.0, 0.97)
        kmin = J / math.tanh(math.atanh(t1) + math.atanh(t2)) if J > 0 else 0.0
        kmax = (a * b + min(t1 * a, t2 * b) ** 2) / (a + b)
        k = rng.uniform(kmin, kmax)
        relays, _ = range_mixture(a, b, J, t1, t2, k)
        N = mixture_table(relays)
        res["range_error"] = max(res["range_error"], abs(N[0, 1] + N[1, 0] - k), abs(N[0, 1] - N[1, 0] - J),
                                 abs(2 * N[0, 0] + N[0, 1] + N[1, 0] - a), abs(2 * N[1, 1] + N[0, 1] + N[1, 0] - b))
        for inX, outX, inY, outY in relays:
            if inX + outX > 0 and abs(inX - outX) / (inX + outX) > t1 + 1e-12:
                res["range_bias_violations"] += 1
            if inY + outY > 0 and abs(outY - inY) / (inY + outY) > t2 + 1e-12:
                res["range_bias_violations"] += 1
        res["range_checks"] += 1
    # Theorem "Paths and rings" (b), sufficiency: when the criterion holds, networks with the record cost Sigma_door
    tried = 0
    while res["criterion_holds"] < ncase and tried < 40 * ncase:
        tried += 1
        n = int(rng.integers(3, 7))
        W, lab = ring_network(n, int(rng.integers(2, 4)), rng)
        if not connected(W):
            continue
        rec = V.record(W, lab)
        if A.ring_order(rec) is None:
            continue
        res["ring_records"] += 1
        order, J, K, D, tables = ring_record(rec)
        scale = rec["phi"].sum()
        if J < 1e-9 * scale:
            continue
        theta = [D[i] / K[i] for i in range(n)]
        ok = True
        for i in range(n):
            KZ = tables[i][0, 1] + tables[i][1, 0]
            if 2 * math.atanh(J / KZ) > 2 * math.atanh(theta[i - 1]) + 2 * math.atanh(theta[i]) + 1e-12:
                ok = False
        if not ok:
            continue
        res["criterion_holds"] += 1
        mixtures = []
        for i in range(n):
            KZ = tables[i][0, 1] + tables[i][1, 0]
            relays, _ = range_mixture(K[i - 1], K[i], J, theta[i - 1], theta[i], KZ)
            assert np.allclose(mixture_table(relays), tables[i], rtol=1e-9, atol=1e-11 * scale)
            mixtures.append(relays)
        sdoor = sum(psi_cost(D[i], K[i]) for i in range(n))
        assert abs(sdoor - V.sigma_door(rec)[0]) < 1e-9 * scale
        for eps in (0.0, 1e-3):
            phi, lab2 = glue_ring(K, J, theta, mixtures, eps)
            assert np.allclose(phi.sum(axis=0), phi.sum(axis=1), rtol=1e-9, atol=1e-12 * scale)
            rec2 = record_from_fluxes(phi, lab2, digits=30)
            e = 0.0
            for i in range(n):
                Z, Xp, Yn = i, (i - 1) % n, (i + 1) % n
                nb = rec2["nbrs"][Z]
                x, y = nb.index(Xp), nb.index(Yn)
                N2 = np.array([[rec2["N"][Z][x, x], rec2["N"][Z][x, y]], [rec2["N"][Z][y, x], rec2["N"][Z][y, y]]])
                e = max(e, np.abs(N2 - tables[i]).max() / scale)
            res["record_error"] = max(res["record_error"], e)
            sig2 = V.epr(phi)
            if eps == 0.0:
                res["cost_error_eps0"] = max(res["cost_error_eps0"], abs(sig2 - sdoor) / scale)
            else:
                res["connected_eps"] += connected(phi)
                res["cost_gap_eps"] = max(res["cost_gap_eps"], (sig2 - sdoor) / scale)
                assert sig2 >= sdoor - 1e-9 * scale
    OUT["part4_ring"] = res
    assert res["record_error"] < 1e-9 and res["cost_error_eps0"] < 1e-9 and res["range_error"] < 1e-9
    assert res["range_bias_violations"] == 0 and res["connected_eps"] == res["criterion_holds"]

    # the non-monotone example of Proposition "Between the ends"
    names = ["x", "a+", "b+", "y", "b-", "a-", "pa+", "pb+", "pb-", "pa-"]
    ix = {s: k for k, s in enumerate(names)}
    phi = np.zeros((10, 10))
    cyc = ["x", "a+", "b+", "y", "b-", "a-"]
    for k in range(6):
        u, v = ix[cyc[k]], ix[cyc[(k + 1) % 6]]
        phi[u, v], phi[v, u] = 4.0, 1.0
    for s in ("a+", "b+", "b-", "a-"):
        phi[ix[s], ix["p" + s]] = phi[ix["p" + s], ix[s]] = 7.0
    fine = np.zeros(10, dtype=int)                 # X = 0, Z1 = 1, Z2 = 2, Y = 3
    for s, L in (("x", 0), ("y", 3), ("a+", 1), ("a-", 1), ("pb+", 1), ("pb-", 1), ("b+", 2), ("b-", 2), ("pa+", 2), ("pa-", 2)):
        fine[ix[s]] = L
    coarse = np.where(fine == 2, 1, fine); coarse = np.where(coarse == 3, 2, coarse)      # X = 0, Z = 1, Y = 2
    rf = record_from_fluxes(phi, fine, digits=30)
    rc = record_from_fluxes(phi, coarse, digits=30)
    assert np.allclose(rf["N"][1] * 3, [[2, 13], [13, 86]]) and rf["nbrs"][1] == [0, 2]
    assert np.allclose(rf["N"][2] * 3, [[86, 13], [13, 2]]) and rf["nbrs"][2] == [1, 3]
    assert np.allclose(rc["N"][1] * 21, [[40, 65], [65, 40]])
    Dz = math.sqrt(100 - 4 * 10 * 40 / 21)
    sdoor = 2 * psi_cost(Dz, 10.0)
    sig = V.epr(phi)
    OUT["part4_nonmonotone"] = dict(sigma=sig, sigma_expected=18 * math.log(4), sigma_door_coarse=sdoor,
                                    share=sdoor / sig, fine_tables_psd=True,
                                    fine_net_currents=float(np.abs(rf["Phi"] - rf["Phi"].T).max()))
    assert abs(sig - 18 * math.log(4)) < 1e-12 and np.abs(rf["Phi"] - rf["Phi"].T).max() < 1e-12

    # the commute-time identity of Section 7: 2 / T_AB = K_AB + K^C for three sets
    worst = 0.0
    for _ in range(300):
        ns = int(rng.integers(6, 10))
        W = V.random_network(ns, rng)
        lab = V.random_partition(ns, 3, rng)
        rec = V.record(W, lab)
        if any(len(nb) != 2 for nb in rec["nbrs"]):
            continue
        pi, phi = rec["pi"], rec["phi"]
        Q = V.generator(W)
        Wrev = (pi[None, :] * W.T) / pi[:, None]
        Qrev = V.generator(Wrev)
        idx = rec["idx"]

        def hit_time(target):
            rest = np.concatenate([idx[Z] for Z in range(3) if Z != target])
            h = np.zeros(ns)
            h[rest] = np.linalg.solve(-Q[np.ix_(rest, rest)], np.ones(len(rest)))
            return h

        def last_was(src, other):
            """Probability, for a microstate of the third set, that the last visited of {src, other} was src."""
            third = [Z for Z in range(3) if Z not in (src, other)][0]
            c = idx[third]
            g = np.linalg.solve(-Qrev[np.ix_(c, c)], Wrev[np.ix_(c, idx[src])].sum(axis=1))
            out = np.zeros(ns)
            out[c] = g
            out[idx[src]] = 1.0
            return out

        def leg(src, dst):
            """Mean time from the completion of a transition into src (coming from dst) to the arrival in dst."""
            g = last_was(dst, src)                    # weight of the microstates from which the arrival completes dst -> src
            mu = (g[:, None] * phi)[:, idx[src]].sum(axis=0)
            mu = mu - (g[idx[src]][:, None] * phi[np.ix_(idx[src], idx[src])]).sum(axis=0)      # no arrivals from src itself
            rate = mu.sum()
            return float(mu @ hit_time(dst)[idx[src]] / rate), rate

        tAB, rateBA = leg(0, 1)
        tBA, rateAB = leg(1, 0)
        T = tAB + tBA
        nbC = rec["nbrs"][2]
        KC = rec["N"][2][0, 1] + rec["N"][2][1, 0]
        KAB = rec["Phi"][0, 1] + rec["Phi"][1, 0]
        worst = max(worst, abs(2 / T - (KAB + KC)) / (KAB + KC), abs(rateAB - rateBA) / rateAB)
    OUT["part4_commute"] = dict(max_relative_error=worst)
    assert worst < 1e-8, worst

    # the contact-bias identity of the necessity half of Theorem "Paths and rings" (b):
    # for a relay with two doors, ln(x/y) = 2 artanh(theta-) + 2 artanh(theta+), both biases counted
    # in the orientation of the ring; hence |ln(x/y)| <= 2 artanh|theta-| + 2 artanh|theta+|
    e_id, e_bd, e_tr = 0.0, 0.0, 0.0
    for _ in range(4000):
        lam = rng.uniform(0.2, 3.0)
        p_, q_ = rng.dirichlet([1, 1]), rng.dirichlet([1, 1])
        x = lam * p_[0] * q_[1]                      # passage Z- -> Z+
        y = lam * p_[1] * q_[0]                      # passage Z+ -> Z-
        tm = (p_[0] - q_[0]) / (p_[0] + q_[0])       # contact bias at Z- (the set is the right side)
        tp = (q_[1] - p_[1]) / (q_[1] + p_[1])       # contact bias at Z+ (the set is the left side)
        e_id = max(e_id, abs(math.log(x / y) - 2 * math.atanh(tm) - 2 * math.atanh(tp)))
        e_bd = max(e_bd, abs(math.log(x / y)) - 2 * math.atanh(abs(tm)) - 2 * math.atanh(abs(tp)))
        mm, mp = lam * (p_[0] + q_[0]), lam * (p_[1] + q_[1])
        e_tr = max(e_tr, max(x, y) - min(mm, mp))    # each passage rate is at most either contact traffic
    OUT["part4_contact_bias"] = dict(identity_error=e_id, bound_slack=e_bd, traffic_slack=e_tr)
    assert e_id < 1e-9 and e_bd < 1e-12 and e_tr < 1e-12, (e_id, e_bd, e_tr)

    # the record of the remark "A record whose infimum is not attained": a ring of three sets with the
    # table (1/5)[[8, 17], [17, 8]].  The networks of Lemma "Gluing" (b) realise it; at eps = 0 the cost
    # equals Sigma_door and the network is disconnected, and connected ones approach it from above.
    Nr = np.array([[8.0, 17.0], [17.0, 8.0]]) / 5
    nu_r, Kp_r = Nr.sum(), Nr[0, 1] + Nr[1, 0]
    Kb_r = 2 * Nr[0, 0] + Kp_r
    D_r = math.sqrt(Kp_r ** 2 - 4 * Nr[0, 0] * Nr[1, 1])
    th_r = D_r / Kb_r
    sdoor_r = 3 * psi_cost(D_r, Kb_r)
    mixtures_r = []
    for _i in range(3):
        relays = [0.5 * np.array([(Kb_r + sg * D_r) / 2, (Kb_r - sg * D_r) / 2,
                                  (Kb_r - sg * D_r) / 2, (Kb_r + sg * D_r) / 2]) for sg in (1, -1)]
        assert np.allclose(mixture_table(relays), Nr, atol=1e-12)
        mixtures_r.append(relays)
    rows = []
    for eps in (0.0, 1e-1, 1e-2, 1e-3, 1e-4):
        phi_r, lab_r = glue_ring([Kb_r] * 3, 0.0, [th_r] * 3, mixtures_r, eps)
        rec_r = record_from_fluxes(phi_r, lab_r, digits=30)
        er = max(abs(rec_r["N"][Z][x, y] - Nr[x, y]) for Z in range(3) for x in range(2) for y in range(2))
        rows.append(dict(eps=eps, connected=bool(connected(phi_r)), record_error=er,
                         excess=V.epr(phi_r) - sdoor_r))
    OUT["part4_not_attained"] = dict(sigma_door=sdoor_r, sigma_door_expected=18 * math.log(4),
                                     demand=D_r, boundary_traffic=Kb_r, rows=rows)
    assert abs(sdoor_r - 18 * math.log(4)) < 1e-12
    assert max(r["record_error"] for r in rows) < 1e-12
    assert rows[0]["connected"] is False and abs(rows[0]["excess"]) < 1e-9
    assert all(r["connected"] and r["excess"] > 0 for r in rows[1:])
    assert all(rows[k]["excess"] > 5 * rows[k + 1]["excess"] for k in range(1, len(rows) - 1))


# ------------------------------------------- part 5: lower bounds for three or more doors
def part5():
    """Proposition "Any number of doors" (b) and Proposition "Five frustrated doors"."""
    # (i) every lower bound against the cost of an explicit mixture of relays
    cases = 0
    worst = dict(pairwise=-1.0, feature=-1.0, covariance=-1.0, horn=-1.0)
    for _ in range(4000):
        d, m = int(rng.integers(3, 7)), int(rng.integers(1, 6))
        lam = rng.random(m) + 1e-3
        P, Q = rng.random((m, d)) ** 2 + 1e-6, rng.random((m, d)) ** 2 + 1e-6
        P, Q = P / P.sum(axis=1, keepdims=True), Q / Q.sum(axis=1, keepdims=True)
        N = sum(lam[c] * np.outer(P[c], Q[c]) for c in range(m))
        cost = sum(lam[c] * float(((P[c] - Q[c]) * np.log(P[c] / Q[c])).sum()) for c in range(m))
        nu, scale = float(N.sum()), max(cost, 1e-12)
        rel = lambda bound: (bound - cost) / scale            # must stay <= 0
        worst["pairwise"] = max(worst["pairwise"], rel(V.pairwise_cost(N)))
        worst["feature"] = max(worst["feature"], rel(V.feature_certificate(N)))
        for X in range(d):                                    # the covariance form, one door at a time
            kap = N[X, X] / nu - N[X, :].sum() * N[:, X].sum() / nu ** 2
            worst["covariance"] = max(worst["covariance"], rel(16.0 * nu * max(-kap, 0.0)))
        if d == 5:                                            # a copositive H that is not semidefinite
            worst["horn"] = max(worst["horn"], rel(-4.0 * float((EX.HORN * N).sum())))
        cases += 1
    # (ii) the Horn matrix is copositive
    U = rng.random((20000, 5)) ** 2
    horn_min = float(np.min(np.einsum("ni,ij,nj->n", U, EX.HORN, U)))
    # (iii) the frustrated table and the network that realizes it
    c = 0.6
    F = EX.frustrated_table(c)
    nu = float(F.sum())
    W, lab = EX.frustrated_network(c)
    rec = V.record(W, lab)
    bnd = V.bounds(rec)
    exact = 5 * psi_cost(math.sqrt(4 * c * c - 1), 2 * c)
    fr = dict(c=c, table_error=float(np.abs(rec["N"][0] - F).max()), sigma=V.epr(rec["phi"]),
              exact=exact, min_eig=float(np.linalg.eigvalsh(F).min()),
              kappa=float(F[0, 0] / nu - F[0, :].sum() * F[:, 0].sum() / nu ** 2),
              kappa_expected=1.0 / nu - 1.0 / 25.0, visit_rate=nu,
              pairwise=V.pairwise_cost(F), feature=V.feature_certificate(F),
              horn=-4.0 * float((EX.HORN * F).sum()), horn_expected=20.0 * (2 * c - 1),
              one=bnd["one"], door=bnd["door"], two=bnd["two"])
    OUT["part5"] = dict(mixtures=cases, worst_relative_excess=worst, horn_tests=int(U.shape[0]),
                        horn_min_value=horn_min, frustrated=fr)
    assert max(worst.values()) < 1e-9, worst
    assert horn_min > -1e-12
    assert fr["table_error"] < 1e-9 and abs(fr["sigma"] - exact) < 1e-9
    assert fr["min_eig"] > 0 and fr["kappa"] > 0 and abs(fr["kappa"] - fr["kappa_expected"]) < 1e-12
    assert fr["pairwise"] < 1e-12 and fr["feature"] < 1e-12
    assert abs(fr["horn"] - fr["horn_expected"]) < 1e-12 and fr["horn"] > 0
    assert max(fr["one"], fr["door"], fr["two"]) < 1e-9


if __name__ == "__main__":
    if not os.environ.get("SKIP_SLOW"):
        part1()
        part2()
    part3()
    part4()
    part5()
    with open(os.path.join(HERE, "check_pictograms_output.json"), "w") as fh:
        json.dump(OUT, fh, indent=1, default=float)
    print(json.dumps(OUT, indent=1, default=float))
