"""Paths of sets: the door bound is the least entropy production compatible with the record (the scattering matrices).

For random networks whose coarse graph is a path, the script builds, from the record alone, the
network of the proof (relays of every set, two families of edges on every boundary) and checks that it
is connected, reproduces the record and dissipates Sigma_door (eps = 0).  The regularised
variant with additional edges of weight eps is kept as a test of robustness: its entropy production
lies above Sigma_door by an amount that vanishes with eps.
"""
import json
import math
import os

import numpy as np

from common import HERE, SEED, V, connected, rates_from_fluxes


def layered_network(sizes, rng, p_in=0.7, p_out=0.7, spread=1.2):
    """Random network whose sets are consecutive layers: edges inside a layer or between neighbouring layers."""
    lab = np.concatenate([[k] * s for k, s in enumerate(sizes)])
    ns = len(lab)
    while True:
        adj = np.zeros((ns, ns), bool)
        for i in range(ns):
            for j in range(i + 1, ns):
                d = abs(lab[i] - lab[j])
                if (d == 0 and rng.random() < p_in) or (d == 1 and rng.random() < p_out):
                    adj[i, j] = adj[j, i] = True
        reach = np.linalg.matrix_power(adj.astype(float) + np.eye(ns), ns) > 0
        if reach.all():
            break
    return np.exp(spread * rng.standard_normal((ns, ns))) * adj, lab


def glue_path(K, tables, eps):
    """Network without internal edges for a path record.

    K[i]      traffic of the boundary between sets i and i+1
    tables[i] 2 x 2 scattering matrix of the interior set i (index 0 = left door); None for the two end sets
    Biases are counted from left to right.  Returns (phi, lab, sum of the costs of the boundary laws).
    """
    n = len(K) + 1
    relays, Dset = [], [0.0] * n
    for i in range(n):
        if i == 0:
            relays.append(dict(set=0, L=None, R=(K[0], 0.0)))
            continue
        if i == n - 1:
            relays.append(dict(set=i, L=(K[-1], 0.0), R=None))
            continue
        N = tables[i]
        rL, rR, t = N[0, 0], N[1, 1], 0.5 * (N[0, 1] + N[1, 0])
        a, b = 2 * rL + 2 * t, 2 * rR + 2 * t
        assert abs(a - K[i - 1]) < 1e-9 * a and abs(b - K[i]) < 1e-9 * b
        D2 = 4 * t * t - 4 * rL * rR
        if D2 <= 1e-13 * a * b:                       # non-negative door covariance: reversible relays
            relays.append(dict(set=i, L=(2 * (rL + t), 0.0), R=(2 * (t + t * t / rL), 0.0)))
            rest = rR - t * t / rL
            if rest > 1e-13 * b:
                relays.append(dict(set=i, L=None, R=(2 * rest, 0.0)))
        else:                                         # negative door covariance: two opposite lanes
            D = math.sqrt(D2)
            Dset[i] = D
            for s in (1, -1):
                relays.append(dict(set=i, L=(a / 2, s * D / a), R=(b / 2, s * D / b)))
    m = len(relays)
    phi = np.zeros((m, m))
    cost = 0.0
    for i in range(n - 1):
        left = [(r, *relays[r]["R"]) for r in range(m) if relays[r]["set"] == i and relays[r]["R"]]
        right = [(r, *relays[r]["L"]) for r in range(m) if relays[r]["set"] == i + 1 and relays[r]["L"]]
        tb = max(Dset[i], Dset[i + 1]) / K[i]
        cost += K[i] * 2 * tb * math.atanh(tb)
        t0 = 0.5 * (1 + max([abs(c[2]) for c in left + right] + [tb]))

        def alloc(mass, beta):
            out = {}
            if tb > 0:
                out[tb] = (1 - eps) * mass * (1 + beta / tb) / 2
                out[-tb] = (1 - eps) * mass * (1 - beta / tb) / 2
            else:
                out[0.0] = (1 - eps) * mass
            if eps > 0:
                out[t0] = eps * mass * (1 + beta / t0) / 2
                out[-t0] = eps * mass * (1 - beta / t0) / 2
            return out

        PL = [alloc(c[1], c[2]) for c in left]
        PR = [alloc(c[1], c[2]) for c in right]
        for eta in PL[0]:
            nk, nk2 = sum(p[eta] for p in PL), sum(p[eta] for p in PR)
            assert abs(nk - nk2) <= 1e-9 * K[i]
            if nk <= 0:
                continue
            for (ri, _, _), p in zip(left, PL):
                for (rj, _, _), q in zip(right, PR):
                    tau = p[eta] * q[eta] / nk
                    phi[ri, rj] += tau * (1 + eta) / 2
                    phi[rj, ri] += tau * (1 - eta) / 2
    return phi, np.array([r["set"] for r in relays]), cost


def main(trials=400):
    rng = np.random.default_rng(SEED)
    out = dict(records=0, with_negative_covariance=0, connected_without_regularisation=0,
               max_record_error=0.0, max_abs_excess_eps0=0.0, max_excess_eps3=0.0, max_excess_eps6=0.0,
               min_excess=math.inf, max_two_minus_door=0.0, max_share=0.0)
    for _ in range(trials):
        n = int(rng.integers(3, 8))
        sizes = [int(rng.integers(1, 4)) for _ in range(n)]
        if sum(s > 1 for s in sizes[1:-1]) == 0:
            sizes[1] = 3
        W, lab = layered_network(sizes, rng)
        rec = V.record(W, lab)
        if any(len(nb) > 2 for nb in rec["nbrs"]):
            continue
        K = [rec["Phi"][i, i + 1] + rec["Phi"][i + 1, i] for i in range(n - 1)]
        tables = [None] + [rec["N"][i] for i in range(1, n - 1)] + [None]
        sdoor, _ = V.sigma_door(rec)
        stwo = V.sigma_two(rec)
        sigma = V.epr(rec["phi"])
        scale = rec["Phi"].sum()              # all differences are quoted relative to the total coarse traffic
        out["records"] += 1
        out["with_negative_covariance"] += int(sdoor > 1e-9 * scale)
        out["max_two_minus_door"] = float(max(out["max_two_minus_door"], abs(stwo - sdoor) / scale))
        if sigma > 1e-9 * scale:
            out["max_share"] = float(max(out["max_share"], sdoor / sigma))
        for eps, key in ((0.0, "max_abs_excess_eps0"), (1e-3, "max_excess_eps3"), (1e-6, "max_excess_eps6")):
            phi, lab2, cost = glue_path(K, tables, eps)
            assert connected(phi)
            assert abs(cost - sdoor) <= 1e-9 * scale
            rec2 = V.record(rates_from_fluxes(phi), lab2)
            err = np.max(np.abs(rec2["Phi"] - rec["Phi"])) / rec["Phi"].max()
            for i in range(n):
                err = max(err, np.max(np.abs(rec2["N"][i] - rec["N"][i])) / rec["N"][i].max())
            out["max_record_error"] = max(out["max_record_error"], float(err))
            excess = (V.epr(rec2["phi"]) - sdoor) / scale
            if eps == 0.0:
                out["connected_without_regularisation"] += 1
                out[key] = float(max(out[key], abs(excess)))
            else:
                out[key] = float(max(out[key], excess))
            out["min_excess"] = float(min(out["min_excess"], excess))
    json.dump(out, open(os.path.join(HERE, "check_path_exact_output.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
