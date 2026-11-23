"""Exact checks of the statements of the Letter and of its Supplemental Material.

Every check is exact linear algebra on explicit networks drawn with fixed seeds; no trajectory is sampled.
In this code the "record" of a network is what the observer sees, the fluxes between sets and the scattering
matrices (the dictionary that lib/visits.record and models.fast_record return).
Run:  python3 check_letter.py      (prints one line per check and stops at the first failure)

Letter                                                   check
  Eq. (2) and Appendix A                                 check_appendix_a
  Eqs. (3) to (5) and Appendix C                         check_eq5, check_reflections_limit_the_boundary,
                                                         check_delta_and_equilibrium
  Eqs. (7) and (9), Appendix B                           check_two_neighbors, check_two_neighbor_sets_on_rings
  Eqs. (8), (10) and (11), Appendix D                    check_eq8, check_identical_sets, check_circuit
  Fig. 2 and Fig. 4                                      check_fig2, check_fig4_tools, check_fig4_numbers
Supplemental Material
  Lemma 1                                                check_psi
  Proposition 1                                          check_equilibrium_construction, check_delta_and_equilibrium
  Proposition 2, Lemma 2 and the record of Section S3    check_symmetric_matrices
  Section S4 (bounds of single sets)                     check_bounds_of_single_sets, check_fig4_numbers
  Lemma 3 and the sign of the excess force               check_reference_of_a_set
  Lemma 4 and Proposition 3                              check_paths_and_rings
  Lemmas 5 to 7                                          check_circuit
  Lemma 8                                                check_eq8
  Proposition 4 and Lemma 9                              check_attainability
  Section S10, panel (c) of Fig. 4                       check_fig4_tools, check_fig4_numbers
"""
import math

import numpy as np

import models as M
from models import V

V_SEED = 20261122


def close(x, y, tol=1e-9):
    return abs(x - y) <= tol * max(1.0, abs(x), abs(y))


def connected(phi):
    """True if the edges with a positive flux join all microstates."""
    adj = (phi > 0) | (phi.T > 0)
    n = adj.shape[0]
    seen, stack = {0}, [0]
    while stack:
        i = stack.pop()
        for j in np.nonzero(adj[i])[0]:
            if int(j) not in seen:
                seen.add(int(j))
                stack.append(int(j))
    return len(seen) == n


def Psi(j, a):
    """Eq. (1): entropy production of one edge with the current j and the activity a."""
    if j <= 0.0:
        return 0.0
    return math.inf if j >= a else 2.0 * j * math.atanh(j / a)


def delta(rec, Z, X):
    """Eq. (4): Delta_{Z|X} = nu_Z n_XZX - n_XZ n_ZX."""
    nb, N = rec["nbrs"][Z], rec["N"][Z]
    x = nb.index(X)
    return N.sum() * N[x, x] - N[x, :].sum() * N[:, x].sum()


def eq5(rec):
    """Right-hand side of Eq. (5), from the fluxes between sets and the reflection rates."""
    Phi, n = rec["Phi"], rec["n"]
    total = 0.0
    for X in range(n):
        for Y in range(X + 1, n):
            if Phi[X, Y] > 0 or Phi[Y, X] > 0:
                A, J = Phi[X, Y] + Phi[Y, X], Phi[X, Y] - Phi[Y, X]
                Jeff2 = J * J + 4.0 * max(0.0, -delta(rec, X, Y), -delta(rec, Y, X))
                total += Psi(math.sqrt(Jeff2), A)
    return total


def ring_network(L, m, rng):
    """Random network whose sets 0..L-1 form a ring: edges inside sets and between consecutive sets only."""
    n = L * m
    lab = np.repeat(np.arange(L), m)
    while True:
        W = np.zeros((n, n))
        for z in range(L):
            for i in range(m):
                for j in range(i + 1, m):
                    if rng.random() < 0.8:
                        W[z * m + i, z * m + j], W[z * m + j, z * m + i] = np.exp(rng.standard_normal(2))
                for j in range(m):
                    if rng.random() < 0.6:
                        a, b = z * m + i, ((z + 1) % L) * m + j
                        W[a, b], W[b, a] = np.exp(1.2 * rng.standard_normal(2))
        if connected(W):
            return W, lab


def eq8(rec):
    """Right-hand side F of Eq. (8) by a linear program over the weights, and the excess forces H_Z."""
    from scipy.optimize import linprog
    order = M.A.ring_order(rec)
    L, Phi = rec["n"], rec["Phi"]
    sgn = 1.0 if Phi[order[0], order[1]] > Phi[order[1], order[0]] else -1.0
    Fb, FZ = [], []
    for k in range(L):
        X, Y = order[k], order[(k + 1) % L]
        Fb.append(sgn * math.log(Phi[X, Y] / Phi[Y, X]))            # boundary k joins order[k] and order[k+1]
    for k in range(L):
        Z = order[k]
        nb, N = rec["nbrs"][Z], rec["N"][Z]
        i, j = nb.index(order[k - 1]), nb.index(order[(k + 1) % L])
        FZ.append(sgn * math.log(N[i, j] / N[j, i]))
    H = [FZ[k] - Fb[k - 1] - Fb[k] for k in range(L)]
    A_ub = np.zeros((L, L))
    for k in range(L):
        A_ub[k, k] = A_ub[k, (k + 1) % L] = 1.0
    res = linprog(-np.array(H), A_ub=A_ub, b_ub=np.ones(L), bounds=[(0, None)] * L, method="highs")
    assert res.success
    return sum(Fb) - res.fun, H


# ------------------------------------------------------------------------------------------------------
# Letter
# ------------------------------------------------------------------------------------------------------
def check_appendix_a():
    """Appendix A: removing the edges inside every set keeps the record and does not raise sigma; Eq. (2)."""
    rng = np.random.default_rng(V_SEED + 4)
    n_multi = 0
    for trial in range(400):
        ns = int(rng.integers(5, 10))
        n = int(rng.integers(3, min(ns - 1, 5) + 1))
        W = V.random_network(ns, rng)
        lab = V.random_partition(ns, n, rng)
        rec = V.record(W, lab)
        phi = rec["phi"]
        sigma = V.epr(phi)
        phi2, lab2 = phi.copy(), lab.copy()
        for Z in range(n):
            phi2, lab2 = M.remove_inner_edges(phi2, lab2, Z)
        assert np.allclose(phi2.sum(axis=0), phi2.sum(axis=1), rtol=1e-9, atol=1e-13), "fluxes must stay balanced"
        same = lab2[:, None] == lab2[None, :]
        np.fill_diagonal(same, False)
        assert not (phi2[same] > 0).any(), "an edge inside a set is left"
        rec2 = M.record_from_phi(phi2, lab2)
        assert np.allclose(rec2["Phi"], rec["Phi"], rtol=1e-8, atol=1e-13), "fluxes between sets changed"
        for Z in range(n):
            assert rec2["nbrs"][Z] == rec["nbrs"][Z]
            assert np.allclose(rec2["N"][Z], rec["N"][Z], rtol=1e-7, atol=1e-13), "a scattering matrix changed"
            # Eq. (2): the matrix is the sum of the terms of rank one of its microstates
            terms = M.mixture_of_set(phi2, lab2, Z, rec["nbrs"][Z])
            S = sum(lam * np.outer(pc, qc) for lam, pc, qc in terms)
            assert np.allclose(S, rec["N"][Z], rtol=1e-7, atol=1e-13), "Eq. (2)"
            n_multi += len(rec["nbrs"][Z]) >= 3
        # the absolute term covers networks without cycles, whose entropy production is zero up to rounding
        assert V.epr(phi2) <= sigma * (1 + 1e-9) + 1e-12 * phi.sum(), "the entropy production increased"
    print(f"Appendix A on 400 random networks ({n_multi} sets with three or more neighbors): record kept, "
          f"sigma not larger, Eq. (2)  ok")


def check_eq5():
    """Eq. (5): a lower bound on sigma, at least the apparent entropy production, exact for single microstates."""
    rng = np.random.default_rng(V_SEED)
    n_strict = 0
    for trial in range(1500):
        ns = int(rng.integers(4, 10))
        n = int(rng.integers(3, min(ns, 6) + 1))
        W = V.random_network(ns, rng)
        lab = V.random_partition(ns, n, rng)
        rec = V.record(W, lab)
        sigma = V.truth(rec)["sigma"]
        bound, apparent = eq5(rec), V.sigma_one_step(rec)
        assert close(bound, V.sigma_door(rec)[0], 1e-8), "Eq. (5) as printed differs from the bound of the note"
        assert bound <= sigma * (1 + 1e-9) + 1e-12, "Eq. (5) exceeds sigma"
        assert bound >= apparent * (1 - 1e-9) - 1e-12, "Eq. (5) below the apparent entropy production"
        n_strict += bound > apparent * (1 + 1e-9)
        rec1 = V.record(W, np.arange(ns))                    # every set a single microstate
        assert close(eq5(rec1), V.truth(rec1)["sigma"], 1e-8), "Eq. (5) must be exact for single microstates"
    print(f"Eq. (5) on 1500 random networks: bound <= sigma, >= apparent (strictly in {n_strict}), "
          f"exact for single microstates  ok")


def check_reflections_limit_the_boundary():
    """Eq. (3) and Appendix C.

    In a network without edges inside sets, the overlap of the boundary between X and Z is at most
    2 sqrt(nu_Z n_XZX), 2 sqrt(nu_X n_ZXZ) and 2 sqrt(n_XZ n_ZX), and the edges of the boundary dissipate at
    least Psi(Jeff_b, A_b).  For any network, Eq. (5) exceeds the apparent entropy production if and only if
    some Delta is negative.
    """
    rng = np.random.default_rng(V_SEED + 7)
    n_bound = n_neg = 0
    for trial in range(400):
        ns = int(rng.integers(5, 10))
        n = int(rng.integers(3, min(ns - 1, 5) + 1))
        W = V.random_network(ns, rng)
        lab = V.random_partition(ns, n, rng)
        rec = V.record(W, lab)
        phi2, lab2 = rec["phi"].copy(), lab.copy()
        for Z in range(n):
            phi2, lab2 = M.remove_inner_edges(phi2, lab2, Z)
        any_negative = False
        for X in range(n):
            for Z in rec["nbrs"][X]:
                if Z < X:
                    continue
                iX, iZ = np.where(lab2 == X)[0], np.where(lab2 == Z)[0]
                fwd, bwd = phi2[np.ix_(iX, iZ)], phi2[np.ix_(iZ, iX)].T          # fluxes X -> Z and Z -> X per edge
                half_overlap = np.sqrt(fwd * bwd).sum()
                NZ, NX = rec["N"][Z], rec["N"][X]
                x, z = rec["nbrs"][Z].index(X), rec["nbrs"][X].index(Z)
                nXZ, nZX = rec["Phi"][X, Z], rec["Phi"][Z, X]
                tol = 1e-9 * (nXZ + nZX)
                assert half_overlap <= math.sqrt(NZ.sum() * NZ[x, x]) + tol, "reflections of Z must limit the overlap"
                assert half_overlap <= math.sqrt(NX.sum() * NX[z, z]) + tol, "reflections of X must limit the overlap"
                assert half_overlap <= math.sqrt(nXZ * nZX) + tol, "the fluxes must limit the overlap"
                A, J = nXZ + nZX, nXZ - nZX
                dZ, dX = delta(rec, Z, X), delta(rec, X, Z)
                Jeff = math.sqrt(J * J + 4.0 * max(0.0, -dZ, -dX))
                mask = (fwd > 0) & (bwd > 0)
                diss = ((fwd[mask] - bwd[mask]) * np.log(fwd[mask] / bwd[mask])).sum()
                if ((fwd > 0) != (bwd > 0)).any():
                    diss = math.inf
                assert diss >= Psi(Jeff, A) * (1 - 1e-8) - 1e-12 * A, "a boundary dissipates less than Psi(Jeff_b, A_b)"
                n_bound += 1
                any_negative |= min(dZ, dX) < -1e-9 * A * A
        bound, apparent = eq5(rec), V.sigma_one_step(rec)
        assert (bound > apparent * (1 + 1e-7) + 1e-12) == any_negative, "Eq. (5) exceeds the apparent value iff a Delta is negative"
        n_neg += any_negative
    print(f"Eq. (3) and Appendix C: {n_bound} boundaries of 400 networks without edges inside sets; Eq. (5) exceeds the "
          f"apparent entropy production iff some Delta < 0 ({n_neg} networks)  ok")


def check_delta_and_equilibrium():
    """Eq. (4) vanishes for single microstates; at equilibrium the scattering matrices are symmetric and positive
    semidefinite, n_XZY^2 <= n_XZX n_YZY, every Delta is positive or zero and Eq. (5) vanishes."""
    rng = np.random.default_rng(V_SEED + 5)
    for trial in range(300):
        ns = int(rng.integers(5, 10))
        n = int(rng.integers(3, min(ns - 1, 5) + 1))
        lab = V.random_partition(ns, n, rng)
        rec1 = V.record(V.random_network(ns, rng), np.arange(ns))
        for Z in range(ns):
            for X in rec1["nbrs"][Z]:
                assert abs(delta(rec1, Z, X)) < 1e-12 * rec1["N"][Z].sum() ** 2
        rec_eq = V.record(V.equilibrium_network(ns, rng), lab)
        for Z in range(n):
            N = rec_eq["N"][Z]
            scale = N.sum()
            assert np.allclose(N, N.T, atol=1e-10 * scale), "not symmetric at equilibrium"
            d = np.diag(N)
            assert (N ** 2 <= np.outer(d, d) * (1 + 1e-9) + 1e-18).all(), "n_XZY^2 <= n_XZX n_YZY"
            assert np.linalg.eigvalsh(0.5 * (N + N.T)).min() > -1e-10 * scale
            for x in range(N.shape[0]):
                assert scale * N[x, x] >= N[x, :].sum() * N[:, x].sum() * (1 - 1e-9), "Delta < 0 at equilibrium"
        assert eq5(rec_eq) < 1e-9 * rec_eq["Phi"].sum(), "Eq. (5) must vanish at equilibrium"
    print("Eq. (4) vanishes for single microstates; at equilibrium: symmetric matrices, n_XZY^2 <= n_XZX n_YZY, "
          "every Delta >= 0, Eq. (5) = 0  (300 networks)  ok")


def check_two_neighbors():
    """Eqs. (7) and (9), and the two regimes of a set with two neighbors."""
    rng = np.random.default_rng(V_SEED + 1)
    n_neg = n_pos = 0
    for _ in range(4000):
        N = rng.random((2, 2)) * 10 ** rng.uniform(-1, 1)
        rX, tp, tm, rY = N[0, 0], N[0, 1], N[1, 0], N[1, 1]
        J, A = tp - tm, tp + tm
        det = rX * rY - tp * tm
        nu = N.sum()
        assert close(nu * rX - N[0].sum() * N[:, 0].sum(), det, 1e-9), "Delta_{Z|X} = det N"
        assert close(nu * rY - N[1].sum() * N[:, 1].sum(), det, 1e-9), "Delta_{Z|Y} = det N"
        Jeff = math.sqrt(J * J + 4.0 * max(0.0, -det))
        assert close(M.bound_of_set(N), Psi(Jeff, A), 1e-9) and close(Psi(Jeff, A), V.local_two_doors(N), 1e-9)
        if det < 0:
            n_neg += 1
            assert close(Jeff * Jeff, A * A - 4.0 * rX * rY, 1e-9), "Jeff^2 = A_Z^2 - 4 r_X r_Y"
            cost, cur = 0.0, []
            S = np.zeros((2, 2))
            for sgn in (+1, -1):
                Mc = 0.5 * (1 + sgn * J / Jeff) * np.array([[rX, 0.5 * (A + sgn * Jeff)], [0.5 * (A - sgn * Jeff), rY]])
                assert (Mc >= -1e-14).all() and abs(np.linalg.det(Mc)) < 1e-9 * Mc.sum() ** 2, "rank one"
                S += Mc
                cost += (Mc[0, 1] - Mc[1, 0]) * math.log(Mc[0, 1] / Mc[1, 0])
                cur.append(Mc[0, 1] - Mc[1, 0])
            assert np.allclose(S, N, rtol=1e-9), "the two matrices of Eq. (9) must add up to N"
            assert close(cost, Psi(Jeff, A), 1e-8), "cost of the two microstates"
            assert cur[0] > 0 > cur[1] and close(abs(cur[0]) + abs(cur[1]), Jeff, 1e-9), "opposite currents"
        else:
            n_pos += 1
            assert rY - tp * tm / rX >= -1e-12, "the second microstate reflects at a rate >= 0"
            assert close(abs(J * math.log(tp / tm)), Psi(abs(J), A), 1e-8), "|J F_Z| = Psi(|J|, A_Z)"
    print(f"two neighbors: Delta = det N, Eq. (7), Eq. (9) and both regimes "
          f"({n_neg} matrices with det < 0, {n_pos} with det >= 0)  ok")


def check_two_neighbor_sets_on_rings():
    """On a ring of sets Jeff_b is the larger of the effective currents of the two sets of the boundary."""
    rng = np.random.default_rng(V_SEED + 8)
    n_done = 0
    while n_done < 300:
        L, m = int(rng.integers(3, 6)), int(rng.integers(1, 4))
        W, lab = ring_network(L, m, rng)
        rec = V.record(W, lab)
        order = M.A.ring_order(rec)
        if order is None:                      # the sets of this random network do not form a ring
            continue
        n_done += 1
        Jeff2 = {}
        for Z in order:
            N = rec["N"][Z]
            J, det = N[0, 1] - N[1, 0], np.linalg.det(N)
            Jeff2[Z] = J * J + 4.0 * max(0.0, -det)
            for X in rec["nbrs"][Z]:
                assert abs(delta(rec, Z, X) - det) < 1e-9 * N.sum() ** 2, "Delta = det N^Z for two neighbors"
        for k in range(L):
            X, Y = order[k], order[(k + 1) % L]
            J = rec["Phi"][X, Y] - rec["Phi"][Y, X]
            Jb2 = J * J + 4.0 * max(0.0, -delta(rec, X, Y), -delta(rec, Y, X))
            assert close(Jb2, max(Jeff2[X], Jeff2[Y]), 1e-7), "Jeff_b is the larger effective current of its two sets"
    print("300 random rings of sets: Delta = det N^Z, and Jeff_b is the larger effective current of its two sets  ok")


def check_eq8():
    """Eq. (8) and Lemma 8: F <= J/G <= A_max and sigma >= J F; H_Z > 0 if and only if det N^Z > 0; the maximum
    over the weights is attained by the weight one on sets that are not neighbors or by 1/2 on every set."""
    rng = np.random.default_rng(V_SEED + 2)
    n_done = n_cycles = 0
    while n_done < 400:
        L, m = int(rng.integers(3, 6)), int(rng.integers(1, 4))
        W, lab = ring_network(L, m, rng)
        rec = V.record(W, lab)
        if M.A.ring_order(rec) is None:
            continue
        q = M.A.ring_quantities(rec)
        if q["J"] == 0.0 or abs(q["J"]) < 1e-6 * rec["Phi"].sum():
            continue
        F, H = eq8(rec)
        assert close(F, q["F"], 1e-7), "Eq. (8) as printed differs from the value of the note"
        apparent, F_dp, _ = M.ring_affinity_bounds(rec)
        assert close(F, F_dp, 1e-7), "F by dynamic programming differs from the linear program"
        assert close(F - apparent, M.largest_weighted_sum_on_ring(H), 1e-7), "Lemma 8: one of the two kinds of weights"
        JoverG = M.current_over_conductance(rec)
        assert close(JoverG, q["JoverG"], 1e-6), "J / G: linear solve against the note"
        assert F <= JoverG * (1 + 1e-7), "F must not exceed J / G"
        assert V.truth(rec)["sigma"] >= abs(q["J"]) * F * (1 - 1e-7), "sigma >= J F"
        for k, Z in enumerate(q["order"]):
            N = rec["N"][Z]
            det = N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0]
            if abs(det) > 1e-9 * N.sum() ** 2:
                assert (H[k] > 0) == (det > 0), "H_Z > 0 if and only if det N^Z > 0"
        if L * m <= 9:                                       # all cycles are listed: Eq. (10)
            assert M.max_affinity_per_winding(rec) >= JoverG * (1 - 1e-7), "Eq. (10): A_max >= J / G"
            n_cycles += 1
        n_done += 1
    print(f"Eq. (8) on 400 random rings of sets: F from the linear program = the larger of the two kinds of weights "
          f"(Lemma 8), F <= J/G, sigma >= J F, sign of H_Z; A_max >= J/G by listing the cycles in {n_cycles}  ok")


def check_identical_sets():
    """For a ring of L identical sets Eq. (8) is L max(F_b, F_Z / 2)."""
    rng = np.random.default_rng(7)
    n_done = 0
    for _ in range(300):
        L = int(rng.integers(3, 8))
        m = int(rng.integers(1, 4))
        n = L * m
        W = np.zeros((n, n))
        lab = np.repeat(np.arange(L), m)
        inner = np.exp(rng.standard_normal((m, m)))
        cross = np.exp(rng.standard_normal((m, m))) * (rng.random((m, m)) < 0.7)
        back = np.exp(rng.standard_normal((m, m))) * (cross > 0)
        if cross.sum() == 0:
            continue
        for z in range(L):
            for i in range(m):
                for j in range(m):
                    if i != j:
                        W[z * m + i, z * m + j] = inner[i, j]
                    W[z * m + i, ((z + 1) % L) * m + j] = cross[i, j]
                    W[((z + 1) % L) * m + j, z * m + i] = back[i, j]
        rec = V.record(W, lab)
        if any(len(nb) != 2 for nb in rec["nbrs"]) or M.A.ring_quantities(rec)["J"] == 0.0:
            continue
        F, H = eq8(rec)
        Phi, order = rec["Phi"], M.A.ring_order(rec)
        Fb = abs(math.log(Phi[order[0], order[1]] / Phi[order[1], order[0]]))
        FZ = abs(math.log(rec["N"][0][0, 1] / rec["N"][0][1, 0]))
        assert np.allclose(H, H[0], rtol=1e-7, atol=1e-9), "identical sets have equal excess forces"
        assert close(F, L * max(Fb, 0.5 * FZ), 1e-7), "ring of identical sets"
        n_done += 1
    print(f"{n_done} rings of identical sets: Eq. (8) = L max(F_b, F_Z / 2)  ok")


def check_circuit():
    """Appendix D and Lemmas 5 to 7.

    Lemma 5: the conductance G does not depend on the boundary that carries the electromotive force, the current
    of the minimizer divided by G is a unit current with the Joule heat 1/G, and J^2 <= G sigma.
    Lemma 6: the inequality of a single edge, with equality at delta = f_e.
    The edges of a boundary conduct at most like one edge with the fluxes between the sets, and the edges with an
    end in a set at most like one edge with the transmission rates; Eq. (11) for random weights.
    Lemma 7: at equilibrium the conductance of a set is its transmission rate.
    """
    rng = np.random.default_rng(V_SEED + 11)
    for _ in range(4000):                                    # Lemma 6
        m, u = 10 ** rng.uniform(-2, 2), rng.normal(0, 2)
        fwd, bwd = m * math.exp(u), m * math.exp(-u)
        g, j, f = M.logmean(fwd, bwd), fwd - bwd, 2 * u
        for d in (rng.normal(0, 3), f):
            lhs, rhs = g * d * d, j * d + fwd * math.expm1(-d) + bwd * math.expm1(d)
            assert lhs <= rhs + 1e-9 * max(1.0, abs(lhs), abs(rhs)), "Lemma 6"
        assert close(g * f * f, j * f + fwd * math.expm1(-f) + bwd * math.expm1(f), 1e-9), "equality at delta = f_e"
    n_ring, n_sets, tight = 0, 0, 1.0
    while n_ring < 150:
        L = int(rng.integers(3, 7))
        W, lab = ring_network(L, int(rng.integers(1, 4)), rng)
        rec = M.fast_record(W, lab)
        order = M.A.ring_order(rec)
        if order is None:
            continue
        app, F, J = M.ring_affinity_bounds(rec)
        if J < 1e-7 * rec["Phi"].sum():
            continue
        # Lemma 5
        G, cur, g, _ = M.ring_conductance(rec)
        for k in range(1, L):
            assert close(M.ring_conductance(rec, boundary=k)[0], G, 1e-8), "G depends on the boundary"
        mask = g > 0
        heat = 0.5 * float((cur[mask] ** 2 / g[mask]).sum()) / G ** 2
        assert close(heat * G, 1.0, 1e-8), "the unit current of the minimizer has the Joule heat 1/G"
        ix, iy = np.where(lab == order[0])[0], np.where(lab == order[1])[0]
        assert close(abs(float(cur[np.ix_(ix, iy)].sum())), G, 1e-8), "the minimizer carries the current G around the ring"
        assert J * J <= G * M.entropy_production(rec["phi"]) * (1 + 1e-9), "J^2 <= G sigma"
        # the two kinds of pieces and Eq. (11)
        Phi = rec["Phi"]
        Gb, GZ = [], []
        for k in range(L):
            X, Y = order[k], order[(k + 1) % L]
            bound = M.logmean(Phi[X, Y], Phi[Y, X])
            assert M.conductance_of_boundary(rec, X, Y) <= bound * (1 + 1e-9), "g_b <= G_b"
            Gb.append(bound)
        for k in range(L):
            N = rec["N"][order[k]]
            cond = M.conductance_of_set(rec, order[k])
            bound = M.logmean(N[0, 1], N[1, 0])
            assert cond <= bound * (1 + 1e-9), "g_Z <= G_Z"
            tight = min(tight, cond / bound)
            GZ.append(bound)
            n_sets += 1
        for trial in range(5):
            w = rng.random(L) * 0.5
            rhs = sum((1 - w[k] - w[(k + 1) % L]) / Gb[k] for k in range(L)) + sum(w[k] / GZ[k] for k in range(L))
            assert 1.0 / G >= rhs * (1 - 1e-9), "Eq. (11)"
        n_ring += 1
    n_eq = 0                                                 # Lemma 7
    while n_eq < 60:
        L, m = int(rng.integers(3, 6)), int(rng.integers(1, 4))
        W, lab = ring_network(L, m, rng)
        E = rng.standard_normal(L * m)
        Wd = np.sqrt(W * W.T) * np.exp((E[:, None] - E[None, :]) / 2)       # detailed balance
        rec = M.fast_record(Wd, lab)
        if M.A.ring_order(rec) is None:
            continue
        for Z in range(L):
            N = rec["N"][Z]
            assert close(N[0, 1], N[1, 0], 1e-9) and close(M.conductance_of_set(rec, Z), N[0, 1], 1e-8), "Lemma 7"
        n_eq += 1
    print(f"Appendix D on 150 random rings of sets: G is the same for every boundary, the least Joule heat of a unit "
          f"current is 1/G, J^2 <= G sigma (Lemma 5); the inequality of an edge (Lemma 6, 4000 edges); g_b <= G_b and "
          f"g_Z <= G_Z ({n_sets} sets, smallest ratio {tight:.2f}); Eq. (11) for random weights; at equilibrium "
          f"g_Z is the transmission rate (Lemma 7, 60 rings)  ok")


def check_fig2():
    """The two lanes on a triangle of Fig. 2: sigma = 21 ln 2 and the shares at the four partitions."""
    import examples as E                                     # lib/examples.py
    Wt, _ = E.lane_ring(M=3, u=4.0, v=1.0, u2=2.0, v2=1.0, w=1.0)
    want = {(0, 1, 1, 0, 1, 1): (0, 0), (0, 1, 2, 0, 1, 2): (21, 69), (0, 1, 2, 3, 1, 2): (74, 90), (0, 1, 2, 3, 4, 5): (100, 100)}
    for lab, (a, b) in want.items():
        rec = V.record(Wt, np.array(lab))
        sig = V.truth(rec)["sigma"]
        assert close(sig, 21 * math.log(2), 1e-10)
        assert round(100 * V.sigma_one_step(rec) / sig) == a and round(100 * eq5(rec) / sig) == b, lab
    rec = V.record(Wt, np.array([0, 1, 2, 0, 1, 2]))
    for N in rec["N"]:
        assert N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0] < 0, "every set of the three-set partition has det N^Z < 0"
    print("Fig. 2: sigma = 21 ln 2; shares 0/0, 21/69, 74/90 and 100/100 percent for two, three, four and six sets  ok")


def check_fig4_tools():
    """The tools behind Fig. 4: the fast record against the record of the note, and networks driven by one force,
    in which every winding cycle has the affinity f L per winding and J/G equals it (Section S10)."""
    rng = np.random.default_rng(V_SEED + 10)
    for trial in range(60):
        ns = int(rng.integers(5, 11))
        n = int(rng.integers(3, min(ns, 6) + 1))
        W = V.random_network(ns, rng)
        lab = V.random_partition(ns, n, rng)
        r1, r2 = V.record(W, lab), M.fast_record(W, lab)
        assert r1["nbrs"] == r2["nbrs"] and np.allclose(r1["Phi"], r2["Phi"], rtol=1e-9, atol=1e-14)
        assert all(np.allclose(a, b, rtol=1e-8, atol=1e-13) for a, b in zip(r1["N"], r2["N"]))
        app, bound = M.apparent_and_bound(r2)
        assert close(app, V.sigma_one_step(r1), 1e-8) and close(bound, eq5(r1), 1e-8)
        assert close(M.entropy_production(r2["phi"]), V.truth(r1)["sigma"], 1e-9)
    for trial in range(30):
        L, f = int(rng.integers(3, 6)), float(rng.uniform(0.1, 2.0))
        W, col = M.one_force(L, 2, rng, f)
        rec = V.record(W, col)
        assert close(M.max_affinity_per_winding(rec), f * L, 1e-9), "a winding cycle with another affinity per winding"
        assert close(M.current_over_conductance(rec), f * L, 1e-7), "J / G differs from f L in a network with one force"
        assert eq8(rec)[0] <= f * L * (1 + 1e-9)
    print("Fig. 4 tools: fast record on 60 networks; one force on 30 rings: affinity f L per winding and J/G = f L  ok")


def check_fig4_numbers():
    """Every number that the Letter and the Supplemental Material quote for Fig. 4.

    The ensembles are recomputed from their seeds (nothing is written) and compared with the data files of the
    figure and with the quoted values.
    """
    import os
    import make_figdata as F
    st = F.levels_figure(write=False)
    # medians of the two shares: (fluxes alone, with the scattering matrices)
    quoted = {("a", 2): (0.64, 0.68), ("a", 4): (0.38, 0.41), ("a", 8): (0.12, 0.13), ("a", 16): (0.01, 0.01),
              ("b", 2): (0.05, 0.75), ("b", 4): (0.03, 0.16), ("b", 8): (0.01, 0.05), ("b", 16): (0.01, 0.01),
              ("c", 2): (0.70, 0.93), ("c", 4): (0.34, 0.78), ("c", 8): (0.16, 0.65), ("c", 16): (0.07, 0.54)}
    for (panel, level), (x, y) in quoted.items():
        got = st[(panel, level)]
        assert abs(got["jump"] - x) < 0.005 and abs(got["scat"] - y) < 0.005, (panel, level, got)
        rows = st[("rows", panel, level)]
        assert len(rows) == 300 and (rows[:, 0] <= rows[:, 1] + 1e-12).all() and (rows[:, 1] <= 1 + 1e-9).all()
        disk = np.loadtxt(os.path.join(F.OUT, f"levels_{panel}_{level}.dat"), skiprows=1)[:, :2]
        assert np.abs(disk - rows).max() < 1e-5, "the data file of the figure is not the recomputed ensemble"
    gaps = [st[("a", level)]["scat"] - st[("a", level)]["jump"] for level in F.LEVELS]
    assert 0.03 < max(gaps) < 0.04, ("in (a) the medians of the two shares differ by less than 4% of sigma", gaps)
    # Table S2, medians in percent of sigma as printed: panel (b) with the fluxes alone, with Eq. (5) and with half
    # the sum of the bounds of single sets
    table = {2: (5.0, 74.9, 66.2), 4: (2.5, 16.3, 15.6), 8: (1.3, 4.8, 5.7), 16: (0.7, 1.2, 1.9)}
    for level, (apparent, bound, half) in table.items():
        got, base = st[("half", "b", level)], st[("b", level)]
        assert round(100 * base["jump"], 1) == apparent and round(100 * base["scat"], 1) == bound, (level, base)
        assert round(100 * got["median"], 1) == half and got["below_sigma"], (level, got)
    assert table[8][2] > table[8][1] and table[16][2] > table[16][1] and table[2][2] < table[2][1] and table[4][2] < table[4][1]
    assert st["c largest deviation of J/G from the maximum affinity"] < 1e-8
    print("Fig. 4: 3 ensembles x 4 levels x 300 networks recomputed; the data files, the 12 pairs of medians, "
          "Table S2 of the Supplement, and J/G = 24 f in panel (c)  ok")


# ------------------------------------------------------------------------------------------------------
# Supplemental Material
# ------------------------------------------------------------------------------------------------------
def check_psi():
    """Lemma 1.  (a) Psi(j, a) = 2 j artanh(j / a) is homogeneous of degree one and obeys
    Psi(j1 + j2, a1 + a2) <= Psi(j1, a1) + Psi(j2, a2), and chi(b) = 2 b artanh(b) has chi'' = 4 / (1 - b^2)^2.
    (b) psi(z) = Psi((1 - z^2)^(1/2), 1) is decreasing and convex, with the derivatives of the proof."""
    rng = np.random.default_rng(V_SEED + 50)

    def P(j, a):
        return 2.0 * j * math.atanh(j / a)
    for _ in range(4000):
        a1, a2 = 10 ** rng.uniform(-2, 2, size=2)
        j1, j2 = a1 * rng.uniform(-0.999, 0.999), a2 * rng.uniform(-0.999, 0.999)
        assert P(j1 + j2, a1 + a2) <= (P(j1, a1) + P(j2, a2)) * (1 + 1e-12) + 1e-15, "Psi is not subadditive"
        assert close(P(3.7 * j1, 3.7 * a1), 3.7 * P(j1, a1), 1e-12), "Psi is not homogeneous"
    for b in np.linspace(-0.95, 0.95, 39):
        e = 1e-4
        chi2 = (P(b + e, 1.0) - 2 * P(b, 1.0) + P(b - e, 1.0)) / (e * e)
        assert close(chi2, 4.0 / (1.0 - b * b) ** 2, 1e-4), "second derivative of chi"

    def psi(z):
        y = math.sqrt(1.0 - z * z)
        return 2.0 * y * math.atanh(y)
    h = 1e-4
    for z in np.linspace(0.02, 0.98, 97):
        y = math.sqrt(1.0 - z * z)
        d1 = -2.0 * z * math.atanh(y) / y - 2.0 / z
        d2 = 2.0 / y ** 3 * (y / (1.0 - y * y) - math.atanh(y))
        assert close((psi(z + h) - psi(z - h)) / (2 * h), d1, 1e-5), "first derivative"
        assert close((psi(z + h) - 2 * psi(z) + psi(z - h)) / (h * h), d2, 1e-3), "second derivative"
        assert d1 < 0 < d2
    print("Lemma 1: Psi is homogeneous and subadditive, hence convex (4000 pairs of edges); psi is decreasing and "
          "convex, with the derivatives of the proof  ok")


def check_equilibrium_construction():
    """Proposition 1(a).  Necessity: an equilibrium network without edges inside sets gives every N^Z as a sum of
    terms lambda_c p_c p_c^T.  Sufficiency: the network of the proof, built from these terms alone, has equal
    fluxes on every edge, is connected and has the record."""
    rng = np.random.default_rng(V_SEED + 40)
    n_states = 0
    for trial in range(200):
        ns = int(rng.integers(5, 10))
        n = int(rng.integers(3, min(ns - 1, 5) + 1))
        lab = V.random_partition(ns, n, rng)
        rec = V.record(V.equilibrium_network(ns, rng), lab)
        phi2, lab2 = rec["phi"].copy(), lab.copy()
        for Z in range(n):
            phi2, lab2 = M.remove_inner_edges(phi2, lab2, Z)
        states = []                                          # (set, lambda_c, {neighbor: p_c})
        for Z in range(n):
            S = np.zeros_like(rec["N"][Z])
            for lam, p, q in M.mixture_of_set(phi2, lab2, Z, rec["nbrs"][Z]):
                assert np.allclose(p, q, rtol=1e-8, atol=1e-10), "at equilibrium a microstate is left as it is entered"
                S += lam * np.outer(p, p)
                states.append((Z, lam, dict(zip(rec["nbrs"][Z], p))))
            assert np.allclose(S, rec["N"][Z], rtol=1e-8, atol=1e-13), "N^Z is not the sum of the terms"
        m = len(states)
        phi = np.zeros((m, m))
        for a, (Z, lam, p) in enumerate(states):
            for b, (X, lam2, p2) in enumerate(states):
                if b > a and p.get(X, 0.0) > 0 and p2.get(Z, 0.0) > 0:
                    phi[a, b] = phi[b, a] = lam * p[X] * lam2 * p2[Z] / rec["Phi"][X, Z]
        assert np.allclose(phi.sum(axis=0), [s[1] for s in states], rtol=1e-8), "visit rates of the microstates"
        assert connected(phi), "the network of the proof is not connected"
        rec3 = M.fast_record(phi * m, np.array([s[0] for s in states]))
        assert rec3["nbrs"] == rec["nbrs"] and np.allclose(rec3["Phi"], rec["Phi"], rtol=1e-8, atol=1e-13)
        assert all(np.allclose(a, b, rtol=1e-7, atol=1e-13) for a, b in zip(rec3["N"], rec["N"])), "a scattering matrix differs"
        n_states += m
    print(f"Proposition 1(a) on 200 equilibrium networks: every N^Z is a sum of terms lambda p p^T, and the network "
          f"built from these terms ({n_states} microstates) is connected, has equal fluxes on every edge and the record  ok")


def check_symmetric_matrices():
    """Proposition 2, Lemma 2 and the record of Section S3.

    A symmetric matrix with entries >= 0 and a positive diagonal gets the mixture of Lemma 2 and the network of
    Proposition 2 with B = 1.  The set has the given matrix, its neighbors are single microstates, the set exchanges
    its row sums with them, the first neighbor exchanges the flux one with every other neighbor, and a neighbor
    with the fluxes v has the scattering matrix v v^T / sum(v)."""
    rng = np.random.default_rng(V_SEED + 32)
    for _ in range(300):
        n = int(rng.integers(2, 7))
        A = np.exp(rng.normal(size=(n, n)))
        A = 0.5 * (A + A.T)
        zero = np.triu(rng.random((n, n)) < 0.3, 1)
        A[zero | zero.T] = 0.0
        terms, rest = [], A.diagonal().copy()
        for k in range(n):
            for l in range(k + 1, n):
                a = A[k, l]
                if a == 0.0:
                    continue
                g = min(0.25 * a, min(A[k, k], A[l, l]) / (4 * n))   # diagonal entry [eps (a - eps)]^(1/2) of the term
                e = 0.5 * (a - math.sqrt(a * a - 4 * g * g))          # eps
                T = np.zeros((n, n))
                T[k, k] = T[l, l] = g
                T[k, l], T[l, k] = a - e, e
                assert abs(T[k, k] * T[l, l] - T[k, l] * T[l, k]) <= 1e-12 * a * a, "the term has rank one"
                terms += [T, T.T.copy()]
                rest[k] -= 2 * g
                rest[l] -= 2 * g
        assert (rest > 0).all(), "the pairs use up a diagonal entry"
        for k in range(n):
            T = np.zeros((n, n))
            T[k, k] = rest[k]
            terms.append(T)
        assert np.allclose(sum(terms), A, rtol=1e-12, atol=0.0), "the terms do not add up to the matrix"
        m = len(terms)
        phi = np.zeros((m + n, m + n))
        for c, T in enumerate(terms):
            phi[m:, c] = T.sum(axis=1)                   # flux from the microstate of the neighbor X into c
            phi[c, m:] = T.sum(axis=0)                   # and back
        phi[m + 1:, m] = phi[m, m + 1:] = 1.0            # B = 1: the other neighbors are joined to the first one
        lab = np.concatenate([np.zeros(m, dtype=int), 1 + np.arange(n)])
        rec = M.fast_record(phi * (m + n), lab)          # equal occupation probabilities
        assert np.allclose(rec["phi"], phi, rtol=1e-9, atol=1e-13), "the fluxes are not stationary"
        assert rec["nbrs"][0] == list(range(1, n + 1))
        assert np.allclose(rec["N"][0], A, rtol=1e-9, atol=1e-13), "the set does not have the given matrix"
        r = A.sum(axis=1)
        assert np.allclose(rec["Phi"][0, 1:], r, rtol=1e-9) and np.allclose(rec["Phi"][1:, 0], r, rtol=1e-9)
        for k in range(1, n + 1):                        # the neighbors X_1 ... X_n are the sets 1 ... n
            nb = rec["nbrs"][k]
            assert nb == ([0] + list(range(2, n + 1)) if k == 1 else [0, 1])
            v = np.array([r[k - 1] if X == 0 else 1.0 for X in nb])
            assert np.allclose(rec["N"][k], np.outer(v, v) / v.sum(), rtol=1e-9, atol=1e-13), "matrix of a neighbor"
    print("Proposition 2, Lemma 2 and Section S3: 300 symmetric matrices with zero entries and two to six neighbors are "
          "scattering matrices of sets whose neighbors are single microstates, with the record in closed form  ok")


def check_bounds_of_single_sets():
    """Section S4.  The symmetric example: fluxes one and transmission rates t give zero for t <= 1/2 and
    8 beta artanh(beta) with beta = (2t - 1)^(1/2) for t > 1/2.  Half the sum of the bounds of single sets is at
    most sigma."""
    for t in np.linspace(0.02, 0.98, 49):
        N = np.array([[1.0 - t, t], [t, 1.0 - t]])
        beta = math.sqrt(max(2.0 * t - 1.0, 0.0))
        want = 8.0 * beta * math.atanh(beta) if t > 0.5 else 0.0
        assert close(M.bound_of_set(N), want, 1e-9), ("symmetric example", t)
    rng = np.random.default_rng(V_SEED + 11)
    n_rings, worst = 0, 0.0
    while n_rings < 400:
        if n_rings % 2 == 0:                                         # random rings with edges inside sets
            L, m = int(rng.integers(3, 7)), int(rng.integers(1, 4))
            W, lab = ring_network(L, m, rng)
        else:                                                        # two lanes, where negative determinants are frequent
            L = int(rng.integers(3, 9))
            W, lab = M.two_lanes(L, rng, rng.uniform(0.5, 3), rng.uniform(0, 1.5), math.exp(rng.uniform(math.log(0.05), 0.0)))
        rec = V.record(W, lab)
        if M.A.ring_order(rec) is None:
            continue
        n_rings += 1
        sigma = V.truth(rec)["sigma"]
        half = 0.5 * sum(M.bound_of_set(N) for N in rec["N"])
        assert half <= sigma * (1 + 1e-9), "half the sum of the bounds of single sets exceeds sigma"
        worst = max(worst, half / sigma)
    print(f"Section S4: the symmetric example gives 8 beta artanh(beta); half the sum of the bounds of single sets is at most "
          f"sigma on 400 rings of sets (largest share {worst:.3f})  ok")


def check_reference_of_a_set():
    """Lemma 3 and the excess force: N - N0 = (det N / nu) [[1, -1], [-1, 1]] for the reference N0, the reference
    has the transmission force F_b + F_b', and H = ln[(1 + det/(nu t-)) / (1 + det/(nu t+))] has the sign of det."""
    rng = np.random.default_rng(V_SEED + 12)
    for _ in range(2000):
        N = rng.random((2, 2)) * 10 ** rng.uniform(-1, 1)
        nu = N.sum()
        N0 = np.outer(N.sum(axis=1), N.sum(axis=0)) / nu
        det = N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0]
        assert np.allclose(N - N0, det / nu * np.array([[1.0, -1.0], [-1.0, 1.0]]), rtol=1e-9, atol=1e-12 * nu)
        rX, tp, tm, rY = N[0, 0], N[0, 1], N[1, 0], N[1, 1]
        if tp < tm:                                              # count the current from X to Y
            rX, rY, tp, tm = rY, rX, tm, tp
        FZ = math.log(tp / tm)
        Fb = math.log((rX + tp) / (rX + tm)) + math.log((tp + rY) / (tm + rY))      # F_b + F_b'
        H = FZ - Fb
        assert close(H, math.log((1 + det / (nu * tm)) / (1 + det / (nu * tp))), 1e-9), "closed form of the excess force"
        assert close(Fb, abs(math.log(N0[0, 1] / N0[1, 0])), 1e-9), "the reference has the transmission force F_b + F_b'"
        if abs(det) > 1e-9 * nu * nu and tp - tm > 1e-9 * nu:
            assert (H > 0) == (det > 0), "the excess force has the sign of the determinant"
    print("Lemma 3 on 2000 matrices: N - N0 = (det N / nu) [[1,-1],[-1,1]]; the excess force in closed form, "
          "with the sign of det N  ok")


# ---- Lemma 4 and Proposition 3 ----
def microstates_of_proposition_3(N, nb):
    """Microstates that the proof of Proposition 3 gives a set, as dicts {neighbor: (flux in from it, flux out to it)}."""
    if len(nb) == 1:
        return [{nb[0]: (N[0, 0], N[0, 0])}]
    assert len(nb) == 2
    rX, rY, tp, tm = N[0, 0], N[1, 1], N[0, 1], N[1, 0]
    det, JZ, AZ = rX * rY - tp * tm, tp - tm, tp + tm
    mats = []
    if det < -1e-10 * (rX * rY + tp * tm):       # a determinant of rounding size counts as zero
        Jeff = math.sqrt(JZ * JZ - 4.0 * det)
        for s in (1.0, -1.0):                    # the two matrices of Eq. (9)
            w = 0.5 * (1.0 + s * JZ / Jeff)
            mats.append(w * np.array([[rX, 0.5 * (AZ + s * Jeff)], [0.5 * (AZ - s * Jeff), rY]]))
    else:
        assert abs(JZ) <= 1e-12 * AZ, "a set with det >= 0 is used on a path only"
        t = 0.5 * AZ
        mats.append(np.array([[rX, t], [t, t * t / rX]]))
        rest = rY - t * t / rX
        if rest > 1e-14 * rY:
            mats.append(np.array([[0.0, 0.0], [0.0, rest]]))
    out = []
    for Mx in mats:
        assert (Mx >= -1e-15).all()
        lam = Mx.sum()
        assert np.allclose(Mx, np.outer(Mx.sum(axis=1), Mx.sum(axis=0)) / lam, rtol=1e-10, atol=1e-14), "rank one"
        out.append({X: (Mx[k, :].sum(), Mx[:, k].sum()) for k, X in enumerate(nb)
                    if Mx[k, :].sum() > 0 or Mx[:, k].sum() > 0})
    assert np.allclose(sum(mats), N, rtol=1e-10, atol=1e-14)
    return out


def network_of_proposition_3(rec, eps, theta2):
    """Network of the proof of Proposition 3: the microstates above, and every boundary filled as in Lemma 4, the
    fraction 1 - eps of every contact with the biases +-theta_b and the fraction eps with the biases +-theta2.
    Returns the fluxes, the labels and the upper bound of the proof on the entropy production."""
    n, Phi = rec["n"], rec["Phi"]
    states = [(Z, c) for Z in range(n) for c in microstates_of_proposition_3(rec["N"][Z], rec["nbrs"][Z])]
    phi = np.zeros((len(states), len(states)))
    upper = 0.0
    for X in range(n):
        for Y in range(X + 1, n):
            if Phi[X, Y] <= 0:
                continue
            Ab, Jb = Phi[X, Y] + Phi[Y, X], Phi[X, Y] - Phi[Y, X]
            Jeff = math.sqrt(Jb * Jb + 4.0 * max(0.0, -delta(rec, X, Y), -delta(rec, Y, X)))
            theta = Jeff / Ab
            if theta < 1e-4:                      # rounding: a boundary without effective current, all contacts unbiased
                theta, Jb, Jeff = 0.0, 0.0, 0.0
            assert theta < theta2 < 1
            # contacts as (microstate, flux from X to Y, flux from Y to X)
            left = [(i, c[Y][1], c[Y][0]) for i, (S, c) in enumerate(states) if S == X and Y in c]
            right = [(k, c[X][0], c[X][1]) for k, (S, c) in enumerate(states) if S == Y and X in c]
            for side in (left, right):
                assert abs(sum(f for _, f, _ in side) - Phi[X, Y]) <= 1e-10 * Ab
                assert abs(sum(g for _, _, g in side) - Phi[Y, X]) <= 1e-10 * Ab
            for frac, th in ((1.0 - eps, theta), (eps, theta2)):
                if th == 0.0:                     # edges without current
                    for i, f, g in left:
                        assert abs(f - g) <= 1e-9 * (f + g), (f, g)
                        for k, f2, g2 in right:
                            assert abs(f2 - g2) <= 1e-9 * (f2 + g2)
                            a = frac * (f + g) * (f2 + g2) / Ab
                            phi[i, k] += 0.5 * a
                            phi[k, i] += 0.5 * a
                    continue
                for s in (1.0, -1.0):
                    Ms = frac * 0.5 * (Ab + s * Jb / th)
                    if Ms <= 1e-15 * Ab:
                        continue
                    for i, f, g in left:
                        beta = (f - g) / (f + g)
                        assert abs(beta) <= th * (1 + 1e-9), (beta, th)
                        mi = frac * 0.5 * (f + g) * (1.0 + s * beta / th)
                        for k, f2, g2 in right:
                            beta2 = (f2 - g2) / (f2 + g2)
                            assert abs(beta2) <= th * (1 + 1e-9), (beta2, th)
                            a = mi * frac * 0.5 * (f2 + g2) * (1.0 + s * beta2 / th) / Ms
                            phi[i, k] += 0.5 * a * (1.0 + s * th)
                            phi[k, i] += 0.5 * a * (1.0 - s * th)
            upper += (1.0 - eps) * Psi(Jeff, Ab) + eps * Psi(theta2 * Ab, Ab)
    return phi, np.array([S for S, _ in states]), upper


def largest_effective_bias(rec):
    """Largest Jeff_b / A_b over the boundaries."""
    Phi, n = rec["Phi"], rec["n"]
    best = 0.0
    for X in range(n):
        for Y in range(X + 1, n):
            if Phi[X, Y] > 0:
                Jb, Ab = Phi[X, Y] - Phi[Y, X], Phi[X, Y] + Phi[Y, X]
                best = max(best, math.sqrt(Jb * Jb + 4.0 * max(0.0, -delta(rec, X, Y), -delta(rec, Y, X))) / Ab)
    return best


def proposition_3_on(rec, eps=1e-3):
    """Build the network of Proposition 3 and check that it is balanced and connected, has the record, and that
    its entropy production lies between Eq. (5) and the upper bound of the proof.  Returns (Eq. (5), its sigma)."""
    bound = M.apparent_and_bound(rec)[1]
    theta2 = 0.5 * (1.0 + largest_effective_bias(rec))
    phi, lab, upper = network_of_proposition_3(rec, eps, theta2)
    assert np.allclose(phi.sum(axis=0), phi.sum(axis=1), rtol=1e-10, atol=1e-13), "not balanced"
    assert connected(phi), "not connected"
    rec2 = M.fast_record(phi * phi.shape[0], lab)
    assert rec2["nbrs"] == rec["nbrs"]
    assert np.allclose(rec2["Phi"], rec["Phi"], rtol=1e-8, atol=1e-12), "fluxes between sets differ"
    for N1, N2 in zip(rec["N"], rec2["N"]):
        assert np.allclose(N1, N2, rtol=1e-8, atol=1e-12), "a scattering matrix differs"
    sig = M.entropy_production(phi)
    assert sig >= bound * (1 - 1e-9) - 1e-13, (sig, bound)
    assert sig <= upper * (1 + 1e-9) + 1e-13, (sig, upper)
    return bound, sig


def random_path(rng):
    """Random connected network whose sets form a path of 3 to 6 sets with 1 to 3 microstates each."""
    m = int(rng.integers(3, 7))
    lab = np.repeat(np.arange(m), rng.integers(1, 4, size=m))
    n = len(lab)
    while True:
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d = lab[j] - lab[i]
                if (d == 0 and rng.random() < 0.8) or (d == 1 and rng.random() < 0.7):
                    W[i, j], W[j, i] = math.exp(rng.normal()), math.exp(rng.normal())
        if all(W[np.ix_(lab == k, lab == k + 1)].sum() > 0 for k in range(m - 1)) and connected(W):
            return W, lab


def check_paths_and_rings():
    """Lemma 4 and Proposition 3: on a path of sets, and on a ring of sets with every determinant negative, the
    network of the proof has the record, and its entropy production tends to Eq. (5) as eps -> 0."""
    rng = np.random.default_rng(20261207)
    n_neg, n_pos, worst = 0, 0, 0.0
    for _ in range(400):
        W, lab = random_path(rng)
        rec = M.fast_record(W, lab)
        bound, sig = proposition_3_on(rec)
        worst = max(worst, (sig - bound) / max(M.entropy_production(rec["phi"]), 1e-300))
        for N in rec["N"]:
            if N.shape == (2, 2):
                d = N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0]
                n_neg += d < 0
                n_pos += d >= 0
    n_ring, tried, worst_ring = 0, 0, 0.0
    while n_ring < 300:
        tried += 1
        L = int(rng.integers(3, 8))
        W, pos = M.two_lanes(L, rng, rng.uniform(0.5, 3), rng.uniform(0, 1.5), math.exp(rng.uniform(math.log(0.05), 0.0)))
        rec = M.fast_record(W, pos)
        if not all(N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0] < -1e-10 * (N[0, 0] * N[1, 1] + N[0, 1] * N[1, 0]) for N in rec["N"]):
            continue
        bound, sig = proposition_3_on(rec)
        worst_ring = max(worst_ring, (sig - bound) / M.entropy_production(rec["phi"]))
        n_ring += 1
    gaps = []
    for eps in (1e-1, 1e-2, 1e-3):                           # the excess over Eq. (5) falls in proportion to eps
        bound, sig = proposition_3_on(rec, eps=eps)
        gaps.append((sig - bound) / bound)
    assert gaps[0] > 5 * gaps[1] > 25 * gaps[2] > 0, gaps
    print(f"Proposition 3: 400 random paths of 3 to 6 sets ({n_neg} sets with det < 0, {n_pos} with det >= 0) and 300 rings "
          f"of 3 to 7 sets with every determinant negative (of {tried} drawn): the network of the proof is connected and "
          f"has the record; at eps = 1e-3 its entropy production exceeds Eq. (5) by at most {worst:.1e} of sigma on the "
          f"paths and {worst_ring:.1e} on the rings, and the excess falls in proportion to eps  ok")


# ---- Proposition 4 and Lemma 9 ----
def cycle_of_proposition_4(rec, mu):
    """Parameters of the driven cycle of the proof of Proposition 4 for a ring of sets without negative
    determinants: the order of the sets along the net current J, the activities a_i of the cycle edges across the
    boundaries, the remainders d_i, and the affinity sum_i [f_i + h_i(mu)] of the cycle.  The code works with half
    the forces of the Supplement: alpha = F_i / 2, gamma = F_Z / 2, h = H_i / 2, u = f_i / 2, v = h_i(mu) / 2, and
    tau is half the tau_i of the Supplement."""
    from scipy.optimize import linprog
    order = M.A.ring_order(rec)
    L, Phi = rec["n"], rec["Phi"]
    if Phi[order[0], order[1]] < Phi[order[1], order[0]]:
        order = [order[0]] + order[:0:-1]                    # run the ring along the net current
    J = Phi[order[0], order[1]] - Phi[order[1], order[0]]
    A = [Phi[order[i], order[(i + 1) % L]] + Phi[order[(i + 1) % L], order[i]] for i in range(L)]
    alpha = [math.atanh(J / a) for a in A]                   # half-forces of the boundaries
    gamma = []                                               # half-forces of the transmissions
    for i in range(L):
        nb, N = rec["nbrs"][order[i]], rec["N"][order[i]]
        x, y = nb.index(order[i - 1]), nb.index(order[(i + 1) % L])
        gamma.append(math.atanh(J / (N[x, y] + N[y, x])))
    h = [max(gamma[i] - alpha[i - 1] - alpha[i], 0.0) for i in range(L)]
    A_ub = np.zeros((L, L))
    for i in range(L):
        A_ub[i, i - 1] = A_ub[i, i] = 1.0                    # tau_{i-1} + tau_i <= h_i
    res = linprog(-np.ones(L), A_ub=A_ub, b_ub=np.array(h), bounds=[(0, None)] * L, method="highs")
    assert res.success
    tau = np.clip(res.x, 0.0, None)
    u = [alpha[i] + tau[i] for i in range(L)]
    a = [J / math.tanh(u[i]) for i in range(L)]
    d = [A[i] - a[i] if A[i] - a[i] > 1e-12 * A[i] else 0.0 for i in range(L)]
    rho = [mu * d[i] / (2 * mu + d[i]) for i in range(L)]
    v = [gamma[i] - u[i - 1] - math.atanh(J / (a[i] + 2 * rho[i])) for i in range(L)]
    assert min(v) > -1e-10, v
    v = [x if x > 1e-12 else 0.0 for x in v]
    return dict(order=order, J=J, a=a, d=d, v=v, affinity=2.0 * (sum(u) + sum(v)))


def network_of_proposition_4(rec, mu):
    """Network of the proof of Proposition 4: one driven cycle through an in-port and an out-port of every set
    (one microstate if v_i = 0), and side branches that hang on the cycle by edges with the flux mu.
    Returns the fluxes, the labels and the parameters of the cycle."""
    c = cycle_of_proposition_4(rec, mu)
    order, J, a, d, v = c["order"], c["J"], c["a"], c["d"], c["v"]
    L = len(order)
    lab, inp, out = [], [], []
    for i in range(L):
        inp.append(len(lab))
        lab.append(order[i])
        if v[i] > 0:
            out.append(len(lab))
            lab.append(order[i])
        else:
            out.append(inp[i])
    branch = {}
    for i in range(L):
        if d[i] > 0:
            branch[i] = (len(lab), len(lab) + 1)             # c_i in Z_i and c'_i in Z_{i+1}
            lab += [order[i], order[(i + 1) % L]]
    phi = np.zeros((len(lab), len(lab)))
    for i in range(L):
        nxt = inp[(i + 1) % L]
        phi[out[i], nxt], phi[nxt, out[i]] = 0.5 * (a[i] + J), 0.5 * (a[i] - J)
        if v[i] > 0:
            act = J / math.tanh(v[i])
            phi[inp[i], out[i]], phi[out[i], inp[i]] = 0.5 * (act + J), 0.5 * (act - J)
        if i in branch:
            ci, cn = branch[i]
            phi[out[i], ci] = phi[ci, out[i]] = mu
            phi[ci, cn] = phi[cn, ci] = 0.5 * d[i]
    return phi, np.array(lab), c


def check_attainability():
    """Proposition 4 and Lemma 9: on a ring of sets without negative determinants, the network of the proof has
    the observed fluxes and scattering matrices for every mu, its only cycle has the affinity
    A_max = sum_i [f_i + h_i(mu)], its entropy production is J A_max, and A_max falls to F as mu -> 0."""
    rng = np.random.default_rng(V_SEED + 41)
    n_done = n_pos = tried = 0
    worst = 0.0
    while n_done < 200:
        tried += 1
        L, m = int(rng.integers(3, 7)), int(rng.integers(1, 4))
        W, lab = ring_network(L, m, rng)
        rec = M.fast_record(W, lab)
        if M.A.ring_order(rec) is None:
            continue
        apparent, F, J = M.ring_affinity_bounds(rec)
        if J < 0.05 * rec["Phi"].sum() / L:                  # weakly driven rings are left out: their cycle edges
            continue                                         # inside sets have fluxes too large for this test
        dets = [N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0] for N in rec["N"]]
        if min(dt / N.sum() ** 2 for dt, N in zip(dets, rec["N"])) < -1e-12:
            continue
        affs = []
        for mu in (J, 0.1 * J, 0.01 * J):
            phi, lab2, c = network_of_proposition_4(rec, mu)
            aff = c["affinity"]
            assert close(c["J"], J, 1e-12)
            assert np.allclose(phi.sum(axis=0), phi.sum(axis=1), rtol=1e-10, atol=1e-13), "not balanced"
            assert connected(phi), "not connected"
            rec2 = M.fast_record(phi * phi.shape[0], lab2)
            assert rec2["nbrs"] == rec["nbrs"]
            assert np.allclose(rec2["Phi"], rec["Phi"], rtol=1e-8, atol=1e-12), "fluxes between sets differ"
            for N1, N2 in zip(rec["N"], rec2["N"]):
                assert np.allclose(N1, N2, rtol=1e-7, atol=1e-12 * N1.sum()), "a scattering matrix differs"
            assert close(M.entropy_production(phi), J * aff, 1e-8), "sigma = J A_max"
            assert close(M.max_affinity_per_winding(rec2), aff, 1e-8), "the driven cycle is the only cycle"
            affs.append(aff)
        limit = cycle_of_proposition_4(rec, 1e-9 * J)["affinity"]
        assert affs[0] >= affs[1] * (1 - 1e-12) and affs[1] >= affs[2] * (1 - 1e-12) and affs[2] >= limit * (1 - 1e-12)
        assert limit >= F * (1 - 1e-9) and limit <= F * (1 + 1e-7), "the affinity of the cycle does not tend to F"
        worst = max(worst, affs[2] / F - 1.0)
        n_pos += sum(dt > 1e-12 * N.sum() ** 2 for dt, N in zip(dets, rec["N"]))
        n_done += 1
    print(f"Proposition 4 and Lemma 9: 200 rings of sets without negative determinants (of {tried} drawn, {n_pos} sets "
          f"with det > 0): the cycle with side branches has the record and sigma = J A_max at mu = J, J/10 and J/100; "
          f"A_max falls with mu, exceeds F by at most {worst:.1e} of F at mu = J/100, and equals F in the limit  ok")


if __name__ == "__main__":
    check_appendix_a()
    check_eq5()
    check_reflections_limit_the_boundary()
    check_delta_and_equilibrium()
    check_two_neighbors()
    check_two_neighbor_sets_on_rings()
    check_eq8()
    check_identical_sets()
    check_circuit()
    check_fig2()
    check_fig4_tools()
    check_psi()
    check_equilibrium_construction()
    check_symmetric_matrices()
    check_bounds_of_single_sets()
    check_reference_of_a_set()
    check_paths_and_rings()
    check_attainability()
    check_fig4_numbers()
    print("all checks passed")
