"""Numerical check of the state diagram of a set with two doors, in the notation of note 13.

Definitions (note 13, Secs. 2.3 and 3.2), for the scattering matrix N^Z = [[n_XZX, n_XZY], [n_YZX, n_YZY]]
(rows: door of entry, columns: door of exit):
    K^Z = n_XZY + n_YZX            passage traffic
    J   = n_XZY - n_YZX            net current (= passage current for two doors)
    nu_Z = sum of all entries       visit rate
    kappa_Z = det N^Z / nu_Z^2     door covariance
    D_Z^2 = max{J^2, (K^Z)^2 - 4 n_XZX n_YZY} = J^2 + 4 nu_Z^2 (-kappa_Z)_+    demand
    E(N^Z) = Psi(D_Z, K^Z),  Psi(D, K) = 2 D artanh(D/K)                         visit cost
Diagram coordinates:  x = J / K^Z,  y = 2 sqrt(n_XZX n_YZY) / K^Z;  colour E / K^Z = psi(D_Z / K^Z).
Output: state_diagram_check.txt (and the marked points, copied by hand into fig_state_diagram.tex).
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(HERE, "..")
sys.path.insert(0, os.path.abspath(CODE))
from common import V, rates_from_fluxes  # noqa: E402
import examples as EX  # noqa: E402

rng = np.random.default_rng(20261114)
out = []


def say(s=""):
    out.append(s)
    print(s)


def Psi(D, K):
    return 0.0 if D <= 0 else (math.inf if D >= K else 2 * D * math.atanh(D / K))


def quantities(N):
    rX, p, b, rY = N[0, 0], N[0, 1], N[1, 0], N[1, 1]
    K, J, nu = p + b, p - b, N.sum()
    kappa = np.linalg.det(N) / nu ** 2
    D2a = max(J ** 2, K ** 2 - 4 * rX * rY)
    D2b = J ** 2 + 4 * nu ** 2 * max(-kappa, 0.0)
    D = math.sqrt(D2a)
    x, y = J / K, 2 * math.sqrt(rX * rY) / K
    return dict(K=K, J=J, nu=nu, kappa=kappa, D=D, D2a=D2a, D2b=D2b, x=x, y=y, E=Psi(D, K),
                KX=2 * rX + K, KY=2 * rY + K)


# ------------------------------------------------------------------ 1. random matrices
say("1. Random 2x2 matrices (log-normal entries, 200000 matrices)")
M = 200000
err = dict(D=0.0, circle=0.0, kappa_rel=0.0, inside=0, outside=0, lanes_sum=0.0)
viol = dict(inside_kappa=0, inside_D=0, outside_kappa=0, outside_D=0, zero_cost_off_axis=0)
for _ in range(M):
    N = np.exp(1.2 * rng.standard_normal((2, 2)))
    q = quantities(N)
    err["D"] = max(err["D"], abs(q["D2a"] - q["D2b"]) / q["K"] ** 2)
    # identity: nu^2 kappa / K^2 = (x^2 + y^2 - 1) / 4
    err["kappa_rel"] = max(err["kappa_rel"], abs(q["nu"] ** 2 * q["kappa"] / q["K"] ** 2 - (q["x"] ** 2 + q["y"] ** 2 - 1) / 4))
    r2 = q["x"] ** 2 + q["y"] ** 2
    if r2 < 1:
        err["inside"] += 1
        viol["inside_kappa"] += q["kappa"] >= 0
        viol["inside_D"] += not (q["D"] > abs(q["J"]))
        # D/K = sqrt(1 - y^2) inside; lanes: Psi(D,K) = Psi(D,K_XZ) + Psi(D,K_ZY)  (note 13, Sec. 3.2)
        err["lanes_sum"] = max(err["lanes_sum"], abs(q["E"] - Psi(q["D"], q["KX"]) - Psi(q["D"], q["KY"])) / q["K"])
        err["circle"] = max(err["circle"], abs(q["D"] / q["K"] - math.sqrt(1 - q["y"] ** 2)))
    else:
        err["outside"] += 1
        viol["outside_kappa"] += q["kappa"] < 0
        viol["outside_D"] += abs(q["D"] - abs(q["J"])) > 1e-12 * q["K"]
        err["circle"] = max(err["circle"], abs(q["D"] / q["K"] - abs(q["x"])))
say(f"   inside the circle: {err['inside']}, outside: {err['outside']}")
say(f"   max |two forms of D_Z^2| / K^2                        = {err['D']:.1e}")
say(f"   max |nu^2 kappa/K^2 - (x^2+y^2-1)/4|                   = {err['kappa_rel']:.1e}")
say(f"   max |D_Z/K^Z - (sqrt(1-y^2) inside, |x| outside)|      = {err['circle']:.1e}")
say(f"   lanes: max |Psi(D,K^Z) - Psi(D,K_XZ) - Psi(D,K_ZY)|/K = {err['lanes_sum']:.1e}")
say(f"   violations: inside with kappa>=0: {viol['inside_kappa']}, inside with D<=|J|: {viol['inside_D']}, "
    f"outside with kappa<0: {viol['outside_kappa']}, outside with D!=|J|: {viol['outside_D']}")

# rank-one matrices lie on the circle, and points on the circle are rank one
dev = 0.0
for _ in range(20000):
    lam, p, qq = rng.exponential(), rng.random(), rng.random()
    N = lam * np.outer([p, 1 - p], [qq, 1 - qq])
    v = quantities(N)
    dev = max(dev, abs(v["x"] ** 2 + v["y"] ** 2 - 1), abs(v["kappa"]))
say(f"   rank-one matrices (one microstate): max |x^2+y^2-1|, |kappa| = {dev:.1e}")
dev = 0.0
for _ in range(20000):        # a matrix built from a point (x, y) on the circle and any split of the returns
    t = rng.uniform(0, math.pi)
    x, y = math.cos(t), math.sin(t)
    K, s = 1.0, math.exp(rng.standard_normal())
    rprod = (y * K / 2) ** 2
    N = np.array([[math.sqrt(rprod) * s, (K + x * K) / 2], [(K - x * K) / 2, math.sqrt(rprod) / s]])
    dev = max(dev, abs(np.linalg.det(N)) / N.sum() ** 2)
say(f"   matrices on the circle: max |kappa_Z| = {dev:.1e}  (circle = rank one, both directions)")

# zero cost: on a grid of the plane, E = 0 if and only if x = 0, y >= 1
xs, ys = np.linspace(-1, 1, 401), np.linspace(0, 2, 401)
zero = [(x, y) for x in xs[1:-1] for y in ys[1:] if
        (math.sqrt(max(x * x, 1 - y * y)) if x * x + y * y >= 1 else math.sqrt(1 - y * y)) == 0]
ok = all(abs(x) < 1e-12 and y >= 1 for x, y in zero)
say(f"   zero-cost grid points: {len(zero)}, all on x = 0, y >= 1: {ok}")
say()

# ------------------------------------------------------------------ 2. brute force over two-relay mixtures
say("2. Visit cost by direct minimisation over mixtures of two relays (note 13, Eq. (vcost)), 12 random matrices")


def jeffreys(p, q):
    return sum((a - b) * math.log(a / b) for a, b in zip(p, q))


def brute(N):
    best = None
    tgt = N.ravel()

    def tab(z):
        l1, l2 = math.exp(min(z[0], 50)), math.exp(min(z[1], 50))
        p1, q1, p2, q2 = np.clip(1 / (1 + np.exp(-np.clip(z[2:6], -40, 40))), 1e-15, 1 - 1e-15)
        return l1, l2, p1, q1, p2, q2, (l1 * np.outer([p1, 1 - p1], [q1, 1 - q1])
                                        + l2 * np.outer([p2, 1 - p2], [q2, 1 - q2])).ravel()

    def f(z):
        l1, l2, p1, q1, p2, q2, _ = tab(z)
        return l1 * jeffreys([p1, 1 - p1], [q1, 1 - q1]) + l2 * jeffreys([p2, 1 - p2], [q2, 1 - q2])

    cons = {"type": "eq", "fun": lambda z: tab(z)[-1] - tgt}
    for _ in range(25):
        z0 = rng.standard_normal(6)
        z0[:2] += math.log(N.sum() / 2)
        try:
            r = minimize(f, z0, constraints=[cons], method="SLSQP", options=dict(maxiter=500, ftol=1e-13))
        except (OverflowError, ValueError):
            continue
        if r.success and np.abs(tab(r.x)[-1] - tgt).max() < 1e-7 and (best is None or r.fun < best.fun):
            best = r
    l1, l2, p1, q1, p2, q2, _ = tab(best.x)
    cur = sorted([l1 * (p1 * (1 - q1) - (1 - p1) * q1), l2 * (p2 * (1 - q2) - (1 - p2) * q2)])
    return best.fun, cur


worst = 0.0
for k in range(12):
    N = np.exp(1.0 * rng.standard_normal((2, 2)))
    q = quantities(N)
    E, cur = brute(N)
    worst = max(worst, abs(E - q["E"]) / q["K"])
    reg = "lanes  " if q["kappa"] < 0 else "pockets"
    line = f"   {reg} x={q['x']:+.3f} y={q['y']:.3f}  closed form {q['E']:.6f}  minimum {E:.6f}"
    if q["kappa"] < 0:
        line += (f"  relay passage currents {cur[0]:+.4f}, {cur[1]:+.4f};"
                 f" (J-D)/2={(q['J'] - q['D']) / 2:+.4f}, (J+D)/2={(q['J'] + q['D']) / 2:+.4f}")
    say(line)
say(f"   max |closed form - minimum| / K^Z = {worst:.1e}")
say()

# ------------------------------------------------------------------ 3. marked points
say("3. Points marked in the diagram (matrices from visits.record of note 13's code, Eq. (table-formula))")


def describe(name, N):
    q = quantities(N)
    say(f"   {name:<34s} N^Z = [[{N[0,0]:.4f}, {N[0,1]:.4f}], [{N[1,0]:.4f}, {N[1,1]:.4f}]]")
    say(f"   {'':<34s} x = {q['x']:.4f}, y = {q['y']:.4f}, x^2+y^2 = {q['x']**2+q['y']**2:.4f}, "
        f"kappa_Z = {q['kappa']:+.4f}, D_Z/K^Z = {q['D']/q['K']:.4f}, E/K^Z = {q['E']/q['K']:.4f}")
    return q


def ring_cut(n, fwd=2.0, bwd=1.0, m_rest=3):
    """Uniform driven ring; Z = n consecutive microstates, X and Y the microstates before and after."""
    L = n + 2 + m_rest
    phi = np.zeros((L, L))
    for i in range(L):
        phi[i, (i + 1) % L] += fwd
        phi[(i + 1) % L, i] += bwd
    lab = np.array([0] + [1] * n + [2] + [3] * m_rest)    # X=0, Z=1, Y=2, rest=3
    rec = V.record(rates_from_fluxes(phi), lab)
    nb = rec["nbrs"][1]
    assert nb == [0, 2]
    return rec["N"][1]


def table_formula(phi, Zidx, Xidx, Yidx):
    """n_XZY = sum_c e_X(c) P_{c->Y} (note 13, Eq. table-formula), independent of visits.record."""
    lam = phi.sum(axis=1)
    P = phi / lam[:, None]
    Zi = list(Zidx)
    A = np.eye(len(Zi)) - P[np.ix_(Zi, Zi)]
    T = np.zeros((2, 2))
    for y, Yi in enumerate((Xidx, Yidx)):
        h = np.linalg.solve(A, P[np.ix_(Zi, list(Yi))].sum(axis=1))
        for x, Xi in enumerate((Xidx, Yidx)):
            T[x, y] = phi[np.ix_(list(Xi), Zi)].sum(axis=0) @ h
    return T


pts = {}
for n in (1, 2, 3):
    N = ring_cut(n)
    L = n + 5
    phi = np.zeros((L, L))
    for i in range(L):
        phi[i, (i + 1) % L] += 2.0
        phi[(i + 1) % L, i] += 1.0
    assert np.allclose(N, table_formula(phi, range(1, n + 1), [0], [n + 1]))
    pts[f"series{n}"] = describe(f"{n} microstate(s) in series, ratio 2", N)

# running example: two-lane triangle (note 13, Sec. 2.6), all partitions of the check code
W, pos = EX.lane_ring(3, 4.0, 1.0, 2.0, 1.0, w=1.0)
parts = dict(P2=np.array([0, 1, 1, 0, 1, 1]), P3=pos.copy(), P4=np.array([0, 2, 3, 1, 2, 3]), P6=np.arange(6))
for name, lab in parts.items():
    rec = V.record(W, lab)
    nd = [len(nb) for nb in rec["nbrs"]]
    say(f"   running example {name}: doors per set {nd}")
rec = V.record(W, parts["P3"])
for Z in range(3):     # door order of visits.record: neighbours by index, so Z = 0 lists Y before X
    T = rec["N"][Z] * 23
    assert np.allclose(T, [[37, 78], [32, 37]]) or np.allclose(T[::-1, ::-1], [[37, 78], [32, 37]])
pts["example"] = describe("running example, P3 (each position)", rec["N"][1])

# equilibrium set: two microstates in series, internal flux 2, door fluxes 1 (symmetric fluxes)
phi = np.zeros((6, 6))
for i, j, f in ((0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.0), (3, 4, 1.0), (4, 5, 1.0), (5, 0, 1.0)):
    phi[i, j] = phi[j, i] = f
lab = np.array([0, 1, 1, 2, 3, 3])
rec = V.record(rates_from_fluxes(phi), lab)
pts["equilibrium"] = describe("equilibrium: 2 states, inner flux 2", rec["N"][1])
say()
say("Relation to note 12: k = K^Z, r_A = n_XZX, r_B = n_YZY, D (note 12) = D_Z (note 13), "
    "local cost E = visit cost E(N^Z); identical formulas, checked above.")

with open(os.path.join(HERE, "state_diagram_check.txt"), "w") as fh:
    fh.write("\n".join(out) + "\n")
