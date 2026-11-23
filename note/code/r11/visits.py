"""Visit statistics and count-based entropy-production bounds for an arbitrary partition.

Everything is exact linear algebra on an explicit Markov jump process (no sampling).

Conventions (note: ROW convention, unlike the older project code)
    W[i, j]   rate of the jump i -> j            (W[i, i] is ignored)
    phi[i, j] stationary flux pi_i W[i, j] of the jump i -> j
    lab[i]    label (0 .. n-1) of the set that contains microstate i
    Phi[X, Y] rate of label jumps X -> Y          (one-step record)
    N[Z]      visit table of set Z: N[Z][x, y] = rate of visits to Z that enter from the
              x-th neighbour of Z and leave to its y-th neighbour (two-step record)

The quantities returned by `truth` need the microscopic network; everything in `bounds`
is a function of the record (Phi, N) only.
"""
import itertools
import math

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------------- basics
def generator(W):
    Q = np.array(W, dtype=float)
    np.fill_diagonal(Q, 0.0)
    Q[np.diag_indices_from(Q)] = -Q.sum(axis=1)
    return Q


def stationary(W):
    Q = generator(W)
    n = Q.shape[0]
    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


def fluxes(W):
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    pi = stationary(W)
    return pi, pi[:, None] * W


def logmean(x, y):
    if x <= 0.0 or y <= 0.0:
        return 0.0
    if abs(x - y) <= 1e-12 * max(x, y):
        return 0.5 * (x + y)
    return (x - y) / (math.log(x) - math.log(y))


def ep_pair(x, y):
    """Entropy production (x - y) log(x / y) of one edge with one-way fluxes x, y."""
    if x <= 0.0 and y <= 0.0:
        return 0.0
    if x <= 0.0 or y <= 0.0:
        return math.inf
    return (x - y) * math.log(x / y)


def force_cost(D, K):
    """2 D artanh(D / K): least dissipation of traffic K that carries a directional demand D."""
    if D <= 0.0:
        return 0.0
    if D >= K:
        return math.inf
    return 2.0 * D * math.atanh(D / K)


def edge_list(phi):
    n = phi.shape[0]
    return [(i, j) for i in range(n) for j in range(i + 1, n) if phi[i, j] > 0 or phi[j, i] > 0]


def epr(phi):
    return sum(ep_pair(phi[i, j], phi[j, i]) for i, j in edge_list(phi))


# ---------------------------------------------------------------------------------- the record
def record(W, lab):
    """One-step and two-step label statistics (exact)."""
    W = np.array(W, dtype=float)
    np.fill_diagonal(W, 0.0)
    lab = np.asarray(lab)
    n = int(lab.max()) + 1
    pi, phi = fluxes(W)
    Q = generator(W)
    idx = [np.where(lab == X)[0] for X in range(n)]
    Phi = np.zeros((n, n))
    for X in range(n):
        for Y in range(n):
            if X != Y:
                Phi[X, Y] = phi[np.ix_(idx[X], idx[Y])].sum()
    nbrs, N = [], []
    for Z in range(n):
        nb = [X for X in range(n) if X != Z and (Phi[X, Z] > 0 or Phi[Z, X] > 0)]
        iz = idx[Z]
        out_rate = np.stack([W[np.ix_(iz, idx[Y])].sum(axis=1) for Y in nb], axis=1)
        H = np.linalg.solve(-Q[np.ix_(iz, iz)], out_rate)          # H[c, y] = P(exit to y | at c)
        Ein = np.stack([phi[np.ix_(idx[X], iz)].sum(axis=0) for X in nb], axis=0)
        nbrs.append(nb)
        N.append(Ein @ H)
    return dict(n=n, Phi=Phi, nbrs=nbrs, N=N, lab=lab, idx=idx, pi=pi, phi=phi, W=W)


def coarsen_labels(lab, groups):
    """Merge labels: groups is a list of lists of old labels; returns the new label vector."""
    lab = np.asarray(lab)
    new = np.empty_like(lab)
    for g, members in enumerate(groups):
        for m in members:
            new[lab == m] = g
    return new


# ---------------------------------------------------------------------------------- microscopic truth
def truth(rec):
    """Microscopic quantities used to test the lemmas (not available to the observer)."""
    phi, lab, n = rec["phi"], rec["lab"], rec["n"]
    sig_b = np.zeros((n, n))        # entropy production of the boundary {X, Y} (symmetric)
    over_b = np.zeros((n, n))       # boundary overlap b_XY = 2 sum sqrt(phi_ij phi_ji)
    sig_in = np.zeros(n)            # entropy production of the edges inside a set
    loss = np.zeros(n)              # internal overlap loss r_Z
    for i, j in edge_list(phi):
        x, y = phi[i, j], phi[j, i]
        s = ep_pair(x, y)
        X, Y = lab[i], lab[j]
        if X == Y:
            sig_in[X] += s
            loss[X] += x + y - 2.0 * math.sqrt(x * y)
        else:
            sig_b[X, Y] += s
            sig_b[Y, X] += s
            over_b[X, Y] += 2.0 * math.sqrt(x * y)
            over_b[Y, X] += 2.0 * math.sqrt(x * y)
    sigma = sig_in.sum() + sig_b.sum() / 2.0
    E = sig_in + sig_b.sum(axis=1)  # all edges that touch the set
    return dict(sigma=sigma, sig_b=sig_b, sig_in=sig_in, loss=loss, over_b=over_b, E=E)


# ---------------------------------------------------------------------------------- local bounds
def sigma_one_step(rec):
    Phi, n = rec["Phi"], rec["n"]
    return sum(ep_pair(Phi[X, Y], Phi[Y, X]) for X in range(n) for Y in range(X + 1, n))


def passage_cost(N):
    """A(N) = sum_{x<y} (N_xy - N_yx) log(N_xy / N_yx): cost of the passage currents of one set."""
    d = N.shape[0]
    return sum(ep_pair(N[x, y], N[y, x]) for x in range(d) for y in range(x + 1, d))


def pairwise_cost(N):
    """P(N) = sum_{x<y} C(D_xy, K_xy) with D_xy^2 = max(J_xy^2, K_xy^2 - 4 N_xx N_yy).

    Lower bound on the visit cost for any number of doors (exact for two doors): for every pair of
    doors the crossings x->y, y->x are compared with the returns at x and at y.
    """
    d = N.shape[0]
    tot = 0.0
    for x in range(d):
        for y in range(x + 1, d):
            K = N[x, y] + N[y, x]
            if K <= 0.0:
                continue
            J = N[x, y] - N[y, x]
            D2 = max(J * J, K * K - 4.0 * N[x, x] * N[y, y])
            tot += force_cost(math.sqrt(D2), K)
    return tot


def feature_certificate(N):
    """Lower bound -4 x^T N x / max|x|^2 on the visit cost, for the least eigenvector x of sym(N)."""
    S = 0.5 * (N + N.T)
    w, U = np.linalg.eigh(S)
    if w[0] >= 0.0:
        return 0.0
    x = U[:, 0]
    return -4.0 * float(x @ S @ x) / float(np.max(np.abs(x)) ** 2)


def local_floor(N):
    """Best closed-form lower bound on the visit cost used in this report."""
    return max(pairwise_cost(N), feature_certificate(N))


def return_deficit(N):
    """Lower bound 8 nu (1 - sum_X sqrt(N_XX / nu)) on the visit cost; it uses only the return rates."""
    nu = float(N.sum())
    if nu <= 0.0:
        return 0.0
    return max(0.0, 8.0 * nu * (1.0 - float(np.sqrt(np.clip(np.diag(N), 0.0, None) / nu).sum())))


def marginal_cost(N):
    """nu * Jeffreys(entry || exit): what the one-step record assigns to the set."""
    a, b = N.sum(axis=1), N.sum(axis=0)             # entry and exit fluxes per neighbour
    return sum(ep_pair(a[x], b[x]) for x in range(len(a)))


def doors(rec):
    """Door statistics of every ordered pair (Z | X).

    Returns a dict keyed by (Z, X) with traffic K, net current J (Z -> X), return rate R,
    door covariance kappa, directional demand D, its cost F = 2 D artanh(D / K), and the
    tangent slope gamma that multiplies the internal overlap loss of Z in the proof.
    """
    out = {}
    Phi = rec["Phi"]
    for Z in range(rec["n"]):
        nb, N = rec["nbrs"][Z], rec["N"][Z]
        nu = N.sum()
        for x, X in enumerate(nb):
            K = Phi[Z, X] + Phi[X, Z]
            J = Phi[Z, X] - Phi[X, Z]
            R = N[x, x]
            a, b = Phi[X, Z] / nu, Phi[Z, X] / nu
            kappa = R / nu - a * b
            D2 = max(J * J, K * K - 4.0 * R * nu)
            D = math.sqrt(max(D2, 0.0))
            active = (K * K - 4.0 * R * nu) > J * J * (1 + 1e-12) + 1e-300
            F = force_cost(D, K)
            if active and D > 0:
                gamma = 4.0 * R * (math.atanh(D / K) / D + K / (K * K - D * D))
            else:
                gamma = 0.0
            out[(Z, X)] = dict(K=K, J=J, R=R, nu=nu, kappa=kappa, D=D, F=F, gamma=gamma, active=active)
    return out


def sigma_door(rec, dr=None):
    """Shared-boundary ('door') bound: every boundary pays for the larger demand of its two sides."""
    dr = doors(rec) if dr is None else dr
    n = rec["n"]
    total, per = 0.0, {}
    for X in range(n):
        for Y in range(X + 1, n):
            if (X, Y) in dr:
                D = max(dr[(X, Y)]["D"], dr[(Y, X)]["D"])
                K = dr[(X, Y)]["K"]
                per[(X, Y)] = dict(D=D, K=K, F=force_cost(D, K), J=dr[(X, Y)]["J"],
                                   DX=dr[(X, Y)]["D"], DY=dr[(Y, X)]["D"])
                total += per[(X, Y)]["F"]
    return total, per


def local_two_doors(N):
    """Exact least cost of a 2 x 2 visit table: 2 D artanh(D / K_i), D^2 = max(J^2, J^2 - 4 det N)."""
    Ki = N[0, 1] + N[1, 0]
    J = N[0, 1] - N[1, 0]
    D = math.sqrt(max(J * J, J * J - 4.0 * (N[0, 0] * N[1, 1] - N[0, 1] * N[1, 0])))
    return force_cost(D, Ki)


def local_closed(rec, Z, dr=None):
    """Closed-form lower bound on E_Z: max(pairwise cost, feature certificate, sum of the door demands of Z)."""
    dr = doors(rec) if dr is None else dr
    doorsum = sum(dr[(Z, X)]["F"] for X in rec["nbrs"][Z])
    return max(local_floor(rec["N"][Z]), doorsum)


def sigma_half(rec):
    """Half-sum of the passage costs (= half the three-letter Kullback-Leibler rate)."""
    return 0.5 * sum(passage_cost(N) for N in rec["N"])


def sigma_alloc_gamma(rec, dr=None, return_solution=False):
    """Older, weaker form kept for comparison.  Allocation bound: least total dissipation compatible with every closed-form constraint.

    Variables: s_b (boundary), t_Z (inside Z), rho_Z (internal overlap loss).
        s_b >= one-step cost of b
        s_b + gamma_{Z|X} rho_Z >= F_{Z|X}          for both doors of b
        t_Z >= 4 rho_Z
        sum_{b touching Z} s_b + t_Z >= A(N_Z)
    """
    dr = doors(rec) if dr is None else dr
    n, Phi = rec["n"], rec["Phi"]
    bnd = [(X, Y) for X in range(n) for Y in range(X + 1, n) if (X, Y) in dr]
    nb_, nv = len(bnd), len(bnd) + 2 * n
    bi = {b: k for k, b in enumerate(bnd)}
    A_ub, b_ub = [], []
    lo = np.zeros(nv)
    for b in bnd:
        lo[bi[b]] = ep_pair(Phi[b[0], b[1]], Phi[b[1], b[0]])
    for (Z, X), d in dr.items():
        if d["active"]:
            row = np.zeros(nv)
            row[bi[(min(Z, X), max(Z, X))]] = -1.0
            row[nb_ + n + Z] = -d["gamma"]
            A_ub.append(row)
            b_ub.append(-d["F"])
    for Z in range(n):
        row = np.zeros(nv)
        row[nb_ + Z] = -1.0
        row[nb_ + n + Z] = 4.0
        A_ub.append(row)
        b_ub.append(0.0)
        row = np.zeros(nv)
        for X in rec["nbrs"][Z]:
            row[bi[(min(Z, X), max(Z, X))]] = -1.0
        row[nb_ + Z] = -1.0
        A_ub.append(row)
        b_ub.append(-passage_cost(rec["N"][Z]))
    c = np.concatenate([np.ones(nb_ + n), np.zeros(n)])
    res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                  bounds=[(lo[k], None) for k in range(nv)], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    if return_solution:
        return res.fun, dict(bnd=bnd, s=res.x[:nb_], t=res.x[nb_:nb_ + n], rho=res.x[nb_ + n:])
    return res.fun


def sigma_two(rec, dr=None, return_solution=False, floors=None):
    """Two-step certified entropy production: the covering linear program

        minimize sum_b s_b   subject to   s_b >= C(D_b, K_b)        (door floor of every boundary)
                                           sum_{b touching Z} s_b >= floor_Z   (visit cost of every set)

    Valid because the star reduction removes all internal edges without changing the record or raising
    sigma; in the reduced network s_b is the dissipation of boundary b.  floor_Z = local_floor(N_Z).
    """
    dr = doors(rec) if dr is None else dr
    n = rec["n"]
    sd, per = sigma_door(rec, dr)
    bnd = sorted(per)
    bi = {b: k for k, b in enumerate(bnd)}
    lo = np.array([per[b]["F"] for b in bnd])
    fl = [local_floor(N) for N in rec["N"]] if floors is None else floors
    A_ub, b_ub = [], []
    for Z in range(n):
        row = np.zeros(len(bnd))
        for X in rec["nbrs"][Z]:
            row[bi[(min(Z, X), max(Z, X))]] = -1.0
        if -row @ lo < fl[Z]:
            A_ub.append(row)
            b_ub.append(-fl[Z])
    if not A_ub:
        val, x = float(lo.sum()), lo
    else:
        res = linprog(np.ones(len(bnd)), A_ub=np.array(A_ub), b_ub=np.array(b_ub),
                      bounds=[(lo[k], None) for k in range(len(bnd))], method="highs")
        if not res.success:
            raise RuntimeError(res.message)
        val, x = float(res.fun), res.x
    if return_solution:
        return val, dict(bnd=bnd, s=x, floor=lo, set_floor=fl)
    return val


sigma_alloc = sigma_two        # backward-compatible name


# ---------------------------------------------------------------------------------- circulation
def circulation(rec):
    """Split sigma into the part carried by the coarse currents and the routing part.

    Edge force f_e = log(phi_ij / phi_ji), conductance l_e = logmean, sigma = sum l_e f_e^2.
    sigma_circ is the squared l-norm of the projection of f on (coarse emf patterns + gradients).
    """
    phi, lab, n = rec["phi"], rec["lab"], rec["n"]
    edges = edge_list(phi)
    m, ns = len(edges), phi.shape[0]
    bnd = sorted({(min(lab[i], lab[j]), max(lab[i], lab[j])) for i, j in edges if lab[i] != lab[j]})
    bi = {b: k for k, b in enumerate(bnd)}
    f = np.zeros(m)
    ell = np.zeros(m)
    Dm = np.zeros((m, len(bnd)))
    Gr = np.zeros((m, ns))
    for e, (i, j) in enumerate(edges):
        x, y = phi[i, j], phi[j, i]
        f[e] = math.log(x / y)
        ell[e] = logmean(x, y)
        Gr[e, j], Gr[e, i] = 1.0, -1.0
        if lab[i] != lab[j]:
            b = (min(lab[i], lab[j]), max(lab[i], lab[j]))
            Dm[e, bi[b]] = 1.0 if lab[i] < lab[j] else -1.0
    w = np.sqrt(ell)
    A = np.hstack([Dm, Gr]) * w[:, None]
    coef, *_ = np.linalg.lstsq(A, f * w, rcond=None)
    resid = f * w - A @ coef
    sigma = float(np.sum(ell * f * f))
    route = float(resid @ resid)
    return dict(sigma=sigma, circ=sigma - route, route=route,
                beta1=len(bnd) - n + 1, edges=edges, resid_edge=resid ** 2)


# ---------------------------------------------------------------------------------- equilibrium test
def table_is_equilibrium(N, tol=1e-9):
    """Necessary and (for at most four doors) sufficient: symmetric and positive semidefinite."""
    scale = N.sum()
    if np.max(np.abs(N - N.T)) > tol * scale:
        return False
    return np.linalg.eigvalsh(0.5 * (N + N.T)).min() > -tol * scale


def bounds(rec):
    dr = doors(rec)
    sdoor, per = sigma_door(rec, dr)
    return dict(one=sigma_one_step(rec), half=sigma_half(rec), door=sdoor,
                pairhalf=0.5 * sum(pairwise_cost(N) for N in rec["N"]),
                two=sigma_two(rec, dr), alloc=sigma_two(rec, dr),
                alloc_gamma=sigma_alloc_gamma(rec, dr), per=per, doors=dr)


# ---------------------------------------------------------------------------------- generators of networks
def random_network(ns, rng, p_edge=0.6, spread=1.5):
    """Connected random network with log-normal rates; every edge is bidirectional."""
    while True:
        adj = np.triu(rng.random((ns, ns)) < p_edge, 1)
        adj = adj | adj.T
        reach = np.linalg.matrix_power(adj.astype(float) + np.eye(ns), ns) > 0
        if reach.all():
            break
    W = np.exp(spread * rng.standard_normal((ns, ns))) * adj
    return W


def random_partition(ns, n, rng):
    while True:
        lab = rng.integers(0, n, ns)
        if len(set(lab)) == n:
            return lab


def equilibrium_network(ns, rng, p_edge=0.6, spread=1.5):
    W = random_network(ns, rng, p_edge, spread)
    adj = W > 0
    E = spread * rng.standard_normal(ns)
    S = np.exp(spread * rng.standard_normal((ns, ns)))
    S = 0.5 * (S + S.T)
    return S * np.exp(-0.5 * (E[None, :] - E[:, None])) * adj       # w_ij e^{E_i} symmetric
