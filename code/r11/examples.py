"""Example networks used in the report.  Row convention: W[i, j] = rate i -> j."""
import math

import numpy as np


# ---------------------------------------------------------------------------------- two-lane ring
def lane_ring(M=12, u=3.0, v=1.0, u2=None, v2=None, w=0.0):
    """Ring of M positions with two lanes.

    Outer lane (states 0..M-1): flux u clockwise, v anticlockwise.
    Inner lane (states M..2M-1): flux v2 clockwise, u2 anticlockwise (opposite bias).
    Rungs outer_k <-> inner_k: flux w in each direction.
    The stationary law is uniform, so the stationary flux of a jump is rate / (2M).
    Returns W and the position (0..M-1) of every state.
    """
    u2 = u if u2 is None else u2
    v2 = v if v2 is None else v2
    n = 2 * M
    F = np.zeros((n, n))
    for k in range(M):
        kn = (k + 1) % M
        F[k, kn] += u
        F[kn, k] += v
        F[M + k, M + kn] += v2
        F[M + kn, M + k] += u2
        if w > 0:
            F[k, M + k] += w
            F[M + k, k] += w
    pos = np.concatenate([np.arange(M), np.arange(M)])
    return F * n, pos


def sector_labels(pos, M, n):
    """n equal angular sectors of a ring with M positions (n divides M)."""
    return (np.asarray(pos) // (M // n)).astype(int)


# ---------------------------------------------------------------------------------- vortex lattice
def vortex_lattice(L=12, f=1.2, potential=0.0):
    """L x L open square lattice with a rotational (non-conservative) force field.

    Hop r -> r' has rate exp(F(mid) . (r' - r) / 2 - (U(r') - U(r)) / 2) with
    F(r) = f * (-(y - c), (x - c)) / c (solid-body rotation, curl 2 f / c per unit area) and an
    optional confining potential U = potential * |r - c|^2 / c^2.
    Returns W and integer coordinates xy[i] = (x, y).
    """
    c = (L - 1) / 2.0
    idx = lambda x, y: x * L + y
    W = np.zeros((L * L, L * L))
    U = lambda x, y: potential * ((x - c) ** 2 + (y - c) ** 2) / c ** 2
    for x in range(L):
        for y in range(L):
            for dx, dy in ((1, 0), (0, 1)):
                x2, y2 = x + dx, y + dy
                if x2 >= L or y2 >= L:
                    continue
                mx, my = x + dx / 2.0, y + dy / 2.0
                Fx, Fy = -f * (my - c) / c, f * (mx - c) / c
                work = Fx * dx + Fy * dy
                dU = U(x2, y2) - U(x, y)
                W[idx(x, y), idx(x2, y2)] = math.exp(0.5 * (work - dU))
                W[idx(x2, y2), idx(x, y)] = math.exp(-0.5 * (work - dU))
    xy = np.array([(x, y) for x in range(L) for y in range(L)])
    return W, xy


def stripe_labels(xy, L, n):
    return (xy[:, 0] // (L // n)).astype(int)


def block_labels(xy, L, b):
    nb = L // b
    return ((xy[:, 0] // b) * nb + (xy[:, 1] // b)).astype(int)


# ---------------------------------------------------------------------------------- hidden roundabout
def roundabout(kp=3.0, km=1.0, leak=1.0, d=3):
    """A driven d-cycle hidden in one set Z; every cycle state has its own reversible exit.

    States 0..d-1: cycle (set Z); states d..2d-1: the exits X_k.  Fluxes: kp, km along the
    cycle and `leak` on each exit edge (uniform stationary law).
    Returns W and labels (Z = 0, X_k = 1 + k).
    """
    n = 2 * d
    F = np.zeros((n, n))
    for k in range(d):
        kn = (k + 1) % d
        F[k, kn] += kp
        F[kn, k] += km
        F[k, d + k] += leak
        F[d + k, k] += leak
    lab = np.concatenate([np.zeros(d, dtype=int), 1 + np.arange(d)])
    return F * n, lab


# ---------------------------------------------------------------------------------- pockets (refinement)
def pockets(u=4.0, v=1.0, R=7.0):
    """Six-cycle x -> a+ -> b+ -> y -> b- -> a- -> x with reversible pockets (see ex_refinement.py)."""
    names = ["x", "y", "a+", "a-", "b+", "b-", "l1+", "l1-", "l2+", "l2-"]
    ix = {s: k for k, s in enumerate(names)}
    F = np.zeros((10, 10))
    for seq in (["x", "a+", "b+", "y"], ["y", "b-", "a-", "x"]):
        for s, t in zip(seq, seq[1:]):
            F[ix[s], ix[t]] += u
            F[ix[t], ix[s]] += v
    for s, t in (("b+", "l1+"), ("b-", "l1-"), ("a+", "l2+"), ("a-", "l2-")):
        F[ix[s], ix[t]] += R
        F[ix[t], ix[s]] += R
    fine = np.array([0, 3, 1, 1, 2, 2, 1, 1, 2, 2])
    return F * 10.0, fine, names


# ---------------------------------------------------------------------------------- five frustrated doors
def frustrated_table(c=0.6, d=5):
    """Visit table of a set with d doors on a ring: return rate 1, exit by an adjacent door at rate c."""
    N = np.eye(d)
    for k in range(d):
        N[k, (k + 1) % d] = c
        N[(k + 1) % d, k] = c
    return N


HORN = np.array([[1, -1, 1, 1, -1],
                 [-1, 1, -1, 1, 1],
                 [1, -1, 1, -1, 1],
                 [1, 1, -1, 1, -1],
                 [-1, 1, 1, -1, 1]], dtype=float)


def frustrated_network(c=0.6, d=5):
    """Network that realizes frustrated_table(c, d) with entropy production equal to its visit cost (c > 1/2).

    Set 0 holds 2 d star states, two mirror routes for each pair of adjacent doors; the d doors are
    single states (labels 1..d) connected only to set 0.  A route on the doors (k, k+1) has visit rate
    1/2 + c, entry law (1/2 + s a, 1/2 - s a) and exit law (1/2 - s a, 1/2 + s a), s = +1 or -1,
    a = sqrt((2c - 1)/(2c + 1))/2.  Returns (W, lab).
    """
    a = 0.5 * math.sqrt((2 * c - 1) / (2 * c + 1))
    lam = 0.5 + c
    ns = 3 * d
    phi = np.zeros((ns, ns))
    lab = np.zeros(ns, dtype=int)
    for k in range(d):
        lab[2 * d + k] = k + 1
    for k in range(d):
        x, y = 2 * d + k, 2 * d + (k + 1) % d
        for m, s in enumerate((+1.0, -1.0)):
            i = 2 * k + m
            phi[x, i], phi[y, i] = lam * (0.5 + s * a), lam * (0.5 - s * a)      # entry
            phi[i, x], phi[i, y] = lam * (0.5 - s * a), lam * (0.5 + s * a)      # exit
    W = phi * ns                     # equal occupations 1/ns
    return W, lab


# ---------------------------------------------------------------------------------- kinesin
def kinesin(load=0.0, kbt=4.1124):
    """Six-state kinesin network of Liepelt and Lipowsky (PRL 98, 258102, 2007) as parametrized in
    the project's PRX v2 appendix (10 uM ATP).  States 0..5 = 1..6; mechanical step 2 <-> 5.
    Row convention: W[i, j] = rate i -> j (per second)."""
    pairs = {(2, 1): 4200.0, (1, 2): 28.0, (2, 5): 1.6e6, (5, 4): 2.1e-9, (4, 5): 28.0, (5, 6): 190.0,
             (6, 5): 10.0, (6, 1): 250.0, (1, 6): 230.0, (3, 2): 10.0, (2, 3): 190.0, (3, 4): 250.0,
             (4, 3): 230.0}
    pairs[(5, 2)] = pairs[(2, 5)] * math.sqrt(pairs[(5, 4)] / pairs[(2, 1)])
    chi = {frozenset((1, 2)): 0.15, frozenset((4, 5)): 0.15, frozenset((2, 3)): 0.0015,
           frozenset((5, 6)): 0.0015, frozenset((3, 4)): 0.11, frozenset((1, 6)): 0.11}
    f = load * 8.0 / kbt
    W = np.zeros((6, 6))
    for (i, j), rate in pairs.items():
        if (i, j) == (2, 5):
            fac = math.exp(-0.61 * f)
        elif (i, j) == (5, 2):
            fac = math.exp(0.39 * f)
        else:
            fac = 2.0 / (1.0 + math.exp(chi[frozenset((i, j))] * f))
        W[i - 1, j - 1] = rate * fac
    return W


def set_partitions(items):
    """All partitions of a list into non-empty blocks."""
    items = list(items)
    if len(items) == 1:
        yield [items]
        return
    first, rest = items[0], items[1:]
    for part in set_partitions(rest):
        for k in range(len(part)):
            yield part[:k] + [[first] + part[k]] + part[k + 1:]
        yield [[first]] + part


def labels_from_blocks(blocks, ns):
    lab = np.empty(ns, dtype=int)
    for g, blk in enumerate(blocks):
        for s in blk:
            lab[s] = g
    return lab
