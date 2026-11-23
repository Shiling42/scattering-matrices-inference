"""Data behind the figures of the Letter.  Exact formulas and exact linear algebra; nothing is sampled.

Writes into ../figs/data/:
  network_data.tex   the numbers of Figs. 1, 2 and 5 as TeX macros (shades, widths, net currents, terms of the
                     mixture, shares)
  plane_bias.png     map of the effective bias (effective current / activity) on the plane of Fig. 3 (image only, no text)
  plane_key.png      the key of that map, drawn with the same ramp
  plane_points.tex   the marked points of Fig. 3(a), as TeX macros read by tikz/plane.tex
  levels_<panel>_<level>.dat, levels_medians.tex   the points of Fig. 4 (three ensembles, four levels)
The figures are named by what they show (tikz/<name>.tex, figs/<name>.pdf): scattering (Fig. 1), nested (Fig. 2),
plane (Fig. 3), levels (Fig. 4), mixture (Fig. 5, End Matter), circuit (Fig. 6, End Matter).
Run:  python3 make_figdata.py
"""
import math
import os

import numpy as np
from matplotlib import colors, image

import models as M

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figs", "data")
os.makedirs(OUT, exist_ok=True)

# the one data color of the figures (letterstyle.tex: cdata) and its ramp from white
CDATA = "#2A78D6"
RAMP = colors.LinearSegmentedColormap.from_list("ramp", ["#FFFFFF", "#CDE2FB", "#6DA7EC", "#256ABF", "#184F95"])


YMAX = 1.5                # upper end of the reflections axis of Fig. 3(a)


def plane_point(N):
    """Coordinates of a 2 x 2 scattering matrix on the plane of Fig. 3(a), with the net current taken positive."""
    if N[0, 1] < N[1, 0]:
        N = N[::-1, ::-1]
    K = N[0, 1] + N[1, 0]
    return (N[0, 1] - N[1, 0]) / K, 2 * math.sqrt(N[0, 0] * N[1, 1]) / K


def plane_figure():
    """Plane of a set with two neighbors: x = J / A_Z, y = 2 sqrt(r_X r_Y) / A_Z.

    x^2 + y^2 - 1 = 4 det N^Z / A_Z^2, so the unit circle is det N^Z = 0.
    Effective bias (effective current / activity) = |x| outside the circle and sqrt(1 - y^2) inside (Eq. 7 of the Letter).
    """
    nx, ny = 900, int(round(900 * YMAX / 2.0))
    x = np.linspace(-1.0, 1.0, nx)
    y = np.linspace(YMAX, 0.0, ny)                     # first image row = top
    X, Y = np.meshgrid(x, y)
    bias = np.sqrt(np.maximum(X ** 2, 1.0 - Y ** 2))
    bias = np.clip(bias, 0.0, 1.0)
    image.imsave(os.path.join(OUT, "plane_bias.png"), RAMP(bias))
    # the key of the shade, from the same ramp: bias 1 at the top, 0 at the bottom
    key = np.linspace(1.0, 0.0, 400)[:, None] * np.ones((1, 16))
    image.imsave(os.path.join(OUT, "plane_key.png"), RAMP(key))

    # marked points, written as TeX lists so that the figure never holds a typed number
    # circle: a set of the three-set partition of Fig. 2 (two lanes on a triangle)
    import examples as E                               # lib/examples.py
    lane_pts = {}
    for wex in (1.0,):
        Wt, _ = E.lane_ring(M=3, u=4.0, v=1.0, u2=2.0, v2=1.0, w=wex)
        r = M.V.record(Wt, np.array([0, 1, 2, 0, 1, 2]))
        xx, yy = plane_point(r["N"][0])
        assert xx * xx + yy * yy < 1.0                    # inside the circle: det N^Z < 0
        lane_pts[wex] = (xx, yy)
    # squares: the sets X and Y of the network of Fig. 1(a), which have two neighbors each
    import coarse_graining_network as C                # lib/coarse_graining_network.py
    recn = M.V.record(C.rate_matrix(), C.LAB)
    net_pts = []
    for name in "XY":
        Z = C.SETS.index(name)
        assert len(recn["nbrs"][Z]) == 2
        net_pts.append(plane_point(recn["N"][Z]))
    assert all(x * x + y * y > 1.0 and y < YMAX for x, y in net_pts)    # outside the circle, in the plotted range
    with open(os.path.join(OUT, "plane_points.tex"), "w") as f:
        f.write("% written by code/make_figdata.py; do not edit\n")
        f.write(f"\\def\\planeymax{{{YMAX}}}\n")
        f.write("\\def\\lanepoint{" + "{:.6f}/{:.6f}".format(*lane_pts[1.0]) + "}\n")
        f.write("\\def\\netpoints{" + ",".join(f"{x:.6f}/{y:.6f}" for x, y in net_pts) + "}\n")
    return lane_pts, net_pts


def network_figures():
    """Numbers of Figs. 1, 2 and 5, written as TeX macros (figs/data/network_data.tex) so that the figure holds no typed number.

    Upper row: the network of 15 microstates in four sets (lib/coarse_graining_network.py; its rates are
    Table S3 of the Supplemental Material): activities of the four boundaries, the scattering matrix of Z, and
    its terms after the edges inside Z are removed (Appendix A).
    Lower row: two lanes with opposite currents on a triangle (outer lane 4 clockwise | 1 anticlockwise,
    inner lane 1 | 2, exchange 1 | 1), observed through four nested partitions.
    """
    import coarse_graining_network as C
    import examples as E

    V = M.V
    W = C.rate_matrix()
    pi = C.stationary(W)
    phi = pi[:, None] * W
    rec = V.record(W, C.LAB)
    Z = C.SETS.index("Z")
    order = [C.SETS.index(X) for X in "XYW"]                 # rows and columns of the drawn matrix
    perm = [rec["nbrs"][Z].index(k) for k in order]
    N = rec["N"][Z][np.ix_(perm, perm)]
    unit = 10.0 / N.sum()                                    # time unit of the note: nu_Z = 10

    def heat(v):                                             # shade of a cell, linear in the rate, one scale
        return int(round(75.0 * v / N.max()))

    lines = ["% written by code/make_figdata.py; do not edit"]
    lines.append("\\def\\NZcells{" + ",".join(
        f"{r}/{'XYW'[r]}/{heat(N[r, 0])}/{heat(N[r, 1])}/{heat(N[r, 2])}" for r in range(3)) + "}")
    # boundaries: width 0.35 pt per unit of activity (nu_Z = 10), and the number of edges of each bundle
    Phi = rec["Phi"]
    for A, B in (("X", "Z"), ("Y", "Z"), ("W", "Z"), ("X", "Y")):
        a, b = C.SETS.index(A), C.SETS.index(B)
        K = (Phi[a, b] + Phi[b, a]) * unit
        nedges = sum(1 for u, v, *_ in C.EDGES if {C.MS[u][0], C.MS[v][0]} == {A, B})
        J = (Phi[a, b] - Phi[b, a]) * unit
        direction = 0 if abs(J) < 1e-9 else (1 if J > 0 else -1)   # +1: the net current runs from A to B
        lines.append(f"\\def\\link{A}{B}{{{0.35 * K:.2f}pt}}\\def\\ticks{A}{B}{{{nedges}}}"
                     f"\\def\\dir{A}{B}{{{direction}}}")

    # the set Z as microstates without edges between them: terms lambda_c p_c q_c^T of its matrix
    phi2, lab2 = M.remove_inner_edges(phi, C.LAB, Z)
    rec2 = M.record_from_phi(phi2, lab2)
    assert np.allclose(rec2["Phi"], rec["Phi"]) and all(np.allclose(a, b) for a, b in zip(rec2["N"], rec["N"]))
    assert V.epr(phi2) <= V.epr(phi) * (1 + 1e-12)
    terms = M.mixture_of_set(phi2, lab2, Z, order)
    # one term per microstate, as Appendix A leaves them (two of them only reflect to X; they stay separate
    # microstates, because they are joined to different microstates of X)
    terms = [list(t) for t in sorted(terms, key=lambda t: -t[0])]
    mats = [lam * np.outer(pvec, qvec) for lam, pvec, qvec in terms]
    assert np.allclose(sum(mats), N), "the terms must add up to the scattering matrix"
    assert all(np.linalg.matrix_rank(m, tol=1e-12) == 1 for m in mats)
    assert len(mats) == int((lab2 == Z).sum()), "one term per microstate of the set without inner edges"
    lines.append(f"\\def\\nterms{{{len(mats)}}}")
    for k, m in enumerate(mats):
        cells = ",".join(f"{r}/{heat(m[r, 0])}/{heat(m[r, 1])}/{heat(m[r, 2])}" for r in range(3))
        lines.append(f"\\expandafter\\def\\csname term{'ABCDEFGH'[k]}\\endcsname{{{cells}}}")
        # the neighbors with which this microstate exchanges (an edge exists if it is entered from or left to them)
        lam, pvec, qvec = terms[k]
        linked = ",".join("XYW"[r] for r in range(3) if pvec[r] > 1e-12 or qvec[r] > 1e-12)
        lines.append(f"\\expandafter\\def\\csname stubs{'ABCDEFGH'[k]}\\endcsname{{{linked}}}")
    kinds = ["".join("XYW"[r] for r in range(3) if p_[r] > 1e-12 or q_[r] > 1e-12) for _, p_, q_ in terms]
    assert kinds == ["XYW", "XYW", "XY", "X", "X"], kinds   # the five microstates drawn in Fig. 5, terms A to E
    assert terms[2][1][0] > 0 and terms[2][2][1] > 0        # a visit can enter the third from X and leave to Y

    # the two lanes on a triangle at four resolutions: share of sigma from the net currents and from Eq. (5)
    Wt, _ = E.lane_ring(M=3, u=4.0, v=1.0, u2=2.0, v2=1.0, w=1.0)       # states 0-2 outer, 3-5 inner
    parts = {"two": [0, 1, 1, 0, 1, 1], "three": [0, 1, 2, 0, 1, 2], "four": [0, 1, 2, 3, 1, 2], "six": [0, 1, 2, 3, 4, 5]}
    shares = {}
    for name, lab in parts.items():
        r = V.record(Wt, np.array(lab))
        sig = V.truth(r)["sigma"]
        assert abs(sig - 21 * math.log(2)) < 1e-9
        b = V.bounds(r)
        shares[name] = (b["one"] / sig, b["door"] / sig, [len(x) for x in r["nbrs"]])
        # one gauge of the figure: share from the net currents / its percent / share from Eq. (5) / its percent
        lines.append(f"\\def\\ex{name}{{{b['one'] / sig:.6f}/{round(100 * b['one'] / sig)}/"
                     f"{b['door'] / sig:.6f}/{round(100 * b['door'] / sig)}}}")
    # the statements of the Letter about this example
    assert shares["two"][:2] == (0.0, 0.0)
    assert round(100 * shares["three"][0]) == 21 and round(100 * shares["three"][1]) == 69
    assert round(100 * shares["four"][0]) == 74 and round(100 * shares["four"][1]) == 90
    assert abs(shares["six"][0] - 1) < 1e-12 and abs(shares["six"][1] - 1) < 1e-12
    assert shares["three"][2] == [2, 2, 2] and shares["four"][2] == [3, 3, 3, 3]
    with open(os.path.join(OUT, "network_data.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return N * unit, [m * unit for m in mats], shares


LEVELS = (2, 4, 8, 16)    # microstates per set in Fig. 4; every network has 48 microstates


def _sina(v, width):
    """Horizontal offsets for the points of one cloud: spread in proportion to the local density of v.

    The offsets only keep the points apart; they are fixed by a golden-ratio sequence, so no random number
    enters the figure.
    """
    v = np.asarray(v, float)
    n = len(v)
    h = max(1.06 * v.std() * n ** -0.2, 0.006)
    dens = np.array([np.exp(-0.5 * ((v - x) / h) ** 2).sum() for x in v])
    u = (np.arange(1, n + 1) * 0.6180339887498949) % 1.0
    return width * dens / dens.max() * (2.0 * u - 1.0)


def levels_figure(write=True):
    """Fig. 4: the share of the true value that is inferred, in three ensembles at four levels of coarse graining.

    One point per network and level: the share of the true value that the fluxes between sets give and the share that
    the bound with the scattering matrices gives.  Every network has 48 microstates, and the levels are 24, 12,
    6 and 3 sets, which is 2, 4, 8 and 16 microstates per set.
      a  connected random graphs with random rates on every edge; nested partitions by merging the two adjacent
         sets of smallest joint size; shares of sigma from the apparent entropy production and from Eq. (5)
      b  two lanes with opposite bias and random rates around a ring of 24 positions, with an exchange between
         the lanes that is slower than the hopping; sets of 1, 2, 4 and 8 consecutive positions; the same shares
      c  rings of 24 columns of 2 microstates with random energies, barriers and edges, driven by one force;
         sets of 1, 2, 4 and 8 consecutive columns; shares of the maximum affinity (f L per winding) from the
         apparent affinity and from Eq. (8)
    With write=False nothing is written (check_letter.py recomputes the data this way).
    300 networks per ensemble with fixed seeds.  A graph is redrawn until it is connected and, in c, until a cycle
    winds around the ring; every network that meets these conditions is used.  Writes
    figs/data/levels_<panel>_<level>.dat and figs/data/levels_medians.tex, and returns the statistics that the
    Letter quotes.
    """
    NNET = 300
    stats = {}

    def save(panel, level, rows):
        rows = np.array(rows)
        assert len(rows) == NNET
        assert (rows[:, 0] <= rows[:, 1] * (1 + 1e-9) + 1e-12).all() and (rows[:, 1] <= 1 + 1e-9).all()
        if write:
            cols = np.column_stack([rows[:, 0], rows[:, 1], _sina(rows[:, 0], 1.0), _sina(rows[:, 1], 1.0),
                                    (np.arange(NNET) + 0.5) / NNET, np.sort(rows[:, 0])[::-1], np.sort(rows[:, 1])[::-1]])
            np.savetxt(os.path.join(OUT, f"levels_{panel}_{level}.dat"), cols, fmt="%.5f",
                       header="jump_rates scattering jit_jump jit_scat rank jump_sorted scat_sorted", comments="")
        stats[("rows", panel, level)] = rows
        stats[(panel, level)] = dict(
            jump=float(np.median(rows[:, 0])), scat=float(np.median(rows[:, 1])),
            gain=float(np.mean(rows[:, 1] > rows[:, 0] * (1 + 1e-9) + 1e-12)),
            median_gain=float(np.median(rows[:, 1] - rows[:, 0])))

    # a: random graphs
    rng = np.random.default_rng(20261123)
    rows = {level: [] for level in LEVELS}
    sizes = {level: [] for level in LEVELS}
    degrees = []
    for _ in range(NNET):
        W = M.random_graph(48, rng, rng.uniform(2.5, 5), rng.uniform(0.3, 3), rng.uniform(0.2, 1.2))
        degrees.append((W > 0).sum() / 48)
        for nsets, lab in M.merge_neighbors(W, (24, 12, 6, 3), rng).items():
            rec = M.fast_record(W, lab)
            sig = M.entropy_production(rec["phi"])
            app, bound = M.apparent_and_bound(rec)
            rows[48 // nsets].append((app / sig, bound / sig))
            sizes[48 // nsets].extend(np.bincount(lab).tolist())
    for level in LEVELS:
        save("a", level, rows[level])
    stats["a sizes"] = {level: (min(sizes[level]), max(sizes[level])) for level in LEVELS}
    stats["a degrees"] = (float(min(degrees)), float(max(degrees)))

    # b: two lanes with opposite bias and slow exchange
    rng = np.random.default_rng(20261124)
    rows = {level: [] for level in LEVELS}
    halves = {level: [] for level in LEVELS}        # half the sum of the bounds of single sets, Eq. (7)
    all_negative = 0
    for _ in range(NNET):
        W, pos = M.two_lanes(24, rng, rng.uniform(0.5, 3), rng.uniform(0, 1.5), math.exp(rng.uniform(math.log(0.05), 0.0)))
        off = int(rng.integers(0, 24))
        for k in (1, 2, 4, 8):
            rec = M.fast_record(W, ((pos - off) % 24) // k)
            sig = M.entropy_production(rec["phi"])
            app, bound = M.apparent_and_bound(rec)
            rows[2 * k].append((app / sig, bound / sig))
            eq5, half, both = M.bounds_with_single_sets_on_ring(rec)
            assert abs(eq5 - bound) <= 1e-9 * max(bound, 1e-300) + 1e-14
            halves[2 * k].append((half / sig, both / sig, float(np.mean([np.linalg.det(N) > 0 for N in rec["N"]]))))
            if k == 1:
                all_negative += all(np.linalg.det(N) < 0 for N in rec["N"])
    for level in LEVELS:
        save("b", level, rows[level])
    stats["b all determinants negative"] = all_negative / NNET
    for level in LEVELS:                           # not drawn; the medians of half the sum are Table S2 of the Supplement
        h, r = np.array(halves[level]), np.array(rows[level])
        stats[("half", "b", level)] = dict(
            median=float(np.median(h[:, 0])), combined=float(np.median(h[:, 1])),
            below_eq5=float(np.mean(h[:, 0] <= r[:, 1] * (1 + 1e-9) + 1e-12)),
            below_sigma=bool((h[:, :2] <= 1 + 1e-9).all()),
            positive=float(np.mean(h[:, 2])),            # mean share of the sets with a positive determinant
            combined_is_largest=bool((h[:, 1] >= np.maximum(h[:, 0], r[:, 1]) * (1 - 1e-9) - 1e-12).all()))

    # c: one force
    rng = np.random.default_rng(20261125)
    rows = {level: [] for level in LEVELS}
    worst = 0.0
    for _ in range(NNET):
        f = math.exp(rng.uniform(math.log(0.05), math.log(2.5)))
        W, col = M.one_force(24, 2, rng, f)
        off = int(rng.integers(0, 24))
        for k in (1, 2, 4, 8):
            rec = M.fast_record(W, ((col - off) % 24) // k)
            app, F, _ = M.ring_affinity_bounds(rec)
            rows[2 * k].append((app / (24 * f), F / (24 * f)))
            if k == 1:                                   # one force: the current fixes the maximum affinity
                worst = max(worst, abs(M.current_over_conductance(rec) / (24 * f) - 1.0))
    stats["c largest deviation of J/G from the maximum affinity"] = worst
    for level in LEVELS:
        save("c", level, rows[level])

    if write:
        with open(os.path.join(OUT, "levels_medians.tex"), "w") as f:
            f.write("% written by code/make_figdata.py; do not edit\n"
                    "% medians: share from the fluxes between sets / share with the scattering matrices\n")
            for panel in "abc":
                for k, level in enumerate(LEVELS):
                    st = stats[(panel, level)]
                    f.write(f"\\expandafter\\def\\csname med{panel}{'ABCD'[k]}\\endcsname{{{st['jump']:.4f}/{st['scat']:.4f}}}\n")
    return stats


if __name__ == "__main__":
    N1, mats1, shares1 = network_figures()
    print("network: N^Z (nu_Z = 10):", np.round(N1, 3).tolist())
    print("network: terms of the mixture:", len(mats1), [round(float(m.sum()), 3) for m in mats1])
    print("two lanes on a triangle: shares (net currents, Eq. 5, neighbors):", {k: (round(a, 4), round(b, 4), n) for k, (a, b, n) in shares1.items()})
    lane_pts, net_pts = plane_figure()
    print("plane: a set of the two lanes of Fig. 2", lane_pts[1.0])
    print("plane: the sets X and Y of the network of Fig. 1(a)", net_pts)
    st3 = levels_figure()
    for panel in "abc":
        for level in LEVELS:
            st = st3[(panel, level)]
            print(f"levels, panel {panel}, {level} microstates per set: medians {st['jump']:.3f} (fluxes between sets), "
                  f"{st['scat']:.3f} (scattering matrices); gain in {st['gain']:.2f} of the networks, "
                  f"median gain {st['median_gain']:.3f}")
    print("levels, panel a: smallest and largest set at each level", st3["a sizes"],
          "; mean degree from %.2f to %.2f" % st3["a degrees"])
    print("levels, panel b: every determinant negative at the finest level in",
          st3["b all determinants negative"], "of the networks")
    print("levels, panel c: largest deviation of J/G from the maximum affinity 24 f:",
          st3["c largest deviation of J/G from the maximum affinity"])
