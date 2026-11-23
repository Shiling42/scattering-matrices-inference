"""Derived numbers for the figure fig_rooms (five sets and their scattering matrices).
Run with  python3 rooms_matrices.py > rooms_matrices.txt

Formulas of the note, Sec. 2.3 and Sec. 3:
  passage traffic  K^Z = n_XZY + n_YZX                     (eq. passage)
  net current      J   = n_XZY - n_YZX                     (two doors: passage current = net current)
  visit rate       nu_Z = sum of all entries               (eq. margins)
  door covariance  kappa_Z = det N^Z / nu_Z^2              (eq. kappa, two doors)
  demand           D_Z^2 = max{J^2, (K^Z)^2 - 4 n_XZX n_YZY} = J^2 + 4 nu_Z^2 (-kappa_Z)_+   (Result 1)
  visit cost       E(N^Z) = Psi(D_Z, K^Z),  Psi(D, K) = 2 D artanh(D / K)
  equilibrium      n_XZY = n_YZX  and  n_XZY <= sqrt(n_XZX n_YZY)   (Result 2(c), two doors)
  many doors       E >= sum over pairs Psi(D_XY, K_XY), D_XY^2 = max{J_XY^2, K_XY^2 - 4 n_XZX n_YZY}  (Prop. 3.4(a))
"""
import numpy as np


def Psi(D, K):
    if D == 0:
        return 0.0
    if D >= K:
        return np.inf
    return 2 * D * np.arctanh(D / K)


def two_doors(name, N):
    N = np.asarray(N, float)
    K = N[0, 1] + N[1, 0]
    J = N[0, 1] - N[1, 0]
    nu = N.sum()
    det = np.linalg.det(N)
    kappa = det / nu**2
    D2a = max(J**2, K**2 - 4 * N[0, 0] * N[1, 1])
    D2b = J**2 + 4 * nu**2 * max(-kappa, 0.0)
    assert abs(D2a - D2b) < 1e-12, (D2a, D2b)
    D = np.sqrt(D2a)
    sym = abs(J) < 1e-12
    bound = np.sqrt(N[0, 0] * N[1, 1])
    eq = sym and N[0, 1] <= bound + 1e-12
    print(f"{name}: N = {N.tolist()}")
    print(f"   margins in  (n_XZ, n_YZ) = {N.sum(1).tolist()},  out (n_ZX, n_ZY) = {N.sum(0).tolist()}")
    print(f"   K^Z = {K:.4g}   J = {J:.4g}   nu_Z = {nu:.4g}   det = {det:.4g}   kappa_Z = {kappa:+.4f}"
          f"   rank = {np.linalg.matrix_rank(N)}")
    print(f"   sqrt(n_XZX n_YZY) = {bound:.4g}   symmetric = {sym}   compatible with equilibrium = {eq}")
    print(f"   D_Z = {D:.4f}   Psi(D_Z, K^Z) = {Psi(D, K):.4f}   regime = {'lanes' if kappa < 0 else 'pockets'}")
    print()


def many_doors(name, N, doors):
    N = np.asarray(N, float)
    nu = N.sum()
    print(f"{name}: doors {doors}, N = {N.tolist()}")
    print(f"   row sums (in) = {N.sum(1).tolist()}   column sums (out) = {N.sum(0).tolist()}   nu_Z = {nu:.4g}")
    tot = 0.0
    for a in range(len(doors)):
        for b in range(a + 1, len(doors)):
            K = N[a, b] + N[b, a]
            J = N[a, b] - N[b, a]
            D = np.sqrt(max(J**2, K**2 - 4 * N[a, a] * N[b, b]))
            c = Psi(D, K)
            tot += c
            print(f"   pair {doors[a]}{doors[b]}: K = {K:.4g}  J = {J:+.4g}  D = {D:.4f}  Psi = {c:.4f}")
    for a in range(len(doors)):
        kap = N[a, a] / nu - N[a].sum() * N[:, a].sum() / nu**2
        print(f"   kappa_Z|{doors[a]} = {kap:+.4f}")
    print(f"   pairwise lower bound on the visit cost = {tot:.4f}")
    print()


print("=== fig_rooms: a relay, a set at equilibrium, two lanes ===\n")
two_doors("relay", [[1, 1], [1, 1]])
two_doors("equilibrium", [[1.6, 0.4], [0.4, 1.6]])
two_doors("two lanes", [[0.8, 1.2], [1.2, 0.8]])
# a relay = one microstate: n = lambda p q^T; equilibrium matrix as two relays with p_c = q_c
a = (1 + np.sqrt(0.6)) / 2
p1, p2 = np.array([a, 1 - a]), np.array([1 - a, a])
print("equilibrium matrix as 2 p1 p1^T + 2 p2 p2^T, p1 =", np.round(p1, 4), "->",
      np.round(2 * np.outer(p1, p1) + 2 * np.outer(p2, p2), 6).tolist())
print()

print("=== fig_rooms: the three violations of equilibrium ===\n")
two_doors("reference: equilibrium", [[1.6, 0.4], [0.4, 1.6]])
lam, p, q = 3.2, np.array([0.75, 0.25]), np.array([0.25, 0.75])
two_doors("net current: one relay, lambda=3.2, p=(3/4,1/4), q=(1/4,3/4)", lam * np.outer(p, q))
many_doors("passage current", [[1.0, 1.4, 0.4], [0.4, 1.0, 1.4], [1.4, 0.4, 1.0]], "XYW")
two_doors("lanes", [[0.8, 1.2], [1.2, 0.8]])
