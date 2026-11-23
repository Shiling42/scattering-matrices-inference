"""The construction of the proof of Theorem 'Relays', implemented literally (one step and the full reduction)."""
import numpy as np
import rv2_common as C


def relay_step(phi, lab, s):
    """Remove the microstate s (which has a neighbour in its own set) as in the proof.  Returns (phi', lab', info)."""
    lab = np.asarray(lab)
    ns = phi.shape[0]
    Z = lab[s]
    nb = [i for i in range(ns) if i != s and (phi[i, s] > 0 or phi[s, i] > 0)]
    x = {i: phi[i, s] for i in nb}
    y = {i: phi[s, i] for i in nb}
    lam = sum(x.values())
    V = [i for i in nb if lab[i] == Z]
    U = [i for i in nb if lab[i] != Z]
    assert len(V) >= 1
    AU = sum(x[i] for i in U)
    BU = sum(y[i] for i in U)
    new = phi.copy()
    new[s, :] = 0.0
    new[:, s] = 0.0
    for i in nb:
        for k in nb:
            if i != k and (i in V or k in V):
                new[i, k] += x[i] * y[k] / lam
    if U:
        for i in U:                      # the new microstate s' takes the index of s
            new[i, s] = x[i] * BU / lam
            new[s, i] = y[i] * AU / lam
        return new, lab.copy(), dict(V=V, U=U, removed=False)
    keep = [i for i in range(ns) if i != s]
    return new[np.ix_(keep, keep)], lab[keep].copy(), dict(V=V, U=U, removed=True)


def internal_count(phi, lab, Z):
    lab = np.asarray(lab)
    iz = np.where(lab == Z)[0]
    sub = phi[np.ix_(iz, iz)] + phi[np.ix_(iz, iz)].T
    return int((sub.sum(axis=1) > 0).sum())


def reduce_set(phi, lab, Z, rng=None, check=None):
    steps = 0
    while True:
        lab = np.asarray(lab)
        iz = np.where(lab == Z)[0]
        cand = [int(c) for c in iz if (phi[c, iz] > 0).any() or (phi[iz, c] > 0).any()]
        if not cand:
            return phi, lab, steps
        s = cand[0] if rng is None else int(rng.choice(cand))
        before = internal_count(phi, lab, Z)
        phi2, lab2, info = relay_step(phi, lab, s)
        after = internal_count(phi2, lab2, Z)
        assert after <= before - 1, (before, after)
        if check is not None:
            check(phi, lab, phi2, lab2, Z, s, info)
        phi, lab = phi2, lab2
        steps += 1


def reduce_all(phi, lab, rng=None, check=None, order=None):
    n = int(np.max(lab)) + 1
    for Z in (range(n) if order is None else order):
        phi, lab, _ = reduce_set(phi, lab, Z, rng, check)
    return phi, lab


def mixtures_from_relays(phi, lab):
    """For a network without internal edges: for every set the list of relays (lam, {X: (in, out)})."""
    lab = np.asarray(lab)
    n = int(lab.max()) + 1
    out = []
    for Z in range(n):
        rel = []
        for c in np.where(lab == Z)[0]:
            d = {}
            for X in range(n):
                if X == Z:
                    continue
                ix = np.where(lab == X)[0]
                a, b = phi[ix, c].sum(), phi[c, ix].sum()
                if a > 0 or b > 0:
                    d[X] = (a, b)
            rel.append((int(c), phi[c].sum(), d))
        out.append(rel)
    return out
