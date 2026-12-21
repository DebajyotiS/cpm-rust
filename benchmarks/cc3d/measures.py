"""Shared readouts, computed the same way on every code's final label image.

energy():      the CC3D / cpm.CPM Hamiltonian (volume + 18-neighbour contact).
hetero_frac(): fraction of cell-cell contact area that is between unlike types.
fragments():   cells in more than one face-connected piece.
"""

import numpy as np
from params import LAMBDA_V, SCENARIOS, J, V
from scipy import ndimage

# The 9 offsets that, with their negatives, make up the 18-neighbourhood.
HALF18 = [
    o
    for o in [
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, -1, 0),
        (1, 0, 1),
        (1, 0, -1),
        (0, 1, 1),
        (0, 1, -1),
    ]
]


def pairs(labels: np.ndarray, off):
    """Labels at (x, x+off) for all x where both are inside the box."""
    sl_a, sl_b = [], []
    for o in off:
        if o >= 0:
            sl_a.append(slice(0, labels.shape[0] - o))
            sl_b.append(slice(o, None))
        else:
            sl_a.append(slice(-o, None))
            sl_b.append(slice(0, labels.shape[0] + o))
    return labels[tuple(sl_a)], labels[tuple(sl_b)]


def type_lookup(scn, types_of_id):
    names = ["M"] + SCENARIOS[scn]["types"]
    n = len(names)
    table = np.array([[J(scn, a, b) for b in names] for a in names])
    t = np.asarray(types_of_id).copy()
    t[0] = -1
    return table, t + 1, n  # medium -> 0, type k -> k + 1


def energy(scn, labels, types_of_id):
    table, tt, _ = type_lookup(scn, types_of_id)
    e = 0.0
    for o in HALF18:
        a, b = pairs(labels, o)
        diff = a != b
        e += table[tt[a[diff]], tt[b[diff]]].sum()
    vol = np.bincount(labels.ravel())[1:]
    vol = vol[vol > 0]
    return e + LAMBDA_V * ((vol - V) ** 2).sum()


def hetero_frac(scn, labels, types_of_id):
    _, tt, _ = type_lookup(scn, types_of_id)
    same = other = 0
    for o in HALF18:
        a, b = pairs(labels, o)
        m = (a != b) & (a > 0) & (b > 0)
        ta, tb = tt[a[m]], tt[b[m]]
        other += (ta != tb).sum()
        same += (ta == tb).sum()
    return other / max(same + other, 1)


def outer_frac(scn, labels, types_of_id, k=1):
    """Fraction of the cell-medium contact made by type index k (B by default)."""
    _, tt, _ = type_lookup(scn, types_of_id)
    hit = tot = 0
    for o in HALF18:
        a, b = pairs(labels, o)
        m = (a == 0) != (b == 0)
        cell = np.where(a[m] > 0, a[m], b[m])
        tot += m.sum()
        hit += (tt[cell] == k + 1).sum()
    return hit / max(tot, 1)


def fragments(labels):
    n = 0
    for cid, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        if ndimage.label(labels[sl] == cid)[1] > 1:
            n += 1
    return n


def volumes(labels):
    v = np.bincount(labels.ravel())[1:]
    return v[v > 0]
