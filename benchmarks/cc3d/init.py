"""Shared initial condition: N cells packed in a ball, centred in an L^3 box.

Cells are Voronoi regions of N random seeds inside a ball of volume N*V, so
every cell starts near the target volume. Each region is cut to its largest
face-connected piece so that all three codes accept the start (cpm.CPM checks
connectivity on load). Writes labels (uint32, C-order) and per-cell types.

Usage: python init.py OUT_PREFIX N L SEED N_TYPES [V]
"""

import sys

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def packed_ball(n: int, side: int, seed: int, n_types: int, v: int = 500):
    rng = np.random.default_rng(seed)
    radius = (3 * n * v / (4 * np.pi)) ** (1 / 3)
    if 2 * radius + 4 > side:
        raise ValueError(f"ball of radius {radius:.1f} does not fit in {side}^3")
    centre = (side - 1) / 2
    # Seeds uniform in the ball, relaxed a few Lloyd steps for even sizes.
    pts = []
    while len(pts) < n:
        p = rng.uniform(-radius, radius, size=(4 * n, 3))
        pts.extend(p[np.linalg.norm(p, axis=1) < radius * 0.95].tolist())
    seeds = np.array(pts[:n])
    g = np.indices((side,) * 3).reshape(3, -1).T.astype(np.float32) - centre
    inside = np.linalg.norm(g, axis=1) < radius
    sites = g[inside]
    for _ in range(4):
        _, owner = cKDTree(seeds).query(sites)
        counts = np.bincount(owner, minlength=n)
        sums = np.zeros((n, 3))
        np.add.at(sums, owner, sites)
        ok = counts > 0
        seeds[ok] = sums[ok] / counts[ok, None]
    _, owner = cKDTree(seeds).query(sites)
    labels = np.zeros(side**3, dtype=np.uint32)
    labels[np.flatnonzero(inside)] = owner + 1
    labels = labels.reshape((side,) * 3)
    # Keep each cell's largest face-connected piece.
    out = np.zeros_like(labels)
    for cid, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None:
            continue
        mask = labels[sl] == cid
        comp, k = ndimage.label(mask)
        if k > 1:
            sizes = np.bincount(comp.ravel())[1:]
            mask = comp == (1 + np.argmax(sizes))
        out[sl][mask] = cid
    # Renumber contiguously, in case a cell vanished.
    ids = np.unique(out[out > 0])
    remap = np.zeros(int(out.max()) + 1, dtype=np.uint32)
    remap[ids] = np.arange(1, len(ids) + 1, dtype=np.uint32)
    out = remap[out]
    types = rng.integers(0, n_types, size=len(ids))
    return out, types


if __name__ == "__main__":
    prefix, n, side, seed, n_types = sys.argv[1], *map(int, sys.argv[2:6])
    v = int(sys.argv[6]) if len(sys.argv) > 6 else 500
    labels, types = packed_ball(n, side, seed, n_types, v)
    np.save(prefix + "_labels.npy", labels)
    np.save(prefix + "_types.npy", types)
    vols = np.bincount(labels.ravel())[1:]
    print(
        f"{prefix}: {len(types)} cells, volume {vols.mean():.0f} +- {vols.std():.0f}, "
        f"occupancy {(labels > 0).mean():.3f}"
    )
