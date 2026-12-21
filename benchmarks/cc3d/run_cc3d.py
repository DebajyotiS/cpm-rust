"""Run one CC3D benchmark from a shared label image.

Usage: python run_cc3d.py SCENARIO PREFIX SEED WARMUP MCS ALGORITHM CONNECTIVITY OUT_JSON
  ALGORITHM: Fast | BoundaryWalker | List      CONNECTIVITY: 0 | 1
Writes timings to OUT_JSON and the final label image to OUT_JSON[:-5] + "_final.npy".
"""

import json
import os
import sys
import time

import numpy as np
from cc3d.core.PyCoreSpecs import (
    BoundaryPixelTrackerPlugin,
    CellTypePlugin,
    ConnectivityGlobalPlugin,
    ContactPlugin,
    Metadata,
    PIFInitializer,
    PottsCore,
    VolumePlugin,
)
from cc3d.core.simservice.CC3DSimService import CC3DSimService

sys.path.insert(0, os.path.dirname(__file__))
from params import LAMBDA_V, SCENARIOS, J, T, V  # noqa: E402

scn, prefix, seed, warmup, mcs, algorithm, connectivity, out = sys.argv[1:]
seed, warmup, mcs, connectivity = int(seed), int(warmup), int(mcs), bool(int(connectivity))
types = SCENARIOS[scn]["types"]
labels = np.load(prefix + "_labels.npy")
type_of = np.load(prefix + "_types.npy")
L = labels.shape[0]
work = out[:-5]


def write_pif(path: str) -> None:
    """Run-length along the last axis (z): 'id type x x y y z0 z1'."""
    with open(path, "w") as f:
        for x in range(L):
            for y in range(L):
                row = labels[x, y]
                if not row.any():
                    continue
                change = np.r_[0, np.flatnonzero(np.diff(row)) + 1, L]
                for a, b in zip(change[:-1], change[1:]):
                    cid = row[a]
                    if cid:
                        f.write(f"{cid} {types[type_of[cid - 1]]} {x} {x} {y} {y} {a} {b - 1}\n")


class Potts(PottsCore):
    """PottsCore with the MetropolisAlgorithm element, which the spec API does not expose."""

    algorithm = "Fast"

    @property
    def xml(self):
        el = super().xml
        if self.algorithm != "Fast":
            el.ElementCC3D("MetropolisAlgorithm", {}, self.algorithm)
        return el


write_pif(work + "_init.piff")
potts = Potts(
    dim_x=L,
    dim_y=L,
    dim_z=L,
    steps=warmup + mcs + 10,
    fluctuation_amplitude=T,
    neighbor_order=1,
    random_seed=seed,
)
potts.algorithm = algorithm
specs = [Metadata(num_processors=1), potts, CellTypePlugin(*types)]
vol = VolumePlugin()
for t in types:
    vol.param_new(t, target_volume=V, lambda_volume=LAMBDA_V)
con = ContactPlugin(neighbor_order=2)
names = ["Medium"] + types
for i, a in enumerate(names):
    for b in names[i:]:
        con.param_new(a, b, J(scn, "M" if a == "Medium" else a, "M" if b == "Medium" else b))
specs += [vol, con, PIFInitializer(pif_name=work + "_init.piff")]
if algorithm == "BoundaryWalker":
    specs.append(BoundaryPixelTrackerPlugin(neighbor_order=1))
if connectivity:
    specs.append(ConnectivityGlobalPlugin(True, *types))

sim = CC3DSimService()
sim.register_specs(specs)
sim.run()
sim.init()
sim.start()
t0 = time.perf_counter()
for _ in range(warmup):
    sim.step()
t_warm = time.perf_counter() - t0
times = []
for _ in range(mcs):
    t = time.perf_counter()
    sim.step()
    times.append(time.perf_counter() - t)

# Final state, read cell by cell through the pixel list is slow; scan the field once.
import cc3d.CompuCellSetup as CS  # noqa: E402

if os.environ.get("NOREAD"):
    print(f"{out}: {1e3 * np.median(times):.2f} ms/MCS (median), no read-back")
    sys.exit()
cell_field = CS.persistent_globals.simulator.getPotts().getCellFieldG()
final = np.zeros((L, L, L), dtype=np.uint32)
ctype = {}
from cc3d.cpp import CompuCell  # noqa: E402

pt = CompuCell.Point3D()
t = time.perf_counter()
for x in range(L):
    pt.x = x
    for y in range(L):
        pt.y = y
        for z in range(L):
            pt.z = z
            c = cell_field.get(pt)
            if c is not None:
                final[x, y, z] = c.id
                ctype[c.id] = c.type - 1
t_read = time.perf_counter() - t
np.save(work + "_final.npy", final)
np.save(
    work + "_final_types.npy", np.array([ctype.get(i, -1) for i in range(int(final.max()) + 1)])
)
json.dump(
    {
        "code": "cc3d",
        "algorithm": algorithm,
        "connectivity": connectivity,
        "scenario": scn,
        "prefix": prefix,
        "L": L,
        "seed": seed,
        "warmup": warmup,
        "warmup_s": t_warm,
        "step_s": times,
        "read_s": t_read,
    },
    open(out, "w"),
)
print(f"{out}: {1e3 * np.median(times):.2f} ms/MCS (median), warmup {t_warm:.1f}s")
sim.finish()
