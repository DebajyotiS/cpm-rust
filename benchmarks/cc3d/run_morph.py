"""Run the morphogenesis engine (biology off) from a shared label image.

Usage: python run_morph.py SCENARIO PREFIX SEED WARMUP MCS WIDE OUT_JSON
  WIDE: 1 (80-neighbour weighted stencil, the default) | 0 (26-neighbour weighted)

Contact energies are scaled so a flat interface costs the same per unit area,
averaged over directions, as CC3D's unweighted 18-neighbour stencil:
the engine normalises its stencil to 3 per unit area; the 18-neighbour stencil
gives (6 + 12*sqrt(2)) / 4 = 5.743.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from params import LAMBDA_V, SCENARIOS, J, V  # noqa: E402

HARNESS = str(
    Path(__file__).resolve().parents[2] / "target/release/examples/bench_morphogenesis_from_labels"
)
SCALE = (6 + 12 * np.sqrt(2)) / 4 / 3.0

scn, prefix, seed, warmup, mcs, wide, out = sys.argv[1:]
types = SCENARIOS[scn]["types"]
labels = np.load(prefix + "_labels.npy")
type_of = np.load(prefix + "_types.npy")
L = labels.shape[0]
work = out[:-5]
labels.astype("<u4").tofile(work + "_labels.u32")
type_of.astype("<u4").tofile(work + "_types.u32")

off = {  # every mechanism beyond volume + contact switched off
    "target_volume": V,
    "lambda_volume": LAMBDA_V,
    "lambda_interface": 0,
    "apical_cos": -1,
    "nucleation_rate": 0,
    "pump_rate": 0,
    "matrix_elasticity": 0,
    "divides": 0,
    "polarity_cue": 0,
    "wide_stencil": int(wide),
}
args = [f"{k}={v}" for k, v in off.items()]
for i, t in enumerate(types):
    jm = SCALE * J(scn, "M", t)
    args += [f"t{i}.j_cell_matrix={jm}", f"t{i}.j_cell_matrix_mature={jm}"]
    for k in range(i, len(types)):
        jc = SCALE * J(scn, t, types[k])
        args.append(f"adh.{i}.{k}={jc}")
        if k == i:
            args.append(f"t{i}.j_cell_cell_mature={jc}")

res = subprocess.run(
    [HARNESS, str(L), seed, work + "_labels.u32", work + "_types.u32", warmup, mcs, work, *args],
    capture_output=True,
    text=True,
    check=True,
)
rec = json.loads(res.stdout.strip().splitlines()[-1])
final = np.fromfile(work + "_final.u32", dtype="<u4").reshape(L, L, L)
np.save(work + "_final.npy", final)
ft = np.fromfile(work + "_final_types.u32", dtype="<u4").astype(np.int64)
ft[0] = -1
np.save(work + "_final_types.npy", ft)
for f in ("_labels.u32", "_types.u32", "_final.u32", "_final_types.u32"):
    os.remove(work + f)
rec.update(
    {
        "code": "morph",
        "wide": int(wide),
        "scenario": scn,
        "prefix": prefix,
        "L": L,
        "seed": int(seed),
        "warmup": int(warmup),
        "j_scale": SCALE,
    }
)
json.dump(rec, open(out, "w"))
print(
    f"{out}: {1e3 * np.median(rec['step_s']):.2f} ms/MCS (median), cells {rec['cells']}, "
    f"edge {rec['touched_edge']}"
)
