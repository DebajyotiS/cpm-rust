"""Morphogenesis engine, growth from a shared single-cell start.

Usage: python run_morph_grow.py MODE PREFIX SEED STOP_CELLS MAX_MCS WIDE OUT_JSON
  MODE: grow (volume + contact + growth/division, everything else off, random division axis)
        cyst (the full 3D cyst preset)
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HARNESS = str(
    Path(__file__).resolve().parents[2] / "target/release/examples/bench_morphogenesis_from_labels"
)
SCALE = (6 + 12 * np.sqrt(2)) / 4 / 3.0
CYST = {  # cpm.PRESETS_3D["cyst"]
    "target_volume": 450,
    "lambda_volume": 0.06,
    "lambda_interface": 0.0006,
    "interface_excess": 1.12,
    "interface_excess_mature": 1.12,
    "j_cell_cell": 1.2,
    "j_cell_cell_mature": 1.2,
    "j_cell_matrix": 1.15,
    "j_cell_matrix_mature": 1.15,
    "j_apical_matrix": 3.0,
    "j_apical_lumen": 0.5,
    "j_apical_lumen_mature": 0.5,
    "j_basolateral_lumen": 3.0,
    "j_lumen_matrix": 15.0,
    "lambda_lumen": 0.01,
    "pump_pressure": 0.8,
    "pump_pressure_mature": 0.8,
    "pump_rate": 0.02,
    "nucleation_rate": 0.0005,
    "lumen_seed_volume": 70,
    "matrix_elasticity": 1e-06,
    "cycle_mcs": 800,
    "cycle_noise": 0.25,
    "growth_min_fill": 0.86,
    "midbody_polarity": 0.8,
    "polarity_decay": 0.0015,
}

mode, prefix, seed, stop, max_mcs, wide, out = sys.argv[1:]
labels = np.load(prefix + "_labels.npy")
L = labels.shape[0]
work = out[:-5]
labels.astype("<u4").tofile(work + "_labels.u32")
np.zeros(int(labels.max()), dtype="<u4").tofile(work + "_types.u32")
if mode == "grow":
    params = {
        "target_volume": 500,
        "lambda_volume": 0.2,
        "lambda_interface": 0,
        "apical_cos": -1,
        "nucleation_rate": 0,
        "pump_rate": 0,
        "matrix_elasticity": 0,
        "divides": 1,
        "polarity_cue": 0,
        "midbody_polarity": 0,
        "division_noise": 9,
        "cycle_mcs": 400,
        "cycle_noise": 0.2,
        "growth_min_fill": 0.9,
        "j_cell_matrix": 2.0 * SCALE,
        "j_cell_matrix_mature": 2.0 * SCALE,
        "j_cell_cell_mature": 1.5 * SCALE,
    }
    extra = [f"adh.0.0={1.5 * SCALE}"]
else:
    params = dict(CYST)
    extra = []
params["wide_stencil"] = int(wide)
args = [f"{k}={v}" for k, v in params.items()] + extra
env = dict(os.environ, BLOCK="50", STOP=stop, MAXMCS=max_mcs)
res = subprocess.run(
    [HARNESS, str(L), seed, work + "_labels.u32", work + "_types.u32", "0", "0", work, *args],
    capture_output=True,
    text=True,
    check=True,
    env=env,
)
rec = json.loads(res.stdout.strip().splitlines()[-1])
final = np.fromfile(work + "_final.u32", dtype="<u4").reshape(L, L, L)
np.save(work + "_final.npy", final)
kinds = np.fromfile(work + "_final_kinds.u8", dtype=np.uint8)
np.save(work + "_final_kinds.npy", kinds)
for f in ("_labels.u32", "_types.u32", "_final.u32", "_final_kinds.u8"):
    os.remove(work + f)
rec.update(
    {"code": "morph", "mode": mode, "wide": int(wide), "prefix": prefix, "L": L, "seed": int(seed)}
)
json.dump(rec, open(out, "w"))
b = rec["blocks"][-1]
print(f"{out}: {b[1]} cells, {b[2]} lumens at MCS {b[0]}, {sum(r[4] for r in rec['blocks']):.0f}s")
