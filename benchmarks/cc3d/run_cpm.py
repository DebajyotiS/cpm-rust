"""Run one cpm.CPM benchmark from a shared label image, timed per MCS in Rust.

Usage: python run_cpm.py SCENARIO PREFIX SEED WARMUP MCS PROPOSAL OUT_JSON
  PROPOSAL: uniform | edge_list
Builds the same configuration as cpm.CPM(... energy_neighborhood="eighteen",
active_terms={"interface": False}) and times each MCS with run_mcs. The 3D
topology table is built during the untimed warm-up.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from params import LAMBDA_V, V, adhesion_matrix  # noqa: E402

HARNESS = str(Path(__file__).resolve().parents[2] / "target/release/examples/bench_cpm_from_labels")
scn, prefix, seed, warmup, mcs, proposal, out = sys.argv[1:]
labels = np.load(prefix + "_labels.npy")
type_of = np.load(prefix + "_types.npy")
L = labels.shape[0]
work = out[:-5]
labels.astype("<u4").tofile(work + "_labels.u32")
type_of.astype("<u4").tofile(work + "_types.u32")
jflat = ",".join(str(x) for row in adhesion_matrix(scn) for x in row)
res = subprocess.run(
    [
        HARNESS,
        str(L),
        seed,
        work + "_labels.u32",
        work + "_types.u32",
        warmup,
        mcs,
        proposal,
        work,
        str(V),
        str(LAMBDA_V),
        jflat,
    ],
    capture_output=True,
    text=True,
    check=True,
)
rec = json.loads(res.stdout.strip().splitlines()[-1])
final = np.fromfile(work + "_final.u32", dtype="<u4").reshape(L, L, L)
np.save(work + "_final.npy", final)
np.save(work + "_final_types.npy", np.r_[-1, type_of])
for f in ("_labels.u32", "_types.u32", "_final.u32"):
    os.remove(work + f)
rec.update(
    {
        "code": "cpm",
        "proposal": proposal,
        "scenario": scn,
        "prefix": prefix,
        "L": L,
        "seed": int(seed),
        "warmup": int(warmup),
    }
)
json.dump(rec, open(out, "w"))
print(
    f"{out}: {1e3 * np.median(rec['step_s']):.2f} ms/MCS (median), load {rec['load_s']:.1f}s, "
    f"warmup {rec['warmup_s']:.1f}s"
)
