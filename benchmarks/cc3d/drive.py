"""Resumable driver: runs every (config, variant, seed) job in a plan, serially.

Usage: CC3D_PYTHON=/path/to/env/bin/python python drive.py PLAN
  PLAN: blob (cost vs cell number and box), sort (physics check), steady (long
  warm-up), grow (growth with division), cyst (lumen, CC3D port in steppables)
Skips jobs whose output JSON exists. Logs to out/<plan>.log.
"""

import os
import subprocess
import sys
import time

# The interpreter of the environment that has CompuCell3D (cc3d), numpy and scipy.
PY = os.environ.get("CC3D_PYTHON", sys.executable)
HERE = os.path.dirname(os.path.abspath(__file__))
plan = sys.argv[1]

VARIANTS = {
    "cc3d_fast": ["run_cc3d.py", "Fast", "0"],
    "cc3d_conn": ["run_cc3d.py", "Fast", "1"],
    "cpm_uniform": ["run_cpm.py", "uniform"],
    "cpm_edge": ["run_cpm.py", "edge_list"],
    "morph_wide": ["run_morph.py", "1"],
    "morph_26": ["run_morph.py", "0"],
    "morph_ref": ["run_morph.py", "2"],
}

jobs = []
if plan == "blob":
    configs = [(64, 52), (256, 80), (1024, 128), (4096, 202), (256, 112), (256, 160), (256, 224)]
    for n, L in configs:
        for seed in (1, 2, 3):
            for v in VARIANTS:
                if v == "morph_ref":
                    continue  # a validation variant; sort covers it
                if v == "cc3d_conn" and n == 4096 and seed > 1:
                    continue  # ~15 s/MCS: one seed is enough for its cost
                warm, mcs = 10, (10 if n == 4096 else 20)
                jobs.append(("blob", n, L, seed, v, warm, mcs))
elif plan == "steady":  # long warm-up: is the early-MCS cost representative?
    for seed in (1, 2):
        for v in VARIANTS:
            if v != "morph_ref":
                jobs.append(("blob", 256, 80, seed, v, 500, 50))
elif plan == "sort":
    for seed in (1, 2, 3, 4, 5):
        for v in ("cc3d_fast", "cc3d_conn", "cpm_uniform", "cpm_edge", "morph_wide", "morph_ref"):
            for horizon in (200, 1000):
                jobs.append(("sort", 256, 96, seed, v, 0, horizon))

GROW = {
    "cc3d_fast": ["run_cc3d_grow.py", "0"],
    "cc3d_conn": ["run_cc3d_grow.py", "1"],
    "morph_wide": ["run_morph_grow.py", "1"],
    "morph_26": ["run_morph_grow.py", "0"],
}
if plan in ("grow", "cyst"):
    n, L, V, max_mcs = (256, 96, 500, 9000) if plan == "grow" else (80, 100, 450, 12000)
    variants = ["cc3d_fast", "cc3d_conn", "morph_wide"] + (["morph_26"] if plan == "grow" else [])
    os.makedirs(f"{HERE}/out/{plan}", exist_ok=True)
    log = open(f"{HERE}/out/{plan}.log", "a")
    for seed in (1, 2, 3):
        for v in variants:
            if v == "cc3d_conn" and seed > 1:
                continue
            prefix = f"{HERE}/init/one_V{V}_L{L}_s{seed}"
            if not os.path.exists(prefix + "_labels.npy"):
                subprocess.run(
                    [PY, f"{HERE}/init.py", prefix, "1", str(L), str(seed), "1", str(V)],
                    check=True,
                    capture_output=True,
                )
            out = f"{HERE}/out/{plan}/{plan}_s{seed}_{v}.json"
            if os.path.exists(out):
                continue
            script, opt = GROW[v]
            t = time.time()
            r = subprocess.run(
                [PY, f"{HERE}/{script}", plan, prefix, str(seed), str(n), str(max_mcs), opt, out],
                capture_output=True,
                text=True,
            )
            line = (
                r.stdout.strip().splitlines()[-1]
                if r.returncode == 0
                else "FAILED " + r.stderr[-800:]
            )
            log.write(f"{time.strftime('%H:%M:%S')} {time.time() - t:6.0f}s {line}\n")
            log.flush()
    log.write("PLAN DONE\n")
    sys.exit()

os.makedirs(f"{HERE}/out/{plan}", exist_ok=True)
log = open(f"{HERE}/out/{plan}.log", "a")
for scn, n, L, seed, v, warm, mcs in jobs:
    prefix = f"{HERE}/init/{scn}_n{n}_L{L}_s{seed}"
    if not os.path.exists(prefix + "_labels.npy"):
        subprocess.run(
            [
                PY,
                f"{HERE}/init.py",
                prefix,
                str(n),
                str(L),
                str(seed),
                "2" if scn == "sort" else "1",
            ],
            check=True,
            capture_output=True,
        )
    out = f"{HERE}/out/{plan}/{scn}_n{n}_L{L}_s{seed}_{v}_m{mcs}.json"
    if os.path.exists(out):
        continue
    script, *opt = VARIANTS[v]
    t = time.time()
    r = subprocess.run(
        [PY, f"{HERE}/{script}", scn, prefix, str(seed), str(warm), str(mcs), *opt, out],
        capture_output=True,
        text=True,
    )
    line = r.stdout.strip().splitlines()[-1] if r.returncode == 0 else "FAILED " + r.stderr[-500:]
    log.write(f"{time.strftime('%H:%M:%S')} {time.time() - t:6.0f}s {line}\n")
    log.flush()
log.write("PLAN DONE\n")
