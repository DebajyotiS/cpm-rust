"""Analysis of the CC3D vs cpm-rust benchmarks. Writes out/report/*."""

import glob
import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from measures import energy, fragments, hetero_frac, outer_frac, volumes  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = f"{HERE}/out/report"
os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Fixed slot order; colour follows the variant, never its rank.
STYLE = {
    "cc3d_fast": ("CC3D (no connectivity)", "#257de0", "o", "-"),
    "cc3d_conn": ("CC3D + ConnectivityGlobal", "#257de0", "o", "--"),
    "cpm_uniform": ("cpm.CPM uniform", "#f47230", "s", "-"),
    "cpm_edge": ("cpm.CPM edge_list", "#f47230", "s", "--"),
    "morph_wide": ("morphogenesis, wide stencil", "#00b894", "^", "-"),
    "morph_26": ("morphogenesis, 26-nbr stencil", "#00b894", "^", "--"),
    "morph_ref": ("morphogenesis, reference stencil", "#00b894", "^", ":"),
}
ORDER = list(STYLE)
lines = []


def say(s=""):
    print(s)
    lines.append(s)


def style_axes(a):
    a.grid(True, color=GRID, lw=0.6)
    a.set_axisbelow(True)


plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": INK2,
        "axes.labelcolor": INK,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)

# ---------------------------------------------------------------- benchmark 1
rx = re.compile(r"blob_n(\d+)_L(\d+)_s(\d+)_(\w+?)_m(\d+)\.json")
blob = {}
for f in glob.glob(f"{HERE}/out/blob/*.json"):
    n, L, seed, v, _ = rx.search(f).groups()
    j = json.load(open(f))
    blob.setdefault((int(n), int(L), v), []).append(j)


def med_ms(js):
    return float(np.median([1e3 * np.median(j["step_s"]) for j in js]))


def spread(js):
    vals = [1e3 * np.median(j["step_s"]) for j in js]
    return min(vals), max(vals)


say("BENCHMARK 1: packed blob, volume + 18-nbr contact, T=1, 1 core")
say("ms per MCS: median over seeds of the per-run median (min-max over seeds)")
configs = sorted({(n, L) for n, L, _ in blob})
header = "N, L, sites, occupancy | " + " | ".join(ORDER)
say(header)
for n, L in configs:
    occ = n * 500 / L**3
    row = []
    for v in ORDER:
        js = blob.get((n, L, v))
        if js:
            lo, hi = spread(js)
            row.append(f"{med_ms(js):.1f} ({lo:.1f}-{hi:.1f}, n={len(js)})")
        else:
            row.append("-")
    say(f"{n}, {L}, {L**3:.2e}, {occ:.3f} | " + " | ".join(row))

say("\nSpeed-up of each code over CC3D without connectivity (same config):")
for n, L in configs:
    base = blob.get((n, L, "cc3d_fast"))
    if not base:
        continue
    b = med_ms(base)
    say(
        f"N={n} L={L}: "
        + ", ".join(
            f"{v} {b / med_ms(blob[(n, L, v)]):.2f}x" for v in ORDER[1:] if (n, L, v) in blob
        )
    )

say("\nFixed costs per run (median over runs), seconds:")
for v in ORDER:
    for key in ("load_s", "warmup_s", "read_s"):
        vals = [
            (n, L, j[key]) for (n, L, vv), js in blob.items() if vv == v for j in js if key in j
        ]
        if vals:
            biggest = max(vals, key=lambda t: t[1])
            say(
                f"  {v} {key}: median {np.median([x[2] for x in vals]):.1f}, at largest box "
                f"(N={biggest[0]}, L={biggest[1]}) {biggest[2]:.1f}"
            )

# Figure 1
fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), dpi=150)
for a in ax:
    style_axes(a)
conf_n = sorted([(n, L) for n, L in configs if abs(n * 500 / L**3 - 0.25) < 0.03])
conf_L = sorted([(n, L) for n, L in configs if n == 256])
for v in ORDER:
    label, color, mk, ls = STYLE[v]
    pts = [(n, med_ms(blob[(n, L, v)])) for n, L in conf_n if (n, L, v) in blob]
    if pts:
        ax[0].plot(*zip(*pts), marker=mk, ls=ls, color=color, label=label, ms=5, lw=1.5)
    pts = [(L**3, med_ms(blob[(n, L, v)])) for n, L in conf_L if (n, L, v) in blob]
    if pts:
        ax[1].plot(*zip(*pts), marker=mk, ls=ls, color=color, label=label, ms=5, lw=1.5)
ax[0].set(
    xscale="log",
    yscale="log",
    xlabel="cells N (box sized for 25% occupancy)",
    ylabel="wall time per MCS (ms)",
    title="Cost per MCS vs cell number",
)
ax[0].set_xticks([64, 256, 1024, 4096], ["64", "256", "1024", "4096"])
ax[1].set(
    xscale="log",
    yscale="log",
    xlabel="box sites L³ (256 cells, L = 80…224)",
    ylabel="wall time per MCS (ms)",
    title="Cost per MCS vs box size",
)
ax[0].legend(frameon=False, fontsize=8)
fig.suptitle("Benchmark 1: packed blob, same start in every code, 1 core", color=INK)
fig.tight_layout()
fig.savefig(f"{OUT}/bench1_blob.png")
plt.close(fig)

# ---------------------------------------------------------------- benchmark 2
rx2 = re.compile(r"sort_n256_L96_s(\d+)_(\w+?)_m(\d+)\.json")
sort = {}
for f in glob.glob(f"{HERE}/out/sort/*.json"):
    seed, v, m = rx2.search(f).groups()
    fin = np.load(f[:-5] + "_final.npy")
    ft = np.load(f[:-5] + "_final_types.npy")
    j = json.load(open(f))
    sort.setdefault((v, int(m)), []).append(
        {
            "seed": int(seed),
            "E": energy("sort", fin, ft),
            "het": hetero_frac("sort", fin, ft),
            "outB": outer_frac("sort", fin, ft),
            "frag": fragments(fin),
            "vol": volumes(fin).mean(),
            "ms": 1e3 * np.median(j["step_s"]),
        }
    )
if sort:
    init = [np.load(p) for p in sorted(glob.glob(f"{HERE}/init/sort_n256_L96_s*_labels.npy"))]
    it = [
        np.r_[-1, np.load(p)] for p in sorted(glob.glob(f"{HERE}/init/sort_n256_L96_s*_types.npy"))
    ]
    say("\nBENCHMARK 2: two-type sorting, 256 cells, 96^3, 5 seeds, same start per seed")
    het0 = np.mean([hetero_frac("sort", a, b) for a, b in zip(init, it)])
    out0 = np.mean([outer_frac("sort", a, b) for a, b in zip(init, it)])
    say(f"start: heterotypic fraction {het0:.3f}, B share of outer surface {out0:.3f}")
    say(
        "variant, MCS | heterotypic contact fraction | B share of outer surface | energy"
        " | fragmented cells | ms/MCS"
    )

    def mean_sd(rs, k, digits=3):
        vals = [r[k] for r in rs]
        return f"{np.mean(vals):.{digits}f} ± {np.std(vals, ddof=1):.{digits}f}"

    for v, m in sorted(sort, key=lambda k: (k[1], ORDER.index(k[0]))):
        rs = sort[(v, m)]
        frag = np.mean([r["frag"] for r in rs])
        ms = np.median([r["ms"] for r in rs])
        say(
            f"{v}, {m} | {mean_sd(rs, 'het')} | {mean_sd(rs, 'outB')} | {mean_sd(rs, 'E', 0)}"
            f" | {frag:.1f} | {ms:.1f} (n={len(rs)})"
        )
    # paired difference CC3D vs cpm.CPM at 1000 MCS
    for v in ("cpm_uniform", "cpm_edge", "morph_wide", "morph_ref", "cc3d_conn"):
        a = {r["seed"]: r for r in sort.get(("cc3d_fast", 1000), [])}
        b = {r["seed"]: r for r in sort.get((v, 1000), [])}
        common = sorted(set(a) & set(b))
        if len(common) >= 2:
            d = np.array([b[s]["het"] - a[s]["het"] for s in common])
            say(
                f"paired difference in heterotypic fraction at 1000 MCS, {v} - cc3d_fast: "
                f"{d.mean():+.4f} ± {d.std(ddof=1) / np.sqrt(len(d)):.4f} (SE, n={len(d)})"
            )

# ------------------------------------------------------------ benchmarks 3, 4
for plan, title in (
    ("grow", "growth with division to 256 cells, 96³"),
    ("cyst", "cyst with lumen to 80 cells, 100³"),
):
    runs = {}
    for f in glob.glob(f"{HERE}/out/{plan}/{plan}_s*_*.json"):
        seed, v = re.search(rf"{plan}_s(\d+)_(\w+)\.json", f).groups()
        j = json.load(open(f))
        j["file"] = f
        runs.setdefault(v, []).append(j)
    if not runs:
        continue
    say(f"\nBENCHMARK {3 if plan == 'grow' else 4}: {title}")
    say(
        "variant: final cells at MCS | wall s to finish (excl. first 50 MCS)"
        " | ms/MCS over the last 500 MCS | lumens, lumen volume"
    )
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    for a in ax:
        style_axes(a)
    for v in ORDER:
        if v not in runs:
            continue
        label, color, mk, ls = STYLE[v]
        for i, j in enumerate(sorted(runs[v], key=lambda j: j["seed"])):
            b = np.array(j["blocks"], dtype=float)
            wall = b[1:, 4].sum()
            tail = b[-10:, 4].sum() / (b[-1, 0] - b[-11, 0]) * 1e3 if len(b) > 11 else float("nan")
            extra = ""
            if plan == "cyst":
                fin = np.load(j["file"][:-5] + "_final.npy")
                kinds = np.load(j["file"][:-5] + "_final_kinds.npy")
                k = kinds[fin]
                lum, cel = (k == 2).sum(), (k == 1).sum()
                extra = f" | lumen fraction {lum / (lum + cel):.3f}"
            say(
                f"{v} seed {j['seed']}: {int(b[-1, 1])} cells at MCS {int(b[-1, 0])}"
                f" | {wall:.0f} | {tail:.1f} | {int(b[-1, 2])}, {int(b[-1, 3])}{extra}"
            )
            ms = b[1:, 4] / 50 * 1e3
            hollow = ls == "--"
            ax[0].plot(
                b[1:, 1],
                ms,
                ls="none",
                marker=mk,
                ms=3.5 if hollow else 2.5,
                alpha=0.6,
                color=color,
                label=label if i == 0 else None,
                mfc="none" if hollow else color,
                mec=color if hollow else "none",
            )
            ax[1].plot(
                b[:, 0],
                np.cumsum(np.r_[0, b[1:, 4]]),
                ls=ls,
                color=color,
                lw=1.3,
                label=label if i == 0 else None,
            )
    ax[0].set(
        xscale="log",
        yscale="log",
        xlabel="cells",
        ylabel="wall time per MCS (ms)",
        title="Cost per MCS as the tissue grows",
    )
    ax[1].set(xlabel="MCS", ylabel="cumulative wall time (s)", title="Wall time to grow")
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"Benchmark {3 if plan == 'grow' else 4}: {title}, same start, 1 core", color=INK)
    fig.tight_layout()
    fig.savefig(f"{OUT}/bench{3 if plan == 'grow' else 4}_{plan}.png")
    plt.close(fig)

open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
