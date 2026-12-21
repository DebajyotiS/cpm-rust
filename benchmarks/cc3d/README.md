# cpm-rust against CompuCell3D

Benchmarks and a physics check of `cpm.CPM` and the morphogenesis engine against CompuCell3D (CC3D) 4.9.0, from the same starting label image, on one core. The results below were recorded on a 2-core cloud VM on 21 December 2026. Timings on that VM varied by about 15% from run to run, so the tables report medians over seeds.

## Setup

CC3D's simulation core is the `cc3d` package on the `compucell3d` conda channel (the `compucell3d` package adds the GUI, which is not needed):

```bash
micromamba create -p ./cc3d-env -c compucell3d -c conda-forge "cc3d=4.9.0" python=3.12 scipy matplotlib
cargo build -p cpm-core --release --examples   # bench_cpm_from_labels, bench_morphogenesis_from_labels
CC3D_PYTHON=$PWD/cc3d-env/bin/python ./cc3d-env/bin/python benchmarks/cc3d/drive.py sort
./cc3d-env/bin/python benchmarks/cc3d/analyse.py   # tables and figures in out/report
```

`drive.py` runs one plan (`blob`, `sort`, `steady`, `grow`, `cyst`), skips jobs that already have output, and logs to `out/<plan>.log`. A full run of all five plans takes about five hours on two cores.

## What is compared

| | CC3D | `cpm.CPM` | morphogenesis engine |
|---|---|---|---|
| Start | `PIFInitializer` from the shared image | explicit lattice | `Morphogenesis::load_labels` |
| Energy | Volume + Contact, `NeighborOrder` 2 (18 neighbours) | volume + adhesion, `"eighteen"`, interface term off | volume + contact, biology off; `wide_stencil` 1 (80 weighted neighbours), 0 (26 weighted) or 2 (unweighted 18) |
| Copies | `NeighborOrder` 1, T = 1 | von Neumann, T = 1 | faces, T = 1 |
| Sampling | `MetropolisAlgorithm` Fast: uniform over the box | `uniform` or `edge_list` | interface sites |
| Connectivity | none, or `ConnectivityGlobal` | always (simple-point table) | always (simple-point table) |

The engine's contact weights are normalised to 3 per unit area, so its `J` values are CC3D's multiplied by `Stencil::reference_scale` (1.914 in 3D). With `wide_stencil = 2` this makes every pair cost exactly `J`.

`init.py` packs N cells of about 500 sites into a ball (Voronoi regions of random seeds, each cut to its largest face-connected piece, then regrown one simple point at a time so that every cell is a ball: digitising Voronoi cells in a sphere leaves tunnels through a few of them, and both cpm-rust engines refuse such a start). `measures.py` computes the energy, the heterotypic contact fraction and fragmentation the same way for every code's final image.

CC3D's `BoundaryWalker` algorithm made no copies at all in 4.9, with or without `BoundaryPixelTracker`; `List` worked but ran 12 times slower than `Fast`. Only `Fast` is used.

## Physics: two-type sorting (plan `sort`)

256 cells, 96³, 5 seeds, each seed from the same image in every code. A is more cohesive than B; B wets the medium better and engulfs A.

| | heterotypic fraction at 200 MCS | at 1000 MCS | ms/MCS |
|---|---|---|---|
| start | 0.513 | | |
| CC3D | 0.427 ± 0.011 | 0.402 ± 0.013 | 69 |
| CC3D + `ConnectivityGlobal` | 0.424 ± 0.011 | 0.402 ± 0.012 | 411 |
| `cpm.CPM` uniform | 0.427 ± 0.011 | 0.403 ± 0.013 | 30 |
| `cpm.CPM` edge_list | 0.425 ± 0.011 | 0.401 ± 0.014 | 5.7 |
| morphogenesis, `wide_stencil = 2` | 0.427 ± 0.012 | 0.401 ± 0.013 | 7–13 |
| morphogenesis, `wide_stencil = 1` | 0.325 ± 0.014 | 0.256 ± 0.017 | 25 |

Paired differences from CC3D at 1000 MCS: `cpm.CPM` uniform +0.0010 ± 0.0019, edge_list −0.0012 ± 0.0017, morphogenesis on the reference stencil −0.0015 ± 0.0024 (standard errors over seeds). Energies agree to 0.2%. These fractions are from the run after the topology fix, in which both cpm-rust engines also check the gaining cell; the ms/MCS column is from the earlier run on an otherwise idle machine, since the later one shared the CPU. The fix left the cost per attempt unchanged within noise. The wide stencil is a different discretisation and sorts faster; the same `J` does not give the same dynamics on it.

## Cost per MCS (plan `blob`)

One cohesive type, ms per MCS, median over 3 seeds (CC3D with connectivity: 1 seed at 4096 cells). Boxes sized for 25% occupancy.

| cells | CC3D | CC3D + connectivity | `cpm.CPM` uniform | `cpm.CPM` edge_list | morph. wide | morph. 26 |
|---|---|---|---|---|---|---|
| 64 | 8.3 | 69 | 3.5 | 1.7 | 5.6 | 2.2 |
| 256 | 51 | 310 | 17.5 | 5.7 | 23 | 8.4 |
| 1024 | 292 | 1496 | 100 | 31 | 140 | 44 |
| 4096 | 2062 | 6954 | 824 | 234 | 728 | 342 |

256 cells in a growing box:

| box | CC3D | CC3D + connectivity | `cpm.CPM` uniform | `cpm.CPM` edge_list | morph. wide | morph. 26 |
|---|---|---|---|---|---|---|
| 80³ | 51 | 310 | 17.5 | 5.7 | 23 | 8.4 |
| 112³ | 116 | 501 | 31 | 5.8 | 24 | 9.1 |
| 160³ | 501 | 888 | 214 | 5.7 | 25 | 8.7 |
| 224³ | 2009 | 2284 | 902 | 6.9 | 23 | 9.1 |

These were timed over MCS 10–30 of a relaxing blob. After 500 MCS of warm-up (plan `steady`), every variant was within about 20% of these values.

Fixed costs per process or run: the 3D simple-point table takes about 20 s, once per process, in both cpm-rust engines; `cpm.CPM`'s explicit loader took 74 s for 4096 cells; CC3D reads its final state back through Python in up to 21 s (outside the timings).

## Growth and lumens (plans `grow`, `cyst`)

From one cell. CC3D runs `run_cc3d_grow.py`, a port of the engine's growth, division, pump, leak, lumen opening and lumen fusion as Python steppables. It has no per-face polarity and divides in random planes, so the cyst is the same kind of model, not the same model.

| | CC3D | CC3D + connectivity | morphogenesis |
|---|---|---|---|
| 1 → 256 cells, 96³, wall s | 172–190 | 439 | 17–19 (wide), 6–7 (26) |
| 1 → 80-cell cyst, 100³, wall s | 321–382 | 614 | 18–19 |
| cyst lumen fraction at 80 cells | 0.37–0.39 | 0.44 | 0.34–0.37 |

The morphogenesis times exclude the 20 s table build. The morphogenesis columns were rerun after the topology fix. Before it, growth took 18 s and the cyst lumen fraction was 0.36–0.37; the CompuCell3D runs did not need repeating.

## Where the time goes

`perf` profiles at 256 cells, 80³:

* CC3D without connectivity (46 ms/MCS): 50% in `Potts3D::metropolisFast`, 12% in `ContactPlugin::changeEnergy`, 9% in `Field3DImpl::get`, about 10% in `BoundaryStrategy` neighbour lookups, 9% in the Mersenne Twister.
* CC3D with `ConnectivityGlobal` (351 ms/MCS): 42% in the plugin, mostly in `std::set<Point3D>` operations, and 5% in `malloc` and `free`.
* `cpm.CPM` uniform (22 ms/MCS): the attempt (53%), site choice and random numbers (20%) and the energy change (11%), all inlined.
* Morphogenesis, wide stencil (23 ms/MCS): the attempt (43%) and the per-neighbour contact price over its 80 neighbours (41%).

The gap has four parts: uniform sampling over empty box against sampling the interface, a global connectivity search against a table lookup, steppables in Python against compiled biology, and, at equal algorithms, a 2–3 times faster attempt. The VM exposes no hardware counters, so cache effects were not measured.
