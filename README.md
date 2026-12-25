# cpm

```
 ██████╗██████╗ ███╗   ███╗      ██████╗ ██╗   ██╗███████╗████████╗
██╔════╝██╔══██╗████╗ ████║      ██╔══██╗██║   ██║██╔════╝╚══██╔══╝
██║     ██████╔╝██╔████╔██║█████╗██████╔╝██║   ██║███████╗   ██║
██║     ██╔═══╝ ██║╚██╔╝██║╚════╝██╔══██╗██║   ██║╚════██║   ██║
╚██████╗██║     ██║ ╚═╝ ██║      ██║  ██║╚██████╔╝███████║   ██║
 ╚═════╝╚═╝     ╚═╝     ╚═╝      ╚═╝  ╚═╝ ╚═════╝ ╚══════╝   ╚═╝
```

![Rust](https://img.shields.io/badge/rust-1.85%2B-orange?logo=rust&logoColor=white)
![Python](https://img.shields.io/badge/python-3.9%2B-blue?logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A Cellular Potts Model (CPM) simulator for organoids. The computational core (`cpm-core`) is pure Rust and generic over 2D and 3D spatial dimensions from a single implementation. Python bindings (`cpm-py`) expose the engine through a user-facing Python package (`python/cpm`).

The simulator serves as a forward model for simulation-based inference (TMNRE) on organoid imaging data:

$$\theta \longrightarrow \text{stochastic CPM dynamics} \longrightarrow y$$

Here, $\theta$ is a vector of biophysical parameters (adhesion energies, volume/interface stiffnesses, etc), and $y$ is a vector of summary statistics compared against experimental images. Correctness and auditability take priority over speed or biological complexity.

## Two engines

| | `cpm.CPM` | `cpm.grow` |
|---|---|---|
| Use it for | Sorting and layering of a fixed set of cells | Organoids that grow, open lumens, or meet other cells such as T cells |
| Number of cells | Fixed | Changes through division, death and arrivals |
| Starts from | Many placed cells | One cell, or a few founders |
| Lumens | Regions of medium | Objects of their own, with a pump and a leak |
| Parameters during a run | Constant | Can follow a schedule |
| Signalling | None | Boolean (MaBoSS) or ODE (SBML) networks in each cell, diffusing fields, rules in Python |
| Validation | Exact-Boltzmann tests and a brute-force checker | Energy recomputed from scratch in tests; sorting matches `cpm.CPM` and CompuCell3D on a shared stencil; presets tuned by eye, not fitted to data |
| Guide | [Quickstart](#quickstart) | [Growing an organoid](#growing-an-organoid) |

## Example

These are the actual simulated lattice, pixel-for-pixel, not a schematic, produced by `notebooks/2d_organoid_demo.ipynb` and `notebooks/3d_organoid_demo.ipynb`.

**2D differential adhesion sorting.** Four cell types start scattered and self-organize under differential adhesion alone:

![2D differential adhesion sorting: four cell types settling from a scattered initial state into sorted domains](assets/images/2d_sorting_demo.png)

**3D organoid, cross-section.** The same dynamics generalize to 3D from the same Rust engine (dimensionality follows from the length of `grid`):

![3D organoid cross-section through a settled tissue, colored by cell type](assets/images/3d_organoid_slice.png)

See the notebooks for the full runs, including interactive 3D isosurface rendering and lumen-formation checks.

## Notebooks

* `notebooks/2d_organoid_demo.ipynb`: differential adhesion sorting in 2D. Start here for parameters and initialization basics.
* `notebooks/3d_organoid_demo.ipynb`: nested-layer organoid formation in 3D, including V*/I* calibration and explicit placement.
* `notebooks/batch_execution_demo.ipynb`: `theta` vectors and `run_batch`, for parameter sweeps and building SBI training sets.
* `notebooks/performance_demo.ipynb`: what settings to pick for your grid size, dimension, and compute budget. Start here if you want to know how fast a run will be, or whether `proposal="edge_list"` or `run_batch` will actually help.

## Quickstart

```python
import cpm

# Initialize simulation grid
sim = cpm.CPM(
    grid=(30, 30),
    boundary="periodic",
    seed=1,
    copy_neighborhood="von_neumann",
    connectivity_neighborhood="von_neumann",
)

# Configure cell types and parameters
sim.register_cell_type(
    name="epithelial",
    target_volume=50,
    target_interface=75,
    lambda_volume=10.0,
    lambda_interface=2.0,
)
sim.add_cells(cell_type="epithelial", n=5)

# Set symmetric contact energy matrix (index 0 is medium)
sim.set_adhesion([[0.0, 5.0], [5.0, 2.0]])

# Run simulation
result = sim.run(burn_in_mcs=5000, readout_mcs=5000, sampling_interval_mcs=100)

print(f"Density: {result.metadata.derived_phi}")
print(f"Status: {result.status.kind}")

# Access summary metrics from the last sample
sample = result.samples[-1]
print(sample.volume)
print(sample.centroid)

```

Use `cpm.cells_for_density` to calculate cell count for a target packing density $\phi$:

```python
n_cells = cpm.cells_for_density(grid=(64, 64, 64), target_volume=1048, phi=0.8)

```

Need `cpm` installed first? See [Installation & Setup](#installation--setup) below. For the full list of configuration options and what you need to set to get an organoid, see [Configuration Reference](#configuration-reference).

## Growing an organoid

![Cutaway 3D renders of three simulations: a hollow cyst, an organoid with several lumens, and T cells attacking an organoid](assets/images/morphogenesis_demo.png)

Cutaway renders of simulated label images, from the code below: a [cyst](#presets), an organoid with [several lumens](#several-lumens), and [T cells](#several-cell-types-t-cells) attacking one. Epithelium is blue, lumen gold, T cells red; orange cells are damaged and grey ones are dying.

### First run

This grows a 2D cyst from one cell in a few seconds:

```python
import cpm

run = cpm.grow((220, 220), seed=1, max_cells=16, sample_every=500, **cpm.PRESETS_2D["cyst"])

print(run.status)                  # "Ok", or the first warning
print(run.final.n_cells)           # 16
print(run.final.lumen_fraction())  # share of the tissue that is lumen
```

To look at it:

```python
import matplotlib.pyplot as plt
import numpy as np

last = run.final
picture = np.full(last.labels.shape, np.nan)  # matrix stays blank
for i, lumen in zip(last.ids, last.is_lumen):
    picture[last.labels == i] = -5 if lumen else i % 10
plt.imshow(picture, cmap="viridis")
plt.axis("off")
plt.savefig("cyst.png")
```

In 3D, a cyst of 80 cells in a `(150, 150, 150)` box takes about a minute on one core. Choose a box clearly wider than the finished tissue, and a large `sample_every`, because every snapshot keeps its own label image.

### What happens in a run

1. **Growth.** Cells grow and divide until there are `max_cells`, or until `max_mcs` runs out.
2. **Tail.** Division stops and the run continues for `tail_mcs`. Recruits arrive in this phase.

| Argument | Meaning | Default |
|---|---|---|
| `grid` | Box size in sites; its length picks 2D or 3D | required |
| `seed` | Same seed and model, same result | required |
| `max_cells` | Cell number at which growth stops | 32 |
| `max_mcs` | Hard limit on the length of the run | 40,000 |
| `tail_mcs` | MCS to continue after `max_cells` | 1,000 |
| `sample_every` | Keep a snapshot every so many MCS; 0 keeps only the last | 0 |

All times are in Monte Carlo steps (MCS). One MCS is one attempted copy per site on average. **MCS are not calibrated to real time.** To convert, match a measured rate, such as the cell cycle or the speed of a migrating cell.

### Presets

`cpm.PRESETS_2D` has `cyst`, `solid` and `columnar`. `cpm.PRESETS_3D` has `cyst`, `solid`, `stretched`, `tall`, `lopsided`, `folded` and `multilumen`. A preset is a plain dict of parameters, so you can change any of them:

```python
params = {**cpm.PRESETS_3D["cyst"], "pump_pressure": 0.4, "pump_pressure_mature": 0.4}
run = cpm.grow((150, 150, 150), seed=1, max_cells=40, **params)
```

Presets give typical shapes, and some seeds come out differently. Check several seeds before you rely on one. Five parameters have a `_mature` twin, which replaces the first value after a cell has lined a lumen for a while. Set both if you want one constant value.

`grow_many` runs several jobs in parallel, one per core:

```python
jobs = [(seed, cpm.PRESETS_2D["cyst"]) for seed in range(4)]
runs = cpm.grow_many((220, 220), jobs, max_cells=16)
print([round(r.final.lumen_fraction(), 2) for r in runs])
```

### Several cell types: T cells

`cpm.Tissue` describes a tissue with more than one cell type. Each type has its own full set of parameters:

```python
epithelium = {**cpm.PRESETS_3D["cyst"], "secretion": 0.2, "alarm": 0.8}
attack = cpm.Tissue(
    types={"epithelium": epithelium, "t_cell": cpm.T_CELL_3D},
    shared={"attractant_range": 40, "attractant_half": 0.05},
    adhesion={("epithelium", "t_cell"): 0.8},
    recruits=[("t_cell", 16, 1500)],  # 16 T cells, 1500 MCS after max_cells
)
run = cpm.grow((150, 150, 150), seed=1, tissue=attack, max_cells=80, tail_mcs=20_000)

print(run.history.living[-1])  # cells not yet dying: [epithelium, t_cell]
print(run.history.deaths[-1])  # deaths so far, by type
```

This one takes about ten minutes. Lower `tail_mcs` for a first look.

| Field | Meaning |
|---|---|
| `types` | Name to parameters. The first type founds the tissue unless you set `founders`. |
| `shared` | Parameters of the lumen, matrix and attractant, common to all types |
| `adhesion` | Contact energy of a pair of types. **Lower sticks better.** Default: the mean of the two `j_cell_cell`. |
| `fate` | `{("stem", "secretory"): 0.1}` makes each daughter of a stem cell secretory with probability 0.1 |
| `founders`, `founder_spacing` | Cells at the start, and their distance in cell diameters |
| `recruits` | `(type, number, MCS after max_cells)` for cells that arrive from outside |
| `schedule` | Parameters that change during the run, see [Schedules](#schedules) |

How the T cells work: they crawl (`lambda_act`), follow the signal that epithelium gives off (`chemotaxis`, `secretion`, and `alarm` once it is damaged), and damage what they touch (`kill_rate`). A cell dies when its damage reaches 1. `kill_faces` caps the speed of one killer and `kill_capacity` the number of kills in it. They divide only while touching a target (`antigen_driven`) and die at `death_rate`.

### Several lumens

Let a few founders start apart, so that each grows its own cyst before they meet, and keep the walls between lumens from tearing:

```python
walls = {
    **cpm.PRESETS_3D["cyst"],
    "pump_pressure": 1.4,  # lower for smaller lumens
    "pump_pressure_mature": 1.4,
    "seals_lumens": 1,
}
several = cpm.Tissue(
    types={"epithelium": walls}, founders={"epithelium": 4}, founder_spacing=2.0
)
run = cpm.grow((150, 150, 150), seed=36, tissue=several, max_cells=80)
print(run.final.lumen_volumes)
```

`seals_lumens` is a rule that you impose, not something the model predicts; `wall_tear_energy` is the continuous alternative, a barrier that walls give way to when the drive to merge outweighs it. Without it, lumens that meet usually merge. With it, they can still merge where a wall cell dies, and a small lumen can still shrink away.

### Cell domains

Each cell has an apical, a lateral and a basal domain, set by its polarity vector. A site is apical when its direction from the cell's centre lies within the cone of `apical_cos` around the polarity, basal when it lies within the cone of `basal_cos` around the opposite direction, and lateral otherwise. With `basal_cos = -1`, the default, there is no lateral class and everything outside the apical cone is basal, as in earlier versions.

Faces against the matrix and against a lumen are priced by their domain. Between two cells, the five `j_apical_apical` ... `j_basal_basal` offsets are added to the type adhesion according to the domains of the two faces; lateral against lateral gets none. This plays the role of the sub-cellular compartments in CompuCell3D models, without extra objects per cell. With all offsets at 0, cell-cell contact ignores domains and costs nothing extra. With any offset on, each attempt costs about 50% more.

`Snapshot.domains` gives each cell site's domain by the same rule (names in `cpm.DOMAIN_NAMES`), so the domains can be drawn:

```python
import matplotlib.pyplot as plt

p = {**cpm.PRESETS_3D["cyst"], "apical_cos": 0.81, "basal_cos": 0.62}
s = cpm.grow((150, 150, 150), seed=1, max_cells=80, tail_mcs=0, **p).final
k = s.domains.shape[2] // 2
plt.imshow(s.domains[:, :, k].T, origin="lower", cmap="Set2")  # 0 none, 1 apical, 2 lateral, 3 basal
```

The apical cone does more than set energies: lumens pump only through apical faces and open only between two apical faces. Narrowing it to give a realistic apical share of the surface (`apical_cos = 0.81`, `basal_cos = 0.62` give about 14% apical, 66% lateral and 20% basal on the 3D cyst) cuts pumping and nucleation. In the multilumen preset, lumens then stayed below 100 sites until `pump_rate` and `nucleation_rate` were raised 2.4-fold and `j_lateral_lumen` and `j_basolateral_lumen` brought down to 4/3 of `j_apical_lumen`.

### Schedules

Any rate, strength, contact energy or switch can change during a run:

```python
def cyst(*schedule):
    return cpm.Tissue(types={"epithelium": cpm.PRESETS_2D["cyst"]}, schedule=schedule)

pump_off = [
    cpm.Change("epithelium", name, 0.0, at=1000, since="max_cells", ramp=500)
    for name in ("pump_pressure", "pump_pressure_mature")
]
control, treated = cpm.grow_many(
    (220, 220), [(1, cyst()), (1, cyst(*pump_off))], max_cells=16, tail_mcs=5000
)
print(control.final.lumen_fraction(), treated.final.lumen_fraction())
print(treated.applied_at)  # the MCS at which each change took hold
```

* `Change(target, name, value, at, since="start", ramp=0)`. The target is a cell type, `"shared"`, or a pair of types, whose only `name` is `"adhesion"`.
* `since` is `"start"`, `"max_cells"` or `"recruits"` (the first arrival).
* A rate or strength of 0 turns a mechanism off. The switches `seals_lumens`, `divides`, `antigen_driven` and `polarity_cue` take 0 or 1 and no ramp.
* Until the change, a run is identical to the unscheduled run with the same seed. The two form a controlled pair, as above.
* A change leaves existing state alone: damaged cells stay damaged, and open lumens stay open.
* `cycle_mcs`, `target_volume` and `size_noise` act on cells born after the change. A schedule cannot restart growth after `max_cells`.

### Signalling networks

A cell type can run a stochastic Boolean network in MaBoSS's format, or ordinary differential equations. The network reads what each cell observes and changes what the cell does. This one stops growth in crowded cells:

```python
contact_inhibition = cpm.BooleanNetwork(
    """
    Node Crowded { rate_up = 0; rate_down = 0; }
    Node Quiescent {
        logic = Crowded;
        rate_up = @logic ? $on : 0;
        rate_down = @logic ? 0 : $off;
    }
    """,
    "$on = 1; $off = 0.2; Crowded.istate = 0; Quiescent.istate = 0;",
    time_per_mcs=0.01,
    inputs={"Crowded": cpm.Input("contact:epithelium", above=80)},
    outputs=[("Quiescent", cpm.Output("growth", on=0.0))],
)
solid = {**cpm.PRESETS_2D["solid"], "cycle_mcs": 800}
tissue = cpm.Tissue(types={"epithelium": solid}, networks={"epithelium": contact_inhibition})
run = cpm.grow((220, 220), seed=1, tissue=tissue, max_cells=60, max_mcs=8000, tail_mcs=0)
print(run.mcs, run.final.node("Quiescent").sum())  # 6871 34; without the network, 60 cells by MCS 5296
```

| | Meaning |
|---|---|
| `time_per_mcs` | Network time that passes per MCS |
| `Input(source, above, scale)` | `source` is `"matrix"`, `"lumen"`, `"contact:<type>"` (faces touching them), `"damage"`, `"volume"` (over birth volume) or `"field:<name>"`. A node is held on while the source is above `above`. A parameter (`"$name"` in a Boolean network) is set to `scale` times the source. |
| `Output(effect, on, off, above)` | `effect` is `"growth"`, `"pump"`, `"contact"`, `"migration"` or `"secretion:<field>"`: a multiplier that is `on` while the node is on and `off` otherwise. `"die"` and `"become:<type>"` act while it is on. For an ODE species, on means above `above`. |

* A Boolean network has at most 64 nodes. Each node flips at `rate_up` or `rate_down`, simulated exactly with Gillespie's algorithm, as in MaBoSS. A node without `istate` starts at random. `BooleanNetwork.from_files("model.bnd", "model.cfg", ...)` reads MaBoSS files.
* `cpm.OdeNetwork(species={"x": (0.0, "k - d * x")}, params={"k": 1, "d": 0.5}, ...)` integrates with RK4 in steps of at most `max_step`. `cpm.OdeNetwork.from_sbml("model.xml", ...)` reads SBML; it needs `pip install python-libsbml`. Events, delays, algebraic rules and `piecewise` are refused.
* Daughters inherit their mother's network state. Give two types the same network object, and a cell that changes between them keeps its state.
* Read the state with `run.final.node("Quiescent")` or `run.final.amount("x")`.

### Diffusing fields

A field is a substance that cells secrete, take up or follow. It settles around the tissue at every update. This one is a nutrient that the tissue consumes, and cells stop growing where it runs low:

```python
oxygen = cpm.Field("oxygen", diffusion=20.0, boundary=1.0, uptake={"epithelium": 0.01})
starving = cpm.BooleanNetwork(
    "Node Fed { rate_up = 0; rate_down = 0; }",
    "Fed.istate = 0;",
    inputs={"Fed": cpm.Input("field:oxygen", above=0.6)},
    outputs=[("Fed", cpm.Output("growth", on=1.0, off=0.0))],
)
tissue = cpm.Tissue(types={"epithelium": solid}, fields=[oxygen], networks={"epithelium": starving})
run = cpm.grow((220, 220), seed=1, tissue=tissue, max_cells=60, max_mcs=8000, tail_mcs=0)
values, spacing = run.final.field("oxygen")
cells = ~run.final.is_lumen
print(run.mcs, values.min(), (run.final.growth_scale[cells] > 0).sum())  # 6201 0.41 23
```

| `Field` argument | Meaning | Default |
|---|---|---|
| `diffusion`, `decay` | The decay length is `sqrt(diffusion / decay)` sites | required, 0 |
| `boundary` | Value outside the region solved around the tissue | 0 |
| `secretion`, `uptake`, `chemotaxis` | Per cell type: amount per MCS, rate per MCS and site of cell volume, pull up the relative gradient | 0 |
| `half` | Concentration at half-maximal sensing | 0.01 |
| `coarse`, `margin` | Grid spacing in sites, and nodes solved beyond the tissue | 4, 4 |

The field is the steady state of `D lap(c) - (decay + uptake) c + secretion = 0`, which assumes diffusion is fast next to cell movement. Cells secrete, take up and sense at their centroid, so at `coarse=4` the field resolves gradients across the tissue, not across one cell. Only the region around the tissue is solved, so a larger box costs nothing extra.

### Rules in Python

For a rule the engine does not have, step the run from Python. `cpm.start` takes the same arguments as `cpm.grow`. Between steps, read the state and change cells:

```python
import numpy as np

run = cpm.start((220, 220), seed=1, max_cells=60, max_mcs=8000, tail_mcs=0, **solid)
while not run.advance(100):
    now = run.now()
    cells = ~now.is_lumen
    inner = np.linalg.norm(now.centroid - now.centroid[cells].mean(axis=0), axis=1) < 20
    if cells.sum() >= 10:
        run.set(now.ids[cells & inner], growth=0.0)
grown = run.finish()
print(grown.final.n_cells, grown.mcs)  # 60 6001
```

`run.set(ids, growth=, pump=, contact=, migration=, secretion={field: value})` sets multipliers, and 1 restores the type's value. `run.become(ids, type)` and `run.kill(ids)` act at once. Python never runs inside the Monte Carlo loop, so a change applies from the next MCS. Stepping without changes gives exactly the run of `cpm.grow` with the same seed.

### Reading the results

| Where | What |
|---|---|
| `run.final`, `run.snapshots` | Tissue at one time |
| `.labels`, `.origin` | Label image cropped to the tissue, and its corner in the grid. 0 is matrix; cells and lumens each have an id. |
| `.ids`, `.is_lumen`, `.type_index`, `.volume`, `.centroid`, `.polarity`, `.damage`, `.is_dying` | One entry per object, all in the order of `.ids` |
| `.n_cells`, `.count("t_cell")`, `.lumen_volumes`, `.lumen_fraction()` | Shortcuts |
| `.node(name)`, `.amount(name)`, `.field(name)` | Network state per object, and a field on its grid |
| `.growth_scale`, `.pump_scale`, `.contact_scale`, `.migration_scale` | Multipliers in effect |
| `.summary()` | 16 named statistics, plus 3 per type when there are several |
| `run.history` | `mcs`, `cells`, `living`, `deaths`, `tissue_volume`, `lumen_volume`, every 50 MCS |
| `run.status`, `run.flags` | Warnings, see [Troubleshooting](#troubleshooting) |
| `run.model_hash` | Changes with the model, the grid or a layout version. It does not include the seed or the run limits. |

### Comparing with data

`cpm.summarise` computes the same statistics on any segmentation with isotropic voxels. Lengths are in cell diameters, so the resolution does not have to match:

```python
segmentation = run.final.labels  # stands in for your own label image
lumen_ids = run.final.ids[run.final.is_lumen]
observed = dict(zip(cpm.summary_names(), cpm.summarise(segmentation, lumen_ids)))
print(observed["lumen_fraction"], observed["wall_thickness"])
```

Compare like with like. If the data are 2D slices, slice the simulation too: `snapshot.summary(snapshot.labels[k])`.

`ThetaSpace` turns chosen parameters into a vector and back, in a fixed order:

```python
space = cpm.ThetaSpace(cyst(), free=["pump_pressure[epithelium]", "leak_rate[epithelium]"])
rng = np.random.default_rng(0)
theta = rng.uniform([0.1, 0.0], [1.0, 0.1], size=(4, 2))
runs = cpm.grow_many((220, 220), [(i, space.model(t)) for i, t in enumerate(theta)], max_cells=16)
x = np.array([list(r.final.summary().values()) for r in runs])
print(theta.shape, x.shape)
```

`cpm.ThetaSpace(tissue).names` lists everything that can be inferred. The value, time and ramp of each `Change` appear there too, for example `schedule[0].leak_rate[epithelium].at`. So do field and network parameters, for example `field[oxygen].diffusion`, `network[network].$on` or `network[network].output[0].off`. A model without fields or networks has the same layout as before; the layout version is 3.

Two warnings for inference. A final image often cannot say *when* something changed, or tell a weaker pump from a leakier wall; time courses help with both. Also check `x` for missing or infinite values before you train on it.

### Cell topology

Every cell stays a ball: one piece, with no tunnel through it and no cavity inside it. A Monte Carlo copy needs the site to be a simple point of both the cell that loses it and the cell that gains it (see Connectivity Checks below). Division cuts the cell along a plane through its centroid, as before, whenever that gives two balls. When it does not, sites move to the daughter one simple point at a time, in order of distance from the plane, until the daughter has the share the plane would have given it. A dying cell's sites go to neighbours only where they stay balls, and the rest to matrix. Thread trimming removes only simple points. Loading a label image (`Morphogenesis::load_labels` in Rust) refuses a cell that is not a ball. Lumens only have to stay in one piece, and the matrix is exempt.

Before this rule was complete, 3D cells gained tunnels freely: at 80 cells, in one seed per preset, between 29 and 80 of the 80 cells in each 3D preset were not balls. 3D results from those versions, the multi-lumen and T-cell runs among them, should be rerun.

### Checked against other engines

With every mechanism off and `wide_stencil=2`, this engine prices copies exactly as `cpm.CPM` and CompuCell3D do, once `J` is multiplied by `Stencil::reference_scale` (1.914 in 3D). From the same label image, two-type sorting then goes the same way in all three. At 256 cells over 5 seeds, the heterotypic contact fraction after 1000 MCS was 0.401 here, 0.403 in `cpm.CPM` and 0.402 in CompuCell3D 4.9. `crates/cpm-core/tests/morphogenesis_vs_cpm.rs` repeats the comparison with `cpm.CPM` on every test run, and `benchmarks/cc3d` the one with CompuCell3D. The default wide stencil sorts noticeably faster than the unweighted one, so the two are not interchangeable.

### Troubleshooting

`run.status` is `"Ok"` or the first of `run.flags`:

| Flag | Meaning | What to do |
|---|---|---|
| `TouchedEdge` | Something met the border of the box | Use a larger `grid`. Harmless if only a wandering T cell did. |
| `Incomplete` | `max_mcs` ran out before `max_cells` | Raise `max_mcs`, or lower `cycle_mcs` |
| `Scattered` | Several separate clusters | Raise `j_cell_matrix`. Normal when T cells are around or after an attack. |
| `Unsettled` | Still swelling or shrinking at the end | Raise `tail_mcs`. Normal during an attack. |
| `ChangeMissed` | The run ended before a scheduled change took full effect | Raise `tail_mcs`, or change `at` |
| `CellLost` | A cell was squeezed to almost nothing | Raise `lambda_volume`, or lower the forces on it |
| `Fragmented` | A cell is in more than one piece | Should not happen: every step keeps each cell a ball. Please report it with the seed. |
| `Extinct` | No living cell is left | A result, if you simulate killing |

<details>
<summary>All parameters of <code>cpm.grow</code></summary>

Defaults are for a 2D cell. The 3D presets override many of them. Parameters marked `shared` go in `Tissue(shared=...)` when there are several types.

**Cell size and shape**

| Parameter | Default | Meaning |
|---|---|---|
| `target_volume` | 220 | Volume of a newborn cell, in sites; it doubles before dividing |
| `lambda_volume` | 0.05 | Stiffness of the volume |
| `lambda_interface` | 0.006 | Stiffness of the surface |
| `interface_excess` | 1.08 | Target surface relative to a disc or ball |
| `interface_excess_mature` | 1.08 | Same, after maturation |
| `size_noise` | 0 | Log-normal spread of cell size |

**Contact energies (lower sticks better)**

| Parameter | Default | Meaning |
|---|---|---|
| `j_cell_cell` | 1.6 | Cell to cell of the same type |
| `j_cell_cell_mature` | 1.6 | Same, after maturation |
| `j_cell_matrix` | 1.2 | Basal face to matrix (every non-apical face while `basal_cos = -1`) |
| `j_cell_matrix_mature` | 1.2 | Same, after maturation |
| `j_lateral_matrix` | 1.2 | Lateral face to matrix; used only when `basal_cos > -1` |
| `j_apical_matrix` | 4 | Apical face to matrix |
| `j_apical_lumen` | 1.1 | Apical face to lumen |
| `j_apical_lumen_mature` | 1.1 | Same, after maturation |
| `j_basolateral_lumen` | 4 | Basal face to lumen (every non-apical face while `basal_cos = -1`) |
| `j_lateral_lumen` | 4 | Lateral face to lumen; used only when `basal_cos > -1` |
| `j_lumen_matrix` `shared` | 20 | Lumen to matrix |
| `apical_cos` | 0.35 | Cosine of the apical cone's half-angle; -1 ignores polarity |
| `basal_cos` | -1 | Cosine of the basal cone's half-angle, around the opposite of the polarity; -1 means no lateral class |
| `j_apical_apical` `shared` | 0 | Added to cell-cell `J` where apical meets apical; see Cell domains |
| `j_apical_lateral` `shared` | 0 | Same, apical against lateral |
| `j_apical_basal` `shared` | 0 | Same, apical against basal |
| `j_lateral_basal` `shared` | 0 | Same, lateral against basal |
| `j_basal_basal` `shared` | 0 | Same, basal against basal; lateral against lateral is the base and gets none |

**Lumen and matrix**

| Parameter | Default | Meaning |
|---|---|---|
| `lambda_lumen` `shared` | 0.02 | Stiffness of the lumen volume |
| `pump_area` | 0 | Above 0: each lining cell pumps until it has this many apical faces on the lumen, whatever the pressure. CompuCell3D's `LumenFlux` rule, `Kl·(nCell − sApical/ApArea)` |
| `pump_area_rate` | 0 | With `pump_area > 0`: inflow per lining cell, volume per MCS, at no apical contact. 0 falls back to `pump_rate`, which in the default pump is per apical face, so the same value pumps tens of times less in area mode. Set `leak_rate = 0` to match CompuCell3D's `Kp = 0` |
| `pump_apical_only` | 0 | 1: a cell lines a lumen, pumping and leaking, only where its apical faces touch it. 0: every cell touching a lumen lines it, on any face, so one touching it only on lateral or basal faces pumps at the full `pump_area_rate` |
| `nucleation_reach` | 0 | Above 0: a lumen may open wherever neither lumen nor matrix lies within this many sites, even in cells already lining one |
| `nucleation_min_cells` | 0 | Above 2: a lumen opens only where apical faces of at least this many cells, the two at the site included, lie within 2 sites. CompuCell3D's `NN = 2` is 3 here |
| `pump_pressure` | 0.7 | Pressure at which the pump stalls |
| `pump_pressure_mature` | 0.7 | Same, after maturation |
| `pump_rate` | 0.04 | Inflow per unit of apical surface |
| `leak_rate` | 0.02 | Outflow per lining cell and unit of pressure |
| `breach_leak` `shared` | 0.5 | Fluid lost per MCS and face open to the matrix |
| `nucleation_rate` | 0.002 | Rate at which two facing apical surfaces open a lumen |
| `lumen_seed_volume` `shared` | 40 | Target volume of a new lumen |
| `lumen_seed_radius` `shared` | 0 | Radius of the patch a new lumen opens as; 0 keeps the built-in patch (same as 2.45 in 3D, 3.17 in 2D); 0.5 opens a single site. Set `lumen_seed_volume` to match |
| `lumen_young_stiffness` `shared` | 1 | Stiffness of a new lumen as a multiple of `lambda_lumen` (CompuCell3D's `nucleate_lambda_factor`) |
| `lumen_young_mcs` `shared` | 0 | MCS over which a lumen's stiffness goes linearly from `lumen_young_stiffness` to 1; 0 keeps it for the lumen's life |
| `seals_lumens` | 0 | Switch: living cells never tear open between two lumens |
| `wall_tear_energy` | 0 | Extra energy for a lumen to take a living cell's site where that would join two lumens; continuous version of `seals_lumens` (which is the infinite limit). Useful values are tens of `T`: the barrier competes with the lumen–cell contact energy that a merge removes |
| `matrix_elasticity` `shared` | 1e-05 | Resistance of the matrix to the tissue's volume |

**Growth and division**

| Parameter | Default | Meaning |
|---|---|---|
| `divides` | 1 | Switch: the type grows and divides |
| `cycle_mcs` | 5000 | Length of the cell cycle |
| `cycle_noise` | 0.2 | Spread of the cycle length |
| `growth_min_fill` | 0.9 | Growth pauses below this fraction of the target volume |
| `crit_alpha` | 0 | Contact inhibition, after CompuCell3D's `ContactInhibition`: above 0, growth is multiplied by `α^h(1 − S^h)/(α^h + S^h)`, where `S` is the fraction of the cell's surface faces against other cells (lumen and matrix count in the total only). Cells grow at nearly the full rate while `S < crit_alpha` and stop soon above it |
| `hill_coef` | 20 | Steepness of the contact-inhibition switch |
| `contact_memory_mcs` | 50 | Time over which `S` is averaged; CompuCell3D's 0.98 per MCS is 50 |
| `division_noise` | 0.15 | Tilt of the division axis out of the sheet, in radians; 9 or more is random |
| `shed_mcs` | 0 | MCS without matrix contact before a cell dies; 0 is never |
| `death_rate` | 0 | Chance per MCS of dying of age |

**Polarity and maturation**

| Parameter | Default | Meaning |
|---|---|---|
| `polarity_cue` | 1 | Switch: the axis follows matrix and lumen |
| `polarity_rate` | 0.02 | Speed of turning towards the cues |
| `polarity_decay` | 0.02 | Loss of polarity without matrix or lumen |
| `polarity_noise` | 0.01 | Random turning |
| `polarity_coupling` | 0 | Alignment with neighbours |
| `midbody_polarity` | 0 | How strongly new daughters point at their shared junction |
| `mature_delay` | 0 | MCS of lumen contact before maturation starts |
| `mature_mcs` | 0 | Duration of maturation; 0 disables it |

**Junctions**

| Parameter | Default | Meaning |
|---|---|---|
| `junction_strength` | 0 | Stiffness of the tethers between neighbours; 0 is off |
| `junction_break` | 0.5 | Strain at which a tether breaks |

**Migration and chemotaxis**

| Parameter | Default | Meaning |
|---|---|---|
| `lambda_act` | 0 | Strength of Act migration; 0 is off |
| `max_act` | 20 | MCS for which a new site stays active |
| `chemotaxis` | 0 | Pull up the attractant gradient; 0 is off |
| `secretion` | 0 | Attractant given off by a healthy cell |
| `alarm` | 0 | Extra attractant at full damage |
| `attractant_range` `shared` | 40 | Distance over which it decays |
| `attractant_half` `shared` | 0.01 | Concentration at half-maximal sensing |

**Killing**

| Parameter | Default | Meaning |
|---|---|---|
| `kill_rate` | 0 | Damage dealt to other types per shared face and MCS |
| `kill_faces` | 0 | Contact area at half the top speed; 0 has no limit |
| `kill_capacity` | 0 | Kills in one killer and its daughters; 0 never tires |
| `antigen_driven` | 0 | Switch: divides only while touching a target |
| `vulnerability` | 1 | Share of damage that counts; 0 is immune |
| `repair_rate` | 0 | Damage repaired per MCS |

**Nuclei**

| Parameter | Default | Meaning |
|---|---|---|
| `nucleus_fraction` | 0 | Share of the cell volume; 0 is off |
| `nucleus_lambda` | 0.1 | Stiffness of the nuclear volume |
| `nucleus_tension` | 1 | Surface tension of the nucleus |
| `nucleus_wall` | 3 | Cost of touching the cell membrane |
| `nucleus_basal` | 0.12 | Pull towards the basal side |

**Numerics**

| Parameter | Default | Meaning |
|---|---|---|
| `update_every` `shared` | 5 | MCS between updates of the biology |
| `wide_stencil` `shared` | 1 | 1 for the isotropic contact neighborhood, 0 for a cheaper one, 2 for the unweighted one of `cpm.CPM` and CompuCell3D |
| `uniform_proposal` `shared` | 0 | 1 samples the whole grid, as a check |

</details>

<details>
<summary>How the engine works</summary>

The energy is

$$H = \sum_{\text{contacts}} J\,A + \sum_{\text{cells}} \left[\lambda_V (V - V^*)^2 + \lambda_I (I - I^*)^2\right] + \sum_{\text{lumens}} \lambda_L (V - V^*)^2 + \kappa V_{\text{tissue}}^2$$

plus the junction tethers if they are on. $J$ depends on the two cell types and on which face of each cell is touching: apical or basolateral. Contacts are summed over a direction-weighted neighborhood, so a flat interface costs nearly the same at every angle.

Copies are accepted with probability $\min(1, e^{-\Delta H})$ at $T = 1$. Act migration and chemotaxis add to $\Delta H$ without belonging to $H$. A copy is refused whatever its energy if it would disconnect a cell, or tear a sealed wall.

Every `update_every` MCS, the biology runs: scheduled changes, lumen fusion, polarity, damage, fields, networks, growth, division and death, attractant and chemotaxis, pump and leak, new lumens, junctions. The pump does not push on cells directly. It moves the target volume of the lumen, and the energy does the rest.

The engine is separate from `cpm.CPM` because it breaks three of that engine's guarantees: cell number changes, interface counts are weighted, and contacts reach beyond one site. It shares the RNG, the connectivity tables and the thinned interface proposal, which is always on (`uniform_proposal=1` switches to whole-grid sampling as a check).

Simplifications to know about: the attractant is a steady-state formula that ignores obstacles, killers do not recognise antigens, and 2D runs read the attractant as a slice of a 3D field.

</details>

<details>
<summary>Math & Mechanics of <code>cpm.CPM</code></summary>

## Math & Mechanics

The lattice array $\sigma$ stores cell IDs (`0` for medium, positive integers for individual cells) padded with a one-site halo to allow branch-free neighbor lookups. Cell identity (the lattice value) and cell type $\tau(c)$ are distinct: two distinct cells can share the same type.

The conservative Hamiltonian is:

$$H = H_V + H_I + H_J$$

* **Volume:** Applied to non-medium cells ($c \ge 1$):

$$H_V = \sum_{c \ge 1} \lambda_V[\tau(c)] \, (V_c - V^*[\tau(c)])^2$$


* **Interface:** Applied to non-medium cells. $I_c$ measures raw lattice interface counts under the configured energy neighborhood, not Euclidean perimeter or surface area:

$$H_I = \sum_{c \ge 1} \lambda_I[\tau(c)] \, (I_c - I^*[\tau(c)])^2$$


* **Adhesion:** Summed over neighboring sites with different cell IDs (two distinct cells of the same type still pay contact energy $J[\alpha][\alpha]$):

$$H_J = \sum_{\langle i,j \rangle,\ \sigma_i \ne \sigma_j} J[\tau(\sigma_i)][\tau(\sigma_j)]$$



Target constants $V^*$ and $I^*$ are calibrated by relaxing a single cell under the simulator's neighborhood rules (see `crates/cpm-core/examples/calibrate_targets.rs`).

### Monte Carlo Step Loop

For each step attempt:

1. Select a target site $s$ uniformly at random from the lattice interior.
2. Select a source site $s'$ uniformly from `copy_neighborhood(s)`.
3. If $\sigma[s] == \sigma[s']$, return immediately.
4. If $s$ is not a simple point of the losing cell, reject.
5. If the move reduces the losing cell volume below 1, reject.
6. Calculate $\Delta H$ locally.
7. Accept if $\Delta H \le 0$; otherwise accept with probability $P(\Delta H)$.
8. If $s$ is not a simple point of the gaining cell, reject. This test has no randomness, so running it after step 7 changes no probabilities; it only saves work on rejected moves.

Temperature $T$ is fixed at $1$ to remove parameter degeneracy with $J$ and $\lambda$ scales. The Metropolis acceptance probability is:

$$P(\Delta H) = \begin{cases} 1 & \text{if } \Delta H \le 0 \\ \exp(-\Delta H) & \text{if } \Delta H > 0 \end{cases}$$

Proposal probabilities are asymmetric across forward and reverse moves, so standard CPM runs sample phenomenological tissue dynamics rather than an equilibrium distribution $\exp(-H)$.

### Act Migration Model

The Act model adds a non-conservative energy delta:

$$\Delta H_{\text{Act}} = -\frac{\lambda_{\text{Act}}}{\text{Max}_{\text{Act}}} \left(\text{GM}_{\text{src}} - \text{GM}_{\text{tgt}}\right)$$

Where $\text{GM}$ is the geometric mean of per-site activity over the copy neighborhood restricted to the respective cell. Because Act is non-conservative, it has no global $H$ and is excluded from brute-force energy checks.

### Connectivity Checks

Every cell keeps the topology of a ball: one face-connected piece, with no tunnel through it and no cavity inside it. A copy is allowed only if the target site is a simple point of both the losing and the gaining cell, tested with precomputed 2D and 3D lookup tables (Bertrand–Malandain topological numbers: in 3D the cell's pieces are counted among the 18 non-corner neighbours with face adjacency, the rest among all 26 with full adjacency). Medium (cell ID `0`) is exempt on both sides, so a shell of cells can enclose a lumen.

Testing both cells makes the rule symmetric: a move is allowed exactly when its reverse is. The chain therefore samples $\exp(-H)$ restricted to states in which every cell is a ball, whenever the acceptance rule itself is reversible. Testing only the losing cell, as earlier versions of cpm-rust did, let a cell close a ring or a shell around another body while forbidding the reverse move.

Earlier versions also counted the cell's pieces among all 26 neighbours in 3D. That joins two pieces through a corner site that only touches them along edges, so some moves that cut or closed a tunnel passed as simple. 3D runs from them can contain cells with tunnels; 2D runs were not affected by this part.

</details>

<details>
<summary>Repository Structure</summary>

## Repository Structure

```
crates/
├── cpm-core/              Pure Rust simulator engine
│   └── src/
│       ├── config.rs        UserConfig, ResolvedConfig, and stencil assertions
│       ├── lattice.rs        Halo-padded lattice grid and boundary logic
│       ├── cell.rs           CellType definitions and identity separation
│       ├── state.rs          Incremental cell volume, interface, and centroid tracking
│       ├── model.rs          CPM<D> core engine struct
│       ├── neighborhood.rs   Stencils (von Neumann, Moore, 18, 26)
│       ├── energy.rs         VolumeTerm, InterfaceTerm, AdhesionTerm, ActTerm
│       ├── monte_carlo.rs    Attempt and accept update loops
│       ├── connectivity.rs   Simple-point topology checks for both cells of a move
│       ├── theta.rs          Canonical parameter vector serialization
│       ├── morphogenesis/    The growing-tissue engine behind cpm.grow
│       │   ├── mod.rs          Parameters, energy, moves, biology, run loop
│       │   ├── model.rs        TissueModel: cell types, founders, recruits
│       │   ├── schedule.rs     Parameters that change during a run
│       │   ├── theta.rs        Its own frozen parameter layout
│       │   ├── summary.rs      Statistics of any label image
│       │   └── status.rs       Run flags and history
│       └── output.rs         RunResult and Sample output types
└── cpm-py/                PyO3 extension bindings layer
    └── src/
        ├── lib.rs            Module entry point and AnyCPM dimension dispatch
        ├── builder.rs        Python-facing CPM builder class
        ├── morphogenesis.rs  Bindings for cpm.grow
        └── convert.rs        Rust structs to NumPy array conversions

python/cpm/                User-facing Python package
├── model.py                 CPM class wrapper around _cpm.CPM
├── morphogenesis.py         cpm.grow, Tissue, Change, ThetaSpace, presets
├── parameters.py             Cell density helpers (cells_for_density)
└── warnings.py               Custom initialization warnings

```

Dimensionality is inferred from the shape of the `grid` argument passed during initialization.

</details>

<details>
<summary>Installation & Setup</summary>

## Installation & Setup

There is no published wheel yet, so `cpm` is only available by building from
source. That needs a Rust toolchain (edition 2021, MSRV 1.85) in addition to
Python, since `maturin` compiles the `cpm-py`/`cpm-core` extension as part of
the install. The steps below assume none of that is set up yet.

### 1. Install a C linker (if you don't already have one)

Rust needs a system linker to produce the compiled extension.

* macOS: `xcode-select --install`
* Debian/Ubuntu: `sudo apt install build-essential`
* Fedora: `sudo dnf groupinstall "Development Tools"`
* Windows: install the "Desktop development with C++" workload from the
  Visual Studio Build Tools

### 2. Install Rust

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source "$HOME/.cargo/env"
rustc --version   # must be >= 1.85
```

Already have Rust? Just confirm the version is recent enough with `rustc
--version`, and run `rustup update` if it's older than 1.85.

### 3. Install `uv`

This project uses [`uv`](https://docs.astral.sh/uv/) to manage the Python
virtual environment and dependencies. It also fetches a matching Python
interpreter for you, so a separate Python install isn't required.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

(See [uv's install docs](https://docs.astral.sh/uv/getting-started/installation/)
for Windows or other install methods.)

### 4. Clone the repository

```bash
git clone https://github.com/DebajyotiS/cpm-rust.git cpm
cd cpm
```

### 5. Install Python dependencies

```bash
uv sync
```

This creates a `.venv` in the repo and installs `numpy` plus the dev tools
listed under `pyproject.toml`'s `dev` dependency group (`pytest`,
`matplotlib`, `plotly`, etc.).

### 6. Build the Rust extension into the environment

```bash
uv run --with maturin maturin develop --release
```

`maturin` isn't a project dependency (it's a build tool, not something `cpm`
needs at runtime), so `--with maturin` pulls it in for this one command. This
compiles `crates/cpm-py` (and its `crates/cpm-core` dependency) and installs
the resulting extension as `python/cpm/_cpm`.

Drop `--release` only while iterating on Rust code and rebuilding often: a
debug build compiles faster but runs the Monte Carlo loop much slower. For
anything beyond a quick edit-compile cycle, `--release` is worth the extra
build time.

### 7. Verify the install

```bash
uv run python -c "import cpm; print(cpm.CPM)"
```

If that prints the `CPM` class with no errors, the build worked. Head back up
to [Quickstart](#quickstart) to run an actual simulation, or jump to
[Testing & Benchmarks](#testing--benchmarks) to run the test suite instead.

### Working in this repo afterwards

Re-run `uv run --with maturin maturin develop --release` whenever you change
code under `crates/`. Changes to Python code under `python/cpm/` apply
immediately, with no rebuild step.

### Using `cpm` from another project

`cpm-py` depends on `cpm-core` via a local path within this repo rather than a
published crate, so building the extension needs this whole repo, not just the
Python package directory. From another project's environment:

```bash
pip install /path/to/cpm                         # local checkout
pip install git+https://github.com/DebajyotiS/cpm-rust.git   # from the remote
```

Either form requires a Rust toolchain on the machine running the install.
`pip` invokes `maturin`, which compiles `cpm-py` (and its `cpm-core`
dependency) from source via the `[tool.maturin]` config in `pyproject.toml`.
There is no way to depend on just the compiled extension without either
building it yourself or installing a wheel someone else built.

</details>

<details>
<summary>Configuration Reference</summary>

## Configuration Reference

Everything a simulation can be configured with, grouped by where it's set.
Dimensionality (2D vs 3D) is inferred entirely from the length of `grid`;
there's no separate dimension argument anywhere in this API.

### `cpm.CPM(...)`: one call, sets the lattice and Monte Carlo rules

| Argument | Values | Default | Notes |
|---|---|---|---|
| `grid` | tuple of 2 or 3 ints | required | length 2 → 2D, length 3 → 3D |
| `boundary` | `"periodic"` \| `"fixed"` | required, no default | affects results; never silently defaulted |
| `seed` | int | required | drives the RNG |
| `copy_neighborhood` | `"von_neumann"` \| `"moore"` \| `"eighteen"` \| `"twenty_six"` \| `"twenty_six_weighted"` | `"von_neumann"` | which neighbours a pixel-copy move can propose from |
| `energy_neighborhood` | same set as above | `"moore"` in 2D, `"eighteen"` in 3D | used by the interface/adhesion terms; an unweighted 26-neighbour stencil in 3D causes cubic faceting, so `"eighteen"` is recommended over `"twenty_six"` there |
| `connectivity_neighborhood` | same set as above | `"von_neumann"` | must be a superset of `copy_neighborhood` (checked at config time) |
| `acceptance` | `"metropolis"` \| `"metropolis_hastings"` | `"metropolis"` | `"metropolis_hastings"` is for the dedicated MH validation mode, not general use |
| `proposal` | `"uniform"` \| `"edge_list"` | `"uniform"` | `"edge_list"` only proposes moves at existing interfaces. Whether that helps depends on density, not dimension: this project's own confluent-density benchmarks measured it slower than `"uniform"`, not faster. See `notebooks/performance_demo.ipynb` before switching. Incompatible with `acceptance="metropolis_hastings"` |
| `active_terms` | dict with any of `"volume"`, `"interface"`, `"adhesion"`, `"act"` → bool | all `True` | toggles Hamiltonian terms off for debugging/ablation |

### `sim.register_cell_type(...)` / `sim.add_cells(...)`: cell types and population

| Argument | Meaning |
|---|---|
| `target_volume` (V\*), `target_interface` (I\*) | equilibrium targets; measure these empirically per type/dimension (see the `calibrate-targets` workflow and `crates/cpm-core/examples/calibrate_targets.rs`) |
| `lambda_volume`, `lambda_interface` | stiffness of each constraint |
| `lambda_act`, `max_act` | optional Act migration term; `lambda_act=0.0` (the default) disables it |
| `add_cells(cell_type, n)` | how many cells of that type to create; cell count never varies with `theta` |

### `sim.set_adhesion(matrix)`: contact energies

A symmetric `(n_types + 1) x (n_types + 1)` matrix, index `0` reserved for
medium. Adhesion is per cell *ID*, not per type: two distinct cells of the
same type still pay `J[type][type]` along their shared boundary.

### `sim.initialize(...)`: initial placement (optional)

* Omit it entirely and `run()` uses default scatter-and-grow placement,
  which raises a `CPMInitializationWarning` (initial contact topology
  affects how much burn-in is needed, so this default isn't silent about it).
* Pass `lattice` (a flat cell-id array) and `cell_type_of` for an explicit
  placement instead, for example the seeded-and-grown packing built in
  `notebooks/3d_organoid_demo.ipynb`. Every cell in the lattice must already
  be a ball: connected under `connectivity_neighborhood`, with no tunnel or
  cavity. A Voronoi tessellation cut by a sphere can leave tunnels in a few
  cells; `crates/cpm-core/tests/morphogenesis_vs_cpm.rs` and
  `benchmarks/cc3d/init.py` show one way to repair them.
* Pass `warn_on_default_init=False` to silence the warning without supplying
  an explicit placement.

### `sim.run(...)`: executes the whole trajectory in one call

| Argument | Meaning |
|---|---|
| `burn_in_mcs` | MCS run before readout starts (not sampled) |
| `readout_mcs` | MCS run after burn-in, during which samples are taken |
| `sampling_interval_mcs` | how often (in MCS) a sample is recorded during readout |
| `include_lattice` | if `True`, also stores the full cell-id lattice per sample; off by default since it's a full grid-sized copy per sample |

Nothing runs until `run()` is called, and it returns only after the entire
trajectory finishes. There's no per-step callback into Python.

### Reading `RunResult`

* `result.metadata`: `derived_phi`, `seed`, `seed_policy`, `convention_hash`,
  `model_hash`, `cpm_version`, `theta_layout_version`
* `result.status`: `kind` (one of `"Ok"`, `"CellLost"`, `"Fragmented"`,
  `"NotEquilibrated"`, `"Degenerate"`), plus `cell_id`/`at_mcs` when relevant
* `result.samples[i]`: `mcs`, `conservative_energy`, `ids`, `volume`,
  `interface`, `centroid`, `eigenvalues`, `radius_of_gyration_sq`,
  `kappa_sq`, `contact` (dense, upper-triangular contact graph),
  `fragmented_cells`, `medium_component_volumes`,
  `medium_component_touches_boundary`, and `lattice` if
  `include_lattice=True` was requested
* `result.cell_type_index`, `result.cell_type_names`: map each cell ID to
  its type, once per run

### `sim.run_batch(...)`: many independent simulations, in parallel

| Argument | Meaning |
|---|---|
| `thetas` | a list of `theta` vectors (see below), one simulation per entry |
| `burn_in_mcs`, `readout_mcs`, `sampling_interval_mcs` | same meaning as `run()`, shared by every simulation in the batch |
| `master_seed` | each simulation's actual seed is derived deterministically from `(master_seed, index)`, so results don't depend on how the work happens to get scheduled across threads |
| `include_lattice` | same meaning as `run()` |

Runs every `theta` as its own independent trajectory across available CPU
cores (Rayon under the hood, GIL released for the whole batch — not per
simulation). Returns a list of `RunResult`, one per `theta`, in the same
order as `thetas`. At most one `CPMInitializationWarning` fires for the
whole call, not one per simulation, if any batch member used default
placement.

```python
base_theta = sim.extract_theta()
thetas = [base_theta, [v * 1.1 for v in base_theta], [v * 0.9 for v in base_theta]]
results = sim.run_batch(
    thetas, burn_in_mcs=5000, readout_mcs=5000, sampling_interval_mcs=100, master_seed=42
)
```

### `sim.theta_names()` / `sim.extract_theta()`: labelling and building `theta`

`theta_names()` returns the canonical parameter names in the exact order
every `theta` vector must use — `[lambda_volume[type...], lambda_interface[type...],
J[medium][medium], J[medium][type...], J[type][type]..., lambda_act[type...],
max_act[type...]]`. `extract_theta()` returns the current configuration's own
`theta`, a natural starting point to perturb before calling `run_batch`. Both
require `register_cell_type`/`set_adhesion` to already be called; `theta`
depends only on cell-type and adhesion structure, independent of
`burn_in_mcs`/`readout_mcs`/`sampling_interval_mcs`.

### Helpers

* `cpm.cells_for_density(grid, target_volume, phi)` inverts
  $\phi = \sum V_c / N_{\text{sites}}$ for a cell count. Warns with
  `CPMLowResolutionWarning` if the implied cell radius falls below ~5
  lattice sites, where discretisation starts dominating shape readouts.

### What you need to set to actually get an organoid

1. `grid`, `boundary`, `seed` on the `CPM` constructor.
2. One or more cell types with calibrated `target_volume`/`target_interface`
   and chosen `lambda_volume`/`lambda_interface`.
3. Cell counts: either `add_cells(n=...)` directly, or back it out from a
   target packing density with `cells_for_density`.
4. A symmetric adhesion matrix covering every type pair, including medium.
5. `burn_in_mcs` long enough to grow/relax cells before the readout window
   starts. This matters more than it sounds like it should; see the "gotcha"
   in `notebooks/3d_organoid_demo.ipynb` about placing cells at full size.
6. For 3D at organoid scale specifically: `energy_neighborhood="eighteen"`,
   and usually an explicit `sim.initialize(...)` placement with small,
   connected seeds. `uniform` is the safe default for `proposal` here too.
   Only switch to `edge_list` after benchmarking your own configuration; see
   `notebooks/performance_demo.ipynb`.

</details>

<details>
<summary>Testing & Benchmarks</summary>

## Testing & Benchmarks

```bash
# Run unit and integration tests
cargo test -p cpm-core

# Run brute-force consistency checker (recomputes state every move)
cargo test -p cpm-core --features checker -- --ignored

# Run the fused conservative-delta hot path (opt-in, see caveat below)
cargo test -p cpm-core --features fused-energy

# Run benchmarks
cargo bench

# Run Python test suite
uv run --with maturin maturin develop --release && uv run pytest tests/python

# Format and lint the Python side (python/, tests/python/, and the notebooks)
uv run ruff format python/ tests/python/ notebooks/*.ipynb
uv run ruff check python/ tests/python/ notebooks/*.ipynb

```

The `--features checker` flag recomputes global energy, volumes, and interface counts from scratch after every accepted move to catch incremental state drift.

The `--features fused-energy` flag switches `cpm-core` to a single-pass computation of the interface and adhesion terms, and reuses the interface delta computed while pricing a move instead of recomputing it when the move is accepted. It's verified bit-identical to the default path — the frozen-trajectory regression test, the brute-force checker, and the exact-Boltzmann validation all pass unchanged under it. It is **not** the default, though: benchmarked at inference-scale confluent density, it shows no statistically significant throughput improvement over the default path in most cases, and one small-grid benchmark regressed. It's kept as correct, tested, opt-in infrastructure.

</details>

<details>
<summary>CI/CD</summary>

## CI/CD

`.github/workflows/ci.yml` runs on every push and pull request: `cargo fmt --check`,
`clippy -D warnings`, `ruff format --check` and `ruff check` for the Python side
(`python/`, `tests/python/`, and the notebooks — ruff understands `.ipynb` natively),
an MSRV check pinned to the `rust-version` in `Cargo.toml`, `cargo test -p
cpm-core`/`-p cpm-py` (release, non-ignored), a compile-only check of the Criterion
benches, and the `pytest` suite built via `maturin develop --release`. All of that
takes a few minutes.

The brute-force checker and the exact-Boltzmann validation tests are excluded from
that workflow. Measured end-to-end, `cargo test -p cpm-core --release --features
checker -- --ignored` takes ~12 minutes, almost all of it the exact-Boltzmann
enumeration, which is far too slow to gate every push. `.github/workflows/slow-tests.yml`
runs them instead: nightly on a schedule, on every push to `main`, on demand via
`workflow_dispatch`, and, because these are the tests that catch silent
incremental-bookkeeping drift (the project's own highest-priority failure mode), on
any pull request that touches a correctness-critical module (`energy.rs`,
`dynamics.rs`, `connectivity.rs`, `simple_point.rs`, `monte_carlo.rs`, `state.rs`,
`theta.rs`, `checker.rs`, `edge_list.rs`). A PR that only touches the Python layer or
docs never pays the 12-minute cost; one that touches the Hamiltonian or the Monte
Carlo loop pays it before merge, not just at the next nightly run.

</details>

<details>
<summary>Local Git Hooks</summary>

## Local Git Hooks

`.githooks/pre-push` runs `cargo fmt --check` and `clippy -D warnings` for Rust, plus
`ruff format --check` and `ruff check` for Python (`python/`, `tests/python/`, and the
notebooks), before a push leaves your machine — the same checks CI runs first, just
earlier, so a formatting or lint failure never even reaches a PR. It deliberately
doesn't run either test suite; that stays CI's job, so the hook stays fast enough that
nobody's tempted to routinely skip it.

One-time setup per clone:

```bash
git config core.hooksPath .githooks
```

To bypass it for a specific push (rare — a genuine emergency, not routine impatience):

```bash
git push --no-verify
```

</details>

<details>
<summary>Frequently Asked Questions</summary>

## Frequently Asked Questions

**Why is there no temperature parameter?**
Temperature $T$ is mathematically degenerate with $J$ and $\lambda$. Fixing $T = 1$ eliminates redundant parameter combinations that would make parameter estimation non-identifiable during inference.

**Why is packing density ($\phi$) derived rather than set directly?**
Packing density depends on grid size, cell counts, and target volumes. Direct setting would allow inconsistent configurations or alter cell counts dynamically, changing the dimension of the summary statistic vector $y$ across training sets.

**Why does `run()` issue a `CPMInitializationWarning`?**
This warning triggers when `sim.initialize()` is omitted, defaulting to scatter-and-grow placement. Initial placement affects required burn-in length. Pass explicit placement parameters to `sim.initialize()` or set `warn_on_default_init=False` to suppress the warning.

**Why does the 3D energy neighborhood default to 18-neighbor instead of 26-neighbor?**
Unweighted 26-neighbor stencils in 3D introduce significant grid anisotropy, causing artificial cubic faceting on cell surfaces. The 18-neighbor stencil offers a better balance between isotropy and performance.

**Why do cells of the same type pay non-zero contact energy?**
Adhesion energies are calculated per cell ID rather than per cell type. Two separate cells of the same type still pay contact energy $J[\alpha][\alpha]$ along their shared boundary.

</details>

<details>
<summary>Guidelines</summary>

## Guidelines

* Keep `cpm-core` completely free of PyO3 dependencies; binding logic belongs exclusively in `cpm-py`.
* Ensure energy values remain `f64` throughout computations.
* Avoid Python callbacks or per-step FFI calls inside the Monte Carlo execution loop.

</details>
