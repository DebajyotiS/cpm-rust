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

## Growing an organoid from one cell

`cpm.grow` runs a second engine, `cpm_core::morphogenesis`, for questions the fixed-cell engine cannot ask: division, polarity, pump-driven lumens, maturing tension, breakable junctions, cell death and nuclei.

```python
import cpm

run = cpm.grow(grid=(190, 190, 190), seed=2, max_cells=100, **cpm.PRESETS_3D["cyst"])
last = run.final
print(last.n_cells, last.lumen_fraction(), run.touched_edge)
last.labels  # label image cropped to the tissue; 0 is matrix
```

Any preset value can be overridden by keyword. `cpm.morphogenesis.default_parameters()` lists them all, and each is documented in `crates/cpm-core/src/morphogenesis/mod.rs`. `cpm.grow_many` runs `(seed, model)` jobs in parallel.

**Several cell types.** A `cpm.Tissue` gives each type its own full parameter set, plus pair adhesion, fate probabilities at division, founders and recruits that arrive later. Migration is the Act model (`lambda_act`, `max_act`). For an organoid with several lumens, start from a few founders two diameters apart (`founders={"epithelium": 4}, founder_spacing=2.0`) and set `seals_lumens = 1`, so that living walls do not tear between lumens. `kill_rate` makes one type damage others by contact; `kill_faces` caps how fast one killer works and `kill_capacity` how many kills it has in it. `antigen_driven` types divide only while touching a target, and `death_rate` is ageing. `chemotaxis` pulls a type towards cells with `secretion`, or with `alarm` once they are damaged.

```python
epithelium = {**cpm.PRESETS_3D["cyst"], "secretion": 0.2, "alarm": 0.8}
tissue = cpm.Tissue(
    types={"epithelium": epithelium, "t_cell": cpm.T_CELL_3D},
    shared={"attractant_range": 40, "attractant_half": 0.05},
    adhesion={("epithelium", "t_cell"): 0.8},
    recruits=[("t_cell", 16, 1500)],  # 1500 MCS after max_cells is reached
)
run = cpm.grow((150, 150, 150), seed=1, tissue=tissue, max_cells=80, tail_mcs=30_000)
run.history.living  # cells not yet dying, one column per type
run.history.deaths  # cumulative, one column per type
```

**Schedules.** Any rate, strength, contact energy or switch can change during a run. Times are in MCS, counted from the `"start"`, from reaching `"max_cells"` or from the first `"recruits"`:

```python
tissue = cpm.Tissue(
    types={"epithelium": epithelium, "t_cell": cpm.T_CELL_3D},
    recruits=[("t_cell", 16, 1500)],
    schedule=[
        cpm.Change("epithelium", "leak_rate", 4.0, at=5000, since="max_cells", ramp=500),
        cpm.Change("t_cell", "kill_rate", 0.0, at=20_000, since="recruits"),
        cpm.Change(("epithelium", "t_cell"), "adhesion", 1.5, at=20_000, since="recruits"),
        cpm.Change("shared", "matrix_elasticity", 4e-6, at=0),
    ],
)
```

A change takes hold at the next update (`update_every` MCS) and leaves existing state alone. Until then the run is identical to the unscheduled one with the same seed, so the two can be compared as a pair. `run.applied_at` holds the MCS at which each change took hold, and `ChangeMissed` flags one that the run was too short for. The value, time and ramp of every change join `ThetaSpace` as `schedule[i].….value`, `.at` and `.ramp`. Sampler settings, nuclei, founders and the list of types are fixed for a run.

**Inference.** `cpm.ThetaSpace(tissue, free=["pump_pressure[epithelium]", ...])` maps a flat vector to a model and back in a frozen, versioned order. `snapshot.summary()` returns statistics whose number and meaning do not depend on cell count. `cpm.summarise(labels, lumen_ids)` computes the same ones on a segmentation.

**Checks.** `run.status` is `"Ok"` or the first of `run.flags`: `Extinct`, `TouchedEdge`, `Incomplete`, `CellLost`, `Fragmented`, `Scattered`, `Unsettled`. Some can be results rather than failures, such as `Scattered` after an attack. `run.model_hash` identifies the model and layout versions.

The engine is separate from `cpm.CPM` because it breaks three of that engine's guarantees: cell number changes, interface counts are weighted, and contacts reach beyond one site. It shares the RNG, the connectivity tables and the thinned interface proposal, which is always on (`uniform_proposal=1` switches to whole-grid sampling as a check). Presets are tuned by eye, not calibrated.

<details>
<summary>Math & Mechanics</summary>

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
4. If the move breaks simple-point connectivity for the losing cell, reject.
5. If the move reduces the losing cell volume below 1, reject.
6. Calculate $\Delta H$ locally.
7. Accept if $\Delta H \le 0$; otherwise accept with probability $P(\Delta H)$.

Temperature $T$ is fixed at $1$ to remove parameter degeneracy with $J$ and $\lambda$ scales. The Metropolis acceptance probability is:

$$P(\Delta H) = \begin{cases} 1 & \text{if } \Delta H \le 0 \\ \exp(-\Delta H) & \text{if } \Delta H > 0 \end{cases}$$

Proposal probabilities are asymmetric across forward and reverse moves, so standard CPM runs sample phenomenological tissue dynamics rather than an equilibrium distribution $\exp(-H)$.

### Act Migration Model

The Act model adds a non-conservative energy delta:

$$\Delta H_{\text{Act}} = -\frac{\lambda_{\text{Act}}}{\text{Max}_{\text{Act}}} \left(\text{GM}_{\text{src}} - \text{GM}_{\text{tgt}}\right)$$

Where $\text{GM}$ is the geometric mean of per-site activity over the copy neighborhood restricted to the respective cell. Because Act is non-conservative, it has no global $H$ and is excluded from brute-force energy checks.

### Connectivity Checks

Proposed copies are checked against simple-point connectivity for the losing cell using precomputed 2D and 3D lookup tables (Bertrand–Malandain topological numbers). Medium (cell ID `0`) is exempt from this check to allow lumen formation.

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
│       ├── connectivity.rs   Simple-point topology checks for losing cells
│       ├── theta.rs          Canonical parameter vector serialization
│       └── output.rs         RunResult and Sample output types
└── cpm-py/                PyO3 extension bindings layer
    └── src/
        ├── lib.rs            Module entry point and AnyCPM dimension dispatch
        ├── builder.rs        Python-facing CPM builder class
        └── convert.rs        Rust structs to NumPy array conversions

python/cpm/                User-facing Python package
├── model.py                 CPM class wrapper around _cpm.CPM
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
  `notebooks/3d_organoid_demo.ipynb`. The lattice must already satisfy
  connectivity under `connectivity_neighborhood`.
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
finishes in well under a minute.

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
