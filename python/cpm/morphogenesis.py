"""Epithelial morphogenesis: an organoid grown from one cell, or from many.

Wraps the `cpm-core` `morphogenesis` engine, which adds division, polarity,
pump-driven lumens, maturing tension, breakable junctions, migration, killing,
shedding and nuclei to the Potts model. It is separate from :class:`cpm.CPM`,
whose fixed-cell guarantees it does not share.

One cell type, by keyword::

    run = cpm.grow((160, 160, 160), seed=1, max_cells=100, **cpm.PRESETS_3D["cyst"])
    run.status, run.final.summary()

Several, through :class:`Tissue`::

    tissue = cpm.Tissue(
        types={
            "epithelium": {**cpm.PRESETS_3D["cyst"], "secretion": 0.2, "alarm": 0.8},
            "t_cell": cpm.T_CELL_3D,
        },
        adhesion={("epithelium", "t_cell"): 0.8},
        recruits=[("t_cell", 20, 500)],
    )
    run = cpm.grow((200, 200, 200), seed=1, tissue=tissue, max_cells=100, tail_mcs=4000)
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from . import _cpm

THETA_VERSION, SUMMARY_VERSION, SHARED = _cpm.morphogenesis_versions()


def default_parameters() -> dict[str, float]:
    """Every parameter and its default (a 2D cyst)."""
    return _cpm.morphogenesis_defaults()


def _numbers(values: Mapping[str, float]) -> dict[str, float]:
    return {k: float(v) for k, v in values.items()}


@dataclass(frozen=True)
class Change:
    """A parameter that takes a new value during the run. Times are in MCS.

    `target` is a cell type, `"shared"`, or a pair of types (then `name` is
    `"adhesion"`). The change starts `at` MCS after `since`: the `"start"`, the
    moment `"max_cells"` is reached, or the arrival of the first `"recruits"`,
    rounded up to the next update. With `ramp > 0` the value moves linearly
    over that many MCS. Setting a strength or rate to 0 turns it off.

    State is kept: cells stay damaged and lumens stay open. `cycle_mcs`,
    `target_volume` and `size_noise` act on cells born after the change.
    """

    target: str | tuple[str, str]
    name: str
    value: float
    at: float
    since: str = "start"
    ramp: float = 0.0


@dataclass(frozen=True)
class Tissue:
    """Cell types and how they relate.

    `types` maps a name to its overrides of :func:`default_parameters`.
    Parameters in `SHARED` belong to the lumen, matrix or sampler: put them in
    `shared`, or leave them in the first type and they are moved there.
    `adhesion` gives the contact energy of a pair (default: mean of the two
    `j_cell_cell`). `fate[mother, daughter]` is a probability per daughter.
    `founders` maps types to starting numbers, placed `founder_spacing` cell
    diameters apart: at 1 they share a lumen, at 2 or more each makes its own
    cyst and the cysts then stick together. `recruits` lists
    `(type, number, MCS after max_cells is reached)`. `schedule` lists every
    :class:`Change` to make during the run.
    """

    types: Mapping[str, Mapping[str, float]]
    shared: Mapping[str, float] = field(default_factory=dict)
    adhesion: Mapping[tuple[str, str], float] = field(default_factory=dict)
    fate: Mapping[tuple[str, str], float] = field(default_factory=dict)
    founders: Mapping[str, int] | None = None
    recruits: Sequence[tuple[str, int, int]] = ()
    founder_spacing: float = 1.0
    schedule: Sequence[Change] = ()

    def compile(self) -> _cpm.TissueModel:
        names = list(self.types)
        if not names:
            raise ValueError("a tissue needs at least one cell type")
        index = {n: i for i, n in enumerate(names)}

        def at(name: str) -> int:
            if name not in index:
                raise ValueError(f"unknown cell type {name!r}; this tissue has {names}")
            return index[name]

        def on(target: str | tuple[str, str]) -> list[int]:
            if target == "shared":
                return []
            return [at(t) for t in ([target] if isinstance(target, str) else target)]

        first = self.types[names[0]]
        shared = {**{k: v for k, v in first.items() if k in SHARED}, **self.shared}
        types = [
            (n, {k: float(v) for k, v in p.items() if n != names[0] or k not in SHARED})
            for n, p in self.types.items()
        ]
        founders = self.founders if self.founders is not None else {names[0]: 1}
        return _cpm.TissueModel(
            types,
            _numbers(shared),
            [(at(a), at(b), float(v)) for (a, b), v in self.adhesion.items()],
            [(at(a), at(b), float(v)) for (a, b), v in self.fate.items()],
            [at(n) for n, count in founders.items() for _ in range(count)],
            float(self.founder_spacing),
            [(at(n), int(count), int(after)) for n, count, after in self.recruits],
            [
                (on(c.target), c.name, float(c.value), float(c.at), c.since, float(c.ramp))
                for c in self.schedule
            ],
        )


class ThetaSpace:
    """A model's unknowns as a flat vector, in the engine's canonical order.

    `free` picks the entries to infer; the rest stay at the model's values.
    """

    def __init__(
        self, tissue: Tissue | Mapping[str, float], free: Iterable[str] | None = None
    ) -> None:
        self._base = _compile(tissue)
        self._all = self._base.theta_names()
        self._values = np.array(self._base.theta())
        self.names = list(free) if free is not None else list(self._all)
        unknown = set(self.names) - set(self._all)
        if unknown:
            raise ValueError(f"not in theta: {sorted(unknown)}; see ThetaSpace(...).names")
        self._at = [self._all.index(n) for n in self.names]

    def extract(self) -> np.ndarray:
        return self._values[self._at].copy()

    def model(self, theta: Sequence[float]) -> _cpm.TissueModel:
        """The base model with `theta` in place; raises if it is impossible."""
        if len(theta) != len(self.names):
            raise ValueError(f"theta has {len(theta)} entries, expected {len(self.names)}")
        full = self._values.copy()
        full[self._at] = theta
        return self._base.with_theta(full.tolist())


def summary_names(type_names: Sequence[str] = ()) -> list[str]:
    """What each entry of :func:`summarise` measures."""
    return _cpm.morphogenesis_summary_names(list(type_names))


def summarise(
    labels: np.ndarray,
    lumen_ids: Iterable[int],
    type_of: Mapping[int, int] | None = None,
    n_types: int = 1,
) -> np.ndarray:
    """Fixed-length statistics of a 2D or 3D label image.

    Works on a segmentation as well as on a simulation: 0 is outside, ids in
    `lumen_ids` are lumens, every other id is a cell. Voxels must be isotropic.
    Lengths are in mean cell diameters, so resolution does not matter. Compare
    like with like: slices of a simulation against slices of data.
    """
    image = np.ascontiguousarray(labels, dtype=np.uint32)
    return np.array(
        _cpm.morphogenesis_summarise(
            image, [int(i) for i in lumen_ids], dict(type_of or {}), n_types
        )
    )


@dataclass(frozen=True)
class Snapshot:
    """State cropped to the tissue. Per-object arrays share the order of `ids`.

    `type_index` is -1 for lumens.
    """

    mcs: int
    origin: list[int]
    labels: np.ndarray
    nuclei: np.ndarray
    ids: np.ndarray
    parent: np.ndarray
    is_lumen: np.ndarray
    is_dying: np.ndarray
    type_index: np.ndarray
    volume: np.ndarray
    interface: np.ndarray
    maturity: np.ndarray
    damage: np.ndarray
    dealt: np.ndarray
    target_faces: np.ndarray
    centroid: np.ndarray
    polarity: np.ndarray
    type_names: list[str]

    @property
    def n_cells(self) -> int:
        return int((~self.is_lumen).sum())

    def count(self, type_name: str) -> int:
        return int((self.type_index == self.type_names.index(type_name)).sum())

    @property
    def lumen_volumes(self) -> np.ndarray:
        return self.volume[self.is_lumen]

    def lumen_fraction(self) -> float:
        return float(self.lumen_volumes.sum() / self.volume.sum())

    def summary(self, labels: np.ndarray | None = None) -> dict[str, float]:
        """Named statistics of the whole tissue, or of a slice of `labels`."""
        cells = ~self.is_lumen
        kinds = dict(zip(self.ids[cells].tolist(), self.type_index[cells].tolist()))
        image = self.labels if labels is None else labels
        values = summarise(image, self.ids[self.is_lumen], kinds, len(self.type_names))
        return dict(zip(summary_names(self.type_names), values.tolist()))


@dataclass(frozen=True)
class History:
    """Totals every 50 MCS.

    `living` (cells not yet dying) and `deaths` (cumulative) have one column
    per cell type.
    """

    mcs: np.ndarray
    cells: np.ndarray
    living: np.ndarray
    deaths: np.ndarray
    tissue_volume: np.ndarray
    lumen_volume: np.ndarray


@dataclass(frozen=True)
class Growth:
    """One finished run.

    `flags` holds `(kind, detail)` for everything that looks wrong; `status`
    is the first kind, or `"Ok"`. `applied_at` is the MCS at which each
    scheduled change took hold, or None. `model_hash` changes with the model, the
    grid, or the theta and summary layouts.
    """

    snapshots: list[Snapshot]
    history: History
    flags: list[tuple[str, float | None]]
    applied_at: list[int | None]
    model_hash: str
    mcs: int
    attempts: int
    touched_edge: bool
    seconds: float

    @property
    def final(self) -> Snapshot:
        return self.snapshots[-1]

    @property
    def status(self) -> str:
        return self.flags[0][0] if self.flags else "Ok"


def _compile(model) -> _cpm.TissueModel:
    if isinstance(model, _cpm.TissueModel):
        return model
    if not isinstance(model, Tissue):
        model = Tissue(types={"cell": model})
    return model.compile()


def grow_many(
    grid: Sequence[int],
    jobs: Sequence[tuple[int, Tissue | Mapping[str, float]]],
    max_mcs: int = 40_000,
    max_cells: int = 32,
    tail_mcs: int = 1_000,
    sample_every: int = 0,
) -> list[Growth]:
    """Run independent `(seed, model)` jobs in parallel, in input order.

    A model is a :class:`Tissue`, a dict of parameters for a single cell type,
    or the result of :meth:`ThetaSpace.model`.
    """
    compiled = [(seed, _compile(m)) for seed, m in jobs]
    raw = _cpm.run_morphogenesis(list(grid), compiled, max_mcs, max_cells, tail_mcs, sample_every)
    runs = []
    for (_, model), r in zip(compiled, raw):
        names = model.type_names
        r["snapshots"] = [Snapshot(**s, type_names=names) for s in r["snapshots"]]
        history = r["history"]
        # Signed, so that differences of times cannot wrap around.
        history["mcs"] = history["mcs"].astype(np.int64)
        r["history"] = History(**history)
        runs.append(Growth(**r))
    return runs


def grow(grid: Sequence[int], seed: int, tissue: Tissue | None = None, **kwargs) -> Growth:
    """Grow one organoid from a :class:`Tissue`, or from parameters by keyword."""
    limits = {
        k: kwargs.pop(k)
        for k in ("max_mcs", "max_cells", "tail_mcs", "sample_every")
        if k in kwargs
    }
    if tissue is not None and kwargs:
        raise ValueError(f"put {sorted(kwargs)} in the Tissue, not next to it")
    return grow_many(grid, [(seed, tissue if tissue is not None else kwargs)], **limits)[0]


_COLUMNAR_2D = {
    "target_volume": 420,
    "lambda_interface": 0.002,
    "cycle_mcs": 4000,
    "j_apical_lumen": 1.0,
    "j_basolateral_lumen": 6.0,
    "division_noise": 0.05,
    "pump_pressure": 0.6,
    "mature_delay": 14_000,
    "mature_mcs": 15_000,
    "j_cell_cell_mature": 0.5,
    "j_apical_lumen_mature": 2.5,
    "j_cell_matrix_mature": 1.3,
    "pump_pressure_mature": 0.44,
    "interface_excess_mature": 1.6,
    "nucleus_fraction": 0.22,
    "nucleus_basal": 0.2,
}

#: Parameter sets by phenotype, as overrides of :func:`default_parameters`.
PRESETS_2D: dict[str, dict[str, float]] = {
    "cyst": {},
    "solid": {"pump_pressure": 0.0, "pump_pressure_mature": 0.0},
    "columnar": _COLUMNAR_2D,
}

_BASE_3D = {
    "target_volume": 450,
    "lambda_volume": 0.06,
    "lambda_interface": 6e-4,
    "interface_excess": 1.12,
    "interface_excess_mature": 1.12,
    "j_cell_cell": 1.2,
    "j_cell_cell_mature": 1.2,
    "j_cell_matrix": 0.8,
    "j_cell_matrix_mature": 0.8,
    "j_apical_matrix": 3.0,
    "j_apical_lumen": 0.5,
    "j_apical_lumen_mature": 0.5,
    "j_basolateral_lumen": 3.0,
    "j_lumen_matrix": 15.0,
    "lambda_lumen": 0.01,
    "pump_pressure": 0.8,
    "pump_pressure_mature": 0.8,
    "pump_rate": 0.02,
    "nucleation_rate": 5e-4,
    "lumen_seed_volume": 70,
    "matrix_elasticity": 1e-6,
    "cycle_mcs": 800,
    "cycle_noise": 0.25,
    "growth_min_fill": 0.86,
    "midbody_polarity": 0.8,
    "polarity_decay": 0.0015,
}

_FAST_3D = {**_BASE_3D, "cycle_mcs": 350, "j_cell_matrix": 0.95, "j_cell_matrix_mature": 0.95}

#: Tuned by eye on 100-150 cells, not calibrated to data.
PRESETS_3D: dict[str, dict[str, float]] = {
    # Sticky enough that cells never leave: one round cyst on every seed tried.
    "cyst": {**_BASE_3D, "j_cell_matrix": 1.15, "j_cell_matrix_mature": 1.15},
    "solid": {
        **_BASE_3D,
        "pump_pressure": 0.1,
        "pump_pressure_mature": 0.1,
        "j_apical_lumen": 1.2,
        "j_apical_lumen_mature": 1.2,
    },
    # A strong pump in a soft matrix flattens the wall.
    "stretched": {
        **_BASE_3D,
        "pump_pressure": 1.6,
        "pump_pressure_mature": 1.6,
        "pump_rate": 0.04,
        "matrix_elasticity": 4e-7,
    },
    # Costly ends and cheap sides, acquired after the lumen has opened.
    "tall": {
        **_BASE_3D,
        "target_volume": 800,
        "lambda_interface": 3e-4,
        "interface_excess_mature": 1.25,
        "j_cell_cell_mature": 0.6,
        "j_cell_matrix": 1.0,
        "j_cell_matrix_mature": 1.3,
        "j_apical_lumen": 0.6,
        "j_apical_lumen_mature": 1.2,
        "pump_pressure": 0.9,
        "pump_pressure_mature": 0.6,
        "mature_delay": 2500,
        "mature_mcs": 4000,
        "junction_strength": 0.1,
    },
    # Random division outruns the lumen on one side.
    "lopsided": {
        **_FAST_3D,
        "pump_pressure": 0.75,
        "pump_pressure_mature": 0.75,
        "division_noise": 9,
        "j_apical_lumen": 0.7,
        "j_apical_lumen_mature": 0.7,
        "size_noise": 0.3,
    },
    # Growth outruns a slow pump, so the wall buckles inwards.
    "folded": {
        **_BASE_3D,
        "cycle_mcs": 300,
        "pump_rate": 0.004,
        "j_apical_lumen": 0.3,
        "j_apical_lumen_mature": 0.3,
    },
    # Tethers hold a tissue together that would otherwise scatter.
    "multilumen": {
        **_BASE_3D,
        "cycle_mcs": 600,
        "j_cell_matrix": 0.58,
        "j_cell_matrix_mature": 0.58,
        "pump_pressure": 0.7,
        "pump_pressure_mature": 0.7,
        "junction_strength": 2.0,
        "junction_break": 1.0,
    },
}

#: A cytotoxic T cell, to be used as a recruited type next to a 3D preset.
#: Sizes assume that a tissue cell (about 620 voxels) is 1000 um^3. The rates
#: were picked on an uncalibrated scale of 1200 MCS per hour, at which a free
#: cell crawls at about 5 um/min; the cell cycles of the tissue presets do not
#: follow it. Match both to data before reading MCS as time.
#: It is drawn to types with `secretion` or `alarm`.
T_CELL_3D: dict[str, float] = {
    "target_volume": 105,
    "lambda_volume": 1.0,
    "lambda_interface": 0.02,
    "interface_excess": 1.15,
    "interface_excess_mature": 1.15,
    "j_cell_cell": 1.6,
    "j_cell_matrix": 0.6,
    "j_cell_matrix_mature": 0.6,
    "j_apical_lumen": 1.5,
    "j_apical_lumen_mature": 1.5,
    "apical_cos": -1.0,
    "pump_rate": 0,
    "leak_rate": 0,
    "nucleation_rate": 0,
    "lambda_act": 20,
    "max_act": 20,
    "kill_rate": 1 / (5 * 1200) / 100,
    "kill_faces": 100,
    "kill_capacity": 6,
    "vulnerability": 0,
    "death_rate": 1 / (48 * 1200),
    "antigen_driven": 1,
    "cycle_mcs": 8 * 1200,
    "cycle_noise": 0.25,
    "growth_min_fill": 0.8,
    "division_noise": 9,
    "chemotaxis": 10,
}
