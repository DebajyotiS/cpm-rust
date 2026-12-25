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
class Input:
    """What a cell feeds into its network each update.

    `source` is one of ``"matrix"`` or ``"lumen"`` (faces touching them),
    ``"contact:<type>"`` (faces touching cells of that type), ``"damage"``,
    ``"volume"`` (over birth volume) or ``"field:<name>"`` (concentration at the
    centroid). A Boolean node is held on while the source is above `above`; a
    parameter (``"$name"`` in a Boolean network) is set to `scale` times it.
    """

    source: str
    above: float = 0.0
    scale: float = 1.0


@dataclass(frozen=True)
class Output:
    """What a network node or species does to its cell.

    `effect` is one of ``"growth"``, ``"pump"``, ``"contact"``, ``"migration"``
    or ``"secretion:<field>"``, each a multiplier that is `on` while the node
    is on (an ODE species: above `above`) and `off` otherwise; or ``"die"`` or
    ``"become:<type>"``, which act while it is on. Several outputs on one
    multiplier multiply.
    """

    effect: str
    on: float = 1.0
    off: float = 1.0
    above: float = 0.0


def _io(inputs: Mapping[str, Input], outputs: Sequence[tuple[str, Output]]) -> dict:
    return {
        "inputs": [(t, i.source, float(i.above), float(i.scale)) for t, i in dict(inputs).items()],
        "outputs": [(s, o.effect, float(o.on), float(o.off), float(o.above)) for s, o in outputs],
    }


@dataclass(frozen=True)
class BooleanNetwork:
    """A stochastic Boolean network in MaBoSS's format, run in every cell.

    `bnd` and `cfg` are the text of a MaBoSS ``.bnd`` and ``.cfg``. Supported:
    ``Node`` blocks with ``logic``, ``rate_up`` and ``rate_down`` (other
    attributes are ignored); ``$name = value;`` and ``N.istate = ...;`` in the
    cfg. A node without ``istate`` starts at random, as in MaBoSS. At most 64
    nodes. `time_per_mcs` is the network time that passes per MCS.

    `inputs` maps a node or a ``"$parameter"`` to an :class:`Input`;
    `outputs` lists ``(node, Output)``.
    """

    bnd: str
    cfg: str = ""
    time_per_mcs: float = 0.01
    inputs: Mapping[str, Input] = field(default_factory=dict)
    outputs: Sequence[tuple[str, Output]] = ()
    name: str = "network"

    def _args(self) -> dict:
        return {
            "name": self.name,
            "kind": "boolean",
            "bnd": self.bnd,
            "cfg": self.cfg,
            "species": [],
            "params": [],
            "max_step": 1.0,
            "time_per_mcs": float(self.time_per_mcs),
            **_io(self.inputs, self.outputs),
        }

    @classmethod
    def from_files(cls, bnd: str, cfg: str = "", **kwargs) -> BooleanNetwork:
        """Read a ``.bnd`` and, if given, a ``.cfg`` file."""
        with open(bnd) as f:
            bnd_text = f.read()
        cfg_text = ""
        if cfg:
            with open(cfg) as f:
                cfg_text = f.read()
        return cls(bnd_text, cfg_text, **kwargs)


@dataclass(frozen=True)
class OdeNetwork:
    """Ordinary differential equations, integrated in every cell with RK4.

    `species` maps a name to ``(initial value, d/dt expression)``; `params`
    maps a name to its value. Expressions may use ``+ - * / ^``, comparisons,
    ``cond ? a : b`` and ``exp ln log10 sqrt abs pow min max floor ceil``.
    `inputs` maps a parameter to an :class:`Input`; `outputs` lists
    ``(species, Output)``, with `Output.above` as the threshold.
    """

    species: Mapping[str, tuple[float, str]]
    params: Mapping[str, float] = field(default_factory=dict)
    time_per_mcs: float = 0.01
    max_step: float = 0.01
    inputs: Mapping[str, Input] = field(default_factory=dict)
    outputs: Sequence[tuple[str, Output]] = ()
    name: str = "network"

    def _args(self) -> dict:
        return {
            "name": self.name,
            "kind": "ode",
            "bnd": "",
            "cfg": "",
            "species": [(n, float(v), str(e)) for n, (v, e) in self.species.items()],
            "params": [(n, float(v)) for n, v in self.params.items()],
            "max_step": float(self.max_step),
            "time_per_mcs": float(self.time_per_mcs),
            **_io(self.inputs, self.outputs),
        }

    @classmethod
    def from_sbml(cls, source: str, **kwargs) -> OdeNetwork:
        """Read an SBML model (a path or the XML text). Needs ``python-libsbml``.

        Reactions, rate rules and assignment rules are turned into equations;
        function definitions and initial assignments are expanded. Events,
        delays, algebraic rules and ``piecewise`` raise an error.
        """
        from .sbml import ode_from_sbml

        species, params = ode_from_sbml(source)
        return cls(species=species, params=params, **kwargs)


@dataclass(frozen=True)
class Field:
    """A diffusing substance, settled around the tissue at every update.

    Solves ``D lap(c) - (decay + uptake) c + secretion = 0`` on a grid
    `coarse` sites apart, `margin` nodes beyond the tissue; outside, `c` is
    `boundary`. `secretion` (amount per MCS per cell), `uptake` (per MCS per
    site of cell volume) and `chemotaxis` (pull up the relative gradient)
    map cell types to values; types not named have 0. The decay length is
    ``sqrt(diffusion / decay)`` sites.
    """

    name: str
    diffusion: float
    decay: float = 0.0
    boundary: float = 0.0
    secretion: Mapping[str, float] = field(default_factory=dict)
    uptake: Mapping[str, float] = field(default_factory=dict)
    chemotaxis: Mapping[str, float] = field(default_factory=dict)
    half: float = 0.01
    coarse: int = 4
    margin: int = 4
    tolerance: float = 1e-4
    max_sweeps: int = 200

    def _args(self, names: Sequence[str]) -> dict:
        for what, m in (
            ("secretion", self.secretion),
            ("uptake", self.uptake),
            ("chemotaxis", self.chemotaxis),
        ):
            unknown = set(m) - set(names)
            if unknown:
                raise ValueError(f"field {self.name}: {what} names unknown types {sorted(unknown)}")

        def per_type(m: Mapping[str, float]) -> list[float]:
            return [float(m.get(n, 0.0)) for n in names]

        return {
            "name": self.name,
            "diffusion": float(self.diffusion),
            "decay": float(self.decay),
            "boundary": float(self.boundary),
            "coarse": int(self.coarse),
            "margin": int(self.margin),
            "tolerance": float(self.tolerance),
            "max_sweeps": int(self.max_sweeps),
            "secretion": per_type(self.secretion),
            "uptake": per_type(self.uptake),
            "chemotaxis": per_type(self.chemotaxis),
            "half": float(self.half),
        }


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

    `networks` maps a cell type to the :class:`BooleanNetwork` or
    :class:`OdeNetwork` its cells run; give several types the same object to
    share one network, whose state then survives a change between them.
    `fields` lists every :class:`Field`.
    """

    types: Mapping[str, Mapping[str, float]]
    shared: Mapping[str, float] = field(default_factory=dict)
    adhesion: Mapping[tuple[str, str], float] = field(default_factory=dict)
    fate: Mapping[tuple[str, str], float] = field(default_factory=dict)
    founders: Mapping[str, int] | None = None
    recruits: Sequence[tuple[str, int, int]] = ()
    founder_spacing: float = 1.0
    schedule: Sequence[Change] = ()
    networks: Mapping[str, BooleanNetwork | OdeNetwork] = field(default_factory=dict)
    fields: Sequence[Field] = ()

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
        # One engine network per distinct object, in order of first use.
        distinct: list = []
        for net in self.networks.values():
            if not any(net is d for d in distinct):
                distinct.append(net)
        network_of = [None] * len(names)
        for t, net in self.networks.items():
            network_of[at(t)] = next(k for k, d in enumerate(distinct) if d is net)
        network_args = []
        for k, net in enumerate(distinct):
            a = net._args()
            if a["name"] == "network" and len(distinct) > 1:
                a["name"] = f"network{k}"
            network_args.append(a)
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
            networks=network_args,
            network_of=network_of,
            fields=[f._args(names) for f in self.fields],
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


#: Names of the values in :attr:`Snapshot.domains`.
DOMAIN_NAMES = ("none", "apical", "lateral", "basal")


@dataclass(frozen=True)
class Snapshot:
    """State cropped to the tissue. Per-object arrays share the order of `ids`.

    `type_index` is -1 for lumens. `domains` gives each cell site's domain by
    the rule the contact energies use: 1 apical, 2 lateral, 3 basal, and 0
    for lumen and matrix (names in :data:`DOMAIN_NAMES`). `contact_fraction`
    is each cell's running fraction of surface faces against other cells,
    the signal contact inhibition reads (0 for lumens). `volume_target` is
    each body's target volume. For lumens, `stiffness` is the multiple of
    `lambda_lumen` in force and `pressure` is
    `2 lambda_lumen stiffness (volume_target - volume)`, the pressure the
    pump and leak respond to; `pressure` is 0 for cells. For lumens,
    `inflow`, `area_flow`, `conductance`, `leak` and `breach` are the pump
    terms from the last update: the target changes by
    `inflow + area_flow - (conductance + leak) * pressure - breach_leak * breach`
    per MCS. `area_flow` is negative where lining cells have more apical
    contact than `pump_area`; `breach` counts lumen faces open to the matrix.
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
    domains: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint8))
    contact_fraction: np.ndarray = field(default_factory=lambda: np.zeros(0))
    volume_target: np.ndarray = field(default_factory=lambda: np.zeros(0))
    stiffness: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pressure: np.ndarray = field(default_factory=lambda: np.zeros(0))
    inflow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    area_flow: np.ndarray = field(default_factory=lambda: np.zeros(0))
    conductance: np.ndarray = field(default_factory=lambda: np.zeros(0))
    leak: np.ndarray = field(default_factory=lambda: np.zeros(0))
    breach: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bits: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.uint64))
    species: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    growth_scale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    pump_scale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    contact_scale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    migration_scale: np.ndarray = field(default_factory=lambda: np.zeros(0))
    fields: list = field(default_factory=list)
    field_names: list[str] = field(default_factory=list)
    network_states: list = field(default_factory=list)
    network_of: list = field(default_factory=list)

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

    def field(self, name: str) -> tuple[np.ndarray, int]:
        """A field's values on its grid, and the grid spacing in sites.

        Node ``i`` along an axis sits at lattice position ``i * spacing``.
        """
        values, spacing = self.fields[self.field_names.index(name)]
        return values, spacing

    def _network_slot(self, name: str) -> tuple[int, int]:
        if "." in name:
            net, state = name.split(".", 1)
            for k, (n, states) in enumerate(self.network_states):
                if n == net and state in states:
                    return k, states.index(state)
        hits = [
            (k, states.index(name))
            for k, (_, states) in enumerate(self.network_states)
            if name in states
        ]
        if len(hits) != 1:
            raise ValueError(f"{name!r} names {len(hits)} network states; use 'network.state'")
        return hits[0]

    def _runs(self, k: int) -> np.ndarray:
        return np.array(
            [t >= 0 and self.network_of[t] == k for t in self.type_index.tolist()], dtype=bool
        )

    def node(self, name: str) -> np.ndarray:
        """Whether a Boolean node is on, per object; False where it does not run."""
        k, i = self._network_slot(name)
        return self._runs(k) & ((self.bits >> np.uint64(i)) & np.uint64(1)).astype(bool)

    def amount(self, name: str) -> np.ndarray:
        """An ODE species per object; NaN where it does not run."""
        k, i = self._network_slot(name)
        out = np.full(len(self.ids), np.nan)
        runs = self._runs(k)
        out[runs] = self.species[runs, i]
        return out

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
class Merges:
    """Every lumen fusion of a run, one entry per fusion, in order.

    `kept` is the lumen that keeps its id: the first of the two that the
    engine's interface scan finds, not necessarily the larger. Volumes and
    pressures (`2 lambda_lumen stiffness (V* - V)`) are taken just before the
    fusion.
    """

    mcs: np.ndarray
    kept: np.ndarray
    absorbed: np.ndarray
    kept_volume: np.ndarray
    absorbed_volume: np.ndarray
    kept_pressure: np.ndarray
    absorbed_pressure: np.ndarray

    def __len__(self) -> int:
        return len(self.mcs)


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
    merges: Merges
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
    return [_growth(model, r) for (_, model), r in zip(compiled, raw)]


def _snapshot(model: _cpm.TissueModel, s: dict) -> Snapshot:
    return Snapshot(
        **s,
        type_names=model.type_names,
        field_names=model.field_names,
        network_states=model.network_states,
        network_of=model.network_of,
    )


def _growth(model: _cpm.TissueModel, r: dict) -> Growth:
    r["snapshots"] = [_snapshot(model, s) for s in r["snapshots"]]
    history = r["history"]
    # Signed, so that differences of times cannot wrap around.
    history["mcs"] = history["mcs"].astype(np.int64)
    r["history"] = History(**history)
    r["merges"] = Merges(**r["merges"])
    return Growth(**r)


class Run:
    """A run stepped from Python, for rules the engine does not have.

    Between calls to :meth:`advance` read the state with :meth:`now` and
    change cells with :meth:`set`, :meth:`become` and :meth:`kill`. Python is
    never called from inside the Monte Carlo loop, so a rule applies from the
    next MCS on. Stepping without changes gives exactly the run of
    :func:`grow` with the same seed.
    """

    def __init__(
        self,
        grid: Sequence[int],
        seed: int,
        tissue: Tissue | Mapping[str, float],
        max_mcs: int = 40_000,
        max_cells: int = 32,
        tail_mcs: int = 1_000,
        sample_every: int = 0,
    ) -> None:
        self._model = _compile(tissue)
        self._raw = _cpm.Run(
            list(grid), seed, self._model, max_mcs, max_cells, tail_mcs, sample_every
        )

    @property
    def mcs(self) -> int:
        return self._raw.mcs

    @property
    def done(self) -> bool:
        """Whether the run has reached its end (max_mcs, or the tail after max_cells)."""
        return self._raw.done

    def advance(self, mcs: int) -> bool:
        """Run up to `mcs` more MCS; returns :attr:`done`."""
        return self._raw.advance(int(mcs))

    def now(self) -> Snapshot:
        return _snapshot(self._model, self._raw.now())

    def set(
        self,
        ids: Iterable[int],
        *,
        growth: float | None = None,
        pump: float | None = None,
        contact: float | None = None,
        migration: float | None = None,
        secretion: Mapping[str, float] | None = None,
    ) -> None:
        """Set multipliers of the given cells (1 restores the type's value).

        A network's outputs multiply onto these from its next update.
        """
        ids = [int(i) for i in ids]
        named = {"growth": growth, "pump": pump, "contact": contact, "migration": migration}
        for name, v in named.items():
            if v is not None:
                self._raw.set_scale(ids, name, [float(v)] * len(ids))
        for f, v in dict(secretion or {}).items():
            k = self._model.field_names.index(f)
            self._raw.set_scale(ids, f"secretion:{k}", [float(v)] * len(ids))

    def become(self, ids: Iterable[int], type_name: str) -> None:
        self._raw.set_type([int(i) for i in ids], self._model.type_names.index(type_name))

    def kill(self, ids: Iterable[int]) -> None:
        """Start the death of the given cells."""
        self._raw.kill([int(i) for i in ids])

    def finish(self) -> Growth:
        return _growth(self._model, self._raw.finish())


def start(grid: Sequence[int], seed: int, tissue: Tissue | None = None, **kwargs) -> Run:
    """Like :func:`grow`, but returns a :class:`Run` to step from Python."""
    limits = {
        k: kwargs.pop(k)
        for k in ("max_mcs", "max_cells", "tail_mcs", "sample_every")
        if k in kwargs
    }
    if tissue is not None and kwargs:
        raise ValueError(f"put {sorted(kwargs)} in the Tissue, not next to it")
    return Run(grid, seed, tissue if tissue is not None else kwargs, **limits)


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
