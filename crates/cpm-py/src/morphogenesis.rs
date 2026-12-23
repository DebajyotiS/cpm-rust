//! Binding for `cpm_core::morphogenesis`. Plain dicts and NumPy arrays cross
//! over; `python/cpm/morphogenesis.py` gives them names and types.

use cpm_core::morphogenesis::field::Field;
use cpm_core::morphogenesis::network::{self, BoolNet, Network, OdeNet};
use cpm_core::morphogenesis::{
    run_many, summary, theta, Change, Flag, Kind, Merge, Moment, Morphogenesis, Outcome, Params,
    Recruits, RunLimits, Session, Since, Snapshot, Target, TissueModel, SHARED,
};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::collections::HashMap;

fn bad(message: String) -> PyErr {
    PyValueError::new_err(message)
}

/// Types acted on (none: shared, two: their adhesion), name, value, at, since, ramp.
type ChangeArgs = (Vec<usize>, String, f64, f64, String, f64);

/// A [`TissueModel`] held by Python. Immutable: `with_theta` returns a new one.
#[pyclass(name = "TissueModel", frozen)]
#[derive(Clone)]
pub struct PyTissueModel(TissueModel);

#[pymethods]
impl PyTissueModel {
    /// `types` is ordered `(name, overrides)`; `adhesion` and `fate` list
    /// only the pairs that differ from the defaults.
    #[new]
    #[pyo3(signature = (
        types, shared, adhesion, fate, founders, founder_spacing, recruits, schedule,
        networks=Vec::new(), network_of=Vec::new(), fields=Vec::new(),
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        types: Vec<(String, HashMap<String, f64>)>,
        shared: HashMap<String, f64>,
        adhesion: Vec<(usize, usize, f64)>,
        fate: Vec<(usize, usize, f64)>,
        founders: Vec<usize>,
        founder_spacing: f64,
        recruits: Vec<(usize, usize, u64)>,
        schedule: Vec<ChangeArgs>,
        networks: Vec<NetworkArgs>,
        network_of: Vec<Option<usize>>,
        fields: Vec<FieldArgs>,
    ) -> PyResult<Self> {
        let n = types.len();
        let mut parsed = Vec::with_capacity(n);
        for (name, overrides) in types {
            let mut p = Params::default();
            for (key, value) in &overrides {
                if n > 1 && SHARED.contains(&key.as_str()) {
                    return Err(bad(format!(
                        "{key} is shared by all cell types; pass it next to them, not inside {name:?}"
                    )));
                }
                p.set(key, *value).map_err(bad)?;
            }
            parsed.push((name, p));
        }
        let mut model = TissueModel::new(parsed);
        for (key, value) in &shared {
            if !SHARED.contains(&key.as_str()) {
                return Err(bad(format!(
                    "{key} is set per cell type; shared ones are {SHARED:?}"
                )));
            }
            model.set_shared(key, *value).map_err(bad)?;
        }
        if adhesion
            .iter()
            .chain(&fate)
            .any(|&(a, b, _)| a >= n || b >= n)
        {
            return Err(bad("adhesion and fate must name existing cell types".into()));
        }
        for (a, b, value) in adhesion {
            model.set_adhesion(a, b, value);
        }
        for (m, d, p) in fate {
            model.fate[m][d] = p;
        }
        for (m, row) in model.fate.iter_mut().enumerate() {
            row[m] = 0.0;
            row[m] = 1.0 - row.iter().sum::<f64>();
        }
        model.founders = founders;
        model.founder_spacing = founder_spacing;
        model.recruits = recruits
            .into_iter()
            .map(|(type_index, count, after_mcs)| Recruits {
                type_index,
                count,
                after_mcs,
            })
            .collect();
        model.schedule = schedule
            .into_iter()
            .map(|(types, name, value, at, since, ramp)| {
                let target = match types[..] {
                    [] => Target::Shared,
                    [t] => Target::Type(t),
                    [a, b] => Target::Pair(a, b),
                    _ => return Err(bad("a change targets at most two cell types".into())),
                };
                let since = match since.as_str() {
                    "start" => Since::Start,
                    "max_cells" => Since::MaxCells,
                    "recruits" => Since::Recruits,
                    other => {
                        return Err(bad(format!(
                            "since must be start, max_cells or recruits, got {other:?}"
                        )))
                    }
                };
                Ok(Change {
                    target,
                    name,
                    value,
                    at,
                    since,
                    ramp,
                })
            })
            .collect::<PyResult<_>>()?;
        model.fields = fields.into_iter().map(FieldArgs::build).collect();
        let field_names: Vec<String> = model.fields.iter().map(|f| f.name.clone()).collect();
        model.networks = networks
            .into_iter()
            .map(|w| w.build(&model.names, &field_names))
            .collect::<PyResult<_>>()?;
        if !network_of.is_empty() {
            if network_of.len() != n {
                return Err(bad("network_of needs one entry per cell type".into()));
            }
            model.network_of = network_of;
        }
        let mut seen = std::collections::HashSet::new();
        for name in field_names
            .iter()
            .chain(model.networks.iter().map(|w| &w.name))
        {
            if !seen.insert(name.clone()) {
                return Err(bad(format!("two fields or networks are called {name:?}")));
            }
        }
        model.validate().map_err(bad)?;
        Ok(Self(model))
    }

    #[getter]
    fn field_names(&self) -> Vec<String> {
        self.0.fields.iter().map(|f| f.name.clone()).collect()
    }

    /// Node (Boolean) or species (ODE) names of each network.
    #[getter]
    fn network_states(&self) -> Vec<(String, Vec<String>)> {
        self.0
            .networks
            .iter()
            .map(|w| {
                let names = match &w.kind {
                    network::Kind::Boolean(b) => b.nodes.clone(),
                    network::Kind::Ode(o) => o.species.clone(),
                };
                (w.name.clone(), names)
            })
            .collect()
    }

    #[getter]
    fn network_of(&self) -> Vec<Option<usize>> {
        self.0.network_of.clone()
    }

    #[getter]
    fn type_names(&self) -> Vec<String> {
        self.0.names.clone()
    }

    fn theta_names(&self) -> Vec<String> {
        theta::names(&self.0)
    }

    fn theta(&self) -> Vec<f64> {
        theta::extract(&self.0)
    }

    fn with_theta(&self, theta: Vec<f64>) -> PyResult<Self> {
        theta::inject(&self.0, &theta).map(Self).map_err(bad)
    }

    fn model_hash(&self, grid: Vec<usize>) -> String {
        self.0.hash(&grid)
    }
}

#[pyfunction]
pub fn morphogenesis_defaults(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let params = Params::default();
    let out = PyDict::new_bound(py);
    for name in Params::NAMES {
        out.set_item(name, params.get(name))?;
    }
    Ok(out)
}

#[pyfunction]
pub fn morphogenesis_versions() -> (u32, u32, Vec<&'static str>) {
    (
        theta::THETA_VERSION,
        summary::SUMMARY_VERSION,
        SHARED.to_vec(),
    )
}

#[pyfunction]
pub fn morphogenesis_summary_names(types: Vec<String>) -> Vec<String> {
    summary::names(&types)
}

/// Summary statistics of any label image, in C order.
#[pyfunction]
pub fn morphogenesis_summarise(
    py: Python<'_>,
    labels: PyReadonlyArrayDyn<'_, u32>,
    lumens: Vec<u32>,
    type_of: HashMap<u32, usize>,
    n_types: usize,
) -> PyResult<Vec<f64>> {
    let shape = labels.shape().to_vec();
    let flat: Vec<u32> = labels.as_array().iter().copied().collect();
    py.allow_threads(|| match shape[..] {
        [a, b] => summary::summarise(&flat, [a, b], &lumens, &type_of, n_types),
        [a, b, c] => summary::summarise(&flat, [a, b, c], &lumens, &type_of, n_types),
        _ => Err(format!("labels must be 2D or 3D, got {}D", shape.len())),
    })
    .map_err(bad)
}

fn snapshot<'py, const D: usize>(py: Python<'py>, s: &Snapshot<D>) -> PyResult<Bound<'py, PyDict>> {
    let n = s.bodies.len();
    let table = |f: &dyn Fn(usize, usize) -> f64| -> PyResult<Bound<'py, PyArray2<f64>>> {
        let flat: Vec<f64> = (0..n)
            .flat_map(|i| (0..D).map(move |d| (i, d)))
            .map(|(i, d)| f(i, d))
            .collect();
        PyArray1::from_vec_bound(py, flat).reshape([n, D])
    };
    let column = |f: &dyn Fn(usize) -> f64| {
        PyArray1::from_vec_bound(py, (0..n).map(f).collect::<Vec<f64>>())
    };
    let ids: Vec<u32> = s.bodies.iter().map(|b| b.0).collect();
    let parent: Vec<u32> = s.bodies.iter().map(|b| b.1.parent).collect();
    let lumen: Vec<bool> = s.bodies.iter().map(|b| b.1.kind == Kind::Lumen).collect();
    let dying: Vec<bool> = s.bodies.iter().map(|b| b.1.dying).collect();
    let type_index: Vec<i64> = s
        .bodies
        .iter()
        .map(|b| {
            if b.1.kind == Kind::Cell {
                b.1.type_index as i64
            } else {
                -1
            }
        })
        .collect();
    let shape = s.shape.to_vec();
    let out = PyDict::new_bound(py);
    out.set_item("mcs", s.mcs)?;
    out.set_item("origin", s.origin.to_vec())?;
    out.set_item(
        "labels",
        PyArray1::from_slice_bound(py, &s.labels).reshape(shape.clone())?,
    )?;
    out.set_item(
        "nuclei",
        PyArray1::from_slice_bound(py, &s.nuclei).reshape(shape.clone())?,
    )?;
    out.set_item(
        "domains",
        PyArray1::from_slice_bound(py, &s.domains).reshape(shape)?,
    )?;
    out.set_item("ids", PyArray1::from_vec_bound(py, ids))?;
    out.set_item("parent", PyArray1::from_vec_bound(py, parent))?;
    out.set_item("is_lumen", PyArray1::from_vec_bound(py, lumen))?;
    out.set_item("is_dying", PyArray1::from_vec_bound(py, dying))?;
    out.set_item("type_index", PyArray1::from_vec_bound(py, type_index))?;
    out.set_item("volume", column(&|i| s.bodies[i].1.volume))?;
    out.set_item("interface", column(&|i| s.bodies[i].1.interface))?;
    out.set_item("maturity", column(&|i| s.bodies[i].1.maturity))?;
    out.set_item("damage", column(&|i| s.bodies[i].1.damage))?;
    out.set_item(
        "contact_fraction",
        column(&|i| s.bodies[i].1.contact_fraction),
    )?;
    out.set_item("volume_target", column(&|i| s.bodies[i].1.volume_target))?;
    out.set_item("stiffness", column(&|i| s.bodies[i].1.stiffness))?;
    out.set_item("pressure", column(&|i| s.bodies[i].1.pressure))?;
    out.set_item("inflow", column(&|i| s.bodies[i].1.inflow))?;
    out.set_item("area_flow", column(&|i| s.bodies[i].1.area_flow))?;
    out.set_item("conductance", column(&|i| s.bodies[i].1.conductance))?;
    out.set_item("leak", column(&|i| s.bodies[i].1.leak))?;
    out.set_item("breach", column(&|i| s.bodies[i].1.breach))?;
    out.set_item("dealt", column(&|i| s.bodies[i].1.dealt))?;
    out.set_item("target_faces", column(&|i| s.bodies[i].1.target_faces))?;
    out.set_item("centroid", table(&|i, d| s.bodies[i].1.centroid()[d])?)?;
    out.set_item("polarity", table(&|i, d| s.bodies[i].1.polarity[d])?)?;
    let bits: Vec<u64> = s.bodies.iter().map(|b| b.1.bits).collect();
    out.set_item("bits", PyArray1::from_vec_bound(py, bits))?;
    let width = s
        .bodies
        .iter()
        .map(|b| b.1.species.len())
        .max()
        .unwrap_or(0);
    let species: Vec<f64> = s
        .bodies
        .iter()
        .flat_map(|b| (0..width).map(move |k| b.1.species.get(k).copied().unwrap_or(f64::NAN)))
        .collect();
    out.set_item(
        "species",
        PyArray1::from_vec_bound(py, species).reshape([n, width])?,
    )?;
    out.set_item("growth_scale", column(&|i| s.bodies[i].1.scale.growth))?;
    out.set_item("pump_scale", column(&|i| s.bodies[i].1.scale.pump))?;
    out.set_item("contact_scale", column(&|i| s.bodies[i].1.scale.contact))?;
    out.set_item(
        "migration_scale",
        column(&|i| s.bodies[i].1.scale.migration),
    )?;
    let fields = PyList::empty_bound(py);
    for f in &s.fields {
        fields.append((
            PyArray1::from_slice_bound(py, &f.c).reshape(f.dims.to_vec())?,
            f.coarse,
        ))?;
    }
    out.set_item("fields", fields)?;
    Ok(out)
}

fn outcome<'py, const D: usize>(py: Python<'py>, o: &Outcome<D>) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new_bound(py);
    let snaps = PyList::empty_bound(py);
    for s in &o.snapshots {
        snaps.append(snapshot(py, s)?)?;
    }
    let h = &o.history;
    let history = PyDict::new_bound(py);
    let real = |v: Vec<f64>| PyArray1::from_vec_bound(py, v);
    history.set_item(
        "mcs",
        PyArray1::from_vec_bound(py, h.iter().map(|m| m.mcs).collect()),
    )?;
    history.set_item("cells", real(h.iter().map(|m| m.cells as f64).collect()))?;
    history.set_item(
        "tissue_volume",
        real(h.iter().map(|m| m.tissue_volume).collect()),
    )?;
    history.set_item(
        "lumen_volume",
        real(h.iter().map(|m| m.lumen_volume).collect()),
    )?;
    let types = h.first().map_or(0, |m| m.deaths.len());
    let by_type = |read: &dyn Fn(&Moment) -> &Vec<usize>| {
        let flat = h.iter().flat_map(|m| read(m).iter().map(|&n| n as f64));
        real(flat.collect()).reshape([h.len(), types])
    };
    history.set_item("living", by_type(&|m| &m.living)?)?;
    history.set_item("deaths", by_type(&|m| &m.deaths)?)?;
    let flags: Vec<(&str, Option<f64>)> = o
        .flags
        .iter()
        .map(|f: &Flag| (f.kind(), f.detail()))
        .collect();
    out.set_item("snapshots", snaps)?;
    out.set_item("history", history)?;
    out.set_item("flags", flags)?;
    out.set_item("applied_at", o.applied_at.clone())?;
    let merges = PyDict::new_bound(py);
    let m = &o.merges;
    merges.set_item(
        "mcs",
        PyArray1::from_vec_bound(py, m.iter().map(|x| x.mcs as i64).collect()),
    )?;
    merges.set_item(
        "kept",
        PyArray1::from_vec_bound(py, m.iter().map(|x| x.kept).collect()),
    )?;
    merges.set_item(
        "absorbed",
        PyArray1::from_vec_bound(py, m.iter().map(|x| x.absorbed).collect()),
    )?;
    for (name, f) in [
        (
            "kept_volume",
            (|x: &Merge| x.kept_volume) as fn(&Merge) -> f64,
        ),
        ("absorbed_volume", |x| x.absorbed_volume),
        ("kept_pressure", |x| x.kept_pressure),
        ("absorbed_pressure", |x| x.absorbed_pressure),
    ] {
        merges.set_item(
            name,
            PyArray1::from_vec_bound(py, m.iter().map(f).collect()),
        )?;
    }
    out.set_item("merges", merges)?;
    out.set_item("model_hash", &o.model_hash)?;
    out.set_item("mcs", o.mcs)?;
    out.set_item("attempts", o.attempts)?;
    out.set_item("touched_edge", o.touched_edge)?;
    out.set_item("seconds", o.seconds)?;
    Ok(out)
}

/// Runs every `(seed, model)` job in parallel with the GIL released.
#[pyfunction]
pub fn run_morphogenesis(
    py: Python<'_>,
    grid: Vec<usize>,
    jobs: Vec<(u64, PyRef<'_, PyTissueModel>)>,
    max_mcs: u64,
    max_cells: usize,
    tail_mcs: u64,
    sample_every: u64,
) -> PyResult<Vec<Py<PyDict>>> {
    let jobs: Vec<(u64, TissueModel)> = jobs.iter().map(|(s, m)| (*s, m.0.clone())).collect();
    let limits = RunLimits {
        max_mcs,
        max_cells,
        tail_mcs,
        sample_every,
    };
    macro_rules! go {
        ($d:literal) => {{
            let g: [usize; $d] = grid.try_into().expect("length checked by the match");
            let all = py
                .allow_threads(|| run_many::<$d>(g, &jobs, limits))
                .map_err(bad)?;
            all.iter()
                .map(|o| outcome(py, o).map(Bound::unbind))
                .collect()
        }};
    }
    match grid.len() {
        2 => go!(2),
        3 => go!(3),
        n => Err(bad(format!("grid must have length 2 or 3, got {n}"))),
    }
}

/// One field, as `cpm.Field` passes it.
#[derive(FromPyObject)]
pub struct FieldArgs {
    #[pyo3(item)]
    name: String,
    #[pyo3(item)]
    diffusion: f64,
    #[pyo3(item)]
    decay: f64,
    #[pyo3(item)]
    boundary: f64,
    #[pyo3(item)]
    coarse: usize,
    #[pyo3(item)]
    margin: usize,
    #[pyo3(item)]
    tolerance: f64,
    #[pyo3(item)]
    max_sweeps: usize,
    #[pyo3(item)]
    secretion: Vec<f64>,
    #[pyo3(item)]
    uptake: Vec<f64>,
    #[pyo3(item)]
    chemotaxis: Vec<f64>,
    #[pyo3(item)]
    half: f64,
}

impl FieldArgs {
    fn build(self) -> Field {
        Field {
            name: self.name,
            diffusion: self.diffusion,
            decay: self.decay,
            boundary: self.boundary,
            coarse: self.coarse,
            margin: self.margin,
            tolerance: self.tolerance,
            max_sweeps: self.max_sweeps,
            secretion: self.secretion,
            uptake: self.uptake,
            chemotaxis: self.chemotaxis,
            half: self.half,
        }
    }
}

/// One network, as `cpm.BooleanNetwork` or `cpm.OdeNetwork` passes it.
/// Inputs are `(node or parameter, observable, above, scale)`; outputs
/// `(node or species, effect, on, off, above)`.
#[derive(FromPyObject)]
pub struct NetworkArgs {
    #[pyo3(item)]
    name: String,
    #[pyo3(item)]
    kind: String,
    #[pyo3(item)]
    bnd: String,
    #[pyo3(item)]
    cfg: String,
    #[pyo3(item)]
    species: Vec<(String, f64, String)>,
    #[pyo3(item)]
    params: Vec<(String, f64)>,
    #[pyo3(item)]
    max_step: f64,
    #[pyo3(item)]
    time_per_mcs: f64,
    #[pyo3(item)]
    inputs: Vec<(String, String, f64, f64)>,
    #[pyo3(item)]
    outputs: Vec<(String, String, f64, f64, f64)>,
}

fn lookup(names: &[String], name: &str, what: &str) -> PyResult<usize> {
    names
        .iter()
        .position(|n| n == name)
        .ok_or_else(|| bad(format!("unknown {what} {name:?}; there are {names:?}")))
}

impl NetworkArgs {
    fn build(self, types: &[String], fields: &[String]) -> PyResult<Network> {
        let kind = match self.kind.as_str() {
            "boolean" => network::Kind::Boolean(BoolNet::parse(&self.bnd, &self.cfg).map_err(bad)?),
            "ode" => network::Kind::Ode(
                OdeNet::new(&self.species, &self.params, self.max_step).map_err(bad)?,
            ),
            k => return Err(bad(format!("unknown network kind {k:?}"))),
        };
        let (states, vars): (Vec<String>, Vec<String>) = match &kind {
            network::Kind::Boolean(b) => (
                b.nodes.clone(),
                b.var_names.iter().map(|v| format!("${v}")).collect(),
            ),
            network::Kind::Ode(o) => (o.species.clone(), o.param_names.clone()),
        };
        let observable = |src: &str| -> PyResult<network::Observable> {
            Ok(match src.split_once(':') {
                None => match src {
                    "matrix" => network::Observable::MatrixContact,
                    "lumen" => network::Observable::LumenContact,
                    "damage" => network::Observable::Damage,
                    "volume" => network::Observable::RelativeVolume,
                    _ => return Err(bad(format!("unknown input source {src:?}"))),
                },
                Some(("contact", t)) => {
                    network::Observable::TypeContact(lookup(types, t, "cell type")?)
                }
                Some(("field", f)) => network::Observable::Field(lookup(fields, f, "field")?),
                Some(_) => return Err(bad(format!("unknown input source {src:?}"))),
            })
        };
        let mut inputs = Vec::new();
        for (target, src, above, scale) in &self.inputs {
            let sink = if let Some(i) = vars.iter().position(|v| v == target) {
                network::Sink::Var {
                    index: i,
                    scale: *scale,
                }
            } else if matches!(kind, network::Kind::Boolean(_)) {
                network::Sink::Node {
                    index: lookup(&states, target, "node")?,
                    threshold: *above,
                }
            } else {
                return Err(bad(format!(
                    "ODE inputs set parameters; {target:?} is not one of {vars:?}"
                )));
            };
            inputs.push(network::Input {
                observable: observable(src)?,
                sink,
            });
        }
        let mut outputs = Vec::new();
        for (source, effect, on, off, above) in &self.outputs {
            let target = match effect.split_once(':') {
                None => match effect.as_str() {
                    "growth" => network::Target::Growth,
                    "pump" => network::Target::Pump,
                    "contact" => network::Target::Contact,
                    "migration" => network::Target::Migration,
                    "die" => network::Target::Die,
                    _ => return Err(bad(format!("unknown output effect {effect:?}"))),
                },
                Some(("secretion", f)) => network::Target::Secretion(lookup(fields, f, "field")?),
                Some(("become", t)) => network::Target::Become(lookup(types, t, "cell type")?),
                Some(_) => return Err(bad(format!("unknown output effect {effect:?}"))),
            };
            outputs.push(network::Output {
                source: lookup(&states, source, "node or species")?,
                threshold: *above,
                target,
                on: *on,
                off: *off,
            });
        }
        Ok(Network {
            name: self.name,
            kind,
            time_per_mcs: self.time_per_mcs,
            inputs,
            outputs,
        })
    }
}

enum AnyRun {
    D2(Box<Morphogenesis<2>>, Option<Session<2>>),
    D3(Box<Morphogenesis<3>>, Option<Session<3>>),
}

/// A run stepped from Python. Nothing calls back into Python while it runs.
#[pyclass(name = "Run")]
pub struct PyRun(AnyRun);

macro_rules! with_run {
    ($self:ident, $sim:ident, $session:ident => $body:expr) => {
        match &mut $self.0 {
            AnyRun::D2($sim, $session) => $body,
            AnyRun::D3($sim, $session) => $body,
        }
    };
}

fn finished<T>(s: &mut Option<T>) -> PyResult<&mut T> {
    s.as_mut()
        .ok_or_else(|| bad("this run has finished".into()))
}

#[pymethods]
impl PyRun {
    #[new]
    fn new(
        grid: Vec<usize>,
        seed: u64,
        model: PyRef<'_, PyTissueModel>,
        max_mcs: u64,
        max_cells: usize,
        tail_mcs: u64,
        sample_every: u64,
    ) -> PyResult<Self> {
        let limits = RunLimits {
            max_mcs,
            max_cells,
            tail_mcs,
            sample_every,
        };
        let m = model.0.clone();
        Ok(Self(match grid[..] {
            [a, b] => {
                let mut sim = Box::new(Morphogenesis::<2>::new([a, b], seed, m).map_err(bad)?);
                let s = sim.start(limits);
                AnyRun::D2(sim, Some(s))
            }
            [a, b, c] => {
                let mut sim = Box::new(Morphogenesis::<3>::new([a, b, c], seed, m).map_err(bad)?);
                let s = sim.start(limits);
                AnyRun::D3(sim, Some(s))
            }
            _ => {
                return Err(bad(format!(
                    "grid must have length 2 or 3, got {}",
                    grid.len()
                )))
            }
        }))
    }

    /// Run up to `mcs` more MCS with the GIL released; returns whether the run has ended.
    fn advance(&mut self, py: Python<'_>, mcs: u64) -> PyResult<bool> {
        with_run!(self, sim, session => {
            let s = finished(session)?;
            Ok(py.allow_threads(|| sim.advance(s, mcs)))
        })
    }

    #[getter]
    fn mcs(&mut self) -> u64 {
        with_run!(self, sim, _session => sim.mcs)
    }

    #[getter]
    fn done(&mut self) -> bool {
        with_run!(self, sim, session => session.as_ref().is_none_or(|s| sim.mcs >= s.stop()))
    }

    fn now<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_run!(self, sim, _session => snapshot(py, &sim.now()))
    }

    fn set_scale(&mut self, ids: Vec<usize>, name: String, values: Vec<f64>) -> PyResult<()> {
        if ids.len() != values.len() {
            return Err(bad("one value per id".into()));
        }
        with_run!(self, sim, _session => {
            for (id, v) in ids.iter().zip(&values) {
                sim.set_scale(*id, &name, *v).map_err(bad)?;
            }
            Ok(())
        })
    }

    fn set_type(&mut self, ids: Vec<usize>, type_index: usize) -> PyResult<()> {
        with_run!(self, sim, _session => {
            for id in ids {
                sim.set_type(id, type_index).map_err(bad)?;
            }
            Ok(())
        })
    }

    fn kill(&mut self, ids: Vec<usize>) -> PyResult<()> {
        with_run!(self, sim, _session => {
            for id in ids {
                sim.kill(id).map_err(bad)?;
            }
            Ok(())
        })
    }

    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        with_run!(self, sim, session => {
            let s = session.take().ok_or_else(|| bad("this run has finished".into()))?;
            let o = py.allow_threads(|| sim.finish(s));
            outcome(py, &o)
        })
    }
}
