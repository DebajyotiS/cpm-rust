//! Binding for `cpm_core::morphogenesis`. Plain dicts and NumPy arrays cross
//! over; `python/cpm/morphogenesis.py` gives them names and types.

use cpm_core::morphogenesis::{
    run_many, summary, theta, Change, Flag, Kind, Moment, Outcome, Params, Recruits, RunLimits,
    Since, Snapshot, Target, TissueModel, SHARED,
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
        for m in 0..n {
            let leaving: f64 = (0..n).filter(|&d| d != m).map(|d| model.fate[m][d]).sum();
            model.fate[m][m] = 1.0 - leaving;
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
        model.validate().map_err(bad)?;
        Ok(Self(model))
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
        PyArray1::from_slice_bound(py, &s.nuclei).reshape(shape)?,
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
    out.set_item("dealt", column(&|i| s.bodies[i].1.dealt))?;
    out.set_item("target_faces", column(&|i| s.bodies[i].1.target_faces))?;
    out.set_item("centroid", table(&|i, d| s.bodies[i].1.centroid()[d])?)?;
    out.set_item("polarity", table(&|i, d| s.bodies[i].1.polarity[d])?)?;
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
