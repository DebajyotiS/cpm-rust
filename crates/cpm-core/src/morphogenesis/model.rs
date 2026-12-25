//! What a tissue is made of: cell types, how they stick, what they become.

use super::field::Field;
use super::network::Network;
use super::schedule::{self, Change, Target};
use super::Params;

/// Parameters of the lumen, the matrix or the sampler rather than of a cell.
/// Every type holds the same value; [`TissueModel::set_shared`] keeps it so.
pub const SHARED: &[&str] = &[
    "lambda_lumen",
    "j_lumen_matrix",
    "matrix_elasticity",
    "lumen_seed_volume",
    "lumen_seed_radius",
    "lumen_young_stiffness",
    "lumen_young_mcs",
    "breach_leak",
    "attractant_range",
    "attractant_half",
    "update_every",
    "wide_stencil",
    "uniform_proposal",
    "j_apical_apical",
    "j_apical_lateral",
    "j_apical_basal",
    "j_lateral_basal",
    "j_basal_basal",
];

/// Cells that arrive from outside once the tissue has grown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recruits {
    pub type_index: usize,
    pub count: usize,
    /// MCS after the tissue reached `max_cells`.
    pub after_mcs: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TissueModel {
    pub names: Vec<String>,
    pub types: Vec<Params>,
    /// Symmetric contact energy between cells of two types. The diagonal and
    /// each type's `j_cell_cell` are the same number.
    pub adhesion: Vec<Vec<f64>>,
    /// `fate[m][d]`: probability that a daughter of an `m` cell is a `d` cell.
    pub fate: Vec<Vec<f64>>,
    /// The type of every cell placed at the start.
    pub founders: Vec<usize>,
    /// Distance between founders in cell diameters. At 1 they touch and end up
    /// sharing a lumen; further apart each grows its own cyst before they meet.
    pub founder_spacing: f64,
    pub recruits: Vec<Recruits>,
    /// Parameters that change during the run.
    pub schedule: Vec<Change>,
    /// Intracellular networks; a type runs at most one.
    pub networks: Vec<Network>,
    /// `network_of[t]`: the network cells of type `t` run, if any. Cells that
    /// change type keep their network state if the new type runs the same one.
    pub network_of: Vec<Option<usize>>,
    /// Diffusing fields.
    pub fields: Vec<Field>,
}

impl Default for TissueModel {
    fn default() -> Self {
        Self::single(Params::default())
    }
}

impl TissueModel {
    /// One cell type, grown from one cell.
    pub fn single(params: Params) -> Self {
        Self::new(vec![("cell".into(), params)])
    }

    /// Unlike types stick as the mean of their own `j_cell_cell`, daughters
    /// keep their mother's type, and one cell of the first type founds the
    /// tissue. Edit the fields to change any of these.
    pub fn new(types: Vec<(String, Params)>) -> Self {
        let n = types.len();
        let (names, types): (Vec<_>, Vec<_>) = types.into_iter().unzip();
        let pair = |a: &Params, b: &Params| 0.5 * (a.j_cell_cell + b.j_cell_cell);
        let adhesion = types
            .iter()
            .map(|a| types.iter().map(|b| pair(a, b)).collect())
            .collect();
        let fate = (0..n)
            .map(|m| (0..n).map(|d| f64::from(u8::from(m == d))).collect())
            .collect();
        Self {
            names,
            types,
            adhesion,
            fate,
            founders: vec![0],
            founder_spacing: 1.0,
            recruits: Vec::new(),
            schedule: Vec::new(),
            networks: Vec::new(),
            network_of: vec![None; n],
            fields: Vec::new(),
        }
    }

    /// Run `network` in every cell of the given types.
    pub fn attach(&mut self, network: Network, types: &[usize]) -> usize {
        self.networks.push(network);
        let k = self.networks.len() - 1;
        for &t in types {
            self.network_of[t] = Some(k);
        }
        k
    }

    /// Where the [`SHARED`] values are read from.
    pub fn shared(&self) -> &Params {
        &self.types[0]
    }

    pub fn set_shared(&mut self, name: &str, value: f64) -> Result<(), String> {
        self.types.iter_mut().try_for_each(|t| t.set(name, value))
    }

    /// Set `J[a][b]` and keep the matrix, and `j_cell_cell`, consistent.
    pub fn set_adhesion(&mut self, a: usize, b: usize, value: f64) {
        self.adhesion[a][b] = value;
        self.adhesion[b][a] = value;
        if a == b {
            self.types[a].j_cell_cell = value;
        }
    }

    /// Whether a mechanism is on in any type.
    pub fn any(&self, strength: impl Fn(&Params) -> f64) -> bool {
        self.types.iter().any(|t| strength(t) > 0.0)
    }

    pub fn validate(&self) -> Result<(), String> {
        let n = self.types.len();
        if n == 0 || self.names.len() != n {
            return Err("a tissue needs at least one named cell type".into());
        }
        for (name, t) in self.names.iter().zip(&self.types) {
            t.validate()
                .map_err(|e| format!("cell type {name:?}: {e}"))?;
            if let Some(s) = SHARED.iter().find(|s| t.get(s) != self.types[0].get(s)) {
                return Err(format!(
                    "{s} is shared by all cell types, but {name:?} differs"
                ));
            }
        }
        for (label, m) in [("adhesion", &self.adhesion), ("fate", &self.fate)] {
            if m.len() != n || m.iter().any(|row| row.len() != n) {
                return Err(format!("{label} must be {n} x {n}, one row per cell type"));
            }
            if m.iter().flatten().any(|x| !x.is_finite()) {
                return Err(format!("{label} must be finite"));
            }
        }
        for a in 0..n {
            if (0..n).any(|b| self.adhesion[a][b] != self.adhesion[b][a]) {
                return Err("adhesion must be symmetric".into());
            }
            if self.adhesion[a][a] != self.types[a].j_cell_cell {
                return Err(format!(
                    "adhesion[{a}][{a}] and j_cell_cell of {:?} are the same quantity but differ",
                    self.names[a]
                ));
            }
            let total: f64 = self.fate[a].iter().sum();
            if self.fate[a].iter().any(|&p| p < 0.0) || (total - 1.0).abs() > 1e-9 {
                return Err(format!(
                    "fate row {:?} must be non-negative and sum to 1",
                    self.names[a]
                ));
            }
        }
        if self.founders.is_empty() || self.founders.iter().any(|&t| t >= n) {
            return Err("founders must name at least one existing cell type".into());
        }
        if !self.founder_spacing.is_finite() || self.founder_spacing < 1.0 {
            return Err("founder_spacing must be at least 1".into());
        }
        if self.recruits.iter().any(|r| r.type_index >= n) {
            return Err("recruits must name an existing cell type".into());
        }
        if self.network_of.len() != n
            || self
                .network_of
                .iter()
                .flatten()
                .any(|&k| k >= self.networks.len())
        {
            return Err(
                "network_of needs one entry per cell type, naming an existing network".into(),
            );
        }
        for f in &self.fields {
            f.validate(n)?;
        }
        for w in &self.networks {
            w.validate(n, self.fields.len())?;
        }
        schedule::validate(self)
    }

    /// Changes whenever the model, grid or any layout version does.
    pub fn hash(&self, grid: &[usize]) -> String {
        let mut h = blake3::Hasher::new();
        for v in [super::theta::THETA_VERSION, super::summary::SUMMARY_VERSION] {
            h.update(&v.to_le_bytes());
        }
        h.update(env!("CARGO_PKG_VERSION").as_bytes());
        let mut number = |x: f64| {
            h.update(&x.to_bits().to_le_bytes());
        };
        grid.iter().for_each(|&g| number(g as f64));
        for t in &self.types {
            Params::NAMES
                .iter()
                .for_each(|n| number(t.get(n).expect("listed name")));
        }
        self.adhesion
            .iter()
            .chain(&self.fate)
            .flatten()
            .for_each(|&x| number(x));
        self.founders.iter().for_each(|&t| number(t as f64));
        number(self.founder_spacing);
        for r in &self.recruits {
            [r.type_index as f64, r.count as f64, r.after_mcs as f64]
                .into_iter()
                .for_each(&mut number);
        }
        for c in &self.schedule {
            let (kind, a, b) = match c.target {
                Target::Shared => (0, 0, 0),
                Target::Type(t) => (1, t, 0),
                Target::Pair(a, b) => (2, a, b),
            };
            [kind as f64, a as f64, b as f64, c.value, c.at, c.ramp]
                .into_iter()
                .chain([f64::from(c.since as u8)])
                .for_each(&mut number);
        }
        self.schedule.iter().for_each(|c| {
            h.update(c.name.as_bytes());
            h.update(&[0]);
        });
        self.names.iter().for_each(|n| {
            h.update(n.as_bytes());
            h.update(&[0]);
        });
        // Absent mechanisms add nothing, so older models keep their hash.
        if !self.fields.is_empty() || !self.networks.is_empty() {
            h.update(
                format!("{:?}{:?}{:?}", self.fields, self.networks, self.network_of).as_bytes(),
            );
        }
        h.finalize().to_hex()[..16].to_string()
    }
}
