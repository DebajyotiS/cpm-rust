//! Epithelial morphogenesis: growth from one cell, polarity, oriented
//! division, pump-driven lumens, breakable junctions.
//!
//! This is a sibling of [`crate::model::CPM`], not an extension of it. The
//! validated engine assumes a fixed set of cells, integer interface counts
//! and a one-site halo. Division, weighted wide stencils and lumens violate
//! all three, so adding them there would put those guarantees at risk. The
//! two engines share the RNG (`rng.rs`), the topology tables
//! (`simple_point.rs`) and the binomial-thinned interface proposal that
//! `config::ProposalMode::EdgeList` uses.
//!
//! Sampling is Metropolis at `T = 1`. Only sites with a foreign face
//! neighbour are ever proposed, and one MCS still means `N_sites` uniform
//! attempts, so the cost of a run does not depend on the size of the box.
//!
//! The conservative part is
//!
//! ```text
//! H = sum_cells  lambda_V (V - V*)^2 + lambda_I (I - I*)^2
//!   + sum_lumens lambda_L (V - V*)^2
//!   + alpha V_tissue^2                         (elastic matrix)
//!   + sum_links  lambda_J max(0, d_ij - d0)^2  (junction tethers)
//!   + sum_<x,y>  w(x-y) J(x, y)                (contact energy)
//! ```
//!
//! `J` depends on cell polarity: a cell's lumen-facing cost is low only
//! inside its apical cone. Polarity, targets and links are updated every
//! `update_every` MCS, between sweeps.
//!
//! Every cell type carries its own [`Params`] ([`TissueModel`]), so any
//! mechanism can differ between types. Migration is the Act model of
//! `energy::ActTerm`: non-conservative, priced in acceptance only, and absent
//! from [`Morphogenesis::energy`].

// Axis loops index several `[f64; D]` at once; iterators would obscure them.
#![allow(clippy::needless_range_loop)]

pub mod field;
mod model;
pub mod network;
pub mod schedule;
pub mod status;
pub mod summary;
pub mod theta;

pub use model::{Recruits, TissueModel, SHARED};
pub use schedule::{Change, Since, Target};
pub use status::{Flag, Moment};

use self::schedule::{Landmarks, Progress};
use crate::connectivity::topology_offset_deltas;
use crate::rng::{rng_from_seed, Rng};
use crate::simple_point::{canonical_offsets_2d, simple_point_table_3d, FastChecker};
use crate::simple_point::{direct_checker_3d, SimplePointTable2D};
use rand::Rng as _;
use rand_distr::{Binomial, Distribution, StandardNormal};
use std::collections::HashMap;
use std::sync::OnceLock;

/// Wide enough for the radius-3 planar stencil.
const PAD: usize = 3;
/// Contact weights are normalised so a flat interface costs `3 J` per unit
/// length (2D) or area (3D), the value the unweighted Moore stencil gives.
const CONTACT_NORM: f64 = 3.0;
/// Marks a site as visited during a flood fill, then cleared.
const MARK: u32 = 1 << 31;

macro_rules! params {
    ($($(#[$doc:meta])* $name:ident = $default:expr;)*) => {
        /// Every coupling and rate. Energies are in units of `T`, lengths in
        /// sites, times in MCS.
        #[derive(Clone, Debug, PartialEq)]
        pub struct Params { $($(#[$doc])* pub $name: f64,)* }
        impl Default for Params {
            fn default() -> Self { Self { $($name: $default,)* } }
        }
        impl Params {
            pub const NAMES: &'static [&'static str] = &[$(stringify!($name),)*];
            /// Set a parameter by name; `Err` carries an actionable message.
            pub fn set(&mut self, name: &str, value: f64) -> Result<(), String> {
                if !value.is_finite() { return Err(format!("{name} must be finite, got {value}")); }
                match name {
                    $(stringify!($name) => self.$name = value,)*
                    _ => return Err(format!("unknown parameter {name:?}; expected one of {:?}", Self::NAMES)),
                }
                Ok(())
            }
            pub fn get(&self, name: &str) -> Option<f64> {
                match name { $(stringify!($name) => Some(self.$name),)* _ => None }
            }
        }
    };
}

params! {
    /// Volume of a newborn cell; it doubles before dividing.
    target_volume = 220.0;
    lambda_volume = 0.05;
    lambda_interface = 0.006;
    /// Target interface relative to a disc or sphere of the same volume.
    interface_excess = 1.08;
    interface_excess_mature = 1.08;
    /// Log-normal spread of cell size; half of it is inherited.
    size_noise = 0.0;

    j_cell_cell = 1.6;
    j_cell_cell_mature = 1.6;
    /// Basal face against the matrix. While `basal_cos <= -1`, every face
    /// outside the apical cone counts as basal.
    j_cell_matrix = 1.2;
    j_cell_matrix_mature = 1.2;
    /// Lateral face against the matrix. Used only when `basal_cos > -1`.
    j_lateral_matrix = 1.2;
    /// Apical face against the matrix.
    j_apical_matrix = 4.0;
    /// Apical face against a lumen: apical tension.
    j_apical_lumen = 1.1;
    j_apical_lumen_mature = 1.1;
    /// Basal face against a lumen. While `basal_cos <= -1`, every face
    /// outside the apical cone counts as basal.
    j_basolateral_lumen = 4.0;
    /// Lateral face against a lumen. Used only when `basal_cos > -1`.
    j_lateral_lumen = 4.0;
    j_lumen_matrix = 20.0;
    /// Cosine of the apical cone's half-angle. `<= -1` makes `J` blind to polarity.
    apical_cos = 0.35;
    /// Cosine of the basal cone's half-angle, around the opposite of the
    /// polarity. Faces in neither cone are lateral. `<= -1` (the default)
    /// makes every face outside the apical cone basal: no lateral class.
    basal_cos = -1.0;
    /// Added to the cell-cell `J` where an apical face meets an apical face
    /// of another cell; the four below likewise. Lateral against lateral is
    /// the base and gets no offset. Shared by all types. All zero (the
    /// default) leaves cell-cell contact blind to the faces involved.
    j_apical_apical = 0.0;
    j_apical_lateral = 0.0;
    j_apical_basal = 0.0;
    j_lateral_basal = 0.0;
    j_basal_basal = 0.0;

    lambda_lumen = 0.02;
    /// Osmotic drive: the pressure at which inflow stops.
    pump_pressure = 0.7;
    pump_pressure_mature = 0.7;
    /// Inflow per unit of apical surface.
    pump_rate = 0.04;
    /// Outflow per lining cell and unit of pressure.
    leak_rate = 0.02;
    /// Rate at which two facing apical surfaces open a new lumen.
    nucleation_rate = 0.002;
    /// 0 (the default): a cell that touches any lumen cannot open another.
    /// Above 0: a lumen can open wherever neither lumen nor matrix lies
    /// within this many sites, so cells already lining a lumen can open more
    /// elsewhere, but only inside the tissue. Without the matrix condition,
    /// lumens opening between the first few cells break out and split them.
    nucleation_reach = 0.0;
    /// 0 (the default): lumens inflate until their pressure reaches
    /// `pump_pressure`. Above 0: each lining cell pumps
    /// `pump_rate * (1 - a / pump_area)` per MCS, `a` being its apical faces
    /// on that lumen, so inflation stops (and reverses) at `pump_area`
    /// apical faces per lining cell, whatever the pressure. `leak_rate`
    /// still drains with pressure.
    pump_area = 0.0;
    /// With `pump_area > 0`: inflow per lining cell, in volume per MCS, at
    /// no apical contact. 0 (the default) falls back to `pump_rate`, which
    /// in the default pump is per apical face, so that the same number pumps
    /// tens of times less here; set this instead.
    pump_area_rate = 0.0;
    /// 0 (the default): every cell touching a lumen lines it, so it leaks
    /// and, with `pump_area > 0`, pumps at `pump_area_rate` less what its
    /// apical contact takes off, even where it touches the lumen only on
    /// lateral or basal faces. 1: only a cell whose apical faces touch the
    /// lumen lines it; one touching it on other faces alone neither pumps
    /// nor leaks.
    pump_apical_only = 0.0;
    /// 0 (the default): no extra condition. Above 2: a lumen opens only where
    /// apical faces of at least this many cells, the two at the site
    /// included, lie within 2 sites. CompuCell3D's `NN` counts neighbours of
    /// one apical piece, so its `NN = 2` is 3 here.
    nucleation_min_cells = 0.0;
    lumen_seed_volume = 40.0;
    /// Radius of the patch a new lumen opens as, in sites. 0 (the default)
    /// keeps the built-in patch, the same as 2.45 in 3D and 3.17 in 2D
    /// (up to 81 and 37 sites); 0.5 opens a single site. Set
    /// `lumen_seed_volume` to match.
    lumen_seed_radius = 0.0;
    /// Stiffness of a new lumen, as a multiple of `lambda_lumen` (CC3D's
    /// `nucleate_lambda_factor`). 1 (the default) is off.
    lumen_young_stiffness = 1.0;
    /// MCS over which a lumen's stiffness goes from `lumen_young_stiffness`
    /// to 1. 0 keeps `lumen_young_stiffness` for the lumen's life.
    lumen_young_mcs = 0.0;
    /// 1 for living cells that never tear open between two lumens, as tight
    /// junctions and basement membrane prevent. Lumens then join only through
    /// dying cells or other types. At 0 any wall may tear.
    seals_lumens = 0.0;
    /// Extra energy, in units of `T`, for a lumen to take a site from a
    /// living cell of this type where that would join two lumens: the cost
    /// of tearing the wall between them. 0 (the default) lets walls tear as
    /// freely as any other move; larger values make tearing rarer, as the
    /// push on the wall must outweigh it. `seals_lumens = 1` is the limit
    /// of an infinite barrier. A dying cell has none.
    wall_tear_energy = 0.0;
    matrix_elasticity = 1e-5;

    /// Cell cycle length.
    cycle_mcs = 5000.0;
    cycle_noise = 0.2;
    /// Contact inhibition, after CompuCell3D's ContactInhibition steppable.
    /// 0 (the default) is off. Above 0: growth is multiplied by
    /// `a^h (1 - S^h) / (a^h + S^h)`, with `a = crit_alpha`,
    /// `h = hill_coef` and `S` the fraction of the cell's surface faces that
    /// touch other cells (lumen and matrix faces count in the total only),
    /// averaged over `contact_memory_mcs`. Growth runs at nearly the full
    /// rate while `S < crit_alpha` and stops soon above it, so buried cells
    /// stop growing and dividing.
    crit_alpha = 0.0;
    /// Steepness of the contact-inhibition switch; CC3D's default is 20.
    hill_coef = 20.0;
    /// Memory of the contact fraction, in MCS; CC3D's 0.98 per MCS is 50.
    contact_memory_mcs = 50.0;
    /// Growth pauses when a cell is squeezed below this fraction of its target.
    growth_min_fill = 0.9;
    /// Spread of the division axis about the plane of the sheet, in radians. `>= 9` is random.
    division_noise = 0.15;
    /// How strongly daughters without a lumen point at their shared junction.
    midbody_polarity = 0.0;

    /// 1 for matrix and lumen cues; 0 for a wandering, uninformed axis.
    polarity_cue = 1.0;
    polarity_rate = 0.02;
    /// Relaxation rate for a cell that touches neither matrix nor lumen.
    polarity_decay = 0.02;
    polarity_noise = 0.01;
    /// Alignment with neighbours, per MCS.
    polarity_coupling = 0.0;

    /// MCS of lumen contact before a cell starts to mature. `mature_mcs = 0` disables maturation.
    mature_delay = 0.0;
    /// MCS over which `*_mature` values replace the initial ones.
    mature_mcs = 0.0;

    /// Stiffness of junction tethers; 0 disables them.
    junction_strength = 0.0;
    /// Strain at which a tether breaks.
    junction_break = 0.5;

    /// Act migration strength; 0 disables it.
    lambda_act = 0.0;
    /// MCS for which a freshly gained site stays active.
    max_act = 20.0;

    /// 0 for a cell that never grows or divides, such as a visiting T cell.
    divides = 1.0;
    /// Damage dealt to another cell type per shared face and MCS.
    kill_rate = 0.0;
    /// Contact area, in faces, at which a killer works at half its top speed
    /// of `kill_rate * kill_faces`. 0 keeps damage proportional to contact.
    kill_faces = 0.0;
    /// Kills a killer has in it; its strength falls linearly to zero as they
    /// are spent, and daughters inherit what is left. 0 never tires.
    kill_capacity = 0.0;
    /// Chance per MCS of dying of age.
    death_rate = 0.0;
    /// 1 for a type that grows and divides only while touching a type it can
    /// kill, whatever the rest of the tissue does.
    antigen_driven = 0.0;

    /// Pull up the gradient of the attractant, per unit radius of movement.
    chemotaxis = 0.0;
    /// Attractant given off by a healthy cell, and what full damage adds.
    secretion = 0.0;
    alarm = 0.0;
    /// Distance over which the attractant decays.
    attractant_range = 40.0;
    /// Concentration at half-maximal sensing. A source of strength 1 gives
    /// `exp(-r / range) / r` at distance `r`.
    attractant_half = 0.01;
    /// Share of incoming damage that counts; 0 makes a type immune to killing.
    vulnerability = 1.0;
    /// Damage repaired per MCS. A cell dies once its damage reaches 1.
    repair_rate = 0.0;
    /// Fluid a lumen loses per MCS and face exposed to the matrix.
    breach_leak = 0.5;

    /// MCS without matrix contact before a cell dies. 0 disables death.
    shed_mcs = 0.0;

    /// Nuclear share of cell volume; 0 disables nuclei.
    nucleus_fraction = 0.0;
    nucleus_lambda = 0.1;
    nucleus_tension = 1.0;
    /// Cost of pressing the nucleus against the cell membrane.
    nucleus_wall = 3.0;
    /// Pull towards the basal side.
    nucleus_basal = 0.12;

    update_every = 5.0;
    /// 1 for the wide isotropic contact stencil, 0 for the cheaper unit shell,
    /// 2 for the unweighted stencil of `cpm.CPM` and CompuCell3D (see [`Stencil`]).
    wide_stencil = 1.0;
    /// 1 draws targets from the whole box instead of the interface set. The
    /// two sample the same chain; this one exists to check the other.
    uniform_proposal = 0.0;
}

impl Params {
    /// Inflow per lining cell of the area-limited pump.
    fn area_rate(&self) -> f64 {
        if self.pump_area_rate > 0.0 {
            self.pump_area_rate
        } else {
            self.pump_rate
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let positive = [
            ("target_volume", self.target_volume),
            ("cycle_mcs", self.cycle_mcs),
            ("update_every", self.update_every),
        ];
        for (name, v) in positive {
            if v <= 0.0 {
                return Err(format!("{name} must be positive, got {v}"));
            }
        }
        let non_negative = [
            ("lambda_volume", self.lambda_volume),
            ("lambda_interface", self.lambda_interface),
            ("lambda_lumen", self.lambda_lumen),
            ("matrix_elasticity", self.matrix_elasticity),
            ("junction_strength", self.junction_strength),
            ("pump_rate", self.pump_rate),
            ("leak_rate", self.leak_rate),
            ("mature_mcs", self.mature_mcs),
            ("shed_mcs", self.shed_mcs),
            ("lambda_act", self.lambda_act),
            ("kill_rate", self.kill_rate),
            ("vulnerability", self.vulnerability),
            ("repair_rate", self.repair_rate),
            ("breach_leak", self.breach_leak),
            ("contact_memory_mcs", self.contact_memory_mcs),
            ("pump_area_rate", self.pump_area_rate),
            ("pump_apical_only", self.pump_apical_only),
            ("lumen_young_mcs", self.lumen_young_mcs),
            ("kill_faces", self.kill_faces),
            ("kill_capacity", self.kill_capacity),
            ("death_rate", self.death_rate),
            ("chemotaxis", self.chemotaxis),
            ("secretion", self.secretion),
            ("alarm", self.alarm),
        ];
        for (name, v) in non_negative {
            if v < 0.0 {
                return Err(format!("{name} must be non-negative, got {v}"));
            }
        }
        if self.lambda_act > 0.0 && self.max_act < 1.0 {
            return Err(format!(
                "max_act must be at least 1 when lambda_act > 0, got {}",
                self.max_act
            ));
        }
        if self.attractant_range <= 0.0 || self.attractant_half <= 0.0 {
            return Err("attractant_range and attractant_half must be positive".into());
        }
        if ![0.0, 1.0, 2.0].contains(&self.wide_stencil) {
            return Err(format!(
                "wide_stencil must be 0, 1 or 2, got {}",
                self.wide_stencil
            ));
        }
        if !(0.0..=1.0).contains(&self.crit_alpha) {
            return Err(format!(
                "crit_alpha must be in [0, 1], got {}",
                self.crit_alpha
            ));
        }
        if self.hill_coef <= 0.0 {
            return Err(format!(
                "hill_coef must be positive, got {}",
                self.hill_coef
            ));
        }
        if self.lumen_seed_radius < 0.0 {
            return Err(format!(
                "lumen_seed_radius must be >= 0, got {}",
                self.lumen_seed_radius
            ));
        }
        if self.lumen_young_stiffness <= 0.0 {
            return Err(format!(
                "lumen_young_stiffness must be positive, got {}",
                self.lumen_young_stiffness
            ));
        }
        if self.nucleation_min_cells < 0.0 || self.nucleation_min_cells.fract() != 0.0 {
            return Err(format!(
                "nucleation_min_cells must be a whole number >= 0, got {}",
                self.nucleation_min_cells
            ));
        }
        if !(0.0..0.8).contains(&self.nucleus_fraction) {
            return Err("nucleus_fraction must be in [0, 0.8)".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Matrix,
    Cell,
    Lumen,
}

/// Per-cell multipliers on a cell type's values. 1 leaves a value as it is.
#[derive(Clone, Debug, PartialEq)]
pub struct Scales {
    /// Growth rate; 0 stops growth, and with it division.
    pub growth: f64,
    /// Pump rate into lumens the cell lines.
    pub pump: f64,
    /// Every contact energy of the cell. Between two cells, the mean of theirs.
    pub contact: f64,
    /// Act migration and chemotaxis.
    pub migration: f64,
    /// Secretion into each field, by field index; missing entries are 1.
    pub secretion: Vec<f64>,
}

impl Default for Scales {
    fn default() -> Self {
        Self {
            growth: 1.0,
            pump: 1.0,
            contact: 1.0,
            migration: 1.0,
            secretion: Vec::new(),
        }
    }
}

impl Scales {
    pub fn secretion(&self, field: usize) -> f64 {
        self.secretion.get(field).copied().unwrap_or(1.0)
    }

    fn times_secretion(&mut self, field: usize, k: f64) {
        if self.secretion.len() <= field {
            self.secretion.resize(field + 1, 1.0);
        }
        self.secretion[field] *= k;
    }

    fn set_secretion(&mut self, field: usize, value: f64) {
        if self.secretion.len() <= field {
            self.secretion.resize(field + 1, 1.0);
        }
        self.secretion[field] = value;
    }
}

/// One labelled object. Cells and lumens share an id space; id 0 is matrix.
#[derive(Clone, Debug)]
pub struct Body<const D: usize> {
    pub kind: Kind,
    /// Index into [`TissueModel::types`]; 0 and unused for lumens.
    pub type_index: usize,
    pub alive: bool,
    pub volume: f64,
    pub volume_target: f64,
    pub interface: f64,
    pub interface_target: f64,
    pub sum: [f64; D],
    pub polarity: [f64; D],
    /// 0 for a newborn lining, 1 once `*_mature` values apply.
    pub maturity: f64,
    pub parent: u32,
    /// This cell's own birth volume (`target_volume` unless `size_noise > 0`).
    pub birth_volume: f64,
    growth: f64,
    lining_mcs: f64,
    detached_mcs: f64,
    /// Accumulated damage; the cell dies at 1.
    pub damage: f64,
    /// Damage dealt to others, in units of whole kills, by this lineage.
    pub dealt: f64,
    /// Faces shared with cells this one can kill.
    pub target_faces: f64,
    /// Energy gained per site of movement up the attractant gradient.
    pull: [f64; D],
    pub dying: bool,
    /// Lumens only: lumen faces open to the matrix.
    pub breach: f64,
    nucleus: f64,
    anchor: usize,
    touches_matrix: f64,
    touches_lumen: f64,
    touches_cells: f64,
    /// Cells only: running fraction of surface faces against other cells.
    pub contact_fraction: f64,
    /// Lumens only: MCS since the lumen opened, and its stiffness as a
    /// multiple of `lambda_lumen`.
    lumen_age: f64,
    pub stiffness: f64,
    /// Lumens only, filled in snapshots: `2 lambda_lumen stiffness (V* - V)`,
    /// the pressure the pump and leak see. 0 for cells.
    pub pressure: f64,
    /// Lumens only, from the last update: summed pump conductance, its
    /// drive-weighted sum, and summed `leak_rate` of the lining cells. The
    /// target changes by `inflow + area_flow - (conductance + leak) pressure
    /// - breach_leak breach` per MCS.
    pub conductance: f64,
    pub inflow: f64,
    pub leak: f64,
    /// Lumens only: inflow from cells that pump to a set apical area,
    /// negative where lining cells have more apical contact than `pump_area`.
    pub area_flow: f64,
    links: Vec<(u32, f64)>,
    /// Multipliers set from outside the engine; network outputs multiply onto these.
    pub base: Scales,
    /// Multipliers in effect.
    pub scale: Scales,
    /// Boolean network state, one bit per node.
    pub bits: u64,
    /// ODE network species.
    pub species: Vec<f64>,
    /// Faces against cells of each type, counted when a network reads them.
    contacts: Vec<f64>,
}

impl<const D: usize> Body<D> {
    fn new(kind: Kind) -> Self {
        Self {
            kind,
            type_index: 0,
            alive: true,
            volume: 0.0,
            volume_target: 0.0,
            interface: 0.0,
            interface_target: 0.0,
            sum: [0.0; D],
            polarity: [0.0; D],
            maturity: 0.0,
            parent: 0,
            birth_volume: 0.0,
            growth: 0.0,
            lining_mcs: 0.0,
            detached_mcs: 0.0,
            damage: 0.0,
            dealt: 0.0,
            target_faces: 0.0,
            pull: [0.0; D],
            dying: false,
            breach: 0.0,
            nucleus: 0.0,
            anchor: 0,
            touches_matrix: 0.0,
            touches_lumen: 0.0,
            touches_cells: 0.0,
            contact_fraction: 0.0,
            lumen_age: 0.0,
            stiffness: 1.0,
            pressure: 0.0,
            conductance: 0.0,
            inflow: 0.0,
            leak: 0.0,
            area_flow: 0.0,
            links: Vec::new(),
            base: Scales::default(),
            scale: Scales::default(),
            bits: 0,
            species: Vec::new(),
            contacts: Vec::new(),
        }
    }
    pub fn centroid(&self) -> [f64; D] {
        std::array::from_fn(|d| self.sum[d] / self.volume.max(1.0))
    }
}

/// The set of sites with at least one foreign face neighbour.
struct Interface {
    position: Vec<u32>,
    list: Vec<u32>,
}

impl Interface {
    fn set(&mut self, flat: usize, member: bool) {
        let at = self.position[flat];
        if member && at == u32::MAX {
            self.position[flat] = self.list.len() as u32;
            self.list.push(flat as u32);
        } else if !member && at != u32::MAX {
            let last = self.list.pop().expect("member implies non-empty");
            if last as usize != flat {
                self.list[at as usize] = last;
                self.position[last as usize] = at;
            }
            self.position[flat] = u32::MAX;
        }
    }
}

/// When to stop and what to keep.
#[derive(Clone, Copy, Debug)]
pub struct RunLimits {
    pub max_mcs: u64,
    pub max_cells: usize,
    /// MCS to continue after `max_cells` is reached.
    pub tail_mcs: u64,
    /// 0 keeps only the final state.
    pub sample_every: u64,
}

/// State cropped to the tissue's bounding box.
#[derive(Clone, Debug)]
pub struct Snapshot<const D: usize> {
    pub mcs: u64,
    pub origin: [usize; D],
    pub shape: [usize; D],
    pub labels: Vec<u32>,
    pub nuclei: Vec<u8>,
    /// Each cell site's domain, by the rule the contact energies use: 1
    /// apical, 2 lateral, 3 basal; 0 for lumen and matrix. A cell blind to
    /// polarity (`apical_cos <= -1`) is lateral throughout. While
    /// `basal_cos <= -1` there is no lateral class and everything outside
    /// the apical cone is basal.
    pub domains: Vec<u8>,
    /// `(id, body)` for everything alive.
    pub bodies: Vec<(u32, Body<D>)>,
    /// Each field on its coarse grid: node `i` along an axis sits at lattice
    /// position `i * coarse`.
    pub fields: Vec<field::Values<D>>,
}

/// One lumen fusion, recorded as it happens.
#[derive(Clone, Debug, PartialEq)]
pub struct Merge {
    pub mcs: u64,
    /// The lumen that keeps its id: the first of the two that the interface
    /// scan finds, not necessarily the larger.
    pub kept: u32,
    pub absorbed: u32,
    pub kept_volume: f64,
    pub absorbed_volume: f64,
    /// `2 lambda_lumen stiffness (V* - V)` of each, just before the merge.
    pub kept_pressure: f64,
    pub absorbed_pressure: f64,
}

#[derive(Clone, Debug)]
pub struct Outcome<const D: usize> {
    pub snapshots: Vec<Snapshot<D>>,
    /// Every lumen fusion of the run, in order.
    pub merges: Vec<Merge>,
    pub mcs: u64,
    /// Interface attempts actually made.
    pub attempts: u64,
    pub touched_edge: bool,
    /// Empty when nothing looks wrong.
    pub flags: Vec<Flag>,
    pub history: Vec<Moment>,
    /// MCS at which each scheduled change took hold.
    pub applied_at: Vec<Option<u64>>,
    /// Fingerprint of the model, grid and layout versions.
    pub model_hash: String,
    pub seconds: f64,
}

/// A run in progress; see [`Morphogenesis::start`].
pub struct Session<const D: usize> {
    limits: RunLimits,
    model_hash: String,
    progress: Progress,
    marks: Landmarks,
    every: u64,
    stop: u64,
    full: bool,
    grown_at: u64,
    waiting: Vec<Recruits>,
    snapshots: Vec<Snapshot<D>>,
    history: Vec<Moment>,
    seconds: f64,
}

impl<const D: usize> Session<D> {
    /// Whether the tissue has reached `max_cells`.
    pub fn grown(&self) -> bool {
        self.full
    }

    /// MCS at which the run will end, as far as is known now.
    pub fn stop(&self) -> u64 {
        self.stop
    }
}

pub struct Morphogenesis<const D: usize> {
    pub model: TissueModel,
    pub bodies: Vec<Body<D>>,
    pub mcs: u64,
    pub attempts: u64,
    pub touched_edge: bool,
    /// Cells that died, by type.
    pub deaths: Vec<usize>,
    growth_stopped: bool,
    dims: [usize; D],
    strides: [usize; D],
    sites: Vec<u32>,
    nuclei: Vec<u8>,
    /// MCS at which each site was last copied into; empty without migration.
    copied_at: Vec<u32>,
    interface: Interface,
    stencil: Vec<([f64; D], isize, f64)>,
    faces: Vec<isize>,
    shell: Vec<isize>,
    checker: &'static FastChecker,
    table_2d: SimplePointTable2D,
    rng: Rng,
    n_cells: usize,
    max_cells: usize,
    tissue_volume: f64,
    /// One coarse grid per field.
    grids: Vec<field::Grid<D>>,
    /// Whether any cell's contact multiplier differs from 1.
    contact_scaled: bool,
    /// Whether a network reads contacts with cell types.
    reads_contacts: bool,
    /// Cell-cell offsets by face class (apical, lateral, basal), when any
    /// differs from 0.
    domains: Option<[[f64; 3]; 3]>,
    /// Lumen fusions so far.
    fusions: u64,
    /// Fusions since the last finished run.
    merges: Vec<Merge>,
    /// Test only: the centres that face classes are measured from.
    #[cfg(test)]
    frozen_centres: Option<Vec<[f64; D]>>,
}

fn norm<const D: usize>(v: &[f64; D]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn checker_for<const D: usize>() -> &'static FastChecker {
    static CHECKER_2D: OnceLock<FastChecker> = OnceLock::new();
    match D {
        2 => CHECKER_2D.get_or_init(|| FastChecker::new(&canonical_offsets_2d())),
        _ => direct_checker_3d(),
    }
}

/// Which contact neighbourhood `wide_stencil` selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stencil {
    /// `wide_stencil = 0`: the unit shell (8 or 26 neighbours), weighted.
    Unit,
    /// `wide_stencil = 1`: Crofton-style weights out to radius 3 (2D) or 2 (3D).
    Wide,
    /// `wide_stencil = 2`: unweighted Moore (2D) or 18-neighbour (3D), the
    /// stencil of `cpm.CPM`'s defaults and CompuCell3D's `NeighborOrder` 2 in
    /// 3D. It exists to compare against those engines; see
    /// [`Stencil::reference_scale`].
    Reference,
}

impl Stencil {
    pub fn from_param(v: f64) -> Self {
        if v < 0.5 {
            Self::Unit
        } else if v < 1.5 {
            Self::Wide
        } else {
            Self::Reference
        }
    }

    /// Multiply a `J` of the unweighted stencil by this to get the engine's
    /// `J` for the same energy per contact. Contact weights are normalised so
    /// that a flat interface costs `CONTACT_NORM` per unit area averaged over
    /// directions; the unweighted stencil gives `sum |o| c_D / 2` instead.
    pub fn reference_scale<const D: usize>() -> f64 {
        let c = if D == 2 {
            2.0 / std::f64::consts::PI
        } else {
            0.5
        };
        let mean: f64 = contact_stencil::<D>(Self::Reference)
            .iter()
            .map(|(o, _)| c * (o.iter().map(|x| x * x).sum::<i32>() as f64).sqrt() / 2.0)
            .sum();
        mean / CONTACT_NORM
    }
}

/// Offsets with Crofton-style weights: the cost of a flat interface is nearly
/// the same in every direction. Residual spread (rms over directions) is 0.5%
/// for the wide 3D stencil against 2.7% for the unweighted 18-neighbour one.
fn contact_stencil<const D: usize>(kind: Stencil) -> Vec<([i32; D], f64)> {
    let (reach, weights): (i32, &[f64]) = match (D, kind) {
        (2, Stencil::Wide) => (3, &[0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]),
        (2, Stencil::Unit) => (1, &[0.0, 1.0, 0.75]),
        (2, Stencil::Reference) => (1, &[0.0, 1.0, 1.0]),
        (_, Stencil::Wide) => (2, &[0.0, 0.0326, 0.0630, 0.0491, 0.0652, 0.0843, 0.0808]),
        (_, Stencil::Unit) => (1, &[0.0, 0.5560, 0.3214, 0.2313]),
        (_, Stencil::Reference) => (1, &[0.0, 1.0, 1.0]),
    };
    let side = (2 * reach + 1) as usize;
    let mut out = Vec::new();
    for k in 0..side.pow(D as u32) {
        let mut rest = k;
        let o: [i32; D] = std::array::from_fn(|_| {
            let c = (rest % side) as i32 - reach;
            rest /= side;
            c
        });
        let r2 = o.iter().map(|c| c * c).sum::<i32>() as usize;
        if r2 < weights.len() && weights[r2] > 0.0 {
            out.push((o, weights[r2]));
        }
    }
    // Normalise on the direction average of sum_k w_k |o_k . n| / 2, using
    // E|o . n| = c_D |o| with c_2 = 2/pi and c_3 = 1/2.
    let c = if D == 2 {
        2.0 / std::f64::consts::PI
    } else {
        0.5
    };
    let mean: f64 = out
        .iter()
        .map(|(o, w)| w * c * (o.iter().map(|x| x * x).sum::<i32>() as f64).sqrt() / 2.0)
        .sum();
    out.iter()
        .map(|&(o, w)| (o, w * CONTACT_NORM / mean))
        .collect()
}

impl<const D: usize> Morphogenesis<D> {
    pub fn new(grid: [usize; D], seed: u64, model: TissueModel) -> Result<Self, String> {
        model.validate()?;
        if grid.iter().any(|&g| g < 16) {
            return Err(format!(
                "every grid axis must be at least 16 sites, got {grid:?}"
            ));
        }
        let padded: [usize; D] = std::array::from_fn(|d| grid[d] + 2 * PAD);
        let mut strides = [1usize; D];
        for d in (0..D - 1).rev() {
            strides[d] = strides[d + 1] * padded[d + 1];
        }
        let total: usize = padded.iter().product();
        if total >= MARK as usize {
            return Err(format!("grid {grid:?} has too many sites"));
        }
        let flat =
            |o: &[i32; D]| -> isize { (0..D).map(|d| o[d] as isize * strides[d] as isize).sum() };
        let stencil = contact_stencil::<D>(Stencil::from_param(model.shared().wide_stencil))
            .iter()
            .map(|(o, w)| (std::array::from_fn(|d| o[d] as f64), flat(o), *w))
            .collect();
        let faces = (0..D)
            .flat_map(|d| [strides[d] as isize, -(strides[d] as isize)])
            .collect();
        let migrates = model.types.iter().any(|t| t.lambda_act > 0.0)
            || model.schedule.iter().any(|c| c.name == "lambda_act");
        let deaths = vec![0; model.types.len()];
        let mut sim = Self {
            model,
            bodies: vec![Body::new(Kind::Matrix)],
            mcs: 0,
            attempts: 0,
            touched_edge: false,
            deaths,
            growth_stopped: false,
            dims: grid,
            strides,
            sites: vec![0; total],
            nuclei: vec![0; total],
            copied_at: vec![0; if migrates { total } else { 0 }],
            interface: Interface {
                position: vec![u32::MAX; total],
                list: Vec::new(),
            },
            stencil,
            faces,
            shell: topology_offset_deltas::<D>(strides),
            checker: checker_for::<D>(),
            table_2d: SimplePointTable2D::generate(),
            rng: rng_from_seed(seed),
            n_cells: 0,
            max_cells: usize::MAX,
            tissue_volume: 0.0,
            grids: Vec::new(),
            contact_scaled: false,
            reads_contacts: false,
            domains: None,
            fusions: 0,
            merges: Vec::new(),
            #[cfg(test)]
            frozen_centres: None,
        };
        sim.refresh_domains();
        sim.grids = sim
            .model
            .fields
            .iter()
            .map(|f| field::Grid::new(grid, f))
            .collect();
        sim.reads_contacts = sim.model.networks.iter().any(|w| {
            w.inputs
                .iter()
                .any(|i| matches!(i.observable, network::Observable::TypeContact(_)))
        });
        sim.place_founders()?;
        Ok(sim)
    }

    /// Benchmark-only: replace the founders with a given label image.
    ///
    /// `labels` is C-order over `grid` (last axis fastest), 0 is matrix and
    /// cells are numbered 1..=n contiguously. `type_of[id - 1]` is the cell's
    /// type. Every site goes through `put`, so volumes, interface counts and
    /// the interface list stay consistent.
    pub fn load_labels(&mut self, labels: &[u32], type_of: &[usize]) -> Result<(), String> {
        let n_sites: usize = self.dims.iter().product();
        if labels.len() != n_sites {
            return Err(format!("{} labels for {n_sites} sites", labels.len()));
        }
        let n = type_of.len();
        if labels.iter().any(|&l| l as usize > n)
            || type_of.iter().any(|&t| t >= self.model.types.len())
        {
            return Err("label or type out of range".into());
        }
        let (dims, strides) = (self.dims, self.strides);
        let flat_of = move |k: usize| -> usize {
            let mut rest = k;
            let mut q = 0;
            for d in (0..D).rev() {
                q += (PAD + rest % dims[d]) * strides[d];
                rest /= dims[d];
            }
            q
        };
        // Remove the founders.
        for k in 0..n_sites {
            let q = flat_of(k);
            if self.sites[q] != 0 {
                self.put(q, 0);
            }
        }
        self.bodies.truncate(1);
        self.n_cells = 0;
        self.tissue_volume = 0.0;
        self.touched_edge = false;
        for &t in type_of {
            let v0 = self.model.types[t].target_volume;
            let mut body = Body::new(Kind::Cell);
            body.type_index = t;
            body.birth_volume = v0;
            body.volume_target = v0;
            self.bodies.push(body);
            self.n_cells += 1;
            let id = self.bodies.len() - 1;
            self.draw_growth(id);
            self.refresh_targets(id);
            self.start_network(id);
        }
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for (k, &l) in labels.iter().enumerate() {
            if l != 0 {
                let q = flat_of(k);
                self.put(q, l as usize);
                self.bodies[l as usize].anchor = q;
                members[l as usize].push(q);
            }
        }
        self.touched_edge = false;
        // The engine keeps each cell's topology from here on, so every cell
        // has to start as a ball.
        for (id, sites) in members.iter().enumerate().skip(1) {
            if sites.is_empty() {
                return Err(format!("cell {id} has no sites"));
            }
            if !crate::connectivity::is_ball(sites, &self.shell, Self::step, |p| self.simple(p)) {
                return Err(format!(
                    "cell {id} is not a ball: it is in pieces or has a tunnel or a cavity"
                ));
            }
        }
        Ok(())
    }

    pub fn n_cells(&self) -> usize {
        self.n_cells
    }

    fn n_sites(&self) -> f64 {
        self.dims.iter().map(|&d| d as f64).product()
    }

    fn gauss(&mut self) -> f64 {
        StandardNormal.sample(&mut self.rng)
    }

    fn coord(&self, mut flat: usize) -> [f64; D] {
        std::array::from_fn(|d| {
            let c = flat / self.strides[d];
            flat %= self.strides[d];
            c as f64
        })
    }

    fn step(flat: usize, offset: isize) -> usize {
        (flat as isize + offset) as usize
    }

    /// The parameters of `id`'s cell type.
    fn p(&self, id: usize) -> &Params {
        &self.model.types[self.bodies[id].type_index]
    }

    fn radius(volume: f64) -> f64 {
        if D == 2 {
            (volume / std::f64::consts::PI).sqrt()
        } else {
            (0.75 * volume / std::f64::consts::PI).cbrt()
        }
    }

    /// Founders start as touching balls packed around the middle of the box,
    /// in random order when there is more than one.
    fn place_founders(&mut self) -> Result<(), String> {
        let mut types = self.model.founders.clone();
        for i in (1..types.len()).rev() {
            types.swap(i, self.rng.gen_range(0..=i));
        }
        let largest = types
            .iter()
            .map(|&t| Self::radius(self.model.types[t].target_volume))
            .fold(0.0, f64::max);
        let spacing = ((2.0 * largest).ceil() * self.model.founder_spacing).round() as i64;
        let side = (types.len() as f64).powf(1.0 / D as f64).ceil() as i64 + 2;
        let span = (2 * side + 1) as usize;
        let mut spots: Vec<[i64; D]> = (0..span.pow(D as u32))
            .map(|k| {
                let mut rest = k;
                std::array::from_fn(|_| {
                    let c = (rest % span) as i64 - side;
                    rest /= span;
                    c
                })
            })
            .collect();
        spots.sort_by_key(|c| (c.iter().map(|x| x * x).sum::<i64>(), *c));
        // Spread-out founders are centred as a group.
        let offset: [f64; D] = std::array::from_fn(|d| {
            let used = &spots[..types.len()];
            let mean = used.iter().map(|s| s[d] as f64).sum::<f64>() / used.len() as f64;
            if self.model.founder_spacing > 1.0 {
                (mean * spacing as f64).round()
            } else {
                0.0
            }
        });
        for (i, (&t, spot)) in types.iter().zip(&spots).enumerate() {
            let id = i + 1;
            let v0 = self.model.types[t].target_volume;
            let reach = Self::radius(v0);
            let centre: [f64; D] = std::array::from_fn(|d| {
                (PAD + self.dims[d] / 2) as f64 + (spot[d] * spacing) as f64 - offset[d]
            });
            if (0..D).any(|d| {
                centre[d] - reach < PAD as f64 || centre[d] + reach >= (PAD + self.dims[d]) as f64
            }) {
                return Err(format!(
                    "grid {:?} is too small for {} founders of radius {largest:.1}",
                    self.dims,
                    types.len()
                ));
            }
            let mut body = Body::new(Kind::Cell);
            body.type_index = t;
            body.birth_volume = v0;
            body.volume_target = if types.len() == 1 { 1.2 * v0 } else { v0 };
            self.bodies.push(body);
            self.n_cells += 1;
            self.draw_growth(id);
            self.refresh_targets(id);
            self.start_network(id);
            let start: usize = (0..D).map(|d| centre[d] as usize * self.strides[d]).sum();
            let mut stack = vec![start];
            while let Some(q) = stack.pop() {
                if self.sites[q] != 0 {
                    continue;
                }
                let x = self.coord(q);
                if norm::<D>(&std::array::from_fn(|d| x[d] - centre[d])) > reach {
                    continue;
                }
                self.put(q, id);
                stack.extend(self.faces.iter().map(|&o| Self::step(q, o)));
            }
            self.bodies[id].anchor = start;
        }
        Ok(())
    }

    // ---- energies -------------------------------------------------------

    /// Where face classes are measured from: the cell's centroid.
    #[inline]
    fn centre(&self, id: usize) -> [f64; D] {
        #[cfg(test)]
        if let Some(c) = &self.frozen_centres {
            return c[id];
        }
        let b = &self.bodies[id];
        std::array::from_fn(|d| b.sum[d] / b.volume)
    }

    /// (position . polarity, |position|^2, |polarity|^2), with the position
    /// taken from the cell's centre.
    #[inline]
    fn axis_terms(&self, id: usize, x: &[f64; D]) -> (f64, f64, f64) {
        let (b, c) = (&self.bodies[id], self.centre(id));
        let (mut dot, mut rr, mut pp) = (0.0, 0.0, 0.0);
        for d in 0..D {
            let r = x[d] - c[d];
            dot += r * b.polarity[d];
            rr += r * r;
            pp += b.polarity[d] * b.polarity[d];
        }
        (dot, rr, pp)
    }

    fn is_apical(&self, id: usize, x: &[f64; D]) -> bool {
        let c = self.p(id).apical_cos;
        if c <= -1.0 {
            return true;
        }
        let (dot, rr, pp) = self.axis_terms(id, x);
        dot > 0.0 && pp > 0.04 && dot * dot > c * c * rr * pp
    }

    /// For a face outside the apical cone: whether it is lateral, i.e. also
    /// outside the basal cone. Never while `basal_cos <= -1`. A cell with no
    /// clear polarity has no basal cone, so all its non-apical faces are
    /// lateral.
    fn is_lateral(&self, id: usize, x: &[f64; D]) -> bool {
        let c = self.p(id).basal_cos;
        if c <= -1.0 {
            return false;
        }
        let (dot, rr, pp) = self.axis_terms(id, x);
        !(dot < 0.0 && pp > 0.04 && dot * dot > c * c * rr * pp)
    }

    /// Face class for cell-cell contact: 0 apical, 1 lateral, 2 basal. A cell
    /// blind to polarity (`apical_cos <= -1`) counts as lateral throughout.
    /// Same answers as `is_apical` and `is_lateral`, in one pass.
    fn face_class(&self, id: usize, x: &[f64; D]) -> usize {
        let p = self.p(id);
        if p.apical_cos <= -1.0 {
            return 1;
        }
        let (dot, rr, pp) = self.axis_terms(id, x);
        let polar = pp > 0.04;
        if polar && dot > 0.0 && dot * dot > p.apical_cos * p.apical_cos * rr * pp {
            0
        } else if p.basal_cos <= -1.0
            || (polar && dot < 0.0 && dot * dot > p.basal_cos * p.basal_cos * rr * pp)
        {
            2
        } else {
            1
        }
    }

    /// Re-read the cell-cell domain offsets; a schedule can change them.
    fn refresh_domains(&mut self) {
        let p = self.model.shared();
        let (aa, al, ab, lb, bb) = (
            p.j_apical_apical,
            p.j_apical_lateral,
            p.j_apical_basal,
            p.j_lateral_basal,
            p.j_basal_basal,
        );
        self.domains = [aa, al, ab, lb, bb].iter().any(|&v| v != 0.0).then_some([
            [aa, al, ab],
            [al, 0.0, lb],
            [ab, lb, bb],
        ]);
    }

    fn contact(&self, a: usize, xa: &[f64; D], b: usize, xb: &[f64; D]) -> f64 {
        self.contact_classed(a, xa, b, xb, None)
    }

    /// `contact`, with the face classes of a cell-cell pair already known.
    fn contact_classed(
        &self,
        a: usize,
        xa: &[f64; D],
        b: usize,
        xb: &[f64; D],
        classes: Option<(usize, usize)>,
    ) -> f64 {
        let raw = self.contact_unscaled_classed(a, xa, b, xb, classes);
        if !self.contact_scaled {
            return raw;
        }
        let (pa, pb) = (&self.bodies[a], &self.bodies[b]);
        let k = match (pa.kind == Kind::Cell, pb.kind == Kind::Cell) {
            (true, true) => 0.5 * (pa.scale.contact + pb.scale.contact),
            (true, false) => pa.scale.contact,
            (false, true) => pb.scale.contact,
            (false, false) => 1.0,
        };
        raw * k
    }

    fn contact_unscaled_classed(
        &self,
        a: usize,
        xa: &[f64; D],
        b: usize,
        xb: &[f64; D],
        classes: Option<(usize, usize)>,
    ) -> f64 {
        let mix = |early: f64, late: f64, m: f64| early + (late - early) * m;
        let against_lumen = |cell: usize, x: &[f64; D]| {
            let p = self.p(cell);
            if self.is_apical(cell, x) {
                mix(
                    p.j_apical_lumen,
                    p.j_apical_lumen_mature,
                    self.bodies[cell].maturity,
                )
            } else if self.is_lateral(cell, x) {
                p.j_lateral_lumen
            } else {
                p.j_basolateral_lumen
            }
        };
        let against_matrix = |cell: usize, x: &[f64; D]| {
            let p = self.p(cell);
            if p.apical_cos > -1.0 && self.is_apical(cell, x) {
                p.j_apical_matrix
            } else if self.is_lateral(cell, x) {
                p.j_lateral_matrix
            } else {
                mix(
                    p.j_cell_matrix,
                    p.j_cell_matrix_mature,
                    self.bodies[cell].maturity,
                )
            }
        };
        match (self.bodies[a].kind, self.bodies[b].kind) {
            (Kind::Cell, Kind::Cell) => {
                // Maturation shifts each side's half of the pair energy.
                let shift = |id: usize| {
                    let p = self.p(id);
                    0.5 * self.bodies[id].maturity * (p.j_cell_cell_mature - p.j_cell_cell)
                };
                let domain = self.domains.map_or(0.0, |t| {
                    let (ca, cb) =
                        classes.unwrap_or_else(|| (self.face_class(a, xa), self.face_class(b, xb)));
                    t[ca][cb]
                });
                self.model.adhesion[self.bodies[a].type_index][self.bodies[b].type_index]
                    + shift(a)
                    + shift(b)
                    + domain
            }
            (Kind::Cell, Kind::Lumen) => against_lumen(a, xa),
            (Kind::Lumen, Kind::Cell) => against_lumen(b, xb),
            (Kind::Cell, Kind::Matrix) => against_matrix(a, xa),
            (Kind::Matrix, Kind::Cell) => against_matrix(b, xb),
            (Kind::Lumen, Kind::Matrix) | (Kind::Matrix, Kind::Lumen) => {
                self.model.shared().j_lumen_matrix
            }
            _ => 0.0,
        }
    }

    fn interface_deltas(&self, q: usize, a: usize, b: usize) -> (f64, f64) {
        let (mut da, mut db) = (0.0, 0.0);
        for &(_, o, w) in &self.stencil {
            let n = self.sites[Self::step(q, o)] as usize;
            da += if n == a { w } else { -w };
            db += if n == b { -w } else { w };
        }
        (da, db)
    }

    fn strain_limit(&self, a: usize, b: usize) -> f64 {
        1.0 + 0.5 * (self.p(a).junction_break + self.p(b).junction_break)
    }

    /// Geometric mean, so a type without junctions forms none with anyone.
    fn link_strength(&self, a: usize, b: usize) -> f64 {
        (self.p(a).junction_strength * self.p(b).junction_strength).sqrt()
    }

    fn tether(&self, a: usize, b: usize, d: f64, rest: f64) -> f64 {
        self.link_strength(a, b) * (d - rest).max(0.0).powi(2)
    }

    /// Change in tether energy when `x` moves from body `a` to body `b`.
    fn tether_delta(&self, x: &[f64; D], a: usize, b: usize) -> f64 {
        let moved = |id: usize, sign: f64| -> [f64; D] {
            let body = &self.bodies[id];
            let v = (body.volume + sign).max(1.0);
            std::array::from_fn(|d| (body.sum[d] + sign * x[d]) / v)
        };
        let (a1, b1) = (moved(a, -1.0), moved(b, 1.0));
        let mut total = 0.0;
        for (id, new, skip) in [(a, &a1, usize::MAX), (b, &b1, a)] {
            let old = self.bodies[id].centroid();
            for &(other, rest) in &self.bodies[id].links {
                let other = other as usize;
                if other == skip {
                    continue;
                }
                let there = self.bodies[other].centroid();
                let there_new = if other == b && id == a { b1 } else { there };
                let gap =
                    |p: &[f64; D], q: &[f64; D]| norm::<D>(&std::array::from_fn(|d| p[d] - q[d]));
                total += self.tether(id, other, gap(new, &there_new), rest)
                    - self.tether(id, other, gap(&old, &there), rest);
            }
        }
        total
    }

    fn delta(&self, q: usize, x: &[f64; D], a: usize, b: usize) -> (f64, f64, f64) {
        // Decided once per attempt, so the usual case prices contacts with no
        // per-neighbour test.
        if self.contact_scaled {
            self.delta_with::<true>(q, x, a, b)
        } else {
            self.delta_with::<false>(q, x, a, b)
        }
    }

    fn delta_with<const SCALED: bool>(
        &self,
        q: usize,
        x: &[f64; D],
        a: usize,
        b: usize,
    ) -> (f64, f64, f64) {
        let shared = self.model.shared();
        let price = |c: usize, n: usize, y: &[f64; D], classes: Option<(usize, usize)>| {
            if SCALED {
                self.contact_classed(c, x, n, y, classes)
            } else {
                self.contact_unscaled_classed(c, x, n, y, classes)
            }
        };
        // With cell-cell domains, each face class is computed once per move:
        // the moving site's for both owners, and each neighbour's.
        let cell = |id: usize| self.bodies[id].kind == Kind::Cell;
        let domains = self.domains.is_some();
        let class_at_x = |id: usize| (domains && cell(id)).then(|| self.face_class(id, x));
        let (class_a, class_b) = (class_at_x(a), class_at_x(b));
        let (mut e, mut da, mut db) = (0.0, 0.0, 0.0);
        for &(o, off, w) in &self.stencil {
            let n = self.sites[Self::step(q, off)] as usize;
            let y: [f64; D] = std::array::from_fn(|d| x[d] + o[d]);
            let class_n = (domains && cell(n)).then(|| self.face_class(n, &y));
            let pair = |c: Option<usize>| c.zip(class_n);
            if n == a {
                da += w;
            } else {
                da -= w;
                e -= w * price(a, n, &y, pair(class_a));
            }
            if n == b {
                db -= w;
            } else {
                db += w;
                e += w * price(b, n, &y, pair(class_b));
            }
        }
        for (id, dv, di) in [(a, -1.0, da), (b, 1.0, db)] {
            let body = &self.bodies[id];
            let stretch = dv * (dv + 2.0 * (body.volume - body.volume_target));
            match body.kind {
                Kind::Cell => {
                    e += self.p(id).lambda_volume * stretch
                        + self.p(id).lambda_interface
                            * di
                            * (di + 2.0 * (body.interface - body.interface_target));
                }
                Kind::Lumen => e += shared.lambda_lumen * body.stiffness * stretch,
                Kind::Matrix => {}
            }
        }
        let dt = f64::from(u8::from(b != 0)) - f64::from(u8::from(a != 0));
        e += shared.matrix_elasticity * dt * (dt + 2.0 * self.tissue_volume);
        if self.model.any(|t| t.junction_strength) {
            e += self.tether_delta(x, a, b);
        }
        (e, da, db)
    }

    /// The conservative energy from scratch; the test-suite's reference.
    pub fn energy(&self) -> f64 {
        let shared = self.model.shared();
        let mut e = shared.matrix_elasticity * self.tissue_volume.powi(2);
        let inside =
            |x: &[f64; D]| (0..D).all(|d| x[d] >= PAD as f64 && x[d] < (PAD + self.dims[d]) as f64);
        for q in 0..self.sites.len() {
            let x = self.coord(q);
            if !inside(&x) {
                continue;
            }
            let a = self.sites[q] as usize;
            for &(o, off, w) in &self.stencil {
                let n = self.sites[Self::step(q, off)] as usize;
                if n != a {
                    let y: [f64; D] = std::array::from_fn(|d| x[d] + o[d]);
                    // Interior pairs are met from both ends, border pairs once.
                    let share = if inside(&y) { 0.5 } else { 1.0 };
                    e += share * w * self.contact(a, &x, n, &y);
                }
            }
        }
        for (id, b) in self.bodies.iter().enumerate().filter(|(_, b)| b.alive) {
            match b.kind {
                Kind::Cell => {
                    e += self.p(id).lambda_volume * (b.volume - b.volume_target).powi(2)
                        + self.p(id).lambda_interface * (b.interface - b.interface_target).powi(2);
                }
                Kind::Lumen => {
                    e += shared.lambda_lumen * b.stiffness * (b.volume - b.volume_target).powi(2)
                }
                Kind::Matrix => {}
            }
            let here = b.centroid();
            for &(o, rest) in b.links.iter().filter(|l| l.0 as usize > id) {
                let there = self.bodies[o as usize].centroid();
                e += self.tether(
                    id,
                    o as usize,
                    norm::<D>(&std::array::from_fn(|d| here[d] - there[d])),
                    rest,
                );
            }
        }
        e
    }

    // ---- bookkeeping ----------------------------------------------------

    fn refresh_interface(&mut self, q: usize) {
        let x = self.coord(q);
        let interior =
            (0..D).all(|d| (x[d] as usize) >= PAD && (x[d] as usize) < PAD + self.dims[d]);
        let member = interior
            && self
                .faces
                .iter()
                .any(|&o| self.sites[Self::step(q, o)] != self.sites[q]);
        self.interface.set(q, member);
    }

    fn commit(&mut self, q: usize, x: &[f64; D], a: usize, b: usize, da: f64, db: f64) {
        for (id, s, di) in [(a, -1.0, da), (b, 1.0, db)] {
            if id != 0 {
                let body = &mut self.bodies[id];
                body.volume += s;
                body.interface += di;
                for d in 0..D {
                    body.sum[d] += s * x[d];
                }
                self.tissue_volume += s;
            }
        }
        self.sites[q] = b as u32;
        self.refresh_interface(q);
        for k in 0..self.faces.len() {
            self.refresh_interface(Self::step(q, self.faces[k]));
        }
        if b != 0 && (0..D).any(|d| x[d] as usize <= PAD || x[d] as usize + 1 >= PAD + self.dims[d])
        {
            self.touched_edge = true;
        }
    }

    /// Reassign a site outside the Monte Carlo rule (division, nucleation).
    fn put(&mut self, q: usize, b: usize) {
        let a = self.sites[q] as usize;
        if a != b {
            let (da, db) = self.interface_deltas(q, a, b);
            let x = self.coord(q);
            self.commit(q, &x, a, b, da, db);
        }
    }

    /// The sites of `id` face-connected to `start`.
    fn flood(&mut self, start: usize, id: usize) -> Vec<usize> {
        let id = id as u32;
        if self.sites[start] != id {
            return Vec::new();
        }
        let mut found = vec![start];
        self.sites[start] |= MARK;
        let mut head = 0;
        while head < found.len() {
            let q = found[head];
            head += 1;
            for &o in &self.faces {
                let n = Self::step(q, o);
                if self.sites[n] == id {
                    self.sites[n] |= MARK;
                    found.push(n);
                }
            }
        }
        for &q in &found {
            self.sites[q] &= !MARK;
        }
        found
    }

    fn pattern(&self, q: usize) -> u32 {
        self.pattern_of(q, self.sites[q] as usize)
    }

    /// Which neighbours of `q` belong to `id`.
    fn pattern_of(&self, q: usize, id: usize) -> u32 {
        let id = id as u32;
        self.shell.iter().enumerate().fold(0, |m, (i, &o)| {
            m | (u32::from(self.sites[Self::step(q, o)] == id) << i)
        })
    }

    fn simple(&self, pattern: u32) -> bool {
        if D == 2 {
            self.table_2d.is_simple(pattern as u8)
        } else {
            simple_point_table_3d().is_simple(pattern)
        }
    }

    /// Cells keep their topology; lumens only have to stay in one piece.
    fn may_lose(&self, q: usize) -> bool {
        let body = &self.bodies[self.sites[q] as usize];
        match body.kind {
            Kind::Matrix => true,
            Kind::Lumen => body.volume <= 1.0 || self.checker.stays_connected(self.pattern(q)),
            Kind::Cell => self.simple(self.pattern(q)),
        }
    }

    /// A cell may gain `q` only if that keeps its topology: no ring closed
    /// round another body, no shell closed round a pocket. The test is the
    /// losing cell's, applied to the gaining cell. With both, every move is
    /// allowed exactly when its reverse is. Lumens and matrix may gain
    /// anything; a body cannot be split by gaining a site.
    fn may_gain(&self, q: usize, b: usize) -> bool {
        self.bodies[b].kind != Kind::Cell || self.simple(self.pattern_of(q, b))
    }

    // ---- Monte Carlo ----------------------------------------------------

    /// Geometric mean of activity over `q` and its face neighbours, restricted
    /// to sites of `q`'s owner (`energy::ActTerm`'s convention).
    fn activity(&self, q: usize, max_act: f64) -> f64 {
        let owner = self.sites[q];
        let (mut product, mut count) = (1.0, 0.0);
        for n in std::iter::once(q).chain(self.faces.iter().map(|&o| Self::step(q, o))) {
            if self.sites[n] == owner {
                let age = self.mcs.saturating_sub(u64::from(self.copied_at[n])) as f64;
                product *= (max_act - age).max(0.0);
                count += 1.0;
            }
        }
        f64::powf(product, 1.0 / count)
    }

    /// Whether giving site `q` to `b` would join two lumens.
    fn joins_lumens(&self, q: usize, b: usize) -> bool {
        self.bodies[b].kind == Kind::Lumen
            && self.faces.iter().any(|&o| {
                let n = self.sites[Self::step(q, o)] as usize;
                n != b && self.bodies[n].kind == Kind::Lumen
            })
    }

    /// The barrier for lumen `b` taking site `q` from `a`: `wall_tear_energy`
    /// of the wall where that would join two lumens, else 0. A pocket of
    /// matrix trapped in a wall takes the largest barrier among the types.
    fn tear_barrier(&self, q: usize, a: usize, b: usize) -> f64 {
        if self.bodies[b].kind != Kind::Lumen {
            return 0.0;
        }
        let w = match self.bodies[a].kind {
            Kind::Cell if !self.bodies[a].dying => self.p(a).wall_tear_energy,
            Kind::Matrix => self
                .model
                .types
                .iter()
                .map(|t| t.wall_tear_energy)
                .fold(0.0, f64::max),
            _ => 0.0,
        };
        if w != 0.0 && self.joins_lumens(q, b) {
            w
        } else {
            0.0
        }
    }

    /// Whether lumen `b` taking site `q` from `a` would tear a sealed wall.
    fn tears_wall(&self, q: usize, a: usize, b: usize) -> bool {
        let sealed = match self.bodies[a].kind {
            Kind::Cell => !self.bodies[a].dying && self.p(a).seals_lumens > 0.5,
            // A pocket of matrix trapped in the wall counts as wall.
            Kind::Matrix => self.model.any(|t| t.seals_lumens),
            Kind::Lumen => false,
        };
        sealed && self.joins_lumens(q, b)
    }

    fn attempt(&mut self, q: usize) {
        let source = Self::step(q, self.faces[self.rng.gen_range(0..self.faces.len())]);
        let (a, b) = (self.sites[q] as usize, self.sites[source] as usize);
        // A nucleus is stiff: neighbours cannot eat into it.
        if a == b || self.nuclei[q] != 0 {
            return;
        }
        if self.bodies[a].kind == Kind::Cell && self.bodies[a].volume <= 1.0 {
            return;
        }
        let x = self.coord(q);
        let (mut e, da, db) = self.delta(q, &x, a, b);
        if self.bodies[b].kind == Kind::Cell && self.p(b).lambda_act > 0.0 {
            let (strength, max) = (
                self.p(b).lambda_act * self.bodies[b].scale.migration,
                self.p(b).max_act,
            );
            e -= strength / max * (self.activity(source, max) - self.activity(q, max));
        }
        for (cell, sign) in [(b, -1.0), (a, 1.0)] {
            let body = &self.bodies[cell];
            if body.pull != [0.0; D] {
                let c = body.centroid();
                e += sign
                    * (body.scale.migration
                        * (0..D).map(|d| body.pull[d] * (x[d] - c[d])).sum::<f64>());
            }
        }
        e += self.tear_barrier(q, a, b);
        if e > 0.0 && self.rng.gen::<f64>() >= (-e).exp() {
            return;
        }
        // Checked last because they are needed only for moves that would pass.
        if self.may_lose(q) && self.may_gain(q, b) && !self.tears_wall(q, a, b) {
            self.commit(q, &x, a, b, da, db);
            if let Some(t) = self.copied_at.get_mut(q) {
                *t = self.mcs as u32;
            }
        }
    }

    /// One MCS: `Binomial(N, |E|/N)` attempts drawn from the interface set,
    /// which is the uniform chain with its null attempts removed.
    pub fn sweep(&mut self) {
        let n = self.n_sites();
        if self.model.shared().uniform_proposal > 0.5 {
            for _ in 0..n as u64 {
                let q = (0..D)
                    .map(|d| (PAD + self.rng.gen_range(0..self.dims[d])) * self.strides[d])
                    .sum();
                self.attempt(q);
            }
            self.attempts += n as u64;
        } else {
            let p = (self.interface.list.len() as f64 / n).min(1.0);
            let k = Binomial::new(n as u64, p)
                .expect("p is in [0, 1]")
                .sample(&mut self.rng);
            for _ in 0..k {
                let i = self.rng.gen_range(0..self.interface.list.len());
                self.attempt(self.interface.list[i] as usize);
            }
            self.attempts += k;
        }
        self.mcs += 1;
    }

    // ---- between sweeps -------------------------------------------------

    fn refresh_targets(&mut self, id: usize) {
        let p = &self.model.types[self.bodies[id].type_index];
        let b = &mut self.bodies[id];
        let v = b.volume_target;
        let pi = std::f64::consts::PI;
        let round = if D == 2 {
            2.0 * (pi * v).sqrt()
        } else {
            pi.cbrt() * (6.0 * v).powf(2.0 / 3.0)
        };
        let excess =
            p.interface_excess + (p.interface_excess_mature - p.interface_excess) * b.maturity;
        b.interface_target = CONTACT_NORM * round * excess;
    }

    fn draw_growth(&mut self, id: usize) {
        let spread = (1.0 + self.p(id).cycle_noise * self.gauss()).max(0.5);
        self.bodies[id].growth = self.bodies[id].birth_volume / (self.p(id).cycle_mcs * spread);
    }

    /// Lumens that meet become one.
    fn fuse_lumens(&mut self) {
        loop {
            let pair = self.interface.list.iter().find_map(|&q| {
                let a = self.sites[q as usize] as usize;
                (self.bodies[a].kind == Kind::Lumen)
                    .then(|| {
                        self.faces.iter().find_map(|&o| {
                            let b = self.sites[Self::step(q as usize, o)] as usize;
                            (b != a && self.bodies[b].kind == Kind::Lumen)
                                .then(|| (a, b, Self::step(q as usize, o)))
                        })
                    })
                    .flatten()
            });
            let Some((a, b, start)) = pair else { return };
            let stiff = self.model.shared().lambda_lumen;
            let pressure = |l: &Body<D>| 2.0 * stiff * l.stiffness * (l.volume_target - l.volume);
            let (ka, kb) = (&self.bodies[a], &self.bodies[b]);
            self.merges.push(Merge {
                mcs: self.mcs,
                kept: a as u32,
                absorbed: b as u32,
                kept_volume: ka.volume,
                absorbed_volume: kb.volume,
                kept_pressure: pressure(ka),
                absorbed_pressure: pressure(kb),
            });
            for q in self.flood(start, b) {
                self.put(q, a);
            }
            let (gained, age) = (self.bodies[b].volume_target, self.bodies[b].lumen_age);
            self.bodies[a].volume_target += gained;
            self.bodies[a].lumen_age = self.bodies[a].lumen_age.max(age);
            self.bodies[b].alive = false;
            self.fusions += 1;
        }
    }

    /// Reads contacts off the interface set. Returns shared face counts per
    /// pair of touching cells, sorted so that runs are reproducible.
    fn survey(&mut self) -> Vec<((u32, u32), u32)> {
        let need_pairs =
            self.model.any(|t| t.polarity_coupling) || self.model.any(|t| t.junction_strength);
        let mut pairs: HashMap<(u32, u32), u32> = HashMap::new();
        let mut linings: Vec<(usize, usize)> = Vec::new();
        let mut apical_linings: Vec<(usize, usize)> = Vec::new();
        let mut attacks: HashMap<(usize, usize), f64> = HashMap::new();
        let mut cue = vec![[0.0; D]; self.bodies.len()];
        let mut lumen_cue = vec![[0.0; D]; self.bodies.len()];
        let (count, n_types) = (self.reads_contacts, self.model.types.len());
        for b in &mut self.bodies {
            if count {
                b.contacts.clear();
                b.contacts.resize(n_types, 0.0);
            }
            (b.touches_matrix, b.touches_lumen, b.touches_cells) = (0.0, 0.0, 0.0);
            (b.conductance, b.inflow, b.leak, b.breach) = (0.0, 0.0, 0.0, 0.0);
            b.area_flow = 0.0;
        }
        for i in 0..self.interface.list.len() {
            let q = self.interface.list[i] as usize;
            let a = self.sites[q] as usize;
            if a != 0 {
                self.bodies[a].anchor = q;
            }
            if self.bodies[a].kind == Kind::Lumen {
                let open = self
                    .faces
                    .iter()
                    .filter(|&&o| self.sites[Self::step(q, o)] == 0);
                self.bodies[a].breach += open.count() as f64;
            }
            if self.bodies[a].kind != Kind::Cell {
                continue;
            }
            let x = self.coord(q);
            let c = self.bodies[a].centroid();
            let r: [f64; D] = std::array::from_fn(|d| x[d] - c[d]);
            let m = norm(&r) + 1e-9;
            let apical = self.is_apical(a, &x);
            for k in 0..self.faces.len() {
                let n = self.sites[Self::step(q, self.faces[k])] as usize;
                if n == a {
                    continue;
                }
                if count && self.bodies[n].kind == Kind::Cell {
                    let t = self.bodies[n].type_index;
                    self.bodies[a].contacts[t] += 1.0;
                }
                if self.bodies[n].kind == Kind::Cell
                    && self.bodies[n].type_index != self.bodies[a].type_index
                    && !self.bodies[a].dying
                    && !self.bodies[n].dying
                    && self.p(a).kill_rate * self.p(n).vulnerability > 0.0
                {
                    *attacks.entry((a, n)).or_insert(0.0) += 1.0;
                }
                match self.bodies[n].kind {
                    Kind::Matrix => {
                        self.bodies[a].touches_matrix += 1.0;
                        (0..D).for_each(|d| cue[a][d] -= r[d] / m);
                    }
                    Kind::Lumen => {
                        self.bodies[a].touches_lumen += 1.0;
                        (0..D).for_each(|d| lumen_cue[a][d] += r[d] / m);
                        if linings.last() != Some(&(a, n)) {
                            linings.push((a, n));
                        }
                        if apical {
                            if apical_linings.last() != Some(&(a, n)) {
                                apical_linings.push((a, n));
                            }
                            let (p, m) = (self.p(a), self.bodies[a].maturity);
                            let rate = p.pump_rate * self.bodies[a].scale.pump;
                            let drive =
                                p.pump_pressure + (p.pump_pressure_mature - p.pump_pressure) * m;
                            if p.pump_area > 0.0 {
                                let per_cell = p.area_rate() * self.bodies[a].scale.pump;
                                self.bodies[n].area_flow -= per_cell / p.pump_area;
                            } else {
                                self.bodies[n].conductance += rate;
                                self.bodies[n].inflow += rate * drive;
                            }
                        }
                    }
                    Kind::Cell => {
                        self.bodies[a].touches_cells += 1.0;
                        if need_pairs && a < n {
                            *pairs.entry((a as u32, n as u32)).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        linings.sort_unstable();
        linings.dedup();
        apical_linings.sort_unstable();
        apical_linings.dedup();
        for (cell, lumen) in linings {
            let (leak, rate, area, apical_only) = {
                let p = self.p(cell);
                (
                    p.leak_rate,
                    p.area_rate(),
                    p.pump_area,
                    p.pump_apical_only > 0.0,
                )
            };
            if apical_only && apical_linings.binary_search(&(cell, lumen)).is_err() {
                continue;
            }
            self.bodies[lumen].leak += leak;
            if area > 0.0 {
                self.bodies[lumen].area_flow += rate * self.bodies[cell].scale.pump;
            }
        }
        let mut attacks: Vec<_> = attacks.into_iter().collect();
        attacks.sort_unstable_by_key(|a| a.0);
        self.strike(&attacks);
        let mut pairs: Vec<_> = pairs.into_iter().collect();
        pairs.sort_unstable();
        self.turn(&cue, &lumen_cue, &pairs);
        pairs
    }

    /// Damage done over one update. A killer splits its strength over its
    /// contacts by area; `attacks` holds `((killer, target), faces)`.
    fn strike(&mut self, attacks: &[((usize, usize), f64)]) {
        self.bodies.iter_mut().for_each(|b| b.target_faces = 0.0);
        for &((killer, _), faces) in attacks {
            self.bodies[killer].target_faces += faces;
        }
        let dt = self.model.shared().update_every;
        let strength: Vec<f64> = (0..self.bodies.len())
            .map(|id| {
                let (p, b) = (self.p(id), &self.bodies[id]);
                let mut rate = p.kill_rate * self.vigour(id);
                if p.kill_faces > 0.0 {
                    rate /= 1.0 + b.target_faces / p.kill_faces;
                }
                rate
            })
            .collect();
        for &((killer, target), faces) in attacks {
            let mut hit = dt * faces * strength[killer] * self.p(target).vulnerability;
            // Vigour falls in steps of one update; do not let the last step
            // overshoot the capacity.
            let capacity = self.p(killer).kill_capacity;
            if capacity > 0.0 {
                hit = hit.min((capacity - self.bodies[killer].dealt).max(0.0));
            }
            self.bodies[target].damage += hit;
            self.bodies[killer].dealt += hit;
        }
    }

    /// Share of a killer's strength that is left.
    fn vigour(&self, id: usize) -> f64 {
        let capacity = self.p(id).kill_capacity;
        if capacity > 0.0 {
            (1.0 - self.bodies[id].dealt / capacity).max(0.0)
        } else {
            1.0
        }
    }

    /// Point each migrating cell up the attractant gradient. The field is the
    /// steady state of secretion, diffusion and decay around point sources at
    /// the cell centroids; it ignores obstacles, and 2D runs read it as a
    /// slice of a 3D field.
    fn smell(&mut self) {
        if !self.model.any(|t| t.chemotaxis) {
            return;
        }
        let shared = self.model.shared();
        let (range, half) = (shared.attractant_range, shared.attractant_half);
        let cell = |b: &&Body<D>| b.alive && b.kind == Kind::Cell;
        let sources: Vec<([f64; D], f64)> = self
            .bodies
            .iter()
            .filter(cell)
            .map(|b| {
                let p = &self.model.types[b.type_index];
                (b.centroid(), p.secretion + p.alarm * b.damage.min(1.0))
            })
            .filter(|s| s.1 > 0.0)
            .collect();
        for id in 1..self.bodies.len() {
            let strength = self.p(id).chemotaxis;
            let b = &mut self.bodies[id];
            b.pull = [0.0; D];
            if strength == 0.0 || b.dying || !cell(&&*b) {
                continue;
            }
            let (at, mut level, mut slope) = (b.centroid(), 0.0, [0.0; D]);
            for (from, s) in &sources {
                let gap: [f64; D] = std::array::from_fn(|d| from[d] - at[d]);
                let r = norm(&gap).max(1.0);
                let c = s * (-r / range).exp() / r;
                level += c;
                (0..D).for_each(|d| slope[d] += c * (1.0 / range + 1.0 / r) * gap[d] / r);
            }
            // Relative gradient across one cell, so far-off cells sense less.
            let radius = Self::radius(b.birth_volume.max(1.0));
            let sensed = slope.map(|g| range * g / (level + half));
            let cap = norm(&sensed).max(1.0);
            b.pull = sensed.map(|g| strength * g / cap / radius);
        }
    }

    /// Polarity: away from matrix, towards lumen, aligned with neighbours.
    fn turn(&mut self, cue: &[[f64; D]], lumen_cue: &[[f64; D]], pairs: &[((u32, u32), u32)]) {
        let dt = self.model.shared().update_every;
        let mut pull = vec![([0.0; D], 0.0); self.bodies.len()];
        if self.model.any(|t| t.polarity_coupling) {
            for &((a, b), area) in pairs {
                let (a, b, w) = (a as usize, b as usize, f64::from(area));
                for d in 0..D {
                    pull[a].0[d] += w * self.bodies[b].polarity[d];
                    pull[b].0[d] += w * self.bodies[a].polarity[d];
                }
                pull[a].1 += w;
                pull[b].1 += w;
            }
        }
        for id in 1..self.bodies.len() {
            if !self.bodies[id].alive || self.bodies[id].kind != Kind::Cell {
                continue;
            }
            let noise: [f64; D] = std::array::from_fn(|_| self.gauss());
            let b = &mut self.bodies[id];
            let p = &self.model.types[b.type_index];
            if p.polarity_cue < 0.5 {
                let wander = 0.03 * dt.sqrt() * 0.8;
                (0..D).for_each(|d| b.polarity[d] += wander * noise[d]);
                let m = norm(&b.polarity) + 1e-9;
                (0..D).for_each(|d| b.polarity[d] *= 0.8 / m);
                continue;
            }
            let mut target = [0.0; D];
            for d in 0..D {
                target[d] += cue[id][d] / b.touches_matrix.max(1.0)
                    + lumen_cue[id][d] / b.touches_lumen.max(1.0);
            }
            let m = norm(&target).max(1.0);
            let free = b.touches_matrix == 0.0 && b.touches_lumen == 0.0;
            let rate = dt
                * if free {
                    p.polarity_decay
                } else {
                    p.polarity_rate
                };
            for d in 0..D {
                let mut turn = rate.min(1.0) * (target[d] / m - b.polarity[d]);
                if pull[id].1 > 0.0 {
                    let k = (dt * p.polarity_coupling).min(1.0);
                    turn += k * (pull[id].0[d] / pull[id].1 - b.polarity[d]);
                }
                b.polarity[d] += turn + p.polarity_noise * dt.sqrt() * noise[d];
            }
        }
    }

    fn grow_divide_die(&mut self) {
        let dt = self.model.shared().update_every;
        for id in 1..self.bodies.len() {
            if !self.bodies[id].alive || self.bodies[id].kind != Kind::Cell {
                continue;
            }
            let growing = if self.p(id).antigen_driven > 0.5 {
                self.bodies[id].target_faces > 0.0 && self.vigour(id) > 0.0
            } else {
                !self.growth_stopped && self.n_cells < self.max_cells
            };
            let hazard = self.p(id).death_rate * dt;
            let aged = hazard > 0.0 && self.rng.gen::<f64>() < hazard;
            let b = &mut self.bodies[id];
            let p = &self.model.types[b.type_index];
            b.dying |= aged;
            if p.mature_mcs > 0.0 {
                if b.touches_lumen > 0.0 {
                    b.lining_mcs += dt;
                }
                b.maturity = ((b.lining_mcs - p.mature_delay) / p.mature_mcs).clamp(0.0, 1.0);
            }
            b.detached_mcs = if b.touches_matrix > 0.0 {
                0.0
            } else {
                b.detached_mcs + dt
            };
            b.damage = (b.damage - dt * p.repair_rate).max(0.0);
            b.dying |= b.damage >= 1.0 || (p.shed_mcs > 0.0 && b.detached_mcs > p.shed_mcs);
            let growing = growing && p.divides > 0.5;
            if b.dying {
                b.volume_target = (b.volume_target - dt * b.birth_volume / 400.0).max(0.0);
                if b.volume <= 0.15 * b.birth_volume {
                    self.remove(id);
                } else {
                    self.refresh_targets(id);
                }
                continue;
            }
            let total = b.touches_cells + b.touches_matrix + b.touches_lumen;
            if total > 0.0 {
                let keep = if p.contact_memory_mcs > 0.0 {
                    (-dt / p.contact_memory_mcs).exp()
                } else {
                    0.0
                };
                b.contact_fraction =
                    keep * b.contact_fraction + (1.0 - keep) * b.touches_cells / total;
            }
            if growing && b.volume > p.growth_min_fill * b.volume_target {
                let brake = if p.crit_alpha > 0.0 {
                    let a = p.crit_alpha.powf(p.hill_coef);
                    let s = b.contact_fraction.powf(p.hill_coef);
                    (a * (1.0 - s) / (a + s)).max(0.0)
                } else {
                    1.0
                };
                b.volume_target = (b.volume_target + dt * b.growth * b.scale.growth * brake)
                    .min(2.0 * b.birth_volume);
            }
            let ready = growing
                && b.volume_target >= 2.0 * b.birth_volume
                && b.volume > 1.7 * b.birth_volume;
            self.refresh_targets(id);
            if ready {
                self.divide(id);
            }
        }
    }

    /// Hand a dying cell's last sites to whatever surrounds them.
    /// Hand a dead cell's sites to its neighbours from the outside in. A
    /// neighbouring cell takes a site only if that keeps it a ball. Sites no
    /// cell can take go to the matrix, which the Monte Carlo then fills.
    fn remove(&mut self, id: usize) {
        let mut left = self.flood(self.bodies[id].anchor, id);
        let mut stuck = false;
        while !left.is_empty() {
            let before = left.len();
            left.retain(|&q| {
                let around = self
                    .faces
                    .iter()
                    .map(|&o| self.sites[Self::step(q, o)] as usize);
                let heir = if stuck {
                    around
                        .clone()
                        .find(|&n| n != id && self.bodies[n].kind != Kind::Cell)
                        .or(Some(0))
                } else {
                    around.clone().find(|&n| n != id && self.may_gain(q, n))
                };
                if let Some(n) = heir {
                    self.nuclei[q] = 0;
                    self.put(q, n);
                }
                heir.is_none()
            });
            if left.len() == before {
                stuck = true;
            }
        }
        self.bodies[id].alive = false;
        self.n_cells -= 1;
        self.deaths[self.bodies[id].type_index] += 1;
    }

    /// Place visitors in the matrix around the tissue, evenly over directions
    /// and as close as they fit. Growth stops when they arrive.
    fn recruit(&mut self, type_index: usize, count: usize) {
        self.growth_stopped = true;
        let volume = self.model.types[type_index].target_volume;
        let reach = Self::radius(volume);
        let tissue = |sim: &Self| -> [f64; D] {
            let mut sum = [0.0; D];
            for b in sim.bodies.iter().filter(|b| b.alive) {
                (0..D).for_each(|d| sum[d] += b.sum[d] / sim.tissue_volume);
            }
            sum
        };
        let centre = tissue(self);
        let mut placed = 0;
        let mut tries = 0;
        while placed < count && tries < 50 * count {
            tries += 1;
            let dir: [f64; D] = std::array::from_fn(|_| self.gauss());
            let m = norm(&dir) + 1e-9;
            // Walk out until a whole ball fits with a small gap.
            let mut r = 0.0;
            let spot = loop {
                r += 1.0;
                let at: [f64; D] = std::array::from_fn(|d| centre[d] + dir[d] / m * r);
                let margin = reach + 2.0;
                if (0..D).any(|d| {
                    at[d] - margin < PAD as f64 || at[d] + margin >= (PAD + self.dims[d]) as f64
                }) {
                    break None;
                }
                let ball = self.ball(&at, margin);
                if ball.iter().all(|&q| self.sites[q] == 0) {
                    break Some(at);
                }
            };
            let Some(at) = spot else { continue };
            let id = self.bodies.len();
            let mut body = Body::new(Kind::Cell);
            body.type_index = type_index;
            body.birth_volume = volume;
            body.volume_target = volume;
            self.bodies.push(body);
            self.n_cells += 1;
            self.draw_growth(id);
            self.refresh_targets(id);
            self.start_network(id);
            for q in self.ball(&at, reach) {
                self.put(q, id);
                self.bodies[id].anchor = q;
                if let Some(t) = self.copied_at.get_mut(q) {
                    *t = self.mcs as u32;
                }
            }
            placed += 1;
        }
    }

    fn ball(&self, at: &[f64; D], reach: f64) -> Vec<usize> {
        let span = 2 * reach.ceil() as usize + 1;
        (0..span.pow(D as u32))
            .filter_map(|k| {
                let mut rest = k;
                let x: [f64; D] = std::array::from_fn(|d| {
                    let c = (rest % span) as f64 - reach.ceil() + at[d].round();
                    rest /= span;
                    c
                });
                let gap = norm::<D>(&std::array::from_fn(|d| x[d] - at[d]));
                (gap <= reach).then(|| (0..D).map(|d| x[d] as usize * self.strides[d]).sum())
            })
            .collect()
    }

    /// A daughter's type, drawn from its mother's row of the fate matrix.
    fn draw_fate(&mut self, mother: usize) -> usize {
        let row = &self.model.fate[mother];
        if row
            .iter()
            .enumerate()
            .all(|(t, &p)| t == mother || p == 0.0)
        {
            return mother;
        }
        let mut u = self.rng.gen::<f64>();
        for (t, &p) in row.iter().enumerate() {
            u -= p;
            if u < 0.0 {
                return t;
            }
        }
        mother
    }

    fn divide(&mut self, id: usize) {
        let p = self.p(id).clone();
        let mut axis: [f64; D] = std::array::from_fn(|_| self.gauss());
        let pol = self.bodies[id].polarity;
        let strength = norm(&pol);
        if p.division_noise < 9.0 && strength > 0.2 {
            // Daughters separate within the sheet, across the apicobasal axis.
            let along: f64 = (0..D).map(|d| axis[d] * pol[d] / strength).sum();
            (0..D).for_each(|d| axis[d] -= along * pol[d] / strength);
            let m = norm(&axis) + 1e-12;
            let tilt = p.division_noise * self.gauss();
            (0..D)
                .for_each(|d| axis[d] = axis[d] / m * tilt.cos() + pol[d] / strength * tilt.sin());
        }
        let centre = self.bodies[id].centroid();
        let sites = self.flood(self.bodies[id].anchor, id);
        let child = self.bodies.len();
        let mut body = Body::new(Kind::Cell);
        body.parent = id as u32;
        body.dealt = self.bodies[id].dealt;
        body.pull = self.bodies[id].pull;
        body.type_index = self.bodies[id].type_index;
        (body.polarity, body.maturity) = (pol, self.bodies[id].maturity);
        body.base = self.bodies[id].base.clone();
        body.scale = self.bodies[id].scale.clone();
        body.bits = self.bodies[id].bits;
        body.species = self.bodies[id].species.clone();
        (body.lining_mcs, body.detached_mcs) =
            (self.bodies[id].lining_mcs, self.bodies[id].detached_mcs);
        body.contact_fraction = self.bodies[id].contact_fraction;
        self.bodies.push(body);
        self.n_cells += 1;
        self.split(id, child, &sites, &centre, &axis);
        let mother = self.bodies[id].birth_volume;
        let mother_type = self.bodies[id].type_index;
        for me in [id, child] {
            let inherited = 0.5 * (mother / p.target_volume).ln();
            let fresh = 0.75f64.sqrt() * p.size_noise * self.gauss();
            self.bodies[me].type_index = self.draw_fate(mother_type);
            self.adopt_network(me, mother_type);
            self.bodies[me].birth_volume = self.p(me).target_volume * (inherited + fresh).exp();
            self.bodies[me].volume_target = self.bodies[me].birth_volume;
            self.draw_growth(me);
            self.refresh_targets(me);
        }
        if p.midbody_polarity > 0.0 && self.bodies[id].touches_lumen == 0.0 {
            let (a, b) = (self.bodies[id].centroid(), self.bodies[child].centroid());
            let gap: [f64; D] = std::array::from_fn(|d| b[d] - a[d]);
            let m = norm(&gap) + 1e-9;
            for (me, sign) in [(id, 1.0), (child, -1.0)] {
                for d in 0..D {
                    let v = &mut self.bodies[me].polarity[d];
                    *v = (1.0 - p.midbody_polarity) * *v + p.midbody_polarity * sign * gap[d] / m;
                }
            }
        }
    }

    /// Split `id` along the cleavage plane through its centroid, normal to
    /// `axis`, giving the far side to the empty `child`. Both daughters must
    /// be balls. The plain cut almost always gives two balls, and then it
    /// is used as it is. Otherwise sites move to the child one at a time,
    /// in order of distance along `axis`, each only if it is a simple point
    /// of both daughters, until the child has as many sites as the cut
    /// would have given it. Sites may then come from the near side of the
    /// plane: in a thin, curved cell, moving only far-side sites stalls
    /// several percent short.
    fn split(
        &mut self,
        id: usize,
        child: usize,
        sites: &[usize],
        centre: &[f64; D],
        axis: &[f64; D],
    ) {
        let along = |sim: &Self, q: usize| {
            let x = sim.coord(q);
            (0..D).map(|d| (x[d] - centre[d]) * axis[d]).sum::<f64>()
        };
        let mut order: Vec<(f64, usize)> = sites.iter().map(|&q| (along(self, q), q)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0));
        let target = order.iter().filter(|&&(s, _)| s > 0.0).count();
        let (far, near): (Vec<usize>, Vec<usize>) = (
            order[..target].iter().map(|&(_, q)| q).collect(),
            order[target..].iter().map(|&(_, q)| q).collect(),
        );
        let ball = |sim: &Self, part: &[usize]| {
            !part.is_empty()
                && crate::connectivity::is_ball(part, &sim.shell, Self::step, |p| sim.simple(p))
        };
        if ball(self, &far) && ball(self, &near) {
            for &q in &far {
                self.put(q, child);
            }
        } else {
            // A first site can leave the child nowhere to grow, for example
            // on a sheet one site thick. Try a few first sites in order and
            // keep the best.
            let order: Vec<usize> = order.into_iter().map(|(_, q)| q).collect();
            let mut best = (0, None);
            let mut tried = 0;
            for &seed in &order {
                if best.0 == target || tried == 8 {
                    break;
                }
                let Some(moved) = self.grow_child(id, child, sites, seed, &order, target) else {
                    continue;
                };
                tried += 1;
                if moved > best.0 {
                    best = (moved, Some(seed));
                }
            }
            if let Some(seed) = best.1 {
                if best.0 != target {
                    self.grow_child(id, child, sites, seed, &order, target);
                }
            }
        }
        for me in [id, child] {
            if let Some(&q) = sites.iter().find(|&&q| self.sites[q] as usize == me) {
                self.bodies[me].anchor = q;
            }
        }
    }

    /// Give `child` back to `id`, then move `seed` and as many further sites
    /// as possible to `child`, in `order`, each a simple point of both,
    /// stopping at `target`. Returns how many sites moved, or `None` if
    /// `seed` is not a simple point of the whole cell.
    fn grow_child(
        &mut self,
        id: usize,
        child: usize,
        sites: &[usize],
        seed: usize,
        order: &[usize],
        target: usize,
    ) -> Option<usize> {
        for &q in sites {
            if self.sites[q] as usize == child {
                self.put(q, id);
            }
        }
        if !self.may_lose(seed) {
            return None;
        }
        self.put(seed, child);
        let mut moved = 1;
        let mut todo: Vec<usize> = order.iter().copied().filter(|&q| q != seed).collect();
        while moved < target {
            let before = moved;
            todo.retain(|&q| {
                if moved < target && self.may_gain(q, child) && self.may_lose(q) {
                    self.put(q, child);
                    moved += 1;
                    false
                } else {
                    true
                }
            });
            if moved == before {
                break;
            }
        }
        Some(moved)
    }

    /// Water follows ions until the pressure matches the osmotic drive.
    /// Each lumen is driven by the cells that line it.
    fn pump(&mut self) {
        let shared = self.model.shared().clone();
        let (stiff, dt) = (shared.lambda_lumen, shared.update_every);
        let (young, ramp) = (shared.lumen_young_stiffness, shared.lumen_young_mcs);
        for b in self
            .bodies
            .iter_mut()
            .filter(|b| b.alive && b.kind == Kind::Lumen)
        {
            if b.volume < 1.0 {
                b.alive = false;
                continue;
            }
            b.lumen_age += dt;
            if young != 1.0 {
                let grown = if ramp > 0.0 {
                    (b.lumen_age / ramp).min(1.0)
                } else {
                    0.0
                };
                b.stiffness = young + (1.0 - young) * grown;
            }
            let pressure = 2.0 * stiff * b.stiffness * (b.volume_target - b.volume);
            let flow = b.inflow + b.area_flow
                - (b.conductance + b.leak) * pressure
                - shared.breach_leak * b.breach;
            b.volume_target = (b.volume_target + dt * flow).max(0.0);
        }
    }

    /// A lumen opens where two cells press apical faces together and neither
    /// has one yet.
    fn nucleate(&mut self) {
        if !self.model.any(|t| t.nucleation_rate) {
            return;
        }
        let dt = self.model.shared().update_every;
        for i in 0..self.interface.list.len() {
            let Some(&q) = self.interface.list.get(i) else {
                break;
            };
            let q = q as usize;
            let a = self.sites[q] as usize;
            if self.bodies[a].kind != Kind::Cell {
                continue;
            }
            let local = self.p(a).nucleation_reach > 0.0;
            if !local && self.bodies[a].touches_lumen > 0.0 {
                continue;
            }
            for k in (0..self.faces.len()).step_by(2) {
                let n = Self::step(q, self.faces[k]);
                let b = self.sites[n] as usize;
                if b == a
                    || self.bodies[b].kind != Kind::Cell
                    || (!local && self.bodies[b].touches_lumen > 0.0)
                {
                    continue;
                }
                // Both cells have to be able to make a lumen.
                let chance = dt * self.p(a).nucleation_rate.min(self.p(b).nucleation_rate);
                if self.rng.gen::<f64>() >= chance
                    || self.nuclei[q] != 0
                    || self.bodies[a].volume < 0.3 * self.p(a).target_volume
                    || !self.is_apical(a, &self.coord(q))
                    || !self.is_apical(b, &self.coord(n))
                    || !self.may_lose(q)
                    || (local && self.fluid_near(q, self.p(a).nucleation_reach))
                    || !self.enough_apical_cells(q, a, b)
                {
                    continue;
                }
                self.open_lumen(q, a, b);
                break;
            }
        }
    }

    /// Whether any lumen or matrix site lies within `reach` sites of `q`.
    fn fluid_near(&self, q: usize, reach: f64) -> bool {
        self.any_near(q, reach, |n| {
            self.bodies[self.sites[n] as usize].kind != Kind::Cell
        })
    }

    /// Whether apical faces of at least `nucleation_min_cells` cells lie
    /// within 2 sites of `q`. A face is a cell's site in its apical domain
    /// with a face neighbour of another body.
    fn enough_apical_cells(&self, q: usize, a: usize, b: usize) -> bool {
        let need = self
            .p(a)
            .nucleation_min_cells
            .max(self.p(b).nucleation_min_cells) as usize;
        if need <= 2 {
            return true;
        }
        let mut seen: Vec<usize> = Vec::with_capacity(need);
        self.any_near(q, 2.0, |n| {
            let owner = self.sites[n] as usize;
            if self.bodies[owner].kind == Kind::Cell
                && !seen.contains(&owner)
                && self
                    .faces
                    .iter()
                    .any(|&o| self.sites[Self::step(n, o)] as usize != owner)
                && self.is_apical(owner, &self.coord(n))
            {
                seen.push(owner);
            }
            seen.len() >= need
        })
    }

    /// Whether `hit` holds for any site within `reach` of `q`, stopping at
    /// the first.
    fn any_near(&self, q: usize, reach: f64, mut hit: impl FnMut(usize) -> bool) -> bool {
        let r = reach.ceil() as i64;
        let x = self.coord(q);
        let mut offset = [-r; D];
        loop {
            let d2: i64 = offset.iter().map(|o| o * o).sum();
            if (d2 as f64) <= reach * reach {
                let inside = (0..D).all(|d| {
                    let c = x[d] as i64 + offset[d];
                    c >= 0 && (c as usize) < self.dims[d] + 2 * PAD
                });
                if inside {
                    let mut flat = 0usize;
                    for d in 0..D {
                        flat += (x[d] as i64 + offset[d]) as usize * self.strides[d];
                    }
                    if hit(flat) {
                        return true;
                    }
                }
            }
            // Next offset in the cube, like an odometer.
            let mut d = 0;
            loop {
                if d == D {
                    return false;
                }
                offset[d] += 1;
                if offset[d] <= r {
                    break;
                }
                offset[d] = -r;
                d += 1;
            }
        }
    }

    fn open_lumen(&mut self, q: usize, a: usize, b: usize) {
        let id = self.bodies.len();
        let mut lumen = Body::new(Kind::Lumen);
        lumen.volume_target = self.model.shared().lumen_seed_volume;
        lumen.stiffness = self.model.shared().lumen_young_stiffness;
        self.bodies.push(lumen);
        self.put(q, id);
        self.bodies[id].anchor = q;
        // A batch of vesicles opens a patch, not a single site.
        let centre = self.coord(q);
        let radius = self.model.shared().lumen_seed_radius;
        let reach = if radius > 0.0 {
            radius * radius
        } else if D == 2 {
            10.0
        } else {
            6.0
        };
        let mut grown = vec![q];
        let mut head = 0;
        while head < grown.len() {
            let s = grown[head];
            head += 1;
            for k in 0..self.faces.len() {
                let n = Self::step(s, self.faces[k]);
                let owner = self.sites[n] as usize;
                let x = self.coord(n);
                let r2: f64 = (0..D).map(|d| (x[d] - centre[d]).powi(2)).sum();
                if r2 <= reach
                    && (owner == a || owner == b)
                    && self.nuclei[n] == 0
                    && self.may_lose(n)
                {
                    self.put(n, id);
                    grown.push(n);
                }
            }
        }
        self.bodies[a].touches_lumen = 1.0;
        self.bodies[b].touches_lumen = 1.0;
    }

    /// Form tethers where cells share real contact; drop the overstretched.
    fn update_links(&mut self, pairs: &[((u32, u32), u32)]) {
        if !self.model.any(|t| t.junction_strength) {
            return;
        }
        let limits: Vec<f64> = pairs
            .iter()
            .map(|&((a, b), _)| self.strain_limit(a as usize, b as usize))
            .collect();
        for id in 1..self.bodies.len() {
            let here = self.bodies[id].centroid();
            let keep: Vec<(u32, f64)> = self.bodies[id]
                .links
                .iter()
                .filter_map(|&(o, _)| {
                    let other = &self.bodies[o as usize];
                    if !self.bodies[id].alive || !other.alive {
                        return None;
                    }
                    let there = other.centroid();
                    let d = norm::<D>(&std::array::from_fn(|k| here[k] - there[k]));
                    let rest = Self::radius(self.bodies[id].volume) + Self::radius(other.volume);
                    (d <= self.strain_limit(id, o as usize) * rest).then_some((o, rest))
                })
                .collect();
            self.bodies[id].links = keep;
        }
        let enough = if D == 2 { 4 } else { 12 };
        for (&((a, b), area), limit) in pairs.iter().zip(limits) {
            let (ia, ib) = (a as usize, b as usize);
            if area < enough
                || self.link_strength(ia, ib) <= 0.0
                || !self.bodies[ia].alive
                || !self.bodies[ib].alive
                || self.bodies[ia].links.iter().any(|l| l.0 == b)
            {
                continue;
            }
            let (ca, cb) = (self.bodies[ia].centroid(), self.bodies[ib].centroid());
            let rest = Self::radius(self.bodies[ia].volume) + Self::radius(self.bodies[ib].volume);
            if norm::<D>(&std::array::from_fn(|k| ca[k] - cb[k])) <= limit * rest {
                self.bodies[ia].links.push((b, rest));
                self.bodies[ib].links.push((a, rest));
            }
        }
    }

    /// The topology rule lets a cell trail a one-site thread through fluid,
    /// which no membrane would sustain. Trim threads from the tip inwards.
    /// Only simple points are trimmed, so the cell stays a ball, and each
    /// trimmed site exposes the next one to the same test.
    fn cut_threads(&mut self) {
        if D == 2 {
            return;
        }
        let mut queue: Vec<usize> = self.interface.list.iter().map(|&q| q as usize).collect();
        while let Some(q) = queue.pop() {
            let a = self.sites[q] as usize;
            if self.bodies[a].kind != Kind::Cell
                || self.nuclei[q] != 0
                || self.bodies[a].volume < 50.0
            {
                continue;
            }
            let (mut own, mut fluid, mut heir) = (0, 0, 0);
            for &o in &self.faces {
                let n = self.sites[Self::step(q, o)] as usize;
                if n == a {
                    own += 1;
                } else if self.bodies[n].kind != Kind::Cell {
                    fluid += 1;
                    heir = n;
                }
            }
            if own <= 2 && fluid >= 3 && !self.joins_lumens(q, heir) && self.may_lose(q) {
                self.put(q, heir);
                if self.bodies[a].anchor == q {
                    if let Some(n) = self
                        .faces
                        .iter()
                        .map(|&o| Self::step(q, o))
                        .find(|&n| self.sites[n] as usize == a)
                    {
                        self.bodies[a].anchor = n;
                    }
                }
                queue.extend(
                    self.faces
                        .iter()
                        .map(|&o| Self::step(q, o))
                        .filter(|&n| self.sites[n] as usize == a),
                );
            }
        }
    }

    /// Nuclei: a stiff, rounded compartment pulled towards the basal side.
    fn move_nuclei(&mut self) {
        let dt = self.model.shared().update_every;
        for id in 1..self.bodies.len() {
            if !self.bodies[id].alive || self.bodies[id].kind != Kind::Cell {
                continue;
            }
            let p = self.p(id).clone();
            if p.nucleus_fraction <= 0.0 {
                continue;
            }
            let sites = self.flood(self.bodies[id].anchor, id);
            if sites.is_empty() {
                continue;
            }
            let centre = self.bodies[id].centroid();
            let mut size: f64 = sites.iter().map(|&q| f64::from(self.nuclei[q])).sum();
            if size < 4.0 {
                let gap = |q: usize| {
                    let x = self.coord(q);
                    norm::<D>(&std::array::from_fn(|d| x[d] - centre[d]))
                };
                let seed = *sites
                    .iter()
                    .min_by(|&&a, &&b| gap(a).total_cmp(&gap(b)))
                    .expect("non-empty");
                for q in
                    std::iter::once(seed).chain(self.faces.iter().map(|&o| Self::step(seed, o)))
                {
                    if self.sites[q] as usize == id && self.nuclei[q] == 0 {
                        self.nuclei[q] = 1;
                        size += 1.0;
                    }
                }
            }
            let target = p.nucleus_fraction * self.bodies[id].volume;
            let pol = self.bodies[id].polarity;
            let strength = norm(&pol);
            for _ in 0..(sites.len() as f64 * dt) as usize {
                let q = sites[self.rng.gen_range(0..sites.len())];
                let s = Self::step(q, self.faces[self.rng.gen_range(0..self.faces.len())]);
                if self.sites[s] as usize != id || self.nuclei[s] == self.nuclei[q] {
                    continue;
                }
                let sign = if self.nuclei[q] == 0 { 1.0 } else { -1.0 };
                let mut e = 0.0;
                for &(_, o, w) in &self.stencil {
                    let n = Self::step(q, o);
                    e += w * if self.sites[n] as usize != id {
                        p.nucleus_wall
                    } else if self.nuclei[n] != 0 {
                        -p.nucleus_tension
                    } else {
                        p.nucleus_tension
                    };
                }
                if strength > 0.2 {
                    let x = self.coord(q);
                    let along: f64 = (0..D).map(|d| (x[d] - centre[d]) * pol[d] / strength).sum();
                    e += p.nucleus_basal * along;
                }
                let cost = sign * e + p.nucleus_lambda * (1.0 + 2.0 * sign * (size - target));
                if (sign < 0.0 && size <= 4.0)
                    || (cost > 0.0 && self.rng.gen::<f64>() >= (-cost).exp())
                {
                    continue;
                }
                self.nuclei[q] = u8::from(sign > 0.0);
                size += sign;
            }
            self.bodies[id].nucleus = size;
        }
    }

    // ---- networks and fields ----------------------------------------------

    /// Give a new cell its type's network state, if the type runs one.
    fn start_network(&mut self, id: usize) {
        let Some(k) = self.model.network_of[self.bodies[id].type_index] else {
            return;
        };
        match &self.model.networks[k].kind {
            network::Kind::Boolean(b) => {
                let bits = b.initial(&mut self.rng);
                self.bodies[id].bits = bits;
            }
            network::Kind::Ode(o) => self.bodies[id].species = o.init.clone(),
        }
    }

    /// After a change of type, keep the network state if the new type runs
    /// the same network, and start the new type's network otherwise.
    fn adopt_network(&mut self, id: usize, old_type: usize) {
        let new = self.model.network_of[self.bodies[id].type_index];
        if new != self.model.network_of[old_type] {
            self.bodies[id].bits = 0;
            self.bodies[id].species.clear();
            self.start_network(id);
        }
    }

    fn observe(&self, id: usize, what: &network::Observable) -> f64 {
        let b = &self.bodies[id];
        match *what {
            network::Observable::MatrixContact => b.touches_matrix,
            network::Observable::LumenContact => b.touches_lumen,
            network::Observable::TypeContact(t) => b.contacts.get(t).copied().unwrap_or(0.0),
            network::Observable::Damage => b.damage,
            network::Observable::RelativeVolume => b.volume / b.birth_volume.max(1.0),
            network::Observable::Field(f) => self.grids[f].sample(&self.interior(&b.centroid())),
        }
    }

    /// Lattice coordinates without the halo, as fields use them.
    fn interior(&self, x: &[f64; D]) -> [f64; D] {
        std::array::from_fn(|d| x[d] - PAD as f64)
    }

    /// Settle every field around the tissue.
    fn diffuse(&mut self) {
        if self.grids.is_empty() {
            return;
        }
        let (mut lo, mut hi) = ([f64::MAX; D], [f64::MIN; D]);
        for b in self
            .bodies
            .iter()
            .filter(|b| b.alive && b.kind != Kind::Matrix && b.volume > 0.0)
        {
            let c = self.interior(&b.centroid());
            let r = Self::radius(b.volume);
            for d in 0..D {
                lo[d] = lo[d].min(c[d] - r);
                hi[d] = hi[d].max(c[d] + r);
            }
        }
        if lo[0] > hi[0] {
            return;
        }
        let fields = std::mem::take(&mut self.model.fields);
        for (f, field) in fields.iter().enumerate() {
            let sources: Vec<field::Source<D>> = self
                .bodies
                .iter()
                .filter(|b| b.alive && b.kind == Kind::Cell && b.volume > 0.0)
                .map(|b| field::Source {
                    at: self.interior(&b.centroid()),
                    secretion: field.secretion[b.type_index] * b.scale.secretion(f),
                    uptake: field.uptake[b.type_index] * b.volume,
                })
                .filter(|s| s.secretion > 0.0 || s.uptake > 0.0)
                .collect();
            self.grids[f].solve(field, lo, hi, &sources);
        }
        self.model.fields = fields;
    }

    /// Chemotaxis up field gradients, added to the attractant's pull.
    fn follow_fields(&mut self) {
        if !self.model.fields.iter().any(field::Field::any_chemotaxis) {
            return;
        }
        if !self.model.any(|t| t.chemotaxis) {
            // `smell` did not run, so nothing else has set the pull.
            self.bodies.iter_mut().for_each(|b| b.pull = [0.0; D]);
        }
        for id in 1..self.bodies.len() {
            let b = &self.bodies[id];
            if !b.alive || b.dying || b.kind != Kind::Cell {
                continue;
            }
            let at = self.interior(&b.centroid());
            let radius = Self::radius(b.birth_volume.max(1.0));
            let mut add = [0.0; D];
            for (f, field) in self.model.fields.iter().enumerate() {
                let strength = field.chemotaxis[b.type_index];
                if strength == 0.0 {
                    continue;
                }
                let g = self.grids[f].gradient(&at);
                let c = self.grids[f].sample(&at);
                // Relative change across one cell radius, saturating at 1.
                let sensed = g.map(|x| radius * x / (c.max(0.0) + field.half));
                let cap = norm(&sensed).max(1.0);
                (0..D).for_each(|d| add[d] += strength * sensed[d] / cap / radius);
            }
            let b = &mut self.bodies[id];
            (0..D).for_each(|d| b.pull[d] += add[d]);
        }
    }

    /// Run every cell's network for one update and apply its outputs.
    fn signal(&mut self) {
        if self.model.networks.is_empty() {
            return;
        }
        let nets = std::mem::take(&mut self.model.networks);
        let dt_mcs = self.model.shared().update_every;
        let mut switches = Vec::new();
        for id in 1..self.bodies.len() {
            let b = &self.bodies[id];
            if !b.alive || b.dying || b.kind != Kind::Cell {
                continue;
            }
            let Some(k) = self.model.network_of[b.type_index] else {
                continue;
            };
            let net = &nets[k];
            let mut vars = net.vars().to_vec();
            let mut bits = b.bits;
            for input in &net.inputs {
                let v = self.observe(id, &input.observable);
                match input.sink {
                    network::Sink::Node { index, threshold } => {
                        bits = (bits & !(1 << index)) | (u64::from(v > threshold) << index);
                    }
                    network::Sink::Var { index, scale } => vars[index] = scale * v,
                }
            }
            let dt = dt_mcs * net.time_per_mcs;
            let mut species = std::mem::take(&mut self.bodies[id].species);
            match &net.kind {
                network::Kind::Boolean(bn) => {
                    bn.advance(&mut bits, dt, &vars, net.held(), &mut self.rng)
                }
                network::Kind::Ode(o) => o.advance(&mut species, dt, &vars),
            }
            let mut scale = self.bodies[id].base.clone();
            let (mut die, mut new_type) = (false, None);
            for out in &net.outputs {
                let on = net.is_on(bits, &species, out);
                let k = if on { out.on } else { out.off };
                match out.target {
                    network::Target::Growth => scale.growth *= k,
                    network::Target::Pump => scale.pump *= k,
                    network::Target::Contact => scale.contact *= k,
                    network::Target::Migration => scale.migration *= k,
                    network::Target::Secretion(f) => scale.times_secretion(f, k),
                    network::Target::Die => die |= on,
                    network::Target::Become(t) => {
                        if on {
                            new_type = Some(t);
                        }
                    }
                }
            }
            let b = &mut self.bodies[id];
            (b.bits, b.species, b.scale) = (bits, species, scale);
            b.dying |= die;
            if let Some(t) = new_type {
                if t != b.type_index {
                    switches.push((id, t));
                }
            }
        }
        self.model.networks = nets;
        for (id, t) in switches {
            let old = self.bodies[id].type_index;
            self.bodies[id].type_index = t;
            self.refresh_targets(id);
            self.adopt_network(id, old);
        }
        self.refresh_contact_scaled();
    }

    fn refresh_contact_scaled(&mut self) {
        self.contact_scaled = self
            .bodies
            .iter()
            .any(|b| b.alive && b.kind == Kind::Cell && b.scale.contact != 1.0);
    }

    /// Set one of a cell's base multipliers (`growth`, `pump`, `contact`,
    /// `migration`, or `secretion:<field index>`). Network outputs multiply
    /// onto it from the next update; without a network it applies at once.
    pub fn set_scale(&mut self, id: usize, name: &str, value: f64) -> Result<(), String> {
        let b = self
            .bodies
            .get_mut(id)
            .filter(|b| b.alive && b.kind == Kind::Cell)
            .ok_or_else(|| format!("no living cell {id}"))?;
        if !(value >= 0.0 && value.is_finite()) {
            return Err(format!(
                "{name} must be finite and non-negative, got {value}"
            ));
        }
        let field = name.strip_prefix("secretion:").map(str::parse::<usize>);
        for s in [&mut b.base, &mut b.scale] {
            match (name, &field) {
                ("growth", _) => s.growth = value,
                ("pump", _) => s.pump = value,
                ("contact", _) => s.contact = value,
                ("migration", _) => s.migration = value,
                (_, Some(Ok(f))) => s.set_secretion(*f, value),
                _ => return Err(format!("unknown multiplier {name:?}")),
            }
        }
        self.refresh_contact_scaled();
        Ok(())
    }

    /// Change a cell's type at once, as a network's `become` output would.
    pub fn set_type(&mut self, id: usize, type_index: usize) -> Result<(), String> {
        if type_index >= self.model.types.len() {
            return Err(format!("no cell type {type_index}"));
        }
        let b = self
            .bodies
            .get_mut(id)
            .filter(|b| b.alive && b.kind == Kind::Cell)
            .ok_or_else(|| format!("no living cell {id}"))?;
        let old = b.type_index;
        b.type_index = type_index;
        self.refresh_targets(id);
        self.adopt_network(id, old);
        Ok(())
    }

    /// Start a cell's death, as a network's `die` output would.
    pub fn kill(&mut self, id: usize) -> Result<(), String> {
        let b = self
            .bodies
            .get_mut(id)
            .filter(|b| b.alive && b.kind == Kind::Cell)
            .ok_or_else(|| format!("no living cell {id}"))?;
        b.dying = true;
        Ok(())
    }

    /// Everything that happens between blocks of `update_every` sweeps.
    pub fn update(&mut self) {
        self.refresh_domains();
        self.fuse_lumens();
        let pairs = self.survey();
        self.diffuse();
        self.signal();
        self.grow_divide_die();
        self.smell();
        self.follow_fields();
        self.pump();
        self.nucleate();
        self.update_links(&pairs);
        if (self.mcs / self.model.shared().update_every.max(1.0) as u64) % 5 == 0 {
            self.cut_threads();
        }
        if self.model.any(|t| t.nucleus_fraction) {
            // Anchors may be stale after division and nucleation.
            for i in 0..self.interface.list.len() {
                let q = self.interface.list[i] as usize;
                let a = self.sites[q] as usize;
                self.bodies[a].anchor = q;
            }
            self.move_nuclei();
        }
    }

    pub fn snapshot(&self) -> Snapshot<D> {
        let (mut lo, mut hi) = (self.dims, [0usize; D]);
        for &q in &self.interface.list {
            if self.sites[q as usize] != 0 {
                let x = self.coord(q as usize);
                for d in 0..D {
                    let c = x[d] as usize - PAD;
                    lo[d] = lo[d].min(c);
                    hi[d] = hi[d].max(c);
                }
            }
        }
        let shape: [usize; D] = std::array::from_fn(|d| (hi[d] + 1).saturating_sub(lo[d]));
        let total = shape.iter().product();
        let (mut labels, mut nuclei) = (Vec::with_capacity(total), Vec::with_capacity(total));
        let mut domains = Vec::with_capacity(total);
        for k in 0..total {
            let (mut rest, mut flat) = (k, 0);
            for d in (0..D).rev() {
                flat += (rest % shape[d] + lo[d] + PAD) * self.strides[d];
                rest /= shape[d];
            }
            labels.push(self.sites[flat]);
            nuclei.push(self.nuclei[flat]);
            let id = self.sites[flat] as usize;
            domains.push(if self.bodies[id].kind == Kind::Cell {
                1 + self.face_class(id, &self.coord(flat)) as u8
            } else {
                0
            });
        }
        let stiff = self.model.shared().lambda_lumen;
        let bodies = self
            .bodies
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, b)| b.alive && b.volume > 0.0)
            .map(|(i, b)| {
                let mut b = b.clone();
                (0..D).for_each(|d| b.sum[d] -= PAD as f64 * b.volume);
                if b.kind == Kind::Lumen {
                    b.pressure = 2.0 * stiff * b.stiffness * (b.volume_target - b.volume);
                }
                (i as u32, b)
            })
            .collect();
        Snapshot {
            mcs: self.mcs,
            origin: lo,
            shape,
            labels,
            nuclei,
            domains,
            bodies,
            fields: self.grids.iter().map(field::Grid::values).collect(),
        }
    }

    fn moment(&self) -> Moment {
        let lumens = self
            .bodies
            .iter()
            .filter(|b| b.alive && b.kind == Kind::Lumen);
        let mut living = vec![0; self.model.types.len()];
        for b in &self.bodies {
            if b.alive && b.kind == Kind::Cell && !b.dying {
                living[b.type_index] += 1;
            }
        }
        Moment {
            mcs: self.mcs,
            cells: self.n_cells,
            living,
            deaths: self.deaths.clone(),
            tissue_volume: self.tissue_volume,
            lumen_volume: lumens.map(|b| b.volume).sum(),
        }
    }

    /// Forget state that belongs to a mechanism the schedule just turned off,
    /// so that it neither lingers nor comes back stale.
    fn settle_switched_off(&mut self) {
        if !self.model.any(|t| t.chemotaxis) {
            self.bodies.iter_mut().for_each(|b| b.pull = [0.0; D]);
        }
        if !self.model.any(|t| t.junction_strength) {
            self.bodies.iter_mut().for_each(|b| b.links.clear());
        }
    }

    pub fn run(&mut self, limits: RunLimits) -> Outcome<D> {
        let mut session = self.start(limits);
        self.advance(&mut session, u64::MAX);
        self.finish(session)
    }

    /// Begin a run to be stepped with [`Self::advance`] and closed with
    /// [`Self::finish`]. Between calls the state can be read and changed,
    /// for example with [`Self::set_scale`]; stepping without changes gives
    /// exactly the trajectory of [`Self::run`].
    pub fn start(&mut self, limits: RunLimits) -> Session<D> {
        self.max_cells = limits.max_cells;
        let mut marks = Landmarks::default();
        let full = self.n_cells >= self.max_cells;
        if full {
            marks.max_cells = Some(self.mcs);
        }
        let mut waiting = self.model.recruits.clone();
        waiting.sort_by_key(|r| std::cmp::Reverse(r.after_mcs));
        Session {
            limits,
            // Taken first: the schedule edits the model as the run goes.
            model_hash: self.model.hash(&self.dims),
            progress: Progress::new(&self.model),
            marks,
            every: self.model.shared().update_every.max(1.0) as u64,
            stop: limits.max_mcs,
            full,
            grown_at: self.mcs,
            waiting,
            snapshots: Vec::new(),
            history: Vec::new(),
            seconds: 0.0,
        }
    }

    /// Run up to `mcs` more MCS. Returns whether the run has ended.
    pub fn advance(&mut self, s: &mut Session<D>, mcs: u64) -> bool {
        let clock = std::time::Instant::now();
        let until = self.mcs.saturating_add(mcs);
        while self.mcs < s.stop && self.mcs < until {
            if self.mcs % 50 == 0 {
                s.history.push(self.moment());
            }
            if self.mcs % s.every == 0 {
                if s.progress.advance(&mut self.model, self.mcs, &s.marks) {
                    self.settle_switched_off();
                }
                self.update();
            }
            if !s.full && self.n_cells >= self.max_cells {
                s.full = true;
                s.stop = s.stop.min(self.mcs + s.limits.tail_mcs);
                s.grown_at = self.mcs;
                s.marks.max_cells = Some(self.mcs);
            }
            while s.full
                && s.waiting
                    .last()
                    .is_some_and(|r| self.mcs >= s.grown_at + r.after_mcs)
            {
                let r = s.waiting.pop().expect("just seen");
                self.recruit(r.type_index, r.count);
                s.marks.recruits.get_or_insert(self.mcs);
            }
            self.sweep();
            if s.limits.sample_every > 0 && self.mcs % s.limits.sample_every == 0 {
                s.snapshots.push(self.snapshot());
            }
        }
        s.seconds += clock.elapsed().as_secs_f64();
        self.mcs >= s.stop
    }

    /// Close a run: final state, history, status flags.
    pub fn finish(&mut self, mut s: Session<D>) -> Outcome<D> {
        self.fuse_lumens();
        if s.snapshots.last().map(|x: &Snapshot<D>| x.mcs) != Some(self.mcs) {
            s.snapshots.push(self.snapshot());
        }
        s.history.push(self.moment());
        let last = s.snapshots.last().expect("the final state was just pushed");
        let mut flags = status::check(
            last,
            &s.history,
            self.touched_edge,
            s.full,
            s.limits.tail_mcs,
        );
        flags.extend(
            s.progress
                .unfinished()
                .map(|index| Flag::ChangeMissed { index }),
        );
        Outcome {
            flags,
            merges: std::mem::take(&mut self.merges),
            history: s.history,
            model_hash: s.model_hash,
            applied_at: s.progress.started,
            snapshots: s.snapshots,
            mcs: self.mcs,
            attempts: self.attempts,
            touched_edge: self.touched_edge,
            seconds: s.seconds,
        }
    }

    /// The current state, as a snapshot would record it.
    pub fn now(&self) -> Snapshot<D> {
        self.snapshot()
    }
}

/// Independent runs in parallel, in input order. Each run's seed is its own,
/// so results do not depend on scheduling.
pub fn run_many<const D: usize>(
    grid: [usize; D],
    jobs: &[(u64, TissueModel)],
    limits: RunLimits,
) -> Result<Vec<Outcome<D>>, String> {
    use rayon::prelude::*;
    jobs.par_iter()
        .map(|(seed, p)| Morphogenesis::new(grid, *seed, p.clone()).map(|mut s| s.run(limits)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const LIMITS: RunLimits = RunLimits {
        max_mcs: 6000,
        max_cells: 12,
        tail_mcs: 500,
        sample_every: 0,
    };

    fn quick() -> Params {
        Params {
            cycle_mcs: 800.0,
            junction_strength: 0.05,
            ..Params::default()
        }
    }

    /// Incremental bookkeeping and priced energies against a full rescan.
    fn assert_consistent<const D: usize>(grid: [usize; D], mut params: Params, mcs: u64) {
        // With J blind to polarity, H is a function of the labelling alone.
        params.apical_cos = -1.0;
        let mut sim = Morphogenesis::<D>::new(grid, 3, TissueModel::single(params)).unwrap();
        sim.run(RunLimits {
            max_mcs: mcs,
            ..LIMITS
        });
        assert!(sim.n_cells() > 2, "only {} cells", sim.n_cells());
        let mut checked = 0;
        for _ in 0..4000 {
            let q = sim.interface.list[sim.rng.gen_range(0..sim.interface.list.len())] as usize;
            let s = Morphogenesis::<D>::step(q, sim.faces[sim.rng.gen_range(0..2 * D)]);
            let (a, b) = (sim.sites[q] as usize, sim.sites[s] as usize);
            if a == b || sim.bodies[a].volume < 3.0 {
                continue;
            }
            let x = sim.coord(q);
            let before = sim.energy();
            let (e, da, db) = sim.delta(q, &x, a, b);
            sim.commit(q, &x, a, b, da, db);
            let after = sim.energy();
            assert!(
                (after - before - e).abs() < 1e-6 * before.abs().max(1.0),
                "{} vs {e}",
                after - before
            );
            checked += 1;
            if checked == 40 {
                break;
            }
        }
        assert_eq!(checked, 40);
        let mut volume = vec![0.0; sim.bodies.len()];
        sim.sites.iter().for_each(|&s| volume[s as usize] += 1.0);
        for (id, b) in sim.bodies.iter().enumerate().skip(1) {
            assert_eq!(volume[id], b.volume, "volume of {id}");
        }
        for q in 0..sim.sites.len() {
            let was = sim.interface.position[q] != u32::MAX;
            sim.refresh_interface(q);
            assert_eq!(
                was,
                sim.interface.position[q] != u32::MAX,
                "interface membership of {q}"
            );
        }
    }

    #[test]
    fn energies_match_a_full_rescan_2d() {
        assert_consistent([120, 120], quick(), 4000);
    }

    #[test]
    fn energies_match_a_full_rescan_3d() {
        let p = Params {
            target_volume: 200.0,
            cycle_mcs: 300.0,
            lambda_interface: 6e-4,
            ..quick()
        };
        assert_consistent([48, 48, 48], p, 1200);
    }

    /// With apical, lateral and basal faces and cell-cell domain offsets on,
    /// every priced move matches a full rescan. Face classes depend on each
    /// cell's centre, which a move shifts slightly; like the apical cone,
    /// they are held at their pre-move value while a move is priced, so the
    /// rescan measures them from the same centres.
    fn assert_domains_consistent<const D: usize>(grid: [usize; D], params: Params, mcs: u64) {
        // Wide cones, so that all three classes also meet other cells.
        let params = Params {
            apical_cos: 0.1,
            basal_cos: 0.1,
            j_lateral_matrix: 0.7,
            j_lateral_lumen: 2.5,
            ..params
        };
        let mut model = TissueModel::single(params);
        for (name, v) in [
            ("j_apical_apical", 0.9),
            ("j_apical_lateral", 1.3),
            ("j_apical_basal", 1.1),
            ("j_lateral_basal", 0.4),
            ("j_basal_basal", 0.7),
        ] {
            model.set_shared(name, v).unwrap();
        }
        let mut sim = Morphogenesis::<D>::new(grid, 5, model).unwrap();
        sim.run(RunLimits {
            max_mcs: mcs,
            ..LIMITS
        });
        assert!(sim.n_cells() > 2, "only {} cells", sim.n_cells());
        // Give every cell a clear polarity in a random direction: a young
        // 3D tissue is barely polarised, and the bookkeeping must hold for
        // any polarity.
        for id in 0..sim.bodies.len() {
            if sim.bodies[id].alive && sim.bodies[id].kind == Kind::Cell {
                let mut v: [f64; D] = std::array::from_fn(|_| sim.gauss());
                let m = norm(&v);
                v.iter_mut().for_each(|x| *x /= m);
                sim.bodies[id].polarity = v;
            }
        }
        // All three classes must occur on cell-cell faces, or the test proves little.
        let mut seen = [0usize; 3];
        for &q in &sim.interface.list {
            let (q, a) = (q as usize, sim.sites[q as usize] as usize);
            let other_cell = |o: &isize| {
                let n = sim.sites[Morphogenesis::<D>::step(q, *o)] as usize;
                n != a && sim.bodies[n].kind == Kind::Cell
            };
            if sim.bodies[a].kind == Kind::Cell && sim.faces.iter().any(other_cell) {
                seen[sim.face_class(a, &sim.coord(q))] += 1;
            }
        }
        assert!(
            seen.iter().all(|&k| k > 0),
            "face classes on cell-cell faces: {seen:?}"
        );
        let mut checked = 0;
        for _ in 0..4000 {
            let q = sim.interface.list[sim.rng.gen_range(0..sim.interface.list.len())] as usize;
            let s = Morphogenesis::<D>::step(q, sim.faces[sim.rng.gen_range(0..2 * D)]);
            let (a, b) = (sim.sites[q] as usize, sim.sites[s] as usize);
            if a == b || sim.bodies[a].volume < 3.0 {
                continue;
            }
            sim.frozen_centres = Some(
                sim.bodies
                    .iter()
                    .map(|b| std::array::from_fn(|d| b.sum[d] / b.volume.max(1.0)))
                    .collect(),
            );
            let x = sim.coord(q);
            let before = sim.energy();
            let (e, da, db) = sim.delta(q, &x, a, b);
            sim.commit(q, &x, a, b, da, db);
            let after = sim.energy();
            sim.frozen_centres = None;
            assert!(
                (after - before - e).abs() < 1e-6 * before.abs().max(1.0),
                "{} vs {e}",
                after - before
            );
            checked += 1;
            if checked == 40 {
                break;
            }
        }
        assert_eq!(checked, 40);
    }

    #[test]
    fn domain_energies_match_a_full_rescan_2d() {
        assert_domains_consistent([120, 120], quick(), 4000);
    }

    #[test]
    fn domain_energies_match_a_full_rescan_3d() {
        let p = Params {
            target_volume: 200.0,
            cycle_mcs: 300.0,
            lambda_interface: 6e-4,
            ..quick()
        };
        assert_domains_consistent([48, 48, 48], p, 1200);
    }

    /// The new classes and energies change nothing until switched on.
    #[test]
    fn defaults_leave_faces_two_class() {
        let p = Params::default();
        assert_eq!(p.basal_cos, -1.0);
        let m = TissueModel::single(p);
        let sim = Morphogenesis::<2>::new([40, 40], 1, m).unwrap();
        assert!(sim.domains.is_none());
    }

    #[test]
    fn fluid_near_finds_lumen_and_matrix_within_reach() {
        let mut sim =
            Morphogenesis::<2>::new([40, 40], 1, TissueModel::single(Params::default())).unwrap();
        let strides = sim.strides;
        let flat = |x: usize, y: usize| (x + PAD) * strides[0] + (y + PAD) * strides[1];
        // A block of cell, x and y in 10..30, with one lumen site at (20, 20).
        let cell = sim.bodies.len();
        sim.bodies.push(Body::new(Kind::Cell));
        for x in 10..30 {
            for y in 10..30 {
                sim.put(flat(x, y), cell);
            }
        }
        let lumen = sim.bodies.len();
        sim.bodies.push(Body::new(Kind::Lumen));
        sim.put(flat(20, 20), lumen);
        assert!(sim.fluid_near(flat(20, 23), 3.0));
        assert!(!sim.fluid_near(flat(20, 23), 2.9));
        assert!(!sim.fluid_near(flat(22, 22), 2.5));
        assert!(sim.fluid_near(flat(22, 22), 2.9));
        // The matrix counts too: (12, 25) is 3 sites from the block's edge.
        assert!(!sim.fluid_near(flat(12, 25), 2.9));
        assert!(sim.fluid_near(flat(12, 25), 3.0));
    }

    /// (lumens ever opened, mean apical faces per lining cell on the largest
    /// living lumen).
    fn lumen_census(p: Params, seed: u64) -> (usize, f64) {
        let mut sim = Morphogenesis::<2>::new([160, 160], seed, TissueModel::single(p)).unwrap();
        sim.run(RunLimits {
            max_mcs: 9000,
            max_cells: 24,
            tail_mcs: 2000,
            sample_every: 0,
        });
        let lumens: Vec<usize> = (0..sim.bodies.len())
            .filter(|&i| sim.bodies[i].alive && sim.bodies[i].kind == Kind::Lumen)
            .collect();
        let Some(&big) = lumens
            .iter()
            .max_by(|&&a, &&b| sim.bodies[a].volume.total_cmp(&sim.bodies[b].volume))
        else {
            return (0, 0.0);
        };
        let mut faces: HashMap<usize, f64> = HashMap::new();
        for q in 0..sim.sites.len() {
            let a = sim.sites[q] as usize;
            if sim.bodies[a].kind != Kind::Cell || !sim.is_apical(a, &sim.coord(q)) {
                continue;
            }
            for &o in &sim.faces {
                if sim.sites[Morphogenesis::<2>::step(q, o)] as usize == big {
                    *faces.entry(a).or_insert(0.0) += 1.0;
                }
            }
        }
        let n = faces.len().max(1) as f64;
        let opened = sim.bodies.iter().filter(|b| b.kind == Kind::Lumen).count();
        (opened, faces.values().sum::<f64>() / n)
    }

    /// Cells after a fixed time, and the contact fractions of the survivors.
    fn grown_with(p: Params, seed: u64) -> (usize, Vec<f64>) {
        let mut sim = Morphogenesis::<2>::new([200, 200], seed, TissueModel::single(p)).unwrap();
        sim.run(RunLimits {
            max_mcs: 6000,
            max_cells: 400,
            tail_mcs: 0,
            sample_every: 0,
        });
        let s: Vec<f64> = sim
            .bodies
            .iter()
            .filter(|b| b.alive && b.kind == Kind::Cell)
            .map(|b| b.contact_fraction)
            .collect();
        (sim.n_cells, s)
    }

    /// Contact inhibition slows growth once cells are surrounded, the more
    /// so the lower `crit_alpha`.
    #[test]
    fn contact_inhibition_slows_crowded_growth() {
        let p = Params {
            cycle_mcs: 600.0,
            nucleation_rate: 0.0,
            ..Params::default()
        };
        for seed in 1..3 {
            let (free, s) = grown_with(p.clone(), seed);
            assert!(s.iter().all(|v| (0.0..=1.0).contains(v)));
            assert!(s.iter().sum::<f64>() / s.len() as f64 > 0.8, "packed cells");
            let braked: Vec<usize> = [0.5, 0.7, 0.9]
                .iter()
                .map(|&alpha| {
                    let q = Params {
                        crit_alpha: alpha,
                        ..p.clone()
                    };
                    grown_with(q, seed).0
                })
                .collect();
            assert!(
                4 * braked[0] < free && braked[0] < braked[1] && braked[1] < braked[2],
                "{free} {braked:?}"
            );
            assert!(braked[2] < free, "{free} {braked:?}");
        }
    }

    /// In area mode, `pump_area_rate` replaces `pump_rate`, which is ignored.
    #[test]
    fn pump_area_rate_sets_the_area_pump() {
        let run = |p: Params| {
            let mut sim = Morphogenesis::<2>::new([120, 120], 3, TissueModel::single(p)).unwrap();
            sim.run(RunLimits {
                max_mcs: 4000,
                max_cells: 12,
                tail_mcs: 500,
                sample_every: 0,
            });
            sim.sites.clone()
        };
        let base = Params {
            pump_area: 20.0,
            cycle_mcs: 400.0,
            ..Params::default()
        };
        let old = run(Params {
            pump_rate: 0.3,
            ..base.clone()
        });
        let new = run(Params {
            pump_rate: 0.01,
            pump_area_rate: 0.3,
            ..base.clone()
        });
        assert_eq!(old, new);
        assert_ne!(old, run(base));
    }

    /// `lumen_seed_radius` sets the opening patch; 0 keeps the built-in one.
    #[test]
    fn lumen_seed_radius_sets_the_opening_patch() {
        let patch = |radius: f64| {
            let p = Params {
                lumen_seed_radius: radius,
                ..Params::default()
            };
            let mut sim = Morphogenesis::<3>::new([30, 30, 30], 1, TissueModel::single(p)).unwrap();
            let st = sim.strides;
            let flat = |x: usize, y: usize, z: usize| {
                (x + PAD) * st[0] + (y + PAD) * st[1] + (z + PAD) * st[2]
            };
            let (a, b) = (sim.bodies.len(), sim.bodies.len() + 1);
            sim.bodies.push(Body::new(Kind::Cell));
            sim.bodies.push(Body::new(Kind::Cell));
            for x in 5..25 {
                for y in 5..25 {
                    for z in 5..25 {
                        sim.put(flat(x, y, z), if x < 15 { a } else { b });
                    }
                }
            }
            sim.open_lumen(flat(15, 15, 15), b, a);
            sim.bodies.last().unwrap().volume
        };
        assert_eq!(patch(0.5), 1.0);
        assert_eq!(patch(1.0), 7.0);
        let built_in = patch(0.0);
        assert!(built_in > 7.0 && built_in <= 81.0);
        assert_eq!(patch(2.45), built_in);
    }

    /// Snapshots carry the pump terms, and they add up to the change in the
    /// lumen's target over one update.
    #[test]
    fn snapshots_report_lumen_pump_terms() {
        let p = Params {
            pump_area: 25.0,
            pump_area_rate: 0.5,
            ..quick()
        };
        let mut sim =
            Morphogenesis::<2>::new([120, 120], 1, TissueModel::single(p.clone())).unwrap();
        sim.run(RunLimits {
            max_mcs: 4000,
            max_cells: 12,
            tail_mcs: 500,
            sample_every: 0,
        });
        let lumen = (0..sim.bodies.len())
            .find(|&i| sim.bodies[i].alive && sim.bodies[i].kind == Kind::Lumen)
            .expect("a lumen");
        let b = &sim.bodies[lumen];
        assert!(b.area_flow != 0.0 && b.leak > 0.0);
        let before = b.volume_target;
        let pressure = 2.0 * p.lambda_lumen * b.stiffness * (b.volume_target - b.volume);
        let flow =
            b.inflow + b.area_flow - (b.conductance + b.leak) * pressure - p.breach_leak * b.breach;
        sim.pump();
        let dt = sim.model.shared().update_every;
        assert!((sim.bodies[lumen].volume_target - (before + dt * flow).max(0.0)).abs() < 1e-9);
    }

    /// Cells touching each lumen, on any face and on apical faces, counted
    /// straight off the lattice with the current polarities.
    fn lumen_linings(sim: &Morphogenesis<2>) -> HashMap<usize, (usize, usize)> {
        let mut any: Vec<(usize, usize)> = Vec::new();
        let mut apical: Vec<(usize, usize)> = Vec::new();
        for &q in &sim.interface.list {
            let q = q as usize;
            let a = sim.sites[q] as usize;
            if a == 0 || sim.bodies[a].kind != Kind::Cell {
                continue;
            }
            let x = sim.coord(q);
            let up = sim.is_apical(a, &x);
            for &o in &sim.faces {
                let n = sim.sites[Morphogenesis::<2>::step(q, o)] as usize;
                if n != a && sim.bodies[n].kind == Kind::Lumen {
                    any.push((n, a));
                    if up {
                        apical.push((n, a));
                    }
                }
            }
        }
        for v in [&mut any, &mut apical] {
            v.sort_unstable();
            v.dedup();
        }
        let mut out: HashMap<usize, (usize, usize)> = HashMap::new();
        for (l, _) in any {
            out.entry(l).or_default().0 += 1;
        }
        for (l, _) in apical {
            out.entry(l).or_default().1 += 1;
        }
        out
    }

    /// With `pump_apical_only`, a lumen leaks and pumps through the cells
    /// whose apical faces touch it, not through every cell that touches it.
    #[test]
    fn pump_apical_only_counts_apical_linings() {
        let mut found_side_contact = false;
        for apical_only in [0.0, 1.0] {
            let p = Params {
                pump_area: 25.0,
                pump_area_rate: 0.5,
                pump_apical_only: apical_only,
                ..quick()
            };
            let mut sim =
                Morphogenesis::<2>::new([120, 120], 1, TissueModel::single(p.clone())).unwrap();
            sim.run(RunLimits {
                max_mcs: 4000,
                max_cells: 12,
                tail_mcs: 500,
                sample_every: 0,
            });
            // Turn one lining cell away from the lumen, so that it touches
            // the lumen off its apical faces.
            let (lumen, cell) = sim
                .interface
                .list
                .iter()
                .map(|&q| q as usize)
                .find_map(|q| {
                    let a = sim.sites[q] as usize;
                    (a != 0 && sim.bodies[a].kind == Kind::Cell)
                        .then(|| {
                            sim.faces.iter().find_map(|&o| {
                                let n = sim.sites[Morphogenesis::<2>::step(q, o)] as usize;
                                (sim.bodies[n].kind == Kind::Lumen).then_some((n, a))
                            })
                        })
                        .flatten()
                })
                .expect("a lining cell");
            let c = sim.bodies[cell].centroid();
            let l = sim.bodies[lumen].centroid();
            sim.bodies[cell].polarity = std::array::from_fn(|d| c[d] - l[d]);
            let counts = lumen_linings(&sim);
            sim.survey();
            assert!(!counts.is_empty(), "no lumen formed");
            for (&lumen, &(any, apical)) in &counts {
                let b = &sim.bodies[lumen];
                let lining = if apical_only > 0.0 { apical } else { any };
                assert!(
                    (b.leak - p.leak_rate * lining as f64).abs() < 1e-9,
                    "leak {} for {lining} lining cells",
                    b.leak
                );
                assert!(b.area_flow <= p.pump_area_rate * lining as f64 + 1e-9);
                found_side_contact |= any > apical;
            }
        }
        assert!(
            found_side_contact,
            "no cell touched a lumen off its apical faces"
        );
    }

    /// Snapshots report each lumen's target, stiffness and pressure.
    #[test]
    fn snapshots_report_lumen_pressure() {
        let p = Params {
            lumen_young_stiffness: 2.0,
            lumen_young_mcs: 1e6,
            ..quick()
        };
        let lambda = p.lambda_lumen;
        let mut sim = Morphogenesis::<2>::new([120, 120], 1, TissueModel::single(p)).unwrap();
        sim.run(RunLimits {
            max_mcs: 4000,
            max_cells: 12,
            tail_mcs: 500,
            sample_every: 0,
        });
        let snap = sim.snapshot();
        let lumens: Vec<_> = snap
            .bodies
            .iter()
            .filter(|b| b.1.kind == Kind::Lumen)
            .collect();
        assert!(!lumens.is_empty());
        for (_, b) in &lumens {
            let expected = 2.0 * lambda * b.stiffness * (b.volume_target - b.volume);
            assert!((b.pressure - expected).abs() < 1e-12 && b.stiffness > 1.9);
        }
        assert!(snap
            .bodies
            .iter()
            .all(|b| b.1.kind == Kind::Lumen || b.1.pressure == 0.0));
    }

    /// Young lumens: the energy stays exact while stiffness changes with
    /// age, and old lumens end at `lambda_lumen`.
    #[test]
    fn young_lumens_relax_to_the_lumen_stiffness() {
        let p = Params {
            lumen_young_stiffness: 3.0,
            lumen_young_mcs: 400.0,
            ..quick()
        };
        assert_consistent([120, 120], p.clone(), 4000);
        let mut sim = Morphogenesis::<2>::new([120, 120], 1, TissueModel::single(p)).unwrap();
        sim.run(RunLimits {
            max_mcs: 4000,
            max_cells: 12,
            tail_mcs: 1000,
            sample_every: 0,
        });
        let lumens: Vec<_> = sim
            .bodies
            .iter()
            .filter(|b| b.alive && b.kind == Kind::Lumen)
            .collect();
        assert!(!lumens.is_empty());
        for b in lumens {
            let expected = 3.0 - 2.0 * (b.lumen_age / 400.0).min(1.0);
            assert!((b.stiffness - expected).abs() < 1e-12, "{b:?}");
        }
    }

    /// Requiring apical faces of more cells at a site opens fewer lumens.
    #[test]
    fn nucleation_min_cells_opens_fewer_lumens() {
        let p = Params {
            nucleation_rate: 0.01,
            cycle_mcs: 300.0,
            ..Params::default()
        };
        let opened = |min: f64| -> usize {
            (1..4)
                .map(|s| {
                    let q = Params {
                        nucleation_min_cells: min,
                        ..p.clone()
                    };
                    lumen_census(q, s).0
                })
                .sum()
        };
        let (any, two, three, four) = (opened(0.0), opened(2.0), opened(3.0), opened(4.0));
        assert_eq!(any, two);
        assert!(2 * three < any && 2 * four < any, "{any} {three} {four}");
    }

    #[test]
    fn local_nucleation_opens_more_lumens() {
        let p = Params {
            nucleation_rate: 0.01,
            cycle_mcs: 300.0,
            ..Params::default()
        };
        let exclusive: usize = (1..4).map(|s| lumen_census(p.clone(), s).0).sum();
        let local: usize = (1..4)
            .map(|s| {
                lumen_census(
                    Params {
                        nucleation_reach: 4.0,
                        ..p.clone()
                    },
                    s,
                )
                .0
            })
            .sum();
        assert!(local > exclusive, "{local} vs {exclusive}");
    }

    /// With the area pump, lining cells stop inflating the lumen near
    /// `pump_area` apical faces each, and a larger set point gives more.
    #[test]
    fn the_area_pump_stops_near_its_set_point() {
        let at = |area: f64| {
            let p = Params {
                pump_area: area,
                pump_rate: 2.0,
                leak_rate: 0.0,
                ..Params::default()
            };
            (1..4).map(|s| lumen_census(p.clone(), s).1).sum::<f64>() / 3.0
        };
        let (small, large) = (at(6.0), at(12.0));
        eprintln!("apical faces per lining cell: set 6 -> {small:.1}, set 12 -> {large:.1}");
        assert!(large > small * 1.4, "{small} vs {large}");
        assert!(
            (small - 6.0).abs() < 3.0 && (large - 12.0).abs() < 5.0,
            "{small} {large}"
        );
    }

    /// Lumen fusions in a small 2D tissue that opens many lumens.
    fn fusions_with(barrier: f64, seal: bool, seed: u64) -> u64 {
        let p = Params {
            nucleation_reach: 3.0,
            nucleation_rate: 0.01,
            cycle_mcs: 300.0,
            pump_area: 25.0,
            pump_rate: 1.0,
            wall_tear_energy: barrier,
            seals_lumens: f64::from(u8::from(seal)),
            ..Params::default()
        };
        let mut sim = Morphogenesis::<2>::new([200, 200], seed, TissueModel::single(p)).unwrap();
        let log = sim
            .run(RunLimits {
                max_mcs: 20_000,
                max_cells: 60,
                tail_mcs: 1500,
                sample_every: 0,
            })
            .merges;
        assert_eq!(log.len() as u64, sim.fusions);
        assert!(log
            .iter()
            .all(|m| m.kept != m.absorbed && m.absorbed_volume > 0.0));
        assert!(log.windows(2).all(|w| w[0].mcs <= w[1].mcs));
        sim.fusions
    }

    /// The barrier makes tearing rarer the higher it is, and a high barrier
    /// behaves like the seal. Some lumens still meet with the seal on: a new
    /// lumen opens as a patch that can reach just past `nucleation_reach`.
    #[test]
    fn a_wall_tear_barrier_makes_fusions_rarer() {
        let mean =
            |b: f64, seal: bool| (1..4).map(|s| fusions_with(b, seal, s)).sum::<u64>() as f64 / 3.0;
        let (free, low, high, sealed) = (
            mean(0.0, false),
            mean(8.0, false),
            mean(30.0, false),
            mean(0.0, true),
        );
        assert!(free > 1.15 * low && low > 2.5 * high, "{free} {low} {high}");
        assert!(
            high < 1.6 * sealed + 10.0,
            "barrier 30: {high}, seal: {sealed}"
        );
    }

    #[test]
    fn the_tear_barrier_applies_only_to_joining_moves() {
        let mut m = TissueModel::single(Params {
            wall_tear_energy: 7.0,
            ..Params::default()
        });
        m.types[0].seals_lumens = 0.0;
        let mut sim = Morphogenesis::<2>::new([30, 30], 1, m).unwrap();
        let strides = sim.strides;
        let flat = |x: usize, y: usize| (x + PAD) * strides[0] + (y + PAD) * strides[1];
        // Two lumens with one cell between them: lumen | cell | lumen.
        let (l1, cell, l2) = (sim.bodies.len(), sim.bodies.len() + 1, sim.bodies.len() + 2);
        sim.bodies.push(Body::new(Kind::Lumen));
        sim.bodies.push(Body::new(Kind::Cell));
        sim.bodies.push(Body::new(Kind::Lumen));
        for y in 10..20 {
            for x in 5..10 {
                sim.put(flat(x, y), l1);
            }
            for x in 10..12 {
                sim.put(flat(x, y), cell);
            }
            for x in 12..17 {
                sim.put(flat(x, y), l2);
            }
        }
        // Taking (10, 15) only touches lumen 1 and the cell: no barrier.
        assert_eq!(sim.tear_barrier(flat(10, 15), cell, l1), 0.0);
        // Taking (11, 15) would make lumen 1 touch lumen 2.
        assert_eq!(sim.tear_barrier(flat(11, 15), cell, l1), 7.0);
        // A cell gaining the site pays nothing.
        assert_eq!(sim.tear_barrier(flat(11, 15), cell, cell), 0.0);
        // A dying wall cell gives no barrier.
        sim.bodies[cell].dying = true;
        assert_eq!(sim.tear_barrier(flat(11, 15), cell, l1), 0.0);
    }

    #[test]
    fn same_seed_same_trajectory() {
        let run = || {
            let p = Params {
                nucleus_fraction: 0.2,
                polarity_coupling: 0.01,
                ..quick()
            };
            Morphogenesis::<2>::new([140, 140], 9, TissueModel::single(p))
                .unwrap()
                .run(LIMITS)
        };
        assert_eq!(run().snapshots[0].labels, run().snapshots[0].labels);
    }

    #[test]
    fn box_size_does_not_change_the_cost() {
        let attempts = |n: usize| {
            let mut s = Morphogenesis::<2>::new([n, n], 1, TissueModel::default()).unwrap();
            s.run(RunLimits {
                max_mcs: 500,
                ..LIMITS
            })
            .attempts as f64
        };
        let ratio = attempts(400) / attempts(100);
        assert!((0.9..1.1).contains(&ratio), "{ratio}");
    }

    #[test]
    fn a_lumen_needs_the_pump() {
        let lumen = |pump: f64| {
            let p = Params {
                pump_pressure: pump,
                pump_pressure_mature: pump,
                cycle_mcs: 3000.0,
                ..Params::default()
            };
            let mut s = Morphogenesis::<2>::new([200, 200], 2, TissueModel::single(p)).unwrap();
            let out = s.run(RunLimits {
                max_mcs: 14000,
                max_cells: 10,
                tail_mcs: 1000,
                sample_every: 0,
            });
            let last = out.snapshots.last().unwrap();
            last.bodies
                .iter()
                .filter(|(_, b)| b.kind == Kind::Lumen)
                .map(|(_, b)| b.volume)
                .sum::<f64>()
        };
        assert!(lumen(0.7) > 500.0);
        assert!(lumen(0.0) < 60.0);
    }

    #[test]
    fn flat_interfaces_cost_the_same_in_every_direction() {
        for (wide, limit) in [(Stencil::Wide, 0.04), (Stencil::Unit, 0.10)] {
            let s = contact_stencil::<3>(wide);
            let cost = |n: [f64; 3]| {
                let m = norm(&n);
                s.iter()
                    .map(|(o, w)| {
                        w * (0..3).map(|d| o[d] as f64 * n[d] / m).sum::<f64>().abs() / 2.0
                    })
                    .sum::<f64>()
            };
            let c = [
                cost([1., 0., 0.]),
                cost([1., 1., 0.]),
                cost([1., 1., 1.]),
                cost([2., 1., 0.]),
            ];
            let (lo, hi) = c
                .iter()
                .fold((f64::MAX, 0f64), |(l, h), &v| (l.min(v), h.max(v)));
            assert!((hi - lo) / CONTACT_NORM < limit, "{c:?}");
        }
    }

    /// With `J` scaled by `reference_scale`, every pair of the reference
    /// stencil costs exactly `J`, as in `cpm.CPM` and CompuCell3D.
    #[test]
    fn reference_stencil_prices_each_pair_at_j() {
        let s3 = contact_stencil::<3>(Stencil::Reference);
        assert_eq!(s3.len(), 18);
        let k3 = Stencil::reference_scale::<3>();
        assert!((k3 - (6.0 + 12.0 * 2f64.sqrt()) / 4.0 / CONTACT_NORM).abs() < 1e-12);
        assert!(s3.iter().all(|(_, w)| (w * k3 - 1.0).abs() < 1e-12));
        let s2 = contact_stencil::<2>(Stencil::Reference);
        assert_eq!(s2.len(), 8);
        let k2 = Stencil::reference_scale::<2>();
        assert!(s2.iter().all(|(_, w)| (w * k2 - 1.0).abs() < 1e-12));
    }

    fn two_types() -> TissueModel {
        let still = Params {
            cycle_mcs: 1e9,
            pump_pressure: 0.0,
            nucleation_rate: 0.0,
            ..Params::default()
        };
        TissueModel::new(vec![("a".into(), still.clone()), ("b".into(), still)])
    }

    #[test]
    fn energies_match_a_full_rescan_with_two_types() {
        let mut m = two_types();
        for t in &mut m.types {
            t.apical_cos = -1.0;
            t.junction_strength = 0.05;
        }
        m.types[1].lambda_volume = 0.1;
        m.types[1].j_cell_matrix = 2.0;
        m.set_adhesion(0, 1, 5.0);
        m.founders = (0..14).map(|i| i % 2).collect();
        let mut sim = Morphogenesis::<2>::new([160, 160], 4, m).unwrap();
        sim.run(RunLimits {
            max_mcs: 400,
            max_cells: 99,
            tail_mcs: 0,
            sample_every: 0,
        });
        for _ in 0..200 {
            let q = sim.interface.list[sim.rng.gen_range(0..sim.interface.list.len())] as usize;
            let s = Morphogenesis::<2>::step(q, sim.faces[sim.rng.gen_range(0..4)]);
            let (a, b) = (sim.sites[q] as usize, sim.sites[s] as usize);
            if a != b {
                let x = sim.coord(q);
                let before = sim.energy();
                let (e, da, db) = sim.delta(q, &x, a, b);
                sim.commit(q, &x, a, b, da, db);
                assert!((sim.energy() - before - e).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn unlike_types_that_dislike_each_other_sort() {
        let like = |cross: f64| {
            let mut m = two_types();
            m.set_adhesion(0, 1, cross);
            m.founders = (0..40).map(|i| i % 2).collect();
            let mut sim = Morphogenesis::<2>::new([220, 220], 4, m).unwrap();
            let out = sim.run(RunLimits {
                max_mcs: 6000,
                max_cells: 40,
                tail_mcs: 6000,
                sample_every: 0,
            });
            let last = out.snapshots.last().unwrap();
            let types = last
                .bodies
                .iter()
                .map(|(i, b)| (*i, b.type_index))
                .collect();
            let s = summary::summarise(&last.labels, last.shape, &[], &types, 2).unwrap();
            let n = summary::NAMES.len();
            s[n + 2] + s[n + 3]
        };
        assert!(like(4.0) > like(1.6) + 0.2);
    }

    #[test]
    fn act_makes_a_cell_travel() {
        let travelled = |strength: f64| {
            let p = Params {
                lambda_act: strength,
                max_act: 30.0,
                cycle_mcs: 1e9,
                ..Params::default()
            };
            (0..4)
                .map(|seed| {
                    let mut sim =
                        Morphogenesis::<2>::new([300, 300], seed, TissueModel::single(p.clone()))
                            .unwrap();
                    let from = sim.bodies[1].centroid();
                    sim.run(RunLimits {
                        max_mcs: 1500,
                        max_cells: 2,
                        tail_mcs: 0,
                        sample_every: 0,
                    });
                    let to = sim.bodies[1].centroid();
                    norm::<2>(&std::array::from_fn(|d| to[d] - from[d]))
                })
                .sum::<f64>()
        };
        assert!(travelled(60.0) > 3.0 * travelled(0.0));
    }

    /// The interface proposal and the whole-box one sample the same chain.
    #[test]
    fn both_proposals_agree() {
        let run = |uniform: f64, seed: u64| {
            let p = Params {
                uniform_proposal: uniform,
                cycle_mcs: 600.0,
                ..Params::default()
            };
            let mut sim = Morphogenesis::<2>::new([90, 90], seed, TissueModel::single(p)).unwrap();
            sim.run(RunLimits {
                max_mcs: 1500,
                max_cells: 4,
                tail_mcs: 300,
                sample_every: 0,
            });
            let cells = || {
                sim.bodies
                    .iter()
                    .filter(|b| b.alive && b.kind == Kind::Cell)
            };
            [
                cells().map(|b| b.interface).sum::<f64>() / cells().count() as f64,
                cells().map(|b| b.volume - b.volume_target).sum::<f64>() / cells().count() as f64,
            ]
        };
        let sample = |u: f64| {
            (0..40)
                .map(|s| run(u, s + 100 * u as u64))
                .collect::<Vec<_>>()
        };
        let (a, b) = (sample(0.0), sample(1.0));
        for k in 0..2 {
            let stat = |v: &[[f64; 2]]| {
                let m = v.iter().map(|x| x[k]).sum::<f64>() / v.len() as f64;
                let var = v.iter().map(|x| (x[k] - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
                (m, var / v.len() as f64)
            };
            let ((ma, va), (mb, vb)) = (stat(&a), stat(&b));
            assert!(
                (ma - mb).abs() < 4.0 * (va + vb).sqrt(),
                "{k}: {ma} vs {mb}"
            );
        }
    }

    fn attacked(kill_rate: f64) -> Outcome<2> {
        attacked_by(Params {
            kill_rate,
            ..Params::default()
        })
    }

    fn attacked_by(traits: Params) -> Outcome<2> {
        let killer = Params {
            target_volume: 120.0,
            divides: traits.antigen_driven,
            lambda_act: 60.0,
            max_act: 30.0,
            vulnerability: 0.0,
            apical_cos: -1.0,
            pump_rate: 0.0,
            leak_rate: 0.0,
            nucleation_rate: 0.0,
            ..traits
        };
        let body = Params {
            cycle_mcs: 800.0,
            ..Params::default()
        };
        let mut m = TissueModel::new(vec![("body".into(), body), ("killer".into(), killer)]);
        m.set_adhesion(0, 1, 0.5);
        m.recruits = vec![Recruits {
            type_index: 1,
            count: 6,
            after_mcs: 100,
        }];
        Morphogenesis::<2>::new([200, 200], 5, m)
            .unwrap()
            .run(RunLimits {
                max_mcs: 9000,
                max_cells: 12,
                tail_mcs: 2500,
                sample_every: 0,
            })
    }

    #[test]
    fn recruits_arrive_and_kill_only_when_armed() {
        let (armed, unarmed) = (attacked(2e-3), attacked(0.0));
        let deaths = |o: &Outcome<2>| o.history.last().unwrap().deaths.clone();
        assert_eq!(deaths(&unarmed), vec![0, 0]);
        assert_eq!(unarmed.history.last().unwrap().cells, 18);
        assert!(
            deaths(&armed)[0] > 0 && deaths(&armed)[1] == 0,
            "{:?}",
            deaths(&armed)
        );
    }

    #[test]
    fn sealed_walls_keep_lumens_apart() {
        let lumens = |seals_lumens: f64| {
            let mut m = TissueModel::single(Params {
                target_volume: 450.0,
                lambda_volume: 0.06,
                lambda_interface: 6e-4,
                interface_excess: 1.12,
                interface_excess_mature: 1.12,
                j_cell_cell: 1.2,
                j_cell_cell_mature: 1.2,
                j_cell_matrix: 1.15,
                j_cell_matrix_mature: 1.15,
                j_apical_matrix: 3.0,
                j_apical_lumen: 0.5,
                j_apical_lumen_mature: 0.5,
                j_basolateral_lumen: 3.0,
                j_lumen_matrix: 15.0,
                lambda_lumen: 0.01,
                pump_pressure: 1.4,
                pump_pressure_mature: 1.4,
                nucleation_rate: 5e-4,
                lumen_seed_volume: 70.0,
                matrix_elasticity: 1e-6,
                cycle_mcs: 800.0,
                midbody_polarity: 0.8,
                polarity_decay: 0.0015,
                seals_lumens,
                ..Params::default()
            });
            m.founders = vec![0; 4];
            m.founder_spacing = 2.0;
            let mut sim = Morphogenesis::<3>::new([110; 3], 31, m).unwrap();
            sim.run(RunLimits {
                max_mcs: 8000,
                max_cells: 60,
                tail_mcs: 500,
                sample_every: 0,
            });
            let open = |b: &&Body<3>| b.alive && b.kind == Kind::Lumen && b.volume > 250.0;
            sim.bodies.iter().filter(open).count()
        };
        let (sealed, torn) = (lumens(1.0), lumens(0.0));
        assert!(sealed >= 2 && torn < sealed, "{sealed} vs {torn}");
    }

    #[test]
    fn tired_killers_stop() {
        let spent = |capacity: f64| {
            let o = attacked_by(Params {
                kill_rate: 2e-3,
                kill_capacity: capacity,
                ..Params::default()
            });
            let last = o.snapshots.last().unwrap();
            let dealt = last.bodies.iter().map(|b| b.1.dealt).fold(0.0, f64::max);
            (dealt, *o.history.last().unwrap().deaths.first().unwrap())
        };
        let ((dealt, tired), (_, fresh)) = (spent(0.5), spent(0.0));
        assert!(dealt <= 0.5 + 1e-3, "{dealt}");
        assert!(tired < fresh, "{tired} vs {fresh}");
    }

    #[test]
    fn killers_multiply_only_on_contact_and_can_die() {
        let killers = |touch: bool, death_rate: f64| {
            let o = attacked_by(Params {
                kill_rate: if touch { 1e-5 } else { 0.0 },
                antigen_driven: 1.0,
                divides: 1.0,
                cycle_mcs: 500.0,
                death_rate,
                ..Params::default()
            });
            o.history.last().unwrap().living[1]
        };
        assert_eq!(killers(false, 0.0), 6);
        assert!(killers(true, 0.0) > 6);
        assert_eq!(killers(false, 0.02), 0);
    }

    #[test]
    fn chemotaxis_climbs_towards_the_source() {
        let distance = |chemotaxis: f64| {
            let source = Params {
                secretion: 1.0,
                divides: 0.0,
                ..Params::default()
            };
            let seeker = Params {
                chemotaxis,
                divides: 0.0,
                ..Params::default()
            };
            let mut m =
                TissueModel::new(vec![("source".into(), source), ("seeker".into(), seeker)]);
            m.founders = vec![0, 1];
            m.set_adhesion(0, 1, 1.6);
            (0..4)
                .map(|seed| {
                    let mut sim = Morphogenesis::<2>::new([160, 160], seed, m.clone()).unwrap();
                    // Pull the two apart before letting them go.
                    let from = sim.bodies[2].centroid();
                    let sites = sim.flood(sim.bodies[2].anchor, 2);
                    let sign = if from[1] > sim.bodies[1].centroid()[1] {
                        1
                    } else {
                        -1
                    };
                    sites.iter().for_each(|&q| sim.put(q, 0));
                    for q in &sites {
                        sim.put((*q as isize + sign * 30) as usize, 2);
                    }
                    sim.bodies[2].anchor = (sites[0] as isize + sign * 30) as usize;
                    sim.run(RunLimits {
                        max_mcs: 1500,
                        max_cells: 2,
                        tail_mcs: 1500,
                        sample_every: 0,
                    });
                    let (a, b) = (sim.bodies[1].centroid(), sim.bodies[2].centroid());
                    norm::<2>(&std::array::from_fn(|d| a[d] - b[d]))
                })
                .sum::<f64>()
                / 4.0
        };
        // A strength at which cells keep their volume. Stronger pulls make
        // the seeker spread over the field.
        let (pulled, idle) = (distance(3.0), distance(0.0));
        assert!(pulled < 15.0 && idle > 30.0, "{pulled} vs {idle}");
    }

    // ---- networks, fields and per-cell multipliers ------------------------

    fn boolean(bnd: &str, cfg: &str) -> network::Kind {
        network::Kind::Boolean(network::BoolNet::parse(bnd, cfg).unwrap())
    }

    fn net(
        kind: network::Kind,
        inputs: Vec<network::Input>,
        outputs: Vec<network::Output>,
    ) -> network::Network {
        network::Network {
            name: "n".into(),
            kind,
            time_per_mcs: 0.01,
            inputs,
            outputs,
        }
    }

    fn output(source: usize, target: network::Target, on: f64, off: f64) -> network::Output {
        network::Output {
            source,
            threshold: 0.0,
            target,
            on,
            off,
        }
    }

    fn cells_at_end<const D: usize>(o: &Outcome<D>) -> Vec<Body<D>> {
        o.snapshots
            .last()
            .unwrap()
            .bodies
            .iter()
            .filter(|(_, b)| b.kind == Kind::Cell)
            .map(|(_, b)| b.clone())
            .collect()
    }

    #[test]
    fn a_network_can_stop_growth() {
        let grown = |stop: bool| {
            let mut m = TissueModel::single(Params {
                cycle_mcs: 400.0,
                ..Params::default()
            });
            if stop {
                let quiet = boolean(
                    "Node Quiet { rate_up = 0; rate_down = 0; }",
                    "Quiet.istate = 1;",
                );
                m.attach(
                    net(
                        quiet,
                        vec![],
                        vec![output(0, network::Target::Growth, 0.0, 1.0)],
                    ),
                    &[0],
                );
            }
            let o = Morphogenesis::<2>::new([120, 120], 1, m)
                .unwrap()
                .run(RunLimits {
                    max_mcs: 3000,
                    max_cells: 8,
                    tail_mcs: 0,
                    sample_every: 0,
                });
            cells_at_end(&o).len()
        };
        assert!(grown(false) >= 4);
        assert_eq!(grown(true), 1);
    }

    #[test]
    fn a_network_can_switch_type() {
        let still = Params {
            divides: 0.0,
            ..Params::default()
        };
        let mut m = TissueModel::new(vec![("a".into(), still.clone()), ("b".into(), still)]);
        let switch = boolean("Node S { rate_up = 1; rate_down = 0; }", "S.istate = 0;");
        m.attach(
            net(
                switch,
                vec![],
                vec![output(0, network::Target::Become(1), 1.0, 1.0)],
            ),
            &[0, 1],
        );
        let o = Morphogenesis::<2>::new([100, 100], 2, m)
            .unwrap()
            .run(RunLimits {
                max_mcs: 1500,
                max_cells: 1,
                tail_mcs: 1500,
                sample_every: 0,
            });
        let cells = cells_at_end(&o);
        assert_eq!(cells.len(), 1);
        // Mean waiting time is 1 network time unit = 100 MCS.
        assert_eq!(cells[0].type_index, 1);
        assert_eq!(cells[0].bits, 1);
    }

    #[test]
    fn daughters_inherit_network_state() {
        for seed in 0..6 {
            let mut m = TissueModel::single(Params {
                cycle_mcs: 400.0,
                ..Params::default()
            });
            let coin = boolean(
                "Node C { rate_up = 0; rate_down = 0; }",
                "[C].istate = 0.5 [1], 0.5 [0];",
            );
            m.attach(net(coin, vec![], vec![]), &[0]);
            let o = Morphogenesis::<2>::new([120, 120], seed, m)
                .unwrap()
                .run(RunLimits {
                    max_mcs: 3000,
                    max_cells: 6,
                    tail_mcs: 0,
                    sample_every: 0,
                });
            let bits: Vec<u64> = cells_at_end(&o).iter().map(|b| b.bits).collect();
            assert!(bits.len() >= 4);
            assert!(bits.iter().all(|&b| b == bits[0]), "seed {seed}: {bits:?}");
        }
    }

    #[test]
    fn cells_read_fields_through_inputs() {
        let end_type = |level: f64| {
            let still = Params {
                divides: 0.0,
                ..Params::default()
            };
            let mut m = TissueModel::new(vec![("a".into(), still.clone()), ("b".into(), still)]);
            m.fields.push(field::Field {
                name: "f".into(),
                diffusion: 1.0,
                decay: 0.0,
                boundary: level,
                coarse: 2,
                margin: 4,
                tolerance: 1e-6,
                max_sweeps: 200,
                secretion: vec![0.0, 0.0],
                uptake: vec![0.0, 0.0],
                chemotaxis: vec![0.0, 0.0],
                half: 1.0,
            });
            let sense = boolean(
                "Node High { rate_up = 0; rate_down = 0; }",
                "High.istate = 0;",
            );
            m.attach(
                net(
                    sense,
                    vec![network::Input {
                        observable: network::Observable::Field(0),
                        sink: network::Sink::Node {
                            index: 0,
                            threshold: 0.5,
                        },
                    }],
                    vec![output(0, network::Target::Become(1), 1.0, 1.0)],
                ),
                &[0],
            );
            let o = Morphogenesis::<2>::new([100, 100], 3, m)
                .unwrap()
                .run(RunLimits {
                    max_mcs: 50,
                    max_cells: 1,
                    tail_mcs: 50,
                    sample_every: 0,
                });
            cells_at_end(&o)[0].type_index
        };
        assert_eq!(end_type(1.0), 1);
        assert_eq!(end_type(0.0), 0);
    }

    /// dx/dt = c with c read from a field at 2: x reaches 3 at network time
    /// 1.5, which is MCS 150 at 0.01 per MCS; the cell then starts dying.
    #[test]
    fn an_ode_network_times_a_death() {
        let dying_at = |mcs: u64| {
            let mut m = TissueModel::single(Params {
                divides: 0.0,
                ..Params::default()
            });
            m.fields.push(field::Field {
                name: "f".into(),
                diffusion: 1.0,
                decay: 0.0,
                boundary: 2.0,
                coarse: 2,
                margin: 4,
                tolerance: 1e-9,
                max_sweeps: 200,
                secretion: vec![0.0],
                uptake: vec![0.0],
                chemotaxis: vec![0.0],
                half: 1.0,
            });
            let ode =
                network::OdeNet::new(&[("x".into(), 0.0, "c".into())], &[("c".into(), 0.0)], 0.01)
                    .unwrap();
            m.attach(
                network::Network {
                    name: "timer".into(),
                    kind: network::Kind::Ode(ode),
                    time_per_mcs: 0.01,
                    inputs: vec![network::Input {
                        observable: network::Observable::Field(0),
                        sink: network::Sink::Var {
                            index: 0,
                            scale: 1.0,
                        },
                    }],
                    outputs: vec![network::Output {
                        source: 0,
                        threshold: 3.0,
                        target: network::Target::Die,
                        on: 1.0,
                        off: 1.0,
                    }],
                },
                &[0],
            );
            let mut sim = Morphogenesis::<2>::new([100, 100], 4, m).unwrap();
            sim.run(RunLimits {
                max_mcs: mcs,
                max_cells: 1,
                tail_mcs: mcs,
                sample_every: 0,
            });
            (sim.bodies[1].dying, sim.bodies[1].species[0])
        };
        let (before, x_before) = dying_at(140);
        let (after, _) = dying_at(160);
        assert!(!before && after, "x = {x_before} at MCS 140");
        assert!((x_before - 2.8).abs() < 1e-6, "{x_before}");
    }

    #[test]
    fn contact_multipliers_keep_energies_consistent() {
        let p = Params {
            apical_cos: -1.0,
            cycle_mcs: 500.0,
            ..Params::default()
        };
        let mut sim = Morphogenesis::<2>::new([120, 120], 5, TissueModel::single(p)).unwrap();
        sim.run(RunLimits {
            max_mcs: 2500,
            max_cells: 6,
            tail_mcs: 100,
            sample_every: 0,
        });
        sim.set_scale(1, "contact", 1.7).unwrap();
        sim.set_scale(2, "contact", 0.6).unwrap();
        assert!(sim.contact_scaled);
        let mut checked = 0;
        for _ in 0..4000 {
            let q = sim.interface.list[sim.rng.gen_range(0..sim.interface.list.len())] as usize;
            let s = Morphogenesis::<2>::step(q, sim.faces[sim.rng.gen_range(0..4)]);
            let (a, b) = (sim.sites[q] as usize, sim.sites[s] as usize);
            if a == b || sim.bodies[a].volume < 3.0 {
                continue;
            }
            let x = sim.coord(q);
            let before = sim.energy();
            let (e, da, db) = sim.delta(q, &x, a, b);
            sim.commit(q, &x, a, b, da, db);
            let after = sim.energy();
            assert!((after - before - e).abs() < 1e-6 * before.abs().max(1.0));
            checked += 1;
            if checked == 40 {
                break;
            }
        }
        assert_eq!(checked, 40);
        sim.set_scale(1, "contact", 1.0).unwrap();
        sim.set_scale(2, "contact", 1.0).unwrap();
        assert!(!sim.contact_scaled);
    }

    #[test]
    fn multipliers_can_go_to_zero_and_back() {
        let mut sim = Morphogenesis::<2>::new([60, 60], 1, TissueModel::default()).unwrap();
        for name in ["growth", "pump", "contact", "migration", "secretion:2"] {
            sim.set_scale(1, name, 0.0).unwrap();
            sim.set_scale(1, name, 0.7).unwrap();
        }
        let s = &sim.bodies[1].scale;
        assert_eq!(
            (s.growth, s.pump, s.contact, s.migration),
            (0.7, 0.7, 0.7, 0.7)
        );
        assert_eq!(s.secretion, [1.0, 1.0, 0.7]);
        assert_eq!(sim.bodies[1].base, sim.bodies[1].scale);
        assert!(sim.set_scale(1, "speed", 1.0).is_err());
        assert!(sim.set_scale(1, "growth", f64::NAN).is_err());
        assert!(sim.set_scale(9, "growth", 1.0).is_err());
    }

    #[test]
    fn chemotaxis_climbs_a_secreted_field() {
        let distance = |chemotaxis: f64| {
            let source = Params {
                divides: 0.0,
                ..Params::default()
            };
            let seeker = Params {
                divides: 0.0,
                ..Params::default()
            };
            let mut m =
                TissueModel::new(vec![("source".into(), source), ("seeker".into(), seeker)]);
            m.founders = vec![0, 1];
            m.set_adhesion(0, 1, 1.6);
            m.fields.push(field::Field {
                name: "attractant".into(),
                diffusion: 4.0,
                decay: 0.01,
                boundary: 0.0,
                coarse: 2,
                margin: 20,
                tolerance: 1e-6,
                max_sweeps: 300,
                secretion: vec![1.0, 0.0],
                uptake: vec![0.0, 0.0],
                chemotaxis: vec![0.0, chemotaxis],
                half: 0.01,
            });
            (0..4)
                .map(|seed| {
                    let mut sim = Morphogenesis::<2>::new([160, 160], seed, m.clone()).unwrap();
                    let from = sim.bodies[2].centroid();
                    let sites = sim.flood(sim.bodies[2].anchor, 2);
                    let sign = if from[1] > sim.bodies[1].centroid()[1] {
                        1
                    } else {
                        -1
                    };
                    sites.iter().for_each(|&q| sim.put(q, 0));
                    for q in &sites {
                        sim.put((*q as isize + sign * 30) as usize, 2);
                    }
                    sim.bodies[2].anchor = (sites[0] as isize + sign * 30) as usize;
                    sim.run(RunLimits {
                        max_mcs: 1500,
                        max_cells: 2,
                        tail_mcs: 1500,
                        sample_every: 0,
                    });
                    let (a, b) = (sim.bodies[1].centroid(), sim.bodies[2].centroid());
                    norm::<2>(&std::array::from_fn(|d| a[d] - b[d]))
                })
                .sum::<f64>()
                / 4.0
        };
        let (pulled, idle) = (distance(20.0), distance(0.0));
        assert!(pulled < 25.0 && idle > 35.0, "{pulled} vs {idle}");
    }

    /// Split one loaded cell with a given axis and report
    /// (target, daughter volume, both balls).
    fn split_shape(keep: impl Fn(i64, i64, i64) -> bool, axis: [f64; 3]) -> (usize, f64, bool) {
        let n = 40usize;
        let mut sim =
            Morphogenesis::<3>::new([n; 3], 1, TissueModel::single(Params::default())).unwrap();
        let mut labels = vec![0u32; n * n * n];
        for x in 0..n {
            for y in 0..n {
                for z in 0..n {
                    if keep(x as i64 - 20, y as i64 - 20, z as i64 - 20) {
                        labels[(x * n + y) * n + z] = 1;
                    }
                }
            }
        }
        sim.load_labels(&labels, &[0]).unwrap();
        let sites = sim.flood(sim.bodies[1].anchor, 1);
        let centre = sim.bodies[1].centroid();
        let target = sites
            .iter()
            .filter(|&&q| {
                let x = sim.coord(q);
                (0..3).map(|d| (x[d] - centre[d]) * axis[d]).sum::<f64>() > 0.0
            })
            .count();
        let child = sim.bodies.len();
        sim.bodies.push(Body::new(Kind::Cell));
        sim.n_cells += 1;
        sim.split(1, child, &sites, &centre, &axis);
        let ball = |id: usize| {
            let part: Vec<usize> = sites
                .iter()
                .copied()
                .filter(|&q| sim.sites[q] as usize == id)
                .collect();
            crate::connectivity::is_ball(&part, &sim.shell, Morphogenesis::<3>::step, |p| {
                sim.simple(p)
            })
        };
        (target, sim.bodies[child].volume, ball(1) && ball(child))
    }

    /// Both daughters are balls and the daughter gets the share the
    /// cleavage plane gives it, also when the plain cut would leave a
    /// daughter in pieces (the horseshoe, cut across its arch).
    #[test]
    fn division_is_balanced_and_keeps_both_daughters_balls() {
        // A thin, curved plate, cut within the sheet.
        let plate = |x: i64, y: i64, z: i64| {
            let r = 15.0;
            let d = ((x * x + y * y) as f64 + (z as f64 + r).powi(2)).sqrt();
            (d - r).abs() < 1.6 && ((x * x + y * y) as f64).sqrt() < 8.0
        };
        let (target, got, balls) = split_shape(plate, [0.6, 0.8, 0.0]);
        assert!(balls);
        assert_eq!(got as usize, target);
        // A horseshoe: the near side of a cut across the arch is two legs.
        let shoe = |x: i64, y: i64, z: i64| {
            let r2 = x * x + y * y;
            (36..=81).contains(&r2) && y >= -3 && (0..3).contains(&z)
        };
        let (target, got, balls) = split_shape(shoe, [0.0, 1.0, 0.0]);
        assert!(balls);
        assert_eq!(got as usize, target);
        // A flat horseshoe one site thick, with a bump on the top of the
        // arch. The bump is the farthest site, but the only site it touches
        // lies inside a one-site sheet and cannot leave it, so a child
        // started there stays at one site; later first sites do better.
        // The full share is out of reach here for any order of single-site
        // moves: the bump can join the child only after the site below it,
        // and that site can leave the mother only after the bump. The best
        // order reaches 28 of 51 sites.
        let flat = |x: i64, y: i64, z: i64| {
            let r2 = x * x + y * y;
            ((36..=81).contains(&r2) && y >= -3 && z == 0) || (x, y, z) == (0, 8, 1)
        };
        let (target, got, balls) = split_shape(flat, [0.0, 0.95, 0.31]);
        assert!(balls);
        assert!(got as usize * 2 >= target, "{got} of {target}");
    }

    #[test]
    fn stepping_in_chunks_is_the_same_run() {
        let model = || {
            let mut m = TissueModel::single(Params {
                cycle_mcs: 600.0,
                ..Params::default()
            });
            m.schedule = vec![Change {
                target: Target::Type(0),
                name: "pump_pressure".into(),
                value: 0.3,
                at: 200.0,
                since: Since::MaxCells,
                ramp: 100.0,
            }];
            m
        };
        let limits = RunLimits {
            max_mcs: 6000,
            max_cells: 8,
            tail_mcs: 700,
            sample_every: 250,
        };
        let whole = Morphogenesis::<2>::new([120, 120], 9, model())
            .unwrap()
            .run(limits);
        let mut sim = Morphogenesis::<2>::new([120, 120], 9, model()).unwrap();
        let mut session = sim.start(limits);
        let mut chunks = 0;
        while !sim.advance(&mut session, 137) {
            chunks += 1;
            let _ = sim.now();
        }
        let stepped = sim.finish(session);
        assert!(chunks > 10);
        assert_eq!(whole.mcs, stepped.mcs);
        assert_eq!(whole.attempts, stepped.attempts);
        assert_eq!(whole.applied_at, stepped.applied_at);
        assert_eq!(whole.history.len(), stepped.history.len());
        assert_eq!(whole.snapshots.len(), stepped.snapshots.len());
        for (a, b) in whole.snapshots.iter().zip(&stepped.snapshots) {
            assert_eq!(a.labels, b.labels);
        }
    }

    #[test]
    fn trouble_is_flagged() {
        let mut m = TissueModel::default();
        m.types[0].shed_mcs = 1.0;
        let run = |grid: usize, mcs: u64| {
            Morphogenesis::<2>::new([grid, grid], 1, TissueModel::default())
                .unwrap()
                .run(RunLimits {
                    max_mcs: mcs,
                    max_cells: 32,
                    tail_mcs: 500,
                    sample_every: 0,
                })
                .flags
        };
        assert_eq!(run(150, 500), vec![Flag::Incomplete { cells: 1 }]);
        assert!(run(40, 12_000).contains(&Flag::TouchedEdge));
    }

    #[test]
    fn unknown_parameters_are_reported() {
        assert!(Params::default()
            .set("nope", 1.0)
            .unwrap_err()
            .contains("unknown parameter"));
    }
}
