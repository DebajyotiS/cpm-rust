//! The canonical `theta` layout of a [`TissueModel`], for inference.
//!
//! In order: shared couplings; each per-type parameter for every type;
//! `J[a][b]` for `a <= b`; `fate[m][d]` for `m != d`; then, for every entry of
//! the schedule, its value, time and ramp (a switch has only its time); then,
//! for every field, its diffusion, decay and boundary value and each type's
//! secretion, uptake and chemotaxis; then, for every network, its time scale,
//! parameters, input thresholds or scales, and output multipliers (`die` and
//! `become` outputs have none); then, for a model with cell domains (any type
//! with `basal_cos > -1`, or any cell-cell domain offset other than 0), the
//! five domain offsets and each type's lateral energies; then, for a model
//! with an area-limited pump (any type with `pump_area > 0`), each type's
//! `pump_area` and `pump_area_rate`; then, for a model with a wall-tear
//! barrier (any type with `wall_tear_energy > 0`), each type's
//! `wall_tear_energy`; then, for a model with contact inhibition (any type
//! with `crit_alpha > 0`), each type's `crit_alpha`, `hill_coef` and
//! `contact_memory_mcs`; then, for a model with young-lumen stiffness
//! (`lumen_young_stiffness != 1`), `lumen_young_stiffness` and
//! `lumen_young_mcs`. Sampler settings, `nucleation_reach`,
//! `nucleation_min_cells`, target volumes, nuclei and the founders are setup,
//! not unknowns, and never appear.

use super::network::{self, Network};
use super::schedule::{Change, Target};
use super::TissueModel;

/// Bumped whenever order, inclusion or encoding changes.
pub const THETA_VERSION: u32 = 4;

const SHARED_THETA: &[&str] = &[
    "lambda_lumen",
    "j_lumen_matrix",
    "matrix_elasticity",
    "breach_leak",
    "attractant_range",
    "attractant_half",
];

/// `j_cell_cell` is absent because it is the diagonal of `J`.
const PER_TYPE: &[&str] = &[
    "lambda_volume",
    "lambda_interface",
    "size_noise",
    "j_cell_matrix",
    "j_apical_matrix",
    "j_apical_lumen",
    "j_basolateral_lumen",
    "pump_pressure",
    "pump_rate",
    "leak_rate",
    "nucleation_rate",
    "cycle_mcs",
    "cycle_noise",
    "division_noise",
    "midbody_polarity",
    "polarity_rate",
    "polarity_decay",
    "polarity_noise",
    "polarity_coupling",
    "mature_delay",
    "mature_mcs",
    "interface_excess_mature",
    "j_cell_cell_mature",
    "j_cell_matrix_mature",
    "j_apical_lumen_mature",
    "pump_pressure_mature",
    "junction_strength",
    "junction_break",
    "lambda_act",
    "max_act",
    "kill_rate",
    "kill_faces",
    "kill_capacity",
    "death_rate",
    "chemotaxis",
    "secretion",
    "alarm",
    "vulnerability",
    "repair_rate",
    "shed_mcs",
];

/// Present only for a model with cell domains; see [`has_domains`].
const DOMAIN_SHARED: &[&str] = &[
    "j_apical_apical",
    "j_apical_lateral",
    "j_apical_basal",
    "j_lateral_basal",
    "j_basal_basal",
];
const DOMAIN_PER_TYPE: &[&str] = &["j_lateral_matrix", "j_lateral_lumen"];

/// Whether the model uses lateral faces or cell-cell domain offsets.
pub fn has_domains(model: &TissueModel) -> bool {
    model.types.iter().any(|t| t.basal_cos > -1.0)
        || DOMAIN_SHARED
            .iter()
            .any(|p| model.shared().get(p).expect("listed name") != 0.0)
}

/// Whether any type has a wall-tear barrier.
pub fn has_tear_barrier(model: &TissueModel) -> bool {
    model.types.iter().any(|t| t.wall_tear_energy > 0.0)
}

const AREA_PUMP: &[&str] = &["pump_area", "pump_area_rate"];
const CONTACT_INHIBITION: &[&str] = &["crit_alpha", "hill_coef", "contact_memory_mcs"];
const YOUNG_LUMEN: &[&str] = &["lumen_young_stiffness", "lumen_young_mcs"];

/// Whether any type has contact inhibition.
pub fn has_contact_inhibition(model: &TissueModel) -> bool {
    model.types.iter().any(|t| t.crit_alpha > 0.0)
}

/// Whether new lumens have their own stiffness.
pub fn has_young_lumens(model: &TissueModel) -> bool {
    model.shared().lumen_young_stiffness != 1.0
}

/// Whether any type pumps to a set apical area.
pub fn has_area_pump(model: &TissueModel) -> bool {
    model.types.iter().any(|t| t.pump_area > 0.0)
}

fn pairs(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |a| (a..n).map(move |b| (a, b)))
}

fn switches(n: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..n).flat_map(move |m| (0..n).filter(move |&d| d != m).map(move |d| (m, d)))
}

/// What of a scheduled change can be inferred. Flipping a switch the other
/// way is a different model, not a different number.
fn parts(c: &Change) -> &'static [&'static str] {
    if c.is_switch() {
        &["at"]
    } else {
        &["value", "at", "ramp"]
    }
}

/// The inferable numbers of a network, by name and in a fixed order.
fn network_slots(w: &Network) -> Vec<String> {
    let mut out = vec!["time_per_mcs".to_string()];
    match &w.kind {
        network::Kind::Boolean(b) => out.extend(b.var_names.iter().map(|v| format!("${v}"))),
        network::Kind::Ode(o) => out.extend(o.param_names.iter().cloned()),
    }
    for (i, input) in w.inputs.iter().enumerate() {
        out.push(match input.sink {
            network::Sink::Node { .. } => format!("input[{i}].threshold"),
            network::Sink::Var { .. } => format!("input[{i}].scale"),
        });
    }
    for (i, o) in w.outputs.iter().enumerate() {
        if !matches!(o.target, network::Target::Die | network::Target::Become(_)) {
            out.push(format!("output[{i}].on"));
            out.push(format!("output[{i}].off"));
        }
    }
    out
}

fn network_values(w: &Network) -> Vec<f64> {
    let mut out = vec![w.time_per_mcs];
    out.extend_from_slice(w.vars());
    for input in &w.inputs {
        out.push(match input.sink {
            network::Sink::Node { threshold, .. } => threshold,
            network::Sink::Var { scale, .. } => scale,
        });
    }
    for o in &w.outputs {
        if !matches!(o.target, network::Target::Die | network::Target::Become(_)) {
            out.extend([o.on, o.off]);
        }
    }
    out
}

fn set_network(w: &mut Network, take: &mut impl FnMut() -> f64) {
    w.time_per_mcs = take();
    match &mut w.kind {
        network::Kind::Boolean(b) => b.vars.iter_mut().for_each(|v| *v = take()),
        network::Kind::Ode(o) => o.params.iter_mut().for_each(|v| *v = take()),
    }
    for input in &mut w.inputs {
        match &mut input.sink {
            network::Sink::Node { threshold, .. } => *threshold = take(),
            network::Sink::Var { scale, .. } => *scale = take(),
        }
    }
    for o in &mut w.outputs {
        if !matches!(o.target, network::Target::Die | network::Target::Become(_)) {
            o.on = take();
            o.off = take();
        }
    }
}

pub fn names(model: &TissueModel) -> Vec<String> {
    let label = &model.names;
    let n = label.len();
    let mut out: Vec<String> = SHARED_THETA.iter().map(|s| s.to_string()).collect();
    for p in PER_TYPE {
        out.extend(label.iter().map(|t| format!("{p}[{t}]")));
    }
    out.extend(pairs(n).map(|(a, b)| format!("J[{},{}]", label[a], label[b])));
    out.extend(switches(n).map(|(m, d)| format!("fate[{}->{}]", label[m], label[d])));
    for (i, c) in model.schedule.iter().enumerate() {
        let what = match c.target {
            Target::Shared => c.name.clone(),
            Target::Type(t) => format!("{}[{}]", c.name, label[t]),
            Target::Pair(a, b) => format!("J[{},{}]", label[a], label[b]),
        };
        let part = |p: &str| format!("schedule[{i}].{what}.{p}");
        out.extend(parts(c).iter().map(|p| part(p)));
    }
    for f in &model.fields {
        for p in ["diffusion", "decay", "boundary"] {
            out.push(format!("field[{}].{p}", f.name));
        }
        for p in ["secretion", "uptake", "chemotaxis"] {
            out.extend(label.iter().map(|t| format!("field[{}].{p}[{t}]", f.name)));
        }
    }
    for w in &model.networks {
        out.extend(
            network_slots(w)
                .iter()
                .map(|s| format!("network[{}].{s}", w.name)),
        );
    }
    if has_domains(model) {
        out.extend(DOMAIN_SHARED.iter().map(|s| s.to_string()));
        for p in DOMAIN_PER_TYPE {
            out.extend(label.iter().map(|t| format!("{p}[{t}]")));
        }
    }
    let per_type = |out: &mut Vec<String>, list: &[&str]| {
        for p in list {
            out.extend(label.iter().map(|t| format!("{p}[{t}]")));
        }
    };
    if has_area_pump(model) {
        per_type(&mut out, AREA_PUMP);
    }
    if has_tear_barrier(model) {
        per_type(&mut out, &["wall_tear_energy"]);
    }
    if has_contact_inhibition(model) {
        per_type(&mut out, CONTACT_INHIBITION);
    }
    if has_young_lumens(model) {
        out.extend(YOUNG_LUMEN.iter().map(|s| s.to_string()));
    }
    out
}

pub fn extract(model: &TissueModel) -> Vec<f64> {
    let n = model.types.len();
    let read = |t: usize, p: &str| model.types[t].get(p).expect("layout names exist");
    let mut out: Vec<f64> = SHARED_THETA.iter().map(|p| read(0, p)).collect();
    for p in PER_TYPE {
        out.extend((0..n).map(|t| read(t, p)));
    }
    out.extend(pairs(n).map(|(a, b)| model.adhesion[a][b]));
    out.extend(switches(n).map(|(m, d)| model.fate[m][d]));
    for c in &model.schedule {
        out.extend(parts(c).iter().map(|&p| match p {
            "value" => c.value,
            "at" => c.at,
            _ => c.ramp,
        }));
    }
    for f in &model.fields {
        out.extend([f.diffusion, f.decay, f.boundary]);
        out.extend(f.secretion.iter().chain(&f.uptake).chain(&f.chemotaxis));
    }
    for w in &model.networks {
        out.extend(network_values(w));
    }
    if has_domains(model) {
        out.extend(DOMAIN_SHARED.iter().map(|p| read(0, p)));
        for p in DOMAIN_PER_TYPE {
            out.extend((0..n).map(|t| read(t, p)));
        }
    }
    let mut per_type = |list: &[&str]| {
        for p in list {
            out.extend((0..n).map(|t| read(t, p)));
        }
    };
    if has_area_pump(model) {
        per_type(AREA_PUMP);
    }
    if has_tear_barrier(model) {
        per_type(&["wall_tear_energy"]);
    }
    if has_contact_inhibition(model) {
        per_type(CONTACT_INHIBITION);
    }
    if has_young_lumens(model) {
        out.extend(YOUNG_LUMEN.iter().map(|p| read(0, p)));
    }
    out
}

/// `model` with every `theta` entry replaced. The probability of keeping the
/// mother's type absorbs what the other fates leave.
pub fn inject(model: &TissueModel, theta: &[f64]) -> Result<TissueModel, String> {
    let n = model.types.len();
    let expected = names(model).len();
    if theta.len() != expected {
        return Err(format!(
            "theta has {} entries, this model needs {expected}",
            theta.len()
        ));
    }
    let mut out = model.clone();
    let mut next = theta.iter().copied();
    let mut take = || next.next().expect("length checked");
    for p in SHARED_THETA {
        out.set_shared(p, take())?;
    }
    for p in PER_TYPE {
        for t in 0..n {
            out.types[t].set(p, take())?;
        }
    }
    for (a, b) in pairs(n) {
        out.set_adhesion(a, b, take());
    }
    for (m, d) in switches(n) {
        out.fate[m][d] = take();
    }
    for m in 0..n {
        let leaving: f64 = (0..n).filter(|&d| d != m).map(|d| out.fate[m][d]).sum();
        out.fate[m][m] = 1.0 - leaving;
    }
    for c in &mut out.schedule {
        for &p in parts(c) {
            match p {
                "value" => c.value = take(),
                "at" => c.at = take(),
                _ => c.ramp = take(),
            }
        }
    }
    for f in &mut out.fields {
        (f.diffusion, f.decay, f.boundary) = (take(), take(), take());
        for v in f
            .secretion
            .iter_mut()
            .chain(f.uptake.iter_mut())
            .chain(f.chemotaxis.iter_mut())
        {
            *v = take();
        }
    }
    for w in &mut out.networks {
        set_network(w, &mut take);
    }
    if has_domains(model) {
        for p in DOMAIN_SHARED {
            out.set_shared(p, take())?;
        }
        for p in DOMAIN_PER_TYPE {
            for t in 0..n {
                out.types[t].set(p, take())?;
            }
        }
    }
    let blocks: [(bool, &[&str]); 3] = [
        (has_area_pump(model), AREA_PUMP),
        (has_tear_barrier(model), &["wall_tear_energy"]),
        (has_contact_inhibition(model), CONTACT_INHIBITION),
    ];
    for (used, list) in blocks {
        if used {
            for p in list {
                for t in 0..n {
                    out.types[t].set(p, take())?;
                }
            }
        }
    }
    if has_young_lumens(model) {
        for p in YOUNG_LUMEN {
            out.set_shared(p, take())?;
        }
    }
    out.validate()?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::super::Params;
    use super::*;

    fn two() -> TissueModel {
        let b = Params {
            j_cell_cell: 3.0,
            pump_pressure: 0.1,
            ..Params::default()
        };
        let mut m = TissueModel::new(vec![("a".into(), Params::default()), ("b".into(), b)]);
        m.set_adhesion(0, 1, 5.0);
        m.fate = vec![vec![0.9, 0.1], vec![0.0, 1.0]];
        m
    }

    fn scheduled() -> TissueModel {
        let change = |target, name: &str, value| Change {
            target,
            name: name.into(),
            value,
            at: 100.0,
            since: super::super::Since::MaxCells,
            ramp: 0.0,
        };
        let mut m = two();
        m.schedule = vec![
            change(Target::Type(1), "kill_rate", 0.5),
            change(Target::Pair(0, 1), "adhesion", 2.0),
            change(Target::Type(0), "seals_lumens", 1.0),
        ];
        m
    }

    #[test]
    fn a_schedule_only_adds_to_the_end() {
        let (plain, long) = (names(&two()), names(&scheduled()));
        assert_eq!(long[..plain.len()], plain);
        assert_eq!(
            long[plain.len()..],
            [
                "schedule[0].kill_rate[b].value",
                "schedule[0].kill_rate[b].at",
                "schedule[0].kill_rate[b].ramp",
                "schedule[1].J[a,b].value",
                "schedule[1].J[a,b].at",
                "schedule[1].J[a,b].ramp",
                "schedule[2].seals_lumens[a].at",
            ]
        );
    }

    #[test]
    fn round_trips() {
        let m = two();
        assert_eq!(names(&m).len(), extract(&m).len());
        assert_eq!(extract(&inject(&m, &extract(&m)).unwrap()), extract(&m));
    }

    #[test]
    fn every_entry_reaches_the_model() {
        let m = scheduled();
        let base = extract(&m);
        for (i, name) in names(&m).iter().enumerate() {
            let mut t = base.clone();
            t[i] += 0.05;
            let back = extract(&inject(&m, &t).unwrap_or_else(|e| panic!("{name}: {e}")));
            assert!((back[i] - t[i]).abs() < 1e-12, "{name}");
            assert_eq!(
                back.iter().zip(&base).filter(|(x, y)| x != y).count(),
                1,
                "{name}"
            );
        }
    }

    #[test]
    fn layout_is_frozen() {
        let m = two();
        let digest = blake3::hash(names(&m).join(",").as_bytes()).to_hex()[..12].to_string();
        assert_eq!(
            (THETA_VERSION, names(&m).len(), digest.as_str()),
            // Version 3 added fields and networks, version 4 cell domains; a
            // model with none of them keeps the version 2 layout.
            (4, 91, "1e07440618ed")
        );
    }

    #[test]
    fn domains_extend_the_layout_and_round_trip() {
        let mut m = two();
        assert!(!has_domains(&m));
        m.types[1].basal_cos = 0.6;
        m.set_shared("j_apical_apical", 0.9).unwrap();
        m.types[0].j_lateral_matrix = 0.65;
        let (n, v) = (names(&m), extract(&m));
        assert_eq!(n.len(), 91 + 5 + 2 * 2);
        assert_eq!(n[91], "j_apical_apical");
        assert_eq!(n[96], "j_lateral_matrix[a]");
        assert_eq!(v[91], 0.9);
        assert_eq!(v[96], 0.65);
        let mut shifted = v.clone();
        shifted[95] = 1.3;
        let back = inject(&m, &shifted).unwrap();
        assert_eq!(back.shared().j_basal_basal, 1.3);
        assert_eq!(extract(&back), shifted);
        m.types[0].pump_area = 40.0;
        m.types[1].pump_area_rate = 0.8;
        let n = names(&m);
        assert_eq!(
            &n[n.len() - 4..],
            [
                "pump_area[a]",
                "pump_area[b]",
                "pump_area_rate[a]",
                "pump_area_rate[b]"
            ]
        );
        assert_eq!(extract(&m)[n.len() - 4], 40.0);
        assert_eq!(extract(&m)[n.len() - 1], 0.8);
        m.types[1].wall_tear_energy = 12.0;
        let n = names(&m);
        assert_eq!(
            &n[n.len() - 2..],
            ["wall_tear_energy[a]", "wall_tear_energy[b]"]
        );
        assert_eq!(extract(&m)[n.len() - 1], 12.0);
        let back = inject(&m, &extract(&m)).unwrap();
        assert_eq!(back.types[1].wall_tear_energy, 12.0);
        m.types[0].crit_alpha = 0.6;
        m.set_shared("lumen_young_stiffness", 1.5).unwrap();
        let (n, mut v) = (names(&m), extract(&m));
        let k = n.len();
        assert_eq!(n[k - 8], "crit_alpha[a]");
        assert_eq!(&n[k - 2..], ["lumen_young_stiffness", "lumen_young_mcs"]);
        assert_eq!((v[k - 8], v[k - 6], v[k - 2]), (0.6, 20.0, 1.5));
        v[k - 1] = 300.0;
        let back = inject(&m, &v).unwrap();
        assert_eq!(back.shared().lumen_young_mcs, 300.0);
        assert_eq!(extract(&back), v);
    }

    fn with_biology() -> TissueModel {
        use super::super::field::Field;
        use super::super::network::*;
        let mut m = two();
        m.fields.push(Field {
            name: "wnt".into(),
            diffusion: 2.0,
            decay: 0.01,
            boundary: 0.0,
            coarse: 4,
            margin: 3,
            tolerance: 1e-4,
            max_sweeps: 50,
            secretion: vec![0.5, 0.0],
            uptake: vec![0.0, 0.1],
            chemotaxis: vec![0.0, 3.0],
            half: 0.1,
        });
        let b = BoolNet::parse(
            "Node A { rate_up = $k; } Node B { }",
            "$k = 2; A.istate = 0;",
        )
        .unwrap();
        m.attach(
            Network {
                name: "fate".into(),
                kind: Kind::Boolean(b),
                time_per_mcs: 0.01,
                inputs: vec![Input {
                    observable: Observable::Field(0),
                    sink: Sink::Node {
                        index: 1,
                        threshold: 0.3,
                    },
                }],
                outputs: vec![
                    Output {
                        source: 0,
                        threshold: 0.0,
                        target: Target::Growth,
                        on: 0.0,
                        off: 1.0,
                    },
                    Output {
                        source: 1,
                        threshold: 0.0,
                        target: Target::Become(1),
                        on: 1.0,
                        off: 1.0,
                    },
                ],
            },
            &[0],
        );
        let o = OdeNet::new(
            &[("x".into(), 0.0, "k - d * x".into())],
            &[("k".into(), 1.0), ("d".into(), 0.5)],
            0.1,
        )
        .unwrap();
        m.attach(
            Network {
                name: "timer".into(),
                kind: Kind::Ode(o),
                time_per_mcs: 0.02,
                inputs: vec![Input {
                    observable: Observable::Damage,
                    sink: Sink::Var {
                        index: 0,
                        scale: 2.0,
                    },
                }],
                outputs: vec![],
            },
            &[1],
        );
        m
    }

    #[test]
    fn fields_and_networks_extend_the_layout() {
        let (plain, full) = (names(&two()), names(&with_biology()));
        assert_eq!(full[..plain.len()], plain);
        assert_eq!(
            full[plain.len()..],
            [
                "field[wnt].diffusion",
                "field[wnt].decay",
                "field[wnt].boundary",
                "field[wnt].secretion[a]",
                "field[wnt].secretion[b]",
                "field[wnt].uptake[a]",
                "field[wnt].uptake[b]",
                "field[wnt].chemotaxis[a]",
                "field[wnt].chemotaxis[b]",
                "network[fate].time_per_mcs",
                "network[fate].$k",
                "network[fate].input[0].threshold",
                "network[fate].output[0].on",
                "network[fate].output[0].off",
                "network[timer].time_per_mcs",
                "network[timer].k",
                "network[timer].d",
                "network[timer].input[0].scale",
            ]
        );
        let m = with_biology();
        let base = extract(&m);
        assert_eq!(base.len(), full.len());
        for (i, name) in full.iter().enumerate().skip(plain.len()) {
            let mut t = base.clone();
            t[i] += 0.05;
            let back = extract(&inject(&m, &t).unwrap_or_else(|e| panic!("{name}: {e}")));
            assert!((back[i] - t[i]).abs() < 1e-12, "{name}");
            assert_eq!(
                back.iter().zip(&base).filter(|(x, y)| x != y).count(),
                1,
                "{name}"
            );
        }
    }

    #[test]
    fn impossible_values_are_refused() {
        let m = two();
        assert!(inject(&m, &[1.0]).unwrap_err().contains("needs"));
        let mut t = extract(&m);
        let last = t.len() - 1;
        t[last] = 1.5;
        assert!(inject(&m, &t).unwrap_err().contains("fate"));
    }
}
