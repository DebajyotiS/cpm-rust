//! The canonical `theta` layout of a [`TissueModel`], for inference.
//!
//! In order: shared couplings; each per-type parameter for every type;
//! `J[a][b]` for `a <= b`; `fate[m][d]` for `m != d`; then, for every entry of
//! the schedule, its value, time and ramp (a switch has only its time). Sampler settings, target
//! volumes, nuclei and the founders are setup, not unknowns, and never appear.

use super::schedule::{Change, Target};
use super::TissueModel;

/// Bumped whenever order, inclusion or encoding changes.
pub const THETA_VERSION: u32 = 2;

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
            (2, 91, "1e07440618ed")
        );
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
