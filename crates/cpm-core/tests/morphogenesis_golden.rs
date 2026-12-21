//! Golden trajectories of the morphogenesis engine.
//!
//! Each case runs a fixed seed and hashes the final state: labels, every
//! living body's volume and type, the MCS and the attempt count. The digests
//! were first recorded before networks, fields and per-cell overrides were
//! added, and those additions left them unchanged: a model that uses none of
//! them gives the same trajectory. They were re-recorded since for the
//! topology fix (cells keep the topology of a ball on both sides of every
//! move, in division, death and thread trimming), and again when division
//! went back to the plain plane cut whenever it gives two balls. Both
//! change the dynamics on purpose.
//!
//! If a deliberate change to existing dynamics breaks a digest, re-record it
//! with `GOLDEN_PRINT=1 cargo test --release --test morphogenesis_golden -- --nocapture`
//! and say why in the commit.

use cpm_core::morphogenesis::{
    Change, Morphogenesis, Outcome, Params, Recruits, RunLimits, Since, Target, TissueModel,
};

fn digest<const D: usize>(o: &Outcome<D>) -> String {
    let s = o.snapshots.last().expect("final state");
    let mut h = blake3::Hasher::new();
    h.update(&o.mcs.to_le_bytes());
    h.update(&o.attempts.to_le_bytes());
    s.shape.iter().chain(&s.origin).for_each(|&x| {
        h.update(&(x as u64).to_le_bytes());
    });
    s.labels.iter().for_each(|&l| {
        h.update(&l.to_le_bytes());
    });
    for (id, b) in &s.bodies {
        h.update(&id.to_le_bytes());
        h.update(&b.volume.to_bits().to_le_bytes());
        h.update(&(b.type_index as u64).to_le_bytes());
        h.update(&b.damage.to_bits().to_le_bytes());
    }
    h.finalize().to_hex()[..16].to_string()
}

fn check(name: &str, got: String, want: &str) {
    if std::env::var("GOLDEN_PRINT").is_ok() {
        println!("{name}: {got}");
        return;
    }
    assert_eq!(got, want, "{name} changed");
}

fn limits(max_mcs: u64, max_cells: usize, tail_mcs: u64) -> RunLimits {
    RunLimits {
        max_mcs,
        max_cells,
        tail_mcs,
        sample_every: 0,
    }
}

#[test]
fn cyst_2d() {
    let p = Params {
        cycle_mcs: 800.0,
        junction_strength: 0.05,
        mature_mcs: 500.0,
        ..Params::default()
    };
    let o = Morphogenesis::<2>::new([160, 160], 11, TissueModel::single(p))
        .unwrap()
        .run(limits(9000, 16, 800));
    check("cyst_2d", digest(&o), "2886bc01caeff87e");
}

#[test]
fn cyst_3d() {
    let mut p = Params {
        target_volume: 300.0,
        cycle_mcs: 600.0,
        midbody_polarity: 0.8,
        nucleation_rate: 0.002,
        nucleus_fraction: 0.15,
        ..Params::default()
    };
    p.set("seals_lumens", 1.0).unwrap();
    let o = Morphogenesis::<3>::new([64, 64, 64], 7, TissueModel::single(p))
        .unwrap()
        .run(limits(5000, 10, 300));
    check("cyst_3d", digest(&o), "edaa456d973dae83");
}

#[test]
fn attack_2d() {
    let killer = Params {
        target_volume: 120.0,
        divides: 1.0,
        antigen_driven: 1.0,
        lambda_act: 60.0,
        max_act: 30.0,
        vulnerability: 0.0,
        apical_cos: -1.0,
        pump_rate: 0.0,
        leak_rate: 0.0,
        nucleation_rate: 0.0,
        kill_rate: 0.01,
        kill_capacity: 3.0,
        chemotaxis: 2.0,
        death_rate: 1e-4,
        ..Params::default()
    };
    let body = Params {
        cycle_mcs: 800.0,
        secretion: 0.2,
        alarm: 0.8,
        ..Params::default()
    };
    let mut m = TissueModel::new(vec![("body".into(), body), ("killer".into(), killer)]);
    m.set_adhesion(0, 1, 0.5);
    m.recruits = vec![Recruits {
        type_index: 1,
        count: 6,
        after_mcs: 100,
    }];
    m.schedule = vec![Change {
        target: Target::Type(0),
        name: "pump_pressure".into(),
        value: 0.2,
        at: 300.0,
        since: Since::MaxCells,
        ramp: 200.0,
    }];
    let o = Morphogenesis::<2>::new([200, 200], 5, m)
        .unwrap()
        .run(limits(9000, 12, 2000));
    check("attack_2d", digest(&o), "3b3b1771647b556a");
}

#[test]
fn several_founders_fate_2d() {
    let a = Params {
        cycle_mcs: 700.0,
        polarity_coupling: 0.01,
        size_noise: 0.1,
        ..Params::default()
    };
    let b = Params {
        cycle_mcs: 900.0,
        shed_mcs: 400.0,
        ..Params::default()
    };
    let mut m = TissueModel::new(vec![("a".into(), a), ("b".into(), b)]);
    m.fate = vec![vec![0.8, 0.2], vec![0.0, 1.0]];
    m.founders = vec![0, 0, 1];
    m.founder_spacing = 2.0;
    let o = Morphogenesis::<2>::new([240, 240], 3, m)
        .unwrap()
        .run(limits(9000, 20, 500));
    check("several_founders_fate_2d", digest(&o), "3943cc7b03b23a09");
}
