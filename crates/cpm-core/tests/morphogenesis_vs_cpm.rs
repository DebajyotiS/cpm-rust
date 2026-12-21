//! The morphogenesis engine against `cpm.CPM`, on the same model and start.
//!
//! With every biological mechanism off and the reference contact stencil
//! (`wide_stencil = 2`, `J` scaled by `Stencil::reference_scale`), the
//! morphogenesis engine prices copies exactly as `cpm.CPM` does with
//! `energy_neighborhood = "eighteen"` and the interface term off. The two
//! samplers differ (interface set against whole box) but sample the same
//! chain, so two-type sorting from the same label image must go the same way.
//! The same comparison against CompuCell3D, at 256 cells, is in
//! `benchmarks/cc3d`.

use cpm_core::cell::CellType;
use cpm_core::config::{InitializationSpec, ProposalMode, UserConfig};
use cpm_core::connectivity::is_simple;
use cpm_core::initialization::initialize;
use cpm_core::lattice::Boundary;
use cpm_core::model::CPM;
use cpm_core::monte_carlo::run_mcs;
use cpm_core::morphogenesis::{Morphogenesis, Params, Stencil, TissueModel};
use cpm_core::neighborhood::NeighborhoodKind;
use cpm_core::rng::rng_from_seed;
use cpm_core::simple_point::canonical_offsets_3d;
use rand::Rng as _;

const L: usize = 52;
const N: usize = 64;
const V: f64 = 500.0;
const LAMBDA_V: f64 = 0.2;
const MCS: u64 = 300;
/// Medium, A, B. A is more cohesive; B wets the medium and should engulf A.
const J: [[f64; 3]; 3] = [[0.0, 3.0, 2.0], [3.0, 1.0, 2.5], [2.0, 2.5, 2.0]];

/// N cells packed in a ball: nearest-seed regions, each cut to its largest
/// face-connected piece, numbered 1..=N. C-order, last axis fastest.
fn packed_ball(seed: u64) -> (Vec<u32>, Vec<usize>) {
    let mut rng = rng_from_seed(seed);
    let radius = (3.0 * N as f64 * V / (4.0 * std::f64::consts::PI)).cbrt();
    let c = (L as f64 - 1.0) / 2.0;
    let mut seeds = Vec::new();
    while seeds.len() < N {
        let p: [f64; 3] = std::array::from_fn(|_| rng.gen_range(-radius..radius));
        if p.iter().map(|x| x * x).sum::<f64>().sqrt() < 0.95 * radius {
            seeds.push(p);
        }
    }
    let idx = |x: usize, y: usize, z: usize| (x * L + y) * L + z;
    let mut labels = vec![0u32; L * L * L];
    for x in 0..L {
        for y in 0..L {
            for z in 0..L {
                let p = [x as f64 - c, y as f64 - c, z as f64 - c];
                if p.iter().map(|v| v * v).sum::<f64>().sqrt() >= radius {
                    continue;
                }
                let d2 = |s: &[f64; 3]| (0..3).map(|k| (p[k] - s[k]).powi(2)).sum::<f64>();
                let best = (0..N)
                    .min_by(|&a, &b| d2(&seeds[a]).partial_cmp(&d2(&seeds[b])).unwrap())
                    .unwrap();
                labels[idx(x, y, z)] = best as u32 + 1;
            }
        }
    }
    // Keep each cell's largest face-connected piece.
    let mut piece = vec![0u32; labels.len()];
    let mut best = vec![(0usize, 0u32); N + 1];
    let mut next = 0u32;
    for start in 0..labels.len() {
        if labels[start] == 0 || piece[start] != 0 {
            continue;
        }
        next += 1;
        let (id, mut size, mut stack) = (labels[start], 0, vec![start]);
        piece[start] = next;
        while let Some(q) = stack.pop() {
            size += 1;
            let (x, y, z) = (q / (L * L), q / L % L, q % L);
            let around = [
                (x > 0).then(|| q - L * L),
                (x + 1 < L).then(|| q + L * L),
                (y > 0).then(|| q - L),
                (y + 1 < L).then(|| q + L),
                (z > 0).then(|| q - 1),
                (z + 1 < L).then(|| q + 1),
            ];
            for n in around.into_iter().flatten() {
                if labels[n] == id && piece[n] == 0 {
                    piece[n] = next;
                    stack.push(n);
                }
            }
        }
        if size > best[id as usize].0 {
            best[id as usize] = (size, next);
        }
    }
    for q in 0..labels.len() {
        if labels[q] != 0 && piece[q] != best[labels[q] as usize].1 {
            labels[q] = 0;
        }
    }
    make_balls(&mut labels, &seeds, c);
    let types = (0..N).map(|_| rng.gen_range(0..2)).collect();
    (labels, types)
}

/// Digitising a Voronoi cell inside a sphere can leave a tunnel through it.
/// Both engines keep each cell's topology, so they refuse such a start.
/// Regrow every cell inside its own region from the site nearest its seed,
/// adding a site only when it is simple for the growing cell. Sites that
/// cannot be added become medium (a handful per start).
fn make_balls(labels: &mut [u32], seeds: &[[f64; 3]], c: f64) {
    let offsets = canonical_offsets_3d();
    let at = |q: usize, o: [i32; 3]| {
        let (x, y, z) = ((q / (L * L)) as i32, (q / L % L) as i32, (q % L) as i32);
        (((x + o[0]) as usize) * L + (y + o[1]) as usize) * L + (z + o[2]) as usize
    };
    for (i, s) in seeds.iter().enumerate() {
        let id = i as u32 + 1;
        let region: Vec<usize> = (0..labels.len()).filter(|&q| labels[q] == id).collect();
        let Some(&start) = region.iter().min_by(|&&a, &&b| {
            let d = |q: usize| {
                let p = [(q / (L * L)) as f64, (q / L % L) as f64, (q % L) as f64];
                (0..3).map(|k| (p[k] - c - s[k]).powi(2)).sum::<f64>()
            };
            d(a).total_cmp(&d(b))
        }) else {
            continue;
        };
        region.iter().for_each(|&q| labels[q] = 0);
        labels[start] = id;
        loop {
            let mut grew = false;
            for &q in &region {
                if labels[q] == id {
                    continue;
                }
                let pattern = offsets.iter().enumerate().fold(0u32, |m, (k, &o)| {
                    m | (u32::from(labels[at(q, o)] == id) << k)
                });
                if pattern != 0 && is_simple::<3>(pattern) {
                    labels[q] = id;
                    grew = true;
                }
            }
            if !grew {
                break;
            }
        }
    }
}

/// Share of cell-cell contact (18 neighbours) between unlike types.
fn heterotypic(labels: &[u32], type_of: &[usize]) -> f64 {
    let (mut like, mut unlike) = (0u64, 0u64);
    let half: [[i64; 3]; 9] = [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [1, 1, 0],
        [1, -1, 0],
        [1, 0, 1],
        [1, 0, -1],
        [0, 1, 1],
        [0, 1, -1],
    ];
    for x in 0..L as i64 {
        for y in 0..L as i64 {
            for z in 0..L as i64 {
                let a = labels[((x as usize) * L + y as usize) * L + z as usize];
                if a == 0 {
                    continue;
                }
                for o in &half {
                    let (u, v, w) = (x + o[0], y + o[1], z + o[2]);
                    if [u, v, w].iter().any(|&k| k < 0 || k >= L as i64) {
                        continue;
                    }
                    let b = labels[((u as usize) * L + v as usize) * L + w as usize];
                    if b == 0 || b == a {
                        continue;
                    }
                    if type_of[a as usize - 1] == type_of[b as usize - 1] {
                        like += 1;
                    } else {
                        unlike += 1;
                    }
                }
            }
        }
    }
    unlike as f64 / (like + unlike) as f64
}

fn run_cpm(labels: &[u32], type_of: &[usize], seed: u64) -> Vec<u32> {
    let types = ["a", "b"]
        .iter()
        .map(|n| CellType {
            name: (*n).into(),
            target_volume: V as u32,
            target_interface: 1,
            lambda_volume: LAMBDA_V,
            lambda_interface: 0.0,
            lambda_act: 0.0,
            max_act: 0,
        })
        .collect();
    let counts = (0..2)
        .map(|t| type_of.iter().filter(|&&x| x == t).count())
        .collect();
    let mut config = UserConfig::<3> {
        grid: Some([L, L, L]),
        boundary: Some(Boundary::Fixed),
        seed: Some(seed),
        copy_neighborhood: Some(NeighborhoodKind::VonNeumann),
        energy_neighborhood: Some(NeighborhoodKind::Eighteen),
        connectivity_neighborhood: Some(NeighborhoodKind::VonNeumann),
        proposal: Some(ProposalMode::Uniform),
        cell_types: types,
        cell_counts: counts,
        adhesion: Some(J.iter().map(|r| r.to_vec()).collect()),
        burn_in_mcs: Some(0),
        readout_mcs: Some(1),
        sampling_interval_mcs: Some(1),
        initialization: Some(InitializationSpec::Explicit {
            lattice: labels.to_vec(),
            cell_type_of: type_of.to_vec(),
        }),
        ..Default::default()
    }
    .resolve()
    .unwrap();
    config.active_terms.interface = false;
    let mut cpm = CPM::new(config).unwrap();
    initialize(&mut cpm).unwrap();
    run_mcs(&mut cpm, MCS);
    let mut out = Vec::with_capacity(labels.len());
    cpm.state
        .lattice
        .each_interior_coord(|c| out.push(cpm.state.lattice.get(cpm.state.lattice.flat_index(c))));
    out
}

fn run_morphogenesis(labels: &[u32], type_of: &[usize], seed: u64) -> Vec<u32> {
    let k = Stencil::reference_scale::<3>();
    let off = |jm: f64, jc: f64| Params {
        target_volume: V,
        lambda_volume: LAMBDA_V,
        lambda_interface: 0.0,
        apical_cos: -1.0,
        nucleation_rate: 0.0,
        pump_rate: 0.0,
        matrix_elasticity: 0.0,
        divides: 0.0,
        polarity_cue: 0.0,
        wide_stencil: 2.0,
        j_cell_matrix: k * jm,
        j_cell_matrix_mature: k * jm,
        j_cell_cell: k * jc,
        j_cell_cell_mature: k * jc,
        ..Params::default()
    };
    let mut m = TissueModel::new(vec![
        ("a".into(), off(J[0][1], J[1][1])),
        ("b".into(), off(J[0][2], J[2][2])),
    ]);
    m.set_adhesion(0, 1, k * J[1][2]);
    let mut sim = Morphogenesis::<3>::new([L, L, L], seed, m).unwrap();
    sim.load_labels(labels, type_of).unwrap();
    let every = sim.model.shared().update_every as u64;
    for _ in 0..MCS {
        if sim.mcs % every == 0 {
            sim.update();
        }
        sim.sweep();
    }
    let s = sim.snapshot();
    let mut out = vec![0u32; L * L * L];
    for i in 0..s.shape[0] {
        for j in 0..s.shape[1] {
            for z in 0..s.shape[2] {
                out[((i + s.origin[0]) * L + j + s.origin[1]) * L + z + s.origin[2]] =
                    s.labels[(i * s.shape[1] + j) * s.shape[2] + z];
            }
        }
    }
    out
}

#[test]
fn sorting_matches_cpm_from_the_same_start() {
    let seeds = [1u64, 2, 3, 4];
    let (mut start, mut diffs) = (Vec::new(), Vec::new());
    for &s in &seeds {
        let (labels, types) = packed_ball(s);
        let h0 = heterotypic(&labels, &types);
        let a = heterotypic(&run_cpm(&labels, &types, s), &types);
        let b = heterotypic(&run_morphogenesis(&labels, &types, s), &types);
        println!("seed {s}: start {h0:.4}, cpm {a:.4}, morphogenesis {b:.4}");
        start.push(h0 - a);
        diffs.push(b - a);
    }
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    // Both sorted visibly...
    assert!(mean(&start) > 0.03, "no sorting happened: {start:?}");
    // ...and by the same amount.
    assert!(mean(&diffs).abs() < 0.01, "engines disagree: {diffs:?}");
}
