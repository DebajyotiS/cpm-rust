//! Benchmark binary for `benchmarks/cc3d`: `cpm.CPM` from a given label image,
//! configured as the Python binding does, timed MCS by MCS. Run manually, not
//! in the test suite.
//!
//! Usage: bench_cpm_from_labels L SEED LABELS.u32 TYPES.u32 WARMUP MCS PROPOSAL OUT_PREFIX V LAMBDA_V J_FLAT
//!   PROPOSAL: uniform | edge_list
//!   J_FLAT: row-major (n_types+1)^2 adhesion matrix, comma-separated, index 0 medium
//! Interface term off (as active_terms={"interface": False}), 18-neighbour
//! contact, von Neumann copies and connectivity, fixed boundary.

use cpm_core::cell::CellType;
use cpm_core::config::{InitializationSpec, ProposalMode, UserConfig};
use cpm_core::initialization::initialize;
use cpm_core::lattice::Boundary;
use cpm_core::model::CPM;
use cpm_core::monte_carlo::run_mcs;
use cpm_core::neighborhood::NeighborhoodKind;
use std::io::Write;
use std::time::Instant;

fn read_u32(path: &str) -> Vec<u32> {
    std::fs::read(path)
        .unwrap()
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let l: usize = a[1].parse().unwrap();
    let seed: u64 = a[2].parse().unwrap();
    let labels = read_u32(&a[3]);
    let type_of: Vec<usize> = read_u32(&a[4]).iter().map(|&t| t as usize).collect();
    let warmup: u64 = a[5].parse().unwrap();
    let mcs: u64 = a[6].parse().unwrap();
    let proposal = match a[7].as_str() {
        "uniform" => ProposalMode::Uniform,
        "edge_list" => ProposalMode::EdgeList,
        p => panic!("unknown proposal {p}"),
    };
    let out = &a[8];
    let v: u32 = a[9].parse().unwrap();
    let lambda_v: f64 = a[10].parse().unwrap();
    let j: Vec<f64> = a[11].split(',').map(|x| x.parse().unwrap()).collect();
    let n_types = type_of.iter().max().unwrap() + 1;
    let k = n_types + 1;
    assert_eq!(j.len(), k * k);
    let adhesion: Vec<Vec<f64>> = (0..k).map(|r| j[r * k..(r + 1) * k].to_vec()).collect();
    let cell_types = (0..n_types)
        .map(|i| CellType {
            name: format!("t{i}"),
            target_volume: v,
            target_interface: 1,
            lambda_volume: lambda_v,
            lambda_interface: 0.0,
            lambda_act: 0.0,
            max_act: 0,
        })
        .collect();
    let counts = (0..n_types)
        .map(|i| type_of.iter().filter(|&&t| t == i).count())
        .collect();
    let mut resolved = UserConfig::<3> {
        grid: Some([l, l, l]),
        boundary: Some(Boundary::Fixed),
        seed: Some(seed),
        copy_neighborhood: Some(NeighborhoodKind::VonNeumann),
        energy_neighborhood: Some(NeighborhoodKind::Eighteen),
        connectivity_neighborhood: Some(NeighborhoodKind::VonNeumann),
        proposal: Some(proposal),
        cell_types,
        cell_counts: counts,
        adhesion: Some(adhesion),
        burn_in_mcs: Some(0),
        readout_mcs: Some(1),
        sampling_interval_mcs: Some(1),
        initialization: Some(InitializationSpec::Explicit {
            lattice: labels,
            cell_type_of: type_of,
        }),
        ..Default::default()
    }
    .resolve()
    .unwrap();
    resolved.active_terms.interface = false;
    let t = Instant::now();
    let mut cpm = CPM::new(resolved).unwrap();
    initialize(&mut cpm).unwrap();
    let load_s = t.elapsed().as_secs_f64();

    let t = Instant::now();
    run_mcs(&mut cpm, warmup);
    let warmup_s = t.elapsed().as_secs_f64();
    let mut times = Vec::with_capacity(mcs as usize);
    for _ in 0..mcs {
        let t = Instant::now();
        run_mcs(&mut cpm, 1);
        times.push(t.elapsed().as_secs_f64());
    }

    let mut full = Vec::with_capacity(l * l * l);
    cpm.state
        .lattice
        .each_interior_coord(|c| full.push(cpm.state.lattice.get(cpm.state.lattice.flat_index(c))));
    let bytes: Vec<u8> = full.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::File::create(format!("{out}_final.u32"))
        .unwrap()
        .write_all(&bytes)
        .unwrap();
    let list: Vec<String> = times.iter().map(|t| format!("{t:.6e}")).collect();
    println!(
        "{{\"load_s\":{load_s:.4},\"warmup_s\":{warmup_s:.4},\"step_s\":[{}]}}",
        list.join(",")
    );
}
