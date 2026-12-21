//! Benchmark binary for `benchmarks/cc3d`: the morphogenesis engine from a
//! given label image, timed MCS by MCS. Run manually, not in the test suite.
//!
//! Usage: bench_morphogenesis_from_labels L SEED LABELS.u32 TYPES.u32 WARMUP MCS OUT_PREFIX key=value ...
//!   Per-type keys:   t<i>.<param>=v   (e.g. t0.j_cell_matrix=3.8)
//!   Pair adhesion:   adh.<i>.<j>=v
//!   Other keys apply to every type (shared ones included).
//! Prints a JSON line with per-MCS wall times; writes OUT_PREFIX_final.u32,
//! the full L^3 label image, and OUT_PREFIX_final_types.u32 (type per id).

use cpm_core::morphogenesis::{Morphogenesis, Params, TissueModel};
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
    let out = &a[7];
    let n_types = type_of.iter().max().unwrap() + 1;

    let (mut common, mut per, mut adh) = (vec![], vec![], vec![]);
    for kv in &a[8..] {
        let (k, v) = kv.split_once('=').unwrap();
        let v: f64 = v.parse().unwrap();
        if let Some(rest) = k.strip_prefix("adh.") {
            let mut it = rest.split('.').map(|s| s.parse::<usize>().unwrap());
            adh.push((it.next().unwrap(), it.next().unwrap(), v));
        } else if k.starts_with('t') && k.contains('.') {
            let (t, name) = k[1..].split_once('.').unwrap();
            per.push((t.parse::<usize>().unwrap(), name.to_string(), v));
        } else {
            common.push((k.to_string(), v));
        }
    }
    let types: Vec<(String, Params)> = (0..n_types)
        .map(|i| {
            let mut p = Params::default();
            for (k, v) in &common {
                p.set(k, *v).unwrap();
            }
            for (t, k, v) in &per {
                if *t == i {
                    p.set(k, *v).unwrap();
                }
            }
            (format!("t{i}"), p)
        })
        .collect();
    let mut model = TissueModel::new(types);
    for (i, j, v) in adh {
        model.set_adhesion(i, j, v);
    }
    let every = model.shared().update_every.max(1.0) as u64;

    let mut sim = Morphogenesis::<3>::new([l, l, l], seed, model).unwrap();
    let t = Instant::now();
    sim.load_labels(&labels, &type_of).unwrap();
    let load_s = t.elapsed().as_secs_f64();

    let step = |sim: &mut Morphogenesis<3>| {
        if sim.mcs % every == 0 {
            sim.update();
        }
        sim.sweep();
    };
    // Growth mode: BLOCK=k STOP=n MAXMCS=m runs until n cells (or m MCS) and
    // logs [mcs, cells, lumens, lumen_volume, seconds] every k MCS.
    let env = |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<u64>().ok());
    if let Some(block) = env("BLOCK") {
        let (stop, max_mcs) = (env("STOP").unwrap(), env("MAXMCS").unwrap());
        let mut rows = Vec::new();
        let mut t = Instant::now();
        while sim.mcs < max_mcs {
            step(&mut sim);
            if sim.mcs % block == 0 {
                let dt = t.elapsed().as_secs_f64();
                let (mut lumens, mut lv) = (0, 0.0);
                for b in sim
                    .bodies
                    .iter()
                    .filter(|b| b.alive && b.kind == cpm_core::morphogenesis::Kind::Lumen)
                {
                    lumens += 1;
                    lv += b.volume;
                }
                rows.push(format!(
                    "[{},{},{},{},{:.6}]",
                    sim.mcs,
                    sim.n_cells(),
                    lumens,
                    lv,
                    dt
                ));
                if sim.n_cells() >= stop as usize {
                    break;
                }
                t = Instant::now();
            }
        }
        let s = sim.snapshot();
        let mut full = vec![0u32; l * l * l];
        for i in 0..s.shape[0] {
            for j in 0..s.shape[1] {
                for k in 0..s.shape[2] {
                    full[((i + s.origin[0]) * l + j + s.origin[1]) * l + k + s.origin[2]] =
                        s.labels[(i * s.shape[1] + j) * s.shape[2] + k];
                }
            }
        }
        let bytes: Vec<u8> = full.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::File::create(format!("{out}_final.u32"))
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let kinds: Vec<u8> = sim
            .bodies
            .iter()
            .map(|b| match b.kind {
                cpm_core::morphogenesis::Kind::Matrix => 0u8,
                cpm_core::morphogenesis::Kind::Cell => 1,
                cpm_core::morphogenesis::Kind::Lumen => 2,
            })
            .collect();
        std::fs::File::create(format!("{out}_final_kinds.u8"))
            .unwrap()
            .write_all(&kinds)
            .unwrap();
        println!(
            "{{\"load_s\":{load_s:.4},\"touched_edge\":{},\"blocks\":[{}]}}",
            sim.touched_edge,
            rows.join(",")
        );
        return;
    }
    let t = Instant::now();
    for _ in 0..warmup {
        step(&mut sim);
    }
    let warmup_s = t.elapsed().as_secs_f64();
    let a0 = sim.attempts;
    let mut times = Vec::with_capacity(mcs as usize);
    for _ in 0..mcs {
        let t = Instant::now();
        step(&mut sim);
        times.push(t.elapsed().as_secs_f64());
    }
    let attempts = sim.attempts - a0;

    // Full-box label image from the cropped snapshot.
    let s = sim.snapshot();
    let mut full = vec![0u32; l * l * l];
    for i in 0..s.shape[0] {
        for j in 0..s.shape[1] {
            for k in 0..s.shape[2] {
                let v = s.labels[(i * s.shape[1] + j) * s.shape[2] + k];
                full[((i + s.origin[0]) * l + j + s.origin[1]) * l + k + s.origin[2]] = v;
            }
        }
    }
    let bytes: Vec<u8> = full.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::File::create(format!("{out}_final.u32"))
        .unwrap()
        .write_all(&bytes)
        .unwrap();
    let max_id = sim.bodies.len();
    let tbytes: Vec<u8> = (0..max_id)
        .map(|i| {
            if i == 0 {
                u32::MAX
            } else {
                sim.bodies[i].type_index as u32
            }
        })
        .flat_map(|v| v.to_le_bytes())
        .collect();
    std::fs::File::create(format!("{out}_final_types.u32"))
        .unwrap()
        .write_all(&tbytes)
        .unwrap();
    let list: Vec<String> = times.iter().map(|t| format!("{t:.6e}")).collect();
    println!(
        "{{\"load_s\":{load_s:.4},\"warmup_s\":{warmup_s:.4},\"attempts\":{attempts},\"cells\":{},\"touched_edge\":{},\"step_s\":[{}]}}",
        sim.n_cells(),
        sim.touched_edge,
        list.join(",")
    );
}
