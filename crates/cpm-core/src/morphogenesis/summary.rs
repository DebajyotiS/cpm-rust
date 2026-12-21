//! Summary statistics of a labelled tissue, simulated or segmented.
//!
//! Everything here is computed from the label image alone, so the same code
//! measures a simulation and a microscope stack. The vector has the same
//! length and meaning for any number of cells, lengths are in units of the
//! mean cell diameter, and voxels must be isotropic.

use super::{contact_stencil, norm, Stencil, CONTACT_NORM};
use std::collections::HashMap;

/// Bumped whenever a statistic is added, removed or redefined.
pub const SUMMARY_VERSION: u32 = 1;

pub const NAMES: &[&str] = &[
    "log_cells",
    "cell_volume_cv",
    "cell_elongation",
    "cell_pointing",
    "lumen_contact",
    "matrix_contact",
    "both_contact",
    "lumen_fraction",
    "log_lumens",
    "largest_lumen_share",
    "lumen_offset",
    "wall_thickness",
    "wall_thickness_cv",
    "tissue_sphericity",
    "tissue_elongation",
    "log_pieces",
];

/// Lumens below this share of a mean cell are treated as noise.
const MIN_LUMEN: f64 = 0.1;

/// Names for a tissue with these cell types. Types add entries only when
/// there are at least two.
pub fn names(types: &[String]) -> Vec<String> {
    let mut out: Vec<String> = NAMES.iter().map(|s| s.to_string()).collect();
    if types.len() > 1 {
        for what in ["share", "like_contact", "lumen_contact"] {
            out.extend(types.iter().map(|t| format!("{what}[{t}]")));
        }
    }
    out
}

/// Face-connected pieces of the non-zero sites, joined where `same` holds.
/// Returns the piece of every site (`u32::MAX` outside) and each piece's
/// first label.
pub fn pieces<const D: usize>(
    labels: &[u32],
    shape: &[usize; D],
    same: impl Fn(u32, u32) -> bool,
) -> (Vec<u32>, Vec<u32>) {
    let strides = strides(shape);
    let mut piece = vec![u32::MAX; labels.len()];
    let mut owners = Vec::new();
    let mut stack = Vec::new();
    for start in 0..labels.len() {
        if labels[start] == 0 || piece[start] != u32::MAX {
            continue;
        }
        let me = owners.len() as u32;
        owners.push(labels[start]);
        piece[start] = me;
        stack.push(start);
        while let Some(q) = stack.pop() {
            for d in 0..D {
                let c = q / strides[d] % shape[d];
                let around = [
                    (c > 0).then(|| q - strides[d]),
                    (c + 1 < shape[d]).then(|| q + strides[d]),
                ];
                for n in around.into_iter().flatten() {
                    if labels[n] != 0 && piece[n] == u32::MAX && same(labels[q], labels[n]) {
                        piece[n] = me;
                        stack.push(n);
                    }
                }
            }
        }
    }
    (piece, owners)
}

fn strides<const D: usize>(shape: &[usize; D]) -> [usize; D] {
    let mut s = [1; D];
    for d in (0..D - 1).rev() {
        s[d] = s[d + 1] * shape[d + 1];
    }
    s
}

/// Exact squared Euclidean distance to the nearest site with `f = 0`, one
/// axis at a time (Felzenszwalb and Huttenlocher's lower envelope).
fn distance_squared<const D: usize>(f: &mut [f64], shape: &[usize; D]) {
    let strides = strides(shape);
    for d in 0..D {
        let n = shape[d];
        let (mut line, mut hull, mut cut) = (vec![0.0; n], vec![0usize; n], vec![0.0; n + 1]);
        for start in (0..f.len()).filter(|q| q / strides[d] % n == 0) {
            (0..n).for_each(|i| line[i] = f[start + i * strides[d]]);
            let Some(first) = line.iter().position(|v| v.is_finite()) else {
                continue;
            };
            let mut k = 0;
            (hull[0], cut[0], cut[1]) = (first, f64::NEG_INFINITY, f64::INFINITY);
            for i in first + 1..n {
                if !line[i].is_finite() {
                    continue;
                }
                let meet = |j: usize| {
                    let (a, b) = (i as f64, j as f64);
                    (line[i] + a * a - line[j] - b * b) / (2.0 * (a - b))
                };
                let mut s = meet(hull[k]);
                while s <= cut[k] {
                    k -= 1;
                    s = meet(hull[k]);
                }
                k += 1;
                (hull[k], cut[k], cut[k + 1]) = (i, s, f64::INFINITY);
            }
            k = 0;
            for i in 0..n {
                while cut[k + 1] < i as f64 {
                    k += 1;
                }
                let gap = i as f64 - hull[k] as f64;
                f[start + i * strides[d]] = gap * gap + line[hull[k]];
            }
        }
    }
}

#[derive(Clone)]
struct Blob<const D: usize> {
    volume: f64,
    sum: [f64; D],
    outer: [[f64; D]; D],
    lumen: f64,
    lumen_at: [f64; D],
    matrix: f64,
}

impl<const D: usize> Blob<D> {
    fn new() -> Self {
        Self {
            volume: 0.0,
            sum: [0.0; D],
            outer: [[0.0; D]; D],
            lumen: 0.0,
            lumen_at: [0.0; D],
            matrix: 0.0,
        }
    }
    fn add(&mut self, x: &[f64; D]) {
        self.volume += 1.0;
        for a in 0..D {
            self.sum[a] += x[a];
            (0..D).for_each(|b| self.outer[a][b] += x[a] * x[b]);
        }
    }
    fn centre(&self) -> [f64; D] {
        std::array::from_fn(|d| self.sum[d] / self.volume)
    }
    /// Longest over shortest axis of the equivalent ellipsoid, and the
    /// direction of the longest. Each site counts as a unit cube.
    fn axes(&self) -> (f64, [f64; D]) {
        let c = self.centre();
        let mut g = [[0.0; D]; D];
        for a in 0..D {
            for b in 0..D {
                g[a][b] = self.outer[a][b] / self.volume - c[a] * c[b];
            }
            g[a][a] += 1.0 / 12.0;
        }
        let mut turn = [[0.0; D]; D];
        (0..D).for_each(|a| turn[a][a] = 1.0);
        // Jacobi rotations; D <= 3 converges in a handful of sweeps.
        for _ in 0..12 {
            for a in 0..D {
                for b in a + 1..D {
                    if g[a][b].abs() < 1e-12 {
                        continue;
                    }
                    let angle = 0.5 * (2.0 * g[a][b]).atan2(g[a][a] - g[b][b]);
                    let (s, c) = angle.sin_cos();
                    for k in 0..D {
                        let (x, y) = (g[k][a], g[k][b]);
                        (g[k][a], g[k][b]) = (c * x + s * y, c * y - s * x);
                        let (x, y) = (turn[k][a], turn[k][b]);
                        (turn[k][a], turn[k][b]) = (c * x + s * y, c * y - s * x);
                    }
                    for k in 0..D {
                        let (x, y) = (g[a][k], g[b][k]);
                        (g[a][k], g[b][k]) = (c * x + s * y, c * y - s * x);
                    }
                }
            }
        }
        let long = (0..D)
            .max_by(|&a, &b| g[a][a].total_cmp(&g[b][b]))
            .expect("D > 0");
        let short = (0..D).map(|a| g[a][a]).fold(f64::INFINITY, f64::min);
        (
            (g[long][long] / short).sqrt(),
            std::array::from_fn(|k| turn[k][long]),
        )
    }
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn cv(v: &[f64]) -> f64 {
    let m = mean(v);
    if v.len() < 2 || m == 0.0 {
        return 0.0;
    }
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt() / m
}

/// Measure a label image: 0 is outside, ids in `lumens` are lumens, all others
/// are cells. `type_of` gives each cell's type and may be empty for one type.
///
/// Always finite. A statistic that needs something absent (wall thickness
/// without a lumen, say) is 0, and `lumen_fraction` tells the cases apart.
pub fn summarise<const D: usize>(
    labels: &[u32],
    shape: [usize; D],
    lumens: &[u32],
    type_of: &HashMap<u32, usize>,
    n_types: usize,
) -> Result<Vec<f64>, String> {
    if labels.len() != shape.iter().product::<usize>() {
        return Err(format!(
            "{} labels do not fill shape {shape:?}",
            labels.len()
        ));
    }
    // A margin as wide as the contact stencil removes every bounds check.
    const MARGIN: usize = 3;
    let wide: [usize; D] = std::array::from_fn(|d| shape[d] + 2 * MARGIN);
    let (from, to) = (strides(&shape), strides(&wide));
    let is_lumen: std::collections::HashSet<u32> = lumens.iter().copied().collect();
    let mut sites = vec![0u32; wide.iter().product()];
    for (q, &l) in labels.iter().enumerate() {
        sites[(0..D)
            .map(|d| (q / from[d] % shape[d] + MARGIN) * to[d])
            .sum::<usize>()] = l;
    }
    let at = |q: usize| -> [f64; D] { std::array::from_fn(|d| (q / to[d] % wide[d]) as f64) };

    let mut blobs: HashMap<u32, Blob<D>> = HashMap::new();
    let mut tissue = Blob::<D>::new();
    let mut touching: HashMap<(u32, u32), f64> = HashMap::new();
    let stencil: Vec<(isize, f64)> = contact_stencil::<D>(Stencil::Wide)
        .iter()
        .map(|(o, w)| {
            (
                (0..D).map(|d| o[d] as isize * to[d] as isize).sum(),
                w / CONTACT_NORM,
            )
        })
        .collect();
    let mut surface = 0.0;
    for q in 0..sites.len() {
        let me = sites[q];
        if me == 0 {
            continue;
        }
        let x = at(q);
        tissue.add(&x);
        let blob = blobs.entry(me).or_insert_with(Blob::new);
        blob.add(&x);
        for d in 0..D {
            for n in [q - to[d], q + to[d]] {
                let other = sites[n];
                if other == me {
                    continue;
                }
                if other == 0 {
                    blob.matrix += 1.0;
                } else if is_lumen.contains(&other) {
                    blob.lumen += 1.0;
                    (0..D).for_each(|k| blob.lumen_at[k] += x[k]);
                } else {
                    *touching.entry((me, other)).or_insert(0.0) += 1.0;
                }
            }
        }
        for &(o, w) in &stencil {
            if sites[(q as isize + o) as usize] == 0 {
                surface += w;
            }
        }
    }
    let mut cells: Vec<(u32, &Blob<D>)> = blobs
        .iter()
        .filter(|(id, _)| !is_lumen.contains(id))
        .map(|(&id, b)| (id, b))
        .collect();
    cells.sort_unstable_by_key(|c| c.0);
    if cells.is_empty() {
        return Err("the image has no cells".into());
    }
    let volumes: Vec<f64> = cells.iter().map(|c| c.1.volume).collect();
    let typical = mean(&volumes);
    let pi = std::f64::consts::PI;
    let diameter = if D == 2 {
        2.0 * (typical / pi).sqrt()
    } else {
        (6.0 * typical / pi).cbrt()
    };

    let mut elongation: Vec<f64> = Vec::new();
    let mut pointing = Vec::new();
    for (_, b) in &cells {
        let (ratio, long) = b.axes();
        elongation.push(ratio);
        if b.lumen > 0.0 {
            let c = b.centre();
            let to_lumen: [f64; D] = std::array::from_fn(|d| b.lumen_at[d] / b.lumen - c[d]);
            let m = norm(&to_lumen) + 1e-9;
            let cos = (0..D).map(|d| to_lumen[d] * long[d]).sum::<f64>() / m;
            let dim = D as f64;
            // 1 along the lumen direction, 0 on average at random.
            pointing.push((dim * cos * cos - 1.0) / (dim - 1.0));
        }
    }
    elongation.sort_by(f64::total_cmp);
    let share = |f: &dyn Fn(&Blob<D>) -> bool| {
        cells.iter().filter(|c| f(c.1)).count() as f64 / cells.len() as f64
    };

    let cavities: Vec<&Blob<D>> = blobs
        .iter()
        .filter(|(id, b)| is_lumen.contains(id) && b.volume >= MIN_LUMEN * typical)
        .map(|(_, b)| b)
        .collect();
    let open: f64 = cavities.iter().map(|b| b.volume).sum();
    let largest = cavities.iter().map(|b| b.volume).fold(0.0, f64::max);
    let middle = tissue.centre();
    let size = if D == 2 {
        (tissue.volume / pi).sqrt()
    } else {
        (0.75 * tissue.volume / pi).cbrt()
    };
    let (mut offset, mut thickness, mut thickness_cv) = (0.0, 0.0, 0.0);
    if open > 0.0 {
        let c: [f64; D] =
            std::array::from_fn(|d| cavities.iter().map(|b| b.sum[d]).sum::<f64>() / open);
        offset = norm::<D>(&std::array::from_fn(|d| c[d] - middle[d])) / size;
        let kept: std::collections::HashSet<u32> = blobs
            .iter()
            .filter(|(id, b)| is_lumen.contains(id) && b.volume >= MIN_LUMEN * typical)
            .map(|(&id, _)| id)
            .collect();
        let mut gap: Vec<f64> = sites
            .iter()
            .map(|l| if kept.contains(l) { 0.0 } else { f64::INFINITY })
            .collect();
        distance_squared(&mut gap, &wide);
        let walls: Vec<f64> = (0..sites.len())
            .filter(|&q| {
                sites[q] != 0
                    && !is_lumen.contains(&sites[q])
                    && (0..D).any(|d| sites[q - to[d]] == 0 || sites[q + to[d]] == 0)
            })
            .map(|q| gap[q].sqrt() / diameter)
            .collect();
        (thickness, thickness_cv) = (mean(&walls), cv(&walls));
    }
    let round = if D == 2 {
        2.0 * (pi * tissue.volume).sqrt()
    } else {
        pi.cbrt() * (6.0 * tissue.volume).powf(2.0 / 3.0)
    };
    let clusters = pieces(&sites, &wide, |_, _| true).1.len();

    let mut out = vec![
        (cells.len() as f64).ln(),
        cv(&volumes),
        elongation[elongation.len() / 2],
        mean(&pointing),
        share(&|b| b.lumen > 0.0),
        share(&|b| b.matrix > 0.0),
        share(&|b| b.lumen > 0.0 && b.matrix > 0.0),
        open / tissue.volume,
        (cavities.len() as f64).ln_1p(),
        if open > 0.0 { largest / open } else { 0.0 },
        offset,
        thickness,
        thickness_cv,
        round / surface,
        tissue.axes().0,
        (clusters as f64).ln(),
    ];
    if n_types > 1 {
        let kind = |id: u32| type_of.get(&id).copied().filter(|&t| t < n_types);
        let mut per = vec![[0.0; 4]; n_types]; // cells, like, all, lining
        for (id, b) in &cells {
            let t = kind(*id).ok_or_else(|| format!("cell {id} has no valid type"))?;
            per[t][0] += 1.0;
            per[t][3] += f64::from(u8::from(b.lumen > 0.0));
        }
        for (&(a, b), &area) in &touching {
            if let (Some(s), Some(t)) = (kind(a), kind(b)) {
                per[s][1] += if s == t { area } else { 0.0 };
                per[s][2] += area;
            }
        }
        let ratio = |a: f64, b: f64| if b > 0.0 { a / b } else { 0.0 };
        out.extend(per.iter().map(|p| p[0] / cells.len() as f64));
        out.extend(per.iter().map(|p| ratio(p[1], p[2])));
        out.extend(per.iter().map(|p| ratio(p[3], p[0])));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A disc cut into `n` wedges around a round lumen, shifted by `shift`.
    fn ring(outer: f64, inner: f64, n: u32, shift: f64) -> (Vec<u32>, [usize; 2]) {
        let side = (2.0 * outer) as usize + 5;
        let c = side as f64 / 2.0;
        let labels = (0..side * side)
            .map(|q| {
                let (x, y) = ((q / side) as f64 - c, (q % side) as f64 - c);
                if x.hypot(y) > outer {
                    0
                } else if (x - shift).hypot(y) < inner {
                    n + 1
                } else {
                    1 + ((y.atan2(x) / std::f64::consts::TAU + 0.5) * f64::from(n)) as u32 % n
                }
            })
            .collect();
        (labels, [side, side])
    }

    fn get(stats: &[f64], name: &str) -> f64 {
        stats[NAMES.iter().position(|n| *n == name).unwrap()]
    }

    fn measure(outer: f64, inner: f64, n: u32, shift: f64) -> Vec<f64> {
        let (l, s) = ring(outer, inner, n, shift);
        summarise(&l, s, &[n + 1], &HashMap::new(), 1).unwrap()
    }

    #[test]
    fn a_ring_measures_as_a_ring() {
        let s = measure(60.0, 30.0, 12, 0.0);
        assert!((get(&s, "lumen_fraction") - 0.25).abs() < 0.01);
        assert_eq!(get(&s, "both_contact"), 1.0);
        assert!((get(&s, "log_lumens") - 2f64.ln()).abs() < 1e-9);
        // Wall 30 thick; mean cell area pi (60^2 - 30^2) / 12.
        let diameter = 2.0 * ((60.0f64.powi(2) - 30.0f64.powi(2)) / 12.0).sqrt();
        assert!((get(&s, "wall_thickness") - 30.0 / diameter).abs() < 0.05);
        assert!(get(&s, "wall_thickness_cv") < 0.03 && get(&s, "lumen_offset") < 0.02);
        assert!(
            (get(&s, "tissue_sphericity") - 1.0).abs() < 0.03,
            "{}",
            get(&s, "tissue_sphericity")
        );
        assert!(get(&s, "cell_pointing") > 0.8);
    }

    #[test]
    fn statistics_do_not_depend_on_resolution() {
        let (a, b) = (measure(40.0, 20.0, 10, 5.0), measure(100.0, 50.0, 10, 12.5));
        for (n, (x, y)) in NAMES.iter().zip(a.iter().zip(&b)) {
            assert!((x - y).abs() < 0.06, "{n}: {x} vs {y}");
        }
    }

    #[test]
    fn flat_cells_point_away_and_offsets_show() {
        assert!(get(&measure(60.0, 52.0, 10, 0.0), "cell_pointing") < -0.8);
        let s = measure(60.0, 25.0, 12, 20.0);
        assert!(get(&s, "lumen_offset") > 0.2 && get(&s, "wall_thickness_cv") > 0.3);
    }

    #[test]
    fn a_solid_ball_is_finite_everywhere() {
        let (mut l, s) = ring(30.0, 0.0, 6, 0.0);
        l.iter_mut().for_each(|x| *x = (*x).min(6));
        let v = summarise(&l, s, &[], &HashMap::new(), 1).unwrap();
        assert!(v.iter().all(|x| x.is_finite()));
        assert_eq!(get(&v, "lumen_fraction"), 0.0);
    }

    #[test]
    fn distances_match_brute_force() {
        let shape = [9usize, 11, 7];
        let seeds = [5usize, 130, 411];
        let mut f = vec![f64::INFINITY; 9 * 11 * 7];
        seeds.iter().for_each(|&q| f[q] = 0.0);
        distance_squared(&mut f, &shape);
        let at = |q: usize| [q / 77, q / 7 % 11, q % 7].map(|c| c as f64);
        for (q, &got) in f.iter().enumerate() {
            let want = seeds
                .iter()
                .map(|&s| {
                    at(q)
                        .iter()
                        .zip(at(s))
                        .map(|(a, b)| (a - b).powi(2))
                        .sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            assert_eq!(got, want, "site {q}");
        }
    }
}
