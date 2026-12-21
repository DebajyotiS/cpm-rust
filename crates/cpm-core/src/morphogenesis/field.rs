//! Diffusing fields: morphogens, nutrients, attractants.
//!
//! Each field is the quasi-steady solution of
//!
//! ```text
//! D lap(c) - (k + u(x)) c + s(x) = 0
//! ```
//!
//! with decay `k`, uptake `u` and secretion `s` from cells, on a grid
//! `coarse` lattice sites apart. Diffusion is taken to be fast next to cell
//! motion, so the field settles between updates; `D` and `k` set the decay
//! length `sqrt(D / k)` in sites, and `s / k` the scale of `c`.
//!
//! Only nodes within `margin` nodes of the tissue's bounding box are solved.
//! The rest hold `boundary`, which is also the value at the region's edge:
//! 0 for a morphogen made by the tissue, the medium level for a nutrient the
//! tissue consumes. Work per update therefore follows the tissue, not the box.
//!
//! Cells act on the field through their centroid: a cell's secretion and its
//! uptake (volume times rate) are spread over the surrounding nodes with
//! linear weights. A cell reads the field at its centroid; chemotaxis follows
//! the gradient there. At `coarse = 4` a cell of a few hundred sites spans
//! one or two nodes, so the field resolves tissue-scale gradients, not
//! gradients across a single cell.

/// One field's physics and its coupling to every cell type.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub name: String,
    /// Diffusion coefficient, sites^2 per MCS.
    pub diffusion: f64,
    /// First-order decay, per MCS.
    pub decay: f64,
    /// Value outside the solved region.
    pub boundary: f64,
    /// Lattice sites per grid spacing.
    pub coarse: usize,
    /// Grid nodes solved beyond the tissue's bounding box.
    pub margin: usize,
    /// Sweeps stop once no node changes by more than this, relative to the
    /// largest value.
    pub tolerance: f64,
    pub max_sweeps: usize,
    /// Per cell type: amount released per MCS by one cell.
    pub secretion: Vec<f64>,
    /// Per cell type: first-order uptake per MCS, per site of cell volume.
    pub uptake: Vec<f64>,
    /// Per cell type: pull up the relative gradient (as `chemotaxis`).
    pub chemotaxis: Vec<f64>,
    /// Concentration at half-maximal sensing.
    pub half: f64,
}

impl Field {
    pub fn validate(&self, n_types: usize) -> Result<(), String> {
        let n = &self.name;
        if self.diffusion.is_nan() || self.diffusion <= 0.0 {
            return Err(format!("field {n}: diffusion must be positive"));
        }
        if self.decay < 0.0 || self.half <= 0.0 || self.tolerance <= 0.0 {
            return Err(format!(
                "field {n}: decay must be >= 0, half and tolerance > 0"
            ));
        }
        if self.coarse == 0 || self.max_sweeps == 0 {
            return Err(format!(
                "field {n}: coarse and max_sweeps must be at least 1"
            ));
        }
        for (what, v) in [
            ("secretion", &self.secretion),
            ("uptake", &self.uptake),
            ("chemotaxis", &self.chemotaxis),
        ] {
            if v.len() != n_types {
                return Err(format!("field {n}: {what} needs one value per cell type"));
            }
            if what != "chemotaxis" && v.iter().any(|&x| x < 0.0) {
                return Err(format!("field {n}: {what} must be non-negative"));
            }
        }
        Ok(())
    }

    pub fn any_chemotaxis(&self) -> bool {
        self.chemotaxis.iter().any(|&x| x != 0.0)
    }
}

/// What one cell contributes to a field.
pub struct Source<const D: usize> {
    pub at: [f64; D],
    /// Amount per MCS.
    pub secretion: f64,
    /// Uptake rate times volume, per MCS.
    pub uptake: f64,
}

/// A field's values, as a snapshot keeps them.
#[derive(Clone, Debug, PartialEq)]
pub struct Values<const D: usize> {
    pub dims: [usize; D],
    pub coarse: usize,
    /// C-order over `dims`.
    pub c: Vec<f64>,
}

/// A field's values on the whole coarse grid.
#[derive(Clone, Debug)]
pub struct Grid<const D: usize> {
    pub dims: [usize; D],
    pub coarse: usize,
    pub c: Vec<f64>,
    /// Region solved last time, inclusive node bounds.
    region: Option<([usize; D], [usize; D])>,
    s: Vec<f64>,
    u: Vec<f64>,
    pub sweeps_last: usize,
}

impl<const D: usize> Grid<D> {
    /// Nodes at lattice positions 0, coarse, 2 coarse, ... covering `lattice`.
    pub fn new(lattice: [usize; D], field: &Field) -> Self {
        let dims = std::array::from_fn(|d| lattice[d].div_ceil(field.coarse) + 1);
        let n = dims.iter().product();
        Self {
            dims,
            coarse: field.coarse,
            c: vec![field.boundary; n],
            region: None,
            s: vec![0.0; n],
            u: vec![0.0; n],
            sweeps_last: 0,
        }
    }

    pub fn values(&self) -> Values<D> {
        Values {
            dims: self.dims,
            coarse: self.coarse,
            c: self.c.clone(),
        }
    }

    fn index(&self, node: [usize; D]) -> usize {
        (0..D).fold(0, |i, d| i * self.dims[d] + node[d])
    }

    /// Lower corner node and linear weights of a lattice point.
    fn corner(&self, x: &[f64; D]) -> ([usize; D], [f64; D]) {
        let mut base = [0usize; D];
        let mut frac = [0.0; D];
        for d in 0..D {
            let g = (x[d] / self.coarse as f64).clamp(0.0, (self.dims[d] - 1) as f64 - 1e-9);
            base[d] = g.floor() as usize;
            frac[d] = g - base[d] as f64;
        }
        (base, frac)
    }

    fn spread(&self, x: &[f64; D], mut visit: impl FnMut(usize, f64)) {
        let (base, frac) = self.corner(x);
        for k in 0..(1usize << D) {
            let mut node = base;
            let mut w = 1.0;
            for d in 0..D {
                if (k >> d) & 1 == 1 {
                    node[d] += 1;
                    w *= frac[d];
                } else {
                    w *= 1.0 - frac[d];
                }
            }
            if w > 0.0 {
                visit(self.index(node), w);
            }
        }
    }

    /// Linear interpolation at a lattice point.
    pub fn sample(&self, x: &[f64; D]) -> f64 {
        let mut v = 0.0;
        self.spread(x, |i, w| v += w * self.c[i]);
        v
    }

    /// Central-difference gradient over one grid spacing, per lattice site.
    pub fn gradient(&self, x: &[f64; D]) -> [f64; D] {
        let h = self.coarse as f64;
        std::array::from_fn(|d| {
            let (mut a, mut b) = (*x, *x);
            a[d] += h;
            b[d] -= h;
            (self.sample(&a) - self.sample(&b)) / (2.0 * h)
        })
    }

    /// Solve around the lattice box `[lo, hi]` (the tissue's extent).
    pub fn solve(&mut self, field: &Field, lo: [f64; D], hi: [f64; D], sources: &[Source<D>]) {
        let h = self.coarse as f64;
        let mut rlo = [0usize; D];
        let mut rhi = [0usize; D];
        for d in 0..D {
            let a = (lo[d] / h).floor() as i64 - field.margin as i64;
            let b = (hi[d] / h).ceil() as i64 + field.margin as i64;
            rlo[d] = a.clamp(1, self.dims[d] as i64 - 2) as usize;
            rhi[d] = b.clamp(1, self.dims[d] as i64 - 2) as usize;
        }
        // Nodes that left the region go back to the boundary value.
        if let Some((plo, phi)) = self.region {
            self.each(plo, phi, |g, node| {
                if (0..D).any(|d| node[d] < rlo[d] || node[d] > rhi[d]) {
                    let i = g.index(node);
                    g.c[i] = field.boundary;
                }
            });
        }
        self.region = Some((rlo, rhi));
        // Sources, as densities per site.
        self.each(rlo, rhi, |g, node| {
            let i = g.index(node);
            g.s[i] = 0.0;
            g.u[i] = 0.0;
        });
        let cell_volume = h.powi(D as i32);
        for src in sources {
            let (s, u) = (src.secretion / cell_volume, src.uptake / cell_volume);
            let mut touched = Vec::with_capacity(1 << D);
            self.spread(&src.at, |i, w| touched.push((i, w)));
            for (i, w) in touched {
                self.s[i] += w * s;
                self.u[i] += w * u;
            }
        }
        let a = field.diffusion / (h * h);
        let stride: [usize; D] = std::array::from_fn(|d| self.dims[d + 1..].iter().product());
        const OMEGA: f64 = 1.6;
        let mut sweeps = 0;
        while sweeps < field.max_sweeps {
            sweeps += 1;
            let (mut change, mut top) = (0.0f64, 0.0f64);
            self.each(rlo, rhi, |g, node| {
                let i = g.index(node);
                let mut around = 0.0;
                for d in 0..D {
                    around += g.c[i + stride[d]] + g.c[i - stride[d]];
                }
                let target = (a * around + g.s[i]) / (2.0 * D as f64 * a + field.decay + g.u[i]);
                let next = g.c[i] + OMEGA * (target - g.c[i]);
                change = change.max((next - g.c[i]).abs());
                top = top.max(next.abs());
                g.c[i] = next;
            });
            if change <= field.tolerance * top.max(1e-300) {
                break;
            }
        }
        self.sweeps_last = sweeps;
    }

    fn each(&mut self, lo: [usize; D], hi: [usize; D], mut f: impl FnMut(&mut Self, [usize; D])) {
        let mut node = lo;
        loop {
            f(self, node);
            let mut d = D;
            loop {
                if d == 0 {
                    return;
                }
                d -= 1;
                if node[d] < hi[d] {
                    node[d] += 1;
                    break;
                }
                node[d] = lo[d];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(coarse: usize, diffusion: f64, decay: f64) -> Field {
        Field {
            name: "f".into(),
            diffusion,
            decay,
            boundary: 0.0,
            coarse,
            margin: 1000,
            tolerance: 1e-10,
            max_sweeps: 20_000,
            secretion: vec![],
            uptake: vec![],
            chemotaxis: vec![],
            half: 1.0,
        }
    }

    /// A point source in 3D: c(r) = S exp(-r / lambda) / (4 pi D r).
    #[test]
    fn point_source_matches_the_greens_function() {
        for coarse in [1usize, 4] {
            // Decay length 10 grid spacings; the zero boundary is 3 of them away.
            let (d, k, s) = ((coarse * coarse) as f64, 0.01, 1.0);
            let f = field(coarse, d, k);
            let side = 60 * coarse;
            let mut g = Grid::<3>::new([side; 3], &f);
            let centre = [(side / 2) as f64; 3];
            let src = [Source {
                at: centre,
                secretion: s,
                uptake: 0.0,
            }];
            g.solve(&f, centre, centre, &src);
            let lambda = (d / k).sqrt();
            for r in [4.0, 8.0, 16.0] {
                let r = r * coarse as f64;
                let x = [centre[0] + r, centre[1], centre[2]];
                let want = s * (-r / lambda).exp() / (4.0 * std::f64::consts::PI * d * r);
                let got = g.sample(&x);
                assert!(
                    (got / want - 1.0).abs() < 0.08,
                    "coarse {coarse}, r {r}: {got} vs {want}"
                );
            }
        }
    }

    /// With no sources and no decay the field is the boundary value.
    #[test]
    fn empty_field_holds_the_boundary() {
        let mut f = field(2, 1.0, 0.0);
        f.boundary = 3.0;
        let mut g = Grid::<2>::new([80, 80], &f);
        g.solve(&f, [30.0, 30.0], [50.0, 50.0], &[]);
        assert!(g.c.iter().all(|&c| (c - 3.0).abs() < 1e-9));
    }

    /// A consuming blob lowers the field inside it, and the gradient points
    /// outward, towards supply.
    #[test]
    fn uptake_makes_a_sink() {
        let mut f = field(2, 1.0, 0.0);
        f.boundary = 1.0;
        f.margin = 10;
        let mut g = Grid::<2>::new([100, 100], &f);
        let c = [50.0, 50.0];
        let src = [Source {
            at: c,
            secretion: 0.0,
            uptake: 50.0,
        }];
        g.solve(&f, [45.0, 45.0], [55.0, 55.0], &src);
        assert!(g.sample(&c) < 0.7 * g.sample(&[70.0, 50.0]));
        assert!(g.gradient(&[56.0, 50.0])[0] > 0.0);
    }

    /// The region follows the tissue: nodes it leaves return to the boundary.
    #[test]
    fn region_moves_with_the_tissue() {
        let mut f = field(2, 1.0, 0.1);
        f.margin = 2;
        let mut g = Grid::<2>::new([100, 100], &f);
        let src = |x: f64| {
            [Source {
                at: [x, 50.0],
                secretion: 5.0,
                uptake: 0.0,
            }]
        };
        g.solve(&f, [20.0, 50.0], [20.0, 50.0], &src(20.0));
        assert!(g.sample(&[20.0, 50.0]) > 0.0);
        g.solve(&f, [80.0, 50.0], [80.0, 50.0], &src(80.0));
        assert_eq!(g.sample(&[20.0, 50.0]), 0.0);
        assert!(g.sample(&[80.0, 50.0]) > 0.0);
    }
}
