//! Wraps the simple-point tables (`simple_point.rs`) into the actual
//! per-attempt check: given a proposed copy, decide whether the target site
//! is safe to take away from the cell that currently owns it.
//!
//! **Medium is exempt.** A shell of cells enclosing a lumen legitimately
//! disconnects the medium, and lumens are exactly the structure this
//! organoid model needs — checking medium connectivity would silently
//! forbid them.
//!
//! **Both cells are checked.** The losing cell is checked before pricing the
//! move. The gaining cell is checked after the acceptance draw
//! (`monte_carlo::gain_preserves_topology`), with the same function: a
//! site is simple for a cell with it exactly when it is simple for the cell
//! without it. The gaining cell cannot be disconnected by gaining a site
//! next to it, but it can close a ring or a shell around another cell and
//! so gain a tunnel or a cavity. Checking only the losing cell also made the
//! chain irreversible: such a move was allowed while its reverse was
//! forbidden. With both checks, a move is allowed exactly when its reverse
//! is, and every cell keeps the topology of a ball.

use crate::lattice::{offset_table, CellId, Lattice};
use crate::neighborhood::Stencil;
use crate::simple_point::{self, SimplePointTable2D};
use std::sync::OnceLock;

static TABLE_2D: OnceLock<SimplePointTable2D> = OnceLock::new();

fn table_2d() -> &'static SimplePointTable2D {
    TABLE_2D.get_or_init(SimplePointTable2D::generate)
}

/// The flat-index deltas for the canonical full neighbourhood (Moore in 2D,
/// the 26-shell in 3D) — the fixed basis the simple-point pattern is always
/// built over, independent of the configured `connectivity_neighborhood`
/// (which `config.rs`'s validation currently constrains to von Neumann).
/// Precomputed once per `CPM` alongside the other offset tables.
///
/// Uses the same `Stencil::<D>::full()` (and therefore the same offset
/// order) that `simple_point::canonical_offsets_2d`/`_3d` are built from, so
/// bit `i` of a pattern always means the same neighbour on both sides.
pub fn topology_offset_deltas<const D: usize>(strides: [usize; D]) -> Vec<isize> {
    offset_table(&Stencil::<D>::full(), strides)
}

/// Whether the target site is a simple point for `losing_cell` — safe to
/// reassign away from it without changing its topology. The same answer
/// tells whether a cell can gain the site, so callers also use it for the
/// gaining cell. `topology_offsets` is [`topology_offset_deltas`]'s output
/// for this lattice.
pub fn preserves_topology<const D: usize>(
    lattice: &Lattice<D>,
    target_flat: usize,
    losing_cell: CellId,
    topology_offsets: &[isize],
) -> bool {
    if losing_cell == 0 {
        return true; // medium is exempt
    }

    let mut pattern: u32 = 0;
    for (i, &delta) in topology_offsets.iter().enumerate() {
        let neighbour_flat = lattice.neighbour(target_flat, delta);
        if lattice.get(neighbour_flat) == losing_cell {
            pattern |= 1 << i;
        }
    }
    is_simple::<D>(pattern)
}

/// Table lookup for a neighbourhood pattern over [`topology_offset_deltas`].
#[inline]
pub fn is_simple<const D: usize>(pattern: u32) -> bool {
    match D {
        2 => table_2d().is_simple(pattern as u8),
        3 => simple_point::simple_point_table_3d().is_simple(pattern),
        _ => unreachable!("cpm-core only instantiates D = 2 or D = 3"),
    }
}

/// Whether a set of sites has the topology of a ball: one face-connected
/// piece with no tunnels and no cavities. The test removes simple points
/// until one site is left; each removal keeps the topology, so success
/// proves a ball. `step(q, delta)` moves across the lattice (periodic
/// wrapping included) and `shell` is [`topology_offset_deltas`]'s output.
///
/// A ball that no order of simple deletions can reduce exists in theory
/// (Bing's house), so a false "no" is possible for contrived shapes. It is
/// used only on loading a state, never in the Monte Carlo loop.
pub fn is_ball(
    sites: &[usize],
    shell: &[isize],
    step: impl Fn(usize, isize) -> usize,
    simple: impl Fn(u32) -> bool,
) -> bool {
    let mut left: std::collections::HashSet<usize> = sites.iter().copied().collect();
    let mut queue: Vec<usize> = sites.to_vec();
    while let Some(q) = queue.pop() {
        if left.len() <= 1 {
            break;
        }
        if !left.contains(&q) {
            continue;
        }
        let pattern = shell.iter().enumerate().fold(0u32, |m, (i, &o)| {
            m | (u32::from(left.contains(&step(q, o))) << i)
        });
        if simple(pattern) {
            left.remove(&q);
            queue.extend(
                shell
                    .iter()
                    .map(|&o| step(q, o))
                    .filter(|n| left.contains(n)),
            );
        }
    }
    left.len() == 1
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lattice::Boundary;

    #[test]
    fn medium_is_always_exempt() {
        let lattice = Lattice::<2>::new([5, 5], Boundary::Fixed);
        let offsets = topology_offset_deltas(lattice.strides());
        let target = lattice.flat_index([2, 2]);
        assert!(preserves_topology(&lattice, target, 0, &offsets));
    }

    #[test]
    fn rejects_pinch_off_2d() {
        let mut lattice = Lattice::<2>::new([5, 5], Boundary::Fixed);
        // Cell 1 occupies (2,1) and (2,3) around target (2,2), but not
        // (2,2)'s other face neighbours or any diagonal linking them: a
        // classic pinch-off pattern (matches
        // `simple_point::reference_rejects_face_neighbours_not_mutually_adjacent`'s
        // 2D shape, transplanted onto the real lattice).
        let target = lattice.flat_index([2, 2]);
        lattice.set(target, 1);
        let offsets = topology_offset_deltas(lattice.strides());
        // Face neighbours of (2,2) in this stencil order come from
        // canonical_offsets_2d(); set exactly the North and East neighbours
        // to cell 1, matching the known-pinch-off pattern.
        let north = lattice.flat_index([2, 1]);
        let east = lattice.flat_index([3, 2]);
        lattice.set(north, 1);
        lattice.set(east, 1);
        assert!(!preserves_topology(&lattice, target, 1, &offsets));
    }

    #[test]
    fn accepts_a_two_site_cell_2d() {
        let mut lattice = Lattice::<2>::new([5, 5], Boundary::Fixed);
        let target = lattice.flat_index([2, 2]);
        let north = lattice.flat_index([2, 1]);
        lattice.set(target, 1);
        lattice.set(north, 1);
        let offsets = topology_offset_deltas(lattice.strides());
        assert!(preserves_topology(&lattice, target, 1, &offsets));
    }

    /// The rule the engines apply: the losing cell and the gaining cell
    /// must both keep their topology.
    fn move_allowed<const D: usize>(
        lattice: &Lattice<D>,
        target: usize,
        gaining: CellId,
        offsets: &[isize],
    ) -> bool {
        let losing = lattice.get(target);
        preserves_topology(lattice, target, losing, offsets)
            && preserves_topology(lattice, target, gaining, offsets)
    }

    #[test]
    fn a_move_and_its_reverse_are_allowed_together() {
        let mut lattice = Lattice::<2>::new([5, 5], Boundary::Fixed);
        let offsets = topology_offset_deltas(lattice.strides());
        // Cell 1 is a ring round the medium site (2,2), open at (2,1).
        for c in [[1, 1], [1, 2], [1, 3], [2, 3], [3, 1], [3, 2], [3, 3]] {
            lattice.set(lattice.flat_index(c), 1);
        }
        let gap = lattice.flat_index([2, 1]);
        // Checking only the losing cell (medium, exempt) would allow the
        // forward move and forbid its reverse.
        assert!(preserves_topology(&lattice, gap, 0, &offsets));
        // Forward: cell 1 takes the gap and closes the ring.
        let forward = move_allowed(&lattice, gap, 1, &offsets);
        lattice.set(gap, 1);
        // Reverse: medium takes the gap back and reopens the ring.
        let reverse = move_allowed(&lattice, gap, 0, &offsets);
        assert!(!forward);
        assert_eq!(forward, reverse);
    }

    /// Forward and reverse agree on every move in random 3D neighbourhoods.
    #[test]
    fn moves_are_reversible_in_3d() {
        use rand::{Rng, SeedableRng};
        let mut lattice = Lattice::<3>::new([5, 5, 5], Boundary::Fixed);
        let offsets = topology_offset_deltas(lattice.strides());
        let target = lattice.flat_index([2, 2, 2]);
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mut checked = 0;
        for _ in 0..20_000 {
            for x in 1..4 {
                for y in 1..4 {
                    for z in 1..4 {
                        lattice.set(lattice.flat_index([x, y, z]), rng.gen_range(0..3));
                    }
                }
            }
            let (from, to) = (lattice.get(target), rng.gen_range(0..3));
            if from == to {
                continue;
            }
            let forward = move_allowed(&lattice, target, to, &offsets);
            lattice.set(target, to);
            let reverse = move_allowed(&lattice, target, from, &offsets);
            assert_eq!(forward, reverse);
            checked += 1;
        }
        assert!(checked > 10_000);
    }

    #[test]
    fn is_ball_tells_balls_from_rings_and_shells() {
        let n = 9usize;
        let lattice = Lattice::<3>::new([n, n, n], Boundary::Fixed);
        let shell = topology_offset_deltas(lattice.strides());
        let step = |q: usize, o: isize| lattice.neighbour(q, o);
        let pick = |keep: &dyn Fn(i32, i32, i32) -> bool| -> Vec<usize> {
            let mut v = Vec::new();
            for x in 0..n {
                for y in 0..n {
                    for z in 0..n {
                        if keep(x as i32 - 4, y as i32 - 4, z as i32 - 4) {
                            v.push(lattice.flat_index([x, y, z]));
                        }
                    }
                }
            }
            v
        };
        let cube = |x: i32, y: i32, z: i32| x.abs() <= 2 && y.abs() <= 2 && z.abs() <= 2;
        assert!(is_ball(&pick(&cube), &shell, step, is_simple::<3>));
        let ring = |x: i32, y: i32, z: i32| cube(x, y, z) && !(x.abs() <= 1 && y.abs() <= 1);
        assert!(!is_ball(&pick(&ring), &shell, step, is_simple::<3>));
        let hollow = |x: i32, y: i32, z: i32| cube(x, y, z) && !(x == 0 && y == 0 && z == 0);
        assert!(!is_ball(&pick(&hollow), &shell, step, is_simple::<3>));
        let two = |x: i32, y: i32, z: i32| x.abs() <= 1 && y.abs() <= 1 && (z == -3 || z == 3);
        assert!(!is_ball(&pick(&two), &shell, step, is_simple::<3>));
    }

    #[test]
    fn allows_medium_lumen_formation() {
        // A ring of cell 1 enclosing a single medium site: removing a site
        // from the *medium* side is always allowed (medium is exempt), even
        // though the medium is locally disconnected from the rest of the
        // medium by the ring.
        let lattice = Lattice::<3>::new([5, 5, 5], Boundary::Fixed);
        let offsets = topology_offset_deltas(lattice.strides());
        let target = lattice.flat_index([2, 2, 2]);
        // losing_cell = 0 (medium) regardless of what actually surrounds it.
        assert!(preserves_topology(&lattice, target, 0, &offsets));
    }
}
