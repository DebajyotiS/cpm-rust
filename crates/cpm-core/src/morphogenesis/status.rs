//! Reasons to distrust a finished run. Reported, never repaired.

use super::summary::pieces;
use super::{Kind, Snapshot};

/// Totals recorded every 50 MCS.
#[derive(Clone, Debug, PartialEq)]
pub struct Moment {
    pub mcs: u64,
    pub cells: usize,
    /// Cells not yet dying, by type.
    pub living: Vec<usize>,
    /// Deaths so far, by type.
    pub deaths: Vec<usize>,
    pub tissue_volume: f64,
    pub lumen_volume: f64,
}

/// A cell smaller than this share of its birth volume counts as lost.
const LOST_SHARE: f64 = 0.25;
/// Relative drift of tissue volume over the second half of the tail above
/// which a run is still changing.
const DRIFT_LIMIT: f64 = 0.05;

#[derive(Clone, Debug, PartialEq)]
pub enum Flag {
    /// No living cell is left.
    Extinct,
    /// The tissue met the border of the box, which then shaped it.
    TouchedEdge,
    /// `max_mcs` ran out before the tissue reached `max_cells`.
    Incomplete { cells: usize },
    /// Squeezed to almost nothing without having been told to die.
    CellLost { id: u32 },
    /// One cell id, several disconnected bodies.
    Fragmented { id: u32 },
    /// The tissue is in several disconnected clusters. This can be a result
    /// rather than a failure.
    Scattered { pieces: usize },
    /// The run ended before this entry of the schedule had taken full effect.
    ChangeMissed { index: usize },
    /// Still swelling or shrinking when the run stopped.
    Unsettled { drift: f64 },
}

impl Flag {
    pub fn kind(&self) -> &'static str {
        match self {
            Flag::Extinct => "Extinct",
            Flag::TouchedEdge => "TouchedEdge",
            Flag::Incomplete { .. } => "Incomplete",
            Flag::CellLost { .. } => "CellLost",
            Flag::Fragmented { .. } => "Fragmented",
            Flag::Scattered { .. } => "Scattered",
            Flag::ChangeMissed { .. } => "ChangeMissed",
            Flag::Unsettled { .. } => "Unsettled",
        }
    }

    /// The number the variant carries, if any.
    pub fn detail(&self) -> Option<f64> {
        match *self {
            Flag::Extinct | Flag::TouchedEdge => None,
            Flag::Incomplete { cells } => Some(cells as f64),
            Flag::CellLost { id } | Flag::Fragmented { id } => Some(f64::from(id)),
            Flag::Scattered { pieces } => Some(pieces as f64),
            Flag::ChangeMissed { index } => Some(index as f64),
            Flag::Unsettled { drift } => Some(drift),
        }
    }
}

pub(super) fn check<const D: usize>(
    last: &Snapshot<D>,
    history: &[Moment],
    touched_edge: bool,
    reached_max_cells: bool,
    tail_mcs: u64,
) -> Vec<Flag> {
    let cells = || last.bodies.iter().filter(|(_, b)| b.kind == Kind::Cell);
    let mut flags = Vec::new();
    if cells().count() == 0 {
        return vec![Flag::Extinct];
    }
    if touched_edge {
        flags.push(Flag::TouchedEdge);
    }
    if !reached_max_cells {
        flags.push(Flag::Incomplete {
            cells: cells().count(),
        });
    }
    for (id, b) in cells() {
        if b.volume < LOST_SHARE * b.birth_volume && !b.dying {
            flags.push(Flag::CellLost { id: *id });
        }
    }
    let (_, owners) = pieces(&last.labels, &last.shape, |a, b| a == b);
    let mut count = std::collections::HashMap::new();
    owners
        .iter()
        .for_each(|&o| *count.entry(o).or_insert(0) += 1);
    for (id, _) in cells() {
        if count.get(id).copied().unwrap_or(0) > 1 {
            flags.push(Flag::Fragmented { id: *id });
        }
    }
    let clusters = pieces(&last.labels, &last.shape, |_, _| true).1.len();
    if clusters > 1 {
        flags.push(Flag::Scattered { pieces: clusters });
    }
    if reached_max_cells && tail_mcs >= 400 {
        let end = history.last().expect("run records the end");
        let from = end.mcs.saturating_sub(tail_mcs / 2);
        if let Some(start) = history.iter().find(|m| m.mcs >= from) {
            let drift = end.tissue_volume / start.tissue_volume - 1.0;
            if drift.abs() > DRIFT_LIMIT {
                flags.push(Flag::Unsettled { drift });
            }
        }
    }
    flags
}
