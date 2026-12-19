//! Parameters that change during a run.
//!
//! Every time is in MCS. A change takes hold at the first update (every
//! `update_every` MCS) on or after its time, draws no random numbers, and
//! leaves existing state alone: damage, lumens and cells stay as they are.
//! Up to that point a run matches the unscheduled one with the same seed.

use super::{TissueModel, SHARED};

/// Parameters that are yes or no, and so cannot be ramped.
pub const SWITCHES: &[&str] = &["divides", "antigen_driven", "seals_lumens", "polarity_cue"];

/// Read once when a run is set up, or part of the sampler.
const FIXED: &[&str] = &[
    "update_every",
    "wide_stencil",
    "uniform_proposal",
    "nucleus_fraction",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    /// One of [`SHARED`].
    Shared,
    /// A parameter of one cell type.
    Type(usize),
    /// The contact energy between two types; the name is `adhesion`.
    Pair(usize, usize),
}

/// The moment `at` counts from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Since {
    Start,
    /// When the tissue reached `max_cells`.
    MaxCells,
    /// When the first recruits arrived.
    Recruits,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Change {
    pub target: Target,
    pub name: String,
    pub value: f64,
    pub at: f64,
    pub since: Since,
    /// MCS over which the old value moves linearly to the new one.
    pub ramp: f64,
}

impl Change {
    pub fn is_switch(&self) -> bool {
        SWITCHES.contains(&self.name.as_str())
    }

    /// Whether two changes act on the same number.
    fn same_parameter(&self, other: &Self) -> bool {
        // `j_cell_cell` of a type is the diagonal of the adhesion matrix.
        let key = |c: &Self| match c.target {
            Target::Type(t) if c.name == "j_cell_cell" => (Target::Pair(t, t), "adhesion".into()),
            Target::Pair(a, b) => (Target::Pair(a.min(b), a.max(b)), c.name.clone()),
            target => (target, c.name.clone()),
        };
        key(self) == key(other)
    }

    fn read(&self, model: &TissueModel) -> f64 {
        match self.target {
            Target::Shared => model.shared().get(&self.name).expect("validated"),
            Target::Type(t) => model.types[t].get(&self.name).expect("validated"),
            Target::Pair(a, b) => model.adhesion[a][b],
        }
    }

    fn write(&self, model: &mut TissueModel, value: f64) -> Result<(), String> {
        match self.target {
            Target::Shared => model.set_shared(&self.name, value)?,
            Target::Type(t) if self.name == "j_cell_cell" => model.set_adhesion(t, t, value),
            Target::Type(t) => model.types[t].set(&self.name, value)?,
            Target::Pair(a, b) => model.set_adhesion(a, b, value),
        }
        Ok(())
    }

    fn validate(&self, model: &TissueModel) -> Result<(), String> {
        let name = self.name.as_str();
        let n = model.types.len();
        if FIXED.contains(&name) {
            return Err(format!("{name} is fixed for a whole run"));
        }
        match self.target {
            Target::Shared if !SHARED.contains(&name) => {
                return Err(format!("{name} belongs to a cell type, not to shared"));
            }
            Target::Type(_) if SHARED.contains(&name) => {
                return Err(format!("{name} is shared by all cell types"));
            }
            Target::Type(t) if t >= n => return Err("no such cell type".into()),
            Target::Pair(a, b) if a >= n || b >= n => return Err("no such cell type".into()),
            Target::Pair(..) if name != "adhesion" => {
                return Err(format!("a pair of types has only adhesion, not {name}"));
            }
            _ => {}
        }
        if !self.value.is_finite() || !(self.at >= 0.0 && self.ramp >= 0.0) {
            return Err(format!("{name}: needs a finite value, and at, ramp >= 0"));
        }
        if !(self.at.is_finite() && self.ramp.is_finite()) {
            return Err(format!("{name}: at and ramp must be finite"));
        }
        if self.is_switch() && (self.ramp > 0.0 || ![0.0, 1.0].contains(&self.value)) {
            return Err(format!("{name} is a switch: use 0 or 1 and no ramp"));
        }
        if self.since == Since::Recruits && model.recruits.is_empty() {
            return Err(format!("{name}: waits for recruits, but there are none"));
        }
        let mut after = model.clone();
        after.schedule.clear();
        self.write(&mut after, self.value)?;
        after.validate()
    }
}

pub fn validate(model: &TissueModel) -> Result<(), String> {
    for (i, c) in model.schedule.iter().enumerate() {
        c.validate(model)
            .map_err(|e| format!("schedule[{i}]: {e}"))?;
        let clash = |o: &Change| o.since == c.since && o.at == c.at && o.same_parameter(c);
        if model.schedule[..i].iter().any(clash) {
            return Err(format!("schedule[{i}]: {} is set twice at once", c.name));
        }
    }
    Ok(())
}

/// When each reference point happened, if it has.
#[derive(Clone, Copy, Debug, Default)]
pub struct Landmarks {
    pub max_cells: Option<u64>,
    pub recruits: Option<u64>,
}

impl Landmarks {
    fn of(&self, since: Since) -> Option<u64> {
        match since {
            Since::Start => Some(0),
            Since::MaxCells => self.max_cells,
            Since::Recruits => self.recruits,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum State {
    Waiting,
    Ramping { from: f64 },
    Done,
}

/// Progress of one run through its schedule.
#[derive(Clone, Debug)]
pub struct Progress {
    states: Vec<State>,
    /// MCS at which each change took hold.
    pub started: Vec<Option<u64>>,
}

impl Progress {
    pub fn new(model: &TissueModel) -> Self {
        Self {
            states: vec![State::Waiting; model.schedule.len()],
            started: vec![None; model.schedule.len()],
        }
    }

    /// Changes that had not reached their value when the run ended.
    pub fn unfinished(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.states.len()).filter(|&i| !matches!(self.states[i], State::Done))
    }

    /// Bring `model` up to date. Returns whether anything changed.
    pub fn advance(&mut self, model: &mut TissueModel, mcs: u64, marks: &Landmarks) -> bool {
        let now = mcs as f64;
        let due = |c: &Change| marks.of(c.since).map(|m| m as f64 + c.at);
        let schedule = std::mem::take(&mut model.schedule);
        let mut fresh: Vec<usize> = (0..schedule.len())
            .filter(|&i| matches!(self.states[i], State::Waiting))
            .filter(|&i| due(&schedule[i]).is_some_and(|t| now >= t))
            .collect();
        // When several fall due at one update, the latest one wins.
        fresh.sort_by(|&i, &j| {
            due(&schedule[i])
                .partial_cmp(&due(&schedule[j]))
                .expect("finite")
        });
        let mut changed = false;
        for (i, c) in schedule.iter().enumerate() {
            changed |= self.step(i, c, model, now, due(c));
        }
        for i in fresh {
            for j in 0..schedule.len() {
                if schedule[j].same_parameter(&schedule[i])
                    && matches!(self.states[j], State::Ramping { .. })
                {
                    self.states[j] = State::Done;
                }
            }
            let from = schedule[i].read(model);
            self.started[i] = Some(mcs);
            self.states[i] = State::Ramping { from };
            changed |= self.step(i, &schedule[i], model, now, due(&schedule[i]));
        }
        model.schedule = schedule;
        changed
    }

    fn step(
        &mut self,
        i: usize,
        c: &Change,
        model: &mut TissueModel,
        now: f64,
        due: Option<f64>,
    ) -> bool {
        let (State::Ramping { from }, Some(due)) = (self.states[i], due) else {
            return false;
        };
        let done = now >= due + c.ramp;
        let value = if done {
            self.states[i] = State::Done;
            c.value
        } else {
            from + (c.value - from) * (now - due) / c.ramp
        };
        c.write(model, value).expect("validated before the run");
        true
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Params, Recruits};
    use super::*;

    fn change(name: &str, value: f64, at: f64, ramp: f64) -> Change {
        Change {
            target: Target::Type(0),
            name: name.into(),
            value,
            at,
            since: Since::Start,
            ramp,
        }
    }

    fn model(schedule: Vec<Change>) -> TissueModel {
        TissueModel {
            schedule,
            ..TissueModel::single(Params::default())
        }
    }

    fn trace(m: &TissueModel, read: &str, times: &[u64]) -> Vec<f64> {
        let (mut live, mut p) = (m.clone(), Progress::new(m));
        times
            .iter()
            .map(|&t| {
                p.advance(&mut live, t, &Landmarks::default());
                live.types[0].get(read).unwrap()
            })
            .collect()
    }

    #[test]
    fn steps_ramps_and_takes_over() {
        let on_off = vec![
            change("kill_rate", 1.0, 10.0, 0.0),
            change("kill_rate", 0.0, 20.0, 0.0),
        ];
        let seen = trace(&model(on_off), "kill_rate", &[0, 5, 10, 15, 20]);
        assert_eq!(seen, [0.0, 0.0, 1.0, 1.0, 0.0]);

        let overtaken = vec![
            change("kill_rate", 1.0, 0.0, 100.0),
            change("kill_rate", 0.0, 50.0, 50.0),
        ];
        let seen = trace(&model(overtaken), "kill_rate", &[0, 25, 50, 75, 100, 200]);
        assert_eq!(seen, [0.0, 0.25, 0.5, 0.25, 0.0, 0.0]);
    }

    #[test]
    fn adhesion_stays_consistent() {
        let m = model(vec![change("j_cell_cell", 3.0, 0.0, 10.0)]);
        let (mut live, mut p) = (m.clone(), Progress::new(&m));
        for t in [0, 5, 10] {
            p.advance(&mut live, t, &Landmarks::default());
            live.validate().unwrap();
        }
        assert_eq!(live.adhesion[0][0], 3.0);
        assert_eq!(p.unfinished().count(), 0);
    }

    #[test]
    fn nonsense_is_refused() {
        let bad = [
            change("no_such_thing", 1.0, 0.0, 0.0),
            change("wide_stencil", 0.0, 0.0, 0.0),
            change("matrix_elasticity", 1.0, 0.0, 0.0),
            change("kill_rate", -1.0, 0.0, 0.0),
            change("kill_rate", 1.0, -5.0, 0.0),
            change("divides", 0.0, 0.0, 10.0),
            change("divides", 0.5, 0.0, 0.0),
        ];
        for c in bad {
            let name = c.name.clone();
            assert!(model(vec![c]).validate().is_err(), "{name}");
        }
        let twice = vec![
            change("kill_rate", 1.0, 5.0, 0.0),
            change("kill_rate", 2.0, 5.0, 0.0),
        ];
        assert!(model(twice).validate().is_err());
        let mut waiting = model(vec![Change {
            since: Since::Recruits,
            ..change("kill_rate", 1.0, 0.0, 0.0)
        }]);
        assert!(waiting.validate().is_err());
        waiting.recruits = vec![Recruits {
            type_index: 0,
            count: 1,
            after_mcs: 5,
        }];
        assert!(waiting.validate().is_ok());
    }
}
