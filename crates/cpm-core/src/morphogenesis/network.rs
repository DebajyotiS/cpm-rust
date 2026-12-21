//! Intracellular networks: stochastic Boolean (MaBoSS) and ODE (SBML).
//!
//! A [`Network`] runs inside every cell of the types it is attached to. Each
//! `update_every` MCS the engine sets the network's inputs from what the cell
//! observes, advances it by `update_every * time_per_mcs` network time units,
//! and reads its outputs into the cell's multipliers or actions.
//!
//! Boolean networks follow MaBoSS: every node flips 0 -> 1 at `rate_up` and
//! 1 -> 0 at `rate_down`, each an expression of the current state, `$`
//! parameters and `@logic`, simulated exactly with Gillespie's algorithm.
//! Up to 64 nodes; the state of a cell is one `u64`.
//!
//! ODE networks integrate `dx/dt = f(x, p)` per cell with classical RK4.
//! [`OdeNet`] takes the right-hand sides as expressions; SBML models are
//! turned into that form in Python (`cpm.OdeNetwork.from_sbml`).

use crate::rng::Rng;
use rand::Rng as _;

// ---- expressions ---------------------------------------------------------

/// A parsed expression over network symbols. Booleans are 1 and 0.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Num(f64),
    /// Boolean node `i` (its bit) or ODE species `i`.
    State(usize),
    /// `$` parameter (Boolean) or named parameter (ODE).
    Var(usize),
    /// `@logic` of the node whose rate is being evaluated.
    Logic,
    Unary(char, Box<Expr>),
    Binary(Op, Box<Expr>, Box<Expr>),
    Cond(Box<Expr>, Box<Expr>, Box<Expr>),
    Call(Func, Vec<Expr>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Or,
    Xor,
    And,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Func {
    Exp,
    Ln,
    Log10,
    Sqrt,
    Abs,
    Pow,
    Min,
    Max,
    Floor,
    Ceil,
}

impl Func {
    fn parse(name: &str) -> Option<(Self, usize)> {
        Some(match name {
            "exp" => (Self::Exp, 1),
            "ln" => (Self::Ln, 1),
            "log10" => (Self::Log10, 1),
            "sqrt" => (Self::Sqrt, 1),
            "abs" => (Self::Abs, 1),
            "pow" => (Self::Pow, 2),
            "min" => (Self::Min, 2),
            "max" => (Self::Max, 2),
            "floor" => (Self::Floor, 1),
            "ceil" => (Self::Ceil, 1),
            _ => return None,
        })
    }
}

/// Values an expression reads.
pub struct Env<'a> {
    pub state: State<'a>,
    pub vars: &'a [f64],
    pub logic: f64,
}

#[derive(Clone, Copy)]
pub enum State<'a> {
    Bits(u64),
    Values(&'a [f64]),
}

fn truth(x: f64) -> bool {
    x != 0.0
}

fn bool_f(b: bool) -> f64 {
    if b {
        1.0
    } else {
        0.0
    }
}

impl Expr {
    pub fn eval(&self, env: &Env) -> f64 {
        match self {
            Expr::Num(x) => *x,
            Expr::State(i) => match env.state {
                State::Bits(b) => ((b >> i) & 1) as f64,
                State::Values(v) => v[*i],
            },
            Expr::Var(i) => env.vars[*i],
            Expr::Logic => env.logic,
            Expr::Unary(op, a) => {
                let x = a.eval(env);
                match op {
                    '!' => bool_f(!truth(x)),
                    '-' => -x,
                    _ => x,
                }
            }
            Expr::Binary(op, a, b) => {
                let x = a.eval(env);
                // Short-circuit the logical operators.
                match op {
                    Op::And if !truth(x) => return 0.0,
                    Op::Or if truth(x) => return 1.0,
                    _ => {}
                }
                let y = b.eval(env);
                match op {
                    Op::Or | Op::And => bool_f(truth(y)),
                    Op::Xor => bool_f(truth(x) != truth(y)),
                    Op::Eq => bool_f(x == y),
                    Op::Ne => bool_f(x != y),
                    Op::Lt => bool_f(x < y),
                    Op::Gt => bool_f(x > y),
                    Op::Le => bool_f(x <= y),
                    Op::Ge => bool_f(x >= y),
                    Op::Add => x + y,
                    Op::Sub => x - y,
                    Op::Mul => x * y,
                    Op::Div => x / y,
                    Op::Pow => x.powf(y),
                }
            }
            Expr::Cond(c, a, b) => {
                if truth(c.eval(env)) {
                    a.eval(env)
                } else {
                    b.eval(env)
                }
            }
            Expr::Call(f, args) => {
                let a = args[0].eval(env);
                let b = || args[1].eval(env);
                match f {
                    Func::Exp => a.exp(),
                    Func::Ln => a.ln(),
                    Func::Log10 => a.log10(),
                    Func::Sqrt => a.sqrt(),
                    Func::Abs => a.abs(),
                    Func::Pow => a.powf(b()),
                    Func::Min => a.min(b()),
                    Func::Max => a.max(b()),
                    Func::Floor => a.floor(),
                    Func::Ceil => a.ceil(),
                }
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Dollar(String),
    At(String),
    Sym(&'static str),
}

const SYMBOLS: &[&str] = &[
    "&&", "||", "==", "!=", "<=", ">=", "&", "|", "!", "^", "<", ">", "+", "-", "*", "/", "(", ")",
    "?", ":", ",",
];

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let c: Vec<char> = src.chars().collect();
    let (mut i, mut out) = (0, Vec::new());
    let ident = |i: &mut usize| -> String {
        let s = *i;
        while *i < c.len() && (c[*i].is_alphanumeric() || c[*i] == '_' || c[*i] == '.') {
            *i += 1;
        }
        c[s..*i].iter().collect()
    };
    while i < c.len() {
        let ch = c[i];
        if ch.is_whitespace() {
            i += 1;
        } else if ch.is_ascii_digit()
            || (ch == '.' && c.get(i + 1).is_some_and(|d| d.is_ascii_digit()))
        {
            let s = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            if i < c.len() && (c[i] == 'e' || c[i] == 'E') {
                let mut j = i + 1;
                if j < c.len() && (c[j] == '+' || c[j] == '-') {
                    j += 1;
                }
                if j < c.len() && c[j].is_ascii_digit() {
                    i = j;
                    while i < c.len() && c[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text: String = c[s..i].iter().collect();
            out.push(Tok::Num(
                text.parse().map_err(|_| format!("bad number {text:?}"))?,
            ));
        } else if ch.is_alphabetic() || ch == '_' {
            out.push(Tok::Ident(ident(&mut i)));
        } else if ch == '$' || ch == '@' {
            i += 1;
            let name = ident(&mut i);
            if name.is_empty() {
                return Err(format!("{ch} must be followed by a name"));
            }
            out.push(if ch == '$' {
                Tok::Dollar(name)
            } else {
                Tok::At(name)
            });
        } else {
            let rest: String = c[i..(i + 2).min(c.len())].iter().collect();
            let sym = SYMBOLS
                .iter()
                .find(|s| rest.starts_with(**s))
                .ok_or_else(|| format!("unexpected character {ch:?} in {src:?}"))?;
            out.push(Tok::Sym(sym));
            i += sym.len();
        }
    }
    Ok(out)
}

/// How names resolve while parsing.
pub trait Symbols {
    fn state(&self, name: &str) -> Option<usize>;
    fn var(&self, name: &str) -> Option<usize>;
    /// `^` is XOR for Boolean networks and power for ODE networks.
    fn caret_is_power(&self) -> bool;
}

struct Parser<'a, S: Symbols> {
    toks: Vec<Tok>,
    at: usize,
    syms: &'a S,
}

impl<S: Symbols> Parser<'_, S> {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.at)
    }
    fn eat(&mut self, sym: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Sym(s)) if *s == sym) {
            self.at += 1;
            true
        } else {
            false
        }
    }
    fn eat_word(&mut self, word: &str) -> bool {
        if matches!(self.peek(), Some(Tok::Ident(s)) if s == word) {
            self.at += 1;
            true
        } else {
            false
        }
    }
    fn cond(&mut self) -> Result<Expr, String> {
        let c = self.or()?;
        if self.eat("?") {
            let a = self.cond()?;
            if !self.eat(":") {
                return Err("expected ':' in a conditional".into());
            }
            let b = self.cond()?;
            return Ok(Expr::Cond(Box::new(c), Box::new(a), Box::new(b)));
        }
        Ok(c)
    }
    fn or(&mut self) -> Result<Expr, String> {
        let mut a = self.xor()?;
        while self.eat("||") || self.eat("|") || self.eat_word("OR") {
            a = Expr::Binary(Op::Or, Box::new(a), Box::new(self.xor()?));
        }
        Ok(a)
    }
    fn xor(&mut self) -> Result<Expr, String> {
        let mut a = self.and()?;
        loop {
            let caret = !self.syms.caret_is_power() && self.eat("^");
            if !(caret || self.eat_word("XOR")) {
                break;
            }
            a = Expr::Binary(Op::Xor, Box::new(a), Box::new(self.and()?));
        }
        Ok(a)
    }
    fn and(&mut self) -> Result<Expr, String> {
        let mut a = self.cmp()?;
        while self.eat("&&") || self.eat("&") || self.eat_word("AND") {
            a = Expr::Binary(Op::And, Box::new(a), Box::new(self.cmp()?));
        }
        Ok(a)
    }
    fn cmp(&mut self) -> Result<Expr, String> {
        let a = self.add()?;
        for (s, op) in [
            ("==", Op::Eq),
            ("!=", Op::Ne),
            ("<=", Op::Le),
            (">=", Op::Ge),
            ("<", Op::Lt),
            (">", Op::Gt),
        ] {
            if self.eat(s) {
                return Ok(Expr::Binary(op, Box::new(a), Box::new(self.add()?)));
            }
        }
        Ok(a)
    }
    fn add(&mut self) -> Result<Expr, String> {
        let mut a = self.mul()?;
        loop {
            let op = if self.eat("+") {
                Op::Add
            } else if self.eat("-") {
                Op::Sub
            } else {
                break;
            };
            a = Expr::Binary(op, Box::new(a), Box::new(self.mul()?));
        }
        Ok(a)
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut a = self.unary()?;
        loop {
            let op = if self.eat("*") {
                Op::Mul
            } else if self.eat("/") {
                Op::Div
            } else {
                break;
            };
            a = Expr::Binary(op, Box::new(a), Box::new(self.unary()?));
        }
        Ok(a)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.eat("!") || self.eat_word("NOT") {
            return Ok(Expr::Unary('!', Box::new(self.unary()?)));
        }
        if self.eat("-") {
            return Ok(Expr::Unary('-', Box::new(self.unary()?)));
        }
        if self.eat("+") {
            return self.unary();
        }
        self.power()
    }
    fn power(&mut self) -> Result<Expr, String> {
        let base = self.primary()?;
        if self.syms.caret_is_power() && self.eat("^") {
            return Ok(Expr::Binary(
                Op::Pow,
                Box::new(base),
                Box::new(self.unary()?),
            ));
        }
        Ok(base)
    }
    fn primary(&mut self) -> Result<Expr, String> {
        let tok = self.peek().cloned().ok_or("unexpected end of expression")?;
        self.at += 1;
        match tok {
            Tok::Num(x) => Ok(Expr::Num(x)),
            Tok::Sym("(") => {
                let e = self.cond()?;
                if !self.eat(")") {
                    return Err("expected ')'".into());
                }
                Ok(e)
            }
            Tok::At(name) if name == "logic" => Ok(Expr::Logic),
            Tok::At(name) => Err(format!("@{name} is not supported; only @logic is")),
            Tok::Dollar(name) => self
                .syms
                .var(&name)
                .map(Expr::Var)
                .ok_or_else(|| format!("${name} is not defined")),
            Tok::Ident(name) => {
                match name.as_str() {
                    "TRUE" | "true" => return Ok(Expr::Num(1.0)),
                    "FALSE" | "false" => return Ok(Expr::Num(0.0)),
                    _ => {}
                }
                if self.eat("(") {
                    let (f, arity) = Func::parse(&name).ok_or_else(|| {
                        if name == "log" {
                            "log() is ambiguous; use ln() or log10()".to_string()
                        } else {
                            format!("unknown function {name}()")
                        }
                    })?;
                    let mut args = vec![self.cond()?];
                    while self.eat(",") {
                        args.push(self.cond()?);
                    }
                    if !self.eat(")") || args.len() != arity {
                        return Err(format!("{name}() takes {arity} argument(s)"));
                    }
                    return Ok(Expr::Call(f, args));
                }
                if let Some(i) = self.syms.state(&name) {
                    return Ok(Expr::State(i));
                }
                if self.syms.caret_is_power() {
                    if let Some(i) = self.syms.var(&name) {
                        return Ok(Expr::Var(i));
                    }
                }
                Err(format!("unknown name {name}"))
            }
            Tok::Sym(s) => Err(format!("unexpected {s:?}")),
        }
    }
}

pub fn parse<S: Symbols>(src: &str, syms: &S) -> Result<Expr, String> {
    let mut p = Parser {
        toks: tokenize(src)?,
        at: 0,
        syms,
    };
    let e = p.cond()?;
    if p.at != p.toks.len() {
        return Err(format!("unexpected text after expression in {src:?}"));
    }
    Ok(e)
}

// ---- Boolean networks ----------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct BoolNet {
    pub nodes: Vec<String>,
    pub logic: Vec<Option<Expr>>,
    pub rate_up: Vec<Expr>,
    pub rate_down: Vec<Expr>,
    pub var_names: Vec<String>,
    pub vars: Vec<f64>,
    /// Probability that each node starts at 1.
    pub init: Vec<f64>,
}

struct BoolSyms<'a> {
    nodes: &'a [String],
    vars: &'a [String],
}

impl Symbols for BoolSyms<'_> {
    fn state(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n == name)
    }
    fn var(&self, name: &str) -> Option<usize> {
        self.vars.iter().position(|n| n == name)
    }
    fn caret_is_power(&self) -> bool {
        false
    }
}

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |k| &r[k + 2..]);
        } else if let Some(r) = rest.strip_prefix("//") {
            rest = r.find('\n').map_or("", |k| &r[k..]);
        } else {
            let ch = rest.chars().next().expect("non-empty");
            out.push(ch);
            rest = &rest[ch.len_utf8()..];
        }
    }
    out
}

/// `cfg` settings that matter to MaBoSS's own runner but not here.
const IGNORED_CFG: &[&str] = &[
    "time_tick",
    "max_time",
    "sample_count",
    "discrete_time",
    "use_physrandgen",
    "use_glibcrandgen",
    "use_mtrandgen",
    "seed_pseudorandom",
    "display_traj",
    "statdist_traj_count",
    "statdist_cluster_threshold",
    "thread_count",
    "statdist_similarity_cache_max_size",
];

impl BoolNet {
    /// Read a MaBoSS `.bnd` network and its `.cfg`. Supported: `Node` blocks
    /// with `logic`, `rate_up` and `rate_down` (other attributes are ignored);
    /// in the `cfg`, `$name = value;`, `N.istate = 0|1|TRUE|FALSE;` and
    /// `[N].istate = p [1], q [0];`. A node without `istate` starts at random,
    /// as in MaBoSS. Missing rates default to MaBoSS's `@logic ? 1 : 0` up and
    /// `@logic ? 0 : 1` down.
    pub fn parse(bnd: &str, cfg: &str) -> Result<Self, String> {
        let bnd = strip_comments(bnd);
        let cfg = strip_comments(cfg);
        // Variables first: rates refer to them.
        let mut var_names = Vec::new();
        let mut vars = Vec::new();
        let mut istate: Vec<(String, f64)> = Vec::new();
        for stmt in cfg.split(';').map(str::trim).filter(|s| !s.is_empty()) {
            let (lhs, rhs) = stmt
                .split_once('=')
                .ok_or_else(|| format!("cfg: cannot read {stmt:?}"))?;
            let (lhs, rhs) = (lhs.trim(), rhs.trim());
            if let Some(name) = lhs.strip_prefix('$') {
                let syms = BoolSyms {
                    nodes: &[],
                    vars: &var_names,
                };
                let e = parse(rhs, &syms).map_err(|e| format!("cfg ${name}: {e}"))?;
                let v = e.eval(&Env {
                    state: State::Bits(0),
                    vars: &vars,
                    logic: 0.0,
                });
                if let Some(i) = var_names.iter().position(|n| n == name) {
                    vars[i] = v;
                } else {
                    var_names.push(name.to_string());
                    vars.push(v);
                }
            } else if let Some(node) = lhs.strip_suffix(".istate") {
                let node = node.trim();
                if let Some(inner) = node.strip_prefix('[').and_then(|n| n.strip_suffix(']')) {
                    if inner.contains(',') {
                        return Err(format!(
                            "cfg: joint initial states [{inner}] are not supported"
                        ));
                    }
                    let mut p_one = None;
                    for part in rhs.split(',') {
                        let (p, s) = part
                            .split_once('[')
                            .ok_or_else(|| format!("cfg: cannot read istate {rhs:?}"))?;
                        let p: f64 = p
                            .trim()
                            .parse()
                            .map_err(|_| format!("cfg: bad probability in {rhs:?}"))?;
                        if s.trim().trim_end_matches(']').trim() == "1" {
                            p_one = Some(p);
                        }
                    }
                    istate.push((inner.trim().to_string(), p_one.unwrap_or(0.0)));
                } else {
                    let v = match rhs {
                        "1" | "TRUE" | "true" => 1.0,
                        "0" | "FALSE" | "false" => 0.0,
                        _ => return Err(format!("cfg: bad istate {rhs:?} for {node}")),
                    };
                    istate.push((node.to_string(), v));
                }
            } else if lhs.contains('.') || IGNORED_CFG.contains(&lhs) {
                // Per-node display settings (is_internal, refstate) and runner settings.
            } else {
                return Err(format!("cfg: unknown setting {lhs:?}"));
            }
        }

        // Node blocks.
        let mut blocks: Vec<(String, Vec<(String, String)>)> = Vec::new();
        let mut rest = bnd.as_str();
        loop {
            let trimmed = rest.trim_start();
            if trimmed.is_empty() {
                break;
            }
            let word_end = trimmed.find(char::is_whitespace).unwrap_or(trimmed.len());
            if !trimmed[..word_end].eq_ignore_ascii_case("node") {
                return Err(format!(
                    "bnd: expected 'Node', found {:?}",
                    &trimmed[..word_end]
                ));
            }
            let after = &trimmed[word_end..];
            let open = after
                .find('{')
                .ok_or("bnd: expected '{' after a node name")?;
            let name = after[..open].trim().to_string();
            let close = after.find('}').ok_or("bnd: unclosed node block")?;
            let body = &after[open + 1..close];
            let mut attrs = Vec::new();
            for stmt in body.split(';').map(str::trim).filter(|s| !s.is_empty()) {
                let (k, v) = stmt
                    .split_once('=')
                    .ok_or_else(|| format!("bnd: cannot read {stmt:?} in {name}"))?;
                attrs.push((k.trim().to_string(), v.trim().to_string()));
            }
            blocks.push((name, attrs));
            rest = &after[close + 1..];
        }
        if blocks.is_empty() {
            return Err("bnd: no nodes".into());
        }
        if blocks.len() > 64 {
            return Err(format!("{} nodes; at most 64 are supported", blocks.len()));
        }
        let nodes: Vec<String> = blocks.iter().map(|b| b.0.clone()).collect();
        let syms = BoolSyms {
            nodes: &nodes,
            vars: &var_names,
        };
        let (mut logic, mut up, mut down) = (Vec::new(), Vec::new(), Vec::new());
        for (name, attrs) in &blocks {
            let get = |k: &str| attrs.iter().find(|a| a.0 == k).map(|a| a.1.as_str());
            let p = |src: &str, what: &str| {
                parse(src, &syms).map_err(|e| format!("{name}.{what}: {e}"))
            };
            logic.push(get("logic").map(|s| p(s, "logic")).transpose()?);
            up.push(p(get("rate_up").unwrap_or("@logic ? 1 : 0"), "rate_up")?);
            down.push(p(
                get("rate_down").unwrap_or("@logic ? 0 : 1"),
                "rate_down",
            )?);
        }
        let mut init = vec![0.5; nodes.len()];
        for (n, v) in istate {
            let i = nodes
                .iter()
                .position(|x| *x == n)
                .ok_or_else(|| format!("cfg: istate for unknown node {n}"))?;
            init[i] = v;
        }
        Ok(Self {
            nodes,
            logic,
            rate_up: up,
            rate_down: down,
            var_names,
            vars,
            init,
        })
    }

    pub fn node(&self, name: &str) -> Option<usize> {
        self.nodes.iter().position(|n| n == name)
    }

    pub fn var(&self, name: &str) -> Option<usize> {
        self.var_names.iter().position(|n| n == name)
    }

    pub fn initial(&self, rng: &mut Rng) -> u64 {
        self.init.iter().enumerate().fold(0, |s, (i, &p)| {
            let on = if p <= 0.0 {
                false
            } else if p >= 1.0 {
                true
            } else {
                rng.gen::<f64>() < p
            };
            s | (u64::from(on) << i)
        })
    }

    /// Advance `state` by `dt` network time. `held` marks input nodes, whose
    /// bits the engine sets and which never flip here.
    pub fn advance(&self, state: &mut u64, dt: f64, vars: &[f64], held: u64, rng: &mut Rng) {
        let n = self.nodes.len();
        let mut rates = [0.0f64; 64];
        let mut t = 0.0;
        loop {
            let mut total = 0.0;
            for i in 0..n {
                rates[i] = 0.0;
                if (held >> i) & 1 == 1 {
                    continue;
                }
                let env = Env {
                    state: State::Bits(*state),
                    vars,
                    logic: self.logic[i].as_ref().map_or(0.0, |e| {
                        e.eval(&Env {
                            state: State::Bits(*state),
                            vars,
                            logic: 0.0,
                        })
                    }),
                };
                let on = (*state >> i) & 1 == 1;
                let r = if on {
                    self.rate_down[i].eval(&env)
                } else {
                    self.rate_up[i].eval(&env)
                };
                rates[i] = r.max(0.0);
                total += rates[i];
            }
            if total <= 0.0 {
                return;
            }
            t += -(1.0 - rng.gen::<f64>()).ln() / total;
            if t > dt {
                return;
            }
            let mut pick = rng.gen::<f64>() * total;
            let mut chosen = n - 1;
            for i in 0..n {
                if pick < rates[i] {
                    chosen = i;
                    break;
                }
                pick -= rates[i];
            }
            *state ^= 1 << chosen;
        }
    }
}

// ---- ODE networks ----------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub struct OdeNet {
    pub species: Vec<String>,
    pub rhs: Vec<Expr>,
    pub param_names: Vec<String>,
    pub params: Vec<f64>,
    pub init: Vec<f64>,
    /// Largest RK4 step, in network time.
    pub max_step: f64,
}

struct OdeSyms<'a> {
    species: &'a [String],
    params: &'a [String],
}

impl Symbols for OdeSyms<'_> {
    fn state(&self, name: &str) -> Option<usize> {
        self.species.iter().position(|n| n == name)
    }
    fn var(&self, name: &str) -> Option<usize> {
        self.params.iter().position(|n| n == name)
    }
    fn caret_is_power(&self) -> bool {
        true
    }
}

impl OdeNet {
    /// `species` are `(name, initial value, d/dt expression)`; `params` are
    /// `(name, value)`. Expressions may use `+ - * / ^`, comparisons,
    /// `cond ? a : b` and `exp ln log10 sqrt abs pow min max floor ceil`.
    pub fn new(
        species: &[(String, f64, String)],
        params: &[(String, f64)],
        max_step: f64,
    ) -> Result<Self, String> {
        if max_step.is_nan() || max_step <= 0.0 {
            return Err("max_step must be positive".into());
        }
        let names: Vec<String> = species.iter().map(|s| s.0.clone()).collect();
        let param_names: Vec<String> = params.iter().map(|p| p.0.clone()).collect();
        if let Some(n) = names.iter().find(|n| param_names.contains(n)) {
            return Err(format!("{n} is both a species and a parameter"));
        }
        let syms = OdeSyms {
            species: &names,
            params: &param_names,
        };
        let rhs = species
            .iter()
            .map(|(n, _, e)| parse(e, &syms).map_err(|err| format!("d{n}/dt: {err}")))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            species: names,
            rhs,
            param_names,
            params: params.iter().map(|p| p.1).collect(),
            init: species.iter().map(|s| s.1).collect(),
            max_step,
        })
    }

    pub fn species_index(&self, name: &str) -> Option<usize> {
        self.species.iter().position(|n| n == name)
    }

    pub fn param(&self, name: &str) -> Option<usize> {
        self.param_names.iter().position(|n| n == name)
    }

    fn deriv(&self, x: &[f64], p: &[f64], out: &mut [f64]) {
        let env = Env {
            state: State::Values(x),
            vars: p,
            logic: 0.0,
        };
        for (o, e) in out.iter_mut().zip(&self.rhs) {
            *o = e.eval(&env);
        }
    }

    /// Classical RK4 over `dt`, in steps no longer than `max_step`.
    pub fn advance(&self, x: &mut [f64], dt: f64, params: &[f64]) {
        let n = x.len();
        let steps = (dt / self.max_step).ceil().max(1.0) as usize;
        let h = dt / steps as f64;
        let (mut k1, mut k2, mut k3, mut k4, mut y) = (
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
            vec![0.0; n],
        );
        for _ in 0..steps {
            self.deriv(x, params, &mut k1);
            (0..n).for_each(|i| y[i] = x[i] + 0.5 * h * k1[i]);
            self.deriv(&y, params, &mut k2);
            (0..n).for_each(|i| y[i] = x[i] + 0.5 * h * k2[i]);
            self.deriv(&y, params, &mut k3);
            (0..n).for_each(|i| y[i] = x[i] + h * k3[i]);
            self.deriv(&y, params, &mut k4);
            (0..n).for_each(|i| x[i] += h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        }
    }
}

// ---- coupling to cells -----------------------------------------------------

/// What a cell observes, refreshed every update.
#[derive(Clone, Debug, PartialEq)]
pub enum Observable {
    /// Faces touching the matrix.
    MatrixContact,
    /// Faces touching a lumen.
    LumenContact,
    /// Faces touching cells of this type.
    TypeContact(usize),
    /// Accumulated damage.
    Damage,
    /// Volume over birth volume.
    RelativeVolume,
    /// Concentration of field `i` at the centroid.
    Field(usize),
}

/// Where an observable goes in the network.
#[derive(Clone, Debug, PartialEq)]
pub enum Sink {
    /// A Boolean node held at `observable > threshold`.
    Node { index: usize, threshold: f64 },
    /// A `$` parameter (Boolean) or parameter (ODE) set to `scale * observable`.
    Var { index: usize, scale: f64 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Input {
    pub observable: Observable,
    pub sink: Sink,
}

/// What a network output changes in its cell.
#[derive(Clone, Debug, PartialEq)]
pub enum Target {
    Growth,
    Pump,
    Contact,
    Migration,
    /// Secretion into field `i`.
    Secretion(usize),
    /// The cell starts dying while the output is on.
    Die,
    /// The cell becomes this type while the output is on.
    Become(usize),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Output {
    /// Boolean node, or ODE species compared with `threshold`.
    pub source: usize,
    pub threshold: f64,
    pub target: Target,
    /// Multiplier while on and off; unused for `Die` and `Become`.
    pub on: f64,
    pub off: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Boolean(BoolNet),
    Ode(OdeNet),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub name: String,
    pub kind: Kind,
    /// Network time that passes per MCS.
    pub time_per_mcs: f64,
    pub inputs: Vec<Input>,
    pub outputs: Vec<Output>,
}

impl Network {
    pub fn validate(&self, n_types: usize, n_fields: usize) -> Result<(), String> {
        if self.time_per_mcs.is_nan() || self.time_per_mcs <= 0.0 {
            return Err(format!(
                "network {}: time_per_mcs must be positive",
                self.name
            ));
        }
        let (n_state, n_vars) = match &self.kind {
            Kind::Boolean(b) => (b.nodes.len(), b.vars.len()),
            Kind::Ode(o) => (o.species.len(), o.params.len()),
        };
        for i in &self.inputs {
            match i.observable {
                Observable::TypeContact(t) if t >= n_types => {
                    return Err(format!(
                        "network {}: input reads unknown type {t}",
                        self.name
                    ))
                }
                Observable::Field(f) if f >= n_fields => {
                    return Err(format!(
                        "network {}: input reads unknown field {f}",
                        self.name
                    ))
                }
                _ => {}
            }
            match i.sink {
                Sink::Node { index, .. } => {
                    if !matches!(self.kind, Kind::Boolean(_)) || index >= n_state {
                        return Err(format!("network {}: bad input node {index}", self.name));
                    }
                }
                Sink::Var { index, .. } if index >= n_vars => {
                    return Err(format!(
                        "network {}: bad input parameter {index}",
                        self.name
                    ))
                }
                Sink::Var { .. } => {}
            }
        }
        for o in &self.outputs {
            if o.source >= n_state {
                return Err(format!(
                    "network {}: bad output source {}",
                    self.name, o.source
                ));
            }
            match o.target {
                Target::Secretion(f) if f >= n_fields => {
                    return Err(format!(
                        "network {}: output to unknown field {f}",
                        self.name
                    ))
                }
                Target::Become(t) if t >= n_types => {
                    return Err(format!("network {}: output to unknown type {t}", self.name))
                }
                _ => {}
            }
            if o.on < 0.0 || o.off < 0.0 {
                return Err(format!(
                    "network {}: multipliers must be non-negative",
                    self.name
                ));
            }
        }
        Ok(())
    }

    /// Input nodes as a bit mask.
    pub fn held(&self) -> u64 {
        self.inputs.iter().fold(0, |m, i| match i.sink {
            Sink::Node { index, .. } => m | (1 << index),
            Sink::Var { .. } => m,
        })
    }

    pub fn vars(&self) -> &[f64] {
        match &self.kind {
            Kind::Boolean(b) => &b.vars,
            Kind::Ode(o) => &o.params,
        }
    }

    /// Whether `source` is on, from a Boolean state or ODE species.
    pub fn is_on(&self, bits: u64, species: &[f64], o: &Output) -> bool {
        match self.kind {
            Kind::Boolean(_) => (bits >> o.source) & 1 == 1,
            Kind::Ode(_) => species[o.source] > o.threshold,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::rng_from_seed;

    #[test]
    fn parses_maboss_syntax() {
        let bnd = "
            // two nodes
            Node A { logic = (B AND NOT C) | !B; rate_up = @logic ? $u : 0; rate_down = @logic ? 0 : $d; }
            node B { logic = A ^ B; }
            Node C { rate_up = 0.0; rate_down = $d / 10; description = \"x\"; }
        ";
        let cfg = "$u = 2; $d = 0.5 * 2; A.istate = TRUE; [B].istate = 0.3 [1], 0.7 [0]; time_tick = 0.1;";
        let net = BoolNet::parse(bnd, cfg).unwrap();
        assert_eq!(net.nodes, ["A", "B", "C"]);
        assert_eq!(net.vars, [2.0, 1.0]);
        assert_eq!(net.init, [1.0, 0.3, 0.5]);
        let env = |bits| Env {
            state: State::Bits(bits),
            vars: &net.vars,
            logic: 0.0,
        };
        // A's logic with B=1, C=0 is true; with B=1, C=1 false; with B=0 true.
        let l = net.logic[0].as_ref().unwrap();
        assert_eq!(l.eval(&env(0b010)), 1.0);
        assert_eq!(l.eval(&env(0b110)), 0.0);
        assert_eq!(l.eval(&env(0b000)), 1.0);
        // B: A xor B.
        let l = net.logic[1].as_ref().unwrap();
        assert_eq!(l.eval(&env(0b001)), 1.0);
        assert_eq!(l.eval(&env(0b011)), 0.0);
        // C's rate_down = $d / 10.
        assert_eq!(net.rate_down[2].eval(&env(0)), 0.1);
    }

    #[test]
    fn rejects_what_it_cannot_read() {
        assert!(BoolNet::parse("Node A { logic = X; }", "").is_err());
        assert!(BoolNet::parse("Node A { logic = A; rate_up = $k; }", "").is_err());
        assert!(BoolNet::parse("Node A {}", "max_cells = 3;").is_err());
        assert!(BoolNet::parse("Node A {}", "[A,B].istate = 1 [1,1];").is_err());
    }

    /// A node switching on at rate k is on by time t with probability
    /// 1 - exp(-k t).
    #[test]
    fn gillespie_matches_the_exponential_law() {
        let net = BoolNet::parse(
            "Node A { rate_up = $k; rate_down = 0; }",
            "$k = 2; A.istate = 0;",
        )
        .unwrap();
        let mut rng = rng_from_seed(1);
        let n = 20_000;
        let t = 0.4;
        let on = (0..n)
            .filter(|_| {
                let mut s = 0;
                net.advance(&mut s, t, &net.vars, 0, &mut rng);
                s == 1
            })
            .count() as f64
            / n as f64;
        let want = 1.0 - (-2.0f64 * t).exp();
        assert!(
            (on - want).abs() < 4.0 * (want * (1.0 - want) / n as f64).sqrt(),
            "{on} vs {want}"
        );
    }

    /// A flipping node spends rate_up / (rate_up + rate_down) of its time on.
    #[test]
    fn gillespie_reaches_the_stationary_share() {
        let net =
            BoolNet::parse("Node A { rate_up = 3; rate_down = 1; }", "A.istate = 0;").unwrap();
        let mut rng = rng_from_seed(2);
        let (mut s, mut on) = (0u64, 0usize);
        let n = 40_000;
        for _ in 0..n {
            net.advance(&mut s, 0.5, &net.vars, 0, &mut rng);
            on += s as usize;
        }
        let share = on as f64 / n as f64;
        assert!((share - 0.75).abs() < 0.02, "{share}");
    }

    #[test]
    fn held_nodes_never_flip() {
        let net =
            BoolNet::parse("Node A { rate_up = 5; rate_down = 5; }", "A.istate = 1;").unwrap();
        let mut rng = rng_from_seed(3);
        let mut s = 1;
        net.advance(&mut s, 10.0, &net.vars, 1, &mut rng);
        assert_eq!(s, 1);
    }

    #[test]
    fn rk4_solves_decay_and_logistic_growth() {
        let net = OdeNet::new(
            &[
                ("x".into(), 1.0, "-k * x".into()),
                ("y".into(), 0.1, "r * y * (1 - y / K)".into()),
            ],
            &[("k".into(), 0.7), ("r".into(), 1.5), ("K".into(), 2.0)],
            0.05,
        )
        .unwrap();
        let mut x = net.init.clone();
        net.advance(&mut x, 3.0, &net.params);
        let y_exact = 2.0 / (1.0 + (2.0 / 0.1 - 1.0) * (-1.5f64 * 3.0).exp());
        assert!((x[0] - (-0.7f64 * 3.0).exp()).abs() < 1e-7, "{}", x[0]);
        assert!((x[1] - y_exact).abs() < 1e-6, "{} vs {y_exact}", x[1]);
    }

    #[test]
    fn ode_expressions_use_power_and_functions() {
        let net = OdeNet::new(
            &[(
                "x".into(),
                2.0,
                "x^2 + ln(exp(3)) - pow(2, 3) + max(1, 4) + (x > 1 ? 1 : 0)".into(),
            )],
            &[],
            0.1,
        )
        .unwrap();
        let mut out = [0.0];
        net.deriv(&[2.0], &[], &mut out);
        assert!((out[0] - (4.0 + 3.0 - 8.0 + 4.0 + 1.0)).abs() < 1e-12);
        assert!(OdeNet::new(&[("x".into(), 0.0, "log(x)".into())], &[], 0.1).is_err());
    }
}
