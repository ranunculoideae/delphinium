//! The sites of a program, read from its code.
//!
//! The console compiler inlines every ray query from one of two templates (64-bit nodes:
//! one loop and one node test for both levels; 32-bit nodes: a loop over the top level with
//! a loop over the bottom level inside it), so what a [`Site`] says can be read from the
//! shapes the template leaves, each found by what it computes from the node test's results
//! and never by where it is:
//! - a walk is the innermost loop holding a node test, E its header, X where its exits
//!   meet; the ray is the test's operands;
//! - the root load is the load before E the first node pointer comes from, at +48 of the
//!   header the view names;
//! - the triangle test divides the node test's first result by its second (t), and the
//!   compares of t that gate a commit give t max and t min; the instance's flags pass
//!   through two multiplies whose constant is the query's cull flag, and are joined with
//!   the query's opacity flag; the instance's mask is tested against the query's;
//! - a walk that asks whether the candidate is opaque has a candidate body: from the first
//!   instruction after that test that is not the template's, to the selects that copy the
//!   candidate into the committed registers;
//! - what the code after X (or a body) reads of what the walk wrote is an output (a
//!   candidate register), found by the lane-aware liveness ([`lane_live_in`]), and means
//!   what the template computed into it;
//! - a load whose address is made of a node pointer the walk leaves is a field load, its
//!   field the constant in the address.
//!
//! Nothing here is trusted for the substitution's soundness beyond what [`super::plan`]
//! does not check: the flags, the mask, t min's constant, the outputs with their meanings
//! and the loads with their fields. A shape not found exactly is an error, and the program
//! keeps its walks.

use super::*;
use std::cell::{Cell, RefCell};

/// A source operand: a constant, or the value of the register it names (its low dword).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arg {
    K(u32),
    V(Value),
    Other,
}

/// What the template computes into a register.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class {
    /// The node pointer where the node is a triangle, and where it is an instance.
    Tri,
    Inst,
    T,
    /// The hit kind, and its two halves: the kind by the denominator's sign, and the
    /// instance's counter-clockwise bit XORed into it.
    Kind,
    KindSel,
    Ccw,
    BaryI,
    BaryJ,
    /// The iteration count, and the flag that it reached the cap.
    Count,
    Cap,
}

/// The class of a value: `Skip` where it is the walk's own earlier value (a cycle) or a
/// value from before the walk, which every join passes over; `Null` where the walk clears
/// it to 0, which a node pointer is when it is none (as at E) and nothing else may be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Seen {
    Skip,
    Null,
    Is(Class),
    Not,
}

fn join(a: Seen, b: Seen) -> Seen {
    match (a, b) {
        (Seen::Skip, x) | (x, Seen::Skip) => x,
        (Seen::Null, x @ (Seen::Null | Seen::Is(Class::Tri | Class::Inst)))
        | (x @ Seen::Is(Class::Tri | Class::Inst), Seen::Null) => x,
        (Seen::Is(x), Seen::Is(y)) if x == y => a,
        _ => Seen::Not,
    }
}

/// The iteration cap's compare: the count above this.
const CAP: u32 = 0xfffe;

const COPIES: [&str; 2] = ["v_mov_b32", "s_mov_b32"];
const ANDS: [&str; 2] = ["v_and_b32", "s_and_b32"];
const ORS: [&str; 2] = ["v_or_b32", "s_or_b32"];
const ADDS: [&str; 5] = [
    "v_add_co_u32",
    "v_add_nc_u32",
    "v_add_u32",
    "s_add_u32",
    "s_add_i32",
];

/// The sources of an ALU instruction, as it names them.
fn raw(inst: &Inst) -> Vec<Arg> {
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(v) => &v.src,
        Fields::Sop { src, .. } => src,
        _ => return Vec::new(),
    };
    src.iter()
        .map(|op| match *op {
            Operand::Const(c) => crate::resource::inline(c).map_or(Arg::Other, Arg::K),
            Operand::Literal(x) => Arg::K(x),
            Operand::Scalar { code, .. } => inst.read(Reg::S(code)).map_or(Arg::Other, Arg::V),
            Operand::Vector { reg, .. } => inst.read(Reg::V(reg)).map_or(Arg::Other, Arg::V),
            Operand::Attr { .. } => Arg::Other,
        })
        .collect()
}

/// The VGPR an operand names.
fn vreg(op: Option<&Operand>) -> Option<u8> {
    match op {
        Some(&Operand::Vector { reg, dwords: 1 }) => Some(reg),
        _ => None,
    }
}

/// The destination and the two value sources of a plain `v_cndmask_b32` or `v_mov_b32`, as
/// registers.
fn vregs(inst: &Inst) -> Option<(u8, Vec<Option<u8>>)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    Some((
        vreg(v.dst.as_ref())?,
        v.src.iter().take(2).map(|s| vreg(Some(s))).collect(),
    ))
}

/// One walk as found in the code.
struct Walk {
    e: usize,
    x: usize,
    test: (usize, usize),
    bottom: Option<(usize, usize)>,
    w: Vec<bool>,
    ray: [u8; 7],
    /// The four result dwords of the node test that meets the triangles.
    r: [Value; 4],
    /// 64-bit form: the addends of the node test's address, the node pointer among them.
    nodes: Vec<Value>,
    /// 32-bit form: the bottom test's node pointer, a triangle's where a triangle is tested.
    tri: Option<Value>,
    /// The walk's state word as the opacity test reads it.
    state: Option<Value>,
}

struct Code<'a> {
    p: &'a Program,
    /// (the lane conditions make new ones as they are asked)
    lanes: RefCell<Lanes<'a>>,
    idom: Vec<usize>,
    /// Each value's instruction (block, index), or its phi's block with `usize::MAX`.
    defs: HashMap<Value, (usize, usize)>,
    /// Where each instruction is.
    places: HashMap<*const Inst, (usize, usize)>,
    /// The blocks of every walk.
    inside: Vec<bool>,
    /// The first instruction [`Code::class`] found to compute nothing known, for the error.
    blame: Cell<Option<usize>>,
}

/// What [`Code::commits`] reads of a walk.
struct Commits {
    tmin: Tmin,
    first_hit: bool,
    /// A candidate body: C, J (each a block and index), the candidate's triangle pointer.
    body: Option<((usize, usize), (usize, usize), u8)>,
}

/// A structure address's low dword: a constant and terms with their factors.
type Sum = (u32, BTreeMap<Term, u32>);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Term {
    /// A node pointer's index (`>> 3`), its kind (`& 7`), and the primitive's offset its
    /// kind chooses (52, 56).
    Idx(Value),
    Kind(Value),
    Sel(Value),
    Val(Value),
}

/// The one term of a sum's, with its factor.
fn single(terms: &BTreeMap<Term, u32>) -> Option<(Term, u32)> {
    let mut all = terms.iter();
    let one = all.next()?;
    all.next().is_none().then_some((*one.0, *one.1))
}

/// A node pointer a walk leaves: the sites it may come from, what it points at, and
/// whether it is the committed one.
type Seeds = HashMap<Value, (BTreeSet<usize>, Meaning, bool)>;

impl<'a> Code<'a> {
    fn new(p: &'a Program, lanes: Lanes<'a>) -> Self {
        let order = crate::ir::reverse_postorder(&p.blocks);
        let idom = crate::ir::idoms(&p.blocks, &order, &lanes.index);
        let (mut defs, mut places) = (HashMap::new(), HashMap::new());
        for (b, block) in p.blocks.iter().enumerate() {
            defs.extend(block.phis.iter().map(|ph| (ph.value, (b, usize::MAX))));
            for (i, inst) in block.insts.iter().enumerate() {
                defs.extend(inst.writes.iter().map(|w| (w.1, (b, i))));
                places.insert(std::ptr::from_ref(inst), (b, i));
            }
        }
        Code {
            p,
            lanes: RefCell::new(lanes),
            idom,
            defs,
            places,
            inside: vec![false; p.blocks.len()],
            blame: Cell::new(None),
        }
    }

    fn inst(&self, at: (usize, usize)) -> &'a Inst {
        &self.p.blocks[at.0].insts[at.1]
    }

    /// The instruction that wrote `v`.
    fn def(&self, v: Value) -> Option<&'a Inst> {
        self.defs
            .get(&v)
            .filter(|d| d.1 != usize::MAX)
            .map(|&d| self.inst(d))
    }

    fn phi(&self, v: Value) -> Option<(usize, &'a crate::ir::Phi)> {
        let &(b, _) = self.defs.get(&v).filter(|d| d.1 == usize::MAX)?;
        self.p.blocks[b]
            .phis
            .iter()
            .find(|ph| ph.value == v)
            .map(|ph| (b, ph))
    }

    /// `v`'s instruction with its sources, if it is one of `names` and `v` its first result.
    fn made(&self, v: Value, names: &[&str]) -> Option<(&'a Inst, Vec<Arg>)> {
        let inst = self.def(v)?;
        (names.contains(&inst.name()) && inst.writes.first()?.1 == v)
            .then(|| (inst, self.args(inst)))
    }

    /// The sources of `inst` as the lanes that run it read them: each through the copies
    /// all of them see ([`Self::sole`]).
    fn args(&self, inst: &Inst) -> Vec<Arg> {
        let Some(&(b, i)) = self.places.get(&std::ptr::from_ref(inst)) else {
            return raw(inst);
        };
        let l = self.ran(b, i);
        raw(inst)
            .into_iter()
            .map(|a| self.sole(a, b, l, 0))
            .collect()
    }

    /// What a read of `a` at block `at` sees in the lanes `l`, through copies: the constant
    /// or the value copied if it is the same one in every such lane, else `a`.
    fn sole(&self, a: Arg, at: usize, l: Bool, depth: u32) -> Arg {
        let Arg::V(v) = a else { return a };
        let mut found = None;
        for (x, at, l) in self.versions(v, at, l) {
            let from = self
                .def(x)
                .filter(|i| depth < 16 && i.writes[0].1 == x)
                .and_then(|inst| match (inst.name(), &inst.fields) {
                    ("s_movk_i32", &Fields::Sop { imm: Some(i), .. }) => {
                        Some(Arg::K(i as i16 as u32))
                    }
                    (name, _) if COPIES.contains(&name) && unmodified(inst) => {
                        raw(inst).first().copied().filter(|a| *a != Arg::Other)
                    }
                    _ => None,
                });
            let one = from.map_or(Arg::V(x), |from| self.sole(from, at, l, depth + 1));
            if found.is_some_and(|f| f != one) {
                return a;
            }
            found = Some(one);
        }
        found.unwrap_or(a)
    }

    /// The constant `a` is.
    fn konst(&self, a: Arg) -> Option<u32> {
        match a {
            Arg::K(k) => Some(k),
            _ => None,
        }
    }

    /// Whether `v` may be `target` through copies and phis.
    fn comes_from(&self, v: Value, target: Value) -> bool {
        let (mut seen, mut work) = (HashSet::new(), vec![v]);
        while let Some(v) = work.pop() {
            if v == target {
                return true;
            }
            if !seen.insert(v) {
                continue;
            }
            if let Some((_, ph)) = self.phi(v) {
                work.extend(ph.args.iter().copied());
            } else if let Some((inst, a)) = self.made(v, &COPIES)
                && let (true, Arg::V(x)) = (unmodified(inst), a[0])
            {
                work.push(x);
            }
        }
        false
    }

    /// Of two sources, the value and the constant.
    fn with_k(&self, a: &[Arg]) -> Option<(Value, u32)> {
        match *a {
            [Arg::V(v), Arg::K(k)] | [Arg::K(k), Arg::V(v)] => Some((v, k)),
            _ => None,
        }
    }

    /// `v = x >> k` and `v = x << k` (the low dword): x and k.
    fn shift(&self, v: Value, right: bool) -> Option<(Arg, u32)> {
        let names: &[&str] = if right {
            &["v_lshrrev_b32", "s_lshr_b32"]
        } else {
            &["v_lshlrev_b32", "v_lshlrev_b64", "s_lshl_b32", "s_lshl_b64"]
        };
        let (inst, a) = self.made(v, names)?;
        let (x, k) = if inst.name().starts_with("v_") {
            (a[1], a[0])
        } else {
            (a[0], a[1])
        };
        (unmodified(inst)).then_some((x, self.konst(k)?))
    }

    /// The register value whose bits 24-31 source `k` of `inst` is.
    fn top_byte(&self, inst: &Inst, k: usize) -> Option<Value> {
        let Arg::V(v) = *self.args(inst).get(k)? else {
            return None;
        };
        if let Fields::Valu(f) = &inst.fields
            && let Some(s) = f.sdwa
        {
            return (k < 2 && s.src_sel[k] == 3 && s.sext >> k & 1 == 0).then_some(v);
        }
        match self.shift(v, true) {
            Some((Arg::V(x), 24)) => Some(x),
            _ => None,
        }
    }

    /// The value register `r` holds before instruction `i` of block `b`.
    fn value_at(&self, b: usize, i: usize, r: Reg) -> Option<Value> {
        let mut seen = vec![false; self.p.blocks.len()];
        let mut work = vec![(b, i)];
        while let Some((b, i)) = work.pop() {
            let block = &self.p.blocks[b];
            if let Some(v) = block.insts[..i].iter().rev().find_map(|x| x.write(r)) {
                return Some(v);
            }
            if let Some(ph) = block.phis.iter().find(|ph| ph.reg == r) {
                return Some(ph.value);
            }
            for &q in &block.preds {
                if !std::mem::replace(&mut seen[q], true) {
                    work.push((q, self.p.blocks[q].insts.len()));
                }
            }
        }
        self.p.inputs.iter().find(|x| x.0 == r).map(|x| x.1)
    }

    /// The instructions of the blocks `w`.
    fn insts(&self, w: &[bool]) -> Vec<(usize, usize, &'a Inst)> {
        insts_in(self.p, w).collect()
    }

    /// Whether what block `b` computes is of the same pass as what block `at` reads: `b`
    /// comes first and sits in no loop `at` is not in, so a lane condition made at `b` says
    /// the same at `at`.
    fn same_pass(&self, b: usize, at: usize) -> bool {
        let lanes = self.lanes.borrow();
        lanes.index[b] <= lanes.index[at]
            && lanes.within[b].iter().all(|h| lanes.within[at].contains(h))
    }

    /// What holds in a lane that runs instruction `i` of block `b`.
    fn ran(&self, b: usize, i: usize) -> Bool {
        let mut lanes = self.lanes.borrow_mut();
        let reach = lanes.reach[b];
        match lanes.guards[b].get(i).copied().flatten() {
            Some(g) => lanes.and(reach, g),
            None => reach,
        }
    }

    /// The values a read of `v` at block `at` sees in the lanes `l`, each with the lanes
    /// that see it: a vector write under a guard gives its result in the guard's lanes and
    /// what the register held in the others (a lane that reads `v` came by its block).
    /// [`crate::ir::NONE`]: a value the IR does not name.
    fn versions(&self, mut v: Value, mut at: usize, mut l: Bool) -> Vec<(Value, usize, Bool)> {
        let mut out = Vec::new();
        loop {
            let Some(&(b, i)) = self.defs.get(&v).filter(|d| d.1 != usize::MAX) else {
                out.push((v, at, l));
                break;
            };
            if !self.same_pass(b, at) {
                (at, l) = (b, Bool::TRUE);
            }
            let inst = self.inst((b, i));
            let reg = inst.writes.iter().find(|w| w.1 == v).map(|w| w.0);
            let mut lanes = self.lanes.borrow_mut();
            let (Some(reg @ Reg::V(_)), Some(g)) = (reg, lanes.guards[b][i]) else {
                out.push((v, at, l));
                break;
            };
            let ran = lanes.and(l, g);
            if lanes.b.meet(&[(ran, true)]) {
                out.push((v, at, ran));
            }
            let not = lanes.not(g);
            let kept = lanes.and(l, not);
            if !lanes.b.meet(&[(kept, true)]) {
                break;
            }
            (v, l) = (inst.read(reg).unwrap_or(crate::ir::NONE), kept);
            if v == crate::ir::NONE {
                out.push((v, at, l));
                break;
            }
        }
        out
    }

    /// What the phi `v`, read at block `at` in the lanes `l`, may be: each argument a lane of
    /// `l` may have brought, with its predecessor and what holds in such a lane there.
    fn brought(&self, v: Value, at: usize, l: Bool) -> Vec<(Value, usize, Bool)> {
        let Some((b, ph)) = self.phi(v) else {
            return Vec::new();
        };
        let l = if self.same_pass(b, at) { l } else { Bool::TRUE };
        let mut lanes = self.lanes.borrow_mut();
        let mut out = Vec::new();
        for (n, &a) in ph.args.iter().enumerate() {
            let q = lanes.incoming[b][n].0;
            let came = lanes.carry_back(l, b, n);
            let reach = lanes.reach[q];
            let came = lanes.and(came, reach);
            if lanes.b.meet(&[(came, true)]) {
                out.push((a, q, came));
            }
        }
        out
    }

    /// Which of the triangle test's results `v` is over the denominator: 0 (t), 2, 3 (the
    /// barycentrics).
    fn over_denominator(&self, wk: &Walk, v: Value) -> Option<usize> {
        let (inst, a) = self.made(v, &["v_mul_legacy_f32"])?;
        let [Arg::V(x), Arg::V(y)] = a[..] else {
            return None;
        };
        if !unmodified(inst) {
            return None;
        }
        [(x, y), (y, x)].into_iter().find_map(|(rcp, num)| {
            let (_, d) = self.made(rcp, &["v_rcp_f32"])?;
            let Arg::V(d) = d[0] else { return None };
            if !self.comes_from(d, wk.r[1]) {
                return None;
            }
            let mut which = [0, 2, 3]
                .into_iter()
                .filter(|&k| self.comes_from(num, wk.r[k]));
            which.next().filter(|_| which.next().is_none())
        })
    }

    /// Whether `c` counts: something plus one, through copies.
    fn counts(&self, c: Arg) -> bool {
        matches!(c, Arg::V(c) if self.made(c, &ADDS).is_some_and(|(_, a)| self.with_k(&a).is_some_and(|x| x.1 == 1)))
    }

    /// Whether lane mask `m` says the iteration count reached its limit: the count above
    /// [`CAP`], or `1 == flag & 1` of a scalar flag that it is over its limit.
    fn capped(&self, m: Value) -> bool {
        if let Some((inst, a)) = self.made(m, &["v_cmp_lt_u32", "v_cmp_gt_u32"]) {
            let (k, c) = if inst.name() == "v_cmp_lt_u32" {
                (a[0], a[1])
            } else {
                (a[1], a[0])
            };
            return self.konst(k) == Some(CAP) && self.counts(c);
        }
        let Some((y, 1)) = self
            .made(m, &["v_cmp_eq_u32"])
            .and_then(|(_, a)| self.with_k(&a))
        else {
            return false;
        };
        let z = self
            .made(y, &ANDS)
            .and_then(|(_, a)| self.with_k(&a))
            .filter(|x| x.1 == 1)
            .map_or(y, |x| x.0);
        let Some((flag, a)) = self.made(z, &["s_cselect_b32"]) else {
            return false;
        };
        // (set where the count is at its limit, above it or not below it: a constant or the
        // query's own)
        let counts = flag
            .read(Reg::Scc)
            .and_then(|v| self.def(v))
            .is_some_and(|cmp| {
                let over: &[usize] = match cmp.name() {
                    "s_cmpk_gt_u32" | "s_cmpk_ge_u32" | "s_cmp_gt_u32" | "s_cmp_ge_u32" => &[0],
                    "s_cmp_lt_u32" | "s_cmp_le_u32" => &[1],
                    "s_cmpk_eq_u32" | "s_cmp_eq_u32" => &[0, 1],
                    _ => &[],
                };
                let a = self.args(cmp);
                over.iter()
                    .any(|&k| a.get(k).is_some_and(|&c| self.counts(c)))
            });
        self.konst(a[0]) == Some(1) && self.konst(a[1]) == Some(0) && counts
    }

    /// The class of `v` as a read at block `at` sees it in the lanes `l`.
    fn class(&self, wk: &Walk, v: Value, at: usize, l: Bool, path: &mut Vec<Value>) -> Seen {
        if v == crate::ir::NONE || path.len() > 256 {
            return Seen::Not;
        }
        if wk.tri == Some(v) {
            return Seen::Is(Class::Tri);
        }
        if path.contains(&v) {
            return Seen::Skip;
        }
        match self.defs.get(&v).copied() {
            Some((b, _)) if !wk.w[b] => Seen::Skip,
            None => Seen::Skip,
            Some((_, usize::MAX)) => {
                path.push(v);
                let mut seen = Seen::Skip;
                for (a, at, l) in self.brought(v, at, l) {
                    seen = join(seen, self.class(wk, a, at, l, path));
                }
                path.pop();
                seen
            }
            Some(_) => {
                let mut seen = Seen::Skip;
                for (x, at, l) in self.versions(v, at, l) {
                    let one = match self.defs.get(&x) {
                        Some(&(b, i)) if i != usize::MAX && wk.w[b] && !path.contains(&x) => {
                            path.push(x);
                            let one = self.result(wk, x, at, l, path);
                            path.pop();
                            if one == Seen::Not {
                                self.blame.set(
                                    self.blame.get().or(Some(self.inst((b, i)).machine.offset)),
                                );
                            }
                            one
                        }
                        Some(&(_, i)) if i != usize::MAX => Seen::Skip,
                        _ => self.class(wk, x, at, l, path),
                    };
                    seen = join(seen, one);
                }
                seen
            }
        }
    }

    /// The class of what the instruction of `v` computes.
    fn result(&self, wk: &Walk, v: Value, at: usize, l: Bool, path: &mut Vec<Value>) -> Seen {
        let Some(inst) = self.def(v) else {
            return Seen::Not;
        };
        let a = self.args(inst);
        if inst.writes.first().is_none_or(|w| w.1 != v) || !unmodified(inst) {
            return Seen::Not;
        }
        let mut of = |s: &Self, a: Arg| match a {
            Arg::V(x) => s.class(wk, x, at, l, path),
            _ => Seen::Not,
        };
        match inst.name() {
            "v_mov_b32" | "s_mov_b32" => of(self, a[0]),
            "v_mul_legacy_f32" => match self.over_denominator(wk, v) {
                Some(0) => Seen::Is(Class::T),
                Some(2) => Seen::Is(Class::BaryI),
                Some(3) => Seen::Is(Class::BaryJ),
                _ => Seen::Not,
            },
            name if ADDS.contains(&name) && self.with_k(&a).is_some_and(|x| x.1 == 1) => {
                Seen::Is(Class::Count)
            }
            "v_bfe_u32"
                if wk.state.map(Arg::V) == Some(a[0])
                    && self.konst(a[1]) == Some(1)
                    && self.konst(a[2]) == Some(1) =>
            {
                Seen::Is(Class::Ccw)
            }
            "v_xor_b32" => match (of(self, a[0]), of(self, a[1])) {
                (Seen::Is(Class::Ccw), Seen::Is(Class::KindSel))
                | (Seen::Is(Class::KindSel), Seen::Is(Class::Ccw)) => Seen::Is(Class::Kind),
                _ => Seen::Not,
            },
            "v_cndmask_b32" => {
                let Arg::V(m) = a[2] else { return Seen::Not };
                // The node pointer where its kind is an instance's (6), or is not.
                if let Some((k7, 6)) = self
                    .made(m, &["v_cmp_eq_u32"])
                    .and_then(|(_, c)| self.with_k(&c))
                    && let Some((np, 7)) = self.made(k7, &ANDS).and_then(|(_, c)| self.with_k(&c))
                    && wk.nodes.contains(&np)
                    && a[0] != a[1]
                {
                    if a[1] == Arg::V(np) {
                        return Seen::Is(Class::Inst);
                    }
                    if a[0] == Arg::V(np) {
                        return Seen::Is(Class::Tri);
                    }
                }
                // 0xFE where the denominator's reciprocal is positive, else 0xFF.
                if self.konst(a[0]) == Some(0xff)
                    && self.konst(a[1]) == Some(0xfe)
                    && let Some((_, c)) = self.made(m, &["v_cmp_lt_f32"])
                    && let [Arg::K(0), Arg::V(rcp)] = c[..]
                    && let Some((_, d)) = self.made(rcp, &["v_rcp_f32"])
                    && matches!(d[0], Arg::V(d) if self.comes_from(d, wk.r[1]))
                {
                    return Seen::Is(Class::KindSel);
                }
                if self.konst(a[0]) == Some(0)
                    && self.konst(a[1]) == Some(u32::MAX)
                    && self.capped(m)
                {
                    return Seen::Is(Class::Cap);
                }
                let mut arm = |s: &Self, a: Arg| {
                    if s.konst(a) == Some(0) {
                        Seen::Null
                    } else {
                        of(s, a)
                    }
                };
                join(arm(self, a[0]), arm(self, a[1]))
            }
            _ => Seen::Not,
        }
    }

    /// The walks: each top node test with the loop it sits in.
    fn walks(&self) -> Result<Vec<Walk>, String> {
        let p = self.p;
        let (index, loops, within) = {
            let lanes = self.lanes.borrow();
            (
                lanes.index.clone(),
                lanes.loops.clone(),
                lanes.within.clone(),
            )
        };
        let held = |h: usize, b: usize| index[b] != usize::MAX && loops[&h][index[b]];
        let size = |h: usize| loops[&h].iter().filter(|x| **x).count();
        let mut tests: Vec<((usize, usize), usize)> = Vec::new();
        for (b, block) in p
            .blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| index[*b] != usize::MAX)
        {
            for (i, _) in block
                .insts
                .iter()
                .enumerate()
                .filter(|(_, i)| i.name().starts_with("image_bvh"))
            {
                let h = within[b]
                    .iter()
                    .copied()
                    .min_by_key(|&h| size(h))
                    .ok_or("a node test outside any loop")?;
                tests.push(((b, i), h));
            }
        }
        // (a bottom test's loop lies inside another test's)
        let nested = |h: usize, o: usize| h != o && held(o, h);
        let mut out = Vec::new();
        for &(test, h) in tests
            .iter()
            .filter(|t| !tests.iter().any(|o| nested(t.1, o.1)))
        {
            let at = |why: &str| {
                format!(
                    "the walk of the node test at {:#x}: {why}",
                    self.inst(test).machine.offset
                )
            };
            if tests.iter().any(|o| o.0 != test && o.1 == h) {
                return Err(at("two node tests in one loop"));
            }
            let bottoms: Vec<(usize, usize)> = tests
                .iter()
                .filter(|o| nested(o.1, h))
                .map(|o| o.0)
                .collect();
            let wide = self.inst(test).name() == "image_bvh64_intersect_ray";
            let bottom = match bottoms[..] {
                [] if wide => None,
                [b] if !wide && self.inst(b).name() == self.inst(test).name() => Some(b),
                _ => return Err(at("not one node test, or one for each level")),
            };
            // X: where the edges out of the loop meet, through blocks that only jump on.
            let mut exits = BTreeSet::new();
            for b in (0..p.blocks.len()).filter(|&b| held(h, b)) {
                for mut s in p.blocks[b]
                    .exit
                    .successors()
                    .into_iter()
                    .filter(|&s| !held(h, s))
                {
                    for _ in 0..p.blocks.len() {
                        let block = &p.blocks[s];
                        let jumps = block.phis.is_empty()
                            && block
                                .insts
                                .iter()
                                .all(|i| matches!(i.name(), "s_branch" | "s_nop"));
                        match block.exit {
                            Exit::Jump(t) if jumps => s = t,
                            _ => break,
                        }
                    }
                    exits.insert(s);
                }
            }
            let [x] = exits.into_iter().collect::<Vec<_>>()[..] else {
                return Err(at("its exits do not meet in one block"));
            };
            let leaf = self.inst(bottom.unwrap_or(test));
            let (
                Fields::Image { addr, .. },
                Fields::Image {
                    data: Operand::Vector { reg, dwords: 4 },
                    addr: leaf_addr,
                    ..
                },
            ) = (&self.inst(test).fields, &leaf.fields)
            else {
                return Err(at("the node test's operands"));
            };
            let named: Vec<u8> = addr
                .iter()
                .flat_map(regs_of)
                .filter_map(|r| if let Reg::V(v) = r { Some(v) } else { None })
                .collect();
            let nd = 1 + usize::from(wide);
            let Some(ray) = named
                .get(nd..nd + 7)
                .and_then(|r| <[u8; 7]>::try_from(r).ok())
            else {
                return Err(at("the node test's operands"));
            };
            let mut r = [crate::ir::NONE; 4];
            for (k, r) in r.iter_mut().enumerate() {
                *r = leaf
                    .write(Reg::V(reg + k as u8))
                    .ok_or_else(|| at("the node test's results"))?;
            }
            let node = leaf_addr
                .first()
                .and_then(|a| regs_of(a).first().and_then(|&r| leaf.read(r)));
            let nodes = match node.and_then(|n| self.made(n, &["v_add_co_u32"])) {
                Some((_, a)) if wide => a
                    .into_iter()
                    .filter_map(|a| if let Arg::V(v) = a { Some(v) } else { None })
                    .collect(),
                _ => Vec::new(),
            };
            out.push(Walk {
                e: h,
                x,
                test,
                bottom,
                w: walk_blocks(p, h, x),
                ray,
                r,
                nodes,
                tri: node.filter(|_| !wide).and_then(|n| {
                    match self.sole(Arg::V(n), bottom?.0, self.ran(bottom?.0, bottom?.1), 0) {
                        Arg::V(n) => Some(n),
                        _ => None,
                    }
                }),
                state: None,
            });
        }
        out.sort_by_key(|w| p.blocks[w.e].offset);
        Ok(out)
    }

    /// The values `from` come from: back through phis and the data operands of ALU
    /// instructions (outside the walks where `outside`), stopping at memory; each load
    /// passed for which `stop` does not hold is followed through its address.
    fn sources(
        &self,
        from: Vec<Value>,
        outside: bool,
        stop: &dyn Fn(usize, &Inst) -> bool,
    ) -> Vec<(usize, usize)> {
        let (mut seen, mut work, mut loads) = (HashSet::new(), from, Vec::new());
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some((_, ph)) = self.phi(v) {
                work.extend(ph.args.iter().copied());
                continue;
            }
            let Some(&(b, i)) = self.defs.get(&v) else {
                continue;
            };
            let inst = self.inst((b, i));
            let regs = match inst.fields {
                Fields::Smem { .. } | Fields::Flat { .. } => {
                    loads.push((b, i));
                    if stop(b, inst) {
                        continue;
                    }
                    crate::ir::operand_reads(self.p, inst)
                }
                _ if outside && self.inside[b] => continue,
                _ => match data_sources(inst) {
                    Some(regs) => regs,
                    None => continue,
                },
            };
            // (lane masks and carries are not data)
            let data =
                |r: &Reg| matches!(r, Reg::V(_)) || matches!(r, Reg::S(c) if *c < crate::ir::VCC);
            work.extend(
                inst.reads
                    .iter()
                    .filter(|(r, _)| regs.contains(r) && data(r))
                    .map(|x| x.1),
            );
        }
        loads
    }

    /// The view load (its offset) and the root load of a walk.
    fn root(&self, wk: &Walk) -> Result<(usize, (usize, usize)), String> {
        let test = self.inst(wk.test);
        let Fields::Image { addr, rsrc, .. } = &test.fields else {
            return Err("the node test's operands".into());
        };
        let nd = 1 + usize::from(wk.bottom.is_none());
        let from = addr
            .iter()
            .flat_map(regs_of)
            .take(nd)
            .chain(regs_of(rsrc))
            .filter_map(|r| test.read(r))
            .collect();
        // The loads before the walks its first node pointer comes from; the root is the one
        // nearest above E.
        let view = |inst: &Inst| inst.name() == "s_load_dwordx4";
        let roots = self.sources(from, false, &|b, inst| view(inst) || self.inside[b]);
        let depth = |mut b: usize| {
            let mut d = 0;
            while self.idom[b] != b && self.idom[b] != usize::MAX {
                (b, d) = (self.idom[b], d + 1);
            }
            d
        };
        let root = roots
            .into_iter()
            .filter(|&(b, i)| {
                !self.inside[b]
                    && matches!(
                        self.inst((b, i)).name(),
                        "global_load_dword" | "s_load_dword"
                    )
                    && crate::ir::dominates(&self.idom, b, wk.e)
            })
            .max_by_key(|&(b, i)| (depth(b), i))
            .ok_or("root: no load of the root pointer before E")?;
        let load = self.inst(root);
        let (base, offset) = match load.fields {
            Fields::Smem {
                base,
                offset,
                soffset:
                    Operand::Scalar {
                        code: crate::gfx10::NULL,
                        ..
                    },
                ..
            } => (Some(base), offset),
            Fields::Flat {
                addr,
                saddr:
                    Some(Operand::Scalar {
                        code: crate::gfx10::NULL,
                        ..
                    }),
                offset,
                ..
            } => (addr, i32::from(offset)),
            _ => (None, 0),
        };
        let low = base.and_then(|b| regs_of(&b).first().and_then(|&r| load.read(r)));
        let low = low.map(|v| self.sole(Arg::V(v), root.0, self.ran(root.0, root.1), 0));
        let header = |v: Arg| matches!(v, Arg::V(v) if self.made(v, &ORS).and_then(|(_, a)| self.with_k(&a)).is_some_and(|x| x.1 == 48));
        if offset != 0 || !low.is_some_and(header) {
            return Err(format!(
                "root: the load at {:#x} is not of the header's +48",
                load.machine.offset
            ));
        }
        let address = crate::ir::operand_reads(self.p, load)
            .into_iter()
            .filter_map(|r| load.read(r))
            .collect();
        let views: BTreeSet<usize> = self
            .sources(address, true, &|_, _| true)
            .into_iter()
            .filter(|&at| view(self.inst(at)))
            .map(|at| self.inst(at).machine.offset)
            .collect();
        let [view] = views.into_iter().collect::<Vec<_>>()[..] else {
            return Err(format!(
                "view: the root load at {:#x} does not take its address from one view",
                load.machine.offset
            ));
        };
        Ok((view, root))
    }

    /// The query's cull and opacity flags and its instance mask, from what the walk does
    /// with the instance's two dwords at +48 and +52. `None` for the opacity: the
    /// instance's own force flags decide.
    fn instance(&self, wk: &Walk) -> Result<(u32, Option<u32>, u32), String> {
        let insts = self.insts(&wk.w);
        // The instance's flags byte through `f = sext2(flags ^ 1); f * (f & 1)`, times the
        // query's cull constant.
        let flags = |a: &[Arg]| -> Option<Value> {
            let [Arg::V(x), Arg::V(y)] = a[..] else {
                return None;
            };
            [(x, y), (y, x)].into_iter().find_map(|(f, low)| {
                self.made(low, &ANDS)
                    .and_then(|(_, a)| self.with_k(&a))
                    .filter(|&m| m == (f, 1))?;
                let (ext, a) = self.made(f, &["v_bfe_i32", "s_bfe_i32"])?;
                let two = if ext.name() == "v_bfe_i32" {
                    self.konst(a[1]) == Some(0) && self.konst(a[2]) == Some(2)
                } else {
                    self.konst(a[1]) == Some(2 << 16)
                };
                let Arg::V(x) = a[0] else { return None };
                let (xor, a) = self.made(x, &["v_xor_b32", "s_xor_b32"])?;
                let k = (0..2).find(|&k| self.konst(a[k]) == Some(1))?;
                two.then(|| self.top_byte(xor, 1 - k)).flatten()
            })
        };
        let mut culls = Vec::new();
        for &(_, _, inst) in insts
            .iter()
            .filter(|x| x.2.name() == "v_mul_i32_i24" && unmodified(x.2))
        {
            let a = self.args(inst);
            for (inner, k) in [(a[0], a[1]), (a[1], a[0])] {
                if let Arg::V(inner) = inner
                    && let Some((mul, ia)) = self.made(inner, &["v_mul_i32_i24"])
                    && unmodified(mul)
                    && let Some(f52) = flags(&ia)
                {
                    culls.push((inst.writes[0].1, k, f52));
                }
            }
        }
        let [(culled, k, f52)] = culls[..] else {
            return Err("flags: not one cull multiply of the instance's flags".into());
        };
        let cull = match self.konst(k) {
            Some(0) => 0,
            Some(1) => CULL_BACK_FACING_TRIANGLES,
            Some(u32::MAX) => CULL_FRONT_FACING_TRIANGLES,
            _ => {
                return Err(
                    "flags: the cull multiplier is not a constant (ray flags from a register)"
                        .into(),
                );
            }
        };
        // `(culled & 3) | opacity`, the opacity the query's constant or the instance's own
        // force flags (`flags & 12`).
        let mut joined = Vec::new();
        for &(_, _, inst) in &insts {
            let a = self.args(inst);
            match inst.name() {
                "v_and_or_b32" if a[0] == Arg::V(culled) && self.konst(a[1]) == Some(3) => {
                    joined.push(a[2])
                }
                "v_or_b32" => {
                    let low = |x: Arg| matches!(x, Arg::V(x) if self.made(x, &ANDS).and_then(|(_, a)| self.with_k(&a)) == Some((culled, 3)));
                    joined.extend(
                        [(a[0], a[1]), (a[1], a[0])]
                            .into_iter()
                            .filter(|x| low(x.0))
                            .map(|x| x.1),
                    );
                }
                _ => {}
            }
        }
        let [opacity] = joined[..] else {
            return Err("flags: the cull flags are not joined with one opacity".into());
        };
        let own = |x: Arg| {
            let Arg::V(x) = x else { return false };
            self.made(x, &ANDS).is_some_and(|(and, a)| {
                (0..2)
                    .any(|k| self.konst(a[k]) == Some(12) && self.top_byte(and, 1 - k) == Some(f52))
            })
        };
        let opacity =
            match self.konst(opacity) {
                Some(4) => Some(FORCE_OPAQUE),
                Some(8) => Some(FORCE_NON_OPAQUE),
                None if own(opacity) => None,
                _ => return Err(
                    "flags: the opacity is neither a force constant nor the instance's own flags"
                        .into(),
                ),
            };
        // The mask: the top byte of the dword loaded before the flags', ANDed with the
        // query's mask (a literal; one bit by a shift; all of it by a compare).
        let (mut seen, mut work, mut firsts) = (HashSet::new(), vec![f52], Vec::new());
        while let Some(v) = work.pop() {
            if !seen.insert(v) {
                continue;
            }
            if let Some((_, ph)) = self.phi(v) {
                work.extend(ph.args.iter().copied());
            } else if let Some(inst) = self.def(v) {
                match inst.fields {
                    Fields::Smem { .. } | Fields::Flat { .. }
                        if inst.writes.get(1).is_some_and(|w| w.1 == v) =>
                    {
                        firsts.push(inst.writes[0].1)
                    }
                    _ if COPIES.contains(&inst.name()) => work.extend(
                        raw(inst)
                            .into_iter()
                            .filter_map(|a| if let Arg::V(x) = a { Some(x) } else { None }),
                    ),
                    _ => {}
                }
            }
        }
        let first =
            |x: Arg| matches!(x, Arg::V(x) if firsts.iter().any(|&f| self.comes_from(x, f)));
        let mut masks = Vec::new();
        for &(_, _, inst) in &insts {
            let Some(&(_, v)) = inst.writes.first() else {
                continue;
            };
            let a = self.args(inst);
            if ANDS.contains(&inst.name())
                && let Some((x, k)) = self.with_k(&a)
                && k != 0
                && k & 0x00ff_ffff == 0
                && first(Arg::V(x))
            {
                masks.push(k >> 24);
            } else if let Some((x, s @ 24..32)) = self.shift(v, true)
                && first(x)
            {
                // (one bit only where the shifted value is ANDed with 0 or 1)
                let bit = |y: Arg| {
                    self.konst(y) == Some(1)
                        || matches!(y, Arg::V(y) if self.made(y, &["v_cndmask_b32"]).is_some_and(|(_, a)| self.konst(a[0]) == Some(0) && self.konst(a[1]) == Some(1)))
                };
                let one = insts.iter().any(|x| {
                    let a = self.args(x.2);
                    ANDS.contains(&x.2.name())
                        && a.len() == 2
                        && (0..2).any(|k| a[k] == Arg::V(v) && bit(a[1 - k]))
                });
                if !one {
                    return Err(
                        "mask: a shift of the instance's mask that is not a test of one bit".into(),
                    );
                }
                masks.push(1 << (s - 24));
            } else if inst.name() == "v_cmp_lt_u32"
                && self.konst(a[0]) == Some(0x00ff_ffff)
                && first(a[1])
            {
                masks.push(0xff);
            }
        }
        let [mask] = masks[..] else {
            return Err("mask: not one test of the instance's mask".into());
        };
        Ok((cull, opacity, mask))
    }

    /// The compares whose conjunction, each with the truth it must have, is `m == want`.
    fn leaves(&self, m: Value, want: bool, out: &mut Vec<(&'a Inst, bool)>) -> bool {
        let Some(inst) = self.def(m) else {
            return false;
        };
        let a = self.args(inst);
        let both = |out: &mut Vec<(&'a Inst, bool)>| {
            a.iter()
                .all(|&x| matches!(x, Arg::V(x) if self.leaves(x, want, out)))
        };
        match inst.name() {
            "s_or_b32" if !want => both(out),
            "s_and_b32" if want => both(out),
            "s_xor_b32" => match self.with_k(&a) {
                Some((x, u32::MAX)) => self.leaves(x, !want, out),
                _ => false,
            },
            "s_not_b32" => matches!(a[0], Arg::V(x) if self.leaves(x, !want, out)),
            name if name.starts_with("v_cmp_") && unmodified(inst) => {
                out.push((inst, want));
                true
            }
            _ => false,
        }
    }

    /// T min, from the compares that gate a commit (`m == want`): t below t max, the
    /// cull's sign test, and t not below t min.
    fn tmin(&self, wk: &Walk, m: Value, want: bool) -> Result<Tmin, String> {
        let mut leaves = Vec::new();
        if !self.leaves(m, want, &mut leaves) {
            return Err("commit: its condition is not a conjunction of compares".into());
        }
        let (mut tmax, mut tmin, mut cull) = (0, Vec::new(), 0);
        for (inst, want) in leaves {
            let Fields::Valu(f) = &inst.fields else {
                continue;
            };
            let a = self.args(inst);
            let name = inst.name();
            let t = |x: Arg| matches!(x, Arg::V(x) if self.over_denominator(wk, x) == Some(0));
            // (the relation "t REL other" a commit needs)
            let rel = ["lt", "le", "gt", "ge"]
                .into_iter()
                .position(|r| name == format!("v_cmp_{r}_f32"));
            if let Some(rel) = rel
                && t(a[0]) != t(a[1])
            {
                let other = usize::from(t(a[0]));
                let rel = rel ^ if other == 0 { 2 } else { 0 } ^ if want { 0 } else { 3 };
                if rel == 0 && vreg(f.src.get(other)) == Some(wk.ray[0]) {
                    tmax += 1;
                    continue;
                }
                if rel == 3 {
                    tmin.push(match (a[other], vreg(f.src.get(other))) {
                        (Arg::K(k), _) => Tmin::Const(f32::from_bits(k)),
                        (_, Some(reg)) => Tmin::Reg {
                            reg,
                            test: inst.machine.offset,
                        },
                        _ => return Err("t min: neither a constant nor a register".into()),
                    });
                    continue;
                }
            }
            // The cull: the flags' sign times the denominator's is not negative.
            let sign = match name {
                "v_cmp_gt_i32" if !want && a[0] == Arg::K(0) => a[1],
                "v_cmp_lt_i32" if want && a[0] == Arg::K(u32::MAX) => a[1],
                _ => Arg::Other,
            };
            if matches!(sign, Arg::V(x) if self.made(x, &["v_mul_i32_i24"]).is_some()) {
                cull += 1;
                continue;
            }
            return Err(format!(
                "commit: the compare at {:#x} is none the template makes",
                inst.machine.offset
            ));
        }
        match tmin[..] {
            [tmin] if tmax == 1 && cull <= 1 => Ok(tmin),
            _ => Err("commit: not one test of t max and one of t min".into()),
        }
    }

    /// The triangle path of a walk: what gates a commit, and the candidate body if the walk
    /// asks whether the candidate is opaque.
    fn commits(&self, wk: &mut Walk) -> Result<Commits, String> {
        let p = self.p;
        let insts = self.insts(&wk.w);
        let selects: Vec<(usize, usize, &Inst)> = insts
            .iter()
            .copied()
            .filter(|x| x.2.name() == "v_cndmask_b32" && unmodified(x.2))
            .collect();
        // The opacity test: `1 != (triangle's +48 & 1) | state's force bits`.
        let mut opaque = Vec::new();
        for &(b, i, inst) in insts.iter().filter(|x| x.2.name() == "v_cmpx_ne_u32") {
            if let Some((x, 1)) = self.with_k(&self.args(inst))
                && let Some((_, a)) = self.made(x, &["v_and_or_b32"])
                && self.konst(a[1]) == Some(1)
                && let Arg::V(o) = a[2]
                && let Some((_, a)) = self.made(o, &["v_bfe_u32"])
                && let (Arg::V(state), Some(4), Some(2)) =
                    (a[0], self.konst(a[1]), self.konst(a[2]))
            {
                opaque.push((b, i, state));
            }
        }
        let Some(&(ob, oi, state)) = opaque.first() else {
            // No candidate path: the select that shortens t max to t, and its mask.
            let commit: Vec<(Value, bool)> = selects
                .iter()
                .filter(|x| vregs(x.2).is_some_and(|r| r.0 == wk.ray[0]))
                .filter_map(|x| {
                    let a = self.args(x.2);
                    let t =
                        |x: Arg| matches!(x, Arg::V(x) if self.over_denominator(wk, x) == Some(0));
                    match raw(x.2)[2] {
                        Arg::V(m) if t(a[0]) != t(a[1]) => Some((m, t(a[1]))),
                        _ => None,
                    }
                })
                .collect();
            let [(m, want)] = commit[..] else {
                return Err("commit: not one select of t into t max".into());
            };
            // First hit: with a commit the state becomes 0, which ends the walk (3 goes on).
            let first_hit = selects.iter().any(|x| {
                let a = self.args(x.2);
                raw(x.2)[2] == Arg::V(m)
                    && self.konst(a[usize::from(want)]) == Some(0)
                    && self.konst(a[usize::from(!want)]) == Some(3)
            });
            return Ok(Commits {
                tmin: self.tmin(wk, m, want)?,
                first_hit,
                body: None,
            });
        };
        if opaque.len() != 1 {
            return Err("body: more than one opacity test".into());
        }
        wk.state = Some(state);
        // The triangle test's block narrows EXEC to the lanes that pass, then the opacity
        // test's block follows.
        let ts: Vec<usize> = insts
            .iter()
            .filter(|x| {
                self.over_denominator(wk, x.2.writes.first().map_or(crate::ir::NONE, |w| w.1))
                    == Some(0)
            })
            .map(|x| x.0)
            .collect();
        let pass = match ts[..] {
            [tb] if p.blocks[tb].exit.successors().contains(&ob) => p.blocks[tb]
                .insts
                .iter()
                .rev()
                .find(|i| i.name() == "s_and_saveexec_b32")
                .map(|i| raw(i)[0]),
            _ => None,
        };
        let Some(Arg::V(pass)) = pass else {
            return Err("body: no triangle test that narrows EXEC before the opacity test".into());
        };
        let tmin = self.tmin(wk, pass, true)?;
        // EXEC as it was before the opacity test comes back where the two paths join; the
        // copies after that are the commit, and the selects before it choose, per lane of
        // the body, between the candidate and what was committed.
        let block = &p.blocks[ob].insts;
        let saved = block[..oi].iter().rev().find(|i| {
            i.name() == "s_mov_b32"
                && raw(i)
                    .first()
                    .is_some_and(|&a| Some(a) == i.read(Reg::S(EXEC)).map(Arg::V))
        });
        let saved = saved
            .and_then(|i| i.writes.first())
            .map(|w| Arg::V(w.1))
            .ok_or("body: EXEC is not kept before the opacity test")?;
        let back: Vec<(usize, usize)> = insts
            .iter()
            .filter(|x| {
                x.2.name() == "s_mov_b32"
                    && x.2.write(Reg::S(EXEC)).is_some()
                    && raw(x.2).first() == Some(&saved)
            })
            .map(|x| (x.0, x.1))
            .collect();
        let [(jb, ji)] = back[..] else {
            return Err("body: EXEC does not come back in one place".into());
        };
        let moves: Vec<(u8, u8)> = p.blocks[jb].insts[ji + 1..]
            .iter()
            .take_while(|i| i.name() == "v_mov_b32" && unmodified(i))
            .filter_map(|i| vregs(i).and_then(|(d, s)| Some((d, s[0]?))))
            .collect();
        let (sb, end) = if ji > 0 {
            (jb, ji)
        } else {
            let others: Vec<usize> = p.blocks[jb]
                .preds
                .iter()
                .copied()
                .filter(|&q| q != ob && wk.w[q])
                .collect();
            let [q] = others[..] else {
                return Err(
                    "body: the join is not entered from one block besides the opacity test's"
                        .into(),
                );
            };
            let block = &p.blocks[q].insts;
            (
                q,
                block.len()
                    - block
                        .iter()
                        .rev()
                        .take_while(|i| matches!(i.fields, Fields::Sopp { .. }))
                        .count(),
            )
        };
        let chooses = |inst: &Inst| {
            inst.name() == "v_cndmask_b32"
                && unmodified(inst)
                && vregs(inst).is_some_and(|(s, from)| {
                    moves
                        .iter()
                        .any(|&(r, ms)| ms == s && from.contains(&Some(r)))
                })
        };
        let block = &p.blocks[sb].insts;
        let mut start = end - block[..end].iter().rev().take_while(|i| chooses(i)).count();
        let run = &block[start..end];
        let mut masks: Vec<Arg> = run.iter().map(|i| raw(i)[2]).collect();
        masks.dedup();
        let [Arg::V(mask)] = masks[..] else {
            return Err("body: no selects of the candidate under one mask before the join".into());
        };
        // The candidate's triangle pointer: the other side of its select.
        let mut hits = Vec::new();
        for inst in run {
            let (a, (_, regs)) = (raw(inst), vregs(inst).expect("checked"));
            for k in 0..2 {
                if let (Arg::V(v), Some(reg)) = (a[k], regs[k])
                    && !moves.iter().any(|m| m.0 == reg)
                    && self.class(wk, v, sb, Bool::TRUE, &mut Vec::new()) == Seen::Is(Class::Tri)
                {
                    hits.push(reg);
                }
            }
        }
        let [hit] = hits[..] else {
            return Err("body: not one select of the candidate's triangle pointer".into());
        };
        if selects.iter().any(|x| {
            let a = self.args(x.2);
            raw(x.2)[2] == Arg::V(mask)
                && [0, 3]
                    .iter()
                    .all(|&k| a[..2].iter().any(|&x| self.konst(x) == Some(k)))
        }) {
            return Err("body: a first-hit query with a candidate body (not read yet)".into());
        }
        // (the compare right before the selects, if it makes their mask, goes with them)
        if start > 0 && block[start - 1].writes.iter().any(|w| w.1 == mask) {
            start -= 1;
        }
        let j = (sb, start);
        // C: past the opacity test and what the template still computes of the candidate
        // (the hit kind's parts and the barycentrics).
        let block = &p.blocks[ob].insts;
        let mut ci = oi + 1;
        while let Some(inst) = block.get(ci) {
            let a = self.args(inst);
            let v = inst.writes.first().map_or(crate::ir::NONE, |w| w.1);
            let template = inst.name() == "v_mov_b32" && self.konst(a[0]) == Some(0xfe)
                || inst.name() == "v_cmp_lt_f32"
                    && a[0] == Arg::K(0)
                    && matches!(a[1], Arg::V(r) if self.made(r, &["v_rcp_f32"]).is_some())
                || matches!(
                    self.result(wk, v, ob, Bool::TRUE, &mut Vec::new()),
                    Seen::Is(
                        Class::KindSel | Class::Ccw | Class::Kind | Class::BaryI | Class::BaryJ
                    )
                );
            if !template {
                break;
            }
            ci += 1;
        }
        let c = match (block.get(ci), p.blocks[ob].exit) {
            (Some(inst), Exit::Branch { taken, not_taken })
                if matches!(inst.fields, Fields::Sopp { .. }) && taken == jb && ji == 0 =>
            {
                (not_taken, 0)
            }
            (Some(inst), _) if jb == ob && !matches!(inst.fields, Fields::Sopp { .. }) => {
                (ob, ci)
            }
            _ => {
                return Err(
                    "body: the opacity test neither branches to the join nor runs on to it".into(),
                );
            }
        };
        Ok(Commits {
            tmin,
            first_hit: false,
            body: Some((c, j, hit)),
        })
    }

    /// What the template computed into `reg`, which the code after the walk (the body)
    /// reads as `values`, and what the query gives for it.
    fn meaning(
        &self,
        wk: &Walk,
        reg: u8,
        values: &[(Value, usize, Bool)],
        committed: bool,
    ) -> Result<Meaning, String> {
        let mut seen = Seen::Skip;
        self.blame.set(None);
        for &(v, at, l) in values {
            seen = join(seen, self.class(wk, v, at, l, &mut Vec::new()));
        }
        let Seen::Is(class) = seen else {
            let at = self
                .blame
                .get()
                .map_or(String::new(), |o| format!(" (what {o:#x} computes)"));
            return Err(format!(
                "v{reg}, read after the walk wrote it, holds nothing the template is known to compute{at}"
            ));
        };
        Ok(match (class, committed) {
            (Class::Tri, _) => Meaning::Hit,
            (Class::Inst, _) => Meaning::Instance,
            (Class::T, true) => Meaning::CommittedTOrEntry,
            (Class::T, false) => Meaning::T,
            (Class::Kind, _) | (Class::KindSel, false) => Meaning::HitKind,
            (Class::BaryI, _) => Meaning::BaryI,
            (Class::BaryJ, _) => Meaning::BaryJ,
            (Class::Ccw, false) | (Class::Count | Class::Cap, true) => Meaning::Zero,
            _ => return Err(format!("v{reg}: {class:?} where the query cannot give it")),
        })
    }

    /// The outputs and candidate registers of every walk: what a lane may read after X (in
    /// the body) of what the walk defines, with every walk a query that gives its outputs
    /// and reads its inputs. Each walk's depend on the others', so from none listed until
    /// they stand.
    fn outputs(&self, walks: &[Walk], sites: &mut [Site]) -> Result<(), String> {
        let p = self.p;
        for (wk, site) in walks.iter().zip(sites.iter_mut()) {
            if let Some(body) = &mut site.body {
                body.vcc = vcc_keeper(p, &wk.w, &body.range)?;
            }
        }
        // Which registers first (all the liveness asks of a list), their meanings standing in.
        let hits: Vec<Option<u8>> = sites
            .iter()
            .map(|s| s.body.as_ref().map(|b| b.candidates[0].0))
            .collect();
        let mut lists: Vec<(Vec<Reg>, Vec<Reg>)> = vec![Default::default(); walks.len()];
        let mut settled = false;
        for _ in 0..walks.len() + 3 {
            let (live, at_c) = lane_live_in(p, &mut self.lanes.borrow_mut(), sites)?;
            let mut found = Vec::new();
            for (k, wk) in walks.iter().enumerate() {
                let defined = walk_defs(p, &sites[k]);
                let x = x_reach(&mut self.lanes.borrow_mut(), k, wk.x);
                let read = live[wk.x].iter().filter(|(r, reads)| {
                    **r != Reg::S(EXEC)
                        && defined.contains(r)
                        && may_read(&mut self.lanes.borrow_mut(), x, reads)
                });
                let outs: Vec<Reg> = read.map(|x| *x.0).collect();
                let mut cands: Vec<Reg> = hits[k].map(Reg::V).into_iter().collect();
                if let Some(range) = sites[k].range() {
                    let read = at_c[k].iter().filter(|(r, reads)| {
                        **r != Reg::S(EXEC)
                            && defined.contains(r)
                            && !cands.contains(r)
                            && reads.keys().any(|&b| b == ANYWHERE || range.blocks[b])
                    });
                    let read: Vec<Reg> = read.map(|x| *x.0).collect();
                    cands.extend(read);
                }
                found.push((outs, cands));
            }
            if found == lists {
                settled = true;
                break;
            }
            for (k, (outs, cands)) in found.iter().enumerate() {
                let vgprs = |regs: &[Reg]| -> Vec<u8> {
                    regs.iter()
                        .filter_map(|r| if let Reg::V(v) = *r { Some(v) } else { None })
                        .collect()
                };
                sites[k].outputs = vgprs(outs)
                    .into_iter()
                    .map(|v| (v, Meaning::Zero))
                    .collect();
                if let Some(body) = &mut sites[k].body {
                    let stand = |v: u8| {
                        (
                            v,
                            if hits[k] == Some(v) {
                                Meaning::Hit
                            } else {
                                Meaning::Zero
                            },
                        )
                    };
                    body.candidates = vgprs(cands).into_iter().map(stand).collect();
                }
            }
            lists = found;
        }
        if !settled {
            return Err("the walks' outputs do not settle".into());
        }
        // Then what the template computed into each.
        for (k, (wk, (outs, cands))) in walks.iter().zip(lists).enumerate() {
            let at = |why: String| format!("site {k} (E {:#x}): {why}", p.blocks[wk.e].offset);
            let vgpr = |r: Reg| match r {
                Reg::V(v) => Ok(v),
                r => Err(at(format!(
                    "{r:?}, which the walk defines, is read after it"
                ))),
            };
            let mut outputs = Vec::new();
            for r in outs {
                let reg = vgpr(r)?;
                let mut values = Vec::new();
                for &q in p.blocks[wk.x].preds.iter().filter(|&&q| wk.w[q]) {
                    let v = self
                        .value_at(q, p.blocks[q].insts.len(), r)
                        .ok_or_else(|| at(format!("v{reg} has no value at X")))?;
                    values.push((v, q, Bool::TRUE));
                }
                outputs.push((reg, self.meaning(wk, reg, &values, true).map_err(at)?));
            }
            let mut candidates = Vec::new();
            if let Some(range) = sites[k].range() {
                let (cb, ci) = range.c;
                let l = self.ran(cb, ci);
                for r in cands {
                    let reg = vgpr(r)?;
                    let v = self
                        .value_at(cb, ci, r)
                        .ok_or_else(|| at(format!("v{reg} has no value at C")))?;
                    let meaning = self.meaning(wk, reg, &[(v, cb, l)], false).map_err(at)?;
                    // (the pointer whose select gave the commit: [`commit_of`])
                    if hits[k] == Some(reg) && meaning != Meaning::Hit {
                        return Err(at("commit: the candidate's pointer is no triangle's at C".into()));
                    }
                    candidates.push((reg, meaning));
                }
            }
            use Meaning::*;
            let place = |order: &[Meaning], m: Meaning| order.iter().position(|&o| o == m);
            outputs.sort_by_key(|o| {
                (
                    place(
                        &[
                            Hit,
                            Instance,
                            CommittedTOrEntry,
                            HitKind,
                            BaryI,
                            BaryJ,
                            Zero,
                        ],
                        o.1,
                    ),
                    o.0,
                )
            });
            candidates.sort_by_key(|c| {
                (
                    place(&[T, HitKind, BaryI, BaryJ, Zero, Hit, Instance], c.1),
                    c.0,
                )
            });
            sites[k].outputs = outputs;
            if let Some(body) = &mut sites[k].body {
                body.candidates = candidates;
            }
        }
        Ok(())
    }

    /// The node pointer a read of `a` at block `at` sees in the lanes `l`, through copies:
    /// one of `seeds`, the same place's in every such lane.
    fn pointer(&self, seeds: &Seeds, a: Arg, at: usize, l: Bool, depth: u32) -> Option<Value> {
        let Arg::V(v) = a else { return None };
        let mut found: Option<Value> = None;
        for (x, at, l) in self.versions(v, at, l) {
            let p = if seeds.contains_key(&x) {
                x
            } else if depth < 16
                && let Some((copy, a)) = self.made(x, &COPIES)
                && unmodified(copy)
            {
                self.pointer(seeds, a[0], at, l, depth + 1)?
            } else if depth < 16 && self.phi(x).is_some() {
                let mut one: Option<Value> = None;
                for (a, at, l) in self.brought(x, at, l) {
                    let p = self.pointer(seeds, Arg::V(a), at, l, depth + 1)?;
                    if one.is_some_and(|o| seeds[&o] != seeds[&p]) {
                        return None;
                    }
                    one = Some(p);
                }
                one?
            } else {
                return None;
            };
            if found.is_some_and(|f| seeds[&f] != seeds[&p]) {
                return None;
            }
            found = Some(p);
        }
        found
    }

    /// The low dword of an address as sums, one per value a lane of `l` may see at block
    /// `at`. `phis`: the joins being looked through.
    fn sums(
        &self,
        seeds: &Seeds,
        a: Arg,
        at: usize,
        l: Bool,
        fuel: &mut u32,
        phis: &mut Vec<Value>,
    ) -> Vec<Sum> {
        let v = match a {
            Arg::K(k) => return vec![(k, BTreeMap::new())],
            Arg::V(v) => v,
            Arg::Other => return Vec::new(),
        };
        let opaque = |v: Value| (0, BTreeMap::from([(Term::Val(v), 1)]));
        let term = |t: Term| Some(vec![(0, BTreeMap::from([(t, 1)]))]);
        let mut out: Vec<Sum> = Vec::new();
        for (x, at, l) in self.versions(v, at, l) {
            *fuel = fuel.saturating_sub(1);
            if *fuel > 0 && self.phi(x).is_some() && !phis.contains(&x) {
                phis.push(x);
                for (a, at, l) in self.brought(x, at, l) {
                    out.extend(self.sums(seeds, Arg::V(a), at, l, fuel, phis));
                }
                phis.pop();
                continue;
            }
            let Some(inst) = self.def(x).filter(|i| {
                *fuel > 0 && x != crate::ir::NONE && i.writes[0].1 == x && unmodified(i)
            }) else {
                out.push(opaque(x));
                continue;
            };
            let a = raw(inst);
            let name = inst.name();
            let mut of = |s: &Self, a: Arg| s.sums(seeds, a, at, l, fuel, phis);
            let scaled = |sums: Vec<Sum>, k: u32| -> Vec<Sum> {
                sums.into_iter()
                    .map(|(c, t)| (c << k, t.into_iter().map(|(t, f)| (t, f << k)).collect()))
                    .collect()
            };
            let added = |x: &[Sum], y: &[Sum]| -> Vec<Sum> {
                let mut out = Vec::new();
                for (c, t) in x {
                    for (d, u) in y {
                        let mut t = t.clone();
                        for (&term, &f) in u {
                            let e = t.entry(term).or_insert(0);
                            *e = e.wrapping_add(f);
                        }
                        out.push((c.wrapping_add(*d), t));
                    }
                }
                out
            };
            let one: Option<Vec<Sum>> = if COPIES.contains(&name) {
                Some(of(self, a[0]))
            } else if let Some((y, k @ 0..32)) = self.shift(x, false) {
                Some(scaled(of(self, y), k))
            } else if let Some((y, 3)) = self.shift(x, true)
                && let Some(p) = self.pointer(seeds, y, at, l, 0)
            {
                term(Term::Idx(p))
            } else if ANDS.contains(&name)
                && let Some((y, 7)) = self.with_k(&a)
                && let Some(p) = self.pointer(seeds, Arg::V(y), at, l, 0)
            {
                term(Term::Kind(p))
            } else if ADDS.contains(&name) {
                let (x, y) = (of(self, a[0]), of(self, a[1]));
                Some(added(&x, &y))
            } else if name == "v_lshl_add_u32"
                && let Some(k @ 0..32) = self.konst(a[1])
            {
                let (x, y) = (of(self, a[0]), of(self, a[2]));
                Some(added(&scaled(x, k), &y))
            } else if ORS.contains(&name)
                && let Some((y, k)) = self.with_k(&a)
            {
                // (an OR into bits known 0 adds)
                let low = |s: &Self, (c, t): &Sum| {
                    let of = |term: &Term| match *term {
                        Term::Val(v) => s
                            .made(v, &ANDS)
                            .and_then(|(_, a)| s.with_k(&a))
                            .map_or(0, |x| x.1.trailing_zeros()),
                        _ => 0,
                    };
                    t.iter()
                        .map(|(term, f)| f.trailing_zeros() + of(term))
                        .chain([c.trailing_zeros()])
                        .min()
                        .unwrap_or(32)
                };
                let sums = of(self, Arg::V(y));
                sums.iter()
                    .all(|s| u64::from(k) < 1 << low(self, s))
                    .then(|| added(&sums, &[(k, BTreeMap::new())]))
            } else if name == "v_cndmask_b32"
                && let Arg::V(m) = a[2]
                && let Some((_, c)) = self.made(m, &["v_cmp_gt_u32"])
                && c[0] == Arg::K(2)
            {
                // 52 + 4 * kind where the kind is below 2, else 52: the primitive's offset in
                // its triangle node.
                let (x, y, kind) = (of(self, a[0]), of(self, a[1]), of(self, c[1]));
                match (&x[..], &y[..], &kind[..]) {
                    ([(52, none)], [(52, by)], [(0, of)]) if none.is_empty() => {
                        match (single(by), single(of)) {
                            (Some((Term::Kind(p), 4)), Some((Term::Kind(q), 1)))
                                if seeds[&p] == seeds[&q] =>
                            {
                                term(Term::Sel(p))
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            out.extend(one.unwrap_or_else(|| vec![opaque(x)]));
        }
        out.sort();
        out.dedup();
        out
    }

    /// The field the `global_load_dword` at `at` reads, and of which sites' node pointer
    /// (what it points at, and whether it is the committed one) its address is made; `None`
    /// where its address is made of none.
    fn field(
        &self,
        seeds: &Seeds,
        at: (usize, usize),
        depth: u32,
    ) -> Result<Option<(BTreeSet<usize>, Meaning, bool, Field)>, String> {
        let load = self.inst(at);
        let why = || {
            format!(
                "the load at {:#x} through a node pointer is of no field known",
                load.machine.offset
            )
        };
        let Fields::Flat {
            addr: Some(addr),
            saddr:
                Some(Operand::Scalar {
                    code: crate::gfx10::NULL,
                    ..
                }),
            offset: 0,
            ..
        } = load.fields
        else {
            return Ok(None);
        };
        let Some(low) = regs_of(&addr).first().and_then(|&r| load.read(r)) else {
            return Ok(None);
        };
        let l = self.ran(at.0, at.1);
        let sums = self.sums(seeds, Arg::V(low), at.0, l, &mut 4096, &mut Vec::new());
        let pointer = |t: &Term| !matches!(t, Term::Val(_));
        if !sums.iter().any(|s| s.1.keys().any(pointer)) {
            return Ok(None);
        }
        let mut found: Option<(BTreeSet<usize>, Meaning, bool, Field)> = None;
        let mut bases = Vec::new();
        for (c, terms) in &sums {
            let mut idx = terms.iter().filter(|t| pointer(t.0));
            let Some((&Term::Idx(p), &64)) = idx.next() else {
                return Err(why());
            };
            let sel = match idx.next() {
                None => false,
                Some((&Term::Sel(q), &1)) if seeds[&q] == seeds[&p] => true,
                _ => return Err(why()),
            };
            let vals: Vec<(Value, u32)> = terms
                .iter()
                .filter_map(|(t, &f)| {
                    if let Term::Val(v) = *t {
                        Some((v, f))
                    } else {
                        None
                    }
                })
                .collect();
            let [(base, factor)] = vals[..] else {
                return Err(why());
            };
            let (sites, meaning, committed) = &seeds[&p];
            let field = match (meaning, sel, c) {
                (Meaning::Instance, false, 48) => Field::InstanceId,
                (Meaning::Instance, false, 52) => Field::Contribution,
                (Meaning::Instance, false, 56 | 60) => Field::Base,
                (Meaning::Instance, false, 112) => Field::InstanceIndex,
                (Meaning::Hit, false, 48) => Field::Geometry,
                (Meaning::Hit, true, 0) => Field::Primitive,
                _ => return Err(why()),
            };
            if *meaning == Meaning::Hit {
                bases.push(Some(base).filter(|_| factor == 256));
            }
            match &mut found {
                None => found = Some((sites.clone(), *meaning, *committed, field)),
                Some(f) if (f.1, f.2, f.3) == (*meaning, *committed, field) => f.0.extend(sites),
                _ => return Err(why()),
            }
        }
        // A triangle's node is at the base its instance's record names, in 256s.
        let Some(found) = found else {
            return Err(why());
        };
        bases.dedup();
        for base in bases {
            let from = base
                .and_then(|b| self.defs.get(&b).copied())
                .filter(|d| d.1 != usize::MAX && depth == 0);
            match from.map(|d| self.field(seeds, d, 1)).transpose()?.flatten() {
                Some((sites, _, committed, Field::Base))
                    if (&sites, committed) == (&found.0, found.2) => {}
                _ => return Err(why()),
            }
        }
        Ok(Some(found))
    }

    /// The field loads: of the committed hit after the walks, of the candidate in a body;
    /// and the pairs, two sites whose committed pointers one load may read.
    fn loads(&self, walks: &[Walk], sites: &mut [Site]) -> Result<(), String> {
        let p = self.p;
        let mut seeds = Seeds::new();
        for (k, (wk, site)) in walks.iter().zip(&*sites).enumerate() {
            let lists = [
                (&site.outputs[..], true),
                (site.body.as_ref().map_or(&[][..], |b| &b.candidates), false),
            ];
            for (list, committed) in lists {
                for &(reg, meaning) in list.iter().filter(|o| o.1.pointer()) {
                    for v in walk_values(p, &wk.w, site.range(), &[reg]) {
                        seeds.insert(v, (BTreeSet::from([k]), meaning, committed));
                    }
                }
            }
        }
        // What a committed pointer is where paths from two sites join; a join of two kinds
        // (the IR joins dead registers too) is neither.
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut mixed: HashSet<Value> = HashSet::new();
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().filter(|&&b| !self.inside[b]) {
                for ph in &p.blocks[b].phis {
                    if mixed.contains(&ph.value) {
                        continue;
                    }
                    let from: Vec<&(BTreeSet<usize>, Meaning, bool)> = ph
                        .args
                        .iter()
                        .filter_map(|a| seeds.get(a))
                        .filter(|s| s.2)
                        .collect();
                    let Some(first) = from.first() else { continue };
                    if from.iter().any(|s| s.1 != first.1)
                        || ph.args.iter().any(|a| mixed.contains(a))
                    {
                        seeds.remove(&ph.value);
                        mixed.insert(ph.value);
                        changed = true;
                        continue;
                    }
                    let all = (
                        from.iter().flat_map(|s| s.0.iter().copied()).collect(),
                        first.1,
                        true,
                    );
                    if seeds.get(&ph.value) != Some(&all) {
                        seeds.insert(ph.value, all);
                        changed = true;
                    }
                }
                for inst in p.blocks[b]
                    .insts
                    .iter()
                    .filter(|i| i.name() == "v_mov_b32" && unmodified(i))
                {
                    if let Arg::V(from) = raw(inst)[0]
                        && let Some(seed) = seeds.get(&from).filter(|s| s.2).cloned()
                        && seeds.get(&inst.writes[0].1) != Some(&seed)
                    {
                        seeds.insert(inst.writes[0].1, seed);
                        changed = true;
                    }
                }
            }
        }
        let mut loads: Vec<Vec<((usize, usize), Field)>> = vec![Vec::new(); sites.len()];
        let mut inner = loads.clone();
        for (b, block) in p.blocks.iter().enumerate() {
            if self.lanes.borrow().index[b] == usize::MAX {
                continue;
            }
            let k = walks.iter().position(|wk| wk.w[b]);
            for (i, load) in block
                .insts
                .iter()
                .enumerate()
                .filter(|(_, i)| i.name() == "global_load_dword")
            {
                let body = k.filter(|&k| sites[k].range().is_some_and(|r| r.contains(b, i)));
                if k.is_some() && body.is_none() {
                    continue;
                }
                let Some((from, _, committed, field)) = self.field(&seeds, (b, i), 0)? else {
                    continue;
                };
                let o = load.machine.offset;
                let first = *from.first().expect("a seed has a site");
                match (body, from.len()) {
                    (Some(k), 1) if !committed && first == k => inner[k].push(((b, i), field)),
                    (None, 1) if committed => loads[first].push(((b, i), field)),
                    (None, 2) if committed => {
                        let other = *from.last().expect("two");
                        if sites[first].pair.is_some_and(|m| m != other)
                            || sites[other].pair.is_some_and(|m| m != first)
                        {
                            return Err(format!(
                                "the load at {o:#x} pairs a site that has another pair"
                            ));
                        }
                        (sites[first].pair, sites[other].pair) = (Some(other), Some(first));
                        loads[first].push(((b, i), field));
                    }
                    _ => {
                        return Err(format!(
                            "the load at {o:#x} reads through a node pointer of another place"
                        ));
                    }
                }
            }
        }
        for ((site, mut loads), mut inner) in sites.iter_mut().zip(loads).zip(inner) {
            loads.sort_by_key(|l| self.inst(l.0).machine.offset);
            inner.sort_by_key(|l| self.inst(l.0).machine.offset);
            site.loads = loads;
            if let Some(body) = &mut site.body {
                body.loads = inner;
            }
        }
        Ok(())
    }
}

/// The sites of `p`, in the order of their entries; `st` and `res` are its structure and
/// resources ([`super::structured`]).
pub(super) fn derive(
    p: &Program,
    st: &Structured,
    res: Option<&crate::resource::Resources>,
) -> Result<Vec<Site>, String> {
    if p.wave64 {
        return Err("a wave64 program (the sites are read for wave32)".into());
    }
    let mut code = Code::new(p, Lanes::new(p, st, res)?);
    let mut walks = code.walks()?;
    if walks.is_empty() {
        return Err("no walk".into());
    }
    for wk in &walks {
        for (b, _) in wk.w.iter().enumerate().filter(|(_, x)| **x) {
            code.inside[b] = true;
        }
    }
    let mut sites = Vec::new();
    for (k, wk) in walks.iter_mut().enumerate() {
        let entry = p.blocks[wk.e].offset;
        let at = |why: String| format!("site {k} (E {entry:#x}): {why}");
        let (view, root) = code.root(wk).map_err(at)?;
        let (cull, opacity, mask) = code.instance(wk).map_err(at)?;
        let commits = code.commits(wk).map_err(at)?;
        let (mut flags, mut body) = (cull, None);
        match commits.body {
            // (no candidate path: every triangle that passes commits, whatever its opacity)
            None => {
                flags |= FORCE_OPAQUE
                    | if commits.first_hit {
                        ACCEPT_FIRST_HIT_AND_END_SEARCH
                    } else {
                        0
                    }
            }
            Some(_) if opacity == Some(FORCE_OPAQUE) => {
                return Err(at(
                    "body: a candidate path in a query that forces opaque".into()
                ));
            }
            Some((c, j, hit)) => {
                flags |= opacity.unwrap_or(0);
                let range = body_range(p, wk.e, c, j, &wk.w).map_err(at)?;
                let (decision, commit) = commit_of(p, &range, hit).map_err(at)?;
                body = Some(Body {
                    range,
                    vcc: None,
                    decision,
                    commit,
                    candidates: vec![(hit, Meaning::Hit)],
                    loads: Vec::new(),
                });
            }
        }
        sites.push(Site {
            entry,
            e: wk.e,
            x: wk.x,
            w: wk.w.clone(),
            test: wk.test,
            bottom: wk.bottom,
            ray: wk.ray,
            view,
            roots: vec![root],
            flags,
            mask,
            tmin: commits.tmin,
            outputs: Vec::new(),
            loads: Vec::new(),
            body,
            pair: None,
        });
    }
    code.lanes.borrow_mut().set_walks(&sites);
    code.outputs(&walks, &mut sites)?;
    code.loads(&walks, &mut sites)?;
    if code.lanes.borrow().b.overflowed() {
        return Err(TOO_LARGE.into());
    }
    Ok(sites)
}

#[cfg(test)]
#[path = "derive_tests.rs"]
mod tests;
