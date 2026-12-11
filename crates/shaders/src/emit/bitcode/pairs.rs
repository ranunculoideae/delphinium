//! Lane pairs: a module written for waves of 64 lanes, rewritten so that every thread carries
//! two of those lanes, for a host whose waves have 32.
//!
//! A console wave of 64 lanes then is one host wave: host lane `n` holds console lanes `n`
//! (the thread's first lane, "A") and `n + 32` (its second, "B"). Nothing has to cross from
//! one host wave to another, so the form needs no group barrier and no group memory for the
//! wave-wide values (a ballot is the first lanes' ballot with the second lanes' above it, a
//! reduction is the two reductions combined, a lane read picks the half). A thread group of
//! `g` console threads is declared with `g / 2` host threads.
//!
//! What the module must be: the program as the console runs it, every branch on a lane mask
//! taken by the whole wave ([`crate::structure::structure_wide`] with every such branch), so
//! that the only branches a single lane takes are the ones around a guarded instruction (a
//! store under EXEC). The rewrite then is mechanical:
//! - A value is *uniform* when every lane of the wave computes the same: constants, what is
//!   computed from uniform values alone, and the results of the wave's reductions. Everything
//!   else is *varying* and is computed twice, once per lane of the thread, as is every
//!   instruction with an effect (each lane stores for itself).
//! - A branch on a uniform condition stays: all 64 lanes go the same way. A branch on a
//!   varying condition must close a region with one way in and one join (the guarded
//!   instruction's `if`); the region is run twice in a row, once under each lane's condition,
//!   and the values joined after it are joined once per lane.
//! - The wave operations are the 64-lane wave's: see [`Pairing::wave_op`].
//!
//! Anything else (a wave operation inside a per-lane region, a lane ending the program inside
//! one, group memory, a barrier) is refused with its reason, and the program keeps its other
//! forms.

use std::collections::HashSet;
use std::hash::BuildHasherDefault;

use super::{
    Attr, Bin, FxHashMap, FxHasher, Inst, Module, Op, Rmw, Term, Ty, TypeDef, V,
    for_each_operand, map_operands, pred, successors,
};

type FxHashSet<K> = HashSet<K, BuildHasherDefault<FxHasher>>;

type Why = &'static str;

// `dx.op` codes.
const BARRIER: i64 = 80;
const THREAD_ID: i64 = 93;
const THREAD_ID_IN_GROUP: i64 = 95;
const FLAT_THREAD_ID: i64 = 96;
const WAVE_IS_FIRST_LANE: i64 = 110;
const WAVE_LANE_INDEX: i64 = 111;
const WAVE_LANE_COUNT: i64 = 112;
const WAVE_ANY: i64 = 113;
const WAVE_ALL: i64 = 114;
const WAVE_ALL_EQUAL: i64 = 115;
const WAVE_BALLOT: i64 = 116;
const WAVE_READ_AT: i64 = 117;
const WAVE_READ_FIRST: i64 = 118;
const WAVE_ACTIVE_OP: i64 = 119;
const WAVE_ACTIVE_BIT: i64 = 120;
const WAVE_PREFIX_OP: i64 = 121;
const QUAD_READ_AT: i64 = 122;
const QUAD_OP: i64 = 123;
const WAVE_ALL_BIT_COUNT: i64 = 135;
const WAVE_PREFIX_BIT_COUNT: i64 = 136;

const NOT_KNOWN: Why = "lane pairs: a wave or thread operation the pairing does not know";
const IN_REGION: Why = "lane pairs: a wave operation inside a per-lane branch";
const LEAVES: Why = "lane pairs: a lane leaving the program inside a per-lane branch";
const ENTERED: Why = "lane pairs: a per-lane branch entered from elsewhere";
const JOINED: Why = "lane pairs: a per-lane branch joining other paths";
const LOOPS: Why = "lane pairs: a per-lane loop";
const MEMORY: Why = "lane pairs: thread-group memory";
const BALLOT_USE: Why = "lane pairs: a ballot read other than by its dwords";
const REDUCTION: Why = "lane pairs: a wave reduction the pairing does not combine";
const MALFORMED: Why = "lane pairs: the paired module is not well formed";

/// Immediate dominators of the graph `succ` from `root` (Cooper, Harvey and Kennedy;
/// `usize::MAX` for nodes not reached).
fn idoms(succ: &[Vec<usize>], root: usize) -> Vec<usize> {
    super::graph_doms(succ.len(), root, |b| succ[b].as_slice()).2
}

struct Pairing<'m> {
    m: &'m mut Module,
    /// Per instruction of the module as it came: whether its value differs between lanes.
    var: Vec<bool>,
    /// Per block: the block whose per-lane branch opens the region holding it.
    head: Vec<Option<usize>>,
    /// Per such opening block: where its region joins.
    join: FxHashMap<usize, usize>,
    /// The joins.
    joins: FxHashSet<usize>,
    /// The two lanes' values of an instruction, where they are not the instruction itself.
    map: FxHashMap<u32, [V; 2]>,
    /// The ballots of the first and of the second lanes, by the 64-lane ballot.
    ballots: FxHashMap<u32, [V; 2]>,
    /// Phis whose operands are named when every block is done: (phi, lane).
    later: Vec<(u32, usize)>,
    /// The console lane and the console thread index of the thread's two lanes.
    lane: [V; 2],
    flat: [V; 2],
}

impl Module {
    /// The `dx.op` code of instruction `i`, if it is such a call.
    pub(super) fn dx_code(&self, i: u32) -> Option<i64> {
        match &self.insts[i as usize].op {
            Op::Call(f, args) if self.funcs[*f as usize].name.starts_with("dx.op.") => {
                args.first().and_then(|&a| self.int_value(a))
            }
            _ => None,
        }
    }

    /// Rewrites the module (one written for waves of 64 lanes, see the module notes) for
    /// host waves of 32 whose threads each run console lanes `n` and `n + 32`.
    ///
    /// `counter`: a dword of group memory (the array and the index) from which the host waves
    /// of a group take their console wave's number, with the mode of the group barrier that
    /// orders it; none for a group of one console wave. A GPU need not give a host wave
    /// consecutive thread indices, so the waves count themselves: every thread zeroes the
    /// dword, the group meets, each wave's first lane adds 64 and the wave takes what it
    /// found. In the entry block, which every thread runs.
    pub fn pair_lanes(&mut self, counter: Option<(V, u32, u32)>) -> Result<(), Why> {
        // (no group memory but the counter's)
        let own = counter.map(|c| c.0);
        if (0..self.globals.len()).any(|g| self.globals[g].init.is_none() && own != Some(V::Global(g as u32))) {
            return Err(MEMORY);
        }
        let (rpo, preds, _) = self.analyze();
        let n = self.blocks.len();
        let count = self.insts.len();
        // post-dominators: the reversed graph from an exit node behind every return
        let mut back: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
        for &b in &rpo {
            let s = successors(self.blocks[b].term);
            if s.is_empty() {
                back[n].push(b);
            }
            for &t in s.iter() {
                back[t].push(b);
            }
        }
        let ipdom = idoms(&back, n);

        // What varies between lanes, and the per-lane regions, to a fixpoint: a region's
        // values and the values joined behind it vary, which can make more branches per-lane.
        let mut var = vec![false; count];
        let mut head: Vec<Option<usize>> = vec![None; n];
        let mut join: FxHashMap<usize, usize> = FxHashMap::default();
        let mut joins: FxHashSet<usize> = FxHashSet::default();
        loop {
            let mut changed = false;
            joins.clear();
            joins.extend(join.values().copied());
            // values
            loop {
                let mut more = false;
                for &b in &rpo {
                    let regional = head[b].is_some();
                    let joined = joins.contains(&b);
                    for (k, &i) in self.blocks[b].phis.iter().chain(&self.blocks[b].body).enumerate() {
                        if var[i as usize] {
                            continue;
                        }
                        let is_var = |v: V| matches!(v, V::Inst(x) if var[x as usize]);
                        let inst = &self.insts[i as usize];
                        let v = regional
                            || joined && k < self.blocks[b].phis.len()
                            || match (self.dx_code(i), &inst.op) {
                                (Some(WAVE_LANE_INDEX | FLAT_THREAD_ID | WAVE_PREFIX_OP), _) => true,
                                (Some(WAVE_ANY | WAVE_ALL | WAVE_BALLOT | WAVE_READ_FIRST | WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT), _) => {
                                    false
                                }
                                (Some(WAVE_READ_AT), Op::Call(_, args)) => args.get(2).is_some_and(|&l| is_var(l)),
                                _ => {
                                    let mut any = self.effect(i);
                                    for_each_operand(&inst.op, |v| any |= is_var(v));
                                    any
                                }
                            };
                        if v {
                            var[i as usize] = true;
                            more = true;
                        }
                    }
                }
                changed |= more;
                if !more {
                    break;
                }
            }
            // regions, anew: outermost first (a region holds the per-lane branches inside it)
            let was = join.clone();
            head.fill(None);
            join.clear();
            for &h in &rpo {
                if head[h].is_some() {
                    continue;
                }
                let Some(Term::CondBr(c, t, f)) = self.blocks[h].term else { continue };
                if t == f || !matches!(c, V::Inst(x) if var[x as usize]) {
                    continue;
                }
                let j = ipdom[h];
                if j >= n {
                    return Err(LEAVES);
                }
                let mut region = Vec::new();
                let mut stack = vec![t, f];
                while let Some(x) = stack.pop() {
                    if x == j || head[x] == Some(h) {
                        continue;
                    }
                    if x == h {
                        return Err(LOOPS);
                    }
                    if head[x].is_some() {
                        return Err(ENTERED);
                    }
                    head[x] = Some(h);
                    region.push(x);
                    stack.extend(successors(self.blocks[x].term).iter().copied());
                }
                let inside = |p: usize| p == h || head[p] == Some(h);
                if region.iter().any(|&x| !preds[x].iter().all(|&p| inside(p))) {
                    return Err(ENTERED);
                }
                if !preds[j].iter().all(|&p| inside(p)) {
                    return Err(JOINED);
                }
                join.insert(h, j);
            }
            if !changed && was == join {
                break;
            }
        }

        // what the rewrite cannot carry
        let mut ballots: FxHashSet<u32> = FxHashSet::default();
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let inst = &self.insts[i as usize];
                if matches!(inst.op, Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)) {
                    return Err(MEMORY);
                }
                let Some(code) = self.dx_code(i) else { continue };
                // (whatever else asks which lanes run it)
                if let Op::Call(f, _) = &inst.op
                    && super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Lanes
                    && !matches!(code, WAVE_LANE_INDEX | WAVE_ANY | WAVE_ALL | WAVE_BALLOT..=WAVE_PREFIX_OP)
                {
                    return Err(NOT_KNOWN);
                }
                match code {
                    BARRIER => return Err(MEMORY),
                    THREAD_ID | THREAD_ID_IN_GROUP | WAVE_IS_FIRST_LANE | WAVE_LANE_COUNT | WAVE_ALL_EQUAL | QUAD_READ_AT
                    | QUAD_OP | WAVE_ALL_BIT_COUNT | WAVE_PREFIX_BIT_COUNT => return Err(NOT_KNOWN),
                    WAVE_ANY | WAVE_ALL | WAVE_BALLOT | WAVE_READ_AT | WAVE_READ_FIRST | WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT
                    | WAVE_PREFIX_OP
                        if head[b].is_some() =>
                    {
                        return Err(IN_REGION);
                    }
                    WAVE_BALLOT => {
                        ballots.insert(i);
                    }
                    WAVE_ACTIVE_OP | WAVE_PREFIX_OP => {
                        let Op::Call(_, args) = &inst.op else { unreachable!() };
                        let op = args.get(2).and_then(|&a| self.int_value(a));
                        let plain = matches!(
                            self.types[inst.ty.0 as usize],
                            TypeDef::Int(32) | TypeDef::Float | TypeDef::Double
                        );
                        let double = self.types[inst.ty.0 as usize] == TypeDef::Double;
                        let ok = match (code, op) {
                            (_, Some(0)) => plain,
                            (WAVE_ACTIVE_OP, Some(2 | 3)) => plain && !double,
                            _ => false,
                        };
                        if !ok {
                            return Err(REDUCTION);
                        }
                    }
                    WAVE_ACTIVE_BIT => {
                        let Op::Call(_, args) = &inst.op else { unreachable!() };
                        if !matches!(args.get(2).and_then(|&a| self.int_value(a)), Some(0..=2)) {
                            return Err(REDUCTION);
                        }
                    }
                    _ => {}
                }
            }
        }
        for &b in &rpo {
            for &i in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                let inst = &self.insts[i as usize];
                let mut bad = false;
                for_each_operand(&inst.op, |v| {
                    bad |= matches!(v, V::Inst(x) if ballots.contains(&x)) && !matches!(inst.op, Op::Extract(_, 0 | 1));
                });
                if bad {
                    return Err(BALLOT_USE);
                }
            }
        }

        // The thread's two lanes and their console thread indices, at the top of the entry
        // block.
        let i32t = self.int(32);
        let mut pro: Vec<u32> = Vec::new();
        let lane_a = {
            let f = self.dx_func("waveGetLaneIndex", Attr::ReadOnly, i32t, &[]);
            let code = self.i32(WAVE_LANE_INDEX as u32);
            self.make(&mut pro, i32t, Op::Call(f, vec![code]))
        };
        let k32 = self.i32(32);
        let lane_b = self.make(&mut pro, i32t, Op::Bin(Bin::Add, lane_a, k32));
        let mut split = None;
        let base = match counter {
            None => self.i32(0),
            Some((lds, slot, mode)) => {
                let TypeDef::Ptr(arr, space) = self.types[self.type_of(lds).0 as usize] else {
                    return Err(MEMORY);
                };
                let TypeDef::Array(_, elem) = self.types[arr.0 as usize] else {
                    return Err(MEMORY);
                };
                let pty = self.ptr_in(elem, space);
                let (zero, slot) = (self.i32(0), self.i32(slot));
                let void = self.void();
                let ptr = self.make(&mut pro, pty, Op::Gep(arr, lds, vec![zero, slot]));
                self.make(&mut pro, void, Op::Store(ptr, zero));
                let f = self.dx_func("barrier", Attr::NoDuplicate, void, &[i32t]);
                let (code, mode) = (self.i32(BARRIER as u32), self.i32(mode));
                self.make(&mut pro, void, Op::Call(f, vec![code, mode]));
                let i1t = self.int(1);
                let first = self.make(&mut pro, i1t, Op::Cmp(pred::EQ, lane_a, zero));
                let mut inc = Vec::new();
                let k64 = self.i32(64);
                let old = self.make(&mut inc, i32t, Op::AtomicRmw(Rmw::Add, ptr, k64));
                let mut join_phis = Vec::new();
                let raw = self.make(&mut join_phis, i32t, Op::Phi(Vec::new()));
                split = Some((first, inc, old, zero, join_phis, raw, std::mem::take(&mut pro)));
                let f = self.dx_func("waveReadLaneFirst.i32", Attr::NoUnwind, i32t, &[i32t]);
                let code = self.i32(WAVE_READ_FIRST as u32);
                self.make(&mut pro, i32t, Op::Call(f, vec![code, raw]))
            }
        };
        let flat_a = self.make(&mut pro, i32t, Op::Bin(Bin::Add, base, lane_a));
        let flat_b = self.make(&mut pro, i32t, Op::Bin(Bin::Add, flat_a, k32));

        let mut p = Pairing {
            m: self,
            var,
            head,
            join,
            joins,
            map: FxHashMap::default(),
            ballots: FxHashMap::default(),
            later: Vec::new(),
            lane: [lane_a, lane_b],
            flat: [flat_a, flat_b],
        };
        // (every lane's own number and thread index, wherever they are asked for)
        for &b in &rpo {
            for &i in &p.m.blocks[b].body {
                match p.m.dx_code(i) {
                    Some(WAVE_LANE_INDEX) => {
                        p.map.insert(i, p.lane);
                    }
                    Some(FLAT_THREAD_ID) => {
                        p.map.insert(i, p.flat);
                    }
                    _ => {}
                }
            }
        }
        for &b in &rpo {
            if p.head[b].is_some() {
                continue; // with its region
            }
            p.block(b, if b == 0 { std::mem::take(&mut pro) } else { Vec::new() })?;
        }
        for (i, lane) in std::mem::take(&mut p.later) {
            let mut op = p.m.insts[i as usize].op.clone();
            map_operands(&mut op, |v| *v = p.at(*v, lane));
            p.m.insts[i as usize].op = op;
        }
        if let Some((first, inc, old, zero, join_phis, V::Inst(raw), pre)) = split {
            let inc_blk = self.new_block();
            let join_blk = self.new_block();
            self.insts[raw as usize].op = Op::Phi(vec![(old, inc_blk), (zero, 0)]);
            self.blocks[inc_blk].body = inc;
            self.blocks[inc_blk].term = Some(Term::Br(join_blk));
            self.blocks[join_blk].phis = join_phis;
            self.blocks[join_blk].body = std::mem::replace(&mut self.blocks[0].body, pre);
            self.blocks[join_blk].term = self.blocks[0].term.replace(Term::CondBr(first, inc_blk, join_blk));
            for (b, blk) in self.blocks.iter().enumerate() {
                if b == join_blk {
                    continue;
                }
                for &phi in &blk.phis {
                    if let Op::Phi(incoming) = &mut self.insts[phi as usize].op {
                        for e in incoming.iter_mut() {
                            if e.1 == 0 {
                                e.1 = join_blk;
                            }
                        }
                    }
                }
            }
        }
        self.well_formed()
    }

    /// The declaration of `dx.op.<name>` returning `ret` for `params` after the code.
    fn dx_func(&mut self, name: &str, attr: Attr, ret: Ty, params: &[Ty]) -> u32 {
        let i32t = self.int(32);
        let mut all = vec![i32t];
        all.extend_from_slice(params);
        let fty = self.func_ty(ret, all);
        self.ptr(fty);
        let V::Func(f) = self.function(&format!("dx.op.{name}"), fty, Some(attr), false) else {
            unreachable!()
        };
        f
    }

    /// A new instruction at the end of `out`.
    pub(super) fn make(&mut self, out: &mut Vec<u32>, ty: Ty, op: Op) -> V {
        let i = self.insts.len() as u32;
        self.insts.push(Inst { ty, op });
        out.push(i);
        V::Inst(i)
    }

    /// Whether instruction `i` does something beyond giving its value (a store, an atomic, a
    /// call that writes): every lane then does it for itself.
    fn effect(&self, i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => super::opt::effect(&self.funcs[*f as usize]) == super::opt::Effect::Writes,
            _ => false,
        }
    }

    /// Whether every value read is defined where it is read (in a block dominating the
    /// reader, or its predecessor for a phi), every phi names each predecessor once, and every
    /// instruction stands in one block. The rewrite's own check: a module that fails it is
    /// not written.
    fn well_formed(&self) -> Result<(), Why> {
        let (rpo, mut preds, idom) = self.analyze();
        let mut place: Vec<Option<(usize, usize)>> = vec![None; self.insts.len()];
        for &b in &rpo {
            let blk = &self.blocks[b];
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                if place[i as usize].replace((b, k)).is_some() {
                    return Err(MALFORMED);
                }
            }
        }
        let dominates = |a: usize, b: usize| crate::ir::dominates(&idom, a, b);
        // `v` is there at the end of block `b`
        let at_end = |v: V, b: usize| match v {
            V::Inst(x) => place[x as usize].is_some_and(|(d, _)| dominates(d, b)),
            _ => true,
        };
        let mut from = Vec::new();
        for &b in &rpo {
            let blk = &self.blocks[b];
            if !blk.phis.is_empty() {
                preds[b].sort_unstable();
                preds[b].dedup();
            }
            for (k, &i) in blk.phis.iter().chain(&blk.body).enumerate() {
                let inst = &self.insts[i as usize];
                if let Op::Phi(inc) = &inst.op {
                    if k >= blk.phis.len() || inc.len() != preds[b].len() {
                        return Err(MALFORMED);
                    }
                    from.clear();
                    from.extend(inc.iter().map(|x| x.1));
                    from.sort_unstable();
                    if from != preds[b] || !inc.iter().all(|&(v, q)| at_end(v, q) && self.type_of(v) == inst.ty) {
                        return Err(MALFORMED);
                    }
                    continue;
                }
                let mut ok = k >= blk.phis.len();
                for_each_operand(&inst.op, |v| {
                    ok &= match v {
                        V::Inst(x) => match place[x as usize] {
                            Some((d, at)) if d == b => at < k,
                            Some((d, _)) => dominates(d, b),
                            None => false,
                        },
                        _ => true,
                    };
                });
                if !ok {
                    return Err(MALFORMED);
                }
            }
            match blk.term {
                Some(Term::CondBr(c, ..)) if !at_end(c, b) => return Err(MALFORMED),
                None => return Err(MALFORMED),
                _ => {}
            }
        }
        Ok(())
    }
}

impl Pairing<'_> {
    /// `v` in the thread's lane `lane` (0: the first, 1: the second).
    fn at(&self, v: V, lane: usize) -> V {
        match v {
            V::Inst(i) => self.map.get(&i).map_or(v, |x| x[lane]),
            _ => v,
        }
    }

    /// One block all 64 lanes run together, starting with `out`; and, when its branch is one
    /// each lane takes for itself, the region behind it.
    fn block(&mut self, b: usize, mut out: Vec<u32>) -> Result<(), Why> {
        if !self.joins.contains(&b) {
            // (a join's phis were made per lane with its region)
            let mut phis = Vec::new();
            for i in std::mem::take(&mut self.m.blocks[b].phis) {
                phis.push(i);
                self.later.push((i, 0));
                if self.var[i as usize] {
                    let inst = self.m.insts[i as usize].clone();
                    let V::Inst(second) = self.m.make(&mut phis, inst.ty, inst.op) else { unreachable!() };
                    self.later.push((second, 1));
                    self.map.insert(i, [V::Inst(i), V::Inst(second)]);
                }
            }
            self.m.blocks[b].phis = phis;
        }
        for i in std::mem::take(&mut self.m.blocks[b].body) {
            self.inst(i, &mut out)?;
        }
        self.m.blocks[b].body = out;
        if let Some(Term::CondBr(c, t, f)) = self.m.blocks[b].term {
            match self.join.get(&b).copied() {
                Some(j) => self.region(b, j, c, t, f),
                None => self.m.blocks[b].term = Some(Term::CondBr(self.at(c, 0), t, f)),
            }
        }
        Ok(())
    }

    /// The region between the per-lane branch closing `h` and its join `j`, twice: the
    /// blocks as they are for the first lane, joined in a new block that branches for the
    /// second lane into a copy of them, which joins in `j`.
    fn region(&mut self, h: usize, j: usize, c: V, t: usize, f: usize) {
        let region: Vec<usize> = (0..self.head.len()).filter(|&x| self.head[x] == Some(h)).collect();
        let own = |m: &Module, i: u32| matches!(m.dx_code(i), Some(WAVE_LANE_INDEX | FLAT_THREAD_ID));
        let first_join = self.m.new_block();
        // the second lane's copy, from the instructions as they came
        let copy: FxHashMap<usize, usize> = region.iter().map(|&x| (x, self.m.new_block())).collect();
        let mut local: FxHashMap<u32, V> = FxHashMap::default();
        for &x in &region {
            let cx = copy[&x];
            for i in self.m.blocks[x].phis.clone() {
                let inst = self.m.insts[i as usize].clone();
                let mut phis = std::mem::take(&mut self.m.blocks[cx].phis);
                local.insert(i, self.m.make(&mut phis, inst.ty, inst.op));
                self.m.blocks[cx].phis = phis;
            }
            for i in self.m.blocks[x].body.clone() {
                if own(self.m, i) {
                    continue;
                }
                let inst = self.m.insts[i as usize].clone();
                let mut body = std::mem::take(&mut self.m.blocks[cx].body);
                local.insert(i, self.m.make(&mut body, inst.ty, inst.op));
                self.m.blocks[cx].body = body;
            }
        }
        let second = |p: &Self, v: V| match v {
            V::Inst(i) => local.get(&i).copied().unwrap_or_else(|| p.at(v, 1)),
            _ => v,
        };
        let to_copy = |x: usize| copy.get(&x).copied().unwrap_or(x);
        for &x in &region {
            let cx = copy[&x];
            for i in self.m.blocks[cx].phis.iter().chain(&self.m.blocks[cx].body).copied().collect::<Vec<_>>() {
                let mut op = self.m.insts[i as usize].op.clone();
                map_operands(&mut op, |v| *v = second(self, *v));
                if let Op::Phi(inc) = &mut op {
                    for e in inc.iter_mut() {
                        e.1 = if e.1 == h { first_join } else { to_copy(e.1) };
                    }
                }
                self.m.insts[i as usize].op = op;
            }
            self.m.blocks[cx].term = match self.m.blocks[x].term {
                Some(Term::Br(a)) => Some(Term::Br(to_copy(a))),
                Some(Term::CondBr(k, a, e)) => Some(Term::CondBr(second(self, k), to_copy(a), to_copy(e))),
                other => other,
            };
        }
        // the first lane's: the region itself, joining in the new block
        let to_first = |x: usize| if x == j { first_join } else { x };
        for &x in &region {
            let body: Vec<u32> = self.m.blocks[x].body.iter().copied().filter(|&i| !own(self.m, i)).collect();
            for &i in self.m.blocks[x].phis.iter().chain(&body) {
                let mut op = self.m.insts[i as usize].op.clone();
                map_operands(&mut op, |v| *v = self.at(*v, 0));
                self.m.insts[i as usize].op = op;
            }
            self.m.blocks[x].body = body;
            self.m.blocks[x].term = match self.m.blocks[x].term {
                Some(Term::Br(a)) => Some(Term::Br(to_first(a))),
                Some(Term::CondBr(k, a, e)) => Some(Term::CondBr(self.at(k, 0), to_first(a), to_first(e))),
                other => other,
            };
        }
        self.m.blocks[h].term = Some(Term::CondBr(self.at(c, 0), to_first(t), to_first(f)));
        self.m.blocks[first_join].term = Some(Term::CondBr(self.at(c, 1), to_copy(t), to_copy(f)));
        // what the region joins, once per lane
        for i in self.m.blocks[j].phis.clone() {
            let inst = self.m.insts[i as usize].clone();
            let Op::Phi(inc) = inst.op else { unreachable!() };
            let a: Vec<(V, usize)> = inc.iter().map(|&(v, q)| (self.at(v, 0), q)).collect();
            let b: Vec<(V, usize)> =
                inc.iter().map(|&(v, q)| (second(self, v), if q == h { first_join } else { to_copy(q) })).collect();
            let mut phis = std::mem::take(&mut self.m.blocks[first_join].phis);
            let first = self.m.make(&mut phis, inst.ty, Op::Phi(a));
            self.m.blocks[first_join].phis = phis;
            self.m.insts[i as usize].op = Op::Phi(b);
            self.map.insert(i, [first, V::Inst(i)]);
        }
    }

    /// One instruction where all 64 lanes are: once if it is uniform and has no effect, else
    /// once per lane of the thread; a wave operation as the 64-lane wave's.
    fn inst(&mut self, i: u32, out: &mut Vec<u32>) -> Result<(), Why> {
        let code = self.m.dx_code(i);
        if matches!(code, Some(WAVE_LANE_INDEX | FLAT_THREAD_ID)) {
            return Ok(()); // named before (`map`)
        }
        if let Op::Extract(V::Inst(agg), k) = self.m.insts[i as usize].op
            && let Some(&halves) = self.ballots.get(&agg)
        {
            // dword 0 is the first lanes' ballot, dword 1 the second lanes'
            self.m.insts[i as usize].op = Op::Extract(halves[k as usize], 0);
            out.push(i);
            return Ok(());
        }
        let ty = self.m.insts[i as usize].ty;
        if let (Some(code @ WAVE_IS_FIRST_LANE..=WAVE_PREFIX_OP), Op::Call(f, args)) = (code, &self.m.insts[i as usize].op) {
            let (f, args) = (*f, args.clone());
            return self.wave_op(i, code, f, &args, ty, out);
        }
        let mut twice = self.m.effect(i);
        if !twice {
            for_each_operand(&self.m.insts[i as usize].op, |v| {
                twice |= self.at(v, 0) != self.at(v, 1);
            });
        }
        let map = &self.map;
        let at = |v: V, lane: usize| match v {
            V::Inst(x) => map.get(&x).map_or(v, |pair| pair[lane]),
            _ => v,
        };
        if twice {
            let mut b = self.m.insts[i as usize].op.clone();
            map_operands(&mut self.m.insts[i as usize].op, |v| *v = at(*v, 0));
            map_operands(&mut b, |v| *v = at(*v, 1));
            out.push(i);
            let second = self.m.make(out, ty, b);
            self.map.insert(i, [V::Inst(i), second]);
        } else {
            map_operands(&mut self.m.insts[i as usize].op, |v| *v = at(*v, 0));
            out.push(i);
        }
        Ok(())
    }

    /// A wave operation of the 64-lane wave, where all its lanes are (so all 32 host lanes
    /// are, each with both its lanes):
    /// - a ballot: the first lanes' ballot (dword 0) and the second lanes' (dword 1);
    /// - "some lane" / "every lane": of the thread's two lanes joined;
    /// - the first lane's value: host lane 0's first lane's;
    /// - the value at a lane: read in the half that holds the lane;
    /// - a reduction: the first lanes' and the second lanes' combined by its operation;
    /// - a prefix sum: the first lanes' prefix; for a second lane, all the first lanes'
    ///   total and the second lanes' prefix.
    fn wave_op(&mut self, i: u32, code: i64, f: u32, args: &[V], ty: Ty, out: &mut Vec<u32>) -> Result<(), Why> {
        let x = args.get(1).copied().ok_or(NOT_KNOWN)?;
        let (xa, xb) = (self.at(x, 0), self.at(x, 1));
        // the operation with another operand in place of `x`
        let with = |x: V| {
            let mut all = args.to_vec();
            all[1] = x;
            Op::Call(f, all)
        };
        match code {
            WAVE_BALLOT => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let second = if xa == xb { V::Inst(i) } else { self.m.make(out, ty, with(xb)) };
                self.ballots.insert(i, [V::Inst(i), second]);
            }
            WAVE_ANY | WAVE_ALL => {
                let both = if xa == xb {
                    xa
                } else {
                    let i1t = self.m.int(1);
                    let join = if code == WAVE_ANY { Bin::Or } else { Bin::And };
                    self.m.make(out, i1t, Op::Bin(join, xa, xb))
                };
                self.m.insts[i as usize].op = with(both);
                out.push(i);
            }
            WAVE_READ_FIRST => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
            }
            WAVE_READ_AT => {
                let lane = args.get(2).copied().ok_or(NOT_KNOWN)?;
                if xa == xb {
                    // every lane holds it
                    self.map.insert(i, [xa, xa]);
                    return Ok(());
                }
                let (i1t, i32t) = (self.m.int(1), self.m.int(32));
                let (k31, k32) = (self.m.i32(31), self.m.i32(32));
                let mut read = |p: &mut Self, lane: V| {
                    let within = p.m.make(out, i32t, Op::Bin(Bin::And, lane, k31));
                    let a = p.m.make(out, ty, Op::Call(f, vec![args[0], xa, within]));
                    let b = p.m.make(out, ty, Op::Call(f, vec![args[0], xb, within]));
                    let low = p.m.make(out, i1t, Op::Cmp(pred::IULT, lane, k32));
                    p.m.make(out, ty, Op::Select(low, a, b))
                };
                let (la, lb) = (self.at(lane, 0), self.at(lane, 1));
                let a = read(self, la);
                let b = if la == lb { a } else { read(self, lb) };
                self.map.insert(i, [a, b]);
            }
            WAVE_ACTIVE_OP | WAVE_ACTIVE_BIT => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let a = V::Inst(i);
                let b = if xa == xb { a } else { self.m.make(out, ty, with(xb)) };
                let op = args.get(2).and_then(|&k| self.m.int_value(k)).ok_or(REDUCTION)?;
                let both = match (code, op) {
                    (WAVE_ACTIVE_OP, 0) => self.m.make(out, ty, Op::Bin(Bin::Add, a, b)),
                    (WAVE_ACTIVE_OP, 2 | 3) => {
                        let float = self.m.types[ty.0 as usize] == TypeDef::Float;
                        let unsigned = args.get(3).and_then(|&k| self.m.int_value(k)) == Some(1);
                        // FMax 35, FMin 36, IMax 37, IMin 38, UMax 39, UMin 40
                        let binary = match (float, unsigned, op == 3) {
                            (true, _, true) => 35,
                            (true, _, false) => 36,
                            (false, false, true) => 37,
                            (false, false, false) => 38,
                            (false, true, true) => 39,
                            (false, true, false) => 40,
                        };
                        let g = self.m.dx_func(if float { "binary.f32" } else { "binary.i32" }, Attr::ReadNone, ty, &[ty, ty]);
                        let k = self.m.i32(binary);
                        self.m.make(out, ty, Op::Call(g, vec![k, a, b]))
                    }
                    (WAVE_ACTIVE_BIT, 0) => self.m.make(out, ty, Op::Bin(Bin::And, a, b)),
                    (WAVE_ACTIVE_BIT, 1) => self.m.make(out, ty, Op::Bin(Bin::Or, a, b)),
                    (WAVE_ACTIVE_BIT, 2) => self.m.make(out, ty, Op::Bin(Bin::Xor, a, b)),
                    _ => return Err(REDUCTION),
                };
                self.map.insert(i, [both, both]);
            }
            WAVE_PREFIX_OP => {
                self.m.insts[i as usize].op = with(xa);
                out.push(i);
                let sfx = match self.m.types[ty.0 as usize] {
                    TypeDef::Int(32) => "i32",
                    TypeDef::Float => "f32",
                    TypeDef::Double => "f64",
                    _ => return Err(REDUCTION),
                };
                let i8t = self.m.int(8);
                let g = self.m.dx_func(&format!("waveActiveOp.{sfx}"), Attr::NoUnwind, ty, &[ty, i8t, i8t]);
                let (k, sum) = (self.m.i32(WAVE_ACTIVE_OP as u32), self.m.i8(0));
                let sign = args.get(3).copied().ok_or(NOT_KNOWN)?;
                let total = self.m.make(out, ty, Op::Call(g, vec![k, xa, sum, sign]));
                let below = self.m.make(out, ty, with(xb));
                let second = self.m.make(out, ty, Op::Bin(Bin::Add, total, below));
                self.map.insert(i, [V::Inst(i), second]);
            }
            _ => return Err(NOT_KNOWN),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base_module() -> Module {
        let mut m = Module::default();
        let void = m.void();
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        m.new_block();
        m
    }

    fn call_dx(m: &mut Module, b: usize, name: &str, attr: Attr, ret: Ty, code: i64, args: &[V]) -> V {
        let params: Vec<Ty> = args.iter().map(|&a| m.type_of(a)).collect();
        let f = m.dx_func(name, attr, ret, &params);
        let mut all = Vec::with_capacity(1 + args.len());
        all.push(m.i32(code as u32));
        all.extend_from_slice(args);
        m.call(b, V::Func(f), all)
    }

    #[test]
    fn pair_wave_ballot_extracts_low_and_high_halves() {
        let mut m = base_module();
        let i32t = m.int(32);
        let ballot_ty = m.named_struct("dx.types.uint4", vec![i32t, i32t, i32t, i32t]);
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k40 = m.i32(40);
        let cond = m.cmp(0, pred::IULT, lane, k40);
        let bal = call_dx(&mut m, 0, "waveActiveBallot", Attr::NoUnwind, ballot_ty, WAVE_BALLOT, &[cond]);
        let lo = m.extract(0, bal, 0);
        let hi = m.extract(0, bal, 1);
        let _sum = m.bin(0, Bin::Add, lo, hi);
        m.terminate(0, Term::Ret);

        m.pair_lanes(None).unwrap();

        let ballot_calls: Vec<u32> = m.blocks[0]
            .body
            .iter()
            .copied()
            .filter(|&i| m.dx_code(i) == Some(WAVE_BALLOT))
            .collect();
        assert_eq!(ballot_calls.len(), 2);
        let extracts: Vec<(V, u32)> = m.blocks[0]
            .body
            .iter()
            .filter_map(|&i| match m.insts[i as usize].op {
                Op::Extract(agg, k) => Some((agg, k)),
                _ => None,
            })
            .collect();
        assert_eq!(extracts, vec![(V::Inst(ballot_calls[0]), 0), (V::Inst(ballot_calls[1]), 0)]);
    }

    #[test]
    fn pair_wave_any_and_all_combine_lane_halves() {
        let mut m = base_module();
        let (i1t, i32t) = (m.int(1), m.int(32));
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k10 = m.i32(10);
        let c = m.cmp(0, pred::IULT, lane, k10);
        let _any = call_dx(&mut m, 0, "waveAnyTrue", Attr::NoUnwind, i1t, WAVE_ANY, &[c]);
        let _all = call_dx(&mut m, 0, "waveAllTrue", Attr::NoUnwind, i1t, WAVE_ALL, &[c]);
        m.terminate(0, Term::Ret);

        m.pair_lanes(None).unwrap();

        let arg_op = |code: i64| {
            m.blocks[0].body.iter().find_map(|&i| {
                if m.dx_code(i) == Some(code)
                    && let Op::Call(_, args) = &m.insts[i as usize].op
                    && let V::Inst(arg) = args[1]
                {
                    return Some(m.insts[arg as usize].op.clone());
                }
                None
            })
        };
        assert!(matches!(arg_op(WAVE_ANY), Some(Op::Bin(Bin::Or, a, b)) if a != b));
        assert!(matches!(arg_op(WAVE_ALL), Some(Op::Bin(Bin::And, a, b)) if a != b));
    }

    #[test]
    fn pair_wave_read_at_low_and_high_lanes() {
        let mut m = base_module();
        let (void, i32t) = (m.void(), m.int(32));
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k1 = m.i32(1);
        let x = m.bin(0, Bin::Add, lane, k1);
        let k5 = m.i32(5);
        let k40 = m.i32(40);
        let r_lo = call_dx(&mut m, 0, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, WAVE_READ_AT, &[x, k5]);
        let r_hi = call_dx(&mut m, 0, "waveReadLaneAt.i32", Attr::NoUnwind, i32t, WAVE_READ_AT, &[x, k40]);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(0, sink, vec![r_lo, r_hi]);
        m.terminate(0, Term::Ret);

        m.pair_lanes(None).unwrap();
        // Before opt, each constant read builds masked lane + IULT 32 + Select.
        assert_eq!(
            m.blocks[0].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Select(..))).count(),
            2
        );
        // After FOLD + DEAD, lane 5 selects half A (lane 5) and lane 40 selects half B (lane 8).
        m.optimise(super::super::opt::FOLD | super::super::opt::DEAD);
        let sink_args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, args) if m.funcs[*f as usize].name == "sink" => Some(args.clone()),
                _ => None,
            })
            .unwrap();
        let (V::Inst(lo_i), V::Inst(hi_i)) = (sink_args[0], sink_args[1]) else { panic!() };
        let (Op::Call(_, lo_args), Op::Call(_, hi_args)) = (&m.insts[lo_i as usize].op, &m.insts[hi_i as usize].op)
        else {
            panic!()
        };
        assert_eq!(m.int_value(lo_args[2]), Some(5));
        assert_eq!(m.int_value(hi_args[2]), Some(8));
        assert_ne!(lo_args[1], hi_args[1]); // lane A's x vs lane B's x
    }

    #[test]
    fn pair_wave_active_op_sum_and_umax() {
        let mut m = base_module();
        let i32t = m.int(32);
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let (k0, k1, k3) = (m.i8(0), m.i8(1), m.i8(3));
        let _sum = call_dx(&mut m, 0, "waveActiveOp.i32", Attr::NoUnwind, i32t, WAVE_ACTIVE_OP, &[lane, k0, k0]);
        let _umax = call_dx(&mut m, 0, "waveActiveOp.i32", Attr::NoUnwind, i32t, WAVE_ACTIVE_OP, &[lane, k3, k1]);
        m.terminate(0, Term::Ret);

        m.pair_lanes(None).unwrap();

        let body = &m.blocks[0].body;
        assert_eq!(body.iter().filter(|&&i| m.dx_code(i) == Some(WAVE_ACTIVE_OP)).count(), 4);
        // Sum combines two waveActiveOp results with Bin::Add; umax combines with dx.op.binary.i32(39).
        assert!(body.iter().any(|&i| matches!(
            m.insts[i as usize].op,
            Op::Bin(Bin::Add, V::Inst(a), V::Inst(b)) if m.dx_code(a) == Some(WAVE_ACTIVE_OP) && m.dx_code(b) == Some(WAVE_ACTIVE_OP)
        )));
        assert!(body.iter().any(|&i| m.dx_code(i) == Some(39)));
    }

    #[test]
    fn pair_multi_wave_prologue_atomics_only_in_first_branch() {
        let mut m = base_module();
        let i32t = m.int(32);
        let arr = m.array(1, i32t);
        let lds = m.global("lds", arr, 3);
        let b_alt = m.new_block();
        let b_join = m.new_block();

        let flat = call_dx(&mut m, 0, "flattenedThreadIdInGroup", Attr::ReadNone, i32t, FLAT_THREAD_ID, &[]);
        let c_true = m.bool(true);
        m.terminate(0, Term::CondBr(c_true, b_alt, b_join));

        let k1 = m.i32(1);
        let alt_v = m.bin(b_alt, Bin::Add, flat, k1);
        m.terminate(b_alt, Term::Br(b_join));

        let phi = m.phi(b_join, i32t);
        m.set_phi(phi, vec![(flat, 0), (alt_v, b_alt)]);
        m.terminate(b_join, Term::Ret);

        m.pair_lanes(Some((lds, 0, 8))).unwrap();

        let Some(Term::CondBr(V::Inst(first_i), inc_blk, join_blk)) = m.blocks[0].term else {
            panic!("entry block must branch on first lane");
        };
        assert!(matches!(m.insts[first_i as usize].op, Op::Cmp(pred::EQ, _, _)));
        assert!(matches!(m.blocks[inc_blk].term, Some(Term::Br(t)) if t == join_blk));

        // Exactly one AtomicRmw across the entire module, inside inc_blk, adding constant 64.
        let mut atomic_blocks = Vec::new();
        for (b, blk) in m.blocks.iter().enumerate() {
            for &i in &blk.body {
                if let Op::AtomicRmw(Rmw::Add, _, amt) = m.insts[i as usize].op {
                    assert_eq!(m.int_value(amt), Some(64));
                    atomic_blocks.push(b);
                }
            }
        }
        assert_eq!(atomic_blocks, vec![inc_blk]);
        // Join block merges via Phi and broadcasts with waveReadLaneFirst.
        assert_eq!(m.blocks[join_blk].phis.len(), 1);
        let raw = V::Inst(m.blocks[join_blk].phis[0]);
        assert!(m.blocks[join_blk].body.iter().any(|&i| {
            m.dx_code(i) == Some(WAVE_READ_FIRST)
                && matches!(&m.insts[i as usize].op, Op::Call(_, args) if args.get(1) == Some(&raw))
        }));
    }

    #[test]
    fn pair_rejects_unsupported_patterns() {
        // 1) Extra LDS global.
        let mut m = base_module();
        let i32t = m.int(32);
        let arr = m.array(4, i32t);
        m.global("lds", arr, 3);
        m.terminate(0, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(MEMORY));

        // 2) Barrier.
        let mut m = base_module();
        let (void, k8) = (m.void(), m.i32(8));
        call_dx(&mut m, 0, "barrier", Attr::NoDuplicate, void, BARRIER, &[k8]);
        m.terminate(0, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(MEMORY));

        // 3) Unknown wave op (waveIsFirstLane).
        let mut m = base_module();
        let i1t = m.int(1);
        call_dx(&mut m, 0, "waveIsFirstLane", Attr::NoUnwind, i1t, WAVE_IS_FIRST_LANE, &[]);
        m.terminate(0, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(NOT_KNOWN));

        // 4) Ballot extracted at dword >= 2.
        let mut m = base_module();
        let i32t = m.int(32);
        let bal_ty = m.named_struct("dx.types.uint4", vec![i32t, i32t, i32t, i32t]);
        let yes = m.bool(true);
        let bal = call_dx(&mut m, 0, "waveActiveBallot", Attr::NoUnwind, bal_ty, WAVE_BALLOT, &[yes]);
        m.extract(0, bal, 2);
        m.terminate(0, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(BALLOT_USE));

        // 5) Wave op inside a per-lane branch region.
        let mut m = base_module();
        let (i1t, i32t) = (m.int(1), m.int(32));
        let b_then = m.new_block();
        let b_join = m.new_block();
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k0 = m.i32(0);
        let c = m.cmp(0, pred::EQ, lane, k0);
        m.terminate(0, Term::CondBr(c, b_then, b_join));
        call_dx(&mut m, b_then, "waveAnyTrue", Attr::NoUnwind, i1t, WAVE_ANY, &[c]);
        m.terminate(b_then, Term::Br(b_join));
        m.terminate(b_join, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(IN_REGION));

        // 6) Per-lane branch leaving the program (Ret on one side).
        let mut m = base_module();
        let i32t = m.int(32);
        let b_exit = m.new_block();
        let b_cont = m.new_block();
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k0 = m.i32(0);
        let c = m.cmp(0, pred::EQ, lane, k0);
        m.terminate(0, Term::CondBr(c, b_exit, b_cont));
        m.terminate(b_exit, Term::Ret);
        m.terminate(b_cont, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(LEAVES));

        // 7) Per-lane loop.
        let mut m = base_module();
        let i32t = m.int(32);
        let b_loop = m.new_block();
        let b_exit = m.new_block();
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let k0 = m.i32(0);
        m.terminate(0, Term::Br(b_loop));
        let c = m.cmp(b_loop, pred::NE, lane, k0);
        m.terminate(b_loop, Term::CondBr(c, b_loop, b_exit));
        m.terminate(b_exit, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(LOOPS));

        // 8) Unsupported waveActiveOp (product = 1).
        let mut m = base_module();
        let i32t = m.int(32);
        let lane = call_dx(&mut m, 0, "waveGetLaneIndex", Attr::ReadOnly, i32t, WAVE_LANE_INDEX, &[]);
        let (k1, k0) = (m.i8(1), m.i8(0));
        call_dx(&mut m, 0, "waveActiveOp.i32", Attr::NoUnwind, i32t, WAVE_ACTIVE_OP, &[lane, k1, k0]);
        m.terminate(0, Term::Ret);
        assert_eq!(m.pair_lanes(None), Err(REDUCTION));
    }
}
