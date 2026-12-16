//! Control-flow structurisation (decision 0003): the program as one lane
//! runs it, without EXEC.
//!
//! Lane masks (EXEC, compare and carry results, the SGPRs they are saved
//! in) become per-lane booleans ([`Bools`]). A branch on a wave-wide test of
//! a mask (`s_cbranch_execz`, `vccz`, SCC of a mask operation) becomes a
//! branch on the lane's own bit: compiled code only skips work that lanes
//! outside the mask would not change, or tests a value that is the same in
//! every lane, so either way each lane can decide alone. A path-sensitive
//! pass then proves, for each vector instruction, that EXEC holds in every
//! lane that reaches it; what it cannot prove stays as the instruction's
//! guard, a per-lane `if` around it.
//!
//! The control-flow graph keeps its shape and must be reducible (DXIL's
//! only requirement). Helper lanes of a pixel shader count as live: on PC
//! their side effects are dropped too, and what they compute is only read
//! through derivatives and quad reads.
//!
//! A pixel program's kill is the exception to "each lane can decide alone"
//! ([`live_quad_sources`]): the console clears the killed lanes from its live
//! mask, leaves when no lane of the wave is live, and otherwise goes on in
//! whole-quad mode (`s_wqm` of the live mask into EXEC), so a killed lane of a
//! quad that still has a live lane runs on and its quad reads its values. The
//! lane's condition for leaving is that no lane of its quad is live
//! ([`Atom::QuadLive`]), not that its own bit is clear.

use std::collections::{HashMap, HashSet};

use crate::ShaderError;
use crate::emit::bitcode::{FxHashMap as Map, FxHashSet as Set};
use crate::gfx10::{Fields, NULL, Operand};
use crate::ir::{EXEC, Exit, Inst, Program, Reg, VCC, Value};

/// A per-lane boolean: a node of [`Bools`]. Equal functions are equal nodes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Bool(u32);

impl Bool {
    pub const FALSE: Bool = Bool(0);
    pub const TRUE: Bool = Bool(1);
}

/// What a variable of [`Bools`] stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Atom {
    /// The lane's bit of the compare or carry result in this VALU-written
    /// value, before EXEC masking.
    Lane(Value),
    /// An SCC value, the same in every lane.
    Uniform(Value),
    /// A lane mask joined at a block entry, by its low dword's phi.
    Phi(Value),
    /// Some lane of the quad has its bit of this mask value set: a pixel program's live
    /// mask after a kill, which `s_wqm` widens into EXEC ([`live_quad_sources`]). The
    /// branch that leaves where SCC of the kill says no lane is live is taken by the
    /// lanes of the quads without a live lane.
    QuadLive(Value),
    /// A mask the pass cannot see into (loaded, built from scalars, an
    /// EXEC write it does not follow): the lane's bit of the register pair
    /// as it is read where the mask is used, (low dword, high dword); in
    /// wave32 both are the one dword. Lanes 32-63 take theirs from the high
    /// dword, whichever instruction wrote it: the halves of a mask moved
    /// apart (two `s_mov_b32`, a parked pair restored as two scalars) are
    /// still the pair the use reads.
    Opaque(Value, Value),
    /// A constant mask other than all lanes or none.
    Constant(u64),
    /// The lane is not a pixel program's helper lane: EXEC as a program that enters
    /// whole-quad mode (`s_wqm` of EXEC) starts, which a copy of it tells apart from the
    /// helper lanes whole-quad mode adds (`s_andn2 exec, saved`, which 909d7b7af414d9e0
    /// PS_DeferredTextured counts in each quad). Read as data only: guards and branches
    /// take it as true, as a host helper lane's side effects are dropped.
    NotHelper,
}

impl Atom {
    /// The values the atom's lane bit is read from: one, both dwords of an
    /// opaque mask, none for a constant.
    pub fn values(self) -> impl Iterator<Item = Value> {
        let (a, b) = match self {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::QuadLive(v) => (Some(v), None),
            Atom::Opaque(lo, hi) => (Some(lo), (hi != lo).then_some(hi)),
            Atom::Constant(_) | Atom::NotHelper => (None, None),
        };
        a.into_iter().chain(b)
    }
}

/// Reduced ordered binary decision diagrams over [`Atom`]s.
#[derive(Debug, Clone)]
pub struct Bools {
    /// (variable, low, high); nodes 0 and 1 are the constants.
    nodes: Vec<(u32, Bool, Bool)>,
    /// Every node but the constants, found by its (variable, low, high): an open-addressed
    /// table, at most half full, of node numbers with the top bits of their hash above them
    /// ([`unique_slot`]; 0, which names a constant, is an empty slot). It holds exactly the
    /// nodes past the constants, so it is made again from `nodes` when it grows.
    unique: Vec<u32>,
    /// The results of [`Self::ite`] lately asked for, (f, g, h, result), an entry by the hash
    /// of its arguments that a later one overwrites (`u32::MAX`: empty). A result it lost is
    /// made again from nodes that are all still in `unique`, so it makes no new node: the
    /// nodes and their numbers are those of a memo that forgets nothing.
    memo: Vec<[u32; 4]>,
    /// Results stored in `memo` since it last grew.
    memo_stored: usize,
    /// Pairs `(a, b)` already proven to satisfy `a => b` in this table (immutable until `clear`).
    implies_holds: Set<(Bool, Bool)>,
    atoms: Vec<Atom>,
    /// Reverse-postorder index of the block that defines each atom.
    born: Vec<usize>,
    ids: Map<Atom, u32>,
    overflow: bool,
}

const TERMINAL: u32 = u32::MAX;
const MAX_NODES: usize = 1 << 21;
/// Case splits [`Bools::meet`] makes before it gives up.
const MAX_MEET: usize = 1 << 16;
/// Conditions [`Meets`] keeps; past that, they are searched anew.
const MAX_MEETS: usize = 1 << 18;

/// What [`Bools::meet`] found out about one [`Bools`], for its later calls:
/// the conditions no lane satisfies.
#[derive(Debug, Default)]
pub struct Meets {
    pool: Vec<u32>,
    table: Vec<u32>,
    count: usize,
    work: Vec<u32>,
}

impl Meets {
    fn hash(xs: &[u32]) -> usize {
        let mut h = xs.len() as u64;
        for &x in xs {
            h = (h.rotate_left(5) ^ u64::from(x)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        (h ^ (h >> 32)) as usize
    }

    fn probe(&self, key: &[u32]) -> (usize, bool) {
        let mask = self.table.len() - 1;
        let mut at = Self::hash(key) & mask;
        loop {
            let slot = self.table[at];
            if slot == 0 {
                return (at, false);
            }
            let off = (slot - 1) as usize;
            let len = self.pool[off] as usize;
            if &self.pool[off + 1..off + 1 + len] == key {
                return (at, true);
            }
            at = (at + 1) & mask;
        }
    }

    fn contains(&self, key: &[u32]) -> bool {
        !self.table.is_empty() && self.probe(key).1
    }

    fn insert(&mut self, key: &[u32]) {
        if self.count >= MAX_MEETS {
            return;
        }
        if 2 * (self.count + 1) > self.table.len() {
            let grown = (self.table.len() * 2).max(256);
            self.table.clear();
            self.table.resize(grown, 0);
            let mut off = 0;
            while off < self.pool.len() {
                let len = self.pool[off] as usize;
                let mut at = Self::hash(&self.pool[off + 1..off + 1 + len]) & (grown - 1);
                while self.table[at] != 0 {
                    at = (at + 1) & (grown - 1);
                }
                self.table[at] = (off + 1) as u32;
                off += 1 + len;
            }
        }
        let (at, found) = self.probe(key);
        if !found {
            self.table[at] = (self.pool.len() + 1) as u32;
            self.pool.push(key.len() as u32);
            self.pool.extend_from_slice(key);
            self.count += 1;
        }
    }
}

/// Bits of a node number in a slot of [`Bools::unique`] (every node number is below
/// `MAX_NODES`); the hash bits above them tell most other nodes apart without reading them.
const NODE_BITS: u32 = MAX_NODES.trailing_zeros();
const _: () = assert!(MAX_NODES.is_power_of_two() && NODE_BITS < 32);
/// Slots in a fresh `unique` table; it doubles when more than half full.
const UNIQUE_MIN: usize = 1 << 8;

/// The hash of a node (variable, low, high) for [`Bools::unique`]: its low bits pick the
/// first slot to look at, its top bits go into the slot.
#[inline]
fn unique_hash(v: u32, lo: Bool, hi: Bool) -> u64 {
    // (node numbers fit in `NODE_BITS`; a variable past the bits left only shares a hash)
    let k = u64::from(lo.0) | u64::from(hi.0) << NODE_BITS | u64::from(v) << (2 * NODE_BITS);
    // MurmurHash3's finalizer: every bit of the key moves every bit of the hash.
    let k = (k ^ k >> 33).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    let k = (k ^ k >> 33).wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    k ^ k >> 33
}

/// The slot of node `b` of hash `h` in [`Bools::unique`].
#[inline]
fn unique_slot(h: u64, b: Bool) -> u32 {
    ((h >> (32 + NODE_BITS)) as u32) << NODE_BITS | b.0
}

/// Slots in a fresh `ite` cache ([`Bools::memo`]), kept small as most shaders never fill it:
/// it grows 4x when an eighth full, up to `MEMO_MAX`.
const MEMO_MIN: usize = 1 << 8;
/// Cap on the lossy `ite` cache (16 bytes a slot, so 16 MiB at most).
const MEMO_MAX: usize = 1 << 20;

/// The slot of `ite(f, g, h)` in a [`Bools::memo`] of `len` slots.
#[inline]
fn memo_slot(f: Bool, g: Bool, h: Bool, len: usize) -> usize {
    let x = (u64::from(f.0) | u64::from(g.0) << 32).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ u64::from(h.0).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    ((x ^ x >> 29) as usize) & (len - 1)
}

impl Bools {
    fn new() -> Self {
        Bools {
            nodes: vec![
                (TERMINAL, Bool::FALSE, Bool::FALSE),
                (TERMINAL, Bool::TRUE, Bool::TRUE),
            ],
            unique: vec![0; UNIQUE_MIN],
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            implies_holds: Set::default(),
            atoms: Vec::new(),
            born: Vec::new(),
            ids: Map::default(),
            overflow: false,
        }
    }

    /// `Bools::new()` in place, keeping the capacity of every table (never iterated, so
    /// their room changes no result).
    fn clear(&mut self) {
        self.nodes.truncate(2);
        self.unique.fill(0);
        self.memo.fill([u32::MAX; 4]);
        self.memo_stored = 0;
        self.implies_holds.clear();
        self.atoms.clear();
        self.born.clear();
        self.ids.clear();
        self.overflow = false;
    }

    /// An empty table that has a variable for each atom of `self`, a later atom nearer
    /// the root (here, it is the other way round).
    fn reversed(&self) -> Self {
        let mut b = Bools::new();
        b.atoms = self.atoms.iter().rev().copied().collect();
        b.born = self.born.iter().rev().copied().collect();
        b.ids = b.atoms.iter().enumerate().map(|(v, &a)| (a, v as u32)).collect();
        b
    }

    /// A table with the nodes and variables of `self`, without its memo of results.
    fn same_nodes(&self) -> Self {
        Bools {
            nodes: self.nodes.clone(),
            unique: self.unique.clone(),
            memo: vec![[u32::MAX; 4]; MEMO_MIN],
            memo_stored: 0,
            implies_holds: Set::default(),
            atoms: self.atoms.clone(),
            born: self.born.clone(),
            ids: self.ids.clone(),
            overflow: self.overflow,
        }
    }

    /// `x`, a node of `other`, as a node here: its Shannon expansion rebuilt in this
    /// table's order, so the same function. `memo` holds the nodes of `other` this
    /// made before. Every atom of `other` has a variable here.
    fn import(&mut self, other: &Bools, x: Bool, memo: &mut Map<Bool, Bool>) -> Bool {
        if x == Bool::TRUE || x == Bool::FALSE {
            return x;
        }
        if let Some(&r) = memo.get(&x) {
            return r;
        }
        let (v, lo, hi) = other.nodes[x.0 as usize];
        let lo = self.import(other, lo, memo);
        let hi = self.import(other, hi, memo);
        let var = self.ids[&other.atoms[v as usize]];
        let var = self.mk(var, Bool::FALSE, Bool::TRUE);
        let r = self.ite(var, hi, lo);
        memo.insert(x, r);
        r
    }

    /// The atom tested at the top of `b` and the results when it is false
    /// and true; `None` for the constants.
    pub fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        (v != TERMINAL).then(|| (self.atoms[v as usize], lo, hi))
    }

    /// The atoms `b` depends on, in variable order.
    pub fn support(&self, b: Bool) -> Vec<Atom> {
        self.vars(b).into_iter().map(|v| self.atoms[v as usize]).collect()
    }

    fn vars(&self, b: Bool) -> Vec<u32> {
        if self.nodes[b.0 as usize].0 == TERMINAL {
            return Vec::new();
        }
        let mut seen: Set<Bool> = Set::default();
        let (mut vars, mut stack) = (Vec::new(), vec![b]);
        while let Some(b) = stack.pop() {
            let (v, lo, hi) = self.nodes[b.0 as usize];
            if v == TERMINAL || !seen.insert(b) {
                continue;
            }
            vars.push(v);
            stack.extend([lo, hi]);
        }
        vars.sort_unstable();
        vars.dedup();
        vars
    }

    fn atom(&mut self, atom: Atom, born: usize) -> Bool {
        let v = *self.ids.entry(atom).or_insert_with(|| {
            self.atoms.push(atom);
            self.born.push(born);
            (self.atoms.len() - 1) as u32
        });
        self.mk(v, Bool::FALSE, Bool::TRUE)
    }

    fn mk(&mut self, v: u32, lo: Bool, hi: Bool) -> Bool {
        if lo == hi {
            return lo;
        }
        let h = unique_hash(v, lo, hi);
        let tag = unique_slot(h, Bool::FALSE);
        let mask = self.unique.len() - 1;
        let mut at = h as usize & mask;
        loop {
            let slot = self.unique[at];
            if slot == 0 {
                break;
            }
            let b = Bool(slot & ((1 << NODE_BITS) - 1));
            if slot ^ b.0 == tag && self.nodes[b.0 as usize] == (v, lo, hi) {
                return b;
            }
            at = (at + 1) & mask;
        }
        if self.nodes.len() >= MAX_NODES {
            // The caller fails once it sees `overflow`.
            self.overflow = true;
            return Bool::FALSE;
        }
        let b = Bool(self.nodes.len() as u32);
        self.nodes.push((v, lo, hi));
        if 2 * (self.nodes.len() - 2) > self.unique.len() {
            self.remake_unique(2 * self.unique.len());
        } else {
            self.unique[at] = unique_slot(h, b);
        }
        b
    }

    /// `unique` made again, with `slots` slots, from `nodes`.
    fn remake_unique(&mut self, slots: usize) {
        self.unique.clear();
        self.unique.resize(slots, 0);
        let mask = slots - 1;
        for (b, &(v, lo, hi)) in self.nodes.iter().enumerate().skip(2) {
            let h = unique_hash(v, lo, hi);
            let mut at = h as usize & mask;
            while self.unique[at] != 0 {
                at = (at + 1) & mask;
            }
            self.unique[at] = unique_slot(h, Bool(b as u32));
        }
    }

    fn ite(&mut self, mut f: Bool, mut g: Bool, mut h: Bool) -> Bool {
        if f == Bool::FALSE { return h; }
        if g == f { g = Bool::TRUE; } else if h == f { h = Bool::FALSE; }
        if f == Bool::TRUE || g == h { return g; }
        if (g, h) == (Bool::TRUE, Bool::FALSE) { return f; }
        if h == Bool::FALSE && f.0 > g.0 { std::mem::swap(&mut f, &mut g); }
        else if g == Bool::TRUE && f.0 > h.0 { std::mem::swap(&mut f, &mut h); }
        let memo_len = self.memo.len();
        let slot = memo_slot(f, g, h, memo_len);
        let e = self.memo[slot];
        if e[0] == f.0 && e[1] == g.0 && e[2] == h.0 {
            return Bool(e[3]);
        }
        let ((fv, f0, f1), (gv, g0, g1), (hv, h0, h1)) =
            (self.nodes[f.0 as usize], self.nodes[g.0 as usize], self.nodes[h.0 as usize]);
        let v = fv.min(gv).min(hv);
        let (f0, f1) = if fv == v { (f0, f1) } else { (f, f) };
        let (g0, g1) = if gv == v { (g0, g1) } else { (g, g) };
        let (h0, h1) = if hv == v { (h0, h1) } else { (h, h) };
        let lo = self.ite(f0, g0, h0);
        let hi = self.ite(f1, g1, h1);
        let r = self.mk(v, lo, hi);
        self.memo_stored += 1;
        if self.memo_stored * 8 > self.memo.len() && self.memo.len() < MEMO_MAX {
            let grown = (self.memo.len() * 4).min(MEMO_MAX);
            let old = std::mem::replace(&mut self.memo, vec![[u32::MAX; 4]; grown]);
            for e in old.into_iter().filter(|e| e[0] != u32::MAX) {
                let at = memo_slot(Bool(e[0]), Bool(e[1]), Bool(e[2]), self.memo.len());
                self.memo[at] = e;
            }
            self.memo_stored = 0;
        }
        let slot = if self.memo.len() == memo_len { slot } else { memo_slot(f, g, h, self.memo.len()) };
        self.memo[slot] = [f.0, g.0, h.0, r.0];
        r
    }

    pub(crate) fn and(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, b, Bool::FALSE)
    }

    pub(crate) fn or(&mut self, a: Bool, b: Bool) -> Bool {
        self.ite(a, Bool::TRUE, b)
    }

    pub(crate) fn not(&mut self, a: Bool) -> Bool {
        self.ite(a, Bool::FALSE, Bool::TRUE)
    }

    pub(crate) fn xor(&mut self, a: Bool, b: Bool) -> Bool {
        let nb = self.not(b);
        self.ite(a, nb, b)
    }

    /// Whether some lane can satisfy every `(b, holds)` of `all` at once:
    /// `b` where `holds`, its negation where not. Yes when the search grows
    /// too large to finish.
    pub fn meet(&self, all: &[(Bool, bool)]) -> bool {
        self.meet_seen(all, &mut Meets::default())
    }

    /// [`Self::meet`], which looks up in `seen` what earlier calls on these
    /// `Bools` found out and adds what it finds. Where `meet` answers that no
    /// lane satisfies them, so does this; it can also answer so where `meet`
    /// gives up.
    pub fn meet_seen(&self, all: &[(Bool, bool)], seen: &mut Meets) -> bool {
        self.meet_within(all, MAX_MEET, seen)
    }

    /// [`Self::meet_seen`] with `budget` case splits.
    fn meet_within(&self, all: &[(Bool, bool)], mut budget: usize, seen: &mut Meets) -> bool {
        let mut work = std::mem::take(&mut seen.work);
        work.clear();
        work.extend(all.iter().map(|&(b, holds)| b.0 << 1 | u32::from(holds)));
        let r = self.meet_in(0, &mut work, &mut budget, seen);
        seen.work = work;
        r
    }

    /// The search of [`Self::meet`] for the conditions `work[at..]` (a node
    /// doubled, plus one where it must hold), which it takes off `work`.
    ///
    /// The search is a case split on the top variable, and the cofactors of
    /// a few large functions come down to the same conditions over and over
    /// (a block's reach under a mask and under its negation share most of
    /// their nodes), so splitting each anew is exponential where the
    /// distinct conditions are few. `seen` keeps the conditions that no lane
    /// satisfies, and meeting one of them again costs nothing: the budget
    /// counts the splits this search makes, and it gives up only when the
    /// distinct conditions are that many. A search that splitting everything
    /// anew gives up for the paths through one large condition (a block's
    /// reach beside two small masks that exclude each other) finishes; and
    /// where splitting anew finds that no lane satisfies the conditions,
    /// this one finds the same.
    fn meet_in(
        &self,
        at: usize,
        work: &mut Vec<u32>,
        budget: &mut usize,
        seen: &mut Meets,
    ) -> bool {
        // Constants either fail or say nothing.
        let mut kept = at;
        for i in at..work.len() {
            let (b, holds) = (work[i] >> 1, work[i] & 1 != 0);
            if b > Bool::TRUE.0 {
                work[kept] = work[i];
                kept += 1;
            } else if (b == Bool::TRUE.0) != holds {
                work.truncate(at);
                return false;
            }
        }
        work.truncate(kept);
        if kept == at || *budget == 0 {
            work.truncate(at);
            return true;
        }
        // As a set: neither order nor repeats change the search.
        work[at..].sort_unstable();
        let mut end = at + 1;
        for i in at + 1..kept {
            let x = work[i];
            let prev = work[end - 1];
            if x == (prev ^ 1) {
                work.truncate(at);
                return false;
            }
            if x != prev {
                work[end] = x;
                end += 1;
            }
        }
        work.truncate(end);
        if seen.contains(&work[at..]) {
            work.truncate(at);
            return false;
        }
        *budget -= 1;
        let top = |code: u32| self.nodes[(code >> 1) as usize].0;
        let v = work[at..].iter().map(|&c| top(c)).min().expect("not empty");
        let mut found = false;
        for value in [false, true] {
            for i in at..end {
                let (bv, lo, hi) = self.nodes[(work[i] >> 1) as usize];
                let next = if bv == v { (if value { hi } else { lo }).0 } else { work[i] >> 1 };
                work.push(next << 1 | work[i] & 1);
            }
            if self.meet_in(end, work, budget, seen) {
                found = true;
                break;
            }
        }
        if !found {
            seen.insert(&work[at..end]);
        }
        work.truncate(at);
        found
    }

    pub(crate) fn implies(&mut self, a: Bool, b: Bool) -> bool {
        // Walked over both diagrams at once, making no node: `a ∧ ¬b` built only to be
        // compared with false filled the table with nodes nothing else reads.
        if a == Bool::FALSE || b == Bool::TRUE || a == b {
            return true;
        }
        if a == Bool::TRUE || b == Bool::FALSE {
            // (`a` is not false: some lane has it; `b` is false, or `a` is true and `b` not)
            return false;
        }
        if self.implies_holds.contains(&(a, b)) {
            return true;
        }
        let (av, a0, a1) = self.nodes[a.0 as usize];
        let (bv, b0, b1) = self.nodes[b.0 as usize];
        let v = av.min(bv);
        let (a0, a1) = if av == v { (a0, a1) } else { (a, a) };
        let (b0, b1) = if bv == v { (b0, b1) } else { (b, b) };
        let r = self.implies(a0, b0) && self.implies(a1, b1);
        if r {
            if self.implies_holds.len() >= MAX_MEETS {
                self.implies_holds.clear();
            }
            self.implies_holds.insert((a, b));
        }
        r
    }

    /// `b` with every atom born at a reverse-postorder index for which `gone` holds
    /// existentially quantified: what still holds for some value of those atoms.
    fn forget_in(&mut self, b: Bool, gone: &dyn Fn(usize) -> bool, memo: &mut Map<Bool, Bool>) -> Bool {
        let (v, lo, hi) = self.nodes[b.0 as usize];
        if v == TERMINAL {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let lo = self.forget_in(lo, gone, memo);
        let hi = self.forget_in(hi, gone, memo);
        let r = if gone(self.born[v as usize]) { self.or(lo, hi) } else { self.mk(v, lo, hi) };
        memo.insert(b, r);
        r
    }

    pub(crate) fn forget_where(&mut self, b: Bool, gone: &dyn Fn(usize) -> bool) -> Bool {
        self.forget_in(b, gone, &mut Map::default())
    }

    /// The variable of `atom` as a boolean, if any function so far depends on it.
    pub(crate) fn var(&mut self, atom: Atom) -> Option<Bool> {
        let v = *self.ids.get(&atom)?;
        Some(self.mk(v, Bool::FALSE, Bool::TRUE))
    }

    /// `b` with the variable `var` (a [`Self::var`]) replaced by the function `f`.
    pub(crate) fn compose(&mut self, b: Bool, var: Bool, f: Bool) -> Bool {
        let v = self.nodes[var.0 as usize].0;
        if v == TERMINAL {
            return b;
        }
        let mut memo = Map::default();
        let hi = self.restrict_many(b, &[(v, true)], &mut memo);
        memo.clear();
        let lo = self.restrict_many(b, &[(v, false)], &mut memo);
        self.ite(f, hi, lo)
    }

    /// Whether more nodes were asked for than the table holds: every result since is wrong.
    pub(crate) fn overflowed(&self) -> bool {
        self.overflow
    }

    /// Variables that `known` forces to a fixed truth value, in ascending variable order.
    /// Assumes `known != Bool::FALSE`.
    fn forced_literals(&self, known: Bool, out: &mut Vec<(u32, bool)>) {
        use std::cmp::Reverse;
        out.clear();
        let mut cur = known;
        // Fast path: single-node frontier (conjunctions of literals, the common case).
        loop {
            let (v, lo, hi) = self.nodes[cur.0 as usize];
            if v == TERMINAL {
                return;
            }
            if lo == Bool::FALSE {
                out.push((v, true));
                cur = hi;
            } else if hi == Bool::FALSE {
                out.push((v, false));
                cur = lo;
            } else {
                break;
            }
        }
        // General case: expand the frontier in ascending variable order.
        let mut frontier = std::collections::BinaryHeap::new();
        let mut in_frontier: Set<Bool> = Set::default();
        let mut next = Vec::new();
        let (_, lo, hi) = self.nodes[cur.0 as usize];
        for b in [lo, hi] {
            if b != Bool::FALSE && in_frontier.insert(b) {
                frontier.push(Reverse((self.nodes[b.0 as usize].0, b.0)));
            }
        }
        while let Some(&Reverse((v, _))) = frontier.peek() {
            if v == TERMINAL {
                break;
            }
            let (mut saw_lo, mut saw_hi) = (false, false);
            next.clear();
            while frontier.peek().is_some_and(|&Reverse((fv, _))| fv == v) {
                let (_, lo, hi) = self.nodes[frontier.pop().unwrap().0.1 as usize];
                if lo != Bool::FALSE {
                    saw_lo = true;
                    next.push(lo);
                }
                if hi != Bool::FALSE {
                    saw_hi = true;
                    next.push(hi);
                }
            }
            if frontier.is_empty() && saw_lo != saw_hi {
                out.push((v, saw_hi));
            }
            for &b in &next {
                if in_frontier.insert(b) {
                    frontier.push(Reverse((self.nodes[b.0 as usize].0, b.0)));
                }
            }
        }
    }

    /// `b` with every lane taken as no helper lane ([`Atom::NotHelper`]).
    fn unhelped(&mut self, b: Bool) -> Bool {
        match self.ids.get(&Atom::NotHelper) {
            Some(&v) => self.restrict_many(b, &[(v, true)], &mut Map::default()),
            None => b,
        }
    }

    fn restrict_many(&mut self, b: Bool, forced: &[(u32, bool)], memo: &mut Map<Bool, Bool>) -> Bool {
        let (bv, lo, hi) = self.nodes[b.0 as usize];
        if bv == TERMINAL || forced.is_empty() || bv > forced[forced.len() - 1].0 {
            return b;
        }
        if let Some(&r) = memo.get(&b) {
            return r;
        }
        let r = match forced.binary_search_by_key(&bv, |&(v, _)| v) {
            Ok(i) => self.restrict_many(if forced[i].1 { hi } else { lo }, &forced[i + 1..], memo),
            Err(i) => {
                let l = self.restrict_many(lo, &forced[i..], memo);
                let h = self.restrict_many(hi, &forced[i..], memo);
                self.mk(bv, l, h)
            }
        };
        memo.insert(b, r);
        r
    }

    /// `b` with each atom that `known` decides replaced by its value.
    fn given(&mut self, b: Bool, known: Bool) -> Bool {
        self.given_in(b, known, &mut Vec::new(), &mut Map::default())
    }

    fn given_in(
        &mut self,
        b: Bool,
        known: Bool,
        forced: &mut Vec<(u32, bool)>,
        memo: &mut Map<Bool, Bool>,
    ) -> Bool {
        if b == Bool::FALSE || b == Bool::TRUE || known == Bool::TRUE {
            return b;
        }
        if known == Bool::FALSE {
            let mut cur = b;
            while self.nodes[cur.0 as usize].0 != TERMINAL {
                cur = self.nodes[cur.0 as usize].2;
            }
            return cur;
        }
        self.forced_literals(known, forced);
        if forced.is_empty() {
            return b;
        }
        memo.clear();
        self.restrict_many(b, forced, memo)
    }
}

/// The lane booleans of a [`Bools`] in the opposite variable order, the latest atom at
/// the root: the form they are lowered to code from.
///
/// The structurisation creates a branch's condition after the conditions it is nested
/// in, and its table puts a later atom further from the root. A nested guard (its
/// parent's and one atom more) then tests that atom at the bottom of every path: it
/// shares no node with its parent's guard, and code made node by node repeats the whole
/// parent for each nested guard and each test of one. In this order the nested guard is
/// a node on the new atom whose other branch is the parent's guard itself, and its code
/// is the parent's and one instruction. A reduced ordered decision diagram is the
/// function under any variable order, so a guard imported here holds in the same lanes
/// (in diagnostics builds, [`Self::import`] imports each result back and checks that it
/// is the node it came from).
pub(crate) struct Reordered {
    b: Bools,
    /// The nodes of the structurisation's table imported so far, and theirs here.
    from: Map<Bool, Bool>,
    /// Diagnostics builds: a table with the structurisation's nodes, and the nodes of
    /// this one imported back into it.
    back: Option<(Bools, Map<Bool, Bool>)>,
}

impl Reordered {
    /// An empty table over the atoms of `of`.
    pub(crate) fn new(of: &Bools) -> Self {
        Reordered {
            b: of.reversed(),
            from: Map::default(),
            back: None,
        }
    }

    /// `x`, a node of `of` (the table this was made for), as a node here; `None` once
    /// this table is full.
    pub(crate) fn import(&mut self, of: &Bools, x: Bool) -> Option<Bool> {
        let r = self.b.import(of, x, &mut self.from);
        if self.b.overflowed() {
            return None;
        }
        if cfg!(debug_assertions) {
            let (back, memo) = self.back.get_or_insert_with(|| (of.same_nodes(), Map::default()));
            let again = back.import(&self.b, r, memo);
            // (a copy too full to finish proves nothing either way)
            assert!(
                back.overflowed() || again == x,
                "a lane boolean reordered for lowering is another function"
            );
        }
        Some(r)
    }

    /// [`Bools::node`] of a node of this table.
    pub(crate) fn node(&self, b: Bool) -> Option<(Atom, Bool, Bool)> {
        self.b.node(b)
    }
}

/// How a lane leaves a block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LaneExit {
    Jump(usize),
    /// To `taken` in lanes where `when` holds. A condition over
    /// [`Atom::Uniform`]s only is a uniform branch.
    Branch {
        when: Bool,
        taken: usize,
        not_taken: usize,
    },
    End,
    Indirect,
}

/// A [`Program`] as one lane runs it: same blocks, per-lane branches.
#[derive(Debug, Clone)]
pub struct Structured {
    pub bools: Bools,
    /// The mask joins taken as atoms and the joins found derived when this form settled
    /// ([`Lanes::unresolved`], [`Lanes::derived_phis`]): where [`structure_wide_from`] starts
    /// the next form of the same program.
    settled: (Set<Value>, Set<Value>),
    /// Per block.
    pub exits: Vec<LaneExit>,
    /// Per block and instruction: the condition, beyond reaching it, under
    /// which a lane runs a vector instruction; `None` when reaching it is
    /// enough (lanes outside EXEC then never get there, so a VGPR write
    /// needs no old value). Always `None` for scalar instructions but GS_EMIT
    /// and GS_CUT ([`crate::geometry::lane_message`]).
    pub guards: Vec<Vec<Option<Bool>>>,
    /// Per block: what holds in every lane that enters it (over forward
    /// edges; a loop header forgets what its loop redefines).
    pub reach: Vec<Bool>,
    /// The lane's bit of each lane-mask value, by its low dword's value.
    pub masks: HashMap<Value, Bool>,
    /// Exact Wave64 pairs for checking masks at their uses.
    paired_masks: Map<Key, Bool>,
    /// Wave64 masks: low dword's value by the high dword's.
    pub highs: HashMap<Value, Value>,
    /// Masks (low dwords) set only in lanes whose EXEC bit is set where
    /// they are written: every such lane reaches the writing block, so a
    /// ballot there gives the mask as data. No split low dword, as in
    /// `masks`.
    pub active: HashSet<Value>,
    /// Incoming lane boolean per predecessor edge (in block predecessor order)
    /// for each [`Atom::Phi`] id.
    pub phi_masks: HashMap<Value, Vec<Bool>>,
    /// Blocks whose closing branch the whole wave takes together ([`structure_wide`]): its
    /// `when` is still the lane's own bit; the wave goes by all of them.
    pub wide: HashSet<usize>,
    /// Per block closed by a branch on a lane mask: whether the console takes it when some
    /// lane's `when` holds (`true`) or when every lane's does (`false`).
    pub wave_any: Vec<Option<bool>>,
    /// SCC values a mask operation sets when some lane's bit of its result is set, with that
    /// lane bit: as data such an SCC is "some lane of the wave has it".
    pub scc_some: HashMap<Value, Bool>,
    /// Per block closed by an `s_cbranch_execz` a stripped form left out
    /// ([`crate::ir::left`]): the lane's own condition for it (its EXEC bit is clear there).
    /// The console's wave takes the branch when that holds in every lane.
    pub left: HashMap<usize, Bool>,
    /// Instructions (block, index) inside the region of such a branch whose EXEC is not
    /// known to hold only lanes that were in EXEC at the branch: a wave the console takes
    /// past the region must be kept from them by more than their guard.
    pub revived: HashSet<(usize, usize)>,
    /// Such branches (by block) whose region may hand on an EXEC with lanes that were not
    /// in EXEC at the branch: after the region a wave the console took past it would have
    /// lanes it does not have on the console.
    pub leaks: HashSet<usize>,
}

impl Structured {
    pub(crate) fn mask_bits(&self, low: Value, high: Option<Value>) -> Option<Bool> {
        match high {
            Some(high) => self.paired_masks.get(&(low, high)),
            None => self.masks.get(&low),
        }
        .copied()
    }
}

/// The mask values an `s_wqm` reads (low and high dwords): a pixel program's live mask,
/// whose quads go on in whole-quad mode. SCC of the mask operation that writes such a value
/// (`s_andn2 live, live, exec`, the kill) is "some lane is live", and the branch on it that
/// leaves when none is ([`Atom::QuadLive`]) is not the lane's own bit's to take: past it
/// the console's EXEC is `wqm(live)`, which holds the killed lanes of every quad with a
/// live lane. The quad reads (`ds_swizzle` and DPP quad permutations, derivatives) after
/// it take those lanes' values.
pub fn live_quad_sources(program: &Program) -> HashSet<Value> {
    let mut sources = HashSet::new();
    for inst in program.blocks.iter().flat_map(|b| &b.insts) {
        if inst.name().starts_with("s_wqm_b") {
            sources.extend(inst.reads.iter().filter(|r| matches!(r.0, Reg::S(_))).map(|r| r.1));
        }
    }
    sources
}

thread_local! {
    /// Off inside [`without_live_quads`].
    static LIVE_QUADS: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
}

/// `f` with a pixel program's killed lanes leaving at the kill on their own bit, as every
/// lane-mask branch is taken ([`Atom::QuadLive`] not made): for a program whose form with
/// them going on with their quad does not translate.
pub fn without_live_quads<T>(f: impl FnOnce() -> T) -> T {
    crate::scoped(&LIVE_QUADS, false, f)
}

/// A panic inside [`without_live_quads`] (caught, as a compile worker does, which then goes on
/// translating on the same thread) leaves the setting as it found it.
#[cfg(test)]
#[test]
fn a_panic_inside_without_live_quads_restores_the_setting_before() {
    let before = LIVE_QUADS.get();
    assert!(std::panic::catch_unwind(|| without_live_quads::<()>(|| panic!("a lowering that panics"))).is_err());
    assert_eq!(LIVE_QUADS.get(), before);
}

/// Builds the per-lane form of `program`.
pub fn structure(program: &Program) -> Result<Structured, ShaderError> {
    let mut st = structure_wide(program, &HashSet::new())?;
    let wide = helper_branches(program, &mut st);
    if wide.is_empty() {
        return Ok(st);
    }
    structure_wide_from(program, &wide, Some(&st))
}

/// The blocks of a pixel program closed by a branch on a lane mask made from values that
/// tell its helper lanes apart ([`Atom::NotHelper`]): the way the console wave goes hangs
/// on whether some quad of it has helper lanes (909d7b7af414d9e0 PS_DeferredTextured sums
/// its values across each quad where no quad of the wave has any), so the host wave takes
/// it as one too ([`structure_wide`]), not each lane its own way.
fn helper_branches(p: &Program, st: &mut Structured) -> HashSet<usize> {
    let Some(&nh) = st.bools.ids.get(&Atom::NotHelper) else {
        return HashSet::new();
    };
    // (EXEC, which every vector instruction reads, holds the lanes that run, not data)
    let exec = |r: &Reg| matches!(*r, Reg::S(c) if c == EXEC || c == EXEC + 1);
    // The masks that tell a helper lane apart: its bit may be set, and not as another
    // lane's (not a mask made from EXEC past whole-quad mode, whose helper lanes are out).
    let helpers: HashSet<Value> = (st.masks.iter())
        .filter(|&(_, &m)| {
            let helper = st.bools.restrict_many(m, &[(nh, false)], &mut Map::default());
            helper != Bool::FALSE && helper != st.bools.restrict_many(m, &[(nh, true)], &mut Map::default())
        })
        .map(|(&v, _)| v)
        .collect();
    let helped = |v: &Value| helpers.contains(v);
    let mut made: HashSet<Value> = HashSet::new();
    let mut grew = true;
    while grew {
        grew = false;
        for b in &p.blocks {
            for phi in &b.phis {
                if phi.args.iter().any(|a| made.contains(a)) {
                    grew |= made.insert(phi.value);
                }
            }
            for i in &b.insts {
                let ops = crate::ir::operand_reads(p, i);
                let vector = matches!(i.fields, Fields::Valu(_));
                let from = |(r, v): &(Reg, Value)| {
                    !exec(r) && ops.contains(r) && (made.contains(v) || vector && helped(v))
                };
                if i.reads.iter().any(from) {
                    for (_, v) in i.writes.iter().filter(|w| !exec(&w.0)) {
                        grew |= made.insert(*v);
                    }
                }
            }
        }
    }
    let on_made = |i: &Inst| i.name().starts_with("s_cbranch") && i.reads.iter().any(|r| made.contains(&r.1));
    (0..p.blocks.len())
        .filter(|&b| st.wave_any[b].is_some() && p.blocks[b].insts.last().is_some_and(on_made))
        .collect()
}

/// [`structure`], with the branches that close the blocks of `wide` kept as the console has
/// them: one decision for the whole wave (`s_cbranch_execz` and `vccz`: taken when no lane's
/// bit is set; `execnz` and `vccnz`: when some lane's is; SCC of a mask operation likewise,
/// [`Structured::wave_any`]), which every lane follows. A lane
/// then learns nothing about its own bit from the way it went, so past such a branch EXEC
/// stays a guard on every vector instruction, as it is on the console. For a console wave
/// run as two host waves, which exchange that decision and can then meet (a group barrier)
/// inside the branch.
pub fn structure_wide(program: &Program, wide: &HashSet<usize>) -> Result<Structured, ShaderError> {
    structure_wide_from(program, wide, None)
}

/// [`structure_wide`], starting from the joins `from` (a form of the same program) settled
/// with: the passes that would find them again one by one are not made.
pub fn structure_wide_from(
    program: &Program,
    wide: &HashSet<usize>,
    from: Option<&Structured>,
) -> Result<Structured, ShaderError> {
    let mut l = Lanes::new(program)?;
    if let Some(from) = from {
        l.unresolved.clone_from(&from.settled.0);
        l.derived_phis.clone_from(&from.settled.1);
    }
    l.wide = wide.clone();
    for &b in wide {
        if let Some(slot) = l.wide_bits.get_mut(b) {
            *slot = true;
        }
    }
    loop {
        let execs = l.masks_in_order();
        let cond = l.paths()?;
        let (wrong, new_derived) = l.check_joins(&cond);
        if l.b.overflow {
            return Err(TOO_LARGE);
        }
        if wrong.is_empty() && new_derived.is_empty() {
            return l.finish(&execs, &cond);
        }
        l.unresolved.extend(wrong);
        l.derived_phis.extend(new_derived);
        l.reset();
    }
}

/// A lane mask by the values of its low and high dword (both the low one in
/// wave32).
type Key = (Value, Value);

struct Lanes<'a> {
    p: &'a Program,
    order: Vec<usize>,
    /// Reverse-postorder index per block.
    index: Vec<usize>,
    /// Per block, in predecessor order: (block, over its taken edge).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Block and instruction index writing each value.
    defs: Vec<Option<(usize, usize)>>,
    /// Block and index of each phi value.
    phis: Vec<Option<(usize, usize)>>,
    /// Mask joins found wrong when resolved to a constant: atoms instead.
    unresolved: Set<Value>,
    /// Phi ids whose joins depend on EXEC or VALU results (including along
    /// back edges), carried across resets so their joins stay in `masks`.
    derived_phis: Set<Value>,
    b: Bools,
    /// Masks derived from EXEC and VALU results.
    masks: Map<Key, Bool>,
    /// Other values read as masks: constants, uniform selects, opaque ones.
    other: Map<Key, Bool>,
    /// Pairs read as masks that `mask` does not see: carry-ins, and pairs
    /// joins take over back edges.
    seen: Vec<Key>,
    /// For branches: SCC of a mask operation ("some lane is set") as the
    /// lane's own bit.
    scc_lane: Map<Value, Bool>,
    /// Joins resolved to a constant, to check once all edges are known.
    joins: Vec<Join>,
    /// [`Atom::Phi`] joins created in the current pass, resolved in
    /// `check_joins` and exported in `finish`.
    phi_joins: Vec<PhiJoin>,
    phi_join_ids: Set<Value>,
    /// Per block: what a lane knows on entry, over forward edges only.
    first: Vec<Bool>,
    /// Per block ending in a branch: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// See [`Structured::active`].
    active: Set<Value>,
    /// See [`Structured::wide`].
    wide: HashSet<usize>,
    /// Dense O(1) lookup mirror of [`Self::wide`] for [`Self::edge`].
    wide_bits: Vec<bool>,
    /// SCC values of [`Self::scc_lane`] that are set when EVERY lane's bit is (`s_cmp_eq` of
    /// two masks: "no lane differs"); the others are set when some lane's is.
    scc_every: Set<Value>,
    /// See [`Structured::wave_any`].
    wave_any: Vec<Option<bool>>,
    /// See [`Structured::left`].
    left: Vec<Option<Bool>>,
    /// [`live_quad_sources`]; empty inside [`without_live_quads`].
    quad_sources: Set<Value>,
    /// For branches: SCC of a kill ([`Atom::QuadLive`]), in place of [`Self::scc_lane`]'s.
    scc_quad: Map<Value, Bool>,
}

/// A mask join taken as `value` in every lane that reaches `block`: each
/// incoming mask held (or failed) on its edge.
struct Join {
    block: usize,
    /// The phi value naming the join.
    id: Value,
    value: bool,
    derived: bool,
    args: Vec<Key>,
}

/// A mask join represented as [`Atom::Phi`], whose incoming edge masks are
/// resolved once every block (including loop back edges) has been visited.
struct PhiJoin {
    block: usize,
    id: Value,
    derived: bool,
    args: Vec<Key>,
}

struct SopMasks {
    dst: Option<(Key, Bool)>,
    exec: Option<(Key, Bool)>,
    /// Some operand derives from EXEC or a VALU result.
    derived: bool,
    /// For branches: SCC ("result is not zero") per lane.
    scc: Option<Bool>,
}

const MAX_ROUNDS: usize = 256;

impl<'a> Lanes<'a> {
    fn new(p: &'a Program) -> Result<Self, ShaderError> {
        let blocks = &p.blocks;
        let order = crate::ir::reverse_postorder(blocks);
        let mut index = vec![usize::MAX; blocks.len()];
        for (i, &b) in order.iter().enumerate() {
            index[b] = i;
        }
        check_reducible(p, &order, &index)?;
        let mut incoming = vec![Vec::new(); blocks.len()];
        let n_vals = blocks
            .iter()
            .flat_map(|b| {
                b.phis
                    .iter()
                    .map(|p| p.value)
                    .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|w| w.1)))
            })
            .map(|v| v.0 as usize + 1)
            .max()
            .unwrap_or(0);
        let (mut defs, mut phis) = (vec![None; n_vals], vec![None; n_vals]);
        for (b, block) in blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((b, k == 0));
            }
            for (i, phi) in block.phis.iter().enumerate() {
                phis[phi.value.0 as usize] = Some((b, i));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    defs[v.0 as usize] = Some((b, i));
                }
            }
        }
        Ok(Lanes {
            p,
            order,
            index,
            incoming,
            defs,
            phis,
            unresolved: Set::default(),
            derived_phis: Set::default(),
            b: Bools::new(),
            masks: Map::default(),
            other: Map::default(),
            seen: Vec::new(),
            scc_lane: Map::default(),
            joins: Vec::new(),
            phi_joins: Vec::new(),
            phi_join_ids: Set::default(),
            first: vec![Bool::FALSE; blocks.len()],
            when: vec![None; blocks.len()],
            active: Set::default(),
            wide: HashSet::new(),
            wide_bits: vec![false; blocks.len()],
            scc_every: Set::default(),
            wave_any: vec![None; blocks.len()],
            left: vec![None; blocks.len()],
            quad_sources: if LIVE_QUADS.get() {
                live_quad_sources(p).into_iter().collect()
            } else {
                Set::default()
            },
            scc_quad: Map::default(),
        })
    }

    fn reset(&mut self) {
        self.b.clear();
        self.masks.clear();
        self.other.clear();
        self.seen.clear();
        self.scc_lane.clear();
        self.scc_quad.clear();
        self.scc_every.clear();
        self.wave_any.fill(None);
        self.joins.clear();
        self.phi_joins.clear();
        self.phi_join_ids.clear();
        self.first.fill(Bool::FALSE);
        self.when.fill(None);
        self.left.fill(None);
        self.active.clear();
    }

    /// Lane masks, branch conditions and forward-edge knowledge, block by
    /// block in reverse postorder; returns EXEC at each instruction reading it.
    fn masks_in_order(&mut self) -> Vec<Vec<Option<Bool>>> {
        let p = self.p;
        let input = |reg| p.inputs.iter().find(|i| i.0 == reg).map(|i| i.1);
        if let Some(lo) = input(Reg::S(EXEC)) {
            let hi = if p.wave64 {
                input(Reg::S(EXEC + 1)).unwrap_or(lo)
            } else {
                lo
            };
            // A pixel program (one that exports) entering whole-quad mode.
            let insts = || p.blocks.iter().flat_map(|b| &b.insts);
            let wqm =
                |i: &Inst| i.name().starts_with("s_wqm_b") && i.reads.iter().any(|r| r.1 == lo);
            let pixel = insts().any(wqm) && insts().any(|i| matches!(i.fields, Fields::Exp { .. }));
            let entry = if pixel { self.b.atom(Atom::NotHelper, 0) } else { Bool::TRUE };
            self.masks.insert((lo, hi), entry);
            self.active.insert(lo);
        }
        let mut execs: Vec<Vec<Option<Bool>>> =
            p.blocks.iter().map(|b| vec![None; b.insts.len()]).collect();
        for n in 0..self.order.len() {
            let b = self.order[n];
            let mut c = if n == 0 { Bool::TRUE } else { Bool::FALSE };
            for k in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][k];
                if self.index[q] < n {
                    let e = self.edge(self.first[q], q, taken);
                    c = self.b.or(c, e);
                }
            }
            self.first[b] = c;
            // EXEC joined at the block's entry holds the lanes that arrive.
            for phi in &p.blocks[b].phis {
                if phi.reg == Reg::S(EXEC) {
                    self.active.insert(phi.value);
                }
            }
            // EXEC where known in this block (read or written so far).
            let mut now = None;
            for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                if inst.read(Reg::S(EXEC)).is_some() {
                    let e = self.exec(inst);
                    execs[b][i] = Some(e);
                    now = Some(e);
                }
                self.step(inst, now);
                if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                    now = self.masks.get(&k).or(self.other.get(&k)).copied();
                }
            }
            if let Exit::Branch { .. } = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
            {
                self.when[b] = Some(self.branch(last));
                self.wave_any[b] = self.wave_kind(last);
            }
            // A branch a stripped form left out: the block only goes on, and the lane's
            // condition for it is kept beside the path conditions (it narrows no edge).
            if let Exit::Jump(_) = p.blocks[b].exit
                && let Some(last) = p.blocks[b].insts.last()
                && last.name() == "s_cbranch_execz"
            {
                self.left[b] = Some(self.branch(last));
            }
        }
        execs
    }

    /// `c` narrowed by the branch at the end of `q` towards one successor.
    fn edge(&mut self, c: Bool, q: usize, taken: bool) -> Bool {
        if self.wide_bits.get(q).copied().unwrap_or(false) {
            // the wave's decision: it says nothing about this lane's own bit
            return c;
        }
        match self.when[q] {
            Some(w) if taken => self.b.and(c, w),
            Some(w) => {
                let nw = self.b.not(w);
                self.b.and(c, nw)
            }
            None => c,
        }
    }

    /// Joins whose constant fails on some edge, and joins that need another
    /// pass because a later edge turned out to derive from EXEC or VALU.
    fn check_joins(&mut self, cond: &[Bool]) -> (Vec<Value>, Vec<Value>) {
        let mut wrong = Vec::new();
        let mut new_derived = Vec::new();
        let mut seen_derived: Set<Value> = Set::default();
        let mut j = 0;
        let mut p = 0;
        // Checking an argument can resolve another join; it is checked too.
        while j < self.joins.len() || p < self.phi_joins.len() {
            while j < self.joins.len() {
                let (block, id, value, was_derived) = (
                    self.joins[j].block,
                    self.joins[j].id,
                    self.joins[j].value,
                    self.joins[j].derived,
                );
                let mut failed = false;
                for n in 0..self.joins[j].args.len() {
                    let a = self.joins[j].args[n];
                    let (q, taken) = self.incoming[block][n];
                    let e = self.edge(cond[q], q, taken);
                    let (mut m, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                    if !value {
                        m = self.b.not(m);
                    }
                    if !failed && !self.b.implies(e, m) {
                        wrong.push(id);
                        failed = true;
                    }
                }
                j += 1;
            }
            while p < self.phi_joins.len() {
                let (id, was_derived) = (self.phi_joins[p].id, self.phi_joins[p].derived);
                for n in 0..self.phi_joins[p].args.len() {
                    let a = self.phi_joins[p].args[n];
                    let (_, d) = self.mask(a);
                    if !was_derived
                        && d
                        && !self.derived_phis.contains(&id)
                        && seen_derived.insert(id)
                    {
                        new_derived.push(id);
                    }
                }
                p += 1;
            }
        }
        (wrong, new_derived)
    }

    fn finish(
        mut self,
        execs: &[Vec<Option<Bool>>],
        cond: &[Bool],
    ) -> Result<Structured, ShaderError> {
        let phi_joins = std::mem::take(&mut self.phi_joins);
        let mut phi_masks = HashMap::with_capacity(phi_joins.len());
        // (per joined mask: its block, and what each edge brings where the edge is taken;
        // only where a stripped form left a branch out)
        let sites = crate::ir::left(self.p);
        let mut joined: Vec<(Value, usize, Vec<Bool>)> = Vec::new();
        let mut forced_buf = Vec::new();
        let mut restrict_memo: Map<Bool, Bool> = Map::default();
        // Guards, branches and the lanes joins bring take every lane as no helper lane
        // ([`Atom::NotHelper`]).
        let helper = self.b.ids.get(&Atom::NotHelper).map(|&v| [(v, true)]);
        let mut host_memo = Map::default();
        let mut host = |b: &mut Bools, x: Bool| match &helper {
            Some(f) => b.restrict_many(x, f, &mut host_memo),
            None => x,
        };
        for pj in phi_joins {
            let mut brought = Vec::new();
            let incoming: Vec<Bool> = pj
                .args
                .into_iter()
                .enumerate()
                .map(|(n, a)| {
                    let (q, taken) = self.incoming[pj.block][n];
                    let e = self.edge(cond[q], q, taken);
                    let m = self.mask(a).0;
                    let m = host(&mut self.b, m);
                    if !sites.is_empty() {
                        brought.push(self.b.and(m, e));
                    }
                    self.b.given_in(m, e, &mut forced_buf, &mut restrict_memo)
                })
                .collect();
            if !sites.is_empty() {
                joined.push((pj.id, pj.block, brought));
            }
            phi_masks.insert(pj.id, incoming);
        }
        let blocks = &self.p.blocks;
        let b = &mut self.b;
        let mut gcache: Map<(Bool, Bool), Option<Bool>> = Map::default();
        let guards = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| {
                let cn = host(b, cond[n]);
                block
                    .insts
                    .iter()
                    .zip(&execs[n])
                    .map(|(inst, exec)| match (exec, &inst.fields) {
                        (None, _) => None,
                        (_, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. })
                            if !crate::geometry::lane_message(inst) =>
                        {
                            None
                        }
                        (&Some(e), _) => {
                            let e = host(b, e);
                            *gcache.entry((e, cn)).or_insert_with(|| {
                                if b.implies(cn, e) {
                                    None
                                } else {
                                    Some(b.given_in(e, cn, &mut forced_buf, &mut restrict_memo))
                                }
                            })
                        }
                    })
                    .collect()
            })
            .collect();
        let mut when_cache: Map<(Bool, Bool), Bool> = Map::default();
        let exits = blocks
            .iter()
            .enumerate()
            .map(|(n, block)| match block.exit {
                Exit::Jump(t) => LaneExit::Jump(t),
                Exit::End => LaneExit::End,
                Exit::Indirect => LaneExit::Indirect,
                Exit::Branch { taken, not_taken } => {
                    let w = host(b, self.when[n].unwrap_or(Bool::FALSE));
                    let cn = host(b, cond[n]);
                    let when = *when_cache
                        .entry((w, cn))
                        .or_insert_with(|| b.given_in(w, cn, &mut forced_buf, &mut restrict_memo));
                    LaneExit::Branch {
                        when,
                        taken,
                        not_taken,
                    }
                }
            })
            .collect();
        if self.b.overflow {
            return Err(TOO_LARGE);
        }
        // Exports go by low dword. A low dword read with two high dwords
        // (one rewritten alone) names no one mask: it is left out, so
        // lowering refuses what reads it instead of taking the other
        // pair's lanes 32-63. Not where the low dword holds a number: see
        // the shortcut in `mask`.
        let (mut high, mut split) = (Map::default(), Set::default());
        let keys = self.masks.keys().chain(self.other.keys());
        for &(lo, hi) in keys.chain(&self.seen) {
            if *high.entry(lo).or_insert(hi) != hi {
                split.insert(lo);
            }
        }
        self.masks.retain(|k, _| !split.contains(&k.0));
        self.active.retain(|lo| !split.contains(lo));
        let mut left = HashMap::new();
        let mut revived = HashSet::new();
        let mut leaks = HashSet::new();
        for site in &sites {
            let Some(gone) = self.left[site.block] else { continue };
            let stayed = self.b.not(gone);
            // Masks joined inside the region (the lanes still in a loop, the lanes of
            // either arm of a branch) hold only lanes that stayed if every edge brings
            // only such lanes, taking the same of the other joins: the largest set of
            // joins for which that holds, found by dropping the ones that fail.
            let mut tame: Vec<usize> =
                (0..joined.len()).filter(|&j| site.region[joined[j].1]).collect();
            let mut known;
            loop {
                known = Bool::TRUE;
                for &j in &tame {
                    let born = self.index[joined[j].1];
                    let phi = self.b.atom(Atom::Phi(joined[j].0), born);
                    let not = self.b.not(phi);
                    let within = self.b.or(not, stayed);
                    known = self.b.and(known, within);
                }
                let before = tame.len();
                tame.retain(|&j| {
                    joined[j].2.iter().all(|&m| {
                        let m = self.b.and(m, known);
                        self.b.implies(m, stayed)
                    })
                });
                if tame.len() == before {
                    break;
                }
            }
            for x in (0..blocks.len()).filter(|&x| site.region[x]) {
                for (i, e) in execs[x].iter().enumerate() {
                    let &Some(e) = e else { continue };
                    let e = self.b.and(e, cond[x]);
                    let e = self.b.and(e, known);
                    if !self.b.implies(e, stayed) {
                        revived.insert((x, i));
                    }
                }
            }
            // EXEC as the region leaves it: joined after the region from one of its blocks, or
            // written in it and read after it. (A pair no instruction reads as a mask is no
            // one's EXEC.)
            let wave64 = self.p.wave64;
            let mut handed: Vec<(Key, Bool)> = Vec::new();
            for (t, block) in blocks.iter().enumerate().filter(|(t, _)| !site.region[*t]) {
                let arg = |reg: Reg, n: usize| block.phis.iter().find(|f| f.reg == reg).map(|f| f.args[n]);
                for n in 0..self.incoming[t].len() {
                    let (q, taken) = self.incoming[t][n];
                    if !site.region[q] {
                        continue;
                    }
                    let Some(lo) = arg(Reg::S(EXEC), n) else { continue };
                    let hi = if wave64 { arg(Reg::S(EXEC + 1), n).unwrap_or(lo) } else { lo };
                    let e = self.edge(cond[q], q, taken);
                    handed.push(((lo, hi), e));
                }
                for inst in &block.insts {
                    let Some(k) = self.key(|r| inst.read(r), EXEC) else { continue };
                    let made = self.def_at(k.0).or(self.phi_at(k.0)).map(|d| d.0);
                    if made.is_some_and(|x| site.region[x]) {
                        handed.push((k, Bool::TRUE));
                    }
                }
            }
            for (k, e) in handed {
                let Some(&m) = self.masks.get(&k).or(self.other.get(&k)) else { continue };
                let m = self.b.and(m, e);
                let m = self.b.and(m, known);
                if !self.b.implies(m, stayed) {
                    leaks.insert(site.block);
                }
            }
            left.insert(site.block, self.b.given(gone, cond[site.block]));
        }
        if !sites.is_empty() && self.b.overflow {
            return Err(TOO_LARGE);
        }
        // A quad's live lanes, which its lowering takes the helper lanes out of.
        let quads: Vec<Key> = (self.masks.keys())
            .filter(|k| self.b.ids.contains_key(&Atom::QuadLive(k.0)))
            .copied()
            .collect();
        for k in quads {
            let m = host(&mut self.b, self.masks[&k]);
            self.masks.insert(k, m);
        }
        Ok(Structured {
            settled: (self.unresolved.clone(), self.derived_phis.clone()),
            masks: self.masks.iter().map(|(&(lo, _), &m)| (lo, m)).collect(),
            highs: self
                .masks
                .keys()
                .filter(|(lo, hi)| lo != hi)
                .map(|&(lo, hi)| (hi, lo))
                .collect(),
            paired_masks: if self.p.wave64 { self.masks } else { Map::default() },
            active: self.active.into_iter().collect(),
            wide: self.wide,
            wave_any: self.wave_any,
            scc_some: self
                .scc_lane
                .iter()
                .filter(|(scc, _)| !self.scc_every.contains(scc))
                .map(|(&scc, &m)| (scc, m))
                .collect(),
            phi_masks,
            left,
            revived,
            leaks,
            bools: self.b,
            exits,
            guards,
            reach: cond.to_vec(),
        })
    }

    fn key(&self, value: impl Fn(Reg) -> Option<Value>, code: u8) -> Option<Key> {
        let lo = value(Reg::S(code))?;
        let hi = if self.p.wave64 {
            value(Reg::S(code + 1))?
        } else {
            lo
        };
        Some((lo, hi))
    }

    #[inline]
    fn def_at(&self, v: Value) -> Option<(usize, usize)> {
        self.defs.get(v.0 as usize).copied().flatten()
    }

    #[inline]
    fn phi_at(&self, v: Value) -> Option<(usize, usize)> {
        self.phis.get(v.0 as usize).copied().flatten()
    }

    fn born(&self, v: Value) -> usize {
        match self.def_at(v).or_else(|| self.phi_at(v)) {
            Some((b, _)) => self.index[b],
            None => 0,
        }
    }

    fn exec(&mut self, inst: &Inst) -> Bool {
        match self.key(|r| inst.read(r), EXEC) {
            Some(k) => self.mask(k).0,
            None => Bool::TRUE,
        }
    }

    /// The mask a value pair holds, and whether it derives from EXEC or a
    /// VALU result.
    fn mask(&mut self, k: Key) -> (Bool, bool) {
        if let Some(&m) = self.masks.get(&k) {
            return (m, true);
        }
        if let Some(&m) = self.other.get(&k) {
            return (m, false);
        }
        let p = self.p;
        let (m, derived) = match self.join(k) {
            Some(join) => join,
            None => {
                let (lo, hi) = (self.def_at(k.0), self.def_at(k.1));
                let def = |d: Option<(usize, usize)>| d.map(|(b, i)| &p.blocks[b].insts[i]);
                let m = match (lo, hi) {
                    (Some(at), Some(hi)) if at == hi => def(lo)
                        .and_then(|i| self.sop(i))
                        .and_then(|r| r.dst)
                        .map(|d| d.1),
                    _ => None,
                };
                // What an EXEC write or EXEC phi the pass does not follow leaves there.
                let exec_val = |d: Option<(usize, usize)>, v: Value| {
                    def(d).is_some_and(|i| {
                        i.write(Reg::S(EXEC)) == Some(v) || i.write(Reg::S(EXEC + 1)) == Some(v)
                    }) || self.phi_at(v).is_some_and(|(b, i)| {
                        matches!(p.blocks[b].phis[i].reg, Reg::S(r) if r == EXEC || r == EXEC + 1)
                    })
                };
                let derived = exec_val(lo, k.0) || exec_val(hi, k.1);
                // The atom holds both dwords as read here, so each lane
                // tests its own half however the two were written.
                let m = m.unwrap_or_else(|| {
                    let born = self.born(k.0).max(self.born(k.1));
                    self.b.atom(Atom::Opaque(k.0, k.1), born)
                });
                (m, derived)
            }
        };
        let cache = if derived {
            &mut self.masks
        } else {
            &mut self.other
        };
        cache.insert(k, m);
        (m, derived)
    }

    /// A mask joined by phis at a block entry, and whether a mask coming in
    /// on a forward edge derives from EXEC or a VALU result. Where every
    /// lane arriving so far has the incoming mask set (or clear), the join
    /// is that constant, for a lane can only read it after arriving.
    fn join(&mut self, k: Key) -> Option<(Bool, bool)> {
        let p = self.p;
        let (lo, hi) = (self.phi_at(k.0), self.phi_at(k.1));
        let (block, lo_i, hi_i) = match (lo, hi) {
            (Some((a, lo_i)), Some((b, hi_i))) if a == b => (a, lo_i, hi_i),
            _ => return None,
        };
        let target = &p.blocks[block];
        let args: Vec<Key> = (0..target.preds.len())
            .map(|n| (target.phis[lo_i].args[n], target.phis[hi_i].args[n]))
            .collect();
        let id = k.0;
        let mut derived = self.derived_phis.contains(&id);
        // (edge condition, mask) per forward edge; back edges come later.
        let mut forward = Vec::new();
        for (n, &a) in args.iter().enumerate() {
            let (q, taken) = self.incoming[block][n];
            if self.index[q] < self.index[block] {
                let (m, d) = self.mask(a);
                derived |= d;
                let e = self.edge(self.first[q], q, taken);
                forward.push((e, m));
            } else {
                self.seen.push(a);
            }
        }
        if forward.len() == args.len()
            && let Some(&(_, m)) = forward.first()
            && forward.iter().all(|f| f.1 == m)
        {
            return Some((m, derived));
        }
        if !self.unresolved.contains(&id) {
            for value in [true, false] {
                let b = &mut self.b;
                let holds = forward.iter().all(|&(e, m)| {
                    let m = if value { m } else { b.not(m) };
                    b.implies(e, m)
                });
                if holds {
                    self.joins.push(Join {
                        block,
                        id,
                        value,
                        derived,
                        args,
                    });
                    let m = if value { Bool::TRUE } else { Bool::FALSE };
                    return Some((m, derived));
                }
            }
        }
        if self.phi_join_ids.insert(id) {
            self.phi_joins.push(PhiJoin {
                block,
                id,
                derived,
                args,
            });
        }
        let born = self.index[block];
        Some((self.b.atom(Atom::Phi(id), born), derived))
    }

    fn operand(&mut self, inst: &Inst, op: &Operand) -> Option<(Bool, bool)> {
        let wave64 = self.p.wave64;
        let constant = |b: &mut Bools, v: u64| {
            let v = if wave64 { v } else { v & 0xFFFF_FFFF };
            match v {
                0 => Bool::FALSE,
                _ if v == u64::MAX >> (32 * u8::from(!wave64)) => Bool::TRUE,
                _ => b.atom(Atom::Constant(v), 0),
            }
        };
        Some(match *op {
            Operand::Scalar { code: NULL, .. } => (Bool::FALSE, false),
            Operand::Scalar { code, .. } => {
                let k = self.key(|r| inst.read(r), code)?;
                self.mask(k)
            }
            Operand::Const(c @ 128..=208) => {
                let v = if c <= 192 {
                    i64::from(c) - 128
                } else {
                    192 - i64::from(c)
                };
                (constant(&mut self.b, v as u64), false)
            }
            Operand::Literal(x) => (constant(&mut self.b, u64::from(x)), false),
            _ => return None,
        })
    }

    /// Lane-mask meaning of a lane-width scalar operation.
    fn sop(&mut self, inst: &Inst) -> Option<SopMasks> {
        let Fields::Sop { dst, src, .. } = &inst.fields else {
            return None;
        };
        let width = if self.p.wave64 { "_b64" } else { "_b32" };
        let op = inst.name().strip_prefix("s_")?.strip_suffix(width)?;
        let dst = match dst {
            Some(Operand::Scalar { code, .. }) if *code != NULL => {
                self.key(|r| inst.write(r), *code)
            }
            _ => None,
        };
        let exec_out = self.key(|r| inst.write(r), EXEC);
        let (save, f) = match (op.strip_suffix("_saveexec"), op.strip_suffix("_wrexec")) {
            (Some(f), _) => (Some(true), f),
            (_, Some(f)) => (Some(false), f),
            _ => (None, op),
        };
        let mut derived = exec_out.is_some() || save.is_some();
        let mut arg = |n: usize, l: &mut Self| {
            let (m, d) = l.operand(inst, src.get(n)?)?;
            derived |= d;
            Some(m)
        };
        if let Some(saveexec) = save {
            let s = arg(0, self)?;
            let exec = self.exec(inst);
            let new = self.combine(f, s, exec)?;
            let saved = if saveexec { exec } else { new };
            return Some(SopMasks {
                dst: dst.map(|d| (d, saved)),
                exec: exec_out.map(|e| (e, new)),
                derived,
                scc: Some(new),
            });
        }
        let (result, scc) = match op {
            "mov" => (arg(0, self)?, None),
            "not" => {
                let a = arg(0, self)?;
                let r = self.b.not(a);
                (r, Some(r))
            }
            // shortcut: "some lane of the quad is set" is taken as true: the
            // lanes it adds only feed derivatives, and exports keep their own
            // masks. Wrong if such a section had a side effect.
            "wqm" => {
                arg(0, self)?;
                (Bool::TRUE, Some(Bool::TRUE))
            }
            "cselect" => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let scc = inst.read(Reg::Scc)?;
                if self.clear_after_loop(scc) {
                    (c, None)
                } else {
                    let born = self.born(scc);
                    let u = self.b.atom(Atom::Uniform(scc), born);
                    (self.b.ite(u, a, c), None)
                }
            }
            _ => {
                let (a, c) = (arg(0, self)?, arg(1, self)?);
                let r = self.combine(op, a, c)?;
                (r, Some(r))
            }
        };
        Some(SopMasks {
            dst: dst.map(|d| (d, result)),
            exec: exec_out.map(|e| (e, result)),
            derived,
            scc,
        })
    }

    /// Whether SCC value `scc` is clear wherever it is read: the instruction before an
    /// `s_cbranch_execnz` that closes a loop wrote it as "the EXEC it leaves is not
    /// empty" (`s_andn2_wrexec`, say), and the wave leaves `do { .. } while (EXEC)`
    /// with EXEC empty. A read inside the loop or behind another way out of it sees a
    /// join of this value, not the value itself.
    fn clear_after_loop(&self, scc: Value) -> bool {
        let Some((b, i)) = self.def_at(scc) else {
            return false;
        };
        let block = &self.p.blocks[b];
        let (Some(writer), Some(last)) = (block.insts.get(i), block.insts.last()) else {
            return false;
        };
        let exec = writer.write(Reg::S(EXEC));
        let back = match block.exit {
            Exit::Branch { taken, .. } => self.index[taken] <= self.index[b],
            _ => false,
        };
        back && i + 2 == block.insts.len()
            && exec.is_some()
            && last.name() == "s_cbranch_execnz"
            && last.read(Reg::S(EXEC)) == exec
            && (!self.p.wave64 || last.read(Reg::S(EXEC + 1)) == writer.write(Reg::S(EXEC + 1)))
    }

    fn combine(&mut self, f: &str, a: Bool, c: Bool) -> Option<Bool> {
        let b = &mut self.b;
        Some(match f {
            "and" => b.and(a, c),
            "or" => b.or(a, c),
            "xor" => b.xor(a, c),
            "andn2" => {
                let nc = b.not(c);
                b.and(a, nc)
            }
            "orn2" => {
                let nc = b.not(c);
                b.or(a, nc)
            }
            "andn1" => {
                let na = b.not(a);
                b.and(na, c)
            }
            "orn1" => {
                let na = b.not(a);
                b.or(na, c)
            }
            "nand" => {
                let r = b.and(a, c);
                b.not(r)
            }
            "nor" => {
                let r = b.or(a, c);
                b.not(r)
            }
            "xnor" => {
                let r = b.xor(a, c);
                b.not(r)
            }
            _ => return None,
        })
    }

    /// Records the masks `inst` defines; `exec` is EXEC there, if known.
    fn step(&mut self, inst: &Inst, exec: Option<Bool>) {
        let name = inst.name();
        match &inst.fields {
            Fields::Sop { src, .. } => {
                let mut takes_mask = false;
                for s in src {
                    if let Operand::Scalar { code, .. } = *s
                        && code != NULL
                        && let Some(k) = self.key(|r| inst.read(r), code)
                    {
                        let phi = self.phi_at(k.0).is_some() || self.phi_at(k.1).is_some();
                        takes_mask |= self.masks.contains_key(&k) || phi && self.mask(k).1;
                    }
                }
                let touches_exec =
                    inst.write(Reg::S(EXEC)).is_some() || inst.read(Reg::S(EXEC)).is_some();
                if (takes_mask || touches_exec)
                    && let Some(r) = self.sop(inst).filter(|r| r.derived)
                {
                    for (k, m) in r.dst.into_iter().chain(r.exec) {
                        self.masks.insert(k, m);
                        // EXEC itself holds the lanes that run here.
                        if r.exec.is_some_and(|e| e.0 == k)
                            || exec.is_some_and(|e| self.b.implies(m, e))
                        {
                            self.active.insert(k.0);
                        }
                    }
                    if let (Some(scc), Some(m)) = (inst.write(Reg::Scc), r.scc) {
                        self.scc_lane.insert(scc, m);
                        // A kill: SCC is "the result is not zero", and `s_wqm` widens the
                        // result into EXEC past the branch on it.
                        if let (Some((k, d)), None) = (r.dst, r.exec)
                            && d == m
                            && self.quad_sources.contains(&k.0)
                        {
                            let born = self.born(k.0);
                            let q = self.b.atom(Atom::QuadLive(k.0), born);
                            self.scc_quad.insert(scc, q);
                        }
                    }
                }
                // `s_cmp_eq/lg` of a mask: "no lane differs" per lane.
                let width = if self.p.wave64 { "64" } else { "32" };
                if takes_mask
                    && let (Some(rest), Some(scc)) =
                        (name.strip_prefix("s_cmp_"), inst.write(Reg::Scc))
                    && rest.strip_suffix(width).is_some_and(|r| {
                        matches!(r, "eq_u" | "lg_u")
                            || (!self.p.wave64 && matches!(r, "eq_i" | "lg_i"))
                    })
                    && let [a, c] = &src[..]
                    && let (Some((a, _)), Some((c, _))) =
                        (self.operand(inst, a), self.operand(inst, c))
                {
                    let ne = self.b.xor(a, c);
                    let m = if rest.starts_with("eq") {
                        self.b.not(ne)
                    } else {
                        ne
                    };
                    self.scc_lane.insert(scc, m);
                    if rest.starts_with("eq") {
                        self.scc_every.insert(scc);
                    }
                }
                // `s_bcnt1` of a mask every running lane sees alike (EXEC under a scalar
                // condition, or EXEC itself): its SCC, "some lane is set", is the lane's own
                // bit of the mask (`m`, not `given(m, exec)` — EXEC may be empty). When every
                // lane reaching the block is in EXEC, `finish` simplifies `when` by `cond[b]`,
                // so a branch on it still reads no ballot.
                if takes_mask
                    && name == if self.p.wave64 { "s_bcnt1_i32_b64" } else { "s_bcnt1_i32_b32" }
                    && let Some(scc) = inst.write(Reg::Scc)
                    && let [a] = &src[..]
                    && let Some((m, true)) = self.operand(inst, a)
                {
                    let e = exec.unwrap_or(Bool::TRUE);
                    let own = self.b.given(m, e);
                    if self.b.implies(m, e)
                        && self.b.support(own).iter().all(|a| matches!(a, Atom::Uniform(_)))
                    {
                        self.scc_lane.insert(scc, m);
                    }
                }
            }
            Fields::Valu(v) => {
                // A compare's bit is 0 in a lane EXEC leaves out. For a helper lane out of
                // EXEC (past whole-quad mode) the host takes the compare's own result: no
                // derivative reads it there.
                let exec = self.exec(inst);
                let exec = self.b.unhelped(exec);
                let lane = |l: &mut Self, k: Key| {
                    let born = l.born(k.0);
                    let a = l.b.atom(Atom::Lane(k.0), born);
                    let m = l.b.and(exec, a);
                    l.masks.insert(k, m);
                    l.active.insert(k.0);
                };
                // A select reads a mask nothing else may: a join of compare
                // results is resolved here, as for EXEC. A carry-in is only
                // recorded for `finish`: resolving its join would turn a
                // refusal into a per-lane phi, wrong after a divergent branch.
                if (name == "v_cndmask_b32" || name.contains("_co_ci_"))
                    && let Some(&Operand::Scalar { code, .. }) = v.src.get(2)
                    && code != NULL
                    && let Some(k) = self.key(|r| inst.read(r), code)
                {
                    if name == "v_cndmask_b32" {
                        self.mask(k);
                    } else {
                        self.seen.push(k);
                    }
                }
                if matches!(name, "v_div_fmas_f32" | "v_div_fmas_f64")
                    && let Some(k) = self.key(|r| inst.read(r), VCC)
                {
                    self.mask(k);
                }
                if name.starts_with("v_cmpx") {
                    if let Some(k) = self.key(|r| inst.write(r), EXEC) {
                        lane(self, k);
                    }
                } else {
                    let compare = v.dst.filter(|_| name.starts_with("v_cmp"));
                    for op in compare.iter().chain(&v.carry) {
                        if let Operand::Scalar { code, .. } = *op
                            && let Some(k) = self.key(|r| inst.write(r), code)
                        {
                            lane(self, k);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// The per-lane condition under which a block's closing branch is taken.
    /// How the console decides the branch `inst` on a lane mask, in terms of the lanes' own
    /// `when` ([`Self::branch`]): taken when some lane's holds (`true`) or when every lane's
    /// does (`false`). `execnz`/`vccnz` ask for some set bit, `execz`/`vccz` for none; SCC
    /// of a mask operation is "some lane's bit is set", SCC of `s_cmp_eq` of two masks is
    /// "every lane's is" ([`Self::scc_every`]), and `scc0` branches on the opposite. None
    /// for a branch on a scalar condition.
    fn wave_kind(&self, inst: &Inst) -> Option<bool> {
        match inst.name() {
            "s_cbranch_execnz" | "s_cbranch_vccnz" => Some(true),
            "s_cbranch_execz" | "s_cbranch_vccz" => Some(false),
            n @ ("s_cbranch_scc0" | "s_cbranch_scc1") => {
                let scc = inst.read(Reg::Scc)?;
                self.scc_lane.get(&scc)?;
                // set: SCC is 1 when some lane's bit is set (every lane's, for a compare)
                let every = self.scc_every.contains(&scc);
                Some((n == "s_cbranch_scc1") != every)
            }
            _ => None,
        }
    }

    fn branch(&mut self, inst: &Inst) -> Bool {
        let exec = self.exec(inst);
        match inst.name() {
            "s_cbranch_execz" => self.b.not(exec),
            "s_cbranch_execnz" => exec,
            n @ ("s_cbranch_vccz" | "s_cbranch_vccnz") => {
                let vcc = match self.key(|r| inst.read(r), VCC) {
                    Some(k) => self.mask(k).0,
                    None => Bool::FALSE,
                };
                let any = self.b.and(vcc, exec);
                if n.ends_with("nz") {
                    any
                } else {
                    self.b.not(any)
                }
            }
            n => {
                let Some(scc) = inst.read(Reg::Scc) else {
                    return Bool::FALSE;
                };
                let set = match self.scc_quad.get(&scc).or(self.scc_lane.get(&scc)) {
                    Some(&m) => m,
                    None => {
                        let born = self.born(scc);
                        self.b.atom(Atom::Uniform(scc), born)
                    }
                };
                if n == "s_cbranch_scc1" {
                    set
                } else {
                    self.b.not(set)
                }
            }
        }
    }

    /// What a lane knows on entering each block, to a fixpoint. A loop
    /// header forgets what the back edge says about atoms the loop redefines.
    fn paths(&mut self) -> Result<Vec<Bool>, ShaderError> {
        let n = self.p.blocks.len();
        let mut cond = vec![Bool::FALSE; n];
        let mut changed_at = vec![0u32; n];
        let mut done_at = vec![0u32; n];
        let mut stamp = 1u32;
        if let Some(&entry) = self.order.first() {
            cond[entry] = Bool::TRUE;
            changed_at[entry] = stamp;
        }
        let mut forget_cache: Map<(Bool, usize), Bool> = Map::default();
        let mut forget_memo: Map<Bool, Bool> = Map::default();
        for _ in 0..MAX_ROUNDS {
            let mut changed = false;
            for i in 1..self.order.len() {
                let s = self.order[i];
                let d = done_at[s];
                if d != 0 && self.incoming[s].iter().all(|&(q, _)| changed_at[q] < d) {
                    continue;
                }
                let mut c = Bool::FALSE;
                for k in 0..self.incoming[s].len() {
                    let (q, taken) = self.incoming[s][k];
                    let mut e = self.edge(cond[q], q, taken);
                    if i <= self.index[q] {
                        e = *forget_cache.entry((e, i)).or_insert_with(|| {
                            forget_memo.clear();
                            self.b.forget_in(e, &|born| born >= i, &mut forget_memo)
                        });
                    }
                    c = self.b.or(c, e);
                }
                stamp = stamp.wrapping_add(1);
                done_at[s] = stamp;
                if c != cond[s] {
                    cond[s] = c;
                    changed = true;
                    stamp = stamp.wrapping_add(1);
                    changed_at[s] = stamp;
                }
            }
            if self.b.overflow {
                return Err(TOO_LARGE);
            }
            if !changed {
                return Ok(cond);
            }
        }
        Err(ShaderError::Isa {
            offset: 0,
            reason: "lane conditions do not settle",
        })
    }
}

const TOO_LARGE: ShaderError = ShaderError::Isa {
    offset: 0,
    reason: "lane conditions too large",
};

/// `ir::build` splits irreducible loops; checked again because everything
/// here assumes a reducible graph.
fn check_reducible(p: &Program, order: &[usize], index: &[usize]) -> Result<(), ShaderError> {
    match crate::ir::irreducible_edge(&p.blocks, order, index) {
        Some((from, _)) => Err(ShaderError::Unsupported {
            offset: p.blocks[from].offset,
            what: "irreducible control flow",
        }),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small xorshift generator: the same operations on every run.
    fn next(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// The table as a map for each of its parts, the memo forgetting nothing. [`Bools`] must
    /// number its nodes as this does: the numbers name the conditions every later pass reads,
    /// so a translation follows them byte for byte.
    struct Reference {
        nodes: Vec<(u32, u32, u32)>,
        unique: HashMap<(u32, u32, u32), u32>,
        memo: HashMap<(u32, u32, u32), u32>,
    }

    impl Reference {
        fn new() -> Self {
            Reference {
                nodes: vec![(TERMINAL, 0, 0), (TERMINAL, 1, 1)],
                unique: HashMap::new(),
                memo: HashMap::new(),
            }
        }

        fn mk(&mut self, v: u32, lo: u32, hi: u32) -> u32 {
            if lo == hi {
                return lo;
            }
            if let Some(&b) = self.unique.get(&(v, lo, hi)) {
                return b;
            }
            let b = self.nodes.len() as u32;
            self.nodes.push((v, lo, hi));
            self.unique.insert((v, lo, hi), b);
            b
        }

        fn ite(&mut self, f: u32, g: u32, h: u32) -> u32 {
            if f == 1 || g == h {
                return g;
            }
            if f == 0 {
                return h;
            }
            if (g, h) == (1, 0) {
                return f;
            }
            if let Some(&r) = self.memo.get(&(f, g, h)) {
                return r;
            }
            let top = |b: u32| self.nodes[b as usize].0;
            let v = top(f).min(top(g)).min(top(h));
            let split = |s: &Self, b: u32| match s.nodes[b as usize] {
                (bv, lo, hi) if bv == v => (lo, hi),
                _ => (b, b),
            };
            let ((f0, f1), (g0, g1), (h0, h1)) = (split(self, f), split(self, g), split(self, h));
            let lo = self.ite(f0, g0, h0);
            let hi = self.ite(f1, g1, h1);
            let r = self.mk(v, lo, hi);
            self.memo.insert((f, g, h), r);
            r
        }
    }

    /// Random functions over `atoms` variables made in both tables, `steps` operations or
    /// until there are `MAX_NODES / 8` nodes; each result must be the same node in both.
    /// Every `wipe` steps `ite`'s memo forgets all it holds, the worst a lossy memo can do.
    fn same_as_reference(b: &mut Bools, seed: u64, atoms: u32, steps: usize, wipe: usize) {
        let mut state = seed;
        let mut r = Reference::new();
        let mut pool: Vec<Bool> = vec![Bool::FALSE, Bool::TRUE];
        for a in 0..atoms {
            let x = b.atom(Atom::Lane(Value(a)), a as usize);
            assert_eq!(x.0, r.mk(a, 0, 1));
            pool.push(x);
        }
        for step in 1..=steps {
            let mut pick = || pool[next(&mut state) as usize % pool.len()];
            let (f, g, h) = (pick(), pick(), pick());
            let (got, want) = match next(&mut state) % 4 {
                0 => (b.and(f, g), r.ite(f.0, g.0, 0)),
                1 => (b.or(f, g), r.ite(f.0, 1, g.0)),
                2 => {
                    let ng = r.ite(g.0, 0, 1);
                    (b.xor(f, g), r.ite(f.0, ng, g.0))
                }
                _ => (b.ite(f, g, h), r.ite(f.0, g.0, h.0)),
            };
            assert_eq!(got.0, want, "step {step}");
            pool.push(got);
            if step % wipe == 0 {
                b.memo.fill([u32::MAX; 4]);
            }
            if r.nodes.len() > MAX_NODES / 8 {
                break;
            }
        }
        let nodes: Vec<(u32, u32, u32)> =
            b.nodes.iter().map(|&(v, lo, hi)| (v, lo.0, hi.0)).collect();
        assert_eq!(nodes, r.nodes);
        assert!(!b.overflowed());
    }

    /// Every node is found again by its (variable, low, high), and `unique` holds each one
    /// but the constants once, at most half full.
    fn unique_holds_every_node(b: &mut Bools) {
        let count = b.nodes.len();
        for n in 2..count {
            let (v, lo, hi) = b.nodes[n];
            assert_eq!(b.mk(v, lo, hi), Bool(n as u32));
        }
        assert_eq!(b.nodes.len(), count, "a node made again");
        let mut held = vec![false; count];
        for &slot in b.unique.iter().filter(|&&s| s != 0) {
            let n = (slot & ((1 << NODE_BITS) - 1)) as usize;
            let (v, lo, hi) = b.nodes[n];
            let want = unique_slot(unique_hash(v, lo, hi), Bool(n as u32));
            assert_eq!(slot, want, "node {n} mistagged");
            let again = std::mem::replace(&mut held[n], true);
            assert!(!again, "node {n} held twice");
        }
        assert!(!held[0] && !held[1], "a constant held");
        assert!(held[2..].iter().all(|&h| h), "a node not held");
        let (used, slots) = (count - 2, b.unique.len());
        assert!(2 * used <= slots, "{used} nodes in {slots} slots");
    }

    #[test]
    fn nodes_are_numbered_as_with_maps() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x9E37_79B9_7F4A_7C15, 12, 20_000, usize::MAX);
        // (far past the first table of each kind)
        assert!(b.nodes.len() > 16 * UNIQUE_MIN, "{} nodes", b.nodes.len());
        assert!(b.memo.len() > MEMO_MIN);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn a_memo_that_forgets_makes_no_other_node() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xD1B5_4A32_D192_ED03, 10, 5_000, 7);
        unique_holds_every_node(&mut b);
    }

    #[test]
    fn cleared_is_new() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0xA076_1D64_78BD_642F, 12, 10_000, usize::MAX);
        b.clear();
        assert_eq!(b.nodes.len(), 2);
        assert!(b.unique.iter().all(|&s| s == 0) && b.memo.iter().all(|e| e[0] == u32::MAX));
        // (again from nothing, in tables already grown)
        same_as_reference(&mut b, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        unique_holds_every_node(&mut b);
        let mut fresh = Bools::new();
        same_as_reference(&mut fresh, 0xE703_7ED1_A0B4_28DB, 9, 4_000, usize::MAX);
        assert_eq!(b.nodes, fresh.nodes);
    }

    #[test]
    fn implies_is_and_not_without_making_nodes() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x2545_F491_4F6C_DD1D, 10, 3_000, usize::MAX);
        let (n, mut state) = (b.nodes.len() as u64, 0x9FB2_1C65_1E98_DF25u64);
        let (mut yes, mut no) = (0, 0);
        for _ in 0..20_000 {
            let (x, y) = (Bool((next(&mut state) % n) as u32), Bool((next(&mut state) % n) as u32));
            let mut made = b.same_nodes();
            let ny = made.not(y);
            let want = made.and(x, ny) == Bool::FALSE;
            assert_eq!(b.implies(x, y), want, "{x:?} => {y:?}");
            assert_eq!(b.nodes.len() as u64, n, "implies made a node");
            if want { yes += 1 } else { no += 1 }
        }
        assert!(yes > 100 && no > 100, "{yes} implied, {no} not");
    }

    #[test]
    fn same_nodes_keeps_the_numbering() {
        let mut b = Bools::new();
        same_as_reference(&mut b, 0x8EBC_6AF0_9C88_C6E3, 8, 3_000, usize::MAX);
        let mut c = b.same_nodes();
        unique_holds_every_node(&mut c);
        let n = b.nodes.len() as u32;
        let (x, y) = (Bool(n - 1), Bool(n - 2));
        assert_eq!(b.xor(x, y), c.xor(x, y));
        assert_eq!(b.nodes, c.nodes);
    }

    const fn sop1(op: u32, sdst: u32, ssrc0: u32) -> u32 {
        0xBE80_0000 | sdst << 16 | op << 8 | ssrc0
    }
    const fn sop2(op: u32, sdst: u32, ssrc0: u32, ssrc1: u32) -> u32 {
        0x8000_0000 | op << 23 | sdst << 16 | ssrc1 << 8 | ssrc0
    }
    const fn sopp_branch(op: u32, at: u32, to: u32) -> u32 {
        let delta = ((to as i32 - at as i32 - 4) / 4) as u16;
        0xBF80_0000 | op << 16 | delta as u32
    }
    const fn vop1(op: u32, vdst: u32, src0: u32) -> u32 {
        0x7E00_0000 | vdst << 17 | op << 9 | src0
    }
    const fn vopc(op: u32, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op << 17 | vsrc1 << 9 | src0
    }
    const VCC_LO: u32 = 106;
    const EXEC_LO: u32 = 126;
    const EXEC_HI: u32 = 127;
    const fn int(n: u32) -> u32 {
        128 + n
    }
    const S_MOV_B32: u32 = 0x03;
    const S_BCNT1_I32_B32: u32 = 0x0f;
    const S_BCNT1_I32_B64: u32 = 0x10;
    const S_AND_SAVEEXEC_B64: u32 = 0x24;
    const S_AND_SAVEEXEC_B32: u32 = 0x3c;
    const S_AND_B64: u32 = 0x0f;
    const S_CBRANCH_SCC1: u32 = 0x05;
    const S_CBRANCH_EXECNZ: u32 = 0x09;
    const S_ENDPGM: u32 = 0xBF81_0000;
    const V_MOV_B32: u32 = 0x01;
    const V_CMP_EQ_U32: u32 = 0xc2;

    fn build_and_structure(words: &[u32], wave64: bool, listing: &[&str]) -> (Program, Structured) {
        let code: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let text: Vec<String> = crate::gfx10::decode(&code)
            .unwrap()
            .iter()
            .map(|i| i.text(wave64))
            .collect();
        assert_eq!(text, listing);
        let p = crate::ir::build(&code, wave64, 8).unwrap();
        let st = structure(&p).unwrap();
        (p, st)
    }

    fn block_at(p: &Program, offset: usize) -> usize {
        p.blocks.iter().position(|b| b.offset == offset).unwrap()
    }

    fn written(p: &Program, offset: usize, reg: Reg) -> Value {
        p.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .find(|i| i.machine.offset == offset)
            .and_then(|i| i.write(reg))
            .unwrap()
    }

    #[test]
    fn bcnt1_after_saveexec_keeps_empty_exec_fallback_reachable() {
        let words = [
            vopc(V_CMP_EQ_U32, int(0), 0),
            sop1(S_AND_SAVEEXEC_B32, 0, VCC_LO),
            sop1(S_BCNT1_I32_B32, 1, EXEC_LO),
            sopp_branch(S_CBRANCH_SCC1, 0x0c, 0x1c),
            sop1(S_MOV_B32, EXEC_LO, 0),
            vop1(V_MOV_B32, 1, int(1)),
            S_ENDPGM,
            vop1(V_MOV_B32, 1, int(2)),
            S_ENDPGM,
        ];
        let listing = [
            "v_cmp_eq_u32 vcc_lo, 0, v0",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_bcnt1_i32_b32 s1, exec_lo",
            "s_cbranch_scc1 label_001C",
            "s_mov_b32 exec_lo, s0",
            "v_mov_b32 v1, 1",
            "s_endpgm",
            "v_mov_b32 v1, 2",
            "s_endpgm",
        ];
        let (p, st) = build_and_structure(&words, false, &listing);
        let entry = block_at(&p, 0x00);
        let fallback = block_at(&p, 0x10);
        let exec_after = written(&p, 0x04, Reg::S(EXEC));
        let scc = written(&p, 0x08, Reg::Scc);
        assert_ne!(
            st.reach[fallback],
            Bool::FALSE,
            "fallback path when EXEC is empty must stay reachable"
        );
        assert_eq!(st.scc_some.get(&scc), st.masks.get(&exec_after));
        assert_ne!(st.scc_some.get(&scc), Some(&Bool::TRUE));
        assert!(matches!(
            st.exits[entry],
            LaneExit::Branch { when, .. } if when != Bool::TRUE && when != Bool::FALSE
        ));
    }

    #[test]
    fn bcnt1_mismatched_wave_width_is_not_treated_as_lane_mask_scc() {
        let words = [
            vopc(V_CMP_EQ_U32, int(0), 0),
            sop1(S_AND_SAVEEXEC_B32, 0, VCC_LO),
            sop1(S_BCNT1_I32_B64, 1, EXEC_LO),
            sopp_branch(S_CBRANCH_SCC1, 0x0c, 0x14),
            S_ENDPGM,
            S_ENDPGM,
        ];
        let listing = [
            "v_cmp_eq_u32 vcc_lo, 0, v0",
            "s_and_saveexec_b32 s0, vcc_lo",
            "s_bcnt1_i32_b64 s1, exec",
            "s_cbranch_scc1 label_0014",
            "s_endpgm",
            "s_endpgm",
        ];
        let (p, st) = build_and_structure(&words, false, &listing);
        let entry = block_at(&p, 0x00);
        let scc = written(&p, 0x08, Reg::Scc);
        assert!(!st.scc_some.contains_key(&scc));
        assert_eq!(st.wave_any[entry], None);
    }

    #[test]
    fn wave64_half_exec_write_inside_phi_block_changes_guard() {
        let words = [
            vopc(V_CMP_EQ_U32, int(0), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC_LO),
            // Loop header (0x08): EXEC has phis for both exec_lo and exec_hi.
            vop1(V_MOV_B32, 1, int(1)),
            sop1(S_MOV_B32, EXEC_HI, int(0)),
            vop1(V_MOV_B32, 2, int(2)),
            vopc(V_CMP_EQ_U32, int(0), 3),
            sop2(S_AND_B64, EXEC_LO, EXEC_LO, VCC_LO),
            sopp_branch(S_CBRANCH_EXECNZ, 0x1c, 0x08),
            S_ENDPGM,
        ];
        let listing = [
            "v_cmp_eq_u32 vcc, 0, v0",
            "s_and_saveexec_b64 s[0:1], vcc",
            "v_mov_b32 v1, 1",
            "s_mov_b32 exec_hi, 0",
            "v_mov_b32 v2, 2",
            "v_cmp_eq_u32 vcc, 0, v3",
            "s_and_b64 exec, exec, vcc",
            "s_cbranch_execnz label_0008",
            "s_endpgm",
        ];
        let (p, st) = build_and_structure(&words, true, &listing);
        let loop_head = block_at(&p, 0x08);
        assert!(
            p.blocks[loop_head].phis.iter().any(|phi| phi.reg == Reg::S(EXEC))
                && p.blocks[loop_head].phis.iter().any(|phi| phi.reg == Reg::S(EXEC + 1)),
            "expected wave64 EXEC phis at loop header"
        );
        let before = st.guards[loop_head][0];
        let after = st.guards[loop_head][2];
        assert!(before.is_some() && after.is_some());
        assert_ne!(
            before, after,
            "s_mov_b32 exec_hi, 0 must change the following VALU guard"
        );
    }

    #[test]
    fn wave64_half_exec_write_does_not_leak_into_phi_masks() {
        let words = [
            vopc(V_CMP_EQ_U32, int(0), 0),
            sop1(S_AND_SAVEEXEC_B64, 0, VCC_LO),
            // Loop header (0x08): exec_hi overwritten before EXEC is read.
            sop1(S_MOV_B32, EXEC_HI, int(0)),
            vop1(V_MOV_B32, 2, int(2)),
            vopc(V_CMP_EQ_U32, int(0), 3),
            sop2(S_AND_B64, EXEC_LO, EXEC_LO, VCC_LO),
            sopp_branch(S_CBRANCH_EXECNZ, 0x18, 0x08),
            S_ENDPGM,
        ];
        let listing = [
            "v_cmp_eq_u32 vcc, 0, v0",
            "s_and_saveexec_b64 s[0:1], vcc",
            "s_mov_b32 exec_hi, 0",
            "v_mov_b32 v2, 2",
            "v_cmp_eq_u32 vcc, 0, v3",
            "s_and_b64 exec, exec, vcc",
            "s_cbranch_execnz label_0008",
            "s_endpgm",
        ];
        let (p, st) = build_and_structure(&words, true, &listing);
        let new_hi = written(&p, 0x08, Reg::S(EXEC + 1));
        for edges in st.phi_masks.values() {
            for &b in edges {
                for atom in st.bools.support(b) {
                    assert!(
                        !atom.values().any(|v| v == new_hi),
                        "phi_masks must not reference value {new_hi:?} defined inside the block: {atom:?}"
                    );
                }
            }
        }
    }
}
