//! Clean-up of a finished module before it is written: the lowering emits
//! one instruction after another as the console code names them, and
//! nothing stands between it and the driver's compiler. Every pass here is
//! exact: the module computes the same values and has the same effects for
//! every input ([`GUARDS`]: the same of every value something reads).
//!
//! - [`DEAD`]: instructions without an effect whose result nothing reads
//!   are left out (the lowering computes every dword of every register a
//!   console instruction writes; a guarded write reads the register's old
//!   value whether anything reads the new one or not).
//! - [`FOLD`]: integer arithmetic on constants is done here, and identities
//!   (`x + 0`, `x & -1`, a select between a value and itself, a cast there
//!   and back, a join of one value) give their operand. Float arithmetic is
//!   left alone: `x + 0.0` and `x * 1.0` are not `x` for every `x`.
//! - [`REUSE`]: an instruction without an effect whose operands are those
//!   of an earlier one that every path to it has run gives that one's
//!   result (a descriptor handle made again in each block, an index clamped
//!   again, a register read as a float again).
//! - [`FACTS`]: in the blocks only one side of a branch leads to, the
//!   branch's condition is that side's constant, and so is what the
//!   condition was made of (both terms of an `and` that held, the opposite
//!   comparison). The lowering branches on a lane's condition and then
//!   guards each instruction behind the branch with the same condition.
//! - [`LOADS`]: within a block, a read of the same place as an earlier read
//!   gives that one's result while no store, atomic, barrier or other call
//!   with an effect stands between them (another thread's unsynchronised
//!   store may fall between any two reads or before both: the title's code
//!   cannot tell which).
//! - [`FIXED`]: a read of a buffer the program cannot change gives the
//!   result of the same read in a block above it (one every path to it has
//!   run), as a value without an effect does: in a program that stores to
//!   no buffer, every buffer read; in any program, the reads of the host's
//!   own tables (the lists of view slots, the views' shifts and strides).
//!   The handles and bounds made from a slot so read are then one value
//!   for [`REUSE`]. A read whose first place is inside a branch or a loop
//!   stays there. Not by the view's kind alone: a program can hold a
//!   writable view of memory its read-only views lie in (one of the whole
//!   graphics heap, where its constants are).
//! - [`GUARDS`]: a value only the lanes of a condition read (as the arm a
//!   select on it takes there, or through arithmetic of the lane's own that
//!   only such values read) takes, for an operand that is a select on that
//!   condition, the arm those lanes get. The lowering writes a guarded
//!   instruction's register as `select(guard, new, old)`, which the next
//!   instruction under the guard read: now it reads `new`, and a register a
//!   guarded run uses only within itself takes no select and keeps no old
//!   value alive. The other lanes compute something nothing reads.

use std::hash::{Hash, Hasher};

use super::{
    Attr, Bin, Cast, Const, Func, FxHashMap, FxHasher, Inst, MdDef, Module, Op, Term, Ty, TypeDef,
    V, for_each_operand, pred, successors,
};
use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};

mod pedestrian;

/// Dead-code elimination.
pub const DEAD: u32 = 1;
/// Constants folded, identities removed.
pub const FOLD: u32 = 2;
/// One instruction for one value.
pub const REUSE: u32 = 4;
/// What a branch taken says about its condition.
pub const FACTS: u32 = 8;
/// One read for one place within a block, while nothing is stored.
pub const LOADS: u32 = 16;
/// One read for one place of a buffer the program cannot change, over the
/// blocks above it.
pub const FIXED: u32 = 64;
/// What only a condition's lanes read, from what a select gives those lanes.
pub const GUARDS: u32 = 128;
/// Every pass over the module.
pub const MODULE: u32 = DEAD | FOLD | REUSE | FACTS | LOADS | FIXED | GUARDS;

/// What the instructions a module writes use, of the features a shader
/// declares by flag (the validator's "flags must match usage").
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Usage {
    /// A wave or quad operation.
    pub wave_ops: bool,
    /// A 64-bit integer, as a result or an operand.
    pub int64: bool,
    /// A 64-bit float, as a result or an operand.
    pub doubles: bool,
    pub double_fma: bool,
    /// A typed load of several components from a UAV.
    pub typed_uav_loads: bool,
    /// A handle from the view heap.
    pub heap_views: bool,
    /// A handle from the sampler heap.
    pub heap_samplers: bool,
    /// A 64-bit atomic.
    pub atomic64: bool,
    /// An inline ray query.
    pub raytracing: bool,
    /// A rasterizer-ordered view handle.
    pub rovs: bool,
    /// A raw or structured buffer access or handle.
    pub raw_buffers: bool,
    /// A 16-bit float.
    pub halves: bool,
}

const EMPTY_SLOT: u32 = u32::MAX;

/// Result of looking up (and inserting on miss) an instruction in [`InstSet`].
#[derive(Debug)]
enum Lookup {
    /// Identical earlier instruction already present in the set.
    Hit(V),
    /// Newly inserted with this hash (pass `(hash, inst_idx)` to [`InstSet::remove`]).
    Inserted(u64),
    /// Instruction kind is not value-numbered (Phi, Store, AtomicRmw, CmpXchg).
    Unkeyable,
}

/// Open-addressed hash set of instruction indices (`u32`) keyed by structural
/// value-numbering equality over `insts` and `types`, with backward-shift
/// deletion (zero tombstones, zero `Key`/`Vec<V>` heap allocations).
#[derive(Default)]
struct InstSet {
    slots: Vec<(u64, u32)>,
    len: usize,
}

#[derive(Clone, Copy)]
struct KeyCtx<'a> {
    insts: &'a [Inst],
    types: &'a [TypeDef],
    consts: &'a [(Ty, Const)],
    binary_i32: Option<u32>,
}

/// Predicate with operands swapped (`a op b` <-> `b swap_pred(op) a`).
#[inline]
fn swap_pred(p: u8) -> Option<u8> {
    Some(match p {
        0..=15 => (p & 0b1001) | ((p & 0b0010) << 1) | ((p & 0b0100) >> 1),
        pred::EQ => pred::EQ,
        pred::NE => pred::NE,
        pred::IUGT => pred::IULT,
        pred::IUGE => pred::IULE,
        pred::IULT => pred::IUGT,
        pred::IULE => pred::IUGE,
        pred::SGT => pred::SLT,
        pred::SGE => pred::SLE,
        pred::SLT => pred::SGT,
        pred::SLE => pred::SGE,
        _ => return None,
    })
}

#[inline]
fn canonical_cmp(p: u8, a: V, b: V) -> (u8, V, V) {
    if b < a
        && let Some(sp) = swap_pred(p)
    {
        (sp, b, a)
    } else {
        (p, a, b)
    }
}

/// Whether `Call(f, args)` is a commutative `dx.op.binary.i32` (`IMax`=37..=`UMin`=40).
#[inline]
fn commutes_binary_i32(ctx: KeyCtx<'_>, f: u32, args: &[V]) -> bool {
    ctx.binary_i32 == Some(f)
        && args.len() == 3
        && matches!(
            args[0],
            V::Const(c) if matches!(ctx.consts[c as usize].1, Const::Int(37..=40))
        )
}

#[inline]
fn inst_key_hash(ctx: KeyCtx<'_>, i: u32) -> Option<u64> {
    let inst = &ctx.insts[i as usize];
    let mut h = FxHasher::default();
    match &inst.op {
        Op::Bin(op, a, b) => {
            // Integer sums, products and bit operations whichever way round;
            // float ones as written (which NaN an operation of two NaNs gives
            // is the hardware's choice by operand).
            let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(ctx.types[inst.ty.0 as usize], TypeDef::Int(_));
            let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
            h.add(0);
            h.add(u64::from(*op as u8));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Cast(op, v) => {
            h.add(1);
            h.add(u64::from(*op as u8));
            h.add(u64::from(inst.ty.0));
            v.hash(&mut h);
        }
        Op::Cmp(p, a, b) => {
            let (p, a, b) = canonical_cmp(*p, *a, *b);
            h.add(2);
            h.add(u64::from(p));
            a.hash(&mut h);
            b.hash(&mut h);
        }
        Op::Select(c, t, f) => {
            h.add(3);
            c.hash(&mut h);
            t.hash(&mut h);
            f.hash(&mut h);
        }
        Op::Extract(a, n) => {
            h.add(4);
            a.hash(&mut h);
            h.add(u64::from(*n));
        }
        Op::Call(f, args) => {
            h.add(5);
            h.add(u64::from(*f));
            h.add(args.len() as u64);
            if commutes_binary_i32(ctx, *f, args) && args[2] < args[1] {
                args[0].hash(&mut h);
                args[2].hash(&mut h);
                args[1].hash(&mut h);
            } else {
                for a in args {
                    a.hash(&mut h);
                }
            }
        }
        Op::Gep(ty, p, idx) => {
            h.add(6);
            h.add(u64::from(ty.0));
            p.hash(&mut h);
            h.add(idx.len() as u64);
            for x in idx {
                x.hash(&mut h);
            }
        }
        Op::Load(p) => {
            h.add(7);
            p.hash(&mut h);
        }
        _ => return None,
    }
    Some(h.finish())
}

#[inline]
fn inst_key_eq(ctx: KeyCtx<'_>, a_idx: u32, b_idx: u32) -> bool {
    let ia = &ctx.insts[a_idx as usize];
    let ib = &ctx.insts[b_idx as usize];
    match (&ia.op, &ib.op) {
        (Op::Bin(op1, x1, y1), Op::Bin(op2, x2, y2)) => {
            if op1 != op2 {
                return false;
            }
            let c1 = matches!(op1, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(ctx.types[ia.ty.0 as usize], TypeDef::Int(_));
            let c2 = matches!(op2, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                && matches!(ctx.types[ib.ty.0 as usize], TypeDef::Int(_));
            let (x1, y1) = if c1 && y1 < x1 { (*y1, *x1) } else { (*x1, *y1) };
            let (x2, y2) = if c2 && y2 < x2 { (*y2, *x2) } else { (*x2, *y2) };
            x1 == x2 && y1 == y2
        }
        (Op::Cast(op1, v1), Op::Cast(op2, v2)) => op1 == op2 && ia.ty == ib.ty && v1 == v2,
        (Op::Cmp(p1, x1, y1), Op::Cmp(p2, x2, y2)) => {
            canonical_cmp(*p1, *x1, *y1) == canonical_cmp(*p2, *x2, *y2)
        }
        (Op::Select(c1, t1, f1), Op::Select(c2, t2, f2)) => c1 == c2 && t1 == t2 && f1 == f2,
        (Op::Extract(x1, n1), Op::Extract(x2, n2)) => x1 == x2 && n1 == n2,
        (Op::Call(f1, args1), Op::Call(f2, args2)) => {
            if f1 != f2 || args1.len() != args2.len() {
                return false;
            }
            if commutes_binary_i32(ctx, *f1, args1) {
                let (a1, b1) = if args1[2] < args1[1] {
                    (args1[2], args1[1])
                } else {
                    (args1[1], args1[2])
                };
                let (a2, b2) = if args2[2] < args2[1] {
                    (args2[2], args2[1])
                } else {
                    (args2[1], args2[2])
                };
                args1[0] == args2[0] && a1 == a2 && b1 == b2
            } else {
                args1 == args2
            }
        }
        (Op::Gep(ty1, p1, idx1), Op::Gep(ty2, p2, idx2)) => {
            ty1 == ty2 && p1 == p2 && idx1 == idx2
        }
        (Op::Load(p1), Op::Load(p2)) => p1 == p2,
        _ => false,
    }
}

impl InstSet {
    fn grow(&mut self) {
        let new_cap = (self.slots.len() * 2).max(16);
        let mask = new_cap - 1;
        let mut next = vec![(0u64, EMPTY_SLOT); new_cap];
        for &(h, cur) in &self.slots {
            if cur == EMPTY_SLOT {
                continue;
            }
            let mut idx = (h as usize) & mask;
            while next[idx].1 != EMPTY_SLOT {
                idx = (idx + 1) & mask;
            }
            next[idx] = (h, cur);
        }
        self.slots = next;
    }

    fn get_or_insert(&mut self, ctx: KeyCtx<'_>, i: u32) -> Lookup {
        let Some(hash) = inst_key_hash(ctx, i) else {
            return Lookup::Unkeyable;
        };
        if !self.slots.is_empty() {
            let mask = self.slots.len() - 1;
            let mut idx = (hash as usize) & mask;
            loop {
                let (h, cur) = self.slots[idx];
                if cur == EMPTY_SLOT {
                    if (self.len + 1) * 10 < self.slots.len() * 7 {
                        self.slots[idx] = (hash, i);
                        self.len += 1;
                        return Lookup::Inserted(hash);
                    }
                    break;
                }
                if h == hash && inst_key_eq(ctx, cur, i) {
                    return Lookup::Hit(V::Inst(cur));
                }
                idx = (idx + 1) & mask;
            }
        }
        self.grow();
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        while self.slots[idx].1 != EMPTY_SLOT {
            idx = (idx + 1) & mask;
        }
        self.slots[idx] = (hash, i);
        self.len += 1;
        Lookup::Inserted(hash)
    }

    fn remove(&mut self, hash: u64, i: u32) {
        if self.slots.is_empty() {
            return;
        }
        let mask = self.slots.len() - 1;
        let mut idx = (hash as usize) & mask;
        loop {
            let cur = self.slots[idx].1;
            debug_assert_ne!(cur, EMPTY_SLOT, "InstSet::remove of absent entry");
            if cur == EMPTY_SLOT {
                return;
            }
            if cur == i {
                break;
            }
            idx = (idx + 1) & mask;
        }
        let mut hole = idx;
        let mut next = (hole + 1) & mask;
        loop {
            let (h, cur) = self.slots[next];
            if cur == EMPTY_SLOT {
                break;
            }
            let ideal = (h as usize) & mask;
            let dist_hole = hole.wrapping_sub(ideal) & mask;
            let dist_next = next.wrapping_sub(ideal) & mask;
            if dist_hole < dist_next {
                self.slots[hole] = (h, cur);
                hole = next;
            }
            next = (next + 1) & mask;
        }
        self.slots[hole] = (0, EMPTY_SLOT);
        self.len -= 1;
    }

    #[inline]
    fn clear(&mut self) {
        if self.len > 0 {
            self.slots.fill((0, EMPTY_SLOT));
            self.len = 0;
        }
    }
}

/// Precomputed per-function flags for [`Module::merge`]'s [`FIXED`] pass so
/// instruction loops compare integer IDs instead of matching `dx.op.` strings.
struct FixedFuncs {
    buf_load: Vec<bool>,
    annotate: Option<u32>,
    binding: Option<u32>,
}

/// Precomputed per-function category for [`Module::usage`].
#[derive(Clone, Copy)]
enum UsageCall {
    DoubleTertiary,
    Other,
    Wave,
    Heap,
    Atomic64,
    TypedLoad,
    RawBuffer,
    RayQuery,
    Annotate,
}

/// The blocks reached from the entry, each after the blocks that dominate
/// it, and each block's children in the dominator tree.
struct Tree {
    order: Vec<usize>,
    children: Vec<Vec<usize>>,
    /// Per block: the reached blocks that branch to it, once per edge.
    preds: Vec<Vec<usize>>,
}

/// The comparison that holds exactly when `p` does not (floats 0-15,
/// integers 32-41).
fn opposite(p: u8) -> u8 {
    match p {
        0..=15 => 15 - p,
        pred::EQ => pred::NE,
        pred::NE => pred::EQ,
        pred::IUGT => pred::IULE,
        pred::IULE => pred::IUGT,
        pred::IUGE => pred::IULT,
        pred::IULT => pred::IUGE,
        pred::SGT => pred::SLE,
        pred::SLE => pred::SGT,
        pred::SGE => pred::SLT,
        _ => pred::SGE,
    }
}

/// What holds in the block being walked: values that are a known bit there
/// (direct-indexed by instruction ID: `0 = unknown, 1 = false, 2 = true`), and
/// comparisons (by their operands) with a known outcome, backed by flat undo
/// stacks to avoid per-block heap allocations during the dominator-tree walk.
struct Facts {
    bits: Vec<u8>,
    bits_undo: Vec<u32>,
    compares: FxHashMap<(u8, V, V), bool>,
    compares_undo: Vec<(u8, V, V)>,
}

impl Facts {
    fn new(num_insts: usize) -> Self {
        Self {
            bits: vec![0; num_insts],
            bits_undo: Vec::new(),
            compares: FxHashMap::default(),
            compares_undo: Vec::new(),
        }
    }
}

/// Converts IEEE-754 binary16 bits to binary32 bits (matching `dx.op.legacyF16ToF32`).
fn f16_to_f32_bits(h: u16) -> u32 {
    let sign = u32::from(h >> 15) << 31;
    let exp = u32::from((h >> 10) & 0x1F);
    let frac = u32::from(h & 0x3FF);
    if exp == 0 {
        if frac == 0 {
            return sign;
        }
        let lz = frac.leading_zeros() - 22;
        // The top set bit of `frac` is worth 2^(-15 - lz).
        let e = 127 - 15 - lz;
        let m = (frac << (lz + 1)) & 0x3FF;
        sign | (e << 23) | (m << 13)
    } else if exp == 31 {
        let qnan = if frac != 0 { 0x0040_0000 } else { 0 };
        sign | 0x7F80_0000 | qnan | (frac << 13)
    } else {
        sign | ((exp + 112) << 23) | (frac << 13)
    }
}

fn mask(bits: u32) -> u64 {
    if bits >= 64 { !0 } else { (1 << bits) - 1 }
}

/// `x` of `bits` bits as a signed number.
fn signed(bits: u32, x: u64) -> i64 {
    if bits < 64 && x >> (bits - 1) & 1 != 0 {
        (x | !mask(bits)) as i64
    } else {
        x as i64
    }
}

/// What `v` stands for after the replacements so far.
fn resolve(repl: &[Option<V>], mut v: V) -> V {
    while let V::Inst(i) = v {
        match repl[i as usize] {
            Some(r) => v = r,
            None => break,
        }
    }
    v
}

/// Replaces every value `op` reads by `f` of it.
fn map_operands(op: &mut Op, mut f: impl FnMut(V) -> V) {
    super::map_operands(op, |v| *v = f(*v));
}

/// The lanes that read a value: none (so far), those where a condition
/// holds (or does not), or any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Read {
    Nowhere,
    Where(V),
    WhereNot(V),
    Anywhere,
}

impl Read {
    fn also(self, other: Read) -> Read {
        match (self, other) {
            (Read::Nowhere, r) | (r, Read::Nowhere) => r,
            (a, b) if a == b => a,
            _ => Read::Anywhere,
        }
    }
}

/// What a call does besides returning its result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Effect {
    /// Nothing, and the result depends on the arguments alone for the whole
    /// run of the shader (arithmetic, handles, inputs, constant buffers,
    /// resource sizes).
    Pure,
    /// Nothing, but the result depends on memory a store may change
    /// (buffer and texture reads).
    Reads,
    /// Nothing, but the result depends on which lanes run the instruction
    /// (wave and quad operations).
    Lanes,
    /// Stores, atomics, barriers, outputs, discards: always kept.
    Writes,
}

pub(super) fn effect(f: &Func) -> Effect {
    let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
    match f.attr {
        Some(Attr::ReadNone) => Effect::Pure,
        // A shader cannot write a constant buffer or resize a resource.
        Some(Attr::ReadOnly)
            if name.starts_with("cbufferLoadLegacy") || name.starts_with("getDimensions") =>
        {
            Effect::Pure
        }
        Some(Attr::ReadOnly) if name.starts_with("wave") => Effect::Lanes,
        Some(Attr::ReadOnly) => Effect::Reads,
        // Declared with the attribute of calls that have effects, and have
        // none: they read the other lanes' values.
        _ if name.starts_with("wave") || name.starts_with("quad") => Effect::Lanes,
        _ => Effect::Writes,
    }
}

impl Module {
    /// Runs the clean-up passes named in `passes` ([`MODULE`]: every one).
    pub(crate) fn optimise(&mut self, passes: u32) {
        if !self.blocks.is_empty() && passes & (FOLD | REUSE | FACTS | LOADS | FIXED | GUARDS) != 0 {
            // Values merged in one round can make two joins the same in
            // the next (a loop's registers that only go round), and a
            // branch that goes one way leaves blocks with one way in.
            let mut tree = None;
            for _ in 0..4 {
                let t = tree.get_or_insert_with(|| self.dominator_tree());
                let mut changed = self.merge(passes, t);
                if passes & GUARDS != 0 && self.read_through() {
                    changed = true;
                }
                if passes & FOLD != 0 && self.prune() {
                    changed = true;
                    tree = None;
                }
                if !changed {
                    break;
                }
            }
            if passes & (REUSE | FIXED) != 0 && self.licm(passes) {
                let t = self.dominator_tree();
                self.merge(passes, &t);
            }
        }
        if passes & FOLD != 0 {
            self.fold_infinite_scale();
        }
        if passes & DEAD != 0 {
            self.drop_dead();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD)
            && super::super::by_hash::current_lowering().float_joins
            && self.float_joins()
        {
            self.drop_dead();
        }
        if !self.blocks.is_empty()
            && passes & FOLD != 0
            && !super::super::by_hash::current_lowering().keep_raw_types
            && self.pick_raw_load_types()
            && passes & DEAD != 0
        {
            self.drop_dead();
        }
        if !self.blocks.is_empty() && passes & DEAD != 0 {
            self.narrow_raw_load_masks();
        }
        if passes & (FOLD | DEAD) == (FOLD | DEAD)
            && super::super::by_hash::current_lowering().pedestrian
            && self.schedule_pedestrian_exports().is_some()
        {
            self.drop_dead();
        }
    }

    // An infinite scale can appear when a quantizer's range (e.g. 65535)
    // rounds to half. For a saturated factor and a finite addend, the MAD
    // is +infinity for positive inputs and NaN for zero. Console signed
    // conversion gives INT_MAX and zero respectively. Express that choice
    // directly so no host conversion has to consume a nonfinite value.
    fn fold_infinite_scale(&mut self) {
        let Some(&half) = self.type_ids.get(&TypeDef::Half) else { return };
        let Some(&inf) = self.const_ids.get(&(Ty(half), Const::Float(0x7c00))) else { return };
        for b in 0..self.blocks.len() {
            for at in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[at] as usize;
                let Op::Cast(Cast::FpToSi, V::Inst(wide)) = self.insts[i].op else { continue };
                if Some(self.insts[i].ty) != self.ty_i32 { continue; }
                let Op::Call(f, args) = &self.insts[wide as usize].op else { continue };
                if self.funcs[*f as usize].name != "dx.op.legacyF16ToF32" { continue; }
                let &[_, V::Inst(bits)] = args.as_slice() else { continue };
                let Op::Cast(Cast::ZExt, V::Inst(lo)) = self.insts[bits as usize].op else { continue };
                let Op::Cast(Cast::Bitcast, V::Inst(mad)) = self.insts[lo as usize].op else { continue };
                let Op::Call(f, args) = &self.insts[mad as usize].op else { continue };
                let &[op, a, x, V::Const(c)] = args.as_slice() else { continue };
                if self.funcs[*f as usize].name != "dx.op.tertiary.f16" || self.int_k(op) != Some((32, 46))
                    || !matches!(self.consts[c as usize].1, Const::Float(v) if v & 0x7c00 != 0x7c00)
                {
                    continue;
                }
                let x = if a == V::Const(inf) { x } else if x == V::Const(inf) { a } else { continue };
                let V::Inst(sat) = x else { continue };
                let Op::Call(f, args) = &self.insts[sat as usize].op else { continue };
                if self.funcs[*f as usize].name != "dx.op.unary.f16" || self.int_k(args[0]) != Some((32, 7)) {
                    continue;
                }
                let zero = self.f16(0);
                let positive = self.cmp(b, pred::OGT, x, zero);
                self.blocks[b].body[at..].rotate_right(1);
                self.insts[i].op = Op::Select(positive, self.i32(i32::MAX as u32), self.i32(0));
            }
        }
    }

    /// `c` when `v` is `xor i1 c, true`. On the false side of a branch on
    /// `xor (icmp ne K, x), true`, where x is not K, the AMD driver's compiler
    /// takes x for K (Adrenalin 32.0.32029.2010, RGA 2.15.0.30, gfx1100; the
    /// title's cascade-shadow appends counted into list 3:
    /// `buffer_tests::lanes_past_an_inverted_test_keep_their_own_values_on_the_gpu`),
    /// so no branch is written on one ([`Self::uninvert_branches`]).
    pub(super) fn not_of(&self, v: V) -> Option<V> {
        let V::Inst(i) = v else { return None };
        let Op::Bin(Bin::Xor, a, b) = self.insts[i as usize].op else {
            return None;
        };
        match (self.int_k(a), self.int_k(b)) {
            (None, Some((1, 1))) => Some(a),
            (Some((1, 1)), None) => Some(b),
            _ => None,
        }
    }

    /// Every conditional branch on an inverted condition (`xor c, true`, or
    /// `select c, false, true`) branches on the condition, the other way
    /// round ([`Self::not_of`]); an inversion nothing else reads goes.
    pub(crate) fn uninvert_branches(&mut self) {
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(mut c, mut t, mut f)) = self.blocks[b].term else {
                continue;
            };
            while let Some(x) = self.not_of(c).or(match c {
                V::Inst(i) => match self.insts[i as usize].op {
                    Op::Select(x, no, yes) if self.int_k(no) == Some((1, 0)) && self.int_k(yes) == Some((1, 1)) => Some(x),
                    _ => None,
                },
                _ => None,
            }) {
                (c, t, f) = (x, f, t);
            }
            // `select x, (xor y, true), true`, a test that two compares do not both hold,
            // which the driver spells with integer masks: the branch on `select x, y, false`
            // the other way round, unless that joins ordered compares of one lower side.
            let cmp = |v: V| matches!(v, V::Inst(j) if matches!(self.insts[j as usize].op, Op::Cmp(..)));
            if let V::Inst(i) = c
                && let Op::Select(x, n, yes) = self.insts[i as usize].op
                && self.int_k(yes) == Some((1, 1))
                && let Some(y) = self.not_of(n)
                && cmp(x)
                && cmp(y)
                && let (Some(l), Some(r)) = (self.lower_sides(&FxHashMap::default(), x, false), self.lower_sides(&FxHashMap::default(), y, false))
                && !r.iter().any(|k| l.contains(k))
            {
                let (mut body, no) = (std::mem::take(&mut self.blocks[b].body), self.bool(false));
                c = self.make(&mut body, self.type_of(c), Op::Select(x, y, no));
                self.blocks[b].body = body;
                (t, f) = (f, t);
            }
            self.blocks[b].term = Some(Term::CondBr(c, t, f));
        }
        self.drop_dead();
    }

    /// No `and` of ordered float compares: the AMD driver folds one whose compares share an
    /// operand or a constant (`0 <= x1 & 0 <= x2`, `x1 <= x2 & x1 <= x3`) into one compare
    /// of a minimum or of sign bits, which a NaN passes (Adrenalin 32.0.32029.2010, gfx1100:
    /// `buffer_tests::compares_with_zero_joined_on_the_gpu`; a shared upper side, a maximum,
    /// it compiles right). An `and` (or `select c, d, false`) whose `and`s join two ordered
    /// compares of the same lower side is the inversion of the `or` of the inversions
    /// ([`Self::inversion`]); a select on an inversion selects the other way round on what
    /// it inverts. The driver folds two such compares joined by branches (`if c1 { if c2 {
    /// .. } }`, a block of one predecessor at a time) the same way
    /// (`buffer_tests::compares_sharing_an_operand_joined_by_branches_on_the_gpu`): a branch on
    /// one that shares a lower side with those that hold on the way to it branches on its
    /// inversion, the other way round.
    pub(crate) fn unordered_ands(&mut self) {
        let t = self.bool(true);
        // per `and`: the lower sides of its `and`s' ordered compares (`k` of `k < x` and of
        // `x > k`); none where two are the same, and it is rewritten
        let mut joins: FxHashMap<V, Option<Vec<V>>> = FxHashMap::default();
        let (order, preds, _) = self.analyze();
        for &b in &order {
            let body = std::mem::take(&mut self.blocks[b].body);
            let (mut out, mut made) = (Vec::with_capacity(body.len()), FxHashMap::default());
            for i in body {
                let v = V::Inst(i);
                if let Some((x, y)) = self.and_of(v) {
                    let n = match (self.lower_sides(&joins, x, false), self.lower_sides(&joins, y, false)) {
                        (Some(mut l), Some(r)) if l.len() + r.len() <= 32 && !r.iter().any(|k| l.contains(k)) => {
                            l.extend(r);
                            Some(l)
                        }
                        _ => None,
                    };
                    let shared = n.is_none();
                    joins.insert(v, n);
                    if shared {
                        let o = self.inversion(v, &mut out, &mut made);
                        self.insts[i as usize].op = Op::Bin(Bin::Xor, o, t);
                    }
                }
                out.push(i);
            }
            self.blocks[b].body = out;
        }
        // per block: the lower sides of the compares that hold on the way to it
        let mut held: Vec<Vec<V>> = vec![Vec::new(); self.blocks.len()];
        for &b in &order {
            if let [p] = preds[b][..] {
                held[b] = held[p].clone();
                if let Some(Term::CondBr(c, x, y)) = self.blocks[p].term
                    && x != y
                {
                    held[b].extend(self.lower_sides(&joins, c, y == b).unwrap_or_default());
                }
            }
            if let Some(Term::CondBr(c, x, y)) = self.blocks[b].term
                && self.lower_sides(&joins, c, false).is_some_and(|l| l.iter().any(|k| held[b].contains(k)))
            {
                let mut out = std::mem::take(&mut self.blocks[b].body);
                let o = self.inversion(c, &mut out, &mut FxHashMap::default());
                self.blocks[b].body = out;
                self.blocks[b].term = Some(Term::CondBr(o, y, x));
            }
        }
        for i in 0..self.insts.len() {
            if let Op::Select(c, x, y) = self.insts[i].op
                && let Some(c) = self.not_of(c)
            {
                self.insts[i].op = Op::Select(c, y, x);
            }
        }
    }

    /// The lower sides of the ordered compares that `v` (`inverted`: its inversion) holds
    /// by ([`Self::unordered_ands`]): of an `and` of them as `joins` keeps them, none where
    /// two are the same.
    fn lower_sides(&self, joins: &FxHashMap<V, Option<Vec<V>>>, v: V, inverted: bool) -> Option<Vec<V>> {
        if !inverted && let Some(n) = joins.get(&v) {
            return n.clone();
        }
        if let Some(c) = self.not_of(v) {
            return self.lower_sides(joins, c, !inverted);
        }
        let V::Inst(j) = v else { return Some(vec![]) };
        Some(match self.insts[j as usize].op {
            Op::Cmp(p, a, b) => match if inverted { opposite(p) } else { p } {
                pred::OGT | pred::OGE => vec![b],
                pred::OLT | pred::OLE => vec![a],
                _ => vec![],
            },
            _ => vec![],
        })
    }

    /// `(x, y)` when `v` is `and i1 x, y` or `select x, y, false`.
    fn and_of(&self, v: V) -> Option<(V, V)> {
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::And, x, y) if self.int_bits(self.insts[i as usize].ty) == Some(1) => Some((x, y)),
            Op::Select(x, y, f) if self.int_k(f) == Some((1, 0)) => Some((x, y)),
            _ => None,
        }
    }

    /// The inversion of `v`, made at the end of `out` where it takes instructions (`made`
    /// keeps them): of an inversion what it inverts, of a compare the opposite compare, of an
    /// `and` the `or` of the inversions, else `xor v, true`.
    fn inversion(&mut self, v: V, out: &mut Vec<u32>, made: &mut FxHashMap<V, V>) -> V {
        if let Some(w) = self.not_of(v).or_else(|| made.get(&v).copied()) {
            return w;
        }
        let op = match (self.and_of(v), v) {
            (Some((x, y)), _) => Op::Bin(Bin::Or, self.inversion(x, out, made), self.inversion(y, out, made)),
            (None, V::Inst(i)) => match self.insts[i as usize].op {
                Op::Cmp(p, a, b) => Op::Cmp(opposite(p), a, b),
                _ => Op::Bin(Bin::Xor, v, self.bool(true)),
            },
            _ => Op::Bin(Bin::Xor, v, self.bool(true)),
        };
        let w = self.make(out, self.type_of(v), op);
        made.insert(v, w);
        w
    }

    /// Per function: what a call of it does.
    pub(super) fn effects(&self) -> Vec<Effect> {
        self.funcs.iter().map(effect).collect()
    }

    /// The blocks reached from the entry.
    pub(super) fn reached(&self) -> Vec<bool> {
        let mut seen = vec![false; self.blocks.len()];
        if self.blocks.is_empty() {
            return seen;
        }
        let mut stack = vec![0usize];
        seen[0] = true;
        while let Some(b) = stack.pop() {
            for &s in successors(self.blocks[b].term).iter() {
                if !seen[s] {
                    seen[s] = true;
                    stack.push(s);
                }
            }
        }
        seen
    }

    fn dominator_tree(&self) -> Tree {
        let (order, preds, idom) = self.analyze();
        let mut children = vec![Vec::new(); self.blocks.len()];
        for &b in &order[1..] {
            children[idom[b]].push(b);
        }
        Tree {
            order,
            children,
            preds,
        }
    }

    /// Notes that `v` (an i1) is `holds` in the block being walked, and what
    /// follows from it for the values `v` was made of.
    fn learn(&self, v: V, holds: bool, facts: &mut Facts, depth: u32) {
        let V::Inst(i) = v else { return };
        if facts.bits[i as usize] != 0 {
            return;
        }
        facts.bits[i as usize] = if holds { 2 } else { 1 };
        facts.bits_undo.push(i);
        if depth == 0 {
            return;
        }
        match self.insts[i as usize].op {
            // Both terms of an `and` that holds hold; neither of an `or`
            // that does not.
            Op::Bin(Bin::And, a, b) if holds => {
                self.learn(a, true, facts, depth - 1);
                self.learn(b, true, facts, depth - 1);
            }
            Op::Bin(Bin::Or, a, b) if !holds => {
                self.learn(a, false, facts, depth - 1);
                self.learn(b, false, facts, depth - 1);
            }
            Op::Bin(Bin::Xor, a, b) => {
                let (x, k) = match (self.int_k(a), self.int_k(b)) {
                    (None, Some((1, k))) => (a, k),
                    (Some((1, k)), None) => (b, k),
                    _ => return,
                };
                self.learn(x, holds != (k != 0), facts, depth - 1);
            }
            // The opposite comparison of the same operands.
            Op::Cmp(p, a, b) => {
                let key = (opposite(p), a, b);
                if let std::collections::hash_map::Entry::Vacant(e) = facts.compares.entry(key) {
                    e.insert(!holds);
                    facts.compares_undo.push(key);
                }
            }
            _ => {}
        }
    }

    fn int_bits(&self, ty: Ty) -> Option<u32> {
        match self.types[ty.0 as usize] {
            TypeDef::Int(bits) => Some(bits),
            _ => None,
        }
    }

    /// An integer constant's width and value (the bits of that width).
    pub(crate) fn int_k(&self, v: V) -> Option<(u32, u64)> {
        let V::Const(i) = v else { return None };
        let (ty, Const::Int(x)) = &self.consts[i as usize] else {
            return None;
        };
        let bits = self.int_bits(*ty)?;
        Some((bits, *x as u64 & mask(bits)))
    }

    /// The constant `x` of the integer type `ty`, kept sign-extended as
    /// [`Module::i32`] and [`Module::bool`] keep theirs.
    fn k(&mut self, ty: Ty, bits: u32, x: u64) -> V {
        self.int_const(ty, signed(bits, x & mask(bits)))
    }

    /// `v`'s value, as [`Self::int_k`], where constants alone make it through binary operations
    /// (a shift's amount masked, as the lowering masks it).
    fn folded(&self, v: V, depth: u8) -> Option<(u32, u64)> {
        if let Some(k) = self.int_k(v) {
            return Some(k);
        }
        let (V::Inst(i), Some(depth)) = (v, depth.checked_sub(1)) else { return None };
        let Op::Bin(op, a, b) = self.insts[i as usize].op else { return None };
        let ((bits, x), (_, y)) = (self.folded(a, depth)?, self.folded(b, depth)?);
        let r = match op {
            Bin::And => x & y,
            Bin::Or => x | y,
            Bin::Xor => x ^ y,
            Bin::Add => x.wrapping_add(y),
            Bin::Sub => x.wrapping_sub(y),
            Bin::Shl if y < u64::from(bits) => x << y,
            Bin::LShr if y < u64::from(bits) => x >> y,
            _ => return None,
        };
        Some((bits, r & mask(bits)))
    }

    /// Bits of `v` guaranteed to be zero (masked to `v`'s integer width; 0 for non-integers).
    pub(crate) fn known_zero_bits(&self, v: V, depth: u8) -> u64 {
        if let Some((bits, k)) = self.int_k(v) {
            return !k & mask(bits);
        }
        if depth == 0 {
            return 0;
        }
        let V::Inst(i) = v else { return 0 };
        let Some(bits) = self.int_bits(self.insts[i as usize].ty) else {
            return 0;
        };
        let all = mask(bits);
        match &self.insts[i as usize].op {
            // A bit must be zero on every incoming edge. Empty joins have
            // not been filled yet, and the depth limit cuts off cycles.
            Op::Phi(xs) if !xs.is_empty() => {
                xs.iter().fold(all, |m, (x, _)| m & self.known_zero_bits(*x, depth - 1))
            }
            Op::Cast(Cast::ZExt, src) => {
                let Some(src_bits) = self.int_bits(self.type_of(*src)) else {
                    return 0;
                };
                ((all & !mask(src_bits)) | self.known_zero_bits(*src, depth - 1)) & all
            }
            Op::Cast(Cast::Trunc, src) => self.known_zero_bits(*src, depth - 1) & all,
            Op::Bin(Bin::And, a, b) => {
                (self.known_zero_bits(*a, depth - 1) | self.known_zero_bits(*b, depth - 1)) & all
            }
            Op::Bin(Bin::Or | Bin::Xor, a, b) => {
                (self.known_zero_bits(*a, depth - 1) & self.known_zero_bits(*b, depth - 1)) & all
            }
            Op::Bin(Bin::Shl, a, b) => match self.folded(*b, 2) {
                Some((_, k)) if k < u64::from(bits.min(64)) => {
                    let k = k as u32;
                    ((self.known_zero_bits(*a, depth - 1) << k) | mask(k)) & all
                }
                _ => 0,
            },
            Op::Bin(Bin::LShr, a, b) => match self.folded(*b, 2) {
                Some((_, k)) if k < u64::from(bits.min(64)) => {
                    let k = k as u32;
                    ((self.known_zero_bits(*a, depth - 1) >> k) | (all & !mask(bits - k))) & all
                }
                _ => 0,
            },
            Op::Bin(Bin::Mul, a, b) => {
                let tz = self.known_zero_bits(*a, depth - 1).trailing_ones()
                    + self.known_zero_bits(*b, depth - 1).trailing_ones();
                mask(tz.min(bits))
            }
            Op::Bin(Bin::Add | Bin::Sub, a, b) => {
                let tz = self
                    .known_zero_bits(*a, depth - 1)
                    .trailing_ones()
                    .min(self.known_zero_bits(*b, depth - 1).trailing_ones());
                mask(tz.min(bits))
            }
            Op::Select(_, a, b) => {
                self.known_zero_bits(*a, depth - 1) & self.known_zero_bits(*b, depth - 1)
            }
            Op::Call(f, args) => match self.funcs[*f as usize].name.as_str() {
                // One of the operands: IMax, IMin, UMax, UMin.
                "dx.op.binary.i32" | "dx.op.binary.i64"
                    if args.len() == 3 && self.int_k(args[0]).is_some_and(|(_, op)| (37..=40).contains(&op)) =>
                {
                    self.known_zero_bits(args[1], depth - 1) & self.known_zero_bits(args[2], depth - 1)
                }
                // A lane's value: waveReadLaneAt, waveReadLaneFirst.
                "dx.op.waveReadLaneAt.i32" | "dx.op.waveReadLaneFirst.i32" if args.len() >= 2 => {
                    self.known_zero_bits(args[1], depth - 1)
                }
                "dx.op.legacyF32ToF16"
                    if args.len() == 2 && self.int_k(args[0]) == Some((32, 130)) =>
                {
                    0xFFFF_0000 & all
                }
                "dx.op.tertiary.i32"
                    if args.len() == 4 && self.int_k(args[0]) == Some((32, 52)) =>
                {
                    match self.int_k(args[1]) {
                        Some((_, w)) => all & !mask((w & 31) as u32),
                        None => 0,
                    }
                }
                "dx.op.quaternary.i32"
                    if args.len() == 5 && self.int_k(args[0]) == Some((32, 53)) =>
                {
                    match (self.int_k(args[1]), self.int_k(args[2])) {
                        (Some((_, w)), Some((_, off))) => {
                            let field = mask((w & 31) as u32).wrapping_shl((off & 31) as u32) & all;
                            self.known_zero_bits(args[4], depth - 1) & !field
                        }
                        _ => 0,
                    }
                }
                _ => 0,
            },
            _ => 0,
        }
    }

    /// Low 4 bits (`v & 15`) when statically known, `None` otherwise.
    pub(crate) fn known_mod16(&self, v: V, depth: u8) -> Option<u32> {
        if let Some((_, k)) = self.int_k(v) {
            return Some((k & 15) as u32);
        }
        if self.known_zero_bits(v, depth) & 15 == 15 {
            return Some(0);
        }
        if depth == 0 {
            return None;
        }
        let V::Inst(i) = v else { return None };
        match self.insts[i as usize].op {
            Op::Bin(Bin::Add, a, b) => {
                Some((self.known_mod16(a, depth - 1)? + self.known_mod16(b, depth - 1)?) & 15)
            }
            Op::Bin(Bin::Sub, a, b) => {
                Some(self.known_mod16(a, depth - 1)?.wrapping_sub(self.known_mod16(b, depth - 1)?) & 15)
            }
            Op::Bin(Bin::Or, a, b) => {
                if self.known_zero_bits(a, depth - 1) & 15 == 15 {
                    self.known_mod16(b, depth - 1)
                } else if self.known_zero_bits(b, depth - 1) & 15 == 15 {
                    self.known_mod16(a, depth - 1)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// A pair of all-ones v_mbcnt instructions counts the lanes before x
    /// in the two halves of a wave. For unsigned x, min(x, k) plus
    /// (x < k ? 0 : x - k) is x. Match the actual operands so a guard or a
    /// different accumulator on either instruction prevents the fold.
    fn joined_count(&self, low: V, high: V) -> Option<V> {
        let (V::Inst(l), V::Inst(h)) = (low, high) else { return None };
        let Op::Select(V::Inst(test), zero, V::Inst(diff)) = self.insts[h as usize].op else { return None };
        let Op::Cmp(pred::IULT, x, k) = self.insts[test as usize].op else { return None };
        let Op::Bin(Bin::Sub, a, b) = self.insts[diff as usize].op else { return None };
        if a != x || b != k || self.int_value(zero) != Some(0) {
            return None;
        }
        let Op::Call(f, args) = &self.insts[l as usize].op else { return None };
        if let &[op, u, v] = args.as_slice()
            && ((u == x && v == k) || (u == k && v == x))
            && self.int_value(op) == Some(40)
            && self.funcs[*f as usize].name == "dx.op.binary.i32"
        {
            return Some(x);
        }
        None
    }

    /// Mesh shaders extract the wave index from MergedWaveInfo, shift it
    /// back above the lane index and add the two. Recover the low ten bits
    /// of the same source directly, without assuming a maximum group size.
    fn joined_thread(&self, low: V, high: V) -> Option<V> {
        let (V::Inst(l), V::Inst(h)) = (low, high) else { return None };
        let Op::Bin(Bin::Shl, V::Inst(field), shift) = self.insts[h as usize].op else { return None };
        let Op::Bin(Bin::Add, a, b) = self.insts[l as usize].op else { return None };
        let V::Inst(lane) = self.joined_count(a, b).or_else(|| self.joined_count(b, a))? else { return None };
        let Op::Bin(Bin::And, x @ V::Inst(thread), mask) = self.insts[lane as usize].op else { return None };
        let Op::Call(id, _) = self.insts[thread as usize].op else { return None };
        if self.funcs[id as usize].name != "dx.op.flattenedThreadIdInGroup.i32" {
            return None;
        }
        if self.int_value(mask) != Some(63) || self.int_value(shift) != Some(6) {
            return None;
        }
        let Op::Call(f, args) = &self.insts[field as usize].op else { return None };
        let &[op, width, offset, V::Inst(pack)] = args.as_slice() else { return None };
        let Op::Bin(Bin::Shl, V::Inst(wave), left) = self.insts[pack as usize].op else { return None };
        let Op::Bin(Bin::LShr, source, right) = self.insts[wave as usize].op else { return None };
        (source == x && shift == right && left == offset && self.int_value(offset) == Some(24)
            && self.int_value(width) == Some(4) && self.int_value(op) == Some(52)
            && self.funcs[*f as usize].name == "dx.op.tertiary.i32").then_some(x)
    }

    /// The value instruction `i` is known to have without it, if any: a
    /// constant or an earlier value. May instead give `i` simpler operands
    /// (`changed` says so).
    fn simplify(&mut self, i: u32, changed: &mut bool) -> Option<V> {
        let ty = self.insts[i as usize].ty;
        match self.insts[i as usize].op {
            Op::Bin(op, a, b) => {
                // Floats: `x + 0.0`, `x * 1.0` and the like are not `x` for
                // every `x` (a negative zero, a signalling NaN).
                let bits = self.int_bits(ty)?;
                let (ka, kb) = (self.int_k(a).map(|k| k.1), self.int_k(b).map(|k| k.1));
                if matches!(op, Bin::Add) && bits == 32 {
                    if let Some(x) = self.joined_thread(a, b).or_else(|| self.joined_thread(b, a)) {
                        let mask = self.i32(1023);
                        self.insts[i as usize].op = Op::Bin(Bin::And, x, mask);
                        *changed = true;
                        return None;
                    }
                }
                let all = mask(bits);
                if let (Some(x), Some(y)) = (ka, kb) {
                    // A shift by the width or more and a division by zero
                    // have no defined result: left as they are.
                    let amount = u32::try_from(y).ok().filter(|&y| y < bits);
                    let r = match op {
                        Bin::Add => x.wrapping_add(y),
                        Bin::Sub => x.wrapping_sub(y),
                        Bin::Mul => x.wrapping_mul(y),
                        Bin::And => x & y,
                        Bin::Or => x | y,
                        Bin::Xor => x ^ y,
                        Bin::Shl => x << amount?,
                        Bin::LShr => x >> amount?,
                        Bin::AShr => (signed(bits, x) >> amount?) as u64,
                        Bin::UDiv if y != 0 => x / y,
                        Bin::URem if y != 0 => x % y,
                        _ => return None,
                    };
                    return Some(self.k(ty, bits, r));
                }
                match (op, ka, kb) {
                    (
                        Bin::Add | Bin::Sub | Bin::Or | Bin::Xor | Bin::Shl | Bin::LShr | Bin::AShr,
                        _,
                        Some(0),
                    ) => return Some(a),
                    (Bin::Add | Bin::Or | Bin::Xor, Some(0), _) => return Some(b),
                    (Bin::Mul | Bin::UDiv, _, Some(1)) => return Some(a),
                    (Bin::Mul, Some(1), _) => return Some(b),
                    (Bin::Mul | Bin::And, _, Some(0)) => return Some(b),
                    (Bin::Mul | Bin::And, Some(0), _) => return Some(a),
                    (Bin::And, _, Some(m)) if m == all => return Some(a),
                    (Bin::And, Some(m), _) if m == all => return Some(b),
                    (Bin::Or, _, Some(m)) if m == all => return Some(b),
                    (Bin::Or, Some(m), _) if m == all => return Some(a),
                    (Bin::And | Bin::Or, _, _) if a == b => return Some(a),
                    (Bin::Sub | Bin::Xor, _, _) if a == b => return Some(self.k(ty, bits, 0)),
                    _ => {}
                }
                // Constant reassociation and redundant shift/mask elimination.
                match op {
                    Bin::Add | Bin::And | Bin::Or | Bin::Xor => {
                        let (other, k2) = match (ka, kb) {
                            (None, Some(k2)) => (a, k2),
                            (Some(k2), None) => (b, k2),
                            _ => return None,
                        };
                        if op == Bin::And {
                            let depth = if k2 == 3 && super::super::by_hash::current_lowering().skinning { 9 } else { 6 };
                            let kz = self.known_zero_bits(other, depth);
                            if (kz | k2) & all == all {
                                return Some(other);
                            }
                            if kz & k2 == k2 {
                                return Some(self.k(ty, bits, 0));
                            }
                        }
                        let V::Inst(j) = other else { return None };
                        match self.insts[j as usize].op {
                            Op::Bin(inner_op, ia, ib) if inner_op == op => {
                                let (x, k1) = match (self.int_k(ia), self.int_k(ib)) {
                                    (None, Some((_, k1))) => (ia, k1),
                                    (Some((_, k1)), None) => (ib, k1),
                                    _ => return None,
                                };
                                let combined = match op {
                                    Bin::Add => k1.wrapping_add(k2) & all,
                                    Bin::And => k1 & k2,
                                    Bin::Or => k1 | k2,
                                    Bin::Xor => k1 ^ k2,
                                    _ => unreachable!(),
                                };
                                match (op, combined) {
                                    (Bin::Add | Bin::Or | Bin::Xor, 0) => return Some(x),
                                    (Bin::And, 0) => return Some(self.k(ty, bits, 0)),
                                    (Bin::And, m) if m == all => return Some(x),
                                    (Bin::Or, m) if m == all => return Some(self.k(ty, bits, all)),
                                    _ => {}
                                }
                                let ck = self.k(ty, bits, combined);
                                self.insts[i as usize].op = Op::Bin(op, x, ck);
                                *changed = true;
                                None
                            }
                            Op::Bin(Bin::Or, oa, ob) if op == Bin::And => {
                                let keep = if self.known_zero_bits(ob, 6) & k2 == k2 {
                                    Some(oa)
                                } else if self.known_zero_bits(oa, 6) & k2 == k2 {
                                    Some(ob)
                                } else {
                                    None
                                };
                                if let Some(x) = keep {
                                    let ck = if ka.is_some() { a } else { b };
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, ck);
                                    *changed = true;
                                    return self.simplify(i, changed);
                                }
                                None
                            }
                            _ => None,
                        }
                    }
                    Bin::Sub => {
                        let Some(k2) = kb else { return None };
                        let V::Inst(j) = a else { return None };
                        let Op::Bin(Bin::Add, ia, ib) = self.insts[j as usize].op else {
                            return None;
                        };
                        let (x, k1) = match (self.int_k(ia), self.int_k(ib)) {
                            (None, Some((_, k1))) => (ia, k1),
                            (Some((_, k1)), None) => (ib, k1),
                            _ => return None,
                        };
                        let diff = k1.wrapping_sub(k2) & all;
                        if diff == 0 {
                            return Some(x);
                        }
                        let ck = self.k(ty, bits, diff);
                        self.insts[i as usize].op = Op::Bin(Bin::Add, x, ck);
                        *changed = true;
                        self.simplify(i, changed)
                    }
                    Bin::Shl | Bin::LShr => {
                        let Some(k2) = kb else { return None };
                        if k2 >= u64::from(bits.min(64)) {
                            return None;
                        }
                        let V::Inst(j) = a else { return None };
                        match self.insts[j as usize].op {
                            Op::Bin(inner_op, x, shift_v) if inner_op == op => {
                                let Some((_, k1)) = self.int_k(shift_v) else {
                                    return None;
                                };
                                if k1 >= u64::from(bits) {
                                    return None;
                                }
                                let sum = k1 + k2;
                                if sum < u64::from(bits) {
                                    let ck = self.k(ty, bits, sum);
                                    self.insts[i as usize].op = Op::Bin(op, x, ck);
                                    *changed = true;
                                    None
                                } else {
                                    Some(self.k(ty, bits, 0))
                                }
                            }
                            Op::Bin(Bin::And, ia, ib) if op == Bin::Shl => {
                                let (x, m) = match (self.int_k(ia), self.int_k(ib)) {
                                    (None, Some((_, m))) => (ia, m),
                                    (Some((_, m)), None) => (ib, m),
                                    _ => return None,
                                };
                                let low = mask(bits - k2 as u32);
                                if m & low == low {
                                    self.insts[i as usize].op = Op::Bin(Bin::Shl, x, b);
                                    *changed = true;
                                }
                                None
                            }
                            Op::Bin(Bin::Or, oa, ob) if op == Bin::LShr => {
                                let hi = all & !mask(k2 as u32);
                                let keep = if self.known_zero_bits(oa, 6) & hi == hi {
                                    Some(ob)
                                } else if self.known_zero_bits(ob, 6) & hi == hi {
                                    Some(oa)
                                } else {
                                    None
                                };
                                if let Some(x) = keep {
                                    self.insts[i as usize].op = Op::Bin(Bin::LShr, x, b);
                                    *changed = true;
                                    return self.simplify(i, changed);
                                }
                                None
                            }
                            Op::Bin(Bin::Shl, x, shift_v) if op == Bin::LShr => {
                                if self.int_k(shift_v).is_some_and(|(_, k1)| k1 == k2) {
                                    let cm = self.k(ty, bits, all >> (k2 as u32));
                                    self.insts[i as usize].op = Op::Bin(Bin::And, x, cm);
                                    *changed = true;
                                    return self.simplify(i, changed);
                                }
                                None
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                }
            }
            Op::Cmp(p, a, b) if p <= pred::TRUE => {
                // Two float constants compare one way (`v_mul_legacy` asks
                // whether its constant factor is zero).
                let (V::Const(x), V::Const(y)) = (a, b) else {
                    return None;
                };
                if self.types[self.consts[x as usize].0 .0 as usize] != TypeDef::Float {
                    return None;
                }
                let (Const::Float(x), Const::Float(y)) =
                    (&self.consts[x as usize].1, &self.consts[y as usize].1)
                else {
                    return None;
                };
                let (x, y) = (f32::from_bits(*x), f32::from_bits(*y));
                let unordered = x.is_nan() || y.is_nan();
                // Bits 0-2 of a predicate: equal, greater, less; bit 3:
                // or unordered.
                let holds = if unordered {
                    p & 8 != 0
                } else {
                    (p & 1 != 0 && x == y) || (p & 2 != 0 && x > y) || (p & 4 != 0 && x < y)
                };
                Some(self.bool(holds))
            }
            Op::Cmp(p, a, b) => {
                if !(pred::EQ..=pred::SLE).contains(&p) {
                    return None;
                }
                let holds = |x: u64, y: u64, bits: u32| {
                    let (sx, sy) = (signed(bits, x), signed(bits, y));
                    match p {
                        pred::EQ => x == y,
                        pred::NE => x != y,
                        pred::IUGT => x > y,
                        pred::IUGE => x >= y,
                        pred::IULT => x < y,
                        pred::IULE => x <= y,
                        pred::SGT => sx > sy,
                        pred::SGE => sx >= sy,
                        pred::SLT => sx < sy,
                        _ => sx <= sy,
                    }
                };
                if let (Some((bits, x)), Some((_, y))) = (self.int_k(a), self.int_k(b)) {
                    return Some(self.bool(holds(x, y, bits)));
                }
                if a == b {
                    return Some(self.bool(holds(0, 0, 32)));
                }
                // A bit widened and tested again is the bit.
                if p == pred::NE
                    && self.int_k(b).is_some_and(|k| k.1 == 0)
                    && let V::Inst(z) = a
                    && let Op::Cast(Cast::ZExt, x) = self.insts[z as usize].op
                    && self.type_of(x) == ty
                {
                    return Some(x);
                }
                None
            }
            Op::Select(mut c, mut t, mut f) => {
                if let Some((_, k)) = self.int_k(c) {
                    return Some(if k != 0 { t } else { f });
                }
                let mut inner = false;
                if let V::Inst(x) = c
                    && let Op::Bin(Bin::Xor, a, b) = self.insts[x as usize].op
                    && self.int_bits(self.insts[x as usize].ty) == Some(1)
                {
                    let flipped = match (self.int_k(a), self.int_k(b)) {
                        (None, Some((1, 1))) => Some(a),
                        (Some((1, 1)), None) => Some(b),
                        _ => None,
                    };
                    if let Some(c2) = flipped {
                        c = c2;
                        std::mem::swap(&mut t, &mut f);
                        inner = true;
                    }
                }
                // Under the same condition an inner select is one of its
                // operands (two guarded writes of one register in a row).
                while let V::Inst(x) = t
                    && let Op::Select(c2, t2, _) = self.insts[x as usize].op
                    && c2 == c
                {
                    (t, inner) = (t2, true);
                }
                while let V::Inst(x) = f
                    && let Op::Select(c2, _, f2) = self.insts[x as usize].op
                    && c2 == c
                {
                    (f, inner) = (f2, true);
                }
                if t == f {
                    return Some(t);
                }
                if self.int_bits(ty) == Some(1) {
                    match (self.int_k(t).map(|k| k.1), self.int_k(f).map(|k| k.1)) {
                        (Some(1), Some(0)) => return Some(c),
                        // (no `xor`, `or` or `and` of the condition where one arm
                        // alone is a constant: left out when the title drew bright
                        // squares on an AMD card, whose cause was a branch on the
                        // `xor` this made, `Self::not_of`)
                        _ => {}
                    }
                }
                if inner {
                    self.insts[i as usize].op = Op::Select(c, t, f);
                    *changed = true;
                }
                None
            }
            Op::Cast(op, x) => {
                let from = self.type_of(x);
                let through = match x {
                    V::Inst(y) => match self.insts[y as usize].op {
                        Op::Cast(op2, z) => Some((op2, z)),
                        _ => None,
                    },
                    _ => None,
                };
                match op {
                    Cast::Bitcast => {
                        if from == ty {
                            return Some(x);
                        }
                        // There and back: the bits are the same.
                        if let Some((Cast::Bitcast, z)) = through
                            && self.type_of(z) == ty
                        {
                            return Some(z);
                        }
                        let V::Const(c) = x else { return None };
                        let to_float = matches!(self.types[ty.0 as usize], TypeDef::Float);
                        let to_half = matches!(self.types[ty.0 as usize], TypeDef::Half);
                        match self.consts[c as usize].1 {
                            Const::Int(bits) if to_float && self.int_bits(from) == Some(32) => {
                                Some(self.f32(bits as u32))
                            }
                            Const::Int(bits) if to_half && self.int_bits(from) == Some(16) => {
                                Some(self.f16(bits as u16))
                            }
                            Const::Float(bits) if self.int_bits(ty) == Some(32) => {
                                Some(self.int_const(ty, i64::from(bits as i32)))
                            }
                            _ => None,
                        }
                    }
                    Cast::ZExt | Cast::SExt | Cast::Trunc => {
                        let to = self.int_bits(ty)?;
                        if let Some((bits, k)) = self.int_k(x) {
                            let k = if op == Cast::SExt {
                                signed(bits, k) as u64
                            } else {
                                k
                            };
                            return Some(self.k(ty, to, k));
                        }
                        if op == Cast::Trunc {
                            // Widened and narrowed again.
                            if let Some((Cast::ZExt | Cast::SExt, z)) = through
                                && self.type_of(z) == ty
                            {
                                return Some(z);
                            }
                            if let V::Inst(j) = x {
                                let dst_mask = mask(to);
                                let inner = match self.insts[j as usize].op {
                                    Op::Bin(Bin::And, ia, ib) => {
                                        match (self.int_k(ia), self.int_k(ib)) {
                                            (None, Some((_, m))) if m & dst_mask == dst_mask => {
                                                Some(ia)
                                            }
                                            (Some((_, m)), None) if m & dst_mask == dst_mask => {
                                                Some(ib)
                                            }
                                            _ => None,
                                        }
                                    }
                                    Op::Bin(Bin::Or, ia, ib) => {
                                        if self.known_zero_bits(ib, 6) & dst_mask == dst_mask {
                                            Some(ia)
                                        } else if self.known_zero_bits(ia, 6) & dst_mask == dst_mask
                                        {
                                            Some(ib)
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                };
                                if let Some(src) = inner {
                                    self.insts[i as usize].op = Op::Cast(Cast::Trunc, src);
                                    *changed = true;
                                    return self.simplify(i, changed);
                                }
                            }
                        }
                        None
                    }
                    _ => None,
                }
            }
            Op::Call(f, ref args) if args.len() == 2 => {
                let (op_v, a) = (args[0], args[1]);
                if self.funcs[f as usize].name == "dx.op.legacyF16ToF32"
                    && let Some((32, 131)) = self.int_k(op_v)
                {
                    if let Some((32, x)) = self.int_k(a) {
                        let bits = f16_to_f32_bits(x as u16);
                        return Some(self.f32(bits));
                    }
                    if let V::Inst(j) = a
                        && let Op::Bin(Bin::And, ia, ib) = self.insts[j as usize].op
                    {
                        let inner = match (self.int_k(ia), self.int_k(ib)) {
                            (None, Some((_, m))) if m & 0xFFFF == 0xFFFF => Some(ia),
                            (Some((_, m)), None) if m & 0xFFFF == 0xFFFF => Some(ib),
                            _ => None,
                        };
                        if let Some(x) = inner {
                            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                                args[1] = x;
                            }
                            *changed = true;
                            return self.simplify(i, changed);
                        }
                    }
                }
                None
            }
            Op::Call(f, ref args) if args.len() == 3 => {
                let (op_v, a, b) = (args[0], args[1], args[2]);
                if self.funcs[f as usize].name == "dx.op.binary.i32"
                    && let Some((32, op_code @ 37..=40)) = self.int_k(op_v)
                {
                    if a == b {
                        return Some(a);
                    }
                    if let (Some((32, x)), Some((32, y))) = (self.int_k(a), self.int_k(b)) {
                        let (ux, uy) = (x as u32, y as u32);
                        let r = match op_code {
                            37 => (ux as i32).max(uy as i32) as u32,
                            38 => (ux as i32).min(uy as i32) as u32,
                            39 => ux.max(uy),
                            _ => ux.min(uy),
                        };
                        return Some(self.k(ty, 32, u64::from(r)));
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// What kind of instruction `i` is for merging.
    fn class(&self, effects: &[Effect], i: u32) -> Effect {
        match &self.insts[i as usize].op {
            Op::Bin(..)
            | Op::Cast(..)
            | Op::Cmp(..)
            | Op::Select(..)
            | Op::Extract(..)
            | Op::Gep(..) => Effect::Pure,
            Op::Load(p) => {
                // A constant table reads the same whatever is stored.
                let base = match *p {
                    V::Inst(g) => match &self.insts[g as usize].op {
                        Op::Gep(_, base, _) => *base,
                        _ => *p,
                    },
                    _ => *p,
                };
                match base {
                    V::Global(g) if self.globals[g as usize].init.is_some() => Effect::Pure,
                    _ => Effect::Reads,
                }
            }
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Alloca(..) => Effect::Writes,
            Op::Phi(_) => Effect::Lanes,
            Op::Call(f, _) => effects[*f as usize],
        }
    }

    /// Whether `i` makes each lane's result of that lane's operands alone,
    /// without an effect whatever they are: arithmetic, but no division (by
    /// the zero only a lane nothing reads has), no derivative (of the lanes
    /// beside this one) and no handle (whose index every lane agrees on).
    fn own_lane(&self, effects: &[Effect], i: u32) -> bool {
        const OWN: [&str; 9] = [
            "unary.",
            "unaryBits.",
            "binary.",
            "tertiary.",
            "legacyF16ToF32",
            "legacyF32ToF16",
            "isSpecialFloat.",
            "makeDouble.",
            "splitDouble.",
        ];
        match &self.insts[i as usize].op {
            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => false,
            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) => true,
            Op::Call(f, args) => {
                let name = self.funcs[*f as usize].name.strip_prefix("dx.op.").unwrap_or("");
                // DerivCoarseX to DerivFineY
                let derivative = args.first().and_then(|&a| self.int_value(a)).is_some_and(|o| (83..=86).contains(&o));
                effects[*f as usize] == Effect::Pure && OWN.iter().any(|o| name.starts_with(o)) && !derivative
            }
            _ => false,
        }
    }

    /// [`GUARDS`]: from the last block and instruction, so that what reads a
    /// value comes before the value. True if an operand changed.
    fn read_through(&mut self) -> bool {
        fn note(read: &mut [Read], v: V, r: Read) {
            if let V::Inst(i) = v {
                read[i as usize] = read[i as usize].also(r);
            }
        }
        let effects = self.effects();
        let (order, ..) = self.analyze();
        let mut read = vec![Read::Nowhere; self.insts.len()];
        for &b in &order {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| note(&mut read, v, Read::Anywhere));
            }
            if let Some(Term::CondBr(c, ..)) = self.blocks[b].term {
                note(&mut read, c, Read::Anywhere);
            }
        }
        let mut changed = false;
        for &b in order.iter().rev() {
            for k in (0..self.blocks[b].body.len()).rev() {
                let i = self.blocks[b].body[k] as usize;
                let r = match read[i] {
                    _ if !self.own_lane(&effects, i as u32) => Read::Anywhere,
                    Read::Nowhere => continue,
                    r => r,
                };
                if matches!(r, Read::Where(_) | Read::WhereNot(_)) {
                    // What a select on the condition gives its lanes.
                    let given = |insts: &[Inst], v: V| match v {
                        V::Inst(s) => match (r, &insts[s as usize].op) {
                            (Read::Where(g), &Op::Select(c, t, _)) if c == g => Some(t),
                            (Read::WhereNot(g), &Op::Select(c, _, f)) if c == g => Some(f),
                            _ => None,
                        },
                        _ => None,
                    };
                    let mut any = false;
                    for_each_operand(&self.insts[i].op, |v| any |= given(&self.insts, v).is_some());
                    if any {
                        let mut op = self.insts[i].op.clone();
                        map_operands(&mut op, |v| given(&self.insts, v).unwrap_or(v));
                        self.insts[i].op = op;
                        changed = true;
                    }
                }
                match self.insts[i].op {
                    // Each arm of a select is read only where its condition holds (or does not).
                    Op::Select(c, t, f) => {
                        note(&mut read, c, r);
                        note(&mut read, t, Read::Where(c));
                        note(&mut read, f, Read::WhereNot(c));
                    }
                    ref op => for_each_operand(op, |v| note(&mut read, v, r)),
                }
            }
        }
        changed
    }

    /// Whether the program holds a store to a buffer or an atomic (texture
    /// stores change no buffer).
    fn stores_to_buffers(&self) -> bool {
        let is_store: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| {
                let name = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
                name.starts_with("bufferStore")
                    || name.starts_with("rawBufferStore")
                    || name.starts_with("atomic")
            })
            .collect();
        if !is_store.iter().any(|&s| s) {
            return false;
        }
        self.blocks.iter().flat_map(|blk| &blk.body).any(|&i| {
            matches!(self.insts[i as usize].op, Op::Call(f, _) if is_store[f as usize])
        })
    }

    fn fixed_funcs(&self) -> FixedFuncs {
        let mut buf_load = Vec::with_capacity(self.funcs.len());
        let mut annotate = None;
        let mut binding = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let name = f.name.as_str();
            let short = name.strip_prefix("dx.op.").unwrap_or(name);
            buf_load.push(short.starts_with("rawBufferLoad") || short.starts_with("bufferLoad"));
            if name == "dx.op.annotateHandle" {
                annotate = Some(idx as u32);
            } else if name == "dx.op.createHandleFromBinding" {
                binding = Some(idx as u32);
            }
        }
        FixedFuncs { buf_load, annotate, binding }
    }

    /// [`FIXED`]: whether `i` reads a buffer the program cannot change:
    /// any buffer read where the program stores to none (`every`), else a
    /// read of one of the host's own tables, which no view of the title's
    /// lies in.
    fn fixed_read(&self, i: u32, every: bool, ff: &FixedFuncs) -> bool {
        let call = |v: V, expected_fn: Option<u32>| -> Option<&[V]> {
            let target = expected_fn?;
            let V::Inst(a) = v else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then_some(&args[..])
        };
        let Op::Call(f, args) = &self.insts[i as usize].op else {
            return false;
        };
        if !ff.buf_load[*f as usize] {
            return false;
        }
        if every {
            return true;
        }
        // The handle's binding: (first, last, space, class), class 0 an SRV.
        let binding = || -> Option<bool> {
            let annotated = call(*args.get(1)?, ff.annotate)?;
            let made = call(*annotated.get(1)?, ff.binding)?;
            let V::Const(bind) = *made.get(1)? else {
                return None;
            };
            let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                return None;
            };
            let field = |n: usize| match self.consts[*fields.get(n)? as usize].1 {
                Const::Int(x) => Some(x as u64 & 0xffff_ffff),
                _ => None,
            };
            let tables = [SLOT_TABLES, SLOT_SHIFTS, SLOT_STRIDES, super::super::shader::SLOT_MEMORY].map(u64::from);
            Some(tables.contains(&field(0)?) && field(2)? == u64::from(ROOT_CBV_SPACE) && field(3)? == 0)
        };
        binding().unwrap_or(false)
    }

    /// [`FOLD`], [`REUSE`], [`FACTS`], [`LOADS`] and [`FIXED`]: one walk over the
    /// dominator tree. Returns whether anything changed.
    fn merge(&mut self, passes: u32, tree: &Tree) -> bool {
        let effects = self.effects();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let binary_i32 = self.func_ids.get("dx.op.binary.i32").copied();
        let mut repl: Vec<Option<V>> = vec![None; self.insts.len()];
        let mut changed = false;
        // Joins of one value: until none is left (one gone can leave
        // another with one value).
        if passes & FOLD != 0 {
            let mut again = true;
            while again {
                again = false;
                for &b in &tree.order {
                    for &p in &self.blocks[b].phis {
                        if repl[p as usize].is_some() {
                            continue;
                        }
                        let Op::Phi(incoming) = &self.insts[p as usize].op else {
                            continue;
                        };
                        let mut one = None;
                        let mut same = true;
                        for &(v, _) in incoming {
                            let v = resolve(&repl, v);
                            if v == V::Inst(p) {
                                continue;
                            }
                            match one {
                                None => one = Some(v),
                                Some(o) if o == v => {}
                                Some(_) => same = false,
                            }
                        }
                        if let (true, Some(v)) = (same, one) {
                            repl[p as usize] = Some(v);
                            again = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        // The values every path to the block being walked has computed
        // (those of the blocks above it in the tree, and its own so far).
        let mut known = InstSet::default();
        let mut known_undo: Vec<(u64, u32)> = Vec::new();
        // The reads of the block being walked since its last store.
        let mut read = InstSet::default();
        let mut facts = Facts::new(self.insts.len());
        let mut joins: FxHashMap<Vec<(usize, V)>, V> = FxHashMap::default();
        let (yes, no) = (self.bool(true), self.bool(false));
        enum Step {
            Enter(usize),
            Leave(usize, usize, usize),
        }
        let mut steps = vec![Step::Enter(0)];
        while let Some(step) = steps.pop() {
            let b = match step {
                Step::Enter(b) => b,
                Step::Leave(known_mark, bits_mark, cmp_mark) => {
                    for (hash, idx) in known_undo.drain(known_mark..) {
                        known.remove(hash, idx);
                    }
                    for idx in facts.bits_undo.drain(bits_mark..) {
                        facts.bits[idx as usize] = 0;
                    }
                    for k in facts.compares_undo.drain(cmp_mark..) {
                        facts.compares.remove(&k);
                    }
                    continue;
                }
            };
            let known_mark = known_undo.len();
            let bits_mark = facts.bits_undo.len();
            let cmp_mark = facts.compares_undo.len();
            // Reached from one block alone, by one side of its branch: the
            // condition is that side's, here and in every block below.
            if passes & FACTS != 0
                && let [p] = tree.preds[b][..]
                && let Some(Term::CondBr(c, t, f)) = self.blocks[p].term
                && t != f
            {
                self.learn(resolve(&repl, c), b == t, &mut facts, 8);
            }
            let has_bits = !facts.bits_undo.is_empty();
            let known_bit = |facts_bits: &[u8], v: V| match v {
                V::Inst(idx) => match facts_bits[idx as usize] {
                    2 => yes,
                    1 => no,
                    _ => v,
                },
                _ => v,
            };
            read.clear();
            // Two joins of the same values from the same blocks are one.
            if passes & REUSE != 0 && self.blocks[b].phis.len() > 1 {
                joins.clear();
                for &p in &self.blocks[b].phis {
                    if repl[p as usize].is_some() {
                        continue;
                    }
                    let ty = self.insts[p as usize].ty;
                    let Op::Phi(incoming) = &self.insts[p as usize].op else {
                        continue;
                    };
                    let mut key: Vec<(usize, V)> = Vec::with_capacity(incoming.len() + 1);
                    for &(v, from) in incoming {
                        key.push((from, resolve(&repl, v)));
                    }
                    key.sort_unstable();
                    // The type too: an undefined value of one type is not
                    // that of another.
                    key.push((ty.0 as usize, V::Global(u32::MAX)));
                    match joins.get(&key) {
                        Some(&first) => {
                            repl[p as usize] = Some(first);
                            changed = true;
                        }
                        None => {
                            joins.insert(key, V::Inst(p));
                        }
                    }
                }
            }
            let body = std::mem::take(&mut self.blocks[b].body);
            let mut kept = Vec::with_capacity(body.len());
            for i in body {
                map_operands(&mut self.insts[i as usize].op, |v| {
                    let v = resolve(&repl, v);
                    if !has_bits {
                        return v;
                    }
                    let bit = known_bit(&facts.bits, v);
                    changed |= bit != v;
                    bit
                });
                if !facts.compares.is_empty()
                    && let Op::Cmp(p, x, y) = self.insts[i as usize].op
                    && let Some(&holds) = facts.compares.get(&(p, x, y))
                {
                    repl[i as usize] = Some(if holds { yes } else { no });
                    changed = true;
                    continue;
                }
                if passes & FOLD != 0
                    && let Some(v) = self.simplify(i, &mut changed)
                {
                    repl[i as usize] = Some(v);
                    changed = true;
                    continue;
                }
                let class = self.class(&effects, i);
                let unchanging = match class {
                    Effect::Pure => passes & REUSE != 0,
                    Effect::Reads => fixed
                        .as_ref()
                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff)),
                    _ => false,
                };
                if unchanging {
                    let ctx = KeyCtx {
                        insts: &self.insts,
                        types: &self.types,
                        consts: &self.consts,
                        binary_i32,
                    };
                    match known.get_or_insert(ctx, i) {
                        Lookup::Hit(first) => {
                            repl[i as usize] = Some(first);
                            changed = true;
                            continue;
                        }
                        Lookup::Inserted(hash) => known_undo.push((hash, i)),
                        Lookup::Unkeyable => {}
                    }
                }
                // Reads of memory, and wave operations (the same lanes run
                // the whole block): the block's own earlier one.
                if passes & LOADS != 0
                    && matches!(class, Effect::Reads | Effect::Lanes)
                    && let Lookup::Hit(first) = read.get_or_insert(
                        KeyCtx {
                            insts: &self.insts,
                            types: &self.types,
                            consts: &self.consts,
                            binary_i32,
                        },
                        i,
                    )
                {
                    repl[i as usize] = Some(first);
                    changed = true;
                    continue;
                }
                if class == Effect::Writes {
                    read.clear();
                }
                kept.push(i);
            }
            self.blocks[b].body = kept;
            if let Some(Term::CondBr(c, t, f)) = self.blocks[b].term {
                let c = resolve(&repl, c);
                let c = if has_bits { known_bit(&facts.bits, c) } else { c };
                self.blocks[b].term = Some(Term::CondBr(c, t, f));
            }
            steps.push(Step::Leave(known_mark, bits_mark, cmp_mark));
            for &c in tree.children[b].iter().rev() {
                steps.push(Step::Enter(c));
            }
        }
        if !changed {
            return false;
        }
        // Joins can read values from blocks walked after them (loop back-edges);
        // body operands and branch conditions were already resolved in dominator order.
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for &b in &tree.order {
            let blk = &mut blocks[b];
            blk.phis.retain(|&p| repl[p as usize].is_none());
            for &p in &blk.phis {
                map_operands(&mut insts[p as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// [`FOLD`]: a branch on a constant goes one way. The side not taken
    /// loses the branching block's values at its joins, and so do the joins
    /// of blocks that nothing reaches any more. Returns whether a branch
    /// changed.
    fn prune(&mut self) -> bool {
        let mut changed = false;
        for b in 0..self.blocks.len() {
            let Some(Term::CondBr(c, t, f)) = self.blocks[b].term else {
                continue;
            };
            // Both sides one block: two edges into it, left as they are.
            if t == f {
                continue;
            }
            let Some((_, k)) = self.int_k(c) else {
                continue;
            };
            let (taken, not) = if k != 0 { (t, f) } else { (f, t) };
            self.blocks[b].term = Some(Term::Br(taken));
            changed = true;
            for n in 0..self.blocks[not].phis.len() {
                let p = self.blocks[not].phis[n];
                if let Op::Phi(incoming) = &mut self.insts[p as usize].op {
                    incoming.retain(|&(_, from)| from != b);
                }
            }
        }
        if !changed {
            return false;
        }
        let reached = self.reached();
        let (blocks, insts) = (&self.blocks, &mut self.insts);
        for (_, blk) in blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &p in &blk.phis {
                if let Op::Phi(incoming) = &mut insts[p as usize].op {
                    incoming.retain(|&(_, from)| reached[from]);
                }
            }
        }
        true
    }

    /// Whether instruction `i` must stay whatever reads it.
    fn has_effect(&self, effects: &[Effect], i: u32) -> bool {
        match &self.insts[i as usize].op {
            Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
            Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
            _ => false,
        }
    }

    /// [`DEAD`]: keeps the instructions with an effect, the branch
    /// conditions, and what they read, transitively; the rest leave their
    /// blocks. Blocks no branch reaches are emptied (they are not written).
    fn drop_dead(&mut self) {
        let effects = self.effects();
        let reached = self.reached();
        let mut live = vec![false; self.insts.len()];
        let mut work: Vec<u32> = Vec::new();
        let mark = |live: &mut [bool], work: &mut Vec<u32>, v: V| {
            if let V::Inst(i) = v
                && !live[i as usize]
            {
                live[i as usize] = true;
                work.push(i);
            }
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if self.has_effect(&effects, i) {
                    mark(&mut live, &mut work, V::Inst(i));
                }
            }
            if let Some(Term::CondBr(c, ..)) = blk.term {
                mark(&mut live, &mut work, c);
            }
        }
        while let Some(i) = work.pop() {
            for_each_operand(&self.insts[i as usize].op, |v| {
                mark(&mut live, &mut work, v)
            });
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if reached[b] {
                blk.body.retain(|&i| live[i as usize]);
                blk.phis.retain(|&i| live[i as usize]);
            } else {
                blk.body.clear();
                blk.phis.clear();
            }
        }
        self.drop_unused_functions();
        self.drop_unused_tables();
    }

    /// Registers are dwords. A chain of selects and joins between float writes
    /// and float reads can carry the same bits as floats throughout. No arithmetic
    /// moves across a select, even for signed zero or a NaN payload.
    fn float_joins(&mut self) -> bool {
        let (Some(int), Some(float)) = (self.ty_i32, self.ty_f32) else { return false };
        // Called after drop_dead, so every remaining operand counts. Connect the
        // joins in both directions, including loop back-edges. Component zero
        // means an integer input or user requires the entire chain to stay i32.
        fn root(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        let joins = |i: usize| {
            let inst = &self.insts[i];
            inst.ty == int && matches!(inst.op, Op::Select(..) | Op::Phi(_))
        };
        let live = self.blocks.iter().flat_map(|b| b.phis.iter().chain(&b.body)).map(|&i| i as usize);
        if !live.clone().any(joins) {
            return false;
        }
        let mut parent: Vec<_> = (0..=self.insts.len()).collect();
        for i in live.clone() {
            let inst = &self.insts[i];
            let output = joins(i);
            for_each_operand(&inst.op, |v| {
                if let V::Inst(j) = v {
                    let j = j as usize;
                    if joins(j) {
                        if !output && inst.ty == float && matches!(inst.op, Op::Cast(Cast::Bitcast, _)) {
                            return;
                        }
                        let a = root(&mut parent, j + 1);
                        let b = if output { root(&mut parent, i + 1) } else { 0 };
                        parent[a.max(b)] = a.min(b);
                        return;
                    }
                    if let Op::Cast(Cast::Bitcast, x) = self.insts[j].op && self.type_of(x) == float {
                        return;
                    }
                }
                if output && self.type_of(v) == int && self.int_k(v).is_none() {
                    let a = root(&mut parent, i + 1);
                    parent[a] = 0;
                }
            });
        }
        let mut repl = vec![None; self.insts.len()];
        let mut convert = Vec::new();
        for i in live {
            if joins(i) && root(&mut parent, i + 1) != 0 {
                convert.push(i);
            }
            if let Op::Cast(Cast::Bitcast, V::Inst(j)) = self.insts[i].op
                && joins(j as usize) && root(&mut parent, j as usize + 1) != 0
            {
                repl[i] = Some(V::Inst(j));
            }
        }
        if convert.is_empty() {
            return false;
        }
        for i in convert {
            let mut op = self.insts[i].op.clone();
            map_operands(&mut op, |v| {
                if let Some((32, bits)) = self.int_k(v) {
                    return self.f32(bits as u32);
                }
                if let V::Inst(j) = v && let Op::Cast(Cast::Bitcast, x) = self.insts[j as usize].op
                    && self.insts[j as usize].ty == int {
                    return x;
                }
                v
            });
            self.insts[i].op = op;
            self.insts[i].ty = float;
        }
        for b in &self.blocks {
            for &i in b.phis.iter().chain(&b.body) {
                map_operands(&mut self.insts[i as usize].op, |v| resolve(&repl, v));
            }
        }
        true
    }

    /// Rewrites `dx.op.rawBufferLoad.i32` calls to `dx.op.rawBufferLoad.f32`
    /// when strictly more data lanes (`0..=3`) are used exclusively via `f32`
    /// bitcasts than as integers, eliminating the redundant bitcasts.
    fn pick_raw_load_types(&mut self) -> bool {
        let Some(&raw_i32_fn) = self.func_ids.get("dx.op.rawBufferLoad.i32") else {
            return false;
        };
        let (Some(i32t), Some(f32t)) = (self.ty_i32, self.ty_f32) else {
            return false;
        };

        let reached = self.reached();
        let orig_len = self.insts.len();
        let mut raw_loads: Vec<u32> = Vec::new();
        let mut load_slot = vec![u32::MAX; orig_len];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                if let Op::Call(f, args) = &self.insts[i as usize].op
                    && *f == raw_i32_fn
                    && args.len() == 6
                    && self.int_k(args[0]) == Some((32, 139))
                {
                    load_slot[i as usize] = raw_loads.len() as u32;
                    raw_loads.push(i);
                }
            }
        }
        if raw_loads.is_empty() {
            return false;
        }

        let mut extracts: Vec<Vec<u32>> = vec![Vec::new(); raw_loads.len()];
        let mut non_extract_use = vec![false; raw_loads.len()];
        let mut is_raw_extract = vec![false; orig_len];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let op = &self.insts[i as usize].op;
                if let &Op::Extract(V::Inst(agg), lane) = op {
                    let slot = load_slot[agg as usize];
                    if slot != u32::MAX {
                        if lane < 4 {
                            extracts[slot as usize].push(i);
                            is_raw_extract[i as usize] = true;
                        }
                        continue;
                    }
                }
                for_each_operand(op, |v| {
                    if let V::Inst(u) = v {
                        let slot = load_slot[u as usize];
                        if slot != u32::MAX {
                            non_extract_use[slot as usize] = true;
                        }
                    }
                });
            }
        }

        let mut f32_uses = vec![0u32; orig_len];
        let mut other_uses = vec![0u32; orig_len];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                if inst.ty == f32t
                    && let Op::Cast(Cast::Bitcast, V::Inst(src)) = &inst.op
                    && is_raw_extract[*src as usize]
                {
                    f32_uses[*src as usize] += 1;
                    continue;
                }
                for_each_operand(&inst.op, |v| {
                    if let V::Inst(src) = v
                        && is_raw_extract[src as usize]
                    {
                        other_uses[src as usize] += 1;
                    }
                });
            }
        }

        let mut rewrite_slots: Vec<usize> = Vec::new();
        for (slot, exts) in extracts.iter().enumerate() {
            if non_extract_use[slot] {
                continue;
            }
            let (mut float_only, mut int_used) = (0u32, 0u32);
            for &e in exts {
                let (f, o) = (f32_uses[e as usize], other_uses[e as usize]);
                if f > 0 && o == 0 {
                    float_only += 1;
                } else if o > 0 {
                    int_used += 1;
                }
            }
            if float_only > int_used {
                rewrite_slots.push(slot);
            }
        }
        if rewrite_slots.is_empty() {
            return false;
        }

        let res_ret_f32 = self.named_struct("dx.types.ResRet.f32", vec![f32t, f32t, f32t, f32t, i32t]);
        let TypeDef::Func(_, params) = self.types[self.funcs[raw_i32_fn as usize].ty.0 as usize].clone() else {
            return false;
        };
        let fty = self.func_ty(res_ret_f32, params);
        self.ptr(fty);
        let V::Func(raw_f32_fn) = self.function("dx.op.rawBufferLoad.f32", fty, Some(Attr::ReadOnly), false) else {
            unreachable!()
        };

        let mut rewritten_extract = vec![false; orig_len];
        let mut int_fallback: Vec<Option<V>> = vec![None; orig_len];
        for slot in rewrite_slots {
            let call_id = raw_loads[slot];
            self.insts[call_id as usize].ty = res_ret_f32;
            if let Op::Call(f, _) = &mut self.insts[call_id as usize].op {
                *f = raw_f32_fn;
            }
            for &e in &extracts[slot] {
                self.insts[e as usize].ty = f32t;
                rewritten_extract[e as usize] = true;
                if other_uses[e as usize] > 0 {
                    let bc = self.insts.len() as u32;
                    self.insts.push(Inst {
                        ty: i32t,
                        op: Op::Cast(Cast::Bitcast, V::Inst(e)),
                    });
                    int_fallback[e as usize] = Some(V::Inst(bc));
                }
            }
        }

        let mut repl: Vec<Option<V>> = vec![None; orig_len];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let inst = &self.insts[i as usize];
                if inst.ty == f32t
                    && let Op::Cast(Cast::Bitcast, V::Inst(e)) = &inst.op
                    && rewritten_extract[*e as usize]
                {
                    repl[i as usize] = Some(V::Inst(*e));
                }
            }
        }

        let remap = |v: V| match v {
            V::Inst(id) if (id as usize) < orig_len => {
                repl[id as usize].or(int_fallback[id as usize]).unwrap_or(v)
            }
            _ => v,
        };
        let (blocks, insts) = (&mut self.blocks, &mut self.insts);
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                map_operands(&mut insts[p as usize].op, remap);
            }
            if blk
                .body
                .iter()
                .any(|&i| repl[i as usize].is_some() || int_fallback[i as usize].is_some())
            {
                let old = std::mem::take(&mut blk.body);
                let mut next = Vec::with_capacity(old.len());
                for i in old {
                    if repl[i as usize].is_some() {
                        continue;
                    }
                    next.push(i);
                    if let Some(V::Inst(bc)) = int_fallback[i as usize] {
                        next.push(bc);
                    }
                }
                blk.body = next;
            }
            for &i in &blk.body {
                if (i as usize) >= orig_len {
                    continue;
                }
                map_operands(&mut insts[i as usize].op, remap);
            }
        }
        true
    }

    /// Narrows the component mask (`1, 3, 7, 15`) of `dx.op.rawBufferLoad.*`
    /// calls to cover only the highest `Extract` data lane (`0..=3`) that is
    /// actually read. Exact because raw buffer reads have per-dword OOB
    /// semantics and no side effects.
    fn narrow_raw_load_masks(&mut self) -> bool {
        let is_raw_load: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name.starts_with("dx.op.rawBufferLoad."))
            .collect();
        if !is_raw_load.iter().any(|&b| b) {
            return false;
        }
        let reached = self.reached();
        let n = self.insts.len();
        // 0 = unused, 1..=4 = (max_data_lane + 1), 255 = status or non-extract use (do not narrow)
        let mut max_lane = vec![0u8; n];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &p in &blk.phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(id) = v {
                        max_lane[id as usize] = 255;
                    }
                });
            }
            for &i in &blk.body {
                match &self.insts[i as usize].op {
                    Op::Extract(V::Inst(src), lane) => {
                        let s = *src as usize;
                        if max_lane[s] != 255 {
                            if *lane <= 3 {
                                let need = (*lane as u8) + 1;
                                if need > max_lane[s] {
                                    max_lane[s] = need;
                                }
                            } else {
                                // Lane 4 is residency status (`CheckAccessFullyMapped`), which
                                // depends on every lane of the original load mask.
                                max_lane[s] = 255;
                            }
                        }
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(id) = v {
                            max_lane[id as usize] = 255;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(id), ..)) = blk.term {
                max_lane[id as usize] = 255;
            }
        }
        let mut to_narrow: Vec<(u32, u8)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &i in &blk.body {
                let m = max_lane[i as usize];
                if m == 0 || m == 255 {
                    continue;
                }
                let Op::Call(f, args) = &self.insts[i as usize].op else {
                    continue;
                };
                if !is_raw_load[*f as usize] || args.len() != 6 {
                    continue;
                }
                let Some((8, cur_mask)) = self.int_k(args[4]) else {
                    continue;
                };
                let needed_mask = (1u8 << m) - 1;
                if u64::from(needed_mask) < cur_mask {
                    to_narrow.push((i, needed_mask));
                }
            }
        }
        if to_narrow.is_empty() {
            return false;
        }
        for (i, new_mask) in to_narrow {
            let k = self.i8(new_mask);
            if let Op::Call(_, args) = &mut self.insts[i as usize].op {
                args[4] = k;
            }
        }
        true
    }

    /// Loop-Invariant Code Motion: hoists trap-free pure instructions and
    /// guaranteed-to-execute `fixed_read` / heap-handle / cbuffer / division
    /// instructions out of natural single-entry loops into a preheader.
    fn licm(&mut self, passes: u32) -> bool {
        let (order, preds, idom) = self.analyze();
        let nb = self.blocks.len();
        let mut reachable = vec![false; nb];
        for &b in &order {
            reachable[b] = true;
        }
        let dominates = |a: usize, mut b: usize| -> bool {
            while b != a {
                if b == 0 {
                    return false;
                }
                let p = idom[b];
                if p == b {
                    return false;
                }
                b = p;
            }
            true
        };

        // Find natural loops grouped by header.
        let mut backedges: FxHashMap<usize, Vec<usize>> = FxHashMap::default();
        for &u in &order {
            for &h in successors(self.blocks[u].term).iter() {
                if reachable[h] && dominates(h, u) {
                    backedges.entry(h).or_default().push(u);
                }
            }
        }
        if backedges.is_empty() {
            return false;
        }

        struct NatLoop {
            header: usize,
            blocks: Vec<usize>,
            pre: usize,
        }
        let mut loops: Vec<NatLoop> = Vec::new();
        for (h, sources) in backedges {
            let mut in_loop = vec![false; nb];
            in_loop[h] = true;
            let mut stack = Vec::new();
            for s in sources {
                if !in_loop[s] {
                    in_loop[s] = true;
                    stack.push(s);
                }
            }
            let mut reducible = true;
            while let Some(cur) = stack.pop() {
                if !dominates(h, cur) {
                    reducible = false;
                    break;
                }
                for &p in &preds[cur] {
                    if reachable[p] && !in_loop[p] {
                        in_loop[p] = true;
                        stack.push(p);
                    }
                }
            }
            if !reducible {
                continue;
            }
            let outside: Vec<usize> = preds[h]
                .iter()
                .copied()
                .filter(|&p| reachable[p] && !in_loop[p])
                .collect();
            if outside.len() != 1 {
                continue;
            }
            let pre = outside[0];
            // Only hoist into an existing dedicated preheader (`Br(h)`). Splitting a
            // `CondBr` edge creates the intermediate block shape that breaks the AMD
            // driver when lanes exit a loop on different iterations (`two_searches`).
            if !matches!(self.blocks[pre].term, Some(Term::Br(t)) if t == h) {
                continue;
            }
            let blocks: Vec<usize> = order.iter().copied().filter(|&b| in_loop[b]).collect();
            loops.push(NatLoop { header: h, blocks, pre });
        }
        if loops.is_empty() {
            return false;
        }
        // Process innermost loops first so invariants bubble out of nested loops.
        loops.sort_by_key(|l| l.blocks.len());

        let effects = self.effects();
        let fixed = (passes & FIXED != 0).then(|| (!self.stores_to_buffers(), self.fixed_funcs()));
        let spec_safe_call: Vec<bool> = self
            .funcs
            .iter()
            .enumerate()
            .map(|(idx, f)| {
                effects[idx] == Effect::Pure
                    && !f.name.starts_with("dx.op.createHandleFromHeap")
                    && !f.name.starts_with("dx.op.cbufferLoadLegacy")
                    && !f.name.starts_with("dx.op.getDimensions")
            })
            .collect();

        let mut def_block = vec![usize::MAX; self.insts.len()];
        for &b in &order {
            for &p in &self.blocks[b].phis {
                def_block[p as usize] = b;
            }
            for &i in &self.blocks[b].body {
                def_block[i as usize] = b;
            }
        }

        let mut changed = false;
        let mut in_loop = vec![false; nb];
        let mut hoisted_mark = vec![0u32; self.insts.len()];
        let mut stamp = 0u32;

        for lp in &loops {
            let header = lp.header;
            let pre = lp.pre;
            let blocks = &lp.blocks;
            in_loop.fill(false);
            for &b in blocks {
                in_loop[b] = true;
            }
            stamp += 1;
            let mut hoisted: Vec<u32> = Vec::new();
            loop {
                let before = hoisted.len();
                for &b in blocks {
                    let mut always_exec = b == header;
                    for &i in &self.blocks[b].body {
                        if hoisted_mark[i as usize] == stamp {
                            continue;
                        }
                        if always_exec
                            && matches!(
                                &self.insts[i as usize].op,
                                Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..)
                            )
                            || (always_exec
                                && matches!(&self.insts[i as usize].op, Op::Call(f, _) if effects[*f as usize] == Effect::Writes))
                        {
                            always_exec = false;
                        }
                        let eligible = match &self.insts[i as usize].op {
                            Op::Phi(_) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Load(_) | Op::Alloca(..) => false,
                            Op::Bin(Bin::UDiv | Bin::SDiv | Bin::URem, ..) => always_exec && (passes & REUSE != 0),
                            Op::Bin(..) | Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => {
                                passes & REUSE != 0
                            }
                            Op::Call(f, args) => {
                                let eff = effects[*f as usize];
                                // DerivCoarseX..DerivFineY are `dx.op.unary.*` opcodes 83..=86;
                                // never hoist them across control flow where active quad lanes differ.
                                let is_deriv = self.funcs[*f as usize].name.starts_with("dx.op.unary.")
                                    && args
                                        .first()
                                        .and_then(|&a| self.int_value(a))
                                        .is_some_and(|o| (83..=86).contains(&o));
                                if is_deriv {
                                    false
                                } else if eff == Effect::Pure && passes & REUSE != 0 {
                                    always_exec || spec_safe_call[*f as usize]
                                } else if eff == Effect::Reads && always_exec {
                                    fixed
                                        .as_ref()
                                        .is_some_and(|(every, ff)| self.fixed_read(i, *every, ff))
                                } else {
                                    false
                                }
                            }
                        };
                        if !eligible {
                            continue;
                        }
                        let mut inv = true;
                        for_each_operand(&self.insts[i as usize].op, |v| {
                            if let V::Inst(id) = v {
                                let db = def_block[id as usize];
                                if db < in_loop.len() && in_loop[db] && hoisted_mark[id as usize] != stamp {
                                    inv = false;
                                }
                            }
                        });
                        if inv {
                            hoisted_mark[i as usize] = stamp;
                            hoisted.push(i);
                        }
                    }
                }
                if hoisted.len() == before {
                    break;
                }
            }
            if hoisted.is_empty() {
                continue;
            }
            changed = true;
            // Remove hoisted instructions from their loop blocks and append to `pre`.
            for &b in blocks {
                self.blocks[b].body.retain(|&i| hoisted_mark[i as usize] != stamp);
            }
            for &i in &hoisted {
                def_block[i as usize] = pre;
            }
            self.blocks[pre].body.extend(hoisted);
        }
        changed
    }

    /// See [`Usage`]: over the blocks reached from the entry.
    pub(crate) fn usage(&self) -> Usage {
        let mut u = Usage::default();
        let reached = self.reached();
        let wide = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Int(64);
        let is_f64 = |ty: Ty| self.types[ty.0 as usize] == TypeDef::Double;
        let mut call_kind = Vec::with_capacity(self.funcs.len());
        let mut annotate_id = None;
        for (idx, f) in self.funcs.iter().enumerate() {
            let full = f.name.as_str();
            let name = full.strip_prefix("dx.op.").unwrap_or(full);
            let kind = if full == "dx.op.annotateHandle" {
                annotate_id = Some(idx as u32);
                UsageCall::Annotate
            } else if name == "tertiary.f64" {
                UsageCall::DoubleTertiary
            } else if name.starts_with("wave") || name.starts_with("quad") {
                UsageCall::Wave
            } else if name == "createHandleFromHeap" {
                UsageCall::Heap
            } else if name.starts_with("atomic") && name.ends_with(".i64") {
                UsageCall::Atomic64
            } else if name.starts_with("textureLoad") || name.starts_with("bufferLoad") {
                UsageCall::TypedLoad
            } else if name.starts_with("rawBufferLoad") || name.starts_with("rawBufferStore") {
                UsageCall::RawBuffer
            } else if name == "allocateRayQuery" || name.starts_with("rayQuery_") {
                UsageCall::RayQuery
            } else {
                UsageCall::Other
            };
            call_kind.push(kind);
        }
        // The first field of a handle's annotation: its kind, with the UAV
        // and ROV bits; the second: the component type and count.
        let props_of = |arg: V| -> Option<(i64, i64)> {
            let V::Const(props) = arg else { return None };
            let Const::Aggregate(fields) = &self.consts[props as usize].1 else {
                return None;
            };
            let [f0, f1, ..] = fields.as_slice() else {
                return None;
            };
            match (
                &self.consts[*f0 as usize].1,
                &self.consts[*f1 as usize].1,
            ) {
                (Const::Int(kind), Const::Int(components)) => Some((*kind, *components)),
                _ => None,
            }
        };
        let annotation = |h: V| -> Option<(i64, i64)> {
            let target = annotate_id?;
            let V::Inst(a) = h else { return None };
            let Op::Call(f, args) = &self.insts[a as usize].op else {
                return None;
            };
            (*f == target).then(|| props_of(*args.get(2)?)).flatten()
        };
        for (_, blk) in self.blocks.iter().enumerate().filter(|(b, _)| reached[*b]) {
            for &i in blk.phis.iter().chain(&blk.body) {
                let inst = &self.insts[i as usize];
                u.int64 |= wide(inst.ty);
                u.doubles |= is_f64(inst.ty);
                u.halves |= self.types[inst.ty.0 as usize] == TypeDef::Half;
                for_each_operand(&inst.op, |v| {
                    let ty = self.type_of(v);
                    u.int64 |= wide(ty);
                    u.doubles |= is_f64(ty);
                });
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                match call_kind[*f as usize] {
                    UsageCall::DoubleTertiary => {
                        u.double_fma |= matches!(args.first().and_then(|&v| self.int_k(v)), Some((_, 47)));
                    }
                    UsageCall::Wave => u.wave_ops = true,
                    UsageCall::Heap => match args.get(2).and_then(|&s| self.int_k(s)) {
                        Some((_, 0)) => u.heap_views = true,
                        _ => u.heap_samplers = true,
                    },
                    UsageCall::Atomic64 => u.atomic64 = true,
                    UsageCall::TypedLoad => {
                        u.typed_uav_loads |= args.get(1).and_then(|&h| annotation(h)).is_none_or(
                            |(kind, components)| kind & 0x1000 != 0 && components >> 8 & 0xff > 1,
                        );
                    }
                    UsageCall::RawBuffer => u.raw_buffers = true,
                    UsageCall::RayQuery => u.raytracing = true,
                    UsageCall::Annotate => {
                        if let Some((kind, _)) = args.get(2).and_then(|&p| props_of(p)) {
                            u.rovs |= kind & 0x2000 != 0;
                            u.raw_buffers |= matches!(kind & 0xff, 11 | 12);
                        }
                    }
                    UsageCall::Other => {}
                }
            }
        }
        u
    }

    /// A constant table no remaining load reads leaves the module (the
    /// validator refuses an internal declaration nothing uses). Shared
    /// memory stays declared whether it is read or not.
    fn drop_unused_tables(&mut self) {
        let mut used: Vec<bool> = self.globals.iter().map(|g| g.init.is_none()).collect();
        if used.iter().all(|&u| u) {
            return;
        }
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                for_each_operand(&self.insts[i as usize].op, |v| {
                    if let V::Global(g) = v {
                        used[g as usize] = true;
                    }
                });
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Global(g)) = md {
                used[*g as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.globals.retain(|_| {
            old += 1;
            used[old - 1]
        });
        let renumber = |v: V| match v {
            V::Global(g) if used[g as usize] => V::Global(new[g as usize]),
            v => v,
        };
        for inst in &mut self.insts {
            map_operands(&mut inst.op, renumber);
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, v) = md {
                *v = renumber(*v);
            }
        }
    }

    /// Declarations no remaining call names leave the module (the validator
    /// refuses an external function nothing uses); the others keep their
    /// order, so `main` stays function 0.
    fn drop_unused_functions(&mut self) {
        let mut used: Vec<bool> = self.funcs.iter().map(|f| f.body).collect();
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = self.insts[i as usize].op {
                    used[f as usize] = true;
                }
            }
        }
        for md in &self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                used[*f as usize] = true;
            }
        }
        if used.iter().all(|&u| u) {
            return;
        }
        let mut new = vec![u32::MAX; used.len()];
        for (next, (old, _)) in used.iter().enumerate().filter(|u| *u.1).enumerate() {
            new[old] = next as u32;
        }
        let mut old = 0;
        self.funcs.retain(|_| {
            old += 1;
            used[old - 1]
        });
        self.func_ids = self
            .funcs
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i as u32))
            .collect();
        // Match the marking walk. Detached calls may still have function
        // numbers from before a previous round of declaration pruning.
        for blk in &self.blocks {
            for &i in blk.phis.iter().chain(&blk.body) {
                if let Op::Call(f, _) = &mut self.insts[i as usize].op {
                    *f = new[*f as usize];
                }
            }
        }
        for md in &mut self.mds {
            if let MdDef::Value(_, V::Func(f)) = md {
                *f = new[*f as usize];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn only_fold_infinite_scales_on_saturated_half_inputs() {
        let check = |scale, bias, saturated| {
            let mut m = Module::default();
            let b = m.new_block();
            let (h, i16t, i32t, f) = (m.half(), m.int(16), m.int(32), m.float());
            let mut call = |name, ty, params| {
                let sig = m.func_ty(ty, params);
                m.function(name, sig, None, false)
            };
            let unary = call("dx.op.unary.f16", h, vec![i32t, h]);
            let mad = call("dx.op.tertiary.f16", h, vec![i32t, h, h, h]);
            let widen = call("dx.op.legacyF16ToF32", f, vec![i32t, i32t]);
            let (sat, fmad, ext) = (m.i32(7), m.i32(46), m.i32(131));
            let (a, x, y) = (m.f16(scale), m.f16(0x3800), m.f16(bias));
            let x = if saturated { m.call(b, unary, vec![sat, x]) } else { x };
            let v = m.call(b, mad, vec![fmad, a, x, y]);
            let bits = m.cast(b, Cast::Bitcast, v, i16t);
            let bits = m.cast(b, Cast::ZExt, bits, i32t);
            let wide = m.call(b, widen, vec![ext, bits]);
            let V::Inst(out) = m.cast(b, Cast::FpToSi, wide, i32t) else { unreachable!() };
            m.fold_infinite_scale();
            let Op::Select(V::Inst(cmp), yes, no) = m.insts[out as usize].op else { return false };
            assert_eq!(m.blocks[b].body.last(), Some(&out));
            assert_eq!(m.int_k(yes), Some((32, 0x7fff_ffff)));
            assert_eq!(m.int_k(no), Some((32, 0)));
            matches!(m.insts[cmp as usize].op, Op::Cmp(pred::OGT, v, _) if v == x)
        };
        assert!(check(0x7c00, 0x3800, true));
        assert!(!check(0x7bff, 0x3800, true));
        assert!(!check(0xfc00, 0x3800, true));
        assert!(!check(0x7c00, 0xfc00, true));
        assert!(!check(0x7c00, 0x3800, false));
    }

    #[test]
    fn pruning_declarations_twice_ignores_detached_calls() {
        let mut m = Module::default();
        let void = m.void();
        let ty = m.func_ty(void, vec![]);
        m.function("main", ty, None, true);
        let first = m.function("first", ty, None, false);
        let live = m.function("live", ty, None, false);
        let last = m.function("last", ty, None, false);
        let block = m.new_block();
        m.call(block, live, vec![]);
        m.call(block, first, vec![]);
        m.call(block, last, vec![]);
        m.blocks[block].body.pop();
        m.drop_unused_functions();
        m.blocks[block].body.pop();
        m.drop_unused_functions();
        assert_eq!(m.funcs.len(), 2);
        assert_eq!(m.funcs[1].name, "live");
        let i = m.blocks[block].body[0];
        assert!(matches!(m.insts[i as usize].op, Op::Call(1, _)));
    }

    /// Every 16-bit float folds to its own value, the denormal ones too (their top bit is
    /// worth half the smallest normal number's).
    #[test]
    fn a_constant_half_folds_to_its_own_value() {
        let two = |e: i32| f32::from_bits(((127 + e) as u32) << 23);
        for h in 0..=u16::MAX {
            let (exp, frac) = (i32::from((h >> 10) & 0x1F), u32::from(h & 0x3FF));
            let got = f32::from_bits(f16_to_f32_bits(h));
            if exp == 31 && frac != 0 {
                assert!(got.is_nan(), "{h:#06x}");
                continue;
            }
            let size = match exp {
                0 => frac as f32 * two(-24),
                31 => f32::INFINITY,
                _ => (1024 + frac) as f32 * two(exp - 25),
            };
            let want = if h >> 15 == 1 { -size } else { size };
            assert_eq!(got.to_bits(), want.to_bits(), "{h:#06x}");
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq, Hash)]
    enum RefKey {
        Bin(u8, V, V),
        Cast(u8, Ty, V),
        Cmp(u8, V, V),
        Select(V, V, V),
        Extract(V, u32),
        Call(u32, Vec<V>),
        Gep(Ty, V, Vec<V>),
        Load(V),
    }

    fn ref_key(ctx: KeyCtx<'_>, i: u32) -> Option<RefKey> {
        let inst = &ctx.insts[i as usize];
        Some(match &inst.op {
            Op::Bin(op, a, b) => {
                let commutes = matches!(op, Bin::Add | Bin::Mul | Bin::And | Bin::Or | Bin::Xor)
                    && matches!(ctx.types[inst.ty.0 as usize], TypeDef::Int(_));
                let (a, b) = if commutes && b < a { (*b, *a) } else { (*a, *b) };
                RefKey::Bin(*op as u8, a, b)
            }
            Op::Cast(op, v) => RefKey::Cast(*op as u8, inst.ty, *v),
            Op::Cmp(p, a, b) => {
                let (p, a, b) = canonical_cmp(*p, *a, *b);
                RefKey::Cmp(p, a, b)
            }
            Op::Select(c, t, f) => RefKey::Select(*c, *t, *f),
            Op::Extract(a, n) => RefKey::Extract(*a, *n),
            Op::Call(f, args) => {
                let mut norm = args.clone();
                if commutes_binary_i32(ctx, *f, &norm) && norm[2] < norm[1] {
                    norm.swap(1, 2);
                }
                RefKey::Call(*f, norm)
            }
            Op::Gep(ty, p, idx) => RefKey::Gep(*ty, *p, idx.clone()),
            Op::Load(p) => RefKey::Load(*p),
            _ => return None,
        })
    }

    #[test]
    fn inst_set_backward_shift_matches_hashmap_across_stress_ops() {
        let types = vec![TypeDef::Int(32), TypeDef::Float, TypeDef::Int(1)];
        let (i32t, f32t, i1t) = (Ty(0), Ty(1), Ty(2));
        // Const(0) = 37 (IMax, commutative), Const(1) = 40 (UMin, commutative),
        // Const(2..=5) = non-commutative opcodes / general operands.
        let consts = vec![
            (i32t, Const::Int(37)),
            (i32t, Const::Int(40)),
            (i32t, Const::Int(35)),
            (i32t, Const::Int(3)),
            (i32t, Const::Int(4)),
            (i32t, Const::Int(5)),
        ];

        // Build a diverse pool of instructions covering all 8 keyable Op variants
        // (including commutative int vs non-commutative float Bin, swapped Cmp,
        // commutative dx.op.binary.i32 Calls, duplicate Calls/Geps) plus unkeyable Phi/Store.
        let mut insts = Vec::new();
        let vals = [V::Const(0), V::Const(1), V::Const(2), V::Const(3), V::Const(4), V::Const(5)];
        for round in 0..3 {
            for &a in &vals {
                for &b in &vals {
                    // Commutative int Add (reversed on round 1 -> must collide!)
                    let (x, y) = if round == 1 { (b, a) } else { (a, b) };
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative float Add (reversed -> must NOT collide when a != b!)
                    insts.push(Inst { ty: f32t, op: Op::Bin(Bin::Add, x, y) });
                    // Non-commutative int Sub
                    insts.push(Inst { ty: i32t, op: Op::Bin(Bin::Sub, x, y) });
                    // Swapped Cmp: IULT(a, b) vs IUGT(b, a)
                    let cmp_p = if round == 1 { pred::IUGT } else { pred::IULT };
                    insts.push(Inst { ty: i1t, op: Op::Cmp(cmp_p, x, y) });
                    // Commutative dx.op.binary.i32 (func 0, opcode 37 = IMax)
                    insts.push(Inst { ty: i32t, op: Op::Call(0, vec![vals[0], x, y]) });
                }
            }
            for k in 0..16u32 {
                insts.push(Inst { ty: f32t, op: Op::Cast(Cast::Bitcast, vals[(k % 6) as usize]) });
                insts.push(Inst { ty: i1t, op: Op::Cmp(pred::EQ, vals[(k % 6) as usize], vals[((k + 1) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Select(vals[0], vals[(k % 6) as usize], vals[((k + 2) % 6) as usize]) });
                insts.push(Inst { ty: i32t, op: Op::Extract(vals[(k % 6) as usize], k % 4) });
                insts.push(Inst { ty: i32t, op: Op::Call(k % 3, vec![vals[(k % 3) as usize], vals[(k % 6) as usize], vals[((k + 3) % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Gep(i32t, V::Global(0), vec![vals[0], vals[(k % 6) as usize]]) });
                insts.push(Inst { ty: i32t, op: Op::Load(vals[(k % 6) as usize]) });
            }
            insts.push(Inst { ty: i32t, op: Op::Phi(vec![(vals[0], 0)]) });
            insts.push(Inst { ty: i32t, op: Op::Store(vals[0], vals[1]) });
        }

        let ctx = KeyCtx {
            insts: &insts,
            types: &types,
            consts: &consts,
            binary_i32: Some(0),
        };
        let mut set = InstSet::default();
        let mut ref_map: HashMap<RefKey, V> = HashMap::new();
        let mut active: Vec<(u64, u32, RefKey)> = Vec::new();
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        for step in 0..2_000 {
            let action = next() % 10;
            if action == 0 && !active.is_empty() && step % 37 == 0 {
                set.clear();
                ref_map.clear();
                active.clear();
                assert_eq!(set.len, 0);
            } else if action < 4 && !active.is_empty() {
                // Remove from arbitrary position to exercise backward-shift across wrap boundaries.
                let pos = (next() as usize) % active.len();
                let (hash, idx, key) = active.swap_remove(pos);
                set.remove(hash, idx);
                let removed = ref_map.remove(&key);
                assert_eq!(removed, Some(V::Inst(idx)));
                assert_eq!(set.len, ref_map.len());
            } else {
                let idx = (next() as usize % insts.len()) as u32;
                let rk = ref_key(ctx, idx);
                match (set.get_or_insert(ctx, idx), rk) {
                    (Lookup::Unkeyable, None) => {}
                    (Lookup::Hit(got), Some(key)) => {
                        assert_eq!(ref_map.get(&key).copied(), Some(got));
                    }
                    (Lookup::Inserted(hash), Some(key)) => {
                        assert!(ref_map.insert(key.clone(), V::Inst(idx)).is_none());
                        active.push((hash, idx, key));
                    }
                    other => panic!("InstSet/HashMap divergence at step {step}: {other:?}"),
                }
                assert_eq!(set.len, ref_map.len());
            }
        }
        // Drain everything in reverse (LIFO dominator-tree pattern).
        while let Some((hash, idx, key)) = active.pop() {
            set.remove(hash, idx);
            assert_eq!(ref_map.remove(&key), Some(V::Inst(idx)));
        }
        assert_eq!(set.len, 0);
        assert!(ref_map.is_empty());
    }

    fn build_random_module(seed: u64) -> Module {
        let mut rng = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let mut m = Module::default();
        let void = m.void();
        let i1t = m.int(1);
        let i8t = m.int(8);
        let i32t = m.int(32);
        let f32t = m.float();
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        let _main = m.function("main", main_ty, None, true);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        m.ptr(f_bind_ty);
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);

        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        m.ptr(f_store_ty);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);

        let f_bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(f_bin_ty);
        let f_bin = m.function("dx.op.binary.i32", f_bin_ty, Some(Attr::ReadNone), false);

        let f_wave_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_wave_ty);
        let f_wave = m.function("dx.op.waveReadLaneFirst.i32", f_wave_ty, Some(Attr::ReadOnly), false);

        // Unused function + unused constant table to exercise DEAD cleanup.
        let f_dead_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(f_dead_ty);
        let _f_dead = m.function("dx.op.unusedHelper", f_dead_ty, Some(Attr::ReadNone), false);
        let arr_ty = m.array(4, i32t);
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c2 = m.i32(2);
        let c3 = m.i32(3);
        let tbl_init = m.aggregate(arr_ty, &[c0, c1, c2, c3]);
        let live_tbl = m.constant_global("live_tbl", tbl_init);
        let _dead_tbl = m.constant_global("dead_tbl", tbl_init);
        let lds = m.global("lds", arr_ty, 3);

        let b_entry = m.new_block();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let b_join = m.new_block();
        let b_loop = m.new_block();
        let b_exit = m.new_block();

        let slot = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_srv = m.aggregate(bind_ty, &[slot, slot, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let c11 = m.i32(11);
        let c16 = m.i32(16);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let op_bin = m.i32(40);
        let op_wave = m.i32(118);
        let b_false = m.bool(false);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let h_raw = m.call(b_entry, f_bind, vec![op_bind, bind_srv, slot, b_false]);
        let h_srv = m.call(b_entry, f_ann, vec![op_ann, h_raw, props]);
        let h_uav_raw = m.call(b_entry, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(b_entry, f_ann, vec![op_ann, h_uav_raw, props]);

        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let four = m.i32(4);
        let mut pool: Vec<V> = vec![c0, c1, c2, c3];

        // Entry: fixed loads, ALU, branch facts (And / Cmp).
        for k in 0..8 {
            let off = m.i32(((next() % 4) as u32) * 4);
            let r = m.call(b_entry, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
            let v = m.extract(b_entry, r, (k % 4) as u32);
            pool.push(v);
        }
        let cmp_a = m.cmp(b_entry, pred::IULT, pool[4], pool[5]);
        let cmp_b = m.cmp(b_entry, pred::NE, pool[6], c0);
        let cond = m.bin(b_entry, Bin::And, cmp_a, cmp_b);
        m.terminate(b_entry, Term::CondBr(cond, b_then, b_else));

        // Both branches emit redundant ALU, opposite compares, selects, casts, GEPs, loads, waves.
        let mut branch_out = [c0; 2];
        for (bi, &blk) in [b_then, b_else].iter().enumerate() {
            let mut local = pool.clone();
            for _ in 0..24 {
                let a = local[next() as usize % local.len()];
                let b = local[next() as usize % local.len()];
                let v = match next() % 8 {
                    0 => m.bin(blk, Bin::Add, a, b),
                    1 => m.bin(blk, Bin::Xor, a, b),
                    2 => m.bin(blk, Bin::And, a, b),
                    3 => {
                        let f = m.cast(blk, Cast::Bitcast, a, f32t);
                        m.cast(blk, Cast::Bitcast, f, i32t)
                    }
                    4 => {
                        let c = m.cmp(blk, pred::IUGE, pool[4], pool[5]);
                        m.select(blk, c, a, b)
                    }
                    5 => {
                        let off = m.i32(((next() % 4) as u32) * 4);
                        let r = m.call(blk, f_load, vec![op_load, h_srv, off, undef, mask15, four]);
                        m.extract(blk, r, 0)
                    }
                    6 => m.call(blk, f_bin, vec![op_bin, a, b]),
                    _ => {
                        let p = m.element(blk, live_tbl, c1);
                        m.load(blk, p)
                    }
                };
                local.push(v);
            }
            let last_v = *local.last().unwrap();
            let w1 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let w2 = m.call(blk, f_wave, vec![op_wave, last_v]);
            let sum = m.bin(blk, Bin::Add, w1, w2);
            if bi == 0 && seed.is_multiple_of(2) {
                let p = m.element(blk, lds, c0);
                m.store(blk, p, sum);
            }
            branch_out[bi] = sum;
            m.terminate(blk, Term::Br(b_join));
        }

        // Duplicate phis in join block -> REUSE deduplicates them.
        let p1 = m.phi(b_join, i32t);
        let p2 = m.phi(b_join, i32t);
        m.set_phi(p1, vec![(branch_out[0], b_then), (branch_out[1], b_else)]);
        m.set_phi(p2, vec![(branch_out[1], b_else), (branch_out[0], b_then)]);
        let joined = m.bin(b_join, Bin::Add, p1, p2);
        // Constant branch on some seeds to exercise prune().
        if seed.is_multiple_of(3) {
            let always = m.bool(true);
            m.terminate(b_join, Term::CondBr(always, b_loop, b_exit));
        } else {
            m.terminate(b_join, Term::Br(b_loop));
        }

        // Loop with induction phi + invariant table read.
        let l_phi = m.phi(b_loop, i32t);
        let inv_r = m.call(b_loop, f_load, vec![op_load, h_srv, c0, undef, mask15, four]);
        let inv_v = m.extract(b_loop, inv_r, 0);
        let l_next = m.bin(b_loop, Bin::Add, l_phi, inv_v);
        let l_cmp = m.cmp(b_loop, pred::IULT, l_next, c16);
        m.set_phi(l_phi, vec![(joined, b_join), (l_next, b_loop)]);
        m.terminate(b_loop, Term::CondBr(l_cmp, b_loop, b_exit));

        let exit_phi = m.phi(b_exit, i32t);
        if seed.is_multiple_of(3) {
            m.set_phi(exit_phi, vec![(joined, b_join), (l_next, b_loop)]);
        } else {
            m.set_phi(exit_phi, vec![(l_next, b_loop)]);
        }
        m.call(
            b_exit,
            f_store,
            vec![op_store, h_uav, c0, undef, exit_phi, exit_phi, exit_phi, exit_phi, mask15, four],
        );
        m.terminate(b_exit, Term::Ret);
        m
    }

    #[test]
    fn optimise_usage_and_write_are_deterministic_across_random_modules() {
        for seed in 0..50u64 {
            let mut m1 = build_random_module(seed);
            let mut m2 = build_random_module(seed);
            m1.optimise(MODULE);
            m2.optimise(MODULE);
            assert_eq!(m1.usage(), m2.usage());
            m1.single_latches();
            m2.single_latches();
            let b1 = m1.write();
            let b2 = m2.write();
            assert_eq!(b1, b2, "non-deterministic output on seed {seed}");
            assert!(b1.starts_with(b"BC\xC0\xDE"));
            // Unused helper function & unused constant table must be dropped.
            assert!(!m1.funcs.iter().any(|f| f.name == "dx.op.unusedHelper"));
            assert!(!m1.globals.iter().any(|g| g.name == "dead_tbl"));
        }
    }

    #[test]
    #[ignore = "release microbenchmark"]
    fn benchmark_bitcode_opt_and_write() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1) Print combined digest of 50 seeded modules (for cross-branch bit-exact checks).
        let mut digest = blake3::Hasher::new();
        for seed in 0..50u64 {
            let mut m = build_random_module(seed);
            m.optimise(MODULE);
            let u = m.usage();
            m.single_latches();
            let bytes = m.write();
            digest.update(&[
                u8::from(u.wave_ops),
                u8::from(u.int64),
                u8::from(u.typed_uav_loads),
                u8::from(u.heap_views),
                u8::from(u.heap_samplers),
                u8::from(u.atomic64),
            ]);
            digest.update(&(bytes.len() as u64).to_le_bytes());
            digest.update(&bytes);
        }
        println!("50-module blake3={}", digest.finalize().to_hex());

        // 2) Benchmark building + optimising + writing 2,000 complex modules.
        let t0 = Instant::now();
        let mut total_bytes = 0usize;
        for seed in 0..2_000u64 {
            let mut m = build_random_module(seed);
            m.optimise(MODULE);
            let _ = black_box(m.usage());
            m.single_latches();
            total_bytes += black_box(m.write()).len();
        }
        let elapsed_mod = t0.elapsed();

        // 3) Benchmark large single-shader lowering + opt + write (200 shaders × 400 loop steps).
        let mut big_digest = blake3::Hasher::new();
        let t1 = Instant::now();
        let mut big_bytes = 0usize;
        for k in 0..200u32 {
            let mut s = crate::emit::shader::Shader::new(false);
            s.threads = Some([64, 1, 1]);
            let b = s.entry;
            let h_srv = s.root_srv_handle(0);
            let h_uav = s.root_uav_handle(1);
            let undef = s.m.undef(s.t.i32);
            let mask = s.m.i8(15);
            let four = s.m.i32(4);
            let mut acc = s.m.i32(k);
            for step in 0..400u32 {
                let off = s.m.i32((step % 32) * 4);
                let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, s.t.res_ret, 139, &[h_srv, off, undef, mask, four]);
                let v0 = s.m.extract(b, r, 0);
                let v1 = s.m.extract(b, r, 1);
                let m0 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let m1 = s.op(b, "binary.i32", Attr::ReadNone, s.t.i32, 40, &[v0, v1]);
                let sum = s.m.bin(b, Bin::Add, m0, m1);
                acc = s.m.bin(b, Bin::Xor, acc, sum);
            }
            let out_off = s.m.i32(0);
            s.op(b, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140, &[h_uav, out_off, undef, acc, acc, acc, acc, mask, four]);
            s.m.terminate(b, Term::Ret);
            let dxil = black_box(s.finish());
            if k < 4 {
                big_digest.update(&dxil);
            }
            big_bytes += dxil.len();
        }
        let elapsed_big = t1.elapsed();
        println!("large-shader blake3={}", big_digest.finalize().to_hex());

        println!(
            "2000 complex modules (build+opt+usage+write): {:.2}ms ({total_bytes} bytes)",
            elapsed_mod.as_secs_f64() * 1e3
        );
        println!(
            "200 large shaders (Shader::op+opt+write+md5): {:.2}ms ({big_bytes} bytes)",
            elapsed_big.as_secs_f64() * 1e3
        );
    }

    fn simple_module() -> (Module, Ty, Ty, Ty, Ty) {
        let mut m = Module::default();
        let (void, i1t, i32t, f32t) = (m.void(), m.int(1), m.int(32), m.float());
        let main_ty = m.func_ty(void, vec![]);
        m.ptr(main_ty);
        m.function("main", main_ty, None, true);
        m.new_block();
        (m, void, i1t, i32t, f32t)
    }

    #[test]
    fn rejoin_lane_counts_and_mesh_wave_bits_only_for_matching_inputs() {
        let (mut m, _, _, t, _) = simple_module();
        let unary = m.func_ty(t, vec![t]);
        let binary = m.func_ty(t, vec![t; 3]);
        let tertiary = m.func_ty(t, vec![t; 4]);
        for ty in [unary, binary, tertiary] {
            m.ptr(ty);
        }
        let src = m.function("dx.op.flattenedThreadIdInGroup.i32", unary, Some(Attr::NoUnwind), false);
        let min = m.function("dx.op.binary.i32", binary, Some(Attr::ReadNone), false);
        let field = m.function("dx.op.tertiary.i32", tertiary, Some(Attr::ReadNone), false);
        let opcode = m.i32(96);
        let x = m.call(0, src, vec![opcode]);
        let y = m.call(0, src, vec![opcode]);
        let [z, four, six, offset, k, umin, ubfe, mask] = [0, 4, 6, 24, 32, 40, 52, 63].map(|n| m.i32(n));
        let lane = m.bin(0, Bin::And, x, mask);
        let low = m.call(0, min, vec![umin, lane, k]);
        let test = m.cmp(0, pred::IULT, lane, k);
        let diff = m.bin(0, Bin::Sub, lane, k);
        let high = m.select(0, test, z, diff);
        let sum = m.bin(0, Bin::Add, high, low);
        let V::Inst(i) = sum else { unreachable!() };
        assert_eq!(m.simplify(i, &mut false), None);
        let other = m.bin(0, Bin::Sub, lane, six);
        let guarded = m.select(0, test, z, other);
        assert_eq!(m.joined_count(low, guarded), None);
        let signed_min = m.i32(38);
        let signed = m.call(0, min, vec![signed_min, lane, k]);
        assert_eq!(m.joined_count(signed, high), None);

        for (source, width, valid) in [(x, four, true), (y, four, false), (x, six, false)] {
            let wave = m.bin(0, Bin::LShr, source, six);
            let packed = m.bin(0, Bin::Shl, wave, offset);
            let extract = m.call(0, field, vec![ubfe, width, offset, packed]);
            let base = m.bin(0, Bin::Shl, extract, six);
            let V::Inst(i) = m.bin(0, Bin::Add, base, sum) else { unreachable!() };
            let mut changed = false;
            assert_eq!(m.simplify(i, &mut changed), None);
            assert_eq!(changed, valid);
            if valid {
                let Op::Bin(Bin::And, a, b) = m.insts[i as usize].op else { panic!("expected a mask") };
                assert_eq!((a, m.int_value(b)), (x, Some(1023)));
            }
        }
    }

    #[test]
    fn fold_edge_cases_and_identities() {
        let (mut m, void, i1t, i32t, f32t) = simple_module();
        let i8t = m.int(8);
        let src_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(src_ty);
        let src = m.function("dx.op.unknownSrc", src_ty, Some(Attr::NoUnwind), false);
        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k2 = m.i32(2);
        let k3 = m.i32(3);
        let k10 = m.i32(10);
        let k32 = m.i32(32);
        let k33 = m.i32(33);

        // Shift >= width and div-by-0 must NOT fold.
        let shl_oob = m.bin(0, Bin::Shl, k1, k32);
        let lshr_oob = m.bin(0, Bin::LShr, k1, k32);
        let ashr_oob = m.bin(0, Bin::AShr, k1, k33);
        let udiv_zero = m.bin(0, Bin::UDiv, k10, k0);
        let urem_zero = m.bin(0, Bin::URem, k10, k0);
        // Valid shifts and division DO fold.
        let shl_ok = m.bin(0, Bin::Shl, k1, k3);
        let udiv_ok = m.bin(0, Bin::UDiv, k10, k2);

        // Float arithmetic with NaN / -0.0 / +0.0 / 1.0 must NOT fold.
        let dyn_i = m.call(0, src, vec![k0]);
        let dyn_f = m.cast(0, Cast::Bitcast, dyn_i, f32t);
        let pos0 = m.f32(0.0f32.to_bits());
        let neg0 = m.f32((-0.0f32).to_bits());
        let one_f = m.f32(1.0f32.to_bits());
        let nan_f = m.f32(f32::NAN.to_bits());
        let f_add0 = m.bin(0, Bin::Add, dyn_f, pos0);
        let f_add_neg0 = m.bin(0, Bin::Add, dyn_f, neg0);
        let f_mul1 = m.bin(0, Bin::Mul, dyn_f, one_f);
        let f_nan = m.bin(0, Bin::Add, nan_f, pos0);

        // Trunc(SExt(x)) and Trunc(ZExt(x)) fold back to x.
        let x8 = m.cast(0, Cast::Trunc, dyn_i, i8t);
        let sext_x = m.cast(0, Cast::SExt, x8, i32t);
        let sext_rt = m.cast(0, Cast::Trunc, sext_x, i8t);
        let zext_x = m.cast(0, Cast::ZExt, x8, i32t);
        let zext_rt = m.cast(0, Cast::Trunc, zext_x, i8t);

        // Float constant compares with NaN and -0.0.
        let nan_oeq = m.cmp(0, pred::OEQ, nan_f, nan_f);
        let nan_une = m.cmp(0, pred::UNE, nan_f, nan_f);
        let neg0_oeq = m.cmp(0, pred::OEQ, neg0, pos0);

        let sink_ty = m.func_ty(
            void,
            vec![i32t, i32t, i32t, i32t, i32t, i32t, i32t, f32t, f32t, f32t, f32t, i8t, i8t, i1t, i1t, i1t],
        );
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(
            0,
            sink,
            vec![
                shl_oob, lshr_oob, ashr_oob, udiv_zero, urem_zero, shl_ok, udiv_ok, f_add0, f_add_neg0, f_mul1,
                f_nan, sext_rt, zext_rt, nan_oeq, nan_une, neg0_oeq,
            ],
        );
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        // Unfolded integer edge cases stay instructions.
        for &v in &args[0..5] {
            assert!(matches!(v, V::Inst(_)), "expected unfolded inst, got {v:?}");
        }
        assert_eq!(m.int_k(args[5]), Some((32, 8)));
        assert_eq!(m.int_k(args[6]), Some((32, 5)));
        // Unfolded float ops stay instructions.
        for &v in &args[7..11] {
            assert!(matches!(v, V::Inst(_)), "expected unfolded float op, got {v:?}");
        }
        // Trunc(SExt(x8)) and Trunc(ZExt(x8)) folded to x8.
        assert_eq!(args[11], x8);
        assert_eq!(args[12], x8);
        // Float constant compares.
        assert_eq!(m.int_k(args[13]), Some((1, 0)));
        assert_eq!(m.int_k(args[14]), Some((1, 1)));
        assert_eq!(m.int_k(args[15]), Some((1, 1)));
    }

    #[test]
    fn facts_propagates_branch_conditions_and_opposites() {
        let (mut m, void, _, i32t, _) = simple_module();
        let b_then = m.new_block();
        let b_else = m.new_block();
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let v = m.call(0, src, vec![]);
        let (k0, k10, k1, k2) = (m.i32(0), m.i32(10), m.i32(1), m.i32(2));
        let lt = m.cmp(0, pred::IULT, v, k10);
        let nz = m.cmp(0, pred::NE, v, k0);
        let cond = m.bin(0, Bin::And, lt, nz);
        m.terminate(0, Term::CondBr(cond, b_then, b_else));

        // In b_then: `lt` is true, opposite `IUGE(v, 10)` is false.
        let s1 = m.select(b_then, lt, k1, k2);
        let opp = m.cmp(b_then, pred::IUGE, v, k10);
        let s2 = m.select(b_then, opp, k1, k2);
        m.call(b_then, sink, vec![s1, s2]);
        m.terminate(b_then, Term::Ret);

        // In b_else: `cond` is false.
        let s3 = m.select(b_else, cond, k1, k2);
        m.call(b_else, sink, vec![s3, k0]);
        m.terminate(b_else, Term::Ret);

        m.optimise(FACTS | FOLD | DEAD);

        let sink_args = |b: usize| {
            m.blocks[b]
                .body
                .iter()
                .find_map(|&i| match &m.insts[i as usize].op {
                    Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                    _ => None,
                })
                .unwrap()
        };
        assert_eq!(sink_args(b_then), vec![k1, k2]);
        assert_eq!(sink_args(b_else), vec![k2, k0]);
    }

    /// A guarded run as the lowering writes it: `x = a + b` then `y = x * b` under `g`,
    /// each register `select(g, new, old)`. `y` reads `x`, not the select, which goes
    /// when nothing else reads it and stays for a reader outside the guard (`outside`).
    /// What other lanes or an unread lane's value can change keeps the select: a
    /// derivative (`through` 83) and a division.
    #[test]
    fn guards_read_what_the_run_made_but_not_through_derivatives_or_divisions() {
        for (outside, through, division) in
            [(false, None, false), (true, None, false), (false, Some(83u32), false), (false, Some(6), false), (false, None, true)]
        {
            let (mut m, void, _, i32t, _) = simple_module();
            let src_ty = m.func_ty(i32t, vec![]);
            m.ptr(src_ty);
            let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
            let sink_ty = m.func_ty(void, vec![i32t, i32t]);
            m.ptr(sink_ty);
            let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
            let unary_ty = m.func_ty(i32t, vec![i32t, i32t]);
            m.ptr(unary_ty);
            let unary = m.function("dx.op.unary.i32", unary_ty, Some(Attr::ReadNone), false);
            let [a, b, old1, old2] = [(); 4].map(|()| m.call(0, src, vec![]));
            let k0 = m.i32(0);
            let g = m.cmp(0, pred::NE, a, k0);
            let x = m.bin(0, Bin::Add, a, b);
            let s1 = m.select(0, g, x, old1);
            let mut y = m.bin(0, if division { Bin::UDiv } else { Bin::Mul }, b, s1);
            let made = y;
            if let Some(opcode) = through {
                let opcode = m.i32(opcode);
                y = m.call(0, unary, vec![opcode, y]);
            }
            let s2 = m.select(0, g, y, old2);
            m.call(0, sink, vec![s2, if outside { s1 } else { k0 }]);
            m.terminate(0, Term::Ret);
            m.optimise(GUARDS | DEAD);
            let V::Inst(made) = made else { unreachable!() };
            let reads = match m.insts[made as usize].op {
                Op::Bin(_, _, r) => r,
                ref op => panic!("{op:?}"),
            };
            let kept = m.blocks[0].body.iter().any(|&i| V::Inst(i) == s1);
            let what = format!("outside {outside}, through {through:?}, division {division}");
            let stays = through == Some(83) || division;
            assert_eq!(reads, if stays { s1 } else { x }, "{what}");
            assert_eq!(kept, outside || stays, "{what}");
        }
    }

    #[test]
    fn loads_deduplicates_within_block_and_invalidates_on_store() {
        let (mut m, void, _, i32t, _) = simple_module();
        let arr = m.array(2, i32t);
        let lds = m.global("lds", arr, 3);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let k0 = m.i32(0);
        let k7 = m.i32(7);
        let p = m.element(0, lds, k0);
        let l1 = m.load(0, p);
        let l2 = m.load(0, p);
        m.store(0, p, k7);
        let l3 = m.load(0, p);
        let l4 = m.load(0, p);
        m.call(0, sink, vec![l1, l2, l3, l4]);
        m.terminate(0, Term::Ret);

        m.optimise(LOADS | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(args[0], args[1]);
        assert_ne!(args[0], args[2]);
        assert_eq!(args[2], args[3]);
        assert_eq!(
            m.blocks[0].body.iter().filter(|&&i| matches!(m.insts[i as usize].op, Op::Load(_))).count(),
            2
        );
    }

    #[test]
    fn usage_tracks_doubles_raytracing_rovs_and_raw_buffers() {
        let (mut m, _, i1t, i32t, _) = simple_module();
        let (i8t, f64t) = (m.int(8), m.double());
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t, i32t, i32t, i32t, i32t]);

        let b_dead = m.new_block();
        let b_exit = m.new_block();

        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        m.ptr(f_heap_ty);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        m.ptr(f_ann_ty);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_rq_ty = m.func_ty(i32t, vec![i32t, i32t]);
        m.ptr(f_rq_ty);
        let f_rq = m.function("dx.op.allocateRayQuery", f_rq_ty, Some(Attr::NoUnwind), false);

        // Guard the feature-using block with `false` so before opt it's reachable and after opt it's pruned.
        let cond = m.bool(false);
        m.terminate(0, Term::CondBr(cond, b_dead, b_exit));

        let d0 = m.undef(f64t);
        let _dsum = m.bin(b_dead, Bin::Add, d0, d0);
        let fma_ty = m.func_ty(f64t, vec![i32t, f64t, f64t, f64t]);
        m.ptr(fma_ty);
        let fma = m.function("dx.op.tertiary.f64", fma_ty, Some(Attr::ReadNone), false);
        let opcode = m.i32(47);
        m.call(b_dead, fma, vec![opcode, d0, d0, d0]);
        let (k0, k4, k178, k216, k218) = (m.i32(0), m.i32(4), m.i32(178), m.i32(216), m.i32(218));
        let k139 = m.i32(139);
        let m15 = m.i8(15);
        let undef = m.undef(i32t);
        let h_raw = m.call(b_dead, f_heap, vec![k218, k0, cond, cond]);
        let rov_kind = m.i32(11 | 0x1000 | 0x2000);
        let props = m.aggregate(props_ty, &[rov_kind, k0]);
        let h = m.call(b_dead, f_ann, vec![k216, h_raw, props]);
        let _r = m.call(b_dead, f_load, vec![k139, h, k0, undef, m15, k4]);
        let _rq = m.call(b_dead, f_rq, vec![k178, k0]);
        m.terminate(b_dead, Term::Br(b_exit));
        m.terminate(b_exit, Term::Ret);

        let before = m.usage();
        assert!(before.doubles);
        assert!(before.double_fma);
        assert!(before.raytracing);
        assert!(before.rovs);
        assert!(before.raw_buffers);
        assert!(before.heap_views);

        m.optimise(MODULE);
        let after = m.usage();
        assert!(!after.doubles);
        assert!(!after.double_fma);
        assert!(!after.raytracing);
        assert!(!after.rovs);
        assert!(!after.raw_buffers);
        assert!(!after.heap_views);

        // Verify Shader::finish() clears those flags in SFI0 when opt::MODULE strips them.
        let mut s = crate::emit::shader::Shader::new(false);
        s.threads = Some([64, 1, 1]);
        s.ordered_views = true;
        s.flags |= crate::emit::shader::flags::DOUBLES
            | crate::emit::shader::flags::RAYTRACING_TIER_1_1
            | crate::emit::shader::flags::ROVS
            | crate::emit::shader::flags::RAW_BUFFERS;
        s.m.terminate(s.entry, Term::Ret);
        let container = s.finish();
        // SFI0 is the first part; its 8-byte feature mask sits right after the part header.
        let sfi0_pos = container.windows(4).position(|w| w == b"SFI0").unwrap();
        let features = u64::from_le_bytes(container[sfi0_pos + 8..sfi0_pos + 16].try_into().unwrap());
        assert_eq!(features & (0x1 | 0x1000 | 0x10_0000), 0);
    }

    /// A branch on an inversion of `c` (`xor c, true` either way round, `select c, false,
    /// true`, an inversion of one) branches on `c`, its targets swapped once per inversion;
    /// an inversion nothing else reads goes, one something reads stays.
    #[test]
    fn branches_on_inversions_branch_on_what_they_invert() {
        let (mut m, void, i1t, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.func_ty(void, vec![i1t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        let blocks: Vec<usize> = (0..5).map(|_| m.new_block()).collect();
        let [b1, b2, b3, b4, b5] = blocks[..] else { unreachable!() };
        let (k3, yes, no) = (m.i32(3), m.bool(true), m.bool(false));
        let x = m.call(0, src, vec![]);
        let c = m.cmp(0, pred::NE, k3, x);
        let not_c = m.bin(0, Bin::Xor, c, yes);
        let select_not = m.select(0, c, no, yes);
        let not_not = m.bin(0, Bin::Xor, yes, not_c);
        let read = m.bin(0, Bin::Xor, c, yes);
        m.call(0, sink, vec![read]);
        m.terminate(0, Term::CondBr(not_c, b1, b2));
        m.terminate(b1, Term::CondBr(select_not, b2, b3));
        m.terminate(b2, Term::CondBr(not_not, b3, b4));
        m.terminate(b3, Term::CondBr(read, b4, b5));
        m.terminate(b4, Term::Br(b5));
        m.terminate(b5, Term::Ret);

        m.uninvert_branches();

        let terms: Vec<_> = (0..4).map(|b| match m.blocks[b].term {
            Some(Term::CondBr(v, t, f)) => (v, t, f),
            other => panic!("{other:?}"),
        }).collect();
        assert_eq!(terms, [(c, b2, b1), (c, b3, b2), (c, b3, b4), (c, b5, b4)]);
        let body: Vec<V> = m.blocks[0].body.iter().map(|&i| V::Inst(i)).collect();
        for gone in [not_c, select_not, not_not] {
            assert!(!body.contains(&gone), "{gone:?} stayed");
        }
        assert!(body.contains(&read));
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    /// A branch on `select c2, (xor c1, true), true` of two integer compares branches on
    /// `select c2, c1, false` the other way round; of two ordered float compares of one lower
    /// side it stays (that `and` the driver folds so that a NaN passes).
    #[test]
    fn a_branch_on_two_compares_not_both_holding_branches_on_their_and() {
        let (mut m, _, _, i32t, f32t) = simple_module();
        let [isrc, fsrc] = [i32t, f32t].map(|t| {
            let ty = m.func_ty(t, vec![]);
            m.ptr(ty);
            m.function("src", ty, Some(Attr::NoUnwind), false)
        });
        let [b1, b2, b3] = [0; 3].map(|_| m.new_block());
        let (k3, k9, z, yes) = (m.i32(3), m.i32(9), m.f32(0), m.bool(true));
        let (x, f, g) = (m.call(0, isrc, vec![]), m.call(0, fsrc, vec![]), m.call(0, fsrc, vec![]));
        let (c1, c2) = (m.cmp(0, pred::UGT, x, k3), m.cmp(0, pred::ULT, x, k9));
        let n = m.bin(0, Bin::Xor, c1, yes);
        let not_both = m.select(0, c2, n, yes);
        m.terminate(0, Term::CondBr(not_both, b1, b2));
        let (d1, d2) = (m.cmp(b2, pred::OLT, z, f), m.cmp(b2, pred::OLT, z, g));
        let n = m.bin(b2, Bin::Xor, d1, yes);
        let shared = m.select(b2, d2, n, yes);
        m.terminate(b2, Term::CondBr(shared, b1, b3));
        m.terminate(b1, Term::Ret);
        m.terminate(b3, Term::Ret);

        m.uninvert_branches();

        let no = m.bool(false);
        let Some(Term::CondBr(V::Inst(a), t, e)) = m.blocks[0].term else { panic!() };
        assert!(matches!(m.insts[a as usize].op, Op::Select(c, y, f) if (c, y, f, t, e) == (c2, c1, no, b2, b1)));
        assert!(matches!(m.blocks[b2].term, Some(Term::CondBr(c, t, e)) if (c, t, e) == (shared, b1, b3)));
    }

    #[test]
    fn ands_of_ordered_compares_are_inversions_of_ors_of_unordered_ones() {
        let (mut m, void, _, i32t, f32t) = simple_module();
        let src_ty = m.func_ty(f32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.func_ty(void, vec![i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        let (zero, no, k0, k1) = (m.f32(0), m.bool(false), m.i32(0), m.i32(1));
        // `select (0 <= x1 & 1 != 0), 0 <= x2, false`, `and` 0 <= x3, selecting 1 or 0; and
        // `0 <= x1 & 1 != 0` alone, of one ordered compare, which stays
        let [c1, c2, c3] = [0; 3].map(|_| {
            let x = m.call(0, src, vec![]);
            m.cmp(0, pred::OLE, zero, x)
        });
        let int = m.cmp(0, pred::NE, k1, k0);
        let one = m.bin(0, Bin::And, c1, int);
        let two = m.select(0, one, c2, no);
        let all = m.bin(0, Bin::And, two, c3);
        let [r, s] = [all, one].map(|c| m.select(0, c, k1, k0));
        m.call(0, sink, vec![r]);
        m.call(0, sink, vec![s]);
        m.terminate(0, Term::Ret);

        m.unordered_ands();
        m.drop_dead();

        let ops: Vec<Op> = m.blocks[0].body.iter().map(|&i| m.insts[i as usize].op.clone()).collect();
        assert_eq!(ops.iter().filter(|op| matches!(op, Op::Bin(Bin::And, ..) | Op::Cmp(1..=7, ..))).count(), 2, "{ops:?}");
        let [V::Inst(r), V::Inst(s)] = [r, s] else { unreachable!() };
        let Op::Select(V::Inst(c), x, y) = m.insts[r as usize].op else { panic!() };
        assert_eq!((x, y), (k0, k1));
        assert!(matches!(m.insts[c as usize].op, Op::Bin(Bin::Or, ..)));
        assert!(matches!(m.insts[s as usize].op, Op::Select(c, x, y) if (c, x, y) == (one, k1, k0)));
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    /// `if 0 <= x1 { if 0 <= x2 { if 1 < x2 { if x2 > 0 { .. } } } }`: the second and the
    /// fourth branch, on a lower side that holds on the way, branch on the unordered
    /// inversions the other way round; the first, and the third of another lower side, stay.
    #[test]
    fn branches_on_ordered_compares_of_a_lower_side_held_branch_on_unordered_ones() {
        let (mut m, void, _, _, f32t) = simple_module();
        let src_ty = m.func_ty(f32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let (zero, one) = (m.f32(0), m.f32(1.0f32.to_bits()));
        let [b1, b2, b3, b4, end] = [0; 5].map(|_| m.new_block());
        let x1 = m.call(0, src, vec![]);
        let c1 = m.cmp(0, pred::OLE, zero, x1);
        m.terminate(0, Term::CondBr(c1, b1, end));
        let x2 = m.call(b1, src, vec![]);
        let c2 = m.cmp(b1, pred::OLE, zero, x2);
        m.terminate(b1, Term::CondBr(c2, b2, end));
        let c3 = m.cmp(b2, pred::OLT, one, x2);
        m.terminate(b2, Term::CondBr(c3, b3, end));
        let c4 = m.cmp(b3, pred::OGT, x2, zero);
        m.terminate(b3, Term::CondBr(c4, b4, end));
        m.terminate(b4, Term::Br(end));
        m.terminate(end, Term::Ret);
        let _ = void;

        m.unordered_ands();

        let cond = |m: &Module, b: usize| match m.term(b) {
            Some(Term::CondBr(V::Inst(c), x, y)) => (m.insts[c as usize].op.clone(), x, y),
            other => panic!("{other:?}"),
        };
        assert!(matches!(cond(&m, 0), (Op::Cmp(pred::OLE, a, b), x, y) if (a, b, x, y) == (zero, x1, b1, end)));
        assert!(matches!(cond(&m, b1), (Op::Cmp(pred::UGT, a, b), x, y) if (a, b, x, y) == (zero, x2, end, b2)));
        assert!(matches!(cond(&m, b2), (Op::Cmp(pred::OLT, ..), x, _) if x == b3));
        assert!(matches!(cond(&m, b3), (Op::Cmp(pred::ULE, a, b), x, y) if (a, b, x, y) == (x2, zero, end, b4)));
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn algebraic_identities_and_boolean_selects_that_stay_selects() {
        let (mut m, void, i1t, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let a = m.call(0, src, vec![k0]);
        let b = m.call(0, src, vec![k1]);
        let c = m.cmp(0, pred::NE, a, k0);
        let x = m.cmp(0, pred::NE, b, k0);
        let b_true = m.bool(true);
        let b_false = m.bool(false);

        let sub_self = m.bin(0, Bin::Sub, a, a);
        let xor_self = m.bin(0, Bin::Xor, a, a);
        let sel_not = m.select(0, c, b_false, b_true);
        let sel_or = m.select(0, c, b_true, x);
        let sel_and = m.select(0, c, x, b_false);
        let not_c = m.bin(0, Bin::Xor, c, b_true);
        let sel_flip = m.select(0, not_c, a, b);
        let sel_double_not = m.select(0, not_c, b_false, b_true);

        let sink_ty = m.func_ty(void, vec![i32t, i32t, i1t, i1t, i1t, i32t, i1t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(0, sink, vec![sub_self, xor_self, sel_not, sel_or, sel_and, sel_flip, sel_double_not]);
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(m.int_k(args[0]), Some((32, 0)));
        assert_eq!(m.int_k(args[1]), Some((32, 0)));
        // A boolean select with one constant arm stays a select.
        for (arg, arms) in [(args[2], (b_false, b_true)), (args[3], (b_true, x)), (args[4], (x, b_false))] {
            let V::Inst(i) = arg else { panic!("expected a select") };
            assert!(matches!(m.insts[i as usize].op, Op::Select(cc, t, f) if cc == c && (t, f) == arms));
        }
        let V::Inst(i_flip) = args[5] else { panic!("expected flipped Select inst") };
        assert!(matches!(m.insts[i_flip as usize].op, Op::Select(cc, tt, ff) if cc == c && tt == b && ff == a));
        assert_eq!(args[6], c);
    }

    #[test]
    fn constant_reassociation_across_widths_and_shifts() {
        let (mut m, void, _, i32t, _) = simple_module();
        let i16t = m.int(16);
        let i64t = m.int(64);
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);

        let x = m.call(0, src, vec![]);
        let x16 = m.cast(0, Cast::Trunc, x, i16t);
        let x64 = m.cast(0, Cast::ZExt, x, i64t);

        let k5 = m.i32(5);
        let k7 = m.i32(7);
        let k_neg5 = m.i32((-5i32) as u32);
        let k_ff0f = m.i32(0xFF0F);
        let k_0fff = m.i32(0x0FFF);
        let k_0f00 = m.i32(0x0F00);
        let k_00f0 = m.i32(0x00F0);
        let k4 = m.i32(4);
        let k28 = m.i32(28);
        let k32 = m.i32(32);

        // Add reassociation (normal + wrapping to 0 -> x).
        let add1 = m.bin(0, Bin::Add, x, k5);
        let add2 = m.bin(0, Bin::Add, add1, k7);
        let add_zero = m.bin(0, Bin::Add, add1, k_neg5);
        // i16 wraparound: (x16 + 0xFFFF) + 1 -> x16
        let k16_ffff = m.int_const(i16t, -1);
        let k16_1 = m.int_const(i16t, 1);
        let add16_1 = m.bin(0, Bin::Add, x16, k16_ffff);
        let add16_wrap = m.bin(0, Bin::Add, add16_1, k16_1);
        // i64 reassociation: (x64 + 10) + 20 -> x64 + 30
        let k64_10 = m.int_const(i64t, 10);
        let k64_20 = m.int_const(i64t, 20);
        let add64_1 = m.bin(0, Bin::Add, x64, k64_10);
        let add64_2 = m.bin(0, Bin::Add, add64_1, k64_20);

        // And / Or / Xor reassociation.
        let and1 = m.bin(0, Bin::And, x, k_ff0f);
        let and2 = m.bin(0, Bin::And, and1, k_0fff);
        let or1 = m.bin(0, Bin::Or, x, k_0f00);
        let or2 = m.bin(0, Bin::Or, or1, k_00f0);
        let xor1 = m.bin(0, Bin::Xor, x, k5);
        let xor2 = m.bin(0, Bin::Xor, xor1, k7);
        let xor_cancel = m.bin(0, Bin::Xor, xor1, k5);

        // Shl / LShr reassociation (in-bounds, sum >= bits -> 0, OOB untouched).
        let shl1 = m.bin(0, Bin::Shl, x, k4);
        let shl_ok = m.bin(0, Bin::Shl, shl1, k7);
        let shl_zero = m.bin(0, Bin::Shl, shl1, k28);
        let shl_oob = m.bin(0, Bin::Shl, shl1, k32);
        let lshr1 = m.bin(0, Bin::LShr, x, k4);
        let lshr_ok = m.bin(0, Bin::LShr, lshr1, k7);
        let lshr_zero = m.bin(0, Bin::LShr, lshr1, k28);

        let sink_ty = m.func_ty(
            void,
            vec![i32t, i32t, i16t, i64t, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i32t, i32t],
        );
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(
            0,
            sink,
            vec![
                add2, add_zero, add16_wrap, add64_2, and2, or2, xor2, xor_cancel, shl_ok, shl_zero, shl_oob, lshr_ok,
                lshr_zero,
            ],
        );
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        let expect_bin = |v: V, want_op: Bin, want_x: V, want_bits: u32, want_k: u64| {
            let V::Inst(i) = v else { panic!("expected inst, got {v:?}") };
            match m.insts[i as usize].op {
                Op::Bin(op, lhs, rhs) => {
                    assert_eq!(op, want_op);
                    assert_eq!(lhs, want_x);
                    assert_eq!(m.int_k(rhs), Some((want_bits, want_k)));
                }
                ref other => panic!("expected Bin({want_op:?}), got {other:?}"),
            }
        };
        expect_bin(args[0], Bin::Add, x, 32, 12);
        assert_eq!(args[1], x);
        assert_eq!(args[2], x16);
        expect_bin(args[3], Bin::Add, x64, 64, 30);
        expect_bin(args[4], Bin::And, x, 32, 0x0F0F);
        expect_bin(args[5], Bin::Or, x, 32, 0x0FF0);
        expect_bin(args[6], Bin::Xor, x, 32, 5 ^ 7);
        assert_eq!(args[7], x);
        expect_bin(args[8], Bin::Shl, x, 32, 11);
        assert_eq!(m.int_k(args[9]), Some((32, 0)));
        // OOB shift must not be folded.
        let V::Inst(oob_i) = args[10] else { panic!("expected unfolded OOB shift") };
        assert!(matches!(m.insts[oob_i as usize].op, Op::Bin(Bin::Shl, _, rhs) if m.int_k(rhs) == Some((32, 32))));
        expect_bin(args[11], Bin::LShr, x, 32, 11);
        assert_eq!(m.int_k(args[12]), Some((32, 0)));
    }

    #[test]
    fn redundant_shift_mask_elimination() {
        let (mut m, void, _, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);

        let x = m.call(0, src, vec![]);
        let k16 = m.i32(16);
        let k_ffff = m.i32(0xFFFF);
        let k_1ffff = m.i32(0x1_FFFF);
        let k_fffe = m.i32(0xFFFE);

        // And(LShr(x, 16), 0xFFFF) -> LShr(x, 16), plus superset mask, plus negative case 0xFFFE.
        let lshr = m.bin(0, Bin::LShr, x, k16);
        let red_and_exact = m.bin(0, Bin::And, lshr, k_ffff);
        let red_and_super = m.bin(0, Bin::And, k_1ffff, lshr);
        let keep_and = m.bin(0, Bin::And, lshr, k_fffe);

        // Shl(And(x, 0xFFFF), 16) -> Shl(x, 16), plus negative case 0xFFFE.
        let mask_ok = m.bin(0, Bin::And, x, k_ffff);
        let red_shl = m.bin(0, Bin::Shl, mask_ok, k16);
        let mask_narrow = m.bin(0, Bin::And, x, k_fffe);
        let keep_shl = m.bin(0, Bin::Shl, mask_narrow, k16);

        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(0, sink, vec![red_and_exact, red_and_super, keep_and, red_shl, keep_shl]);
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(args[0], lshr);
        assert_eq!(args[1], lshr);
        assert_eq!(args[2], keep_and);
        let V::Inst(shl_i) = args[3] else { panic!("expected Shl inst") };
        assert!(matches!(m.insts[shl_i as usize].op, Op::Bin(Bin::Shl, lhs, rhs) if lhs == x && rhs == k16));
        let V::Inst(keep_shl_i) = args[4] else { panic!("expected Shl inst") };
        assert!(matches!(m.insts[keep_shl_i as usize].op, Op::Bin(Bin::Shl, lhs, _) if lhs == mask_narrow));
    }

    #[test]
    fn commutative_cse_and_binary_i32_folding() {
        let (mut m, void, i1t, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![i32t]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        m.ptr(bin_ty);
        let f_bin = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k5 = m.i32(5);
        let k_neg1 = m.i32(u32::MAX);
        let op_imax = m.i32(37);
        let op_imin = m.i32(38);
        let op_umax = m.i32(39);
        let op_umin = m.i32(40);

        let a = m.call(0, src, vec![k0]);
        let b = m.call(0, src, vec![k1]);

        // Commutative Cmp CSE: EQ(a,b)==EQ(b,a) and IULT(a,b)==IUGT(b,a).
        let eq1 = m.cmp(0, pred::EQ, a, b);
        let eq2 = m.cmp(0, pred::EQ, b, a);
        let lt1 = m.cmp(0, pred::IULT, a, b);
        let gt1 = m.cmp(0, pred::IUGT, b, a);

        // Commutative dx.op.binary.i32 CSE: IMax(a,b)==IMax(b,a).
        let imax1 = m.call(0, f_bin, vec![op_imax, a, b]);
        let imax2 = m.call(0, f_bin, vec![op_imax, b, a]);

        // Self-identity: UMin(a, a) -> a.
        let umin_self = m.call(0, f_bin, vec![op_umin, a, a]);

        // Constant folding for IMax/IMin/UMax/UMin (-1 vs 5 distinguishes signed/unsigned).
        let c_imax = m.call(0, f_bin, vec![op_imax, k_neg1, k5]);
        let c_imin = m.call(0, f_bin, vec![op_imin, k_neg1, k5]);
        let c_umax = m.call(0, f_bin, vec![op_umax, k_neg1, k5]);
        let c_umin = m.call(0, f_bin, vec![op_umin, k_neg1, k5]);

        let sink_ty = m.func_ty(
            void,
            vec![i1t, i1t, i1t, i1t, i32t, i32t, i32t, i32t, i32t, i32t, i32t],
        );
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(
            0,
            sink,
            vec![eq1, eq2, lt1, gt1, imax1, imax2, umin_self, c_imax, c_imin, c_umax, c_umin],
        );
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | REUSE | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(args[0], args[1]);
        assert_eq!(args[2], args[3]);
        assert_eq!(args[4], args[5]);
        assert_eq!(args[6], a);
        assert_eq!(m.int_k(args[7]), Some((32, 5)));
        assert_eq!(m.int_k(args[8]), Some((32, u64::from(u32::MAX))));
        assert_eq!(m.int_k(args[9]), Some((32, u64::from(u32::MAX))));
        assert_eq!(m.int_k(args[10]), Some((32, 5)));
    }

    #[test]
    fn guards_false_arm_reads_through_select() {
        let (mut m, void, _, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let [a, b, old1, old2] = [(); 4].map(|()| m.call(0, src, vec![]));
        let k0 = m.i32(0);
        let g = m.cmp(0, pred::NE, a, k0);
        // Else-arm chain: s1 = select(g, old1, x); y = b * s1; s2 = select(g, old2, y).
        let x = m.bin(0, Bin::Add, a, b);
        let s1 = m.select(0, g, old1, x);
        let y = m.bin(0, Bin::Mul, b, s1);
        let s2 = m.select(0, g, old2, y);
        // Mixed-arm value: read on both true and false arms of g -> must NOT read through.
        let s_mix = m.select(0, g, a, b);
        let z = m.bin(0, Bin::Xor, s_mix, a);
        let s3 = m.select(0, g, z, z);
        m.call(0, sink, vec![s2, s3]);
        m.terminate(0, Term::Ret);

        m.optimise(GUARDS | DEAD);

        let V::Inst(yi) = y else { unreachable!() };
        assert!(matches!(m.insts[yi as usize].op, Op::Bin(Bin::Mul, _, r) if r == x));
        assert!(!m.blocks[0].body.iter().any(|&i| V::Inst(i) == s1));
        let V::Inst(zi) = z else { unreachable!() };
        assert!(matches!(m.insts[zi as usize].op, Op::Bin(Bin::Xor, r, _) if r == s_mix));
    }

    /// Known zero bits through a shift by a masked constant (as `v_lshl_add_u32` lowers), a
    /// difference, an exclusive or, an unsigned minimum and a lane's value of a wave.
    #[test]
    fn known_zero_bits_see_masked_shifts_differences_minima_and_lanes() {
        let (mut m, _, _, i32t, _) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        let bin_ty = m.func_ty(i32t, vec![i32t, i32t, i32t]);
        let lane_ty = m.func_ty(i32t, vec![i32t, i32t]);
        for t in [src_ty, bin_ty, lane_ty] {
            m.ptr(t);
        }
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let binary = m.function("dx.op.binary.i32", bin_ty, Some(Attr::ReadNone), false);
        let first = m.function("dx.op.waveReadLaneFirst.i32", lane_ty, Some(Attr::NoUnwind), false);
        let (x, y) = (m.call(0, src, vec![]), m.call(0, src, vec![]));
        let [k2, k3, k31, umin, op_first] = [2, 3, 31, 40, 118].map(|k| m.i32(k));
        let two = m.bin(0, Bin::And, k2, k31);
        let (xs, ys) = (m.bin(0, Bin::Shl, x, two), m.bin(0, Bin::Shl, y, two));
        let three = m.bin(0, Bin::Or, k2, k3);
        let x8 = m.bin(0, Bin::Shl, x, three);
        let down = m.bin(0, Bin::LShr, x8, k3);
        let diff = m.bin(0, Bin::Sub, xs, ys);
        let either = m.bin(0, Bin::Xor, diff, xs);
        let least = m.call(0, binary, vec![umin, either, ys]);
        let lane = m.call(0, first, vec![op_first, least]);
        for v in [xs, x8, diff, either, least, lane] {
            assert_eq!(m.known_zero_bits(v, 8) & 3, 3, "{v:?}");
        }
        assert_eq!(m.known_zero_bits(x8, 8) & 7, 7);
        assert_eq!(m.known_zero_bits(down, 8) >> 29, 7);
    }

    #[test]
    fn known_zero_bits_and_pack_unpack_roundtrip() {
        let (mut m, void, _, i32t, f32t) = simple_module();
        let i16t = m.int(16);
        let f16t = m.half();
        let src_ty = m.func_ty(i32t, vec![]);
        let fsrc_ty = m.func_ty(f32t, vec![]);
        let f32_to_f16_ty = m.func_ty(i32t, vec![i32t, f32t]);
        let f16_to_f32_ty = m.func_ty(f32t, vec![i32t, i32t]);
        let tert_ty = m.func_ty(i32t, vec![i32t, i32t, i32t, i32t]);
        for t in [src_ty, fsrc_ty, f32_to_f16_ty, f16_to_f32_ty, tert_ty] {
            m.ptr(t);
        }
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let fsrc = m.function("fsrc", fsrc_ty, Some(Attr::NoUnwind), false);
        let f_to16 = m.function("dx.op.legacyF32ToF16", f32_to_f16_ty, Some(Attr::ReadNone), false);
        let f_to32 = m.function("dx.op.legacyF16ToF32", f16_to_f32_ty, Some(Attr::ReadNone), false);
        let f_tert = m.function("dx.op.tertiary.i32", tert_ty, Some(Attr::ReadNone), false);

        let x = m.call(0, src, vec![]);
        let y = m.call(0, src, vec![]);
        let fx = m.call(0, fsrc, vec![]);
        let lo16 = m.cast(0, Cast::Trunc, x, i16t);
        let hi16 = m.cast(0, Cast::Trunc, y, i16t);
        let zlo = m.cast(0, Cast::ZExt, lo16, i32t);
        let zhi = m.cast(0, Cast::ZExt, hi16, i32t);

        let k0 = m.i32(0);
        let k4 = m.i32(4);
        let k8 = m.i32(8);
        let k10 = m.i32(10);
        let k16 = m.i32(16);
        let k_ff = m.i32(0xFF);
        let k_ffff = m.i32(0xFFFF);
        let k_neg4 = m.i32((-4i32) as u32);
        let op_ubfe = m.i32(52);
        let op_to16 = m.i32(130);
        let op_to32 = m.i32(131);

        // Rule 1 + 2: And(zext, 0xFFFF), And(legacyF32ToF16, 0xFFFF), And(UBfe(8), 0xFF), And(x*16+4, -4)
        let r_zext = m.bin(0, Bin::And, zlo, k_ffff);
        let h16 = m.call(0, f_to16, vec![op_to16, fx]);
        let r_to16 = m.bin(0, Bin::And, h16, k_ffff);
        let ubfe = m.call(0, f_tert, vec![op_ubfe, k8, k0, x]);
        let r_ubfe = m.bin(0, Bin::And, ubfe, k_ff);
        let mul16 = m.bin(0, Bin::Mul, x, k16);
        let addr = m.bin(0, Bin::Add, mul16, k4);
        let r_align = m.bin(0, Bin::And, addr, k_neg4);

        // Rules 3, 5, 6, 7: 16-bit pack/unpack roundtrip
        let hi_shl = m.bin(0, Bin::Shl, zhi, k16);
        let packed = m.bin(0, Bin::Or, zlo, hi_shl);
        let unpack_lo_and = m.bin(0, Bin::And, packed, k_ffff);
        let unpack_lo_trunc = m.cast(0, Cast::Trunc, packed, i16t);
        let unpack_hi = m.bin(0, Bin::LShr, packed, k16);
        let unpack_hi_trunc = m.cast(0, Cast::Trunc, unpack_hi, i16t);

        // Rule 4: Trunc(And(x, 0xFFFF)) -> Trunc(x)
        let x_masked = m.bin(0, Bin::And, x, k_ffff);
        let trunc_masked = m.cast(0, Cast::Trunc, x_masked, i16t);

        // Rule 8: Bitcast(Const(i16), Half) -> f16
        let c16 = m.int_const(i16t, 0x3C00);
        let bc_half = m.cast(0, Cast::Bitcast, c16, f16t);

        // Rule 9: legacyF16ToF32(And(x, 0xFFFF)) -> legacyF16ToF32(x)
        let f16_from_masked = m.call(0, f_to32, vec![op_to32, x_masked]);

        // Rule 10: Sub(Add(x, k1), k2) -> Add(x, k1 - k2) / x
        let add10 = m.bin(0, Bin::Add, x, k10);
        let sub4 = m.bin(0, Bin::Sub, add10, k4);
        let sub10 = m.bin(0, Bin::Sub, add10, k10);

        let sink_ty = m.func_ty(
            void,
            vec![i32t, i32t, i32t, i32t, i32t, i16t, i32t, i16t, i16t, f16t, f32t, i32t, i32t],
        );
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(
            0,
            sink,
            vec![
                r_zext,
                r_to16,
                r_ubfe,
                r_align,
                unpack_lo_and,
                unpack_lo_trunc,
                unpack_hi,
                unpack_hi_trunc,
                trunc_masked,
                bc_half,
                f16_from_masked,
                sub4,
                sub10,
            ],
        );
        m.terminate(0, Term::Ret);

        m.optimise(FOLD | DEAD);

        let args = m.blocks[0]
            .body
            .iter()
            .find_map(|&i| match &m.insts[i as usize].op {
                Op::Call(f, a) if m.funcs[*f as usize].name == "sink" => Some(a.clone()),
                _ => None,
            })
            .unwrap();
        assert_eq!(args[0], zlo);
        assert_eq!(args[1], h16);
        assert_eq!(args[2], ubfe);
        assert_eq!(args[3], addr);
        assert_eq!(args[4], zlo);
        assert_eq!(args[5], lo16);
        assert_eq!(args[6], zhi);
        assert_eq!(args[7], hi16);
        let V::Inst(ti) = args[8] else { panic!("expected Trunc inst") };
        assert!(matches!(m.insts[ti as usize].op, Op::Cast(Cast::Trunc, s) if s == x));
        assert_eq!(args[9], m.f16(0x3C00));
        let V::Inst(fi) = args[10] else { panic!("expected Call inst") };
        assert!(matches!(&m.insts[fi as usize].op, Op::Call(_, a) if a[1] == x));
        let V::Inst(si) = args[11] else { panic!("expected Add inst") };
        assert!(matches!(m.insts[si as usize].op, Op::Bin(Bin::Add, s, k) if s == x && m.int_k(k) == Some((32, 6))));
        assert_eq!(args[12], x);
    }

    #[test]
    fn float_joins_preserve_bits_on_loop_edges_and_keep_mixed_uses_integer() {
        for mixed in [false, true] {
            let (mut m, void, cond, int, float) = simple_module();
            let source_ty = m.func_ty(float, vec![]);
            let test_ty = m.func_ty(cond, vec![]);
            let sink_ty = m.func_ty(void, vec![float, int]);
            for ty in [source_ty, test_ty, sink_ty] {
                m.ptr(ty);
            }
            let source = m.function("source", source_ty, Some(Attr::NoUnwind), false);
            let test = m.function("test", test_ty, Some(Attr::NoUnwind), false);
            let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
            let body = m.new_block();
            let end = m.new_block();
            let x = m.call(0, source, vec![]);
            let bits = m.cast(0, Cast::Bitcast, x, int);
            let neg_zero = m.i32(0x8000_0000);
            let nan = m.i32(0x7fc0_4321);
            m.terminate(0, Term::Br(body));
            let phi = m.phi(body, int);
            let g = m.call(body, test, vec![]);
            let a = m.select(body, g, bits, phi);
            let b = m.select(body, g, nan, a);
            m.set_phi(phi, vec![(neg_zero, 0), (b, body)]);
            m.terminate(body, Term::CondBr(g, body, end));
            let out = m.cast(end, Cast::Bitcast, b, float);
            m.call(end, sink, vec![out, if mixed { a } else { bits }]);
            m.terminate(end, Term::Ret);
            assert_eq!(m.float_joins(), !mixed);
            m.drop_dead();
            for v in [phi, a, b] {
                assert_eq!(m.type_of(v), if mixed { int } else { float });
            }
            if !mixed {
                let V::Inst(p) = phi else { unreachable!() };
                let V::Inst(s) = b else { unreachable!() };
                let z = m.f32(0x8000_0000);
                let n = m.f32(0x7fc0_4321);
                assert!(matches!(&m.insts[p as usize].op, Op::Phi(xs) if xs[0].0 == z));
                assert!(matches!(m.insts[s as usize].op, Op::Select(_, t, _) if t == n));
                assert!(!m.blocks[end].body.iter().any(|&i| V::Inst(i) == out));
            }
        }
    }

    #[test]
    fn pick_raw_load_types_rewrites_float_majority_and_preserves_int_and_mixed() {
        let (mut m, void, _i1t, i32t, f32t) = simple_module();
        let i8t = m.int(8);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret_i32 = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let f_h_ty = m.func_ty(handle_ty, vec![i32t]);
        m.ptr(f_h_ty);
        let f_h = m.function("dx.op.fakeHandle", f_h_ty, Some(Attr::ReadNone), false);

        let f_load_ty = m.func_ty(res_ret_i32, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        m.ptr(f_load_ty);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);

        let k0 = m.i32(0);
        let k1 = m.i32(1);
        let k4 = m.i32(4);
        let k16 = m.i32(16);
        let k32 = m.i32(32);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let h = m.call(0, f_h, vec![k0]);

        // Load A (float-only: 2 float lanes + lane 4 status) -> rewrite to .f32, drop bitcasts.
        let r_a = m.call(0, f_load, vec![op_load, h, k0, undef, mask15, k4]);
        let a0 = m.extract(0, r_a, 0);
        let a1 = m.extract(0, r_a, 1);
        let a_status = m.extract(0, r_a, 4);
        let a0_f = m.cast(0, Cast::Bitcast, a0, f32t);
        let a1_f = m.cast(0, Cast::Bitcast, a1, f32t);
        let a_sum = m.bin(0, Bin::Add, a0_f, a1_f);

        // Load B (tie: 1 float lane, 1 int lane) -> keep .i32.
        let r_b = m.call(0, f_load, vec![op_load, h, k16, undef, mask15, k4]);
        let b0 = m.extract(0, r_b, 0);
        let b1 = m.extract(0, r_b, 1);
        let b0_f = m.cast(0, Cast::Bitcast, b0, f32t);
        let b1_i = m.bin(0, Bin::Add, b1, k1);

        // Load C (mixed: lanes 0 & 1 float-only, lane 2 used as both f32 and i32) -> rewrite to .f32,
        // drop all i32->f32 bitcasts, insert one f32->i32 bitcast for lane 2's int use.
        let r_c = m.call(0, f_load, vec![op_load, h, k32, undef, mask15, k4]);
        let c0 = m.extract(0, r_c, 0);
        let c1 = m.extract(0, r_c, 1);
        let c2 = m.extract(0, r_c, 2);
        let c0_f = m.cast(0, Cast::Bitcast, c0, f32t);
        let c1_f = m.cast(0, Cast::Bitcast, c1, f32t);
        let c2_f = m.cast(0, Cast::Bitcast, c2, f32t);
        let c_fsum = m.bin(0, Bin::Add, c0_f, c1_f);
        let c_fsum2 = m.bin(0, Bin::Add, c_fsum, c2_f);
        let c2_i = m.bin(0, Bin::Add, c2, k1);

        let sink_ty = m.func_ty(void, vec![f32t, i32t, f32t, i32t, f32t, i32t]);
        m.ptr(sink_ty);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        m.call(0, sink, vec![a_sum, a_status, b0_f, b1_i, c_fsum2, c2_i]);
        m.terminate(0, Term::Ret);

        m.optimise(MODULE);

        fn call_name(m: &Module, v: V) -> &str {
            let V::Inst(i) = v else { panic!("expected inst") };
            let Op::Call(f, _) = &m.insts[i as usize].op else { panic!("expected call") };
            m.funcs[*f as usize].name.as_str()
        }
        assert_eq!(call_name(&m, r_a), "dx.op.rawBufferLoad.f32");
        assert_eq!(call_name(&m, r_b), "dx.op.rawBufferLoad.i32");
        assert_eq!(call_name(&m, r_c), "dx.op.rawBufferLoad.f32");

        // Lane 4 status extract stays i32; rewritten data extracts become f32.
        assert_eq!(m.type_of(a0), f32t);
        assert_eq!(m.type_of(a1), f32t);
        assert_eq!(m.type_of(a_status), i32t);
        assert_eq!(m.type_of(b0), i32t);
        assert_eq!(m.type_of(c0), f32t);
        assert_eq!(m.type_of(c1), f32t);
        assert_eq!(m.type_of(c2), f32t);

        // Load A's fadd uses extracts directly (no bitcasts).
        let V::Inst(a_sum_i) = a_sum else { unreachable!() };
        assert!(matches!(&m.insts[a_sum_i as usize].op, Op::Bin(Bin::Add, x, y) if *x == a0 && *y == a1));

        // Load C's fadd uses c2 directly, while c2_i uses a new f32->i32 bitcast of c2.
        let V::Inst(c_fsum2_i) = c_fsum2 else { unreachable!() };
        assert!(matches!(&m.insts[c_fsum2_i as usize].op, Op::Bin(Bin::Add, _, y) if *y == c2));
        let V::Inst(c2_i_idx) = c2_i else { unreachable!() };
        let Op::Bin(Bin::Add, V::Inst(fb), _) = &m.insts[c2_i_idx as usize].op else {
            panic!("expected fallback bitcast in c2_i");
        };
        assert_eq!(m.insts[*fb as usize].ty, i32t);
        assert!(matches!(&m.insts[*fb as usize].op, Op::Cast(Cast::Bitcast, src) if *src == c2));

        // Module serializes cleanly to valid bitcode.
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn fixed_cse_deduplicates_slot_memory_across_stores_and_blocks() {
        let (mut m, void, i1t, i32t, _f32t) = simple_module();
        let i8t = m.int(8);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let f_store_ty = m.func_ty(void, vec![i32t, handle_ty, i32t, i32t, i32t, i32t, i32t, i32t, i8t, i32t]);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        for t in [f_bind_ty, f_ann_ty, f_load_ty, f_store_ty, sink_ty] {
            m.ptr(t);
        }
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let f_store = m.function("dx.op.rawBufferStore.i32", f_store_ty, Some(Attr::NoUnwind), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b1 = m.new_block();
        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let slot_mem = m.i32(u32::from(crate::emit::shader::SLOT_MEMORY));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let uav_cls = m.i8(1);
        let bind_mem = m.aggregate(bind_ty, &[slot_mem, slot_mem, space, srv_cls]);
        let bind_uav = m.aggregate(bind_ty, &[c1, c1, space, uav_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let op_bind = m.i32(217);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let op_store = m.i32(140);
        let b_false = m.bool(false);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);

        let h_mem_raw = m.call(0, f_bind, vec![op_bind, bind_mem, slot_mem, b_false]);
        let h_mem = m.call(0, f_ann, vec![op_ann, h_mem_raw, props]);
        let h_uav_raw = m.call(0, f_bind, vec![op_bind, bind_uav, c1, b_false]);
        let h_uav = m.call(0, f_ann, vec![op_ann, h_uav_raw, props]);

        let r0 = m.call(0, f_load, vec![op_load, h_mem, c0, undef, mask1, c4]);
        let v0 = m.extract(0, r0, 0);
        // Intervening buffer store in block 0; SLOT_MEMORY is still immutable across blocks.
        m.call(0, f_store, vec![op_store, h_uav, c0, undef, v0, undef, undef, undef, mask1, c4]);
        m.terminate(0, Term::Br(b1));

        let r1 = m.call(b1, f_load, vec![op_load, h_mem, c0, undef, mask1, c4]);
        let v1 = m.extract(b1, r1, 0);
        m.call(b1, sink, vec![v0, v1]);
        m.terminate(b1, Term::Ret);

        m.optimise(FIXED | REUSE | DEAD);

        let load_count = m.blocks.iter().flat_map(|blk| &blk.body).filter(|&&i| {
            matches!(&m.insts[i as usize].op, Op::Call(f, _) if m.funcs[*f as usize].name == "dx.op.rawBufferLoad.i32")
        }).count();
        assert_eq!(load_count, 1, "SLOT_MEMORY load in dominated block should be CSE'd even with buffer stores");
    }

    #[test]
    fn narrow_raw_load_masks_shrinks_unused_trailing_lanes() {
        let (mut m, void, _i1t, i32t, _f32t) = simple_module();
        let i8t = m.int(8);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let f_h_ty = m.func_ty(handle_ty, vec![i32t]);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let sink_ty = m.func_ty(void, vec![i32t, i32t, i32t, i32t]);
        for t in [f_h_ty, f_load_ty, sink_ty] {
            m.ptr(t);
        }
        let f_h = m.function("dx.op.fakeHandle", f_h_ty, Some(Attr::ReadNone), false);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let k0 = m.i32(0);
        let k4 = m.i32(4);
        let k16 = m.i32(16);
        let k32 = m.i32(32);
        let op_load = m.i32(139);
        let undef = m.undef(i32t);
        let mask15 = m.i8(15);
        let h = m.call(0, f_h, vec![k0]);

        // Load A: only lane 0 extracted -> mask narrows 15 -> 1.
        let r_a = m.call(0, f_load, vec![op_load, h, k0, undef, mask15, k4]);
        let a0 = m.extract(0, r_a, 0);

        // Load B: lane 1 extracted -> mask narrows 15 -> 3.
        let r_b = m.call(0, f_load, vec![op_load, h, k16, undef, mask15, k4]);
        let b1 = m.extract(0, r_b, 1);

        // Load C: lane 3 extracted -> mask stays 15.
        let r_c = m.call(0, f_load, vec![op_load, h, k32, undef, mask15, k4]);
        let c3 = m.extract(0, r_c, 3);

        // Load D: status (lane 4) extracted -> mask must stay 15 (CheckAccessFullyMapped covers all lanes).
        let k48 = m.i32(48);
        let r_d = m.call(0, f_load, vec![op_load, h, k48, undef, mask15, k4]);
        let d4 = m.extract(0, r_d, 4);

        // Load E: lane 0 + status (lane 4) extracted -> mask must stay 15.
        let k64 = m.i32(64);
        let r_e = m.call(0, f_load, vec![op_load, h, k64, undef, mask15, k4]);
        let e0 = m.extract(0, r_e, 0);
        let e4 = m.extract(0, r_e, 4);
        let d4_e = m.bin(0, Bin::Add, d4, e0);
        let d4_e = m.bin(0, Bin::Add, d4_e, e4);

        m.call(0, sink, vec![a0, b1, c3, d4_e]);
        m.terminate(0, Term::Ret);

        m.optimise(DEAD);

        let mask_of = |v: V| -> u64 {
            let V::Inst(i) = v else { unreachable!() };
            let Op::Call(_, args) = &m.insts[i as usize].op else { unreachable!() };
            m.int_k(args[4]).unwrap().1
        };
        assert_eq!(mask_of(r_a), 1);
        assert_eq!(mask_of(r_b), 3);
        assert_eq!(mask_of(r_c), 15);
        assert_eq!(mask_of(r_d), 15);
        assert_eq!(mask_of(r_e), 15);
    }

    #[test]
    fn licm_hoists_invariant_pure_and_header_fixed_reads_but_not_conditional_heap_handles() {
        let (mut m, void, i1t, i32t, _f32t) = simple_module();
        let i8t = m.int(8);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let src_ty = m.func_ty(i32t, vec![]);
        let sink_ty = m.func_ty(void, vec![i32t, handle_ty]);
        for t in [f_bind_ty, f_heap_ty, f_ann_ty, f_load_ty, src_ty, sink_ty] {
            m.ptr(t);
        }
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b_hdr = m.new_block();
        let b_cond = m.new_block();
        let b_latch = m.new_block();
        let b_exit = m.new_block();

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let b_false = m.bool(false);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);

        let base = m.call(0, src, vec![]);
        let lim = m.call(0, src, vec![]);
        m.terminate(0, Term::Br(b_hdr));

        // Loop header: invariant handle + fixed_read + pure ALU should all hoist to entry (0).
        let iv = m.phi(b_hdr, i32t);
        let h_raw = m.call(b_hdr, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_ann = m.call(b_hdr, f_ann, vec![op_ann, h_raw, props]);
        let r_tbl = m.call(b_hdr, f_load, vec![op_load, h_ann, base, undef, mask1, c4]);
        let v_tbl = m.extract(b_hdr, r_tbl, 0);
        let inv_alu = m.bin(b_hdr, Bin::Add, v_tbl, c4);
        let do_cond = m.cmp(b_hdr, pred::NE, iv, c0);
        m.terminate(b_hdr, Term::CondBr(do_cond, b_cond, b_latch));

        // Conditional block inside loop: createHandleFromHeap must NOT be hoisted speculatively!
        let h_cond = m.call(b_cond, f_heap, vec![op_heap, base, b_false, b_false]);
        m.call(b_cond, sink, vec![inv_alu, h_cond]);
        m.terminate(b_cond, Term::Br(b_latch));

        let next = m.bin(b_latch, Bin::Add, iv, c1);
        let cont = m.cmp(b_latch, pred::IULT, next, lim);
        m.set_phi(iv, vec![(c0, 0), (next, b_latch)]);
        m.terminate(b_latch, Term::CondBr(cont, b_hdr, b_exit));

        m.terminate(b_exit, Term::Ret);

        m.optimise(MODULE);

        let in_block = |b: usize, v: V| -> bool {
            let V::Inst(i) = v else { return false };
            m.blocks[b].body.contains(&i)
        };
        assert!(in_block(0, h_raw), "header createHandleFromBinding should hoist to preheader");
        assert!(in_block(0, h_ann), "header annotateHandle should hoist to preheader");
        assert!(in_block(0, r_tbl), "header fixed_read should hoist to preheader");
        assert!(in_block(0, inv_alu), "invariant ALU should hoist to preheader");
        assert!(in_block(b_cond, h_cond), "conditional createHandleFromHeap must NOT hoist speculatively");
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn licm_does_not_hoist_reads_or_heap_handles_into_conditional_preheader() {
        let (mut m, void, i1t, i32t, _f32t) = simple_module();
        let i8t = m.int(8);
        let ptr_i8 = m.ptr(i8t);
        let handle_ty = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let bind_ty = m.named_struct("dx.types.ResBind", vec![i32t, i32t, i32t, i8t]);
        let props_ty = m.named_struct("dx.types.ResourceProperties", vec![i32t, i32t]);
        let res_ret = m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);

        let f_bind_ty = m.func_ty(handle_ty, vec![i32t, bind_ty, i32t, i1t]);
        let f_heap_ty = m.func_ty(handle_ty, vec![i32t, i32t, i1t, i1t]);
        let f_ann_ty = m.func_ty(handle_ty, vec![i32t, handle_ty, props_ty]);
        let f_load_ty = m.func_ty(res_ret, vec![i32t, handle_ty, i32t, i32t, i8t, i32t]);
        let src_ty = m.func_ty(i32t, vec![]);
        let sink_ty = m.func_ty(void, vec![i32t, handle_ty]);
        for t in [f_bind_ty, f_heap_ty, f_ann_ty, f_load_ty, src_ty, sink_ty] {
            m.ptr(t);
        }
        let f_bind = m.function("dx.op.createHandleFromBinding", f_bind_ty, Some(Attr::ReadNone), false);
        let f_heap = m.function("dx.op.createHandleFromHeap", f_heap_ty, Some(Attr::ReadNone), false);
        let f_ann = m.function("dx.op.annotateHandle", f_ann_ty, Some(Attr::ReadNone), false);
        let f_load = m.function("dx.op.rawBufferLoad.i32", f_load_ty, Some(Attr::ReadOnly), false);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let b_hdr = m.new_block();
        let b_exit = m.new_block();

        let c0 = m.i32(0);
        let c1 = m.i32(1);
        let c4 = m.i32(4);
        let c11 = m.i32(11);
        let slot_tbl = m.i32(u32::from(SLOT_TABLES));
        let space = m.i32(ROOT_CBV_SPACE);
        let srv_cls = m.i8(0);
        let bind_tbl = m.aggregate(bind_ty, &[slot_tbl, slot_tbl, space, srv_cls]);
        let props = m.aggregate(props_ty, &[c11, c0]);
        let op_bind = m.i32(217);
        let op_heap = m.i32(218);
        let op_ann = m.i32(216);
        let op_load = m.i32(139);
        let b_false = m.bool(false);
        let undef = m.undef(i32t);
        let mask1 = m.i8(1);

        let base = m.call(0, src, vec![]);
        let lim = m.call(0, src, vec![]);
        // Conditional entry into loop header: entry (0) is NOT an unconditional preheader!
        let enter = m.cmp(0, pred::NE, lim, c0);
        m.terminate(0, Term::CondBr(enter, b_hdr, b_exit));

        let iv = m.phi(b_hdr, i32t);
        let h_raw = m.call(b_hdr, f_bind, vec![op_bind, bind_tbl, slot_tbl, b_false]);
        let h_ann = m.call(b_hdr, f_ann, vec![op_ann, h_raw, props]);
        let r_tbl = m.call(b_hdr, f_load, vec![op_load, h_ann, base, undef, mask1, c4]);
        let v_tbl = m.extract(b_hdr, r_tbl, 0);
        let h_heap = m.call(b_hdr, f_heap, vec![op_heap, base, b_false, b_false]);
        let div = m.bin(b_hdr, Bin::UDiv, base, lim);
        let sdiv = m.bin(b_hdr, Bin::SDiv, base, lim);
        let sum = m.bin(b_hdr, Bin::Add, v_tbl, div);
        let sum = m.bin(b_hdr, Bin::Add, sum, sdiv);
        m.call(b_hdr, sink, vec![sum, h_heap]);
        let next = m.bin(b_hdr, Bin::Add, iv, c1);
        let cont = m.cmp(b_hdr, pred::IULT, next, lim);
        m.set_phi(iv, vec![(c0, 0), (next, b_hdr)]);
        m.terminate(b_hdr, Term::CondBr(cont, b_hdr, b_exit));

        m.terminate(b_exit, Term::Ret);

        m.optimise(MODULE);

        let in_block = |b: usize, v: V| -> bool {
            let V::Inst(i) = v else { return false };
            m.blocks[b].body.contains(&i)
        };
        assert!(in_block(b_hdr, r_tbl), "fixed_read must NOT hoist into a CondBr preheader");
        assert!(in_block(b_hdr, h_heap), "createHandleFromHeap must NOT hoist into a CondBr preheader");
        assert!(in_block(b_hdr, div), "UDiv must NOT hoist into a CondBr preheader");
        assert!(in_block(b_hdr, sdiv), "SDiv must NOT hoist into a CondBr preheader");
        assert!(m.write().starts_with(b"BC\xC0\xDE"));
    }

    #[test]
    fn licm_does_not_split_a_loop_exit_into_the_next_header() {
        let (mut m, void, _i1t, i32t, _f32t) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        let sink_ty = m.func_ty(void, vec![i32t, i32t]);
        for t in [src_ty, sink_ty] {
            m.ptr(t);
        }
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);
        let (h1, h2, exit) = (m.new_block(), m.new_block(), m.new_block());
        let (c0, c1) = (m.i32(0), m.i32(1));
        let a = m.call(0, src, vec![]);
        let lim = m.call(0, src, vec![]);
        m.terminate(0, Term::Br(h1));

        let i = m.phi(h1, i32t);
        let i2 = m.bin(h1, Bin::Add, i, c1);
        let again = m.cmp(h1, pred::IULT, i2, lim);
        m.set_phi(i, vec![(c0, 0), (i2, h1)]);
        m.terminate(h1, Term::CondBr(again, h1, h2));

        let j = m.phi(h2, i32t);
        let inv = m.bin(h2, Bin::Add, a, lim);
        m.call(h2, sink, vec![j, inv]);
        let j2 = m.bin(h2, Bin::Add, j, c1);
        let more = m.cmp(h2, pred::IULT, j2, a);
        m.set_phi(j, vec![(i2, h1), (j2, h2)]);
        m.terminate(h2, Term::CondBr(more, h2, exit));
        m.terminate(exit, Term::Ret);

        m.optimise(MODULE);
        assert!(
            matches!(m.blocks[h1].term, Some(Term::CondBr(_, t, f)) if t == h1 && f == h2),
            "LICM must NOT split a CondBr loop exit into a new preheader block (AMD driver bug)"
        );
    }

    #[test]
    fn licm_does_not_hoist_derivatives_out_of_loops() {
        let (mut m, void, _i1t, i32t, f32t) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        let fsrc_ty = m.func_ty(f32t, vec![]);
        let unary_ty = m.func_ty(f32t, vec![i32t, f32t]);
        let sink_ty = m.func_ty(void, vec![f32t]);
        for t in [src_ty, fsrc_ty, unary_ty, sink_ty] {
            m.ptr(t);
        }
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let fsrc = m.function("fsrc", fsrc_ty, Some(Attr::NoUnwind), false);
        let unary = m.function("dx.op.unary.f32", unary_ty, Some(Attr::ReadNone), false);
        let sink = m.function("sink", sink_ty, Some(Attr::NoUnwind), false);

        let (b_hdr, b_cond, b_latch, b_exit) = (m.new_block(), m.new_block(), m.new_block(), m.new_block());
        let (c0, c1, op_ddx) = (m.i32(0), m.i32(1), m.i32(83));
        let lim = m.call(0, src, vec![]);
        let x = m.call(0, fsrc, vec![]);
        m.terminate(0, Term::Br(b_hdr));

        let iv = m.phi(b_hdr, i32t);
        let cond = m.cmp(b_hdr, pred::NE, iv, c0);
        m.terminate(b_hdr, Term::CondBr(cond, b_cond, b_latch));

        let ddx = m.call(b_cond, unary, vec![op_ddx, x]);
        m.call(b_cond, sink, vec![ddx]);
        m.terminate(b_cond, Term::Br(b_latch));

        let next = m.bin(b_latch, Bin::Add, iv, c1);
        let cont = m.cmp(b_latch, pred::IULT, next, lim);
        m.set_phi(iv, vec![(c0, 0), (next, b_latch)]);
        m.terminate(b_latch, Term::CondBr(cont, b_hdr, b_exit));
        m.terminate(b_exit, Term::Ret);

        m.optimise(MODULE);
        let V::Inst(ddx_id) = ddx else { unreachable!() };
        assert!(
            m.blocks[b_cond].body.contains(&ddx_id),
            "dx.op.unary.f32 DerivCoarseX (opcode 83) must NOT be hoisted out of conditional loop block"
        );
    }

    #[test]
    fn known_mod16_tracks_aligned_offsets_and_constants() {
        let (mut m, _void, _i1t, i32t, _f32t) = simple_module();
        let src_ty = m.func_ty(i32t, vec![]);
        m.ptr(src_ty);
        let src = m.function("src", src_ty, Some(Attr::NoUnwind), false);
        let x = m.call(0, src, vec![]);
        let k4 = m.i32(4);
        let k12 = m.i32(12);
        let k16 = m.i32(16);
        let mul16 = m.bin(0, Bin::Mul, x, k16);
        let plus4 = m.bin(0, Bin::Add, mul16, k4);
        let plus12 = m.bin(0, Bin::Add, plus4, k12);
        let or12 = m.bin(0, Bin::Or, mul16, k12);
        assert_eq!(m.known_mod16(mul16, 8), Some(0));
        assert_eq!(m.known_mod16(plus4, 8), Some(4));
        assert_eq!(m.known_mod16(plus12, 8), Some(0));
        assert_eq!(m.known_mod16(or12, 8), Some(12));
        assert_eq!(m.known_mod16(x, 8), None);
    }
}
