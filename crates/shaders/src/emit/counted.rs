//! Loops with a proven bound. A loop whose one back edge is taken on a
//! compare of a counter with a constant, where the counter starts at a
//! constant and is stepped by a constant once a pass, ends after a number
//! of passes the code states. The lowering leaves the iteration limit
//! (`lower::LOOP_LIMIT`) off such a loop: the limit is for a loop whose end
//! depends on data, and it cut these short where the title counts past it
//! (three pixel programs that take 1,024 samples a pixel were left after
//! 128: a run's loop report).
//!
//! The shape, on the IR's values: the header has one back edge, from a
//! block that ends in `s_cbranch_scc0` or `s_cbranch_scc1`; SCC there is
//! made by `s_cmp_*` or `s_cmpk_*` (32 bits) of a value with a constant;
//! that value is one of the header's joins plus a constant (through
//! `s_add_*`, `s_sub_*`, `s_addk_i32` of constants and plain copies: a
//! loop the title's compiler unrolled steps its counter several times a
//! pass), and the join takes a constant from every entry and itself plus a
//! constant from the back edge. The values are SSA, so each is that
//! function of the join wherever its instruction stands in the loop; a
//! scalar instruction runs in every thread that reaches it
//! (`structure::Structured::guards`), so every thread makes the same
//! passes. A second form counts from zero to a guarded, clamped scalar
//! instead of a literal. See `clamped`.

use std::collections::HashMap;

use crate::gfx10::{Fields, Operand};
use crate::ir::{Exit, Inst, Program, Reg, Value};

/// The most passes a count is followed for. A loop that counts further is
/// not told from one that does not end, and keeps the limit.
const FOLLOWED: u32 = 1 << 20;

#[derive(Clone, Copy)]
enum Rel {
    Eq,
    Ne,
    Gt,
    Ge,
    Lt,
    Le,
}

fn holds(rel: Rel, signed: bool, a: u32, b: u32) -> bool {
    let order = if signed { (a as i32).cmp(&(b as i32)) } else { a.cmp(&b) };
    match rel {
        Rel::Eq => order.is_eq(),
        Rel::Ne => order.is_ne(),
        Rel::Gt => order.is_gt(),
        Rel::Ge => order.is_ge(),
        Rel::Lt => order.is_lt(),
        Rel::Le => order.is_le(),
    }
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        // (the integers 0 to 64 and -1 to -16; not the floats and the flags)
        Operand::Const(c @ 128..=208) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

/// A 32-bit scalar compare of a register with a constant: the relation,
/// whether it is signed, the constant, and the register's value.
fn compare(inst: &Inst) -> Option<(Rel, bool, u32, Value)> {
    let name = inst.name();
    let (immediate_form, rest) = match name.strip_prefix("s_cmpk_") {
        Some(rest) => (true, rest),
        None => (false, name.strip_prefix("s_cmp_")?),
    };
    let (rel, ty) = rest.split_once('_')?;
    let signed = match ty {
        "i32" => true,
        "u32" => false,
        _ => return None,
    };
    let rel = match rel {
        "eq" => Rel::Eq,
        "lg" => Rel::Ne,
        "gt" => Rel::Gt,
        "ge" => Rel::Ge,
        "lt" => Rel::Lt,
        "le" => Rel::Le,
        _ => return None,
    };
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let k = match (immediate_form, src.as_slice(), imm) {
        (true, [Operand::Scalar { dwords: 1, .. }], Some(k)) => {
            if signed {
                *k as i16 as i32 as u32
            } else {
                u32::from(*k)
            }
        }
        (false, [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?,
        _ => return None,
    };
    let [(Reg::S(_), v)] = inst.reads.as_slice() else { return None };
    Some((rel, signed, k, *v))
}

/// A register stepped by a constant: the value stepped and the step.
fn stepped(inst: &Inst) -> Option<(Value, u32)> {
    let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
    let [(Reg::S(_), from)] = inst.reads.as_slice() else { return None };
    let step = match (inst.name(), src.as_slice(), imm) {
        ("s_add_i32" | "s_add_u32", [Operand::Scalar { dwords: 1, .. }, k], _)
        | ("s_add_i32" | "s_add_u32", [k, Operand::Scalar { dwords: 1, .. }], _) => immediate(*k)?,
        ("s_sub_i32" | "s_sub_u32", [Operand::Scalar { dwords: 1, .. }, k], _) => immediate(*k)?.wrapping_neg(),
        ("s_addk_i32", [], Some(k)) => *k as i16 as i32 as u32,
        _ => return None,
    };
    (step != 0).then_some((*from, step))
}

/// A program's values by the instruction that makes each.
pub(super) struct Counted<'a> {
    p: &'a Program,
    made: HashMap<Value, (usize, usize)>,
}

impl<'a> Counted<'a> {
    pub(super) fn new(p: &'a Program) -> Self {
        let mut made = HashMap::new();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, v) in &inst.writes {
                    made.insert(v, (b, i));
                }
            }
        }
        Self { p, made }
    }

    fn inst(&self, v: Value) -> Option<&'a Inst> {
        let &(b, i) = self.made.get(&v)?;
        Some(&self.p.blocks[b].insts[i])
    }

    /// `v`, or the value it is a plain copy of (`s_mov_b32` of a register).
    fn source(&self, mut v: Value) -> Value {
        for _ in 0..8 {
            let Some(inst) = self.inst(v) else { break };
            let Fields::Sop { src, .. } = &inst.fields else { break };
            let ("s_mov_b32", [Operand::Scalar { dwords: 1, .. }], [(Reg::S(_), from)]) =
                (inst.name(), src.as_slice(), inst.reads.as_slice())
            else {
                break;
            };
            v = *from;
        }
        v
    }

    /// `v` as a value plus a constant: the value under its constant steps
    /// and plain copies.
    fn plus(&self, v: Value) -> (Value, u32) {
        let (mut v, mut by) = (self.source(v), 0u32);
        for _ in 0..64 {
            let Some((from, step)) = self.inst(v).and_then(stepped) else { break };
            by = by.wrapping_add(step);
            v = self.source(from);
        }
        (v, by)
    }

    /// The constant `v` is, where one instruction says so.
    fn constant(&self, v: Value) -> Option<u32> {
        let inst = self.inst(self.source(v))?;
        let Fields::Sop { src, imm, .. } = &inst.fields else { return None };
        match (inst.name(), src.as_slice(), imm) {
            ("s_mov_b32", [k], _) => immediate(*k),
            ("s_movk_i32", [], Some(k)) => Some(*k as i16 as i32 as u32),
            _ => None,
        }
    }

    /// Polygon distance loops skip zero, then compare ++i with
    /// min(count, 1024). Prove the guard and the comparison refer to
    /// the same invariant SSA value. Without the guard a zero count
    /// would require 2^32 increments. A separate latch can copy the
    /// incremented value back before falling through to the header.
    fn clamped(&self, header: usize, at: usize, latch: usize) -> Option<u32> {
        let h = &self.p.blocks[header];
        if header == 0 || h.preds.len() != 2 { return None; }
        let entry = h.preds[1 - at];
        let pre = &self.p.blocks[entry];
        let [guard] = *pre.preds.as_slice() else { return None };
        if entry == 0 || pre.exit != Exit::Jump(header) { return None; }
        if latch != header {
            let l = &self.p.blocks[latch];
            if latch == 0 || l.preds != [header] || l.exit != Exit::Jump(header) { return None; }
        }
        let g = &self.p.blocks[guard];
        let Exit::Branch { taken: exit, not_taken } = g.exit else { return None };
        if not_taken != entry || exit == entry || exit == latch || exit == header
            || h.exit != (Exit::Branch { taken: latch, not_taken: exit }) {
            return None;
        }
        let comparison = |b: usize, op| {
            let branch = self.p.blocks[b].insts.last()?;
            let [(Reg::Scc, scc)] = branch.reads.as_slice() else { return None };
            (branch.name() == op).then(|| self.inst(*scc)).flatten()
        };
        let (Rel::Eq, false, 0, bound) = compare(comparison(guard, "s_cbranch_scc1")?)? else { return None };
        let clamp = self.inst(bound)?;
        if self.made[&bound].0 != guard || clamp.name() != "s_min_u32" { return None; }
        let Fields::Sop { src, .. } = &clamp.fields else { return None };
        let [_, k] = src.as_slice() else { return None };
        let limit = immediate(*k)?;
        if !(1..=1024).contains(&limit) { return None; }

        let cmp = comparison(header, "s_cbranch_scc0")?;
        let [(Reg::S(_), next), (Reg::S(_), end)] = cmp.reads.as_slice() else { return None };
        if cmp.name() != "s_cmp_eq_u32" || *end != bound { return None; }
        let (counter, 1) = stepped(self.inst(*next)?)? else { return None };
        let phi = h.phis.iter().find(|f| f.value == counter)?;
        (phi.args.len() == 2 && self.constant(phi.args[1 - at]) == Some(0)
            && self.source(phi.args[at]) == *next).then_some(limit)
    }

    /// The backward branch target and maximum passes per entry.
    pub(super) fn passes(&self, header: usize, back: impl Fn(usize) -> bool) -> Option<(usize, u32)> {
        let h = &self.p.blocks[header];
        let mut latches = h.preds.iter().enumerate().filter(|&(_, &q)| back(q));
        let (at, &latch) = latches.next()?;
        if latches.next().is_some() {
            return None;
        }
        if let Some(limit) = self.clamped(header, at, latch) {
            return Some((latch, limit));
        }
        let l = &self.p.blocks[latch];
        let Exit::Branch { taken, not_taken } = l.exit else { return None };
        if (taken == header) == (not_taken == header) {
            return None;
        }
        let branch = l.insts.last()?;
        let on = match branch.name() {
            "s_cbranch_scc1" => true,
            "s_cbranch_scc0" => false,
            _ => return None,
        };
        // The back edge is taken while the compare gives this.
        let stays = on == (taken == header);
        let scc = branch.reads.iter().find(|r| r.0 == Reg::Scc)?.1;
        let (rel, signed, k, tested) = compare(self.inst(scc)?)?;
        // The join the test reads, and what the back edge gives it.
        let (join, ahead) = self.plus(tested);
        let join = h.phis.iter().find(|f| f.value == join)?;
        if join.args.len() != h.preds.len() {
            return None;
        }
        let (mut start, mut step) = (None, 0);
        for (i, &arg) in join.args.iter().enumerate() {
            if i == at {
                let (from, by) = self.plus(arg);
                if from != join.value || by == 0 {
                    return None;
                }
                step = by;
            } else {
                let c = self.constant(arg)?;
                if start.is_some_and(|s| s != c) {
                    return None;
                }
                start = Some(c);
            }
        }
        let mut c = start?;
        for n in 1..=FOLLOWED {
            if holds(rel, signed, c.wrapping_add(ahead), k) != stays {
                return Some((header, n));
            }
            c = c.wrapping_add(step);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use crate::{emit::literal_loop_passes, ir};

    fn polygon_loop(split: bool) -> Vec<u32> {
        let mut words = vec![
            0x839e_ff00, 1024, // s30 = min(s0, 1024)
            0xbf06_801e,       // s_cmp_eq_u32 s30, 0
            0xbf85_0006,       // skip the loop on zero
            0xbe90_0380,       // s16 = 0
            0xbf82_0000,       // jump to header
            0x8101_8110,       // s1 = s16 + 1
            0xbf06_1e01,       // s_cmp_eq_u32 s1, s30
            0xbe90_0301,       // s16 = s1
            0xbf84_fffc,       // repeat while different
            0xbf81_0000,       // s_endpgm
        ];
        if split {
            // Enter past the copy and branch back to it from the test.
            words[5] += 1;
            words[6..9].rotate_right(1);
        }
        words
    }

    fn bounds(words: Vec<u32>) -> Vec<(usize, u32)> {
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        literal_loop_passes(&ir::build(&code, true, 4).unwrap())
    }

    #[test]
    fn guarded_clamps_use_the_actual_branch_destination() {
        for split in [false, true] {
            assert_eq!(bounds(polygon_loop(split)), [(24, 1024)]);
        }
    }

    #[test]
    fn unproven_counts_keep_the_stage_limit() {
        for (at, replacement) in [
            (1, 1025),          // larger than the supported clamp
            (2, 0xbf06_801d),   // guard on a different register
            (3, 0xbf84_0006),   // enter on zero
            (4, 0xbe90_0381),   // start at one
            (6, 0x8101_8210),   // skip odd endpoints
            (7, 0xbf06_1d01),   // compare with a different bound
            (8, 0xbe90_0302),   // carry a different counter
        ] {
            let mut code = polygon_loop(false);
            code[at] = replacement;
            assert!(bounds(code).is_empty(), "instruction {at}");
        }
    }
}
