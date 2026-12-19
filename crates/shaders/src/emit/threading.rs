//! Jump threading for uniform diamonds. One arm can set a flag that fixes
//! the join's next branch. Registers recycled on that arm then never reach
//! the other successor, even if an ordinary SSA phi joins their values.
use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{Exit, Program, Reg, Value};
use crate::structure::{Atom, Bool, LaneExit, Structured};
use std::collections::HashMap;

fn plain(v: &Valu) -> bool {
    v.abs == 0
        && v.neg == 0
        && v.opsel == 0
        && !v.clamp
        && v.omod == 0
        && v.sdwa.is_none()
        && v.dpp.is_none()
}

fn immediate(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

pub(super) fn constant_edges(p: &Program, st: &Structured) -> Vec<(usize, usize, usize)> {
    let mut constants = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.name() == "v_mov_b32"
                && st.guards[b][i].is_none()
                && let Fields::Valu(v) = &inst.fields
                && plain(v)
                && let [src] = v.src.as_slice()
                && let Some(word) = immediate(*src)
                && let [(_, dst)] = inst.writes.as_slice()
            {
                constants.insert(*dst, word);
            }
        }
    }
    let mut edges = Vec::new();
    for (join, block) in p.blocks.iter().enumerate() {
        let LaneExit::Branch {
            when,
            taken,
            not_taken,
        } = st.exits[join]
        else {
            continue;
        };
        if when == Bool::TRUE || when == Bool::FALSE {
            continue;
        }
        // Keep memory accesses and wave operations at their original
        // reconvergence point. Copies of vector moves preserve the same EXEC
        // and the same inputs on the incoming edge as at the join.
        if !block.insts.iter().all(|i| match &i.fields {
            Fields::Sop { .. } => true,
            Fields::Sopp { .. } => i.name().starts_with("s_cbranch_"),
            Fields::Valu(v) => i.name().starts_with("v_cmp_")
                || (i.name() == "v_mov_b32" && plain(v)),
            _ => false,
        }) {
            continue;
        }
        let [a, b] = block.preds.as_slice() else {
            continue;
        };
        // A triangle has a direct edge from the fork to the join. A full
        // diamond has an unconditional jump at the end of each arm.
        let arm_from = |arm: usize| match p.blocks[arm].preds.as_slice() {
            &[fork] if p.blocks[arm].exit == Exit::Jump(join) => Some(fork),
            _ => None,
        };
        let fork = match (arm_from(*a), arm_from(*b)) {
            (Some(f), Some(g)) if f == g => f,
            (_, Some(f)) if f == *a => f,
            (Some(f), _) if f == *b => f,
            _ => continue,
        };
        if fork == join || a == b {
            continue;
        }
        let LaneExit::Branch { when: entry, .. } = st.exits[fork] else {
            continue;
        };
        if !st
            .bools
            .support(entry)
            .iter()
            .all(|a| matches!(a, Atom::Uniform(_)))
        {
            continue;
        }
        for (edge, &pred) in block.preds.iter().enumerate() {
            let value = |v: Value| {
                let input = block
                    .phis
                    .iter()
                    .find(|p| p.value == v)
                    .map_or(v, |p| p.args[edge]);
                constants.get(&input).copied()
            };
            // Restrict the branch's decision diagram to known comparisons.
            // Unknown tests stop the proof. Keep the original join for the
            // other arm, which may still go either way.
            let mut cond = when;
            while let Some((Atom::Lane(id), lo, hi)) = st.bools.node(cond) {
                let Some(inst) = block
                    .insts
                    .iter()
                    .find(|i| i.writes.iter().any(|&(_, v)| v == id))
                else {
                    break;
                };
                let Fields::Valu(v) = &inst.fields else { break };
                let [left, right] = v.src.as_slice() else {
                    break;
                };
                let operand = |op| match op {
                    Operand::Vector { reg, dwords: 1 } => value(inst.read(Reg::V(reg))?),
                    _ => immediate(op),
                };
                let (Some(x), Some(y)) = (operand(*left), operand(*right)) else {
                    break;
                };
                if !plain(v) {
                    break;
                }
                let yes = match inst.name() {
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" => x == y,
                    "v_cmp_ne_u32" | "v_cmp_ne_i32" => x != y,
                    _ => break,
                };
                cond = if yes { hi } else { lo };
            }
            if cond == Bool::TRUE || cond == Bool::FALSE {
                edges.push((
                    pred,
                    join,
                    if cond == Bool::TRUE { taken } else { not_taken },
                ));
                break;
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_uniform_skip_keeps_an_independent_vector_copy() {
        let program = |copied: u32, flag: u32| {
            let words = [
                flag,        // v47 = 0 on the skip edge
                0xbf04803c,  // s_cmp_lt_i32 s60, 0
                0xbf850002,  // skip the flag update
                0x7e5e0203,  // v47 = s3
                0xbf820001,  // join
                0xbf800000,  // skip arm
                0x7d845ec1,  // v_cmp_eq_u32 vcc_lo, -1, v47
                copied,      // independent output
                0x8a6a6a7e,  // s_andn2_b32 vcc_lo, exec_lo, vcc_lo
                0xbf870001,  // skip the layer when the flag was zero
                0x7e5e0280,
                0xbf810000,
            ];
            let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            crate::ir::build(&code, false, 52).unwrap()
        };
        let edges = |p: &Program| constant_edges(p, &crate::structure::structure(p).unwrap());
        let p = program(0x7e660280, 0x7e5e0280);
        let found = edges(&p);
        assert_eq!(found, [(2, 3, 5)]);
        let threaded = crate::ir::thread_edges(&p, &found).unwrap();
        let Exit::Jump(copy) = threaded.blocks[2].exit else { panic!() };
        assert_eq!(threaded.blocks[copy].exit, Exit::Jump(5));
        assert!(threaded.blocks[copy].insts.iter().any(|i| i.write(Reg::V(51)).is_some()));
        // An unknown flag or a lane read must keep the original join.
        assert!(edges(&program(0x7e660280, 0x7e5e0204)).is_empty());
        assert!(edges(&program(0x7e66052f, 0x7e5e0280)).is_empty());
    }
}
