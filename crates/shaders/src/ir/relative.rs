//! Narrow M0-indexed register arrays when a loop bounds every index.
//! Work on the conservative SSA first. The induction hypothesis is that
//! all previous relative writes stayed in range. Thus values above the
//! array pass through those writes unchanged, including the loop bounds.
//! Every incoming edge must preserve the hypothesis, including loop entry.
use super::{Inst, M0, Program, Reg, Value};
use crate::gfx10::{Fields, Operand};
use crate::structure::{Atom, Bool, LaneExit, Structured};
use std::collections::{HashMap, HashSet};

fn operands(inst: &Inst) -> Option<&[Operand]> {
    match &inst.fields {
        Fields::Sop { src, .. } => Some(src),
        Fields::Valu(v)
            if v.abs == 0
                && v.neg == 0
                && v.opsel == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
                && v.dpp.is_none() =>
        {
            Some(&v.src)
        }
        _ => None,
    }
}

fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Const(c) => crate::resource::inline(c),
        Operand::Literal(n) => Some(n),
        _ => None,
    }
}

fn reg(op: Operand) -> Option<Reg> {
    match op {
        Operand::Vector { reg, dwords: 1 } => Some(Reg::V(reg)),
        Operand::Scalar { code, dwords: 1 } => Some(Reg::S(code)),
        _ => None,
    }
}

fn array(inst: &Inst) -> Option<(u8, Reg)> {
    let Fields::Valu(v) = &inst.fields else {
        return None;
    };
    let [src] = operands(inst)? else { return None };
    let dst = v.dst?;
    let (base, other) = match inst.name() {
        "v_movrels_b32" => (*src, dst),
        "v_movreld_b32" => (dst, *src),
        _ => return None,
    };
    let Reg::V(base) = reg(base)? else {
        return None;
    };
    Some((base, reg(other)?))
}

// A loop latch can send lanes back only when the updated index is <=
// a bounded value. Allow a single intervening block restoring EXEC.
fn edge_bound(
    p: &Program,
    st: &Structured,
    mut pred: usize,
    mut dest: usize,
    arg: Value,
) -> Option<Value> {
    if st.exits[pred] == LaneExit::Jump(dest) {
        let &[from] = p.blocks[pred].preds.as_slice() else {
            return None;
        };
        dest = pred;
        pred = from;
    }
    let LaneExit::Branch {
        when,
        taken,
        not_taken,
    } = st.exits[pred]
    else {
        return None;
    };
    let (Atom::Lane(test), lo, hi) = st.bools.node(when)? else {
        return None;
    };
    if taken == not_taken
        || !matches!(
            (lo, hi),
            (Bool::TRUE, Bool::FALSE) | (Bool::FALSE, Bool::TRUE)
        )
        || dest != (if lo == Bool::TRUE { taken } else { not_taken })
    {
        return None;
    }
    let (i, cmp) = p.blocks[pred]
        .insts
        .iter()
        .enumerate()
        .find(|(_, t)| t.writes.iter().any(|&(_, v)| v == test))?;
    if cmp.name() != "v_cmpx_gt_u32" || st.guards[pred][i].is_some() {
        return None;
    }
    let [a, b] = operands(cmp)? else { return None };
    if cmp.read(reg(*a)?)? != arg {
        return None;
    }
    cmp.read(reg(*b)?)
}

pub(crate) fn narrow(p: &Program, st: &Structured) -> Option<Program> {
    let mut work = Vec::new();
    for t in p.blocks.iter().flat_map(|b| &b.insts) {
        if matches!(t.name(), "v_movrels_b32" | "v_movreld_b32") {
            array(t)?;
            work.push(t.read(Reg::S(M0))?);
        }
    }
    if work.is_empty() {
        return None;
    }

    // Each source of an index contributes a lower bound on the array
    // length. Assuming a register survives an indexed write imposes an
    // upper bound. The proof succeeds only if both can hold together.
    let mut length = 0u32;
    let mut available = u32::from(p.vgprs);
    let mut defs = HashMap::new();
    let mut phis = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for phi in &block.phis {
            phis.insert(phi.value, (b, phi));
        }
        for (i, t) in block.insts.iter().enumerate() {
            for &(r, v) in &t.writes {
                defs.insert(v, (b, i, r));
            }
        }
    }
    let mut seen = HashSet::new();
    while let Some(v) = work.pop() {
        if !seen.insert(v) {
            continue;
        }
        if let Some(&(b, phi)) = phis.get(&v) {
            for (&pred, &arg) in p.blocks[b].preds.iter().zip(&phi.args) {
                work.push(edge_bound(p, st, pred, b, arg).unwrap_or(arg));
            }
            continue;
        }
        let &(b, i, r) = defs.get(&v)?;
        let t = &p.blocks[b].insts[i];
        let src = operands(t)?;
        match t.name() {
            "v_movreld_b32" => {
                let Reg::V(n) = r else { return None };
                available = available.min(u32::from(n.checked_sub(array(t)?.0)?));
                work.push(t.read(r)?);
                continue;
            }
            "v_med3_u32" => {
                // Two bounded inputs bound the unsigned median.
                let [a, b, c] = src else { return None };
                let mut bounds = [*a, *b, *c].map(|op| constant(op).unwrap_or(u32::MAX));
                bounds.sort_unstable();
                length = length.max(bounds[1].checked_add(1)?);
            }
            "v_mov_b32" | "s_mov_b32" | "v_readfirstlane_b32" => {
                let [s] = src else { return None };
                if let Some(k) = constant(*s) {
                    length = length.max(k.checked_add(1)?);
                } else {
                    work.push(t.read(reg(*s)?)?);
                }
            }
            _ => return None,
        }
        if st.guards[b][i].is_some() {
            work.push(t.read(r)?);
        }
    }
    if length == 0 || length > available {
        return None;
    }
    let mut blocks = p.blocks.clone();
    for block in &mut blocks {
        block.phis.clear();
        for t in &mut block.insts {
            if let Some((base, other)) = array(t) {
                let keep = |r| !matches!(r, Reg::V(n) if u32::from(n) >= u32::from(base) + length);
                t.reads.retain(|&(r, _)| r == other || keep(r));
                if t.name() == "v_movreld_b32" {
                    t.writes.retain(|&(r, _)| keep(r));
                }
            }
        }
    }
    Some(super::rename(blocks, p.wave64, p.vgprs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ir, structure};

    #[test]
    fn bounded_relative_array_preserves_the_counter_and_explicit_operands() {
        let run = |init: u32, end: u32, base: u32| {
            let words = [
                0xd5590015,
                init, // v21 = median(v21, 0, upper)
                0xd5590013,
                end,        // v19 = median(v25, 0, upper)
                0x7e380315, // v28 = v21
                0xbea0047e, // save EXEC
                0xbea2047e, // pending lanes
                0xbf820001,
                0x87fe2206,              // restore pending lanes
                0x7e4c051c,              // loop: s38 = first active v28
                0xbefc0326,              // m0 = s38
                0x7e3e8703,              // v31 = v[3 + m0]
                0x7e00851d | base << 17, // v[base + m0] = v29
                0x4a383881,              // v28++
                0xbe86047e,
                0x7da8271c, // exec &= v28 > v19
                0x8aa27e22, // clear finished lanes
                0xbf85fff6, // repeat with pending lanes
                0xbefe0420, // restore EXEC
                0xbf810000,
            ];
            let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
            let p = ir::build(&code, true, 36).unwrap();
            narrow(&p, &structure::structure(&p).unwrap())
        };
        let lo = 0x022d0115;
        let hi = 0x022d0119;
        let p = run(lo, hi, 3).unwrap();
        let find = |name: &str| {
            p.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|t| t.name() == name)
                .unwrap()
        };
        let read = find("v_movrels_b32");
        assert!(read.read(Reg::V(14)).is_some());
        assert!(read.read(Reg::V(15)).is_none());
        assert!(read.write(Reg::V(31)).is_some());
        let write = find("v_movreld_b32");
        assert!(write.read(Reg::V(29)).is_some());
        assert!(write.write(Reg::V(14)).is_some());
        assert!(write.write(Reg::V(15)).is_none());
        // The bound itself lies in the indexed array.
        assert!(run(lo, hi, 10).is_none());
        // A variable upper operand no longer proves the entry or latch.
        assert!(run(0x042d0115, hi, 3).is_none());
        assert!(run(lo, 0x042d0119, 3).is_none());
    }
}
