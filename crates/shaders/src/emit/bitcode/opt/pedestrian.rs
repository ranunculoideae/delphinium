//! Output scheduling for the pedestrian mesh selected in `by_hash`.
//! The two counts are disjoint seven-bit fields plus one, hence always
//! 1..=128. The invalid-count fallback cannot execute. Each active vertex
//! lane writes its own outputs once. Primitive indices use a separate path.
//! Moving the 56 stores lowered reported local memory on the RTX 5090.
use super::{Module, Op, Term, V, for_each_operand, map_operands, successors};

impl Module {
    /// Plan every move before editing the module. Keep the existing schedule
    /// if a different translation no longer has the expected control flow.
    pub(super) fn schedule_pedestrian_exports(&mut self) -> Option<()> {
        let Term::CondBr(active, start, join) = self.blocks.first()?.term? else {
            return None;
        };
        let (order, pred, parent) = self.analyze();
        let &[a, b] = pred[join].as_slice() else { return None };
        let end = match (a, b) {
            (0, e) | (e, 0) => e,
            _ => return None,
        };
        let mut path = vec![end];
        while *path.last()? != start {
            let p = parent[*path.last()?];
            if p == 0 {
                return None;
            }
            path.push(p);
        }
        path.reverse();

        let mut owner = vec![None; self.insts.len()];
        let mut count = None;
        let mut exports = None;
        for &b in &order {
            let block = &self.blocks[b];
            let mut stores = 0;
            for &i in block.phis.iter().chain(&block.body) {
                owner[i as usize] = Some(b);
                if let Op::Call(f, _) = &self.insts[i as usize].op {
                    match self.funcs[*f as usize].name.as_str() {
                        "dx.op.setMeshOutputCounts" => {
                            if count.replace((b, i)).is_some() {
                                return None;
                            }
                        }
                        "dx.op.storeVertexOutput.f32" | "dx.op.storeVertexOutput.i32" => stores += 1,
                        _ => (),
                    }
                }
            }
            if stores == 56 && exports.replace(b).is_some() {
                return None;
            }
        }
        let (src, allocation) = count?;
        let exports = exports?;
        // The export block is reached on active && !invalid. Only the
        // invalid-count fallback can suppress an active lane's writes.
        let &[guard] = pred[exports].as_slice() else {
            return None;
        };
        let Term::CondBr(V::Inst(test), skip, write) = self.blocks[guard].term? else {
            return None;
        };
        let Op::Select(lane, V::Inst(invalid), yes) = self.insts[test as usize].op else {
            return None;
        };
        if write != exports
            || lane != active
            || self.int_value(yes) != Some(-1)
            || !matches!(self.blocks[exports].term,Some(Term::Br(next)) if next==skip)
        {
            return None;
        }
        // The declaration depends on entry values, one increment in the
        // vertex join, and the range and packing arithmetic at the declaration.
        let mut needed = vec![false; self.insts.len()];
        needed[allocation as usize] = true;
        let mut chain = Vec::new();
        for b in [src, join] {
            for &i in self.blocks[b].body.iter().rev() {
                if !needed[i as usize] {
                    continue;
                }
                let op = &self.insts[i as usize].op;
                match op {
                    Op::Bin(..) | Op::Select(..) | Op::Cmp(..) => (),
                    Op::Call(f, _) if i == allocation || self.funcs[*f as usize].name == "dx.op.binary.i32" => (),
                    _ => return None,
                }
                chain.push(i);
                for_each_operand(op, |v| {
                    if let V::Inst(j) = v {
                        needed[j as usize] = true;
                    }
                });
            }
        }
        if !chain.contains(&invalid)
            || chain.len() != 20
            || needed
                .iter()
                .enumerate()
                .any(|(i, &used)| used && owner[i] != Some(0) && !chain.contains(&(i as u32)))
        {
            return None;
        }

        // Only append to blocks that dominate the active edge and cannot
        // repeat. In particular, never put a store in a skinning loop.
        let mut moves = Vec::new();
        for &i in &self.blocks[exports].body {
            let mut op = self.insts[i as usize].op.clone();
            if !matches!(op, Op::Cast(..) | Op::Call(..)) {
                return None;
            }
            if let Op::Call(f, _) = &op
                && !self.funcs[*f as usize].name.starts_with("dx.op.storeVertexOutput.")
            {
                return None;
            }
            let mut target = Some(0);
            map_operands(&mut op, |mut v| {
                if let V::Inst(j) = v
                    && owner[j as usize] == Some(join)
                    && let Op::Phi(args) = &self.insts[j as usize].op
                    && let Some(&(active, _)) = args.iter().find(|(_, p)| *p == end)
                {
                    v = active;
                }
                if let V::Inst(j) = v
                    && owner[j as usize] != Some(0)
                {
                    target = target.and_then(|t| {
                        path.iter()
                            .position(|&b| Some(b) == owner[j as usize])
                            .map(|p| p.max(t))
                    });
                }
                v
            });
            let b = path[target?];
            owner[i as usize] = Some(b);
            moves.push((i, b, op));
        }
        for &w in &path {
            if !moves.iter().any(|&(_, b, _)| b == w) {
                continue;
            }
            let mut seen = vec![false; self.blocks.len()];
            let mut todo = vec![w];
            while let Some(b) = todo.pop() {
                if std::mem::replace(&mut seen[b], true) {
                    continue;
                }
                for &next in successors(self.blocks[b].term).iter() {
                    if next == w {
                        return None;
                    }
                    todo.push(next);
                }
            }
        }
        for b in [join, src] {
            self.blocks[b].body.retain(|&i| !needed[i as usize]);
        }
        self.blocks[0].body.extend(chain.into_iter().rev());
        self.blocks[exports].body.clear();
        for (i, b, op) in moves {
            self.insts[i as usize].op = op;
            self.blocks[b].body.push(i);
        }
        Some(())
    }
}
