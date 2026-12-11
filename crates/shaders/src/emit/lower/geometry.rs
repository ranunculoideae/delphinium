//! A legacy geometry program ([`crate::geometry`]) as a DXIL geometry shader: an invocation
//! runs it as lane 0 of a GS wave of one lane, with its own array as the LDS ([`Layout`]):
//! the ES items of the triangle's three vertices (from its inputs), the GS-VS ring, the
//! count of vertices emitted. GS_EMIT of the lane stores the outputs the copy shader moves
//! out of the ring for the vertex just written ([`copy_exports`]) and emits it; GS_CUT ends
//! the strip.
//!
//! shortcut: the console's copy shader reads the ring after the GS wave ends, here each
//! vertex is read as it is emitted: the same unless a program writes a vertex's ring dwords
//! after its GS_EMIT (the reference, `shader-diff`'s `geometry::reference`, reads them at the end).
//!
//! [`copy_exports`]: crate::geometry::copy_exports

use super::{Attr, Bin, Lower, Why};
use crate::ShaderError;
use crate::geometry::{Layout, MSG_GS, Source};
use crate::native::{HwStage, StageIo};

const MSG_GS_DONE: u16 = 3;

impl Lower<'_> {
    pub(super) fn geometry_layout(&self) -> Layout {
        let StageIo::Gs(gs) = &self.x.native.io else { unreachable!("a geometry program") };
        let rows = self.s.inputs.iter().filter_map(|e| e.row).map(|r| r + 1).max().unwrap_or(0);
        Layout::new(gs, rows, 3)
    }

    /// The ES items of the input vertices, from the inputs; no vertex emitted yet.
    pub(super) fn geometry_prologue(&mut self) -> Result<(), Why> {
        let StageIo::Gs(gs) = &self.x.native.io else { unreachable!("a geometry program") };
        self.copy = crate::geometry::copy_exports(gs).map_err(|e| match e {
            ShaderError::Unsupported { what, .. } => what,
            _ => "a copy shader",
        })?;
        let layout = self.geometry_layout();
        let e = self.s.entry;
        for id in 0..self.s.inputs.len() {
            let el = &mut self.s.inputs[id];
            let (Some(row), false) = (el.row, el.half) else {
                return Err("a geometry input without a register or of 16 bits");
            };
            el.usage = (1 << el.cols) - 1;
            let (first, cols) = (4 * row + u32::from(el.col), el.cols);
            for col in 0..cols {
                for vertex in 0..3 {
                    let x = super::super::rect::load(&mut self.s, id, col, vertex);
                    let x = if self.s.inputs[id].comp == 9 { self.as_int(x) } else { x };
                    self.lds_store(e, vertex * layout.item_dwords + first + u32::from(col), x);
                }
            }
        }
        let zero = self.s.m.i32(0);
        self.lds_store(e, layout.count, zero);
        Ok(())
    }

    fn lds_store(&mut self, block: usize, dword: u32, x: super::V) {
        let (lds, k) = (self.s.lds(), self.s.m.i32(dword));
        let ptr = self.s.m.element(block, lds, k);
        self.s.m.store(block, ptr, x);
    }

    /// `s_sendmsg` `imm` (instruction `i` of block `b`): GS_EMIT and GS_CUT on stream 0, if
    /// the lane is in EXEC; GS_DONE does nothing more.
    pub(super) fn geometry_message(&mut self, b: usize, i: usize, imm: u16) -> Result<(), Why> {
        let (msg, op, stream) = (imm & 0xF, imm >> 4 & 3, imm >> 8 & 3);
        match msg {
            MSG_GS_DONE => return Ok(()),
            MSG_GS if stream == 0 => {}
            MSG_GS => return Err("a geometry program's stream past 0"),
            _ => return Err("a message of a geometry program"),
        }
        let guard = self.guard(b, i)?;
        let at = self.begin_guarded(guard);
        if op & 2 != 0 {
            self.emit_vertex()?;
        }
        if op & 1 != 0 {
            let (void, stream) = (self.s.t.void, self.s.m.i8(0));
            self.s.op(self.cur, "cutStream", Attr::NoUnwind, void, 98, &[stream]);
        }
        self.end_guarded(at, &[]);
        Ok(())
    }

    /// The copy shader's exports of the next vertex in the ring, emitted.
    fn emit_vertex(&mut self) -> Result<(), Why> {
        let layout = self.geometry_layout();
        let StageIo::Gs(gs) = &self.x.native.io else { unreachable!("a geometry program") };
        let StageIo::Vs { outputs, .. } = &gs.copy.io else { unreachable!("a VS program") };
        let c = self.cur;
        let lds = self.s.lds();
        let k = self.s.m.i32(layout.count);
        let count = self.s.m.element(c, lds, k);
        let n = self.s.m.load(c, count);
        let (stride, ring) = (self.s.m.i32(layout.vertex_dwords), self.s.m.i32(64 * layout.ring));
        let first = self.s.m.bin(c, Bin::Mul, n, stride);
        let first = self.s.m.bin(c, Bin::Add, first, ring);
        for e in self.copy.clone() {
            let target = crate::io::target_of(e.target, HwStage::Vs, outputs)?;
            for (ch, src) in (0..4).zip(e.channels) {
                let (Some(src), Some((id, col))) = (src, self.output_channel(target, ch)?) else {
                    continue;
                };
                let x = match src {
                    Source::Ring(r) => {
                        let r = self.s.m.i32(r);
                        let at = self.s.m.bin(c, Bin::Add, first, r);
                        let ptr = self.s.m.element(c, lds, at);
                        self.s.m.load(c, ptr)
                    }
                    Source::Constant(k) => self.s.m.i32(k),
                };
                let el = &mut self.s.outputs[id];
                if el.half {
                    return Err("a 16-bit geometry output");
                }
                el.usage |= 1 << col;
                let (suffix, x) = if el.comp == 9 { (".f32", self.as_float(x)) } else { (".i32", x) };
                let args = [self.s.m.i32(id as u32), self.s.m.i32(0), self.s.m.i8(col), x];
                let void = self.s.t.void;
                self.s.op(c, &format!("storeOutput{suffix}"), Attr::NoUnwind, void, 5, &args);
            }
        }
        let (void, stream) = (self.s.t.void, self.s.m.i8(0));
        self.s.op(c, "emitStream", Attr::NoUnwind, void, 97, &[stream]);
        let one = self.s.m.i32(1);
        let next = self.s.m.bin(c, Bin::Add, n, one);
        self.s.m.store(c, count, next);
        Ok(())
    }
}
