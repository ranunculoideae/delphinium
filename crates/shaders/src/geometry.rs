//! Legacy geometry programs: GFX10's GS with its rings on chip
//! ([`GeometryIo`]). The console runs the vertex program's ES half and the
//! GS program as one merged wave: the ES half writes each vertex's outputs
//! to LDS (an ES item: row r of the vertex output signature at dwords
//! 4r..4r+3) and jumps to the GS program, whose lane n reads the items of
//! primitive n's vertices at the LDS dword offsets in v0 (vertices 0 and 1,
//! 16 bits each) and v1 (vertex 2), writes the vertices it emits to the
//! GS-VS ring and sends `s_sendmsg` GS_EMIT and GS_CUT for them. The copy
//! shader then reads each emitted vertex from the ring and exports it.
//!
//! The copy shaders the title's compiler makes only move ring dwords and
//! constants to their exports: [`copy_exports`] reads which off their code.
//! `shader-diff`'s `geometry::reference` runs a whole GS wave and its copy shader on the CPU.

use crate::ShaderError;
use crate::native::{GeometryIo, NativeProgram, StageIo};

pub const TABLE_RING: u32 = 0xb8;

/// `s_sendmsg` id of GS_EMIT and GS_CUT (op in bits 4-5, stream in 8-9).
pub const MSG_GS: u16 = 2;

/// Whether `inst` sends GS_EMIT or GS_CUT, a message of the lanes in EXEC.
pub fn lane_message(inst: &crate::ir::Inst) -> bool {
    matches!(inst.fields, crate::gfx10::Fields::Sopp { imm } if inst.name() == "s_sendmsg" && imm & 0xF == MSG_GS)
}

/// Where an exported channel of the copy shader comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// This dword of the emitted vertex in the ring.
    Ring(u32),
    Constant(u32),
}

/// An `exp` of the copy shader: target (`exp` numbering) and channels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyExport {
    pub target: u8,
    pub channels: [Option<Source>; 4],
}

/// What the copy shader of `gs` exports for an emitted vertex, read off its code: the
/// title's compiler makes them straight lines that take the vertex's byte address in the
/// ring (`s_load_dword` of [`TABLE_RING`], `v_lshlrev_b32 v0, 2, v0`, `v_lshl_add_u32`),
/// read dwords of it from LDS, move constants, and export; before that, only a branch to
/// the end for a vertex of another stream than 0.
pub fn copy_exports(gs: &GeometryIo) -> Result<Vec<CopyExport>, ShaderError> {
    use crate::gfx10::{Fields, Operand};
    /// What a register holds: the ring's place / 256, the vertex's offset in the ring in
    /// units of `1 << shift` bytes (v0 arrives as dwords), its address plus bytes, or a
    /// channel's source.
    #[derive(Clone, Copy)]
    enum Holds {
        RingPlace,
        Offset(u32),
        Address(u32),
        Is(Source),
    }
    let unsupported = |what| ShaderError::Unsupported { offset: 0, what };
    let (mut s, mut v) = ([None; 128], [None; 256]);
    v[0] = Some(Holds::Offset(2));
    let vector = |o: &Operand| match *o {
        Operand::Vector { reg, .. } => Some(usize::from(reg)),
        _ => None,
    };
    let mut exports = Vec::new();
    let code = crate::gfx10::decode(&gs.copy.code)?;
    for inst in &code {
        let name = inst.name().unwrap_or("");
        match inst.fields(gs.copy.wave64) {
            Fields::Exp { target, src, .. } => {
                let mut channels = [None; 4];
                for (channel, src) in channels.iter_mut().zip(src) {
                    *channel = match src.as_ref().map(|o| vector(o).and_then(|r| v[r])) {
                        None => None,
                        Some(Some(Holds::Is(Source::Ring(r)))) if r >= gs.vertex_dwords => {
                            return Err(unsupported("a copy shader that reads past its vertex"));
                        }
                        Some(Some(Holds::Is(source))) => Some(source),
                        Some(_) => return Err(unsupported("a copy shader that computes")),
                    };
                }
                exports.push(CopyExport { target, channels });
            }
            Fields::Sopp { .. } if name == "s_sendmsg" => return Err(unsupported("a copy shader that sends messages")),
            // the branch past everything of a vertex of another stream than 0 (`s3 >> 24`)
            Fields::Sopp { imm } if name.starts_with("s_cbranch_scc") => {
                let to = (inst.offset as i64 + 4 + 4 * i64::from(imm as i16)) as usize;
                if code.iter().find(|i| i.offset == to).and_then(|i| i.name()) != Some("s_endpgm") {
                    return Err(unsupported("a copy shader that branches"));
                }
            }
            Fields::Sopp { .. } if ["s_nop", "s_waitcnt", "s_inst_prefetch", "s_setprio", "s_endpgm"].contains(&name) => {}
            Fields::Sop { dst: None, .. } => {}
            Fields::Smem { data: Some(Operand::Scalar { code, dwords: 1 }), base: Operand::Scalar { code: 0, .. }, offset, soffset: Operand::Scalar { code: crate::gfx10::NULL, .. }, .. } => {
                s[usize::from(code)] = (name == "s_load_dword" && offset == TABLE_RING as i32).then_some(Holds::RingPlace);
            }
            Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } => s[usize::from(code) & 127] = None,
            Fields::Ds { dst: Some(dst), addr: Some(addr), offset0, offset1, gds: false, .. } if name == "ds_read_b32" || name == "ds_read2_b32" => {
                let (Some(dst), Some(Some(Holds::Address(at)))) = (vector(&dst), vector(&addr).map(|r| v[r])) else {
                    return Err(unsupported("a copy shader that reads LDS elsewhere than its vertex"));
                };
                let bytes = if name == "ds_read_b32" { vec![u32::from(offset0) | u32::from(offset1) << 8] } else { vec![4 * u32::from(offset0), 4 * u32::from(offset1)] };
                for (k, byte) in bytes.into_iter().enumerate() {
                    v[dst + k] = (at + byte).is_multiple_of(4).then_some(Holds::Is(Source::Ring((at + byte) / 4)));
                }
            }
            Fields::Valu(_) if name == "v_nop" => {}
            Fields::Valu(valu) => {
                let Some(dst) = valu.dst.as_ref().and_then(vector) else {
                    return Err(unsupported("a copy shader that computes"));
                };
                let held = |o: &Operand| match *o {
                    Operand::Vector { reg, .. } => v[usize::from(reg)],
                    Operand::Scalar { code, .. } => s[usize::from(code) & 127],
                    Operand::Const(code) => crate::resource::inline(code).map(|k| Holds::Is(Source::Constant(k))),
                    Operand::Literal(k) => Some(Holds::Is(Source::Constant(k))),
                    _ => None,
                };
                let constant = |o: &Operand| match held(o) {
                    Some(Holds::Is(Source::Constant(k))) => Some(k),
                    _ => None,
                };
                let plain = valu.neg | valu.abs | valu.opsel == 0;
                v[dst] = match (name, &valu.src[..]) {
                    ("v_mov_b32", [x]) if plain => held(x),
                    // the shift first: VOP2's reversed order
                    ("v_lshlrev_b32", [k, x]) if plain => match (constant(k), held(x)) {
                        (Some(k), Some(Holds::Offset(shift))) if k <= shift => Some(Holds::Offset(shift - k)),
                        _ => None,
                    },
                    ("v_lshl_add_u32", [x, k, y]) if plain => match (held(x), constant(k), held(y)) {
                        (Some(Holds::RingPlace), Some(8), Some(Holds::Offset(0))) => Some(Holds::Address(0)),
                        _ => None,
                    },
                    _ => None,
                };
            }
            _ => return Err(unsupported("a copy shader that does more than move ring dwords")),
        }
    }
    Ok(exports)
}

/// Where the host keeps what the console's merged wave keeps in LDS, for
/// one GS lane (the lowering's private array): the input vertices' ES items
/// from dword 0, `item_dwords` each; the GS-VS ring from dword `64 * ring`;
/// then the count of vertices emitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layout {
    pub item_dwords: u32,
    pub ring: u32,
    pub vertex_dwords: u32,
    pub count: u32,
}

impl Layout {
    /// For `vertices` input vertices whose ES items hold `rows` signature
    /// rows.
    pub fn new(gs: &GeometryIo, rows: u32, vertices: u32) -> Self {
        let item_dwords = 4 * rows.max(1);
        let ring = (item_dwords * vertices).div_ceil(64);
        Layout { item_dwords, ring, vertex_dwords: gs.vertex_dwords, count: 64 * ring + gs.lane_dwords }
    }

    pub fn dwords(&self) -> u32 {
        self.count + 1
    }
}

/// The GS stage data of `p`.
pub fn io(p: &NativeProgram) -> Option<&GeometryIo> {
    match &p.io {
        StageIo::Gs(gs) => Some(gs),
        _ => None,
    }
}

#[cfg(any(test, feature = "testing"))]
#[cfg_attr(not(test), allow(dead_code))]
pub mod tests {
    use super::*;
    use crate::native::{HwStage, Usage, VsOutput};

    /// `exp <target> v[srcs]` with the channels of `en`.
    fn exp(target: u8, en: u8, done: bool, srcs: [u8; 4]) -> [u32; 2] {
        [0xF800_0000 | u32::from(en) | u32::from(target) << 4 | u32::from(done) << 11, u32::from_le_bytes(srcs)]
    }

    fn program(stage: HwStage, words: &[u32], io: StageIo) -> NativeProgram {
        let code = words.iter().chain(&[0xBF81_0000]).flat_map(|w| w.to_le_bytes()).collect();
        NativeProgram { stage, wave64: true, vgprs: 32, layout: Vec::new(), used: Vec::new(), io, code }
    }

    /// The `s_load_dword s0, s[0:1], 0xb8` of the ring's place, and its wait.
    const RING_LOAD: [u32; 3] = [0xF400_0000, 0xFA00_0000 | TABLE_RING, 0xBF8C_C07F];

    /// A copy shader as the title's compiler makes them: ring dwords 0-3 of the vertex (v0)
    /// to `pos0`, dword 4 then 0, 0 and 1.0 to `param0` (output row 1); `before` runs
    /// before the exports. It starts as theirs do: past everything for a vertex of another
    /// stream than 0 (`v_nop; s_lshr_b32 s2, s3, 24; s_cmp_lg_u32 s2, 0; s_cbranch_scc1`).
    pub(crate) fn copy_shader(before: &[u32]) -> NativeProgram {
        let mut w = vec![0x7E00_0000, 0x9002_9803, 0xBF07_8002, 0xBF85_0000];
        w.extend([0x8701_FF01, 0xFF, 0x3400_0082]); // s1 &= 0xff; v0 <<= 2
        w.extend(RING_LOAD);
        w.extend([0xD746_000C, 0x0401_1000]); // v_lshl_add_u32 v12, s0, 8, v0
        w.extend([0xD8DC_0100, 0x0100_000C, 0xD8DC_0302, 0x0300_000C, 0xD8D8_0010, 0x0500_000C]);
        w.extend([0xBF8C_C07F, 0x7E0C_0280, 0x7E0E_02F2]); // v6 = 0, v7 = 1.0
        w.extend(before);
        w.extend(exp(12, 0xF, true, [1, 2, 3, 4]));
        w.extend(exp(32, 0xF, false, [5, 6, 6, 7]));
        w[3] |= w.len() as u32 - 4; // to the s_endpgm
        let row1 = VsOutput { usage: Usage::Generic, row: 1, param: 0, fp16: false, pack2: false, row2: 1 };
        program(HwStage::Vs, &w, StageIo::Vs { inputs: Vec::new(), outputs: vec![row1] })
    }

    /// Ring dwords a vertex of [`mirror_gs`] takes, and a lane.
    pub(crate) const VERTEX_DWORDS: u32 = 8;
    const LANE_DWORDS: u32 = 3 * VERTEX_DWORDS;

    /// A GS of the title's form that emits each lane's triangle (ES items of a position and
    /// one float at dword 4) as one strip, x negated, through [`copy_shader`].
    pub fn mirror_gs() -> NativeProgram {
        // EXEC from the GS lane count; the ring's place; the lane's ring offset in v12.
        let mut w = vec![0x9400_FF03, 0x0008_0008, 0x92FE_8000, 0xBF06_C000, 0x85FE_7EC1];
        w.extend([0x8701_FF09, 0xFF, 0xBE80_0308]);
        w.extend(RING_LOAD);
        w.extend([0xD765_0002, 0x0001_00C1, 0xD766_0002, 0x0002_04C1]);
        w.extend([0x8F00_8800, 0x8100_0200, 0xD543_000C, 0x0002_04FF, 4 * LANE_DWORDS]);
        // The vertices' ES item byte offsets in v3, v4, v5.
        w.extend([0x3406_0082, 0x3606_06FF, 0x3_FFFC, 0x2C08_0090, 0x3408_0882]);
        w.extend([0x340A_0282, 0x360A_0AFF, 0x3_FFFC]);
        for (n, addr) in [3u32, 4, 5].into_iter().enumerate() {
            let at = VERTEX_DWORDS * n as u32;
            w.extend([0xD8DC_0100, 0x1400_0000 | addr, 0xD8DC_0302, 0x1600_0000 | addr]);
            w.extend([0xD8D8_0010, 0x1800_0000 | addr, 0xBF8C_C07F]);
            w.extend([0x3A28_28FF, 0x8000_0000]); // v_xor_b32 v20, sign, v20
            w.extend([0xD838_0000 | (at + 1) << 8 | at, 0x0015_140C]);
            w.extend([0xD838_0000 | (at + 3) << 8 | (at + 2), 0x0017_160C]);
            w.extend([0xD834_0000 | 4 * (at + 4), 0x0000_180C]);
            w.push(0xBF90_0022); // GS_EMIT
        }
        w.extend([0xBF90_0012, 0xBF90_0003]); // GS_CUT, GS_DONE
        let io = GeometryIo {
            copy: Box::new(copy_shader(&[])),
            lane_dwords: LANE_DWORDS,
            vertex_dwords: VERTEX_DWORDS,
            max_vertices: 3,
        };
        program(HwStage::Gs, &w, StageIo::Gs(io))
    }

    fn io_of(copy: NativeProgram) -> GeometryIo {
        GeometryIo { copy: Box::new(copy), lane_dwords: LANE_DWORDS, vertex_dwords: VERTEX_DWORDS, max_vertices: 3 }
    }

    #[test]
    fn copy_exports_name_the_ring_dwords_and_constants_they_move() {
        let ring = |r| Some(Source::Ring(r));
        let k = |x| Some(Source::Constant(x));
        assert_eq!(
            copy_exports(&io_of(copy_shader(&[]))).expect("copy"),
            [
                CopyExport { target: 12, channels: [ring(0), ring(1), ring(2), ring(3)] },
                CopyExport { target: 32, channels: [ring(4), k(0), k(0), k(1f32.to_bits())] },
            ]
        );
    }

    #[test]
    fn a_copy_shader_that_computes_or_reads_past_its_vertex_is_refused() {
        // v_add_f32 v5, 1.0, v5
        let computes = copy_shader(&[0x060A_0AF2]);
        assert!(copy_exports(&io_of(computes)).is_err());
        let mut narrow = io_of(copy_shader(&[]));
        narrow.vertex_dwords = 4;
        assert!(copy_exports(&narrow).is_err());
        // a branch that is not past everything
        let mut branches = copy_shader(&[]);
        branches.code[12] -= 1;
        assert!(copy_exports(&io_of(branches)).is_err());
    }
}
