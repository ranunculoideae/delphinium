//! What an emitted shader asks of the GPU, counted from its DXIL: the
//! operations that cost (group barriers, cross-lane operations, branches
//! and loops, memory accesses, kills). For measuring translations
//! (`delphinium translate --bench`), before and after a change to the translator.
//!
//! The counts are read back from the bitcode as [`super::bitcode`] writes
//! it (unabbreviated records only), so they are of the shader as the host
//! gets it, whichever of `emit`'s forms made it. Bitcode with abbreviations
//! (DXC's, as replacement shaders are) is not read: [`census`] gives `None`.

use crate::dxbc::{Container, FourCC};
use crate::dxil::DxilProgram;

/// Counts of one shader's operations, by kind.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Census {
    /// Every instruction, terminators included.
    pub instructions: u32,
    /// Basic blocks.
    pub blocks: u32,
    /// Conditional branches.
    pub branches: u32,
    /// Branches back to an earlier block (blocks are laid out in reverse
    /// postorder, so each is a loop's back edge).
    pub loops: u32,
    /// Compares of a loop's iteration count with the stage's limit
    /// (`lower::LOOP_LIMIT`): one or two per loop the translation bounds.
    pub loop_counters: u32,
    /// Group barriers (`dx.op.barrier`).
    pub barriers: u32,
    /// Wave votes and ballots: any/all true, all equal, ballot, bit counts,
    /// match, quad vote.
    pub ballots: u32,
    /// Reads of other lanes: read lane at, read first lane, quad read and
    /// quad swaps.
    pub lane_reads: u32,
    /// Wave reductions and prefix operations.
    pub wave_ops: u32,
    /// Constant buffer loads.
    pub constant_loads: u32,
    /// Buffer loads, typed and raw.
    pub buffer_loads: u32,
    /// Buffer stores, typed and raw.
    pub buffer_stores: u32,
    /// Texture samples and gathers.
    pub samples: u32,
    /// Texture loads.
    pub texture_loads: u32,
    /// Texture stores.
    pub texture_stores: u32,
    /// Buffer and texture atomics.
    pub atomics: u32,
    /// Loads, stores and atomics of group shared memory.
    pub lds_loads: u32,
    pub lds_stores: u32,
    pub lds_atomics: u32,
    /// Loads from constant tables (internal globals).
    pub table_loads: u32,
    /// Kills (`dx.op.discard`).
    pub discards: u32,
}

impl Census {
    /// The names of [`Census::values`], in order.
    pub const NAMES: [&'static str; 21] = [
        "instructions",
        "blocks",
        "branches",
        "loops",
        "loop_counters",
        "barriers",
        "ballots",
        "lane_reads",
        "wave_ops",
        "constant_loads",
        "buffer_loads",
        "buffer_stores",
        "samples",
        "texture_loads",
        "texture_stores",
        "atomics",
        "lds_loads",
        "lds_stores",
        "lds_atomics",
        "table_loads",
        "discards",
    ];

    pub fn values(&self) -> [u32; 21] {
        [
            self.instructions,
            self.blocks,
            self.branches,
            self.loops,
            self.loop_counters,
            self.barriers,
            self.ballots,
            self.lane_reads,
            self.wave_ops,
            self.constant_loads,
            self.buffer_loads,
            self.buffer_stores,
            self.samples,
            self.texture_loads,
            self.texture_stores,
            self.atomics,
            self.lds_loads,
            self.lds_stores,
            self.lds_atomics,
            self.table_loads,
            self.discards,
        ]
    }

    /// Counts one call of DXIL operation `opcode`.
    fn op(&mut self, opcode: i64) {
        let n = match opcode {
            80 => &mut self.barriers,
            113..=116 | 135 | 136 | 165 | 167 | 222 => &mut self.ballots,
            117 | 118 | 122 | 123 => &mut self.lane_reads,
            119..=121 | 166 => &mut self.wave_ops,
            58 | 59 => &mut self.constant_loads,
            68 | 139 => &mut self.buffer_loads,
            69 | 140 => &mut self.buffer_stores,
            60..=65 | 73 | 74 | 223 | 224 => &mut self.samples,
            66 => &mut self.texture_loads,
            67 | 225 => &mut self.texture_stores,
            78 | 79 => &mut self.atomics,
            82 => &mut self.discards,
            _ => return,
        };
        *n += 1;
    }
}

/// The census of a translated shader's container (`HostShader::dxil`);
/// `None` for one whose bitcode [`super::bitcode`] did not write.
pub fn census(container: &[u8]) -> Option<Census> {
    let c = Container::parse(container).ok()?;
    let program = DxilProgram::parse(c.part(FourCC::DXIL)?.data).ok()?;
    of_bitcode(program.bitcode)
}

/// True only for emitter bitcode with a single body containing just `ret void`.
/// A count of one instruction alone could also describe a branch to itself.
pub fn returns_immediately(container: &[u8]) -> bool {
    let Ok(c) = Container::parse(container) else { return false };
    let Some(part) = c.part(FourCC::DXIL) else { return false };
    let Ok(program) = DxilProgram::parse(part.data) else { return false };
    read(program.bitcode).is_some_and(|r| r.only_return())
}

/// What a value is, as far as the census needs to know.
#[derive(Clone, Copy, PartialEq)]
enum Value {
    Other,
    Function,
    Int(i64),
    /// A pointer into address space `n` (a global, or an element of one).
    Pointer(u32),
    /// `x + 1`.
    AddOne,
}

const MODULE_BLOCK: u64 = 8;
const CONSTANTS_BLOCK: u64 = 11;
const FUNCTION_BLOCK: u64 = 12;
const TYPE_BLOCK: u64 = 17;

#[derive(Default)]
struct Reader {
    census: Census,
    bodies: usize,
    void_return: bool,
    /// Per type: whether it is a function type returning void.
    void_fn: Vec<bool>,
    void: Vec<bool>,
    values: Vec<Value>,
    /// The block of the function being read.
    block: u32,
}

/// [`census`] of the bitcode itself.
pub(super) fn of_bitcode(bytes: &[u8]) -> Option<Census> {
    Some(read(bytes)?.census)
}

fn read(bytes: &[u8]) -> Option<Reader> {
    let mut bits = Bits {
        data: bytes,
        pos: 32,
    };
    if bytes.get(..4) != Some(b"BC\xC0\xDE") {
        return None;
    }
    let mut r = Reader::default();
    // The module block, at the top level (abbreviation ids of 2 bits).
    while bits.pos < bytes.len() * 8 {
        if bits.read(2)? != 1 {
            return None;
        }
        r.block(&mut bits)?;
    }
    Some(r)
}

impl Reader {
    fn only_return(&self) -> bool {
        self.bodies == 1 && self.census.blocks == 1 && self.census.instructions == 1 && self.void_return
    }

    /// A block, after its ENTER_SUBBLOCK abbreviation id.
    fn block(&mut self, bits: &mut Bits) -> Option<()> {
        let id = bits.vbr(8)?;
        let width = bits.vbr(4)? as u32;
        bits.align();
        let words = bits.read(32)? as usize;
        if !matches!(
            id,
            MODULE_BLOCK | CONSTANTS_BLOCK | FUNCTION_BLOCK | TYPE_BLOCK
        ) {
            bits.pos += words * 32;
            return Some(());
        }
        let outer = self.values.len();
        if id == FUNCTION_BLOCK {
            self.bodies += 1;
            self.block = 0;
        }
        let mut ops = Vec::new();
        loop {
            match bits.read(width)? {
                0 => {
                    bits.align();
                    break;
                }
                1 => self.block(bits)?,
                3 => {
                    let code = bits.vbr(6)?;
                    let n = bits.vbr(6)?;
                    ops.clear();
                    for _ in 0..n {
                        ops.push(bits.vbr(6)?);
                    }
                    self.record(id, code, &ops)?;
                }
                // Abbreviations: not ours.
                _ => return None,
            }
        }
        // A function's own values are its own.
        if id == FUNCTION_BLOCK {
            self.values.truncate(outer);
        }
        Some(())
    }

    fn record(&mut self, block: u64, code: u64, ops: &[u64]) -> Option<()> {
        match block {
            TYPE_BLOCK => match code {
                // NUMENTRY, STRUCT_NAME: no type
                1 | 19 => {}
                // FUNCTION: [vararg, return type, parameters...]
                21 => {
                    let ret = *ops.get(1)? as usize;
                    self.void_fn.push(*self.void.get(ret)?);
                    self.void.push(false);
                }
                _ => {
                    self.void_fn.push(false);
                    self.void.push(code == 2);
                }
            },
            MODULE_BLOCK => match code {
                // GLOBALVAR: [type, address space << 2 | flags, ...]
                7 => self.values.push(Value::Pointer((*ops.get(1)? >> 2) as u32)),
                8 => self.values.push(Value::Function),
                _ => {}
            },
            CONSTANTS_BLOCK => match code {
                1 => {}
                4 => {
                    let v = *ops.first()?;
                    let magnitude = (v >> 1) as i64;
                    self.values
                        .push(Value::Int(if v & 1 == 0 { magnitude } else { -magnitude }));
                }
                _ => self.values.push(Value::Other),
            },
            FUNCTION_BLOCK => self.instruction(code, ops)?,
            _ => {}
        }
        Some(())
    }

    /// The value `rel` places before the next one.
    fn at(&self, rel: u64) -> Option<Value> {
        let i = (self.values.len() as u64).checked_sub(rel)?;
        self.values.get(i as usize).copied()
    }

    fn instruction(&mut self, code: u64, ops: &[u64]) -> Option<()> {
        let op = |i: usize| ops.get(i).copied();
        if code == 1 {
            // DECLAREBLOCKS
            self.census.blocks += op(0)? as u32;
            return Some(());
        }
        self.census.instructions += 1;
        let value = match code {
            // BINOP: [a, b, opcode]; an add (0) of a constant 1
            2 => {
                let one = |rel| self.at(rel) == Some(Value::Int(1));
                if op(2)? == 0 && (one(op(0)?) || one(op(1)?)) {
                    Value::AddOne
                } else {
                    Value::Other
                }
            }
            // CMP2: [a, b, predicate]; an iteration count against the
            // limit (IUGE, IULT)
            28 => {
                let limit = matches!(self.at(op(1)?), Some(Value::Int(n))
                    if super::lower::LOOP_LIMIT.iter().any(|&l| i64::from(l) == n));
                if limit && matches!(op(2)?, 35 | 36) && self.at(op(0)?) == Some(Value::AddOne) {
                    self.census.loop_counters += 1;
                }
                Value::Other
            }
            // GEP: [inbounds, type, pointer, indices...]
            43 => match self.at(op(2)?)? {
                Value::Pointer(space) => Value::Pointer(space),
                _ => Value::Other,
            },
            // LOAD: [pointer, type, align, volatile]
            20 => {
                match self.at(op(0)?)? {
                    Value::Pointer(3) => self.census.lds_loads += 1,
                    _ => self.census.table_loads += 1,
                }
                Value::Other
            }
            // STORE: [pointer, value, align, volatile]
            44 => {
                self.census.lds_stores += u32::from(self.at(op(0)?)? == Value::Pointer(3));
                return Some(());
            }
            // ATOMICRMW, CMPXCHG: [pointer, ...]
            38 | 46 => {
                self.census.lds_atomics += u32::from(self.at(op(0)?)? == Value::Pointer(3));
                Value::Other
            }
            // CALL: [attributes, cc, function type, callee, arguments...]
            34 => {
                if self.at(op(3)?)? != Value::Function {
                    return None;
                }
                if let Some(Value::Int(opcode)) = op(4).and_then(|a| self.at(a)) {
                    self.census.op(opcode);
                }
                if *self.void_fn.get(op(2)? as usize)? {
                    return Some(());
                }
                Value::Other
            }
            // RET; BR: [target] or [then, else, condition]
            10 | 11 => {
                self.void_return |= code == 10 && ops.is_empty();
                if ops.len() == 3 {
                    self.census.branches += 1;
                }
                let back = ops
                    .iter()
                    .take(2)
                    .filter(|&&t| t <= u64::from(self.block))
                    .count();
                self.census.loops += back as u32;
                self.block += 1;
                return Some(());
            }
            // CAST: [value, type, opcode]; a bitcast keeps a pointer's space
            3 => match self.at(op(0)?)? {
                Value::Pointer(space) if op(2)? == 11 => Value::Pointer(space),
                _ => Value::Other,
            },
            // EXTRACTVAL, VSELECT, PHI
            26 | 29 | 16 => Value::Other,
            // anything else: not written by `bitcode`
            _ => return None,
        };
        self.values.push(value);
        Some(())
    }
}

/// An LLVM bitstream: little-endian, from bit 0 of each byte.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    fn read(&mut self, n: u32) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..n {
            let byte = *self.data.get(self.pos / 8)?;
            v |= u64::from(byte >> (self.pos % 8) & 1) << i;
            self.pos += 1;
        }
        Some(v)
    }

    fn vbr(&mut self, n: u32) -> Option<u64> {
        let hi = 1 << (n - 1);
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let piece = self.read(n)?;
            v |= (piece & (hi - 1)).checked_shl(shift)?;
            if piece & hi == 0 {
                return Some(v);
            }
            shift += n - 1;
            if shift >= 64 {
                return None;
            }
        }
    }

    fn align(&mut self) {
        self.pos = self.pos.next_multiple_of(32);
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitcode::{Attr, Bin, Module, Term, pred};
    use super::{Census, of_bitcode};

    #[test]
    fn a_single_branch_is_not_a_return() {
        for (term, empty) in [(Term::Ret, true), (Term::Br(0), false)] {
            let mut m = Module::default();
            let void = m.void();
            let fty = m.func_ty(void, vec![]);
            m.ptr(fty);
            m.function("main", fty, None, true);
            let entry = m.new_block();
            m.terminate(entry, term);
            assert_eq!(super::read(&m.write()).unwrap().only_return(), empty);
        }
    }

    /// A module of every kind counted, written as `emit` writes them: each
    /// count is exact, and void calls and stores take no value number.
    #[test]
    fn counts_each_kind_of_a_written_module() {
        let mut m = Module::default();
        let (void, i32t, i1) = (m.void(), m.int(32), m.int(1));
        let arr = m.array(4, i32t);
        let lds = m.global("lds", arr, 3);
        let (zero, one) = (m.i32(0), m.i32(1));
        let init = m.aggregate(arr, &[zero, one, zero, one]);
        let table = m.constant_global("table", init);
        let declare = |m: &mut Module, name: &str, ret, params, attr| {
            let fty = m.func_ty(ret, params);
            m.ptr(fty);
            m.function(name, fty, Some(attr), false)
        };
        let barrier = declare(
            &mut m,
            "dx.op.barrier",
            void,
            vec![i32t, i32t],
            Attr::NoDuplicate,
        );
        let ballot = declare(
            &mut m,
            "dx.op.waveAnyTrue",
            i1,
            vec![i32t, i1],
            Attr::NoUnwind,
        );
        let read = declare(
            &mut m,
            "dx.op.waveReadLaneFirst.i32",
            i32t,
            vec![i32t, i32t],
            Attr::NoUnwind,
        );
        let store = declare(
            &mut m,
            "dx.op.rawBufferStore.i32",
            void,
            vec![i32t, i32t],
            Attr::NoUnwind,
        );
        let discard = declare(
            &mut m,
            "dx.op.discard",
            void,
            vec![i32t, i1],
            Attr::NoUnwind,
        );
        let fty = m.func_ty(void, vec![]);
        m.ptr(fty);
        m.function("main", fty, None, true);
        let [entry, header, exit] = [m.new_block(), m.new_block(), m.new_block()];

        // entry: an LDS store, a table load, a barrier
        let at = m.element(entry, lds, one);
        m.store(entry, at, one);
        let at = m.element(entry, table, one);
        let loaded = m.load(entry, at);
        let (k80, k2) = (m.i32(80), m.i32(2));
        m.call(entry, barrier, vec![k80, k2]);
        m.terminate(entry, Term::Br(header));

        // header: a loop onto itself, bounded by its iteration count
        let count = m.phi(header, i32t);
        let next = m.bin(header, Bin::Add, count, one);
        let t = m.bool(true);
        let k113 = m.i32(113);
        let any = m.call(header, ballot, vec![k113, t]);
        let k118 = m.i32(118);
        let first = m.call(header, read, vec![k118, loaded]);
        let k140 = m.i32(140);
        m.call(header, store, vec![k140, first]);
        let limit = m.i32(super::super::lower::LOOP_LIMIT[2]);
        let go = m.cmp(header, pred::IULT, next, limit);
        let both = m.bin(header, Bin::And, go, any);
        let lane = m.element(header, lds, zero);
        m.atomic(header, super::super::bitcode::Rmw::Add, lane, one);
        m.terminate(header, Term::CondBr(both, header, exit));
        m.set_phi(count, vec![(zero, entry), (next, header)]);

        // exit: a kill
        let (k82, f) = (m.i32(82), m.bool(false));
        m.call(exit, discard, vec![k82, f]);
        m.terminate(exit, Term::Ret);

        assert!(!super::read(&m.write()).unwrap().only_return());
        let got = of_bitcode(&m.write()).expect("our own bitcode");
        let want = Census {
            // 6 in entry, 10 in the header, 2 in exit
            instructions: 18,
            blocks: 3,
            branches: 1,
            loops: 1,
            loop_counters: 1,
            barriers: 1,
            ballots: 1,
            lane_reads: 1,
            buffer_stores: 1,
            lds_stores: 1,
            lds_atomics: 1,
            table_loads: 1,
            discards: 1,
            ..Census::default()
        };
        assert_eq!(got, want);
        assert_eq!(Census::NAMES.len(), want.values().len());
    }

    #[test]
    fn refuses_what_it_cannot_read() {
        assert_eq!(of_bitcode(b"not bitcode"), None);
        // an abbreviation definition (id 2) at the top level
        assert_eq!(of_bitcode(b"BC\xC0\xDE\x02\x00\x00\x00"), None);
        assert_eq!(super::census(b"DXBC"), None);
    }
}

/// Programs as the console runs them, lowered and counted.
#[cfg(test)]
mod lowered_tests {
    use crate::native::{
        ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
    };
    use crate::{io, ir, resource, structure};

    const S_ENDPGM: u32 = 0xBF81_0000;
    const S_BARRIER: u32 = 0xBF8A_0000;

    /// SOP1 `s_mov_b32 sdst, src0`.
    const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
        0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
    }
    /// SOP2 `s_add_u32 sdst, src0, src1`.
    const fn s_add_u32(sdst: u8, src0: u8, src1: u8) -> u32 {
        0x8000_0000 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
    }
    /// SOPC `s_cmp_lt_u32 src0, src1`.
    const fn s_cmp_lt_u32(src0: u8, src1: u8) -> u32 {
        0xBF00_0000 | 0x0A << 16 | (src1 as u32) << 8 | src0 as u32
    }
    /// SOPP `s_cbranch_scc1` `rel` dwords from the next instruction.
    const fn s_cbranch_scc1(rel: i16) -> u32 {
        0xBF80_0000 | 0x05 << 16 | rel as u16 as u32
    }
    /// SMEM `s_load_dwordx4 s[dst:dst+3], s[base:base+1], 0`.
    const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25,
        ]
    }
    /// MUBUF `buffer_store_dword vdata, off, s[srsrc:srsrc+3], 0`.
    const fn buffer_store_dword(vdata: u8, srsrc: u8) -> [u32; 2] {
        [
            0x38 << 26 | 0x1C << 18,
            0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
        ]
    }

    /// The census of a compute program of `threads` that runs `body` with
    /// a root constant in `s0` and a raw buffer's descriptor in `s[8:11]`,
    /// then stores `v0` to it.
    /// The raw view of a table entry read from user data takes its slot as the host bounds it
    /// (`d3d12x::draw::bounded`), with no clamp of its own to the heap.
    #[test]
    fn a_view_slot_the_host_bounds_takes_no_clamp() {
        use crate::emit::shader::{TEST_VIEW_LIMIT, recording};
        TEST_VIEW_LIMIT.set((1 << 21) - 1);
        // s_buffer_load_dword s12, s[8:11], s0 (an immediate offset reads a root view of its
        // own); v_mov_b32 v0, s12
        let body = [0x3D << 26 | 0x08 << 18 | 12 << 6 | 8 >> 1, 0, 0x7E00_0000 | 1 << 9 | 12];
        let (_, emitted) = recording(|| lowered(&body, [64, 1, 1]));
        TEST_VIEW_LIMIT.set(0);
        // the constants' raw handle, made of the word with no clamp between
        let at = emitted.windows(2).position(|w| w == ["createHandleFromHeap", "handle 0xb 0x0"]).expect("the constants' handle");
        assert_ne!(emitted[at - 1], "binary.i32", "{emitted:?}");
    }

    fn lowered(body: &[u32], threads: [u32; 3]) -> super::Census {
        let mut words = vec![s_mov_b32(5, 0x80)];
        words.extend_from_slice(&s_load_dwordx4(8, 4));
        words.extend_from_slice(body);
        words.extend_from_slice(&buffer_store_dword(0, 8));
        words.push(S_ENDPGM);
        let param = |root, sgprs, user_data, slot| RootParam {
            root,
            table_offset_dwords: 0,
            sgprs,
            base_register: 0,
            user_data,
            slot,
        };
        let native = NativeProgram {
            stage: HwStage::Cs,
            wave64: false,
            vgprs: 8,
            layout: vec![
                param(RootType::Constants, 4, 0, 0),
                param(RootType::Table, 1, 4, 1),
            ],
            used: vec![UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            }],
            io: StageIo::Cs(ComputeIo {
                rsrc2: 5 << 1,
                threads,
            }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
        let st = structure::structure(&p).expect("structure");
        let res =
            resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
        let io = io::raise(&p, &native).expect("io::raise");
        let l = super::super::lower::lower(&super::super::lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })
        .expect("lower");
        super::census(&l.dxil).expect("a census of the translation")
    }

    /// A normalized buffer channel converts by its quotient alone, a multiply and a
    /// multiply-add past a scaled channel's conversion, and a signed one's a maximum
    /// more (its lowest code is -1.0): no compare or select for its ends or its sign.
    #[test]
    fn a_normalized_buffer_channel_converts_without_compares() {
        let count = |format| lowered(&crate::emit::buffer_tests::gpu::tbuffer_load_body(0, format), [64, 1, 1]).instructions;
        // 16_UNORM against 16_USCALED, 16_SNORM against 16_SSCALED
        assert_eq!((count(7) - count(9), count(8) - count(10)), (2, 3));
    }

    #[test]
    fn a_lowered_loop_counts_one_loop_with_its_iteration_bound() {
        // s20 = 0; do s20 += 1 while s20 < s0
        let c = lowered(
            &[
                s_mov_b32(20, 0x80),
                s_add_u32(20, 20, 0x81),
                s_cmp_lt_u32(20, 0),
                s_cbranch_scc1(-3),
            ],
            [1, 1, 1],
        );
        assert_eq!(c.loops, 1, "{c:?}");
        assert!(c.loop_counters >= 1, "{c:?}");
        assert!(c.branches >= 1, "{c:?}");
        assert_eq!(c.buffer_stores, 1, "{c:?}");
        assert_eq!(c.barriers, 0, "{c:?}");
    }

    /// A legacy product of a factor that may be infinite (a reciprocal's) tests for a zero
    /// factor with one compare, of the lesser magnitude, and selects: the magnitudes and
    /// their minimum are one `v_min_f32` on AMD (abs is a source modifier), where a compare
    /// of each factor and their `or` were three.
    #[test]
    fn a_legacy_products_zero_test_is_one_compare_of_the_lesser_magnitude() {
        // v_rcp_f32 v5, v0; v_mul_legacy_f32 v0, v5, v0 (or v_mul_f32)
        let rcp = 0x7E00_0000 | 5 << 17 | 0x2A << 9 | 256;
        let [legacy, plain] = [0x07, 0x08].map(|op| lowered(&[rcp, op << 25 | 0 << 17 | 0 << 9 | (256 + 5)], [64, 1, 1]).instructions);
        // FAbs twice, FMin, the compare, the select
        assert_eq!(legacy, plain + 5);
    }

    /// A legacy product of two factors that are finite whatever the program reads (here
    /// converted integers) is the plain product, whatever its destination held (a
    /// reciprocal, an old value the IR reads, kept where EXEC is off).
    #[test]
    fn a_legacy_product_of_finite_factors_is_the_plain_product() {
        // v_rcp_f32 v0, v1; v_cvt_f32_u32 v2, v2; v_cvt_f32_u32 v3, v3;
        // v_mul_legacy_f32 v0, v2, v3 (or v_mul_f32)
        let rcp = 0x7E00_0000 | 0x2A << 9 | (256 + 1);
        let convert = |r: u32| 0x7E00_0000 | r << 17 | 0x06 << 9 | (256 + r);
        let [legacy, plain] = [0x07, 0x08].map(|op| lowered(&[rcp, convert(2), convert(3), op << 25 | 3 << 9 | (256 + 2)], [64, 1, 1]).instructions);
        assert_eq!(legacy, plain);
    }

    /// A clamped legacy product is the plain product: the clamp (DX10's, NaN to 0) makes
    /// the NaN of `0 × ∞` the legacy rule's 0.
    #[test]
    fn a_clamped_legacy_product_is_the_plain_product() {
        // v_rcp_f32 v5, v0; v_mul_legacy_f32 v0, v5, v0 clamp (or v_mul_f32), as VOP3
        let rcp = 0x7E00_0000 | 5 << 17 | 0x2A << 9 | 256;
        let clamped = |op: u32| [0xD400_8000 | op << 16, (256 + 5) | 256 << 9];
        let [legacy, plain] = [0x107, 0x108].map(|op| lowered(&[&[rcp][..], &clamped(op)].concat(), [64, 1, 1]).instructions);
        assert_eq!(legacy, plain);
    }

    /// A reciprocal of `max(x, k)`, `k` a positive constant, is finite whatever `x` is (a
    /// NaN gives `k`, an infinity 0): of a legacy product of it and a float read as it is,
    /// only it is tested for zero, one compare and a select.
    #[test]
    fn a_legacy_product_of_a_floored_reciprocal_tests_it_alone() {
        // v_max_f32 v1, 1.0, v0; v_rcp_f32 v2, v1; v_mul_legacy_f32 v0, v2, v3 (or v_mul_f32)
        let (max, rcp) = (0x10 << 25 | 1 << 17 | 242, 0x7E00_0000 | 2 << 17 | 0x2A << 9 | (256 + 1));
        let [legacy, plain] = [0x07, 0x08].map(|op| lowered(&[max, rcp, op << 25 | 3 << 9 | (256 + 2)], [64, 1, 1]).instructions);
        assert_eq!(legacy, plain + 2);
    }

    /// A reciprocal root of the square of a converted integer plus one is a finite number
    /// away from zero whatever the program reads: a legacy product of it is the plain
    /// product. Of a float read as it is (a NaN or an infinity may come in), the rule stays.
    #[test]
    fn a_legacy_product_of_a_root_away_from_zero_is_the_plain_product() {
        // [v_cvt_f32_u32 v0, v0]; v_mul_f32 v1, v0, v0; v_add_f32 v1, 1.0, v1;
        // v_rsq_f32 v2, v1; v_mul_legacy_f32 v0, v2, v3 (or v_mul_f32)
        let convert = 0x7E00_0000 | 0x06 << 9 | 256;
        let rest = [0x08 << 25 | 1 << 17 | 256, 0x03 << 25 | 1 << 17 | 1 << 9 | 242, 0x7E00_0000 | 2 << 17 | 0x2E << 9 | (256 + 1)];
        let product = |body: &[u32]| {
            [0x07, 0x08].map(|op| lowered(&[body, &rest, &[op << 25 | 3 << 9 | (256 + 2)]].concat(), [64, 1, 1]).instructions)
        };
        let [legacy, plain] = product(&[convert]);
        assert_eq!(legacy, plain);
        let [legacy, plain] = product(&[]);
        assert!(legacy > plain);
    }

    /// A legacy product by a normal constant, an inline float or a literal (a gamma's 1/2.2
    /// beside a logarithm), is the plain product: they differ only in a zero's sign. By a
    /// denormal constant the rule stays; by zero the product is +0 whatever the other is.
    #[test]
    fn a_legacy_product_by_a_normal_constant_is_the_plain_product() {
        // v_log_f32 v5, v0; v_mul_legacy_f32 v0, <src0>, v5 (or v_mul_f32), a literal after
        let log = 0x7E00_0000 | 5 << 17 | 0x27 << 9 | 256;
        let product = |op: u32, src0: u32, literal: &[u32]| {
            lowered(&[&[log, op << 25 | 5 << 9 | src0][..], literal].concat(), [64, 1, 1]).instructions
        };
        // 0.5 inline, then 1/2.2
        assert_eq!(product(0x07, 240, &[]), product(0x08, 240, &[]));
        assert_eq!(product(0x07, 255, &[0x3EE8_BA2F]), product(0x08, 255, &[0x3EE8_BA2F]));
        // by a denormal the rule stays; by zero the product is +0
        assert!(product(0x07, 255, &[1]) > product(0x08, 255, &[1]));
        assert!(product(0x07, 255, &[0]) < product(0x08, 255, &[0]));
    }

    /// A table entry at a constant place past those user data holds (48 entries before it,
    /// each stored through) is read at its word plus the table's dword over 8 (the host's
    /// list offset, a shift the entries past them share); at a computed place, with the
    /// term's own instruction, its add and both shifts of the console's byte address.
    #[test]
    fn a_table_entry_at_a_constant_place_is_read_with_the_lists_shift() {
        let mut constant = Vec::new();
        for entry in 1..=48 {
            let [load, at] = s_load_dwordx4(12, 4);
            constant.extend([load, at | 32 * entry]);
            constant.extend_from_slice(&buffer_store_dword(0, 12));
        }
        // s7 = s4 & 64, s6 = s4 + s7, s7 = 0
        let mut computed = constant.clone();
        computed.extend([0x8700_0000 | 7 << 16 | 0xC0 << 8 | 4, s_add_u32(6, 4, 7), s_mov_b32(7, 0x80)]);
        computed.extend_from_slice(&s_load_dwordx4(8, 6));
        let [constant, computed] = [constant, computed].map(|body| lowered(&body, [1, 1, 1]).instructions);
        assert_eq!(computed, constant + 4);
    }

    #[test]
    fn a_lowered_group_barrier_counts_once() {
        let c = lowered(&[S_BARRIER], [64, 1, 1]);
        assert_eq!(c.barriers, 1, "{c:?}");
        assert_eq!((c.loops, c.loop_counters, c.discards), (0, 0, 0), "{c:?}");
        assert_eq!(c.buffer_stores, 1, "{c:?}");
    }

    /// A median of a value and two constant bounds is their clamp, a maximum and a minimum,
    /// not the least of three maxima.
    #[test]
    fn a_median_between_two_constants_is_a_clamp() {
        // v_med3_f32 v0, v0, -1.0, 1.0; or v_max_f32 v0, -1.0, v0; v_min_f32 v0, 1.0, v0
        let med3 = lowered(&[0xD557_0000, 256 | 243 << 9 | 242 << 18], [64, 1, 1]).instructions;
        let clamp = lowered(&[0x10 << 25 | 243, 0x0F << 25 | 242], [64, 1, 1]).instructions;
        assert_eq!(med3, clamp);
    }
}
