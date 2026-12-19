//! Native GFX10 programs that the console compiler stores in a `DXIL` part.
//!
//! An `XDAT` index after the program header lists blobs stored around the
//! bitcode; one or more of them hold native programs, zlib-packed (a vertex
//! shader can carry two: compiled for use with and without a geometry
//! shader). Layout as observed in shipped titles (index offsets are relative
//! to the part data):
//!
//! ```text
//! +0x18 "XDAT"  u32 entry count, u32 (0x24 seen), then per entry:
//!               u32 kind, u32 offset, u32 size
//! kind 0x0d     "XBCH" u32 version (3), u64 packed size, u64 unpacked size,
//!               zlib stream
//! unpacked      "FSSM" u32 version (0x101), u64 payload size, payload
//! payload +0x00 u64 graphics slot count (6)
//!         +0x08 u64 record offsets: LS HS ES GS VS PS (0x08..0x30),
//!               mesh 0x48, compute 0x60; unused ones are 0xDEADBEEF_DEADBEEF
//! record  +0x00 u64 code offset, +0x08 u64 code size (payload-relative),
//!         +0x14 u32 flags: bit 5 wave32 (else wave64)
//!         +0x28 u64 root layout table, +0x30 u64 used-resource table
//!               (payload-relative), +0x38 u32 and +0x3c u32 their counts
//!         +0x50 u32 bits 0-9 VGPRs used, bits 20-27 SGPRs used
//! layout  20 B: u32 root type, u32 table offset (dwords), u32 user SGPRs,
//!               u32 base register, u8 first user-data dword, u8 root slot,
//!               u16 0
//! used    20 B: u8 resource type, u8 root type, u16 0, u32 table offset
//!               (dwords), u32 lower bound, u32 stride, u8 descriptor
//!               dwords, u8 first user-data dword, u8 root slot, u8 0
//! ```
//!
//! Stage data follows the record; offsets from its end (E = record + 0x54):
//!
//! ```text
//! PS  E+0x24  32 inputs of 8 B: u8 usage, u8 signature row, u8 channel
//!             mask, u8 attribute (v_interp `attr`), u8 default, u8 second
//!             row (of a packed pair), u8 parameter slot, u8 flags (bit 0
//!             flat, 1 linear, 3 fp16, 4 fp16 packed); E+0x124 u32 count
//!     E+0x134 u32 SPI_PS_INPUT_ADDR, E+0x138 u32 DB_SHADER_CONTROL
//!     E+0x148 u32 export patch size (dwords), E+0x14c 8 patches, one per
//!             MRT: u32 code offset (dwords, -1 none), then the export code
//!             for each color format in 10 slots of 10 dwords (ZERO, 32_R,
//!             32_GR, 32_AR, FP16, UNORM16, SNORM16, UINT16, SINT16, 32_ABGR)
//! VS  E+0x24  32 inputs of 5 B: u8 usage, u8 row, u8 channel mask, u8 VGPR
//!             of channel 0 (channel k in VGPR + k), u8 highest channel;
//!             E+0xc4 u32 count
//!     E+0xc8  32 outputs of 6 B: u8 usage, u8 row, u8 parameter (`exp
//!             param<n>`), u8 row again, u8 slot, u8 flags (bit 0 fp16,
//!             bit 1 two fp16 values per dword); E+0x188 u32 count
//! CS  E+0x24  u32 COMPUTE_PGM_RSRC2, E+0x28 u32 x3 thread-group size
//! MS  E+0xc8  outputs as VS, E+0x188 count; the param byte's bit 7 marks a
//!             per-primitive output (`PSG1` row); the 3 bytes more are the
//!             second row of a packed pair, a slot, flags (bit 0 fp16, bit 1
//!             two fp16 elements packed)
//!     E+0x18c u32 SPI_VS_OUT_CONFIG, SPI_SHADER_POS_FORMAT,
//!             PA_CL_VS_OUT_CNTL, VGT_STRMOUT_CONFIG, SPI_SHADER_PGM_RSRC2_GS,
//!             VGT_GS_OUT_PRIM_TYPE, VGT_GS_INSTANCE_CNT, SPI_SHADER_IDX_FORMAT
//!     E+0x448 u16 thread-group size in lanes, u16 maximum vertices,
//!             u16 maximum primitives, u8 user SGPRs, u8 output topology
//!             (2 triangles); code follows at E+0x45c
//! GS  E+0x34  the copy shader's record: a VS program that reads one emitted
//!             vertex from the GS-VS ring and exports it; its stage data
//!             follows at E+0x88, as a VS's
//!     E+0x27c u32 ring dwords per GS lane, E+0x284 u32 maximum vertices,
//!             E+0x28c u32 ring dwords per vertex
//! record +0x4c u32 LDS bytes (`lds_byte_size`; mesh programs read it here)
//! ```
//!
//! Rows are registers of the container's signature parts (`ISG1`, `OSG1`).
//! The other merged stages keep their stage data in another layout (not
//! read).
//!
//! Other kinds seen: 0x07 program header + bitcode (or a stub when stripped),
//! 0x0a `xbop` (compiler options), 0x0e a table not decoded yet, 0x10 and
//! 0x12 16-byte blobs (0x10 is the shader hash).
//! Unknown versions are rejected so a format change shows up as an error.

use crate::ShaderError::{self, Malformed};
use crate::dxbc::{u32_at, u64_at};

const XDAT_OFFSET: usize = 0x18;
const MAX_XDAT_ENTRIES: usize = 64;
const KIND_NATIVE: u32 = 0x0d;
const XBCH_VERSION: u32 = 3;
const XBCH_HEADER: usize = 0x18;
const FSSM_VERSION: u32 = 0x101;
const FSSM_HEADER: usize = 0x10;
const GRAPHICS_SLOT_COUNT: u64 = 6;
/// Where each stage's record offset sits in the FSSM payload.
const SLOTS: [(HwStage, usize); 8] = [
    (HwStage::Ls, 0x08),
    (HwStage::Hs, 0x10),
    (HwStage::Es, 0x18),
    (HwStage::Gs, 0x20),
    (HwStage::Vs, 0x28),
    (HwStage::Ps, 0x30),
    (HwStage::Ms, 0x48),
    (HwStage::Cs, 0x60),
];
const ABSENT: u64 = 0xDEAD_BEEF_DEAD_BEEF;
const RECORD_SIZE: u64 = 0x54;
const RECORD_FLAGS: usize = 0x14;
const FLAG_WAVE32: u32 = 1 << 5;
const RECORD_REGS: usize = 0x50;
const RECORD_LAYOUT: usize = 0x28;
const RECORD_USED: usize = 0x30;
const RECORD_COUNTS: usize = 0x38;
const ENTRY_SIZE: u64 = 20;
const MAX_SEMANTICS: u32 = 32;
const PS_INPUTS: usize = 0x24;
const PS_INPUT_COUNT: usize = 0x124;
const PS_INPUT_ADDR: usize = 0x134;
const PS_DB_SHADER_CONTROL: usize = 0x138;
const PS_PATCH_SIZE: usize = 0x148;
const PS_PATCHES: usize = 0x14c;
const PATCH_SLOT_DWORDS: usize = 10;
/// The variant that exports every channel as a raw 32-bit value.
const PATCH_FULL: usize = 9;
const PATCH_BYTES: usize = 4 + 10 * PATCH_SLOT_DWORDS * 4;
const MRTS: usize = 8;
const VS_INPUTS: usize = 0x24;
const VS_INPUT_COUNT: usize = 0xc4;
const VS_OUTPUTS: usize = 0xc8;
const VS_OUTPUT_COUNT: usize = 0x188;
const CS_RSRC2: usize = 0x24;
const CS_THREADS: usize = 0x28;
const RECORD_LDS: usize = 0x4c;
const MS_CLIP_CNTL: usize = 0x194;
const MS_INFO: usize = 0x448;
const GS_COPY: u64 = 0x34;
const GS_LANE_DWORDS: usize = 0x27c;
const GS_MAX_VERTICES: usize = 0x284;
const GS_VERTEX_DWORDS: usize = 0x28c;
/// Unpacked blobs are a few KiB; refuse to allocate for absurd sizes.
const MAX_UNPACKED: u64 = 16 << 20;

/// Hardware shader stage a native program runs as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HwStage {
    Ls,
    Hs,
    Es,
    Gs,
    Vs,
    Ps,
    /// Mesh shader.
    Ms,
    Cs,
}

impl HwStage {
    /// The SGPR holding user-data dword `index`: merged stages (and mesh
    /// shaders, which run as one) have 8 system SGPRs first.
    pub fn user_sgpr(self, index: u8) -> u8 {
        match self {
            HwStage::Ls | HwStage::Hs | HwStage::Es | HwStage::Gs | HwStage::Ms => {
                index.saturating_add(8)
            }
            HwStage::Vs | HwStage::Ps | HwStage::Cs => index,
        }
    }

    /// Whether a container's program of this stage is the one translated: not the first
    /// halves of merged stages (ES, LS) nor the hull stage, which the host does not run.
    pub fn translated(self) -> bool {
        !matches!(self, HwStage::Ls | HwStage::Hs | HwStage::Es)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeProgram {
    pub stage: HwStage,
    /// Runs as 64 lanes per wave (else 32); sizes lane masks.
    pub wave64: bool,
    /// VGPRs the program uses (v0 up to this), the bound of indexed access.
    pub vgprs: u16,
    /// Where the root signature's parameters arrive (user SGPRs).
    pub layout: Vec<RootParam>,
    /// The descriptors the program reads, by root parameter.
    pub used: Vec<UsedResource>,
    pub io: StageIo,
    /// GFX10 machine code, as stored.
    pub code: Vec<u8>,
}

// The console passes the pixel collision wave ID in s18. The host orders
// overlapping fragments through rasterizer-ordered UAVs. Supply the equivalent
// of wave 1, packer 0, with no earlier overlap and exiting ID 1. Keep the
// interleaved vector instructions intact. Each entry checks the source
// operand before substituting it, including the literal words of s_bfe_u32.
const PIXEL_WAVE_INPUTS: &[(usize, u32, u32)] = &[
    (0, 0x9381_ff12, 0xbe81_0380), // packer
    (1, 0x0002_001c, 0xbf80_0000),
    (4, 0x9382_ff12, 0xbe82_0381), // own wave ID
    (5, 0x000a_0000, 0xbf80_0000),
    (10, 0x9385_ff12, 0xbe85_0380), // last overlapping wave
    (11, 0x000a_0010, 0xbf80_0000),
    (13, 0x9000_9f12, 0xbe80_0380), // overlap flag
    (22, 0x8102_04ef, 0x8102_0481), // exiting wave ID
    (34, 0x8100_04ef, 0x8100_0481),
];

fn pixel_wait(code: &[u8]) -> Option<usize> {
    let words = code.as_chunks::<4>().0;
    let done = words.iter().rposition(|w| *w == 0xbf90_0007u32.to_le_bytes())?;
    let packer = words[..done].iter().position(|w| *w == 0xb981_1019u32.to_le_bytes())?;
    let start = packer.checked_sub(20)?;
    let wait = words[..done].get(start..start + 37)?;
    let at = |i: usize| u32::from_le_bytes(wait[i]);
    // Check both paths through the collision test. The EXEC select skips
    // the sleep loop when bit 31 is clear. Otherwise the loop rechecks
    // the exiting ID against the newest overlapping wave.
    if at(12) != 0xbe84_0702 || at(15) != 0x8105_0405 || at(19) != 0xbf06_8000
        || at(21) != 0x8580_807e || at(26) != 0xbf08_0502 || at(27) != 0x8582_807e
        || at(30) != 0x8880_0200 || at(31) != 0x87ea_007e || at(32) != 0xbf87_0004
        || at(33) != 0xbf8e_ffff || at(35) != 0xbf0a_0005 || at(36) != 0xbf84_fffc
        || !PIXEL_WAVE_INPUTS.iter().all(|&(i, expected, _)| at(i) == expected)
    {
        return None;
    }
    Some(start)
}

impl NativeProgram {
    // This form orders all three image UAVs. Use the same decision for
    // removing the console wait and declaring the host views ordered.
    pub(crate) fn ordered_wait(&self) -> Option<usize> {
        if self.stage != HwStage::Ps || !self.wave64
            || self.used.iter().filter(|r| r.kind == ResourceType::Uav).count() != 3
        {
            return None;
        }
        pixel_wait(&self.code)
    }

    /// The code with each render target's export patched for its full
    /// 32-bit format, so exports carry the shader's values unconverted (as
    /// the console does at pipeline creation for that format). A program
    /// with a rule of its own that replaces code gets that code here too,
    /// on the hosts the rule is for ([`crate::emit::by_hash`]).
    pub fn patched_code(&self) -> Vec<u8> {
        let mut code = self.code.clone();
        crate::emit::by_hash::replace_code(&mut code);
        if let Some(start) = self.ordered_wait() {
            for &(i, _, value) in PIXEL_WAVE_INPUTS {
                let at = (start + i) * 4;
                code[at..at + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        if let StageIo::Ps { patches, .. } = &self.io {
            for p in patches {
                let at = p.offset as usize * 4;
                for (i, word) in p.code.iter().enumerate() {
                    code[at + 4 * i..at + 4 * i + 4].copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        code
    }
}

/// What a semantic is, as the stage data names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Usage {
    Generic,
    ClipDistance,
    Other(u8),
}

impl Usage {
    fn from_raw(raw: u8) -> Self {
        match raw {
            6 => Usage::Generic,
            7 => Usage::ClipDistance,
            n => Usage::Other(n),
        }
    }
}

/// A pixel shader input: what `v_interp` of attribute `attr` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PsInput {
    pub usage: Usage,
    /// Register in the input signature.
    pub row: u8,
    pub mask: u8,
    pub attr: u8,
    pub flat: bool,
    pub fp16: bool,
    /// Two 16-bit values per dword ([`VsOutput::pack2`]); `row2` is the
    /// second element's register.
    pub pack2: bool,
    pub row2: u8,
}

/// A vertex attribute the fetch shader loads: channel k into VGPR `vgpr + k`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsInput {
    pub usage: Usage,
    pub row: u8,
    pub mask: u8,
    pub vgpr: u8,
}

/// What `exp param<param>` of a vertex shader writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VsOutput {
    pub usage: Usage,
    /// Register in the output signature.
    pub row: u8,
    pub param: u8,
    /// 16-bit values, one per dword (low half) unless `pack2`: then two per
    /// dword, channel c of this row in dword c / 2 (odd channels in the
    /// high half), then a second 16-bit row from the next whole dword (the
    /// next 16-bit row of the signature no entry names).
    pub fp16: bool,
    pub pack2: bool,
    /// A mesh program's second row of a `pack2` pair (`row` when the entry
    /// names none; a vertex program's entry repeats `row` there).
    pub row2: u8,
}

/// The export code of one render target for its full 32-bit format.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportPatch {
    pub mrt: u8,
    /// Where it goes in the code, in dwords.
    pub offset: u32,
    pub code: Vec<u32>,
}

/// Inputs and outputs, for the stages whose stage data is read.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum StageIo {
    #[default]
    None,
    Vs {
        inputs: Vec<VsInput>,
        outputs: Vec<VsOutput>,
    },
    Ps {
        inputs: Vec<PsInput>,
        /// `SPI_PS_INPUT_ADDR`: which system values arrive in VGPRs.
        input_addr: u32,
        /// `DB_SHADER_CONTROL`: depth export, kill.
        db_shader_control: u32,
        patches: Vec<ExportPatch>,
    },
    Cs(ComputeIo),
    Ms(MeshIo),
    Gs(GeometryIo),
}

/// A legacy geometry program's output: lane n of the GS wave writes its
/// emitted vertices one after another into the GS-VS ring in LDS from
/// `(table dword 0xb8 << 8) + s2 + 4 * lane_dwords * n` (the table at user
/// data 0-1), and `s_sendmsg` GS_EMIT and GS_CUT make strips of them. After
/// the wave, the copy shader runs once per emitted vertex with its ring
/// dword offset in v0 and exports it (the stream in s3 bits 24+, 0 here).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeometryIo {
    pub copy: Box<NativeProgram>,
    pub lane_dwords: u32,
    pub vertex_dwords: u32,
    pub max_vertices: u32,
}

/// A mesh program's outputs and limits. It runs as one hardware NGG stage:
/// lane n of the group (`threads` lanes) exports vertex n (`exp pos`,
/// `exp param`) and primitive n (`exp prim`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeshIo {
    /// `exp param<n>` targets; `param` bit 7 set: a per-primitive output,
    /// `row` then a row of the primitive signature (`PSG1`).
    pub outputs: Vec<VsOutput>,
    /// `PA_CL_VS_OUT_CNTL`: which clip and cull distances `pos1+` carry.
    pub clip_cntl: u32,
    /// Thread-group size in lanes (the HLSL group rounded up to waves).
    pub threads: u32,
    pub max_vertices: u32,
    pub max_primitives: u32,
    /// 1 lines, 2 triangles.
    pub topology: u8,
    pub lds_bytes: u32,
}

/// A compute program's dispatch settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComputeIo {
    /// `COMPUTE_PGM_RSRC2`: user SGPRs, which system SGPRs and VGPRs
    /// follow them, LDS size.
    pub rsrc2: u32,
    /// Thread-group size (`numthreads`).
    pub threads: [u32; 3],
}

impl ComputeIo {
    /// User SGPRs before the system ones.
    pub fn user_sgprs(&self) -> u8 {
        (self.rsrc2 >> 1 & 0x1F) as u8
    }

    /// The SGPR of each enabled thread-group id component, in order after
    /// the user SGPRs, then the thread-group info SGPR if enabled.
    pub fn system_sgprs(&self) -> ([Option<u8>; 3], Option<u8>) {
        let mut next = self.user_sgprs();
        let mut take = |bit: u32| {
            (self.rsrc2 >> bit & 1 != 0).then(|| {
                next += 1;
                next - 1
            })
        };
        let ids = [take(7), take(8), take(9)];
        (ids, take(10))
    }

    /// SGPRs the hardware initializes: the user SGPRs, the enabled system
    /// ones, then the scratch wave offset when scratch is enabled (bit 0).
    /// The ones above hold whatever the previous wave left.
    pub fn initialized_sgprs(&self) -> u8 {
        let (ids, info) = self.system_sgprs();
        let end = ids.into_iter().chain([info]).flatten().map(|s| s + 1).max();
        end.unwrap_or(0).max(self.user_sgprs()) + (self.rsrc2 & 1) as u8
    }

    /// Thread id components in v0, v1, v2 (1 to 3).
    pub fn thread_id_vgprs(&self) -> u8 {
        ((self.rsrc2 >> 11 & 3) as u8 + 1).min(3)
    }

    /// LDS bytes per thread group (512-byte granules).
    pub fn lds_bytes(&self) -> u32 {
        (self.rsrc2 >> 15 & 0x1FF) * 512
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RootType {
    Constants,
    /// A 64-bit buffer address.
    Descriptor,
    /// The 32-bit heap address of a descriptor table range.
    Table,
    /// A sampler the root signature fixes.
    ImmediateSampler,
    /// The 32-bit address of the CBV/SRV/UAV heap (SM 6.6 dynamic resources).
    ResourceHeap,
    /// The 32-bit address of the sampler heap.
    SamplerHeap,
    Other(u32),
}

impl RootType {
    fn from_raw(raw: u32) -> Self {
        match raw {
            0 => RootType::Constants,
            1 => RootType::Descriptor,
            3 => RootType::Table,
            4 => RootType::ImmediateSampler,
            5 => RootType::ResourceHeap,
            6 => RootType::SamplerHeap,
            n => RootType::Other(n),
        }
    }
}

/// One root parameter (or table range) and the user SGPRs holding it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RootParam {
    pub root: RootType,
    /// Of the range within its table.
    pub table_offset_dwords: u32,
    /// User SGPRs from `user_data` on.
    pub sgprs: u32,
    /// Shader register of the first descriptor (`b`/`t`/`u`/`s` number).
    pub base_register: u32,
    /// First user-data dword ([`HwStage::user_sgpr`]).
    pub user_data: u8,
    /// Index of the parameter in the root signature.
    pub slot: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResourceType {
    Srv,
    Sampler,
    Cbv,
    Uav,
    Other(u8),
}

/// A descriptor range the program reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UsedResource {
    pub kind: ResourceType,
    pub root: RootType,
    pub table_offset_dwords: u32,
    /// Shader register of the first descriptor read.
    pub lower_bound: u32,
    pub stride: u32,
    /// Size of the descriptor (4 or 8).
    pub dwords: u8,
    pub user_data: u8,
    pub slot: u8,
}

/// The native programs in a `DXIL` part's data; empty for the PC layout.
pub fn native_programs(part: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if part.get(XDAT_OFFSET..XDAT_OFFSET + 4) != Some(b"XDAT") {
        return Ok(Vec::new());
    }
    let count = u32_at(part, XDAT_OFFSET + 4)? as usize;
    if count > MAX_XDAT_ENTRIES {
        return Err(Malformed("implausible XDAT entry count"));
    }
    let mut out = Vec::new();
    for i in 0..count {
        let at = XDAT_OFFSET + 12 + 12 * i;
        if u32_at(part, at)? != KIND_NATIVE {
            continue;
        }
        let offset = u32_at(part, at + 4)?.into();
        let size = u32_at(part, at + 8)?.into();
        let blob = bytes(part, offset, size).ok_or(Malformed("XDAT entry out of bounds"))?;
        out.extend(programs(&unpack(blob)?)?);
    }
    Ok(out)
}

/// A native blob's programs as they lie, packed in it (`XBCH`): what [`native_programs`]
/// reads them from (shader-diff's `--probe` writes its own back).
pub fn unpack(blob: &[u8]) -> Result<Vec<u8>, ShaderError> {
    if blob.get(0..4) != Some(b"XBCH") {
        return Err(Malformed("native blob lacks XBCH magic"));
    }
    if u32_at(blob, 4)? != XBCH_VERSION {
        return Err(Malformed("unknown XBCH version"));
    }
    let packed = u64_at(blob, 8)?;
    let unpacked = u64_at(blob, 16)?;
    if unpacked > MAX_UNPACKED {
        return Err(Malformed("implausible XBCH unpacked size"));
    }
    let stream =
        bytes(blob, XBCH_HEADER as u64, packed).ok_or(Malformed("XBCH stream out of bounds"))?;
    let out = inflate_zlib_exact(stream, unpacked as usize)
        .ok_or(Malformed("XBCH stream does not inflate to its stated size"))?;
    Ok(out)
}

/// Inflates a zlib stream incrementally up to `expected` bytes, rejecting
/// truncated, corrupt, under-filled, or oversized streams without eagerly
/// allocating the full declared size up front.
fn inflate_zlib_exact(source: &[u8], expected: usize) -> Option<Vec<u8>> {
    let mut state = zlib_rs::Inflate::new(true, 15);
    let mut out = Vec::new();
    let (mut in_pos, mut out_pos) = (0usize, 0usize);
    loop {
        if out_pos == expected {
            let mut extra = [0u8; 1];
            loop {
                let status = state
                    .decompress(
                        &source[in_pos..],
                        &mut extra,
                        zlib_rs::InflateFlush::NoFlush,
                    )
                    .ok()?;
                if state.total_out() as usize != expected {
                    return None;
                }
                if status == zlib_rs::Status::StreamEnd {
                    return Some(out);
                }
                let next_in = state.total_in() as usize;
                if status != zlib_rs::Status::Ok || next_in == in_pos {
                    return None;
                }
                in_pos = next_in;
            }
        }
        if out_pos == out.len() {
            let next_len = if out.is_empty() {
                expected.min(source.len().saturating_mul(4).max(4096))
            } else {
                out.len().saturating_mul(2).min(expected)
            };
            out.resize(next_len, 0);
        }
        let status = state
            .decompress(
                &source[in_pos..],
                &mut out[out_pos..],
                zlib_rs::InflateFlush::NoFlush,
            )
            .ok()?;
        let next_in = state.total_in() as usize;
        let next_out = state.total_out() as usize;
        match status {
            zlib_rs::Status::StreamEnd => {
                out.truncate(next_out);
                return (next_out == expected).then_some(out);
            }
            zlib_rs::Status::Ok if next_in != in_pos || next_out != out_pos => {
                in_pos = next_in;
                out_pos = next_out;
            }
            zlib_rs::Status::Ok | zlib_rs::Status::BufError => return None,
        }
    }
}

fn programs(fssm: &[u8]) -> Result<Vec<NativeProgram>, ShaderError> {
    if fssm.get(0..4) != Some(b"FSSM") {
        return Err(Malformed("native blob lacks FSSM magic"));
    }
    if u32_at(fssm, 4)? != FSSM_VERSION {
        return Err(Malformed("unknown FSSM version"));
    }
    let payload = &fssm[FSSM_HEADER.min(fssm.len())..];
    if u64_at(fssm, 8)? != payload.len() as u64 {
        return Err(Malformed("FSSM payload size disagrees"));
    }
    if u64_at(payload, 0)? != GRAPHICS_SLOT_COUNT {
        return Err(Malformed("unexpected FSSM slot count"));
    }
    let mut out = Vec::new();
    for (stage, at) in SLOTS {
        let start = u64_at(payload, at)?;
        if start != ABSENT {
            out.push(program(payload, stage, start)?);
        }
    }
    Ok(out)
}

/// Disable the original render target patches in a pixel probe. Applying
/// them after replacing the exports would turn null exports back into
/// color writes on paths which never reach the probed instruction.
pub fn clear_probe_exports(fssm: &mut [u8], code_offset: usize) -> Result<(), ShaderError> {
    let payload = fssm.get_mut(FSSM_HEADER..).ok_or(Malformed("missing probe payload"))?;
    let slot = SLOTS.iter().find(|s| s.0 == HwStage::Ps).unwrap().1;
    let record = u64_at(payload, slot)?;
    let start = usize::try_from(record).map_err(|_| Malformed("invalid pixel record"))?;
    let data = payload.get(start..).ok_or(Malformed("missing pixel record"))?;
    if code_offset.checked_sub(FSSM_HEADER).map(|at| at as u64) != Some(u64_at(data, 0)?) {
        return Err(Malformed("probe is not in the pixel program"));
    }
    let at = start + RECORD_SIZE as usize + PS_PATCHES;
    let patches = payload.get_mut(at..at + MRTS * PATCH_BYTES)
        .ok_or(Malformed("missing pixel export patches"))?;
    for patch in patches.chunks_exact_mut(PATCH_BYTES) {
        patch[..4].fill(0xff);
    }
    Ok(())
}

#[test]
fn a_probe_disables_only_the_original_pixel_patches() {
    let record = 0x80usize;
    let code = record + RECORD_SIZE as usize + PS_PATCHES + MRTS * PATCH_BYTES;
    let mut fssm = vec![0; FSSM_HEADER + code + 8];
    let payload = &mut fssm[FSSM_HEADER..];
    payload[0x30..0x38].copy_from_slice(&(record as u64).to_le_bytes());
    payload[record..record + 8].copy_from_slice(&(code as u64).to_le_bytes());
    let stage = record + RECORD_SIZE as usize;
    payload[stage + PS_PATCH_SIZE] = 2;
    payload[code..].fill(0x42);
    let mut expected = fssm.clone();
    for mrt in 0..MRTS {
        let at = FSSM_HEADER + stage + PS_PATCHES + mrt * PATCH_BYTES;
        expected[at..at + 4].fill(0xff);
    }
    assert!(clear_probe_exports(&mut fssm, code).is_err());
    assert!(clear_probe_exports(&mut fssm[..FSSM_HEADER + code - 1], FSSM_HEADER + code).is_err());
    clear_probe_exports(&mut fssm, FSSM_HEADER + code).unwrap();
    assert_eq!(fssm, expected);
    let StageIo::Ps { patches, .. } = ps_io(&fssm[FSSM_HEADER + stage..], 8).unwrap() else { unreachable!() };
    assert!(patches.is_empty());
}

/// The program whose record is at `start` in the FSSM payload.
fn program(payload: &[u8], stage: HwStage, start: u64) -> Result<NativeProgram, ShaderError> {
    let record =
        bytes(payload, start, RECORD_SIZE).ok_or(Malformed("FSSM record out of bounds"))?;
    let code = bytes(payload, u64_at(record, 0)?, u64_at(record, 8)?)
        .ok_or(Malformed("native code out of bounds"))?;
    let vgprs = (u32_at(record, RECORD_REGS)? & 0x3FF) as u16;
    if vgprs > 256 {
        return Err(Malformed("implausible VGPR count"));
    }
    let table = |at: usize, count_at: usize| -> Result<&[u8], ShaderError> {
        let len = ENTRY_SIZE * u64::from(u32_at(record, count_at)?);
        if len == 0 {
            return Ok(&[]);
        }
        bytes(payload, u64_at(record, at)?, len)
            .ok_or(Malformed("FSSM root table out of bounds"))
    };
    let layout = table(RECORD_LAYOUT, RECORD_COUNTS)?
        .as_chunks::<{ ENTRY_SIZE as usize }>()
        .0
        .iter()
        .map(|e| RootParam {
            root: RootType::from_raw(le32(e, 0)),
            table_offset_dwords: le32(e, 4),
            sgprs: le32(e, 8),
            base_register: le32(e, 12),
            user_data: e[16],
            slot: e[17],
        })
        .collect();
    let used = table(RECORD_USED, RECORD_COUNTS + 4)?
        .as_chunks::<{ ENTRY_SIZE as usize }>()
        .0
        .iter()
        .map(|e| UsedResource {
            kind: match e[0] {
                0 => ResourceType::Srv,
                1 => ResourceType::Sampler,
                2 => ResourceType::Cbv,
                3 => ResourceType::Uav,
                n => ResourceType::Other(n),
            },
            root: RootType::from_raw(e[1].into()),
            table_offset_dwords: le32(e, 4),
            lower_bound: le32(e, 8),
            stride: le32(e, 12),
            dwords: e[16],
            user_data: e[17],
            slot: e[18],
        })
        .collect();
    // The record is in bounds, so its end is too.
    let stage_data = &payload[(start + RECORD_SIZE) as usize..];
    let io = match stage {
        HwStage::Ps => ps_io(stage_data, code.len())?,
        HwStage::Vs => vs_io(stage_data)?,
        HwStage::Cs => StageIo::Cs(ComputeIo {
            rsrc2: u32_at(stage_data, CS_RSRC2)?,
            threads: [
                u32_at(stage_data, CS_THREADS)?,
                u32_at(stage_data, CS_THREADS + 4)?,
                u32_at(stage_data, CS_THREADS + 8)?,
            ],
        }),
        HwStage::Ms => ms_io(stage_data, u32_at(record, RECORD_LDS)?)?,
        HwStage::Gs => StageIo::Gs(GeometryIo {
            copy: Box::new(program(payload, HwStage::Vs, start + RECORD_SIZE + GS_COPY)?),
            lane_dwords: u32_at(stage_data, GS_LANE_DWORDS)?,
            vertex_dwords: u32_at(stage_data, GS_VERTEX_DWORDS)?,
            max_vertices: u32_at(stage_data, GS_MAX_VERTICES)?,
        }),
        _ => StageIo::None,
    };
    Ok(NativeProgram {
        stage,
        wave64: u32_at(record, RECORD_FLAGS)? & FLAG_WAVE32 == 0,
        vgprs,
        layout,
        used,
        io,
        code: code.to_vec(),
    })
}

/// The entries of `size` bytes from `at`, with their count at `count_at`.
fn semantics(data: &[u8], at: usize, size: usize, count_at: usize) -> Result<&[u8], ShaderError> {
    let count = u32_at(data, count_at)?;
    if count > MAX_SEMANTICS {
        return Err(Malformed("implausible semantic count"));
    }
    data.get(at..at + size * count as usize)
        .ok_or(Malformed("stage data out of bounds"))
}

fn ps_io(data: &[u8], code_len: usize) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, PS_INPUTS, 8, PS_INPUT_COUNT)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|e| PsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            attr: e[3],
            flat: e[7] & 1 != 0,
            fp16: e[7] & 8 != 0,
            pack2: e[7] & 0x10 != 0,
            row2: e[5],
        })
        .collect();
    let size = u32_at(data, PS_PATCH_SIZE)? as usize;
    if size > PATCH_SLOT_DWORDS {
        return Err(Malformed("implausible export patch size"));
    }
    let mut patches = Vec::new();
    for mrt in 0..MRTS {
        let at = PS_PATCHES + mrt * PATCH_BYTES;
        let offset = u32_at(data, at)?;
        if offset == u32::MAX {
            continue;
        }
        if (offset as usize + size) * 4 > code_len {
            return Err(Malformed("export patch outside the code"));
        }
        let full = at + 4 + PATCH_FULL * PATCH_SLOT_DWORDS * 4;
        let code = (0..size)
            .map(|i| u32_at(data, full + 4 * i))
            .collect::<Result<_, _>>()?;
        patches.push(ExportPatch {
            mrt: mrt as u8,
            offset,
            code,
        });
    }
    Ok(StageIo::Ps {
        inputs,
        input_addr: u32_at(data, PS_INPUT_ADDR)?,
        db_shader_control: u32_at(data, PS_DB_SHADER_CONTROL)?,
        patches,
    })
}

fn vs_outputs(data: &[u8]) -> Result<Vec<VsOutput>, ShaderError> {
    Ok(semantics(data, VS_OUTPUTS, 6, VS_OUTPUT_COUNT)?
        .as_chunks::<6>()
        .0
        .iter()
        .map(|e| VsOutput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            param: e[2],
            fp16: e[5] & 1 != 0,
            pack2: e[5] & 2 != 0,
            row2: e[3],
        })
        .collect())
}

fn vs_io(data: &[u8]) -> Result<StageIo, ShaderError> {
    let inputs = semantics(data, VS_INPUTS, 5, VS_INPUT_COUNT)?
        .as_chunks::<5>()
        .0
        .iter()
        .map(|e| VsInput {
            usage: Usage::from_raw(e[0]),
            row: e[1],
            mask: e[2] & 0xf,
            vgpr: e[3],
        })
        .collect();
    Ok(StageIo::Vs {
        inputs,
        outputs: vs_outputs(data)?,
    })
}

fn ms_io(data: &[u8], lds_bytes: u32) -> Result<StageIo, ShaderError> {
    let outputs = vs_outputs(data)?;
    let info = data
        .get(MS_INFO..MS_INFO + 8)
        .ok_or(Malformed("stage data out of bounds"))?;
    let half = |at: usize| u32::from(u16::from_le_bytes([info[at], info[at + 1]]));
    Ok(StageIo::Ms(MeshIo {
        outputs,
        clip_cntl: u32_at(data, MS_CLIP_CNTL)?,
        threads: half(0),
        max_vertices: half(2),
        max_primitives: half(4),
        topology: info[7],
        lds_bytes,
    }))
}

/// For entries already sized by `as_chunks`.
fn le32(entry: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(entry[at..at + 4].try_into().unwrap())
}

/// `data[offset..offset + len]` with untrusted 64-bit bounds.
fn bytes(data: &[u8], offset: u64, len: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    data.get(start..start.checked_add(usize::try_from(len).ok()?)?)
}

/// Recognize compute graph arithmetic storing rows of four binary16
/// values. A d16 store alone can also write packed integers, including
/// quantized outputs. Leave conversions to integer and mixed stores out.
pub fn half_row_math<'a>(ops: impl IntoIterator<Item = &'a str>) -> bool {
    let mut rows = false;
    let mut math = false;
    for name in ops {
        match name {
            "buffer_store_format_d16_xyzw" => rows = true,
            "v_pk_mul_f16" | "v_pk_add_f16" | "v_pk_fma_f16" | "v_mul_f16" | "v_add_f16"
            | "v_fma_f16" | "v_sqrt_f16" | "v_rcp_f16" => math = true,
            "v_cvt_i32_f32" | "v_cvt_u32_f32" => return false,
            _ if name.starts_with("buffer_store") || name.starts_with("global_store") => return false,
            _ => {}
        }
    }
    rows && math
}

#[test]
fn half_rows_need_arithmetic_and_no_integer_conversion() {
    let store = "buffer_store_format_d16_xyzw";
    assert!(half_row_math(["v_rcp_f16", "v_pk_mul_f16", store]));
    assert!(half_row_math(["v_sqrt_f16", store]));
    assert!(!half_row_math([store]));
    assert!(!half_row_math(["v_rcp_f16", "v_cvt_i32_f32", store]));
    assert!(!half_row_math(["v_pk_add_f16", store, "buffer_store_dword"]));
}

#[test]
fn pixel_ordering_requires_the_complete_wait_and_completion_message() {
    let mut words = vec![0u32; 13];
    words.extend([
        0x9381ff12, 0x0002001c, 0x7e180f0c, 0x7e1c0f0e, 0x9382ff12, 0x000a0000, 0x7e160f0b,
        0x8f018101, 0x34181886, 0x341c1c8b, 0x9385ff12, 0x000a0010, 0xbe840702, 0x90009f12,
        0x88018101, 0x81050405, 0xd772000b, 0x043a170c, 0x7e080f04, 0xbf068000, 0xb9811019,
        0x8580807e, 0x810204ef, 0x34181690, 0x361608ff, 0x0000ffff, 0xbf080502, 0x8582807e,
        0xd76f0004, 0x023d090b, 0x88800200, 0x87ea007e, 0xbf870004, 0xbf8effff, 0x810004ef,
        0xbf0a0005, 0xbf84fffc, 0xbf900007,
    ]);
    let mut code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
    assert_eq!(pixel_wait(&code), Some(13));
    for i in [0, 1, 4, 10, 13, 20, 22, 32, 34, 36, 37] {
        code[(13 + i) * 4] ^= 1;
        assert_eq!(pixel_wait(&code), None);
        code[(13 + i) * 4] ^= 1;
    }
    assert_eq!(pixel_wait(&code[4..]), Some(12));
}
