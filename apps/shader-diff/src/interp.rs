//! A CPU reference for what a console (GFX10.3, RDNA2 "gfx1030") compute
//! program does, to diff against its translation run on the host GPU.
//!
//! It models the hardware as AMD's RDNA2 ISA reference describes it, not
//! the translator: it reuses only the decoder ([`shaders::gfx10`]) and program
//! extraction ([`shaders::native`]). Anything it does not model (an opcode, an
//! operand form, a descriptor setting) is [`Error::Unsupported`], never a
//! guess.
//!
//! # Machine model
//!
//! - Waves of 32 or 64 lanes ([`NativeProgram::wave64`](shaders::NativeProgram)),
//!   with SGPRs (VCC, EXEC, M0, SCC), the inline and literal constants, 256
//!   VGPRs. A group's waves run one after another up to each `s_barrier`
//!   (round robin), with its LDS (size from `COMPUTE_PGM_RSRC2`). Execution
//!   is sequentially consistent: `s_waitcnt` and the like do nothing.
//! - Compute ABI: the user SGPRs, then the system SGPRs `rsrc2` enables
//!   ([`ComputeIo::system_sgprs`]): group id x, y, z, then thread-group info
//!   (bits 5:0 the group's wave count, 11:6 the wave's index in the group, as
//!   Mesa reads them). Thread ids arrive unpacked in v0, v1, v2 (GFX10 does
//!   not pack them; that came with gfx90a/GFX11), as many as `TIDIG_COMP_CNT`
//!   says. Lanes past the group's threads start with their EXEC bit clear.
//!   SGPRs and VGPRs the hardware does not initialize start as 0.
//! - The code is at [`CODE_BASE`]: `s_getpc_b64` gives addresses there, and
//!   scalar and vector loads from it read the code (compilers keep constant
//!   tables after the program). `s_setpc_b64`/`s_swappc_b64`/`s_call_b64`
//!   go anywhere decoded in the program.
//! - Floats: round to nearest even. `MODE` defaults to what D3D compute
//!   programs run with ([`DEFAULT_MODE`]): f32 denormals flushed (inputs and
//!   results of float arithmetic, compares included, moves and
//!   `v_cmp_class` excluded), f16 and f64 denormals kept, DX10 clamp (a
//!   clamped NaN is 0), IEEE mode off. A VALU instruction run with another mode
//!   (after `s_setreg`, `s_denorm_mode`, `s_round_mode`) is Unsupported, but
//!   for 16-bit results rounded toward zero (`FP_ROUND` bits 3:2 3, as the
//!   title's 16-bit pixel programs set with `s_setreg_imm32_b32
//!   hwreg(HW_REG_MODE, 2, 2), 3`), where 64-bit results are Unsupported.
//!   The output modifier needs denormals flushed (the hardware ignores it
//!   otherwise), so on f16 and f64 results it is Unsupported. A NaN result
//!   is the first NaN source (`v_sub` and `v_subrev` negate the subtrahend,
//!   a NaN's sign too), a signalling one not quieted (IEEE mode off), of
//!   another type converted ([`nan_as`]), else the default NaN, its sign set
//!   (0xFFC00000, 0xFE00, 0xFFF8000000000000).
//!   `v_rcp`, `v_rsq`, `v_sqrt`, `v_exp`, `v_log`, `v_sin`, `v_cos` take
//!   the exact value (rounded once): the hardware approximates them (about
//!   1 ulp), so compare these with a tolerance.
//! - 16-bit VALU results go to the low half of the destination (the high
//!   half with VOP3 `op_sel[3]`) and keep the other half: on GFX10 every
//!   16-bit instruction preserves the high bits (LLVM
//!   `GCNSubtarget::zeroesHigh16BitsOfDest`).
//! - Inline constants are 32-bit values: integers sign-extended, floats
//!   the f32 pattern for 32-bit operands and the f16 pattern (high half 0)
//!   for 16-bit and packed operands; for 64-bit operands integers are
//!   sign-extended and floats f64. A literal is the high dword of an f64
//!   operand and zero-extended for a 64-bit integer one (as LLVM's
//!   disassembler takes them).
//! - Lane masks a VALU instruction writes (compares, carries) are 0 for the
//!   lanes EXEC disables.
//! - Buffers: the V# as [`BufferDescriptor`] decodes it. Range checking by
//!   `OOB_SELECT` (0: index against `num_records` and offset against
//!   stride; 1: index only; 3: raw, the byte offset `index * stride +
//!   offset` against `num_records`; 2, "disabled", is Unsupported), the
//!   SGPR offset excluded; untyped accesses check each dword (each byte or
//!   short), typed ones each element whole. Out of range loads give 0 and
//!   stores and atomics do nothing. Swizzled buffers and `ADD_TID_ENABLE`
//!   are Unsupported. FLAT addresses are global memory (no LDS or scratch
//!   apertures). LDS accesses out of the group's LDS read 0 and drop
//!   writes. Atomics apply lane by lane, lowest lane first.
//! - Alignment: untyped buffer, global and FLAT loads and stores take the
//!   exact bytes at any address, as GFX10 does with
//!   `SH_MEM_CONFIG.alignment_mode` UNALIGNED, the mode the console's
//!   programs are compiled for (49 compute programs read a dwordx2 a byte
//!   before a dword of a table and keep byte 1 of each dword); each dword
//!   is still bounded whole. A typed access or an atomic by an active lane
//!   at an address not a multiple of the smaller of its size and 4 (typed:
//!   the element size) is Unsupported, in range or not.
//! - SMEM, as ISA 7.2.1 says: the low two bits of the base, the
//!   instruction offset and the SGPR offset are ignored. `s_buffer_load*`
//!   reads only base, stride and num_records (not OOB_SELECT), and uses
//!   the stride only to bound the access, which it can only do as
//!   num_records records of it (bytes with no stride; Mesa's notes on SMEM
//!   say records too): a dword ending past that reads 0. A swizzled V#,
//!   an unaligned base, and offsets whose low bits carry (where the two
//!   maskings differ) are Unsupported.
//! - `ds_permute_b32`, `ds_bpermute_b32` and `ds_swizzle_b32` read 0 from
//!   lanes EXEC disables; in wave64 the permutes stay within each half of 32
//!   lanes, as on GFX10 hardware.
//! - DPP16: a source lane outside the row, or disabled with `fi:0`, gives
//!   0 with `bound_ctrl` and leaves the lane unwritten without, and so do
//!   `v_permlane*` (`fi`, `bound_ctrl` in `op_sel[0..2]`); DPP8 reads 0 from
//!   a lane disabled with `fi:0`. With `fi:1` a disabled lane gives what its
//!   register holds ([`Memory::alone`]).
//! - Images: the T# as [`ImageDescriptor`] decodes it, texels through
//!   [`Memory::texel`] (no tiling); `image_load`, `image_load_mip`,
//!   `image_store`, `image_store_mip` and `image_get_resinfo`, as the
//!   `image` module's docs say; with the S# as [`SamplerDescriptor`]
//!   decodes it, `image_sample_lz`, `image_sample_l`, `image_sample_c_lz`
//!   and `image_gather4_lz`, as the `sample` module's docs say; and
//!   `image_sample` (implicit derivatives) and `image_get_lod` through the
//!   caller's sampler ([`Memory::sample`]), the derivatives from each lane's quad.
//! - One wave of any stage ([`run_wave`]) starts with the registers its
//!   caller gives, and leaves what it exported (`exp`, uncompressed) and
//!   the messages it sent (`s_sendmsg`) for the caller to give them their
//!   meaning; its `s_barrier` has no other wave to wait for.
//! - Interpolation (`v_interp_p1_f32`, `v_interp_p2_f32`,
//!   `v_interp_mov_f32`, and of 16-bit halves `v_interp_p1ll_f16` and
//!   `v_interp_p2_f16`) of attributes that are the same at each vertex of
//!   a lane's primitive ([`Start::attributes`]).
//! - Not modelled: other sampling, image atomics
//!   and the other MIMG opcodes, scratch, GDS, traps, and the rarer opcodes [`unmodelled`] names.

use std::collections::BTreeMap;
use std::sync::Arc;

use shaders::NativeProgram;
use shaders::gfx10::{self, Dpp, Encoding, Fields, Instruction, Operand, Valu};
use shaders::native::StageIo;

pub mod bvh;
mod image;
mod sample;

pub use image::{ImageDescriptor, ImageLayout, decode_image_descriptor, encode_image_descriptor};
pub use sample::{EDGE, Sample, SampleLane, SamplerDescriptor, decode_sampler_descriptor, encode_sampler_descriptor};

/// Byte-addressed GPU memory (64-bit virtual addresses), as the program sees
/// it, and its images as texels.
/// An order of [`Memory::order`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Order {
    #[default]
    Forward,
    /// Keep group and wave order, but issue lanes 32..64 first for
    /// wave64 buffer atomics, as two independently scheduled warps can.
    UpperHalfFirst,
    /// Only one buffer atomic issues its upper lanes first.
    UpperHalfAt(usize),
    /// From the second, the first last: every place moved, so that what the
    /// order decides (the slots a counter's atomic hands out) comes out
    /// otherwise.
    Rotated,
    /// Last to first: every later one first, finding none of what an earlier
    /// one stored.
    Reversed,
}

pub trait Memory {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault>;
    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault>;

    /// The bytes of one texel (`out.len()`: the format's texel size, e.g. 4
    /// for `8_8_8_8`, 8 for `16_16_16_16`) of the image whose T# base is
    /// `base`: level `mip` of the resource (the view's base level added),
    /// slice or 3D depth `z` (the view's first slice added; 1D arrays keep
    /// the slice in `z`, `y` 0). The interpreter asks only for texels in the
    /// T#'s view. The default has no images.
    fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), Fault> {
        let _ = (mip, x, y, z);
        Err(Fault { addr: base, len: out.len(), write: false })
    }

    /// Stores one texel, addressed as [`Memory::texel`].
    fn store_texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, data: &[u8]) -> Result<(), Fault> {
        let _ = (mip, x, y, z);
        Err(Fault { addr: base, len: data.len(), write: true })
    }

    /// The writes that follow are the plain stores (not atomics) of the
    /// lane numbered `lane` in the dispatch (`None`: of no lane, from then
    /// on). For memory that tells apart what lanes store.
    fn storing(&mut self, _lane: Option<u64>) {}

    /// The reads that follow are the plain buffer loads of the lane numbered `lane` in
    /// the dispatch, or a buffer atomic's read and write (`None`: of no lane, from then on).
    fn loading(&mut self, _lane: Option<u64>) {}

    /// The waves that run next are of the group numbered `group` (a number no other group
    /// of the run has), past `barriers` of its `s_barrier`s: what one stores, another of the
    /// group reads in order only past a later one.
    fn phase(&mut self, _group: u64, _barriers: u32) {}

    /// The accesses that follow are through base address `base`: a scalar load's SGPR pair,
    /// a buffer access's descriptor (`None`: of none, from then on).
    fn based(&mut self, _base: Option<u64>) {}

    /// Seed scratch VGPRs before compute thread IDs are assigned. Each register
    /// occupies 64 consecutive lane slots, including in wave32.
    fn initialize_vgprs(&self, _regs: &mut [u32]) {}

    /// Each byte of a group's LDS as the group starts: what a program reads
    /// there before a lane writes it is not said (the hardware's is what an
    /// earlier group left). The default is 0.
    fn lds_fill(&self) -> u8 {
        0
    }

    /// Initial contents for a compute group, including nonuniform probes.
    fn initialize_lds(&self, bytes: &mut [u8]) { bytes.fill(self.lds_fill()); }

    /// Reads are stable between writes, the budget is fixed, and callbacks
    /// for repeated steps may be omitted on a proven nonterminating wave.
    fn can_skip_cycles(&self) -> bool {
        false
    }

    /// Wave instructions a dispatch may run before [`Error::Budget`].
    fn budget(&self) -> u64 {
        STEP_BUDGET
    }

    /// The order [`run_compute`] runs the groups in, in each dimension, and a
    /// group's waves. The default is first to last.
    fn order(&self) -> Order {
        Order::Forward
    }

    /// The one group [`run_compute`] runs, by its place in x, then y, then z order, if any:
    /// the others skipped. The default is every group.
    fn only(&self) -> Option<u64> {
        None
    }

    /// Units in the last place the results of the instructions the hardware
    /// approximates ([`approximate`]), and the floats of image reads it
    /// converts or filters approximately (normalized and sRGB formats;
    /// sampling), are moved away from zero (toward it if
    /// negative): a result that is the same with 1, 0 and -1 does not hang
    /// on how they round. The default is 0.
    fn nudge(&self) -> i32 {
        0
    }

    /// With `Some(mask)`, [`Memory::nudge`] in directions of the sites' own:
    /// negated at those of the instructions it moves ([`nudged_site`]) whose
    /// rank among them, in program order, has a bit of `mask` set (two
    /// sites whose nudges cancel when both move alike do not in a run of a
    /// bit their ranks differ in), and a sine's or cosine's argument moved
    /// four units rather than its result (the host turns the argument to
    /// radians and its sine turns it back, rounding it twice). The default
    /// is `None`: every site alike, results only.
    fn nudge_flip(&self) -> Option<u32> {
        None
    }

    /// With `Some(set)` and [`Memory::nudge_flip`]'s mask, only the sites whose rank has a
    /// bit of the mask set (`set`) or none (not `set`) moved, the others not: a result at
    /// the edge of a conversion to an integer that one site's unit down takes over and
    /// another's up takes back shows there. The default is `None`.
    fn nudge_only(&self) -> Option<bool> {
        None
    }

    /// With [`Memory::nudge`], a 32-bit sine's or cosine's result moved a unit, not 2^-22:
    /// the card's is a unit or two off the exact one, where 2^-22 is four units at its value,
    /// and what a unit moves four may not (55d0d745 PS_VehicleLivery's cosine near 1, taken
    /// in two sums of products). The default is no.
    fn nudge_fine(&self) -> bool {
        false
    }

    /// Round a reciprocal at a midpoint after keeping two extra fraction bits.
    /// A negative direction takes the smaller magnitude, a positive the larger.
    fn reciprocal_ties(&self) -> i32 {
        0
    }

    /// Round reciprocal square roots with three extra bits before
    /// rounding to f32. Only used in a separate mesh export replay.
    fn rsq_midpoint(&self) -> bool {
        false
    }

    /// A single logarithm whose non-exact result can round one step farther from zero.
    fn log_site(&self) -> Option<usize> { None }

    /// Replay pixel reciprocal roots near a midpoint with the adjacent float.
    fn pixel_rsq(&self) -> bool { false }

    /// Whether each fused 32-bit multiply-add (`v_fma_f32`, `v_fmac_f32`,
    /// their constant and legacy forms) is taken as a product, rounded, and
    /// then a sum: not the console's result, but what a host makes of the
    /// translation's `FMad` when it does not fuse it. The default is no.
    fn unfused(&self) -> bool {
        false
    }

    /// Offsets of f32 multiply-adds to split in a mixed fusion replay.
    fn split_sites(&self) -> &'static [usize] {
        &[]
    }

    /// Whether the legacy products (`v_mul_legacy_f32`, `v_fma_legacy_f32`,
    /// `v_fmac_legacy_f32`) the translation takes plain
    /// ([`shaders::emit::plain_products`]) are taken so where their factors
    /// are finite (a zero's sign): not the console's result, but what a host
    /// makes of them. Where a zero meets an infinity or a NaN, the console's
    /// 0 still, and [`met`] says where. The default is no.
    fn plain(&self) -> bool {
        false
    }

    /// Units in the last place the results of the products a host's compiler may
    /// regroup ([`regroupable`]) are moved away from zero (toward it if negative): a
    /// result the same with 1 and -1 does not hang on how it groups them. The default
    /// is 0.
    fn regroup(&self) -> i32 {
        0
    }

    /// Whether the high half of a 16-bit result an SDWA writes as a dword
    /// ([`halved`]) is zeroed rather than kept: the hardware's is not said,
    /// so what hangs on it is not the console's to say. The default is kept.
    fn zeroed(&self) -> bool {
        false
    }

    /// Diagnostic only. Keep stack writes to lanes outside EXEC visible
    /// to readlane but out of the lane's own vector arithmetic.
    fn separate_lane_writes(&self) -> bool { false }

    /// Replay packed probe blocks with NVIDIA's half NaN encoding only
    /// in lanes where a nonpositive logarithm argument invalidated the block.
    fn probe_nan(&self) -> bool { false }

    /// Whether the f32 values the console narrows to f16 where the
    /// translation narrows them with the host's conversion ([`narrows`])
    /// are rounded toward zero, as that conversion does: not the console's
    /// result (to nearest even), but the host's; and an f16 NaN made of a
    /// NaN of another type is the default NaN's of the other sign
    /// ([`nan_result`]): the host's conversion makes the NaN it will, so the
    /// halves this moves take any. CompressLQ packs the bits and keeps
    /// the converted NaN instead. The default is no.
    fn narrowed(&self) -> bool {
        false
    }

    /// With [`Memory::narrowed`], whether such a narrowing of an f32 that is an f16 value
    /// takes the f16 a step toward zero, as a host that narrows a multiply-add's unrounded
    /// result does (58b1400a40af4738's card). The default is no.
    fn stepped(&self) -> bool {
        false
    }

    /// Whether a NaN result of two NaN sources or more takes the last one rather than the
    /// first, the console's: which a host takes is its compiler's order of the operands (the
    /// card's subtraction of two NaNs gives the subtrahend's where its driver reorders it),
    /// so the dwords that hang on it are the host's to say ([`picks`]). The default is no.
    fn picked(&self) -> bool {
        false
    }

    /// Asked where an implicit derivative (`image_sample`) of a lane's quad takes the
    /// coordinates of a lane that was off when the lane's were written, or a DPP or
    /// `v_permlane*` with `fi:1` reads a lane that is off: whether to take the reading
    /// lane's own there in place of the older ones that lane's registers hold. The
    /// console reads those stale VGPRs; DXIL leaves a derivative across a lane that is
    /// not active, and a read of one, undefined, so no translation can give the console's
    /// value, and the dwords that hang on it are left unjudged (not compared within a
    /// tolerance). The default is the registers.
    fn alone(&mut self) -> bool {
        false
    }

    /// Diagnostic replay of implicit compute gradients. Substitute zero
    /// for a missing neighbor, as observed on NVIDIA through Wine.
    fn zero_missing_quad(&mut self) -> bool {
        false
    }

    /// Truncate implicit and bias-adjusted 2D samples to half in a separate replay.
    fn sample_rtz(&mut self) -> bool {
        false
    }

    /// In a diagnostic replay of a 2D LOD query with stale quad
    /// coordinates, use the lane's own row and column for differences.
    fn fine_lod(&mut self) -> bool {
        false
    }

    /// Replay zero gradients for partial mipmapped 2D samples and for
    /// level queries where an inactive lane missed a coordinate update.
    fn flat_lod(&mut self) -> bool {
        false
    }

    /// The channels (x, y, z, w of the image's format, filtered, before
    /// `DST_SEL`) of each lane of `s`, an `image_sample` with implicit
    /// derivatives (or an `image_sample_lz`'s, derivatives 0; or with
    /// [`Sample::lod`], its level of detail): its level of detail and
    /// filtering are the hardware's own, which a caller with a GPU answers
    /// from that GPU's sampler.
    /// `None`, the default, refuses it; a sampler answers a [`Sample`] of no
    /// lanes at once.
    fn sample(&mut self, s: &Sample) -> Option<Result<Vec<[f32; 4]>, String>> {
        let _ = s;
        None
    }

    /// The accesses that follow are those of a typed buffer instruction
    /// (`buffer_load_format*`, `buffer_store_format*`: the descriptor's format;
    /// not `tbuffer_*`, of a format of its own, which a host reads raw and converts),
    /// or with `false` of any other again. For memory that tells apart how its
    /// buffers are read.
    fn typed(&mut self, _typed: bool) {}

    /// A wave ran the instruction at byte `from` of the code, with a lane on or not, and
    /// goes on to the one at `to`. For memory that tells what of the program a run took.
    fn step(&mut self, _from: u32, _to: u32, _on: bool) {}

    /// Recheck rounded-zero triangle edges in a separate reference replay.
    fn precise_edges(&self) -> bool { false }

    /// A lane's ray-tracing node test of the node at `node` (an address),
    /// before it runs. For memory that tells apart the rays a walk traces.
    fn ray(&mut self, _node: u64, _ray: &bvh::Ray) {}

    /// A wave ran the compare at byte `at` of the code: its operands `a` and `b` in its first
    /// lane on, and whether it came out true there. For memory that steers a fuzz by what a
    /// program compares.
    fn compared(&mut self, _at: u32, _a: u32, _b: u32, _so: bool) {}
}

/// A sparse map of byte ranges, and images by T# base
/// ([`Ranges::map_image`]): the simple [`Memory`] every test uses.
#[derive(Default, Debug, Clone)]
pub struct Ranges {
    #[cfg(test)]
    separate_lane_writes: bool,
    #[cfg(test)]
    narrowed: bool,
    /// By start address, in order, each shared ([`Ranges::share`]) until written.
    ranges: Vec<(u64, Arc<Vec<u8>>)>,
    images: BTreeMap<u64, image::CpuImage>,
    /// The range [`Ranges::find`] found last, which the next most often finds too.
    last: usize,
}

impl Ranges {
    /// Maps `bytes` at `addr`; reads and writes outside every range fault.
    pub fn map(&mut self, addr: u64, bytes: Vec<u8>) {
        self.share(addr, bytes.into());
    }

    /// [`Ranges::map`] of bytes others may hold too: copied where they are first written.
    pub fn share(&mut self, addr: u64, bytes: Arc<Vec<u8>>) {
        match self.ranges.binary_search_by_key(&addr, |r| r.0) {
            Ok(k) => self.ranges[k].1 = bytes,
            Err(k) => self.ranges.insert(k, (addr, bytes)),
        }
    }

    /// The range that starts at `addr`.
    pub fn bytes(&self, addr: u64) -> Option<&[u8]> {
        self.ranges.binary_search_by_key(&addr, |r| r.0).ok().map(|k| &self.ranges[k].1[..])
    }

    /// Takes the range that starts at `addr` out, shared still if nothing wrote it.
    pub fn take(&mut self, addr: u64) -> Option<Arc<Vec<u8>>> {
        self.ranges.binary_search_by_key(&addr, |r| r.0).ok().map(|k| self.ranges.remove(k).1)
    }

    /// The range that holds the `len` bytes at `addr`, and where in it they are.
    fn find(&mut self, addr: u64, len: usize) -> Option<(usize, std::ops::Range<usize>)> {
        let start = |k: usize| self.ranges.get(k).map(|r| r.0);
        let k = if start(self.last).is_some_and(|s| s <= addr) && start(self.last + 1).is_none_or(|s| s > addr) {
            self.last
        } else {
            self.ranges.partition_point(|r| r.0 <= addr).checked_sub(1)?
        };
        self.last = k;
        let at = usize::try_from(addr - self.ranges[k].0).ok()?;
        let end = at.checked_add(len).filter(|&end| end <= self.ranges[k].1.len())?;
        Some((k, at..end))
    }
}

impl Memory for Ranges {
    #[cfg(test)]
    fn separate_lane_writes(&self) -> bool { self.separate_lane_writes }

    #[cfg(test)]
    fn narrowed(&self) -> bool {
        self.narrowed
    }


    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
        let len = out.len();
        let (k, at) = self.find(addr, len).ok_or(Fault { addr, len, write: false })?;
        out.copy_from_slice(&self.ranges[k].1[at]);
        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
        let len = data.len();
        let (k, at) = self.find(addr, len).ok_or(Fault { addr, len, write: true })?;
        Arc::make_mut(&mut self.ranges[k].1)[at].copy_from_slice(data);
        Ok(())
    }

    fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), Fault> {
        self.image_read(base, mip, [x, y, z], out)
    }

    fn store_texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, data: &[u8]) -> Result<(), Fault> {
        self.image_write(base, mip, [x, y, z], data)
    }
}

/// An access outside the memory the world maps.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fault {
    pub addr: u64,
    pub len: usize,
    pub write: bool,
}

/// One compute dispatch.
pub struct Dispatch<'a> {
    /// Stage `Cs`; `io` is `StageIo::Cs(ComputeIo { rsrc2, threads })`.
    pub program: &'a NativeProgram,
    /// The user SGPRs s0..s(n-1) as the hardware loads them
    /// (n = `ComputeIo::user_sgprs()`).
    pub user_sgprs: Vec<u32>,
    /// Thread groups to run, x/y/z.
    pub groups: [u32; 3],
}

#[derive(Debug)]
pub enum Error {
    /// An instruction (or operand form) not modelled yet: name and byte offset.
    Unsupported { offset: u32, what: String },
    Fault { offset: u32, fault: Fault },
    /// Ran more than [`Memory::budget`] wave instructions (a hang on the
    /// console, or a runaway); `looping`, the place of a loop in which the
    /// wave then came back to a state it was in, every register the same
    /// (a walk that revisits a node): one that does not end.
    Budget { looping: Option<u32> },
    /// A loop (at its first instruction) a wave went back to `passes` times since it last
    /// came to it from before, at least the `limit` the translation lets a lane
    /// ([`shaders::emit::LOOP_LIMIT`]): the host's lanes may leave it there (a pixel's
    /// discarded), not the console's. The most passes of any loop, the run otherwise finished.
    Cut { offset: u32, limit: u32, passes: u32 },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Unsupported { offset, what } => write!(f, "{offset:#x}: {what} is not modelled"),
            Error::Fault { offset, fault } => write!(
                f,
                "{offset:#x}: {} of {} bytes at {:#x} outside the memory",
                if fault.write { "write" } else { "read" },
                fault.len,
                fault.addr
            ),
            Error::Budget { looping: None } => write!(f, "ran past the step budget"),
            Error::Budget { looping: Some(at) } => write!(f, "ran past the step budget in a loop at {at:#x} that came back to a state it was in"),
            Error::Cut { offset, limit, passes } => {
                write!(f, "went back to the loop at {offset:#x} {passes} times, where the translation leaves it at {limit}")
            }
        }
    }
}

impl std::error::Error for Error {}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub waves: u64,
    pub instructions: u64,
}

/// Where the program's code is, as `s_getpc_b64` sees it.
pub const CODE_BASE: u64 = 0x7FF0_0000_0000;

/// Wave instructions a dispatch may run before [`Error::Budget`]: twice the
/// most a world of any program took (16.6M, compute `2696f331` of seeds 1 to
/// 4), so that one whose loop a world's count runs away (`2365ac7d`: 2^22
/// passes) stops in a quarter of a minute a world, not two. At seed 1 no
/// world of the title's 1573 compute, 9590 pixel and 2380 vertex and geometry
/// programs finished between 2^24 and 2^26 (compute at most 14.3M, pixel 2^19,
/// vertex 2^13), while 19 compute, 45 pixel and 1 vertex world ran into 2^26:
/// four fifths of the reference's time.
pub const STEP_BUDGET: u64 = 1 << 25;

/// The `MODE` register a wave starts with: round to nearest even, f32
/// denormals flushed, f16/f64 denormals kept (`FP_DENORM` 0xC), DX10 clamp
/// and IEEE mode off, as D3D runs programs (the card's arithmetic keeps a
/// signalling NaN, and the console's compiler quiets no operand of a minimum).
pub const DEFAULT_MODE: u32 = 0xC0 | 1 << 8;

/// Runs every group (in x, then y, then z order; the waves of a group
/// interleaved only at `s_barrier`) on the program's patched code
/// ([`NativeProgram::patched_code`]).
pub fn run_compute(d: &Dispatch, mem: &mut dyn Memory) -> Result<Stats, Error> {
    compute::<false>(d, mem, false, &[])
}

/// Replay two single-wave groups sharing global memory. Each pause
/// specifies a byte offset and whether group 1 resumes first. The first
/// visit suspends the wave with its own registers and LDS intact.
/// A group that bypasses the pause can finish before the other starts.
pub fn run_pair(
    d: &Dispatch, mem: &mut dyn Memory, start_backwards: bool, pauses: &[(usize, bool)],
) -> Result<Stats, Error> {
    if d.groups != [2, 1, 1] || mem.only().is_some() || !matches!(mem.order(), Order::Forward) {
        return Err(Error::Unsupported { offset: 0, what: "pair replay requires two forward X groups".into() });
    }
    compute::<true>(d, mem, start_backwards, pauses)
}

fn compute<const PAIR: bool>(
    d: &Dispatch, mem: &mut dyn Memory, start_backwards: bool, pauses: &[(usize, bool)],
) -> Result<Stats, Error> {
    let StageIo::Cs(io) = d.program.io else {
        return Err(Error::Unsupported { offset: 0, what: "a program that is not a compute program".into() });
    };
    let user = usize::from(io.user_sgprs());
    if d.user_sgprs.len() != user {
        return Err(Error::Unsupported {
            offset: 0,
            what: format!("{} user SGPRs given, the program takes {user}", d.user_sgprs.len()),
        });
    }
    if io.rsrc2 >> 6 & 1 != 0 {
        return Err(Error::Unsupported { offset: 0, what: "a trap handler (TRAP_PRESENT)".into() });
    }
    let m = Machine::new(d.program, mem)?;
    let mut mem = Mem { inner: mem, code: &m.code };
    let threads = io.threads;
    let total = threads.iter().map(|&t| t as usize).product::<usize>();
    let mut stats = Stats::default();
    if total == 0 {
        return Ok(stats);
    }
    let lanes = m.lanes;
    let waves = total.div_ceil(lanes);
    let (ids, info) = io.system_sgprs();
    let tid_vgprs = io.thread_id_vgprs();
    let lds_bytes = io.lds_bytes() as usize;
    // A pause must never strand another wave at a barrier.
    if PAIR && waves != 1 {
        return Err(Error::Unsupported { offset: 0, what: "pair replay requires one wave per group".into() });
    }
    let mut pending = Vec::new();
    let pause = pauses.first().map_or(usize::MAX, |p| p.0);
    let order = mem.inner.order();
    let ordered = |i: u32, n: u32| match order {
        Order::Forward | Order::UpperHalfFirst | Order::UpperHalfAt(_) => i,
        Order::Rotated => (i + 1) % n,
        Order::Reversed => n - 1 - i,
    };
    for gz in 0..d.groups[2] {
        let gz = ordered(gz, d.groups[2]);
        for gy in 0..d.groups[1] {
            let gy = ordered(gy, d.groups[1]);
            for gx in 0..d.groups[0] {
                let gx = if PAIR && start_backwards { 1 - gx } else { ordered(gx, d.groups[0]) };
                let groups_before = (u64::from(gz) * u64::from(d.groups[1]) + u64::from(gy)) * u64::from(d.groups[0]) + u64::from(gx);
                if mem.inner.only().is_some_and(|g| g != groups_before) {
                    continue;
                }
                let mut group: Vec<Wave> = (0..waves)
                    .map(|wi| {
                        let mut w = Wave::new(lanes);
                        mem.inner.initialize_vgprs(&mut w.v);
                        w.first_lane = (groups_before * waves as u64 + wi as u64) * 64;
                        for (i, &s) in d.user_sgprs.iter().enumerate() {
                            w.s[i] = s;
                        }
                        for (k, id) in ids.iter().enumerate() {
                            if let Some(r) = id {
                                w.s[usize::from(*r)] = [gx, gy, gz][k];
                            }
                        }
                        if let Some(r) = info {
                            w.s[usize::from(r)] = waves as u32 & 0x3F | (wi as u32 & 0x3F) << 6;
                        }
                        let mut exec = 0u64;
                        for lane in 0..lanes {
                            let t = wi * lanes + lane;
                            if t >= total {
                                continue;
                            }
                            exec |= 1 << lane;
                            let (tx, ty) = (threads[0] as usize, threads[1] as usize);
                            let tid = [t % tx, t / tx % ty, t / (tx * ty)];
                            for (k, &v) in tid.iter().enumerate().take(usize::from(tid_vgprs)) {
                                w.v[k * 64 + lane] = v as u32;
                            }
                        }
                        w.set_exec(exec, lanes);
                        w
                    })
                    .collect();
                stats.waves += waves as u64;
                let mut lds = vec![0; lds_bytes];
                mem.inner.initialize_lds(&mut lds);
                match order {
                    Order::Rotated if !group.is_empty() => group.rotate_left(1),
                    Order::Reversed => group.reverse(),
                    _ => {}
                }
                let mut barriers = 0;
                advance::<PAIR>(&m, &mut mem, &mut stats, groups_before, &mut barriers, &mut group, &mut lds, pause)?;
                if PAIR && group[0].state != State::Done {
                    pending.push((groups_before, barriers, group, lds));
                }
            }
        }
    }
    let mut backwards = start_backwards;
    for (i, &(_, resume_backwards)) in pauses.iter().enumerate() {
        if backwards != resume_backwards {
            pending.reverse();
            backwards = resume_backwards;
        }
        let next = pauses.get(i + 1).map_or(usize::MAX, |p| p.0);
        for (id, barriers, group, lds) in &mut pending {
            if group[0].state != State::Done {
                advance::<true>(&m, &mut mem, &mut stats, *id, barriers, group, lds, next)?;
            }
        }
    }
    m.finish(Ok(stats))
}

fn advance<const PAUSE: bool>(
    m: &Machine, mem: &mut Mem<'_>, stats: &mut Stats, groups_before: u64,
    barriers: &mut u32, group: &mut [Wave], lds: &mut [u8], pause: usize,
) -> Result<(), Error> {
    loop {
        mem.inner.phase(groups_before, *barriers);
        *barriers += 1;
        for w in group.iter_mut() {
            while w.state == State::Ready {
                if PAUSE && w.pc == pause {
                    // This phase resumes at the same instruction.
                    *barriers -= 1;
                    return Ok(());
                }
                stats.instructions += 1;
                if stats.instructions > mem.inner.budget() {
                    return Err(m.runaway(w, lds, mem));
                }
                let pc = w.pc as u32;
                m.step(w, lds, mem)?;
                if !(w.ran.sent.is_empty() && w.ran.exports.is_empty()) {
                    let what = "a message or an export of a compute program".into();
                    return Err(Error::Unsupported { offset: pc, what });
                }
            }
        }
        if group.iter().all(|w| w.state == State::Done) {
            break;
        }
        // Every wave left is at the barrier.
        for w in group.iter_mut() {
            if w.state == State::Barrier {
                w.state = State::Ready;
            }
        }
    }
    Ok(())
}

/// The registers a wave starts with ([`run_wave`]); the others are 0.
#[derive(Debug, Clone, Default)]
pub struct Start {
    pub sgprs: Vec<(u8, u32)>,
    /// A VGPR's value per lane.
    pub vgprs: Vec<(u8, Vec<u32>)>,
    pub exec: u64,
    /// What s0-s105, VCC and the VGPRs not given hold in every lane, in
    /// place of 0: the hardware leaves them as the wave before did. A result
    /// that is not the same with two of these depends on one of them.
    pub rest: u32,
    /// A routine outside the program (a vertex program's fetch shader, the
    /// runtime's code): the address `s_swappc_b64` calls it at and the VGPRs
    /// it has loaded, per lane, when it returns; it changes nothing else.
    pub routine: Option<(u64, Vec<(u8, Vec<u32>)>)>,
    /// A pixel program's parameter cache: `attributes[a][lane]` is
    /// attribute `a` at the provoking vertex of the lane's primitive, a
    /// dword per channel. The primitive's other vertices hold the same
    /// (P10 and P20, the differences interpolation weighs, are +0), which
    /// is all the interpolation instructions are modelled for.
    pub attributes: Vec<Vec<[u32; 4]>>,
    /// The number in the dispatch of its lane 0 ([`Memory::storing`]).
    pub first_lane: u64,
}

/// What the reference computes for VALU opcode `name` with
/// [`Memory::plain`]: a legacy product's plain form, else `name`.
pub fn plain(name: &str) -> &str {
    match name {
        "v_mul_legacy_f32" => "v_mul_f32",
        "v_fma_legacy_f32" | "v_fmac_legacy_f32" => "v_fma_f32",
        name => name,
    }
}

/// What the reference computes for VALU opcode `name` with
/// [`Memory::unfused`]: a fused multiply-add's unfused form, else `name`.
/// (A mixed-precision one's the VOP3P path unfuses itself.)
pub fn unfused(name: &str) -> &str {
    match name {
        "v_fma_f32" | "v_fmac_f32" | "v_fmamk_f32" | "v_fmaak_f32" | "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16" => "unfused",
        "v_fma_legacy_f32" | "v_fmac_legacy_f32" => "unfused legacy",
        name => name,
    }
}

/// Whether `i` leaves a VGPR's high half not said ([`Memory::zeroed`]): a 16-bit result an
/// SDWA writes as a dword (`DST_SEL` DWORD), or an image load or sample of an odd count of
/// D16 components (its last VGPR's).
pub fn halved(i: &Instruction, wave64: bool) -> bool {
    match i.fields(wave64) {
        Fields::Valu(v) => v.sdwa.is_some_and(|s| s.dst_sel == 6) && i.name().is_some_and(|n| !n.starts_with("v_cmp") && valu_types(n).0.bits() == 16),
        Fields::Image { d16: true, dmask, .. } => dmask.count_ones() % 2 == 1 && i.name().is_some_and(|n| n.starts_with("image_load") || n.starts_with("image_sample")),
        _ => false,
    }
}

/// Whether `program` narrows an f32 to an f16 anywhere the translation does
/// it with the host's conversion, toward zero ([`Memory::narrowed`]): the
/// conversions to f16, the f16 sine and cosine, the mixed-precision
/// multiply-adds, d16 buffer reads, 1D d16 image loads and 2D
/// level-zero d16 samples. For the latter two
/// the host can keep the translation's explicit f32-to-half conversion.
pub fn narrows(program: &NativeProgram) -> bool {
    gfx10::decode(&program.patched_code()).is_ok_and(|insts| insts.iter().any(|i| narrows_at(i, program.wave64)))
}

pub(crate) fn narrows_at(i: &Instruction, wave64: bool) -> bool {
    i.name().is_some_and(|n| {
        matches!(n, "v_cvt_f16_f32" | "v_cvt_f16_u16" | "v_cvt_f16_i16" | "v_sin_f16" | "v_cos_f16" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16")
            || n.contains("format_d16")
            || n == "image_load" && matches!(i.fields(wave64), Fields::Image { dim: 0, d16: true, .. })
            || n == "image_sample_lz" && matches!(i.fields(wave64), Fields::Image { dim: 1, d16: true, .. })
    })
}

/// Whether the hardware gives the result of VALU opcode `name` only
/// approximately (within about a unit in the last place; the model takes
/// the exact value rounded once): reciprocal, reciprocal square root,
/// square root, base-2 exponent and logarithm, sine and cosine.
pub fn approximate(name: &str) -> bool {
    name.rsplit_once("_f")
        .is_some_and(|(op, _)| matches!(op, "v_rcp" | "v_rcp_iflag" | "v_rsq" | "v_sqrt" | "v_exp" | "v_log" | "v_sin" | "v_cos"))
}

/// Whether [`Memory::nudge`] moves what instruction `name` gives: an
/// [`approximate`] result, or an image read's.
pub fn nudged_site(name: &str) -> bool {
    approximate(name) || name.starts_with("image_")
}

/// The code offsets of `program`'s products a host's compiler may regroup ([`Memory::regroup`]):
/// 32-bit products (`v_mul_f32`, `v_mul_legacy_f32`: a normal result's factors are finite
/// and not zero, where the legacy rule is not met) of three factors or more, as products of
/// products, that share a factor with another such chain neither holds. AMD's compiler takes `s × (t × x)` and `s × (t × y)` as
/// `(s × t) × x` and `(s × t) × y` whatever the DXIL says (no fast-math flags, `precise`), a
/// unit off either way (`a1f08b8b` PS_BrightPass, a colour's three channels scaled alike;
/// `f5211894` PS_TexturedForward's, of legacy products the translation tests for zero).
/// And the sums of a constant and a multiply-add of a constant addend, which it takes as one
/// multiply-add of the two constants' sum, `fma(x, c1, c2) + c3` as `fma(x, c1, c2 + c3)`
/// (`6d2d9e5e` PS_DeferredTextured_AlphaClip's dither, a unit and a half off).
pub fn regroupable(program: &NativeProgram) -> Vec<usize> {
    REGROUP_PRODUCTS.offsets(program)
}

fn find_regroupable(program: &NativeProgram) -> Vec<usize> {
    use shaders::ir::{Reg, Value};
    use std::collections::HashMap;
    let Ok(p) = shaders::ir::build(&program.patched_code(), program.wave64, program.vgprs) else {
        return Vec::new();
    };
    // Each product's result: where it is and its two factors (values, or constants by their code).
    let mut products: HashMap<Value, (usize, [Result<Value, u64>; 2])> = HashMap::new();
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        let Fields::Valu(v) = &i.fields else { continue };
        let product = matches!(i.name(), "v_mul_f32" | "v_mul_legacy_f32");
        let Some(Operand::Vector { reg, .. }) = v.dst.filter(|_| product && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none()) else { continue };
        let factor = |o: &Operand| match *o {
            Operand::Vector { reg, .. } => i.read(Reg::V(reg)).ok_or(0),
            Operand::Scalar { code, .. } => i.read(Reg::S(code)).ok_or(0),
            Operand::Const(c) => Err(u64::from(c) | 1 << 32),
            Operand::Literal(x) => Err(u64::from(x) | 2 << 32),
            _ => Err(0),
        };
        if let (Some(r), [a, b]) = (i.write(Reg::V(reg)), &v.src[..]) {
            products.insert(r, (i.machine.offset, [factor(a), factor(b)]));
        }
    }
    // Each product of products: its factors and the products it holds.
    fn chain(products: &HashMap<Value, (usize, [Result<Value, u64>; 2])>, f: Result<Value, u64>, factors: &mut Vec<Result<Value, u64>>, held: &mut Vec<Value>) {
        match f.ok().and_then(|v| Some((v, products.get(&v)?))) {
            Some((v, (_, fs))) => {
                held.push(v);
                fs.iter().for_each(|&f| chain(products, f, factors, held));
            }
            None => factors.push(f),
        }
    }
    let mut chains = Vec::new();
    for (&v, &(at, _)) in &products {
        let (mut factors, mut held) = (Vec::new(), Vec::new());
        chain(&products, Ok(v), &mut factors, &mut held);
        if factors.len() >= 3 && factors.iter().all(|f| *f != Err(0)) {
            factors.sort_unstable();
            held.sort_unstable();
            chains.push((at, v, factors, held));
        }
    }
    let shares = |a: &(usize, Value, Vec<_>, Vec<Value>), b: &(usize, Value, Vec<_>, Vec<Value>)| {
        a.3.binary_search(&b.1).is_err() && b.3.binary_search(&a.1).is_err() && a.2.iter().any(|f| b.2.binary_search(f).is_ok())
    };
    let mut at: Vec<usize> = chains.iter().filter(|a| chains.iter().any(|b| shares(a, b))).map(|a| a.0).collect();
    // Whether operand `o` of `i` is a constant, or of constants only.
    let writers: HashMap<Value, &shaders::ir::Inst> = p.blocks.iter().flat_map(|b| &b.insts).flat_map(|i| i.writes.iter().map(move |w| (w.1, i))).collect();
    fn constant(writers: &HashMap<Value, &shaders::ir::Inst>, i: &shaders::ir::Inst, o: &Operand) -> bool {
        let v = match *o {
            Operand::Const(_) | Operand::Literal(_) => return true,
            Operand::Vector { reg, .. } => i.read(Reg::V(reg)),
            Operand::Scalar { code, .. } => i.read(Reg::S(code)),
            _ => None,
        };
        v.and_then(|v| writers.get(&v)).is_some_and(|w| match &w.fields {
            Fields::Valu(f) if f.sdwa.is_none() && f.dpp.is_none() && matches!(w.name(), "v_mov_b32" | "v_bfi_b32" | "v_fma_f32" | "v_mul_f32" | "v_add_f32") => f.src.iter().all(|s| constant(writers, w, s)),
            Fields::Sop { src, imm: None, .. } if w.name() == "s_mov_b32" => src.iter().all(|s| constant(writers, w, s)),
            _ => false,
        })
    }
    // Whether operand `o` of `i` is a multiply-add's of a constant addend, unclamped.
    let folds = |i: &shaders::ir::Inst, o: &Operand| {
        let Operand::Vector { reg, .. } = *o else { return false };
        i.read(Reg::V(reg)).and_then(|v| writers.get(&v)).is_some_and(|w| match &w.fields {
            Fields::Valu(f) if !f.clamp && f.omod == 0 && f.sdwa.is_none() && f.dpp.is_none() => match w.name() {
                "v_fma_f32" | "v_mad_f32" => f.src.get(2).is_some_and(|c| constant(&writers, w, c)),
                "v_fmaak_f32" | "v_madak_f32" => true,
                _ => false,
            },
            _ => false,
        })
    };
    for i in p.blocks.iter().flat_map(|b| &b.insts) {
        if let Fields::Valu(v) = &i.fields
            && matches!(i.name(), "v_add_f32" | "v_sub_f32" | "v_subrev_f32")
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
            && let [a, b] = &v.src[..]
            && (constant(&writers, i, a) && folds(i, b) || constant(&writers, i, b) && folds(i, a))
        {
            at.push(i.machine.offset);
        }
    }
    at.sort_unstable();
    at.dedup();
    at
}

// A single reciprocal site may see many inputs in a loop. Moving all of
// them together can cancel out at the final blend. Keep the two extra bits
// only to decide which quotients are near a midpoint. At most 5/8 ulp
// separates either candidate from the exact reciprocal.
fn reciprocal_tie(x: f32, r: f32, direction: i32) -> f32 {
    if !x.is_normal() || !r.is_normal() {
        return r;
    }
    let next = f32::from_bits(r.to_bits().wrapping_add_signed(direction));
    if !next.is_normal() {
        return r;
    }
    let step = f64::from(next) - f64::from(r);
    let offset = (1. / f64::from(x) - f64::from(r)) / step;
    if (offset * 4.).round() == 2. { next } else { r }
}

// A diagnostic double rounding. Only an odd significand within
// 1/16 ulp of a midpoint can change, and only to its even neighbour.
fn rsq_midpoint(x: f32, r: f32) -> f32 {
    if r.to_bits() & 1 == 0 { return r; }
    rsq_neighbor(x, r)
}

// Both significand parities occur in the pixel probes. Keep the
// midpoint window of the mesh diagnostic without its even tie rule.
fn rsq_neighbor(x: f32, r: f32) -> f32 {
    if x <= 0. || !x.is_normal() || !r.is_normal() {
        return r;
    }
    let exact = 1. / f64::from(x).sqrt();
    let next = f32::from_bits(r.to_bits().wrapping_add_signed(if exact < f64::from(r) { -1 } else { 1 }));
    let offset = (exact - f64::from(r)) / (f64::from(next) - f64::from(r));
    if (offset * 8.).round_ties_even() == 4. { next } else { r }
}

// An integer remainder sequence scales the reciprocal by 2^32 - 512,
// truncates, then corrects the underestimate using the high product.
// A synthetic upward step can make the product exceed 2^32. The
// unsigned residual then wraps and turns a remainder into a bad index.
// Recognize the in-place e32 multiply and conversion on the same VGPR.
fn overshoots_division(code: &[u8], pc: usize, divisor: f32, candidate: f32) -> bool {
    let Some(bytes) = code.get(pc..pc + 16) else { return false };
    let [reg, 0x57, dst, 0x7e, 0xff, src, mul, 0x0e, 0xfe, 0xff, 0x7f, 0x4f, arg, 0x0f, cvt, 0x7e] = *bytes else {
        return false;
    };
    if reg >= 128 || dst != 2 * reg || src != dst || mul != dst || arg != reg || cvt != dst {
        return false;
    }
    let estimate = (candidate * f32::from_bits(0x4f7ffffe)) as u32;
    f64::from(estimate) * f64::from(divisor) > 4294967296.0
}

/// Whether [`approximate`] opcode `op` (its type cut) gives `r` from `x` as the
/// hardware's approximations do too, so that no nudge moves it: a power of
/// two, exactly (a reciprocal of a power of two), or an exponential's that
/// it rounds to (`103169cc` CS_GatherCubeFar: (1 - 2^x) / max(e, 10^-6) of
/// each channel, x tiny, a card's 2^x 1 wherever it rounds to 1, and a unit
/// up where it rounds a unit below). Of a 64-bit one, a reciprocal only: the
/// model's own value is no more precise than the result.
fn exact(op: &str, (x, xt): (u64, Ty), (r, rt): (u64, Ty)) -> bool {
    let (x, r) = (float_of(x, xt), float_of(r, rt));
    r.to_bits() << 12 == 0
        && (rt != Ty::F64 || op.starts_with("v_rcp"))
        && (op == "v_exp"
            || r == match op {
                "v_rcp" | "v_rcp_iflag" => 1.0 / x,
                "v_rsq" => 1.0 / x.sqrt(),
                "v_sqrt" => x.sqrt(),
                "v_log" => x.log2(),
                "v_sin" => (x * std::f64::consts::TAU).sin(),
                "v_cos" => (x * std::f64::consts::TAU).cos(),
                _ => return false,
            })
}

/// What a wave of [`run_wave`] left for its caller, in program order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ran {
    pub exports: Vec<Exported>,
    pub sent: Vec<Sent>,
}

/// An `exp`: its target (`exp` numbering: 12 `pos0`, 32 `param0`...) and,
/// per lane in EXEC, the channels it enables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exported {
    pub target: u8,
    pub done: bool,
    /// Its valid mask bit: EXEC then is the pixels the program keeps.
    pub vm: bool,
    /// The instruction's byte offset.
    pub offset: u32,
    pub lanes: Vec<(usize, [Option<u32>; 4])>,
}

/// An `s_sendmsg`: its immediate, with M0 and EXEC as it was sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sent {
    pub imm: u16,
    pub m0: u32,
    pub exec: u64,
}

/// Runs one wave of `program` (its patched code) from `start` to its end,
/// with `lds` as its LDS.
pub fn run_wave(program: &NativeProgram, start: &Start, lds: &mut [u8], mem: &mut dyn Memory) -> Result<Ran, Error> {
    run_group(program, std::slice::from_ref(start), lds, mem).map(|mut r| r.remove(0))
}

/// Runs the waves of one group of `program` (its patched code), one from each of
/// `starts`, to their end, sharing `lds`: one after another up to each `s_barrier`, in
/// [`Memory::order`]; what each left, in the order of `starts`.
pub fn run_group(program: &NativeProgram, starts: &[Start], lds: &mut [u8], mem: &mut dyn Memory) -> Result<Vec<Ran>, Error> {
    let m = Machine::new(program, mem)?;
    execute_group(&m, starts, lds, mem)
}

/// A draw uses the same code and arithmetic choices across its independent waves.
/// Share decoded operations within this replay, keeping all lane state per wave.
pub(crate) fn draw_waves(program: &NativeProgram, mem: &mut dyn Memory) -> Result<impl FnMut(&Start) -> Result<Ran, Error>, Error> {
    let m = Machine::new(program, mem)?;
    Ok(move |start: &Start| {
        m.cut.set(None);
        execute_group(&m, std::slice::from_ref(start), &mut [], mem).map(|mut r| r.remove(0))
    })
}

fn execute_group(m: &Machine, starts: &[Start], lds: &mut [u8], mem: &mut dyn Memory) -> Result<Vec<Ran>, Error> {
    let mut mem = Mem { inner: mem, code: &m.code };
    let mut waves: Vec<Wave> = starts
        .iter()
        .map(|start| {
            let mut w = Wave::new(m.lanes);
            w.first_lane = start.first_lane;
            w.routine = start.routine.clone();
            w.attributes = start.attributes.clone();
            w.s[..VCC + 2].fill(start.rest);
            w.v.fill(start.rest);
            for &(r, v) in &start.sgprs {
                w.s[usize::from(r)] = v;
            }
            for (r, lanes) in &start.vgprs {
                for (lane, &v) in lanes.iter().enumerate().take(m.lanes) {
                    w.set_vgpr(usize::from(*r), lane, v);
                }
            }
            w.set_exec(start.exec, m.lanes);
            w
        })
        .collect();
    let mut order: Vec<usize> = (0..waves.len()).collect();
    match mem.inner.order() {
        Order::Rotated if !order.is_empty() => order.rotate_left(1),
        Order::Reversed => order.reverse(),
        _ => {}
    }
    let mut steps = 0;
    let (group, mut barriers) = (starts.first().map_or(0, |s| s.first_lane), 0);
    while waves.iter().any(|w| w.state != State::Done) {
        mem.inner.phase(group, barriers);
        barriers += 1;
        for &k in &order {
            let w = &mut waves[k];
            while w.state == State::Ready {
                if steps != 0 && steps % 65536 == 0 && mem.inner.can_skip_cycles() {
                    m.check_cycle(w, lds, &mut mem, &mut steps)?;
                    if w.state != State::Ready { break; }
                }
                steps += 1;
                if steps > mem.inner.budget() {
                    return Err(m.runaway(w, lds, &mut mem));
                }
                m.step(w, lds, &mut mem)?;
            }
        }
        // Every wave left is at the barrier.
        for w in waves.iter_mut().filter(|w| w.state == State::Barrier) {
            w.state = State::Ready;
        }
    }
    m.finish(Ok(waves.into_iter().map(|w| w.ran).collect()))
}

/// What of `inst` the interpreter does not model, if anything: its name,
/// or the name and the operand form. Runs it once on a scratch wave (all
/// registers 0, every lane enabled) over memory that reads 0 (so a
/// descriptor's range check takes every access out of range), so only what
/// the instruction's words decide counts.
pub fn unmodelled(inst: &Instruction, wave64: bool) -> Option<String> {
    let code: Vec<u8> = inst.words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let one = Instruction { offset: 0, ..inst.clone() };
    let m = Machine::start(Instructions::new(code, vec![one], wave64, 0), true);
    let mut w = Wave::new(m.lanes);
    w.set_exec(u64::MAX, m.lanes);
    let mut lds = vec![0u8; 65536];
    let mut zero = Zeros;
    let mut mem = Mem { inner: &mut zero, code: &[] };
    match m.step(&mut w, &mut lds, &mut mem) {
        Err(Error::Unsupported { what, .. }) => Some(what),
        _ => None,
    }
}

/// Memory that reads 0 everywhere and takes every write.
struct Zeros;

impl Memory for Zeros {
    fn read(&mut self, _: u64, out: &mut [u8]) -> Result<(), Fault> {
        out.fill(0);
        Ok(())
    }

    fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Fault> {
        Ok(())
    }

    fn texel(&mut self, _: u64, _: u32, _: u32, _: u32, _: u32, out: &mut [u8]) -> Result<(), Fault> {
        out.fill(0);
        Ok(())
    }

    fn store_texel(&mut self, _: u64, _: u32, _: u32, _: u32, _: u32, _: &[u8]) -> Result<(), Fault> {
        Ok(())
    }
}

/// The program's memory with the code mapped at [`CODE_BASE`] (read only).
struct Mem<'a> {
    inner: &'a mut dyn Memory,
    code: &'a [u8],
}

impl Mem<'_> {
    fn in_code(&self, addr: u64, len: usize) -> Option<usize> {
        let at = addr.checked_sub(CODE_BASE)?;
        (at < self.code.len() as u64 || (len == 0 && at == 0)).then_some(at as usize)
    }

    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
        if let Some(at) = self.in_code(addr, out.len()) {
            let src = self.code.get(at..at + out.len()).ok_or(Fault { addr, len: out.len(), write: false })?;
            out.copy_from_slice(src);
            return Ok(());
        }
        self.inner.read(addr, out)
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
        if self.in_code(addr, data.len()).is_some() {
            return Err(Fault { addr, len: data.len(), write: true });
        }
        self.inner.write(addr, data)
    }

    /// See [`Memory::storing`]: lane `lane` of `w`, or none.
    fn storing(&mut self, w: &Wave, lane: Option<usize>) {
        self.inner.storing(lane.map(|l| w.first_lane + l as u64));
    }

    /// See [`Memory::loading`]: lane `lane` of `w`, or none.
    fn loading(&mut self, w: &Wave, lane: Option<usize>) {
        self.inner.loading(lane.map(|l| w.first_lane + l as u64));
    }

    fn read_u32(&mut self, addr: u64) -> Result<u32, Fault> {
        let mut b = [0u8; 4];
        self.read(addr, &mut b)?;
        Ok(u32::from_le_bytes(b))
    }
}

/// The fields of a GFX10 buffer resource (V#):
///
/// ```text
/// dword 0  base[31:0]
/// dword 1  base[47:32] 15:0, stride 29:16, cache_swizzle 30, swizzle_enable 31
/// dword 2  num_records
/// dword 3  dst_sel_x 2:0, _y 5:3, _z 8:6, _w 11:9, format 18:12,
///          index_stride 22:21, add_tid_enable 23, resource_level 24,
///          oob_select 29:28, type 31:30
/// ```
///
/// `format` is GFX10's unified buffer format (`BUF_FMT_*`: 1 `8_UNORM` ...
/// 22 `32_FLOAT` ... 77 `32_32_32_32_FLOAT`). `dst_sel`: 0 zero, 1 one,
/// 4..=7 the x, y, z, w channel. `oob_select` (range checking): 0 the index
/// against `num_records` and offset plus size against the stride, 1 the
/// index only, 3 raw (the byte offset `index * stride + offset` plus size
/// against `num_records`); 2 is not modelled. The cache-swizzle hint, the
/// resource level (1) and the type (0, a buffer) are not fields: encoding
/// writes those values, and the interpreter refuses a V# of another type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferDescriptor {
    /// 48 bits.
    pub base: u64,
    /// 14 bits.
    pub stride: u32,
    pub num_records: u32,
    /// Per channel x, y, z, w: 0 zero, 1 one, 4..7 x..w.
    pub dst_sel: [u8; 4],
    /// The 7-bit buffer `FORMAT` (`BUF_FMT_*`).
    pub format: u8,
    pub index_stride: u8,
    pub add_tid: bool,
    pub swizzle: bool,
    pub oob_select: u8,
}

/// `d` in the hardware layout (resource level 1, type 0, no cache swizzle).
pub fn encode_buffer_descriptor(d: &BufferDescriptor) -> [u32; 4] {
    let sel = d.dst_sel.map(|s| u32::from(s & 7));
    [
        d.base as u32,
        (d.base >> 32) as u32 & 0xFFFF | (d.stride & 0x3FFF) << 16 | u32::from(d.swizzle) << 31,
        d.num_records,
        sel[0]
            | sel[1] << 3
            | sel[2] << 6
            | sel[3] << 9
            | u32::from(d.format & 0x7F) << 12
            | u32::from(d.index_stride & 3) << 21
            | u32::from(d.add_tid) << 23
            | 1 << 24
            | u32::from(d.oob_select & 3) << 28,
    ]
}

/// The fields of the buffer descriptor `w`.
pub fn decode_buffer_descriptor(w: [u32; 4]) -> BufferDescriptor {
    let sel = |at: u32| (w[3] >> at & 7) as u8;
    BufferDescriptor {
        base: u64::from(w[0]) | u64::from(w[1] & 0xFFFF) << 32,
        stride: w[1] >> 16 & 0x3FFF,
        num_records: w[2],
        dst_sel: [sel(0), sel(3), sel(6), sel(9)],
        format: (w[3] >> 12 & 0x7F) as u8,
        index_stride: (w[3] >> 21 & 3) as u8,
        add_tid: w[3] >> 23 & 1 != 0,
        swizzle: w[1] >> 31 != 0,
        oob_select: (w[3] >> 28 & 3) as u8,
    }
}

/// A V# the interpreter models (type 0, a buffer), decoded.
fn buffer_descriptor(name: &str, w: [u32; 4]) -> R<BufferDescriptor> {
    if w[3] >> 30 != 0 {
        return unsupported(format!("{name} through a V# of type {}", w[3] >> 30));
    }
    Ok(decode_buffer_descriptor(w))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum State {
    Ready,
    Barrier,
    Done,
}

const VCC: usize = 106;
const M0: usize = 124;
const NULL: usize = 125;
const EXEC: usize = 126;

struct Wave {
    nonpositive_log: u64,
    /// Alternate readlane values (register, lane, bits) in a diagnostic
    /// replay. Empty in the hardware model, where writelane ignores EXEC.
    lane_writes: Vec<(usize, usize, u32)>,
    /// Scalar registers by operand code (0-127).
    s: [u32; 128],
    scc: bool,
    /// `v[reg * 64 + lane]`.
    v: Vec<u32>,
    pc: usize,
    mode: u32,
    state: State,
    /// The number in the dispatch of its lane 0 ([`Memory::storing`]).
    first_lane: u64,
    ran: Ran,
    /// [`Start::routine`].
    routine: Option<(u64, Vec<(u8, Vec<u32>)>)>,
    /// [`Start::attributes`].
    attributes: Vec<Vec<[u32; 4]>>,
    /// Instructions run, and by VGPR the lanes the last of them that wrote it wrote.
    steps: u64,
    written: Vec<(u64, u64)>,
    /// [`Machine::valu`]'s source columns, kept between steps.
    cols: Vec<[u64; 64]>,
    /// Each loop's first instruction the wave branched back to, and how many times since it
    /// last came to it from before ([`Error::Cut`]).
    passes: Vec<(usize, u32)>,
}

impl Wave {
    fn new(_lanes: usize) -> Self {
        let written = vec![(0, 0); 256];
        Wave { nonpositive_log: 0, lane_writes: Vec::new(), s: [0; 128], scc: false, v: vec![0; 256 * 64], pc: 0, mode: DEFAULT_MODE, state: State::Ready, first_lane: 0, ran: Ran::default(), routine: None, attributes: Vec::new(), steps: 0, written, cols: Vec::new(), passes: Vec::new() }
    }

    fn mask(&self, at: usize, lanes: usize) -> u64 {
        let lo = u64::from(self.s[at]);
        if lanes == 64 { lo | u64::from(self.s[at + 1]) << 32 } else { lo }
    }

    fn set_mask(&mut self, at: usize, value: u64, lanes: usize) {
        self.s[at] = value as u32;
        if lanes == 64 {
            self.s[at + 1] = (value >> 32) as u32;
        }
    }

    fn exec(&self, lanes: usize) -> u64 {
        self.mask(EXEC, lanes)
    }

    fn set_exec(&mut self, value: u64, lanes: usize) {
        let value = if lanes == 64 { value } else { value & 0xFFFF_FFFF };
        self.set_mask(EXEC, value, lanes);
    }

    fn vgpr(&self, reg: usize, lane: usize) -> u32 {
        self.v[(reg & 0xFF) * 64 + lane]
    }

    fn set_vgpr(&mut self, reg: usize, lane: usize, value: u32) {
        self.v[(reg & 0xFF) * 64 + lane] = value;
        self.mark(reg, 1 << lane);
    }

    /// Notes `lanes` of `reg` written by this step.
    fn mark(&mut self, reg: usize, lanes: u64) {
        if !self.lane_writes.is_empty() {
            self.lane_writes.retain(|&(r, l, _)| r != reg || lanes & (1 << l) == 0);
        }
        let (at, written) = &mut self.written[reg & 0xFF];
        if *at != self.steps {
            (*at, *written) = (self.steps, 0);
        }
        *written |= lanes;
    }

    /// Component `k` of typed data from `reg` on: a VGPR each, or (`d16`) a
    /// half each, low half first (with `hi`, from the high half).
    fn component(&self, reg: usize, lane: usize, k: usize, d16: bool, hi: bool) -> u32 {
        if d16 {
            self.vgpr(reg + k / 2, lane) >> (16 * (k % 2) + if hi { 16 } else { 0 }) & 0xFFFF
        } else {
            self.vgpr(reg + k, lane)
        }
    }
}

/// Why an instruction stopped: the interpreter's error without its offset.
#[derive(Debug, Clone)]
enum Stop {
    Unsupported(String),
    /// Unsupported for a lane alone, as a decision the hardware's rounding
    /// could tip: one a caller's sampler may decide for it.
    Undecided(String),
    Fault(Fault),
}

impl From<Fault> for Stop {
    fn from(f: Fault) -> Self {
        Stop::Fault(f)
    }
}

type R<T> = Result<T, Stop>;

fn unsupported<T>(what: impl Into<String>) -> R<T> {
    Err(Stop::Unsupported(what.into()))
}

/// What comes after an instruction.
enum Next {
    Step,
    Jump(usize),
    Barrier,
    End,
}

struct Instructions {
    vgprs: u16,
    // Only build the IR if a wave actually reaches the stage limit.
    counted: std::cell::OnceCell<Vec<(usize, u32)>>,
    code: Vec<u8>,
    insts: Vec<Instruction>,
    fields: Vec<Fields>,
    /// By dword of the code, the index of the instruction that starts there (`u32::MAX`: none).
    at: Vec<u32>,
    lanes: usize,
    /// Each instruction's rank among the [`nudged_site`]s before it.
    ranks: Vec<u32>,
    /// Each instruction's name ("" if it has none).
    names: Vec<&'static str>,
    /// Precomputed compare category per instruction: 0 = other, 1 = `v_cmp*`, 2 = `s_cmp*`.
    cmp_kind: Vec<u8>,
}

/// A product analysis builds the whole IR. Keep only its offsets for the
/// last program. Run it once even when several workers reach the same
/// mode together. The program's spill layout matters as well as its code.
struct ProductSites {
    find: fn(&NativeProgram) -> Vec<usize>,
    last: std::sync::Mutex<Option<(NativeProgram, Vec<usize>)>>,
}

impl ProductSites {
    const fn new(find: fn(&NativeProgram) -> Vec<usize>) -> Self {
        Self { find, last: std::sync::Mutex::new(None) }
    }

    fn offsets(&self, program: &NativeProgram) -> Vec<usize> {
        let mut last = self.last.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((old, sites)) = &*last && old == program {
            return sites.clone();
        }
        let sites = (self.find)(program);
        *last = Some((program.clone(), sites.clone()));
        sites
    }
}

static PLAIN_PRODUCTS: ProductSites = ProductSites::new(shaders::emit::plain_products);
static REGROUP_PRODUCTS: ProductSites = ProductSites::new(find_regroupable);

/// Both probe encoders gather a 4x4 RGB block, inset each endpoint
/// by up to 1/32 of its logarithmic range, then store a 128-bit block.
/// Its half bits (including NaN payloads) are data, not float outputs.
pub(crate) fn packed_probe(program: &NativeProgram) -> bool {
    if !program.wave64 || !matches!(&program.io, StageIo::Cs(io)
        if io.threads == [8, 8, 1] && io.lds_bytes() == 0)
    {
        return false;
    }
    let mut gathers = [0; 3];
    let mut scales = 0;
    let mut stores = 0;
    let mut prev = 0;
    for b in program.code.chunks_exact(4) {
        let w = u32::from_le_bytes(b.try_into().unwrap());
        match w & !2 {
            0xf11c0108 => gathers[0] += 1,
            0xf11c0208 => gathers[1] += 1,
            0xf11c0408 => gathers[2] += 1,
            0xf0201f08 => stores += 1,
            _ if w == 0x3d000000 && prev & 0xfe0001ff == 0x0e0000ff => scales += 1,
            _ => {}
        }
        prev = w;
    }
    gathers == [4; 3] && scales == 3 && stores == 1
}

struct Machine {
    probe_nan: bool,
    separate_lane_writes: bool,
    pixel: bool,
    instructions: std::rc::Rc<Instructions>,
    /// [`unmodelled`]: jumps anywhere are fine.
    probe: bool,
    /// [`Memory::nudge`], [`Memory::nudge_flip`], [`Memory::nudge_fine`], [`Memory::unfused`],
    /// [`Memory::plain`] (the offsets of the products taken plain),
    /// [`Memory::zeroed`].
    nudge: i32,
    flip: Option<u32>,
    only: Option<bool>,
    fine: bool,
    reciprocal_ties: i32,
    rsq_midpoint: bool,
    log_site: Option<usize>,
    pixel_rsq: bool,
    unfused: bool,
    split_sites: &'static [usize],
    plain: Vec<usize>,
    /// [`Memory::regroup`] and where ([`regroupable`]).
    regroup: (i32, Vec<usize>),
    zeroed: bool,
    /// Each VALU instruction's [`Decoded`], from its first run on.
    decoded: Vec<std::cell::OnceCell<R<Decoded>>>,
    /// The passes of a loop the translation lets a lane make, and the loop a wave passed
    /// most past them and how often ([`Error::Cut`]).
    limit: u32,
    extended: Option<(usize, u32)>,
    cut: std::cell::Cell<Option<(u32, u32)>>,
}

impl std::ops::Deref for Machine {
    type Target = Instructions;
    fn deref(&self) -> &Instructions {
        &self.instructions
    }
}

impl Instructions {
    fn new(code: Vec<u8>, insts: Vec<Instruction>, wave64: bool, vgprs: u16) -> std::rc::Rc<Self> {
        let fields = insts.iter().map(|i| i.fields(wave64)).collect();
        let mut at = vec![u32::MAX; code.len() / 4];
        let mut ranks = Vec::with_capacity(insts.len());
        let mut rank = 0;
        let mut names = Vec::with_capacity(insts.len());
        let mut cmp_kind = Vec::with_capacity(insts.len());
        for (k, i) in insts.iter().enumerate() {
            at[i.offset / 4] = k as u32;
            ranks.push(rank);
            let name = i.name().unwrap_or("");
            rank += u32::from(i.name().is_some_and(nudged_site));
            names.push(name);
            cmp_kind.push(if name.starts_with("v_cmp") { 1 } else if name.starts_with("s_cmp") { 2 } else { 0 });
        }
        std::rc::Rc::new(Self { vgprs, counted: Default::default(), code, insts, fields, at, lanes: if wave64 { 64 } else { 32 }, ranks, names, cmp_kind })
    }

    fn counts_past(&self, pc: usize, back_edges: u32) -> bool {
        self.counted.get_or_init(|| {
            shaders::ir::build(&self.code, self.lanes == 64, self.vgprs)
                .map(|p| shaders::emit::literal_loop_passes(&p)).unwrap_or_default()
        }).iter().any(|&(header, passes)| pc == header && back_edges < passes)
    }

    // Keep one shader per worker. VALU decoding depends on the run's modes, so stays local.
    fn cached(code: Vec<u8>, wave64: bool, vgprs: u16) -> Result<std::rc::Rc<Self>, Error> {
        use std::{cell::RefCell, rc::Rc};
        thread_local!(static LAST: RefCell<Option<Rc<Instructions>>> = const { RefCell::new(None) });
        LAST.with_borrow_mut(|last| {
            if let Some(i) = last.as_ref().filter(|i| (i.lanes == 64) == wave64 && i.vgprs == vgprs && i.code == code) {
                return Ok(i.clone());
            }
            let insts = gfx10::decode(&code).map_err(|e| Error::Unsupported { offset: 0, what: format!("undecodable code ({e})") })?;
            Ok(last.insert(Self::new(code, insts, wave64, vgprs)).clone())
        })
    }
}

impl Machine {
    fn start(instructions: std::rc::Rc<Instructions>, probe: bool) -> Self {
        let decoded = instructions.insts.iter().map(|_| Default::default()).collect();
        Self { probe_nan: false, separate_lane_writes: false, instructions, pixel: false, probe, nudge: 0, flip: None, only: None, fine: false, reciprocal_ties: 0, rsq_midpoint: false, log_site: None, pixel_rsq: false, unfused: false, split_sites: &[], plain: Vec::new(), regroup: (0, Vec::new()), zeroed: false, decoded, limit: u32::MAX, extended: None, cut: Default::default() }
    }

    /// The modes `mem` runs `program` in.
    fn new(program: &NativeProgram, mem: &dyn Memory) -> Result<Self, Error> {
        let mut m = Self::start(Instructions::cached(program.patched_code(), program.wave64, program.vgprs)?, false);
        m.probe_nan = mem.probe_nan() && packed_probe(program);
        m.separate_lane_writes = mem.separate_lane_writes();
        m.pixel = program.stage == shaders::HwStage::Ps;
        (m.nudge, m.flip, m.only, m.fine, m.unfused, m.zeroed) = (mem.nudge(), mem.nudge_flip(), mem.nudge_only(), mem.nudge_fine(), mem.unfused(), mem.zeroed());
        m.reciprocal_ties = mem.reciprocal_ties();
        m.rsq_midpoint = mem.rsq_midpoint();
        m.log_site = mem.log_site();
        m.pixel_rsq = mem.pixel_rsq();
        m.split_sites = mem.split_sites();
        m.plain = if mem.plain() { PLAIN_PRODUCTS.offsets(program) } else { Vec::new() };
        use shaders::HwStage::{Cs, Ps};
        if program.stage == Ps {
            m.extended = shaders::emit::extended_pixel_loop(&program.code);
        }
        m.limit = shaders::emit::LOOP_LIMIT[match program.stage {
            Ps => 0,
            Cs => 2,
            _ => 1,
        }];
        m.regroup = match mem.regroup() {
            0 => (0, Vec::new()),
            n => (n, regroupable(program)),
        };
        set_narrowing(mem.narrowed(), packed_probe(program));
        STEPPED.set(mem.stepped());
        PICKED.set(mem.picked());
        Ok(m)
    }

    /// The index of the instruction that starts at byte `pc`, if one does.
    fn index(&self, pc: usize) -> Option<usize> {
        self.at.get(pc / 4).filter(|&&k| k != u32::MAX && pc % 4 == 0).map(|&k| k as usize)
    }

    /// [`Memory::nudge`] at the instruction at `pc` ([`Memory::nudge_flip`]).
    fn nudge_at(&self, pc: usize) -> i32 {
        match (self.flip, self.index(pc), self.only) {
            (Some(mask), Some(k), Some(set)) => self.nudge * i32::from((self.ranks[k] & mask != 0) == set),
            (Some(mask), Some(k), None) if self.ranks[k] & mask != 0 => -self.nudge,
            _ => self.nudge,
        }
    }

    fn loop_limit(&self, offset: usize) -> u32 {
        self.extended.filter(|&(header, _)| header == offset).map_or(self.limit, |(_, limit)| limit)
    }

    /// `r`, the end of a run, or [`Error::Cut`] if it ended and a loop's passes reached the
    /// limit.
    fn finish<T>(&self, r: Result<T, Error>) -> Result<T, Error> {
        match (self.cut.get(), r) {
            (Some((offset, passes)), Ok(_)) => Err(Error::Cut { offset, limit: self.loop_limit(offset as usize), passes }),
            (_, r) => r,
        }
    }

    // Alpha prepasses can follow cyclic lists in synthetic input. Sample
    // a short stretch of the actual execution, never a speculative replay.
    // Only register operations and stable loads can prove a cycle. Skip
    // whole periods so runaway still reports the PC at the original budget.
    fn check_cycle(&self, w: &mut Wave, lds: &mut [u8], mem: &mut Mem, steps: &mut u64) -> Result<(), Error> {
        let budget = mem.inner.budget();
        let start = *steps;
        let (pc, s, scc, mode, v) = (w.pc, w.s, w.scc, w.mode, w.v.clone());
        while *steps < budget && *steps - start < 1024 {
            let Some(k) = self.index(w.pc) else { break };
            match self.insts[k].encoding {
                Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk | Encoding::Sopp
                | Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p
                | Encoding::Smem => {}
                Encoding::Mubuf if self.names[k].starts_with("buffer_load_dword") => {}
                _ => break,
            }
            self.step(w, lds, mem)?;
            *steps += 1;
            if w.state != State::Ready { break; }
            if w.pc == pc && w.s == s && w.scc == scc && w.mode == mode && w.v == v {
                let period = *steps - start;
                *steps += (budget - *steps) / period * period;
                break;
            }
        }
        Ok(())
    }

    /// [`Error::Budget`] of wave `w`, past its budget: run on, at most 2^16
    /// instructions, to see whether it comes back to the state it is in.
    fn runaway(&self, w: &mut Wave, lds: &mut [u8], mem: &mut Mem) -> Error {
        let (pc, s, scc, v) = (w.pc, w.s, w.scc, w.v.clone());
        for _ in 0..1 << 16 {
            if w.state != State::Ready || self.step(w, lds, mem).is_err() {
                break;
            }
            if w.pc == pc && w.s == s && w.scc == scc && w.v == v {
                return Error::Budget { looping: Some(pc as u32) };
            }
        }
        Error::Budget { looping: None }
    }

    fn step(&self, w: &mut Wave, lds: &mut [u8], mem: &mut Mem) -> Result<(), Error> {
        let Some(k) = self.index(w.pc) else {
            return Err(Error::Unsupported { offset: w.pc as u32, what: "running code the decoder did not reach".into() });
        };
        let inst = &self.insts[k];
        let next = inst.offset + 4 * inst.words.len();
        let offset = inst.offset as u32;
        let exec = w.exec(self.lanes);
        let on = exec != 0;
        let lane = on.then(|| exec.trailing_zeros() as usize);
        let name = self.names[k];
        let operands = match (self.cmp_kind[k], &self.fields[k]) {
            (1, Fields::Valu(v)) => lane.and_then(|l| Some([self.vsrc(w, v.src.first()?, l, Ty::B32), self.vsrc(w, v.src.get(1)?, l, Ty::B32)])),
            (2, Fields::Sop { src, imm, .. }) => {
                Some([self.scalar(w, src.first().unwrap_or(&Operand::Const(0)), Ty::B32), src.get(1).map_or(Ok(u64::from(imm.unwrap_or(0))), |b| self.scalar(w, b, Ty::B32))])
            }
            _ => None,
        };
        w.steps += 1;
        let r = self.exec(w, inst, name, &self.fields[k], lds, mem, next);
        ROUND16.set(false);
        if let Some([Ok(a), Ok(b)]) = operands {
            // Which way it came out in that lane: SCC, or the lane's bit of the mask it wrote.
            let so = match &self.fields[k] {
                Fields::Valu(v) => v.dst.is_some_and(|d| self.scalar(w, &d, Ty::B64).is_ok_and(|m| m >> lane.unwrap_or(0) & 1 == 1)),
                _ => w.scc,
            };
            mem.inner.compared(offset, a as u32, b as u32, so);
        }
        let back = inst.encoding == Encoding::Sopp && matches!(r, Ok(Next::Jump(t)) if t <= inst.offset);
        match r {
            Ok(Next::Step) => w.pc = next,
            Ok(Next::Jump(t)) => {
                if !self.probe && self.index(t).is_none() {
                    return Err(Error::Unsupported { offset, what: format!("a jump to {t:#x}, outside the decoded code") });
                }
                w.pc = t;
            }
            Ok(Next::Barrier) => {
                w.pc = next;
                w.state = State::Barrier;
            }
            Ok(Next::End) => w.state = State::Done,
            Err(Stop::Unsupported(what) | Stop::Undecided(what)) => return Err(Error::Unsupported { offset, what }),
            Err(Stop::Fault(fault)) => return Err(Error::Fault { offset, fault }),
        }
        // A branch back is a pass of the loop it goes to; come to from before, its passes
        // start anew ([`Error::Cut`]).
        if back || !w.passes.is_empty() {
            match (back, w.passes.iter().position(|p| p.0 == w.pc)) {
                (false, Some(k)) => w.passes[k].1 = 0,
                (false, None) => {}
                (true, k) => {
                    let k = k.unwrap_or_else(|| {
                        w.passes.push((w.pc, 0));
                        w.passes.len() - 1
                    });
                    w.passes[k].1 += 1;
                    let n = w.passes[k].1;
                    if n >= self.limit && n >= self.loop_limit(w.pc) && self.cut.get().is_none_or(|c| n > c.1) && !self.counts_past(w.pc, n) {
                        self.cut.set(Some((w.pc as u32, n)));
                    }
                }
            }
        }
        mem.inner.step(offset, w.pc as u32, on);
        Ok(())
    }

    fn exec(&self, w: &mut Wave, inst: &Instruction, name: &str, f: &Fields, lds: &mut [u8], mem: &mut Mem, next: usize) -> R<Next> {
        if name.is_empty() {
            return unsupported(format!("unnamed {:?} opcode {:#x}", inst.encoding, inst.opcode));
        }
        match inst.encoding {
            Encoding::Sop1 | Encoding::Sop2 | Encoding::Sopc | Encoding::Sopk => self.salu(w, inst, name, f, next),
            Encoding::Sopp => self.sopp(w, inst, name, next),
            Encoding::Smem => self.smem(w, name, f, mem).map(|()| Next::Step),
            Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 | Encoding::Vop3p => {
                let Fields::Valu(v) = f else { unreachable!() };
                self.valu(w, inst, name, v, mem).map(|()| Next::Step)
            }
            Encoding::Ds => self.ds(w, name, f, lds).map(|()| Next::Step),
            Encoding::Mubuf | Encoding::Mtbuf => {
                mem.inner.typed(inst.encoding == Encoding::Mubuf && name.contains("_format"));
                let r = self.buffer(w, name, f, mem).map(|()| Next::Step);
                mem.inner.typed(false);
                r
            }
            Encoding::Flat | Encoding::Global => self.flat(w, inst, name, f, mem).map(|()| Next::Step),
            Encoding::Mimg => self.image(w, name, f, mem).map(|()| Next::Step),
            Encoding::Exp => {
                let Fields::Exp { target, src, compr: false, done, vm } = f else {
                    return unsupported("a compressed export");
                };
                let exec = w.exec(self.lanes);
                let lanes = (0..self.lanes)
                    .filter(|l| exec >> l & 1 != 0)
                    .map(|l| {
                        (l, src.map(|o| match o {
                            Some(Operand::Vector { reg, .. }) => Some(w.vgpr(usize::from(reg), l)),
                            _ => None,
                        }))
                    })
                    .collect();
                w.ran.exports.push(Exported { target: *target, done: *done, vm: *vm, offset: inst.offset as u32, lanes });
                Ok(Next::Step)
            }
            Encoding::Vintrp => self.interpolate(w, name, f).map(|()| Next::Step),
            Encoding::Scratch => unsupported(name),
        }
    }

    /// `v_interp_p1_f32` (P0 + P10 i), `v_interp_p2_f32` (its old dst +
    /// P20 j) and `v_interp_mov_f32` of [`Start::attributes`]: P10 and P20
    /// are +0 there, so the sums are the same fused or not, a zero's sign
    /// and a weight that is not finite included. A P0 that is not finite
    /// is refused: its differences are not 0.
    fn interpolate(&self, w: &mut Wave, name: &str, f: &Fields) -> R<()> {
        let Fields::Vintrp { dst: Operand::Vector { reg: d, .. }, src, attr: Operand::Attr { index, chan, .. } } = *f else {
            return unsupported(name);
        };
        let exec = w.exec(self.lanes);
        for l in (0..self.lanes).filter(|l| exec >> l & 1 != 0) {
            let Some(p0) = w.attributes.get(usize::from(index)).and_then(|a| a.get(l)).map(|p| p[usize::from(chan)]) else {
                return unsupported(format!("{name} of attribute {index}, which lane {l} has none of"));
            };
            let weighed = |base: u32, by: u32| (f32::from_bits(base) + 0.0 * f32::from_bits(by)).to_bits();
            let x = match (name, src) {
                ("v_interp_mov_f32", Operand::Const(2)) => p0,
                _ if !f32::from_bits(p0).is_finite() => return unsupported(format!("{name} of a value that is not finite")),
                ("v_interp_mov_f32", Operand::Const(0 | 1)) => 0,
                ("v_interp_p1_f32", Operand::Vector { reg, .. }) => weighed(p0, w.vgpr(usize::from(reg), l)),
                ("v_interp_p2_f32", Operand::Vector { reg, .. }) => weighed(w.vgpr(usize::from(d), l), w.vgpr(usize::from(reg), l)),
                _ => return unsupported(name),
            };
            w.set_vgpr(usize::from(d), l, x);
        }
        Ok(())
    }

    /// `v_interp_p1ll_f16` (P0 + P10 i, an f32 of the f16 half `high`
    /// names) and `v_interp_p2_f16` (src2 + P20 j, to f16 in the half
    /// op_sel[3] names, the other half kept) of [`Start::attributes`], as
    /// [`Self::interpolate`]: P10 and P20 are +0 there.
    fn interpolate16(&self, w: &mut Wave, name: &str, v: &Valu) -> R<()> {
        let (Some(Operand::Vector { reg: d, .. }), Some(&Operand::Attr { index, chan, high }), Some(&Operand::Vector { reg: by, .. })) = (v.dst, v.src.first(), v.src.get(1)) else {
            return unsupported(name);
        };
        if v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return unsupported(format!("{name} with modifiers"));
        }
        let (d, by) = (usize::from(d), usize::from(by));
        let exec = w.exec(self.lanes);
        for l in (0..self.lanes).filter(|l| exec >> l & 1 != 0) {
            let Some(p0) = w.attributes.get(usize::from(index)).and_then(|a| a.get(l)).map(|p| (p[usize::from(chan)] >> (16 * u32::from(high))) as u16) else {
                return unsupported(format!("{name} of attribute {index}, which lane {l} has none of"));
            };
            let p0 = f16_to_f64(p0) as f32;
            if !p0.is_finite() {
                return unsupported(format!("{name} of a value that is not finite"));
            }
            let weighed = |base: f32| base + 0.0 * f32::from_bits(w.vgpr(by, l));
            let x = match (name, v.src.get(2)) {
                ("v_interp_p1ll_f16", _) => weighed(p0).to_bits(),
                (_, Some(&Operand::Vector { reg, .. })) => {
                    let h = u32::from(f16_from_f64(f64::from(weighed(f32::from_bits(w.vgpr(usize::from(reg), l))))));
                    let old = w.vgpr(d, l);
                    if v.opsel >> 3 & 1 != 0 { old & 0xFFFF | h << 16 } else { old & 0xFFFF_0000 | h }
                }
                _ => return unsupported(name),
            };
            w.set_vgpr(d, l, x);
        }
        Ok(())
    }
}

/// An operand's type: its width, and whether float inline constants and
/// modifiers apply as floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    B16,
    F16,
    B32,
    F32,
    B64,
    F64,
}

impl Ty {
    fn float(self) -> bool {
        matches!(self, Ty::F16 | Ty::F32 | Ty::F64)
    }

    fn bits(self) -> u32 {
        match self {
            Ty::B16 | Ty::F16 => 16,
            Ty::B32 | Ty::F32 => 32,
            Ty::B64 | Ty::F64 => 64,
        }
    }

    fn of(token: &str) -> Ty {
        match token {
            "f16" => Ty::F16,
            "f32" => Ty::F32,
            "f64" => Ty::F64,
            "b16" | "u16" | "i16" => Ty::B16,
            "b64" | "u64" | "i64" => Ty::B64,
            _ => Ty::B32,
        }
    }
}

/// The value of inline constant `code` for an operand of type `ty` (see the
/// module docs), or `None` for codes that are not inline constants.
fn inline_constant(code: u8, ty: Ty) -> Option<u64> {
    let int = match code {
        128..=192 => Some(i64::from(code) - 128),
        193..=208 => Some(192 - i64::from(code)),
        _ => None,
    };
    if let Some(i) = int {
        return Some(match ty {
            Ty::B64 | Ty::F64 => i as u64,
            _ => u64::from(i as i32 as u32),
        });
    }
    let k = usize::from(code.checked_sub(240).filter(|&k| k <= 8)?);
    let f: [f64; 8] = [0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 4.0, -4.0];
    Some(match ty {
        Ty::F16 | Ty::B16 => {
            const H: [u16; 9] = [0x3800, 0xB800, 0x3C00, 0xBC00, 0x4000, 0xC000, 0x4400, 0xC400, 0x3118];
            u64::from(H[k])
        }
        Ty::F32 | Ty::B32 => u64::from(if k == 8 { 0x3E22_F983 } else { (f[k] as f32).to_bits() }),
        Ty::F64 | Ty::B64 => {
            if k == 8 {
                0x3FC4_5F30_6DC9_C882
            } else {
                f[k].to_bits()
            }
        }
    })
}

fn literal_value(x: u32, ty: Ty) -> u64 {
    match ty {
        Ty::F64 => u64::from(x) << 32,
        _ => u64::from(x),
    }
}

/// (sdst, ssrc0, ssrc1) types of a scalar ALU opcode.
fn salu_types(name: &str) -> (Ty, Ty, Ty) {
    use Ty::{B32, B64};
    match name {
        "s_lshl_b64" | "s_lshr_b64" | "s_ashr_i64" | "s_bfe_u64" | "s_bfe_i64" | "s_bitcmp0_b64"
        | "s_bitcmp1_b64" => (B64, B64, B32),
        "s_bfm_b64" | "s_bitset0_b64" | "s_bitset1_b64" | "s_bitreplicate_b64_b32" => (B64, B32, B32),
        "s_bcnt0_i32_b64" | "s_bcnt1_i32_b64" | "s_ff0_i32_b64" | "s_ff1_i32_b64" | "s_flbit_i32_b64"
        | "s_flbit_i32_i64" | "s_quadmask_b64" => (B32, B64, B64),
        _ => {
            let t = Ty::of(name.rsplit('_').next().unwrap_or(""));
            (t, t, t)
        }
    }
}

impl Machine {
    /// A scalar source: SGPRs, an inline constant or the literal, as `ty`.
    fn scalar(&self, w: &Wave, op: &Operand, ty: Ty) -> R<u64> {
        match *op {
            Operand::Scalar { code, dwords } => {
                let (code, n) = (usize::from(code), usize::from(dwords));
                if code == NULL {
                    return Ok(0);
                }
                if code + n > 128 || n > 2 {
                    return unsupported(format!("scalar operand s{code} of {n} dwords"));
                }
                let lo = u64::from(w.s[code]);
                Ok(if n == 2 { lo | u64::from(w.s[code + 1]) << 32 } else { lo })
            }
            Operand::Const(c) => self.constant(w, c, ty),
            Operand::Literal(x) => Ok(literal_value(x, ty)),
            Operand::Vector { .. } | Operand::Attr { .. } => unsupported(format!("{op:?} as a scalar operand")),
        }
    }

    fn constant(&self, w: &Wave, c: u8, ty: Ty) -> R<u64> {
        let flag = |b: bool| Ok(u64::from(b));
        match c {
            251 => flag(w.mask(VCC, self.lanes) == 0),
            252 => flag(w.exec(self.lanes) == 0),
            253 => flag(w.scc),
            _ => match inline_constant(c, ty) {
                Some(v) if !(ty == Ty::B16 && c >= 240) => Ok(v),
                _ => unsupported(format!("operand code {c} as {ty:?}")),
            },
        }
    }

    /// Several SGPRs from `op` (a scalar register range).
    fn sgprs(&self, w: &Wave, op: &Operand) -> R<Vec<u32>> {
        match *op {
            Operand::Scalar { code, dwords } if usize::from(code) + usize::from(dwords) <= 128 => {
                let code = usize::from(code);
                Ok(w.s[code..code + usize::from(dwords)].to_vec())
            }
            _ => unsupported(format!("{op:?} as an SGPR range")),
        }
    }

    fn set_scalar(&self, w: &mut Wave, op: &Operand, value: u64) -> R<()> {
        let Operand::Scalar { code, dwords } = *op else {
            return unsupported(format!("{op:?} as a scalar destination"));
        };
        let (code, n) = (usize::from(code), usize::from(dwords));
        if code == NULL {
            return Ok(());
        }
        if code + n > 128 || n > 2 {
            return unsupported(format!("scalar destination s{code} of {n} dwords"));
        }
        w.s[code] = value as u32;
        if n == 2 {
            w.s[code + 1] = (value >> 32) as u32;
        }
        Ok(())
    }

    fn salu(&self, w: &mut Wave, inst: &Instruction, name: &str, f: &Fields, next: usize) -> R<Next> {
        let Fields::Sop { dst, src, imm } = f else { unreachable!() };
        let (td, t0, t1) = salu_types(name);
        let get = |w: &Wave, i: usize, ty: Ty| -> R<u64> {
            match src.get(i) {
                Some(op) => self.scalar(w, op, ty),
                None => unsupported(format!("{name} without source {i}")),
            }
        };
        let lanes = self.lanes;
        let wide = td == Ty::B64;
        let width_mask = if wide { u64::MAX } else { 0xFFFF_FFFF };
        let mut scc = None;
        let mut out: Option<u64> = None;
        let mut next_pc = Next::Step;
        if inst.encoding == Encoding::Sopk {
            let imm = imm.unwrap_or(0);
            let simm = i64::from(imm as i16);
            match name {
                "s_movk_i32" => out = Some(u64::from(simm as u32)),
                "s_cmovk_i32" => {
                    if w.scc {
                        out = Some(u64::from(simm as u32));
                    }
                }
                "s_addk_i32" => {
                    let d = dst.as_ref().map_or(Ok(0), |d| self.scalar(w, d, Ty::B32))? as u32 as i32;
                    let (r, o) = d.overflowing_add(simm as i32);
                    out = Some(u64::from(r as u32));
                    scc = Some(o);
                }
                "s_mulk_i32" => {
                    let d = dst.as_ref().map_or(Ok(0), |d| self.scalar(w, d, Ty::B32))? as u32 as i32;
                    out = Some(u64::from(d.wrapping_mul(simm as i32) as u32));
                }
                n if n.starts_with("s_cmpk_") => {
                    let a = get(w, 0, Ty::B32)? as u32;
                    let signed = n.ends_with("_i32");
                    let (x, y) = if signed {
                        (i64::from(a as i32), simm)
                    } else {
                        (i64::from(a), i64::from(imm))
                    };
                    scc = Some(compare_int(&n[7..9], x, y));
                }
                "s_getreg_b32" => {
                    let (id, offset, size) = hwreg(imm);
                    if id != 1 {
                        return unsupported(format!("s_getreg_b32 of hardware register {id}"));
                    }
                    out = Some(u64::from(w.mode >> offset & field_mask(size)));
                }
                "s_setreg_b32" | "s_setreg_imm32_b32" => {
                    let (id, offset, size) = hwreg(imm);
                    // FLAT_SCRATCH_LO/HI: scratch is not modelled; its
                    // instructions are Unsupported. POPS_PACKER: the packer whose earlier
                    // overlapping waves a primitive-ordered section waits for, which waves
                    // run one at a time here never are (8c5ae9ea PS_PedTexturedCutOutTint_Zero).
                    if matches!(id, 20 | 21 | 25) {
                        return Ok(Next::Step);
                    }
                    if id != 1 {
                        return unsupported(format!("{name} of hardware register {id}"));
                    }
                    let v = get(w, 0, Ty::B32)? as u32;
                    let m = field_mask(size) << offset;
                    w.mode = w.mode & !m | v << offset & m;
                }
                "s_call_b64" => {
                    out = Some(CODE_BASE + next as u64);
                    let target = next as i64 + 4 * simm;
                    next_pc = Next::Jump(target as usize);
                }
                "s_version" | "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_expcnt" | "s_waitcnt_lgkmcnt" => {}
                _ => return unsupported(name),
            }
            if let (Some(v), Some(d)) = (out, dst) {
                self.set_scalar(w, d, v)?;
            }
            if let Some(s) = scc {
                w.scc = s;
            }
            return Ok(next_pc);
        }
        let shift_mask = if t0 == Ty::B64 { 63 } else { 31 };
        match inst.encoding {
            Encoding::Sopc => {
                let a = get(w, 0, t0)?;
                let b = get(w, 1, t1)?;
                scc = Some(match name {
                    "s_bitcmp0_b32" | "s_bitcmp0_b64" => a >> (b & shift_mask) & 1 == 0,
                    "s_bitcmp1_b32" | "s_bitcmp1_b64" => a >> (b & shift_mask) & 1 == 1,
                    n => {
                        let op = &n[6..8];
                        if n.ends_with("_i32") {
                            compare_int(op, i64::from(a as u32 as i32), i64::from(b as u32 as i32))
                        } else if n.ends_with("_u64") {
                            match op {
                                "eq" => a == b,
                                "lg" => a != b,
                                _ => return unsupported(name),
                            }
                        } else if n.ends_with("_u32") {
                            compare_int(op, a as u32 as i64, b as u32 as i64)
                        } else {
                            return unsupported(name);
                        }
                    }
                });
            }
            Encoding::Sop2 => {
                let a = get(w, 0, t0)?;
                let b = get(w, 1, t1)?;
                let (a32, b32) = (a as u32, b as u32);
                let logic = |r: u64, scc: &mut Option<bool>| {
                    *scc = Some(r & width_mask != 0);
                    Some(r & width_mask)
                };
                out = match name {
                    "s_add_u32" => {
                        let r = u64::from(a32) + u64::from(b32);
                        scc = Some(r >> 32 != 0);
                        Some(r & 0xFFFF_FFFF)
                    }
                    "s_sub_u32" => {
                        scc = Some(b32 > a32);
                        Some(u64::from(a32.wrapping_sub(b32)))
                    }
                    "s_add_i32" => {
                        let (r, o) = (a32 as i32).overflowing_add(b32 as i32);
                        scc = Some(o);
                        Some(u64::from(r as u32))
                    }
                    "s_sub_i32" => {
                        let (r, o) = (a32 as i32).overflowing_sub(b32 as i32);
                        scc = Some(o);
                        Some(u64::from(r as u32))
                    }
                    "s_addc_u32" => {
                        let r = u64::from(a32) + u64::from(b32) + u64::from(w.scc);
                        scc = Some(r >> 32 != 0);
                        Some(r & 0xFFFF_FFFF)
                    }
                    "s_subb_u32" => {
                        let sub = u64::from(b32) + u64::from(w.scc);
                        scc = Some(sub > u64::from(a32));
                        Some(u64::from(a32.wrapping_sub(b32).wrapping_sub(u32::from(w.scc))))
                    }
                    "s_min_i32" => {
                        scc = Some((a32 as i32) < (b32 as i32));
                        Some(u64::from((a32 as i32).min(b32 as i32) as u32))
                    }
                    "s_min_u32" => {
                        scc = Some(a32 < b32);
                        Some(u64::from(a32.min(b32)))
                    }
                    "s_max_i32" => {
                        scc = Some((a32 as i32) > (b32 as i32));
                        Some(u64::from((a32 as i32).max(b32 as i32) as u32))
                    }
                    "s_max_u32" => {
                        scc = Some(a32 > b32);
                        Some(u64::from(a32.max(b32)))
                    }
                    "s_cselect_b32" | "s_cselect_b64" => Some(if w.scc { a } else { b }),
                    "s_and_b32" | "s_and_b64" => logic(a & b, &mut scc),
                    "s_or_b32" | "s_or_b64" => logic(a | b, &mut scc),
                    "s_xor_b32" | "s_xor_b64" => logic(a ^ b, &mut scc),
                    "s_andn2_b32" | "s_andn2_b64" => logic(a & !b, &mut scc),
                    "s_orn2_b32" | "s_orn2_b64" => logic(a | !b, &mut scc),
                    "s_nand_b32" | "s_nand_b64" => logic(!(a & b), &mut scc),
                    "s_nor_b32" | "s_nor_b64" => logic(!(a | b), &mut scc),
                    "s_xnor_b32" | "s_xnor_b64" => logic(!(a ^ b), &mut scc),
                    "s_lshl_b32" => logic(u64::from(a32 << (b32 & 31)), &mut scc),
                    "s_lshl_b64" => logic(a << (b & 63), &mut scc),
                    "s_lshr_b32" => logic(u64::from(a32 >> (b32 & 31)), &mut scc),
                    "s_lshr_b64" => logic(a >> (b & 63), &mut scc),
                    "s_ashr_i32" => logic(u64::from(((a32 as i32) >> (b32 & 31)) as u32), &mut scc),
                    "s_ashr_i64" => logic(((a as i64) >> (b & 63)) as u64, &mut scc),
                    "s_bfm_b32" => Some(u64::from((1u32 << (a32 & 31)).wrapping_sub(1) << (b32 & 31))),
                    "s_bfm_b64" => Some((1u64 << (a & 63)).wrapping_sub(1) << (b & 63)),
                    "s_mul_i32" => Some(u64::from(a32.wrapping_mul(b32))),
                    "s_mul_hi_u32" => Some((u64::from(a32) * u64::from(b32)) >> 32),
                    "s_mul_hi_i32" => Some(u64::from(((i64::from(a32 as i32) * i64::from(b32 as i32)) >> 32) as u32)),
                    "s_bfe_u32" | "s_bfe_i32" | "s_bfe_u64" | "s_bfe_i64" => {
                        let bits = if wide { 64 } else { 32 };
                        let offset = b & u64::from(bits - 1);
                        let width = (b >> 16 & 0x7F) as u32;
                        let x = (a & width_mask) >> offset;
                        let r = if width == 0 {
                            0
                        } else if width >= bits {
                            if name.contains("_i") && offset > 0 {
                                return unsupported(format!("{name} of width {width} from bit {offset}"));
                            }
                            x
                        } else {
                            let x = x & ((1u64 << width) - 1);
                            if name.contains("_i") && x >> (width - 1) & 1 == 1 { (x | !((1u64 << width) - 1)) & width_mask } else { x }
                        };
                        logic(r, &mut scc)
                    }
                    "s_absdiff_i32" => logic(u64::from((a32 as i32).wrapping_sub(b32 as i32).unsigned_abs()), &mut scc),
                    "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32" | "s_lshl4_add_u32" => {
                        let n = u32::from(name.as_bytes()[6] - b'0');
                        let r = (u64::from(a32) << n) + u64::from(b32);
                        scc = Some(r >= 1 << 32);
                        Some(r & 0xFFFF_FFFF)
                    }
                    "s_pack_ll_b32_b16" => Some(u64::from(a32 & 0xFFFF | b32 << 16)),
                    "s_pack_lh_b32_b16" => Some(u64::from(a32 & 0xFFFF | b32 & 0xFFFF_0000)),
                    "s_pack_hh_b32_b16" => Some(u64::from(a32 >> 16 | b32 & 0xFFFF_0000)),
                    _ => return unsupported(name),
                };
            }
            _ => {
                // SOP1
                let read0 = |w: &Wave| get(w, 0, t0);
                let exec = w.exec(lanes);
                let lane_mask = if lanes == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let saveexec = |w: &mut Wave, op: &str, s: u64, wrexec: bool| -> R<Option<u64>> {
                    let e = match op {
                        "and" => s & exec,
                        "or" => s | exec,
                        "xor" => s ^ exec,
                        "andn2" => s & !exec,
                        "orn2" => s | !exec,
                        "nand" => !(s & exec),
                        "nor" => !(s | exec),
                        "xnor" => !(s ^ exec),
                        "andn1" => !s & exec,
                        "orn1" => !s | exec,
                        _ => return unsupported(name),
                    } & lane_mask;
                    let _ = wrexec;
                    w.set_exec(e, lanes);
                    w.scc = e != 0;
                    Ok(Some(e))
                };
                if let Some(rest) = name.strip_prefix("s_").and_then(|n| n.strip_suffix("_b32").or(n.strip_suffix("_b64"))) {
                    let mask_width = if name.ends_with("_b64") { 64 } else { 32 };
                    if let Some(op) = rest.strip_suffix("_saveexec").or(rest.strip_suffix("_wrexec")) {
                        if mask_width != lanes {
                            return unsupported(format!("{name} in a wave of {lanes}"));
                        }
                        let s = read0(w)?;
                        let new = saveexec(w, op, s, rest.ends_with("_wrexec"))?;
                        let d = if rest.ends_with("_wrexec") { new.unwrap_or(0) } else { exec };
                        if let Some(dst) = dst {
                            self.set_scalar(w, dst, d)?;
                        }
                        // A destination that is EXEC itself: the new mask stays.
                        if let Some(Operand::Scalar { code, .. }) = dst
                            && usize::from(*code) == EXEC
                        {
                            w.set_exec(new.unwrap_or(0), lanes);
                        }
                        return Ok(Next::Step);
                    }
                }
                let bits = if t0 == Ty::B64 { 64 } else { 32 };
                let in_mask = if bits == 64 { u64::MAX } else { 0xFFFF_FFFF };
                let count = |x: u64| u64::from(x.count_ones());
                out = match name {
                    "s_mov_b32" | "s_mov_b64" => Some(read0(w)?),
                    "s_cmov_b32" | "s_cmov_b64" => {
                        let a = read0(w)?;
                        w.scc.then_some(a)
                    }
                    "s_not_b32" | "s_not_b64" => {
                        let r = !read0(w)? & in_mask;
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_wqm_b32" | "s_wqm_b64" => {
                        let a = read0(w)?;
                        let mut r = 0;
                        for q in 0..bits / 4 {
                            if a >> (4 * q) & 0xF != 0 {
                                r |= 0xF << (4 * q);
                            }
                        }
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_quadmask_b32" | "s_quadmask_b64" => {
                        let a = read0(w)?;
                        let mut r = 0;
                        for q in 0..bits / 4 {
                            if a >> (4 * q) & 0xF != 0 {
                                r |= 1 << q;
                            }
                        }
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_brev_b32" => Some(u64::from((read0(w)? as u32).reverse_bits())),
                    "s_brev_b64" => Some(read0(w)?.reverse_bits()),
                    "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => {
                        let r = u64::from(bits) - count(read0(w)? & in_mask);
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => {
                        let r = count(read0(w)? & in_mask);
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_ff0_i32_b32" | "s_ff0_i32_b64" => {
                        let a = !read0(w)? & in_mask;
                        Some(if a == 0 { 0xFFFF_FFFF } else { u64::from(a.trailing_zeros()) })
                    }
                    "s_ff1_i32_b32" | "s_ff1_i32_b64" => {
                        let a = read0(w)? & in_mask;
                        Some(if a == 0 { 0xFFFF_FFFF } else { u64::from(a.trailing_zeros()) })
                    }
                    "s_flbit_i32_b32" | "s_flbit_i32_b64" => {
                        let a = read0(w)? & in_mask;
                        Some(if a == 0 { 0xFFFF_FFFF } else { u64::from(a.leading_zeros() - (64 - bits)) })
                    }
                    "s_flbit_i32" | "s_flbit_i32_i64" => {
                        let a = read0(w)? & in_mask;
                        let neg = a >> (bits - 1) & 1 == 1;
                        let x = if neg { !a & in_mask } else { a };
                        Some(if x == 0 { 0xFFFF_FFFF } else { u64::from(x.leading_zeros() - (64 - bits)) })
                    }
                    "s_sext_i32_i8" => Some(u64::from(read0(w)? as i8 as i32 as u32)),
                    "s_sext_i32_i16" => Some(u64::from(read0(w)? as i16 as i32 as u32)),
                    "s_bitset0_b32" | "s_bitset0_b64" | "s_bitset1_b32" | "s_bitset1_b64" => {
                        let Some(d) = dst else { return unsupported(name) };
                        let old = self.scalar(w, d, td)?;
                        let bit = 1u64 << (read0(w)? & if wide { 63 } else { 31 });
                        Some(if name.starts_with("s_bitset0") { old & !bit } else { old | bit })
                    }
                    "s_bitreplicate_b64_b32" => {
                        let a = read0(w)? as u32;
                        Some((0..32).fold(0u64, |acc, i| acc | (u64::from(a >> i & 1) * (3 << (2 * i)))))
                    }
                    "s_abs_i32" => {
                        let r = u64::from((read0(w)? as u32 as i32).unsigned_abs());
                        scc = Some(r != 0);
                        Some(r)
                    }
                    "s_getpc_b64" => Some(CODE_BASE + next as u64),
                    "s_setpc_b64" => {
                        next_pc = Next::Jump(self.code_target(read0(w)?)?);
                        None
                    }
                    "s_swappc_b64" => {
                        let target = read0(w)?;
                        match w.routine.clone() {
                            // The caller's routine has run and returned.
                            Some((at, loaded)) if at == target => {
                                for (r, lanes) in &loaded {
                                    for (lane, &x) in lanes.iter().enumerate().take(self.lanes) {
                                        w.set_vgpr(usize::from(*r), lane, x);
                                    }
                                }
                            }
                            _ => next_pc = Next::Jump(self.code_target(target)?),
                        }
                        Some(CODE_BASE + next as u64)
                    }
                    "s_movrels_b32" | "s_movrels_b64" => {
                        let Some(Operand::Scalar { code, dwords }) = src.first().copied() else {
                            return unsupported(format!("{name} of a constant"));
                        };
                        let at = u32::from(code).wrapping_add(w.s[M0]) as usize;
                        let op = Operand::Scalar { code: at.min(255) as u8, dwords };
                        if at >= 106 {
                            return unsupported(format!("{name} past s105"));
                        }
                        Some(self.scalar(w, &op, t0)?)
                    }
                    "s_movreld_b32" | "s_movreld_b64" => {
                        let Some(Operand::Scalar { code, dwords }) = dst else { return unsupported(name) };
                        let at = u32::from(*code).wrapping_add(w.s[M0]) as usize;
                        if at + usize::from(*dwords) > 106 {
                            return unsupported(format!("{name} past s105"));
                        }
                        let v = read0(w)?;
                        self.set_scalar(w, &Operand::Scalar { code: at as u8, dwords: *dwords }, v)?;
                        None
                    }
                    _ => return unsupported(name),
                };
                if name == "s_movreld_b32" || name == "s_movreld_b64" {
                    return Ok(Next::Step);
                }
            }
        }
        if let (Some(v), Some(d)) = (out, dst) {
            self.set_scalar(w, d, v & if td == Ty::B64 { u64::MAX } else { 0xFFFF_FFFF })?;
        }
        if let Some(s) = scc {
            w.scc = s;
        }
        Ok(next_pc)
    }

    /// The byte offset of code address `addr` (an `s_setpc_b64` target).
    fn code_target(&self, addr: u64) -> R<usize> {
        let addr = addr & 0xFFFF_FFFF_FFFF;
        match addr.checked_sub(CODE_BASE) {
            Some(t) if t < self.code.len() as u64 || self.probe => Ok(t as usize),
            _ if self.probe => Ok(0),
            _ => unsupported(format!("a jump to {addr:#x}, outside the program")),
        }
    }

    fn sopp(&self, w: &mut Wave, inst: &Instruction, name: &str, next: usize) -> R<Next> {
        let imm = inst.words[0] as u16;
        let target = || (next as i64 + 4 * i64::from(imm as i16)) as usize;
        let lanes = self.lanes;
        let branch = |taken: bool| if taken { Next::Jump(target()) } else { Next::Step };
        Ok(match name {
            "s_endpgm" => Next::End,
            "s_branch" => Next::Jump(target()),
            "s_cbranch_scc0" => branch(!w.scc),
            "s_cbranch_scc1" => branch(w.scc),
            "s_cbranch_vccz" => branch(w.mask(VCC, lanes) == 0),
            "s_cbranch_vccnz" => branch(w.mask(VCC, lanes) != 0),
            "s_cbranch_execz" => branch(w.exec(lanes) == 0),
            "s_cbranch_execnz" => branch(w.exec(lanes) != 0),
            "s_barrier" => Next::Barrier,
            "s_sendmsg" => {
                w.ran.sent.push(Sent { imm, m0: w.s[M0], exec: w.exec(lanes) });
                Next::Step
            }
            "s_nop" | "s_waitcnt" | "s_sleep" | "s_setprio" | "s_icache_inv" | "s_inst_prefetch" | "s_clause"
            | "s_wait_idle" | "s_waitcnt_depctr" | "s_ttracedata" | "s_ttracedata_imm" | "s_incperflevel"
            | "s_decperflevel" => Next::Step,
            "s_round_mode" => {
                w.mode = w.mode & !0xF | u32::from(imm) & 0xF;
                Next::Step
            }
            "s_denorm_mode" => {
                w.mode = w.mode & !0xF0 | (u32::from(imm) & 0xF) << 4;
                Next::Step
            }
            _ => return unsupported(name),
        })
    }

    fn smem(&self, w: &mut Wave, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let Fields::Smem { data, base, offset, soffset, .. } = f else { unreachable!() };
        match name {
            "s_dcache_inv" | "s_gl1_inv" | "s_dcache_wb" => return Ok(()),
            _ => {}
        }
        let (Some(data), true) = (data, name.starts_with("s_load_dword") || name.starts_with("s_buffer_load_dword")) else {
            return unsupported(name);
        };
        let Operand::Scalar { code: dst, dwords: n } = *data else { return unsupported(name) };
        let (dst, n) = (usize::from(dst), usize::from(n));
        if dst + n > 128 && dst != NULL {
            return unsupported(format!("{name} into s{dst}"));
        }
        let soff = self.scalar(w, soffset, Ty::B32)? as u32;
        let off = (i64::from(*offset) + i64::from(soff)) as u64;
        // The low two bits of every address component are ignored (ISA
        // 7.2.1); the buffer form says so of the base and the final address.
        let carries = (*offset as u32 & 3) + (soff & 3) >= 4;
        let mut out = vec![0u32; n];
        if name.starts_with("s_buffer_") {
            // Only base, stride and num_records are read; the stride only
            // bounds the access. The address is `(base + offset) & !3`.
            let d = buffer_descriptor(name, self.sgprs(w, base)?.try_into().map_err(|_| Stop::Unsupported(name.into()))?)?;
            if d.swizzle {
                return unsupported(format!("{name} through a swizzled buffer"));
            }
            if d.base & 3 != 0 || carries {
                return unsupported(format!("{name} with unaligned base and offsets"));
            }
            let records = u64::from(d.num_records);
            let addr = d.base.wrapping_add(off) & 0xFFFF_FFFF_FFFC;
            let start = addr.wrapping_sub(d.base & 0xFFFF_FFFF_FFFC) & 0xFFFF_FFFF_FFFF;
            // num_records bytes, or with a stride records of it.
            let bound = records * u64::from(d.stride.max(1));
            for (i, o) in out.iter_mut().enumerate() {
                let end = start + 4 * i as u64 + 4;
                if end <= bound {
                    *o = mem.read_u32((addr + 4 * i as u64) & 0xFFFF_FFFF_FFFF)?;
                }
            }
        } else {
            let b = self.sgprs(w, base)?;
            let parts = (i64::from(*offset) & !3) + i64::from(soff & !3);
            let base = (u64::from(b[0]) | u64::from(b[1] & 0xFFFF) << 32) & !3;
            let addr = base.wrapping_add(parts as u64) & 0xFFFF_FFFF_FFFC;
            mem.inner.based(Some(base));
            for (i, o) in out.iter_mut().enumerate() {
                *o = mem.read_u32(addr + 4 * i as u64)?;
            }
            mem.inner.based(None);
        }
        if dst != NULL {
            w.s[dst..dst + n].copy_from_slice(&out);
        }
        Ok(())
    }
}

/// A compare by its two-letter name: eq, lg/ne, gt, ge, lt, le.
fn compare_int(op: &str, a: i64, b: i64) -> bool {
    match op {
        "eq" => a == b,
        "lg" | "ne" => a != b,
        "gt" => a > b,
        "ge" => a >= b,
        "lt" => a < b,
        "le" => a <= b,
        "f_" | "f" => false,
        "t_" | "t" => true,
        _ => false,
    }
}

/// (id, offset, size) of a `hwreg` immediate.
fn hwreg(imm: u16) -> (u16, u32, u32) {
    (imm & 0x3F, u32::from(imm >> 6 & 0x1F), u32::from(imm >> 11 & 0x1F) + 1)
}

fn field_mask(size: u32) -> u32 {
    if size >= 32 { u32::MAX } else { (1 << size) - 1 }
}

// ---------------------------------------------------------------------------
// Floats

fn pow2(k: i32) -> f64 {
    assert!((-1022..=1023).contains(&k));
    f64::from_bits(((k + 1023) as u64) << 52)
}

pub fn f16_to_f64(h: u16) -> f64 {
    let (sign, e, m) = (u64::from(h >> 15) << 63, u64::from(h >> 10 & 0x1F), u64::from(h & 0x3FF));
    match e {
        0 => f64::from_bits(sign | (m as f64 * pow2(-24)).to_bits()),
        // Infinities and NaNs (their payload kept), then the normal numbers.
        31 => f64::from_bits(sign | 0x7FF << 52 | m << 42),
        _ => f64::from_bits(sign | (e + 1008) << 52 | m << 42),
    }
}

/// `x + rest` (`rest` far below an ulp of `x`, e.g. a two-sum's error) to
/// f16, to nearest even or (`rtz`) toward zero.
fn f16_round(x: f64, rest: f64, rtz: bool) -> u16 {
    let sign = u16::from(x.is_sign_negative()) << 15;
    if x.is_nan() {
        return sign | 0x7E00 | (x.to_bits() >> 42 & 0x1FF) as u16;
    }
    let a = x.abs();
    if a.is_infinite() {
        return sign | 0x7C00;
    }
    if a == 0.0 {
        return sign;
    }
    let r = if x < 0.0 { -rest } else { rest };
    let e = ((a.to_bits() >> 52) as i32 - 1023).max(-14);
    if e > 15 {
        return sign | if rtz { 0x7BFF } else { 0x7C00 };
    }
    let unit = e - 10;
    let q = a * pow2(-unit);
    let fl = q.floor();
    let frac = q - fl;
    let mut m = fl as u32;
    if rtz {
        if frac == 0.0 && r < 0.0 {
            m -= 1;
        }
    } else if frac > 0.5 || (frac == 0.5 && (r > 0.0 || (r == 0.0 && m & 1 == 1))) {
        m += 1;
    }
    let bits = if unit == -24 && m < 1024 {
        m
    } else {
        let mut biased = (e + 15) as u32;
        if m == 2048 {
            m = 1024;
            biased += 1;
        }
        if m < 1024 {
            // Only from rtz at the bottom of a binade.
            m = 2047;
            biased -= 1;
        }
        if biased >= 31 {
            return sign | if rtz { 0x7BFF } else { 0x7C00 };
        }
        biased << 10 | (m - 1024)
    };
    sign | bits as u16
}

fn probe_half(nonpositive_log: u64, lane: usize, bits: u64) -> u64 {
    if nonpositive_log >> lane & 1 != 0 && is_nan(bits, Ty::F16) { 0x7fff } else { bits }
}

fn set_narrowing(narrowed: bool, packed: bool) {
    NARROWED.set(narrowed);
    CANONICAL_HALF_NAN.set(narrowed && !packed);
}

pub fn f16_from_f64(x: f64) -> u16 {
    f16_round(x, 0.0, ROUND16.get())
}

thread_local! {
    /// [`Memory::narrowed`] of the run on this thread.
    static NARROWED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Whether to vary converted half NaNs as well as finite results.
    static CANONICAL_HALF_NAN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`Memory::stepped`] of the run on this thread.
    static STEPPED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// [`Memory::picked`] of the run on this thread, and whether a run made a NaN of two
    /// NaN sources since [`picks`] last said.
    static PICKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static PICKS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// The first legacy product taken plain where a zero met an infinity or a NaN ([`met`]).
    static MET: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    /// Whether the VALU instruction running on this thread rounds 16-bit results toward
    /// zero (`MODE`), which [`f16_from_f64`] does then.
    static ROUND16: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether a run on this thread made a NaN of two NaN sources or more since this last said:
/// one that [`Memory::picked`] moves.
pub fn picks() -> bool {
    PICKS.replace(false)
}

/// Where a run on this thread with [`Memory::plain`] first met a zero and an infinity or a NaN
/// in a legacy product the translation takes plain, since this last said.
pub fn met() -> Option<u32> {
    MET.take()
}

/// The [`Alu`] of a legacy product at `pc` taken plain: `plain`'s lanes where the factors are
/// finite, `legacy`'s (the console's) where a zero meets an infinity or a NaN ([`met`], but
/// not a clamped one: the host's saturate makes the plain product's NaN the console's 0).
fn where_finite(plain: Alu, legacy: Alu, pc: u32) -> Alu {
    Box::new(move |cols, on, clamp, t, out, bits| {
        let mut console = *out;
        legacy(cols, on, clamp, t, &mut console, &mut bits.clone())?;
        plain(cols, on, clamp, t, out, bits)?;
        for lane in (0..64).filter(|l| on >> l & 1 == 1) {
            let [x, y] = [0, 1].map(|k| f32::from_bits(cols[k][lane] as u32));
            if (x == 0.0 || y == 0.0) && !(x.is_finite() && y.is_finite()) {
                out[lane] = console[lane];
                if !clamp {
                    MET.set(MET.get().or(Some(pc)));
                }
            }
        }
        Ok(())
    })
}

/// `x` to f16 where [`narrows`] says the translation narrows: to nearest
/// even, or with [`Memory::narrowed`] as the host does, from the f32 it
/// computes toward zero (with [`Memory::stepped`], from just below it).
fn f16_narrowed(x: f64) -> u16 {
    let f = f64::from(x as f32);
    if NARROWED.get() { f16_round(f, if STEPPED.get() { -f * f64::EPSILON } else { 0.0 }, true) } else { f16_from_f64(x) }
}

/// `a * b + c` of f64 values whose product is exact, rounded once to f16.
fn fma_f16(a: f64, b: f64, c: f64) -> u16 {
    let p = a * b;
    let s = p + c;
    if !s.is_finite() || p.is_infinite() || c.is_infinite() {
        return f16_from_f64(s);
    }
    let bb = s - p;
    let err = (p - (s - bb)) + (c - bb);
    f16_round(s, err, ROUND16.get())
}

fn flush32(x: f32) -> f32 {
    if x.to_bits() & 0x7F80_0000 == 0 { 0.0f32.copysign(x) } else { x }
}

fn fmin<T: PartialOrd + Copy>(a: T, b: T, nan: impl Fn(T) -> bool, neg: impl Fn(T) -> bool) -> T {
    if nan(a) {
        return b;
    }
    if nan(b) {
        return a;
    }
    if a < b || (a == b && neg(a)) { a } else { b }
}

fn fmax<T: PartialOrd + Copy>(a: T, b: T, nan: impl Fn(T) -> bool, neg: impl Fn(T) -> bool) -> T {
    if nan(a) {
        return b;
    }
    if nan(b) {
        return a;
    }
    if a > b || (a == b && !neg(a)) { a } else { b }
}

fn min32(a: f32, b: f32) -> f32 {
    fmin(a, b, f32::is_nan, f32::is_sign_negative)
}

fn max32(a: f32, b: f32) -> f32 {
    fmax(a, b, f32::is_nan, f32::is_sign_negative)
}

fn min64(a: f64, b: f64) -> f64 {
    fmin(a, b, f64::is_nan, f64::is_sign_negative)
}

fn max64(a: f64, b: f64) -> f64 {
    fmax(a, b, f64::is_nan, f64::is_sign_negative)
}

/// `V_MED3_F32` (and F16 through f64): the middle value; with a NaN source,
/// the least.
fn med3(a: f64, b: f64, c: f64) -> f64 {
    if a.is_nan() || b.is_nan() || c.is_nan() {
        return min64(min64(a, b), c);
    }
    let m = max64(max64(a, b), c);
    if m == a {
        max64(b, c)
    } else if m == b {
        max64(a, c)
    } else {
        max64(a, b)
    }
}

/// `x * 2^k` in f64 (k clamped far past any finite result).
fn ldexp(x: f64, k: i64) -> f64 {
    let k = k.clamp(-2200, 2200) as i32;
    let mut r = x;
    let mut left = k;
    while left != 0 {
        let step = left.clamp(-1000, 1000);
        r *= pow2(step);
        left -= step;
    }
    r
}

/// (mantissa in [0.5, 1), exponent) of a finite non-zero `x`.
fn frexp(x: f64) -> (f64, i32) {
    let mut e = (x.abs().log2().floor() as i32) + 1;
    let mut m = ldexp(x, -i64::from(e));
    if m.abs() >= 1.0 {
        m /= 2.0;
        e += 1;
    } else if m.abs() < 0.5 {
        m *= 2.0;
        e -= 1;
    }
    (m, e)
}

/// The class bits of `V_CMP_CLASS`: 0 sNaN, 1 qNaN, 2 -inf, 3 -normal,
/// 4 -denormal, 5 -0, 6 +0, 7 +denormal, 8 +normal, 9 +inf.
fn class(bits: u64, ty: Ty) -> u32 {
    let (exp_bits, man_bits) = match ty {
        Ty::F16 | Ty::B16 => (5, 10),
        Ty::F32 | Ty::B32 => (8, 23),
        Ty::F64 | Ty::B64 => (11, 52),
    };
    let width = exp_bits + man_bits + 1;
    let neg = bits >> (width - 1) & 1 == 1;
    let e = bits >> man_bits & ((1 << exp_bits) - 1);
    let m = bits & ((1u64 << man_bits) - 1);
    let side = |n: u32, p: u32| if neg { n } else { p };
    if e == (1 << exp_bits) - 1 {
        if m == 0 {
            side(2, 9)
        } else if m >> (man_bits - 1) & 1 == 1 {
            1
        } else {
            0
        }
    } else if e == 0 {
        if m == 0 { side(5, 6) } else { side(4, 7) }
    } else {
        side(3, 8)
    }
}

/// Whether `class(bits, ty)` is 0 or 1.
fn is_nan(bits: u64, ty: Ty) -> bool {
    match ty.bits() {
        16 => bits & 0x7FFF > 0x7C00,
        32 => f32::from_bits(bits as u32).is_nan(),
        _ => f64::from_bits(bits).is_nan(),
    }
}

/// The NaN a float result that is NaN becomes: the first NaN source as it
/// is (IEEE mode off quiets no signalling NaN), of another type
/// [`nan_as`]; else the default NaN, its sign set: what an invalid operation
/// (0 times an infinity, an infinity less itself) gives on the RX 7900 XTX in
/// 32 and 16 bits (and WARP), the console's AMD hardware taken to be alike
/// (nothing found on it says otherwise). A program that tests such a NaN's
/// sign (a plane's, to cull) decides on it. Of two NaN sources or more, the last with
/// [`Memory::picked`].
fn nan_result(ty: Ty, srcs: &[(u64, Ty)]) -> u64 {
    let mut nans = srcs.iter().filter(|&&(b, t)| t.float() && is_nan(b, t));
    let first = nans.next();
    let last = nans.last();
    PICKS.set(PICKS.get() || last.is_some());
    match if PICKED.get() { last.or(first) } else { first } {
        Some(&(b, t)) if t == ty => b,
        Some(_) if ty == Ty::F16 && CANONICAL_HALF_NAN.get() => 0x7E00,
        Some(&(b, t)) => nan_as(b, t, ty),
        None => match ty {
            Ty::F16 => 0xFE00,
            Ty::F32 => 0xFFC0_0000,
            _ => 0xFFF8_0000_0000_0000,
        },
    }
}

/// NaN `b` of type `from` as one of type `to`: its sign and its payload's
/// high bits, the quiet bit set by a narrowing (which could drop every bit of
/// the payload), as the RX 7900 XTX's `v_cvt_f32_f16` (0x7CF4 is 0x7F9E8000)
/// and `v_cvt_f16_f32` (0xFF9E8000 is 0xFEF4) make it.
fn nan_as(b: u64, from: Ty, to: Ty) -> u64 {
    let payload = |t: Ty| match t.bits() {
        16 => 10,
        32 => 23,
        _ => 52,
    };
    let (f, t, top) = (payload(from), payload(to), to.bits() - 1);
    let m = b & ((1 << f) - 1);
    let m = if t >= f { m << (t - f) } else { m >> (f - t) | 1 << (t - 1) };
    (b >> (from.bits() - 1) & 1) << top | ((1 << top) - 1) & !((1 << t) - 1) | m
}

/// A float compare by name (`lt`, `nge`...): whether it holds of a pair less, equal, greater
/// and unordered (a NaN), the ordered ones false on a NaN, their negations (`n*`) true.
fn compare_float(op: &str) -> R<[bool; 4]> {
    let (t, f) = (true, false);
    Ok(match op {
        "f" => [f, f, f, f],
        "lt" => [t, f, f, f],
        "eq" => [f, t, f, f],
        "le" => [t, t, f, f],
        "gt" => [f, f, t, f],
        "lg" => [t, f, t, f],
        "ge" => [f, t, t, f],
        "o" => [t, t, t, f],
        "u" => [f, f, f, t],
        "nge" => [t, f, f, t],
        "nlg" => [f, t, f, t],
        "ngt" => [t, t, f, t],
        "nle" => [f, f, t, t],
        "neq" => [t, f, t, t],
        "nlt" => [f, t, t, t],
        "tru" => [t, t, t, t],
        _ => return unsupported(format!("float compare {op}")),
    })
}

/// A float in the operand type `ty` as f64 (exact).
fn float_of(bits: u64, ty: Ty) -> f64 {
    match ty {
        Ty::F16 | Ty::B16 => f16_to_f64(bits as u16),
        Ty::F32 | Ty::B32 => f64::from(f32::from_bits(bits as u32)),
        Ty::F64 | Ty::B64 => f64::from_bits(bits),
    }
}

// ---------------------------------------------------------------------------
// VALU

/// (destination, sources) types of a VALU opcode.
fn valu_types(name: &str) -> (Ty, [Ty; 3]) {
    use Ty::*;
    match name {
        "v_cvt_pkrtz_f16_f32" | "v_cvt_pknorm_i16_f32" | "v_cvt_pknorm_u16_f32" => (B32, [F32, F32, B32]),
        "v_cvt_pknorm_i16_f16" | "v_cvt_pknorm_u16_f16" | "v_pack_b32_f16" => (B32, [F16, F16, B32]),
        "v_cvt_pk_u8_f32" => (B32, [F32, B32, B32]),
        "v_cvt_pk_u16_u32" | "v_cvt_pk_i16_i32" => (B32, [B32; 3]),
        "v_cvt_f32_ubyte0" | "v_cvt_f32_ubyte1" | "v_cvt_f32_ubyte2" | "v_cvt_f32_ubyte3" | "v_cvt_off_f32_i4" => {
            (F32, [B32; 3])
        }
        "v_cvt_flr_i32_f32" | "v_cvt_rpi_i32_f32" => (B32, [F32; 3]),
        "v_ldexp_f32" => (F32, [F32, B32, B32]),
        "v_ldexp_f16" => (F16, [F16, B16, B16]),
        "v_ldexp_f64" | "v_trig_preop_f64" => (F64, [F64, B32, B32]),
        "v_cmp_class_f32" | "v_cmpx_class_f32" => (B32, [F32, B32, B32]),
        "v_cmp_class_f16" | "v_cmpx_class_f16" => (B32, [F16, B32, B32]),
        "v_cmp_class_f64" | "v_cmpx_class_f64" => (B32, [F64, B32, B32]),
        "v_frexp_exp_i32_f32" => (B32, [F32; 3]),
        "v_frexp_exp_i32_f64" => (B32, [F64; 3]),
        "v_frexp_exp_i16_f16" => (B16, [F16; 3]),
        "v_mad_u32_u16" | "v_mad_i32_i16" => (B32, [B16, B16, B32]),
        "v_mad_u64_u32" | "v_mad_i64_i32" => (B64, [B32, B32, B64]),
        "v_lshlrev_b64" | "v_lshrrev_b64" | "v_ashrrev_i64" => (B64, [B32, B64, B64]),
        "v_sat_pk_u8_i16" => (B16, [B32; 3]),
        "v_cvt_norm_i16_f16" | "v_cvt_norm_u16_f16" => (B16, [F16; 3]),
        _ => {
            let mut parts = name.split('_');
            if let (Some(_), Some("cvt"), Some(d), Some(s), None) = (parts.next(), parts.next(), parts.next(), parts.next(), parts.next()) {
                return (Ty::of(d), [Ty::of(s); 3]);
            }
            let t = Ty::of(name.rsplit('_').next().unwrap_or(""));
            if name.starts_with("v_cmp") { (B32, [t; 3]) } else { (t, [t; 3]) }
        }
    }
}

/// What a VALU instruction's opcode and fields decide ([`Machine::decode`]): its result's and
/// sources' types (with the accumulator, a lane mask's as 64 bits), whether it compares, reads a
/// lane mask, flushes f32 denormals, moves a sine's argument ([`Memory::nudge_flip`]), the
/// nudge of its result and whether it is a regroupable product, and its lane function.
struct Decoded {
    dt: Ty,
    srcs: Vec<(Operand, Ty)>,
    /// The sources negated: the modifier's, and the subtrahend of `v_sub` and `v_subrev`, which
    /// add it negated (the card's `v_sub_f32` of 1 and a NaN is the NaN of the other sign).
    neg: u8,
    compare: bool,
    mask_src: bool,
    flush: bool,
    turned: bool,
    nudge: i32,
    regroup: bool,
    alu: R<Alu>,
}

enum Out {
    V(u64),
    Carry(u64, bool),
    Cmp(bool),
}

/// Where a DPP lane reads `src0`.
enum DppSrc {
    Lane(usize),
    /// A lane that is off, read with `fi:1`.
    Off(usize),
    Zero,
    /// The lane is not written.
    Skip,
}

// Not inlined, where the compiler would work it out for every lane of every VALU instruction.
#[inline(never)]
fn dpp_source(dpp: &Dpp, lane: usize, exec: u64) -> R<DppSrc> {
    match *dpp {
        Dpp::Row { ctrl, row_mask, bank_mask, bound_ctrl, fi } => {
            let (row, i) = (lane / 16, lane % 16);
            if row_mask >> row & 1 == 0 || bank_mask >> (i / 4) & 1 == 0 {
                return Ok(DppSrc::Skip);
            }
            let n = usize::from(ctrl & 0xF);
            let src = match ctrl {
                0x000..=0x0FF => Some(lane & !3 | usize::from(ctrl >> (2 * (lane & 3)) & 3)),
                0x101..=0x10F => (i + n < 16).then_some(lane + n),
                0x111..=0x11F => (i >= n).then(|| lane - n),
                0x121..=0x12F => Some(row * 16 + (i + 16 - n) % 16),
                0x140 => Some(row * 16 + 15 - i),
                0x141 => Some(lane & !7 | (7 - (lane & 7))),
                0x150..=0x15F => Some(row * 16 + n),
                0x160..=0x16F => Some(row * 16 + (i ^ n)),
                _ => return unsupported(format!("DPP control {ctrl:#x}")),
            };
            Ok(match src {
                Some(s) if exec >> s & 1 == 1 => DppSrc::Lane(s),
                Some(s) if fi => DppSrc::Off(s),
                _ if bound_ctrl => DppSrc::Zero,
                _ => DppSrc::Skip,
            })
        }
        Dpp::Lanes { sel, fi } => {
            let s = lane & !7 | (sel >> (3 * (lane & 7)) & 7) as usize;
            Ok(if exec >> s & 1 == 1 {
                DppSrc::Lane(s)
            } else if fi {
                DppSrc::Off(s)
            } else {
                DppSrc::Zero
            })
        }
    }
}

/// The SDWA source select: byte 0-3, word 4-5, dword 6.
fn sdwa_select(x: u32, sel: u8, sext: bool) -> R<u32> {
    let (shift, width) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        6 => return Ok(x),
        _ => return unsupported(format!("SDWA select {sel}")),
    };
    let v = x >> shift & ((1 << width) - 1);
    Ok(if sext && v >> (width - 1) & 1 == 1 { v | !((1 << width) - 1) } else { v })
}

/// An SDWA destination: `val` into the select of `old`.
fn sdwa_dst(old: u32, val: u32, sel: u8, unused: u8) -> R<u32> {
    let (shift, width) = match sel {
        0..=3 => (8 * u32::from(sel), 8),
        4 | 5 => (16 * u32::from(sel - 4), 16),
        6 => return Ok(val),
        _ => return unsupported(format!("SDWA destination select {sel}")),
    };
    let mask = ((1u32 << width) - 1) << shift;
    let field = val << shift & mask;
    Ok(match unused {
        0 => field,
        1 => {
            let top = shift + width;
            if val >> (width - 1) & 1 == 1 && top < 32 { field | !0 << top } else { field }
        }
        2 => old & !mask | field,
        _ => return unsupported(format!("SDWA dst_unused {unused}")),
    })
}

impl Machine {
    /// A VALU source in `lane`, as `ty` (32-bit for 16-bit types).
    fn vsrc(&self, w: &Wave, op: &Operand, lane: usize, ty: Ty) -> R<u64> {
        match *op {
            Operand::Vector { reg, dwords } => {
                let reg = usize::from(reg);
                let lo = u64::from(w.vgpr(reg, lane));
                Ok(if dwords >= 2 { lo | u64::from(w.vgpr(reg + 1, lane)) << 32 } else { lo })
            }
            _ => self.scalar(w, op, ty),
        }
    }

    /// What VALU instruction `name` at `pc` (not one of those [`Machine::valu`] hands on) decides
    /// whatever its registers hold, or the first of its modifiers the reference refuses.
    fn decode(&self, name: &str, v: &Valu, pc: usize) -> R<Decoded> {
        let (dt, st) = valu_types(name);
        let compare = name.starts_with("v_cmp");
        let mask_src = name == "v_cndmask_b32" || name.ends_with("_co_ci_u32");
        let mut srcs: Vec<(Operand, Ty)> = v.src.iter().zip(st).map(|(o, t)| (*o, t)).collect();
        if mask_src {
            if srcs.len() != 3 {
                return unsupported(format!("{name} without its lane mask"));
            }
            srcs[2].1 = Ty::B64;
        }
        // Its third source is its destination's value.
        let accumulates = matches!(name, "v_mac_f32" | "v_fmac_f32" | "v_fmac_legacy_f32" | "v_fmac_f16" | "v_mac_f16");
        if accumulates {
            let Some(d) = v.dst else { return unsupported(name) };
            srcs.push((d, dt));
        }
        let n = srcs.len().min(3);
        // Modifiers this opcode can take.
        for i in 0..n {
            let t = srcs[i].1;
            let bit = |m: u8| m >> i & 1 != 0;
            if (bit(v.abs) || bit(v.neg)) && !t.float() && !(name == "v_cndmask_b32" && i < 2) {
                return unsupported(format!("{name} with abs/neg on an integer source"));
            }
            if bit(v.opsel) && t.bits() != 16 {
                return unsupported(format!("{name} with op_sel on a 32-bit source"));
            }
        }
        if v.opsel >> 3 & 1 != 0 && (compare || dt.bits() != 16) {
            return unsupported(format!("{name} with op_sel on a 32-bit result"));
        }
        if v.opsel != 0 && accumulates {
            return unsupported(format!("{name} with op_sel"));
        }
        if v.omod != 0 && (dt != Ty::F32 || compare) {
            return unsupported(format!("{name} with an output modifier"));
        }
        // Of integer opcodes, adds and subtracts saturate with clamp.
        if v.clamp && (compare || (!dt.float() && !name.contains("_nc_") && !name.contains("_co_"))) {
            return unsupported(format!("{name} with clamp"));
        }
        // Float inputs are flushed but a class test's, which sees denormals; a sine's or cosine's
        // argument (in turns) is what a flip moves.
        let flush = !name.contains("_class_");
        let turned = self.flip.is_some() && (name.starts_with("v_sin_") || name.starts_with("v_cos_"));
        let nudge = if name == "v_log_f32" && self.log_site == Some(pc) {
            1
        } else if self.nudge != 0 && approximate(name) && !turned {
            self.nudge_at(pc)
        } else { 0 };
        let host = if self.plain.binary_search(&pc).is_ok() { plain(name) } else { name };
        let op = if self.unfused || self.split_sites.contains(&pc) { unfused(host) } else { host };
        let alu = match alu(op) {
            Ok(plain) if host != name => alu(name).map(|legacy| where_finite(plain, legacy, pc as u32)),
            alu => alu,
        };
        let regroup = self.regroup.0 != 0 && self.regroup.1.binary_search(&pc).is_ok();
        let neg = v.neg ^ if name.starts_with("v_subrev_f") { 1 } else if name.starts_with("v_sub_f") { 2 } else { 0 };
        Ok(Decoded { dt, srcs, neg, compare, mask_src, flush, turned, nudge, regroup, alu })
    }

    fn valu(&self, w: &mut Wave, inst: &Instruction, name: &str, v: &Valu, mem: &mut Mem) -> R<()> {
        if matches!(name, "v_nop" | "v_pipeflush" | "v_clrexcp") {
            return Ok(());
        }
        let toward = w.mode == DEFAULT_MODE | 0xC;
        if w.mode != DEFAULT_MODE && !toward {
            return unsupported(format!("{name} with MODE {:#x}", w.mode));
        }
        if toward && name.contains("f64") {
            return unsupported(format!("{name} with 64-bit results rounded toward zero"));
        }
        ROUND16.set(toward);
        match name {
            "v_readlane_b32" | "v_writelane_b32" | "v_readfirstlane_b32" => return self.lane_access(w, name, v),
            "v_movrels_b32" | "v_movreld_b32" | "v_movrelsd_b32" | "v_swap_b32" => return self.vmove(w, name, v),
            "v_permlane16_b32" | "v_permlanex16_b32" => return self.permlane(w, name, v, mem),
            "v_interp_p1ll_f16" | "v_interp_p2_f16" => return self.interpolate16(w, name, v),
            _ => {}
        }
        if inst.encoding == Encoding::Vop3p {
            return self.vop3p(w, name, v, inst.offset);
        }
        let k = self.index(inst.offset).unwrap_or_default();
        let op = self.decoded[k].get_or_init(|| self.decode(name, v, inst.offset));
        let Decoded { dt, ref srcs, neg, compare, mask_src, flush, turned, nudge, regroup, ref alu } = *op.as_ref().map_err(Stop::clone)?;
        let (n, float_dst) = (srcs.len().min(3), dt.float() && !compare);
        // The opcode without its type, for [`exact`].
        let op = if nudge != 0 { name.rsplit_once("_f").map_or(name, |(op, _)| op) } else { name };
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let tys: [Ty; 3] = std::array::from_fn(|i| srcs.get(i).map_or(Ty::B32, |s| s.1));
        // A source's modifiers, the same of every lane's: its SDWA select (which fails only by
        // its fields), its half (op_sel) or dword, abs and neg on its sign bit, the f32 flush
        // and a turned argument's nudge; none of a lane mask's.
        let bits: [_; 3] = std::array::from_fn(|i| {
            let (b, on) = (tys[i].bits(), |m: u8| m >> i & 1 != 0);
            let (sign, ones) = (1u64 << (b - 1), u64::MAX >> (64 - b));
            (if b == 16 && on(v.opsel) { 16 } else { 0 }, if on(v.abs) { ones & !sign } else { ones }, if on(neg) { sign } else { 0 }, flush && tys[i] == Ty::F32)
        });
        let plain = |(shift, keep, neg, flush): (u32, u64, u64, bool), x: u64| {
            let x = (x >> shift & keep) ^ neg;
            if flush { u64::from(flush32(f32::from_bits(x as u32)).to_bits()) } else { x }
        };
        let modify = |i: usize, x: u64| -> R<u64> {
            if mask_src && i == 2 {
                return Ok(x);
            }
            let x = match &v.sdwa {
                Some(s) if i < 2 => u64::from(sdwa_select(x as u32, s.src_sel[i], s.sext >> i & 1 != 0)?),
                _ => x,
            };
            let x = plain(bits[i], x);
            Ok(if turned { u64::from(self.nudged(x as u32, tys[i] == Ty::F16, 2, inst.offset)) } else { x })
        };
        // The sources, a column each, of the lanes on, a lane a DPP skips off from then on
        // (`live`); a read that fails, the first by lane then source, is `fail`, short of
        // which the lanes still run.
        let (mut cols, mut live, mut fail, mut own) = (std::mem::take(&mut w.cols), exec, None::<(usize, Stop)>, None);
        cols.resize(3, [0; 64]);
        cols[n..].fill([0; 64]);
        for i in 0..n {
            let (op, t) = srcs[i];
            let dpp = v.dpp.as_ref().filter(|_| i == 0);
            // One every lane reads alike, read and modified once; where that fails, each
            // lane's own read fails the same way.
            if !matches!(op, Operand::Vector { .. })
                && dpp.is_none()
                && let Ok(x) = self.scalar(w, &op, t).and_then(|x| modify(i, x))
            {
                cols[i] = [x; 64];
                continue;
            }
            // A VGPR with no more than op_sel, abs, neg and the flush: every lane at once.
            if let Operand::Vector { reg, dwords: 1 } = op
                && dpp.is_none()
                && v.sdwa.is_none()
                && !turned
                && !(mask_src && i == 2)
            {
                let bits = bits[i];
                for (c, &x) in cols[i].iter_mut().zip(&w.v[usize::from(reg) * 64..][..lanes]) {
                    *c = plain(bits, u64::from(x));
                }
                continue;
            }
            for lane in 0..fail.as_ref().map_or(lanes, |f| f.0) {
                if live >> lane & 1 == 0 {
                    continue;
                }
                let x = match dpp.map(|d| dpp_source(d, lane, exec)) {
                    None => self.vsrc(w, &op, lane, t),
                    Some(Ok(DppSrc::Lane(s))) => self.vsrc(w, &op, s, t),
                    Some(Ok(DppSrc::Off(s))) => self.vsrc(w, &op, if *own.get_or_insert_with(|| mem.inner.alone()) { lane } else { s }, t),
                    Some(Ok(DppSrc::Zero)) => Ok(0),
                    Some(Ok(DppSrc::Skip)) => {
                        live &= !(1 << lane);
                        continue;
                    }
                    Some(Err(e)) => Err(e),
                };
                match x.and_then(|x| modify(i, x)) {
                    Ok(x) => cols[i][lane] = x,
                    Err(e) => {
                        fail = Some((lane, e));
                        break;
                    }
                }
            }
        }
        if mask_src {
            for (lane, c) in cols[2].iter_mut().enumerate() {
                *c = *c >> lane & 1;
            }
        }
        // The lanes that run: those on short of a failed read.
        let on = live & fail.as_ref().map_or(u64::MAX, |f| (1 << f.0) - 1);
        let (mut out, mut bits) = ([0u64; 64], 0u64);
        if on != 0 {
            alu.as_ref().map_err(Stop::clone)?(&cols, on, v.clamp, tys[0], &mut out, &mut bits)?;
        }
        if let Some((_, e)) = fail {
            return Err(e);
        }
        if compare {
            let Some(d) = v.dst else { return unsupported(name) };
            self.set_scalar(w, &d, bits)?;
            w.cols = cols;
            return Ok(());
        }
        if let Some(c) = v.carry {
            self.set_scalar(w, &c, bits)?;
        }
        let Some(Operand::Vector { reg, dwords }) = v.dst else {
            return unsupported(format!("{name} with destination {:?}", v.dst));
        };
        for lane in (0..lanes).filter(|&l| on >> l & 1 != 0 && (float_dst || nudge != 0 || regroup)) {
            let typed = [(cols[0][lane], tys[0]), (cols[1][lane], tys[1]), (cols[2][lane], tys[2])];
            out[lane] = match out[lane] {
                // A normal result of an approximate instruction, off by `nudge`: a 32-bit sine's or
                // cosine's by as many units as make 2^-22. The card's sine of the console's turns is
                // within 2^-23 of the exact one, but in a vertex shader the AMD compiler takes the
                // radians back to turns rounded, a unit of the turns off for 1 in 6 (vs_stars
                // `6e750a37`: 1.75 × 2^-23).
                r if nudge != 0 && matches!(class(r, dt), 3 | 8) && !exact(op, typed[0], (r, dt)) => {
                    let units = if matches!(op, "v_sin" | "v_cos") && dt == Ty::F32 && !self.fine { 128u64.saturating_sub(r >> 23 & 0xFF).min(23) } else { 0 };
                    let candidate = r.wrapping_add_signed(i64::from(nudge) << units);
                    let invalid = nudge > 0 && name == "v_rcp_iflag_f32" && overshoots_division(
                        &self.code, inst.offset, f32::from_bits(typed[0].0 as u32), f32::from_bits(candidate as u32),
                    );
                    float_out(if invalid { r } else { candidate }, dt, v, &typed[..n])
                }
                r if name == "v_rsq_f32" && self.pixel_rsq => {
                    let alt = rsq_neighbor(f32::from_bits(typed[0].0 as u32), f32::from_bits(r as u32));
                    float_out(u64::from(alt.to_bits()), dt, v, &typed[..n])
                }
                r if self.rsq_midpoint && name == "v_rsq_f32" => {
                    let alt = rsq_midpoint(f32::from_bits(typed[0].0 as u32), f32::from_bits(r as u32));
                    float_out(u64::from(alt.to_bits()), dt, v, &typed[..n])
                }
                r if self.reciprocal_ties != 0 && name == "v_rcp_f32" => {
                    let x = f32::from_bits(typed[0].0 as u32);
                    let alt = reciprocal_tie(x, f32::from_bits(r as u32), self.reciprocal_ties);
                    float_out(u64::from(alt.to_bits()), dt, v, &typed[..n])
                }
                // A normal product a host may regroup, off by `regroup`.
                r if regroup && matches!(class(r, dt), 3 | 8) => float_out(r.wrapping_add_signed(self.regroup.0.into()), dt, v, &typed[..n]),
                r if float_dst => float_out(r, dt, v, &typed[..n]),
                r => r,
            };
        }
        if self.probe_nan && matches!(name, "v_log_f32" | "v_cvt_f16_f32") {
            for lane in (0..lanes).filter(|&l| on >> l & 1 != 0) {
                if name == "v_log_f32" {
                    if f32::from_bits(cols[0][lane] as u32) <= 0.0 {
                        w.nonpositive_log |= 1 << lane;
                    }
                } else {
                    out[lane] = probe_half(w.nonpositive_log, lane, out[lane]);
                }
            }
        }
        let (reg, hi, wide) = (usize::from(reg) & 0xFF, v.opsel >> 3 & 1 != 0, dwords >= 2 && v.sdwa.is_none() && dt.bits() != 16);
        for lane in (0..lanes).filter(|&l| on >> l & 1 != 0) {
            let (old, r) = (w.v[reg * 64 + lane], out[lane]);
            w.v[reg * 64 + lane] = match &v.sdwa {
                // A 16-bit result as a dword: its high half kept, or zeroed ([`Memory::zeroed`]).
                Some(s) => {
                    let r = if dt.bits() == 16 && s.dst_sel == 6 { r as u32 & 0xFFFF | if self.zeroed { 0 } else { old & 0xFFFF_0000 } } else { r as u32 };
                    sdwa_dst(old, r, s.dst_sel, s.dst_unused)?
                }
                None if dt.bits() == 16 && hi => old & 0xFFFF | (r as u32 & 0xFFFF) << 16,
                None if dt.bits() == 16 => old & 0xFFFF_0000 | r as u32 & 0xFFFF,
                None => r as u32,
            };
            if wide {
                w.set_vgpr(reg + 1, lane, (r >> 32) as u32);
            }
        }
        w.mark(reg, on);
        w.cols = cols;
        Ok(())
    }

    fn lane_access(&self, w: &mut Wave, name: &str, v: &Valu) -> R<()> {
        let lanes = self.lanes;
        let src = |i: usize| v.src.get(i).copied().ok_or_else(|| Stop::Unsupported(format!("{name} operands")));
        let Some(dst) = v.dst else { return unsupported(name) };
        match name {
            "v_readlane_b32" | "v_readfirstlane_b32" => {
                let lane = if name == "v_readlane_b32" {
                    self.scalar(w, &src(1)?, Ty::B32)? as usize & (lanes - 1)
                } else {
                    let e = w.exec(lanes);
                    if e == 0 { 0 } else { e.trailing_zeros() as usize }
                };
                let input = src(0)?;
                if self.separate_lane_writes && name == "v_readlane_b32"
                    && let Operand::Vector { reg, .. } = input
                    && let Some(&(_, _, value)) = w.lane_writes.iter()
                        .find(|&&(r, l, _)| r == usize::from(reg) && l == lane)
                {
                    return self.set_scalar(w, &dst, u64::from(value));
                }
                let x = self.vsrc(w, &input, lane, Ty::B32)?;
                self.set_scalar(w, &dst, x & 0xFFFF_FFFF)
            }
            _ => {
                let x = self.scalar(w, &src(0)?, Ty::B32)? as u32;
                let lane = self.scalar(w, &src(1)?, Ty::B32)? as usize & (lanes - 1);
                let Operand::Vector { reg, .. } = dst else { return unsupported(name) };
                if self.separate_lane_writes && w.exec(lanes) & (1 << lane) == 0 {
                    w.lane_writes.retain(|&(r, l, _)| r != usize::from(reg) || l != lane);
                    w.lane_writes.push((usize::from(reg), lane, x));
                } else {
                    w.set_vgpr(usize::from(reg), lane, x);
                }
                Ok(())
            }
        }
    }

    fn vmove(&self, w: &mut Wave, name: &str, v: &Valu) -> R<()> {
        if v.sdwa.is_some() || v.dpp.is_some() || v.abs != 0 || v.neg != 0 || v.clamp || v.omod != 0 {
            return unsupported(format!("{name} with modifiers"));
        }
        let (Some(Operand::Vector { reg: d, .. }), Some(s)) = (v.dst, v.src.first().copied()) else {
            return unsupported(name);
        };
        // The register's number plus M0, in 32 bits (`addr += M0.u`): an M0 of -1 the one below.
        let m0 = w.s[M0];
        let at = |reg: u8, by: u32| u32::from(reg).wrapping_add(by) as usize;
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let (dst, src_reg) = match name {
            "v_movrels_b32" => (at(d, 0), None),
            "v_movreld_b32" => (at(d, m0), None),
            "v_movrelsd_b32" => (at(d, m0), Some(m0)),
            _ => (at(d, 0), Some(0)),
        };
        let src_reg = match (name, s) {
            ("v_movrels_b32", Operand::Vector { reg, .. }) => Some(at(reg, m0)),
            (_, Operand::Vector { reg, .. }) => src_reg.map(|k| at(reg, k)).or(Some(usize::from(reg))),
            ("v_movreld_b32", _) => None,
            _ => return unsupported(format!("{name} of a scalar")),
        };
        if dst > 255 || src_reg.is_some_and(|r| r > 255) {
            return unsupported(format!("{name} past v255"));
        }
        for lane in 0..lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let x = match src_reg {
                Some(r) => w.vgpr(r, lane),
                None => self.vsrc(w, &s, lane, Ty::B32)? as u32,
            };
            if name == "v_swap_b32" {
                let old = w.vgpr(dst, lane);
                w.set_vgpr(src_reg.unwrap_or(0), lane, old);
            }
            w.set_vgpr(dst, lane, x);
        }
        Ok(())
    }

    fn permlane(&self, w: &mut Wave, name: &str, v: &Valu, mem: &mut Mem) -> R<()> {
        let (Some(Operand::Vector { reg: d, .. }), [s0, s1, s2]) = (v.dst, v.src.as_slice()) else {
            return unsupported(name);
        };
        // op_sel[3] (the destination's half) means nothing for a 32-bit
        // result; the console compiler sets it.
        if v.abs != 0 || v.neg != 0 || v.clamp || v.opsel >> 2 & 1 != 0 {
            return unsupported(format!("{name} with modifiers"));
        }
        let (fi, bound_ctrl) = (v.opsel & 1 != 0, v.opsel & 2 != 0);
        let sel = self.scalar(w, s1, Ty::B32)? & 0xFFFF_FFFF | self.scalar(w, s2, Ty::B32)? << 32;
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let mut writes = Vec::with_capacity(lanes);
        let mut own = None;
        for lane in 0..lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let (row, i) = (lane / 16, lane % 16);
            let k = (sel >> (4 * i) & 0xF) as usize;
            let from = if name == "v_permlanex16_b32" { (row ^ 1) * 16 + k } else { row * 16 + k };
            if exec >> from & 1 == 1 {
                writes.push((lane, self.vsrc(w, s0, from, Ty::B32)? as u32));
            } else if fi {
                let from = if *own.get_or_insert_with(|| mem.inner.alone()) { lane } else { from };
                writes.push((lane, self.vsrc(w, s0, from, Ty::B32)? as u32));
            } else if bound_ctrl {
                writes.push((lane, 0));
            }
        }
        for (lane, x) in writes {
            w.set_vgpr(usize::from(d), lane, x);
        }
        Ok(())
    }

    fn vop3p(&self, w: &mut Wave, name: &str, v: &Valu, pc: usize) -> R<()> {
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let Some(Operand::Vector { reg, .. }) = v.dst else { return unsupported(name) };
        let reg = usize::from(reg);
        let n = v.src.len();
        let mut writes = Vec::with_capacity(lanes);
        // Source `i` as `t` in `lane`: one not a VGPR read once, for every lane alike.
        let uniform: [std::cell::OnceCell<R<u64>>; 3] = Default::default();
        let read = |i: usize, lane: usize, t: Ty| match v.src[i] {
            Operand::Vector { .. } => self.vsrc(w, &v.src[i], lane, t),
            o => uniform[i].get_or_init(|| self.scalar(w, &o, t)).clone(),
        };
        if let Some(kind) = name.strip_prefix("v_fma_mix") {
            let split = self.unfused || self.split_sites.contains(&pc);
            if v.opsel >> 3 != 0 {
                return unsupported(format!("{name} with op_sel[3]"));
            }
            for lane in 0..lanes {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                let mut a = [0f64; 3];
                let mut typed = [(0u64, Ty::F32); 3];
                for i in 0..3 {
                    let half = v.opsel_hi >> i & 1 != 0;
                    let (t, sign) = if half { (Ty::F16, 0x8000) } else { (Ty::F32, 0x8000_0000) };
                    let raw = read(i, lane, t)? as u32;
                    let mut b = if half { raw >> (16 * u32::from(v.opsel >> i & 1)) & 0xFFFF } else { flush32(f32::from_bits(raw)).to_bits() };
                    if v.neg_hi >> i & 1 != 0 {
                        b &= !sign;
                    }
                    if v.neg >> i & 1 != 0 {
                        b ^= sign;
                    }
                    a[i] = if half { f16_to_f64(b as u16) } else { f64::from(f32::from_bits(b)) };
                    typed[i] = (u64::from(b), t);
                }
                // The host's f32 multiply-add (its `FMad`, which it may not fuse).
                let f32_mad = if split { (a[0] as f32 * a[1] as f32) + a[2] as f32 } else { (a[0] as f32).mul_add(a[1] as f32, a[2] as f32) };
                let r = if kind == "_f32" {
                    float_out(u64::from(f32_mad.to_bits()), Ty::F32, v, &typed)
                } else {
                    // Narrowed or unfused: that f32, toward zero or to nearest.
                    let h = if NARROWED.get() || split {
                        f16_narrowed(f64::from(f32_mad))
                    } else {
                        fma_f16(a[0], a[1], a[2])
                    };
                    // A NaN as the f32 one, narrowed: the sources are taken to f32 first.
                    let h = float_out(u64::from(h), Ty::F16, v, &[(nan_as(nan_result(Ty::F32, &typed), Ty::F32, Ty::F16), Ty::F16)]);
                    let h = if self.probe_nan { probe_half(w.nonpositive_log, lane, h) } else { h };
                    let old = w.vgpr(reg, lane);
                    u64::from(if kind == "lo_f16" { old & 0xFFFF_0000 | h as u32 } else { old & 0xFFFF | (h as u32) << 16 })
                };
                writes.push((lane, r as u32));
            }
        } else if let Some(op) = name.strip_prefix("v_pk_") {
            let float = op.ends_with("_f16");
            let ty = if float { Ty::F16 } else { Ty::B16 };
            if !float && (v.neg != 0 || v.neg_hi != 0) {
                return unsupported(format!("{name} with neg"));
            }
            for lane in 0..lanes {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                let mut raw = [0u32; 3];
                for i in 0..n {
                    raw[i] = read(i, lane, ty)? as u32;
                }
                let mut out = 0u32;
                for h in 0..2 {
                    let (sel, neg) = if h == 0 { (v.opsel, v.neg) } else { (v.opsel_hi, v.neg_hi) };
                    let mut x = [0u64; 3];
                    for i in 0..n {
                        x[i] = u64::from(raw[i] >> (16 * u32::from(sel >> i & 1)) & 0xFFFF) ^ if neg >> i & 1 != 0 { 0x8000 } else { 0 };
                    }
                    let r = packed_half(op, float, x, v.clamp)?;
                    let typed: Vec<(u64, Ty)> = x[..n].iter().map(|&b| (b, ty)).collect();
                    let r = if float { float_out(r, Ty::F16, v, &typed) } else { r };
                    out |= (r as u32 & 0xFFFF) << (16 * h);
                }
                writes.push((lane, out));
            }
        } else {
            return unsupported(name);
        }
        for (lane, x) in writes {
            w.set_vgpr(reg, lane, x);
        }
        Ok(())
    }
}

/// One half of a packed 16-bit opcode `v_pk_<op>` (`op` with its type, `add_u16`).
fn packed_half(op: &str, float: bool, x: [u64; 3], clamp: bool) -> R<u64> {
    if float {
        let [a, b, c] = x.map(|h| f16_to_f64(h as u16));
        return Ok(u64::from(match op {
            "add_f16" => f16_from_f64(a + b),
            "mul_f16" => f16_from_f64(a * b),
            "fma_f16" => fma_f16(a, b, c),
            "min_f16" => f16_from_f64(min64(a, b)),
            "max_f16" => f16_from_f64(max64(a, b)),
            _ => return unsupported(format!("v_pk_{op}")),
        }));
    }
    let [a, b, c] = x;
    let (ua, ub, uc) = (a as u16, b as u16, c as u16);
    let (ia, ib) = (ua as i16, ub as i16);
    if clamp && !matches!(op, "add_u16" | "sub_u16" | "add_i16" | "sub_i16") {
        return unsupported(format!("v_pk_{op} with clamp"));
    }
    let sat_u = |r: i64| if clamp { r.clamp(0, 0xFFFF) as u16 } else { r as u16 };
    let sat_i = |r: i64| if clamp { r.clamp(-0x8000, 0x7FFF) as u16 } else { r as u16 };
    Ok(u64::from(match op {
        "add_u16" => sat_u(i64::from(ua) + i64::from(ub)),
        "sub_u16" => sat_u(i64::from(ua) - i64::from(ub)),
        "add_i16" => sat_i(i64::from(ia) + i64::from(ib)),
        "sub_i16" => sat_i(i64::from(ia) - i64::from(ib)),
        "mul_lo_u16" => ua.wrapping_mul(ub),
        "mad_u16" | "mad_i16" => ua.wrapping_mul(ub).wrapping_add(uc),
        "lshlrev_b16" => ub << (ua & 15),
        "lshrrev_b16" => ub >> (ua & 15),
        "ashrrev_i16" => (ib >> (ua & 15)) as u16,
        "max_u16" => ua.max(ub),
        "min_u16" => ua.min(ub),
        "max_i16" => ia.max(ib) as u16,
        "min_i16" => ia.min(ib) as u16,
        _ => return unsupported(format!("v_pk_{op}")),
    }))
}

/// A float result after the output modifier, clamp, f32 denormal flush and
/// NaN choice.
fn float_out(r: u64, ty: Ty, v: &Valu, srcs: &[(u64, Ty)]) -> u64 {
    if is_nan(r, ty) {
        let nan = nan_result(ty, srcs);
        return if v.clamp { 0 } else { nan };
    }
    match ty {
        Ty::F32 => {
            let mut x = f32::from_bits(r as u32);
            x *= match v.omod {
                1 => 2.0,
                2 => 4.0,
                3 => 0.5,
                _ => 1.0,
            };
            if v.clamp {
                x = if x > 1.0 { 1.0 } else if x > 0.0 { x } else { 0.0 };
            }
            u64::from(flush32(x).to_bits())
        }
        Ty::F16 if v.clamp => {
            let x = f16_to_f64(r as u16);
            if x > 1.0 {
                0x3C00
            } else if x > 0.0 {
                r
            } else {
                0
            }
        }
        Ty::F64 if v.clamp => {
            let x = f64::from_bits(r);
            if x > 1.0 {
                1f64.to_bits()
            } else if x > 0.0 {
                r
            } else {
                0
            }
        }
        _ => r,
    }
}

/// One lane's sources of a VALU opcode ([`alu`]): modifiers applied, 16-bit values in the low
/// bits, the lane-mask source of `v_cndmask_b32` and the carry-ins as the lane's bit; with the
/// instruction's clamp and its first source's type (for compares and classes).
struct Lane {
    x: u64,
    y: u64,
    z: u64,
    lane: usize,
    clamp: bool,
    t: Ty,
}

impl Lane {
    fn x32(&self) -> u32 { self.x as u32 }
    fn y32(&self) -> u32 { self.y as u32 }
    fn z32(&self) -> u32 { self.z as u32 }
    fn fx(&self) -> f32 { f32::from_bits(self.x as u32) }
    fn fy(&self) -> f32 { f32::from_bits(self.y as u32) }
    fn fz(&self) -> f32 { f32::from_bits(self.z as u32) }
    fn dx(&self) -> f64 { f64::from_bits(self.x) }
    fn dy(&self) -> f64 { f64::from_bits(self.y) }
    fn hx(&self) -> f64 { f16_to_f64(self.x as u16) }
    fn hy(&self) -> f64 { f16_to_f64(self.y as u16) }
    fn hz(&self) -> f64 { f16_to_f64(self.z as u16) }

    /// `r`, with clamp saturated to `[lo, hi]`.
    fn sat(&self, r: i64, lo: i64, hi: i64) -> i64 { if self.clamp { r.clamp(lo, hi) } else { r } }

    fn carry(&self, r: i64, c: bool) -> R<Out> {
        Ok(Out::Carry(u64::from(self.sat(r, 0, u32::MAX.into()) as u32), c))
    }
}

/// What a VALU opcode gives in each lane of a mask, in order, of the lanes' sources (a column
/// each), with the instruction's clamp and first source's type ([`alu`]), or the first lane's
/// failure.
type Alu = Box<dyn Fn(&[[u64; 64]], u64, bool, Ty, &mut [u64; 64], &mut u64) -> R<()>>;

/// The [`Alu`] of lane function `op`: each lane's value, and its compare's or carry's bit.
fn each(op: impl Fn(&Lane) -> R<Out> + 'static) -> Alu {
    Box::new(move |cols, mut on, clamp, t, out, bits| {
        while on != 0 {
            let lane = on.trailing_zeros() as usize;
            match op(&Lane { x: cols[0][lane], y: cols[1][lane], z: cols[2][lane], lane, clamp, t })? {
                Out::V(r) => out[lane] = r,
                Out::Cmp(b) => *bits |= u64::from(b) << lane,
                Out::Carry(r, c) => (out[lane], *bits) = (r, *bits | u64::from(c) << lane),
            }
            on &= on - 1;
        }
        Ok(())
    })
}

/// The [`Alu`] of VALU opcode `name`, worked out once for every lane, or why the reference
/// does not model it.
fn alu(name: &str) -> R<Alu> {
    fn v(r: u64) -> R<Out> { Ok(Out::V(r)) }
    fn v32(r: u32) -> R<Out> { Ok(Out::V(u64::from(r))) }
    fn f(r: f32) -> R<Out> { Ok(Out::V(u64::from(r.to_bits()))) }
    // Exact f64 values rounded once to f32 or f16.
    fn fr(r: f64) -> R<Out> { Ok(Out::V(u64::from((r as f32).to_bits()))) }
    fn h(r: f64) -> R<Out> { Ok(Out::V(u64::from(f16_from_f64(r)))) }
    fn hn(r: f64) -> R<Out> { Ok(Out::V(u64::from(f16_narrowed(r)))) }
    fn d(r: f64) -> R<Out> { Ok(Out::V(r.to_bits())) }
    fn bfe(x: u32, off: u32, width: u32, signed: bool) -> u32 {
        let (off, width) = (off & 31, width & 31);
        if width == 0 {
            return 0;
        }
        let v = (x >> off) & ((1u64 << width) - 1) as u32;
        if signed && v >> (width - 1) & 1 == 1 { v | !(((1u64 << width) - 1) as u32) } else { v }
    }
    fn i24(x: u32) -> i64 { i64::from(((x << 8) as i32) >> 8) }
    fn u24(x: u32) -> u64 { u64::from(x & 0xFF_FFFF) }
    fn ffbh(x: u32) -> u32 { if x == 0 { u32::MAX } else { x.leading_zeros() } }
    /// A cube coordinate's face id, major axis, sc and tc.
    fn cube(l: &Lane) -> (f32, f32, f32, f32) {
        let (fx, fy, fz) = (l.fx(), l.fy(), l.fz());
        let neg = |a: f32| a < 0.0;
        if fz.abs() >= fx.abs() && fz.abs() >= fy.abs() {
            if neg(fz) { (5.0, fz, -fx, -fy) } else { (4.0, fz, fx, -fy) }
        } else if fy.abs() >= fx.abs() {
            if neg(fy) { (3.0, fy, fx, -fz) } else { (2.0, fy, fx, fz) }
        } else if neg(fx) {
            (1.0, fx, fz, -fy)
        } else {
            (0.0, fx, -fz, -fy)
        }
    }
    if let Some(rest) = name.strip_prefix("v_cmpx_").or(name.strip_prefix("v_cmp_")) {
        let (op, ty) = rest.rsplit_once('_').unwrap_or((rest, ""));
        if op == "class" {
            return Ok(each(|l: &Lane| Ok(Out::Cmp(l.y32() >> class(l.x, l.t) & 1 == 1))));
        }
        // What it gives of a first source less than, equal to, greater than or unordered with the second.
        let order = |o: Option<std::cmp::Ordering>| o.map_or(3, |o| (o as i8 + 1) as usize);
        if ty.starts_with('f') {
            let is = compare_float(op)?;
            return Ok(each(move |l: &Lane| Ok(Out::Cmp(is[order(float_of(l.x, l.t).partial_cmp(&float_of(l.y, l.t)))]))));
        }
        let wide: fn(u64) -> i128 = match ty {
            "i16" => |x| i128::from(x as u16 as i16),
            "u16" => |x| i128::from(x as u16),
            "i32" => |x| i128::from(x as u32 as i32),
            "u32" => |x| i128::from(x as u32),
            "i64" => |x| i128::from(x as i64),
            "u64" => i128::from,
            _ => return unsupported(name),
        };
        if !matches!(op, "f" | "t" | "lt" | "eq" | "le" | "gt" | "ne" | "ge") {
            return unsupported(name);
        }
        let is = [compare_int(op, 0, 1), compare_int(op, 0, 0), compare_int(op, 1, 0), false];
        return Ok(each(move |l: &Lane| Ok(Out::Cmp(is[order(Some(wide(l.x).cmp(&wide(l.y))))]))));
    }
    Ok(match name {
        "v_mov_b32" => each(|l| v32(l.x32())),
        "v_cndmask_b32" => each(|l| v32(if l.z & 1 == 1 { l.y32() } else { l.x32() })),
        // f32
        "v_add_f32" | "v_sub_f32" | "v_subrev_f32" => each(|l| f(l.fx() + l.fy())),
        "v_mul_f32" => each(|l| f(l.fx() * l.fy())),
        "v_mul_legacy_f32" => each(|l| f(if l.fx() == 0.0 || l.fy() == 0.0 { 0.0 } else { l.fx() * l.fy() })),
        "v_fma_f32" | "v_fmac_f32" | "v_fmamk_f32" | "v_fmaak_f32" => each(|l| f(l.fx().mul_add(l.fy(), l.fz()))),
        "v_mad_f32" | "v_mac_f32" | "v_madmk_f32" | "v_madak_f32" => each(|l| f(flush32(l.fx() * l.fy()) + l.fz())),
        "v_fma_legacy_f32" | "v_fmac_legacy_f32" => each(|l| f(if l.fx() == 0.0 || l.fy() == 0.0 { 0.0 + l.fz() } else { l.fx().mul_add(l.fy(), l.fz()) })),
        "unfused" => each(|l| f(l.fx() * l.fy() + l.fz())),
        "unfused legacy" => each(|l| f(if l.fx() == 0.0 || l.fy() == 0.0 { 0.0 + l.fz() } else { l.fx() * l.fy() + l.fz() })),
        "v_min_f32" => each(|l| f(min32(l.fx(), l.fy()))),
        "v_max_f32" => each(|l| f(max32(l.fx(), l.fy()))),
        "v_min3_f32" => each(|l| f(min32(min32(l.fx(), l.fy()), l.fz()))),
        "v_max3_f32" => each(|l| f(max32(max32(l.fx(), l.fy()), l.fz()))),
        "v_med3_f32" => each(|l| fr(med3(f64::from(l.fx()), f64::from(l.fy()), f64::from(l.fz())))),
        "v_rcp_f32" | "v_rcp_iflag_f32" => each(|l| fr(1.0 / f64::from(l.fx()))),
        "v_rsq_f32" => each(|l| fr(1.0 / f64::from(l.fx()).sqrt())),
        "v_sqrt_f32" => each(|l| fr(f64::from(l.fx()).sqrt())),
        "v_exp_f32" => each(|l| fr(f64::from(l.fx()).exp2())),
        "v_log_f32" => each(|l| fr(f64::from(l.fx()).log2())),
        "v_sin_f32" => each(|l| fr((f64::from(l.fx()) * std::f64::consts::TAU).sin())),
        "v_cos_f32" => each(|l| fr((f64::from(l.fx()) * std::f64::consts::TAU).cos())),
        "v_fract_f32" => each(|l| {
            if !l.fx().is_finite() {
                return f(f32::NAN);
            }
            f((l.fx() - l.fx().floor()).min(f32::from_bits(0x3F7F_FFFF)))
        }),
        "v_trunc_f32" => each(|l| f(l.fx().trunc())),
        "v_ceil_f32" => each(|l| f(l.fx().ceil())),
        "v_floor_f32" => each(|l| f(l.fx().floor())),
        "v_rndne_f32" => each(|l| f(l.fx().round_ties_even())),
        "v_frexp_mant_f32" => each(|l| {
            if !l.fx().is_finite() {
                return f(f32::NAN);
            }
            if l.fx() == 0.0 {
                return f(l.fx());
            }
            fr(frexp(f64::from(l.fx())).0)
        }),
        "v_frexp_exp_i32_f32" => each(|l| v32(if !l.fx().is_finite() || l.fx() == 0.0 { 0 } else { frexp(f64::from(l.fx())).1 as u32 })),
        "v_ldexp_f32" => each(|l| fr(ldexp(f64::from(l.fx()), i64::from(l.y32() as i32)))),
        "v_cubeid_f32" => each(|l| f(cube(l).0)),
        "v_cubesc_f32" => each(|l| f(cube(l).2)),
        "v_cubetc_f32" => each(|l| f(cube(l).3)),
        "v_cubema_f32" => each(|l| f(cube(l).1 + cube(l).1)),
        // Conversions
        "v_cvt_f32_i32" => each(|l| f(l.x32() as i32 as f32)),
        "v_cvt_f32_u32" => each(|l| f(l.x32() as f32)),
        "v_cvt_i32_f32" => each(|l| v32(l.fx() as i32 as u32)),
        "v_cvt_u32_f32" => each(|l| v32(l.fx() as u32)),
        "v_cvt_flr_i32_f32" => each(|l| v32(l.fx().floor() as i32 as u32)),
        "v_cvt_rpi_i32_f32" => each(|l| v32((f64::from(l.fx()) + 0.5).floor() as i32 as u32)),
        "v_cvt_f16_f32" => each(|l| hn(f64::from(l.fx()))),
        "v_cvt_f32_f16" => each(|l| fr(l.hx())),
        "v_cvt_f32_ubyte0" => each(|l| f((l.x32() & 0xFF) as f32)),
        "v_cvt_f32_ubyte1" => each(|l| f((l.x32() >> 8 & 0xFF) as f32)),
        "v_cvt_f32_ubyte2" => each(|l| f((l.x32() >> 16 & 0xFF) as f32)),
        "v_cvt_f32_ubyte3" => each(|l| f((l.x32() >> 24) as f32)),
        "v_cvt_off_f32_i4" => each(|l| f(f32::from(((l.x32() as u8) << 4) as i8 >> 4) / 16.0)),
        "v_cvt_f64_f32" => each(|l| d(f64::from(l.fx()))),
        "v_cvt_f32_f64" => each(|l| fr(l.dx())),
        "v_cvt_f64_i32" => each(|l| d(f64::from(l.x32() as i32))),
        "v_cvt_f64_u32" => each(|l| d(f64::from(l.x32()))),
        "v_cvt_i32_f64" => each(|l| v32(l.dx() as i32 as u32)),
        "v_cvt_u32_f64" => each(|l| v32(l.dx() as u32)),
        "v_cvt_f16_u16" => each(|l| hn(f64::from(l.x as u16))),
        "v_cvt_f16_i16" => each(|l| hn(f64::from(l.x as u16 as i16))),
        "v_cvt_u16_f16" => each(|l| v(u64::from(l.hx() as u16))),
        "v_cvt_i16_f16" => each(|l| v(u64::from(l.hx() as i16 as u16))),
        "v_cvt_pkrtz_f16_f32" => each(|l| {
            let rtz = |q: f32| u32::from(f16_round(f64::from(q), 0.0, true));
            v32(rtz(l.fx()) | rtz(l.fy()) << 16)
        }),
        "v_cvt_pk_u8_f32" => each(|l| {
            // Rounded by MODE's FP_ROUND (to nearest even, the only one of f32 results here),
            // as measured on gfx1030 (ROCm rocm-systems#13873), and saturated, 0xFF past 255
            // (Mesa's revert of v_cvt_u32_f32 with an insert as it, !20829); NaN 0, as the
            // conversions to integers take it.
            let shift = 8 * (l.y32() & 3);
            v32(l.z32() & !(0xFF << shift) | (f64::from(l.fx()).round_ties_even().clamp(0.0, 255.0) as u32) << shift)
        }),
        "v_pack_b32_f16" => each(|l| v32(l.x32() & 0xFFFF | (l.y32() & 0xFFFF) << 16)),
        // f16
        "v_add_f16" | "v_sub_f16" | "v_subrev_f16" => each(|l| h(l.hx() + l.hy())),
        "v_mul_f16" => each(|l| h(l.hx() * l.hy())),
        "v_fma_f16" | "v_fmac_f16" | "v_fmamk_f16" | "v_fmaak_f16" => each(|l| v(u64::from(fma_f16(l.hx(), l.hy(), l.hz())))),
        "v_min_f16" => each(|l| h(min64(l.hx(), l.hy()))),
        "v_max_f16" => each(|l| h(max64(l.hx(), l.hy()))),
        "v_min3_f16" => each(|l| h(min64(min64(l.hx(), l.hy()), l.hz()))),
        "v_max3_f16" => each(|l| h(max64(max64(l.hx(), l.hy()), l.hz()))),
        "v_med3_f16" => each(|l| h(med3(l.hx(), l.hy(), l.hz()))),
        "v_rcp_f16" => each(|l| h(1.0 / l.hx())),
        "v_rsq_f16" => each(|l| h(1.0 / l.hx().sqrt())),
        "v_sqrt_f16" => each(|l| h(l.hx().sqrt())),
        "v_exp_f16" => each(|l| h(l.hx().exp2())),
        "v_log_f16" => each(|l| h(l.hx().log2())),
        "v_sin_f16" => each(|l| hn((l.hx() * std::f64::consts::TAU).sin())),
        "v_cos_f16" => each(|l| hn((l.hx() * std::f64::consts::TAU).cos())),
        "v_floor_f16" => each(|l| h(l.hx().floor())),
        "v_ceil_f16" => each(|l| h(l.hx().ceil())),
        "v_trunc_f16" => each(|l| h(l.hx().trunc())),
        "v_rndne_f16" => each(|l| h(l.hx().round_ties_even())),
        "v_ldexp_f16" => each(|l| h(ldexp(l.hx(), i64::from(l.y as u16 as i16)))),
        // f64
        "v_add_f64" => each(|l| d(l.dx() + l.dy())),
        "v_mul_f64" => each(|l| d(l.dx() * l.dy())),
        "v_fma_f64" => each(|l| d(l.dx().mul_add(l.dy(), f64::from_bits(l.z)))),
        "v_min_f64" => each(|l| d(min64(l.dx(), l.dy()))),
        "v_max_f64" => each(|l| d(max64(l.dx(), l.dy()))),
        "v_ldexp_f64" => each(|l| d(ldexp(l.dx(), i64::from(l.y32() as i32)))),
        "v_trunc_f64" => each(|l| d(l.dx().trunc())),
        "v_ceil_f64" => each(|l| d(l.dx().ceil())),
        "v_floor_f64" => each(|l| d(l.dx().floor())),
        "v_rndne_f64" => each(|l| d(l.dx().round_ties_even())),
        "v_sqrt_f64" => each(|l| d(l.dx().sqrt())),
        "v_rcp_f64" => each(|l| d(1.0 / l.dx())),
        "v_rsq_f64" => each(|l| d(1.0 / l.dx().sqrt())),
        // 32-bit integers
        "v_add_nc_u32" => each(|l| v32(l.sat(i64::from(l.x32()) + i64::from(l.y32()), 0, u32::MAX.into()) as u32)),
        "v_sub_nc_u32" => each(|l| v32(l.sat(i64::from(l.x32()) - i64::from(l.y32()), 0, u32::MAX.into()) as u32)),
        "v_subrev_nc_u32" => each(|l| v32(l.sat(i64::from(l.y32()) - i64::from(l.x32()), 0, u32::MAX.into()) as u32)),
        "v_add_nc_i32" => each(|l| v32(l.sat(i64::from(l.x32() as i32) + i64::from(l.y32() as i32), i32::MIN.into(), i32::MAX.into()) as u32)),
        "v_sub_nc_i32" => each(|l| v32(l.sat(i64::from(l.x32() as i32) - i64::from(l.y32() as i32), i32::MIN.into(), i32::MAX.into()) as u32)),
        "v_add_co_u32" => each(|l| {
            let r = i64::from(l.x32()) + i64::from(l.y32());
            l.carry(r, r >> 32 != 0)
        }),
        "v_sub_co_u32" => each(|l| l.carry(i64::from(l.x32()) - i64::from(l.y32()), l.y32() > l.x32())),
        "v_subrev_co_u32" => each(|l| l.carry(i64::from(l.y32()) - i64::from(l.x32()), l.x32() > l.y32())),
        "v_add_co_ci_u32" => each(|l| {
            let r = i64::from(l.x32()) + i64::from(l.y32()) + (l.z & 1) as i64;
            l.carry(r, r >> 32 != 0)
        }),
        "v_sub_co_ci_u32" => each(|l| {
            let r = i64::from(l.x32()) - i64::from(l.y32()) - (l.z & 1) as i64;
            l.carry(r, r < 0)
        }),
        "v_subrev_co_ci_u32" => each(|l| {
            let r = i64::from(l.y32()) - i64::from(l.x32()) - (l.z & 1) as i64;
            l.carry(r, r < 0)
        }),
        "v_mul_lo_u32" | "v_mul_lo_i32" => each(|l| v32(l.x32().wrapping_mul(l.y32()))),
        "v_mul_hi_u32" => each(|l| v32(((u64::from(l.x32()) * u64::from(l.y32())) >> 32) as u32)),
        "v_mul_hi_i32" => each(|l| v32(((i64::from(l.x32() as i32) * i64::from(l.y32() as i32)) >> 32) as u32)),
        "v_mul_u32_u24" => each(|l| v32((u24(l.x32()) * u24(l.y32())) as u32)),
        "v_mul_hi_u32_u24" => each(|l| v32(((u24(l.x32()) * u24(l.y32())) >> 32) as u32)),
        "v_mul_i32_i24" => each(|l| v32((i24(l.x32()) * i24(l.y32())) as u32)),
        "v_mul_hi_i32_i24" => each(|l| v32(((i24(l.x32()) * i24(l.y32())) >> 32) as u32)),
        "v_mad_u32_u24" => each(|l| v32(((u24(l.x32()) * u24(l.y32())) as u32).wrapping_add(l.z32()))),
        "v_mad_i32_i24" => each(|l| v32(((i24(l.x32()) * i24(l.y32())) as u32).wrapping_add(l.z32()))),
        "v_mad_u64_u32" => each(|l| {
            let r = u128::from(l.x32()) * u128::from(l.y32()) + u128::from(l.z);
            Ok(Out::Carry(r as u64, r >> 64 != 0))
        }),
        "v_mad_u32_u16" => each(|l| v32(u32::from(l.x as u16) * u32::from(l.y as u16) + l.z32())),
        "v_mad_i32_i16" => each(|l| v32((i32::from(l.x as u16 as i16) * i32::from(l.y as u16 as i16)).wrapping_add(l.z32() as i32) as u32)),
        "v_and_b32" => each(|l| v32(l.x32() & l.y32())),
        "v_or_b32" => each(|l| v32(l.x32() | l.y32())),
        "v_xor_b32" => each(|l| v32(l.x32() ^ l.y32())),
        "v_xnor_b32" => each(|l| v32(!(l.x32() ^ l.y32()))),
        "v_not_b32" => each(|l| v32(!l.x32())),
        "v_lshlrev_b32" => each(|l| v32(l.y32() << (l.x32() & 31))),
        "v_lshrrev_b32" => each(|l| v32(l.y32() >> (l.x32() & 31))),
        "v_ashrrev_i32" => each(|l| v32(((l.y32() as i32) >> (l.x32() & 31)) as u32)),
        "v_lshlrev_b64" => each(|l| v(l.y << (l.x32() & 63))),
        "v_lshrrev_b64" => each(|l| v(l.y >> (l.x32() & 63))),
        "v_ashrrev_i64" => each(|l| v(((l.y as i64) >> (l.x32() & 63)) as u64)),
        "v_min_i32" => each(|l| v32((l.x32() as i32).min(l.y32() as i32) as u32)),
        "v_max_i32" => each(|l| v32((l.x32() as i32).max(l.y32() as i32) as u32)),
        "v_min_u32" => each(|l| v32(l.x32().min(l.y32()))),
        "v_max_u32" => each(|l| v32(l.x32().max(l.y32()))),
        "v_min3_i32" => each(|l| v32((l.x32() as i32).min(l.y32() as i32).min(l.z32() as i32) as u32)),
        "v_max3_i32" => each(|l| v32((l.x32() as i32).max(l.y32() as i32).max(l.z32() as i32) as u32)),
        "v_min3_u32" => each(|l| v32(l.x32().min(l.y32()).min(l.z32()))),
        "v_max3_u32" => each(|l| v32(l.x32().max(l.y32()).max(l.z32()))),
        "v_med3_i32" => each(|l| {
            let mut s = [l.x32() as i32, l.y32() as i32, l.z32() as i32];
            s.sort_unstable();
            v32(s[1] as u32)
        }),
        "v_med3_u32" => each(|l| {
            let mut s = [l.x32(), l.y32(), l.z32()];
            s.sort_unstable();
            v32(s[1])
        }),
        "v_bfe_u32" => each(|l| v32(bfe(l.x32(), l.y32(), l.z32(), false))),
        "v_bfe_i32" => each(|l| v32(bfe(l.x32(), l.y32(), l.z32(), true))),
        "v_bfi_b32" => each(|l| v32(l.x32() & l.y32() | !l.x32() & l.z32())),
        "v_bfm_b32" => each(|l| v32((1u32 << (l.x32() & 31)).wrapping_sub(1) << (l.y32() & 31))),
        "v_alignbit_b32" => each(|l| v32(((u64::from(l.x32()) << 32 | u64::from(l.y32())) >> (l.z32() & 31)) as u32)),
        "v_alignbyte_b32" => each(|l| v32(((u64::from(l.x32()) << 32 | u64::from(l.y32())) >> (8 * (l.z32() & 3))) as u32)),
        "v_perm_b32" => each(|l| {
            let bytes = (u64::from(l.x32()) << 32 | u64::from(l.y32())).to_le_bytes();
            let mut r = 0u32;
            for k in 0..4 {
                let sel = l.z32() >> (8 * k) & 0xFF;
                let byte = match sel {
                    0..=7 => u32::from(bytes[sel as usize]),
                    8 => u32::from(bytes[1] >> 7) * 0xFF,
                    9 => u32::from(bytes[3] >> 7) * 0xFF,
                    10 => u32::from(bytes[5] >> 7) * 0xFF,
                    11 => u32::from(bytes[7] >> 7) * 0xFF,
                    12 => 0,
                    _ => 0xFF,
                };
                r |= byte << (8 * k);
            }
            v32(r)
        }),
        "v_lshl_add_u32" => each(|l| v32((l.x32() << (l.y32() & 31)).wrapping_add(l.z32()))),
        "v_add_lshl_u32" => each(|l| v32(l.x32().wrapping_add(l.y32()) << (l.z32() & 31))),
        "v_lshl_or_b32" => each(|l| v32(l.x32() << (l.y32() & 31) | l.z32())),
        "v_and_or_b32" => each(|l| v32(l.x32() & l.y32() | l.z32())),
        "v_or3_b32" => each(|l| v32(l.x32() | l.y32() | l.z32())),
        "v_xor3_b32" => each(|l| v32(l.x32() ^ l.y32() ^ l.z32())),
        "v_add3_u32" => each(|l| v32(l.x32().wrapping_add(l.y32()).wrapping_add(l.z32()))),
        "v_xad_u32" => each(|l| v32((l.x32() ^ l.y32()).wrapping_add(l.z32()))),
        "v_bcnt_u32_b32" => each(|l| v32(l.x32().count_ones().wrapping_add(l.y32()))),
        // The lanes below this one, of the low and the high 32.
        "v_mbcnt_lo_u32_b32" => each(|l| v32((l.x32() & ((1u64 << l.lane) - 1) as u32).count_ones().wrapping_add(l.y32()))),
        "v_mbcnt_hi_u32_b32" => each(|l| v32((l.x32() & (((1u64 << l.lane) - 1) >> 32) as u32).count_ones().wrapping_add(l.y32()))),
        "v_bfrev_b32" => each(|l| v32(l.x32().reverse_bits())),
        "v_ffbh_u32" => each(|l| v32(ffbh(l.x32()))),
        "v_ffbl_b32" => each(|l| v32(if l.x32() == 0 { u32::MAX } else { l.x32().trailing_zeros() })),
        "v_ffbh_i32" => each(|l| v32(ffbh(l.x32() ^ ((l.x32() as i32 >> 31) as u32)))),
        // 16-bit integers
        "v_add_nc_u16" => each(|l| v(l.sat(i64::from(l.x as u16) + i64::from(l.y as u16), 0, 0xFFFF) as u16 as u64)),
        "v_sub_nc_u16" => each(|l| v(l.sat(i64::from(l.x as u16) - i64::from(l.y as u16), 0, 0xFFFF) as u16 as u64)),
        "v_add_nc_i16" => each(|l| v(l.sat(i64::from(l.x as u16 as i16) + i64::from(l.y as u16 as i16), -0x8000, 0x7FFF) as u16 as u64)),
        "v_sub_nc_i16" => each(|l| v(l.sat(i64::from(l.x as u16 as i16) - i64::from(l.y as u16 as i16), -0x8000, 0x7FFF) as u16 as u64)),
        "v_mul_lo_u16" => each(|l| v(u64::from((l.x as u16).wrapping_mul(l.y as u16)))),
        "v_mad_u16" | "v_mad_i16" => each(|l| v(u64::from((l.x as u16).wrapping_mul(l.y as u16).wrapping_add(l.z as u16)))),
        "v_lshlrev_b16" => each(|l| v(u64::from((l.y as u16) << (l.x & 15)))),
        "v_lshrrev_b16" => each(|l| v(u64::from((l.y as u16) >> (l.x & 15)))),
        "v_ashrrev_i16" => each(|l| v(u64::from(((l.y as u16 as i16) >> (l.x & 15)) as u16))),
        "v_max_u16" => each(|l| v(u64::from((l.x as u16).max(l.y as u16)))),
        "v_min_u16" => each(|l| v(u64::from((l.x as u16).min(l.y as u16)))),
        "v_max_i16" => each(|l| v(u64::from((l.x as u16 as i16).max(l.y as u16 as i16) as u16))),
        "v_min_i16" => each(|l| v(u64::from((l.x as u16 as i16).min(l.y as u16 as i16) as u16))),
        _ => return unsupported(name),
    })
}

// ---------------------------------------------------------------------------
// Memory: LDS, buffers, global

fn lds_read(lds: &[u8], addr: u32, n: usize) -> u64 {
    let a = addr as usize;
    match lds.get(a..a + n) {
        Some(b) => b.iter().rev().fold(0, |acc, &x| acc << 8 | u64::from(x)),
        None => 0,
    }
}

fn lds_write(lds: &mut [u8], addr: u32, n: usize, value: u64) {
    let a = addr as usize;
    if let Some(b) = lds.get_mut(a..a + n) {
        b.copy_from_slice(&value.to_le_bytes()[..n]);
    }
}

/// An atomic read-modify-write: the new value of `old`.
fn atomic(op: &str, old: u64, data: u64, cmp: u64, wide: bool) -> R<u64> {
    let m = if wide { u64::MAX } else { 0xFFFF_FFFF };
    let (o, d) = (old & m, data & m);
    let s = |x: u64| if wide { x as i64 } else { i64::from(x as u32 as i32) };
    let fl = |x: u64| if wide { f64::from_bits(x) } else { f64::from(f32::from_bits(x as u32)) };
    let back = |x: f64| if wide { x.to_bits() } else { u64::from((x as f32).to_bits()) };
    Ok(match op {
        "swap" | "wrxchg" => d,
        "cmpswap" => {
            if o == cmp & m {
                d
            } else {
                o
            }
        }
        "add" => o.wrapping_add(d) & m,
        "sub" => o.wrapping_sub(d) & m,
        "rsub" => d.wrapping_sub(o) & m,
        "csub" => o.saturating_sub(d),
        "smin" | "min_i32" | "min_i64" => (s(o).min(s(d)) as u64) & m,
        "smax" | "max_i32" | "max_i64" => (s(o).max(s(d)) as u64) & m,
        "umin" | "min_u32" | "min_u64" => o.min(d),
        "umax" | "max_u32" | "max_u64" => o.max(d),
        "and" => o & d,
        "or" => o | d,
        "xor" => o ^ d,
        "inc" => {
            if o >= d {
                0
            } else {
                o + 1
            }
        }
        "dec" => {
            if o == 0 || o > d {
                d
            } else {
                o - 1
            }
        }
        "mskor" => o & !d | cmp & m,
        "fcmpswap" | "cmpst_f" => {
            if fl(o) == fl(cmp & m) {
                d
            } else {
                o
            }
        }
        "fmin" | "min_f" => back(min64(fl(o), fl(d))),
        "fmax" | "max_f" => back(max64(fl(o), fl(d))),
        "add_f" => back(fl(o) + fl(d)),
        _ => return unsupported(format!("atomic {op}")),
    })
}

impl Machine {
    fn vreg(op: &Option<Operand>) -> R<(usize, usize)> {
        match op {
            Some(Operand::Vector { reg, dwords }) => Ok((usize::from(*reg), usize::from(*dwords))),
            _ => unsupported(format!("{op:?} as VGPRs")),
        }
    }

    fn ds(&self, w: &mut Wave, name: &str, f: &Fields, lds: &mut [u8]) -> R<()> {
        let Fields::Ds { dst, addr, data, offset0, offset1, gds } = f else { unreachable!() };
        if *gds {
            return unsupported(format!("{name} gds"));
        }
        if name == "ds_nop" {
            return Ok(());
        }
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let off16 = u32::from(*offset0) | u32::from(*offset1) << 8;
        if matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32") {
            return self.ds_cross(w, name, f);
        }
        let Some(Operand::Vector { reg: a, .. }) = addr else { return unsupported(name) };
        let a = usize::from(*a);
        let d = |i: usize| match data.get(i) {
            Some(Operand::Vector { reg, .. }) => Ok(usize::from(*reg)),
            _ => unsupported(format!("{name} without data {i}")),
        };
        let aligned = |at: u32, n: u32| at.is_multiple_of(n.min(4));
        let body = name.strip_prefix("ds_").unwrap_or(name);
        for lane in 0..lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let base = w.vgpr(a, lane);
            if let Some(ty) = body.strip_prefix("read2").or(body.strip_prefix("write2")) {
                let (st64, ty) = match ty.strip_prefix("st64") {
                    Some(t) => (true, t),
                    None => (false, ty),
                };
                let size: u32 = match ty {
                    "_b32" => 4,
                    "_b64" => 8,
                    _ => return unsupported(name),
                };
                let scale = size * if st64 { 64 } else { 1 };
                let at = [base.wrapping_add(u32::from(*offset0) * scale), base.wrapping_add(u32::from(*offset1) * scale)];
                if !at.iter().all(|&x| aligned(x, size)) {
                    return unsupported(format!("{name} at a misaligned address"));
                }
                let dw = (size / 4) as usize;
                if body.starts_with("read2") {
                    let (dreg, _) = Self::vreg(dst)?;
                    for (k, &x) in at.iter().enumerate() {
                        for j in 0..dw {
                            let v = lds_read(lds, x.wrapping_add(4 * j as u32), 4) as u32;
                            w.set_vgpr(dreg + k * dw + j, lane, v);
                        }
                    }
                } else {
                    for (k, &x) in at.iter().enumerate() {
                        let r = d(k)?;
                        for j in 0..dw {
                            lds_write(lds, x.wrapping_add(4 * j as u32), 4, u64::from(w.vgpr(r + j, lane)));
                        }
                    }
                }
                continue;
            }
            let at = base.wrapping_add(off16);
            if let Some(ty) = body.strip_prefix("read_") {
                let (dreg, _) = Self::vreg(dst)?;
                let (size, signed, d16) = match ty {
                    "b32" => (4, false, None),
                    "b64" => (8, false, None),
                    "b96" => (12, false, None),
                    "b128" => (16, false, None),
                    "u8" => (1, false, None),
                    "i8" => (1, true, None),
                    "u16" => (2, false, None),
                    "i16" => (2, true, None),
                    "u8_d16" => (1, false, Some(false)),
                    "u8_d16_hi" => (1, false, Some(true)),
                    "i8_d16" => (1, true, Some(false)),
                    "i8_d16_hi" => (1, true, Some(true)),
                    "u16_d16" => (2, false, Some(false)),
                    "u16_d16_hi" => (2, false, Some(true)),
                    _ => return unsupported(name),
                };
                if !aligned(at, size) {
                    return unsupported(format!("{name} at a misaligned address"));
                }
                if size >= 4 {
                    for j in 0..size as usize / 4 {
                        w.set_vgpr(dreg + j, lane, lds_read(lds, at.wrapping_add(4 * j as u32), 4) as u32);
                    }
                    continue;
                }
                let raw = lds_read(lds, at, size as usize) as u32;
                let bits = 8 * size;
                let v = if signed && raw >> (bits - 1) & 1 == 1 { raw | !0 << bits } else { raw };
                let old = w.vgpr(dreg, lane);
                w.set_vgpr(dreg, lane, match d16 {
                    None => v,
                    Some(false) => old & 0xFFFF_0000 | v & 0xFFFF,
                    Some(true) => old & 0xFFFF | v << 16,
                });
                continue;
            }
            if let Some(ty) = body.strip_prefix("write_") {
                let r = d(0)?;
                let (size, shift) = match ty {
                    "b8" => (1, 0),
                    "b16" => (2, 0),
                    "b32" => (4, 0),
                    "b64" => (8, 0),
                    "b96" => (12, 0),
                    "b128" => (16, 0),
                    "b8_d16_hi" => (1, 16),
                    "b16_d16_hi" => (2, 16),
                    _ => return unsupported(name),
                };
                if !aligned(at, size) {
                    return unsupported(format!("{name} at a misaligned address"));
                }
                if size >= 4 {
                    for j in 0..size as usize / 4 {
                        lds_write(lds, at.wrapping_add(4 * j as u32), 4, u64::from(w.vgpr(r + j, lane)));
                    }
                } else {
                    lds_write(lds, at, size as usize, u64::from(w.vgpr(r, lane) >> shift));
                }
                continue;
            }
            // Atomics: ds_<op>[_rtn]_<type>.
            let (op, ty) = body.rsplit_once('_').unwrap_or((body, ""));
            let (op, rtn) = match op.strip_suffix("_rtn") {
                Some(o) => (o, true),
                None => (op, false),
            };
            let wide = ty.ends_with("64");
            let size = if wide { 8 } else { 4 };
            let op = match (op, ty.as_bytes().first()) {
                ("min" | "max", Some(b'f')) => format!("{op}_f"),
                ("min" | "max", _) => format!("{op}_{ty}"),
                ("cmpst", Some(b'f')) => "cmpst_f".to_owned(),
                ("cmpst", _) => "cmpswap".to_owned(),
                ("add", Some(b'f')) => "add_f".to_owned(),
                ("add" | "sub" | "rsub" | "inc" | "dec" | "and" | "or" | "xor" | "mskor" | "wrxchg", Some(b'u' | b'b' | b'i')) => op.to_owned(),
                _ => return unsupported(name),
            };
            if !aligned(at, size) {
                return unsupported(format!("{name} at a misaligned address"));
            }
            let read = |r: usize| -> u64 {
                let lo = u64::from(w.vgpr(r, lane));
                if wide { lo | u64::from(w.vgpr(r + 1, lane)) << 32 } else { lo }
            };
            let data0 = read(d(0)?);
            let data1 = if data.len() > 1 { read(d(1)?) } else { 0 };
            let old = lds_read(lds, at, size as usize);
            // ds_cmpst: DATA is the compare value, DATA2 the new one.
            let new = match op.as_str() {
                "cmpswap" | "cmpst_f" => atomic(&op, old, data1, data0, wide)?,
                _ => atomic(&op, old, data0, data1, wide)?,
            };
            lds_write(lds, at, size as usize, new);
            if rtn {
                let (dreg, _) = Self::vreg(dst)?;
                w.set_vgpr(dreg, lane, old as u32);
                if wide {
                    w.set_vgpr(dreg + 1, lane, (old >> 32) as u32);
                }
            }
        }
        Ok(())
    }

    fn ds_cross(&self, w: &mut Wave, name: &str, f: &Fields) -> R<()> {
        let Fields::Ds { dst, addr, data, offset0, offset1, .. } = f else { unreachable!() };
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let off16 = u32::from(*offset0) | u32::from(*offset1) << 8;
        let (dreg, _) = Self::vreg(dst)?;
        // ds_swizzle_b32 swizzles its address VGPR.
        let source = if name == "ds_swizzle_b32" { addr.as_ref() } else { data.first() };
        let Some(Operand::Vector { reg: src, .. }) = source else { return unsupported(name) };
        let src = usize::from(*src);
        let value = |w: &Wave, l: usize| if exec >> l & 1 == 1 { w.vgpr(src, l) } else { 0 };
        let mut out = vec![0u32; lanes];
        match name {
            "ds_swizzle_b32" => {
                if off16 >= 0xE000 {
                    return unsupported(format!("ds_swizzle_b32 offset {off16:#x}"));
                }
                for l in 0..lanes {
                    let from = if off16 & 0x8000 != 0 {
                        l & !3 | (off16 >> (2 * (l & 3)) & 3) as usize
                    } else {
                        let (and, or, xor) = (off16 & 0x1F, off16 >> 5 & 0x1F, off16 >> 10 & 0x1F);
                        l & !0x1F | ((((l as u32 & 0x1F) & and) | or) ^ xor) as usize
                    };
                    out[l] = value(w, from);
                }
            }
            _ => {
                let Some(Operand::Vector { reg: a, .. }) = addr else { return unsupported(name) };
                let a = usize::from(*a);
                let target = |w: &Wave, l: usize| (w.vgpr(a, l).wrapping_add(off16) / 4) as usize % 32 + (l & 32);
                for l in 0..lanes {
                    if exec >> l & 1 == 0 {
                        continue;
                    }
                    if name == "ds_bpermute_b32" {
                        out[l] = value(w, target(w, l));
                    } else {
                        out[target(w, l)] = w.vgpr(src, l);
                    }
                }
            }
        }
        for l in 0..lanes {
            if exec >> l & 1 == 1 {
                w.set_vgpr(dreg, l, out[l]);
            }
        }
        Ok(())
    }
}

const BUF_FMT: [&str; 78] = [
    "INVALID", "8_UNORM", "8_SNORM", "8_USCALED", "8_SSCALED", "8_UINT", "8_SINT", "16_UNORM", "16_SNORM",
    "16_USCALED", "16_SSCALED", "16_UINT", "16_SINT", "16_FLOAT", "8_8_UNORM", "8_8_SNORM", "8_8_USCALED",
    "8_8_SSCALED", "8_8_UINT", "8_8_SINT", "32_UINT", "32_SINT", "32_FLOAT", "16_16_UNORM", "16_16_SNORM",
    "16_16_USCALED", "16_16_SSCALED", "16_16_UINT", "16_16_SINT", "16_16_FLOAT", "10_11_11_UNORM",
    "10_11_11_SNORM", "10_11_11_USCALED", "10_11_11_SSCALED", "10_11_11_UINT", "10_11_11_SINT",
    "10_11_11_FLOAT", "11_11_10_UNORM", "11_11_10_SNORM", "11_11_10_USCALED", "11_11_10_SSCALED",
    "11_11_10_UINT", "11_11_10_SINT", "11_11_10_FLOAT", "10_10_10_2_UNORM", "10_10_10_2_SNORM",
    "10_10_10_2_USCALED", "10_10_10_2_SSCALED", "10_10_10_2_UINT", "10_10_10_2_SINT", "2_10_10_10_UNORM",
    "2_10_10_10_SNORM", "2_10_10_10_USCALED", "2_10_10_10_SSCALED", "2_10_10_10_UINT", "2_10_10_10_SINT",
    "8_8_8_8_UNORM", "8_8_8_8_SNORM", "8_8_8_8_USCALED", "8_8_8_8_SSCALED", "8_8_8_8_UINT", "8_8_8_8_SINT",
    "32_32_UINT", "32_32_SINT", "32_32_FLOAT", "16_16_16_16_UNORM", "16_16_16_16_SNORM",
    "16_16_16_16_USCALED", "16_16_16_16_SSCALED", "16_16_16_16_UINT", "16_16_16_16_SINT",
    "16_16_16_16_FLOAT", "32_32_32_UINT", "32_32_32_SINT", "32_32_32_FLOAT", "32_32_32_32_UINT",
    "32_32_32_32_SINT", "32_32_32_32_FLOAT",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Num {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
}

/// A buffer format: channel widths from x (the low bits) up, and the
/// numeric type. AMD names data formats from the most significant channel
/// (`2_10_10_10` is x10 y10 z10 w2, `10_11_11` x11 y11 z10).
struct Format {
    widths: Vec<u32>,
    num: Num,
}

impl Format {
    fn of(code: u8) -> R<Format> {
        let name = match BUF_FMT.get(usize::from(code)) {
            Some(&n) if code != 0 => n,
            _ => return unsupported(format!("buffer format {code}")),
        };
        let (data, num) = name.rsplit_once('_').unwrap_or((name, ""));
        let num = match num {
            "UNORM" => Num::Unorm,
            "SNORM" => Num::Snorm,
            "USCALED" => Num::Uscaled,
            "SSCALED" => Num::Sscaled,
            "UINT" => Num::Uint,
            "SINT" => Num::Sint,
            _ => Num::Float,
        };
        let widths = data.rsplit('_').map(|w| w.parse().unwrap_or(0)).collect();
        Ok(Format { widths, num })
    }

    fn bytes(&self) -> usize {
        (self.widths.iter().sum::<u32>() / 8) as usize
    }

    fn channel(&self, element: u128, c: usize) -> u64 {
        let shift: u32 = self.widths[..c].iter().sum();
        let w = self.widths[c];
        (element >> shift) as u64 & if w == 64 { u64::MAX } else { (1u64 << w) - 1 }
    }

    /// Channel `c` as a 32-bit register value, or (`d16`) a 16-bit one, a float `half` makes.
    fn load(&self, element: u128, c: usize, d16: bool, name: &str, half: fn(f64) -> u16) -> R<u32> {
        let w = self.widths[c];
        let raw = self.channel(element, c);
        let sext = |x: u64| if x >> (w - 1) & 1 == 1 { (x | !0u64 << w) as i64 } else { x as i64 };
        let float = |x: f64| -> u32 { if d16 { u32::from(half(x)) } else { (x as f32).to_bits() } };
        Ok(match self.num {
            Num::Unorm => {
                let d = ((1u64 << w) - 1) as f64;
                float(raw as f64 / d)
            }
            Num::Snorm => {
                let top = ((1u64 << (w - 1)) - 1) as f64;
                float((sext(raw) as f64 / top).max(-1.0))
            }
            Num::Uscaled => float(raw as f64),
            Num::Sscaled => float(sext(raw) as f64),
            Num::Uint if d16 && w > 16 => return unsupported(format!("{name} of a {w}-bit integer")),
            Num::Sint if d16 && w > 16 => return unsupported(format!("{name} of a {w}-bit integer")),
            Num::Uint => raw as u32 & if d16 { 0xFFFF } else { u32::MAX },
            Num::Sint => sext(raw) as u32 & if d16 { 0xFFFF } else { u32::MAX },
            Num::Float => {
                let x = match w {
                    32 => f64::from(f32::from_bits(raw as u32)),
                    16 => f16_to_f64(raw as u16),
                    // Unsigned small floats: 5-bit exponent, 6 or 5 bits of mantissa.
                    11 | 10 => small_float(raw, w),
                    _ => return unsupported(format!("{name}: float channel of {w} bits")),
                };
                if (d16 && w == 16) || (!d16 && w == 32) {
                    raw as u32
                } else {
                    float(x)
                }
            }
        })
    }

    /// The register value `DST_SEL` 1 gives: an integer 1, or 1.0 as an f32
    /// or (`d16`) an f16.
    fn one(&self, d16: bool) -> u32 {
        match (self.num, d16) {
            (Num::Uint | Num::Sint, _) => 1,
            (_, true) => 0x3C00,
            (_, false) => 1f32.to_bits(),
        }
    }

    /// Register values (32-bit, or 16-bit with `d16`) of the channels from x
    /// up as one element.
    fn pack(&self, values: &[u32], d16: bool, name: &str) -> R<u128> {
        let mut element = 0u128;
        let mut shift = 0;
        for (c, &v) in values.iter().enumerate().take(self.widths.len()) {
            element |= u128::from(self.store(v, c, d16, name)?) << shift;
            shift += self.widths[c];
        }
        Ok(element)
    }

    /// A register value (32-bit, or 16-bit with `d16`) as channel `c`'s bits.
    fn store(&self, value: u32, c: usize, d16: bool, name: &str) -> R<u64> {
        let w = self.widths[c];
        let mask = if w == 64 { u64::MAX } else { (1u64 << w) - 1 };
        let x = if d16 { f16_to_f64(value as u16) } else { f64::from(f32::from_bits(value)) };
        Ok(match self.num {
            Num::Unorm => {
                let x = if x.is_nan() { 0.0 } else { x.clamp(0.0, 1.0) };
                (x * mask as f64).round_ties_even() as u64
            }
            Num::Snorm => {
                let top = ((1u64 << (w - 1)) - 1) as f64;
                let x = if x.is_nan() { 0.0 } else { x.clamp(-1.0, 1.0) };
                ((x * top).round_ties_even() as i64 as u64) & mask
            }
            Num::Uint | Num::Sint => u64::from(value) & mask,
            Num::Float if w == 32 => u64::from(if d16 { (x as f32).to_bits() } else { value }),
            Num::Float if w == 16 => u64::from(if d16 { value as u16 } else { f16_from_f64(x) }),
            _ => return unsupported(format!("{name} to {:?} channels of {w} bits", self.num)),
        })
    }
}

/// The component `DST_SEL` `sel` picks: 0, `one`, or channel `sel - 4` of a
/// format of `channels` channels as `channel` loads it.
fn dst_select(name: &str, sel: u8, channels: usize, one: u32, channel: impl FnOnce(usize) -> R<u32>) -> R<u32> {
    match sel {
        0 => Ok(0),
        1 => Ok(one),
        4..=7 if usize::from(sel - 4) < channels => channel(usize::from(sel - 4)),
        _ => unsupported(format!("{name}: dst_sel {sel} of a {channels}-channel format")),
    }
}

/// An unsigned 11-bit (5e6m) or 10-bit (5e5m) float.
fn small_float(raw: u64, w: u32) -> f64 {
    let m_bits = w - 5;
    let (e, m) = ((raw >> m_bits) as i32 & 0x1F, raw & ((1 << m_bits) - 1));
    let scale = (1u64 << m_bits) as f64;
    match e {
        0 => m as f64 / scale * pow2(-14),
        31 if m == 0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1.0 + m as f64 / scale) * pow2(e - 15),
    }
}

/// Refuses a typed access or an atomic of `unit` bytes (2 or more) by an active lane whose
/// address is not a multiple of `min(unit, 4)`: formatted accesses must be aligned to their
/// element whatever `SH_MEM_CONFIG.alignment_mode` says, and an atomic at such an address is
/// not modelled.
fn check_aligned(name: &str, exec: u64, lanes: usize, unit: u64, raw: impl Fn(usize) -> u64) -> R<()> {
    let n = unit.min(4);
    if n < 2 {
        return Ok(());
    }
    match (0..lanes).find(|&l| exec >> l & 1 == 1 && raw(l) & (n - 1) != 0) {
        Some(l) => unsupported(format!("unaligned {name} access ({:#x}, lane {l})", raw(l))),
        None => Ok(()),
    }
}

impl Machine {
    fn buffer(&self, w: &mut Wave, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let Fields::Buffer { data, addr, rsrc, soffset, offset, offen, idxen, format, lds, tfe, cache } = f else {
            unreachable!()
        };
        if matches!(name, "buffer_gl0_inv" | "buffer_gl1_inv") {
            return Ok(());
        }
        if *lds || *tfe {
            return unsupported(format!("{name} with {}", if *lds { "lds" } else { "tfe" }));
        }
        let words: [u32; 4] = self.sgprs(w, rsrc)?.try_into().map_err(|_| Stop::Unsupported(name.into()))?;
        let d = buffer_descriptor(name, words)?;
        if d.swizzle {
            return unsupported(format!("{name} on a swizzled buffer"));
        }
        if d.add_tid {
            return unsupported(format!("{name} with ADD_TID_ENABLE"));
        }
        if d.oob_select == 2 {
            return unsupported(format!("{name} with OOB_SELECT 2"));
        }
        let soff = self.scalar(w, soffset, Ty::B32)? as u32;
        let Operand::Vector { reg: areg, .. } = *addr else { return unsupported(name) };
        let areg = usize::from(areg);
        let lanes = self.lanes;
        let mut place = vec![(0u64, 0u64); lanes];
        for (lane, p) in place.iter_mut().enumerate() {
            let index = if *idxen { w.vgpr(areg, lane) } else { 0 };
            let voff = if *offen { w.vgpr(areg + usize::from(*idxen), lane) } else { 0 };
            *p = (u64::from(index), u64::from(voff.wrapping_add(u32::from(*offset))));
        }
        let stride = u64::from(d.stride);
        let records = u64::from(d.num_records);
        let raw = |lane: usize| {
            let (index, off) = place[lane];
            d.base.wrapping_add(u64::from(soff)).wrapping_add(index * stride + off) & 0xFFFF_FFFF_FFFF
        };
        let locate = |lane: usize, k: u64, size: u64| -> Option<u64> {
            let (index, off) = place[lane];
            let ok = match d.oob_select {
                0 => index < records && off + k + size <= stride,
                1 => index < records,
                _ => index * stride + off + k + size <= records,
            };
            ok.then(|| d.base.wrapping_add(u64::from(soff)).wrapping_add(index * stride + off + k) & 0xFFFF_FFFF_FFFF)
        };
        let op = name.strip_prefix("tbuffer_").or(name.strip_prefix("buffer_")).unwrap_or(name);
        mem.inner.based(Some(d.base));
        let done = if op.contains("format") {
            let code = format.unwrap_or(d.format);
            self.typed(w, name, op, data, code, (format.is_none()).then_some(d.dst_sel), &raw, &locate, mem)
        } else {
            self.untyped(w, name, op, *data, *data, *data, cache.glc, &raw, &locate, mem)
        };
        mem.inner.based(None);
        done
    }

    /// `buffer_load_format_*`, `tbuffer_*`: `dst_sel` the descriptor's
    /// (MUBUF), else the identity on the format's channels (MTBUF).
    #[allow(clippy::too_many_arguments)]
    fn typed(
        &self,
        w: &mut Wave,
        name: &str,
        op: &str,
        data: &Option<Operand>,
        code: u8,
        dst_sel: Option<[u8; 4]>,
        raw: impl Fn(usize) -> u64,
        locate: impl Fn(usize, u64, u64) -> Option<u64>,
        mem: &mut Mem,
    ) -> R<()> {
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        let (reg, _) = Self::vreg(data)?;
        let load = op.starts_with("load");
        let d16 = op.contains("_d16");
        let hi = op.contains("_d16_hi");
        let channels = match op.rsplit('_').next() {
            Some("x") => 1,
            Some("xy") => 2,
            Some("xyz") => 3,
            Some("xyzw") => 4,
            _ => return unsupported(name),
        };
        // Unaligned lanes are refused whether in range or not, so the format
        // is needed if any active lane is unaligned.
        if (0..lanes).any(|l| exec >> l & 1 == 1 && !raw(l).is_multiple_of(4)) {
            check_aligned(name, exec, lanes, Format::of(code)?.bytes() as u64, &raw)?;
        }
        let mut fmt = None;
        for lane in 0..lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            // Only lanes in range need the format.
            if locate(lane, 0, 1).is_none() {
                if load {
                    self.typed_zero(w, reg, lane, channels, d16, hi);
                }
                continue;
            }
            if fmt.is_none() {
                fmt = Some(Format::of(code)?);
            }
            let Some(fmt) = &fmt else { unreachable!() };
            let bytes = fmt.bytes();
            let fc = fmt.widths.len();
            let at = locate(lane, 0, bytes as u64);
            if load {
                let mut values = [0u32; 4];
                if let Some(at) = at {
                    let mut buf = [0u8; 16];
                    mem.loading(w, Some(lane));
                    mem.read(at, &mut buf[..bytes])?;
                    mem.loading(w, None);
                    let element = u128::from_le_bytes(buf);
                    for (k, v) in values.iter_mut().enumerate().take(channels) {
                        let sel = match dst_sel {
                            Some(s) => s[k],
                            None if k < fc => 4 + k as u8,
                            None => 0,
                        };
                        *v = dst_select(name, sel, fc, fmt.one(d16), |c| fmt.load(element, c, d16, name, f16_narrowed))?;
                    }
                }
                self.typed_write(w, reg, lane, &values[..channels], d16, hi);
            } else {
                if channels < fc {
                    return unsupported(format!("{name} of {channels} channels to a {fc}-channel format"));
                }
                let Some(at) = at else { continue };
                let values: Vec<u32> = (0..fc).map(|c| w.component(reg, lane, c, d16, hi)).collect();
                mem.storing(w, Some(lane));
                mem.write(at, &fmt.pack(&values, d16, name)?.to_le_bytes()[..bytes])?;
                mem.storing(w, None);
            }
        }
        Ok(())
    }

    fn typed_zero(&self, w: &mut Wave, reg: usize, lane: usize, channels: usize, d16: bool, hi: bool) {
        self.typed_write(w, reg, lane, &[0; 4][..channels], d16, hi);
    }

    /// Loaded channels into VGPRs: one each, or (d16) two halves each,
    /// keeping the half no channel goes to (the high half with `hi`).
    /// `x` (an f32, or with `half` an f16) [`Memory::nudge`] units in the
    /// last place off at the instruction at `pc` ([`Self::nudge_at`]),
    /// times 2^`by`, where it is a normal float.
    fn nudged(&self, x: u32, half: bool, by: u32, pc: usize) -> u32 {
        let normal = if half { (x >> 10 & 0x1F).wrapping_sub(1) < 0x1E } else { (x >> 23 & 0xFF).wrapping_sub(1) < 0xFE };
        if normal { x.wrapping_add_signed(self.nudge_at(pc) << by) } else { x }
    }

    /// An image load's or sample's `values` ([`Machine::typed_write`]); of an odd count of
    /// D16 ones, the last VGPR's high half kept, or zeroed ([`halved`]).
    fn image_write(&self, w: &mut Wave, reg: usize, lane: usize, values: &[u32], d16: bool) {
        self.typed_write(w, reg, lane, values, d16, false);
        if d16 && values.len() % 2 == 1 && self.zeroed {
            let last = reg + values.len() / 2;
            w.set_vgpr(last, lane, w.vgpr(last, lane) & 0xFFFF);
        }
    }

    fn typed_write(&self, w: &mut Wave, reg: usize, lane: usize, values: &[u32], d16: bool, hi: bool) {
        if !d16 {
            for (k, &v) in values.iter().enumerate() {
                w.set_vgpr(reg + k, lane, v);
            }
            return;
        }
        for (k, &v) in values.iter().enumerate() {
            let r = reg + k / 2;
            let shift = 16 * (k % 2) as u32 + if hi { 16 } else { 0 };
            let old = w.vgpr(r, lane);
            w.set_vgpr(r, lane, old & !(0xFFFF << shift) | (v & 0xFFFF) << shift);
        }
    }

    /// Untyped loads, stores and atomics (`op` without its unit's prefix:
    /// `load_dwordx2`, `store_byte_d16_hi`, `atomic_add`...): `dst` takes
    /// loads and returned values, `src` holds stored and atomic data.
    #[allow(clippy::too_many_arguments)]
    fn untyped(
        &self,
        w: &mut Wave,
        name: &str,
        op: &str,
        dst: Option<Operand>,
        src: Option<Operand>,
        _data: Option<Operand>,
        glc: bool,
        raw: impl Fn(usize) -> u64,
        locate: impl Fn(usize, u64, u64) -> Option<u64>,
        mem: &mut Mem,
    ) -> R<()> {
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        if let Some(ty) = op.strip_prefix("load_") {
            let (reg, _) = Self::vreg(&dst)?;
            let (size, signed, d16): (u64, bool, Option<bool>) = match ty {
                "dword" => (4, false, None),
                "dwordx2" => (8, false, None),
                "dwordx3" => (12, false, None),
                "dwordx4" => (16, false, None),
                "ubyte" => (1, false, None),
                "sbyte" => (1, true, None),
                "ushort" => (2, false, None),
                "sshort" => (2, true, None),
                "ubyte_d16" => (1, false, Some(false)),
                "ubyte_d16_hi" => (1, false, Some(true)),
                "sbyte_d16" => (1, true, Some(false)),
                "sbyte_d16_hi" => (1, true, Some(true)),
                "short_d16" => (2, false, Some(false)),
                "short_d16_hi" => (2, false, Some(true)),
                _ => return unsupported(name),
            };
            for lane in 0..lanes {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                mem.loading(w, Some(lane));
                if size >= 4 {
                    for j in 0..size / 4 {
                        let v = match locate(lane, 4 * j, 4) {
                            Some(at) => mem.read_u32(at)?,
                            None => 0,
                        };
                        w.set_vgpr(reg + j as usize, lane, v);
                    }
                    continue;
                }
                let raw = match locate(lane, 0, size) {
                    Some(at) => {
                        let mut b = [0u8; 4];
                        mem.read(at, &mut b[..size as usize])?;
                        u32::from_le_bytes(b)
                    }
                    None => 0,
                };
                let bits = 8 * size as u32;
                let v = if signed && raw >> (bits - 1) & 1 == 1 { raw | !0 << bits } else { raw };
                let old = w.vgpr(reg, lane);
                w.set_vgpr(reg, lane, match d16 {
                    None => v,
                    Some(false) => old & 0xFFFF_0000 | v & 0xFFFF,
                    Some(true) => old & 0xFFFF | v << 16,
                });
            }
            mem.loading(w, None);
            return Ok(());
        }
        if let Some(ty) = op.strip_prefix("store_") {
            let (reg, _) = Self::vreg(&src)?;
            let (size, shift) = match ty {
                "dword" => (4, 0),
                "dwordx2" => (8, 0),
                "dwordx3" => (12, 0),
                "dwordx4" => (16, 0),
                "byte" => (1, 0),
                "short" => (2, 0),
                "byte_d16_hi" => (1, 16),
                "short_d16_hi" => (2, 16),
                _ => return unsupported(name),
            };
            for lane in 0..lanes {
                if exec >> lane & 1 == 0 {
                    continue;
                }
                mem.storing(w, Some(lane));
                if size >= 4 {
                    for j in 0..size / 4 {
                        if let Some(at) = locate(lane, 4 * j, 4) {
                            mem.write(at, &w.vgpr(reg + j as usize, lane).to_le_bytes())?;
                        }
                    }
                } else if let Some(at) = locate(lane, 0, size) {
                    mem.write(at, &(w.vgpr(reg, lane) >> shift).to_le_bytes()[..size as usize])?;
                }
                mem.storing(w, None);
            }
            return Ok(());
        }
        let Some(rest) = op.strip_prefix("atomic_") else { return unsupported(name) };
        let (aop, wide) = match rest.strip_suffix("_x2") {
            Some(o) => (o, true),
            None => (rest, false),
        };
        if !matches!(
            aop,
            "swap" | "cmpswap" | "add" | "sub" | "csub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor" | "inc"
                | "dec" | "fcmpswap" | "fmin" | "fmax"
        ) {
            return unsupported(name);
        }
        let (sreg, _) = Self::vreg(&src)?;
        let size = if wide { 8 } else { 4 };
        let dw = size / 4;
        check_aligned(name, exec, lanes, size as u64, &raw)?;
        let order = mem.inner.order();
        let first = if lanes == 64 && (order == Order::UpperHalfFirst || order == Order::UpperHalfAt(w.pc)) { 32 } else { 0 };
        for lane in (first..lanes).chain(0..first) {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let read = |r: usize| -> u64 {
                let lo = u64::from(w.vgpr(r, lane));
                if wide { lo | u64::from(w.vgpr(r + 1, lane)) << 32 } else { lo }
            };
            let data = read(sreg);
            let cmp = if aop.contains("cmpswap") { read(sreg + dw) } else { 0 };
            mem.loading(w, Some(lane));
            let old = match locate(lane, 0, size as u64) {
                Some(at) => {
                    let mut b = [0u8; 8];
                    mem.read(at, &mut b[..size])?;
                    let old = u64::from_le_bytes(b);
                    let new = atomic(aop, old, data, cmp, wide)?;
                    mem.write(at, &new.to_le_bytes()[..size])?;
                    old
                }
                None => 0,
            };
            mem.loading(w, None);
            if glc {
                let (dreg, _) = Self::vreg(&dst)?;
                w.set_vgpr(dreg, lane, old as u32);
                if wide {
                    w.set_vgpr(dreg + 1, lane, (old >> 32) as u32);
                }
            }
        }
        Ok(())
    }

    fn flat(&self, w: &mut Wave, inst: &Instruction, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let Fields::Flat { dst, addr, data, saddr, offset, lds, cache } = f else { unreachable!() };
        if *lds {
            return unsupported(format!("{name} with lds"));
        }
        if name.contains("addtid") {
            return unsupported(name);
        }
        let lanes = self.lanes;
        let Some(Operand::Vector { reg: areg, dwords: adw }) = *addr else { return unsupported(name) };
        let areg = usize::from(areg);
        let sbase = match saddr {
            Some(Operand::Scalar { code, .. }) if usize::from(*code) != NULL => Some(self.scalar(w, saddr.as_ref().unwrap_or_else(|| unreachable!()), Ty::B64)?),
            _ => None,
        };
        let _ = inst;
        let mut base = vec![0u64; lanes];
        for (lane, b) in base.iter_mut().enumerate() {
            let lo = u64::from(w.vgpr(areg, lane));
            *b = match sbase {
                Some(s) => s.wrapping_add(lo),
                None if adw >= 2 => lo | u64::from(w.vgpr(areg + 1, lane)) << 32,
                None => return unsupported(format!("{name} with a 32-bit address")),
            }
            .wrapping_add(*offset as i64 as u64);
        }
        let raw = |lane: usize| base[lane];
        let locate = |lane: usize, k: u64, _size: u64| Some(base[lane].wrapping_add(k));
        let op = name.split_once('_').map_or(name, |(_, o)| o);
        self.untyped(w, name, op, *dst, *data, *data, cache.glc, &raw, &locate, mem)
    }
}

#[cfg(test)]
pub mod tests {
    //! Hand-assembled programs (opcodes looked up by name in the decoder's
    //! tables), with expectations computed by hand from the ISA.
    use super::*;
    use shaders::native::{ComputeIo, HwStage};

    pub(crate) const ENDPGM: u32 = 0xBF81_0000;
    const VCC_LO: u32 = 106;
    pub(crate) const EXEC_LO: u32 = 126;
    pub const LIT: u32 = 255;

    pub fn op(enc: Encoding, name: &str) -> u32 {
        (0..1024u16)
            .find(|&o| {
                let i = Instruction { offset: 0, encoding: enc, opcode: o, words: gfx10::Words::from_slice(&[0]) };
                i.name() == Some(name)
            })
            .unwrap_or_else(|| panic!("no {enc:?} {name}")) as u32
    }

    /// Operand codes.
    pub const fn v(n: u32) -> u32 {
        256 + n
    }
    pub const fn k(n: u32) -> u32 {
        128 + n
    }
    const fn neg(n: u32) -> u32 {
        192 + n
    }
    const ONE: u32 = 242;
    const HALF: u32 = 240;

    pub fn sop1(name: &str, dst: u32, src: u32) -> u32 {
        0xBE80_0000 | dst << 16 | op(Encoding::Sop1, name) << 8 | src
    }
    pub(crate) fn sop2(name: &str, dst: u32, a: u32, b: u32) -> u32 {
        0x8000_0000 | op(Encoding::Sop2, name) << 23 | dst << 16 | b << 8 | a
    }
    fn sopk(name: &str, dst: u32, imm: u16) -> u32 {
        0xB000_0000 | op(Encoding::Sopk, name) << 23 | dst << 16 | u32::from(imm)
    }
    pub(crate) fn sopc(name: &str, a: u32, b: u32) -> u32 {
        0xBF00_0000 | op(Encoding::Sopc, name) << 16 | b << 8 | a
    }
    pub(crate) fn sopp(name: &str, imm: i32) -> u32 {
        0xBF80_0000 | op(Encoding::Sopp, name) << 16 | (imm as u32 & 0xFFFF)
    }
    pub fn vop1(name: &str, dst: u32, src0: u32) -> u32 {
        0x7E00_0000 | dst << 17 | op(Encoding::Vop1, name) << 9 | src0
    }
    pub fn vop2(name: &str, dst: u32, src0: u32, vsrc1: u32) -> u32 {
        op(Encoding::Vop2, name) << 25 | dst << 17 | vsrc1 << 9 | src0
    }
    pub(crate) fn vopc(name: &str, src0: u32, vsrc1: u32) -> u32 {
        0x7C00_0000 | op(Encoding::Vopc, name) << 17 | vsrc1 << 9 | src0
    }

    /// VOP3 modifiers; `abs` is the scalar destination of VOP3B opcodes.
    #[derive(Default, Clone, Copy)]
    struct M {
        abs: u32,
        neg: u32,
        opsel: u32,
        clamp: u32,
        omod: u32,
    }

    pub(crate) fn vop3(name: &str, dst: u32, s: [u32; 3]) -> [u32; 2] {
        vop3m(name, dst, s, M::default())
    }
    fn vop3m(name: &str, dst: u32, s: [u32; 3], m: M) -> [u32; 2] {
        [
            0xD400_0000 | op(Encoding::Vop3, name) << 16 | m.clamp << 15 | m.opsel << 11 | m.abs << 8 | dst,
            s[0] | s[1] << 9 | s[2] << 18 | m.omod << 27 | m.neg << 29,
        ]
    }
    pub(crate) fn vop3p(name: &str, dst: u32, s: [u32; 3], opsel: u32, opsel_hi: u32, negs: [u32; 2]) -> [u32; 2] {
        [
            0xCC00_0000 | op(Encoding::Vop3p, name) << 16 | (opsel_hi >> 2 & 1) << 14 | opsel << 11 | negs[1] << 8 | dst,
            s[0] | s[1] << 9 | s[2] << 18 | (opsel_hi & 3) << 27 | negs[0] << 29,
        ]
    }
    #[allow(clippy::too_many_arguments)]
    fn mubuf(name: &str, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, offset: u32, offen: bool, idxen: bool, glc: bool) -> [u32; 2] {
        let o = op(Encoding::Mubuf, name);
        [
            0xE000_0000 | (o >> 7 & 1) << 25 | (o & 0x7F) << 18 | u32::from(glc) << 14 | u32::from(idxen) << 13 | u32::from(offen) << 12 | offset,
            soffset << 24 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
        ]
    }
    fn mtbuf(name: &str, vdata: u32, vaddr: u32, srsrc: u32, format: u32, offset: u32, idxen: bool) -> [u32; 2] {
        let o = op(Encoding::Mtbuf, name);
        [
            0xE800_0000 | format << 19 | (o & 7) << 16 | u32::from(idxen) << 13 | offset,
            k(0) << 24 | (o >> 3 & 1) << 21 | (srsrc >> 2) << 16 | vdata << 8 | vaddr,
        ]
    }
    fn smem(name: &str, sdata: u32, sbase: u32, offset: u32, soffset: u32) -> [u32; 2] {
        [0xF400_0000 | op(Encoding::Smem, name) << 18 | sdata << 6 | sbase >> 1, soffset << 25 | offset & 0x1F_FFFF]
    }
    pub fn ds(name: &str, vdst: u32, addr: u32, d0: u32, d1: u32, offset0: u32, offset1: u32) -> [u32; 2] {
        [0xD800_0000 | op(Encoding::Ds, name) << 18 | offset1 << 8 | offset0, vdst << 24 | d1 << 16 | d0 << 8 | addr]
    }
    fn global(name: &str, vdst: u32, vaddr: u32, vdata: u32, saddr: u32, offset: u32, glc: bool) -> [u32; 2] {
        [
            0xDC00_0000 | op(Encoding::Global, name) << 18 | u32::from(glc) << 16 | 2 << 14 | offset & 0xFFF,
            vdst << 24 | saddr << 16 | vdata << 8 | vaddr,
        ]
    }

    const OUT: u64 = 0x10000;
    /// Slots of 256 bytes (a dword per lane of 64) the stores below fill.
    const SLOTS: u32 = 16;

    pub(crate) fn native(words: &[u32], wave64: bool, threads: [u32; 3], rsrc2: u32) -> NativeProgram {
        NativeProgram {
            stage: HwStage::Cs,
            wave64,
            vgprs: 256,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::Cs(ComputeIo { rsrc2, threads }),
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        }
    }

    #[test]
    fn probe_nan_replay_leaves_other_lanes_and_finite_values_alone() {
        for bits in [0xfe00, 0x7e01, 0xffff] {
            assert_eq!(probe_half(2, 1, bits), 0x7fff);
            assert_eq!(probe_half(2, 0, bits), bits);
        }
        for bits in [0, 0x8000, 0x3c00, 0x7bff, 0x7c00, 0xfc00] {
            assert_eq!(probe_half(2, 1, bits), bits);
        }
    }

    #[test]
    fn probe_compression_requires_three_gathers_per_quad_and_scaled_ranges() {
        let mut w = [0xf11c0108, 0xf11c020a, 0xf11c0408].repeat(4);
        for reg in 1..=3 {
            w.extend([0x0e0000ff | reg << 17 | reg << 9, 0x3d000000]);
        }
        w.push(0xf0201f08);
        let detects = |words: &[u32]| packed_probe(&native(words, true, [8, 8, 1], 0));
        assert!(detects(&w));
        for i in 0..w.len() {
            let mut other = w.clone();
            other[i] = 0;
            assert!(!detects(&other));
        }
        assert!(!packed_probe(&native(&w, true, [64, 1, 1], 0)));
    }

    /// The output buffer's V# (user SGPRs s0..s3).
    fn out_vsharp() -> [u32; 4] {
        vsharp(OUT, 0, SLOTS * 256 * 4, [4, 5, 6, 7], 22, 3)
    }

    /// `buffer_store_dword v<reg>, v100, s[0:3], 0 offen offset:slot*256`:
    /// v100 holds the lane's flat thread id times 4.
    pub(crate) fn store(reg: u32, slot: u32) -> [u32; 2] {
        mubuf("buffer_store_dword", reg, 100, 0, k(0), slot * 256, true, false, false)
    }

    /// Runs `body` in one group of `threads` (x) threads: s0..s3 the output
    /// V#, `extra` user SGPRs after it, v100 = 4 * thread id, 1 KiB of LDS.
    pub(crate) fn run_in(body: &[u32], wave64: bool, threads: u32, extra: &[u32], mem: &mut Ranges) -> Result<Stats, Error> {
        run_as(body, wave64, threads, extra, mem, false)
    }

    /// [`run_in`], with the high halves [`halved`] leaves not said zeroed if `zeroed`.
    pub(crate) fn run_as(body: &[u32], wave64: bool, threads: u32, extra: &[u32], mem: &mut Ranges, zeroed: bool) -> Result<Stats, Error> {
        struct Zeroed<'a>(&'a mut Ranges);
        impl Memory for Zeroed<'_> {
            fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
                self.0.read(addr, out)
            }
            fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
                self.0.write(addr, data)
            }
            fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), Fault> {
                self.0.texel(base, mip, x, y, z, out)
            }
            fn store_texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, data: &[u8]) -> Result<(), Fault> {
                self.0.store_texel(base, mip, x, y, z, data)
            }
            fn zeroed(&self) -> bool {
                true
            }
        }
        let mut words = vec![vop2("v_lshlrev_b32", 100, k(2), 0)];
        words.extend_from_slice(body);
        words.push(ENDPGM);
        let user: Vec<u32> = out_vsharp().into_iter().chain(extra.iter().copied()).collect();
        let rsrc2 = (user.len() as u32) << 1 | 2 << 15;
        let p = native(&words, wave64, [threads, 1, 1], rsrc2);
        if mem.bytes(OUT).is_none() {
            mem.map(OUT, vec![0; (SLOTS * 256 * 4) as usize]);
        }
        let d = Dispatch { program: &p, user_sgprs: user, groups: [1, 1, 1] };
        if zeroed { run_compute(&d, &mut Zeroed(mem)) } else { run_compute(&d, mem) }
    }

    fn run(body: &[u32], wave64: bool, threads: u32) -> Ranges {
        let mut mem = Ranges::default();
        run_in(body, wave64, threads, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        mem
    }

    pub(crate) fn out(mem: &Ranges, slot: u32, lane: u32) -> u32 {
        let b = mem.bytes(OUT).expect("output");
        let at = (slot * 256 + 4 * lane) as usize;
        u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
    }

    /// Stores scalar `s` through v99 into `slot`.
    fn store_s(s: u32, slot: u32) -> Vec<u32> {
        let mut w = vec![vop1("v_mov_b32", 99, s)];
        w.extend(store(99, slot));
        w
    }

    /// A linear V#.
    pub(crate) fn vsharp(base: u64, stride: u32, num_records: u32, dst_sel: [u8; 4], format: u8, oob_select: u8) -> [u32; 4] {
        encode_buffer_descriptor(&BufferDescriptor { base, stride, num_records, dst_sel, format, oob_select, ..BufferDescriptor::default() })
    }

    /// The groups CS_InitFrameCompute (4e7bba07ffbe5625) asks for a particle count, with the
    /// floor `by_hash::CODE` puts before the sum: none for a count below zero, which without
    /// it is 2^26 groups and hangs the card; the title's own for every other count.
    #[test]
    fn particle_groups_of_a_negative_count_are_none() {
        let sum = [vop2("v_add_nc_u32", 1, 128 + 63, 1), vop2("v_lshrrev_b32", 10, k(6), 1)];
        assert_eq!(sum, [0x4A02_02BF, 0x2C14_0286]);
        let groups = |count: i32, floor: &[u32]| {
            let mut w = vec![vop1("v_mov_b32", 1, LIT), count as u32];
            w.extend(floor);
            w.extend(sum);
            w.extend(store(10, 0));
            out(&run(&w, false, 1), 0, 0)
        };
        let floor = [vop2("v_max_i32", 1, k(0), 1)];
        assert_eq!(floor, [0x2402_0280]);
        for count in [0, 1, 64, 65, 100_000] {
            assert_eq!(groups(count, &floor), groups(count, &[]));
        }
        for count in [-1, -64, -500, i32::MIN] {
            assert_eq!(groups(count, &floor), 0);
        }
        assert_eq!(groups(-500, &[]), 0x03FF_FFF8 + 1);
    }

    #[test]
    fn deferred_normals_replay_only_near_midpoint_reciprocal_roots() {
        for (input, host) in [(0x2e344a11, 0x481886c0), (0x3e5dd463, 0x4009816a), (0x3d021d66, 0x40b38acd), (0x38e2ddd5, 0x42c04a95)] {
            let x = f32::from_bits(input);
            let r = (1. / f64::from(x).sqrt()) as f32;
            assert_eq!(r.to_bits(), host + 1);
            assert_eq!(rsq_neighbor(x, r).to_bits(), host);
        }
        for x in [1f32, 2., 4., f32::INFINITY] {
            let r = (1. / f64::from(x).sqrt()) as f32;
            assert_eq!(rsq_neighbor(x, r), r);
        }
    }

    #[test]
    fn a_mesh_normalization_near_a_midpoint_can_round_to_even() {
        let x = f32::from_bits(0x3d0903a2);
        let r = (1. / f64::from(x).sqrt()) as f32;
        assert_eq!(r.to_bits(), 0x40aef6a1);
        assert_eq!(rsq_midpoint(x, r).to_bits(), 0x40aef6a0);
        for x in [0.0f32, 1., 2., 4., f32::INFINITY] {
            let r = (1. / f64::from(x).sqrt()) as f32;
            assert_eq!(rsq_midpoint(x, r), r);
        }
    }

    #[test]
    fn reciprocal_ties_change_only_the_near_midpoint_input() {
        let x = f32::from_bits(0x3f4d2c7a);
        for sign in [1., -1.] {
            let r = sign / x;
            assert_eq!(reciprocal_tie(sign * x, r, -1), sign * f32::from_bits(0x3f9fb563));
            assert_eq!(reciprocal_tie(sign * x, r, 1), r);
        }
        for x in [2., 3., 0., f32::INFINITY] {
            for direction in [-1, 1] {
                assert_eq!(reciprocal_tie(x, 1. / x, direction), 1. / x);
            }
        }
    }

    #[test]
    fn product_sites_share_one_build_across_workers_and_observe_program_changes() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static BUILDS: AtomicUsize = AtomicUsize::new(0);
        let sites = ProductSites::new(|p| {
            BUILDS.fetch_add(1, Ordering::Relaxed);
            vec![usize::from(p.vgprs)]
        });
        let mut p = native(&[ENDPGM], false, [1, 1, 1], 0);
        let first = usize::from(p.vgprs);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| assert_eq!(sites.offsets(&p), [first]));
            }
        });
        assert_eq!(BUILDS.load(Ordering::Relaxed), 1);
        p.vgprs ^= 1;
        assert_eq!(sites.offsets(&p), [first ^ 1]);
        assert_eq!(BUILDS.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn buffer_descriptors_round_trip() {
        let words = vsharp(0x1234_5678_9ABC, 48, 1000, [4, 5, 0, 1], 77, 3);
        let d = decode_buffer_descriptor(words);
        assert_eq!((d.base, d.stride, d.num_records, d.dst_sel, d.format, d.oob_select), (0x1234_5678_9ABC, 48, 1000, [4, 5, 0, 1], 77, 3));
        assert!(!d.swizzle && !d.add_tid);
        let all = BufferDescriptor {
            base: 0xFFFF_FFFF_FFFF,
            stride: 0x3FFF,
            num_records: u32::MAX,
            dst_sel: [7, 6, 5, 4],
            format: 0x7F,
            index_stride: 3,
            add_tid: true,
            swizzle: true,
            oob_select: 2,
        };
        assert_eq!(decode_buffer_descriptor(encode_buffer_descriptor(&all)), all);
        assert_eq!(encode_buffer_descriptor(&decode_buffer_descriptor(encode_buffer_descriptor(&all))), encode_buffer_descriptor(&all));
        // dst_sel x 4, y 5, z 6, w 7; 32_FLOAT; raw; resource level 1.
        assert_eq!(out_vsharp()[3], 4 | 5 << 3 | 6 << 6 | 7 << 9 | 22 << 12 | 1 << 24 | 3 << 28);
        // A V# of another type (an image) is refused.
        let mut image = out_vsharp();
        image[3] |= 2 << 30;
        assert!(buffer_descriptor("buffer_load_dword", image).is_err());
    }

    /// After `s_setreg_imm32_b32 hwreg(HW_REG_MODE, 2, 2), 3` 16-bit results
    /// (a conversion, a sum, a multiply-add) round toward zero, where by default they round
    /// to nearest; 64-bit results then are Unsupported.
    #[test]
    fn a_mode_of_16_bit_results_toward_zero_rounds_them_so() {
        // 1 + 0.75 * 2^-10 (exact in f32), and the f16 1 + 0.75 * 2^-10 a sum of 1 and 0x1200.
        let x = (1.0 + 0.75 * pow2(-10)) as f32;
        let mut b = vec![vop1("v_mov_b32", 1, LIT), x.to_bits(), vop1("v_mov_b32", 4, LIT), 0x3C00, vop1("v_mov_b32", 5, LIT), 0x1200];
        b.extend([vop1("v_cvt_f16_f32", 2, v(1)), vop2("v_add_f16", 3, v(4), 5)]);
        b.extend(vop3("v_fma_f16", 7, [v(4), v(4), v(5)]));
        for (slot, r) in [2, 3, 7].into_iter().enumerate() {
            b.extend(store(r, slot as u32));
        }
        let low = |mem: &Ranges| [0, 1, 2].map(|slot| out(mem, slot, 0) & 0xFFFF);
        assert_eq!(low(&run(&b, false, 1)), [0x3C01; 3]);
        let mut toward = vec![sopk("s_setreg_imm32_b32", 0, 1 | 2 << 6 | 1 << 11), 3];
        toward.extend(&b);
        assert_eq!(low(&run(&toward, false, 1)), [0x3C00; 3]);
        assert_eq!(f16_from_f64(f64::from(x)), 0x3C01, "the mode is the instruction's alone");
        toward.extend(vop3("v_add_f64", 6, [v(1), v(1), 0]));
        assert!(run_in(&toward, false, 1, &[], &mut Ranges::default()).is_err());
    }

    #[test]
    fn a_pops_packer_set_is_no_change() {
        let mut b = vec![sop1("s_mov_b32", 10, LIT), 5, sopk("s_setreg_b32", 10, 25 | 2 << 11), vop1("v_mov_b32", 3, 10)];
        b.extend(store(3, 0));
        assert_eq!(out(&run(&b, false, 1), 0, 0), 5);
    }

    #[test]
    fn packed_rtz_keeps_the_sign_and_payload_of_a_half_nan() {
        let nan = || nan_result(Ty::F16, &[(0xff9e8000, Ty::F32)]);
        let finite = || f16_narrowed(f64::from(f32::from_bits(0x3fa4de68)));
        set_narrowing(true, true);
        assert_eq!((nan(), finite()), (0xfef4, 0x3d26));
        set_narrowing(true, false);
        assert_eq!((nan(), finite()), (0x7e00, 0x3d26));
        set_narrowing(false, true);
        assert_eq!((nan(), finite()), (0xfef4, 0x3d27));
    }

    #[test]
    fn f16_rounding_takes_the_nearest_even_once() {
        assert_eq!(f16_from_f64(1.0), 0x3C00);
        assert_eq!(f16_from_f64(65504.0), 0x7BFF);
        assert_eq!(f16_from_f64(65519.99), 0x7BFF);
        assert_eq!(f16_from_f64(65520.0), 0x7C00);
        assert_eq!(f16_from_f64(pow2(-24)), 0x0001);
        assert_eq!(f16_from_f64(pow2(-25)), 0x0000);
        assert_eq!(f16_from_f64(3.0 * pow2(-25)), 0x0002);
        assert_eq!(f16_from_f64(-pow2(-14)), 0x8400);
        assert_eq!(f16_from_f64(pow2(-14) - pow2(-25)), 0x0400);
        assert_eq!(f16_from_f64(1.0 / 3.0), 0x3555);
        // Toward zero.
        assert_eq!(f16_round(65536.0, 0.0, true), 0x7BFF);
        assert_eq!(f16_round(1.0 + pow2(-11), 0.0, true), 0x3C00);
        assert_eq!(f16_round(1.0, -pow2(-40), true), 0x3BFF);
        assert_eq!(f16_round(pow2(-14), -pow2(-40), true), 0x03FF);
        // A tie broken by what the two-sum dropped.
        assert_eq!(f16_round(1.0 + pow2(-11), pow2(-40), false), 0x3C01);
        assert_eq!(f16_round(1.0 + 3.0 * pow2(-11), -pow2(-40), false), 0x3C01);
        // (1 + 2^-10)^2 - 1 = 2^-9 + 2^-20: a tie at f16 precision, to even.
        let a = f16_to_f64(0x3C01);
        assert_eq!(fma_f16(a, a, -1.0), 0x1800);
        for h in [0u16, 1, 0x3FF, 0x400, 0x3C00, 0x7BFF, 0x8001, 0xFBFF, 0x7C00] {
            assert_eq!(f16_from_f64(f16_to_f64(h)), h);
        }
    }

    #[test]
    fn m0_relative_moves_add_m0_in_32_bits() {
        // v10, v11, v12 = 10, 11, 12 and s10 = 7. With M0 = -1: v_movrels from v11 reads v10,
        // v_movreld to v12 writes v11, s_movrels from s11 reads s10; with M0 = 1 v_movrels from
        // v11 reads v12.
        let mut b = vec![
            vop1("v_mov_b32", 10, k(10)),
            vop1("v_mov_b32", 11, k(11)),
            vop1("v_mov_b32", 12, k(12)),
            sop1("s_mov_b32", 10, k(7)),
            sop1("s_mov_b32", 124, neg(1)),
            vop1("v_movrels_b32", 1, v(11)),
            vop1("v_movreld_b32", 12, k(5)),
            sop1("s_movrels_b32", 20, 11),
            sop1("s_mov_b32", 124, k(1)),
            vop1("v_movrels_b32", 2, v(11)),
        ];
        for (slot, r) in [1, 2, 11, 12].into_iter().enumerate() {
            b.extend(store(r, slot as u32));
        }
        b.extend(store_s(20, 4));
        let mem = run(&b, false, 1);
        assert_eq!((0..5).map(|slot| out(&mem, slot, 0)).collect::<Vec<_>>(), [10, 12, 5, 12, 7]);
        // A register past v255 is still refused: v10 + 250.
        let far = [sop1("s_mov_b32", 124, LIT), 250, vop1("v_movrels_b32", 1, v(10))];
        match run_in(&far, false, 1, &[], &mut Ranges::default()) {
            Err(Error::Unsupported { what, .. }) => assert!(what.contains("past v255"), "{what}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn scalar_alu_computes_and_sets_scc_as_the_isa_says() {
        let mut b = vec![
            sop1("s_mov_b32", 10, neg(1)),
            sop1("s_mov_b32", 11, k(2)),
            sop2("s_add_u32", 12, 10, 11),      // 1, carry
            sop2("s_addc_u32", 13, k(0), k(0)), // 0 + 0 + carry = 1
            sop2("s_sub_u32", 14, 11, 10),      // 2 - 0xFFFFFFFF = 3, borrow
            sop2("s_cselect_b32", 15, k(7), k(9)), // 7
            sop1("s_mov_b32", 26, LIT),
            8 | 8 << 16,
            sop2("s_bfe_u32", 16, LIT, 26), // bits 15:8
            0x1234_5678,
            sop2("s_lshl2_add_u32", 17, k(3), k(1)), // 13
            sop1("s_ff1_i32_b32", 18, k(16)),         // 4
            sop1("s_flbit_i32_b32", 19, k(1)),        // 31
            sopk("s_movk_i32", 20, 0x8000),
            sopk("s_addk_i32", 20, 0x10), // 0xFFFF8010
            sop1("s_bcnt1_i32_b32", 21, neg(1)), // 32
            sop2("s_pack_lh_b32_b16", 22, 12, 26), // 0x0008_0001
            sop2("s_min_i32", 23, neg(3), k(2)),  // -3
            sop1("s_brev_b32", 24, k(1)),          // 0x80000000
            sop2("s_ashr_i32", 25, neg(16), k(2)), // -4
            sop2("s_bfe_i32", 27, LIT, 26),        // bits 15:8 = 0xF0, sign-extended
            0x0000_F000,
            sop1("s_ff1_i32_b32", 28, k(0)), // -1
        ];
        let regs = [12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28];
        for (slot, s) in regs.iter().enumerate() {
            b.extend(store_s(*s, slot as u32));
        }
        let mem = run(&b, false, 1);
        let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, s, 0)).collect();
        let want = [1, 1, 3, 7, 0x56, 13, 4, 31, 0xFFFF_8010, 32, 0x0008_0001, (-3i32) as u32, 0x8000_0000, (-4i32) as u32, 0xFFFF_FFF0, u32::MAX];
        assert_eq!(got, want);
    }

    #[test]
    fn saveexec_and_wrexec_masks() {
        // 4 lanes of a wave32 (EXEC 0xF); s10 = 0b0110.
        let mut b = vec![
            sop1("s_mov_b32", 10, k(6)),
            sop1("s_and_saveexec_b32", 11, 10), // s11 = 0xF, exec = 0b0110, SCC 1
            sop1("s_mov_b32", 12, EXEC_LO),
            sop2("s_cselect_b32", 13, k(1), k(0)),
            sop1("s_mov_b32", EXEC_LO, 11),
            sop1("s_andn2_wrexec_b32", 14, 10), // exec = 0b0110 & !0xF = 0, s14 = 0, SCC 0
            sop2("s_cselect_b32", 15, k(1), k(0)),
            sop1("s_mov_b32", 16, EXEC_LO),
            sop1("s_mov_b32", EXEC_LO, 11),
            sop1("s_xor_saveexec_b32", 17, 10), // exec = 0b1001
            sop1("s_mov_b32", 18, EXEC_LO),
            sop1("s_mov_b32", EXEC_LO, 11),
        ];
        let regs = [11, 12, 13, 14, 15, 16, 17, 18];
        for (slot, s) in regs.iter().enumerate() {
            b.extend(store_s(*s, slot as u32));
        }
        let mem = run(&b, false, 4);
        let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, s, 0)).collect();
        assert_eq!(got, [0xF, 6, 1, 0, 0, 0, 0xF, 9]);
    }

    #[test]
    fn a_pixel_loop_extension_is_finite_and_specific_to_the_backward_branch() {
        let run = |n, target| {
            let body = [
                sop1("s_mov_b32", 10, k(0)),
                sop2("s_add_u32", 10, 10, k(1)),
                sopc("s_cmp_lt_u32", 10, 4),
                sopp("s_cbranch_scc1", -3),
                ENDPGM,
            ];
            let code = body.iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut m = Machine::start(Instructions::cached(code, false, 1).unwrap(), false);
            m.limit = shaders::emit::LOOP_LIMIT[0];
            m.extended = Some((target, 256));
            let start = Start { exec: 1, sgprs: vec![(4, n)], ..Start::default() };
            execute_group(&m, &[start], &mut [], &mut Ranges::default())
        };
        assert!(run(128, 8).is_ok());
        assert!(matches!(run(129, 8), Err(Error::Cut { offset: 4, limit: 128, passes: 128 })));
        assert!(run(256, 4).is_ok());
        assert!(matches!(run(257, 4), Err(Error::Cut { offset: 4, limit: 256, passes: 256 })));
    }

    /// A loop a wave branches back to as many times as the translation lets a compute lane
    /// pass it ([`shaders::emit::LOOP_LIMIT`]) or more is cut, its passes all told; one it
    /// comes to anew between passes (an inner loop, three quarters of that each time the
    /// outer one passes) is not.
    #[test]
    fn a_loop_passed_as_often_as_the_translation_lets_a_lane_is_cut() {
        let limit = shaders::emit::LOOP_LIMIT[2];
        // (at byte 4) s12 = 0; outer: s10 = 0; inner: s10 += 1, back while s10 < n; s12 += 1, back while s12 < outer.
        let looped = |n: u32, outer: u32, literal: bool| {
            let b = [
                sop1("s_mov_b32", 12, k(0)),
                sop1("s_mov_b32", 10, k(0)),
                sop2("s_add_u32", 10, 10, k(1)),
                sopc("s_cmp_lt_u32", 10, if literal { LIT } else { 4 }),
                if literal { n } else { sopp("s_nop", 0) },
                sopp("s_cbranch_scc1", -4),
                sop2("s_add_u32", 12, 12, k(1)),
                sopc("s_cmp_lt_u32", 12, LIT),
                outer,
                sopp("s_cbranch_scc1", -9),
            ];
            run_in(&b, false, 1, &[n], &mut Ranges::default())
        };
        assert!(looped(limit / 4 * 3, 2, false).is_ok());
        // The lowering omits the limit when the trip count is proven.
        assert!(looped(limit + 2, 1, true).is_ok());
        // (every pass counted, the loop run to its end)
        assert!(matches!(looped(limit + 2, 1, false), Err(Error::Cut { offset: 12, limit: l, passes }) if l == limit && passes == limit + 1), "{:?}", looped(limit + 2, 1, false));
    }

    #[test]
    fn scalar_branches_loop_and_far_jumps_land_where_the_isa_says() {
        let body = vec![
            sop1("s_mov_b32", 10, k(0)),
            sop1("s_mov_b32", 11, k(0)),
            // loop: s10 += s11; s11 += 1; while s11 < 5
            sop2("s_add_u32", 10, 10, 11),
            sop2("s_add_u32", 11, 11, k(1)),
            sopc("s_cmp_lt_u32", 11, k(5)),
            sopp("s_cbranch_scc1", -4),
            // A far jump over `s_mov_b32 s10, 99`.
            sop1("s_getpc_b64", 20, 0),
            sop2("s_add_u32", 20, 20, LIT),
            24,
            sop2("s_addc_u32", 21, 21, k(0)),
            sop1("s_setpc_b64", 0, 20),
            sop1("s_mov_b32", 10, LIT),
            99,
            sop1("s_mov_b32", 12, k(7)),
        ];
        let mut b = body;
        b.extend(store_s(10, 0));
        b.extend(store_s(12, 1));
        let mem = run(&b, false, 1);
        assert_eq!((out(&mem, 0, 0), out(&mem, 1, 0)), (10, 7));
    }

    #[test]
    fn vop3_modifiers_and_float_rules() {
        let f = |x: f32| x.to_bits();
        let mut b = vec![vop1("v_mov_b32", 1, LIT), f(1.5), vop1("v_mov_b32", 2, 245)]; // 1.5, -2.0
        // |v1| + -|v2| = -0.5
        b.extend(vop3m("v_add_f32", 3, [v(1), v(2), 0], M { abs: 2, neg: 2, ..M::default() }));
        // v1 * v2 * 2 = -6
        b.extend(vop3m("v_mul_f32", 4, [v(1), v(2), 0], M { omod: 1, ..M::default() }));
        // clamp(-6) = 0
        b.extend(vop3m("v_mul_f32", 5, [v(1), v(2), 0], M { omod: 1, clamp: 1, ..M::default() }));
        // clamp(1.5 + 1.5) = 1
        b.extend(vop3m("v_add_f32", 6, [v(1), v(1), 0], M { clamp: 1, ..M::default() }));
        // v1 * v2 / 2 = -1.5
        b.extend(vop3m("v_mul_f32", 7, [v(1), v(2), 0], M { omod: 3, ..M::default() }));
        // A denormal times 1 flushes; a move keeps it.
        b.extend([vop1("v_mov_b32", 8, LIT), 1, vop2("v_mul_f32", 9, ONE, 8)]);
        // v_fma_legacy_f32 0 * inf + 5 = 5
        b.extend([vop1("v_mov_b32", 10, LIT), f(f32::INFINITY)]);
        b.extend(vop3("v_fma_legacy_f32", 11, [k(0), v(10), k(5)]));
        // (src2 is the integer 5: its bits are a denormal f32, flushed: 0 + 0 = 0)
        b.extend([vop1("v_mov_b32", 12, LIT), f(5.0)]);
        b.extend(vop3("v_fma_legacy_f32", 13, [k(0), v(10), v(12)]));
        // inf - inf: the default NaN
        b.extend(vop3("v_sub_f32", 14, [v(10), v(10), 0]));
        b.push(vop1("v_cvt_i32_f32", 15, v(2)));
        b.push(vop1("v_rcp_f32", 16, 246)); // 1 / 4
        b.extend(vop3("v_med3_f32", 17, [v(1), v(2), ONE])); // 1.0
        b.extend(vop3("v_min3_f32", 18, [v(14), v(1), v(2)])); // NaN skipped: -2
        b.push(vop1("v_floor_f32", 19, v(2)));
        b.push(vop1("v_fract_f32", 20, v(1))); // 0.5
        b.extend(vop3("v_cubeid_f32", 21, [v(1), v(2), HALF])); // y major, negative: 3
        b.extend(vop3("v_cubema_f32", 22, [v(1), v(2), HALF])); // 2 * -2 = -4
        let regs = [3, 4, 5, 6, 7, 8, 9, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22];
        let mut wrong = Vec::new();
        let want = [
            f(-0.5),
            f(-6.0),
            0,
            f(1.0),
            f(-1.5),
            1,
            0,
            0,
            f(5.0),
            0xFFC0_0000,
            (-2i32) as u32,
            f(0.25),
            f(1.0),
            f(-2.0),
            f(-2.0),
            f(0.5),
            f(3.0),
            f(-4.0),
        ];
        // Run once per register so slots do not collide.
        for (i, r) in regs.iter().enumerate() {
            let mut p = b.clone();
            p.extend(store(*r, 0));
            let mem = run(&p, false, 1);
            let got = out(&mem, 0, 0);
            if got != want[i] {
                wrong.push(format!("v{r}: {got:#010x}, want {:#010x}", want[i]));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn sixteen_bit_and_packed_math() {
        let f = |x: f32| x.to_bits();
        let mut b = vec![
            vop1("v_mov_b32", 1, LIT),
            0xAAAA_3C00,
            vop1("v_mov_b32", 2, LIT),
            0x4000,
            vop2("v_add_f16", 1, v(1), 2), // low 3.0, high kept
            vop1("v_mov_b32", 3, LIT),
            0x1234_5678,
            vop1("v_mov_b32", 5, LIT),
            0x4000_3C00,
            vop1("v_mov_b32", 4, k(0)),
            vop1("v_mov_b32", 6, LIT),
            0xFFFF_0000,
            vop1("v_cvt_f16_f32", 6, LIT),
            f(65520.0),
            vop1("v_mov_b32", 8, LIT),
            0x4000_4000,
            vop1("v_mov_b32", 10, LIT),
            f(3.0),
            vop1("v_mov_b32", 12, LIT),
            0xFFFF_0001,
            vop1("v_mov_b32", 13, LIT),
            0x0002_0003,
            vop1("v_mov_b32", 14, LIT),
            0xBEEF_0000,
            vop1("v_mov_b32", 20, LIT),
            f(-1.5),
            vop2("v_cvt_pkrtz_f16_f32", 15, LIT, 20),
            f(1.0 + 1.0 / 2048.0 + 1.0 / 1048576.0),
        ];
        // 2.0 + 2.0 into the high half.
        b.extend(vop3m("v_add_f16", 3, [v(2), v(2), 0], M { opsel: 8, ..M::default() }));
        // v5.hi + v5.lo = 3.0
        b.extend(vop3m("v_add_f16", 4, [v(5), v(5), 0], M { opsel: 1, ..M::default() }));
        b.extend(vop3p("v_pk_mul_f16", 7, [v(5), v(8), 0], 0, 3, [0, 0]));
        // f16 v5.hi * f32 v10 + 0
        b.extend(vop3p("v_fma_mix_f32", 9, [v(5), v(10), k(0)], 1, 1, [0, 0]));
        b.extend(vop3p("v_pk_add_u16", 11, [v(12), v(13), 0], 0, 3, [0, 0]));
        // f16 v5.lo * f16 v5.hi + f32 v10 = 5.0 into v14's low half
        b.extend(vop3p("v_fma_mixlo_f16", 14, [v(5), v(5), v(10)], 2, 3, [0, 0]));
        // v12.hi * 2 + 1
        b.extend(vop3m("v_mad_u32_u16", 16, [v(12), k(2), k(1)], M { opsel: 1, ..M::default() }));
        // -(v5.lo) with neg on the low half only, + v5: (0, 4.0)
        b.extend(vop3p("v_pk_add_f16", 17, [v(5), v(5), 0], 0, 3, [1, 0]));
        let regs = [1, 3, 4, 6, 7, 9, 11, 14, 15, 16, 17];
        for (slot, r) in regs.iter().enumerate() {
            b.extend(store(*r, slot as u32));
        }
        let mem = run(&b, false, 1);
        let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, s, 0)).collect();
        let want = [
            0xAAAA_4200,
            0x4400_5678,
            0x0000_4200,
            0xFFFF_7C00,
            0x4400_4000,
            f(6.0),
            0x0001_0004,
            0xBEEF_4500,
            0xBE00_3C00,
            0x1_FFFF,
            0x4400_0000,
        ];
        let wrong: Vec<String> = regs
            .iter()
            .zip(got.iter().zip(want))
            .filter(|(_, (g, w))| *g != w)
            .map(|(r, (g, w))| format!("v{r}: {g:#010x}, want {w:#010x}"))
            .collect();
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn shared_traversal_stack_writes_reach_inactive_lanes_after_reconvergence() {
        // ScreenProbes 306e8053bb5c7b83 stores a node pointer in v27[6]
        // at 0x1f44. Lane 6 can have finished its own walk already.
        let mut b = vec![
            vop1("v_mov_b32", 27, k(0)),
            sop1("s_mov_b32", 20, EXEC_LO),
            sop1("s_mov_b32", EXEC_LO, k(1)),
            sopk("s_movk_i32", 22, 0x3e),
        ];
        b.extend(vop3("v_writelane_b32", 27, [22, k(6), 0]));
        b.extend(vop3("v_readlane_b32", 23, [v(27), k(6), 0]));
        b.push(vop1("v_mov_b32", 27, k(0)));
        b.push(sop1("s_mov_b32", EXEC_LO, 20));
        b.push(vop1("v_mov_b32", 28, 23));
        b.extend(store(27, 0));
        b.extend(store(28, 1));
        let mem = run(&b, false, 8);
        for lane in 0..8 {
            assert_eq!(out(&mem, 0, lane), if lane == 6 { 0x3e } else { 0 });
            assert_eq!(out(&mem, 1, lane), 0x3e);
        }
        let mut replay = Ranges { separate_lane_writes: true, ..Default::default() };
        run_in(&b, false, 8, &[], &mut replay).unwrap();
        for lane in 0..8 {
            assert_eq!(out(&replay, 0, lane), 0);
            assert_eq!(out(&replay, 1, lane), 0x3e);
        }
    }

    #[test]
    fn carries_compares_and_lane_access() {
        let mut b = Vec::new();
        // v2 = v0 - 1, carry out for lanes 1..3 into VCC.
        b.extend(vop3m("v_add_co_u32", 2, [neg(1), v(0), 0], M { abs: VCC_LO, ..M::default() }));
        b.push(vop1("v_mov_b32", 5, VCC_LO));
        b.push(vop1("v_mov_b32", 7, k(7)));
        b.push(vop2("v_cndmask_b32", 6, k(9), 7));
        b.push(vop1("v_mov_b32", 4, k(0)));
        b.push(vop2("v_add_co_ci_u32", 3, k(0), 4)); // the carry in, VCC out 0
        b.push(vop1("v_mov_b32", 8, VCC_LO));
        b.push(vopc("v_cmp_le_u32", k(0), 0)); // every enabled lane: 0xF
        b.push(vop1("v_mov_b32", 9, VCC_LO));
        b.push(sop1("s_mov_b32", 20, EXEC_LO));
        b.push(vop1("v_mov_b32", 10, k(5)));
        b.push(vopc("v_cmpx_gt_u32", k(2), 0)); // exec = 0b0011
        b.push(vop1("v_mov_b32", 10, k(1)));
        b.push(sop1("s_mov_b32", EXEC_LO, k(12)));
        b.push(vop1("v_readfirstlane_b32", 23, v(0))); // 2
        b.push(sop1("s_mov_b32", EXEC_LO, 20));
        b.extend(vop3("v_readlane_b32", 21, [v(0), k(3), 0]));
        b.push(sopk("s_movk_i32", 22, 42));
        b.extend(vop3("v_writelane_b32", 11, [22, k(2), 0]));
        b.extend(vop3("v_mbcnt_lo_u32_b32", 12, [neg(1), k(0), 0]));
        b.push(vop1("v_mov_b32", 13, 21));
        b.push(vop1("v_mov_b32", 15, 23));
        let regs = [2, 5, 6, 3, 8, 9, 10, 11, 12, 13, 15];
        for (slot, r) in regs.iter().enumerate() {
            b.extend(store(*r, slot as u32));
        }
        let mem = run(&b, false, 4);
        for lane in 0..4u32 {
            let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, s, lane)).collect();
            let want = [
                lane.wrapping_sub(1),
                0xE,
                if lane == 0 { 9 } else { 7 },
                u32::from(lane > 0),
                0,
                0xF,
                if lane < 2 { 1 } else { 5 },
                if lane == 2 { 42 } else { 0 },
                lane,
                3,
                2,
            ];
            assert_eq!(got, want, "lane {lane}");
        }
    }

    #[test]
    fn dpp_and_sdwa_forms() {
        let dpp = |dst: u32, src: u32, ctrl: u32, bc: bool| [vop1("v_mov_b32", dst, 0xFA), src | ctrl << 8 | u32::from(bc) << 19 | 0xF << 24 | 0xF << 28];
        let mut b = vec![vop1("v_mov_b32", 2, k(50)), vop1("v_mov_b32", 3, k(50))];
        b.extend(dpp(2, 0, 0x111, false)); // row_shr:1, lane 0 not written
        b.extend(dpp(3, 0, 0x111, true)); // lane 0 reads 0
        b.extend(dpp(4, 0, 0x1B, false)); // quad_perm:[3,2,1,0]
        b.extend(dpp(5, 0, 0x161, false)); // row_xmask:1
        let sel: u32 = (0..8).map(|i| (7 - i) << (3 * i)).sum();
        b.extend([vop1("v_mov_b32", 6, 0xE9), sel << 8]); // dpp8 reversed
        b.extend([vop1("v_mov_b32", 7, LIT), 0x0000_F080]);
        // v_mov_b32_sdwa v8, v7 src0_sel:BYTE_1 sext
        b.extend([vop1("v_mov_b32", 8, 0xF9), 7 | 6 << 8 | 1 << 16 | 1 << 19]);
        b.extend([vop1("v_mov_b32", 9, LIT), 0x1111_2222]);
        // v_mov_b32_sdwa v9, v7 dst_sel:WORD_1 dst_unused:UNUSED_PRESERVE src0_sel:WORD_0
        b.extend([vop1("v_mov_b32", 9, 0xF9), 7 | 5 << 8 | 2 << 11 | 4 << 16]);
        let regs = [2, 3, 4, 5, 6, 8, 9];
        for (slot, r) in regs.iter().enumerate() {
            b.extend(store(*r, slot as u32));
        }
        let mem = run(&b, false, 16);
        for lane in 0..16u32 {
            let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, s, lane)).collect();
            let want = [
                if lane == 0 { 50 } else { lane - 1 },
                if lane == 0 { 0 } else { lane - 1 },
                lane & !3 | (3 - (lane & 3)),
                lane ^ 1,
                lane & !7 | (7 - (lane & 7)),
                0xFFFF_FFF0,
                0xF080_2222,
            ];
            assert_eq!(got, want, "lane {lane}");
        }
    }

    /// If/else by tid parity, a loop of `tid` trips, and a split at lane 32,
    /// for one wave64 or two wave32 waves.
    fn divergent(wave64: bool) -> Vec<u32> {
        let m = |n32: &str| if wave64 { n32.replace("_b32", "_b64") } else { n32.to_owned() };
        let exec = EXEC_LO;
        vec![
            vop2("v_and_b32", 2, k(1), 0),
            sop1(&m("s_mov_b32"), 12, exec),
            vopc("v_cmp_eq_u32", k(1), 2),
            sop2(&m("s_and_b32"), exec, 12, VCC_LO),
            sopp("s_cbranch_execz", 1),
            vop1("v_mov_b32", 1, k(10)),
            sop2(&m("s_andn2_b32"), exec, 12, VCC_LO),
            sopp("s_cbranch_execz", 1),
            vop1("v_mov_b32", 1, k(20)),
            sop1(&m("s_mov_b32"), exec, 12),
            vop1("v_mov_b32", 3, k(0)),
            vop1("v_mov_b32", 4, k(0)),
            sop1(&m("s_mov_b32"), 14, exec),
            // loop:
            vopc("v_cmp_lt_u32", v(3), 0),
            sop2(&m("s_and_b32"), exec, exec, VCC_LO),
            sopp("s_cbranch_execz", 3),
            vop2("v_add_nc_u32", 4, v(3), 4),
            vop2("v_add_nc_u32", 3, k(1), 3),
            sopp("s_branch", -6),
            sop1(&m("s_mov_b32"), exec, 14),
            vopc("v_cmp_gt_u32", k(32), 0),
            vop1("v_mov_b32", 6, k(1)),
            vop2("v_cndmask_b32", 5, k(2), 6),
        ]
    }

    /// A loop past the budget: one whose wave comes back to a state it was in (s0 & 0 each
    /// pass, a walk back to its node), at its place; one that counts (s0 + 1), not.
    #[test]
    fn a_loop_past_the_budget_that_comes_back_to_a_state_is_one_that_does_not_end() {
        // (the body at byte 4: s0 = s0 op k, then a branch back to it)
        for (op, k, ends) in [("s_and_b32", 0, false), ("s_add_u32", 1, true)] {
            let b = [sop2(op, 0, 0, 128 + k), sopp("s_branch", -2)];
            match run_in(&b, false, 1, &[], &mut Ranges::default()) {
                Err(Error::Budget { looping }) => assert!(if ends { looping.is_none() } else { matches!(looping, Some(4 | 8)) }, "{op}: {looping:?}"),
                other => panic!("{op}: {other:?}"),
            }
        }
    }

    #[test]
    fn stable_read_cycles_keep_the_budget_pc_and_leave_counters_running() {
        struct Trace { fast: bool, steps: usize, budget: u64 }
        impl Memory for Trace {
            fn can_skip_cycles(&self) -> bool { self.fast }
            fn budget(&self) -> u64 { self.budget }
            fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), Fault> { unreachable!() }
            fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Fault> { unreachable!() }
            fn step(&mut self, _: u32, _: u32, _: bool) { self.steps += 1; }
        }
        let start = Start { exec: 1, ..Start::default() };
        for (op, k, repeats) in [("s_and_b32", 0, true), ("s_add_u32", 1, false)] {
            let p = native(&[sop2(op, 0, 0, 128 + k), sopp("s_branch", -2), ENDPGM], false, [1; 3], 0);
            for budget in [131073, 131074] {
                let run = |fast| {
                    let mut mem = Trace { fast, steps: 0, budget };
                    let err = run_wave(&p, &start, &mut [], &mut mem).unwrap_err();
                    (err, mem.steps)
                };
                let (slow, full) = run(false);
                let (fast, sampled) = run(true);
                assert!(matches!(fast, Error::Budget { looping } if looping.is_some() == repeats));
                let (Error::Budget { looping: a }, Error::Budget { looping: b }) = (fast, slow) else { panic!("expected budget errors") };
                assert_eq!(a, b);
                assert_eq!(sampled < full, repeats);
            }
        }
    }

    #[test]
    fn upward_division_probe_must_keep_the_fixed_point_underestimate() {
        let mut code = [14, 0x57, 28, 0x7e, 0xff, 28, 28, 0x0e, 0xfe, 0xff, 0x7f, 0x4f, 14, 0x0f, 28, 0x7e];
        for x in [48.0f32, 112.0] {
            assert!(overshoots_division(&code, 0, x, x.recip().next_up()));
            assert!(!overshoots_division(&code, 0, x, x.recip()));
        }
        assert!(!overshoots_division(&code, 0, 5., 5.0f32.recip().next_up()));
        code[12] = 13;
        assert!(!overshoots_division(&code, 0, 48., 48.0f32.recip().next_up()));
    }

    #[test]
    fn instruction_reuse_requires_the_same_code_and_wave_size() {
        let machine = |word: u32, wide| Instructions::cached(word.to_le_bytes().to_vec(), wide, 16).unwrap();
        let a = machine(ENDPGM, false);
        let b = machine(ENDPGM, false);
        assert!(std::rc::Rc::ptr_eq(&a, &b));
        assert_eq!(machine(ENDPGM, true).lanes, 64);
        assert_eq!(machine(sopp("s_branch", -1), true).names[0], "s_branch");
    }

    #[test]
    fn divergent_branches_and_per_lane_loops_in_wave32_and_wave64() {
        for wave64 in [false, true] {
            let mut b = divergent(wave64);
            for (slot, r) in [1, 4, 5].iter().enumerate() {
                b.extend(store(*r, slot as u32));
            }
            let mut mem = Ranges::default();
            let stats = run_in(&b, wave64, 64, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(stats.waves, if wave64 { 1 } else { 2 });
            for t in 0..64u32 {
                let got = [out(&mem, 0, t), out(&mem, 1, t), out(&mem, 2, t)];
                let want = [if t & 1 == 1 { 10 } else { 20 }, t * t.saturating_sub(1) / 2, if t < 32 { 1 } else { 2 }];
                assert_eq!(got, want, "wave64 {wave64}, thread {t}");
            }
        }
    }

    #[test]
    fn upper_half_first_keeps_lane_order_and_exec_within_each_warp() {
        struct Counter(Order, Vec<u32>);
        impl Memory for Counter {
            fn order(&self) -> Order { self.0 }
            fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
                assert_eq!(addr, 0x20000);
                out.copy_from_slice(&self.1.last().copied().unwrap_or(0).to_le_bytes());
                Ok(())
            }
            fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
                assert_eq!(addr, 0x20000);
                self.1.push(u32::from_le_bytes(data.try_into().unwrap()));
                Ok(())
            }
        }
        let mut code = mubuf("buffer_atomic_add", 1, 0, 8, k(0), 0, false, false, true).to_vec();
        code.push(ENDPGM);
        let run = |wave64, order| {
            let lanes = if wave64 { 64 } else { 32 };
            let mut values = vec![1; lanes];
            values[31] = 2;
            if wave64 { values[32] = 4; values[63] = 8; }
            let desc = vsharp(0x20000, 0, 4, [4, 5, 6, 7], 20, 3);
            let start = Start {
                sgprs: (8..12).zip(desc).collect(),
                vgprs: vec![(1, values)],
                exec: if wave64 { 0x80000001_80000001 } else { 0x80000001 },
                ..Start::default()
            };
            let mut mem = Counter(order, Vec::new());
            run_wave(&native(&code, wave64, [1; 3], 0), &start, &mut [], &mut mem).unwrap();
            mem.1
        };
        assert_eq!(run(true, Order::Forward), [1, 3, 7, 15]);
        assert_eq!(run(true, Order::UpperHalfFirst), [4, 12, 13, 15]);
        assert_eq!(run(true, Order::UpperHalfAt(0)), [4, 12, 13, 15]);
        assert_eq!(run(true, Order::UpperHalfAt(8)), [1, 3, 7, 15]);
        assert_eq!(run(false, Order::UpperHalfFirst), [1, 3]);
    }

    #[test]
    fn scalar_and_vector_memory() {
        let f = |x: f32| x.to_bits();
        let mut mem = Ranges::default();
        let data: Vec<u8> = (10u32..26).flat_map(|x| x.to_le_bytes()).collect();
        mem.map(0x20000, data);
        mem.map(0x20040, [0xFFFF_0000u32, 0x80, 0, 0].iter().flat_map(|x| x.to_le_bytes()).collect());
        let table: Vec<u8> = [
            vsharp(0x20000, 0, 16, [4, 5, 6, 7], 20, 3),
            // 16_16_UNORM read (y, x, 0, 1)
            vsharp(0x20040, 0, 16, [5, 4, 0, 1], 23, 3),
            // records of 8 bytes, 2 of them, index checked
            vsharp(0x20000, 8, 2, [4, 5, 6, 7], 20, 1),
        ]
        .iter()
        .flatten()
        .flat_map(|x| x.to_le_bytes())
        .collect();
        mem.map(0x30000, table);
        let mut b = Vec::new();
        b.extend(smem("s_load_dwordx4", 8, 4, 0, 125));
        b.extend(smem("s_load_dwordx4", 12, 4, 16, 125));
        b.extend(smem("s_load_dwordx4", 28, 4, 32, 125));
        b.extend(smem("s_buffer_load_dword", 16, 8, 4, 125));
        b.extend(smem("s_buffer_load_dword", 17, 8, 0x40, 125));
        b.extend(smem("s_buffer_load_dwordx2", 18, 8, 12, 125));
        b.push(sopp("s_waitcnt", 0));
        b.extend(mubuf("buffer_load_dword", 1, 100, 8, k(0), 0, true, false, false));
        b.push(vop1("v_mov_b32", 6, k(0)));
        b.extend(mubuf("buffer_load_format_xyzw", 2, 6, 12, k(0), 0, true, false, false));
        b.extend(mtbuf("tbuffer_load_format_x", 7, 0, 12, 2, 4, false)); // 8_SNORM
        b.extend(mtbuf("tbuffer_load_format_xy", 8, 0, 12, 14, 2, false)); // 8_8_UNORM
        b.extend(mubuf("buffer_load_ushort", 10, 0, 12, k(0), 2, false, false, false));
        b.extend(mubuf("buffer_load_sbyte", 11, 0, 12, k(0), 4, false, false, false));
        b.extend([vop1("v_mov_b32", 12, LIT), 0x1234]);
        b.extend(mubuf("buffer_load_short_d16_hi", 12, 0, 12, k(0), 2, false, false, false));
        b.extend(mubuf("buffer_load_dword", 26, 0, 28, k(0), 0, false, true, false)); // index v0
        b.push(vop1("v_mov_b32", 24, k(1)));
        b.extend(mubuf("buffer_atomic_add", 24, 6, 8, k(0), 8, true, false, true));
        b.extend([vop1("v_mov_b32", 14, k(63)), vop1("v_mov_b32", 15, k(20))]);
        b.extend(mubuf("buffer_atomic_cmpswap", 14, 6, 8, k(0), 8, true, false, true));
        b.extend([vop1("v_mov_b32", 16, LIT), 0xAB]);
        b.extend(mubuf("buffer_store_byte", 16, 6, 8, k(0), 1, true, false, false));
        b.extend([sop1("s_mov_b32", 20, LIT), 0x20000, sop1("s_mov_b32", 21, k(0))]);
        b.push(vop1("v_mov_b32", 18, k(0)));
        b.extend(global("global_load_dword", 17, 18, 0, 20, 4, false));
        b.extend([vop1("v_mov_b32", 22, LIT), 0x2000C, vop1("v_mov_b32", 23, k(0)), vop1("v_mov_b32", 25, k(1))]);
        b.extend(global("global_atomic_add", 19, 22, 25, 125, 0xFFC, true)); // offset -4
        let prefix = b.clone();
        b.extend(store_s(16, 0));
        b.extend(store_s(17, 1));
        b.extend(store_s(18, 2));
        b.extend(store_s(19, 3));
        let regs = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12];
        for (slot, r) in regs.iter().enumerate() {
            b.extend(store(*r, 4 + slot as u32));
        }
        b.extend(store(26, 15));
        let mut tail = Vec::new();
        for (slot, r) in [24, 14, 17, 19].iter().enumerate() {
            tail.extend(store(*r, slot as u32));
        }
        // The atomics' results go in a second run's slots.
        let mut mem2 = mem.clone();
        run_in(&b, false, 8, &[0x30000, 0], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let scalars: Vec<u32> = (0..4).map(|s| out(&mem, s, 0)).collect();
        assert_eq!(scalars, [11, 0, 13, 0]);
        for lane in 0..8u32 {
            let got: Vec<u32> = (0..regs.len() as u32).map(|s| out(&mem, 4 + s, lane)).collect();
            let want = [
                if lane < 4 { 10 + lane } else { 0 },
                f(1.0),
                0,
                0,
                f(1.0),
                f(-1.0),
                f(1.0),
                f(1.0),
                0xFFFF,
                0xFFFF_FF80,
                0xFFFF_1234,
            ];
            assert_eq!(got, want, "lane {lane}");
            assert_eq!(out(&mem, 15, lane), [10, 12][..].get(lane as usize).copied().unwrap_or(0), "indexed, lane {lane}");
        }
        let words = |m: &Ranges| -> Vec<u32> {
            m.bytes(0x20000).expect("data").chunks(4).take(4).map(|c| u32::from_le_bytes(c.try_into().expect("4"))).collect()
        };
        // byte 1 of dword 0 stored; dword 2 added to 20, swapped to 63, then +8 by the global atomic.
        assert_eq!(words(&mem), [0xAB0A, 11, 71, 13]);
        let mut b2 = prefix;
        b2.extend(tail);
        run_in(&b2, false, 8, &[0x30000, 0], &mut mem2).unwrap_or_else(|e| panic!("{e}"));
        for lane in 0..8u32 {
            let got: Vec<u32> = (0..4).map(|s| out(&mem2, s, lane)).collect();
            assert_eq!(got, [12 + lane, if lane == 0 { 20 } else { 63 }, 11, 63 + lane], "atomics, lane {lane}");
        }
    }

    /// LDS across the waves of a group, read after `s_barrier`: wave32 (two
    /// waves) and wave64.
    #[test]
    fn lds_with_barriers_atomics_and_cross_lane_ops() {
        for wave64 in [false, true] {
            let mut b = Vec::new();
            b.extend(ds("ds_write_b32", 0, 100, 0, 0, 0, 0));
            b.extend([sopp("s_waitcnt", 0), sopp("s_barrier", 0)]);
            b.extend([vop2("v_sub_nc_u32", 2, LIT, 100), 252]);
            b.extend(ds("ds_read_b32", 3, 2, 0, 0, 0, 0));
            b.extend(ds("ds_read2_b32", 4, 100, 0, 0, 0, 1));
            b.push(sopp("s_barrier", 0));
            b.extend([vop1("v_mov_b32", 6, LIT), 256, vop1("v_mov_b32", 7, k(1))]);
            b.extend(ds("ds_add_rtn_u32", 8, 6, 7, 0, 0, 0));
            b.extend(ds("ds_swizzle_b32", 9, 0, 0, 0, 0x1F, 0x04));
            b.push(vop2("v_add_nc_u32", 10, k(4), 100));
            b.extend(ds("ds_bpermute_b32", 11, 10, 0, 0, 0, 0));
            b.push(sopp("s_barrier", 0));
            b.extend([vop1("v_mov_b32", 14, k(64)), vop1("v_mov_b32", 15, k(7))]);
            b.extend(ds("ds_cmpst_rtn_b32", 13, 6, 14, 15, 0, 0));
            for (slot, r) in [3, 4, 5, 8, 9, 11, 13].iter().enumerate() {
                b.extend(store(*r, slot as u32));
            }
            let mut mem = Ranges::default();
            run_in(&b, wave64, 64, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
            for t in 0..64u32 {
                let got: Vec<u32> = (0..7).map(|s| out(&mem, s, t)).collect();
                let want = [63 - t, t, if t == 63 { 0 } else { t + 1 }, t, t ^ 1, (t & 32) + (t + 1) % 32, if t == 0 { 64 } else { 7 }];
                assert_eq!(got, want, "wave64 {wave64}, thread {t}");
            }
        }
    }

    #[test]
    fn compute_abi_puts_group_ids_and_thread_ids_where_rsrc2_says() {
        // 4 user SGPRs, group id x/y/z, thread-group info, 3 thread id VGPRs.
        let rsrc2 = 4 << 1 | 1 << 7 | 1 << 8 | 1 << 9 | 1 << 10 | 2 << 11;
        let words = [
            vec![
                vop3("v_lshl_add_u32", 101, [v(1), k(2), v(0)])[0],
                vop3("v_lshl_add_u32", 101, [v(1), k(2), v(0)])[1],
            ],
            vop3("v_lshl_add_u32", 101, [v(2), k(3), v(101)]).to_vec(),
            vec![vop2("v_lshlrev_b32", 101, k(2), 101)],
            vop3("v_lshl_or_b32", 8, [v(1), k(4), v(0)]).to_vec(),
            vop3("v_lshl_or_b32", 8, [v(2), k(8), v(8)]).to_vec(),
            vec![
                sop2("s_lshl_b32", 20, 5, k(4)),
                sop2("s_or_b32", 20, 20, 4),
                sop2("s_lshl_b32", 21, 6, k(8)),
                sop2("s_or_b32", 20, 20, 21),
                sop2("s_lshl_b32", 21, 7, k(12)),
                sop2("s_or_b32", 20, 20, 21),
                sop2("s_lshl_b32", 22, 5, k(1)),
                sop2("s_add_u32", 22, 22, 4),
                sop2("s_lshl_b32", 22, 22, k(8)),
            ],
            vop3("v_lshl_or_b32", 9, [20, k(12), v(8)]).to_vec(),
            mubuf("buffer_store_dword", 9, 101, 0, 22, 0, true, false, false).to_vec(),
            vec![ENDPGM],
        ]
        .concat();
        let p = native(&words, false, [4, 2, 2], rsrc2);
        let mut mem = Ranges::default();
        mem.map(OUT, vec![0; (SLOTS * 256 * 4) as usize]);
        let stats = run_compute(&Dispatch { program: &p, user_sgprs: out_vsharp().to_vec(), groups: [2, 3, 1] }, &mut mem)
            .unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(stats.waves, 6);
        for (gx, gy) in (0..3).flat_map(|y| (0..2).map(move |x| (x, y))) {
            for t in 0..16u32 {
                let (x, y, z) = (t % 4, t / 4 % 2, t / 8);
                let sys = gx | gy << 4 | 1 << 12;
                assert_eq!(out(&mem, gx + 2 * gy, t), x | y << 4 | z << 8 | sys << 12, "group ({gx}, {gy}), thread {t}");
            }
        }
    }

    #[test]
    fn unmodelled_names_what_is_not_modelled() {
        let decode = |words: &[u32]| {
            let code: Vec<u8> = words.iter().chain(&[ENDPGM]).flat_map(|w| w.to_le_bytes()).collect();
            gfx10::decode(&code).expect("decode")[0].clone()
        };
        assert_eq!(unmodelled(&decode(&[vop2("v_add_f32", 0, v(1), 2)]), false), None);
        assert_eq!(unmodelled(&decode(&store(1, 0)), true), None);
        // image_sample_lz v[0:3], v[4:5], s[8:15], s[16:19] dmask:0xf dim:2D;
        // image_sample (implicit derivatives) is refused.
        let sample = decode(&[0xF09C_0F08, 0x0082_0004]);
        assert_eq!(sample.name(), Some("image_sample_lz"));
        assert_eq!(unmodelled(&sample, false), None);
        let implicit = unmodelled(&decode(&[0xF080_0F08, 0x0082_0004]), false);
        assert_eq!(implicit.as_deref(), Some("image_sample (implicit derivatives)"));
        // image_load v[0:3], v[4:5], s[8:15] dmask:0xf dim:2D unorm: what the
        // T# says counts only when it runs; without unorm it is refused.
        let load = decode(&[0xF000_1F08, 0x0002_0004]);
        assert_eq!(load.name(), Some("image_load"));
        assert_eq!(unmodelled(&load, false), None);
        assert_eq!(unmodelled(&decode(&[0xF000_0F08, 0x0002_0004]), false).as_deref(), Some("image_load without unorm"));
        // A wrong number of user SGPRs is the caller's mistake, named.
        let p = native(&[ENDPGM], false, [1, 1, 1], 2 << 1);
        let e = run_compute(&Dispatch { program: &p, user_sgprs: vec![0], groups: [1, 1, 1] }, &mut Ranges::default());
        assert!(matches!(e, Err(Error::Unsupported { .. })), "{e:?}");
    }

    /// `s[at..at+4]` set to `words`.
    fn sgprs_to(at: u32, words: [u32; 4]) -> Vec<u32> {
        (0..4).flat_map(|i| [sop1("s_mov_b32", at + i, LIT), words[i as usize]]).collect()
    }

    fn refused(body: &[u32], threads: u32, mem: &mut Ranges) -> String {
        match run_in(body, false, threads, &[], mem) {
            Err(Error::Unsupported { what, .. }) => what,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_byte_packed_from_a_float_is_it_rounded_to_nearest_even_and_saturated() {
        let body = |x: f32| {
            let mut b = vec![vop1("v_mov_b32", 1, LIT), x.to_bits(), vop1("v_mov_b32", 2, LIT), 0xAABB_CCDD];
            b.extend(vop3("v_cvt_pk_u8_f32", 3, [v(1), k(1), v(2)]));
            b.extend(store(3, 0));
            b
        };
        for (x, byte) in [(225.00002, 225), (6.5, 6), (7.5, 8), (255.5, 255), (300.0, 255), (-1.0, 0), (f32::NAN, 0)] {
            assert_eq!(out(&run(&body(x), false, 1), 0, 0), 0xAABB_00DD | byte << 8, "{x}");
        }
    }

    #[test]
    fn unaligned_typed_accesses_and_atomics_are_refused() {
        let mut mem = Ranges::default();
        let mov = |r: u32, x: u32| [vop1("v_mov_b32", r, LIT), x];
        // At an address not a multiple of min(size, 4), in range or not.
        let cases: Vec<Vec<u32>> = vec![
            [&mov(2, 0)[..], &mubuf("buffer_atomic_add", 1, 2, 0, k(1), 0, true, false, false)].concat(),
            [&mov(2, 0x7FFF_FFF2)[..], &mubuf("buffer_atomic_add", 1, 2, 0, k(0), 0, true, false, false)].concat(),
            mtbuf("tbuffer_load_format_x", 4, 0, 0, 22, 2, false).to_vec(),
        ];
        for body in &cases {
            let what = refused(body, 1, &mut mem);
            assert!(what.starts_with("unaligned"), "{what}");
        }
        // Lane 1 at byte 2 is refused; with only lane 0 enabled it is not.
        let mut b = vec![vop2("v_lshlrev_b32", 2, k(1), 0)];
        b.extend(mubuf("buffer_atomic_add", 1, 2, 0, k(0), 0, true, false, false));
        assert!(refused(&b, 2, &mut mem).starts_with("unaligned"));
        b.insert(0, sop1("s_mov_b32", EXEC_LO, k(1)));
        run_in(&b, false, 2, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        // Typed accesses of 1-byte elements have no alignment.
        run_in(&mtbuf("tbuffer_load_format_x", 5, 0, 0, 1, 1, false), false, 1, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn unaligned_untyped_accesses_take_the_exact_bytes() {
        // The output view's last 256 bytes (past the slots) hold 1, 2, 3, ...
        let size = (SLOTS * 256 * 4) as usize;
        let tail = size - 256;
        let mut bytes = vec![0u8; size];
        for (i, b) in bytes[tail..].iter_mut().enumerate() {
            *b = (i + 1) as u8;
        }
        let dword = |at: usize| u32::from_le_bytes(std::array::from_fn(|k| (at + k).checked_sub(tail).map_or(0, |i| (i + 1) as u8)));
        let mut mem = Ranges::default();
        mem.map(OUT, bytes);
        let mov = |r: u32, x: u32| [vop1("v_mov_b32", r, LIT), x];
        let mut b: Vec<u32> = [
            &mov(1, tail as u32)[..],
            &mubuf("buffer_load_dwordx2", 2, 1, 0, k(0), 31, true, false, false),
            &mubuf("buffer_load_dword", 4, 1, 0, k(0), 2, true, false, false),
            &mubuf("buffer_load_ushort", 5, 1, 0, k(0), 3, true, false, false),
            // the second dword runs past the view's end: 0 whole
            &mubuf("buffer_load_dwordx2", 6, 1, 0, k(0), 250, true, false, false),
            &mov(8, 0xAABB_CCDD),
            &mubuf("buffer_store_dword", 8, 1, 0, k(0), 101, true, false, false),
            &mov(10, OUT as u32 + tail as u32 + 1),
            &mov(11, 0),
            &global("global_load_dword", 9, 10, 0, 125, 0, false),
        ]
        .concat();
        for (slot, r) in [2, 3, 4, 5, 6, 7, 9].iter().enumerate() {
            b.extend(store(*r, slot as u32));
        }
        run_in(&b, false, 1, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got: Vec<u32> = (0..7).map(|s| out(&mem, s, 0)).collect();
        let t = tail;
        assert_eq!(got, [dword(t + 31), dword(t + 35), dword(t + 2), dword(t + 3) & 0xFFFF, dword(t + 250), 0, dword(t + 1)]);
        let b = mem.bytes(OUT).expect("output");
        assert_eq!(b[t + 100..t + 106], [101, 0xDD, 0xCC, 0xBB, 0xAA, 106]);
    }

    #[test]
    fn scalar_buffer_loads_bound_strided_buffers_and_ignore_low_address_bits() {
        let mut mem = Ranges::default();
        mem.map(0x20000, (100u32..164).flat_map(|x| x.to_le_bytes()).collect());
        // 8 records of 16 bytes, and 256 bytes, whatever OOB_SELECT says.
        for oob in 0..4 {
            let strided = vsharp(0x20000, 16, 8, [4, 5, 6, 7], 0, oob);
            let linear = vsharp(0x20000, 0, 256, [4, 5, 6, 7], 0, oob);
            let mut b = sgprs_to(8, strided);
            b.extend(sgprs_to(12, linear));
            b.extend([sop1("s_mov_b32", 4, LIT), 0x20000, sop1("s_mov_b32", 5, k(0)), sop1("s_mov_b32", 6, k(2))]);
            b.extend(smem("s_buffer_load_dword", 16, 8, 4, 125)); // within 8 bytes: 101
            b.extend(smem("s_buffer_load_dword", 17, 8, 0x80, 125)); // past 8 * 16: 0
            b.extend(smem("s_buffer_load_dwordx2", 18, 12, 5, 125)); // byte 5 is byte 4: 101, 102
            b.extend(smem("s_buffer_load_dword", 20, 12, 0xFC, 125)); // the last dword: 163
            b.extend(smem("s_buffer_load_dword", 21, 12, 0x100, 125)); // past 256 bytes: 0
            b.extend(smem("s_load_dword", 22, 4, 2, 6)); // 2 and 2 both ignored: 100
            b.extend(smem("s_buffer_load_dwordx2", 23, 8, 0x7C, 125)); // records of 16: 131, 0
            for (slot, r) in [16, 17, 18, 19, 20, 21, 22, 23, 24].iter().enumerate() {
                b.extend(store_s(*r, slot as u32));
            }
            run_in(&b, false, 1, &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
            let got: Vec<u32> = (0..9).map(|s| out(&mem, s, 0)).collect();
            assert_eq!(got, [101, 0, 101, 102, 163, 0, 100, 131, 0], "OOB_SELECT {oob}");
        }
        // A swizzled V#, or offsets that carry: not said.
        let mut swizzled = vsharp(0x20000, 16, 8, [4, 5, 6, 7], 0, 0);
        swizzled[1] |= 1 << 31;
        let linear = vsharp(0x20000, 0, 256, [4, 5, 6, 7], 0, 0);
        for (v, offset, soffset) in [(swizzled, 0, 125), (linear, 2, 6)] {
            let mut b = sgprs_to(8, v);
            b.push(sop1("s_mov_b32", 6, k(2)));
            b.extend(smem("s_buffer_load_dword", 16, 8, offset, soffset));
            let what = refused(&b, 1, &mut mem);
            assert!(what.starts_with("s_buffer_load_dword"), "{what}");
        }
    }

    /// A wave starts with the registers nothing gives holding `rest`, and
    /// `nudge` moves the last place of what the hardware approximates (the
    /// reciprocal here), of nothing else.
    #[test]
    fn mixed_precision_fma_splits_only_the_selected_site() {
        struct Split;
        impl Memory for Split {
            fn read(&mut self, _: u64, _: &mut [u8]) -> Result<(), Fault> { unreachable!() }
            fn write(&mut self, _: u64, _: &[u8]) -> Result<(), Fault> { unreachable!() }
            fn split_sites(&self) -> &'static [usize] { &[8] }
        }
        // Both instructions compute x*x - 1 with the addend in the low half of v3.
        let mad = |dst| vop3p("v_fma_mix_f32", dst, [v(0), v(0), v(3)], 0, 4, [0, 0]);
        let words = [mad(1).as_slice(), &mad(2), &[0xF800_00C3, 0x0000_0201, ENDPGM]].concat();
        let program = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let x = 1.0 + 3.0 * f32::EPSILON;
        let start = Start { vgprs: vec![(0, vec![x.to_bits()]), (3, vec![0xbc00])], exec: 1, ..Start::default() };
        let out = run_wave(&program, &start, &mut [], &mut Split).unwrap().exports[0].lanes[0].1;
        assert_ne!(out[0], out[1]);
        assert_eq!(out[0], Some(x.mul_add(x, -1.0).to_bits()));
        assert_eq!(out[1], Some((x * x - 1.0).to_bits()));
    }

    #[test]
    fn a_wave_takes_the_rest_of_its_registers_and_a_nudge_of_approximate_results() {
        // v1 = 1 / v0, v2 = v0 * v0, v4 = s5; pos0 = (v1, v2, v3, v4).
        let words = [vop1("v_rcp_f32", 1, v(0)), vop2("v_mul_f32", 2, v(0), 0), vop1("v_mov_b32", 4, 5), 0xF800_00CF, 0x0403_0201, ENDPGM];
        let program = NativeProgram {
            stage: HwStage::Vs,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        // Memory that nudges approximate results, or takes multiply-adds
        // unfused, or legacy products plain.
        struct Taken(Ranges, i32, bool, bool);
        impl Memory for Taken {
            fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
                self.0.read(addr, out)
            }
            fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), Fault> {
                self.0.write(addr, data)
            }
            fn nudge(&self) -> i32 {
                self.1
            }
            fn unfused(&self) -> bool {
                self.2
            }
            fn plain(&self) -> bool {
                self.3
            }
        }
        let run = |rest: u32, nudge: i32| {
            let start = Start { vgprs: vec![(0, vec![3f32.to_bits()])], exec: 1, rest, ..Start::default() };
            let ran = run_wave(&program, &start, &mut [], &mut Taken(Ranges::default(), nudge, false, false)).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!((ran.exports.len(), ran.exports[0].target, ran.exports[0].offset), (1, 12, 12));
            ran.exports[0].lanes[0].1.map(|x| x.expect("enabled"))
        };
        let third = (1.0f32 / 3.0).to_bits();
        assert_eq!(run(0, 0), [third, 9f32.to_bits(), 0, 0]);
        assert_eq!(run(0x1234, 0), [third, 9f32.to_bits(), 0x1234, 0x1234]);
        assert_eq!(run(0, 1), [third + 1, 9f32.to_bits(), 0, 0]);
        assert_eq!(run(0, -1), [third - 1, 9f32.to_bits(), 0, 0]);
        // A fused multiply-add rounds once, an unfused one the product too.
        let (x, y) = (1.0 + 3.0 * f32::EPSILON, -1.0f32);
        let [f0, f1] = vop3("v_fma_f32", 1, [v(0), v(0), 243]);
        let fused = [f0, f1, 0xF800_00C1, 0x0000_0001, ENDPGM];
        let fused = NativeProgram { code: fused.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program.clone() };
        let ran = |unfused| {
            let start = Start { vgprs: vec![(0, vec![x.to_bits()])], exec: 1, ..Start::default() };
            run_wave(&fused, &start, &mut [], &mut Taken(Ranges::default(), 0, unfused, false)).unwrap().exports[0].lanes[0].1[0]
        };
        assert_eq!(ran(false), Some(x.mul_add(x, y).to_bits()));
        assert_eq!(ran(true), Some((x * x + y).to_bits()));
        assert_ne!(ran(false), ran(true));
        // Once, as the hardware: not twice (through an f64) nor by halves, as some C runtimes'
        // fmaf do (mingw's msvcrt one, which a cross build without the fma feature calls).
        let [g0, g1] = vop3("v_fma_f32", 1, [v(0), v(1), v(2)]);
        let three = [g0, g1, 0xF800_00C1, 0x0000_0001, ENDPGM];
        let three = NativeProgram { code: three.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program.clone() };
        for (a, b, c, once) in [(0x3F80_0800, 0x3F80_0800, 0x1780_0000, 0x3F80_1001), (0x3FFA_5F54, 0x3FEE_7A5D, 0x33F9_5269, 0x4069_3C4D)] {
            let start = Start { vgprs: vec![(0, vec![a]), (1, vec![b]), (2, vec![c])], exec: 1, ..Start::default() };
            let ran = run_wave(&three, &start, &mut [], &mut Taken(Ranges::default(), 0, false, false)).unwrap();
            assert_eq!(ran.exports[0].lanes[0].1[0], Some(once), "{a:#x} * {b:#x} + {c:#x}");
        }
        // A legacy product of 0 and an infinity is 0, in a plain run too where the translation
        // tests the zero (a factor it does not show finite), meeting nothing [`met`] says.
        let run_legacy = |code: &[u32], plain, x: u32| {
            let legacy = NativeProgram { code: code.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program.clone() };
            let start = Start { vgprs: vec![(0, vec![x])], exec: 1, ..Start::default() };
            run_wave(&legacy, &start, &mut [], &mut Taken(Ranges::default(), 0, false, plain)).unwrap().exports[0].lanes[0].1[0]
        };
        let tested = [vop2("v_mul_legacy_f32", 1, 128, 0), 0xF800_00C1, 0x0000_0001, ENDPGM];
        for plain in [false, true] {
            assert_eq!((run_legacy(&tested, plain, f32::INFINITY.to_bits()), met()), (Some(0), None));
        }
        // Of finite factors (0 and a converted integer) the translation takes the product plain:
        // a plain run's has the zero's sign.
        let plain = [vop1("v_cvt_f32_i32", 1, v(0)), vop2("v_mul_legacy_f32", 1, 128, 1), 0xF800_00C1, 0x0000_0001, ENDPGM];
        let minus5 = (-5i32) as u32;
        assert_eq!((run_legacy(&plain, false, minus5), run_legacy(&plain, true, minus5), met()), (Some(0), Some(0x8000_0000), None));
        // A call of the caller's routine loads its registers and goes on;
        // one of any other address outside the program is refused.
        let calls = [sop1("s_swappc_b64", 6, 6), vop2("v_mul_f32", 2, v(0), 0), 0xF800_00C3, 0x0000_0200, ENDPGM];
        let called = NativeProgram { code: calls.iter().flat_map(|w| w.to_le_bytes()).collect(), ..program.clone() };
        let at = 0x7FE0_0000_1000u64;
        let start = |routine| Start { sgprs: vec![(6, at as u32), (7, (at >> 32) as u32)], exec: 3, routine, ..Start::default() };
        let ran = run_wave(&called, &start(Some((at, vec![(0, vec![2f32.to_bits(), 3f32.to_bits()])]))), &mut [], &mut Ranges::default()).unwrap();
        assert_eq!(ran.exports[0].lanes, [(0, [Some(2f32.to_bits()), Some(4f32.to_bits()), None, None]), (1, [Some(3f32.to_bits()), Some(9f32.to_bits()), None, None])]);
        for routine in [None, Some((at + 4, Vec::new()))] {
            assert!(matches!(run_wave(&called, &start(routine), &mut [], &mut Ranges::default()), Err(Error::Unsupported { offset: 0, .. })));
        }
        for name in ["v_rcp_f32", "v_rcp_iflag_f32", "v_rsq_f32", "v_sqrt_f16", "v_exp_f32", "v_log_f32", "v_sin_f32", "v_cos_f64"] {
            assert!(approximate(name), "{name}");
        }
        for name in ["v_mul_f32", "v_fma_f32", "v_frexp_exp_i32_f32", "v_cvt_f32_i32", "v_floor_f32"] {
            assert!(!approximate(name), "{name}");
        }
    }

    /// The interpolation instructions read the lane's attribute channel:
    /// both halves give the provoking vertex's value whatever the weights
    /// (but a -0, whose sign a negative weight keeps), `mov` it or the +0
    /// of a difference; and an export says whether it carried the valid
    /// mask.
    #[test]
    fn interpolation_gives_each_lane_its_primitives_attribute_and_an_export_its_valid_mask() {
        let interp = |op: u32, dst: u32, attr: u32, chan: u32, src: u32| 0xC800_0000 | dst << 18 | op << 16 | attr << 10 | chan << 8 | src;
        // v2 = p1(v0, attr1.y), v2 = p2(v1, attr1.y); v3 = mov(p0, attr0.z); v4 = mov(p10, attr1.y); v5 = mov(p20, attr1.y).
        let words = [
            interp(0, 2, 1, 1, 0),
            interp(1, 2, 1, 1, 1),
            interp(2, 3, 0, 2, 2),
            interp(2, 4, 1, 1, 0),
            interp(2, 5, 1, 1, 1),
            0xF800_180F, // exp mrt0 v2, v3, v4, v5 done vm
            0x0504_0302,
            ENDPGM,
        ];
        let program = NativeProgram {
            stage: HwStage::Ps,
            wave64: false,
            vgprs: 8,
            layout: Vec::new(),
            used: Vec::new(),
            io: StageIo::None,
            code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        };
        let f = |x: f32| x.to_bits();
        let nan = 0x7FA0_1234;
        let attributes = vec![vec![[1, 2, nan, 4], [5, 6, 7, 8]], vec![[9, f(-0.0), 9, 9], [9, f(2.5), 9, 9]]];
        let run = |i: [f32; 2], j: [f32; 2], attributes: Vec<Vec<[u32; 4]>>| {
            let start = Start { vgprs: vec![(0, i.map(f).to_vec()), (1, j.map(f).to_vec())], exec: 3, rest: 0x77, attributes, ..Start::default() };
            run_wave(&program, &start, &mut [], &mut Ranges::default())
        };
        let ran = run([0.25, -3.0], [0.5, 1e30], attributes.clone()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((ran.exports.len(), ran.exports[0].target, ran.exports[0].done, ran.exports[0].vm), (1, 0, true, true));
        assert_eq!(ran.exports[0].lanes, [(0, [f(0.0), nan, 0, 0].map(Some)), (1, [f(2.5), 7, 0, 0].map(Some))]);
        // -0 + +0 i is -0 only while i (and j) are negative.
        let ran = run([-0.25, -3.0], [-0.5, -1e30], attributes.clone()).unwrap();
        assert_eq!(ran.exports[0].lanes[0].1[0], Some(f(-0.0)));
        // A weight that is not finite makes the sum NaN.
        let ran = run([f32::INFINITY, 1.0], [1.0, 1.0], attributes.clone()).unwrap();
        assert!(f32::from_bits(ran.exports[0].lanes[0].1[0].unwrap()).is_nan());
        assert_eq!(ran.exports[0].lanes[1].1[0], Some(f(2.5)));
        // What interpolation weighs must be finite, and the lane have it.
        let mut infinite = attributes.clone();
        infinite[1][1][1] = f(f32::INFINITY);
        assert!(matches!(run([0.0; 2], [0.0; 2], infinite), Err(Error::Unsupported { offset: 0, .. })));
        let mut short = attributes.clone();
        short[1].pop();
        assert!(matches!(run([0.0; 2], [0.0; 2], short), Err(Error::Unsupported { offset: 0, .. })));
        assert!(matches!(run([0.0; 2], [0.0; 2], attributes[..1].to_vec()), Err(Error::Unsupported { offset: 0, .. })));
        // An export without the bit says so.
        let plain = NativeProgram { code: [0xF800_0801u32, 0, ENDPGM].iter().flat_map(|w| w.to_le_bytes()).collect(), ..program.clone() };
        let ran = run_wave(&plain, &Start { exec: 1, ..Start::default() }, &mut [], &mut Ranges::default()).unwrap();
        assert!(ran.exports[0].done && !ran.exports[0].vm);
    }

    /// The 16-bit forms read the half of the lane's attribute channel that
    /// `high` names: `p1ll` gives it as an f32 and `p2` that, to f16, in the
    /// half of the destination op_sel[3] names, the other half kept.
    #[test]
    fn interpolation_of_16_bit_halves_gives_each_lane_its_attributes_half() {
        let attr = |a: u32, chan: u32, high: u32| a | chan << 6 | high << 8;
        // v2 = p1ll(attr1.y high, v0), v3.hi = p2(attr1.y high, v1, v2); v4 = p1ll(attr0.x low, v0), v5.lo = p2(attr0.x low, v1, v4).
        let mut words = Vec::new();
        words.extend(vop3("v_interp_p1ll_f16", 2, [attr(1, 1, 1), v(0), 0]));
        words.extend(vop3m("v_interp_p2_f16", 3, [attr(1, 1, 1), v(1), v(2)], M { opsel: 8, ..M::default() }));
        words.extend(vop3("v_interp_p1ll_f16", 4, [attr(0, 0, 0), v(0), 0]));
        words.extend(vop3("v_interp_p2_f16", 5, [attr(0, 0, 0), v(1), v(4)]));
        words.extend([0xF800_180F, 0x0504_0302, ENDPGM]); // exp mrt0 v2, v3, v4, v5 done vm
        let program = NativeProgram { stage: HwStage::Ps, wave64: false, vgprs: 8, layout: Vec::new(), used: Vec::new(), io: StageIo::None, code: words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let f = |x: f32| x.to_bits();
        let run = |attributes: Vec<Vec<[u32; 4]>>| {
            let vgprs = vec![(0, vec![f(0.25), f(-0.5)]), (1, vec![f(0.5), f(-1.0)]), (3, vec![0x1111_2222, 0x3333_4444]), (5, vec![0x5555_6666, 0x7777_8888])];
            run_wave(&program, &Start { vgprs, exec: 3, attributes, ..Start::default() }, &mut [], &mut Ranges::default())
        };
        // Lane 0: attr1.y's high half 0x3555, attr0.x's low half 2; lane 1: -0 (kept by the negative weights) and -2.
        let attributes = vec![vec![[0x3C00_4000, 9, 9, 9], [0xBC00_C000, 9, 9, 9]], vec![[9, 0x3555_0001, 9, 9], [9, 0x8000_7BFF, 9, 9]]];
        let ran = run(attributes.clone()).unwrap_or_else(|e| panic!("{e}"));
        let third = f16_to_f64(0x3555) as f32;
        assert_eq!(ran.exports[0].lanes, [(0, [f(third), 0x3555_2222, f(2.0), 0x5555_4000].map(Some)), (1, [f(-0.0), 0x8000_4444, f(-2.0), 0x7777_C000].map(Some))]);
        // What it weighs must be finite.
        let mut infinite = attributes.clone();
        infinite[1][1][1] = 0x7C00_0000;
        assert!(matches!(run(infinite), Err(Error::Unsupported { offset: 0, .. })));
    }

    /// The waves of a group run up to each `s_barrier` and wait there for the others: wave 1
    /// writes LDS before the barrier, and wave 0, which runs first, reads it after.
    #[test]
    fn a_groups_waves_meet_at_barriers() {
        let mut words = vec![sopc("s_cmp_eq_u32", 4, k(1)), sopp("s_cbranch_scc0", 2)];
        words.extend(ds("ds_write_b32", 0, 0, 1, 0, 0, 0));
        words.extend([sopp("s_barrier", 0)]);
        words.extend(ds("ds_read_b32", 2, 0, 0, 0, 0, 0));
        words.extend([0xF800_0201, 0x0000_0002, ENDPGM]); // exp param0 v2
        let program = NativeProgram { stage: HwStage::Ms, wave64: false, vgprs: 4, layout: Vec::new(), used: Vec::new(), io: StageIo::None, code: words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let start = |wave: u32| Start { sgprs: vec![(4, wave)], vgprs: vec![(0, vec![0]), (1, vec![7])], exec: 1, ..Start::default() };
        let mut lds = [0u8; 4];
        let ran = run_group(&program, &[start(0), start(1)], &mut lds, &mut Ranges::default()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ran[0].exports[0].lanes, [(0, [Some(7), None, None, None])], "wave 0 reads what wave 1 wrote before the barrier");
        // Without the barrier, wave 0 runs to its end first.
        let mut alone = program.clone();
        alone.code[16..20].copy_from_slice(&sopp("s_nop", 0).to_le_bytes());
        let ran = run_group(&alone, &[start(0), start(1)], &mut [0u8; 4], &mut Ranges::default()).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(ran[0].exports[0].lanes, [(0, [Some(0), None, None, None])]);
    }
}
