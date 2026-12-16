//! Rules for single programs, keyed by hash: what the general forms cannot give a program, and
//! what in its console code justifies the exception. The title is never updated, so a program's
//! code never changes and a rule here is for good. A rule belongs here when only that program
//! needs it; what many programs need is a rule of the translation itself.
//!
//! Three kinds of rule, each with the key available where it is consulted:
//!
//! - Replaced code ([`CODE`]): a stretch of the program's GFX10 code is swapped for other
//!   GFX10 code before the program is decoded (a program may have several such stretches),
//!   on a host of 32-lane waves or on every host as the rule says ([`replace_code`],
//!   consulted from [`crate::native::NativeProgram::patched_code`], which every translation
//!   path builds its IR from). What follows – IR, structurisation, lowering – then treats the
//!   program like any other. The key is the length and FNV-1a of the code, the only bytes
//!   that path holds.
//! - Lowering rules ([`Rules`], [`TABLE`]): what the lowering does differently for the
//!   program ([`rules`], entered in `emit` for every form tried). The key is the first 8
//!   bytes of the BLAKE3 hash of the container's `DXIL` part (the console code and its stage
//!   data): the 16 hex digits whose first 8 the `translate` tool prints as `~code` beside a
//!   container's `#hash`.
//!
//! - Rules by the program's own hash ([`Rule`], [`WHOLE`], [`IDLE_LDS_READS`], and the
//!   lowering lists [`ALIKE`], [`HALF_WAVE_LDS`], [`BATCHED_LANE_READS`], [`COUNTED_VIEWS`],
//!   [`CHOSEN_SAMPLERS`], [`OWN_BARRIERS`], [`ORDERED_VIEWS`], [`EXCHANGED_ADDS`],
//!   [`STRIPPED_GONE`]): a
//!   form chosen for the program in `emit`, or a lowering detail ([`rule`], [`idle_lds_reads`],
//!   [`lowering`], [`stripped_gone`]: the lists' analyses are general, the lists say for which
//!   programs they are on). The key is the hash a program is known by ([`hash`]): the first 16 hex digits of the BLAKE3 of
//!   its container, which the saved shaders, the logs and the crash reports name it with.
//!
//! Containers that differ only around the code share either of the first two keys, so such a
//! rule holds for each of them; a rule of the third kind is for the one container.

use crate::dxbc::{Container, FourCC};
use crate::ir::Reg;

/// A stretch of one program's code replaced by other code.
pub(crate) struct Code {
    /// The key: the length in bytes and the FNV-1a (64-bit) of the program's GFX10 code as
    /// stored, which is what is replaced. (Containers that differ only around the code share a
    /// rule.)
    pub len: usize,
    pub fnv: u64,
    /// The bytes replaced, `from..to`: `words`, then `s_nop` up to `to`.
    pub from: usize,
    pub to: usize,
    pub words: &'static [u32],
    /// Whether the rule holds on every host, or only on one of 32-lane waves (code that has
    /// no form there; a host with the console's waves runs the title's code as it is).
    pub every_host: bool,
}

/// The table.
pub(crate) const CODE: &[Code] = include!("by_hash/code.rs");

/// The replacement of CS_DefragHeap_ComputeRelocations' scan (0xcc..0x5dc), for the two builds
/// of the program in [`CODE`]: see the comment of the first.
const DEFRAG_SCAN: &[u32] = include!("by_hash/defrag_scan.rs");

const S_NOP: u32 = 0xBF80_0000;

/// The rules of [`CODE`] for a program's GFX10 code as stored, on this host, in the table's
/// order: a program may have several, each a stretch of its own.
fn code_rules(code: &[u8]) -> impl Iterator<Item = &'static Code> {
    let (len, fnv) = (code.len(), code_key(code));
    CODE.iter()
        .filter(|r| r.every_host || super::host_uses_wave32())
        .filter(move |r| r.len == len && r.fnv == fnv)
}

/// `code` (a program's GFX10 code as stored) with what [`CODE`] replaces in that program on
/// this host.
pub(crate) fn replace_code(code: &mut [u8]) {
    let rules: Vec<&Code> = code_rules(code).collect();
    for rule in rules {
        let words = rule.words.iter().copied().chain(std::iter::repeat(S_NOP));
        for (at, word) in (rule.from..rule.to).step_by(4).zip(words) {
            code[at..at + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
}

/// The FNV-1a (64-bit) of a program's code as stored: with the code's length, the key of a
/// [`Code`] rule.
pub fn code_key(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A longer finite limit for one pixel loop, keyed by the unpatched
/// code and the destination of its backward branch. Only these headers
/// have reproduced terminating runs of 129 to 240 passes. Keep the
/// normal bound for other loops, including others in the same shader.
pub fn extended_pixel_loop(code: &[u8]) -> Option<(usize, u32)> {
    const LOOPS: &[(usize, u64, usize)] = &[
        (7872, 0x9eae4d80fd6bdcf4, 0x3a0), // 1e9c686eb2a4a178
        (14656, 0x324b41aa97ea2a52, 0x2cf8), // 2d688b3b582b8352
        (7424, 0x3a39dc1c2807bd11, 0x1108), // 41199df1fa943ef4
        (832, 0x8dcbda3bf141feb8, 0x1d0), // 467e87cc8691a377
        (1216, 0x72a096e0709b0eda, 0x280), // 497bb737ca8f97a6
        (6336, 0xd08684ddf352d0c1, 0xcb8), // 791a92afb55bdaf6
        (7680, 0x0300a5eac1d5396c, 0x11c8), // 80c81625ed7b681d
        (1216, 0x298a0dd0497bff97, 0x280), // 9c3ef7535f6276e9
        (12160, 0x611527a2edf60359, 0x2a0), // 9ffd73352d4b7f71
        (832, 0x8ef316e9ad1b1c54, 0x1d0), // a8c15d25bd5372b5
        (15168, 0x846a2fdd040395a9, 0x2eb8), // b0b1393933688a5a
        (7872, 0xc34fbf5a23bbbcce, 0x3a0), // bd3765b1e7caa91f
        (7232, 0xaee86e2c6d22a086, 0x398), // d9b95f2e50d28746
        (7296, 0x057b555df9a61ca4, 0x1068), // f9c8ce960c057cf3
    ];
    let mut candidates = LOOPS.iter().filter(|&&(len, _, _)| len == code.len()).peekable();
    candidates.peek()?;
    let key = code_key(code);
    let &(_, _, header) = candidates.find(|&&(_, hash, _)| hash == key)?;
    Some((header, 256))
}

/// What is overridden for one program. The default overrides nothing.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Rules {
    /// Registers whose values coming into a join over one of its edges the console never
    /// reads ([`Unread`]): the lowering takes those edges for dead (`Lower::live_edges`), so a
    /// value without a host form there stops nothing. The entry's comment says why no lane
    /// that comes that way reads them.
    pub unread: &'static [Unread],
}

/// Registers no lane carries to a read over one edge into a join: the join's and the
/// predecessor's block, each by the offset of its first instruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Unread {
    pub join: usize,
    pub from: usize,
    pub regs: &'static [Reg],
}

/// (code hash, the saved container and the program's name, what is overridden).
const TABLE: &[(u64, &str, Rules)] = include!("by_hash/rules.rs");

/// The key of the program in `c`: see the module notes. None without a `DXIL` part.
fn key(c: &Container) -> Option<u64> {
    let code = c.part(FourCC::DXIL)?.data;
    let hash = blake3::hash(code);
    let mut first = [0u8; 8];
    first.copy_from_slice(&hash.as_bytes()[..8]);
    Some(u64::from_be_bytes(first))
}

/// The rules of the program in `c`.
pub(super) fn rules(c: &Container) -> Rules {
    let Some(key) = key(c) else {
        return Rules::default();
    };
    let Some(row) = TABLE.iter().find(|row| row.0 == key) else {
        return Rules::default();
    };
    row.2
}

thread_local! {
    /// The rules of the program being emitted on this thread ([`enter`]).
    static CURRENT: std::cell::Cell<Rules> =
        const { std::cell::Cell::new(Rules { unread: &[] }) };
}

/// Restores the rules that held before [`enter`] when dropped.
pub(super) struct Entered(Rules);

impl Drop for Entered {
    fn drop(&mut self) {
        CURRENT.set(self.0);
    }
}

/// Makes `rules` the current ones on this thread until the result is dropped: the lowering
/// reads them ([`current`]) for every form of the program it tries.
pub(super) fn enter(rules: Rules) -> Entered {
    Entered(CURRENT.replace(rules))
}

/// The rules of the program being emitted on this thread; none outside [`enter`].
pub(super) fn current() -> Rules {
    CURRENT.get()
}

/// What is done differently for a program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rule {
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form. For a program whose wave is its unit of work (a tile, a probe):
    /// each half-wave on its own would compute half-tile results.
    WaveWide,
    /// A console wave64 compute program on a host of 32-lane waves: before any other form
    /// for such a host, the program as the console runs it with every thread carrying two
    /// console lanes (`lane_pairs` in the parent module). A host wave then is a whole console
    /// wave and gives the wave-wide values itself: no group barrier, no group memory but the
    /// dword the host waves count themselves with. The entry's comment names the wave-wide
    /// values and why each half-wave's own would be wrong.
    LanePairs,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: before any approximate form, the program as the console runs it. The
    /// per-lane branches around its wave-wide values are taken by the whole console wave
    /// (`widen` in the parent module, on the program with every skip left in), and the two
    /// host waves exchange those values through group memory. The entry's comment names the
    /// wave-wide values and why each half-wave's own would be wrong.
    ///
    /// Unlike [`Rule::WaveWide`] it is tried after the exact forms, with the resources
    /// (waterfall proofs) tracked on the per-lane form of the program and with the lowering's
    /// rules for console branches (`lower::with_console_branches`: lane loops kept whole in
    /// their regions, values made of scalars read without an exchange).
    ConsoleBranches,
    /// A console wave64 compute program whose thread group is one console wave, on a host of
    /// 32-lane waves: the program as it is, with the per-lane branches around its cross-lane
    /// code taken by the whole console wave (`widen` in the parent module) and the two host
    /// waves exchanging through group memory – before the forms that leave skips out and
    /// before any approximate form – and its first-lane reads of values made of scalars alone
    /// given as what each thread's scalars make (`lower::with_made`, `made`), with no
    /// exchange. For a program whose wave is its unit of work: each half-wave on its own would
    /// compute half-wave results.
    ///
    /// Not `emit`'s own wave-wide form, which starts from the program with its skips left
    /// out: there a wave with no lane in EXEC walks into loops the console never enters with
    /// EXEC empty, and a loop left by a VCC test (`s_cbranch_vccz` back while no lane's compare
    /// holds) never ends, since no lane's compare can hold. It runs to the iteration limit
    /// with every group barrier inside it, which is what stood on the card in four runs
    /// (`ptfx_CS_lightAtlas_Sprite`, 0x3898..0x612c, entered with the skip at 0x377c gone).
    WaveWideMade,
    /// A console wave64 compute program on a host of 32-lane waves whose only wave-wide values
    /// are the allocation idiom's (`lower::wave_local` proves it, or the rule does nothing):
    /// before any other form, each host wave as a wave of its own (`lower::with_local_waves`).
    /// Each host wave counts its own lanes and reserves its own slots with its own atomic add:
    /// no group barrier and no group memory but the dword the host waves count themselves with.
    /// For a program whose first form translates, with the two host waves exchanging lane masks
    /// and the reservation's base through group memory, and loses one host wave's slots on a
    /// host: the entry's comment says what was seen.
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

/// Programs whose LDS reads stay inside the group's memory in the lanes outside EXEC
/// (`lower::with_idle_lds_reads`). Each of them runs on a host of 32-lane waves in a form that
/// leaves skips or early-outs out, so that every lane walks to the group barriers its LDS
/// accesses need; the lanes the console keeps out of a region then stand at its `ds_read`s
/// with whatever their address registers last held (the places of each program with its
/// entries).
// The same holds for every program that reads LDS under a guard; the rule is by hash only so
// that the other programs' translations stay as they are.
const IDLE_LDS_READS: &[u64] = include!("by_hash/idle_lds_reads.rs");

/// Whether the program with hash `h` is one of [`IDLE_LDS_READS`].
pub(super) fn idle_lds_reads(h: u64) -> bool {
    IDLE_LDS_READS.contains(&h)
}

/// Programs that are one console wave per group and keep wave-uniform data in VGPRs: the
/// lowering asks [`super::alike`] what every lane of the console wave holds alike and which
/// blocks the wave reaches together, instead of the plainer `lower::lane_uniform` and
/// `lower::all_lane_blocks`. A first-lane read of a value alike in every lane is then the
/// lane's own value (no exchange), and a branch on such values is one the wave takes
/// together (the two host waves can meet behind it).
const ALIKE: &[u64] = include!("by_hash/alike.rs");

/// Programs whose LDS is read and written in one lane-branch region that only lanes of one
/// half of the console wave enter (`lower::lds_meetings` with the lane's number): one host wave
/// holds all of them, and the halves meet before and after the region.
const HALF_WAVE_LDS: &[u64] = include!("by_hash/half_wave_lds.rs");

/// Programs whose lane reads (`v_readlane_b32` at a lane of the other host wave, in a block
/// every lane runs) that stand together in one block share their two group barriers, one LDS
/// dword each (`Lower::lane_reads`).
const BATCHED_LANE_READS: &[u64] = include!("by_hash/batched_lane_reads.rs");

/// Programs that load a 4-dword buffer view from their table only to read its record count
/// (dword 2) as a number, and use the view for nothing else (`Lower::descriptor_data`): the
/// count is the host view's size over the stride of the program's used-resource entry, as for
/// a view an instruction uses.
const COUNTED_VIEWS: &[u64] = include!("by_hash/counted_views.rs");

/// Programs whose immediate sampler is one of two constants by the branch the wave took
/// (`Lower::chosen_samplers`): each constant gets a static sampler of its own, the sample is made
/// with each at the same place and coordinates, and each channel is taken from the sample of the
/// edge the wave came into the join by. The host has no sampler handle that control flow picks
/// (neither a phi nor a select of handles), so the program does not translate otherwise. What
/// the console code does, and the places of each program: with the entries.
const CHOSEN_SAMPLERS: &[u64] = include!("by_hash/chosen_samplers.rs");

/// Programs of several console waves per group, on a host of 32-lane waves, whose LDS needs no
/// barrier beyond the console's own when each host wave runs as a wave of its own (local waves,
/// `lower::with_local_waves`): between two of the console's `s_barrier`s, every LDS dword that
/// one lane writes and another lane reads is touched only by atomics, or by one lane alone. The
/// two host waves of a console wave then keep every order the program relies on without the
/// group barriers a console wave split in two otherwise gets before its LDS accesses
/// (`lower::lds_meetings`), and the wave-wide values are the allocation idiom's, whose
/// reservation may be an atomic add on a counter in LDS (`lower::wave_local`), shared by the
/// whole group as a buffer counter is by every group. These programs' local waves reserve no
/// exchange dwords. (The host waves' own count, `wave_base`, keeps its barrier in the prologue.)
///
/// The number is the LDS the program's own arrays take, in dwords (the console allocates in
/// 512-byte steps): the dword the host waves count themselves with (`wave_base`) goes after it,
/// inside the 32 KiB a host group may have. Every form of the program gets its LDS cut to that
/// number, so the program must not reach past it: say in the entry what bounds its addresses.
const OWN_BARRIERS: &[(u64, u32)] = include!("by_hash/own_barriers.rs");

/// Pixel programs whose unordered views are all rasterizer ordered on the console (its
/// primitive-ordered section, which waits for the earlier overlapping waves before it reads
/// and writes them): every UAV handle of the program is declared rasterizer ordered
/// (`Shader::heap_handle`). What in the console code shows which views the section orders:
/// with the entries.
const ORDERED_VIEWS: &[u64] = include!("by_hash/ordered_views.rs");

/// Compute programs whose LDS atomic adds (`ds_add_u32`, `ds_add_rtn_u32`) are emitted as a
/// compare-exchange loop on the dword (`lower::Lower::lds_exchanged_add`) instead of an
/// `atomicrmw add`: the same value stored, the same old value returned, for a host driver that
/// refuses the pipeline of the program with the atomic add. What the program adds and what
/// the driver refuses: with the entries.
const EXCHANGED_ADDS: &[u64] = include!("by_hash/exchanged_adds.rs");

/// Keep float-only register joins in float form. Even bit-preserving changes
/// can affect driver contraction and scheduling. Enable only for programs with
/// exact observed console outputs. The standard material resolve emits the same
/// DXIL for both host widths (20 seeds, four modes in resolve_check), as does
/// the linear depth mesh program (64 seeds on Radeon and GeForce). The wave32
/// caustics translation has 512 exact cases in caustics_check. Other programs
/// use 16-seed shader-diff comparisons on wave32 hosts.
const FLOAT_JOINS: &[u64] = &[
    0x230256e20bfd61ab,
    0x34fb51b8a0312e82,
    0x3a087a87f2a2ad3c,
    0x6cc4dd2e026e8f28,
    0x7558b9ba071bd644,
    0x7bc466dd33edf290,
    0x9b330a4c15bc3e97,
    0xa2e172ba6276727a,
    0xa8e5e4f020801f78,
    0xb273015e88a8230c,
    0xc98d45f9c0757861,
    0xdb875f50a166bd91,
    0xf0c7efd2aceb2aaa,
    0xff2afa5e9a460ff0,
];

/// A vote assigns the two full host waves their halves of one console wave.
/// Both translations passed the 16-seed console comparison on a wave32 target.
const TWO_WAVE_VOTE: &[u64] = &[
    0x2f03a2df10503cef,
    0x660814153af43185,
    0xa64f464c720ebaed,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum MirrorScale {
    Wide([usize; 2]),
    Float([usize; 2]),
}

/// The lowering details switched on for one program. The default switches nothing on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lowering {
    /// [`ALIKE`].
    pub alike: bool,
    /// Use the two-wave form for water transmission even on wave64 adapters.
    pub water_wave32: bool,
    /// Preserve the four-tap history sum in PS_WaterUpdateWet.
    pub wet_sum: bool,
    /// Keep the last two products in ptfx param5.y separate.
    pub particle_sum: bool,
    /// Round normalized shadow samples to nearest before filtering.
    pub shadow_mask_rne: bool,
    /// Keep packed half texture coordinates through sampling in pedestrian prepasses.
    pub ped_uv_rtz: bool,
    /// Refine the two viewport reciprocals used to address the depth image.
    pub histogram_depth: bool,
    /// Correct occlusion bounds and projected depths before pyramid reduction.
    pub occlusion_depth: bool,
    /// Keep luminance bin centers and the final log ratio from drifting low.
    pub histogram_luminance: bool,
    /// Refine the timestep reciprocal that limits shallow-water velocity.
    pub water_timestep: bool,
    /// Round the packed state fed back by CS_UpdateProjDecalTrails.
    pub decal_trail_rne: bool,
    /// Preserve input rounding and the order of the Gaussian blur taps.
    pub alpha_blur: bool,
    /// Round the packed probe coefficients consumed by another spatial pass.
    pub probe_filter_rne: bool,
    /// Guard the six dependent samples in the two heat haze passes.
    pub heat_haze: bool,
    /// Clamp negative trail-map neighbor coordinates before conversion to uint.
    pub trail_coords: bool,
    /// Keep the four clamped gather samples in console addition order.
    pub trail_readback: bool,
    /// Cable and hair geometry also need accurate angles before exporting vertices.
    pub bvh_angles: bool,
    /// The second normalization of a decoded BVH vertex can round onto a midpoint.
    pub unpack_normal: bool,
    /// Refine roots and reciprocals for vertex positions and screen-probe geometry.
    pub skin_roots: bool,
    /// Keep normalized directions from shortening the emitted particle vector.
    pub particle_roots: bool,
    /// Dynamic mesh emitters rotate before normalizing the direction.
    pub dynamic_particle: bool,
    /// Preserve the projected coordinates of two mirrored mesh variants.
    pub mirror_frame: bool,
    /// Matrix rows with mixed fusion on native Windows mesh draws.
    pub mesh_projection: &'static [usize],
    /// Reciprocal scales for the two projected mirror coordinates.
    pub mirror_scale: Option<MirrorScale>,
    /// Tangent sine and cosine, then the two deformation cosines on Wine.
    pub skin_frame: Option<[usize; 4]>,
    /// Schedule vertex exports inside the active vertex branch.
    pub pedestrian: bool,
    /// Scope bin loads and increments share R32_UINT views.
    pub scope_bins: bool,
    /// Reconstruct weather volume depth before the strict region test.
    pub weather_depth: bool,
    /// Refine the denominator of the alpha transmission blend.
    pub transmission_weight: bool,
    /// Luminance-based weights in the 13-tap bloom filter.
    pub bloom_weights: bool,
    /// Refine temporal filter weights and protect the native alpha neighborhood.
    pub temporal_static: bool,
    /// Use explicit quad reads for the early composite downsample.
    pub composite_quad: bool,
    /// Refine a square root feeding a color or distance on Wine.
    pub length_sqrt: Option<usize>,
    /// The two square roots encoding strand material on G-buffer target 2.
    pub hair_sqrt: Option<[usize; 2]>,
    /// Preserve the multiply-add order for projected decal hit interpolation.
    pub pre_skin_hit: bool,
    /// Preserve the WaterSim seed hash and refine its input coordinates.
    pub water_seed: bool,
    /// A cube-coordinate reciprocal feeds the star twinkle hash.
    pub star_hash: bool,
    /// Refine the reciprocal feeding the packed dust normal.
    pub dust_normal: bool,
    /// Correct the near-unit reciprocal root before wet decal normal cancellation.
    pub wet_normal: bool,
    /// Refine the reciprocal before the wet underwater skin blend.
    pub wet_skin: bool,
    /// Refine the wet decal view and surface normalization.
    pub wet_decal: bool,
    /// Keep the underwater dust decal projection stable on skin.
    pub dust_skin: bool,
    /// Projection near zero selects the full default weathering decal.
    pub default_decal: bool,
    /// Preserve the small projection residual in Octa parameter six.
    pub octa_projection: bool,
    /// Preserve small VFX texture rotations near a whole turn.
    pub vfx_rotation: bool,
    /// Preserve the direction and distance in reflection ray prepasses.
    pub ray_prepass: bool,
    /// Refine the interior color reciprocal and preserve FMad order on Wine.
    pub interior_color: bool,
    /// Preserve the miss shader's FMads and refine its ray direction and attenuation.
    pub ray_miss: bool,
    /// Refine the voxel resolve's ray direction and attenuation.
    pub voxel_resolve: bool,
    /// Preserve volumetric miss attenuation and scattering weights.
    pub volumetric_miss: bool,
    /// The unmasked glare passes derive sample offsets from a sine hash.
    pub glare_jitter: bool,
    /// Keep the cutscene water patch decoder f32 FMAs fused.
    pub patch_decode: bool,
    /// Refine the logarithm and preserve NaN signs in packed probe endpoints.
    pub probe_endpoints: bool,
    /// Normalization and constraint projection in the spline estimate.
    pub spline_estimate: bool,
    /// The footage dissolve compares the fractional part of 127507 times a cosine.
    /// Refine its color reciprocals too. The original draws showed a shift toward zero.
    pub dissolve: bool,
    /// [`HALF_WAVE_LDS`].
    pub halves: bool,
    /// [`BATCHED_LANE_READS`].
    pub batch: bool,
    /// Track both sides of nested pixel branches before the fire normal swizzles.
    pub fire_swizzle: bool,
    /// [`COUNTED_VIEWS`].
    pub counted: bool,
    /// [`CHOSEN_SAMPLERS`].
    pub chosen_samplers: bool,
    /// [`OWN_BARRIERS`]: the dwords of LDS the program's own arrays take.
    pub own_barriers: Option<u32>,
    /// [`ORDERED_VIEWS`].
    pub ordered_views: bool,
    /// [`EXCHANGED_ADDS`].
    pub exchanged_adds: bool,
    /// [`FLOAT_JOINS`].
    pub float_joins: bool,
    /// [`TWO_WAVE_VOTE`].
    pub two_wave_vote: bool,
    /// Recompute expressions to shorten live ranges and reduce register pressure.
    pub recompute: bool,
    /// Keep the raw load types chosen during lowering.
    pub keep_raw_types: bool,
    /// Refine shadow square roots for wave32 translations.
    pub shadow_sqrt: bool,
    /// Share per-factor zero checks and refine material resolve square roots.
    pub material_resolve: bool,
    /// Flush subnormal scalar material flags in the two-layer resolve.
    pub layered_resolve: bool,
    /// Refine the reciprocal of the weight sum and share zero checks.
    pub mesh_depth: bool,
    /// Reflective caustics needs refined roots and reciprocals on the wave32 path.
    pub caustics: bool,
    /// Prove the skinning stride alignment after joins are filled and refine the reciprocal roots.
    pub skinning: bool,
    /// Run the two 8 by 8 parts of the cascade tile one after the other.
    pub serial_cascade: Option<Cascade>,
    /// Table view containing a scalar unsigned UAV: user-data index and table dword.
    pub uint_buffer: Option<(u8, u32)>,
}

/// The two flag tests that need a console-wide branch, and the number of
/// single-use exchanges reserved per 8×8 band in the shadow tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cascade {
    pub branches: [usize; 2],
    pub exchanges: u32,
}

static NVIDIA_WINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set alongside the host wave width before translating or opening shader caches.
/// The NVIDIA Wine path preserves the fused arithmetic used by the pedestrian mesh.
pub fn set_nvidia_wine(enabled: bool) {
    NVIDIA_WINE.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

fn pedestrian_mesh(h: u64, nvidia_wine: bool, wave32: bool) -> bool {
    h == 0xf1b5cf2ca8935bc7 && nvidia_wine && wave32
}

/// The lowering details of the program with hash `h`.
pub(super) fn lowering(h: u64) -> Lowering {
    let dynamic_particle = matches!(h,
        0x18d957e62926ed3e | 0x407eca669212d400 | 0x57f1b81de55c2842
        | 0x5e3dd99e0f067aee | 0x9fe711566bec0d0a | 0xae0deeafe219c15c
    );
    let pedestrian = pedestrian_mesh(
        h,
        NVIDIA_WINE.load(std::sync::atomic::Ordering::Relaxed),
        super::host_uses_wave32(),
    );
    Lowering {
        alike: ALIKE.contains(&h),
        // The RX 7900 XTX produces incorrect volume texels in the
        // wave64 form. The wave32 lowering synchronizes the two halves
        // around the LDS depth reduction and the subsequent lane reads.
        particle_sum: matches!(h, 0x44a6539ff8525b85 | 0x980d5878e50db14d),
        ped_uv_rtz: matches!(h,
            0x052a80146cc1b286
            | 0x05db8a177bb66526
            | 0x0c599e61fa4582ab
            | 0x192c80f67b746956
            | 0x1e44c0cc2ee23081
            | 0x22e569172a071c2f
            | 0x255521fd05391ece
            | 0x2a41d0f8d45ecfc1
            | 0x2e051b57acc689d1
            | 0x2e08a590fb9b7748
            | 0x321c06c964d563a0
            | 0x35c7e4da770a7405
            | 0x49f21687300c63e4
            | 0xd2aa6845b5aa168e
            | 0xd31e97fde671abe0
            | 0xdc71b12deb1427cd
            | 0xe4c62b64e7214e8c
            | 0xe513b24aeaae6aeb
            | 0xe6e3b0d21343808e
            | 0xeabc072e4b4f32ae
            | 0xf2870c65cf916da2
            | 0xf4813c7f045a7900
            | 0xfa7e7cc07a9e4136
            | 0xfcaa91a837300204
        ) && super::lower::under_wine() && super::host_uses_wave32(),
        shadow_mask_rne: matches!(h, 0xa7ea75e2653e54d1 | 0x0ea6fac38d096770),
        histogram_luminance: matches!(h, 0x647d1f745d5a8a3a | 0xe622b718b6d9b057)
            && super::lower::under_wine(),
        histogram_depth: h == 0x214cae4f6e1ef745,
        occlusion_depth: matches!(h,
            0x142dd782c6bed4ac | 0x42683eebec081520 | 0x446b7f0228988447 |
            0x5c2a6b23f101c148 | 0x9364301927f489d0 | 0xb2fbb4bf83182e3c |
            0xb7ce97cc1bcf6e5b | 0xc2a5c61008f8c2aa | 0xc2feb7c3d36d4eff |
            0xd7321db45f9b9ec5 | 0xde460401bbd12c39 | 0xec68a4e805ecba26),
        water_timestep: matches!(h, 0x4548cef90aedb117 | 0xa90923c87088d4db),
        decal_trail_rne: h == 0x42b9793b4aab6445,
        dissolve: matches!(h, 0x007e40d70587a1b1 | 0x01fa5b1074b01cb5 | 0x1136c06c01ccc8d2 | 0x5214cf552d1db684 | 0x91a682a820e3c128),
        // All three average horizontal pairs, then vertical pairs, and
        // only the top-left pixel writes the quarter-scaled result.
        composite_quad: matches!(h, 0x648649ea01675fc3 | 0x1965252b040ab7a1 | 0x6866a329e6c04b06)
            && !super::lower::under_wine(),
        length_sqrt: match h {
            // Interior resolves export the length alongside packed radiance.
            0x631d7f5bc2692fd2 => Some(104768),
            0xe82463dae16a79ee => Some(104864),
            0xd46dfa0a902264ca => Some(101164),
            _ if !super::lower::under_wine() => None,
            0x92de40dda7e00876 | 0xbb0b52ae3e1a1780 => Some(33816),
            // Volumetric misses subtract this length before clamping the weight.
            0x47ab71a31354a7c6 => Some(2720),
            0x06bb6e728c7c99bf => Some(2264),
            0xc12ca3ba812789a5 | 0xf19d891fc6c59c34 => Some(33764),
            _ => None,
        },
        hair_sqrt: match h {
            0x0ce887704e52e51d => Some([3960, 4236]),
            0x4454eab1bf64eca9 => Some([4396, 4716]),
            _ => None,
        },
        pre_skin_hit: h == 0xa00c43b1ea2a7955 && super::lower::under_wine(),
        water_seed: h == 0x1ca2cb0b96ae8daf,
        wet_skin: h == 0x32b625e06f106d8c,
        wet_decal: h == 0x33076f25f1436137,
        dust_skin: h == 0xbc4241ef52a0fcea,
        default_decal: h == 0xb3fab6a7f39d1a6a,
        wet_normal: h == 0x979be1a39ef9a780,
        dust_normal: h == 0x19b016f8eefc8642,
        ray_miss: h == 0x06bb6e728c7c99bf && super::lower::under_wine(),
        volumetric_miss: h == 0x47ab71a31354a7c6 && super::lower::under_wine(),
        voxel_resolve: h == 0x3257f01e42c55983 && super::lower::under_wine(),
        interior_color: h == 0x9aa61fc93f91d095
            || (h == 0x5dc7c4abc75d1545 && super::lower::under_wine()),
        ray_prepass: matches!(h,
            0x7168dd781ca7efb9 | 0xd2b169b82f67ec5b | 0xedb8e66237fc38e6
            | 0x049459e0c78e0d50 | 0x11276d0c8bbe180a
        ) && super::lower::under_wine(),
        vfx_rotation: matches!(h, 0x5688b9f5564497f0 | 0x9c1c4d2e5a85fb46),
        octa_projection: matches!(h, 0x2c4d89e197c8d862 | 0x6177c7e549659db2 | 0x6298b7be286f8d88 | 0x3e7798eea89d629b | 0x45f081396c2c59ba) && super::lower::under_wine(),
        patch_decode: h == 0x13bb8f0b03f87385 && !super::lower::under_wine(),
        probe_endpoints: h == 0x5f371dd102a2f5da,
        glare_jitter: matches!(h, 0x691ab0d539b9f51e | 0x1fce7acf22f4114c | 0x09232bae5a0a5570 | 0x33752667e35cad09 | 0x357225cb9dbd788c | 0x839fde69821ee364 | 0x736a6cca2e05cb59 | 0x5760126ef26add10),
        star_hash: h == 0x6e750a37b1da6949,
        spline_estimate: h == 0xdeec5fb86d9cc5f3,
        transmission_weight: matches!(h, 0x1253722eb1910893 | 0x816603f9afe82213),
        bloom_weights: h == 0xc50fa56473d9f0cc,
        temporal_static: h == 0xefbcf9dafcf131b4,
        weather_depth: h == 0x30be1c5169fd2b15,
        scope_bins: matches!(h, 0x9db68c456da0163f | 0xd1cdaec01e134e40 | 0xe4a6014f583d79c2),
        unpack_normal: h == 0x64fe9fa3cb71d57f && super::lower::under_wine(),
        bvh_angles: matches!(h, 0x81dc252c4d183e30 | 0x6b39336022e5e663 | 0x72f552f4553fb5f9)
            && super::lower::under_wine(),
        dynamic_particle,
        mirror_scale: match h {
            0xe88c2d331b2376e1 if !super::lower::under_wine() => Some(MirrorScale::Wide([0x558, 0x56c])),
            0xa3f4ebd9b4493142 | 0xedba2c5eef751fb0 if !super::lower::under_wine() => Some(MirrorScale::Wide([0x608, 0x61c])),
            0xfe14a1f16ccff2d8 if !super::lower::under_wine() => Some(MirrorScale::Float([0x7b4, 0x7d0])),
            _ => None,
        },
        mesh_projection: match h {
            _ if super::lower::under_wine() => &[],
            0x3f102cae1c241ae5 => &[
                1240, 1248, 1256, 2328, 2360, 2372, 2420, 2432, 2464, 2556, 2572, 2580,
                2588, 2608, 2640, 2700, 2704, 2708, 2712, 2736, 2740, 2744, 2748, 2888, 2916,
            ],
            0xa449e8c47a442875 | 0xb9bb40b4bea988e6 => &[
                1248, 1264, 1272, 2608, 2676, 2728, 2736, 2808, 2840, 2860, 2908, 2912,
                2940, 2968, 2980, 3040, 3044, 3048, 3052, 3072, 3076, 3080, 3084,
            ],
            0xa9dd1f73ef4babbe => &[
                1248, 1264, 1272, 2596, 2632, 2636, 2724, 2728, 2732, 2740, 2748, 2756,
                2844, 2848, 2908, 2932, 2936, 2984, 2996, 3000, 3016, 3020, 3040,
            ],
            0xbc7fd4d29d5de09a => &[
                1248, 1264, 1272, 2616, 2712, 2716, 2756, 2772, 2820, 2872, 2876, 2880,
                2936, 2940, 2964, 2980, 2984, 2988, 3004, 3056, 3060, 3076, 3088, 3096, 3112,
            ],
            _ => &[],
        },
        mirror_frame: matches!(h, 0xc471b8f4967d296a | 0xe87d225c40a2134f) && !super::lower::under_wine(),
        particle_roots: dynamic_particle || (super::lower::under_wine() && matches!(h,
            0x06cf47dbd76827cd | 0x9662515112a3f961 | 0xcd5aaf9ca7c2d8ee | 0xdf3cf10a274e26ca
        )),
        // In these mirror transforms a split product can cancel a
        // direction before normalization or perturb the projected
        // position on native D3D. The two VFX skin shaders can
        // also reverse a direction when only the roots are refined.
        skin_roots: h == 0xaff8936db59182b7 || (!super::lower::under_wine() && matches!(h,
            0xad3ebf5a32697b31 | 0xb96ce7d1e01afdc3 | 0xc0d2ab7d937f4004 | 0xd7b729bd3b94ac74
            | 0xb3df887001d925d3 | 0xd317da6658992597 | 0xd5036e9e92676385
            | 0xd6fd58f70eb75962 | 0xeaf415e139719207 | 0xfb744e6bf8eca8bf
            | 0x02dc306d313c9be8 | 0x14481b4d1a73ce01 | 0x1be8fa895bf3745f | 0x22a6006aa817d9ed
            | 0x3eafdd633a58842c | 0x56e619ad6d8fcbf4 | 0x5a7715ebba7ac820 | 0x6fb22305383ad210
            | 0x86e6d703ee192f8c | 0xd194505ad1a5b5ea
        )) || (super::lower::under_wine() && matches!(h,
            0x3a79195f06d3ed85 | 0x12eae112b559091c | 0x2bba29bbd7c019bc | 0xa1d865bdfb3559eb
            | 0x24f989b98dcb03f0 | 0xa97f7e8b86eb064f | 0x36e010b53acffd77
            | 0x53af89c0e1dccd2a | 0xc0105b973dae7e43
            | 0x207bf7d2f14a87e6 | 0x2cb480030989538a | 0x90a0692af4320129 | 0x64fe9fa3cb71d57f
            | 0x81dc252c4d183e30 | 0x6b39336022e5e663 | 0x72f552f4553fb5f9
            // Screen-probe weights feed integer coordinates and packed
            // normals. The request shaders use the same roots for distances.
            | 0x93c42f4f7bda58eb | 0xaff1236477734c5c | 0xcb6adcc6da2613ff
            // BVH attribute stores pack the projected normal and tangent angle.
            // Rounding near a sign change can flip the tangent by half a turn.
            | 0x023439f44041b689 | 0x3cf39f4495b908d0 | 0x4518151afe8c6c09 | 0x60b09004fef7f2f1
            | 0x71ab19b0a4669299 | 0x75bd00da58a1615c | 0x77edaab306206e9a | 0x827b309e779552d7
            | 0x82a2ad6d07417d36 | 0x8f9eb68d0c6dd5cf | 0x904e7a51e3fab26c | 0x96d1ef386a0ddcfb
            | 0x9db486cee396e315 | 0x9ffcaff533995118 | 0xb5a672a450b321e2
            | 0xb8e420aac4197681 | 0xc7213dc64c67638b | 0xc7aef9c89f12051f | 0xc968414adaaeb93d
            | 0xca2c77616107b128 | 0xcb90a66c7fe122aa | 0xcd34b8dd52ee5c0c | 0xd28b4922384831fe
            | 0xd3022ba8427bc72c | 0xdd24ff46af3ae6ee | 0xe06a21f3cea46973 | 0xf16876929fa64f9f
        )),
        pedestrian,
        skin_frame: match h {
            _ if pedestrian => Some([0x69c, 0x6a8, 0x4798, 0x5508]),
            0xfb332f777bae57fb => Some([0x9b40, 0x9b4c, 0xb5a0, 0xc258]),
            0xebe4e53f031f5249 => Some([0x9f10, 0x9f1c, 0xbac4, 0xc774]),
            0x512416d975ace48b => Some([0x8f3c, 0x8f48, 0xe2d0, 0xef88]),
            0xaf2fa61072fabb44 => Some([0x930c, 0x9318, 0xe804, 0xf4b4]),
            0xa31407f77c16d796 => Some([0x5e04, 0x5e10, 0x1061c, 0x112e0]),
            _ => None,
        }.filter(|_| pedestrian || super::lower::under_wine()),
        trail_readback: h == 0x4123439386c806cb,
        trail_coords: h == 0xd5cb9b9e4bae6429,
        heat_haze: matches!(h, 0x2c2075d881142585 | 0x731a39171b568298),
        probe_filter_rne: h == 0x09b5889f51b2bf19,
        alpha_blur: matches!(h, 0x3d002bca51069e01 | 0xf753697c1c03772b),
        wet_sum: h == 0x3a006d62d81ca297,
        water_wave32: matches!(h, 0x6871d6e4b3ac9a10 | 0x5dc3b25986622949 | 0xa10179ab7eda0dc3),
        halves: HALF_WAVE_LDS.contains(&h),
        batch: BATCHED_LANE_READS.contains(&h),
        fire_swizzle: h == 0xef3c26559cad6bc2,
        counted: COUNTED_VIEWS.contains(&h),
        chosen_samplers: CHOSEN_SAMPLERS.contains(&h),
        own_barriers: OWN_BARRIERS.iter().find(|e| e.0 == h).map(|e| e.1),
        ordered_views: ORDERED_VIEWS.contains(&h),
        exchanged_adds: EXCHANGED_ADDS.contains(&h),
        float_joins: FLOAT_JOINS.contains(&h),
        two_wave_vote: TWO_WAVE_VOTE.contains(&h),
        // CS_GenerateShadowMasks_HairOnly on RTX 5090 uses 168 registers instead of 214.
        // One ray resolve also benefits (220 to 195). In another, keeping raw
        // load types saves registers (196 to 168) and recomputing does little.
        recompute: matches!(h, 0x0a5ecfee6b79e13b | 0xa47d0bb7c7e1e8ca),
        serial_cascade: match h {
            0xbe6ce5d849d51127 => Some(Cascade { branches: [0x8a90, 0x8ad8], exchanges: 51 }),
            0x922e1d0ee1e19a85 => Some(Cascade { branches: [0xadf8, 0xae40], exchanges: 55 }),
            _ => None,
        },
        skinning: h == 0x3a79195f06d3ed85,
        caustics: h == 0x34fb51b8a0312e82,
        mesh_depth: h == 0x7558b9ba071bd644,
        material_resolve: h == 0x230256e20bfd61ab,
        layered_resolve: h == 0x9a6eb0b35e956927,
        shadow_sqrt: h == 0x922e1d0ee1e19a85,
        keep_raw_types: matches!(h, 0x9a6eb0b35e956927 | 0x230256e20bfd61ab),
        // The shadow and raster classifiers access packed tile flags through R32_UINT.
        uint_buffer: matches!(h, 0x9991e29feaa26e3e | 0x67353810417f6c19 | 0x4e9b58cc637d9272)
            .then_some((4, 480)),
    }
}

thread_local! {
    /// The lowering details of the program being emitted on this thread ([`enter_lowering`]).
    static LOWERING: std::cell::Cell<Lowering> =
        const { std::cell::Cell::new(Lowering {
            alike: false,
            water_wave32: false,
            wet_sum: false,
            particle_sum: false,
            shadow_mask_rne: false,
            ped_uv_rtz: false,
            histogram_depth: false,
            occlusion_depth: false,
            histogram_luminance: false,
            water_timestep: false,
            decal_trail_rne: false,
            heat_haze: false,
            trail_coords: false,
            trail_readback: false,
            skin_frame: None,
            pedestrian: false,
            skin_roots: false,
            particle_roots: false,
            dynamic_particle: false,
            mirror_frame: false,
            mesh_projection: &[],
            mirror_scale: None,
            bvh_angles: false,
            unpack_normal: false,
            probe_filter_rne: false,
            alpha_blur: false,
            scope_bins: false,
            weather_depth: false,
            composite_quad: false,
            length_sqrt: None,
            hair_sqrt: None,
            pre_skin_hit: false,
            water_seed: false,
            dust_normal: false,
            wet_normal: false,
            wet_skin: false,
            wet_decal: false,
            dust_skin: false,
            default_decal: false,
            ray_miss: false,
            volumetric_miss: false,
            voxel_resolve: false,
            interior_color: false,
            ray_prepass: false,
            vfx_rotation: false,
            octa_projection: false,
            glare_jitter: false,
            patch_decode: false,
            probe_endpoints: false,
            star_hash: false,
            spline_estimate: false,
            transmission_weight: false,
            bloom_weights: false,
            temporal_static: false,
            dissolve: false,
            halves: false,
            batch: false,
            fire_swizzle: false,
            counted: false,
            chosen_samplers: false,
            own_barriers: None,
            ordered_views: false,
            exchanged_adds: false,
            float_joins: false,
            two_wave_vote: false,
            recompute: false,
            keep_raw_types: false,
            shadow_sqrt: false,
            material_resolve: false,
            layered_resolve: false,
            skinning: false,
            serial_cascade: None,
            caustics: false,
            mesh_depth: false,
            uint_buffer: None,
        }) };
}

/// Restores the details that held before [`enter_lowering`] when dropped.
pub(super) struct EnteredLowering(Lowering);

impl Drop for EnteredLowering {
    fn drop(&mut self) {
        LOWERING.set(self.0);
    }
}

/// Makes `l` the current details on this thread until the result is dropped: the lowering
/// reads them ([`current_lowering`]) for every form of the program it tries.
pub(super) fn enter_lowering(mut l: Lowering) -> EnteredLowering {
    let wave32 = super::host_uses_wave32();
    if !wave32 {
        l.serial_cascade = None;
    }
    l.shadow_sqrt &= wave32;
    l.layered_resolve &= wave32;
    l.material_resolve |= l.layered_resolve;
    l.float_joins |= l.layered_resolve;
    // With the numerical corrections, recomputing reduces the RTX 5090
    // register count from the original 86 to 79 in the caustics pass.
    l.skinning &= wave32;
    l.caustics &= wave32;
    l.recompute = (l.recompute && wave32) || l.caustics || l.skinning;
    l.keep_raw_types &= wave32 || l.material_resolve;
    l.float_joins &= wave32 || l.material_resolve || l.mesh_depth;
    EnteredLowering(LOWERING.replace(l))
}

/// The lowering details of the program being emitted on this thread; none outside
/// [`enter_lowering`].
pub(super) fn current_lowering() -> Lowering {
    LOWERING.get()
}

/// Programs whose stripped forms (`ir::without_early_outs`, `ir::without_skips`, alone or under
/// the wave-wide branches) keep each `s_cbranch_execz` they leave out as a mark, and keep a wave
/// that has no lane left there from what the console does not run behind it (`ir::gone_on`,
/// `lower::Lower::gone`): at an early-out it ends; behind a skip it loads and stores nothing and
/// leaves every loop at its next test. What in the console code asks for it: with the entries.
///
/// Keyed by hash so that no other program reaches the code: CS_ClusterLightsWorldSpace
/// (d3e5b737ea7cc150), whose APPROXIMATE local-waves form also leaves early-outs out, chose
/// another form with it and stays as it was.
pub(super) const STRIPPED_GONE: &[u64] = include!("by_hash/stripped_gone.rs");

/// Whether the program with hash `h` is one of [`STRIPPED_GONE`].
pub(super) fn stripped_gone(h: u64) -> bool {
    STRIPPED_GONE.contains(&h)
}

/// The hash `c` is known by, as a number (its 16 hex digits).
pub(super) fn hash(c: &Container) -> u64 {
    let h = blake3::hash(c.raw);
    u64::from_be_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// The rule for the program with hash `h`, if it has one.
pub(super) fn rule(h: u64) -> Option<Rule> {
    WHOLE.iter().find(|e| e.0 == h).map(|e| e.1)
}

/// [`rules_for`] of a program no table names.
pub const NO_RULES: [u8; 32] = [0; 32];

/// The rules by hash that apply to the program in `container`, as one digest of their values
/// (not of their source text, so that a comment or the order of a table's entries changes
/// nothing): what each lookup above gives for it, the same lookups [`super::translate`]
/// consults, and whether [`super::sites`] lists it ([`super::sites::feed`]), each in a canonical
/// encoding behind a tag of its own; [`NO_RULES`] when none applies. The shader cache keys
/// each translation on it (`larp-gpu` `shader_cache`), and the tables' data files
/// (`by_hash/`) are not among the translator's sources ([`crate::sources`]): an
/// entry edited, added or removed changes the key of the programs it applies to and of no
/// other. What an entry's fields mean is this file's and the lowering's code, which are.
pub fn rules_for(container: &[u8]) -> [u8; 32] {
    let Ok(c) = Container::parse(container) else {
        return NO_RULES;
    };
    let h = hash(&c);
    let mut f = Feed(blake3::Hasher::new());
    let mut any = false;
    // [`CODE`], by the code of the program `translate` builds from
    // (`NativeProgram::patched_code`), on this host
    let program = super::translated_program(&c).ok();
    for rule in program.iter().flat_map(|p| code_rules(&p.code)) {
        let Code { len, fnv, from, to, words, every_host } = rule;
        f.u64(1);
        f.usize(*len);
        f.u64(*fnv);
        f.usize(*from);
        f.usize(*to);
        f.list(words, |f, &w| f.u32(w));
        f.bool(*every_host);
        any = true;
    }
    if let Some((header, limit)) = program.as_ref().and_then(|p| extended_pixel_loop(&p.code)) {
        f.u64(30);
        f.usize(header);
        f.u32(limit);
        any = true;
    }
    // [`TABLE`], by the code's key
    let r = rules(&c);
    if r != Rules::default() {
        let Rules { unread } = r;
        f.u64(2);
        f.list(unread, |f, u| {
            let Unread { join, from, regs } = u;
            f.usize(*join);
            f.usize(*from);
            f.list(regs, |f, &r| f.reg(r));
        });
        any = true;
    }
    // [`WHOLE`]
    if let Some(rule) = rule(h) {
        f.u64(3);
        f.u64(match rule {
            Rule::WaveWide => 0,
            Rule::LanePairs => 1,
            Rule::ConsoleBranches => 2,
            Rule::WaveWideMade => 3,
            Rule::LocalWaves => 4,
        });
        any = true;
    }
    // the lowering lists
    let l = lowering(h);
    if l != Lowering::default() {
        let Lowering {
            fire_swizzle,
            probe_endpoints, pedestrian,
            dynamic_particle, mirror_frame, mesh_projection, mirror_scale,
            water_wave32, wet_sum, particle_sum, ped_uv_rtz, shadow_mask_rne, occlusion_depth, histogram_depth, histogram_luminance, water_timestep, decal_trail_rne, alpha_blur, probe_filter_rne, heat_haze, trail_coords, trail_readback, skin_frame, skin_roots, particle_roots, bvh_angles, unpack_normal, scope_bins, weather_depth, transmission_weight, bloom_weights, temporal_static, composite_quad, length_sqrt, hair_sqrt, pre_skin_hit, water_seed, star_hash, dust_normal, wet_normal, wet_skin, wet_decal, dust_skin, default_decal, ray_miss, voxel_resolve, volumetric_miss, interior_color, ray_prepass, octa_projection, vfx_rotation, patch_decode, glare_jitter, spline_estimate, dissolve, alike, halves, batch, counted, chosen_samplers, own_barriers, ordered_views, exchanged_adds, uint_buffer,
            float_joins, two_wave_vote, recompute, keep_raw_types, shadow_sqrt, material_resolve, layered_resolve, mesh_depth, caustics, skinning, serial_cascade,
        } = l;
        f.u64(4);
        for on in [alike, halves, batch, counted, chosen_samplers] {
            f.bool(on);
        }
        match own_barriers {
            None => f.u64(0),
            Some(dwords) => {
                f.u64(1);
                f.u32(dwords);
            }
        }
        if fire_swizzle {
            f.u64(0x66697265);
        }
        if particle_sum {
            f.u64(19);
        }
        if ped_uv_rtz {
            f.u64(0x706564757601);
        }
        if shadow_mask_rne {
            f.u64(21);
        }
        if histogram_luminance {
            f.u64(0x6c756d01);
        }
        if occlusion_depth {
            f.u64(0x6f636301);
        }
        if histogram_depth {
            f.u64(22);
        }
        if water_timestep {
            f.u64(23);
        }
        if decal_trail_rne {
            f.u64(24);
        }
        if dissolve {
            f.u64(0x6469737302);
        }
        if spline_estimate {
            f.u64(0x73706c69);
            f.bool(super::lower::under_wine());
        }
        if composite_quad {
            f.u64(0x7175616403);
        }
        if let Some(pc) = length_sqrt {
            f.u64(0x70656473);
            f.u64(pc as u64);
        }
        if let Some(pc) = hair_sqrt {
            f.u64(0x68616972);
            for offset in pc { f.u64(offset as u64); }
        }
        if pre_skin_hit {
            f.u64(0x70736874);
        }
        if water_seed {
            f.u64(if super::lower::under_wine() { 0x77736532 } else { 0x77736534 });
        }
        if default_decal {
            f.u64(if super::lower::under_wine() { 0x646563616c01 } else { 0x646563616c02 });
        }
        if dust_skin {
            f.u64(if super::lower::under_wine() { 0x64736b31 } else { 0x64736b32 });
        }
        if wet_decal {
            f.u64(if super::lower::under_wine() { 0x77646531 } else { 0x77646532 });
        }
        if wet_skin {
            f.u64(if super::lower::under_wine() { 0x77736b31 } else { 0x77736b32 });
        }
        if wet_normal {
            f.u64(0x7765746e);
        }
        if dust_normal {
            f.u64(0x64757374);
        }
        if ray_miss {
            f.u64(0x726d6973);
        }
        if volumetric_miss {
            f.u64(0x76657870);
        }
        if voxel_resolve {
            f.u64(0x76726573);
        }
        if interior_color {
            f.u64(0x696e7463);
        }
        if ray_prepass {
            f.u64(0x7270726501);
        }
        if vfx_rotation {
            f.u64(0x7666787201);
        }
        if octa_projection {
            f.u64(0x6f637461);
        }
        if patch_decode {
            f.u64(0x706174636801);
        }
        if probe_endpoints {
            f.u64(0x70726f62654e02);
        }
        if glare_jitter {
            f.u64(0x676c6172);
        }
        if star_hash {
            f.u64(if super::lower::under_wine() { 0x73746172 } else { 0x73746173 });
            f.bool(super::lower::under_wine());
        }
        if temporal_static {
            f.u64(0x74656d71);
            f.bool(super::lower::under_wine());
        }
        if transmission_weight {
            f.u64(0x7472616e01);
        }
        if bloom_weights {
            f.u64(29);
        }
        if weather_depth {
            f.u64(27);
        }
        if scope_bins {
            f.u64(26);
        }
        if unpack_normal {
            f.u64(0x62766802);
        }
        if bvh_angles {
            f.u64(0x62766801);
        }
        match mirror_scale {
            Some(MirrorScale::Wide(_)) => f.u64(0x6d697273636101),
            Some(MirrorScale::Float(_)) => f.u64(0x6d697273636102),
            None => {}
        }
        if !mesh_projection.is_empty() {
            f.u64(0x6d70726a09);
        }
        if mirror_frame {
            f.u64(0x6d6972726f7202);
        }
        if particle_roots {
            f.u64(if dynamic_particle { 0x70617274727103 } else { 0x70617274727102 });
        }
        if skin_roots {
            f.u64(if super::lower::under_wine() { 0x736b696e02 } else { 0x736b696e04 });
        }
        if pedestrian {
            f.u64(0x7065646d65736801);
        }
        if let Some(site) = skin_frame {
            f.u64(0x736b696e01);
            for pc in site { f.usize(pc); }
        }
        if trail_readback {
            f.u64(0x747261696c7262);
        }
        if trail_coords {
            f.u64(33);
        }
        if heat_haze {
            f.u64(32);
        }
        if probe_filter_rne {
            f.u64(31);
        }
        if alpha_blur {
            f.u64(25);
        }
        if wet_sum {
            f.u64(17);
        }
        if water_wave32 {
            f.u64(11);
        }
        f.bool(ordered_views);
        f.bool(exchanged_adds);
        if float_joins {
            f.u64(9);
        }
        if keep_raw_types {
            f.u64(13);
        }
        if let Some(tile) = serial_cascade {
            f.u64(0x6361736301);
            for pc in tile.branches { f.u64(pc as u64); }
            f.u64(u64::from(tile.exchanges));
        }
        if skinning {
            f.u64(20);
        }
        if caustics {
            f.u64(18);
        }
        if mesh_depth {
            f.u64(16);
        }
        if layered_resolve {
            f.u64(34);
        }
        if material_resolve {
            f.u64(15);
        }
        if shadow_sqrt {
            f.u64(14);
        }
        if recompute {
            f.u64(12);
        }
        if two_wave_vote {
            f.u64(10);
        }
        if let Some((user_data, dword)) = uint_buffer {
            f.u64(8);
            f.u64(u64::from(user_data));
            f.u32(dword);
        }
        any = true;
    }
    if idle_lds_reads(h) {
        f.u64(5);
        any = true;
    }
    if stripped_gone(h) {
        f.u64(6);
        any = true;
    }
    // (tag 7)
    any |= super::sites::feed(h, &mut f);
    if any { *f.0.finalize().as_bytes() } else { NO_RULES }
}

/// The encoding [`rules_for`] digests: every number as 8 bytes little-endian, a list with its
/// length first, a choice by a number of its own.
pub(super) struct Feed(blake3::Hasher);

impl Feed {
    pub(super) fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }

    pub(super) fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub(super) fn u32(&mut self, v: u32) {
        self.u64(u64::from(v));
    }

    pub(super) fn u8(&mut self, v: u8) {
        self.u64(u64::from(v));
    }

    pub(super) fn bool(&mut self, v: bool) {
        self.u64(u64::from(v));
    }

    pub(super) fn reg(&mut self, r: Reg) {
        match r {
            Reg::S(n) => {
                self.u64(0);
                self.u8(n);
            }
            Reg::Scc => self.u64(1),
            Reg::V(n) => {
                self.u64(2);
                self.u8(n);
            }
        }
    }

    pub(super) fn list<T>(&mut self, items: &[T], mut each: impl FnMut(&mut Self, &T)) {
        self.usize(items.len());
        for item in items {
            each(self, item);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histogram_means_refine_the_bin_and_range_calculations_on_wine() {
        for h in [0x647d1f745d5a8a3a, 0xe622b718b6d9b057] {
            assert_eq!(lowering(h).histogram_luminance, super::super::lower::under_wine());
        }
        assert!(!lowering(0x214cae4f6e1ef745).histogram_luminance);
    }

    #[test]
    fn reflection_prepass_is_local_to_five_wine_programs() {
        for h in [
            0x7168dd781ca7efb9, 0xd2b169b82f67ec5b, 0xedb8e66237fc38e6,
            0x049459e0c78e0d50, 0x11276d0c8bbe180a,
        ] {
            let rules = lowering(h);
            assert_eq!(rules.ray_prepass, super::super::lower::under_wine());
            assert!(!rules.skin_roots && !rules.octa_projection);
            assert!(!lowering(h ^ 1).ray_prepass);
        }
    }

    #[test]
    fn mirror_and_vfx_skin_directions_only_widen_on_native_d3d() {
        for h in [
            0xad3ebf5a32697b31, 0xb96ce7d1e01afdc3, 0xc0d2ab7d937f4004, 0xd7b729bd3b94ac74,
            0xb3df887001d925d3, 0xd317da6658992597, 0xd5036e9e92676385,
            0xd6fd58f70eb75962, 0xeaf415e139719207, 0xfb744e6bf8eca8bf,
            0x02dc306d313c9be8, 0x14481b4d1a73ce01, 0x1be8fa895bf3745f, 0x22a6006aa817d9ed,
            0x3eafdd633a58842c, 0x56e619ad6d8fcbf4, 0x5a7715ebba7ac820, 0x6fb22305383ad210,
            0x86e6d703ee192f8c, 0xd194505ad1a5b5ea,
        ] {
            assert_eq!(lowering(h).skin_roots, !super::super::lower::under_wine());
            assert!(!lowering(h ^ 1).skin_roots);
            assert!(!lowering(h).mirror_frame);
        }
    }

    #[test]
    fn mirror_projection_only_refines_on_native_d3d() {
        for (h, sites) in [
            (0xe88c2d331b2376e1, MirrorScale::Wide([0x558, 0x56c])),
            (0xa3f4ebd9b4493142, MirrorScale::Wide([0x608, 0x61c])),
            (0xedba2c5eef751fb0, MirrorScale::Wide([0x608, 0x61c])),
            (0xfe14a1f16ccff2d8, MirrorScale::Float([0x7b4, 0x7d0])),
        ] {
            assert_eq!(lowering(h).mirror_scale, (!super::super::lower::under_wine()).then_some(sites));
            assert!(lowering(h ^ 1).mirror_scale.is_none());
            assert!(!lowering(h).mirror_frame);
        }
        for h in [0xc471b8f4967d296a, 0xe87d225c40a2134f] {
            assert_eq!(lowering(h).mirror_frame, !super::super::lower::under_wine());
            assert!(!lowering(h ^ 1).mirror_frame);
            assert!(!lowering(h).skin_roots);
        }
    }

    #[test]
    fn particle_lengths_are_refined_only_for_selected_emitters() {
        for h in [0x06cf47dbd76827cd, 0x9662515112a3f961, 0xcd5aaf9ca7c2d8ee, 0xdf3cf10a274e26ca] {
            assert!(!lowering(h).dynamic_particle);
            assert_eq!(lowering(h).particle_roots, super::super::lower::under_wine());
            assert!(!lowering(h ^ 1).particle_roots);
        }
        for h in [
            0x18d957e62926ed3e, 0x407eca669212d400, 0x57f1b81de55c2842,
            0x5e3dd99e0f067aee, 0x9fe711566bec0d0a, 0xae0deeafe219c15c,
        ] {
            assert!(lowering(h).particle_roots);
            assert!(lowering(h).dynamic_particle);
            assert!(!lowering(h ^ 1).particle_roots);
        }
        for count in [0x7842e2ce8ccd9280, 0xa40ae27594631121] {
            assert!(!lowering(count).particle_roots);
        }
    }

    #[test]
    fn skin_roots_leave_angle_and_deformation_operations_alone() {
        let tree = lowering(0xaff8936db59182b7);
        assert!(tree.skin_roots);
        assert!(!tree.bvh_angles && tree.skin_frame.is_none());
        assert!(!lowering(0xaff8936db59182b6).skin_roots);
        for h in [
            0x3a79195f06d3ed85, 0x12eae112b559091c, 0x2bba29bbd7c019bc, 0xa1d865bdfb3559eb,
            0x24f989b98dcb03f0, 0xa97f7e8b86eb064f, 0x36e010b53acffd77,
            0x53af89c0e1dccd2a, 0xc0105b973dae7e43,
            0x207bf7d2f14a87e6, 0x2cb480030989538a, 0x90a0692af4320129,
            0x93c42f4f7bda58eb, 0xaff1236477734c5c, 0xcb6adcc6da2613ff,
            0x023439f44041b689, 0x3cf39f4495b908d0, 0x60b09004fef7f2f1, 0xf16876929fa64f9f,
        ] {
            let rules = lowering(h);
            assert_eq!(rules.skin_roots, super::super::lower::under_wine());
            assert_eq!(rules.skin_frame, None);
            assert!(!rules.bvh_angles);
        }
        for h in [0x81dc252c4d183e30, 0x6b39336022e5e663, 0x72f552f4553fb5f9] {
            let rules = lowering(h);
            assert_eq!(rules.bvh_angles, super::super::lower::under_wine());
            assert_eq!(rules.skin_roots, rules.bvh_angles);
        }
        assert!(!lowering(0x9e574a1f1ca33f54).skin_roots);
    }

    #[test]
    fn pedestrian_mesh_requires_the_verified_host_and_program() {
        for nvidia in [false, true] {
            for wave32 in [false, true] {
                assert_eq!(super::pedestrian_mesh(0xf1b5cf2ca8935bc7, nvidia, wave32), nvidia && wave32);
                assert!(!super::pedestrian_mesh(0xfb332f777bae57fb, nvidia, wave32));
            }
        }
    }

    #[test]
    fn skin_frame_refinement_is_local_to_five_wine_programs() {
        for (h, site) in [
            (0xfb332f777bae57fb, [0x9b40, 0x9b4c, 0xb5a0, 0xc258]),
            (0xebe4e53f031f5249, [0x9f10, 0x9f1c, 0xbac4, 0xc774]),
            (0x512416d975ace48b, [0x8f3c, 0x8f48, 0xe2d0, 0xef88]),
            (0xaf2fa61072fabb44, [0x930c, 0x9318, 0xe804, 0xf4b4]),
            (0xa31407f77c16d796, [0x5e04, 0x5e10, 0x1061c, 0x112e0]),
        ] {
            assert_eq!(lowering(h).skin_frame, super::super::lower::under_wine().then_some(site));
        }
        assert_eq!(lowering(0x3a79195f06d3ed85).skin_frame, None);
    }

    #[test]
    fn only_the_unfiltered_trail_readback_preserves_gather_order() {
        assert!(lowering(0x4123439386c806cb).trail_readback);
        assert!(!lowering(0x78b732b14cba6258).trail_readback);
        assert!(!lowering(0xc944fd71f0274559).trail_readback);
    }

    #[test]
    fn only_estimate_one_refines_spline_lengths() {
        assert!(lowering(0xdeec5fb86d9cc5f3).spline_estimate);
        assert!(!lowering(0x1ea7e2dbf731c8dc).spline_estimate);
        assert!(!lowering(0x889d32cc4e668148).spline_estimate);
    }

    #[test]
    fn temporal_weights_are_local_to_temporal_static() {
        assert!(lowering(0xefbcf9dafcf131b4).temporal_static);
        assert!(!lowering(0xefbcf9dafcf131b5).temporal_static);
    }

    #[test]
    fn composite_quad_reads_stay_local_to_the_native_downsample() {
        for h in [0x648649ea01675fc3, 0x1965252b040ab7a1, 0x6866a329e6c04b06] {
            assert_eq!(lowering(h).composite_quad, !crate::emit::lower::under_wine());
            assert!(!lowering(h ^ 1).composite_quad);
        }
        for h in [0x2ec90dde3a54bd61, 0x82d44f765c54eb89, 0xdea73895d63fbcdd] {
            assert!(!lowering(h).composite_quad);
        }
    }

    #[test]
    fn length_sqrt_correction_targets_only_the_measured_exports() {
        let wine = crate::emit::lower::under_wine();
        for h in [0x92de40dda7e00876, 0xbb0b52ae3e1a1780] {
            assert_eq!(lowering(h).length_sqrt, wine.then_some(33816));
        }
        for h in [0xc12ca3ba812789a5, 0xf19d891fc6c59c34] {
            assert_eq!(lowering(h).length_sqrt, wine.then_some(33764));
        }
        for (h, pc) in [(0x631d7f5bc2692fd2, 104768), (0xe82463dae16a79ee, 104864), (0xd46dfa0a902264ca, 101164)] {
            assert_eq!(lowering(h).length_sqrt, Some(pc));
            assert_eq!(lowering(h ^ 1).length_sqrt, None);
        }
        assert_eq!(lowering(0x020fbeed4d0f5de6).length_sqrt, None);
    }

    #[test]
    fn hair_roots_are_limited_to_the_material_channel() {
        assert_eq!(lowering(0x0ce887704e52e51d).hair_sqrt, Some([3960, 4236]));
        assert_eq!(lowering(0x4454eab1bf64eca9).hair_sqrt, Some([4396, 4716]));
        assert_eq!(lowering(0xb6df66af105d8b2d).hair_sqrt, None);
    }

    #[test]
    fn pre_skin_hit_order_is_local_to_the_wine_translation() {
        assert_eq!(lowering(0xa00c43b1ea2a7955).pre_skin_hit, crate::emit::lower::under_wine());
        assert!(!lowering(0xa09f0c1fae2b5ca3).pre_skin_hit);
    }

    #[test]
    fn only_water_generation_preserves_the_particle_seed_hash() {
        assert!(lowering(0x1ca2cb0b96ae8daf).water_seed);
        assert!(!lowering(0xc6a4ca484a40cc64).water_seed);
        assert!(!lowering(0xfd6e1cbec58e93a9).water_seed);
    }

    #[test]
    fn wet_normal_correction_is_local_to_the_underwater_decal() {
        let unpack = lowering(0x64fe9fa3cb71d57f);
        assert_eq!(unpack.unpack_normal, crate::emit::lower::under_wine());
        assert_eq!(unpack.skin_roots, unpack.unpack_normal);
        assert!(!lowering(0x1a77e876755eff12).unpack_normal);
        assert!(lowering(0x979be1a39ef9a780).wet_normal);
        assert!(!lowering(0x19b016f8eefc8642).wet_normal);
        let x = f64::from(f32::from_bits(0x3f7f_fffe));
        assert_eq!(((1.0 / x.sqrt()) as f32).to_bits(), 0x3f80_0001);
    }

    #[test]
    fn dust_normal_refinement_is_local_to_the_skin_decal() {
        assert!(lowering(0x19b016f8eefc8642).dust_normal);
        assert!(!lowering(0x979be1a39ef9a780).dust_normal);
    }

    #[test]
    fn ray_precision_rules_are_separate_and_local() {
        let wine = crate::emit::lower::under_wine();
        for h in [0x06bb6e728c7c99bf, 0x3257f01e42c55983, 0x47ab71a31354a7c6, 0x381b0f5373ee35d4] {
            let l = lowering(h);
            assert_eq!(l.ray_miss, wine && h == 0x06bb6e728c7c99bf);
            assert_eq!(l.volumetric_miss, wine && h == 0x47ab71a31354a7c6);
            assert_eq!(l.voxel_resolve, wine && h == 0x3257f01e42c55983);
            let pc = match h {
                0x47ab71a31354a7c6 => Some(2720),
                0x06bb6e728c7c99bf => Some(2264),
                _ => None,
            };
            assert_eq!(l.length_sqrt, pc.filter(|_| wine));
        }
    }

    #[test]
    fn interior_color_only_targets_the_two_affected_resolves() {
        for h in [0x5dc7c4abc75d1545, 0x9aa61fc93f91d095] {
            assert_eq!(lowering(h).interior_color, h == 0x9aa61fc93f91d095 || crate::emit::lower::under_wine());
            assert!(!lowering(h ^ 1).interior_color);
        }
        assert!(!lowering(0x92646708c3651a59).interior_color);
    }

    #[test]
    fn mesh_projection_rows_are_native_and_variant_specific() {
        for h in [0x3f102cae1c241ae5, 0xa449e8c47a442875, 0xb9bb40b4bea988e6,
            0xa9dd1f73ef4babbe, 0xbc7fd4d29d5de09a] {
            assert_eq!(lowering(h).mesh_projection.is_empty(), super::super::lower::under_wine());
            assert!(lowering(h ^ 1).mesh_projection.is_empty());
        }
    }

    #[test]
    fn only_the_two_vfx_skin_variants_refine_small_rotations() {
        for h in [0x5688b9f5564497f0, 0x9c1c4d2e5a85fb46] {
            assert!(lowering(h).vfx_rotation);
            assert!(!lowering(h ^ 1).vfx_rotation);
        }
    }

    #[test]
    fn octa_refinement_is_specific_to_the_projection_variants() {
        for h in [0x2c4d89e197c8d862, 0x6177c7e549659db2, 0x6298b7be286f8d88, 0x3e7798eea89d629b, 0x45f081396c2c59ba] {
            assert_eq!(lowering(h).octa_projection, crate::emit::lower::under_wine());
            assert!(!lowering(h ^ 1).octa_projection);
        }
    }

    #[test]
    fn only_low_quality_probe_compression_needs_endpoint_refinement() {
        let key = 0x5f371dd102a2f5da;
        assert!(lowering(key).probe_endpoints);
        assert!(!lowering(key ^ 1).probe_endpoints);
    }

    #[test]
    fn only_cutscene_water_decode_needs_wide_fmas_on_windows() {
        assert_eq!(lowering(0x13bb8f0b03f87385).patch_decode, !crate::emit::lower::under_wine());
        for h in [0x01d0c7a8cab915bd, 0x6a5aa8dcd8f459e5] {
            assert!(!lowering(h).patch_decode);
        }
    }

    #[test]
    fn glare_jitter_leaves_masked_passes_alone() {
        for h in [0x691ab0d539b9f51e, 0x1fce7acf22f4114c, 0x09232bae5a0a5570, 0x33752667e35cad09, 0x357225cb9dbd788c, 0x839fde69821ee364, 0x736a6cca2e05cb59, 0x5760126ef26add10] {
            assert!(lowering(h).glare_jitter);
        }
        for h in [0xd141233c6ef29641, 0x006794232f2fade3, 0xf31b34d5d5e2350b, 0x22526786097531d7,
                  0x8829e7675ec570c8, 0x0cfb15a83018861d, 0x36764dfea1cdca71, 0xc2d6b48c105719e2] {
            assert!(!lowering(h).glare_jitter);
        }
    }

    #[test]
    fn only_stars_refine_the_twinkle_hash() {
        assert!(lowering(0x6e750a37b1da6949).star_hash);
        assert!(!lowering(0x6e750a37b1da6948).star_hash);
    }

    #[test]
    fn only_footage_dissolves_use_the_cosine_for_the_threshold() {
        for h in [0x007e40d70587a1b1, 0x01fa5b1074b01cb5, 0x1136c06c01ccc8d2, 0x5214cf552d1db684, 0x91a682a820e3c128] {
            assert!(lowering(h).dissolve);
            assert!(!lowering(h ^ 1).dissolve);
        }
    }

    #[test]
    fn fire_swizzles_only_mask_the_nested_material_variant() {
        assert!(lowering(0xef3c26559cad6bc2).fire_swizzle);
        assert!(!lowering(0xef3c26559cad6bc3).fire_swizzle);
    }

    #[test]
    fn refine_only_the_bloom_filter_with_a_loop_carried_weight() {
        assert!(lowering(0xc50fa56473d9f0cc).bloom_weights);
        assert!(!lowering(0x98bd9f9ae5f9c7e3).bloom_weights);
        assert!(!lowering(0x3a5886cfcc7b91e8).bloom_weights);
    }

    #[test]
    fn default_weathering_decal_refinement_is_local() {
        assert!(lowering(0xb3fab6a7f39d1a6a).default_decal);
        assert!(!lowering(0x22512ff82aa3957c).default_decal);
        assert!(!lowering(0xbc4241ef52a0fcea).default_decal);
    }

    #[test]
    fn underwater_dust_skin_is_local_to_its_decal() {
        assert!(lowering(0xbc4241ef52a0fcea).dust_skin);
        assert!(!lowering(0x33076f25f1436137).dust_skin);
        assert!(!lowering(0x19b016f8eefc8642).dust_skin);
    }

    #[test]
    fn wet_decal_view_correction_excludes_skin_and_normal_variants() {
        assert!(lowering(0x33076f25f1436137).wet_decal);
        assert!(!lowering(0x32b625e06f106d8c).wet_decal);
        assert!(!lowering(0x979be1a39ef9a780).wet_decal);
    }

    #[test]
    fn wet_skin_reciprocal_excludes_the_decal_variant() {
        assert!(lowering(0x32b625e06f106d8c).wet_skin);
        assert!(!lowering(0x33076f25f1436137).wet_skin);
    }

    #[test]
    fn transmission_reciprocal_only_changes_the_two_affected_draws() {
        for key in [0x1253722eb1910893, 0x816603f9afe82213] {
            assert!(lowering(key).transmission_weight);
            assert!(!lowering(key ^ 1).transmission_weight);
        }
        assert!(!lowering(0x5aed3f2e481ef0a4).transmission_weight);
    }

    #[test]
    fn weather_depth_refinement_stays_local_to_the_volume_pass() {
        assert!(lowering(0x30be1c5169fd2b15).weather_depth);
        assert!(!lowering(0x30be1c5169fd2b14).weather_depth);
    }

    #[test]
    fn scope_bins_only_apply_to_the_three_counter_readbacks() {
        for h in [0x9db68c456da0163f, 0xd1cdaec01e134e40, 0xe4a6014f583d79c2] {
            assert!(lowering(h).scope_bins);
            assert!(!lowering(h ^ 1).scope_bins);
        }
    }

    #[test]
    fn clamp_only_the_masked_trail_depth_prepass() {
        assert!(lowering(0xd5cb9b9e4bae6429).trail_coords);
        assert!(!lowering(0xf5eb079956ef961e).trail_coords);
        assert!(!lowering(0xc214b314ab910fcc).trail_coords);
    }

    #[test]
    fn heat_haze_guard_is_local_to_the_two_apply_passes() {
        for h in [0x2c2075d881142585, 0x731a39171b568298] {
            assert!(lowering(h).heat_haze);
            assert!(!lowering(h ^ 1).heat_haze);
        }
    }

    #[test]
    fn only_the_spatial_probe_filter_rounds_its_feedback() {
        assert!(lowering(0x09b5889f51b2bf19).probe_filter_rne);
        assert!(!lowering(0x0a5d4f9047b3dce4).probe_filter_rne);
        assert!(!lowering(0x09b5889f51b2bf18).probe_filter_rne);
    }

    #[test]
    fn alpha_transmission_blurs_keep_half_mad_order() {
        for h in [0x3d002bca51069e01, 0xf753697c1c03772b] {
            assert!(lowering(h).alpha_blur);
            assert!(!lowering(h ^ 1).alpha_blur);
        }
    }

    #[test]
    fn only_decal_trail_updates_round_the_packed_history() {
        assert!(lowering(0x42b9793b4aab6445).decal_trail_rne);
        assert!(!lowering(0x42b9793b4aab6444).decal_trail_rne);
    }

    #[test]
    fn both_velocity_passes_refine_the_timestep_but_advection_does_not() {
        assert!(lowering(0x4548cef90aedb117).water_timestep);
        assert!(lowering(0xa90923c87088d4db).water_timestep);
        assert!(!lowering(0x9500f3f3d562eaed).water_timestep);
    }

    #[test]
    fn only_depth_weighted_histograms_refine_the_viewport_scale() {
        assert!(lowering(0x214cae4f6e1ef745).histogram_depth);
        assert!(!lowering(0xbf7d40e70aecfd3f).histogram_depth);
    }

    #[test]
    fn only_the_lds_shadow_denoisers_round_mask_samples() {
        for h in [0xa7ea75e2653e54d1, 0x0ea6fac38d096770] {
            assert!(lowering(h).shadow_mask_rne);
            assert!(!lowering(h ^ 1).shadow_mask_rne);
        }
        for h in [0x04e36794ef6fdf63, 0x1963cfb471a3cf19] {
            assert!(!lowering(h).shadow_mask_rne);
        }
        // Check every normalized sample. At these magnitudes discarding
        // 13 low bits rounds a positive, normal f32 down to a half.
        for max in [15, 255] {
            let scale = 1.0f32 / max as f32;
            for i in 1..=max {
                let x = (i as f32 * scale).to_bits();
                assert!((0x38800000..=0x3f800000).contains(&x));
                assert_ne!(x & 0x1fff, 0x1000);
                let lo = x & !0x1fff;
                let hi = lo + 0x2000;
                let distance = |bits| (f64::from(f32::from_bits(bits)) - i as f64 / max as f64).abs();
                let nearest = if distance(lo) < distance(hi) { lo } else { hi };
                assert_eq!((x + 0x1000) & !0x1fff, nearest);
            }
        }
    }

    #[test]
    fn water_transmission_uses_two_waves_only_for_its_own_lowering() {
        use super::super::lower::{TEST_HOST_WAVE32, host_uses_wave32};
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for h in [0x6871d6e4b3ac9a10, 0x5dc3b25986622949, 0xa10179ab7eda0dc3] {
            assert!(!host_uses_wave32());
            let _guard = enter_lowering(lowering(h));
            assert!(host_uses_wave32());
        }
        assert!(!host_uses_wave32());
        let _guard = enter_lowering(lowering(0x6f225b641c5b0708));
        assert!(!host_uses_wave32());
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn serial_cascade_only_on_wave32_for_the_two_shadow_tiles() {
        use super::super::lower::TEST_HOST_WAVE32;
        for wave32 in [false, true] {
            crate::scoped(&TEST_HOST_WAVE32, Some(wave32), || {
                for (hash, slots) in [(0xbe6ce5d849d51127, 51), (0x922e1d0ee1e19a85, 55)] {
                    let _guard = enter_lowering(lowering(hash));
                    assert_eq!(current_lowering().serial_cascade.map(|t| t.exchanges), wave32.then_some(slots));
                }
                assert!(lowering(0x804b342cb4b9d1e9).serial_cascade.is_none());
            });
        }
    }

    #[test]
    fn skinning_alignment_and_math_are_limited_to_the_verified_program() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _guard = enter_lowering(lowering(0x3a79195f06d3ed85));
            let l = current_lowering();
            assert_eq!(l.skinning, wave32);
            assert_eq!(l.recompute, wave32);
            assert!(!l.caustics && !l.mesh_depth && !l.shadow_sqrt);
            assert!(!lowering(0x3a79195f06d3ed84).skinning);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn caustics_refinement_only_affects_the_verified_wave32_program() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _guard = enter_lowering(lowering(0x34fb51b8a0312e82));
            let l = current_lowering();
            assert_eq!(l.caustics, wave32);
            assert_eq!(l.recompute, wave32);
            assert_eq!(l.float_joins, wave32);
            assert!(!l.material_resolve && !l.mesh_depth && !l.shadow_sqrt);
            assert!(!lowering(0x34fb51b8a0312e83).caustics);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn mesh_depth_tuning_is_local_to_one_program_on_both_widths() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _other = enter_lowering(lowering(0xf0c7efd2aceb2aaa));
            assert!(!current_lowering().mesh_depth);
            {
                let _depth = enter_lowering(lowering(0x7558b9ba071bd644));
                let l = current_lowering();
                assert!(l.mesh_depth && l.float_joins);
                assert!(!l.keep_raw_types && !l.material_resolve && !l.shadow_sqrt);
            }
            assert!(!current_lowering().mesh_depth);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn layered_resolve_is_scoped_to_wave32() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.get();
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _standard = enter_lowering(lowering(0x230256e20bfd61ab));
            assert!(!current_lowering().layered_resolve);
            {
                let _layered = enter_lowering(lowering(0x9a6eb0b35e956927));
                let l = current_lowering();
                assert_eq!(l.layered_resolve, wave32);
                assert_eq!(l.material_resolve, wave32);
                assert_eq!(l.float_joins, wave32);
            }
            assert!(!current_lowering().layered_resolve);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn standard_material_resolve_is_enabled_on_both_widths() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _other = enter_lowering(lowering(0x922e1d0ee1e19a85));
            assert!(!current_lowering().material_resolve);
            {
                let _standard = enter_lowering(lowering(0x230256e20bfd61ab));
                let l = current_lowering();
                assert!(l.material_resolve);
                assert!(l.keep_raw_types);
                assert!(l.float_joins);
                assert!(!l.shadow_sqrt);
            }
            assert!(!current_lowering().material_resolve);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn shadow_sqrt_is_local_to_the_alpha_cascade_on_wave32() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            let _other = enter_lowering(lowering(0xbe6ce5d849d51127));
            assert!(!current_lowering().shadow_sqrt);
            {
                let _alpha = enter_lowering(lowering(0x922e1d0ee1e19a85));
                assert_eq!(current_lowering().shadow_sqrt, wave32);
            }
            assert!(!current_lowering().shadow_sqrt);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    #[test]
    fn register_pressure_rules_are_scoped_to_the_program_and_wave_size() {
        use super::super::lower::TEST_HOST_WAVE32;
        let previous = TEST_HOST_WAVE32.replace(Some(false));
        for wave32 in [false, true] {
            TEST_HOST_WAVE32.set(Some(wave32));
            for (hash, recompute, keep_raw_types) in [
                (0x0a5ecfee6b79e13b, wave32, false),
                (0xa47d0bb7c7e1e8ca, wave32, false),
                (0x9a6eb0b35e956927, false, wave32),
                (0x5cf00dc39042edaf, false, false),
            ] {
                let _guard = enter_lowering(lowering(hash));
                assert_eq!(current_lowering().recompute, recompute);
                assert_eq!(current_lowering().keep_raw_types, keep_raw_types);
            }
            assert!(!current_lowering().recompute && !current_lowering().keep_raw_types);
        }
        TEST_HOST_WAVE32.set(previous);
    }

    /// Each program once per table: of a hash [`TABLE`], [`WHOLE`] or [`OWN_BARRIERS`] names
    /// twice only the first entry would be read, and a list that names one twice holds a copy
    /// meant for another program. ([`CODE`] may hold several stretches of one program's code.)
    /// The tables are grouped by program family, not sorted; lookups and [`rules_for`] do not
    /// depend on the order.
    #[test]
    fn tables_name_each_program_once() {
        let tables: [(&str, Vec<u64>); 14] = [
            ("TABLE", TABLE.iter().map(|e| e.0).collect()),
            ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
            ("OWN_BARRIERS", OWN_BARRIERS.iter().map(|e| e.0).collect()),
            ("IDLE_LDS_READS", IDLE_LDS_READS.to_vec()),
            ("ALIKE", ALIKE.to_vec()),
            ("HALF_WAVE_LDS", HALF_WAVE_LDS.to_vec()),
            ("BATCHED_LANE_READS", BATCHED_LANE_READS.to_vec()),
            ("COUNTED_VIEWS", COUNTED_VIEWS.to_vec()),
            ("CHOSEN_SAMPLERS", CHOSEN_SAMPLERS.to_vec()),
            ("ORDERED_VIEWS", ORDERED_VIEWS.to_vec()),
            ("EXCHANGED_ADDS", EXCHANGED_ADDS.to_vec()),
            ("FLOAT_JOINS", FLOAT_JOINS.to_vec()),
            ("TWO_WAVE_VOTE", TWO_WAVE_VOTE.to_vec()),
            ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
        ];
        for (name, table) in tables {
            let mut seen = std::collections::HashSet::new();
            let twice: Vec<String> = table
                .iter()
                .filter(|&&h| !seen.insert(h))
                .map(|h| format!("{h:016x}"))
                .collect();
            assert!(twice.is_empty(), "{name} names {twice:?} more than once");
        }
    }
}
