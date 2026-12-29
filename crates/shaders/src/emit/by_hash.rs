//! Rules for single programs, keyed by hash: what the general forms cannot give a program, and
//! what in its console code justifies the exception. The title is never updated, so a program's
//! code never changes and a rule here is for good. A rule belongs here when only that program
//! needs it; what many programs need is a rule of the translation itself.
//!
//! Two kinds of rule, each with the key available where it is consulted:
//!
//! - Replaced code ([`CODE`]): a stretch of the program's GFX10 code is swapped for other
//!   GFX10 code before the program is decoded (a program may have several such stretches),
//!   on a host of 32-lane waves or on every host as the rule says ([`replace_code`],
//!   consulted from [`crate::native::NativeProgram::patched_code`], which every translation
//!   path builds its IR from). What follows – IR, structurisation, lowering – then treats the
//!   program like any other. The key is the length and FNV-1a of the code, the only bytes
//!   that path holds.
//! - Rules by the program's own hash ([`Rule`], [`WHOLE`], and the
//!   lowering lists [`ALIKE`],
//!   [`OWN_BARRIERS`], [`EXCHANGED_ADDS`],
//!   [`STRIPPED_GONE`]): a
//!   form chosen for the program in `emit`, or a lowering detail ([`rule`],
//!   [`lowering`], [`stripped_gone`]: the lists' analyses are general, the lists say for which
//!   programs they are on). The key is the hash a program is known by ([`hash`]): the first 16 hex digits of the BLAKE3 of
//!   its container, which the saved shaders, the logs and the crash reports name it with.
//!
//! Containers with identical code share code replacements. The second
//! kind of rule applies to a single container.

use crate::dxbc::Container;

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
    // Most programs have no candidate of this length. Hash the original
    // code at most once, even when several patches apply to it.
    let mut key = None;
    CODE.iter()
        .filter(move |r| r.len == code.len())
        .filter(|r| r.every_host || super::host_uses_wave32())
        .filter(move |r| r.fnv == *key.get_or_insert_with(|| code_key(code)))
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

/// Compute programs that get more LDS than their header allocates
/// (`native::ComputeIo::lds_bytes`): (the length and the FNV-1a of the program's code as
/// stored, the bytes of thread-group shared memory the program has on the host).
const LDS_BYTES: &[(usize, u64, u32)] = include!("by_hash/lds_bytes.rs");

/// [`LDS_BYTES`]' entry for a program's code as stored.
fn lds_rule(code: &[u8]) -> Option<u32> {
    let len = code.len();
    if !LDS_BYTES.iter().any(|e| e.0 == len) {
        return None;
    }
    lds_rule_for_key(len, code_key(code))
}

/// [`lds_rule`] of a program whose code has `len` bytes and [`code_key`] `fnv`.
fn lds_rule_for_key(len: usize, fnv: u64) -> Option<u32> {
    LDS_BYTES.iter().find(|e| e.0 == len && e.1 == fnv).map(|e| e.2)
}

/// The LDS of a compute program, in bytes: [`LDS_BYTES`]' for its code (as stored), or what
/// its header allocates.
pub(super) fn lds_bytes(code: &[u8], cs: &crate::native::ComputeIo) -> u32 {
    lds_rule(code).unwrap_or_else(|| cs.lds_bytes())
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
    /// A console compute program with a branch on a lane mask whose sides leave different
    /// scalars for the code behind it (`lower::scalar_escapes`): the whole wave takes such
    /// branches together, on every host. Taken per lane, a lane outside EXEC goes the way its
    /// clear bit says and reads other scalars than the wave: `CS_EntityFireResolve_Scalarized`
    /// walked a list its object does not have, to the iteration limit.
    WaveScalars,
}

const WHOLE: &[(u64, Rule)] = include!("by_hash/whole.rs");

/// Programs that are one console wave per group and keep wave-uniform data in VGPRs: the
/// lowering asks [`super::alike`] what every lane of the console wave holds alike and which
/// blocks the wave reaches together, instead of the plainer `lower::lane_uniform` and
/// `lower::all_lane_blocks`. A first-lane read of a value alike in every lane is then the
/// lane's own value (no exchange), and a branch on such values is one the wave takes
/// together (the two host waves can meet behind it).
const ALIKE: &[u64] = include!("by_hash/alike.rs");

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TransformScale {
    /// Normalize directions and project them onto the Octa tile grid.
    Octa { reciprocals: &'static [usize], inverse_roots: &'static [usize] },
    Wide([usize; 2]),
    Float([usize; 2]),
    Single(usize),
    /// Lit transforms rotate a tangent basis. Some also normalize a
    /// direction and export its clamped length.
    Lit { reciprocals: &'static [usize], inverse_roots: &'static [usize], length: Option<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TemporalStatic {
    Base,
    EntityMask,
}

impl TemporalStatic {
    pub(super) fn alpha_load(self, offset: usize) -> bool {
        match self {
            Self::Base => (0x424..=0x49c).contains(&offset),
            Self::EntityMask => matches!(offset, 0x108 | 0x120 | 0x128 | 0x14c | 0x158 | 0x17c | 0x1e8 | 0x1f4 | 0x328),
        }
    }
}

/// The lowering details switched on for one program. The default switches nothing on.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Lowering {
    /// [`ALIKE`].
    pub alike: bool,
    /// Use the two-wave form for water transmission even on wave64 adapters.
    pub water_wave32: bool,
    /// Reduce the local-light tile in a single wave on native Windows.
    pub water_extrema: bool,
    /// Preserve the four-tap history sum in PS_WaterUpdateWet.
    pub wet_sum: bool,
    /// Preserve the sum of per-sample contributions to glass opacity.
    pub glass_sum: bool,
    /// Keep the last two products in ptfx param5.y separate.
    pub particle_sum: bool,
    /// Round normalized shadow samples to nearest before filtering.
    pub shadow_mask_rne: bool,
    /// Exponent feeding the volume weight 1 - exp2(x).
    pub volume_weight: Option<usize>,
    /// RGB material paths that only need the logarithm refined.
    pub color_logs: Option<[u32; 3]>,
    /// Log2 sites in a uniform RGB material decode.
    pub deferred_srgb: Option<[u32; 3]>,
    /// Pixel program that may pack two half conversions into a texture address.
    pub packed_uv: bool,
    /// Refine the two viewport reciprocals used to address the depth image.
    pub histogram_depth: Option<[usize; 2]>,
    /// Correct occlusion bounds and projected depths before pyramid reduction.
    pub occlusion_depth: bool,
    /// Keep luminance bin centers and the final log ratio from drifting low.
    pub histogram_luminance: bool,
    /// Start of the shared ACES LUT color transform before range normalization.
    pub aces_transform: Option<usize>,
    /// Round the packed state fed back by CS_UpdateProjDecalTrails.
    pub decal_trail_rne: bool,
    /// Preserve input rounding and the order of the Gaussian blur taps.
    pub alpha_blur: bool,
    /// Round the packed probe coefficients consumed by another spatial pass.
    pub probe_filter_rne: bool,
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
    /// Preserve the projected coordinates of two mirrored mesh variants.
    pub mirror_frame: bool,
    /// Projection multiply-adds with mixed fusion on native Windows draws.
    pub mesh_projection: &'static [usize],
    /// Preserve the local position before subtracting the instance transform.
    pub pose_terms: bool,
    /// Projection and tangent basis operations on native D3D.
    pub transform_scale: Option<TransformScale>,
    /// Tangent sine and cosine, then the two deformation cosines on Wine.
    pub skin_frame: Option<super::feedback::SkinFrame>,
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
    pub temporal_static: Option<TemporalStatic>,
    /// Use explicit quad reads for the early composite downsample.
    pub composite_quad: bool,
    /// Refine a square root feeding a color or distance on Wine.
    pub length_sqrt: Option<usize>,
    /// The two square roots encoding strand material on G-buffer target 2.
    pub hair_sqrt: Option<[usize; 2]>,
    /// Paired square roots encoding RGB for the third deferred target.
    /// Some materials share one pair across all three channels.
    pub deferred_roots: bool,
    /// Sine and cosine of the packed tangent rotation.
    pub tangent_rotation: bool,
    /// Refine the frame and reconstructed normal in direct normal maps.
    pub normal_frame: bool,
    /// Preserve the multiply-add order for projected decal hit interpolation.
    pub pre_skin_hit: bool,
    /// Preserve the WaterSim seed hash and refine its input coordinates.
    pub water_seed: Option<[usize; 2]>,
    /// A cube-coordinate reciprocal feeds the star twinkle hash.
    pub star_hash: bool,
    /// Refine the reciprocal feeding the packed dust normal.
    pub dust_normal: bool,
    /// Correct the near-unit reciprocal root before wet decal normal cancellation.
    pub wet_normal: bool,
    /// Refine the reciprocal before the wet underwater skin blend.
    pub wet_skin: bool,
    /// Keep the alpha-clipped mirror normal stable.
    pub mirror_normal: bool,
    /// Refine the frame used to pack the BVH tangent angle on native Windows.
    pub bvh_velocity: bool,
    /// Normalize the underwater dust skin normal before packing it to 12 bits.
    pub underwater_dust_skin: bool,
    /// Refine the wet decal view and surface normalization.
    pub wet_decal: bool,
    /// Keep the underwater dust decal projection stable on skin.
    pub dust_skin: bool,
    /// Log2 locations of a complete sRGB decode and encode in a pixel pass.
    pub srgb_round_trip: Option<super::feedback::RoundTrip>,
    /// Projection near zero selects the full default weathering decal.
    pub default_decal: bool,
    /// Keep half sample results and conversions truncated in Octa and SLODFire pixels.
    pub octa_pixel_rtz: bool,
    /// Byte offset of the high-half green export conversion in OctaTint.
    pub octa_tint_green: Option<usize>,
    /// Preserve the small projection residual in Octa parameter six.
    pub octa_projection: bool,
    /// Preserve small VFX texture rotations near a whole turn.
    pub vfx_rotation: bool,
    /// Preserve the direction and distance in reflection ray prepasses.
    pub ray_prepass: Option<super::feedback::RayPrepass>,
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
    pub probe_endpoints: Option<super::feedback::ProbeEndpoints>,
    /// Reciprocals used to select packed partition indices.
    pub probe_indices: Option<[u16; 4]>,
    /// Normalization and constraint projection in the spline estimate.
    pub spline_estimate: bool,
    /// Preserve hue angles in the Hue and Color footage blends.
    pub footage_hue: Option<[usize; 2]>,
    /// Start of the RGB or hue blend following averaged samples.
    pub blend_start: Option<usize>,
    /// Track both sides of nested pixel branches before the fire normal swizzles.
    pub fire_swizzle: bool,
    /// [`OWN_BARRIERS`]: the dwords of LDS the program's own arrays take.
    pub own_barriers: Option<u32>,
    /// The pixel shader waits for overlapping waves before accessing its UAVs.
    pub ordered_views: bool,
    /// [`EXCHANGED_ADDS`].
    pub exchanged_adds: bool,
    /// [`FLOAT_JOINS`].
    pub float_joins: bool,
    /// Recompute expressions to shorten live ranges and reduce register pressure.
    pub recompute: bool,
    /// Keep the raw load types chosen during lowering.
    pub keep_raw_types: bool,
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
    /// Sample 2D-array image ops as cube arrays (far-lamp light profiles).
    pub cube_arrays: bool,
    /// Guard `CS_TemporalResolve2_Water` fallback radiance loads with ray-ID bit 29.
    pub water_fallback: bool,
}

/// Programs whose `image_sample*` 2D-array ops sample a cube array (DXIL kind 9).
const CUBE_ARRAYS: &[u64] = include!("by_hash/cube_arrays.rs");

/// `CS_TemporalResolve2_Water` (`9a33a94e28209a2f`): its two 5-tap fallback
/// searches omit the depth-guided taps' ray-ID check (bit 29).
const WATER_RESOLVE: u64 = 0x9a33_a94e_2820_9a2f;
const WATER_FALLBACK_LOADS: &[usize] = &[
    0x12244, 0x12294, 0x122d0, 0x12314, 0x1236c,
    0x1246c, 0x124bc, 0x124f8, 0x1253c, 0x12594,
];
const WATER_RADIANCE: (u8, u32) = (1, 13 * 8);
const WATER_RAY_ID: (u8, u32) = (1, 6 * 8);
pub(super) const WATER_REJECT_BIT: u32 = 1 << 29;

pub(super) fn water_ray_load(active: bool, place: Option<(u8, u32)>) -> bool {
    active && place == Some(WATER_RAY_ID)
}

pub(super) fn water_fallback_load(active: bool, offset: usize) -> bool {
    active && WATER_FALLBACK_LOADS.contains(&offset)
}

/// Reuse the ray ID only if the same table already supplies its texture SRV.
pub(super) fn water_ray_view(
    radiance: Option<(u8, u32)>,
    user_data: u8,
    used: &[crate::UsedResource],
) -> Option<(u8, u32)> {
    (radiance == Some(WATER_RADIANCE)
        && used.iter().any(|u| {
            u.root == crate::RootType::Table
                && u.kind == crate::ResourceType::Srv
                && u.user_data == user_data
                && (u.slot, u.table_offset_dwords) == WATER_RAY_ID
                && u.dwords == 8
        }))
    .then_some(WATER_RAY_ID)
}

/// The two flag tests that need a console-wide branch, and the number of
/// single-use exchanges reserved per 8×8 band in the shadow tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Cascade {
    pub branches: [usize; 2],
    pub exchanges: u32,
}

/// A zero hit distance is valid. The Newton update divides by the
/// root and can turn sqrt(0) into NaN on wave32 Wine even with the
/// fallback select. The native instruction preserves zero.
pub(super) fn native_material_sqrt() -> bool {
    super::host_uses_wave32() && super::lower::under_wine()
}

impl Lowering {
    // The optional transform starts at the load of the enable flag.
    // The subsequent subtraction of the lower bound amplifies small
    // errors near black, especially before the luminance power.
    pub(super) fn in_aces_transform(&self, offset: usize) -> bool {
        let Some(pc) = self.aces_transform else { return false };
        // Refine the three color channels in each direction, leaving
        // the two auxiliary channels and the blend weight native.
        // The final pair raises normalized luminance to the configured power.
        matches!(offset.wrapping_sub(pc),
            0x134 | 0x148 | 0x14c | 0x170 | 0x17c | 0x194 |
            0x244 | 0x260 | 0x274 | 0x290 | 0x2a4 | 0x2c0 |
            0x404..=0x4c8 | 0x5dc | 0x5f4)
    }
}

static NVIDIA_WINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set alongside the host wave width before translating or opening shader caches.
/// The NVIDIA Wine path preserves the fused arithmetic used by the pedestrian mesh.
pub fn set_nvidia_wine(enabled: bool) {
    NVIDIA_WINE.store(enabled, std::sync::atomic::Ordering::Relaxed);
}

/// Whether translations target NVIDIA through Wine. Include this in the shader cache key.
pub fn nvidia_wine() -> bool {
    NVIDIA_WINE.load(std::sync::atomic::Ordering::Relaxed)
}

static TRANSPOSED_GRADIENTS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set beside [`set_nvidia_wine`], from what the device was seen to do
/// (`host::Host::transposes_gradients`).
pub fn set_transposed_gradients(transposed: bool) {
    TRANSPOSED_GRADIENTS.store(transposed, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the device exchanges dv/dx and du/dy on 2D SampleGrad. Include this in the shader cache key.
pub fn transposed_gradients() -> bool {
    TRANSPOSED_GRADIENTS.load(std::sync::atomic::Ordering::Relaxed)
}

fn pedestrian_mesh(h: u64, nvidia_wine: bool, wave32: bool) -> bool {
    h == 0xf1b5cf2ca8935bc7 && nvidia_wine && wave32
}

/// Apply the same code-dependent decisions for emission and the shader cache.
pub(super) fn program_lowering(h: u64, program: Option<&crate::native::NativeProgram>) -> Lowering {
    let mut rules = lowering(h);
    if let Some(p) = program
        && matches!(p.io, crate::native::StageIo::Cs(io) if io.threads == [32, 32, 1])
    {
        rules.scope_bins = super::feedback::scope_bins(&p.code);
    }
    if let Some(p) = program
        && matches!(p.io, crate::native::StageIo::Cs(io) if io.threads == [64, 1, 1] && io.lds_bytes() == 0)
    {
        rules.water_seed = super::feedback::particle_seed(&p.code);
    }
    rules.ordered_views = program.is_some_and(|p| p.ordered_wait().is_some());
    let refine = super::host_uses_wave32() && super::lower::under_wine();
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && !p.wave64 && io.threads == [32, 1, 1] && io.lds_bytes() == 0
        && super::lower::under_wine()
    {
        rules.skin_frame = super::feedback::skin_frame(&p.code);
    }
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && p.wave64 && io.threads == [8, 8, 1] && io.lds_bytes() == 0
    {
        rules.probe_endpoints = super::feedback::probe_endpoints(&p.code);
        if refine {
            rules.probe_indices = super::feedback::probe_indices(&p.code);
        }
        // One wave reduces the tile directly into multiple mip outputs.
        if p.used.iter().filter(|r| r.kind == crate::native::ResourceType::Uav).nth(1).is_some() {
            rules.occlusion_depth = super::feedback::occlusion_depth(&p.code);
        }
    }
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && p.wave64 && io.threads == [8, 8, 1] && io.lds_bytes() == 512
    {
        let (prepass, mask) = super::feedback::shadow_tile(&p.code);
        rules.shadow_mask_rne = mask;
        if super::lower::under_wine() {
            rules.ray_prepass = prepass;
        }
    }
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && p.wave64 && io.threads == [64, 1, 1] && io.lds_bytes() >= 512
    {
        let dynamic = io.lds_bytes() > 512;
        rules.particle_roots = super::feedback::particle_emitter(&p.code, dynamic, super::lower::under_wine());
    }
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && io.threads == [64, 1, 1] && io.lds_bytes() == 0
        && super::feedback::pose_records(&p.code)
    {
        rules.pose_terms = !super::lower::under_wine();
        if let Some(pc) = super::feedback::rotation_scale(&p.code) {
            rules.transform_scale = Some(TransformScale::Single(pc));
        }
    }
    if let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
    {
        match (io.threads, io.lds_bytes()) {
            ([16, 16, 1], 2048) => rules.histogram_depth = super::feedback::histogram_depth(&p.code),
            ([256, 1, 1], 8192) if super::lower::under_wine() => {
                rules.histogram_luminance = super::feedback::histogram_luminance(&p.code);
            }
            _ => {}
        }
    }
    if refine && let Some(p) = program
        && let crate::native::StageIo::Cs(io) = &p.io
        && io.threads == [16, 16, 1]
    {
        rules.aces_transform = super::feedback::aces_transform(&p.code);
    }
    if (rules.wet_decal || rules.dust_skin || refine)
        && let Some(p) = program.filter(|p| p.stage == crate::native::HwStage::Ps)
    {
        if refine && p.wave64 && matches!(&p.io, crate::native::StageIo::Ps { patches, .. } if patches.len() == 1) {
            rules.footage_hue = super::feedback::footage_hue(&p.code);
            rules.blend_start = super::feedback::blend_start(&p.code);
        }
        let features = super::feedback::pixel_features(&p.code);
        rules.packed_uv = refine && super::feedback::may_pack_uv(&p.code, &features);
        if features.srgb {
            rules.srgb_round_trip = super::feedback::round_trip(&p.code);
        }
        // The alpha prepass exports volume weight in the third render target.
        if refine && let crate::native::StageIo::Ps { patches, .. } = &p.io
            && let Some(patch) = patches.iter().find(|patch| patch.mrt == 2)
        {
            if features.volume {
                rules.volume_weight = super::feedback::volume_weight(&p.code);
            }
            if let Some(end) = rules.volume_weight
                && let Some(pc) = super::feedback::alpha_ramp(&p.code[..end])
            {
                rules.transform_scale = Some(TransformScale::Single(pc));
            }
            // The IR resolves the reaching definitions during emission.
            rules.deferred_roots = matches!(patch.code.as_slice(), [.., 0xf800002f, _]);
            if features.srgb && patches.len() == 3 {
                rules.color_logs = super::feedback::vector_srgb(&p.code, false)
                    .or_else(|| super::feedback::deferred_srgb(&p.code));
            }
            if patches.iter().any(|p| p.mrt == 4) {
                rules.normal_frame = features.frame && rules.deferred_roots && super::feedback::may_normalize_frame(&p.code);
                rules.tangent_rotation = features.tangent && super::feedback::may_rotate_tangent(&p.code);
                if features.srgb {
                    rules.deferred_srgb = super::feedback::deferred_srgb(&p.code);
                    if rules.deferred_srgb.is_none() {
                        rules.color_logs = super::feedback::vector_srgb(&p.code, true);
                    }
                }
            }
        }
    }
    rules
}

/// The lowering details of the program with hash `h`.
pub(super) fn lowering(h: u64) -> Lowering {
    let pedestrian = pedestrian_mesh(
        h,
        nvidia_wine(),
        super::host_uses_wave32(),
    );
    Lowering {
        alike: ALIKE.contains(&h),
        // The RX 7900 XTX produces incorrect volume texels in the
        // wave64 form. The wave32 lowering synchronizes the two halves
        // around the LDS depth reduction and the subsequent lane reads.
        particle_sum: matches!(h, 0x44a6539ff8525b85 | 0x980d5878e50db14d),
        color_logs: None,
        deferred_srgb: None,
        volume_weight: None,
        packed_uv: false,
        shadow_mask_rne: false,
        aces_transform: None,
        histogram_luminance: false,
        histogram_depth: None,
        occlusion_depth: false,
        decal_trail_rne: h == 0x42b9793b4aab6445,
        blend_start: None,
        footage_hue: None,
        // All three average horizontal pairs, then vertical pairs, and
        // only the top-left pixel writes the quarter-scaled result.
        composite_quad: matches!(h, 0x648649ea01675fc3 | 0x1965252b040ab7a1 | 0x6866a329e6c04b06)
            && !super::lower::under_wine(),
        length_sqrt: match h {
            // The transformed distance controls the quantized weight
            // in byte 30 of CS_InitSimBuffer records.
            0xdbfb6f9d172b3a43 if super::host_uses_wave32() && super::lower::under_wine() => Some(0x9a0),
            0xfe71a5c67edd3d84 if super::host_uses_wave32() && super::lower::under_wine() => Some(0x9b0),
            // Mesh Octa subtracts three nearly equal projected distances from this length.
            0x45f081396c2c59ba if !super::lower::under_wine() => Some(4316),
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
        deferred_roots: false,
        tangent_rotation: false,
        normal_frame: false,
        hair_sqrt: match h {
            0x0ce887704e52e51d => Some([3960, 4236]),
            0x4454eab1bf64eca9 => Some([4396, 4716]),
            _ => None,
        },
        pre_skin_hit: h == 0xa00c43b1ea2a7955 && super::lower::under_wine(),
        water_seed: None,
        underwater_dust_skin: h == 0x635fb84587970774 && !super::lower::under_wine(),
        bvh_velocity: h == 0x3cf39f4495b908d0 && !super::lower::under_wine(),
        mirror_normal: h == 0x7f0aad8f878f0f5b,
        wet_skin: h == 0x32b625e06f106d8c,
        wet_decal: h == 0x33076f25f1436137,
        dust_skin: h == 0xbc4241ef52a0fcea,
        srgb_round_trip: None,
        default_decal: h == 0xb3fab6a7f39d1a6a,
        wet_normal: h == 0x979be1a39ef9a780,
        dust_normal: h == 0x19b016f8eefc8642,
        ray_miss: h == 0x06bb6e728c7c99bf && super::lower::under_wine(),
        volumetric_miss: h == 0x47ab71a31354a7c6 && super::lower::under_wine(),
        voxel_resolve: h == 0x3257f01e42c55983 && super::lower::under_wine(),
        interior_color: h == 0x9aa61fc93f91d095
            || (h == 0x5dc7c4abc75d1545 && super::lower::under_wine()),
        ray_prepass: None,
        vfx_rotation: matches!(h, 0x5688b9f5564497f0 | 0x9c1c4d2e5a85fb46),
        octa_pixel_rtz: matches!(h, 0x7115e46a79c78f98 | 0x659fe9cae59dbd88 | 0xb8ca32a6899b87fb | 0xea98bc1ec4cdf863) && !super::lower::under_wine(),
        octa_tint_green: match h {
            0x3dd324679c102356 if !super::lower::under_wine() => Some(0xe50),
            0xafbd83c8d3eb99c3 if !super::lower::under_wine() => Some(0xc88),
            _ => None,
        },
        octa_projection: matches!(h, 0x2c4d89e197c8d862 | 0x6177c7e549659db2 | 0x6298b7be286f8d88 | 0x3e7798eea89d629b | 0x45f081396c2c59ba | 0x0bd4d80ad23b106b) && super::lower::under_wine(),
        patch_decode: h == 0x13bb8f0b03f87385 && !super::lower::under_wine(),
        probe_endpoints: None,
        probe_indices: None,
        glare_jitter: matches!(h, 0x691ab0d539b9f51e | 0x1fce7acf22f4114c | 0x09232bae5a0a5570 | 0x33752667e35cad09 | 0x357225cb9dbd788c | 0x839fde69821ee364 | 0x736a6cca2e05cb59 | 0x5760126ef26add10),
        star_hash: h == 0x6e750a37b1da6949,
        spline_estimate: h == 0xdeec5fb86d9cc5f3,
        transmission_weight: matches!(h, 0x1253722eb1910893 | 0x816603f9afe82213),
        bloom_weights: h == 0xc50fa56473d9f0cc,
        temporal_static: match h {
            0xefbcf9dafcf131b4 => Some(TemporalStatic::Base),
            0x5a9a7654ebd91aa1 => Some(TemporalStatic::EntityMask),
            _ => None,
        },
        weather_depth: h == 0x30be1c5169fd2b15,
        scope_bins: false,
        unpack_normal: h == 0x64fe9fa3cb71d57f && super::lower::under_wine(),
        bvh_angles: matches!(h, 0x81dc252c4d183e30 | 0x6b39336022e5e663 | 0x72f552f4553fb5f9)
            && super::lower::under_wine(),
        transform_scale: match h {
            // Pose normalization and inverse weight both feed the packed position.
            0xda1656ad2910e4c7 if super::host_uses_wave32() && super::lower::under_wine() =>
                Some(TransformScale::Float([0x338, 0x6e8])),
            0x45f081396c2c59ba if !super::lower::under_wine() =>
                Some(TransformScale::Octa { reciprocals: &[2432, 4568, 4596, 4640], inverse_roots: &[1572, 1644, 2308, 2396, 3084, 3124, 3140, 4212] }),
            0x2c4d89e197c8d862 if !super::lower::under_wine() => Some(TransformScale::Octa { reciprocals: &[1240], inverse_roots: &[352, 428, 608, 1104, 1204] }),
            0x6177c7e549659db2 if !super::lower::under_wine() => Some(TransformScale::Octa { reciprocals: &[1252], inverse_roots: &[352, 428, 616, 1116, 1216] }),
            0x3e7798eea89d629b if !super::lower::under_wine() => Some(TransformScale::Octa { reciprocals: &[1428], inverse_roots: &[452, 500, 600, 1272, 1392] }),
            0x6298b7be286f8d88 if !super::lower::under_wine() => Some(TransformScale::Octa { reciprocals: &[1396], inverse_roots: &[460, 464, 728, 1272, 1360] }),
            0xa2f4c380998f6582 if !super::lower::under_wine() => Some(TransformScale::Float([3048, 3068])),
            0xc774e4edbd8e2f5e if !super::lower::under_wine() => Some(TransformScale::Float([3852, 3876])),
            0xd906df088c16b334 if !super::lower::under_wine() => Some(TransformScale::Float([3780, 3804])),
            0xd3c3b87a3c1d5702 if !super::lower::under_wine() => Some(TransformScale::Float([6324, 6344])),
            0xe5face8b7b81929a if !super::lower::under_wine() => Some(TransformScale::Float([6324, 6344])),
            0xe90fe05c7ae36da0 if !super::lower::under_wine() => Some(TransformScale::Float([6324, 6344])),
            0xda5386c8a24f0916 if !super::lower::under_wine() =>
                Some(TransformScale::Lit { reciprocals: &[876], inverse_roots: &[820, 1176, 1180, 2048], length: Some(2088) }),
            0xdfe6f571c581cc23 | 0xe328a5035f143eab if !super::lower::under_wine() =>
                Some(TransformScale::Lit { reciprocals: &[888], inverse_roots: &[832, 1188, 1192, 1900], length: Some(1880) }),
            0xd0515370a5eb2123 | 0xf0f24c3237d3e89e if !super::lower::under_wine() =>
                Some(TransformScale::Lit { reciprocals: &[880, 2036, 2220], inverse_roots: &[824, 1180, 1184], length: None }),
            0xf4e1111b105e3a6a if !super::lower::under_wine() =>
                Some(TransformScale::Lit { reciprocals: &[880, 2184, 2288], inverse_roots: &[824, 1180, 1184, 2028], length: Some(2048) }),
            0xe88c2d331b2376e1 if !super::lower::under_wine() => Some(TransformScale::Wide([0x558, 0x56c])),
            0xa3f4ebd9b4493142 | 0xedba2c5eef751fb0 if !super::lower::under_wine() => Some(TransformScale::Wide([0x608, 0x61c])),
            0xfe14a1f16ccff2d8 if !super::lower::under_wine() => Some(TransformScale::Float([0x7b4, 0x7d0])),
            _ => None,
        },
        pose_terms: false,
        mesh_projection: match h {
            _ if super::lower::under_wine() => &[],
            0x45f081396c2c59ba => &[
                // Decode and transform the Octa basis.
                1380, 1392, 1564, 1568, 1604, 1616, 1628, 1636, 1640, 1840, 1852, 1876,
                1900, 1904, 1908, 1940, 1956, 1972, 1992, 2000,
                // Resolve the tile before rounding to its integer coordinates.
                2300, 2304, 2340, 2344, 2348, 2352, 2356, 2360, 2388, 2392, 2428, 2436,
                2444, 2452, 2460,
                // Normalize and rotate the three tile directions.
                2884, 2896, 2924, 2988, 2992, 2996, 3008, 3020, 3024, 3056, 3060, 3064,
                3232, 3236, 3240, 3248, 3252, 3256, 3264, 3268, 3272, 3288, 3292, 3296,
                3300, 3304, 3308, 3312, 3316, 3320,
                // Keep the squared length and the three final subtractions fused.
                4196, 4208, 4620, 4660, 4692,
            ],
            // Octa normalizes the three axes and clamps the camera height
            // before selecting tiles. A split multiply-add can move a UV
            // across a floor boundary even when the clip position agrees.
            // The first two variants also project the unnormalized position
            // onto the third axis. Splitting that dot product doubles the
            // residual in parameter 6.z on draw 65.
            0x2c4d89e197c8d862 => &[
                304, 332, 364, 376, 384, 404, 796, 800, 812, 1096, 1100, 1148,
                1152, 1156, 1160, 1164, 1168, 1184, 1200, 1236, 1244, 1252, 1260, 1268, 3312, 3332,
            ],
            0x6177c7e549659db2 => &[
                304, 332, 376, 380, 404, 424, 796, 800, 812, 1108, 1112, 1160,
                1164, 1168, 1172, 1176, 1180, 1196, 1212, 1248, 1256, 1264, 1272, 1280, 3220, 3228,
            ],
            0x3e7798eea89d629b => &[
                412, 432, 440, 476, 540, 572, 964, 972, 980, 1264, 1268, 1316,
                1320, 1324, 1348, 1352, 1356, 1372, 1388, 1424, 1432, 1440, 1448, 1456,
            ],
            0x6298b7be286f8d88 => &[
                412, 420, 424, 432, 444, 448, 972, 980, 988, 1264, 1268, 1304,
                1308, 1312, 1316, 1320, 1324, 1340, 1356, 1392, 1400, 1408, 1416, 1424,
            ],
            // Vertex decode and the matrix rows feeding the clip position.
            0xb19899fa004770c4 => &[
                580, 592, 600, 1780, 1784, 1788, 1792, 1800, 1804, 1808, 1812, 1864, 1868, 1872,
                1876, 1884, 1888, 1892, 1896, 1904, 1908, 1912, 1916,
            ],
            0xba7904b0503f7c06 | 0xbf06a0c480212c47 => &[
                628, 640, 648, 2132, 2172, 2176, 2192, 2196, 2232, 2244, 2248, 2328, 2332, 2336,
                2340, 2348, 2352, 2356, 2360, 2364, 2368, 2372, 2376,
            ],
            0xc1016a59561bf81b => &[
                548, 560, 568, 1328, 1336, 1344, 1360, 1364, 1368, 1380, 1384, 1388, 1420, 1424,
                1428, 1432, 1440, 1444, 1448, 1452,
            ],
            0xd4914ab8801212eb => &[
                604, 612, 620, 2112, 2144, 2152, 2192, 2196, 2204, 2256, 2272, 2312, 2316, 2320,
                2324, 2328, 2340, 2356, 2368, 2372,
            ],
            0xddb540d68d5213bf => &[
                724, 736, 744, 1992, 2124, 2156, 2192, 2212, 2228, 2232, 2236, 2248, 2252, 2320,
                2324, 2328, 2332, 2340, 2344, 2348, 2352,
            ],
            0xefc42f899249f886 => &[
                628, 640, 648, 2120, 2140, 2476, 2516, 2544, 2564, 2568, 2628, 2652, 2656, 2660,
                2664, 2724, 2728, 2732, 2736, 2936, 2940, 2944, 2948,
            ],
            0xf9ff103b00507598 => &[
                724, 736, 744, 2264, 2284, 2300, 2312, 2316, 2320, 2332, 2804, 2824, 2852, 2936,
                2940, 2944, 2948, 3036, 3052, 3056, 3060,
            ],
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
        // The tree velocity shader packs a tangent frame: refine its roots only.
        particle_roots: h == 0xaff8936db59182b7 && !super::lower::under_wine(),
        // In these mirror transforms a split product can cancel a
        // direction before normalization or perturb the projected
        // position on native D3D. The two VFX skin shaders can
        // also reverse a direction when only the roots are refined.
        skin_roots: (!super::lower::under_wine() && matches!(h,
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
        skin_frame: pedestrian.then_some(super::feedback::SkinFrame {
            rotation: [0x69c, 0x6a8, 0x4798, 0x5508],
            falloff: None,
        }),
        trail_readback: h == 0x4123439386c806cb,
        trail_coords: h == 0xd5cb9b9e4bae6429,
        probe_filter_rne: h == 0x09b5889f51b2bf19,
        alpha_blur: matches!(h, 0x3d002bca51069e01 | 0xf753697c1c03772b),
        glass_sum: h == 0x033ad459d9f03fa7 && !super::lower::under_wine(),
        wet_sum: h == 0x3a006d62d81ca297,
        water_extrema: h == 0x6f225b641c5b0708 && !super::lower::under_wine(),
        water_wave32: matches!(h, 0x6871d6e4b3ac9a10 | 0x5dc3b25986622949 | 0xa10179ab7eda0dc3),
        fire_swizzle: h == 0xef3c26559cad6bc2,
        own_barriers: OWN_BARRIERS.iter().find(|e| e.0 == h).map(|e| e.1),
        ordered_views: false,
        exchanged_adds: EXCHANGED_ADDS.contains(&h),
        float_joins: FLOAT_JOINS.contains(&h),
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
        keep_raw_types: matches!(h, 0x9a6eb0b35e956927 | 0x230256e20bfd61ab),
        // The shadow and raster classifiers access packed tile flags through R32_UINT.
        uint_buffer: matches!(
            h,
            0x9991e29feaa26e3e
                | 0x67353810417f6c19
                | 0x4e9b58cc637d9272
                | 0xeae3498e6553afa8
                | 0xb8f3f7979d6bbc50
        )
        .then_some((4, 480)),
        cube_arrays: CUBE_ARRAYS.contains(&h),
        water_fallback: h == WATER_RESOLVE,
    }
}

thread_local! {
    /// The lowering details of the program being emitted on this thread ([`enter_lowering`]).
    static LOWERING: std::cell::Cell<Lowering> =
        const { std::cell::Cell::new(Lowering {
            alike: false,
            water_extrema: false,
            water_wave32: false,
            wet_sum: false,
            glass_sum: false,
            particle_sum: false,
            shadow_mask_rne: false,
            volume_weight: None,
            color_logs: None,
            deferred_srgb: None,
            packed_uv: false,
            histogram_depth: None,
            occlusion_depth: false,
            histogram_luminance: false,
            aces_transform: None,
            decal_trail_rne: false,
            trail_coords: false,
            trail_readback: false,
            skin_frame: None,
            pedestrian: false,
            skin_roots: false,
            particle_roots: false,
            mirror_frame: false,
            mesh_projection: &[],
            pose_terms: false,
            transform_scale: None,
            bvh_angles: false,
            unpack_normal: false,
            probe_filter_rne: false,
            alpha_blur: false,
            scope_bins: false,
            weather_depth: false,
            composite_quad: false,
            length_sqrt: None,
            hair_sqrt: None,
            deferred_roots: false,
            tangent_rotation: false,
            normal_frame: false,
            pre_skin_hit: false,
            water_seed: None,
            dust_normal: false,
            wet_normal: false,
            underwater_dust_skin: false,
            bvh_velocity: false,
            mirror_normal: false,
            wet_skin: false,
            wet_decal: false,
            dust_skin: false,
            srgb_round_trip: None,
            default_decal: false,
            ray_miss: false,
            volumetric_miss: false,
            voxel_resolve: false,
            interior_color: false,
            ray_prepass: None,
            vfx_rotation: false,
            octa_pixel_rtz: false,
            octa_tint_green: None,
            octa_projection: false,
            glare_jitter: false,
            patch_decode: false,
            probe_endpoints: None,
            probe_indices: None,
            star_hash: false,
            spline_estimate: false,
            transmission_weight: false,
            bloom_weights: false,
            temporal_static: None,
            blend_start: None,
            footage_hue: None,
            fire_swizzle: false,
            own_barriers: None,
            ordered_views: false,
            exchanged_adds: false,
            float_joins: false,
            recompute: false,
            keep_raw_types: false,
            material_resolve: false,
            layered_resolve: false,
            skinning: false,
            serial_cascade: None,
            caustics: false,
            mesh_depth: false,
            uint_buffer: None,
            cube_arrays: false,
            water_fallback: false,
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
    // [`LDS_BYTES`], by the same code
    if let Some(bytes) = program.as_ref().and_then(|p| lds_rule(&p.code)) {
        f.u64(9);
        f.u32(bytes);
        any = true;
    }
    if let Some((header, limit)) = program.as_ref()
        .filter(|p| p.stage == crate::native::HwStage::Ps)
        .and_then(|p| super::extended_pixel_loop(&p.code)) {
        f.u64(30);
        f.usize(header);
        f.u32(limit);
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
            Rule::WaveScalars => 5,
        });
        any = true;
    }
    // the lowering lists
    let l = program_lowering(h, program.as_ref());
    if l != Lowering::default() {
        let Lowering {
            fire_swizzle,
            probe_endpoints, probe_indices, pedestrian,
            mirror_frame, mesh_projection, pose_terms, transform_scale,
            water_wave32, water_extrema, wet_sum, glass_sum, particle_sum, color_logs, deferred_srgb, volume_weight, packed_uv, shadow_mask_rne, occlusion_depth, histogram_depth, histogram_luminance, aces_transform, decal_trail_rne, alpha_blur, probe_filter_rne, trail_coords, trail_readback, skin_frame, skin_roots, particle_roots, bvh_angles, bvh_velocity, mirror_normal, unpack_normal, scope_bins, weather_depth, transmission_weight, bloom_weights, temporal_static, composite_quad, length_sqrt, hair_sqrt, deferred_roots, tangent_rotation, normal_frame, pre_skin_hit, water_seed, star_hash, dust_normal, wet_normal, wet_skin, underwater_dust_skin, wet_decal, dust_skin, srgb_round_trip, default_decal, ray_miss, voxel_resolve, volumetric_miss, interior_color, octa_pixel_rtz, octa_tint_green, ray_prepass, octa_projection, vfx_rotation, patch_decode, glare_jitter, spline_estimate, footage_hue, blend_start, alike, own_barriers, ordered_views, exchanged_adds, uint_buffer,
            float_joins, recompute, keep_raw_types, material_resolve, layered_resolve, mesh_depth, caustics, skinning, serial_cascade, cube_arrays, water_fallback,
        } = l;
        f.u64(4);
        f.bool(alike);
        // Former half-wave LDS, batch, count and sampler override slots in the cache key.
        f.bool(false);
        f.bool(false);
        f.bool(false);
        f.bool(false);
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
        if let Some(sites) = color_logs {
            f.u64(0x7267626c6f6701);
            for pc in sites { f.usize(pc as usize); }
        }
        if let Some(sites) = deferred_srgb {
            f.u64(0x6d69726c6702);
            for pc in sites {
                f.usize(pc as usize);
            }
        }
        if let Some(pc) = volume_weight {
            f.u64(0x70656465787001);
            f.usize(pc);
        }
        if packed_uv {
            f.u64(0x7061636b757601);
        }
        if shadow_mask_rne {
            f.u64(21);
        }
        if let Some(pc) = aces_transform {
            f.u64(0x6163657302);
            f.usize(pc);
        }
        if histogram_luminance {
            f.u64(0x6c756d01);
        }
        if occlusion_depth {
            f.u64(0x6f636301);
        }
        if let Some(sites) = histogram_depth {
            f.u64(22);
            for pc in sites { f.usize(pc); }
        }
        if decal_trail_rne {
            f.u64(24);
        }
        if let Some(pc) = blend_start {
            f.u64(0x626c656e6401);
            f.usize(pc);
        }
        if let Some(bounds) = footage_hue {
            f.u64(0x666f6f7402);
            for pc in bounds { f.usize(pc); }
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
        if normal_frame {
            f.u64(0x6e66726d01);
        }
        if tangent_rotation {
            f.u64(0x74616e6701);
        }
        if deferred_roots {
            f.u64(0x64667203);
        }
        if let Some(pc) = hair_sqrt {
            f.u64(0x68616972);
            for offset in pc { f.u64(offset as u64); }
        }
        if pre_skin_hit {
            f.u64(0x70736874);
        }
        if water_seed.is_some() {
            f.u64(if super::lower::under_wine() { 0x77736535 } else { 0x77736536 });
        }
        if let Some(sites) = srgb_round_trip {
            f.u64(0x77737205);
            for offset in sites.0 { f.u64(offset as u64); }
        }
        if default_decal {
            f.u64(if super::lower::under_wine() { 0x646563616c01 } else { 0x646563616c02 });
        }
        if dust_skin {
            f.u64(if super::lower::under_wine() { 0x64736b31 } else { 0x64736b32 });
        }
        if wet_decal {
            f.u64(if super::lower::under_wine() { 0x77646533 } else { 0x77646534 });
        }
        if underwater_dust_skin {
            f.u64(0x75647331);
        }
        if bvh_velocity {
            f.u64(0x62767631);
        }
        if mirror_normal {
            f.u64(0x6d6e7631);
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
        if ray_prepass.is_some() {
            f.u64(0x7270726501);
        }
        if vfx_rotation {
            f.u64(0x7666787201);
        }
        if octa_pixel_rtz {
            f.u64(0x6f637461707301);
        }
        if let Some(pc) = octa_tint_green {
            f.u64(0x74696e74010000 | pc as u64);
        }
        if octa_projection {
            f.u64(0x6f637461);
        }
        if patch_decode {
            f.u64(0x706174636801);
        }
        if let Some(sites) = probe_indices {
            f.u64(0x70726f62654901);
            for pc in sites { f.usize(pc.into()); }
        }
        if let Some(sites) = probe_endpoints {
            f.u64(0x70726f62654e04);
            for pc in sites.lower_logs { f.usize(pc.into()); }
            f.usize(sites.log.into());
            for pc in sites.lower.into_iter().flatten() { f.usize(pc.into()); }
        }
        if glare_jitter {
            f.u64(0x676c6172);
        }
        if star_hash {
            f.u64(if super::lower::under_wine() { 0x73746172 } else { 0x73746173 });
            f.bool(super::lower::under_wine());
        }
        if let Some(pass) = temporal_static {
            f.u64(match pass { TemporalStatic::Base => 0x74656d71, TemporalStatic::EntityMask => 0x74656d72 });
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
        match transform_scale {
            Some(TransformScale::Octa { .. }) => f.u64(0x6d697273636104),
            Some(TransformScale::Wide(_)) => f.u64(0x6d697273636101),
            Some(TransformScale::Single(pc)) => { f.u64(0x706f7365); f.u64(pc as u64); }
            Some(TransformScale::Float(_)) => f.u64(0x6d697273636102),
            Some(TransformScale::Lit { .. }) => f.u64(0x6d697273636103),
            None => {}
        }
        if pose_terms {
            f.u64(0x677569646502);
        }
        if !mesh_projection.is_empty() {
            f.u64(0x6d70726a09);
        }
        if mirror_frame {
            f.u64(0x6d6972726f7202);
        }
        if particle_roots {
            f.u64(0x70617274727102);
        }
        if skin_roots {
            f.u64(if super::lower::under_wine() { 0x736b696e02 } else { 0x736b696e04 });
        }
        if pedestrian {
            f.u64(0x7065646d65736801);
        }
        if let Some(site) = skin_frame {
            f.u64(0x736b696e01);
            for pc in site.rotation { f.usize(pc); }
            if let Some(curve) = site.falloff {
                f.u64(0x736b696e02);
                for pc in curve.exp.into_iter().chain(curve.log) { f.usize(pc); }
            }
        }
        if trail_readback {
            f.u64(0x747261696c7262);
        }
        if trail_coords {
            f.u64(33);
        }
        if probe_filter_rne {
            f.u64(31);
        }
        if alpha_blur {
            f.u64(25);
        }
        if glass_sum {
            f.u64(0x676c61737301);
        }
        if wet_sum {
            f.u64(17);
        }
        if water_extrema {
            f.u64(0x7476657801);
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
            f.u64(0x6361736302);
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
            f.u64(if native_material_sqrt() { 0x6d737102 } else { 34 });
        }
        if material_resolve {
            f.u64(if native_material_sqrt() { 0x6d737101 } else { 15 });
        }
        if recompute {
            f.u64(12);
        }
        if let Some((user_data, dword)) = uint_buffer {
            f.u64(8);
            f.u64(u64::from(user_data));
            f.u32(dword);
        }
        if cube_arrays {
            f.u64(0x6375626501);
        }
        if water_fallback {
            f.u64(0x776174657201);
            f.u32(WATER_REJECT_BIT);
            for (slot, dword) in [WATER_RADIANCE, WATER_RAY_ID] {
                f.u64(u64::from(slot));
                f.u32(dword);
            }
            f.list(WATER_FALLBACK_LOADS, |f, &offset| f.usize(offset));
        }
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

    pub(super) fn bool(&mut self, v: bool) {
        self.u64(u64::from(v));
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
    fn aces_lut_only_refines_the_shared_transform() {
        use super::super::lower::{TEST_HOST_WAVE32, under_wine};
        use crate::native::{ComputeIo, HwStage, NativeProgram, StageIo};
        for start in [0x80, 0x194] {
            let mut code = vec![0; start + 0x5f8];
            for (offset, word) in [
                (0x20, 0x3f834e3au32), (0x70, 0x3f83e0fc),
                (0x118, 0x38d1b717), (0x120, 0x38d1b717), (0x130, 0x38d1b717),
                (0x134, 0x7e0c4f06), (0x170, 0x7e0c4b06),
                (0x404, 0x7e064f03), (0x4c8, 0x7e084b04),
                (0x5dc, 0x7e064f03), (0x5f4, 0x7e104b03),
            ] {
                code[start + offset..start + offset + 4].copy_from_slice(&word.to_le_bytes());
            }
            let mut p = NativeProgram {
                stage: HwStage::Cs, wave64: true, vgprs: 32, layout: vec![], used: vec![],
                io: StageIo::Cs(ComputeIo { rsrc2: 0, threads: [16, 16, 1] }), code,
            };
            assert_eq!(super::super::feedback::aces_transform(&p.code), Some(start));
            for wave32 in [false, true] {
                crate::scoped(&TEST_HOST_WAVE32, Some(wave32), || {
                    let rules = program_lowering(0, Some(&p));
                    for pc in [0x134, 0x4c8, 0x5dc, 0x5f4] {
                        assert_eq!(rules.in_aces_transform(start + pc), wave32 && under_wine());
                    }
                    for pc in [start - 4, start + 0x158, start + 0x300, start + 0x554] {
                        assert!(!rules.in_aces_transform(pc));
                    }
                });
            }
            for offset in [0x70, 0x120, 0x134, 0x5f4] {
                p.code[start + offset + 1] ^= 4;
                assert_eq!(super::super::feedback::aces_transform(&p.code), None);
                p.code[start + offset + 1] ^= 4;
            }
            p.code.pop();
            assert_eq!(super::super::feedback::aces_transform(&p.code), None);
        }
    }

    #[test]
    fn sim_buffer_refines_only_the_distance_on_wave32_wine() {
        use super::super::lower::{TEST_HOST_WAVE32, under_wine};
        for wave32 in [false, true] {
            crate::scoped(&TEST_HOST_WAVE32, Some(wave32), || {
                assert_eq!(lowering(0xda1656ad2910e4c7).transform_scale,
                    (wave32 && under_wine()).then_some(TransformScale::Float([0x338, 0x6e8])));
                for (key, pc) in [(0xdbfb6f9d172b3a43, 0x9a0), (0xfe71a5c67edd3d84, 0x9b0)] {
                    assert_eq!(lowering(key).length_sqrt, (wave32 && under_wine()).then_some(pc));
                }
                for key in [0x93c52598be113a6b, 0x96ed122706539da9] {
                    assert_eq!(lowering(key).length_sqrt, None);
                }
            });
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
            (0xa2f4c380998f6582, TransformScale::Float([3048, 3068])),
            (0xc774e4edbd8e2f5e, TransformScale::Float([3852, 3876])),
            (0xd906df088c16b334, TransformScale::Float([3780, 3804])),
            (0xd3c3b87a3c1d5702, TransformScale::Float([6324, 6344])),
            (0xe5face8b7b81929a, TransformScale::Float([6324, 6344])),
            (0xe90fe05c7ae36da0, TransformScale::Float([6324, 6344])),
            (0xe88c2d331b2376e1, TransformScale::Wide([0x558, 0x56c])),
            (0xa3f4ebd9b4493142, TransformScale::Wide([0x608, 0x61c])),
            (0xedba2c5eef751fb0, TransformScale::Wide([0x608, 0x61c])),
            (0xfe14a1f16ccff2d8, TransformScale::Float([0x7b4, 0x7d0])),
            (0xda5386c8a24f0916, TransformScale::Lit { reciprocals: &[876], inverse_roots: &[820, 1176, 1180, 2048], length: Some(2088) }),
            (0xdfe6f571c581cc23, TransformScale::Lit { reciprocals: &[888], inverse_roots: &[832, 1188, 1192, 1900], length: Some(1880) }),
            (0xe328a5035f143eab, TransformScale::Lit { reciprocals: &[888], inverse_roots: &[832, 1188, 1192, 1900], length: Some(1880) }),
            (0xd0515370a5eb2123, TransformScale::Lit { reciprocals: &[880, 2036, 2220], inverse_roots: &[824, 1180, 1184], length: None }),
            (0xf0f24c3237d3e89e, TransformScale::Lit { reciprocals: &[880, 2036, 2220], inverse_roots: &[824, 1180, 1184], length: None }),
            (0xf4e1111b105e3a6a, TransformScale::Lit { reciprocals: &[880, 2184, 2288], inverse_roots: &[824, 1180, 1184, 2028], length: Some(2048) }),
        ] {
            assert_eq!(lowering(h).transform_scale, (!super::super::lower::under_wine()).then_some(sites));
            assert!(lowering(h ^ 1).transform_scale.is_none());
            assert!(!lowering(h).mirror_frame);
        }
        for h in [0xc471b8f4967d296a, 0xe87d225c40a2134f] {
            assert_eq!(lowering(h).mirror_frame, !super::super::lower::under_wine());
            assert!(!lowering(h ^ 1).mirror_frame);
            assert!(!lowering(h).skin_roots);
        }
    }

    #[test]
    fn skin_roots_leave_angle_and_deformation_operations_alone() {
        let tree = lowering(0xaff8936db59182b7);
        assert!(!tree.skin_roots);
        assert_eq!(tree.particle_roots, !super::super::lower::under_wine());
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
    fn glass_opacity_sum_is_local_to_the_native_transmission_shader() {
        let h = 0x033ad459d9f03fa7;
        assert_eq!(lowering(h).glass_sum, !super::super::lower::under_wine());
        assert!(!lowering(h ^ 1).glass_sum);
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
        assert!(lowering(0xefbcf9dafcf131b4).temporal_static.unwrap().alpha_load(0x424));
        let masked = lowering(0x5a9a7654ebd91aa1).temporal_static.unwrap();
        for pc in [0x108, 0x120, 0x128, 0x14c, 0x158, 0x17c, 0x1e8, 0x1f4, 0x328] {
            assert!(masked.alpha_load(pc));
        }
        for pc in [0x1a0, 0x410, 0x424, 0x5b0, 0x634, 0x674, 0x688] {
            assert!(!masked.alpha_load(pc));
        }
        assert!(lowering(0xefbcf9dafcf131b5).temporal_static.is_none());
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
    fn particle_seed_requires_two_axes_and_integer_quantization() {
        use super::super::feedback::particle_seed;
        let words = [0xbf800000u32, 0x0e1006ff, 0x3dd32618, 0x0e0a04ff, 0x3dd32618,
            0x7e104108, 0x7e344105, 0x061210ff, 0x420551ec, 0x060e34ff, 0x420551ec,
            0x7e0a4105, 0x0e0a0aff, 0x477fff00, 0x7e121105];
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        assert_eq!(particle_seed(&code), Some([4, 12]));
        assert_eq!(particle_seed(&code[4..]), Some([0, 8]));
        for (index, bit) in [(1, 9), (5, 0), (9, 9), (10, 0), (11, 17), (14, 0)] {
            let mut bad = words;
            bad[index] ^= 1 << bit;
            assert_eq!(particle_seed(&bad.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>()), None);
        }
        assert_eq!(particle_seed(&code[..code.len() - 1]), None);
    }

    #[test]
    fn seed_coordinates_include_accumulators_but_skip_overwritten_values() {
        let words = [
            0x7e04542cu32, // rcp v2, s44
            0x7e06542d,    // rcp v3, s45 (overwritten)
            0x7e064f09,    // log v3, v9
            0x5604090d,    // fmac v2, v13, v4
            0x0e1006ff, 0x3dd32618, // mul v8, 0.1031, v3
            0x0e0a04ff, 0x3dd32618, // mul v5, 0.1031, v2
            0xbf810000,
        ];
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = crate::ir::build(&code, false, 16).unwrap();
        let mut sites = super::super::feedback::seed_inputs(&p, [16, 24]);
        sites.sort_unstable();
        assert_eq!(sites, [0, 8, 12]);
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
            0xa9dd1f73ef4babbe, 0xbc7fd4d29d5de09a,
            0xb19899fa004770c4, 0xba7904b0503f7c06, 0xbf06a0c480212c47,
            0xc1016a59561bf81b, 0xd4914ab8801212eb, 0xddb540d68d5213bf,
            0xefc42f899249f886, 0xf9ff103b00507598,
        ] {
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
    fn octa_pixel_rounding_is_native_and_excludes_tint() {
        for h in [0x7115e46a79c78f98, 0x659fe9cae59dbd88, 0xb8ca32a6899b87fb, 0xea98bc1ec4cdf863] {
            assert_eq!(lowering(h).octa_pixel_rtz, !crate::emit::lower::under_wine());
        }
        for (h, pc) in [(0x3dd324679c102356, 0xe50), (0xafbd83c8d3eb99c3, 0xc88)] {
            assert_eq!(lowering(h).octa_tint_green, (!crate::emit::lower::under_wine()).then_some(pc));
            assert_eq!(lowering(h ^ 1).octa_tint_green, None);
            assert!(!lowering(h).octa_pixel_rtz);
        }
    }

    #[test]
    fn octa_refinement_is_specific_to_the_projection_variants() {
        for h in [0x2c4d89e197c8d862, 0x6177c7e549659db2, 0x6298b7be286f8d88, 0x3e7798eea89d629b, 0x45f081396c2c59ba] {
            assert_eq!(lowering(h).octa_projection, crate::emit::lower::under_wine());
            assert!(!lowering(h ^ 1).octa_projection);
            let native = !crate::emit::lower::under_wine();
            assert_eq!(matches!(lowering(h).transform_scale, Some(TransformScale::Octa { .. })), native);
            assert_eq!(!lowering(h).mesh_projection.is_empty(), native);
            assert!(lowering(h ^ 1).transform_scale.is_none());
        }
        assert_eq!(lowering(0x0bd4d80ad23b106b).octa_projection, crate::emit::lower::under_wine());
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
    fn underwater_dust_normal_is_native_and_specific_to_skin() {
        assert_eq!(lowering(0x635fb84587970774).underwater_dust_skin, !super::super::lower::under_wine());
        assert!(!lowering(0x32b625e06f106d8c).underwater_dust_skin);
        assert!(!lowering(0xbc4241ef52a0fcea).underwater_dust_skin);
    }

    #[test]
    fn bvh_velocity_frame_is_specific_to_native_default_skinning() {
        assert_eq!(lowering(0x3cf39f4495b908d0).bvh_velocity, !super::super::lower::under_wine());
        assert!(!lowering(0x8f9eb68d0c6dd5cf).bvh_velocity);
        assert!(!lowering(0x023439f44041b689).bvh_velocity);
    }

    #[test]
    fn mirror_normal_is_specific_to_the_alpha_clipped_pixel_pass() {
        assert!(lowering(0x7f0aad8f878f0f5b).mirror_normal);
        assert!(!lowering(0xc471b8f4967d296a).mirror_normal);
        assert!(!lowering(0xe87d225c40a2134f).mirror_normal);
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
    fn scope_bins_require_the_same_index_and_peak_source() {
        use super::super::feedback::{immediate_peak, scope_bins};
        let mut code: Vec<_> = [0xe0c82000u32, 0x80020200, 0xe0002000, 0x80020000,
            0xbf8c3f70, 0xe0e00000, 0x80000000].into_iter().flat_map(u32::to_le_bytes).collect();
        assert!(scope_bins(&code) && immediate_peak(&code, 0));
        for i in [4, 6, 12, 14, 25] {
            code[i] ^= 1;
            assert!(!scope_bins(&code) && !immediate_peak(&code, 0));
            code[i] ^= 1;
        }
        assert!(!scope_bins(&code[..20]));
    }

    #[test]
    fn clamp_only_the_masked_trail_depth_prepass() {
        assert!(lowering(0xd5cb9b9e4bae6429).trail_coords);
        assert!(!lowering(0xf5eb079956ef961e).trail_coords);
        assert!(!lowering(0xc214b314ab910fcc).trail_coords);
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
    fn normalized_mask_bias_rounds_to_nearest() {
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
        let lights = lowering(0x6f225b641c5b0708);
        assert_eq!(lights.water_extrema, !super::super::lower::under_wine());
        assert!(!lowering(0x5dc3b25986622949).water_extrema);
        let _guard = enter_lowering(lights);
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
            assert!(!l.caustics && !l.mesh_depth);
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
            assert!(!l.material_resolve && !l.mesh_depth);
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
                assert!(!l.keep_raw_types && !l.material_resolve);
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
            assert_eq!(native_material_sqrt(), wave32 && super::super::lower::under_wine());
            let _other = enter_lowering(lowering(0x922e1d0ee1e19a85));
            assert!(!current_lowering().material_resolve);
            {
                let _standard = enter_lowering(lowering(0x230256e20bfd61ab));
                let l = current_lowering();
                assert!(l.material_resolve);
                assert!(l.keep_raw_types);
                assert!(l.float_joins);
            }
            assert!(!current_lowering().material_resolve);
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

    /// Each program once per table: of a hash [`WHOLE`] or [`OWN_BARRIERS`] names
    /// twice only the first entry would be read, and a list that names one twice holds a copy
    /// meant for another program. ([`CODE`] may hold several stretches of one program's code.)
    /// The tables are grouped by program family, not sorted; lookups and [`rules_for`] do not
    /// depend on the order.
    #[test]
    fn tables_name_each_program_once() {
        let tables = [
            ("WHOLE", WHOLE.iter().map(|e| e.0).collect()),
            ("OWN_BARRIERS", OWN_BARRIERS.iter().map(|e| e.0).collect()),
            ("ALIKE", ALIKE.to_vec()),
            ("EXCHANGED_ADDS", EXCHANGED_ADDS.to_vec()),
            ("FLOAT_JOINS", FLOAT_JOINS.to_vec()),
            ("STRIPPED_GONE", STRIPPED_GONE.to_vec()),
            ("CUBE_ARRAYS", CUBE_ARRAYS.to_vec()),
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

    #[test]
    fn lds_bytes_go_with_replaced_code() {
        for &(len, fnv, bytes) in LDS_BYTES {
            assert!(
                CODE.iter().any(|r| r.len == len && r.fnv == fnv && r.every_host),
                "{len} bytes, {fnv:#018x}: LDS for code no rule of CODE replaces on every host"
            );
            assert!(
                bytes.is_multiple_of(512) && bytes <= 32 * 1024,
                "{fnv:#018x}: {bytes} bytes of LDS"
            );
            assert_eq!(LDS_BYTES.iter().filter(|e| e.0 == len && e.1 == fnv).count(), 1);
            assert_eq!(lds_rule_for_key(len, fnv), Some(bytes));
        }
        let s_endpgm_s_nop = [0x00, 0x00, 0x81, 0xBF, 0x00, 0x00, 0x80, 0xBF];
        assert_eq!(lds_rule(&s_endpgm_s_nop), None);
        let header = crate::native::ComputeIo { rsrc2: 3 << 15, threads: [8, 8, 1] };
        assert_eq!(lds_bytes(&s_endpgm_s_nop, &header), 1536);
    }

    #[test]
    fn cube_arrays_and_water_fallback_rules_match_exact_targets() {
        for &h in CUBE_ARRAYS {
            assert!(lowering(h).cube_arrays, "{h:016x} must enable cube_arrays");
        }
        assert!(!lowering(0).cube_arrays);
        assert!(lowering(WATER_RESOLVE).water_fallback);
        assert!(!lowering(WATER_RESOLVE ^ 1).water_fallback);
        for &offset in WATER_FALLBACK_LOADS {
            assert!(water_fallback_load(true, offset));
            assert!(!water_fallback_load(false, offset));
        }
        assert!(!water_fallback_load(true, 0x112bc));
        assert!(water_ray_load(true, Some(WATER_RAY_ID)));
        assert!(!water_ray_load(false, Some(WATER_RAY_ID)));
        assert!(!water_ray_load(true, Some(WATER_RADIANCE)));
        let ray_id = crate::UsedResource {
            root: crate::RootType::Table,
            kind: crate::ResourceType::Srv,
            user_data: 4,
            slot: 1,
            table_offset_dwords: 48,
            lower_bound: 0,
            stride: 0,
            dwords: 8,
        };
        assert_eq!(water_ray_view(Some(WATER_RADIANCE), 4, &[ray_id]), Some(WATER_RAY_ID));
        assert_eq!(water_ray_view(Some(WATER_RAY_ID), 4, &[ray_id]), None);
        assert_eq!(water_ray_view(Some(WATER_RADIANCE), 5, &[ray_id]), None);
        assert_eq!(water_ray_view(Some(WATER_RADIANCE), 4, &[]), None);
        // Raster classifier R32_UINT coverage includes eae3498e and b8f3f797.
        assert_eq!(lowering(0xeae3498e6553afa8).uint_buffer, Some((4, 480)));
        assert_eq!(lowering(0xb8f3f7979d6bbc50).uint_buffer, Some((4, 480)));
    }
}
