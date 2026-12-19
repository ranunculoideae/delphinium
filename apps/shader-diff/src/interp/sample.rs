//! Sampling in the reference interpreter: `image_sample_lz`,
//! `image_sample_l`, `image_sample_c_lz` and `image_gather4_lz` (and their
//! `_o` forms), from texels
//! as [`Memory::texel`](super::Memory::texel) gives them, in exact (f64)
//! arithmetic. The hardware filters with fixed-point weights and LOD
//! fractions and its own sRGB curve, so compare filtered results with a
//! tolerance (about 2^-8 of the spread of the texels blended); decisions
//! its rounding could tip are refused instead (see [`EDGE`]). With a
//! caller's sampler ([`Memory::sample`](super::Memory::sample)), an `_lz`
//! result is the sampler's where it is this one's within 2^-7 (of the largest
//! texel blended, of a float format): the
//! hardware's rounding, which a later decision may hang on; and at a
//! coordinate not finite (whose texel no source says) or within [`EDGE`] of
//! a rounding edge (where its rounding decides) the sampler's own.
//!
//! Sources, as for loads (the `image` module): AMD's "RDNA 2" ISA reference
//! (November 2020) by section, then PAL (`gfx10_sq_ko_reg.h`,
//! `gfx9Device.cpp`). The ISA names filters, address modes and compare
//! functions without defining them; their definitions here are Direct3D's
//! (the D3D11.3 functional spec: texel addressing, point and linear
//! filtering, `SampleCmp`, `Gather`), which the console's driver maps these
//! fields from. What none of them pins down is refused.
//!
//! - The S# ([`SamplerDescriptor`]): ISA 8.2.7 Table 46 at PAL's gfx10
//!   `sq_img_samp_t` positions; bits no field here holds must be 0 (PAL's
//!   `DERIV_ADJUST_EN` among them).
//! - Address VGPRs (8.2.4 Table 43, 8.2.5): for `_c` the reference (32 bits
//!   even with `A16`, Table 41), then floats x, y, the slice or z, then for
//!   `_l` the LOD (f16 pairs with `A16`).
//! - Normalized coordinates only (`UNRM` and `FORCE_UNNORMALIZED` refused):
//!   texel space is `x * size` of the level. Point sampling takes texel
//!   `floor(u)`; linear the two around `u - 0.5`, weighted by its fraction,
//!   per axis; a 3D z by `Z_FILTER` (0: as x and y, Table 46). An array's
//!   slice is the nearest, clamped to the view (`BASE_ARRAY` to `DEPTH`).
//!   `TRUNC_COORD` ("texel coordinate rounding or truncation") only moves a
//!   coordinate within the hardware's sub-texel precision, where decisions
//!   are refused, so both values are modelled.
//! - Address modes (`CLAMP_X/Y/Z`) on texel indices: wrap, mirror, clamp to
//!   the last texel, mirror once, border; the half-border and mirror-once
//!   border modes are refused. Border texels: Table 46 lists opaque black,
//!   transparent black, white and the table, unnumbered; PAL and Mesa's
//!   `SQ_TEX_BORDER_COLOR` number them 0 transparent black, 1 opaque black,
//!   2 white, 3 the table. Types 0 and 2 are 0 and 1 in every channel,
//!   however `BC_SWIZZLE` orders them; opaque black is (0, 0, 0, 1) with
//!   `BC_SWIZZLE` 0 (whether it orders the fixed colors is not said, so
//!   another is refused). The table and border texels of integer formats
//!   are refused; under PCF a border texel compares as its first channel
//!   (as a texel's x).
//! - Levels: `_lz` the view's first (12.16, Table 44: "level 0"; an S#
//!   `MIN_LOD` is refused). `_l`: the LOD clamped to the S# `MIN_LOD` and
//!   `MAX_LOD` (u4.8 in view space, Table 46) and to the view, then
//!   `MIP_FILTER`: none the base level, point the nearest, linear the two
//!   around it. `PERF_MIP` snaps fractions to the nearest level by a range
//!   not given, so a fractional linear LOD with it set is refused.
//!   `MIP_POINT_PRECLAMP` (PAL) has point filtering round before the
//!   clamps or after, which is not said: with it set, a point-filtered LOD
//!   the clamps move to a fraction of a level is refused (to a whole level,
//!   either order takes it).
//! - With an explicit LOD (including level zero), aniso linear min and mag and linear mip
//!   blending use the supplied level without directional gradients.
//! - Refused S# options: other anisotropy settings, min and mag
//!   filters that differ, min/max filter modes, `MC_COORD_TRUNC`, degamma
//!   overrides, LOD biases (but those that only lower a level-0 LOD,
//!   which the clamps keep at level 0), `PERF_Z` on a linear 3D z; and a
//!   T# with
//!   `CORNER_SAMPLES` or a 3D T# in UAV mode. `BLEND_PRT` concerns
//!   partially resident images only, which a T# here cannot be.
//! - Values: each texel converted as a load converts it (sRGB to linear
//!   first), filtered per channel, then `DST_SEL` and `DMASK` as for loads.
//!   Integer and scaled formats are refused but by gathers, non-finite
//!   texels by filters that blend them with others or compare them (a tap
//!   alone, of weight 1, gives the texel).
//! - `_c` (PCF): per texel `reference OP texel.x` by `DEPTH_COMPARE_FUNC`,
//!   1 or 0, filtered (`SampleCmp`; PAL passes the API's compare function
//!   through, `gfx9Device.cpp`); one component, `DST_SEL` x. Unorm formats
//!   (a reference outside 0..1, or within one unit of the last place of a
//!   texel, is the caller's sampler's or refused: whether the reference is
//!   clamped or quantized is not said) and 32-bit floats only.
//! - `image_gather4_lz` and `image_gather4_l` at an integral LOD
//!   (Table 40: four texels, a single component each):
//!   the texels linear filtering would blend, of the component `DMASK`
//!   picks (`DST_SEL` that same channel), unfiltered, in `Gather`'s order
//!   (u0, v1), (u1, v1), (u1, v0), (u0, v0); 2D and 2D arrays (Table 43).
//! - `image_sample` (implicit derivatives) is not modelled here: the level
//!   of detail and the filtering are the hardware's own (and `image_get_lod`'s
//!   level). It is asked of
//!   [`Memory::sample`](super::Memory::sample) ([`Sample`]), with each
//!   lane's derivatives as the texture unit takes them from its quad: lanes
//!   4q..4q+3 are a quad, lane k of it column k & 1 and row k >> 1 (ISA
//!   "2x2 group of screen-aligned pixels"; a compute wave's lanes group the
//!   same, as Mesa's RADV lays out compute derivative groups), across x the
//!   top right's coordinates less the top left's, across y the bottom
//!   left's less the top left's, the same for the quad's four lanes
//!   ("coarse"). Lanes EXEC leaves out give their coordinates all the same
//!   (the console's compiler leaves whole-quad mode before such samples:
//!   `s_and_b64 exec, exec, s[12:13]`, then `image_sample`), what they last
//!   computed. Where such a lane was off already when the lane's
//!   coordinates were written, the console reads its stale VGPRs, and DXIL
//!   leaves a derivative across a lane that is not active undefined: with
//!   [`Memory::alone`](super::Memory::alone) the sampling lane's own
//!   coordinates stand in for them, and what hangs on them is left
//!   unjudged, not compared within a tolerance.
//!   For an implicit cube sample each quad lane supplies its own direction
//!   before differencing. Unnormalized coordinates and integer formats are refused. The
//!   S# goes to the sampler as it is. `image_sample_d` the same, with the
//!   derivatives its address gives before the coordinates (Table 43: each
//!   coordinate's across x, then across y, as Mesa's `ac_nir_to_llvm` packs
//!   them; a cube's, of s and t). With `A16`, each direction starts a new
//!   dword of packed half floats. A lane's derivatives
//!   not finite give a level of detail not said: what hangs on it is left
//!   unjudged, as above, its derivatives 0 in the run alone. Of a cube, the
//!   sampler's cube is asked at the direction s, t and c below stand for,
//!   its derivatives that direction's changes. `image_sample_b` the same, its quad's
//!   derivatives times 2^bias (the address's first dword, low half with `A16`, clamped to
//!   [-16, 15.99] as `SampleBias`'s): the level of detail is their log2, so
//!   the bias adds to it (and to an anisotropic one's, whose ratio is
//!   kept); a bias not finite, refused.
//! - Cubes: s and t in [1, 2] on face c (the console's compiler adds 1.5 to
//!   `v_cubesc`, `v_cubetc` over `|v_cubema|`, which is twice the major axis,
//!   and takes `v_cubeid` for c, as Mesa's `ac_prepare_cube_coords`), as a
//!   2D array's slice c at s - 1, t - 1, clamped to the face whatever the
//!   S#'s address modes. Seamless filtering across a face's edge is not
//!   said and not modelled (a world's cube has every face's edge texels
//!   alike). Cube arrays and a face not an integer 0 to 5 are refused.
//! - `_o` forms: the address's first dword holds texel offsets (8.2.4 Table
//!   43), signed 6-bit fields at bits 0, 8 and 16 for x, y and z (as Mesa's
//!   `ac_nir_to_llvm` packs them), added to the coordinates in each level's
//!   texel space before addressing (D3D's offsets). Other bits, a field for
//!   an axis the image lacks, and cubes are refused.
//! - D16 results of an odd count leave the last VGPR's high half as image
//!   loads do ([`super::image`]). Refused: the other sampling opcodes.

use super::image::{address, float_register, image_format, view_level};
use super::{Fields, ImageDescriptor, Machine, Mem, Num, R, Stop, Wave, dst_select, f16_to_f64, pow2, unsupported};

/// An S# field from its bits.
trait Bits {
    fn of(bits: u32) -> Self;
}

impl Bits for bool {
    fn of(bits: u32) -> Self {
        bits != 0
    }
}

impl Bits for u8 {
    fn of(bits: u32) -> Self {
        bits as u8
    }
}

impl Bits for u16 {
    fn of(bits: u32) -> Self {
        bits as u16
    }
}

/// [`SamplerDescriptor`] and its encoding from fields `name: type = dword
/// [first bit; bits]`.
macro_rules! sampler_descriptor {
    ($($(#[$doc:meta])* $name:ident: $ty:ty = $word:literal [$at:literal; $bits:literal],)*) => {
        /// The fields of a GFX10 sampler (S#), ISA 8.2.7 Table 46 at the bit
        /// positions of PAL's gfx10 `sq_img_samp_t`.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct SamplerDescriptor {
            $($(#[$doc])* pub $name: $ty,)*
        }

        /// `s` in the hardware layout.
        pub fn encode_sampler_descriptor(s: &SamplerDescriptor) -> [u32; 4] {
            let mut w = [0u32; 4];
            $(w[$word] |= (u32::from(s.$name) & ((1 << $bits) - 1)) << $at;)*
            w
        }

        /// The fields of the S# `w`, or the bits it sets that no field holds.
        pub fn decode_sampler_descriptor(w: [u32; 4]) -> Result<SamplerDescriptor, String> {
            let s = SamplerDescriptor { $($name: Bits::of(w[$word] >> $at & ((1 << $bits) - 1)),)* };
            let again = encode_sampler_descriptor(&s);
            match (0..4).find(|&k| again[k] != w[k]) {
                Some(k) => Err(format!("an S# with dword {k} bits {:#010x} set (not modelled)", again[k] ^ w[k])),
                None => Ok(s),
            }
        }
    };
}

sampler_descriptor! {
    /// Address modes: 0 wrap, 1 mirror, 2 clamp to the last texel, 3 mirror
    /// once, 4 clamp half border, 5 mirror once half border, 6 clamp to
    /// border, 7 mirror once to border.
    clamp_x: u8 = 0[0; 3],
    clamp_y: u8 = 0[3; 3],
    clamp_z: u8 = 0[6; 3],
    /// 0 is 1:1.
    max_aniso_ratio: u8 = 0[9; 3],
    /// 0 never, 1 less, 2 equal, 3 less or equal, 4 greater, 5 not equal,
    /// 6 greater or equal, 7 always.
    depth_compare_func: u8 = 0[12; 3],
    force_unnormalized: bool = 0[15; 1],
    aniso_threshold: u8 = 0[16; 3],
    mc_coord_trunc: bool = 0[19; 1],
    force_degamma: bool = 0[20; 1],
    aniso_bias: u8 = 0[21; 6],
    trunc_coord: bool = 0[27; 1],
    disable_cube_wrap: bool = 0[28; 1],
    /// 0 blend, 1 min, 2 max.
    filter_mode: u8 = 0[29; 2],
    skip_degamma: bool = 0[31; 1],
    /// u4.8, the view's levels (0 is `BASE_LEVEL`).
    min_lod: u16 = 1[0; 12],
    max_lod: u16 = 1[12; 12],
    perf_mip: u8 = 1[24; 4],
    perf_z: u8 = 1[28; 4],
    /// s6.8.
    lod_bias: u16 = 2[0; 14],
    lod_bias_sec: u8 = 2[14; 6],
    /// 0 point, 1 bilinear, 2 aniso point, 3 aniso linear.
    xy_mag_filter: u8 = 2[20; 2],
    xy_min_filter: u8 = 2[22; 2],
    /// 0 none (as x and y), 1 point, 2 linear.
    z_filter: u8 = 2[24; 2],
    /// 0 none (the base level), 1 point, 2 linear.
    mip_filter: u8 = 2[26; 2],
    mip_point_preclamp: bool = 2[28; 1],
    aniso_override: bool = 2[29; 1],
    blend_prt: bool = 2[30; 1],
    border_color_ptr: u16 = 3[0; 12],
    /// 0 transparent black, 1 opaque black, 2 white, 3 the border color
    /// table (PAL's and Mesa's order).
    border_color_type: u8 = 3[30; 2],
}

/// How near a decision the hardware's rounding could tip (a texel edge for
/// point sampling, a texel center for gathers, a slice or level halfway)
/// may come before it is refused: 2^-8, the sub-texel and LOD precision
/// Direct3D asks for at least.
pub const EDGE: f64 = 1.0 / 256.0;

/// Refuses `x` within [`EDGE`] of an integer (`half`: an integer + 0.5).
fn clear_of(name: &str, what: &str, x: f64, half: bool) -> R<()> {
    let y = if half { x - 0.5 } else { x };
    if (y - y.round()).abs() < EDGE {
        return Err(Stop::Undecided(format!("{name} with a {what} within 2^-8 of a rounding edge ({x})")));
    }
    Ok(())
}

/// Texel `i` of an axis of `n` by address mode `mode`; `None` the border.
fn texel_index(name: &str, i: i64, n: u32, mode: u8) -> R<Option<u32>> {
    let n = i64::from(n);
    let i = match mode {
        0 => i.rem_euclid(n),
        1 => match i.rem_euclid(2 * n) {
            m if m < n => m,
            m => 2 * n - 1 - m,
        },
        2 => i.clamp(0, n - 1),
        3 => (if i < 0 { -1 - i } else { i }).min(n - 1),
        6 if (0..n).contains(&i) => i,
        6 => return Ok(None),
        _ => return unsupported(format!("{name} with address mode {mode}")),
    };
    Ok(Some(i as u32))
}

/// The texels along an axis of `n` at texel-space `u`, with weights: texel
/// `floor(u)`, or (`linear`) the two around `u - 0.5`. `pair` (a gather)
/// refuses `u` near a texel center, where the two change.
fn axis(name: &str, u: f64, n: u32, mode: u8, linear: bool, pair: bool) -> R<Vec<(Option<u32>, f64)>> {
    // Clamping, mirroring once and the border take the edge texel or the border two texels past
    // the edge, however far u is and it rounds: u as two and a quarter past.
    let far = f64::from(n) + 2.25;
    let u = if matches!(mode, 2 | 3 | 6) { u.clamp(-far, far) } else { u };
    // 2^13 texels: an f32 product's rounding stays well under EDGE.
    if u.abs() > 8192.0 {
        return Err(Stop::Undecided(format!("{name} at texel {u}")));
    }
    // (A point at the image's edge, where clamping or mirroring once makes the texels on
    // either side one, is clear of it.)
    let edge = !linear && matches!(mode, 2 | 3) && (u.round() == 0.0 || u.round() == f64::from(n));
    if (pair || !linear) && !edge {
        clear_of(name, "coordinate", u, linear)?;
    }
    let t = if linear { u - 0.5 } else { u };
    let (i, f) = (t.floor() as i64, t - t.floor());
    let first = texel_index(name, i, n, mode)?;
    Ok(if linear { vec![(first, 1.0 - f), (texel_index(name, i + 1, n, mode)?, f)] } else { vec![(first, 1.0)] })
}

// A second prediction for devices that distribute 256 units across
// the entire footprint. A trace with one white texel per 2x2 block on
// RTX PRO 6000 shows the mip share split along x, then each column
// split along y. Ties favor the outer corners (00 and 11). Rounding
// each product independently would lose or invent weight.
fn fixed_taps(weight: f64, [x, y]: [f64; 2]) -> [u32; 4] {
    let units = |v: f64| (v * 256.0).round_ties_even() as u32;
    let total = units(weight);
    let right = (total * units(x) + 128) >> 8;
    let left = total - right;
    let y = units(y);
    let lower_left = (left * y + 127) >> 8;
    let lower_right = (right * y + 128) >> 8;
    [left - lower_left, lower_left, right - lower_right, lower_right]
}

/// A texel to blend: resource level, x, y, z (`None`: the border), weight.
type Tap = (u32, Option<[u32; 3]>, f64);

impl Machine {
    /// MIMG instructions with an S#.
    pub(super) fn sample(&self, w: &mut Wave, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let Fields::Image { rsrc, sampler: Some(sampler), dmask, dim, unorm, r128, a16, d16, .. } = f else {
            unreachable!()
        };
        let offset = name.ends_with("_o");
        let (lod, compare, gather) = match name.strip_suffix("_o").unwrap_or(name) {
            "image_sample_lz" => (false, false, false),
            "image_sample_l" => (true, false, false),
            "image_sample_c_lz" => (false, true, false),
            "image_gather4_lz" => (false, false, true),
            "image_gather4_l" => (true, false, true),
            "image_sample" => return self.implicit(w, name, f, mem),
            "image_sample_d" | "image_sample_b" | "image_get_lod" if !offset => return self.implicit(w, name, f, mem),
            _ => return unsupported(name),
        };
        let n = dmask.count_ones();
        let why = if *unorm {
            "unnormalized coordinates"
        } else if offset && *dim == 3 {
            "a cube"
        } else if gather && !matches!(*dim, 1 | 5) {
            "a dimension gathers do not take"
        } else if (compare || gather) && n != 1 {
            "this dmask"
        } else {
            ""
        };
        if !why.is_empty() {
            return unsupported(format!("{name} with {why}"));
        }
        // The offset, then the reference: whole dwords before the body (Table 43).
        let at = usize::from(offset) + usize::from(compare);
        let (regs, vdata, comps) = self.operands(name, f, at, [1, 2, 3, 3, 2, 3].map(|c| c + usize::from(lod)))?;
        if self.probe {
            return Ok(());
        }
        let Some(d) = self.view(w, name, rsrc, *r128, *dim)? else {
            return self.null_image(w, vdata, if gather { 4 } else { n as usize }, *d16);
        };
        let words = self.sgprs(w, sampler)?;
        let s = decode_sampler_descriptor(words[..4].try_into().expect("an S# of 4 dwords"))
            .map_err(|e| Stop::Unsupported(format!("{name} through {e}")))?;
        let fmt = image_format(d.format)?;
        // Whether a signed bias field (`LOD_BIAS` s5.8, `LOD_BIAS_SEC` s1.4)
        // raises the LOD: one that lowers a level-0 LOD leaves it at level 0
        // (the S# `MIN_LOD`, 0 there, and the view clamp it), but whether
        // level 0 takes one that raises it is not said.
        let raises = |bits: u32, width: u32| bits != 0 && bits >> (width - 1) & 1 == 0;
        // An explicit level supplies no directional gradients. For an
        // anisotropic linear sampler with linear mip blending the footprint
        // is isotropic at that level. Keep implicit gradients in implicit().
        let level_linear = (lod || name == "image_sample_lz") && s.xy_min_filter == 3 && s.mip_filter == 2 && s.max_aniso_ratio <= 4;
        let linear = s.xy_min_filter == 1 || level_linear;
        let z_linear = if s.z_filter == 0 { linear } else { s.z_filter == 2 };
        let k = dmask.trailing_zeros() as usize;
        let refuse = [
            (!level_linear && (s.max_aniso_ratio != 0 || s.xy_min_filter > 1), "anisotropic filtering"),
            (s.xy_min_filter != s.xy_mag_filter, "different min and mag filters"),
            (s.filter_mode != 0, "a min or max filter mode"),
            (s.force_unnormalized, "unnormalized coordinates"),
            (s.mc_coord_trunc, "mc_coord_trunc"),
            (s.force_degamma || (s.skip_degamma && fmt.srgb), "a degamma override"),
            (lod && (s.lod_bias != 0 || s.lod_bias_sec != 0) || raises(s.lod_bias.into(), 14) || raises(s.lod_bias_sec.into(), 6), "an LOD bias"),
            (s.z_filter == 3 || s.mip_filter == 3, "a reserved filter"),
            (s.perf_z != 0 && z_linear && d.ty == 10, "perf_z"),
            (s.min_lod > s.max_lod || (s.min_lod != 0 && !lod), "this S# min LOD"),
            (d.corner_samples, "corner samples"),
            (d.ty == 10 && d.array_pitch & 1 == 1, "a 3D T# in UAV mode"),
            (!gather && !matches!(fmt.f.num, Num::Unorm | Num::Snorm | Num::Float), "a format not filtered"),
            (compare && (fmt.srgb || fmt.f.num == Num::Snorm || fmt.f.num == Num::Float && fmt.f.widths[0] != 32), "PCF of this format"),
            (compare && d.dst_sel[0] != 4, "PCF through this dst_sel"),
            (gather && (k >= fmt.channels() || usize::from(d.dst_sel[k]) != 4 + k), "a gather through this dst_sel"),
        ];
        if let Some((_, why)) = refuse.iter().find(|r| r.0) {
            return unsupported(format!("{name} with {why}"));
        }
        let Some(base) = view_level(&d, 0)? else { unreachable!() };
        let clamp = if *dim == 3 { [2; 3] } else { [s.clamp_x, s.clamp_y, s.clamp_z] };
        let axes = [1, 2, 3, 2, 1, 2][usize::from(*dim)];
        let exec = w.exec(self.lanes);
        let active: Vec<usize> = (0..self.lanes).filter(|l| exec >> l & 1 == 1).collect();
        let coord = |lane, k| match address(w, &regs[at..], lane, *a16, k) {
            h if *a16 => f16_to_f64(h as u16),
            x => f64::from(f32::from_bits(x)),
        };
        let coords: Vec<Vec<f64>> = active.iter().map(|&lane| (0..comps).map(|k| coord(lane, k)).collect()).collect();
        // Ask the caller for the requested mip directly. Synthetic gradients
        // can change filtering even at the same level. Keep the independent
        // face and tap checks. Use the sampler answer within 2^-7 of the
        // model (the filtered tolerance), allowing for coordinate rounding
        // and fixed-point weights. Where the model cannot decide, e.g. a
        // gather on a rounding edge, take the sampler answer in full.
        let cube_lz = *dim == 3 && name == "image_sample_lz" && d.depth == 5 && d.base_array == 0
            && coords.iter().all(|c| (1.0..=2.0).contains(&c[0]) && (1.0..=2.0).contains(&c[1])
                && c[2].fract() == 0.0 && (0.0..6.0).contains(&c[2]));
        let host = if offset || *dim == 3 && !cube_lz || gather && (lod || fmt.integer() || !matches!(*dim, 1 | 5)) {
            None
        } else {
            let at = |c: &Vec<f64>| std::array::from_fn(|k| c.get(k).filter(|_| !lod || k + 1 < comps).map_or(0.0, |&x| x as f32));
            let reference = |lane| if compare { f32::from_bits(w.vgpr(regs[usize::from(offset)], lane)) } else { 0.0 };
            let lanes = active.iter().zip(&coords).map(|(&lane, c)| {
                let at = at(c);
                if cube_lz { return cube_lane(at, [at; 3]); }
                let level = if lod { c[comps - 1] as f32 } else { 0.0 };
                SampleLane { at, level, reference: reference(lane), ..Default::default() }
            }).collect();
            let gather = gather.then_some(k as u8);
            mem.inner.sample(&Sample { explicit_level: lod || name == "image_sample_lz", image: d, sampler: s, lanes, implicit: false, lod: false, gather, compare, texel_offset: [0; 3] }).and_then(Result::ok).filter(|v| v.len() == active.len())
        };
        let float = |x: u32| if *d16 { f16_to_f64(x as u16) } else { f64::from(f32::from_bits(x)) };
        'lanes: for (n, (&lane, c)) in active.iter().zip(&coords).enumerate() {
            let mut c = c.clone();
            let shift = if offset { w.vgpr(regs[0], lane) } else { 0 };
            if shift & !(0x3F3F3F >> (8 * (3 - axes))) != 0 {
                return unsupported(format!("{name} with offsets {shift:#x}"));
            }
            let moved_by = |a: usize| f64::from(((shift >> (8 * a)) as i8) << 2 >> 2);
            // MSNC_VS_TransformSkinTransmission (c908001e) exports the
            // sampled halves. The host can truncate its f32 sample on
            // conversion. Only the alternate run takes that rounding,
            // and only for the sampler's answer, never the model's taps.
            let sampled = |x: f32| {
                if name == "image_sample_lz" && *dim == 1 && *d16 && super::NARROWED.get() {
                    u32::from(super::f16_round(f64::from(x), 0.0, true))
                } else {
                    float_register(f64::from(x), *d16)
                }
            };
            let hardware: Vec<u32> = match &host {
                Some(v) if gather || compare => v[n][..if compare { 1 } else { 4 }].iter().map(|&x| float_register(f64::from(x), *d16)).collect(),
                Some(v) => (0..4)
                    .filter(|k| dmask >> k & 1 == 1)
                    .map(|k| dst_select(name, d.dst_sel[k], fmt.channels(), fmt.f.one(*d16), |c| Ok(sampled(v[n][c]))))
                    .collect::<R<_>>()?,
                None => Vec::new(),
            };
            let taken = !hardware.is_empty() && !fmt.integer();
            if let Some(x) = c.iter().find(|x| !x.is_finite()) {
                if !taken {
                    return unsupported(format!("{name} at {x}"));
                }
                self.image_write(w, vdata, lane, &hardware, *d16);
                continue;
            }
            // The host Gather operation has no explicit level. Use only
            // the model's taps for a gather with a specified mip, and
            // refuse cases where selecting a single level is ambiguous.
            if gather && lod && c[comps - 1].fract() != 0.0 {
                return unsupported(format!("{name} with fractional LOD"));
            }
            let levels = if lod { lod_levels(name, &d, &s, base, c[comps - 1])? } else { vec![(base, 1.0)] };
            if gather && levels.len() != 1 {
                return unsupported(format!("{name} with multiple mip levels"));
            }
            let slice = match *dim {
                3 if d.depth == 5 && d.base_array == 0 && c[2].fract() == 0.0 && (0.0..6.0).contains(&c[2]) => {
                    (c[0], c[1]) = (c[0] - 1.0, c[1] - 1.0);
                    c[2] as u32
                }
                3 => return unsupported(format!("{name} of cube face {} of a T# of faces {}..={}", c[2], d.base_array, d.depth)),
                4 => array_slice(name, &d, c[1])?,
                5 => array_slice(name, &d, c[2])?,
                _ => 0,
            };
            let mut taps: Vec<Tap> = Vec::new();
            let fixed = taken && linear && matches!(*dim, 1 | 5) && !gather && !compare && !*d16;
            let mut units = [0; 8];
            let mut count = 0;
            for (level, weight) in levels {
                let mut fraction = [0.0; 2];
                let half = |n: u32| (n >> level).max(1);
                let size = [half(d.width), half(d.height), half(u32::from(d.depth) + 1)];
                let mut part = vec![(Some([0, 0, slice]), weight)];
                for a in 0..axes {
                    let lin = gather || if a == 2 { z_linear } else { linear };
                    let along = match axis(name, c[a] * f64::from(size[a]) + moved_by(a), size[a], clamp[a], lin, gather) {
                        Err(Stop::Undecided(_)) if taken => {
                            self.image_write(w, vdata, lane, &hardware, *d16);
                            continue 'lanes;
                        }
                        along => along?,
                    };
                    if fixed {
                        fraction[a] = along[1].1;
                    }
                    part = part
                        .iter()
                        .flat_map(|&(at, w)| along.iter().map(move |&(i, wi)| (at.zip(i).map(|(at, i)| set(at, a, i)), w * wi)))
                        .collect();
                }
                if fixed {
                    // Keep the same order as the nonzero taps below.
                    for ((_, w), share) in part.iter().zip(fixed_taps(weight, fraction)) {
                        if *w != 0.0 {
                            units[count] = share;
                            count += 1;
                        }
                    }
                }
                taps.extend(part.into_iter().map(|(at, w)| (level, at, w)));
            }
            if !gather {
                taps.retain(|t| t.2 != 0.0);
            }
            let mut texels = Vec::with_capacity(taps.len());
            for &(level, at, _) in &taps {
                texels.push(match at {
                    Some(at) => {
                        let mut buf = [0u8; 16];
                        mem.texel(d.base, level, at, &mut buf[..fmt.bytes()])?;
                        Some(u128::from_le_bytes(buf))
                    }
                    None => None,
                });
            }
            let value = |e: Option<u128>, c: usize| -> R<f64> {
                let Some(e) = e else { return border(name, &s, &d, c) };
                let x = f64::from(f32::from_bits(fmt.load(e, c, false, name)?));
                if x.is_finite() || !compare && taps.len() == 1 { Ok(x) } else { unsupported(format!("{name} of a texel of {x}")) }
            };
            let out: Vec<u32> = if gather {
                // Taps are (u0, v0), (u0, v1), (u1, v0), (u1, v1).
                [1, 3, 2, 0]
                    .iter()
                    .map(|&i| match texels[i] {
                        Some(e) => fmt.load(e, k, *d16, name),
                        None if !fmt.integer() => Ok(float_register(border(name, &s, &d, k)?, *d16)),
                        None => unsupported(format!("{name}: a border texel of an integer format")),
                    })
                    .collect::<R<_>>()?
            } else if compare {
                let r = f64::from(f32::from_bits(w.vgpr(regs[usize::from(offset)], lane)));
                let unorm = fmt.f.num == Num::Unorm;
                let ulp = if unorm { pow2(-(fmt.f.widths[0] as i32)) } else { 0.0 };
                let mut sum = Ok(0.0);
                for (&(.., weight), &e) in taps.iter().zip(&texels) {
                    let t = value(e, 0)?;
                    sum = match sum {
                        _ if r.is_nan() || unorm && !(0.0..=1.0).contains(&r) => Err(format!("{name} with reference {r}")),
                        _ if (t - r).abs() < ulp => Err(format!("{name}: reference {r} within an ulp of texel {t}")),
                        sum => sum.map(|sum| sum + weight * f64::from(u8::from(passes(s.depth_compare_func, r, t)))),
                    };
                }
                match sum {
                    Ok(sum) => vec![float_register(sum, *d16)],
                    Err(_) if taken => hardware.clone(),
                    Err(why) => return unsupported(why),
                }
            } else {
                let filter = |i: usize, c: usize| -> R<u32> {
                    let mut sum = 0.0;
                    for (&(.., weight), &e) in taps.iter().zip(&texels) {
                        sum += weight * value(e, c)?;
                    }
                    // Only use the discrete prediction when the device
                    // reproduces it to 15 fractional bits. A disagreement
                    // with both models still returns the independent sum.
                    if fixed && (float(hardware[i]) - sum).abs() > 1.0 / 128.0 {
                        let mut predicted = 0.0;
                        for (&share, &e) in units.iter().zip(&texels) {
                            predicted += f64::from(share) * value(e, c)?;
                        }
                        if (float(hardware[i]) - predicted / 256.0).abs() <= 1.0 / 32768.0 {
                            return Ok(hardware[i]);
                        }
                    }
                    Ok(float_register(sum, *d16))
                };
                (0..4)
                    .filter(|k| dmask >> k & 1 == 1)
                    .enumerate()
                    .map(|(i, k)| dst_select(name, d.dst_sel[k], fmt.channels(), fmt.f.one(*d16), |c| filter(i, c)))
                    .collect::<R<_>>()?
            };
            // Nudged by 2^-8 of itself, not an ulp: the hardware's filter
            // weights are fixed point, and a result that rounds a sample
            // coarser than an ulp still shows that it hangs on it.
            let by = if *d16 { 2 } else { 15 };
            // (2^-7 of the largest texel blended, of a float format: its filter's fixed-point
            // weights round by its texels' size, as 83d6b673 TAA's colors of 50 show)
            let mut largest = 1.0f64;
            for &e in texels.iter().filter(|_| fmt.f.num == Num::Float) {
                (0..fmt.channels()).filter_map(|c| value(e, c).ok()).filter(|x| x.is_finite()).for_each(|x| largest = largest.max(x.abs()));
            }
            let within = largest / 128.0;
            let nudged = |(k, x): (usize, u32)| {
                let x = hardware.get(k).copied().filter(|&h| (float(h) - float(x)).abs() <= within).unwrap_or(x);
                self.nudged(x, *d16, by, w.pc)
            };
            let out: Vec<u32> = if fmt.integer() { out } else { out.into_iter().enumerate().map(nudged).collect() };
            self.image_write(w, vdata, lane, &out, *d16);
        }
        Ok(())
    }

    /// `image_sample`: asked of the caller's sampler, each lane with the
    /// derivatives of its quad (the module's notes), or `image_sample_d`'s
    /// with its own; `image_sample_b`'s times 2 to the power of its bias
    /// (the address's first dword), which adds the bias to the level of
    /// detail, their log2; `image_get_lod`'s the level of detail it would
    /// sample at, clamped then not. What the sampler answers is the
    /// hardware's own, so it is not nudged.
    fn implicit(&self, w: &mut Wave, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let offset = name == "image_sample_o";
        let (given, biased, lod) = (name == "image_sample_d", name == "image_sample_b", name == "image_get_lod");
        let implicit_cube = name == "image_sample";
        let name = if given || biased || lod || offset { name } else { "image_sample (implicit derivatives)" };
        let Fields::Image { rsrc, sampler: Some(sampler), dmask, dim, unorm, r128, a16, d16, .. } = f else { unreachable!() };
        let why = if *unorm {
            "unnormalized coordinates"
        } else if *dim == 3 && !given && !implicit_cube {
            "a cube"
        } else if lod && dmask & !3 != 0 {
            "a dmask past its two levels"
        } else {
            ""
        };
        if !why.is_empty() {
            return unsupported(format!("{name} with {why}"));
        }
        let spatial: usize = [1, 2, 3, 2, 1, 2][usize::from(*dim)];
        let stride = if *a16 { spatial.div_ceil(2) } else { spatial };
        let before = if given { 2 * stride } else { usize::from(biased || offset) };
        let (regs, vdata, comps) = self.operands(name, f, before, [1, 2, 3, 3, 2, 3])?;
        let (grads, regs) = regs.split_at(before);
        // (no sampler, or the probe's memory: refused)
        if mem.inner.sample(&Sample::default()).is_none() {
            return unsupported(name);
        }
        if self.probe {
            return Ok(());
        }
        let Some(d) = self.view(w, name, rsrc, *r128, *dim)? else {
            // (a level of detail through a null T#: not said)
            return if lod { unsupported(format!("{name} through a null T#")) } else { self.null_image(w, vdata, dmask.count_ones() as usize, *d16) };
        };
        let words = self.sgprs(w, sampler)?;
        let s = decode_sampler_descriptor(words[..4].try_into().expect("an S# of 4 dwords"))
            .map_err(|e| Stop::Unsupported(format!("{name} through {e}")))?;
        let fmt = image_format(d.format)?;
        if !matches!(fmt.f.num, Num::Unorm | Num::Snorm | Num::Float) {
            return unsupported(format!("{name} of a format not filtered"));
        }
        let exec = w.exec(self.lanes);
        let component = |words: &[usize], lane, k| {
            let bits = address(w, words, lane, *a16, k);
            if *a16 { f16_to_f64(bits as u16) as f32 } else { f32::from_bits(bits) }
        };
        let at = |lane: usize| {
            let mut c = [0f32; 3];
            for (k, x) in c.iter_mut().enumerate().take(comps) {
                *x = component(regs, lane, k);
            }
            c
        };
        // The bias occupies one register. Each gradient starts at a fresh
        // register, including when the previous gradient has an odd width.
        let grad = |lane, k: usize| component(&grads[k / spatial * stride..], lane, k % spatial);
        let active: Vec<usize> = (0..self.lanes).filter(|l| exec >> l & 1 == 1).collect();
        // An offset precedes even packed coordinates as a full dword.
        // Keep derivatives on the unshifted coordinates. SampleGrad applies
        // the signed texel offset independently at each selected mip.
        let mut texel_offset = [0i8; 3];
        if offset && !active.is_empty() {
            let shift = w.vgpr(grads[0], active[0]);
            if shift & !(0x3F3F3F >> (8 * (3 - spatial))) != 0 || active.iter().any(|&l| w.vgpr(grads[0], l) != shift) {
                return unsupported(format!("{name} with invalid or varying offsets"));
            }
            for (k, x) in texel_offset.iter_mut().enumerate() {
                *x = ((shift >> (8 * k)) as i8) << 2 >> 2;
                if !(-8..=7).contains(x) {
                    return unsupported(format!("{name} with offset {x} outside the host range"));
                }
            }
        }
        if *dim == 3 && (d.depth != 5 || d.base_array != 0 || active.iter().any(|&l| at(l)[2].fract() != 0.0 || !(0.0..6.0).contains(&at(l)[2]))) {
            return unsupported(format!("{name} of a cube face not 0 to 5 of a T# of faces 0 to 5"));
        }
        // The array index selects a slice per lane. Only the spatial
        // coordinates need neighboring lanes, including for packed A16.
        let derivative_regs = if matches!(*dim, 4 | 5) { &regs[..stride] } else { regs };
        // Whether quad lane `of` was off when the last instruction that wrote one of `lane`'s
        // coordinates wrote it: it holds an older one.
        let behind = |lane: usize, of: usize| exec >> of & 1 == 0 && derivative_regs.iter().any(|&r| w.written[r & 0xFF].1 >> lane & !(w.written[r & 0xFF].1 >> of) & 1 == 1);

        // The two choices coincide on affine coordinates. When the
        // query is divergent, a single active bottom-right lane may
        // contribute to neither of the coarse gradients.
        let stale = |lane: usize| (0..3).any(|k| behind(lane, lane & !3 | k));
        let any_stale = !given && active.iter().any(|&l| stale(l));
        let own = any_stale && mem.inner.alone();
        // The coarse reference reads only three corners. A divergent
        // query can also lose the fourth corner, even for the top left
        // lane. Keep all complete quads on their original gradients.
        let incomplete = |lane: usize| stale(lane) || behind(lane, lane | 3);
        let flat = lod && *dim == 1 && active.iter().any(|&l| incomplete(l)) && mem.inner.flat_lod();
        let fine = lod && *dim == 1 && any_stale && mem.inner.fine_lod();
        let missing = any_stale && !self.pixel && *dim == 1 && mem.inner.zero_missing_quad();
        let quad = |lane: usize| [0, 1, 2].map(|k| {
            let source = lane & !3 | k;
            if (own || missing) && behind(lane, source) {
                if missing { [0.0; 3] } else { at(lane) }
            } else {
                at(source)
            }
        });
        if *dim == 3 && !given && active.iter().any(|&l| quad(l).iter().any(|c| c[2].fract() != 0.0 || !(0.0..6.0).contains(&c[2]))) {
            return unsupported(format!("{name} with an invalid neighboring face"));
        }
        // Given derivatives not finite: a level of detail not said, the host's, and level 0's
        // in a run alone, so what hangs on it is left unjudged.
        let unsaid = |lane: usize| given && (0..2 * spatial).any(|k| !grad(lane, k).is_finite());
        let zero = active.iter().any(|&lane| unsaid(lane)) && mem.inner.alone();
        // SampleGrad can choose a different mip from Sample on the same
        // device. Pixel samples need the original quad, including inactive
        // neighbors. Compute shaders use explicit quad differences, so pass
        // the reference gradients through SampleGrad for those dispatches.
        // The "alone" replay instead supplies synthetic gradients per lane.
        // Array slices travel with each lane but do not contribute to the
        // spatial derivatives. For volumes all three coordinates contribute.
        // Even a single mip can have multiple anisotropic taps. Their
        // positions depend on the quad, including for a non-square image.
        let anisotropic = s.xy_min_filter >= 2 || s.xy_mag_filter >= 2;
        let implicit = self.pixel && (implicit_cube || offset) && matches!(*dim, 1 | 2 | 5)
            && (d.last_level > d.base_level || anisotropic) && !own;
        let quads;
        let requested = if implicit {
            // A loop can break some lanes after all four computed their
            // coordinates. The remaining implicit sample is divergent even
            // though none of its inputs are stale. Replay zero gradients by
            // replicating each participating lane in its own hardware quad.
            // Keep intact quads on the original implicit sampling path.
            let mask = |first: usize| (exec >> first) & 15;
            let flatten = active.iter().any(|&l| mask(l & !3) != 15) && mem.inner.flat_lod();
            quads = {
                let mut ids = Vec::with_capacity(self.lanes);
                for first in (0..self.lanes).step_by(4) {
                    if mask(first) == 0 { continue; }
                    if flatten && mask(first) != 15 {
                        for lane in first..first + 4 {
                            if exec >> lane & 1 != 0 { ids.extend([lane; 4]); }
                        }
                    } else {
                        ids.extend(first..first + 4);
                    }
                }
                ids
            };
            &quads
        } else {
            &active
        };
        let lanes = requested.iter()
            .map(|&lane| {
                if *dim == 3 && !given {
                    return cube_lane(at(lane), quad(lane));
                }
                let [tl, tr, bl] = quad(lane);
                let (left, right, top, bottom) = if fine && stale(lane) {
                    (at(lane & !1), at(lane | 1), at(lane & !2), at(lane | 2))
                } else {
                    (tl, tr, tl, bl)
                };
                let (mut dx, mut dy) = ([0f32; 3], [0f32; 3]);
                let grad = |k| grad(lane, k);
                // (a bias clamped as the API's, to [-16, 15.99])
                let scale = if biased { grad(0).clamp(-16.0, 15.99).exp2() } else { 1.0 };
                for k in 0..spatial {
                    (dx[k], dy[k]) = if (zero && unsaid(lane)) || (flat && incomplete(lane)) { (0.0, 0.0) } else if given { (grad(k), grad(spatial + k)) } else { (scale * (right[k] - left[k]), scale * (bottom[k] - top[k])) };
                }
                let [x, y, c] = at(lane);
                let face = |x: f32, y: f32, m: f32| on_face(c as usize, 2.0 * x, 2.0 * y, m);
                if *dim == 3 { SampleLane { at: face(x - 1.5, y - 1.5, 1.0), dx: face(dx[0], dx[1], 0.0), dy: face(dy[0], dy[1], 0.0), ..Default::default() } } else { SampleLane { at: at(lane), dx, dy, ..Default::default() } }
            })
            .collect();
        if biased && active.iter().any(|&lane| !grad(lane, 0).is_finite()) {
            return unsupported(format!("{name} with a bias not finite"));
        }
        let values = match mem.inner.sample(&Sample { explicit_level: false, image: d, sampler: s, lanes, implicit, lod, gather: None, compare: false, texel_offset }) {
            Some(Ok(v)) if v.len() == requested.len() => v,
            Some(Ok(_)) => return unsupported(format!("{name}: the sampler answered for other lanes")),
            Some(Err(e)) => return unsupported(format!("{name}: {e}")),
            None => return unsupported(name),
        };
        // Replay only the conversion of the hardware sampler's answer.
        let rtz = (biased || implicit_cube) && *dim == 1 && *d16 && mem.inner.sample_rtz();
        for (&lane, v) in requested.iter().zip(&values) {
            if exec >> lane & 1 == 0 { continue; }
            let channel = |c: usize| Ok(if rtz {
                u32::from(super::f16_round(f64::from(v[c]), 0.0, true))
            } else {
                float_register(f64::from(v[c]), *d16)
            });
            let out = (0..4)
                .filter(|k| dmask >> k & 1 == 1)
                .map(|k| if lod { channel(k) } else { dst_select(name, d.dst_sel[k], fmt.channels(), fmt.f.one(*d16), channel) })
                .collect::<R<Vec<u32>>>()?;
            self.image_write(w, vdata, lane, &out, *d16);
        }
        Ok(())
    }
}

/// An `image_sample` (implicit derivatives) asked of
/// [`Memory::sample`](super::Memory::sample): the T# and S# the program
/// gives, and each lane in EXEC, lowest first, including its quad for implicit sampling.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Sample {
    /// Use SampleLevel with each lane's requested mip, including level zero.
    pub explicit_level: bool,
    /// A uniform signed offset in texels for implicit sampling.
    pub texel_offset: [i8; 3],
    pub image: ImageDescriptor,
    pub sampler: SamplerDescriptor,
    pub lanes: Vec<SampleLane>,
    /// Consecutive groups of four coordinates for hardware 2D derivatives.
    pub implicit: bool,
    /// In place of the texels, the level of detail the lane's derivatives
    /// give (`image_get_lod`): clamped, then not.
    pub lod: bool,
    /// In place of filtering, the four texels of this channel a gather takes at level 0.
    pub gather: Option<u8>,
    /// Each texel compared with the lane's [`SampleLane::reference`], then filtered, at
    /// level 0 (`SampleCmpLevelZero`).
    pub compare: bool,
}

/// A lane of a [`Sample`]: its coordinates (x, then y, then the slice or z,
/// as many as the image's dimension has; the others 0) and their
/// derivatives across x and y of its quad (but a slice's, 0).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SampleLane {
    pub at: [f32; 3],
    pub dx: [f32; 3],
    pub dy: [f32; 3],
    pub reference: f32,
    pub level: f32,
}

// A quad can straddle a face boundary. Taking differences of its
// face coordinates directly would use incompatible coordinate systems.
fn cube_lane(at: [f32; 3], quad: [[f32; 3]; 3]) -> SampleLane {
    let direction = |[s, t, face]: [f32; 3]| on_face(face as usize, 2.0 * (s - 1.5), 2.0 * (t - 1.5), 1.0);
    let [tl, tr, bl] = quad.map(direction);
    SampleLane {
        at: direction(at),
        dx: std::array::from_fn(|i| tr[i] - tl[i]),
        dy: std::array::from_fn(|i| bl[i] - tl[i]),
        ..Default::default()
    }
}

/// The direction on cube face `f` (+x, -x, +y, -y, +z, -z) at `u`, `v`
/// (`v_cubesc`, `v_cubetc` over the major axis), the major axis `m`; with
/// `m` 0, the change of the direction a change of `u` and `v` makes.
fn on_face(f: usize, u: f32, v: f32, m: f32) -> [f32; 3] {
    match f {
        0 => [m, -v, -u],
        1 => [-m, -v, u],
        2 => [u, m, v],
        3 => [u, -m, -v],
        4 => [u, -v, m],
        _ => [-u, -v, -m],
    }
}

/// `at` with component `a` set to `i`.
fn set(mut at: [u32; 3], a: usize, i: u32) -> [u32; 3] {
    at[a] = i;
    at
}

/// `_l`: the resource levels LOD `lod` blends, with weights; `base` is the
/// view's first.
fn lod_levels(name: &str, d: &ImageDescriptor, s: &SamplerDescriptor, base: u32, lod: f64) -> R<Vec<(u32, f64)>> {
    let last = f64::from(u32::from(d.last_level) - base);
    let (min, max) = (f64::from(s.min_lod) / 256.0, f64::from(s.max_lod) / 256.0);
    if min > last {
        return unsupported(format!("{name} with an S# min LOD {min} past the view's last level"));
    }
    let given = lod;
    let lod = lod.clamp(min, max).min(last);
    let (l, f) = (base + lod.floor() as u32, lod - lod.floor());
    Ok(match s.mip_filter {
        0 => vec![(base, 1.0)],
        1 => {
            if s.mip_point_preclamp && lod != given && lod.fract() != 0.0 {
                return unsupported(format!("{name} with mip_point_preclamp at a clamped LOD {given}"));
            }
            clear_of(name, "LOD", lod, true)?;
            vec![(base + lod.round() as u32, 1.0)]
        }
        _ if f == 0.0 => vec![(l, 1.0)],
        _ if s.perf_mip != 0 => return unsupported(format!("{name} with perf_mip at LOD {lod}")),
        _ => vec![(l, 1.0 - f), (l + 1, f)],
    })
}

/// An array's slice at coordinate `x`: the nearest, clamped to the view.
fn array_slice(name: &str, d: &ImageDescriptor, x: f64) -> R<u32> {
    clear_of(name, "slice", x, true)?;
    let Some(last) = d.depth.checked_sub(d.base_array) else {
        return unsupported(format!("{name} through a T# whose base array is past its depth"));
    };
    Ok(u32::from(d.base_array) + x.round().clamp(0.0, f64::from(last)) as u32)
}

/// Channel `c` of the border color, where Table 46, PAL and Mesa pin it down.
fn border(name: &str, s: &SamplerDescriptor, d: &ImageDescriptor, c: usize) -> R<f64> {
    match (s.border_color_type, d.bc_swizzle) {
        (0, _) => Ok(0.0),
        (1, 0) => Ok(f64::from(u8::from(c == 3))),
        (2, _) => Ok(1.0),
        (t, b) => unsupported(format!("{name}: border color type {t} (bc_swizzle {b})")),
    }
}

/// `DEPTH_COMPARE_FUNC` `func` of reference `r` and texel `t`.
fn passes(func: u8, r: f64, t: f64) -> bool {
    match func {
        0 => false,
        1 => r < t,
        2 => r == t,
        3 => r <= t,
        4 => r > t,
        5 => r != t,
        6 => r >= t,
        _ => true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::image::tests::{A16, D16, UNRM, image, mimg_s, mov, run_image};
    use crate::interp::tests::{LIT, out, v, vop1, vop2};
    use crate::interp::{Error, ImageLayout, Ranges, encode_image_descriptor};

    /// v[r] = thread id * a + b, as floats.
    fn ramp(r: u32, a: f32, b: f32) -> Vec<u32> {
        vec![vop1("v_cvt_f32_u32", r, v(0)), vop2("v_mul_f32", r, LIT, r), a.to_bits(), vop2("v_add_f32", r, LIT, r), b.to_bits()]
    }

    /// `name` with the S# at s[12:15], after the T#.
    fn sample(name: &str, vdata: u32, vaddr: u32, dmask: u32, dim: u32) -> [u32; 2] {
        mimg_s(name, vdata, vaddr, dmask, dim, 0, 12)
    }

    /// `bilinear` or point filtering, address mode `clamp` on every axis,
    /// level 0 of the view only.
    fn sampler(bilinear: bool, clamp: u8) -> SamplerDescriptor {
        let f = u8::from(bilinear);
        let (clamp_x, clamp_y, clamp_z) = (clamp, clamp, clamp);
        SamplerDescriptor { clamp_x, clamp_y, clamp_z, xy_mag_filter: f, xy_min_filter: f, ..SamplerDescriptor::default() }
    }

    /// The T# and S# words after the output V#.
    fn sharps(t: &ImageDescriptor, s: &SamplerDescriptor) -> Vec<u32> {
        encode_image_descriptor(t).into_iter().chain(encode_sampler_descriptor(s)).collect()
    }

    /// Runs `body` over `threads` and gives slot `k`'s floats per thread for
    /// each `regs[k]`.
    fn run(body: &[u32], threads: u32, t: &ImageDescriptor, s: &SamplerDescriptor, regs: &[u32], mem: &mut Ranges) -> Vec<Vec<f32>> {
        run_image(body, threads, &sharps(t, s), regs, mem).unwrap_or_else(|e| panic!("{e}"));
        (0..regs.len() as u32).map(|k| (0..threads).map(|t| f32::from_bits(out(mem, k, t))).collect()).collect()
    }

    fn refused(body: &[u32], user: &[u32], mem: &mut Ranges) -> String {
        match run_image(body, 1, user, &[], mem) {
            Err(Error::Unsupported { what, .. }) => what,
            other => panic!("{other:?}"),
        }
    }

    /// An R32_FLOAT image of type `ty`, levels of `texels`, mapped in `mem`.
    fn floats(mem: &mut Ranges, d: ImageDescriptor, levels: &[&[f32]]) -> ImageDescriptor {
        let bytes = levels.iter().map(|l| l.iter().flat_map(|x| x.to_le_bytes()).collect()).collect();
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), bytes);
        d
    }

    #[test]
    fn cube_samples_read_face_c_at_s_and_t_less_one_clamped_to_it() {
        // 2x2 faces, texel (x, y) of face f 10 f + 2 y + x; thread t samples face t.
        let mut mem = Ranges::default();
        let texels: Vec<f32> = (0..24).map(|i| (10 * (i / 4) + i % 4) as f32).collect();
        let d = floats(&mut mem, ImageDescriptor { depth: 5, ..image(0x10_0000, 22, 11, 2, 2) }, &[&texels]);
        let at = |s: f32, t: f32| [&mov(1, s.to_bits())[..], &mov(2, t.to_bits()), &ramp(3, 1.0, 0.0), &sample("image_sample_lz", 4, 1, 1, 3)].concat();
        // Point at texel (0, 1); bilinear on the left edge of row 0: clamped, not wrapped.
        assert_eq!(run(&at(1.25, 1.75), 6, &d, &sampler(false, 0), &[4], &mut mem)[0], [2.0, 12.0, 22.0, 32.0, 42.0, 52.0]);
        assert_eq!(run(&at(1.0, 1.25), 6, &d, &sampler(true, 0), &[4], &mut mem)[0], [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]);
        let seventh = [mov(1, 0x3FC0_0000), mov(2, 0x3FC0_0000), mov(3, 6.0f32.to_bits()), sample("image_sample_lz", 4, 1, 1, 3)].concat();
        assert!(refused(&seventh, &sharps(&d, &sampler(false, 0)), &mut mem).contains("cube face 6"));
    }

    #[test]
    fn far_past_the_edge_clamping_modes_take_the_edge_texel_or_the_border() {
        let taps = |mode| axis("g", -166_615.955, 4, mode, true, true).map(|t| t.iter().map(|x| x.0).collect::<Vec<_>>());
        assert_eq!(taps(2).unwrap(), [Some(0), Some(0)]);
        assert_eq!(taps(3).unwrap(), [Some(3), Some(3)]);
        assert_eq!(taps(6).unwrap(), [None, None]);
        assert!(taps(0).is_err());
    }

    #[test]
    fn a_point_sample_at_the_edge_where_the_sampler_clamps_or_mirrors_once_is_taken() {
        // At u 0 or n the texels on either side are one; wrapping, the far edge's is the other.
        for (mode, u, texel) in [(2, 0.0, 0), (3, 0.0, 0), (2, 4.0, 3), (3, 4.0, 3)] {
            assert_eq!(axis("s", u, 4, mode, false, false).unwrap(), [(Some(texel), 1.0)], "mode {mode} at {u}");
        }
        assert!(axis("s", 0.0, 4, 0, false, false).is_err());
    }

    #[test]
    fn sampler_descriptors_round_trip() {
        let s = SamplerDescriptor {
            clamp_x: 1,
            clamp_y: 2,
            clamp_z: 7,
            max_aniso_ratio: 4,
            depth_compare_func: 5,
            force_unnormalized: true,
            aniso_threshold: 3,
            mc_coord_trunc: true,
            force_degamma: true,
            aniso_bias: 0x2A,
            trunc_coord: true,
            disable_cube_wrap: true,
            filter_mode: 2,
            skip_degamma: true,
            min_lod: 0x123,
            max_lod: 0xFED,
            perf_mip: 9,
            perf_z: 6,
            lod_bias: 0x2BCD,
            lod_bias_sec: 0x31,
            xy_mag_filter: 3,
            xy_min_filter: 2,
            z_filter: 1,
            mip_filter: 2,
            mip_point_preclamp: true,
            aniso_override: true,
            blend_prt: true,
            border_color_ptr: 0xABC,
            border_color_type: 3,
        };
        let w = encode_sampler_descriptor(&s);
        assert_eq!(w, [0xDD5B_D9D1, 0x69FE_D123, 0x79BC_6BCD, 0xC000_0ABC]);
        assert_eq!(decode_sampler_descriptor(w), Ok(s));
        // PAL's DERIV_ADJUST_EN, a reserved dword 2 bit.
        assert_eq!(decode_sampler_descriptor([w[0], w[1], w[2] | 1 << 31, w[3]]), Err("an S# with dword 2 bits 0x80000000 set (not modelled)".into()));
        assert!(decode_sampler_descriptor([w[0], w[1], w[2], w[3] | 1 << 12]).is_err());
    }

    #[test]
    fn fixed_taps_preserve_mass_across_both_levels() {
        let mip = 0.09952473640441895;
        assert_eq!(fixed_taps(1.0 - mip, [40.14 / 256.0, 248.89 / 256.0]), [5, 190, 1, 35]);
        assert_eq!(fixed_taps(mip, [108.24 / 256.0, 188.45 / 256.0]), [4, 10, 3, 8]);
        assert_eq!(fixed_taps(231.0 / 256.0, [205.0 / 256.0, 0.25]), [35, 11, 139, 46]);
        for i in 0..=512 {
            let f = f64::from(i) / 512.0;
            let a = fixed_taps(f, [f, 1.0 - f]);
            let b = fixed_taps(1.0 - f, [1.0 - f, f]);
            assert_eq!(a.iter().chain(&b).sum::<u32>(), 256);
        }
    }

    #[test]
    fn filters_and_address_modes_work_on_texel_indices() {
        // 1D of 4: 0.5, 2, 4, 8. Thread t samples at x = t/8 - 0.5: texel
        // space u = t/2 - 2, so linear filtering blends around (t - 5)/2.
        let mut mem = Ranges::default();
        let d = floats(&mut mem, image(0x10_0000, 22, 8, 4, 1), &[&[0.5, 2.0, 4.0, 8.0]]);
        let mut b = ramp(1, 0.125, -0.5);
        b.extend(sample("image_sample_lz", 4, 1, 1, 0));
        let white = SamplerDescriptor { border_color_type: 2, ..sampler(true, 6) };
        let cases: [(SamplerDescriptor, [f32; 16]); 6] = [
            (sampler(true, 0), [3.0, 4.0, 6.0, 8.0, 4.25, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 4.25, 0.5, 1.25, 2.0]),
            (sampler(true, 1), [3.0, 2.0, 1.25, 0.5, 0.5, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 8.0, 8.0, 6.0, 4.0]),
            (sampler(true, 2), [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 8.0, 8.0, 8.0, 8.0]),
            (sampler(true, 3), [3.0, 2.0, 1.25, 0.5, 0.5, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 8.0, 8.0, 8.0, 8.0]),
            (white, [1.0, 1.0, 1.0, 1.0, 0.75, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 4.5, 1.0, 1.0, 1.0]),
            (sampler(true, 6), [0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 1.25, 2.0, 3.0, 4.0, 6.0, 8.0, 4.0, 0.0, 0.0, 0.0]),
        ];
        for (s, want) in cases {
            assert_eq!(run(&b, 16, &d, &s, &[4], &mut mem)[0], want, "{s:?}");
        }
        // Point: texel floor(u), u = t/2 - 1.75, wrapped.
        let mut b = ramp(1, 0.125, -0.4375);
        b.extend(sample("image_sample_lz", 4, 1, 1, 0));
        let want = [4.0, 4.0, 8.0, 8.0, 0.5, 0.5, 2.0, 2.0, 4.0, 4.0, 8.0, 8.0, 0.5, 0.5, 2.0, 2.0];
        assert_eq!(run(&b, 16, &d, &sampler(false, 0), &[4], &mut mem)[0], want);
        // On a texel edge (u = 1) the hardware's rounding decides: refused.
        let mut b = mov(1, 0.25f32.to_bits()).to_vec();
        b.extend(sample("image_sample_lz", 4, 1, 1, 0));
        assert!(refused(&b, &sharps(&d, &sampler(false, 0)), &mut mem).contains("rounding edge"));
    }

    #[test]
    fn bilinear_samples_convert_swizzle_and_pack_d16() {
        // 2x2 8_8_8_8_UNORM: x 0 / 255 by column, y by row, z 51, w 255.
        let mut mem = Ranges::default();
        let d = ImageDescriptor { dst_sel: [6, 5, 4, 1], ..image(0x20_0000, 56, 9, 2, 2) };
        let texels: Vec<u8> = [[0, 0], [255, 0], [0, 255], [255, 255]].iter().flat_map(|&[x, y]| [x, y, 51, 255]).collect();
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![texels]);
        // At (0.375, 0.5): x 3/4 of column 0, rows half and half.
        let mut b = mov(1, 0.375f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(sample("image_sample_lz", 4, 1, 0xF, 1));
        b.extend(mov(3, 0x3800_3600));
        b.extend(mimg_s("image_sample_lz", 8, 3, 0xF, 1, A16, 12));
        b.extend(mimg_s("image_sample_lz", 12, 1, 0x3, 1, D16, 12));
        let got = run(&b, 1, &d, &sampler(true, 2), &[4, 5, 6, 7, 8, 9, 10, 11, 12], &mut mem);
        let got: Vec<f32> = got.iter().map(|g| g[0]).collect();
        // dst_sel z, y, x, 1.
        assert_eq!(got[..8], [0.2, 0.5, 0.25, 1.0, 0.2, 0.5, 0.25, 1.0]);
        assert_eq!(got[8].to_bits(), 0x3800_3266);

        // Explicit level zero with the archive's anisotropic sampler.
        let mut b = mov(1, 0.375f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(mov(3, 0));
        b.extend(sample("image_sample_l", 4, 1, 0xF, 1));
        let aniso = decode_sampler_descriptor([0x400, 0xc00000, 0x18f00000, 0]).unwrap();
        let rgba = run(&b, 1, &d, &aniso, &[4, 5, 6, 7], &mut mem);
        assert_eq!(rgba.iter().map(|v| v[0]).collect::<Vec<_>>(), got[..4]);
        let lz = [&mov(1, 0.375f32.to_bits())[..], &mov(2, 0.5f32.to_bits()), &sample("image_sample_lz", 4, 1, 0xF, 1)].concat();
        assert_eq!(run(&lz, 1, &d, &aniso, &[4, 5, 6, 7], &mut mem), rgba);
    }

    #[test]
    fn sample_l_clamps_and_blends_the_views_levels() {
        // 1D of 4 with 3 levels: 1 everywhere on level 0, 3 on 1, 7 on 2.
        let mut mem = Ranges::default();
        let d = ImageDescriptor { last_level: 2, max_mip: 2, ..image(0x30_0000, 22, 8, 4, 1) };
        let d = floats(&mut mem, d, &[&[1.0; 4], &[3.0; 2], &[7.0]]);
        let linear = SamplerDescriptor { mip_filter: 2, max_lod: 0xFFF, ..sampler(true, 2) };
        let body = |a: f32, b: f32| {
            let mut body = mov(1, 0.5f32.to_bits()).to_vec();
            body.extend(ramp(2, a, b));
            body.extend(sample("image_sample_l", 4, 1, 1, 0));
            body
        };
        // LOD t/4 - 1/2.
        let lods = body(0.25, -0.5);
        let want = [1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0];
        assert_eq!(run(&lods, 12, &d, &linear, &[4], &mut mem)[0], want);
        // A scalar LOD still interpolates the two mip levels even
        // when the sampler would use anisotropy with gradients.
        let aniso = SamplerDescriptor { xy_min_filter: 3, xy_mag_filter: 3, max_aniso_ratio: 2, ..linear };
        assert_eq!(run(&lods, 12, &d, &aniso, &[4], &mut mem)[0], want);
        for filter in [SamplerDescriptor { mip_filter: 1, ..aniso }, SamplerDescriptor { xy_min_filter: 2, xy_mag_filter: 2, ..aniso }] {
            assert!(refused(&lods, &sharps(&d, &filter), &mut mem).contains("anisotropic"));
        }
        // A bias that lowers it at level 0 (-1/2 and -1/16, as `_lz`) leaves level 0; one that
        // raises it is refused, as is any bias of an LOD given.
        let lz = [&mov(1, 0.5f32.to_bits())[..], &sample("image_sample_lz", 4, 1, 1, 0)].concat();
        let lower = SamplerDescriptor { lod_bias: 0x3F80, lod_bias_sec: 0x3F, ..linear };
        assert_eq!(run(&lz, 1, &d, &lower, &[4], &mut mem)[0], [1.0]);
        assert!(refused(&lz, &sharps(&d, &SamplerDescriptor { lod_bias: 0x80, ..linear }), &mut mem).contains("an LOD bias"));
        assert!(refused(&lz, &sharps(&d, &SamplerDescriptor { lod_bias_sec: 1, ..linear }), &mut mem).contains("an LOD bias"));
        assert!(refused(&lods, &sharps(&d, &lower), &mut mem).contains("an LOD bias"));
        // The S# minimum, 1.0.
        let at_least_1 = SamplerDescriptor { min_lod: 0x100, ..linear };
        let want = [3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0];
        assert_eq!(run(&lods, 12, &d, &at_least_1, &[4], &mut mem)[0], want);
        // A view of levels 1 and 2: LODs count from level 1.
        let view = ImageDescriptor { base_level: 1, ..d };
        let want = [3.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0, 7.0, 7.0, 7.0, 7.0];
        assert_eq!(run(&lods, 12, &view, &linear, &[4], &mut mem)[0], want);
        // No mip filter: the base level.
        assert_eq!(run(&lods, 12, &d, &SamplerDescriptor { mip_filter: 0, ..linear }, &[4], &mut mem)[0], [1.0; 12]);
        // Point: the nearest level, LOD t/4 - 3/8.
        let point = SamplerDescriptor { mip_filter: 1, ..linear };
        let want = [1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 7.0, 7.0, 7.0];
        assert_eq!(run(&body(0.25, -0.375), 11, &d, &point, &[4], &mut mem)[0], want);
        // MIP_POINT_PRECLAMP: the same where the clamps keep the LOD
        // (t/4 + 1/8) or move it to a whole level, refused where they move it to a fraction.
        let preclamp = SamplerDescriptor { mip_point_preclamp: true, ..point };
        assert_eq!(run(&body(0.25, 0.125), 8, &d, &preclamp, &[4], &mut mem)[0], [1.0, 1.0, 3.0, 3.0, 3.0, 3.0, 7.0, 7.0]);
        assert_eq!(run(&body(0.0, -0.25), 1, &d, &preclamp, &[4], &mut mem)[0], [1.0]);
        let above_a_quarter = SamplerDescriptor { min_lod: 0x40, ..preclamp };
        assert!(refused(&body(0.0, -0.25), &sharps(&d, &above_a_quarter), &mut mem).contains("mip_point_preclamp"));
        // Halfway between levels, point filtering is refused; so is a
        // fraction PERF_MIP may snap.
        assert!(refused(&body(0.0, 0.5), &sharps(&d, &point), &mut mem).contains("LOD within 2^-8"));
        let perf = SamplerDescriptor { perf_mip: 6, ..linear };
        assert_eq!(run(&body(0.0, 1.0), 1, &d, &perf, &[4], &mut mem)[0], [3.0]);
        assert!(refused(&body(0.0, 0.25), &sharps(&d, &perf), &mut mem).contains("perf_mip"));
    }

    #[test]
    fn arrays_take_the_nearest_slice_and_volumes_filter_z() {
        let mut mem = Ranges::default();
        // 1x1 2D array of 3 slices: 1, 2, 3; slice coordinate 3t/4 - 1.1.
        let d = ImageDescriptor { depth: 2, ..image(0x40_0000, 22, 13, 1, 1) };
        let d = floats(&mut mem, d, &[&[1.0, 2.0, 3.0]]);
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(ramp(3, 0.75, -1.1));
        b.extend(sample("image_sample_lz", 4, 1, 1, 5));
        let s = sampler(true, 2);
        assert_eq!(run(&b, 7, &d, &s, &[4], &mut mem)[0], [1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
        // A view of slices 1 and 2.
        let view = ImageDescriptor { base_array: 1, ..d };
        assert_eq!(run(&b, 7, &view, &s, &[4], &mut mem)[0], [2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]);
        // 1x1x2 3D: 1, 3 at z = t/4: linear as x and y (Z_FILTER 0), or point.
        let v3 = ImageDescriptor { depth: 1, ..image(0x50_0000, 22, 10, 1, 1) };
        let v3 = floats(&mut mem, v3, &[&[1.0, 3.0]]);
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(ramp(3, 0.25, 0.0));
        b.extend(sample("image_sample_lz", 4, 1, 1, 2));
        assert_eq!(run(&b, 5, &v3, &s, &[4], &mut mem)[0], [1.0, 1.0, 2.0, 3.0, 3.0]);
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(ramp(3, 0.25, 0.125));
        b.extend(sample("image_sample_lz", 4, 1, 1, 2));
        assert_eq!(run(&b, 4, &v3, &SamplerDescriptor { z_filter: 1, ..s }, &[4], &mut mem)[0], [1.0, 1.0, 3.0, 3.0]);
        // A slice halfway is refused.
        let mut b = vec![vop1("v_mov_b32", 1, v(4)), vop1("v_mov_b32", 2, v(4))];
        b.extend(mov(3, 0.5f32.to_bits()));
        b.extend(sample("image_sample_lz", 4, 1, 1, 5));
        assert!(refused(&b, &sharps(&d, &s), &mut mem).contains("slice within 2^-8"));
    }

    #[test]
    fn pcf_compares_each_texel_then_filters() {
        // 1D of 2: 0.25, 0.75; references t/4 against x 0.5 (both texels
        // half) or, point, 0.25 (texel 0).
        let mut mem = Ranges::default();
        let d = floats(&mut mem, image(0x60_0000, 22, 8, 2, 1), &[&[0.25, 0.75]]);
        let body = |x: f32| {
            let mut b = ramp(1, 0.25, 0.0);
            b.extend(mov(2, x.to_bits()));
            b.extend(sample("image_sample_c_lz", 4, 1, 1, 0));
            b
        };
        let pcf = |func: u8, bilinear: bool| SamplerDescriptor { depth_compare_func: func, ..sampler(bilinear, 2) };
        assert_eq!(run(&body(0.5), 5, &d, &pcf(1, true), &[4], &mut mem)[0], [1.0, 0.5, 0.5, 0.0, 0.0]);
        assert_eq!(run(&body(0.5), 5, &d, &pcf(3, true), &[4], &mut mem)[0], [1.0, 1.0, 0.5, 0.5, 0.0]);
        assert_eq!(run(&body(0.25), 5, &d, &pcf(4, false), &[4], &mut mem)[0], [0.0, 0.0, 1.0, 1.0, 1.0]);
        // At x 0 the border (white: 1) and texel 0, half each.
        let white = SamplerDescriptor { border_color_type: 2, clamp_x: 6, ..pcf(1, true) };
        assert_eq!(run(&body(0.0), 5, &d, &white, &[4], &mut mem)[0], [1.0, 0.5, 0.5, 0.5, 0.0]);
        // A 16_UNORM texel 0x8000 against 0.5: closer than 2^-16, refused.
        let u16 = image(0x70_0000, 7, 8, 1, 1);
        mem.map_image(u16.base, ImageLayout::of(&u16).unwrap(), vec![vec![0x00, 0x80]]);
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(sample("image_sample_c_lz", 4, 1, 1, 0));
        assert!(refused(&b, &sharps(&u16, &pcf(1, false)), &mut mem).contains("within an ulp"));
    }

    #[test]
    fn gathers_return_the_quad_in_gather_order() {
        // 2x2 32_UINT: 1, 2 / 11, 12. Thread t at (t/2, t/2): thread 0
        // wraps to texels 1 and 0 on each axis.
        let mut mem = Ranges::default();
        let d = image(0x80_0000, 20, 9, 2, 2);
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![[1u32, 2, 11, 12].iter().flat_map(|x| x.to_le_bytes()).collect()]);
        let mut b = ramp(1, 0.5, 0.0);
        b.extend(ramp(2, 0.5, 0.0));
        b.extend(sample("image_gather4_lz", 4, 1, 1, 1));
        run_image(&b, 2, &sharps(&d, &sampler(false, 0)), &[4, 5, 6, 7], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got = |t: u32| -> Vec<u32> { (0..4).map(|k| out(&mem, k, t)).collect() };
        assert_eq!(got(0), [2, 1, 11, 12]);
        assert_eq!(got(1), [11, 12, 2, 1]);
        // At a texel center the quad is the hardware's choice; the y channel
        // of a one-channel format has no texels to gather.
        let mut b = mov(1, 0.25f32.to_bits()).to_vec();
        b.extend(mov(2, 0.25f32.to_bits()));
        b.extend(sample("image_gather4_lz", 4, 1, 1, 1));
        assert!(refused(&b, &sharps(&d, &sampler(false, 0)), &mut mem).contains("coordinate within 2^-8"));
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(sample("image_gather4_lz", 4, 1, 2, 1));
        assert!(refused(&b, &sharps(&d, &sampler(false, 0)), &mut mem).contains("dst_sel"));
    }

    #[test]
    fn explicit_gather_uses_the_requested_mip_and_its_texel_offsets() {
        let mut mem = Ranges::default();
        let d = ImageDescriptor { last_level: 1, max_mip: 1, ..image(0x80_0000, 20, 9, 4, 4) };
        let mip = [1u32, 2, 11, 12].iter().flat_map(|x| x.to_le_bytes()).collect();
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![vec![0; 64], mip]);
        let s = SamplerDescriptor { mip_filter: 2, max_lod: 0xFFF, ..sampler(false, 0) };
        let body = |offset: bool, lod: f32| {
            let mut b = Vec::new();
            if offset { b.extend(mov(1, 1)); }
            let base = 1 + u32::from(offset);
            b.extend(mov(base, 0.5f32.to_bits()));
            b.extend(mov(base + 1, 0.5f32.to_bits()));
            b.extend(mov(base + 2, lod.to_bits()));
            b.extend(sample(if offset { "image_gather4_l_o" } else { "image_gather4_l" }, 8, 1, 1, 1));
            b
        };
        for (offset, level, expected) in [(false, 0., [0; 4]), (false, 1., [11, 12, 2, 1]), (true, 1., [12, 11, 1, 2])] {
            run_image(&body(offset, level), 1, &sharps(&d, &s), &[8, 9, 10, 11], &mut mem).unwrap();
            assert_eq!(std::array::from_fn(|k| out(&mem, k as _, 0)), expected);
        }
        assert!(refused(&body(false, 0.5), &sharps(&d, &s), &mut mem).contains("fractional LOD"));
    }

    #[test]
    fn offsets_move_a_gathers_quad_by_whole_texels() {
        // 4x2 32_UINT: 1, 2, 3, 4 / 11, 12, 13, 14; a thread at texel (2, 1), whose quad is
        // x 1, 2 and y 0, 1. The offsets in v1, the coordinates in v2 and v3.
        let mut mem = Ranges::default();
        let d = image(0x80_0000, 20, 9, 4, 2);
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![[1u32, 2, 3, 4, 11, 12, 13, 14].iter().flat_map(|x| x.to_le_bytes()).collect()]);
        let body = |shift: u32| [&mov(1, shift)[..], &mov(2, 0.5f32.to_bits()), &mov(3, 0.5f32.to_bits()), &sample("image_gather4_lz_o", 4, 1, 1, 1)].concat();
        let mut gather = |shift: u32, clamp: u8| -> Vec<u32> {
            run_image(&body(shift), 1, &sharps(&d, &sampler(false, clamp)), &[4, 5, 6, 7], &mut mem).unwrap_or_else(|e| panic!("{e}"));
            (0..4).map(|k| out(&mem, k, 0)).collect()
        };
        assert_eq!(gather(0, 0), [12, 13, 3, 2]);
        // x +2 (wrapping), y +1 (wrapping), x -1 (clamped: not 63).
        assert_eq!(gather(2, 0), [14, 11, 1, 4]);
        assert_eq!(gather(0x100, 0), [2, 3, 13, 12]);
        assert_eq!(gather(0x3F, 2), [11, 12, 2, 1]);
        // Bits past a field, or a z offset of a 2D image: not said.
        for shift in [0x40, 0x1_0000] {
            assert!(refused(&body(shift), &sharps(&d, &sampler(false, 0)), &mut mem).contains("with offsets"));
        }
    }

    /// Memory (texels too) that answers each lane of a [`Sample`] with its x and the
    /// derivatives of x across x and y and of y across x, and keeps what it
    /// was asked; its runs nudged by `nudge`.
    struct Asking {
        mem: Ranges,
        asked: Vec<Sample>,
        nudge: i32,
    }

    impl crate::interp::Memory for Asking {
        fn sample_rtz(&mut self) -> bool {
            self.mem.narrowed()
        }

        fn flat_lod(&mut self) -> bool {
            self.mem.narrowed()
        }

        fn fine_lod(&mut self) -> bool {
            true
        }

        fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), crate::interp::Fault> {
            self.mem.read(addr, out)
        }

        fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), crate::interp::Fault> {
            self.mem.write(addr, data)
        }

        fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), crate::interp::Fault> {
            self.mem.texel(base, mip, x, y, z, out)
        }

        fn narrowed(&self) -> bool {
            self.mem.narrowed()
        }

        fn nudge(&self) -> i32 {
            self.nudge
        }

        fn sample(&mut self, s: &Sample) -> Option<Result<Vec<[f32; 4]>, String>> {
            if !s.lanes.is_empty() {
                self.asked.push(s.clone());
            }
            Some(Ok(s.lanes.iter().map(|l| [l.at[0], l.dx[0], l.dy[0], l.dx[1]]).collect()))
        }
    }

    /// [`Asking`] in a run alone ([`crate::interp::Memory::alone`]).
    struct Alone(Asking, bool);

    impl crate::interp::Memory for Alone {
        fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), crate::interp::Fault> {
            self.0.read(addr, out)
        }

        fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), crate::interp::Fault> {
            self.0.write(addr, data)
        }

        fn texel(&mut self, base: u64, mip: u32, x: u32, y: u32, z: u32, out: &mut [u8]) -> Result<(), crate::interp::Fault> {
            self.0.texel(base, mip, x, y, z, out)
        }

        fn sample(&mut self, s: &Sample) -> Option<Result<Vec<[f32; 4]>, String>> {
            self.0.sample(s)
        }

        fn alone(&mut self) -> bool {
            !self.1
        }

        fn zero_missing_quad(&mut self) -> bool {
            self.1
        }
    }

    #[test]
    fn mipmapped_array_samples_keep_each_lanes_slice_in_the_pixel_quad() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        b.extend(ramp(3, 1.0, 0.0));
        b.extend(sample("image_sample", 4, 1, 0xF, 5));
        let d = ImageDescriptor { depth: 3, last_level: 1, max_mip: 1, ..image(0xB0_0000, 77, 13, 4, 4) };
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        for stage in [shaders::HwStage::Ps, shaders::HwStage::Cs] {
            run_asking_stage(stage, &b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
            let q = mem.asked.pop().unwrap();
            assert_eq!(q.implicit, stage == shaders::HwStage::Ps);
            assert_eq!(q.lanes.len(), 4);
            for (i, lane) in q.lanes.iter().enumerate() {
                assert_eq!(lane.at[2], i as f32);
                assert_eq!(lane.dx, [0.0625, 0.125, 0.0]);
                assert_eq!(lane.dy, [0.125, 0.25, 0.0]);
            }
        }
    }

    #[test]
    fn zero_quad_replay_only_replaces_a_missing_corner() {
        let mut b = ramp(1, 0.125, 0.0);
        b.extend(ramp(2, 0.25, 0.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        // Lane 1 misses the coordinate update. Lane 2 updates and then
        // leaves EXEC before the sample. Its coordinates remain usable.
        b.extend([set, 13]);
        b.extend(ramp(1, 0.125, 0.5));
        b.extend(ramp(2, 0.25, 0.25));
        b.extend([set, 9]);
        b.extend(sample("image_sample", 4, 1, 0xF, 1));
        b.extend([set, 15]);
        let mut mem = Alone(Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 }, true);
        mem.0.mem.map(0x10000, vec![0; 16 << 10]);
        let user = sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2));
        run_asking(&b, 4, &user, &mut mem).unwrap();
        let q = &mem.0.asked[0].lanes;
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].dx, [-0.5, -0.25, 0.0]);
        assert_eq!(q[1].dy, [0.25, 0.5, 0.0]);
    }

    #[test]
    fn volume_sample_preserves_depth_across_an_incomplete_pixel_quad() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        b.extend(ramp(3, 0.25, 0.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        b.extend([set, 8]);
        b.extend(sample("image_sample", 4, 1, 0xF, 2));
        b.extend([set, 15]);
        let d = ImageDescriptor { depth: 3, last_level: 1, max_mip: 1, ..image(0xB0_0000, 77, 10, 4, 4) };
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let user = sharps(&d, &sampler(true, 2));
        run_asking(&b, 4, &user, &mut mem).unwrap();
        let compute = mem.asked.pop().unwrap();
        assert!(!compute.implicit);
        assert_eq!(compute.lanes.len(), 1);
        assert_eq!(compute.lanes[0].dx, [0.0625, 0.125, 0.25]);
        run_asking_stage(shaders::HwStage::Ps, &b, 4, &user, &mut mem).unwrap();
        let pixel = mem.asked.pop().unwrap();
        assert!(pixel.implicit);
        assert_eq!(pixel.lanes.len(), 4);
        for (i, lane) in pixel.lanes.iter().enumerate() {
            assert_eq!(lane.at[2], i as f32 * 0.25);
        }
    }

    #[test]
    fn a_partial_slice_update_does_not_make_array_coordinates_stale() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        // Only lane 3 writes the array index and samples. All lanes wrote x and y.
        b.extend([set, 8]);
        b.extend(ramp(3, 0.0, 1.0));
        b.extend(sample("image_sample", 4, 1, 0xF, 5));
        b.extend([set, 15]);
        let d = ImageDescriptor { depth: 1, last_level: 1, max_mip: 1, ..image(0xB0_0000, 77, 13, 4, 4) };
        let mut mem = Alone(Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 }, false);
        mem.0.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking_stage(shaders::HwStage::Ps, &b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
        let q = &mem.0.asked[0];
        assert!(q.implicit);
        assert_eq!(q.lanes[3].at, [0.1875, 0.375, 1.0]);
        assert_eq!(q.lanes[3].dx, [0.0625, 0.125, 0.0]);
    }

    #[test]
    fn single_level_anisotropic_pixel_samples_keep_the_quad() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        b.extend(sample("image_sample", 4, 1, 0xF, 1));
        let d = image(0xB0_0000, 77, 9, 6, 19);
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let aniso = SamplerDescriptor { xy_min_filter: 3, xy_mag_filter: 3, max_aniso_ratio: 2, ..sampler(true, 2) };
        for (stage, s, implicit) in [
            (shaders::HwStage::Ps, aniso, true),
            (shaders::HwStage::Cs, aniso, false),
            (shaders::HwStage::Ps, sampler(true, 2), false),
        ] {
            run_asking_stage(stage, &b, 4, &sharps(&d, &s), &mut mem).unwrap();
            let q = mem.asked.pop().unwrap();
            assert_eq!(q.implicit, implicit);
            assert_eq!(q.lanes.len(), 4);
            assert_eq!(q.lanes[3].at, [0.1875, 0.375, 0.0]);
        }
    }

    #[test]
    fn mipmapped_samples_keep_neighbor_coordinates_but_only_write_active_lanes() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        b.extend(ramp(4, 0.0, 7.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        // Skip the middle quad. Only lanes 3 and 9 sample.
        b.extend([set, 0x208]);
        b.extend(sample("image_sample", 4, 1, 0xF, 1));
        b.extend([set, 0xfff]);
        let d = ImageDescriptor { last_level: 1, max_mip: 1, ..image(0xB0_0000, 77, 9, 4, 4) };
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 12, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
        let compute = mem.asked.pop().unwrap();
        assert!(!compute.implicit);
        assert_eq!(compute.lanes.len(), 2);
        for lane in compute.lanes {
            assert_eq!([lane.dx[0], lane.dy[0]], [0.0625, 0.125]);
        }
        run_asking_stage(shaders::HwStage::Ps, &b, 12, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
        let q = &mem.asked[0];
        assert!(q.implicit);
        let x = |t: u32| t as f32 / 16.0;
        assert_eq!(q.lanes.iter().map(|l| l.at[0]).collect::<Vec<_>>(), [0, 1, 2, 3, 8, 9, 10, 11].map(x));
        for t in 0..12 {
            assert_eq!(f32::from_bits(out(&mem.mem, 0, t)), if matches!(t, 3 | 9) { x(t) } else { 7.0 });
        }
    }

    #[test]
    fn flat_lod_replays_partial_samples_even_with_fresh_coordinates() {
        let mut b = ramp(1, 0.0625, 0.0);
        b.extend(ramp(2, 0.125, 0.0));
        b.extend(ramp(4, 0.0, 7.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        b.extend([set, 0xf0a]);
        b.extend(sample("image_sample", 4, 1, 0xF, 1));
        b.extend([set, 0xfff]);
        let d = ImageDescriptor { last_level: 1, max_mip: 1, ..image(0xB0_0000, 77, 9, 4, 4) };
        let mut mem = Asking { mem: Ranges { narrowed: true, ..Ranges::default() }, asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking_stage(shaders::HwStage::Ps, &b, 12, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
        let q = &mem.asked[0];
        assert!(q.implicit);
        let x = |t: u32| t as f32 / 16.0;
        assert_eq!(q.lanes.iter().map(|l| l.at[0]).collect::<Vec<_>>(), [1, 1, 1, 1, 3, 3, 3, 3, 8, 9, 10, 11].map(x));
        for t in 0..12 {
            assert_eq!(f32::from_bits(out(&mem.mem, 0, t)), if matches!(t, 1 | 3 | 8..=11) { x(t) } else { 7.0 });
        }
    }

    #[test]
    fn flat_lod_replays_only_the_quad_missing_a_coordinate_update() {
        let mut b = ramp(1, 0.125, 0.0);
        b.extend(ramp(2, 0.25, 0.0));
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        // The bottom right lane misses x. The next quad is complete.
        b.extend([set, 0xf7, vop2("v_mul_f32", 1, v(1), 1)]);
        b.extend(sample("image_get_lod", 4, 1, 0x3, 1));
        b.extend([set, 0xff]);
        let user = sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2));
        let mut mem = Asking { mem: Ranges { narrowed: true, ..Ranges::default() }, asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 8, &user, &mut mem).unwrap();
        let lanes = &mem.asked[0].lanes;
        assert_eq!(lanes.len(), 7);
        assert!(lanes[..3].iter().all(|l| l.dx == [0.0; 3] && l.dy == [0.0; 3]));
        assert_eq!(lanes[3].dx[0], 9.0 / 64.0);
        assert_eq!(lanes[3].dy[0], 20.0 / 64.0);
    }

    #[test]
    fn only_stale_lod_queries_take_the_fine_replay() {
        let mut b = ramp(1, 0.125, 0.0);
        b.extend(ramp(2, 0.25, 0.0));
        // Only lane 3 updates x in the first quad. Keep the next quad
        // complete, with non-affine coordinates to distinguish the modes.
        let set = 0xBE80_0000 | 126 << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, "s_mov_b32") << 8 | LIT;
        b.extend([set, 0xf8, vop2("v_mul_f32", 1, v(1), 1)]);
        b.extend(sample("image_get_lod", 4, 1, 0x3, 1));
        b.extend([set, 0xff]);
        let user = sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 8, &user, &mut mem).unwrap();
        let lanes = &mem.asked[0].lanes;
        assert_eq!(lanes[0].dx[0], 9.0 / 64.0 - 0.25);
        assert_eq!(lanes[0].dy[0], 9.0 / 64.0 - 0.125);
        assert_eq!(lanes[4].dx[0], 9.0 / 64.0);
        assert_eq!(lanes[4].dy[0], 20.0 / 64.0);
    }

    #[test]
    fn implicit_2d_samples_truncate_only_in_the_sample_replay() {
        for name in ["image_sample", "image_sample_b"] {
            let mut b = mov(7, 0).to_vec();
            b.extend(mov(8, (1.0f32 + 3.0 / 4096.0).to_bits()));
            b.extend(mov(9, 0.5f32.to_bits()));
            b.extend(mimg_s(name, 4, if name == "image_sample" { 8 } else { 7 }, 1, 1, D16, 12));
            for (narrowed, expected) in [(false, 0x3c01), (true, 0x3c00)] {
                let mut mem = Asking { mem: Ranges { narrowed, ..Ranges::default() }, asked: Vec::new(), nudge: 0 };
                mem.mem.map(0x10000, vec![0; 16 << 10]);
                run_asking(&b, 4, &sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2)), &mut mem).unwrap();
                assert_eq!(out(&mem.mem, 0, 0) & 0xffff, expected, "{name}");
            }
        }
    }

    #[test]
    fn level_zero_cube_queries_use_directions_and_still_check_the_face_texels() {
        // +Z at (0.75, 0.375) gives (0.5, 0.25, 1). Asking returns
        // the x direction, accepted only within 1/128 of the model.
        for (texel, expected) in [(0.50390625f32, 0.5f32), (0.75, 0.75)] {
            let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
            mem.mem.map(0x10000, vec![0; 16 << 10]);
            let cube = ImageDescriptor { depth: 5, ..image(0x20_0000, 22, 11, 1, 1) };
            let d = floats(&mut mem.mem, cube, &[&[texel; 6]]);
            let mut b = mov(1, 1.75f32.to_bits()).to_vec();
            b.extend(mov(2, 1.375f32.to_bits()));
            b.extend(mov(3, 4f32.to_bits()));
            b.extend(sample("image_sample_lz", 4, 1, 1, 3));
            run_asking(&b, 1, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
            let lane = &mem.asked[0].lanes[0];
            assert_eq!(lane.at, [0.5, 0.25, 1.0]);
            assert_eq!((lane.dx, lane.dy), ([0.; 3], [0.; 3]));
            assert_eq!(out(&mem.mem, 0, 0), expected.to_bits());
        }
    }

    #[test]
    fn only_the_narrowed_run_truncates_a_level_zero_2d_sampler_answer() {
        let x = 1.0f32 + 3.0 / 4096.0;
        let mut b = mov(1, x.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(mimg_s("image_sample_lz", 4, 1, 1, 1, D16, 12));
        for (narrowed, expected) in [(false, 0x3c01), (true, 0x3c00)] {
            let mut mem = Asking { mem: Ranges { narrowed, ..Ranges::default() }, asked: Vec::new(), nudge: 0 };
            mem.mem.map(0x10000, vec![0; 16 << 10]);
            let d = floats(&mut mem.mem, image(0x20_0000, 22, 9, 1, 1), &[&[x]]);
            run_asking(&b, 1, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap();
            assert_eq!(out(&mem.mem, 0, 0) & 0xffff, expected);
        }
    }

    /// Runs `body` over `threads` threads of a wave of 32 with the T# and
    /// S# `user` after the output V#, then stores v4..v7 to slots 0..3.
    fn run_asking(body: &[u32], threads: u32, user: &[u32], mem: &mut dyn crate::interp::Memory) -> Result<(), Error> {
        run_asking_stage(shaders::HwStage::Cs, body, threads, user, mem)
    }

    // Use the dispatch fixture to supply the same lanes and descriptors
    // to the pixel and compute sampling paths.
    fn run_asking_stage(stage: shaders::HwStage, body: &[u32], threads: u32, user: &[u32], mem: &mut dyn crate::interp::Memory) -> Result<(), Error> {
        use crate::interp::tests::{k, native, store};
        use crate::interp::{BufferDescriptor, Dispatch, encode_buffer_descriptor, run_compute};
        let mut words = vec![vop2("v_lshlrev_b32", 100, k(2), 0)];
        words.extend_from_slice(body);
        for r in 4..8 {
            words.extend(store(r, r - 4));
        }
        words.push(0xBF81_0000);
        let out = BufferDescriptor { base: 0x10000, num_records: 16 << 10, dst_sel: [4, 5, 6, 7], format: 22, oob_select: 3, ..BufferDescriptor::default() };
        let user: Vec<u32> = encode_buffer_descriptor(&out).into_iter().chain(user.iter().copied()).collect();
        let mut p = native(&words, false, [threads, 1, 1], (user.len() as u32) << 1);
        p.stage = stage;
        run_compute(&Dispatch { program: &p, user_sgprs: user, groups: [1, 1, 1] }, mem).map(|_| ())
    }

    #[test]
    fn implicit_samples_ask_the_callers_sampler_with_each_quads_derivatives() {
        let sop1 = |name: &str, sdst: u32, src: u32| 0xBE80_0000 | sdst << 16 | crate::interp::tests::op(shaders::gfx10::Encoding::Sop1, name) << 8 | src;
        // x = t^2 / 64 (not linear, so a quad's lanes each have their own
        // differences), y = t / 4 + 1/8.
        let mut b = vec![vop1("v_cvt_f32_u32", 1, v(0)), vop2("v_mul_f32", 1, v(1), 1), vop2("v_mul_f32", 1, LIT, 1), (1.0f32 / 64.0).to_bits()];
        b.extend(ramp(2, 0.25, 0.125));
        // Sampled with lanes 1, 3, 4, 6, 9, 11, 12 and 14 in EXEC: the
        // others give their coordinates all the same.
        const EXEC: u32 = 0x5A5A;
        b.extend([sop1("s_mov_b32", 126, LIT), EXEC]);
        b.extend(sample("image_sample", 4, 1, 0xF, 1));
        b.extend([sop1("s_mov_b32", 126, LIT), 0xFFFF]);
        let d = image(0xB0_0000, 77, 9, 4, 4);
        let user = sharps(&d, &sampler(true, 2));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 16, &user, &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        let active: Vec<u32> = (0..16).filter(|t| EXEC >> t & 1 == 1).collect();
        assert_eq!((asked.image, asked.sampler, asked.lanes.len()), (d, sampler(true, 2), active.len()));
        let x = |t: u32| (t as f32) * (t as f32) * (1.0 / 64.0);
        for (n, &t) in active.iter().enumerate() {
            // Lane t of quad q = t & !3: across x lane q + 1 less lane q,
            // across y lane q + 2 less lane q, for each of the four.
            let q = t & !3;
            let want = [x(t), x(q + 1) - x(q), x(q + 2) - x(q), 0.25];
            let got: Vec<f32> = (0..4).map(|slot| f32::from_bits(out(&mem.mem, slot, t))).collect();
            assert_eq!(got, want, "thread {t}");
            assert_eq!(asked.lanes[n].at[1], t as f32 / 4.0 + 0.125);
        }
        // With no sampler to ask, refused.
        let mut none = Ranges::default();
        none.map(0x10000, vec![0; 16 << 10]);
        match run_asking(&b, 16, &user, &mut none) {
            Err(Error::Unsupported { what, .. }) => assert_eq!(what, "image_sample (implicit derivatives)"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_level_of_detail_asks_the_callers_sampler_with_each_quads_derivatives() {
        // x = t^2 / 64, y = t / 4: v4 and v5 the sampler's first two answers, v6 and v7 kept.
        let mut b = vec![vop1("v_cvt_f32_u32", 1, v(0)), vop2("v_mul_f32", 1, v(1), 1), vop2("v_mul_f32", 1, LIT, 1), (1.0f32 / 64.0).to_bits()];
        b.extend(ramp(2, 0.25, 0.0));
        b.extend(ramp(6, 0.0, 7.0));
        b.extend(ramp(7, 0.0, 9.0));
        b.extend(sample("image_get_lod", 4, 1, 0x3, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 8, &sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        assert!(asked.lod);
        let x = |t: u32| (t * t) as f32 / 64.0;
        for t in 0..8 {
            let q = t & !3;
            let got: Vec<f32> = (0..4).map(|slot| f32::from_bits(out(&mem.mem, slot, t))).collect();
            assert_eq!(got, [x(t), x(q + 1) - x(q), 7.0, 9.0], "thread {t}");
        }
    }

    #[test]
    fn a_null_t_samples_0_without_asking_the_sampler() {
        // v4..v7 7 to begin with; v8, v9 the coordinates. Each sample through a T# of 0s.
        let mut b: Vec<u32> = (4..10).flat_map(|r| ramp(r, 0.25, 7.0)).collect();
        b.extend(sample("image_sample", 4, 8, 0x7, 1));
        b.extend(sample("image_sample_lz", 7, 8, 0x1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let user: Vec<u32> = [0; 8].into_iter().chain(encode_sampler_descriptor(&sampler(true, 2))).collect();
        run_asking(&b, 8, &user, &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert!(mem.asked.is_empty(), "{:?}", mem.asked);
        for t in 0..8 {
            assert_eq!((0..4).map(|slot| out(&mem.mem, slot, t)).collect::<Vec<_>>(), [0; 4], "thread {t}");
        }
    }

    #[test]
    fn explicit_derivatives_are_the_addresss_first_dwords_x_then_y() {
        // v8, v9: across x of the x and y coordinates; v10, v11: across y;
        // v12, v13: x and y. Each lane its own (not its quad's differences).
        let mut b = ramp(8, 0.5, 0.25);
        b.extend(ramp(9, 0.0, 0.75));
        b.extend(ramp(10, -2.0, 1.0));
        b.extend(ramp(11, 0.0, 3.0));
        b.extend(ramp(12, 0.125, 0.0));
        b.extend(ramp(13, 0.0, 0.5));
        b.extend(sample("image_sample_d", 4, 8, 0xF, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 8, &sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8 {
            let t32 = t as f32;
            let got: Vec<f32> = (0..4).map(|slot| f32::from_bits(out(&mem.mem, slot, t))).collect();
            assert_eq!(got, [t32 * 0.125, t32 * 0.5 + 0.25, t32 * -2.0 + 1.0, 0.75], "thread {t}");
        }
        assert!(mem.asked[0].lanes.iter().all(|l| l.at[1] == 0.5 && l.dy[1] == 3.0), "{:?}", mem.asked);
        // A derivative not finite (of y across y): the host's level of detail, asked as it is,
        // and level 0's in a run alone.
        let n = b.len() - 2;
        b.splice(n..n, mov(11, f32::NAN.to_bits()));
        let user = sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2));
        run_asking(&b, 8, &user, &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert!(mem.asked[1].lanes.iter().all(|l| l.dy[1].is_nan() && l.dx[0] != 0.0), "{:?}", mem.asked[1]);
        let mut alone = Alone(Asking { mem: mem.mem, asked: Vec::new(), nudge: 0 }, false);
        run_asking(&b, 8, &user, &mut alone).unwrap_or_else(|e| panic!("{e}"));
        assert!(alone.0.asked[0].lanes.iter().all(|l| l.dx == [0.0; 3] && l.dy == [0.0; 3]), "{:?}", alone.0.asked);
    }

    #[test]
    fn implicit_cube_gradients_use_each_lanes_face() {
        let center = |face| [1.5, 1.5, face];
        let lane = cube_lane(center(5.0), [center(0.0), center(2.0), center(4.0)]);
        assert_eq!(lane.at, [0., 0., -1.]);
        assert_eq!(lane.dx, [-1., 1., 0.]);
        assert_eq!(lane.dy, [-1., 0., 1.]);
    }

    #[test]
    fn a_cubes_derivatives_are_the_changes_of_the_direction_its_face_coordinates_stand_for() {
        use crate::interp::tests::vop3;
        // The direction (v1, v2, v3) taken apart as the console's compiler does: s, t = v_cubesc,
        // v_cubetc over |v_cubema| + 1.5 (v14, v15), c = v_cubeid (v16); derivatives (v10..v13)
        // of s and t across x, then y. With those across x (or y) added to s and t, the direction
        // the sampler is asked for moves by what it is asked for as their change.
        let asked = |dir: [f32; 3], moved: Option<u32>| {
            let mut b: Vec<u32> = (0..3).flat_map(|k| mov(1 + k, dir[k as usize].to_bits())).collect();
            for (r, g) in [(10, 0.25f32), (11, 0.5), (12, -0.125), (13, 1.0)] {
                b.extend(mov(r, g.to_bits()));
            }
            for (name, r) in [("v_cubesc_f32", 14), ("v_cubetc_f32", 15), ("v_cubeid_f32", 16), ("v_cubema_f32", 17)] {
                b.extend(vop3(name, r, [v(1), v(2), v(3)]));
            }
            b.extend([vop2("v_sub_f32", 18, 128, 17), vop2("v_max_f32", 17, v(17), 18), vop1("v_rcp_f32", 17, v(17))]);
            for r in [14, 15] {
                b.extend([vop2("v_mul_f32", r, v(r), 17), vop2("v_add_f32", r, LIT, r), 1.5f32.to_bits()]);
                if let Some(d) = moved {
                    b.push(vop2("v_add_f32", r, v(d + r - 14), r));
                }
            }
            b.extend(sample("image_sample_d", 4, 10, 1, 3));
            let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
            mem.mem.map(0x10000, vec![0; 16 << 10]);
            let cube = ImageDescriptor { depth: 5, ..image(0xB0_0000, 22, 11, 4, 4) };
            run_asking(&b, 1, &sharps(&cube, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
            mem.asked[0].lanes[0]
        };
        let near = |a: [f32; 3], b: [f32; 3]| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6);
        for dir in [[2.0, 0.5, -1.0], [-2.0, 1.0, 0.5], [0.5, 4.0, -1.0], [1.0, -2.0, 0.25], [-1.0, 0.5, 2.0], [0.5, 1.0, -4.0]] {
            let at = asked(dir, None);
            let major = dir.iter().fold(0f32, |m, x| m.max(x.abs()));
            assert!(near(at.at, dir.map(|x| x / major)), "{dir:?}: {at:?}");
            for (d, change) in [(10, at.dx), (12, at.dy)] {
                let to = asked(dir, Some(d)).at;
                assert!(near(to, [0, 1, 2].map(|k| at.at[k] + change[k])), "{dir:?}: {at:?} to {to:?}");
            }
        }
    }

    #[test]
    fn half_bias_and_gradients_start_separate_registers() {
        let ask = |b: &[u32]| {
            let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
            mem.mem.map(0x10000, vec![0; 16 << 10]);
            run_asking(b, 4, &sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
            mem.asked.remove(0)
        };
        // +1 bias in the low half, NaN in the unused high half. Coordinates
        // are (lane, 0.5), so doubling the quad derivatives gives 2 and 4.
        let mut b = mov(8, 0x7e00_3c00).to_vec();
        b.extend([vop1("v_cvt_f32_u32", 9, v(0)), vop1("v_cvt_f16_f32", 9, v(9))]);
        b.extend([vop2("v_and_b32", 9, LIT, 9), 0xffff]);
        b.extend([vop2("v_or_b32", 9, LIT, 9), 0x3800_0000]);
        b.extend(mimg_s("image_sample_b", 4, 8, 0xf, 1, A16, 12));
        let sample = ask(&b);
        assert_eq!(sample.lanes[0].dx, [2., 0., 0.]);
        assert_eq!(sample.lanes[0].dy, [4., 0., 0.]);
        let mut b = mov(8, 0x4000_3c00).to_vec();
        b.extend(mov(9, 0x4400_4200));
        b.extend(mov(10, 0x3800_3400));
        b.extend(mimg_s("image_sample_d", 4, 8, 0xf, 1, A16, 12));
        let sample = ask(&b);
        assert_eq!(sample.lanes[0].dx, [1., 2., 0.]);
        assert_eq!(sample.lanes[0].dy, [3., 4., 0.]);
        assert_eq!(sample.lanes[0].at, [0.25, 0.5, 0.]);
    }

    #[test]
    fn a_bias_scales_a_lanes_quad_derivatives_by_2_to_its_power() {
        // v8: lane t's bias, t - 2; v9, v10: x = t^2 / 64, y = 0.5.
        let mut b = ramp(8, 1.0, -2.0);
        b.extend([vop1("v_cvt_f32_u32", 9, v(0)), vop2("v_mul_f32", 9, v(9), 9), vop2("v_mul_f32", 9, LIT, 9), (1.0f32 / 64.0).to_bits()]);
        b.extend(ramp(10, 0.0, 0.5));
        b.extend(sample("image_sample_b", 4, 8, 0xF, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        run_asking(&b, 8, &sharps(&image(0xB0_0000, 77, 9, 4, 4), &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let x = |t: u32| (t * t) as f32 / 64.0;
        for t in 0..8 {
            let (q, scale) = (t & !3, (t as f32 - 2.0).exp2());
            let got: Vec<f32> = (0..4).map(|slot| f32::from_bits(out(&mem.mem, slot, t))).collect();
            assert_eq!(got, [x(t), scale * (x(q + 1) - x(q)), scale * (x(q + 2) - x(q)), 0.0], "thread {t}");
        }
    }

    #[test]
    fn level_zero_samples_are_the_callers_sampler_where_it_is_the_model_within_2_to_the_minus_7() {
        // u = 0.5 + 2^-9 - t / 4 (the answer `Asking` gives in x) of a 2x2
        // image of 0.5s: within 2^-7 of the model's 0.5 for thread 0 alone.
        let mut b = ramp(1, -0.25, 0.5 + 1.0 / 512.0);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[0.5; 4]]);
        run_asking(&b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        assert!(asked.lanes.iter().all(|l| l.at[1] == 0.3 && l.dx == [0.0; 3] && l.dy == [0.0; 3]), "{asked:?}");
        let got: Vec<f32> = (0..4).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect();
        assert_eq!(got, [0.5 + 1.0 / 512.0, 0.5, 0.5, 0.5]);
        // Nudged, the sampler's still (`1f133fa5`: a nudged run's coordinates the host's).
        mem.nudge = 1;
        run_asking(&b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got: Vec<u32> = (0..4).map(|t| out(&mem.mem, 0, t)).collect();
        assert!(got[0] > (0.5f32 + 1.0 / 512.0).to_bits() && got[1..].iter().all(|&x| x == got[1] && x > 0.5f32.to_bits() && x < got[0]), "{got:x?}");
    }

    #[test]
    fn a_lane_past_2_to_the_13_texels_is_the_callers_samplers() {
        // u = 5000.25 - 4999.95t of a wrapped 2x2 image of 10s: thread 0 at texel 10000.5,
        // whose fraction is the hardware's rounding, takes the sampler's (`Asking`: u);
        // thread 1 is the model's, the sampler's not within 2^-7 of 10 of it.
        let mut b = ramp(1, -4999.95, 5000.25);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[10.0; 4]]);
        run_asking(&b, 2, &sharps(&d, &sampler(true, 0)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((0..2).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect::<Vec<_>>(), [5000.25, 10.0]);
    }

    #[test]
    fn a_pcf_reference_the_model_cannot_decide_is_the_callers_samplers() {
        // References -2 and 0.25 less (func 1) than a 16_UNORM texel of 0.5, at u = 0.3 +
        // 0.3t (`Asking`'s answer): -2, whose clamping is not said, the sampler's; 0.25 the
        // model's 1, the sampler's not within 2^-7 of it.
        let mut b = ramp(1, 2.25, -2.0);
        b.extend(ramp(2, 0.3, 0.3));
        b.extend(ramp(3, 0.0, 0.5));
        b.extend(sample("image_sample_c_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = image(0x70_0000, 7, 9, 1, 1);
        mem.mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![vec![0x00, 0x80]]);
        let s = SamplerDescriptor { depth_compare_func: 1, ..sampler(false, 2) };
        run_asking(&b, 2, &sharps(&d, &s), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        assert!(asked.compare && asked.lanes.iter().map(|l| l.reference).eq([-2.0, 0.25]), "{asked:?}");
        assert_eq!((0..2).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect::<Vec<_>>(), [0.3, 1.0]);
    }

    #[test]
    fn a_gathers_lane_on_a_rounding_edge_is_the_callers_samplers() {
        // u = 0.25 + 0.15t of a 2x2 image of 10s: thread 0 at the edge between texel
        // columns, which the model cannot decide, takes the sampler's whole (`Asking`: u,
        // then 0s); thread 1 is the model's, the sampler's not within 2^-7 of 10 of it.
        let mut b = ramp(1, 0.15, 0.25);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_gather4_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[10.0; 4]]);
        run_asking(&b, 2, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        assert!(asked.gather == Some(0) && asked.lanes.iter().all(|l| l.dx == [0.0; 3] && l.dy == [0.0; 3]), "{asked:?}");
        let got = |t: u32| (0..4).map(|slot| f32::from_bits(out(&mem.mem, slot, t))).collect::<Vec<_>>();
        assert_eq!((got(0), got(1)), (vec![0.25, 0.0, 0.0, 0.0], vec![10.0; 4]));
    }

    #[test]
    fn volume_level_zero_is_distinct_from_zero_gradients() {
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let volume = ImageDescriptor { depth: 1, ..image(0x50_0000, 22, 10, 1, 1) };
        let volume = floats(&mut mem.mem, volume, &[&[1.0, 3.0]]);
        let mut b = mov(1, 0.5f32.to_bits()).to_vec();
        b.extend(mov(2, 0.5f32.to_bits()));
        b.extend(mov(3, 0.25f32.to_bits()));
        b.extend(sample("image_sample_lz", 4, 1, 1, 2));
        run_asking(&b, 4, &sharps(&volume, &sampler(true, 2)), &mut mem).unwrap();
        assert!(mem.asked[0].explicit_level);
    }

    #[test]
    fn a_sample_outside_the_ideal_filter_must_match_the_fixed_prediction() {
        // Asking returns u. Both lanes have the same discrete footprint
        // (6, 12, 36, 82 in row order and 120 for mip 1), yielding 0.593.
        // Only the first answer matches. The other retains its ideal sum.
        let mut b = ramp(1, 0.0001, 0.593);
        b.extend(ramp(2, 0.0, 0.684));
        b.extend(ramp(3, 0.0, 0.467));
        b.extend(sample("image_sample_l", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let mut d = image(0x90_0000, 22, 9, 2, 2);
        d.max_mip = 1;
        d.last_level = 1;
        let d = floats(&mut mem.mem, d, &[&[1.0, -1.0, -1.0, 1.0], &[0.9317333]]);
        let filter = SamplerDescriptor { mip_filter: 2, max_lod: 256, ..sampler(true, 2) };
        run_asking(&b, 2, &sharps(&d, &filter), &mut mem).unwrap();
        assert_eq!(f32::from_bits(out(&mem.mem, 0, 0)), 0.593);
        let ideal = (1.0 - 0.467) * (4.0 * 0.5931 - 2.0) * (4.0 * 0.684 - 2.0) + 0.467 * 0.9317333;
        assert!((f32::from_bits(out(&mem.mem, 0, 1)) - ideal).abs() < 1e-6);
    }

    #[test]
    fn explicit_level_samples_pass_each_lanes_mip_without_changing_the_sampler() {
        // A constant texture lets the independent model check every level.
        let mut b = ramp(1, -0.25, 0.5 + 1.0 / 512.0);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(ramp(3, 0.25, 1.0));
        b.extend(sample("image_sample_l", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 4), &[&[0.5; 8]]);
        let filter = SamplerDescriptor { xy_min_filter: 3, xy_mag_filter: 3, max_aniso_ratio: 2, mip_filter: 2, ..sampler(true, 2) };
        run_asking(&b, 4, &sharps(&d, &filter), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let [asked] = &mem.asked[..] else { panic!("{:?}", mem.asked) };
        assert!(asked.explicit_level);
        assert_eq!(asked.sampler, filter);
        assert!(asked.lanes.iter().map(|l| l.level).eq([1.0, 1.25, 1.5, 1.75]));
        assert!(asked.lanes.iter().all(|l| l.at[1..] == [0.3, 0.0] && l.dx == [0.0; 3] && l.dy == [0.0; 3]), "{asked:?}");
        let got: Vec<f32> = (0..4).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect();
        assert_eq!(got, [0.5 + 1.0 / 512.0, 0.5, 0.5, 0.5]);
    }

    #[test]
    fn a_level_zero_sample_of_large_float_texels_is_the_callers_sampler_within_2_to_the_minus_7_of_them() {
        // u = 64.25 - t (the answer `Asking` gives in x) of a 2x2 image of 64s: within 2^-7 of
        // 64 times the model's 64 for thread 0 alone, not within 2^-7 of it.
        let mut b = ramp(1, -1.0, 64.25);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[64.0; 4]]);
        run_asking(&b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got: Vec<f32> = (0..4).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect();
        assert_eq!(got, [64.25, 64.0, 64.0, 64.0]);
    }

    #[test]
    fn a_level_zero_sample_at_a_coordinate_not_finite_is_the_callers_samplers() {
        // u = 1 / (t - 2) + 0.25: infinite for thread 2 alone, which takes the answer `Asking`
        // gives (its x); the others the model's 0.5 of a 2x2 image of 0.5s. With no sampler
        // to ask, refused.
        let mut b = ramp(1, 1.0, -2.0);
        b.extend([vop1("v_rcp_f32", 1, v(1)), vop2("v_add_f32", 1, LIT, 1), 0.25f32.to_bits()]);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[0.5; 4]]);
        run_asking(&b, 4, &sharps(&d, &sampler(true, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got: Vec<f32> = (0..4).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect();
        assert_eq!(got, [0.5, 0.5, f32::INFINITY, 0.5]);
        let mut none = Ranges::default();
        none.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut none, image(0x90_0000, 22, 9, 2, 2), &[&[0.5; 4]]);
        match run_asking(&b, 4, &sharps(&d, &sampler(true, 2)), &mut none) {
            Err(Error::Unsupported { what, .. }) => assert!(what.contains("at inf"), "{what}"),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_point_sample_within_2_to_the_minus_8_of_a_rounding_edge_is_the_callers_samplers() {
        // u = t / 4 + 2^-11 of a 2x2 image (texels 1, 2 in row 0): texel space t / 2 + 2^-10, within
        // 2^-8 of edge 1 for thread 2 alone, which takes the answer `Asking` gives (its u); the
        // others the model's texels (thread 0 at the clamped edge 0, where either side is texel 0).
        let mut b = ramp(1, 0.25, 1.0 / 2048.0);
        b.extend(ramp(2, 0.0, 0.3));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let mut mem = Asking { mem: Ranges::default(), asked: Vec::new(), nudge: 0 };
        mem.mem.map(0x10000, vec![0; 16 << 10]);
        let d = floats(&mut mem.mem, image(0x90_0000, 22, 9, 2, 2), &[&[1.0, 2.0, 3.0, 4.0]]);
        run_asking(&b, 4, &sharps(&d, &sampler(false, 2)), &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let got: Vec<f32> = (0..4).map(|t| f32::from_bits(out(&mem.mem, 0, t))).collect();
        assert_eq!(got, [1.0, 1.0, 0.5 + 1.0 / 2048.0, 2.0]);
    }

    #[test]
    fn a_tap_alone_gives_a_texel_not_finite_and_a_blend_of_one_is_refused() {
        // Row 0 of a 2x2 image inf, NaN: point samples at u 0.25 and 0.75 take one each; a
        // bilinear one at u 0.5 blends the two.
        let mut mem = Ranges::default();
        let d = floats(&mut mem, image(0x90_0000, 22, 9, 2, 2), &[&[f32::INFINITY, f32::NAN, 1.0, 2.0]]);
        let mut b = ramp(1, 0.5, 0.25);
        b.extend(ramp(2, 0.0, 0.25));
        b.extend(sample("image_sample_lz", 4, 1, 1, 1));
        let got = &run(&b, 2, &d, &sampler(false, 2), &[4], &mut mem)[0];
        assert!(got[0] == f32::INFINITY && got[1].is_nan(), "{got:?}");
        let half = [&mov(1, 0.5f32.to_bits())[..], &mov(2, 0.25f32.to_bits()), &sample("image_sample_lz", 4, 1, 1, 1)].concat();
        assert!(refused(&half, &sharps(&d, &sampler(true, 2)), &mut mem).contains("texel of inf"));
    }

    /// Taps past the edge under clamp to border take the color of its type
    /// (0 transparent black, 1 opaque black, 2 white), in every channel.
    #[test]
    fn border_texels_are_the_color_of_the_border_type() {
        let mut mem = Ranges::default();
        // 2x2 32_32_32_32_FLOAT of 5s, sampled left of it: every tap the border.
        let rgba = floats(&mut mem, image(0xB0_0000, 77, 9, 2, 2), &[&[5.0; 16]]);
        let mut b = mov(1, (-0.3f32).to_bits()).to_vec();
        b.extend(mov(2, 0.3f32.to_bits()));
        b.extend(sample("image_sample_lz", 4, 1, 0xF, 1));
        let mut of_type = |t: u8, bc_swizzle: u8| -> Vec<f32> {
            let s = SamplerDescriptor { border_color_type: t, ..sampler(true, 6) };
            run(&b, 1, &ImageDescriptor { bc_swizzle, ..rgba }, &s, &[4, 5, 6, 7], &mut mem).concat()
        };
        assert_eq!(of_type(0, 0), [0.0; 4]);
        assert_eq!(of_type(0, 3), [0.0; 4]);
        assert_eq!(of_type(1, 0), [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(of_type(2, 5), [1.0; 4]);
    }

    #[test]
    fn sampling_not_pinned_down_is_refused() {
        let mut mem = Ranges::default();
        let d = floats(&mut mem, image(0x90_0000, 22, 9, 2, 2), &[&[0.0; 4]]);
        let mut b = mov(1, 0.3f32.to_bits()).to_vec();
        b.extend(mov(2, 0.3f32.to_bits()));
        let lz = |b: &[u32], flags: u64, dmask: u32| [b, &mimg_s("image_sample_lz", 4, 1, dmask, 1, flags, 12)[..]].concat();
        let s = sampler(true, 2);
        let with = |s: SamplerDescriptor| sharps(&d, &s);
        // 2x2 32_32_32_32_FLOAT, sampled left of the image.
        let rgba = floats(&mut mem, image(0xA0_0000, 77, 9, 2, 2), &[&[0.0; 16]]);
        let mut left = mov(1, (-0.3f32).to_bits()).to_vec();
        left.extend(mov(2, 0.3f32.to_bits()));
        let bordered = |t: u8| SamplerDescriptor { clamp_x: 6, border_color_type: t, ..s };
        let cases: [(Vec<u32>, Vec<u32>, &str); 10] = [
            (lz(&b, 0, 1), with(SamplerDescriptor { max_aniso_ratio: 1, ..s }), "anisotropic"),
            (lz(&b, 0, 1), with(SamplerDescriptor { xy_mag_filter: 0, ..s }), "different min and mag"),
            (lz(&b, 0, 1), with(SamplerDescriptor { lod_bias: 1, ..s }), "LOD bias"),
            (lz(&b, 0, 1), with(SamplerDescriptor { filter_mode: 2, ..s }), "min or max"),
            (lz(&b, 0, 1), with(SamplerDescriptor { clamp_x: 4, ..s }), "address mode 4"),
            (lz(&b, UNRM, 1), with(s), "unnormalized"),
            (lz(&b, 0, 1), sharps(&image(0x90_0000, 20, 9, 2, 2), &s), "a format not filtered"),
            // Opaque black in another order, and the border color table.
            (lz(&left, 0, 8), sharps(&ImageDescriptor { bc_swizzle: 3, ..rgba }, &bordered(1)), "border color type 1 (bc_swizzle 3)"),
            (lz(&left, 0, 8), sharps(&rgba, &bordered(3)), "border color type 3"),
            (lz(&b, 0, 1), [with(s)[..11].to_vec(), vec![1 << 12]].concat(), "S# with dword 3"),
        ];
        for (body, user, want) in cases {
            let got = refused(&body, &user, &mut mem);
            assert!(got.contains(want), "{got} (want {want})");
        }
    }
}
