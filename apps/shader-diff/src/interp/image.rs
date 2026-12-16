//! Images (MIMG) in the reference interpreter: the T# ([`ImageDescriptor`]),
//! image memory as the world gives it (texels through
//! [`Memory::texel`](super::Memory::texel): tiling is `d3d12x`'s business,
//! not the translator's) and the instructions that load, store and query.
//!
//! Semantics come from AMD's "RDNA 2" Instruction Set Architecture reference
//! (November 2020), by section, unless said otherwise; where it is silent,
//! from AMD's own driver (PAL, `src/core/hw/gfxip/gfx9`: the gfx10 T# fields
//! of `chip/gfx10_sq_ko_reg.h`, how `gfx9Device.cpp` fills them for a view).
//! What neither pins down is [`Error::Unsupported`](super::Error).
//!
//! - The T#: ISA 8.2.6 Table 45 (bit positions as PAL's `sq_img_rsrc_t`
//!   gives them for gfx10). Every bit is a field of [`ImageDescriptor`] or
//!   must be 0 (DCC, PRT and counter fields are refused); `TYPE` must be
//!   1D, 2D, 3D, cube, 1D array or 2D array (no MSAA, no buffer) and match
//!   the instruction's `DIM` (13.7.1: "set to bits ... of the resource type
//!   field"); block-compressed formats are refused. A 128-bit T# (`R128`)
//!   is words 0-3 with the rest 0, for 1D and 2D only (Table 45).
//! - Address VGPRs (8.2.3 Table 42): unsigned integers, x, then y, then the
//!   slice, z or face id (cube: `slice * 6 + face`), then for `_mip` the mip
//!   level; `image_get_resinfo` takes the mip level only. With `A16` (Table
//!   41, 13.7.1) each is 16 bits, two to a VGPR, low half first. NSA (8.2.2):
//!   a VGPR per address dword.
//! - Levels and slices are those of the resource view (8.2.6: `BASE_LEVEL`
//!   is the largest level "in the resource view", `BASE_ARRAY` its first
//!   slice; 12.16: `IMAGE_LOAD` reads "the largest miplevel in resource
//!   view", `IMAGE_LOAD_MIP` "user-specified miplevel in resource view"):
//!   level `BASE_LEVEL + mip`, in the view up to `LAST_LEVEL`; slice
//!   `BASE_ARRAY + slice`, in the view up to `DEPTH` (an array's last slice,
//!   a cube's last face: PAL). A level's size is that of mip 0 (`WIDTH`,
//!   `HEIGHT`) halved per level, at least 1. A 3D image in SRV mode
//!   (`ARRAY_PITCH` bit 0 clear) has `DEPTH + 1` slices at mip 0, halved per
//!   level, and ignores `BASE_ARRAY`; in UAV mode (bit 0 set) its z is
//!   `BASE_ARRAY + z`, in the view up to `DEPTH` (Table 45). A 1D or 2D
//!   T#'s `DEPTH` is a row pitch (PAL), nothing to texels; its `BASE_ARRAY`
//!   must be 0. A T# with `MIN_LOD` set is refused here (whether it bounds
//!   the levels a load reaches is not said).
//! - Out of the view (any coordinate, the level): a load returns a zero
//!   texel, converted and swizzled as any other (zeros, as Direct3D, whose
//!   bounds the console's driver relies on the hardware for, and Vulkan's
//!   `robustImageAccess`, which AMD's drivers support, both require); a
//!   component `DST_SEL` makes 1 is refused there (whether it gives 1, as
//!   for buffers, ISA 8.1.5, or 0 is not said). A store out of the view
//!   writes nothing.
//! - Loads (8.2 intro, 8.2.5): the texel converted per the T# format and
//!   expanded to x, y, z, w, then `DST_SEL` (0 zero, 1 one, 4..7 the format's
//!   x..w; selecting a channel the format lacks is refused: "zero or one" is
//!   not said), then `DMASK` picks the components returned to consecutive
//!   VGPRs. Conversions as for typed buffers ([`Format`]); the image-only
//!   formats `8_SRGB`, `8_8_SRGB`, `8_8_8_8_SRGB` (unorm, then x, y, z from
//!   sRGB to linear with the exact sRGB curve: the hardware's degamma may
//!   round differently, so compare these with a tolerance), `5_9_9_9_FLOAT`
//!   (shared exponent), `5_6_5`, `1_5_5_5`, `5_5_5_1`, `4_4_4_4`, `4_4`
//!   unorm (channels from the least significant bits up, as AMD names them
//!   from the most significant: `1_5_5_5` is x5 y5 z5 w1). Other image-only
//!   formats (`6E4`, 1-bit, depth/stencil, `32_FLOAT_CLAMP`, subsampled) are
//!   refused.
//! - Stores (8.2.5): `DMASK`'s components from consecutive VGPRs, the
//!   others 0, the format's channels converted from them (srgb and shared
//!   exponent formats are refused). Whether `DST_SEL` swizzles stores is not
//!   said, so a T# whose `DST_SEL` is not x, y, z, w on the format's channels
//!   is refused for them.
//! - `D16` (Table 41, 8.2.5): each component 16 bits, two to a VGPR, low
//!   half first. What a load of an odd number of components leaves in the
//!   last VGPR's high half is not said: it is kept, or zeroed in the
//!   reference's run that tells what hangs on it ([`super::halved`]). D16
//!   stores whose `DMASK` is not 1, 3, 7 or 15: 13.7.1 says only
//!   the bit count matters, Table 41 that the positions do.
//! - `image_get_resinfo` (12.16): VGPRs 0-3 are width, height, depth and
//!   the level count, `DMASK` picking. Modelled: the width, and the height
//!   of 2D, 3D, cube and 2D-array images, at level `BASE_LEVEL + mip` (in
//!   the view: otherwise refused). The depth and the level count are
//!   refused (what they count for arrays, cubes and views is not said).
//! - `TFE`, `LWE`, `UNRM` clear on a load or store (13.7.1: must be set),
//!   `DMASK` 0, packed (`_pck`) and MSAA forms are refused; atomics but
//!   those of 32 bits on one 32-bit integer channel too.

use super::{Fault, Fields, Format, Machine, Mem, Num, Operand, R, Ranges, Stop, Wave, dst_select, f16_from_f64, unsupported};

/// The fields of a GFX10 image resource (T#), ISA 8.2.6 Table 45 at the
/// bit positions of PAL's gfx10 `sq_img_rsrc_t`:
///
/// ```text
/// dword 0  base_address[31:0]   (address bits 39:8)
/// dword 1  base_address[39:32] 7:0, min_lod 19:8, format 28:20, width-1 [1:0] 31:30
/// dword 2  width-1 [15:2] 13:0, height-1 29:14, resource_level 31 (1)
/// dword 3  dst_sel_x 2:0, _y 5:3, _z 8:6, _w 11:9, base_level 15:12,
///          last_level 19:16, sw_mode 24:20, bc_swizzle 27:25, type 31:28
/// dword 4  depth 15:0, base_array 31:16
/// dword 5  array_pitch 3:0, max_mip 7:4, min_lod_warn 19:8, perf_mod 22:20,
///          corner_samples 23, big_page 31
/// dword 6  llc_noalloc 9:8 (the rest: counters, DCC, metadata address)
/// dword 7  (metadata address)
/// ```
///
/// Bits that are no field here (reserved, PRT, DCC and its metadata) must
/// be 0: [`decode_image_descriptor`] refuses them, and the resource level
/// (1) is no field either.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImageDescriptor {
    /// The image's byte address, a multiple of 256 (48 bits): the key the
    /// world knows the image by ([`Memory::texel`](super::Memory::texel)); never read as memory.
    pub base: u64,
    /// `MIN_LOD`, u4.8 (12 bits).
    pub min_lod: u16,
    /// The 9-bit `FORMAT` (`IMG_FMT_*`, ISA Table 47: 1..=77 as the buffer
    /// formats, 128.. image-only).
    pub format: u16,
    /// Texels of mip 0 of the resource (1..=16384).
    pub width: u32,
    pub height: u32,
    /// Per component x, y, z, w: 0 zero, 1 one, 4..=7 the format's x..w.
    pub dst_sel: [u8; 4],
    /// The view's largest and smallest levels.
    pub base_level: u8,
    pub last_level: u8,
    /// The tiling mode: how `d3d12x` lays texels out; nothing to texels.
    pub sw_mode: u8,
    /// Border color channel order (3 bits).
    pub bc_swizzle: u8,
    /// `TYPE`: 8 1D, 9 2D, 10 3D, 11 cube, 12 1D array, 13 2D array,
    /// 14 2D MSAA, 15 2D MSAA array.
    pub ty: u8,
    /// `DEPTH` as stored: depth - 1 of mip 0 for 3D (SRV mode) or the view's
    /// last z (UAV mode), the view's last slice for arrays, the last face for
    /// cubes, a row pitch - 1 (or 0) for 1D and 2D.
    pub depth: u16,
    /// The view's first slice (3D in UAV mode: first z).
    pub base_array: u16,
    /// 4 bits; for 3D, bit 0 set is UAV mode.
    pub array_pitch: u8,
    /// Levels of the resource - 1.
    pub max_mip: u8,
    pub min_lod_warn: u16,
    pub perf_mod: u8,
    pub corner_samples: bool,
    /// Cache allocation hints.
    pub llc_noalloc: u8,
    pub big_page: bool,
}

/// `d` in the hardware layout (resource level 1). The base's low 8 bits are
/// dropped; width and height are stored minus 1.
pub fn encode_image_descriptor(d: &ImageDescriptor) -> [u32; 8] {
    let field = d.base >> 8 & 0xFF_FFFF_FFFF;
    let width = d.width.wrapping_sub(1) & 0xFFFF;
    let height = d.height.wrapping_sub(1) & 0xFFFF;
    let sel = d.dst_sel.map(|s| u32::from(s & 7));
    [
        field as u32,
        (field >> 32) as u32 | u32::from(d.min_lod & 0xFFF) << 8 | u32::from(d.format & 0x1FF) << 20 | (width & 3) << 30,
        width >> 2 | height << 14 | 1 << 31,
        sel[0]
            | sel[1] << 3
            | sel[2] << 6
            | sel[3] << 9
            | u32::from(d.base_level & 0xF) << 12
            | u32::from(d.last_level & 0xF) << 16
            | u32::from(d.sw_mode & 0x1F) << 20
            | u32::from(d.bc_swizzle & 7) << 25
            | u32::from(d.ty & 0xF) << 28,
        u32::from(d.depth) | u32::from(d.base_array) << 16,
        u32::from(d.array_pitch & 0xF)
            | u32::from(d.max_mip & 0xF) << 4
            | u32::from(d.min_lod_warn & 0xFFF) << 8
            | u32::from(d.perf_mod & 7) << 20
            | u32::from(d.corner_samples) << 23
            | u32::from(d.big_page) << 31,
        u32::from(d.llc_noalloc & 3) << 8,
        0,
    ]
}

/// The fields of the T# `w`, or why the interpreter does not model it: a
/// bit set outside the fields, the resource level 0, a buffer, reserved or
/// MSAA type, a block-compressed format, a size past 16384.
pub fn decode_image_descriptor(w: [u32; 8]) -> Result<ImageDescriptor, String> {
    let sel = |at: u32| (w[3] >> at & 7) as u8;
    let d = ImageDescriptor {
        base: (u64::from(w[0]) | u64::from(w[1] & 0xFF) << 32) << 8,
        min_lod: (w[1] >> 8 & 0xFFF) as u16,
        format: (w[1] >> 20 & 0x1FF) as u16,
        width: (w[1] >> 30 | (w[2] & 0x3FFF) << 2) + 1,
        height: (w[2] >> 14 & 0xFFFF) + 1,
        dst_sel: [sel(0), sel(3), sel(6), sel(9)],
        base_level: (w[3] >> 12 & 0xF) as u8,
        last_level: (w[3] >> 16 & 0xF) as u8,
        sw_mode: (w[3] >> 20 & 0x1F) as u8,
        bc_swizzle: (w[3] >> 25 & 7) as u8,
        ty: (w[3] >> 28) as u8,
        depth: w[4] as u16,
        base_array: (w[4] >> 16) as u16,
        array_pitch: (w[5] & 0xF) as u8,
        max_mip: (w[5] >> 4 & 0xF) as u8,
        min_lod_warn: (w[5] >> 8 & 0xFFF) as u16,
        perf_mod: (w[5] >> 20 & 7) as u8,
        corner_samples: w[5] >> 23 & 1 != 0,
        llc_noalloc: (w[6] >> 8 & 3) as u8,
        big_page: w[5] >> 31 != 0,
    };
    let again = encode_image_descriptor(&d);
    if let Some(k) = (0..8).find(|&k| again[k] != w[k]) {
        let bits = again[k] ^ w[k];
        return Err(if k == 2 && bits >> 31 != 0 {
            "a T# of resource level 0".to_owned()
        } else {
            format!("a T# with dword {k} bits {bits:#010x} set (not modelled)")
        });
    }
    match d.ty {
        8..=13 => {}
        14 | 15 => return Err(format!("an MSAA T# (type {})", d.ty)),
        t => return Err(format!("a T# of type {t}")),
    }
    if (169..=182).contains(&d.format) {
        return Err(format!("a block-compressed T# format ({})", d.format));
    }
    if d.width > 16384 || d.height > 16384 {
        return Err(format!("a T# of {}x{} texels", d.width, d.height));
    }
    Ok(d)
}

/// How the world's CPU copy of an image ([`Ranges::map_image`]) holds it:
/// per mip level, texels row-major and linear, slices (or 3D depth)
/// outermost: texel (x, y, z) of a level at byte `((z * h + y) * w + x) *
/// element`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageLayout {
    /// Texels of mip 0.
    pub width: u32,
    pub height: u32,
    /// Slices (cube faces), or the depth of mip 0 of a 3D image.
    pub depth: u32,
    /// A 3D image: its depth halves per level.
    pub volume: bool,
    /// Bytes per texel.
    pub element: u32,
}

impl ImageLayout {
    /// The whole resource as `d` describes it: its slices up to `DEPTH` (for
    /// 3D, `DEPTH + 1` deep at mip 0: SRV mode), its format's texel size.
    pub fn of(d: &ImageDescriptor) -> Result<Self, String> {
        let element = match image_format(d.format) {
            Ok(f) => f.bytes() as u32,
            Err(Stop::Unsupported(what) | Stop::Undecided(what)) => return Err(what),
            Err(Stop::Fault(f)) => return Err(format!("{f:?}")),
        };
        let (height, depth) = match d.ty {
            8 => (1, 1),
            9 => (d.height, 1),
            12 => (1, u32::from(d.depth) + 1),
            _ => (d.height, u32::from(d.depth) + 1),
        };
        Ok(ImageLayout { width: d.width, height, depth, volume: d.ty == 10, element })
    }

    /// Texels of level `mip`: width, height, depth (or slices).
    pub fn level(&self, mip: u32) -> (u32, u32, u32) {
        let half = |x: u32| x.checked_shr(mip).unwrap_or(0).max(1);
        (half(self.width), half(self.height), if self.volume { half(self.depth) } else { self.depth })
    }

    /// Bytes of level `mip`.
    pub fn level_bytes(&self, mip: u32) -> usize {
        let (w, h, d) = self.level(mip);
        w as usize * h as usize * d as usize * self.element as usize
    }

    /// Where texel `at` (x, y, z) of level `mip` begins in that level's
    /// bytes, or `None` past the level.
    pub fn texel_offset(&self, mip: u32, at: [u32; 3]) -> Option<usize> {
        let (w, h, d) = self.level(mip);
        let [x, y, z] = at;
        (x < w && y < h && z < d).then(|| ((z as usize * h as usize + y as usize) * w as usize + x as usize) * self.element as usize)
    }
}

/// An image of [`Ranges`]: its layout and its levels' bytes.
#[derive(Debug, Clone)]
pub(super) struct CpuImage {
    layout: ImageLayout,
    mips: Vec<Vec<u8>>,
}

impl Ranges {
    /// Maps an image at T# base `base`: `mips[m]` level `m`, as `layout`
    /// says, each exactly [`ImageLayout::level_bytes`] long.
    pub fn map_image(&mut self, base: u64, layout: ImageLayout, mips: Vec<Vec<u8>>) {
        for (m, bytes) in mips.iter().enumerate() {
            assert_eq!(bytes.len(), layout.level_bytes(m as u32), "level {m} of the image at {base:#x}");
        }
        self.images.insert(base, CpuImage { layout, mips });
    }

    /// Level `mip` of the image at `base`.
    pub fn image_bytes(&self, base: u64, mip: u32) -> Option<&[u8]> {
        self.images.get(&base)?.mips.get(mip as usize).map(Vec::as_slice)
    }

    fn texel_at(&mut self, base: u64, mip: u32, at: [u32; 3], len: usize, write: bool) -> Result<&mut [u8], Fault> {
        let fault = Fault { addr: base, len, write };
        let image = self.images.get_mut(&base).ok_or(fault)?;
        let k = image.layout.texel_offset(mip, at).filter(|_| len == image.layout.element as usize).ok_or(fault)?;
        image.mips.get_mut(mip as usize).and_then(|m| m.get_mut(k..k + len)).ok_or(fault)
    }

    pub(super) fn image_read(&mut self, base: u64, mip: u32, at: [u32; 3], out: &mut [u8]) -> Result<(), Fault> {
        let src = self.texel_at(base, mip, at, out.len(), false)?;
        out.copy_from_slice(src);
        Ok(())
    }

    pub(super) fn image_write(&mut self, base: u64, mip: u32, at: [u32; 3], data: &[u8]) -> Result<(), Fault> {
        let dst = self.texel_at(base, mip, at, data.len(), true)?;
        dst.copy_from_slice(data);
        Ok(())
    }
}

/// How a texel's bits convert: the buffer formats, sRGB-encoded unorm, or
/// the shared-exponent float.
pub(super) struct ImageFormat {
    pub(super) f: Format,
    pub(super) srgb: bool,
    pub(super) shared_exponent: bool,
}

impl ImageFormat {
    pub(super) fn bytes(&self) -> usize {
        if self.shared_exponent { 4 } else { self.f.bytes() }
    }

    pub(super) fn channels(&self) -> usize {
        self.f.widths.len()
    }

    pub(super) fn integer(&self) -> bool {
        matches!(self.f.num, Num::Uint | Num::Sint)
    }

    /// Channel `c` of `element` as a register value: 32 bits, or 16 (`d16`).
    pub(super) fn load(&self, element: u128, c: usize, d16: bool, name: &str) -> R<u32> {
        let float = |x: f64| float_register(x, d16);
        if self.shared_exponent {
            let e = (element >> 27) as i32 & 0x1F;
            let m = (element >> (9 * c)) as u32 & 0x1FF;
            // m * 2^(e - 15 - 9), exact in f64.
            return Ok(float(f64::from(m) * super::pow2(e - 24)));
        }
        if self.srgb && c < 3 {
            let u = self.f.channel(element, c) as f64 / 255.0;
            return Ok(float(srgb_to_linear(u)));
        }
        self.f.load(element, c, d16, name, f16_from_f64)
    }
}

/// `x` as a register value: an f32, or (`d16`) an f16 to nearest even in every run ([`super::narrows`]).
pub(super) fn float_register(x: f64, d16: bool) -> u32 {
    if d16 { u32::from(f16_from_f64(x)) } else { (x as f32).to_bits() }
}

/// The sRGB curve's inverse (IEC 61966-2-1), exactly.
pub(super) fn srgb_to_linear(u: f64) -> f64 {
    if u <= 0.04045 { u / 12.92 } else { ((u + 0.055) / 1.055).powf(2.4) }
}

/// The format of T# `FORMAT` `code`, if modelled.
pub(super) fn image_format(code: u16) -> R<ImageFormat> {
    let plain = |f: Format| ImageFormat { f, srgb: false, shared_exponent: false };
    let unorm = |widths: &[u32]| Format { widths: widths.to_vec(), num: Num::Unorm };
    Ok(match code {
        1..=77 => plain(Format::of(code as u8)?),
        128..=130 => {
            let widths: &[u32] = [&[8][..], &[8, 8], &[8, 8, 8, 8]][usize::from(code - 128)];
            ImageFormat { f: unorm(widths), srgb: true, shared_exponent: false }
        }
        132 => ImageFormat { f: Format { widths: vec![9, 9, 9], num: Num::Float }, srgb: false, shared_exponent: true },
        133 => plain(unorm(&[5, 6, 5])),
        134 => plain(unorm(&[5, 5, 5, 1])),
        135 => plain(unorm(&[1, 5, 5, 5])),
        136 => plain(unorm(&[4, 4, 4, 4])),
        137 => plain(unorm(&[4, 4])),
        _ => return unsupported(format!("image format {code}")),
    })
}

/// Address component `k` of a lane: VGPR `regs[k]`, or (`a16`) a half of
/// `regs[k / 2]`, low half first (13.7.1).
pub(super) fn address(w: &Wave, regs: &[usize], lane: usize, a16: bool, k: usize) -> u32 {
    if a16 { w.vgpr(regs[k / 2], lane) >> (16 * (k % 2)) & 0xFFFF } else { w.vgpr(regs[k], lane) }
}

/// The VGPRs of an image instruction's address dwords, in order.
fn address_vgprs(addr: &[Operand]) -> R<Vec<usize>> {
    let mut out = Vec::new();
    for a in addr {
        match *a {
            Operand::Vector { reg, dwords } => out.extend((0..usize::from(dwords)).map(|k| usize::from(reg) + k)),
            _ => return unsupported(format!("{a:?} as an image address")),
        }
    }
    Ok(out)
}

/// The resource level of level `mip` of `d`'s view, or `None` past it.
pub(super) fn view_level(d: &ImageDescriptor, mip: u32) -> R<Option<u32>> {
    if d.base_level > d.last_level {
        return unsupported(format!("a T# whose base level {} is past its last {}", d.base_level, d.last_level));
    }
    let level = u64::from(d.base_level) + u64::from(mip);
    Ok((level <= u64::from(d.last_level)).then_some(level as u32))
}

/// The x, y and z (or slice) of an image of `dim` from its address components.
fn coords(dim: u8, comp: impl Fn(usize) -> u32) -> [u32; 3] {
    match dim {
        0 => [comp(0), 0, 0],
        4 => [comp(0), 0, comp(1)],
        1 => [comp(0), comp(1), 0],
        _ => [comp(0), comp(1), comp(2)],
    }
}

/// What unsigned coordinates `c` (x, y, slice / z / face) at level `mip` of
/// the view reach: the resource level and the texel (the view's first slice
/// added), or `None` out of the view.
fn locate(d: &ImageDescriptor, c: [u32; 3], mip: u32) -> R<Option<(u32, [u32; 3])>> {
    let Some(level) = view_level(d, mip)? else { return Ok(None) };
    let half = |x: u32| (x >> level).max(1);
    let (w, h) = (half(d.width), half(d.height));
    let [x, y, z] = c;
    let slice = || -> Option<u32> {
        let at = u64::from(d.base_array) + u64::from(z);
        (at <= u64::from(d.depth)).then_some(at as u32)
    };
    let at = match d.ty {
        8 => (x < w).then_some([x, 0, 0]),
        9 => (x < w && y < h).then_some([x, y, 0]),
        10 if d.array_pitch & 1 == 0 => (x < w && y < h && z < half(u32::from(d.depth) + 1)).then_some(c),
        12 => slice().filter(|_| x < w).map(|z| [x, 0, z]),
        _ => slice().filter(|_| x < w && y < h).map(|z| [x, y, z]),
    };
    Ok(at.map(|at| (level, at)))
}

impl Machine {
    /// The T# in `rsrc` (`r128`: 4 dwords) as an instruction of dimension
    /// `dim` may use it; `None` for a null one, every dword 0 (what a heap slot
    /// or table entry the world leaves empty holds, the host's a null
    /// descriptor): its `dst_sel`s select 0, so what an instruction returns
    /// through it is 0 ([`Self::null_image`]).
    pub(super) fn view(&self, w: &Wave, name: &str, rsrc: &Operand, r128: bool, dim: u8) -> R<Option<ImageDescriptor>> {
        let mut words = [0u32; 8];
        let t = self.sgprs(w, rsrc)?;
        words[..t.len()].copy_from_slice(&t);
        if words == [0; 8] {
            return Ok(None);
        }
        let d = decode_image_descriptor(words).map_err(|e| Stop::Unsupported(format!("{name} through {e}")))?;
        let arrayed = matches!(d.ty, 11..=13) || (d.ty == 10 && d.array_pitch & 1 == 1);
        let why = if r128 && d.ty > 9 {
            "a 128-bit T# of"
        } else if d.ty != 8 + dim {
            "dim not its"
        } else if d.min_lod != 0 {
            "min_lod set,"
        } else if d.array_pitch & !u8::from(d.ty == 10) != 0 || (!arrayed && d.ty != 10 && d.base_array != 0) {
            "array pitch or base array set,"
        } else {
            return Ok(Some(d));
        };
        unsupported(format!("{name} dim {dim} through a T# ({why} type {})", d.ty))
    }

    /// An instruction through a null T# ([`Self::view`]): each lane on gets 0 in the `n`
    /// components it returns (none of a store).
    pub(super) fn null_image(&self, w: &mut Wave, vdata: usize, n: usize, d16: bool) -> R<()> {
        let exec = w.exec(self.lanes);
        for lane in (0..self.lanes).filter(|lane| exec >> lane & 1 == 1) {
            self.image_write(w, vdata, lane, &vec![0; n], d16);
        }
        Ok(())
    }

    /// The address VGPRs, the first data VGPR and the address components
    /// (`body[dim]`, after `extra` 32-bit dwords) of an image instruction,
    /// refusing TFE, LWE, MSAA and `DMASK` 0.
    pub(super) fn operands(&self, name: &str, f: &Fields, extra: usize, body: [usize; 6]) -> R<(Vec<usize>, usize, usize)> {
        let Fields::Image { data, addr, dmask, dim, a16, tfe, lwe, .. } = f else { unreachable!() };
        if *tfe || *lwe {
            return unsupported(format!("{name} with {}", if *tfe { "tfe" } else { "lwe" }));
        }
        if *dim >= 6 {
            return unsupported(format!("{name} of an MSAA image"));
        }
        if *dmask == 0 {
            return unsupported(format!("{name} with dmask 0"));
        }
        let comps = body[usize::from(*dim)];
        let dwords = extra + if *a16 { comps.div_ceil(2) } else { comps };
        let regs = address_vgprs(addr)?;
        if regs.len() != dwords {
            return unsupported(format!("{name} with {} address dwords (dim {dim} takes {dwords})", regs.len()));
        }
        Ok((regs, Self::vreg(&Some(*data))?.0, comps))
    }

    /// MIMG instructions.
    pub(super) fn image(&self, w: &mut Wave, name: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let pc = w.pc;
        let Fields::Image { rsrc, sampler, dmask, dim, unorm, r128, a16, d16, .. } = f else { unreachable!() };
        if sampler.is_some() {
            return self.sample(w, name, f, mem);
        }
        if let Some(op) = name.strip_prefix("image_atomic_") {
            return self.image_atomic(w, name, op, f, mem);
        }
        if matches!(name, "image_bvh_intersect_ray" | "image_bvh64_intersect_ray") {
            return self.node_test(w, name, f, mem);
        }
        let (load, store, mip, resinfo) = match name {
            "image_load" => (true, false, false, false),
            "image_load_mip" => (true, false, true, false),
            "image_store" => (false, true, false, false),
            "image_store_mip" => (false, true, true, false),
            "image_get_resinfo" => (false, false, false, true),
            _ => return unsupported(name),
        };
        if !*unorm {
            return unsupported(format!("{name} without unorm"));
        }
        let body = if resinfo { [1; 6] } else { [1, 2, 3, 3, 2, 3].map(|c| c + usize::from(mip)) };
        let (regs, vdata, comps) = self.operands(name, f, 0, body)?;
        let n = dmask.count_ones() as usize;
        if *d16 && resinfo {
            return unsupported(format!("{name} d16 of {n} components"));
        }
        if *d16 && store && !matches!(*dmask, 1 | 3 | 7 | 15) {
            return unsupported(format!("{name} d16 with dmask {dmask:#x}"));
        }
        if self.probe {
            return Ok(());
        }
        let Some(d) = self.view(w, name, rsrc, *r128, *dim)? else {
            return self.null_image(w, vdata, if store { 0 } else { n }, *d16);
        };
        let fmt = if resinfo {
            None
        } else {
            let fmt = image_format(d.format).map_err(|e| match e {
                Stop::Unsupported(what) => Stop::Unsupported(format!("{name}: {what}")),
                other => other,
            })?;
            if store && (fmt.srgb || fmt.shared_exponent) {
                return unsupported(format!("{name} to image format {}", d.format));
            }
            if store && (0..fmt.channels()).any(|c| usize::from(d.dst_sel[c]) != 4 + c) {
                return unsupported(format!("{name} through a T# with dst_sel {:?}", d.dst_sel));
            }
            if store && *d16 && fmt.integer() && fmt.f.widths.iter().any(|&b| b > 16) {
                return unsupported(format!("{name} d16 to a {}-bit integer channel", fmt.f.widths[0]));
            }
            Some(fmt)
        };
        let lanes = self.lanes;
        let exec = w.exec(lanes);
        for lane in 0..lanes {
            if exec >> lane & 1 == 0 {
                continue;
            }
            let comp = |k: usize| address(w, &regs, lane, *a16, k);
            let Some(fmt) = &fmt else {
                let values = self.resinfo(name, &d, comp(0), *dmask)?;
                self.typed_write(w, vdata, lane, &values, false, false);
                continue;
            };
            let c = coords(*dim, &comp);
            let at = locate(&d, c, if mip { comp(comps - 1) } else { 0 })?;
            if load && at.is_none() {
                // (The load's bounds check, compares that came out false: x at the load's byte,
                // y the next, out of the image, and its size.)
                let [a, b, y] = if c[0] >= d.width { [c[0], d.width, 0] } else { [c[1], d.height, 1] };
                mem.inner.compared(pc as u32 + y, a, b, false);
            }
            let bytes = fmt.bytes();
            if load {
                let mut buf = [0u8; 16];
                if let Some((level, at)) = at {
                    mem.texel(d.base, level, at, &mut buf[..bytes])?;
                }
                let element = u128::from_le_bytes(buf);
                let inexact = matches!(fmt.f.num, Num::Unorm | Num::Snorm) || fmt.srgb;
                // The translation emits legacyF32ToF16 after the load. On
                // 1D f32 textures AMD can retain this truncation (3002e73f,
                // abd982e6). The normal reference still rounds to nearest.
                let truncate = *dim == 0 && *d16 && name == "image_load" && super::NARROWED.get();
                let channel = |c| {
                    if truncate && matches!(fmt.f.num, Num::Float) && fmt.f.widths[c] == 32 {
                        return fmt.f.load(element, c, true, name, |x| super::f16_round(x, 0.0, true));
                    }
                    fmt.load(element, c, *d16, name).map(|x| if inexact { self.nudged(x, *d16, 0, pc) } else { x })
                };
                let mut out = Vec::with_capacity(4);
                for k in (0..4).filter(|k| dmask >> k & 1 == 1) {
                    let sel = d.dst_sel[k];
                    if sel == 1 && at.is_none() {
                        return unsupported(format!("{name} out of the image with dst_sel 1 (component {k})"));
                    }
                    out.push(dst_select(name, sel, fmt.channels(), fmt.f.one(*d16), channel)?);
                }
                self.image_write(w, vdata, lane, &out, *d16);
                continue;
            }
            // A store: the components DMASK enables from consecutive VGPRs
            // (or halves), the others 0.
            let mut values = [0u32; 4];
            for (next, k) in (0..4).filter(|k| dmask >> k & 1 == 1).enumerate() {
                values[k] = w.component(vdata, lane, next, *d16, false);
            }
            if let Some((level, at)) = at {
                let texel = fmt.f.pack(&values, *d16, name)?.to_le_bytes();
                mem.storing(w, Some(lane));
                mem.store_texel(d.base, level, at, &texel[..bytes])?;
                mem.storing(w, None);
            }
        }
        Ok(())
    }

    /// `image_atomic_*` (12.17) of 32 bits on a texel of one 32-bit integer channel, or (a
    /// `DMASK` of twice the dwords) of 64 on one of two, low dword first, lane by lane as
    /// buffer atomics: the texel becomes [`super::atomic`] of it and the data (cmpswap: the
    /// data, then the value compared), and with GLC the lane gets what it held, 0 out of the
    /// image, where nothing is written.
    fn image_atomic(&self, w: &mut Wave, name: &str, op: &str, f: &Fields, mem: &mut Mem) -> R<()> {
        let Fields::Image { rsrc, dmask, dim, unorm, r128, a16, d16, cache, .. } = f else { unreachable!() };
        let words = if op == "cmpswap" { 2 } else { 1 };
        let wide = u32::from(*dmask) == (1 << (2 * words)) - 1;
        if !*unorm || *d16 || !wide && u32::from(*dmask) != (1 << words) - 1 {
            return unsupported(format!("{name} with dmask {dmask:#x}, d16 {d16} or unorm {unorm}"));
        }
        let n = 1 + usize::from(wide);
        let (regs, vdata, _) = self.operands(name, f, 0, [1, 2, 3, 3, 2, 3])?;
        if self.probe {
            return Ok(());
        }
        let Some(d) = self.view(w, name, rsrc, *r128, *dim)? else {
            return self.null_image(w, vdata, usize::from(cache.glc), false);
        };
        let fmt = image_format(d.format)?;
        if fmt.channels() != n || fmt.bytes() != 4 * n || !fmt.integer() {
            return unsupported(format!("{name} on image format {}", d.format));
        }
        let exec = w.exec(self.lanes);
        for lane in (0..self.lanes).filter(|lane| exec >> lane & 1 == 1) {
            let comp = |k: usize| address(w, &regs, lane, *a16, k);
            let c = coords(*dim, &comp);
            let mut old = [0u8; 8];
            if let Some((level, at)) = locate(&d, c, 0)? {
                // As for buffer atomics, attribute the read and update to
                // the same lane without recording an ordinary store.
                mem.loading(w, Some(lane));
                mem.texel(d.base, level, at, &mut old[..4 * n])?;
                let [data, cmp] = [0, n].map(|k| (0..n).fold(0, |x, j| x | u64::from(w.vgpr(vdata + k + j, lane)) << (32 * j)));
                let new = super::atomic(op, u64::from_le_bytes(old), data, if op == "cmpswap" { cmp } else { 0 }, wide)?;
                mem.store_texel(d.base, level, at, &new.to_le_bytes()[..4 * n])?;
                mem.loading(w, None);
            }
            if cache.glc {
                (0..n).for_each(|j| w.set_vgpr(vdata + j, lane, u32::from_le_bytes(old[4 * j..][..4].try_into().unwrap())));
            }
        }
        Ok(())
    }

    /// `image_get_resinfo` of level `mip` of the view: the components
    /// `dmask` picks of width, height, depth, levels.
    fn resinfo(&self, name: &str, d: &ImageDescriptor, mip: u32, dmask: u8) -> R<Vec<u32>> {
        let Some(level) = view_level(d, mip)? else {
            return unsupported(format!("{name} of level {mip}, past the view"));
        };
        let half = |x: u32| (x >> level).max(1);
        (0..4)
            .filter(|k| dmask >> k & 1 == 1)
            .map(|k| match k {
                0 => Ok(half(d.width)),
                1 if d.ty != 8 && d.ty != 12 => Ok(half(d.height)),
                _ => unsupported(format!("{name} component {k} of a T# of type {}", d.ty)),
            })
            .collect()
    }
}

impl Mem<'_> {
    pub(super) fn texel(&mut self, base: u64, mip: u32, at: [u32; 3], out: &mut [u8]) -> Result<(), Fault> {
        self.inner.texel(base, mip, at[0], at[1], at[2], out)
    }

    pub(super) fn store_texel(&mut self, base: u64, mip: u32, at: [u32; 3], data: &[u8]) -> Result<(), Fault> {
        self.inner.store_texel(base, mip, at[0], at[1], at[2], data)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use shaders::gfx10::Encoding;
    use crate::interp::tests::{LIT, k, op, out, run_as, run_in, store, v, vop1, vop2};
    use crate::interp::{Error, Memory, f16_from_f64};

    pub(crate) const UNRM: u64 = 1 << 12;
    const GLC: u64 = 1 << 13;
    const TFE: u64 = 1 << 16;
    pub(crate) const A16: u64 = 1 << 62;
    pub(crate) const D16: u64 = 1 << 63;

    /// `name v[vdata..], v[vaddr..], s[4:11]` (the T# after the output V#),
    /// `dmask`, `dim`, `flags` (bits of the 64-bit instruction), sampler
    /// `s[ssamp..]`.
    pub(crate) fn mimg_s(name: &str, vdata: u32, vaddr: u32, dmask: u32, dim: u32, flags: u64, ssamp: u32) -> [u32; 2] {
        let o = op(Encoding::Mimg, name);
        let w = u64::from(0xF000_0000 | (o >> 7) & 1 | (o & 0x7F) << 18 | dim << 3 | dmask << 8)
            | u64::from(vaddr | vdata << 8 | 1 << 16 | (ssamp >> 2) << 21) << 32
            | flags;
        [w as u32, (w >> 32) as u32]
    }

    fn mimg(name: &str, vdata: u32, vaddr: u32, dmask: u32, dim: u32, flags: u64) -> [u32; 2] {
        mimg_s(name, vdata, vaddr, dmask, dim, flags, 0)
    }

    /// v1 = thread id & 3 (x), v2 = thread id >> 2 (y).
    pub(crate) fn xy() -> Vec<u32> {
        vec![vop2("v_and_b32", 1, k(3), 0), vop2("v_lshrrev_b32", 2, k(2), 0)]
    }

    pub(crate) fn mov(r: u32, x: u32) -> [u32; 2] {
        [vop1("v_mov_b32", r, LIT), x]
    }

    pub(crate) fn tsharp(d: ImageDescriptor) -> Vec<u32> {
        encode_image_descriptor(&d).to_vec()
    }

    pub(crate) fn image(base: u64, format: u16, ty: u8, width: u32, height: u32) -> ImageDescriptor {
        ImageDescriptor { base, format, ty, width, height, dst_sel: [4, 5, 6, 7], ..ImageDescriptor::default() }
    }

    /// Runs `body`, the T# `t` at s4..s11, then stores `regs` to slots 0...
    pub(crate) fn run_image(body: &[u32], threads: u32, t: &[u32], regs: &[u32], mem: &mut Ranges) -> Result<(), Error> {
        let mut b = body.to_vec();
        for (slot, &r) in regs.iter().enumerate() {
            b.extend(store(r, slot as u32));
        }
        run_in(&b, false, threads, t, mem).map(|_| ())
    }

    fn refused(body: &[u32], t: &[u32], mem: &mut Ranges) -> String {
        match run_image(body, 1, t, &[], mem) {
            Err(Error::Unsupported { what, .. }) => what,
            other => panic!("{other:?}"),
        }
    }

    fn f(x: f64) -> u32 {
        (x as f32).to_bits()
    }

    #[test]
    fn only_1d_f32_loads_truncate_in_the_narrowed_run() {
        for (dim, ty, narrowed, expected) in [(0, 8, true, 0x3c00), (0, 8, false, 0x3c01), (1, 9, true, 0x3c01)] {
            let desc = image(0x40_0000, 77, ty, 1, 1);
            let mut mem = Ranges { narrowed, ..Ranges::default() };
            let texel = f(1.0 + 3.0 / 4096.0).to_le_bytes().repeat(4);
            mem.map_image(desc.base, ImageLayout::of(&desc).unwrap(), vec![texel]);
            let mut body = mov(1, 0).to_vec();
            body.extend(mimg("image_load", 4, 0, 3, dim, UNRM | D16));
            run_image(&body, 1, &tsharp(desc), &[4], &mut mem).unwrap();
            assert_eq!(out(&mem, 0, 0), expected | expected << 16);
        }
    }

    #[test]
    fn image_loads_convert_swizzle_and_zero_out_of_range() {
        // 4x2 8_8_8_8_UNORM: texel i = y * 4 + x is the bytes 4i..4i+3.
        let rgba = image(0x40_0000, 56, 9, 4, 2);
        let layout = ImageLayout::of(&rgba).unwrap();
        let mut mem = Ranges::default();
        mem.map_image(rgba.base, layout, vec![(0..32).collect()]);
        let mut b = xy();
        b.extend(mimg("image_load", 4, 1, 0xF, 1, UNRM));
        // a16: x | y << 16 in v3.
        b.extend([vop2("v_lshlrev_b32", 3, k(16), 2), vop2("v_or_b32", 3, v(1), 3)]);
        b.extend(mimg("image_load", 10, 3, 0xF, 1, UNRM | A16));
        // d16, x and y: two halves of v14.
        b.extend(mimg("image_load", 14, 1, 0x3, 1, UNRM | D16));
        // NSA: y from v20 (the extra dword's first byte).
        b.push(vop1("v_mov_b32", 20, v(2)));
        let nsa = mimg("image_load", 15, 1, 0x2, 1, UNRM);
        b.extend([nsa[0] | 1 << 1, nsa[1], 20]);
        run_image(&b, 10, &tsharp(rgba), &[4, 5, 6, 7, 10, 11, 12, 13, 14, 15], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(f(51.0 / 255.0), 0x3E4C_CCCD);
        for t in 0..10u32 {
            // Threads 8 and 9 are at y 2, past the height: zeros.
            let want: Vec<u32> = (0..4).map(|c| if t < 8 { f(f64::from(4 * t + c) / 255.0) } else { 0 }).collect();
            let got: Vec<u32> = (0..4).map(|s| out(&mem, s, t)).collect();
            assert_eq!(got, want, "thread {t}");
            let a16: Vec<u32> = (4..8).map(|s| out(&mem, s, t)).collect();
            assert_eq!(a16, want, "a16, thread {t}");
            let h = |c: u32| if t < 8 { u32::from(f16_from_f64(f64::from(4 * t + c) / 255.0)) } else { 0 };
            assert_eq!(out(&mem, 8, t), h(0) | h(1) << 16, "d16, thread {t}");
            assert_eq!(out(&mem, 9, t), want[1], "nsa, thread {t}");
        }
        assert_eq!(f16_from_f64(1.0 / 255.0), 0x1C04);
        // dst_sel z, y, x, 1 and dmask x, w: z and 1.0. In range only.
        let bgr1 = ImageDescriptor { dst_sel: [6, 5, 4, 1], ..rgba };
        let mut b = xy();
        b.extend(mimg("image_load", 4, 1, 0x9, 1, UNRM));
        run_image(&b, 8, &tsharp(bgr1), &[4, 5], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8u32 {
            assert_eq!([out(&mem, 0, t), out(&mem, 1, t)], [f(f64::from(4 * t + 2) / 255.0), f(1.0)], "thread {t}");
        }
        // 32_UINT 1D of 8: integers as they are, dst_sel 1 an integer 1.
        let uint = ImageDescriptor { dst_sel: [4, 0, 0, 1], ..image(0x50_0000, 20, 8, 8, 1) };
        mem.map_image(uint.base, ImageLayout::of(&uint).unwrap(), vec![(1000u32..1008).flat_map(u32::to_le_bytes).collect()]);
        let b = mimg("image_load", 4, 0, 0xB, 0, UNRM).to_vec();
        run_image(&b, 8, &tsharp(uint), &[4, 5, 6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8u32 {
            assert_eq!([out(&mem, 0, t), out(&mem, 1, t), out(&mem, 2, t)], [1000 + t, 0, 1], "thread {t}");
        }
        // 16_16_16_16_FLOAT, d16: the halves as stored; dmask y, z packs y low.
        let half = image(0x60_0000, 71, 9, 1, 1);
        let texel = [0x3C00u16, 0x4000, 0xC000, 0x3800];
        mem.map_image(half.base, ImageLayout::of(&half).unwrap(), vec![texel.iter().flat_map(|h| h.to_le_bytes()).collect()]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0))];
        b.extend(mimg("image_load", 4, 1, 0xF, 1, UNRM | D16));
        b.extend(mimg("image_load", 6, 1, 0x6, 1, UNRM | D16));
        run_image(&b, 1, &tsharp(half), &[4, 5, 6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!([out(&mem, 0, 0), out(&mem, 1, 0), out(&mem, 2, 0)], [0x4000_3C00, 0x3800_C000, 0xC000_4000]);
        // An odd count, x and x, y, z: the last VGPR's high half kept, or zeroed in the run
        // that tells what hangs on it, the hardware's not said.
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0))];
        b.extend([mov(4, 0xABCD_1234), mov(6, 0xABCD_1234)].concat());
        let (x, xyz) = (mimg("image_load", 4, 1, 0x1, 1, UNRM | D16), mimg("image_load", 5, 1, 0x7, 1, UNRM | D16));
        b.extend([x, xyz].concat());
        for (zeroed, high) in [(false, 0xABCD_0000), (true, 0)] {
            run_as(&[b.clone(), [4, 5, 6].iter().enumerate().flat_map(|(s, &r)| store(r, s as u32)).collect()].concat(), false, 1, &tsharp(half), &mut mem, zeroed).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!([out(&mem, 0, 0), out(&mem, 1, 0), out(&mem, 2, 0)], [high | 0x3C00, 0x4000_3C00, high | 0xC000], "zeroed {zeroed}");
        }
        let halved = |w: [u32; 2]| super::super::halved(&shaders::gfx10::decode(&[w[0], w[1], 0xBF81_0000].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap()[0], false);
        assert!(halved(x) && halved(xyz) && !halved(mimg("image_load", 4, 1, 0x3, 1, UNRM | D16)) && !halved(mimg("image_load", 4, 1, 0x1, 1, UNRM)));
    }

    #[test]
    fn image_levels_slices_and_depth_are_the_views() {
        let mut mem = Ranges::default();
        // 32_FLOAT 8x4, 4 levels; the view is levels 1..=2. Texel (x, y) of
        // level m is 100m + 10y + x.
        let mips = ImageDescriptor { base_level: 1, last_level: 2, max_mip: 3, ..image(0x10_0000, 22, 9, 8, 4) };
        let layout = ImageLayout::of(&mips).unwrap();
        let level = |m: u32| -> Vec<u8> {
            let (w, h, _) = layout.level(m);
            (0..h).flat_map(|y| (0..w).map(move |x| (100 * m + 10 * y + x) as f32)).flat_map(f32::to_le_bytes).collect()
        };
        mem.map_image(mips.base, layout, (0..4).map(level).collect());
        let mut b = xy();
        b.extend(mimg("image_load", 4, 1, 1, 1, UNRM));
        b.extend([vop1("v_mov_b32", 3, k(1))]);
        b.extend(mimg("image_load_mip", 5, 1, 1, 1, UNRM));
        b.extend([vop1("v_mov_b32", 3, k(2))]);
        b.extend(mimg("image_load_mip", 6, 1, 1, 1, UNRM));
        run_image(&b, 8, &tsharp(mips), &[4, 5, 6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8u32 {
            let (x, y) = (t & 3, t >> 2);
            // Level 1 is 4x2; level 2 is 2x1; level 3 is past the view.
            let l2 = if x < 2 && y < 1 { f(f64::from(200 + x)) } else { 0 };
            assert_eq!([out(&mem, 0, t), out(&mem, 1, t), out(&mem, 2, t)], [f(f64::from(100 + 10 * y + x)), l2, 0], "thread {t}");
        }
        // 2D array of 4 slices of 2x1, the view slices 1..=2: texel (x, s) = 10s + x.
        let arr = ImageDescriptor { base_array: 1, depth: 2, ..image(0x20_0000, 22, 13, 2, 1) };
        let layout = ImageLayout { depth: 4, ..ImageLayout::of(&arr).unwrap() };
        mem.map_image(arr.base, layout, vec![(0..4u32).flat_map(|s| (0..2).map(move |x| (10 * s + x) as f32)).flat_map(f32::to_le_bytes).collect()]);
        let mut b = vec![vop2("v_and_b32", 1, k(1), 0), vop1("v_mov_b32", 2, k(0)), vop2("v_lshrrev_b32", 3, k(1), 0)];
        b.extend(mimg("image_load", 4, 1, 1, 5, UNRM));
        run_image(&b, 8, &tsharp(arr), &[4], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8u32 {
            let want = if t < 4 { f(f64::from(10 * (1 + (t >> 1)) + (t & 1))) } else { 0 };
            assert_eq!(out(&mem, 0, t), want, "array, thread {t}");
        }
        // 3D 1x1x4 of 32_UINT, 2 levels (depth 4, then 2): z of level m = 10m + z.
        let vol = ImageDescriptor { depth: 3, last_level: 1, max_mip: 1, base_array: 5, ..image(0x30_0000, 20, 10, 1, 1) };
        let layout = ImageLayout::of(&vol).unwrap();
        mem.map_image(vol.base, layout, vec![[0u32, 1, 2, 3].iter().flat_map(|z| z.to_le_bytes()).collect(), [10u32, 11].iter().flat_map(|z| z.to_le_bytes()).collect()]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 3, v(0)), vop1("v_mov_b32", 4, k(1))];
        // SRV mode: base_array ignored, level 1 is 2 deep.
        b.extend(mimg("image_load_mip", 5, 1, 1, 2, UNRM));
        b.extend(mimg("image_load", 6, 1, 1, 2, UNRM));
        run_image(&b, 4, &tsharp(vol), &[5, 6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..4u32 {
            assert_eq!([out(&mem, 0, t), out(&mem, 1, t)], [if t < 2 { 10 + t } else { 0 }, t], "3D SRV, thread {t}");
        }
        // UAV mode (of level 0): z from base_array 1 up to depth 2.
        let uav = ImageDescriptor { array_pitch: 1, base_array: 1, depth: 2, ..vol };
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 3, v(0))];
        b.extend(mimg("image_load", 6, 1, 1, 2, UNRM));
        run_image(&b, 4, &tsharp(uav), &[6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..4u32 {
            assert_eq!(out(&mem, 0, t), if t < 2 { 1 + t } else { 0 }, "3D UAV, thread {t}");
        }
        // A cube array's faces: the view's faces 6..=11 of 12.
        let cube = ImageDescriptor { base_array: 6, depth: 11, ..image(0x38_0000, 20, 11, 1, 1) };
        mem.map_image(cube.base, ImageLayout::of(&cube).unwrap(), vec![(0u32..12).flat_map(u32::to_le_bytes).collect()]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 3, v(0))];
        b.extend(mimg("image_load", 4, 1, 1, 3, UNRM));
        run_image(&b, 8, &tsharp(cube), &[4], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        for t in 0..8u32 {
            assert_eq!(out(&mem, 0, t), if t < 6 { 6 + t } else { 0 }, "cube, thread {t}");
        }
    }

    #[test]
    fn image_stores_write_whole_texels_in_range() {
        let mut mem = Ranges::default();
        let uint = image(0x10_0000, 20, 9, 4, 2);
        mem.map_image(uint.base, ImageLayout::of(&uint).unwrap(), vec![vec![0xEE; 32]]);
        let mut b = xy();
        b.extend(mimg("image_store", 0, 1, 1, 1, UNRM));
        // Threads 8 and 9 are past the height: nothing written.
        run_image(&b, 10, &tsharp(uint), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let texels: Vec<u32> = mem.image_bytes(uint.base, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(texels, (0..8).collect::<Vec<u32>>());
        // 8_8_8_8_UNORM, dmask x, w from v5, v6 = 1.0, 0.5: x 255, y z 0,
        // w 127.5 to even 128. 16_16_FLOAT d16 from v7's halves.
        let rgba = image(0x20_0000, 56, 9, 1, 1);
        let halves = image(0x30_0000, 29, 9, 1, 1);
        mem.map_image(rgba.base, ImageLayout::of(&rgba).unwrap(), vec![vec![0xEE; 4]]);
        mem.map_image(halves.base, ImageLayout::of(&halves).unwrap(), vec![vec![0xEE; 4]]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 5, 242), vop1("v_mov_b32", 6, 240)];
        b.extend(mimg("image_store", 5, 1, 0x9, 1, UNRM));
        run_image(&b, 1, &tsharp(rgba), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(mem.image_bytes(rgba.base, 0).unwrap(), &[255, 0, 0, 128]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0))];
        b.extend(mov(7, 0x4000_3C00));
        b.extend(mimg("image_store", 7, 1, 0x3, 1, UNRM | D16));
        run_image(&b, 1, &tsharp(halves), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(mem.image_bytes(halves.base, 0).unwrap(), &[0x00, 0x3C, 0x00, 0x40]);
        // store_mip: level 1 of 2x2 (1x1); level 2 is past the view.
        let mips = ImageDescriptor { last_level: 1, max_mip: 1, ..image(0x40_0000, 20, 9, 2, 2) };
        mem.map_image(mips.base, ImageLayout::of(&mips).unwrap(), vec![vec![0; 16], vec![0; 4]]);
        let mut b = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 3, k(1))];
        b.extend(mov(5, 77));
        b.extend(mimg("image_store_mip", 5, 1, 1, 1, UNRM));
        b.extend([vop1("v_mov_b32", 3, k(2))]);
        b.extend(mimg("image_store_mip", 5, 1, 1, 1, UNRM));
        run_image(&b, 1, &tsharp(mips), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((mem.image_bytes(mips.base, 0).unwrap(), mem.image_bytes(mips.base, 1).unwrap()), (&[0u8; 16][..], &[77u8, 0, 0, 0][..]));
    }

    #[test]
    fn resinfo_gives_the_views_level_sizes() {
        let mut mem = Ranges::default();
        let d = ImageDescriptor { base_level: 1, last_level: 3, max_mip: 3, ..image(0x10_0000, 56, 9, 10, 6) };
        let b = [vec![vop1("v_mov_b32", 1, v(0))], mimg("image_get_resinfo", 4, 1, 0x3, 1, UNRM).to_vec()].concat();
        run_image(&b, 3, &tsharp(d), &[4, 5], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        // Levels 1, 2, 3 of 10x6: 5x3, 2x1, 1x1.
        let got: Vec<[u32; 2]> = (0..3).map(|t| [out(&mem, 0, t), out(&mem, 1, t)]).collect();
        assert_eq!(got, [[5, 3], [2, 1], [1, 1]]);
        // Past the view, the depth and the level count: refused.
        let b = [vec![vop1("v_mov_b32", 1, k(3))], mimg("image_get_resinfo", 4, 1, 0x1, 1, UNRM).to_vec()].concat();
        assert!(refused(&b, &tsharp(d), &mut mem).contains("past the view"));
        let b = [vec![vop1("v_mov_b32", 1, k(0))], mimg("image_get_resinfo", 4, 1, 0x4, 1, UNRM).to_vec()].concat();
        assert!(refused(&b, &tsharp(d), &mut mem).contains("component 2"));
    }

    #[test]
    fn image_atomics_change_32_bit_texels_and_return_what_they_held() {
        let mut mem = Ranges::default();
        let uint = image(0x10_0000, 20, 9, 4, 2);
        mem.map_image(uint.base, ImageLayout::of(&uint).unwrap(), vec![(0..8u32).flat_map(u32::to_le_bytes).collect()]);
        // Threads 8 and 9 are past the height: nothing written, 0 returned.
        let mut b = xy();
        b.extend(mov(5, 0x10));
        b.extend(mimg("image_atomic_or", 5, 1, 1, 1, UNRM | GLC));
        run_image(&b, 10, &tsharp(uint), &[5], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let texels: Vec<u32> = mem.image_bytes(uint.base, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(texels, (0..8).map(|x| x | 0x10).collect::<Vec<u32>>());
        assert_eq!((0..10).map(|t| out(&mem, 0, t)).collect::<Vec<u32>>(), [0, 1, 2, 3, 4, 5, 6, 7, 0, 0]);
        // cmpswap: the data where the texel is the second dword.
        let mut b = vec![vop1("v_mov_b32", 1, k(1)), vop1("v_mov_b32", 2, k(0)), vop1("v_mov_b32", 5, k(9))];
        b.extend(mov(6, 0x11));
        b.extend(mimg("image_atomic_cmpswap", 5, 1, 3, 1, UNRM));
        run_image(&b, 1, &tsharp(uint), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(mem.image_bytes(uint.base, 0).unwrap()[4..8], [9, 0, 0, 0]);
        // Of 64 bits on two 32-bit channels: umax of 2 << 32 | 7 with texels 1 << 32 | 5 and
        // 3 << 32, each returned low dword first.
        let wide = image(0x20_0000, 62, 9, 2, 1);
        mem.map_image(wide.base, ImageLayout::of(&wide).unwrap(), vec![[5u32, 1, 0, 3].iter().flat_map(|x| x.to_le_bytes()).collect()]);
        let mut b = xy();
        b.extend(mov(5, 7));
        b.extend(mov(6, 2));
        b.extend(mimg("image_atomic_umax", 5, 1, 3, 1, UNRM | GLC));
        run_image(&b, 2, &tsharp(wide), &[5, 6], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let texels: Vec<u32> = mem.image_bytes(wide.base, 0).unwrap().chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(texels, [7, 2, 0, 3]);
        assert_eq!([0, 1].map(|t| [out(&mem, 0, t), out(&mem, 1, t)]), [[5, 1], [0, 3]]);
    }

    #[test]
    fn image_forms_and_descriptors_not_pinned_down_are_refused() {
        let mut mem = Ranges::default();
        let d = image(0x10_0000, 22, 9, 4, 4);
        mem.map_image(d.base, ImageLayout::of(&d).unwrap(), vec![vec![0; 64]]);
        let zero = vec![vop1("v_mov_b32", 1, k(0)), vop1("v_mov_b32", 2, k(0))];
        let with = |inst: [u32; 2]| [zero.clone(), inst.to_vec()].concat();
        let cases: Vec<(Vec<u32>, ImageDescriptor, &str)> = vec![
            (with(mimg("image_load", 4, 1, 1, 1, UNRM)), ImageDescriptor { ty: 13, ..d }, "dim not its type 13"),
            (with(mimg("image_load", 4, 1, 1, 1, UNRM | TFE)), d, "with tfe"),
            (with(mimg("image_load", 4, 1, 1, 1, 0)), d, "without unorm"),
            (with(mimg("image_load", 4, 1, 1, 6, UNRM)), d, "MSAA"),
            (with(mimg("image_store", 4, 1, 5, 1, UNRM | D16)), d, "d16 with dmask"),
            (with(mimg("image_load", 4, 1, 2, 1, UNRM)), d, "dst_sel 5 of a 1-channel"),
            (with(mimg("image_load", 4, 1, 1, 1, UNRM)), ImageDescriptor { min_lod: 0x100, ..d }, "min_lod set"),
            (with(mimg("image_load", 4, 1, 1, 1, UNRM)), ImageDescriptor { format: 131, ..d }, "image format 131"),
            (with(mimg("image_store", 4, 1, 0xF, 1, UNRM)), ImageDescriptor { format: 130, ..d }, "to image format 130"),
            (with(mimg("image_store", 4, 1, 0xF, 1, UNRM)), ImageDescriptor { format: 56, dst_sel: [6, 5, 4, 7], ..d }, "dst_sel"),
            (with(mimg("image_atomic_add", 4, 1, 1, 1, UNRM)), d, "image_atomic_add on image format 22"),
        ];
        for (body, t, what) in cases {
            let got = refused(&body, &tsharp(t), &mut mem);
            assert!(got.contains(what), "{got} (want {what})");
        }
        // Out of range with dst_sel 1 in the components loaded.
        let one = ImageDescriptor { dst_sel: [4, 0, 0, 1], ..d };
        let b = [vec![vop1("v_mov_b32", 1, k(9)), vop1("v_mov_b32", 2, k(0))], mimg("image_load", 4, 1, 0x9, 1, UNRM).to_vec()].concat();
        assert!(refused(&b, &tsharp(one), &mut mem).contains("dst_sel 1"));
        // ... but not when they are in range, nor out of range without it.
        let b = [zero.clone(), mimg("image_load", 4, 1, 0x9, 1, UNRM).to_vec()].concat();
        run_image(&b, 1, &tsharp(one), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
        let b = [vec![vop1("v_mov_b32", 1, k(9)), vop1("v_mov_b32", 2, k(0))], mimg("image_load", 4, 1, 0x7, 1, UNRM).to_vec()].concat();
        run_image(&b, 1, &tsharp(one), &[], &mut mem).unwrap_or_else(|e| panic!("{e}"));
    }

    #[test]
    fn image_descriptors_round_trip() {
        let d = ImageDescriptor {
            base: 0x12_3456_7800,
            format: 56,
            width: 640,
            height: 360,
            dst_sel: [4, 5, 6, 7],
            last_level: 3,
            max_mip: 3,
            ty: 9,
            ..ImageDescriptor::default()
        };
        let w = encode_image_descriptor(&d);
        // base >> 8; format 56 at 28:20; width-1 = 639 = 0b10_0111_1111: low
        // two bits at 31:30, the rest in dword 2 with height-1 = 359 at 29:14.
        assert_eq!(w[0], 0x1234_5678);
        assert_eq!(w[1], 56 << 20 | 3 << 30);
        assert_eq!(w[2], 639 >> 2 | 359 << 14 | 1 << 31);
        assert_eq!(w[3], 4 | 5 << 3 | 6 << 6 | 7 << 9 | 3 << 16 | 9 << 28);
        assert_eq!(w[5], 3 << 4);
        assert_eq!(decode_image_descriptor(w), Ok(d));
        let all = ImageDescriptor {
            base: 0xFFFF_FFFF_FF00,
            min_lod: 0xFFF,
            format: 0x1FF,
            width: 16384,
            height: 16384,
            dst_sel: [7, 6, 5, 4],
            base_level: 15,
            last_level: 15,
            sw_mode: 31,
            bc_swizzle: 7,
            ty: 13,
            depth: 0xFFFF,
            base_array: 0xFFFF,
            array_pitch: 15,
            max_mip: 15,
            min_lod_warn: 0xFFF,
            perf_mod: 7,
            corner_samples: true,
            llc_noalloc: 3,
            big_page: true,
        };
        assert_eq!(decode_image_descriptor(encode_image_descriptor(&all)), Ok(all));
        // Refused: a bit outside the fields (DCC enable, dword 6 bit 21), the
        // resource level 0, buffer and MSAA types, a BC format, a size past 16384.
        let mut dcc = w;
        dcc[6] |= 1 << 21;
        assert!(decode_image_descriptor(dcc).unwrap_err().contains("dword 6"));
        let mut level0 = w;
        level0[2] &= !(1 << 31);
        assert!(decode_image_descriptor(level0).unwrap_err().contains("resource level"));
        for (ty, format, width) in [(0, 56, 640), (14, 56, 640), (9, 169, 640), (9, 56, 16385)] {
            let x = ImageDescriptor { ty, format, width, ..d };
            assert!(decode_image_descriptor(encode_image_descriptor(&x)).is_err(), "type {ty} format {format} width {width}");
        }
    }

    #[test]
    fn levels_halve_to_one_and_cpu_images_index_row_major() {
        let l = ImageLayout { width: 5, height: 3, depth: 4, volume: true, element: 2 };
        assert_eq!((l.level(0), l.level(1), l.level(2), l.level(3)), ((5, 3, 4), (2, 1, 2), (1, 1, 1), (1, 1, 1)));
        // 2 x 1 x 2 texels of 2 bytes.
        assert_eq!(l.level_bytes(1), 8);
        let mut mem = Ranges::default();
        mem.map_image(0x100, ImageLayout { volume: false, ..l }, vec![(0..120).collect()]);
        // (x 1, y 2, z 3) of 5x3: ((3 * 3 + 2) * 5 + 1) * 2 = 112.
        let mut b = [0u8; 2];
        mem.texel(0x100, 0, 1, 2, 3, &mut b).unwrap();
        assert_eq!(b, [112, 113]);
        mem.store_texel(0x100, 0, 1, 2, 3, &[7, 9]).unwrap();
        assert_eq!(&mem.image_bytes(0x100, 0).unwrap()[112..114], &[7, 9]);
        assert!(mem.texel(0x100, 0, 5, 0, 0, &mut b).is_err());
        assert!(mem.texel(0x100, 1, 0, 0, 0, &mut b).is_err());
        assert!(mem.texel(0x200, 0, 0, 0, 0, &mut b).is_err());
    }

    /// An image's d16 read is to nearest even in the narrowed run too, as the card's driver
    /// takes the translation's conversion into the read's own d16 form (PS_Octa_60c60b2c's
    /// samples): 32_FLOAT 1 and three quarters of a half's unit, 0x3C01.
    #[test]
    fn an_images_d16_read_is_to_nearest_even_in_the_narrowed_run_too() {
        let e = u128::from((1.0f32 + 0.75 / 1024.0).to_bits());
        crate::interp::NARROWED.set(true);
        let h = image_format(22).unwrap().load(e, 0, true, "t");
        crate::interp::NARROWED.set(false);
        assert_eq!(h.unwrap(), 0x3C01);
    }

    #[test]
    fn image_only_formats_convert_as_their_names_say() {
        let f = |code: u16| image_format(code).unwrap_or_else(|_| panic!("format {code}"));
        let as_f32 = |x: u32| f32::from_bits(x);
        // 8_8_8_8_SRGB: x, y, z from sRGB, w linear. 0x80 = 128/255: ((128/255 +
        // 0.055) / 1.055)^2.4 = 0.21586...; 0x0A = 10/255 = 0.0392 <= 0.04045: / 12.92.
        let srgb = f(130);
        let e = 0x80_0A_80_FFu128;
        assert_eq!(as_f32(srgb.load(e, 0, false, "t").unwrap()), 1.0);
        assert!((as_f32(srgb.load(e, 1, false, "t").unwrap()) - 0.215_860_5).abs() < 1e-6);
        assert!((as_f32(srgb.load(e, 2, false, "t").unwrap()) - 10.0 / 255.0 / 12.92).abs() < 1e-9);
        assert_eq!(as_f32(srgb.load(e, 3, false, "t").unwrap()), 128.0 / 255.0);
        // 5_9_9_9: x 3, y 256, z 0, exponent 16: m * 2^(16 - 24).
        let se = f(132);
        let e = 3u128 | 256 << 9 | 16 << 27;
        assert_eq!(as_f32(se.load(e, 0, false, "t").unwrap()), 3.0 / 256.0);
        assert_eq!(as_f32(se.load(e, 1, false, "t").unwrap()), 1.0);
        assert_eq!(se.load(e, 2, false, "t").unwrap(), 0);
        assert_eq!((se.bytes(), se.channels()), (4, 3));
        // 5_6_5: x in bits 4:0, y 10:5, z 15:11; 1_5_5_5: w the top bit.
        let p = f(133);
        let e = 16u128 << 11 | 1 << 5 | 31;
        assert_eq!([0, 1, 2].map(|c| as_f32(p.load(e, c, false, "t").unwrap())), [1.0, 1.0 / 63.0, 16.0 / 31.0]);
        assert_eq!(f(134).load(0x8000, 3, false, "t").unwrap(), 1f32.to_bits());
        assert_eq!(f(135).load(1, 0, false, "t").unwrap(), 1f32.to_bits());
        assert_eq!(f(137).load(0xF0, 1, true, "t").unwrap(), 0x3C00);
        for code in [0, 78, 131, 138, 140, 141, 147, 169] {
            assert!(image_format(code).is_err(), "format {code}");
        }
    }
}
