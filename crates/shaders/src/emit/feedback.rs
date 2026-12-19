//! Recognize precision-sensitive arithmetic in shaders.
//! The cache also needs the decision before the IR exists. Match aligned
//! GFX10 words without decoding or allocating a second instruction stream.

const LOAD_RGBA: u32 = 0xf0001f08;
const STORE_RGBA: u32 = 0xf0201f08;
const DECODE_THRESHOLD: u32 = 0x3d25aee6;
const ENCODE_THRESHOLD: u32 = 0x3b4d2e1c;

/// Hue and Color first compress both input colors with x / (scale + x).
/// The hue polynomial folds the absolute ratio into the unit interval.
/// The final RGB expansion divides by max(1 - x, 1e-6) per channel.
/// Return the end of the input reciprocals and start of the output ones.
pub(super) fn footage_hue(code: &[u8]) -> Option<[usize; 2]> {
    let words = || code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let angle = words().position(|w| w == 0xbdae5a36)? * 4;
    if angle < 40 || at(code, angle - 40) & 0xffffff00 != 0xd5aa0100
        || at(code, angle - 28) != 0x7fffffff
    {
        return None;
    }
    // Saturation and Luminosity already exponentiate a channel range
    // before the angle. Leave their distinct normalization alone.
    let mut logs = 0;
    let mut end = angle;
    for (i, w) in words().take(angle / 4).enumerate() {
        // Two RGB transfer functions indicate ICtCp inputs, which
        // already meet tolerance without the extra arithmetic.
        if w & 0xfe01ff00 == 0x7e004f00 {
            logs += 1;
            if logs > 3 { return None; }
        }
        if w == 0x3d314743 {
            if end != angle { return None; }
            end = i * 4;
        }
    }
    let mut cosine = None;
    let mut paired = false;
    let mut weights = 0;
    for w in words().skip(angle / 4).take_while(|&w| w != 0x358637bd) {
        match w & 0xfe01ff00 {
            0x7e006d00 => cosine = Some(w & 255),
            0x7e006b00 => paired |= cosine == Some(w & 255),
            _ => weights += usize::from(w == 0x3d314743),
        }
    }
    if !paired || weights != 3 { return None; }
    let mut clamps = words().enumerate().skip(angle / 4).filter_map(|(i, w)| {
        if w != 0x358637bd { return None; }
        let pc = i * 4;
        let reg = (at(code, pc - 4) >> 17) & 255;
        (at(code, pc - 4) == (0x200000ff | reg << 17 | reg << 9)
            && at(code, pc + 4) == (0x7e005500 | reg << 17 | reg)).then_some(pc + 4)
    });
    let restore = clamps.next()?;
    clamps.nth(1)?;
    // Hue benefits from correcting both stages. Color computes a weight
    // before atan. In that path correcting the expansion as well can
    // produce NaN for black. Stop at the first weight instead.
    Some([end, if end == angle { restore } else { code.len() }])
}

/// The two-subset encoder divides by the distance between projected
/// endpoints before quantizing to a three-bit palette index. Follow the
/// four ratios feeding the first two pairs of index FMAs.
pub(super) fn probe_indices(code: &[u8]) -> Option<[u16; 4]> {
    let mut scales = code.chunks_exact(4).enumerate().filter_map(|(i, b)| {
        let pc = i * 4;
        if b != 0x40df6b12u32.to_le_bytes() || pc < 8 { return None; }
        let dst = at(code, pc - 8) & 255;
        (at(code, pc - 8) == 0xd54b0000 | dst
            && at(code, pc - 4) & 0x3ffff == 0x200ff | dst << 9).then_some((i - 2, dst))
    });
    let mut sites = [0; 4];
    for site in &mut sites {
        let (fma, ratio) = scales.next()?;
        let mul = (fma.saturating_sub(12)..fma).rev().find(|i| {
            at(code, i * 4) & 0xfffe0100 == 0x0e000100 | ratio << 17
        })?;
        let inv = (at(code, mul * 4) >> 9) & 255;
        let rcp = (mul.saturating_sub(24)..mul).rev().find(|i| {
            at(code, i * 4) & 0xffffff00 == 0x7e005500 | inv << 17
        })?;
        *site = (rcp * 4).try_into().ok()?;
    }
    Some(sites)
}

/// The single-block probe encoder clamps both ends of each RGB channel
/// to 1/32 of the log range. NaN signs survive packing at the lower
/// endpoints. The first upper endpoint is sensitive to log rounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ProbeEndpoints {
    pub log: u16,
    pub lower_logs: [u16; 3],
    pub lower: [[u16; 2]; 3],
}

pub(super) fn probe_endpoints(code: &[u8]) -> Option<ProbeEndpoints> {
    let words = || code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let mut spans = words().enumerate().filter_map(|(i, w)| {
        if w != 0x3d000000 || i == 0 { return None; }
        let mul = at(code, (i - 1) * 4);
        let span = (mul >> 9) & 255;
        // The multi-block encoder stores its scaled spans separately.
        (mul == 0x0e0000ff | span << 17 | span << 9).then_some((i - 1, span))
    });
    let mut sites = ProbeEndpoints { log: 0, lower_logs: [0; 3], lower: [[0; 2]; 3] };
    for (channel, pair) in sites.lower.iter_mut().enumerate() {
        let (mul, span) = spans.next()?;
        // Follow span = high - low, then the two clamps sharing it.
        let before = |i: usize| (i.saturating_sub(16)..i).rev();
        let range = before(mul).map(|i| at(code, i * 4))
            .find(|w| w & 0xfffe0100 == 0x08000100 | span << 17)?;
        let high = range & 255;
        let low = (range >> 9) & 255;
        let mut clamps = (mul + 2..mul + 10).filter_map(|i| {
            let w = at(code, i * 4);
            let x = w & 255;
            (w == 0x1e000100 | x << 17 | span << 9 | x).then_some((i, x))
        });
        let (min, x) = clamps.next()?;
        let (max, y) = clamps.next()?;
        // min(log(sample) - low, span) + low
        let sub = before(min).find(|i| at(code, i * 4) == 0x08000100 | x << 17 | low << 9 | x)?;
        let add = (min + 1..min + 10).find(|i| at(code, i * 4) & 0xfe01ffff == 0x06000100 | low << 9 | x)?;
        let sample = (sub.saturating_sub(20)..sub).rev()
            .find(|i| at(code, i * 4) == 0x7e004f00 | x << 17 | x)?;
        sites.lower_logs[channel] = (sample * 4).try_into().ok()?;
        pair[0] = (sub * 4).try_into().ok()?;
        pair[1] = (add * 4).try_into().ok()?;
        // min(high - log(sample), span)
        let delta = before(max).find(|i| at(code, i * 4) == 0x08000100 | y << 17 | y << 9 | high)?;
        let log = before(delta).find(|i| at(code, i * 4) == 0x7e004f00 | y << 17 | y)?;
        if channel == 0 { sites.log = (log * 4).try_into().ok()?; }
    }
    spans.next().is_none().then_some(sites)
}

/// A divergent loop accumulates the three channels of a texture sample
/// and increments a shared sample count. Restrict precision changes to
/// the blend after the average, leaving the displacement coordinates alone.
pub(super) fn blend_start(code: &[u8]) -> Option<usize> {
    let mut divisions = 0;
    let mut branched = false;
    let mut sine = None;
    let mut paired = false;
    let mut angle = false;
    let mut weight = false;
    for (i, bytes) in code.chunks_exact(4).enumerate().rev() {
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        let pc = i * 4;
        // Direct RGB blends divide once or twice per channel. The other
        // path computes a hue from channel differences and converts it
        // back with sin and cos of the same angle. Scan in reverse so the
        // earlier rotation used by the displacement cannot qualify it.
        match w {
            0xbdae5a36 if paired => angle = true, // atan polynomial
            0x3d314743 => weight = true, // exponential saturation weight
            _ if w >> 16 == 0xbefe => branched = true,
            _ => {}
        }
        match w & 0xfe01ff00 {
            0x7e006b00 => sine = Some(w & 255),
            0x7e006d00 => paired |= sine == Some(w & 255),
            0x7e005500 => {}
            _ => continue,
        }
        if ((!branched && matches!(divisions, 3 | 6)) || (angle && weight))
            && pc >= 44 && at(code, pc - 4) & 0xffffff80 == 0xbefe0400
            && at(code, pc - 8) & 0xffff8000 == 0xbf848000
            && at(code, pc - 44) == 0xf0800708
        {
            let rgb = (at(code, pc - 40) >> 8) & 255;
            let count = w & 255;
            let inv = (w >> 17) & 255;
            let add_one = 0x060000f2 | count << 17 | count << 9;
            if at(code, pc - 36) == add_one && (0..3).all(|j| {
                let sum = at(code, pc - 12 - j * 4);
                let acc = (sum >> 17) & 255;
                let scale = at(code, pc + 4 + j * 4);
                sum == (0x06000100 | acc << 17 | acc << 9 | (rgb + j as u32))
                    && scale & 0xfe01ffff == (0x0e000100 | inv << 9 | acc)
            }) {
                return Some(pc + 16);
            }
        }
        divisions += 1;
    }
    None
}

/// Rotation and paired falloffs in the final packed position path.
/// Each falloff pairs exp2 with log2(abs(cos)). The scheduler can move
/// the independent exp2 across the cosine.
/// Keep the last complete pair, where packed positions are sensitive
/// to rounding in 1 - exp2(x) and pow(abs(cos), k).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SkinFrame {
    pub rotation: [usize; 4],
    pub falloff: Option<SkinFalloff>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct SkinFalloff {
    /// Both 1 - exp2(x) terms and the primary position’s cosine power.
    /// The secondary power kept its native precision in packed position tests.
    pub exp: [usize; 3],
    pub log: [usize; 2],
}

/// Follow log2(abs(cos)) through the exponent multiply to exp2.
/// The multiply and exp2 can write different VGPRs.
fn skin_power(code: &[u8], log: usize) -> Option<usize> {
    let reg = at(code, log) & 255;
    let mut product = None;
    for pc in (log + 8..=log + 96).step_by(4) {
        let w = at(code, pc);
        if w >> 25 == 7 && (w >> 9) & 255 == reg && w & 256 != 0 {
            product = Some((w >> 17) & 255);
        } else if w & 0xfe01ff00 == 0x7e004b00 {
            return (product == Some(w & 255)).then_some(pc);
        }
    }
    None
}

pub(super) fn skin_frame(code: &[u8]) -> Option<SkinFrame> {
    let mut sine = None;
    let mut pair = None;
    let mut exp = None;
    let mut cosine = None;
    let mut first = None;
    let mut frame = None;
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let pc = i * 4;
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        let src = w & 255;
        let dst = (w >> 17) & 255;
        match w & 0xfe01ff00 {
            0x7e006b00 => sine = Some((src, pc)),
            0x7e004b00 if src == dst => exp = Some(pc),
            0x7e006d00 if src == dst => {
                if let Some((reg, sin)) = sine.take()
                    && reg == src && pc - sin <= 32
                {
                    pair = Some([sin, pc]);
                    first = None;
                    exp = None;
                    cosine = None;
                } else {
                    cosine = Some((dst, pc));
                }
            }
            _ if w & 0xffffff00 == 0xd5a70100 => {
                if let Some((reg, cos)) = cosine.take()
                    && let Some(e) = exp.take() && pc - e <= 288
                    && pc - cos <= 64 && src == reg && at(code, pc + 4) == (0x100 | reg)
                    && let Some([sin, rot]) = pair
                {
                    if let Some((c, x, l)) = first
                        && let Some(a) = skin_power(code, l)
                        && a < e
                        && skin_power(code, pc).is_some()
                    {
                        frame = Some(SkinFrame {
                            rotation: [sin, rot, c, cos],
                            falloff: Some(SkinFalloff { exp: [x, e, a], log: [l, pc] }),
                        });
                    }
                    first = Some((cos, e, pc));
                }
            }
            _ => {}
        }
    }
    frame
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RayPrepass {
    pub weight: Option<usize>,
}

/// The tile filter joins byte and nibble paths at a half conversion.
/// Packed inputs select one of two normalized nibbles after the join.
/// Check the multiply destinations so other half conversions stay cheap.
pub(super) fn mask_sample(code: &[u8], pc: usize) -> bool {
    let cvt = at(code, pc);
    if pc < 40 || cvt & 0xfe01_ff00 != 0x7e00_1500 {
        return false;
    }
    let src = cvt & 255;
    let select = at(code, pc - 4);
    let packed = select & 0xfffe_0100 == 0x0200_0100 | src << 17;
    let join = if packed { pc - 12 } else { pc };
    let end = if at(code, join - 4) == 0xbf80_0000 { join - 4 } else { join };
    let scale = |pos: usize, dst: u32, factor: u32| {
        at(code, pos) & 0xfffe_00ff == 0x0e00_00ff | dst << 17 && at(code, pos + 4) == factor
    };
    let nibble = 0x3d88_8889; // 1/15
    let byte = 0x3b80_8081; // 1/255
    if packed {
        let hi = select & 255;
        let lo = (select >> 9) & 255;
        end >= 56 && scale(end - 8, hi, nibble) && scale(end - 16, lo, nibble)
            && scale(end - 56, hi, byte)
            && at(code, end - 48) == 0x7e00_0300 | lo << 17 | hi
            && at(code, end - 44) == 0xbf82_0000 | ((join - end + 40) / 4) as u32
    } else {
        scale(end - 8, src, nibble) && scale(end - 32, src, byte)
            && at(code, end - 24) == 0xbf82_0000 | ((join - end + 20) / 4) as u32
    }
}

/// The split ray queues have two indexed counter updates followed by
/// a tile total. The single-queue opaque pass only has two updates.
/// Both sine and cosine use the same angle for the sampled direction.
/// Recognize mask filtering in the same scan of 8x8 tile shaders.
pub(super) fn shadow_tile(code: &[u8]) -> (Option<RayPrepass>, bool) {
    let mut mask = false;
    let mut adds = 0;
    let mut angle = None;
    let mut paired = false;
    let mut weight = None;
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        if w == 0xe0c82000 {
            if paired {
                adds += 1;
            }
            continue;
        }
        match w & 0xfe01ff00 {
            0x7e001500 if !mask => mask = mask_sample(code, i * 4),
            0x7e006b00 | 0x7e006d00 => {
                // The two VOP1 opcodes differ in bits 9 and 10.
                paired |= angle == Some((w & 0xffff) ^ 0x600);
                angle = Some(w & 0xffff);
            }
            0x7e004b00 if paired => {
                // exp2(log2(e) * x) multiplied into the water ray weight.
                let pc = i * 4;
                let reg = w & 255;
                if (w >> 17) & 255 == reg
                    && at(code, pc + 4) & 0xffffff00 == 0x0e000100 | (reg << 17) | (reg << 9)
                    && (2..=5).any(|n| {
                        pc >= 4 * (n + 1) && at(code, pc - 4 * n) == 0x3fb8aa3b
                            && at(code, pc - 4 * (n + 1)) & 0xfffe01ff == 0x0e0000ff | (reg << 17)
                    })
                {
                    weight = Some(pc);
                }
            }
            _ => {}
        }
    }
    ((adds == 3).then_some(RayPrepass { weight }), mask)
}

/// Simulation kernels share a 336-byte record. Pre-skin transforms
/// start at least one XYZ triplet with matrix * half(X) + 0.
pub(super) fn pose_records(code: &[u8]) -> bool {
    let words = || code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).enumerate();
    words().any(|(i, w)| w & 0xff80ff00 == 0x9300ff00 && at(code, i * 4 + 4) == 336)
        // A guide writes XYZ and a node writes XYZW at a byte address.
        && words().any(|(_, w)| matches!(w, 0xe07c1000 | 0xe0781000))
        && words().filter(|&(i, w)| w & 0xffffff00 == 0xcc200000
            && at(code, i * 4 + 4) & 0xfffe0100 == 0x12020100).nth(2).is_some()
}

/// A reciprocal error in a normalized quaternion survives subtraction
/// of nearly coincident nodes. Require sqrt, max(length, 1e-6), then
/// the reciprocal feeding all four components.
pub(super) fn rotation_scale(code: &[u8]) -> Option<usize> {
    code.chunks_exact(4).enumerate().find_map(|(i, bytes)| {
        let root = u32::from_le_bytes(bytes.try_into().unwrap());
        if root & 0xfe01ff00 != 0x7e006700 { return None; }
        let v = (root >> 17) & 255;
        let pc = i * 4;
        (at(code, pc + 4) == 0x200000ff | v << 17 | v << 9
            && at(code, pc + 8) == 0x358637bd
            && at(code, pc + 12) == 0x7e005500 | v << 17 | v
            && (4..8).all(|n| at(code, pc + n * 4) & 0xfe0001ff == 0x0e000100 | v))
            .then_some(pc + 12)
    })
}

/// Walk back from each translation add through Z, Y, X. Guides use
/// half X/Z and nodes use either float or half X with float Z.
/// If a difference already consumed the dot product before translation,
/// leave the original fusion policy alone.
pub(super) fn pose_terms(p: &crate::ir::Program) -> Option<[usize; 6]> {
    use crate::ir::{Inst, Reg};
    fn middle(before: &[Inst], add: &Inst) -> Option<usize> {
        let source = add.machine.words[0] & 511;
        if source < 256 { return None; }
        let mut prior = before.iter().rev();
        let mut writer = |reg| -> Option<&Inst> {
            prior.find(|i| i.write(Reg::V(reg)).is_some())
        };
        let z = writer(source as u8)?;
        let acc = match z.name() {
            "v_fmac_f32" => source as u8,
            "v_fma_mix_f32" if z.machine.words[1] & (1 << 26) != 0 =>
                (z.machine.words[1] >> 18) as u8,
            _ => return None,
        };
        let y = writer(acc)?;
        if y.name() != "v_fmac_f32" { return None; }
        let x = writer(acc)?;
        if x.name() != "v_mul_legacy_f32"
            && !(x.name() == "v_fma_mix_f32" && (x.machine.words[1] >> 18) & 511 == 128)
        { return None; }
        let value = z.write(Reg::V(source as u8))?;
        if before.iter().rev().take_while(|i| i.machine.offset > z.machine.offset)
            .any(|i| i.read(Reg::V(source as u8)) == Some(value))
        { return None; }
        Some(y.machine.offset)
    }
    let mut sites = [0; 6];
    let mut count = 0;
    for block in &p.blocks {
        for (j, add) in block.insts.iter().enumerate() {
            if add.name() == "v_add_f32"
                && let Some(pc) = middle(&block.insts[..j], add)
            {
                *sites.get_mut(count)? = pc;
                count += 1;
            }
        }
    }
    (count == sites.len()).then_some(sites)
}

/// Cheap prerequisites shared by the pixel recognizers. Fold them into
/// a single pass so a missing opcode does not cost a scan for each rule.
/// The full recognizers still check operands, ordering and control flow.
pub(super) struct PixelFeatures {
    pub pack: bool,
    pub srgb: bool,
    pub volume: bool,
    pub frame: bool,
    pub tangent: bool,
}

pub(super) fn pixel_features(code: &[u8]) -> PixelFeatures {
    let flags = code.as_chunks::<4>().0.iter().fold(0u32, |flags, &bytes| {
        let w = u32::from_le_bytes(bytes);
        flags | u32::from(w >> 8 == 0xd71100)
            | (u32::from(w == DECODE_THRESHOLD) << 1)
            | (u32::from(w >> 8 == 0xd55400) << 2)
            | (u32::from(w == 0x38d1b717) << 3)
            | (u32::from(w >> 8 == 0xcc2000) << 4)
    });
    PixelFeatures {
        pack: flags & 1 != 0,
        srgb: flags & 2 != 0,
        volume: flags & 4 != 0,
        frame: flags & 8 != 0,
        tangent: flags & 16 != 0,
    }
}

/// Direct normal maps normalize a basis, clamp the squared Z component
/// to 1e-4, then normalize the transformed normal. Rotated maps have a
/// separate precision rule for the angle.
pub(super) fn may_normalize_frame(code: &[u8]) -> bool {
    let mut roots = 0;
    let mut frame = false;
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        match w & 0xfe01ff00 {
            0x7e006b00 | 0x7e006d00 => return false,
            0x7e005d00 => roots += 1,
            _ if w & 0xfe0001ff == 0x200000ff
                && at(code, i * 4 + 4) == 0x38d1b717 => {
                if roots < 3 { return false; }
                frame = true;
            }
            _ => {}
        }
    }
    frame && roots >= 4
}

/// Require three component multiplies of each inverse length. A light
/// attenuation or a two-component projection can be interleaved here.
pub(super) fn normal_frame(p: &crate::ir::Program) -> Option<[usize; 4]> {
    use crate::ir::Reg;
    let mut sites = [0; 4];
    let mut count = 0;
    let mut reconstructed = false;
    for (block, b) in p.blocks.iter().enumerate() {
        for (i, inst) in b.insts.iter().enumerate() {
            let w = &inst.machine.words;
            if inst.name() == "v_max_f32" && w[0] & 0xfe0001ff == 0x200000ff && w[1] == 0x38d1b717 {
                if count != 3 { return None; }
                reconstructed = true;
            }
            if w[0] & 0xfe01ff00 != 0x7e005d00 { continue; }
            let reg = (w[0] >> 17) as u8;
            let scale = Reg::V(reg);
            let value = inst.write(scale)?;
            // Texture sampling branches can separate a scale from its
            // products. Only count reads of this definition, without
            // the negate modifier used to reverse view directions.
            let later = p.blocks[block + 1..].iter().flat_map(|b| &b.insts);
            let mut components = 0;
            for user in b.insts[i + 1..].iter().chain(later) {
                let u = &user.machine.words;
                let v = u32::from(reg);
                let product = u[0] & 0xfe0001ff == 0x0e000100 | v
                    || u[0] & 0xfe01ff00 == 0x0e000100 | v << 9
                    || (u[0] & 0xffffff00 == 0xcc200000 && u[1] & 0xfffe01ff == 0x12020100 | v);
                if product && user.read(scale) == Some(value) { components += 1; }
                if components == 3 || user.write(scale).is_some() { break; }
            }
            if components == 3 {
                sites[count] = inst.machine.offset;
                count += 1;
                if count == 4 { return reconstructed.then_some(sites); }
            }
        }
    }
    None
}

fn vgpr_source<'a>(prior: &'a [crate::ir::Inst], user: &crate::ir::Inst, reg: u8) -> Option<&'a crate::ir::Inst> {
    let reg = crate::ir::Reg::V(reg);
    let value = user.read(reg)?;
    prior.iter().rev().find(|i| i.write(reg) == Some(value))
}

/// Footage compares a twice-scaled input with fract(127507 * cos(turns)).
/// Other materials use the same noise with a simpler threshold. Follow
/// both operands through register reuse and interleaved texture loads.
/// The footage color path also needs refined reciprocals to avoid a
/// shift toward zero.
pub(super) fn dissolve_cos(p: &crate::ir::Program, code: &[u8]) -> Option<usize> {
    const SCALE: u32 = 127507f32.to_bits();
    if !code.as_chunks::<4>().0.contains(&SCALE.to_le_bytes()) { return None; }

    for b in &p.blocks {
        for (j, cmp) in b.insts.iter().enumerate() {
            let w = cmp.machine.words[0];
            if w & 0xfffe0100 != 0x7c0c0100 { continue; } // v_cmp_ge_f32
            let prior = &b.insts[..j];
            if let Some(threshold) = vgpr_source(prior, cmp, w as u8)
                && threshold.machine.words[0] & 0xfe000180 == 0x0e000000 // scalar * vector
                && let Some(input) = vgpr_source(prior, threshold, (threshold.machine.words[0] >> 9) as u8)
                && input.machine.words[0] & 0xfe000180 == 0x0e000000
                && let Some(fract) = vgpr_source(prior, cmp, (w >> 9) as u8)
                && fract.machine.words[0] & 0xfe01ff00 == 0x7e004100
                && let Some(mul) = vgpr_source(prior, fract, fract.machine.words[0] as u8)
                && mul.machine.words[0] & 0xfe0001ff == 0x0e0000ff
                && mul.machine.words[1] == SCALE
                && let Some(cos) = vgpr_source(prior, mul, (mul.machine.words[0] >> 9) as u8)
                && cos.machine.words[0] & 0xfe01ff00 == 0x7e006d00
            {
                return Some(cos.machine.offset);
            }
        }
    }
    None
}

/// Look for v_fma_mix_f32 dst, sel_lo(vX), 0.5, -vY. The IR checks
/// that the same reduced angle reaches both parts of the rotation.
pub(super) fn may_rotate_tangent(code: &[u8]) -> bool {
    code.chunks_exact(4).enumerate().any(|(i, w)| {
        u32::from_le_bytes(w.try_into().unwrap()) & 0xff03ff00 == 0x8c01e100
            && i > 0 && at(code, i * 4 - 4) & 0xffffff00 == 0xcc200000
    })
}

/// On NVIDIA, the native sine of a small tangent angle can miss by
/// hundreds of ULPs. Leave unrelated rotations on the native path.
pub(super) fn tangent_rotation(p: &crate::ir::Program) -> Option<[usize; 2]> {
    use crate::ir::Reg;
    for b in &p.blocks {
        for (j, mix) in b.insts.iter().enumerate() {
            let w = &mix.machine.words;
            if w[0] & 0xffffff00 != 0xcc200000 || w[1] & 0xff03ff00 != 0x8c01e100 {
                continue;
            }
            let angle = Reg::V(w[0] as u8);
            let source = u32::from(w[0] as u8);
            let mut pair = [None; 2];
            for inst in &b.insts[j + 1..] {
                let op = inst.machine.words[0] & 0xfe01ffff;
                if op == 0x7e006b00 | source { pair[0] = Some(inst.machine.offset); }
                if op == 0x7e006d00 | source { pair[1] = Some(inst.machine.offset); }
                if let [Some(sin), Some(cos)] = pair { return Some([sin, cos]); }
                if inst.write(angle).is_some() { break; }
            }
        }
    }
    None
}

/// Particle emitters index a 1420-byte emitter description and write
/// one 96-byte particle. Count passes read the description too, but
/// never write the particle. Dynamic mesh sampling also stages geometry
/// in LDS and indexes a 164-byte mesh record.
pub(super) fn particle_emitter(code: &[u8], dynamic: bool, wine: bool) -> bool {
    let words = || code.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let stride = |bytes| words().enumerate().any(|(i, w)| {
        // s_mul_i32 dst, src, literal
        w & 0xff80ff00 == 0x9300ff00 && at(code, i * 4 + 4) == bytes
    });
    if !stride(1420) || stride(164) != dynamic {
        return false;
    }
    if !dynamic {
        // Box and model emitters start with a rotation in degrees.
        // Sphere and cylinder first sample a random turn (24-bit
        // fraction). Their root correction is only needed on Wine.
        let Some((i, trig)) = words().enumerate().find(|&(_, w)| {
            matches!(w & 0xfe01ff00, 0x7e006b00 | 0x7e006d00)
        }) else { return false };
        let source = trig & 255;
        let scale = (i.saturating_sub(10)..i.saturating_sub(2)).rev().find_map(|j| {
            let pc = j * 4;
            (at(code, pc) == 0xd54b0000 | source && at(code, pc + 4) & 511 == 255)
                .then(|| at(code, pc + 8))
        });
        if scale != Some(0x3b360b60) && !(wine && scale == Some(0x33800000)) {
            return false;
        }
    }
    particle_stores(code)
}

/// Indexed dword stores can be scheduled in any order. Require the
/// same descriptor and index VGPR for all 24 words.
fn particle_stores(code: &[u8]) -> bool {
    let mut address = None;
    let mut covered = 0;
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        let mask = match w & 0xfffff003 {
            0xe0702000 => 1u32,
            0xe07c2000 => 7,
            0xe0782000 => 15,
            _ => continue,
        };
        let offset = (w & 4095) / 4;
        if offset >= 24 || i * 4 + 8 > code.len() {
            return false;
        }
        let addr = at(code, i * 4 + 4) & 0xffff00ff;
        if *address.get_or_insert(addr) != addr {
            return false;
        }
        covered |= mask << offset;
    }
    covered == 0xffffff
}

fn channel(bytes: &[u8], encode: bool) -> bool {
    let word = |i: usize| u32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap());
    // VOP1 log2/exp2 with VGPR source and destination. Ignore register numbers.
    let unary = |i, op| word(i) & 0xfe01ff00 == op;
    if encode {
        // x < threshold ? 12.92*x : 1.055*x^(1/2.4) - 0.055
        word(0) == ENCODE_THRESHOLD
            && unary(1, 0x7e004f00)
            && word(3) == 0x3f870a3d
            && word(5) == 0x3ed55555
            && unary(6, 0x7e004b00)
            && word(9) == 0xbd6147ae
            && word(12) == 0x414eb852
    } else {
        // x <= threshold ? x/12.92 : ((x + 0.055)/1.055)^2.4
        word(0) == DECODE_THRESHOLD
            && word(2) == 0x3d6147ae
            && word(4) == 0x3f72a76f
            && unary(5, 0x7e004f00)
            && word(7) == 0x4019999a
            && unary(8, 0x7e004b00)
            && word(11) == 0x3d9e8391
    }
}

/// Byte offsets of the log2 instructions in each channel. Independent
/// instructions may be scheduled between channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RoundTrip(pub [u32; 6]);

impl RoundTrip {
    pub fn contains(self, pc: usize) -> bool {
        self.0.iter().enumerate().any(|(i, &log)| {
            let log = log as usize;
            pc == log || pc == log + if i < 3 { 12 } else { 20 }
        })
    }
}

pub(super) fn round_trip(code: &[u8]) -> Option<RoundTrip> {
    let mut sites = [0; 6];
    let mut words = code
        .chunks_exact(4)
        .enumerate()
        .map(|(i, b)| (i * 4, u32::from_le_bytes(b.try_into().unwrap())));
    words.find(|&(_, w)| w == LOAD_RGBA)?;
    for (i, site) in sites.iter_mut().enumerate() {
        let encode = i >= 3;
        let (threshold, len, log) = if encode {
            (ENCODE_THRESHOLD, 52, 4)
        } else {
            (DECODE_THRESHOLD, 48, 20)
        };
        let (pc, _) = words.find(|&(pc, w)| {
            w == threshold && code.get(pc..pc + len).is_some_and(|b| channel(b, encode))
        })?;
        *site = (pc + log) as u32;
    }
    words.find(|&(_, w)| w == STORE_RGBA)?;
    Some(RoundTrip(sites))
}

/// In the vector sRGB path, EXEC selects the nonlinear arm, then
/// and-not selects the remaining lanes for the linear multiply.
fn vector_log(code: &[u8], pc: usize) -> Option<u32> {
    let w = |i: usize| at(code, pc + i * 4);
    let input = w(0) & 0x1fe00;
    let temp = (w(2) >> 17) & 255;
    let output = (w(9) >> 17) & 255;
    let scale = 0x0e0000ff | (temp << 17) | (temp << 9);
    (w(0) == 0x7c2200ff | input && w(1) == DECODE_THRESHOLD
        && w(2) == 0x060000ff | (temp << 17) | input && w(3) == 0x3d6147ae
        && w(4) == scale && w(5) == 0x3f72a76f
        && w(6) == 0x7e004f00 | (temp << 17) | temp
        && w(7) == scale && w(8) == 0x4019999a
        && w(9) == 0x7e004b00 | (output << 17) | temp
        && w(10) & 0xff7fff80 == 0x8a7e7e00
        && w(11) == 0x0e0000ff | (output << 17) | input && w(12) == 0x3d9e8391)
        .then_some((pc + 24) as u32)
}

/// In layered draws the texture and vertex colors both undergo sRGB
/// decoding. Only the latter needs refinement. Require three matching
/// interpolation pairs from the same attribute in RGB order.
pub(super) fn vector_srgb(code: &[u8], interpolated: bool) -> Option<[u32; 3]> {
    let mut logs = [0; 3];
    let mut attribute = None;
    let mut words = code.chunks_exact(4).enumerate();
    for (ch, site) in logs.iter_mut().enumerate() {
        *site = words.find_map(|(i, w)| {
            if w != DECODE_THRESHOLD.to_le_bytes() { return None; }
            let pc = i.checked_sub(1)? * 4;
            let log = vector_log(code, pc)?;
            if !interpolated { return Some(log); }
            if pc < 8 { return None; }
            let p1 = at(code, pc - 8);
            let p2 = at(code, pc - 4);
            let input = (at(code, pc) >> 9) & 255;
            let attr = (p2 >> 10) & 63;
            if p1 & 0xffff_ff00 != 0xc8000000 | (input << 18) | (attr << 10) | ((ch as u32) << 8)
                || p2 & 0xffff_ff00 != (p1 & 0xffff_ff00) | 0x10000
                || attribute.is_some_and(|a| a != attr)
            {
                return None;
            }
            attribute = Some(attr);
            Some(log)
        })?;
    }
    Some(logs)
}

/// A scalar color component takes one of two paths: x / 12.92 or
/// ((x + 0.055) / 1.055)^2.4. Follow the VGPR through log2, the
/// exponent multiply and exp2. The linear arm writes the same result.
fn material_log(code: &[u8], start: usize) -> Option<u32> {
    let w = |i: usize| at(code, start + i * 4);
    let tmp = w(0) & 255;
    let scaled = |i| w(i) == 0x0e0000ff | (tmp << 17) | (tmp << 9);
    // Some material branches reload their scalar independently in both
    // arms. Require the same buffer access and wait before the linear
    // multiply. The branch may also skip a trailing alignment nop.
    let linear = if matches!(w(9), 0xbf820006 | 0xbf820007)
        && start >= 12 && w(10) & 0xffe00000 == 0xf4200000
        && w(10) == at(code, start - 12) && w(11) == at(code, start - 8)
        && w(12) == 0xbf8cc07f && at(code, start - 4) == w(12)
    {
        13
    } else {
        10
    };
    (w(0) & 0xffffff00 == 0xd5030000
        && w(1) & 511 == 255 && (w(1) >> 9) < 128 && w(2) == 0x3d6147ae
        && scaled(3) && w(4) == 0x3f72a76f
        && w(5) == 0x7e004f00 | (tmp << 17) | tmp
        && scaled(6) && w(7) == 0x4019999a
        && w(8) & 0xfe01ffff == 0x7e004b00 | tmp
        && w(9) >> 16 == 0xbf82
        && w(linear) == 0xd5070000 | ((w(8) >> 17) & 255)
        && w(linear + 1) == w(1) && w(linear + 2) == 0x3d9e8391)
        .then_some((start + 20) as u32)
}

/// Scalar threshold comparisons can be scheduled before the first
/// branch. Require a threshold and both arms for all three components.
pub(super) fn deferred_srgb(code: &[u8]) -> Option<[u32; 3]> {
    let mut words = code.chunks_exact(4).enumerate();
    let mut logs = [0; 3];
    for site in &mut logs {
        words.find(|(_, w)| *w == DECODE_THRESHOLD.to_le_bytes())?;
        let (i, _) = words.find(|(_, w)| *w == 0x3d6147aeu32.to_le_bytes())?;
        *site = material_log(code, i.checked_sub(2)? * 4)?;
    }
    Some(logs)
}

/// Locate the optional color transform shared by the ACES LUT shapers.
/// Check the matrix, the three 1/10000 scales, and the log/exp pairs
/// used by the transfer curves and final luminance power. Register
/// allocation and the length of the preceding shaper may vary.
pub(super) fn aces_transform(code: &[u8]) -> Option<usize> {
    let last = code.len().checked_sub(0x5f8)?;
    code[0x20..last + 0x24].chunks_exact(4).enumerate().rev().find_map(|(i, word)| {
        if word != 0x3f834e3au32.to_le_bytes() {
            return None;
        }
        let start = i * 4;
        let read = |offset| at(code, start + offset);
        let log = |offset| read(offset) & 0xfe01ff00 == 0x7e004f00;
        let exp = |offset| read(offset) & 0xfe01ff00 == 0x7e004b00;
        (read(0x70) == 0x3f83e0fc
            && [0x118, 0x120, 0x130].into_iter().all(|pc| read(pc) == 0x38d1b717)
            && log(0x134) && exp(0x170)
            && log(0x404) && exp(0x4c8)
            && log(0x5dc) && exp(0x5f4))
            .then_some(start)
    })
}

/// In an 8x8 depth pyramid tile, reduce projected depths across adjacent
/// rows and columns. A single-level copy lacks the cross-lane reduction.
pub(super) fn occlusion_depth(code: &[u8]) -> bool {
    let mut words = code.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
    // ds_swizzle_b32 XOR 8 (row) then XOR 1 (column).
    if !words.any(|w| w == 0xd8d4201f) || !words.any(|w| w == 0xd8d4041f) {
        return false;
    }
    // The projected depth z / (z - offset) feeds the running minimum.
    (0..code.len().saturating_sub(15)).step_by(4).any(|pc| {
        let sub = at(code, pc);
        if sub >> 25 != 5 || sub & 511 >= 128 {
            return false;
        }
        let z = (sub >> 9) & 255;
        let denom = (sub >> 17) & 255;
        let min = at(code, pc + 12);
        z != denom
            && at(code, pc + 4) == 0x7e005500 | (denom << 17) | denom
            && at(code, pc + 8) == 0x0e000100 | (z << 17) | (denom << 9) | z
            && min >> 25 == 15
            && min & 511 == 256 + z
    })
}

/// Screen-space depth reconstruction in the center and neighboring pixels.
/// The in-place reciprocal is interleaved with conversion of a pixel
/// coordinate to NDC (fma with scalar scale and +/- 1). A scalar projection
/// coefficient then scales the reciprocal before the position is reconstructed.
pub(super) fn projected_depth(code: &[u8], pc: usize) -> bool {
    let Some(bytes) = code.get(pc..) else {
        return false;
    };
    let mut words = bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    let (Some(rcp), Some(fma), Some(args)) = (words.next(), words.next(), words.next()) else {
        return false;
    };
    // v_rcp_f32 vD, vD followed by v_fma_f32 vX, vY, sScale, +/-1.
    let depth = rcp & 255;
    rcp & 0xfe01ff00 == 0x7e005500
        && (rcp >> 17) & 255 == depth
        && fma & 0xffffff00 == 0xd54b0000
        && args & 256 != 0
        && (args >> 9) & 511 < 128
        && matches!(args >> 18, 0xf2 | 0xf3)
        // Look for v_mul_legacy_f32 vZ, sCoefficient, vD in the
        // following instruction group (up to 16 words from the reciprocal).
        && words
            .take(13)
            .any(|w| w >> 25 == 7 && w & 511 < 128 && (w >> 9) & 255 == depth)
}

// Scopes increment one or four indexed bins, read the same elements
// as uints, then reduce each result into a separate summary with umax.
pub(super) fn scope_bins(code: &[u8]) -> bool {
    let mut bins = [0; 4];
    let (mut adds, mut loads, mut peaks) = (0, 0, 0);
    let mut dst = 0;
    for pair in code.as_chunks::<4>().0.windows(2) {
        let operand = u32::from_le_bytes(pair[1]);
        let index = operand & 0xffff00ff;
        match u32::from_le_bytes(pair[0]) {
            0xe0c82000 if loads == 0 => {
                if adds == bins.len() { return false; }
                bins[adds] = index;
                adds += 1;
            }
            0xe0002000 => {
                if loads != peaks || loads == adds || bins[loads] != index { return false; }
                dst = operand & 0xff00;
                loads += 1;
            }
            0xe0e00000 | 0xe0e02000 => {
                if peaks == loads || operand & 0xff00 != dst { return false; }
                peaks += 1;
            }
            _ => {}
        }
    }
    matches!(adds, 1 | 4) && peaks == adds
}

// The increment immediately followed by a load of its own bin, a wait
// and an unsigned peak update. Both address and descriptor must match.
pub(super) fn immediate_peak(code: &[u8], pc: usize) -> bool {
    at(code, pc) == 0xe0c82000 && at(code, pc + 8) == 0xe0002000
        && (at(code, pc + 4) ^ at(code, pc + 12)) & 0xffff00ff == 0
        && at(code, pc + 16) == 0xbf8c3f70 && at(code, pc + 20) == 0xe0e00000
        && (at(code, pc + 12) ^ at(code, pc + 24)) & 0xff00 == 0
}

/// A depth histogram converts an adjacent pair of viewport dimensions
/// to inverse scales and multiplies both by the tile size after the load.
pub(super) fn histogram_depth(code: &[u8]) -> Option<[usize; 2]> {
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let x = u32::from_le_bytes(bytes.try_into().unwrap());
        if x & 0xfe00_ff80 != 0x7e00_5400 { continue; }
        let pc = i * 4;
        let w = |n: usize| at(code, pc + n * 4);
        let y = w(5);
        let rx = x >> 17 & 255;
        let ry = y >> 17 & 255;
        // v_rcp_f32 of consecutive SGPRs, a packed 2D image load,
        // then two legacy multiplies consuming the inverse dimensions.
        if y & 0xfe00_ffff == (x & 0xfe00_ffff) + 1 && rx != ry
            && w(8) == 0xf0001608
            && w(16) & 0xfe01_ff80 == 0x0e00_0000 | (rx << 9)
            && w(17) & 0xfe01_ffff == 0x0e00_0000 | (ry << 9) | ((w(16) & 127) + 1)
        {
            return Some([pc, pc + 20]);
        }
    }
    None
}

/// The histogram reduction raises the masked bin center to a power
/// before LDS reduction, then clamps the final power to [0, 1].
pub(super) fn histogram_luminance(code: &[u8]) -> bool {
    let mut bin = false;
    for (i, bytes) in code.chunks_exact(4).enumerate() {
        let x = u32::from_le_bytes(bytes.try_into().unwrap());
        if x & 0xfe00_ff00 != 0x7e00_4f00 { continue; }
        let pc = i * 4;
        let w = |n: usize| at(code, pc + n * 4);
        let log = x >> 17 & 255;
        let pow = w(1) >> 17 & 255;
        if !bin {
            bin = pc >= 16 && at(code, pc - 16) == 0x322bcc77
                && at(code, pc - 8) == 0x02000080 | (log << 17) | (log << 9)
                && x & 255 == log && pow == log
                && w(1) & 0xfe01_fe00 == 0x0e00_0000 | (log << 9)
                && w(4) == 0x7e004b00 | (log << 17) | log;
        } else if w(1) == 0x0e000100 | (pow << 17) | (pow << 9) | log
            && w(4) == 0xd5a58000 | pow && w(5) == 0x100 | pow
        {
            return true;
        }
    }
    false
}

fn at(code: &[u8], pc: usize) -> u32 {
    code.get(pc..pc.saturating_add(4))
        .and_then(|b| b.try_into().ok())
        .map(u32::from_le_bytes)
        .unwrap_or(0)
}

/// Alpha prepasses turn peak RGB density into 1 - exp2(scale * max3(rgb)).
/// A one-step exp2 error near one can erase the entire weight. Check the
/// register chain from max3 through the subtraction before refining exp2.
pub(super) fn volume_weight(code: &[u8]) -> Option<usize> {
    code.chunks_exact(4).enumerate().rev().find_map(|(i, bytes)| {
        let max = u32::from_le_bytes(bytes.try_into().unwrap());
        if max & 0xffff_ff00 != 0xd554_0000 {
            return None;
        }
        // Search from the exports, after the material and decal calculations.
        let pc = i * 4 + 12;
        let mul = at(code, pc - 4);
        let exp = at(code, pc);
        let sub = at(code, pc + 4);
        let dst = |word: u32| (word >> 17) & 255;
        (mul >> 25 == 7
            && (mul >> 9) & 255 == max & 255
            && exp & 0xfe01_ffff == 0x7e00_4b00 | dst(mul)
            && sub & 0xfe01_ffff == 0x0800_00f2 | (dst(exp) << 9))
            .then_some(pc)
    })
}

/// The pedestrian prepass clamps (max(rgb) - low) / (high - low)
/// before applying the volume weight. A high reciprocal biases both
/// exported channels. Follow the endpoints and the normalized value
/// through the finite-class selection and the saturating multiply.
pub(super) fn alpha_ramp(code: &[u8]) -> Option<usize> {
    code.chunks_exact(4).enumerate().rev().find_map(|(i, bytes)| {
        if bytes != 0xfa0006c0u32.to_le_bytes() || i == 0 {
            return None;
        }
        let base = (i - 1) * 4;
        let w = |j: usize| at(code, base + 4 * j);
        let lo = (w(0) >> 6) & 127;
        let dst = |word: u32| (word >> 17) & 255;
        let delta = w(5) & 255;
        let x = dst(w(7));
        let inv = dst(w(8));
        let abs = dst(w(9));
        let scale = dst(w(14));
        (w(0) & 0xffffe000 == 0xf4240000
            && w(5) & 0xffffff00 == 0xd5040000
            && w(6) == (lo << 9) | (lo + 1)
            && w(7) == 0x0a000000 | (x << 17) | (x << 9) | lo
            && w(8) & 0xfe01ffff == 0x7e005500 | delta
            && w(9) & 0xfe01ffff == 0x360000ff | (inv << 9)
            && w(10) == 0x7fffffff
            && w(11) == 0xd488006a && w(12) == 0x0001ff00 | inv && w(13) == 0x204
            && w(14) & 0xfe01ffff == 0x02000100 | (abs << 9) | inv
            && w(16) & 0xffffff00 == 0xd5078000
            && w(17) == 0x00020100 | (x << 9) | scale)
            .then_some(base + 32)
    })
}

/// Octahedral packing divides by the sum of absolute components.
/// Camera depth divides a scalar by a difference.
pub(super) fn normal_reciprocal(code: &[u8], pc: usize) -> bool {
    let dest = (at(code, pc) >> 17) & 255;
    let scale = at(code, pc + 4);
    if (scale >> 9) & 255 != dest {
        return false;
    }
    (scale >> 25 == 7
        && at(code, pc.wrapping_sub(8)) & 0xffffff00 == 0xd5030200
        && at(code, pc + 8) & 0xffffff00 == 0xd5078000)
        || (scale >> 25 == 8 && scale & 511 < 128 && at(code, pc.wrapping_sub(4)) >> 25 == 4)
}

/// The compiler schedules the last square well before the inverse
/// length when it interleaves normal scaling and an RGB blend. Recognize
/// the three consumers instead. One low bit here can move a packed
/// coordinate again every time the normal is read back.
fn scales_blended_normal(code: &[u8], pc: usize) -> bool {
    let rsq = at(code, pc);
    let scale = rsq & 255;
    if rsq & 0xfe01ff00 != 0x7e005d00 || (rsq >> 17) & 255 != scale {
        return false;
    }
    let mut components = 0;
    for bytes in code[pc + 4..].chunks_exact(4).take(16) {
        let w = u32::from_le_bytes(bytes.try_into().unwrap());
        // The last v_fmac_f32 of the blend follows the three multiplies.
        if components == 3 {
            return w >> 25 == 43;
        }
        // v_mul_legacy_f32 vD, scale, vD (or the commuted form).
        let dest = (w >> 17) & 255;
        let a = w & 511;
        let b = (w >> 9) & 255;
        if w >> 25 == 7 && ((a == 256 + dest && b == scale) || (a == 256 + scale && b == dest)) {
            components += 1;
        } else {
            components = 0;
        }
    }
    false
}

/// Normalization after a sum of squares. Restrict the refinement to
/// unfused normals, the projection / clamped blend and a three-vector basis.
pub(super) fn normal_length(code: &[u8], pc: usize) -> bool {
    if scales_blended_normal(code, pc) {
        return true;
    }
    let src = at(code, pc) & 255;
    let prev = |i: usize| at(code, pc.wrapping_sub(i * 4));
    let square = |v: u32| {
        matches!(v >> 25, 31 | 43) && v & 511 == 256 + (v >> 9 & 255) && (v >> 17) & 255 == src
    };
    if !(1..=5).any(|i| square(prev(i))) {
        return false;
    }
    let basis = |p| at(code, p) & 0xfe01ff00 == 0x7e005d00;
    (prev(1) >> 25 == 31 && prev(2) >> 25 == 31)
        || at(code, pc + 4) & 0xffffff00 == 0xd5040000
        || (prev(2) & 0xffffff00 == 0xd54b0000 && prev(4) & 0xffffff00 == 0xd5078000)
        || (basis(pc + 28) && basis(pc + 56))
        || (basis(pc.wrapping_sub(28)) && (basis(pc + 28) || basis(pc.wrapping_sub(56))))
}

/// Find the last write before the export. A material branch may leave
/// the output untouched on both paths. In that case walk back to the
/// common write, stopping if there are competing writes or a path from
/// the entry with no write. Visit each predecessor at most once.
fn export_source(p: &crate::ir::Program, index: usize, end: usize, reg: u8) -> Option<(usize, usize)> {
    let writes = |i: &crate::ir::Inst| i.write(crate::ir::Reg::V(reg)).is_some();
    let block = &p.blocks[index];
    if let Some(pos) = block.insts[..end].iter().rposition(writes) {
        return Some((index, pos));
    }
    if index == 0 || block.preds.is_empty() {
        return None;
    }
    let mut pending = block.preds.clone();
    let mut seen = vec![false; p.blocks.len()];
    let mut found = None;
    while let Some(b) = pending.pop() {
        if std::mem::replace(&mut seen[b], true) { continue; }
        let pred = &p.blocks[b];
        if let Some(pos) = pred.insts.iter().rposition(writes) {
            if found.is_some() { return None; }
            found = Some((b, pos));
        } else if b == 0 || pred.preds.is_empty() {
            return None;
        } else {
            pending.extend_from_slice(&pred.preds);
        }
    }
    found
}

/// In HSV conversion, saturation is (max - min) * rcp(max + 1e-10).
/// An extra ULP in the reciprocal can turn a nearly black channel negative
/// enough for sqrt(1 - sqrt(1 - channel)) to receive a negative argument.
pub(super) fn saturation_reciprocal(code: &[u8], pc: usize) -> bool {
    if pc < 12 || at(code, pc - 4) != 1e-10f32.to_bits() { return false; }
    let add = at(code, pc - 8);
    let rcp = at(code, pc);
    if add & 0xfe00_01ff != 0x0600_00ff
        || rcp & 0xfe01_ffff != 0x7e00_5500 | ((add >> 17) & 255)
    {
        return false;
    }
    let max = (add >> 9) & 255;
    let inverse = (rcp >> 17) & 255;
    // The scheduler can interleave buffer reads and unpacking between
    // the difference, reciprocal and multiply.
    (3..=24).take_while(|i| i * 4 <= pc).any(|i| {
        let sub = at(code, pc - i * 4);
        let delta = (sub >> 17) & 255;
        sub & 0xfe00_01ff == 0x0800_0100 | max
            && (1..=24).any(|j| {
                at(code, pc + j * 4) & 0xfe01_ffff == 0x0e00_0100 | (inverse << 9) | delta
            })
    })
}

/// Follow the full-precision target 2 export back through sqrt(1 - sqrt(x)).
/// Start before the patch, which may overwrite the source registers.
/// Each arithmetic chain must be contained in its defining block.
pub(super) fn deferred_roots(p: &crate::ir::Program, patch: &crate::native::ExportPatch) -> Option<[usize; 6]> {
    use crate::ir::{Inst, Reg};
    let [.., 0xf800002f, rgb] = patch.code.as_slice() else { return None };
    if patch.mrt != 2 { return None; }
    let start = (patch.offset as usize).checked_mul(4)?;
    let index = p.blocks.iter().rposition(|b| b.offset <= start)?;
    let block = &p.blocks[index];
    let end = block.insts.partition_point(|i| i.machine.offset < start);
    let mut sites = [0; 6];
    for (pair, reg) in sites.chunks_exact_mut(2).zip(rgb.to_le_bytes()) {
        let (b, pos) = export_source(p, index, end, reg)?;
        let outer = &p.blocks[b].insts[pos];
        let mut before = p.blocks[b].insts[..pos].iter().rev();
        let mut producer = |v| -> Option<&Inst> { before.find(|i| i.write(Reg::V(v)).is_some()) };
        if outer.machine.words[0] & 0xfe01_ff00 != 0x7e00_6700 { return None; }
        let sub = producer(outer.machine.words[0] as u8)?;
        if sub.machine.words[0] & 0xfe00_01ff != 0x0800_00f2 { return None; }
        let inner = producer((sub.machine.words[0] >> 9) as u8)?;
        if inner.machine.words[0] & 0xfe01_ff00 != 0x7e00_6700 { return None; }
        pair.copy_from_slice(&[inner.machine.offset, outer.machine.offset]);
    }
    Some(sites)
}


/// Reject unrelated pixels before building a cache key for this rule.
/// Look for a low-half v_pack_b32_f16 and a pair of VOP1 v_cvt_f16_f32
/// instructions. The IR checks the actual operands and their users.
pub(super) fn may_pack_uv(code: &[u8], features: &PixelFeatures) -> bool {
    features.pack && code.chunks_exact(4).filter(|w| u32::from_le_bytes((*w).try_into().unwrap()) & 0xfe01_fe00 == 0x7e00_1400)
            .take(3).count() == 2
}

/// Find the two conversions forming a packed texture address. Use SSA
/// operands, excluding the old destination read under a partial EXEC.
pub(super) fn packed_uv(p: &crate::ir::Program) -> Option<[usize; 2]> {
    use crate::gfx10::{Fields, Operand};
    use crate::ir::{Inst, Reg};
    let insts = || p.blocks.iter().flat_map(|b| &b.insts);
    let mut conversions = insts().filter(|i| i.name() == "v_cvt_f16_f32");
    let pair = [conversions.next()?, conversions.next()?];
    if conversions.next().is_some() { return None; }
    let output = |i: &Inst| i.writes.iter().find_map(|&(r, v)| matches!(r, Reg::V(_)).then_some(v));
    let input = |i: &Inst, op: &Operand| match *op {
        Operand::Vector { reg, dwords: 1 } => i.read(Reg::V(reg)),
        _ => None,
    };
    let mut values = [vec![output(pair[0])?], vec![output(pair[1])?]];
    let mut packed = Vec::new();
    for i in insts() {
        match &i.fields {
            Fields::Valu(v) if i.name() == "v_mov_b32" && v.dpp.is_none() && v.sdwa.is_none() => {
                if let Some(src) = input(i, v.src.first()?) {
                    for set in &mut values {
                        if set.contains(&src) { set.push(output(i)?); }
                    }
                }
            }
            Fields::Valu(v) if i.name() == "v_pack_b32_f16" && v.opsel == 0 => {
                let (Some(x), Some(y)) = (input(i, v.src.first()?), input(i, v.src.get(1)?)) else { continue };
                if (values[0].contains(&x) && values[1].contains(&y))
                    || (values[0].contains(&y) && values[1].contains(&x))
                {
                    packed.push(output(i)?);
                }
            }
            Fields::Image { addr, dim: 1, a16: true, .. } if i.name() == "image_sample" => {
                if input(i, addr.first()?).is_some_and(|v| packed.contains(&v)) {
                    return Some(pair.map(|i| i.machine.offset));
                }
            }
            _ => {}
        }
    }
    None
}


#[cfg(test)]
mod tests {
    #[test]
    fn packed_index_ratios_follow_the_reciprocal_operand() {
        let mut words = Vec::new();
        for r in 1..=4u32 {
            words.extend([
                0x7e005500 | r << 17 | 8,
                0x0e0c0105 | r << 9,
                0xd54b0006, 0x00020cff, 0x40df6b12,
            ]);
        }
        let detect = |w: &[u32]| {
            probe_indices(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        };
        assert_eq!(detect(&words), Some([0, 20, 40, 60]));
        for i in 0..5 {
            let mut other = words.clone();
            other[i] = 0;
            assert_eq!(detect(&other), None);
        }
    }

    #[test]
    fn packed_probe_clamps_share_their_log_range() {
        // Vary register allocation and spacing across the three channels.
        let mut words = Vec::new();
        let mut lower = [[0u16; 2]; 3];
        let mut lower_logs = [0; 3];
        for (i, pair) in lower.iter_mut().enumerate() {
            words.extend(vec![0; i]);
            let x = 7 + i as u32;
            let start = words.len() as u16 * 4;
            words.extend([
                0x7e084f04, // log v4
                0x7e004f00 | x << 17 | x,
                0x08000100 | x << 17 | 2 << 9 | x, // x - low
                0x080a0503, // high - low
                0x0e0a0aff, 0x3d000000, // scale v5
                0x08080903, // high - v4
                0x1e000b00 | x << 17 | x,
                0x1e080b04,
                0x06040500 | x,
            ]);
            lower_logs[i] = start + 4;
            *pair = [start + 8, start + 36];
        }
        let detect = |w: &[u32]| {
            probe_endpoints(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        };
        assert_eq!(detect(&words), Some(ProbeEndpoints { log: 0, lower_logs, lower }));
        for i in 0..10 {
            let mut broken = words.clone();
            broken[i] ^= 1;
            assert_eq!(detect(&broken), None);
        }
    }

    #[test]
    fn footage_hue_tracks_input_and_output_divisions() {
        let mut words = [0u32; 40];
        words[6] = 0xd5aa0104;
        words[9] = 0x7fffffff;
        words[16..22].copy_from_slice(&[
            0xbdae5a36, 0x7e126d04, 0x7e166b04, 0x3d314743, 0x3d314743, 0x3d314743,
        ]);
        for i in [22, 27, 32] {
            words[i..i+3].copy_from_slice(&[0x200000ff, 0x358637bd, 0x7e005500]);
        }
        let bounds = |w: &[u32]| {
            footage_hue(&w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>())
        };
        assert_eq!(bounds(&words), Some([64, 96]));
        words[4] = 0x3d314743;
        assert_eq!(bounds(&words), Some([16, 160]));
        for (i, replacement) in [(3, 0x3d314743), (18, 0x7e166b03), (24, 0x7e005501)] {
            let mut other = words;
            other[i] = replacement;
            assert_eq!(bounds(&other), None);
        }
        words[..4].fill(0x7e004f00);
        assert_eq!(bounds(&words), None);
    }

    use super::*;

    #[test]
    fn blend_divisions_require_the_sample_sum_and_shared_count() {
        let mut w = [
            0xf0800708u32, 0x01c40e0d, 0x061818f2, 0x81248124, 0xbf080924, 0xbf8c3f70,
            0x06060710, 0x0614150f, 0x0616170e, 0xbf84ffad, 0xbefe040a, 0x7e00550c,
            0x0e16010b, 0x0e18010a, 0x0e1a0103, 0x87fe287e, 0xbf8c3f70,
            0x7e00550b, 0x7e02550c, 0x7e14550d,
        ];
        let detect = |words: &[u32]| blend_start(&words.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(detect(&w), Some(60));
        assert_eq!(detect(&w[..19]), None);
        for i in [0, 2, 6, 7, 8, 11, 12, 13, 14] {
            w[i] ^= 1;
            assert_eq!(detect(&w), None);
            w[i] ^= 1;
        }
        let mut hue = w[..15].to_vec();
        hue.extend([0x3d314743, 0xbdae5a36, 0x7e146d01, 0x7e186b01]);
        assert_eq!(detect(&hue), Some(60));
        for i in 15..19 {
            hue[i] ^= 1;
            assert_eq!(detect(&hue), None);
            hue[i] ^= 1;
        }
        w[9] = 0xbf840007;
        assert_eq!(detect(&w), None);
    }

    #[test]
    fn skin_frame_follows_registers_across_scheduling_changes() {
        let mut words = [
            0x7e0a6b03u32, 0, 0x7e066d03,
            0x7e4e4b27, 0x7e546d2a, 0xd5a7012a, 0x12a,
            0x0e48552b, 0, 0x7e484b24,
            0x7e324b19, 0, 0x7e306d18, 0xd5a70118, 0x118,
            0x0e26311b, 0x7e264b13,
        ];
        let detect = |w: &[u32]| skin_frame(&w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(detect(&words), Some(SkinFrame {
            rotation: [0, 8, 16, 48],
            falloff: Some(SkinFalloff { exp: [12, 40, 36], log: [20, 52] }),
        }));
        words.swap(3, 4);
        assert_eq!(detect(&words).unwrap().falloff.unwrap().exp, [16, 40, 36]);
        words.swap(3, 4);
        for i in [0, 2, 3, 4, 5, 6, 9, 10, 12, 13, 14, 16] {
            words[i] ^= 1;
            assert_eq!(detect(&words), None);
            words[i] ^= 1;
        }
    }

    #[test]
    fn alpha_ramp_follows_both_endpoints_and_the_clamped_product() {
        let mut code = [
            0xf4240102, 0xfa0006c0, 0xf4200300, 0xfa000000, 0xbf8cc07f,
            0xd504000c, 0x00000805, 0x0a161604, 0x7e26550c, 0x362026ff,
            0x7fffffff, 0xd488006a, 0x0001ff13, 0x204, 0x02182113,
            0x7d8422c1, 0xd5078010, 0x0002170c,
        ];
        assert_eq!(alpha_ramp(&bytes(&code)), Some(32));
        for i in [1, 5, 6, 7, 8, 12, 14, 17] {
            code[i] ^= 1;
            assert_eq!(alpha_ramp(&bytes(&code)), None);
            code[i] ^= 1;
        }
        assert_eq!(alpha_ramp(&bytes(&code[..17])), None);
    }

    #[test]
    fn normal_frame_tracks_the_scale_and_skips_projections() {
        let mut words = Vec::new();
        for i in 0..4 {
            if i == 3 {
                words.extend([0x7e085d03, 0x0e0a0900, 0x0e0c0901]); // only two components
                words.extend([0x200606ff, 0x38d1b717]); // max(1e-4, v3)
            }
            words.extend([
                0x7e085d03, // v4 = rsq(v3)
                0x0e0a0900, 0x0e0c0901, 0x0e0e0902, // v0..2 times v4
            ]);
        }
        words.push(0xbf810000);
        let find = |w: &[u32]| normal_frame(&crate::ir::build(&bytes(w), false, 16).unwrap());
        assert!(may_normalize_frame(&bytes(&words)));
        assert_eq!(find(&words), Some([0, 16, 32, 68]));
        words[2] = 0x7e080301; // overwrite v4 before the third multiply
        assert_eq!(find(&words), None);
        words[2] = 0x7e086b01; // rotations follow their own rule
        assert!(!may_normalize_frame(&bytes(&words)));
    }

    #[test]
    fn dissolve_follows_both_inputs_of_the_coverage_test() {
        let mut words = [
            0x7e026d01,             // v1 = cos(v1)
            0xbf800000,             // unrelated work
            0x0e1002ff, 0x47f90980, // v8 = 127507 * v1
            0x0e020e0f,             // v1 = s15 * v7, overwriting the cosine
            0x7e0e4108,             // v7 = fract(v8)
            0x0e100228,             // v8 = s40 * v1
            0x7c0c0f08,             // v8 >= v7
            0xbf810000,
        ];
        let find = |w: &[u32]| {
            let code = bytes(w);
            dissolve_cos(&crate::ir::build(&code, false, 32).unwrap(), &code)
        };
        assert_eq!(find(&words), Some(0));
        words[7] = 0x7c0c0f09; // compare an unscaled input
        assert_eq!(find(&words), None);
        words[7] = 0x7c0c0f08;
        words[6] = 0x0e100428; // only one scale
        assert_eq!(find(&words), None);
        words[6] = 0x0e100228;
        words[1] = 0x7e020302; // overwrite the cosine
        assert_eq!(find(&words), None);
    }

    #[test]
    fn tangent_pair_requires_a_shared_packed_angle() {
        let mut words = vec![
            0xcc20000e, 0x8c51e10e, // v14 = half(v14) * 0.5 - v20
            0x7e2a6b0e,             // sin(v14)
            0x7e286d0f,             // unrelated cos(v15)
        ];
        words.extend([0xbf800000; 52]); // other work before the cosine
        words.extend([0x7e286d0e, 0xbf810000]);
        let find = |w: &[u32]| tangent_rotation(&crate::ir::build(&bytes(w), false, 32).unwrap());
        assert!(may_rotate_tangent(&bytes(&words)));
        assert_eq!(find(&words), Some([8, 224]));
        words[3] = 0x7e1c030f; // overwrite v14 before the cosine
        assert_eq!(find(&words), None);
        words[3] = 0xbf800000;
        words[1] ^= 1 << 9; // multiplier is no longer 0.5
        assert!(!may_rotate_tangent(&bytes(&words)));
        assert_eq!(find(&words), None);
    }

    #[test]
    fn pose_precision_follows_the_middle_term_until_translation() {
        let mut words = vec![0x9318ff09, 336];
        for _ in 0..6 {
            words.extend([
                0xcc200015, 0x12020725, // v21 = v37 * half(v3)
                0x562a2724,             // v21 += v36 * v19
                0xcc20000a, 0x14560922, // v10 = v34 * half(v4) + v21
                0x0614430a,             // v10 += v33
            ]);
        }
        words.extend([0xe07c1000, 0x80000007, 0xbf810000]);
        let find = |words: &[u32]| pose_terms(&crate::ir::build(&bytes(words), false, 40).unwrap());
        assert!(pose_records(&bytes(&words)));
        assert_eq!(find(&words), Some([16, 40, 64, 88, 112, 136]));
        words[38] = 0xe07c2000; // indexed accessory output
        assert!(!pose_records(&bytes(&words)));
        words[6] ^= 1 << 18; // Z no longer reads the Y accumulator
        assert_eq!(find(&words), None);
    }

    #[test]
    fn pose_rotation_needs_all_four_scaled_components() {
        let mut words = [
            0x7e3a671d, 0x203a3aff, 0x358637bd, 0x7e3a551d,
            0x0e2a351d, 0x0e2e3f1d, 0x0e26411d, 0x0e2c431d,
        ];
        assert_eq!(rotation_scale(&bytes(&words)), Some(12));
        words[7] ^= 1;
        assert_eq!(rotation_scale(&bytes(&words)), None);
        assert_eq!(rotation_scale(&bytes(&words[..7])), None);
    }

    #[test]
    fn particle_emitters_require_a_complete_record_and_the_right_angle() {
        let mut code = vec![0x9338ff06, 1420, 0xd54b0006, 0x842e12ff, 0x33800000, 0x7e126b06];
        for offset in (0..96).step_by(16) {
            code.extend([0xe0782000 | offset, 0x8004140f]);
        }
        assert!(particle_emitter(&bytes(&code), false, true));
        assert!(!particle_emitter(&bytes(&code), false, false));
        code[4] = 0x3b360b60;
        assert!(particle_emitter(&bytes(&code), false, false));
        assert!(!particle_emitter(&bytes(&code), true, true));
        code.extend([0x9300ff07, 164]);
        assert!(particle_emitter(&bytes(&code), true, false));
        assert!(!particle_emitter(&bytes(&code), false, true));
        code[7] ^= 1;
        assert!(!particle_emitter(&bytes(&code), true, true));
        assert!(!particle_emitter(&bytes(&[0x9338ff06, 1420, 0x9300ff07, 164]), true, true));
    }

    #[test]
    fn ray_queues_require_a_shared_angle_and_track_the_water_weight() {
        let mut code = [
            0x7e286d12, 0x7e246b12, 0x0e1c1cff, 0x3fb8aa3b, 0x0e484544,
            0x7e1c4b0e, 0x0e1c1d22, 0xe0c82000, 0x80020607,
            0xe0c82000, 0x80020106, 0xe0c82000, 0x80000100,
        ];
        assert_eq!(shadow_tile(&bytes(&code)).0.unwrap().weight, Some(20));
        assert_eq!(shadow_tile(&bytes(&code[..11])).0, None);
        code[6] ^= 1 << 9;
        assert_eq!(shadow_tile(&bytes(&code)).0.unwrap().weight, None);
        code[0] ^= 1;
        assert_eq!(shadow_tile(&bytes(&code)).0, None);
    }

    #[test]
    fn packed_uv_follows_copies_to_the_sample_address() {
        let mut words = [
            0x7e2e_150b, 0x7e2c_150a, // convert v11 and v10 into v23 and v22
            0x7e42_0317, 0x7e44_0316, // copy into v33 and v34
            0xd711_000c, 0x0002_4521, // pack into v12
            0xf080_0308, 0x4065_080c, // sample 2D with a16
            0xbf81_0000,
        ];
        let find = |words: &[u32]| {
            let code = bytes(words);
            assert!(may_pack_uv(&code, &pixel_features(&code)));
            packed_uv(&crate::ir::build(&code, false, 40).unwrap())
        };
        assert!(!may_pack_uv(&bytes(&words[1..]), &pixel_features(&bytes(&words[1..]))));
        assert!(!may_pack_uv(&bytes(&words[..4]), &pixel_features(&bytes(&words[..4]))));
        assert_eq!(find(&words), Some([0, 4]));
        words[7] ^= 1; // sample from a different address
        assert_eq!(find(&words), None);
        words[7] ^= 1;
        words[3] ^= 1; // both components now come from v23
        assert_eq!(find(&words), None);
        words[3] ^= 1;
        words[2] = 0x7e42_0301; // a copy from an unrelated register
        assert_eq!(find(&words), None);
    }

    #[test]
    fn rgb_roots_follow_registers_through_the_full_precision_export() {
        let sqrt = |d: u32, s: u32| 0x7e00_6700u32 | (d << 17) | s;
        let sub = |d: u32, s: u32| 0x0800_00f2u32 | (d << 17) | (s << 9);
        let mut words = [
            sqrt(1, 0), sqrt(2, 1), sqrt(3, 2),
            sub(4, 1), sub(5, 2), sub(6, 3),
            sqrt(1, 4), sqrt(2, 5), sqrt(3, 6),
            0xbf81_0000,
        ];
        let mut patch = crate::native::ExportPatch { mrt: 2, offset: 9, code: vec![0xf800002f, 0x0402_0103] };
        let find = |words: &[u32], patch: &crate::native::ExportPatch| {
            let p = crate::ir::build(&bytes(words), false, 8).unwrap();
            deferred_roots(&p, patch)
        };
        assert_eq!(find(&words, &patch), Some([8, 32, 0, 24, 4, 28]));
        // A branch that doesn't touch the exported registers leaves
        // the same definition on both paths. Reassigning v2 on only
        // one path makes the whole RGB refinement ambiguous.
        let mut branched = words[..9].to_vec();
        branched.extend([0xbf84_0001, sqrt(7, 0), 0xbf81_0000]);
        patch.offset = 11;
        assert_eq!(find(&branched, &patch), Some([8, 32, 0, 24, 4, 28]));
        branched[10] = sqrt(2, 0);
        assert_eq!(find(&branched, &patch), None);
        // A loop back to the branch still reaches only the original writes.
        branched[10] = 0xbf82_fffe;
        assert_eq!(find(&branched, &patch), Some([8, 32, 0, 24, 4, 28]));
        // The entry may skip all the definitions.
        branched.insert(0, 0xbf84_000b);
        patch.offset = 12;
        assert_eq!(find(&branched, &patch), None);
        patch.offset = 9;
        patch.code[1] = 0x0402_0202;
        assert_eq!(find(&words, &patch), Some([4, 28, 4, 28, 4, 28]));
        patch.mrt = 1;
        assert_eq!(find(&words, &patch), None);
        patch.mrt = 2;
        // Reusing the source VGPR before the subtraction breaks the chain.
        words[3] = sub(2, 1);
        assert_eq!(find(&words, &patch), None);
        words[3] = sub(4, 1);
        words[4] ^= 1; // subtract from -1
        assert_eq!(find(&words, &patch), None);
    }


    fn pixel_pass() -> Vec<u32> {
        let mut code = vec![LOAD_RGBA];
        for i in 0..3 {
            code.extend([
                DECODE_THRESHOLD,
                0x060404ff,
                0x3d6147ae,
                0x100404ff,
                0x3f72a76f,
                0x7e044f02,
                0x100404ff,
                0x4019999a,
                0x7e144b02,
                0x8afe7e02,
                0x101404ff,
                0x3d9e8391,
            ]);
            code.extend(std::iter::repeat_n(0xbf800000, i));
        }
        for _ in 0..3 {
            code.extend([
                ENCODE_THRESHOLD,
                0x7e144f0a,
                0xbe8a03ff,
                0x3f870a3d,
                0x0e1414ff,
                0x3ed55555,
                0x7e144b0a,
                0xd54b001e,
                0x03fc150a,
                0xbd6147ae,
                0x8afe7e08,
                0x0e3c14ff,
                0x414eb852,
            ]);
        }
        code.push(STORE_RGBA);
        code
    }

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    #[test]
    fn mask_rounding_follows_the_join_and_packed_select() {
        let mut simple = [0xbf8c3f70, 0x7e080d04, 0x0e0808ff, 0x3b808081, 0xbf820005,
            0xbf8c3f70, 0x3608088f, 0x7e082304, 0x0e0808ff, 0x3d888889, 0x7e2e1504];
        assert!(shadow_tile(&bytes(&simple)).1);
        simple[10] ^= 1;
        assert!(!shadow_tile(&bytes(&simple)).1);

        let mut packed = [0xbf8c3f70, 0x7e080d04, 0x0e0808ff, 0x3b808081, 0x7e0a0304,
            0xbf82000b, 0xbf8c3f70, 0x360a088f, 0xd5480004, 0x02110904, 0x7e0a2305,
            0x7e082304, 0x0e0a0aff, 0x3d888889, 0x0e0808ff, 0x3d888889,
            0xbf800000, 0x360e0081, 0x7d840e80, 0x02080b04, 0x7e081504];
        assert!(shadow_tile(&bytes(&packed)).1);
        packed[5] -= 1;
        assert!(!shadow_tile(&bytes(&packed)).1);
        packed[5] += 1;
        packed[19] ^= 1 << 9;
        assert!(!shadow_tile(&bytes(&packed)).1);
    }

    #[test]
    fn volume_weight_tracks_registers_and_requires_one_minus_exp() {
        // max3 v5; mul v6, v3, v5; exp v7, v6; sub v15, 1.0, v7
        let words = [0xd5540005, 0x040a0300, 0x0e0c0b03, 0x7e0e4b06, 0x081e0ef2];
        let code = bytes(&words);
        assert_eq!(volume_weight(&code), Some(12));
        for n in 0..code.len() {
            assert_eq!(volume_weight(&code[..n]), None);
        }
        for (i, bit) in [(0, 16), (2, 9), (3, 0), (4, 9), (4, 0)] {
            let mut changed = words;
            changed[i] ^= 1 << bit;
            assert_eq!(volume_weight(&bytes(&changed)), None);
        }
    }

    #[test]
    fn tracks_only_log_and_exp_across_scheduling_and_register_changes() {
        let mut code = pixel_pass();
        code[6] = 0x7efe4fff;
        let rgb = round_trip(&bytes(&code)).unwrap();
        for (i, w) in code.iter().enumerate() {
            assert_eq!(
                rgb.contains(i * 4),
                matches!(w & 0xfe01ff00, 0x7e004f00 | 0x7e004b00)
            );
        }
    }

    #[test]
    fn saturation_requires_the_same_maximum_and_both_product_inputs() {
        let mut words = [
            0x08bc8d5d,             // v94 = v93 - v70
            0x06bebaff, 0x2edbe6ff, // v95 = 1e-10 + v93
            0x7e88555f,             // v68 = rcp(v95)
            0xbf8c3f70,
            0x0ec8895e,             // v100 = v94 * v68
        ];
        assert!(saturation_reciprocal(&bytes(&words), 12));
        for (i, mask) in [(0, 1), (1, 512), (2, 1), (3, 1), (5, 1), (5, 512)] {
            words[i] ^= mask;
            assert!(!saturation_reciprocal(&bytes(&words), 12));
            words[i] ^= mask;
        }
    }

    #[test]
    fn deferred_color_allows_matching_scalar_reloads_in_both_arms() {
        let mut code = [
            0xf4200006, 0xfa000120, 0xbf8cc07f,
            0xd503001f, 0xff, 0x3d6147ae, 0x0e3e3eff, 0x3f72a76f,
            0x7e3e4f1f, 0x0e3e3eff, 0x4019999a, 0x7e3e4b1f, 0xbf820007,
            0xf4200006, 0xfa000120, 0xbf8cc07f,
            0xd507001f, 0xff, 0x3d9e8391, 0xbf800000,
        ];
        assert_eq!(material_log(&bytes(&code), 12), Some(32));
        code[12] = 0xbf820006;
        assert_eq!(material_log(&bytes(&code), 12), Some(32));
        for i in [0, 1, 2, 13, 14, 15, 16, 17, 18] {
            code[i] ^= 1;
            assert_eq!(material_log(&bytes(&code), 12), None);
            code[i] ^= 1;
        }
    }

    #[test]
    fn histogram_scales_follow_both_reciprocals() {
        let mut w = [0; 20];
        w[2] = 0x7e125436;
        w[7] = 0x7e185437;
        w[10] = 0xf0001608;
        w[18] = 0x0e1e1210;
        w[19] = 0x0e121811;
        assert_eq!(histogram_depth(&bytes(&w)), Some([8, 28]));
        assert_eq!(histogram_depth(&bytes(&w[2..])), Some([0, 20]));
        for i in [2, 7, 10, 18, 19] {
            w[i] ^= 1;
            assert_eq!(histogram_depth(&bytes(&w)), None);
            w[i] ^= 1;
        }
    }

    #[test]
    fn histogram_means_require_bin_and_clamped_range_powers() {
        let mut w = [
            0x322bcc77, 0x0e040505, 0x02040480, 0x7d840080, 0x7e044f02,
            0x0e040503, 0xd5040003, 0x0000100a, 0x7e044b02,
            0x7e0e4f03, 0x0e0a0b07, 0xd5040007, 0x00002815, 0xd5a58005, 0x00000105,
        ];
        assert!(histogram_luminance(&bytes(&w)));
        for i in [0, 2, 4, 8, 10, 13, 14] {
            w[i] ^= 1;
            assert!(!histogram_luminance(&bytes(&w)));
            w[i] ^= 1;
        }
        assert!(!histogram_luminance(&bytes(&w[..14])));
    }

    #[test]
    fn vector_color_tracks_the_interpolated_attribute_and_both_arms() {
        let mut code = Vec::new();
        for ch in 0..3 {
            code.extend([
                0xc85c0400 | ch << 8, 0xc85d0401 | ch << 8, 0x7c222eff, DECODE_THRESHOLD,
                0x062e2eff, 0x3d6147ae, 0x0e2e2eff, 0x3f72a76f, 0x7e2e4f17, 0x0e2e2eff,
                0x4019999a, 0x7e944b17, 0x8a7e7e03, 0x0e942eff, 0x3d9e8391,
            ]);
        }
        assert_eq!(vector_srgb(&bytes(&code), true), Some([32, 92, 152]));
        assert_eq!(vector_srgb(&bytes(&code[2..]), false), Some([24, 84, 144]));
        assert_eq!(vector_srgb(&bytes(&code[2..]), true), None);
        for (i, bit) in [(1, 18), (2, 9), (8, 0), (11, 17), (13, 9), (16, 10), (30, 8)] {
            code[i] ^= 1 << bit;
            assert_eq!(vector_srgb(&bytes(&code), true), None);
            code[i] ^= 1 << bit;
        }
        code[12] = 0x8afe7e00;
        assert_eq!(vector_srgb(&bytes(&code), true), Some([32, 92, 152]));
    }

    #[test]
    fn deferred_material_requires_both_arms_for_every_channel() {
        let mut code = [0u32; 53];
        for i in [2, 21, 39] {
            code[i - 1] = DECODE_THRESHOLD;
            code[i..i + 13].copy_from_slice(&[
                0xd503001c, 0x000000ff, 0x3d6147ae, 0x0e3838ff, 0x3f72a76f,
                0x7e384f1c, 0x0e3838ff, 0x4019999a, 0x7e404b1c, 0xbf820003,
                0xd5070020, 0x000000ff, 0x3d9e8391,
            ]);
        }
        assert_eq!(deferred_srgb(&bytes(&code)), Some([28, 104, 176]));
        for i in [2 + 5, 21 - 1, 21 + 7, 39 + 10, 39 + 11] {
            code[i] ^= 1;
            assert_eq!(deferred_srgb(&bytes(&code)), None);
            code[i] ^= 1;
        }
        assert_eq!(deferred_srgb(&bytes(&code[..51])), None);
    }

    #[test]
    fn requires_complete_rgb_transfer_and_image_access() {
        let mut code = pixel_pass();
        let b = bytes(&code);
        for end in 0..b.len() {
            assert_eq!(round_trip(&b[..end]), None);
        }
        for i in [0, 6, 8, 9, 41, 45, 46, code.len() - 1] {
            let saved = code[i];
            code[i] = 0;
            assert_eq!(round_trip(&bytes(&code)), None);
            code[i] = saved;
        }
    }

    #[test]
    fn occlusion_requires_projected_minimum_and_tile_reduction() {
        let mut code = [
            0x0a141215, 0x7e14550a, 0x0e121509, 0x1e1e1f09,
            0xd8d4201f, 0x02000004, 0xd8d4041f, 0x03000002,
        ];
        assert!(occlusion_depth(&bytes(&code)));
        for i in [0, 1, 2, 3, 4, 6] {
            let mask = if i == 3 { 1 } else { 1 << 17 };
            code[i] ^= mask;
            assert!(!occlusion_depth(&bytes(&code)));
            code[i] ^= mask;
        }
    }

    #[test]
    fn projected_depth_requires_the_reciprocal_as_the_scale_input() {
        let mut code = [
            0x7e1e550f, 0xd54b0023, 0x03c84f23, 0x5658461d, 0xbf8cc07f, 0x565a4612, 0x5656460f,
            0x0e1e1e0c,
        ];
        assert!(projected_depth(&bytes(&code), 0));
        assert!(!projected_depth(&bytes(&code[..7]), 0));
        code[7] ^= 1 << 9;
        assert!(!projected_depth(&bytes(&code), 0));
        code[7] ^= 1 << 9;
        code[2] = 0;
        assert!(!projected_depth(&bytes(&code), 0));
    }
    #[test]
    fn scale_must_read_the_reciprocal_result() {
        let mut octa = [0xd5030207, 0x27b07, 0x7e1c5507, 0xe101d3c, 0xd5078009];
        assert!(normal_reciprocal(&bytes(&octa), 8));
        octa[3] ^= 1 << 9;
        assert!(!normal_reciprocal(&bytes(&octa), 8));
        let camera = [0x08040513, 0x7e045502, 0x106e0400];
        assert!(normal_reciprocal(&bytes(&camera), 4));
    }

    #[test]
    fn all_three_components_must_use_the_same_inverse_length() {
        let scale = |dest| (7u32 << 25) | (dest << 17) | (dest << 9) | 0x110u32;
        let mut code = [
            0x7e205d10,
            0xbf800000,
            scale(48u32),
            scale(46u32),
            scale(47u32),
            0x56406736,
        ];
        assert!(normal_length(&bytes(&code), 0));
        assert!(!normal_length(&bytes(&code[..5]), 0));
        code[3] ^= 1;
        assert!(!normal_length(&bytes(&code), 0));
    }

    #[test]
    fn normalization_must_read_a_sum_of_squares() {
        for mut dot in [
            vec![0x3e0e0904, 0x3e0e0b05, 0x7e0e5d07],
            vec![0x564a2713, 0x564a3d1e, 0x7e3e5d25, 0xd5040025],
        ] {
            assert!(normal_length(&bytes(&dot), 8));
            dot[2] ^= 1;
            assert!(!normal_length(&bytes(&dot), 8));
        }
    }
}

/// The noise sum adds fract(sin(turns) * 43758.55) terms. An error
/// in the sine can wrap a term across zero and move a LUT lookup.
/// Follow the actual values so unrelated sines keep the native path.
pub(super) fn noise_sines(p: &crate::ir::Program, code: &[u8]) -> Vec<usize> {
    use crate::ir::Reg;
    const SCALE: u32 = 43758.547f32.to_bits();
    if !code.as_chunks::<4>().0.contains(&SCALE.to_le_bytes()) { return Vec::new(); }
    let mut sites = Vec::new();
    // A conditional postprocessing pass uses the same sum. Follow
    // each block independently so a disabled pass pays no shader cost.
    for b in &p.blocks {
        let mut sums = Vec::new();
        for (j, i) in b.insts.iter().enumerate() {
            let prior = &b.insts[..j];
            if i.machine.words[0] & 0xfe01ff00 == 0x7e004100 // v_fract_f32 from a VGPR
                && let Some(mul) = vgpr_source(prior, i, i.machine.words[0] as u8)
                && mul.machine.words[0] & 0xfe0001ff == 0x0e0000ff
                && mul.machine.words[1] == SCALE
                && let Some(sine) = vgpr_source(prior, mul, (mul.machine.words[0] >> 9) as u8)
                && sine.name() == "v_sin_f32"
                && let Some(&(Reg::V(_), out)) = i.writes.first()
            {
                sums.push((out, Some(sine.machine.offset)));
            } else if i.name() == "v_add_f32" && !sums.is_empty() {
                let mut terms = i.reads.iter().filter_map(|&(_, v)| sums.iter().find(|&&(x, _)| x == v));
                if let (Some(a), Some(b)) = (terms.next(), terms.next())
                    && let Some(&(Reg::V(_), out)) = i.writes.first()
                {
                    sites.extend(a.1);
                    sites.extend(b.1);
                    sums.push((out, None));
                }
            }
        }
    }
    sites
}

#[test]
fn noise_requires_added_fractional_sines() {
    let mut words = [0x7e086b04u32, 0x7e0a6b05, 0x0e0808ff, 0x472aee8c,
        0x0e0a0aff, 0x472aee8c, 0x7e084104, 0x7e0a4105, 0x06080905, 0xbf810000];
    let find = |w: &[u32]| {
        let code: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut sites = noise_sines(&crate::ir::build(&code, true, 8).unwrap(), &code);
        sites.sort_unstable();
        sites
    };
    assert_eq!(find(&words), [0, 4]);
    // A branch can skip the noise pass and go directly to s_endpgm.
    let conditional = [&[0xbf84_0009u32][..], &words].concat();
    assert_eq!(find(&conditional), [4, 8]);
    words[5] = 1f32.to_bits();
    assert!(find(&words).is_empty());
    words[5] = 0x472aee8c;
    words[8] = 0x06080906; // second term is unrelated
    assert!(find(&words).is_empty());
}

/// The shallow-water integrator clamps both velocity components to
/// ±cell_size / (2 * dt). Follow the bound back to the reciprocal of dt
/// so the neighboring pressure and gravity calculations stay unchanged.
pub(super) fn velocity_reciprocal(p: &crate::ir::Program) -> Option<usize> {
    for b in &p.blocks {
        for (j, clamp) in b.insts.iter().enumerate() {
            let w = &clamp.machine.words;
            if w[0] & 0xffffff00 != 0xd5570000 { continue; } // v_med3_f32
            let bound = (w[1] >> 9) & 255;
            let src = 256 | bound;
            // median(value, -bound, bound)
            if w[1] & !511 != (0x40000000 | src << 9 | src << 18) { continue; }
            let prior = &b.insts[..j];
            if let Some(mul) = vgpr_source(prior, clamp, bound as u8)
                && mul.machine.words[0] & 0xffffff00 == 0xd5070000 // v_mul_legacy_f32
                && mul.machine.words[1] & 0xfffc0180 == 0x18000000 // scalar * vector, div:2
                && mul.machine.words[1] & 0x20000 != 0
                && let Some(rcp) = vgpr_source(prior, mul, (mul.machine.words[1] >> 9) as u8)
                && rcp.machine.words[0] & 0xfe01ff00 == 0x7e005500 // v_rcp_f32
            {
                return Some(rcp.machine.offset);
            }
        }
    }
    None
}

#[test]
fn velocity_limit_follows_the_scaled_reciprocal() {
    let mut words = [0x7e005403u32, 0x7e1e550c, 0xd5070006, 0x18021e02,
        0xd5570000, 0x441a0d00, 0xbf810000];
    let find = |w: &[u32]| {
        let code: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        velocity_reciprocal(&crate::ir::build(&code, true, 24).unwrap())
    };
    assert_eq!(find(&words), Some(4));
    assert_eq!(find(&words[1..]), Some(0));
    words[5] ^= 1 << 9; // different lower and upper bounds
    assert_eq!(find(&words), None);
    words[5] ^= 1 << 9;
    words[3] ^= 1 << 9; // bound no longer reads the reciprocal
    assert_eq!(find(&words), None);
}

/// Recognize a 2D fract hash feeding an integer particle seed. Both axes
/// are scaled by 0.1031, wrapped and biased by 33.33 before mixing.
/// The final fractional part is quantized to a 16-bit integer.
pub(super) fn particle_seed(code: &[u8]) -> Option<[usize; 2]> {
    let dst = |w: u32| (w >> 17) & 255;
    let src = |w: u32| (w >> 9) & 255;
    let mut axes = [0; 2];
    let mut count = 0;
    for pc in (0..code.len()).step_by(4) {
        let w = at(code, pc);
        if w & 0xfe0001ff != 0x0e0000ff { continue; } // mul_legacy with literal
        match at(code, pc + 4) {
            0x3dd32618 => {
                let Some(fract) = (pc + 8..pc + 72).step_by(4).find(|&f| {
                    at(code, f) & 0xfe01ffff == 0x7e004100 | dst(w)
                }) else { continue };
                if (fract + 4..fract + 68).step_by(4).any(|a| {
                    at(code, a) & 0xfe01ffff == 0x060000ff | (dst(at(code, fract)) << 9)
                        && at(code, a + 4) == 0x420551ec
                }) {
                    axes[0] = axes[1];
                    axes[1] = pc;
                    count += 1;
                }
            }
            0x477fff00 if count >= 2 && pc - axes[0] <= 256
                && src(at(code, axes[0])) != src(at(code, axes[1]))
                && at(code, pc - 4) & 0xfe01ff00 == 0x7e004100
                && dst(at(code, pc - 4)) == src(w)
                && at(code, pc + 8) & 0xfe01ffff == 0x7e001100 | dst(w) =>
            {
                return Some(axes);
            }
            _ => {}
        }
    }
    None
}

/// Trace coordinate arithmetic through SSA joins. Stop at loads and skip
/// preservation reads for inactive lanes so unrelated math stays cheap.
pub(super) fn seed_inputs(p: &crate::ir::Program, axes: [usize; 2]) -> Vec<usize> {
    use crate::ir::{Inst, Reg, Value};
    #[derive(Clone, Copy)]
    enum Source<'a> {
        Op(&'a Inst),
        Join(&'a [Value]),
    }
    // Index SSA definitions once. Follow only the two coordinate trees,
    // including the accumulator of an in-place position update.
    let mut defs = Vec::new();
    let mut pending = Vec::new();
    let mut define = |v: Value, source| {
        let n = v.0 as usize;
        if n >= defs.len() { defs.resize(n + 1, None); }
        defs[n] = Some(source);
    };
    for b in &p.blocks {
        for phi in &b.phis {
            define(phi.value, Source::Join(&phi.args));
        }
        for i in &b.insts {
            if axes.contains(&i.machine.offset)
                && let Some(v) = i.read(Reg::V((i.machine.words[0] >> 9) as u8))
            {
                pending.push((v, true));
            }
            if i.name().starts_with("v_") {
                for &(r, v) in &i.writes {
                    if matches!(r, Reg::V(_)) { define(v, Source::Op(i)); }
                }
            }
        }
    }
    let mut seen = vec![0u8; defs.len()];
    let mut sites = Vec::new();
    while let Some((v, position)) = pending.pop() {
        let n = v.0 as usize;
        let Some(&Some(source)) = defs.get(n) else { continue };
        // A shared intermediate can also be a final position on another path.
        let level = if position { 2 } else { 1 };
        if seen[n] >= level { continue; }
        seen[n] = level;
        match source {
            Source::Join(args) => pending.extend(args.iter().map(|&arg| (arg, position))),
            Source::Op(i) => {
                if matches!(i.name(), "v_log_f32" | "v_exp_f32" | "v_rsq_f32" | "v_rcp_f32")
                    || (position && matches!(i.name(), "v_fma_f32" | "v_fmac_f32"))
                {
                    sites.push(i.machine.offset);
                }
                for r in super::made::operands(p, i) {
                    if let Reg::V(_) = r && let Some(src) = i.read(r) {
                        let acc = position && i.name() == "v_fmac_f32" && i.write(r).is_some();
                        pending.push((src, acc));
                    }
                }
            }
        }
    }
    sites
}
