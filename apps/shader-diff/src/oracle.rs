//! The reference asks the host GPU to sample images and calculate LOD
//! through [`interp::Memory::sample`]. For mipmapped or anisotropic pixel
//! samples of 2D images, arrays and volumes, preserve the original quads.
//! For `image_sample_l` and `image_sample_lz`, pass the explicit mip level.
//! Other filtered queries supply gradients. [`sample_grad_cs`] runs on
//! the same device as the translation with the image and sampler bound
//! as in [`diff::host::run_with`]. A process has one such sampler at a
//! time ([`set`]). Without one the reference refuses implicit samples.
//!
//! What the reference and the translation then share, unverified: how the
//! host views the T# (format, levels, slices) and makes a sampler of the S#
//! (the translation's decode, [`shaders::emit::StaticSampler::from_words`]),
//! and the host's sampling itself, a stand-in for the console's.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::interp;

/// What samples for the reference: a [`interp::Sample`] of the image whose
/// bytes (its levels one after another, as the world holds them) it is given.
pub type Sampler = Box<dyn FnMut(&interp::Sample, &[u8]) -> Result<Vec<[f32; 4]>, String> + Send>;

/// The process's sampler, how many samples it was asked for, and what it
/// answered, by the question's hash (a world's reference runs ask the same
/// again and again).
static SAMPLER: Mutex<Option<(Sampler, u64, HashMap<[u8; 32], Vec<[f32; 4]>>)>> = Mutex::new(None);

/// When the process's sampler stops answering what it has not answered before ([`until`]).
static UNTIL: Mutex<Option<std::time::Instant>> = Mutex::new(None);

/// Makes the process's sampler refuse, from `t` on, what it has not answered before (the
/// fuzz's time, which a copy's samples would pass by hours in a loop of them); `None`: never.
pub fn until(t: Option<std::time::Instant>) {
    *UNTIL.lock().unwrap_or_else(|e| e.into_inner()) = t;
}

/// Makes `sampler` the process's, or with `None` takes it away.
pub fn set(sampler: Option<Sampler>) {
    *SAMPLER.lock().unwrap_or_else(|e| e.into_inner()) = sampler.map(|s| (s, 0, HashMap::new()));
}

/// How many samples the process's sampler has been asked for since it was set.
pub fn asked() -> u64 {
    SAMPLER.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map_or(0, |s| s.1)
}

/// [`interp::Memory::sample`] by the process's sampler, of the image whose
/// bytes are `image`: `None` if there is none.
pub fn sample(s: &interp::Sample, image: &[u8]) -> Option<Result<Vec<[f32; 4]>, String>> {
    if s.lanes.is_empty() {
        let guard = SAMPLER.lock().unwrap_or_else(|e| e.into_inner());
        return guard.as_ref().map(|_| Ok(Vec::new()));
    }
    // Hash outside the global lock so parallel interpreter workers do not
    // serialize on BLAKE3 over full texture buffers.
    let mut h = blake3::Hasher::new();
    let words = interp::encode_image_descriptor(&s.image).into_iter().chain(interp::encode_sampler_descriptor(&s.sampler));
    h.update(&[u8::from(s.lod), s.gather.map_or(0, |c| c + 1), u8::from(s.compare), u8::from(s.implicit), u8::from(s.explicit_level)]);
    h.update(&s.texel_offset.map(|x| x as u8));
    let floats = s.lanes.iter().flat_map(|l| l.at.into_iter().chain(l.dx).chain(l.dy).chain([l.reference, l.level])).map(f32::to_bits);
    for w in words.chain(floats) {
        h.update(&w.to_le_bytes());
    }
    h.update(image);
    let key = *h.finalize().as_bytes();

    let mut guard = SAMPLER.lock().unwrap_or_else(|e| e.into_inner());
    let (sampler, asked, known) = guard.as_mut()?;
    *asked += 1;
    if let Some(v) = known.get(&key) {
        return Some(Ok(v.clone()));
    }
    if UNTIL.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|t| std::time::Instant::now() >= t) {
        return Some(Err("the sampler's time is up".to_owned()));
    }
    let v = sampler(s, image);
    if let Ok(v) = &v {
        known.insert(key, v.clone());
    }
    Some(v)
}

/// A compute shader of 64 threads a group that samples with gradients
/// (`SampleGrad`) the texture of DXIL resource kind `kind` (1 1D, 2 2D, 4 3D,
/// 5 cube, 6 1D array, 7 2D array) at view heap index 0 with the sampler at sampler
/// heap index 0: thread t takes 12 floats at byte 48t of the raw view at
/// index 1 (the coordinates, x, y, then z or the slice; their gradients
/// across x, then across y; 3 unused, each kept to what the kind has) and
/// writes the four channels to byte 16t of the raw view at index 2.
///
/// With `implicit`, four consecutive threads hold the original 2D quad.
/// Sample derives the mip from those coordinates and ignores the gradients.
/// With `explicit_level`, use SampleLevel directly. A zero-gradient SampleGrad
/// can select a different texel for a nonfinite volume coordinate.
///
/// With `gather`, in place of sampling, the four texels of that channel at level 0
/// (`TextureGather`), the gradients unused; with `compare`, each texel compared with
/// the thread's tenth float, then filtered, at level 0 (`SampleCmpLevelZero`, of a
/// comparison sampler).
///
/// With `lod`, in place of sampling, the level of detail of those gradients
/// (`CalculateLevelOfDetail`): clamped, then not, in the first two channels.
/// Thread t is then quad lane t % 4 of lane t / 4, at 0 in the top left
/// (the derivatives alone set the level), the gradient across x in the top
/// right, across y in the bottom left, and their sum in the bottom right.
#[cfg(windows)]
fn sample_grad_cs(kind: u8, explicit_level: bool, implicit: bool, lod: bool, gather: Option<u8>, compare: bool, offset: [i8; 3]) -> shaders::emit::HostShader {
    use shaders::emit::bitcode::{Attr, Bin, Cast, Term, V, pred};
    use shaders::emit::shader::{Shader, flags};
    let mut s = Shader::new(false);
    s.threads = Some([64, 1, 1]);
    s.flags |= flags::RAW_BUFFERS;
    let b = s.entry;
    let (i32t, f32t) = (s.t.i32, s.t.f32);
    let (coords, spatial) = match kind {
        1 => (1, 1),
        2 | 6 => (2, 1 + usize::from(kind == 2)),
        _ => (3, 2 + usize::from(matches!(kind, 4 | 5))),
    };
    let (at0, at1, at2) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
    let texture = s.heap_handle(b, at0, false, false, (u32::from(kind), 0x409));
    let sampler = s.heap_handle(b, at0, true, false, (14 | if compare { 0x8000 } else { 0 }, 0));
    let input = s.heap_handle(b, at1, false, false, (11, 0));
    let output = s.heap_handle(b, at2, false, false, (11 | 0x1000, 0));
    let thread = s.op(b, "threadId.i32", Attr::ReadNone, i32t, 93, &[at0]);
    let two = s.m.i32(2);
    let t = if lod { s.m.bin(b, Bin::LShr, thread, two) } else { thread };
    let ret = s.m.named_struct("dx.types.ResRet.i32", vec![i32t; 5]);
    let (iu, fu, mask, align) = (s.m.undef(i32t), s.m.undef(f32t), s.m.i8(0xF), s.m.i32(4));
    let mut floats = Vec::new();
    for k in 0..3 {
        let stride = s.m.i32(48);
        let at = s.m.bin(b, Bin::Mul, t, stride);
        let off = s.m.i32(16 * k);
        let at = s.m.bin(b, Bin::Add, at, off);
        let r = s.op(b, "rawBufferLoad.i32", Attr::ReadOnly, ret, 139, &[input, at, iu, mask, align]);
        for c in 0..4 {
            let x = s.m.extract(b, r, c);
            floats.push(s.m.cast(b, Cast::Bitcast, x, f32t));
        }
    }
    let sixteen = s.m.i32(16);
    let at = s.m.bin(b, Bin::Mul, thread, sixteen);
    let mut store = vec![output, at, iu];
    if lod {
        let (zero, one, three, fzero) = (s.m.i32(0), s.m.i32(1), s.m.i32(3), s.m.f32(0));
        let j = s.m.bin(b, Bin::And, thread, three);
        let across = |s: &mut Shader, bit: V, from: usize| -> Vec<V> {
            let set = s.m.bin(b, Bin::And, j, bit);
            let on = s.m.cmp(b, pred::NE, set, zero);
            (0..3).map(|k| s.m.select(b, on, floats[from + k], fzero)).collect()
        };
        let (x, y) = (across(&mut s, one, 3), across(&mut s, two, 6));
        let c: Vec<V> = (0..3).map(|k| if k < spatial { s.m.bin(b, Bin::Add, x[k], y[k]) } else { fu }).collect();
        for clamped in [true, false] {
            let clamped = s.m.bool(clamped);
            let l = s.op(b, "calculateLOD.f32", Attr::ReadOnly, f32t, 81, &[texture, sampler, c[0], c[1], c[2], clamped]);
            store.push(s.m.cast(b, Cast::Bitcast, l, i32t));
        }
        store.extend([s.m.i32(0); 2]);
    } else {
        let mut args = vec![texture, sampler];
        args.extend((0..4).map(|k| if k < coords { floats[k] } else { fu }));
        let (name, opcode) = if let Some(c) = gather {
            args.extend([iu, iu, s.m.i32(c.into())]);
            ("textureGather.f32", 73)
        } else if compare {
            args.extend([iu, iu, iu, floats[9]]);
            ("sampleCmpLevelZero.f32", 65)
        } else {
            for (k, x) in offset.into_iter().enumerate() {
                args.push(if offset != [0; 3] && k < spatial { s.m.i32(x as u32) } else { iu });
            }
            if explicit_level {
                args.push(floats[10]);
                ("sampleLevel.f32", 62)
            } else if implicit {
                args.push(fu);
                ("sample.f32", 60)
            } else {
                for at in [3, 6] {
                    args.extend((0..3).map(|k| if k < spatial { floats[at + k] } else { fu }));
                }
                args.push(fu);
                ("sampleGrad.f32", 63)
            }
        };
        let res_ret = s.t.res_ret;
        let r = s.op(b, name, Attr::ReadOnly, res_ret, opcode, &args);
        for c in 0..4 {
            let x = s.m.extract(b, r, c);
            store.push(s.m.cast(b, Cast::Bitcast, x, i32t));
        }
    }
    store.extend([mask, align]);
    let void = s.t.void;
    s.op(b, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &store);
    s.m.terminate(b, Term::Ret);
    shaders::emit::HostShader { stage: shaders::native::HwStage::Cs, ..shaders::emit::host::stub_shader(s.finish()) }
}

/// The devices of [`on`] and their pipelines, by kind of image, made when
/// first asked and kept for the process: a device made for each program
/// grows the process by what the driver keeps of it.
#[cfg(windows)]
type Devices = Vec<(bool, shaders::emit::host::Host, HashMap<(u16, [i8; 3]), (shaders::emit::HostShader, crate::diff::host::Pipeline)>)>;
#[cfg(windows)]
static DEVICES: Mutex<Devices> = Mutex::new(Vec::new());

/// The sampler of WARP, or of the card: each [`interp::Sample`] one
/// dispatch of [`sample_grad_cs`] (a thread a lane, a quad
/// a lane for a level of detail),
/// in a world of the image (its T# the sample's, viewed whole), the lanes'
/// coordinates and gradients, and the sampler (the sample's S#, at index
/// 0). The device is made when first asked ([`DEVICES`]).
#[cfg(windows)]
pub fn on(warp: bool) -> Sampler {
    calibrated(device_sampler(warp))
}

// A 16 by 32 image with the mip number in every texel. Each derivative
// covers two texels on one axis. The second quad exchanges dv/dx and
// du/dy, so a transposed SampleGrad must also pass the inverse check.
// Observed on RTX PRO 6000 under Wine despite correct Grad operands in
// SPIR-V. Probe the actual compute pipeline independently of the title.
#[cfg(any(windows, test))]
fn gradient_order(raw: &mut Sampler, ty: u8, offset: [i8; 3]) -> Result<bool, String> {
    use interp::{ImageDescriptor, Sample, SampleLane, SamplerDescriptor};
    let image = ImageDescriptor {
        base: crate::diff::BUFFER_ADDRESS, format: 22, ty, width: 16, height: 32,
        max_mip: 2, last_level: 2, dst_sel: [4, 5, 6, 7], ..Default::default()
    };
    let bytes: Vec<_> = (0..=2).flat_map(|m| std::iter::repeat_n(m as f32, (16 >> m) * (32 >> m)))
        .flat_map(f32::to_le_bytes).collect();
    let sampler = SamplerDescriptor { mip_filter: 2, max_lod: 4 << 8, ..Default::default() };
    let mut lanes = vec![SampleLane { at: [0.5, 0.5, 0.0], ..Default::default() }; 4];
    lanes[0].dx[0] = 0.125;
    lanes[1].dx[1] = 0.0625;
    lanes[2].dy[0] = 0.125;
    lanes[3].dy[1] = 0.0625;
    lanes.extend_from_within(..);
    for lane in &mut lanes[4..] {
        std::mem::swap(&mut lane.dx[1], &mut lane.dy[0]);
    }
    let probe = Sample { image, sampler, lanes, texel_offset: offset, ..Default::default() };
    let mips: Vec<_> = raw(&probe, &bytes)?.iter().map(|c| c[0]).collect();
    match mips.as_slice() {
        [1., 1., 1., 1., 1., 0., 2., 1.] => Ok(false),
        [1., 0., 2., 1., 1., 1., 1., 1.] => Ok(true),
        _ => Err(format!("unexpected SampleGrad mip levels {mips:?}")),
    }
}

#[cfg(any(windows, test))]
fn calibrated(mut raw: Sampler) -> Sampler {
    let mut orders = HashMap::new();
    Box::new(move |s, image| {
        if matches!(s.image.ty, 9 | 13) && !s.implicit && !s.lod && !s.compare && s.gather.is_none()
            && s.image.last_level > s.image.base_level && s.sampler.mip_filter != 0
        {
            let transpose = orders.entry((s.image.ty, s.texel_offset))
                .or_insert_with(|| gradient_order(&mut raw, s.image.ty, s.texel_offset)).clone()?;
            if transpose {
                let mut adjusted = s.clone();
                for lane in &mut adjusted.lanes {
                    std::mem::swap(&mut lane.dx[1], &mut lane.dy[0]);
                }
                return raw(&adjusted, image);
            }
        }
        raw(s, image)
    })
}

#[cfg(windows)]
fn device_sampler(warp: bool) -> Sampler {
    use crate::diff::{BUFFER_ADDRESS, Buffer, ImageUse, Kind, View, World, host};
    let mut transfers = host::SampleTransfers::default();
    Box::new(move |s: &interp::Sample, image: &[u8]| {
        let mut devices = DEVICES.lock().unwrap_or_else(|e| e.into_inner());
        if !devices.iter().any(|d| d.0 == warp) {
            devices.push((warp, shaders::emit::host::adapter(warp)?, HashMap::new()));
        }
        let (_, host, pipelines) = devices.iter_mut().find(|d| d.0 == warp).expect("made");
        let (kind, dim) = match s.image.ty {
            8 => (1, 0),
            9 => (2, 1),
            10 => (4, 2),
            11 => (5, 3),
            12 => (6, 4),
            13 => (7, 5),
            ty => return Err(format!("a T# of type {ty}")),
        };
        // The image as the world holds it, viewed whole, as the
        // translation's view of it is.
        let d = &s.image;
        let layout = interp::ImageLayout::of(d)?;
        let size: usize = (0..=u32::from(d.max_mip)).map(|m| layout.level_bytes(m)).sum();
        if (d.base_level, d.last_level, d.base_array, d.min_lod) != (0, d.max_mip, 0, 0) || image.len() != size {
            return Err("a T# not of a world's image, whole".to_owned());
        }
        if s.implicit && (!matches!(kind, 2 | 4 | 7) || s.lod || s.compare || s.gather.is_some() || s.lanes.len() % 4 != 0) {
            return Err("implicit samples require complete pixel quads".to_owned());
        }
        let (shader, pipeline) = match pipelines.entry((u16::from(kind | s.gather.map_or(0, |c| c + 1) << 4 | u8::from(s.lod) << 7) | u16::from(s.compare) << 8 | u16::from(s.implicit) << 9 | u16::from(s.explicit_level) << 10, s.texel_offset)) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let shader = sample_grad_cs(kind, s.explicit_level, s.implicit, s.lod, s.gather, s.compare, s.texel_offset);
                let pipeline = host::pipeline(host, &shader, None)?;
                e.insert((shader, pipeline))
            }
        };
        let threads = if s.lod { 4 } else { 1 };
        let groups = (threads * s.lanes.len()).div_ceil(64);
        let mut input: Vec<u8> = s.lanes.iter().flat_map(|l| l.at.into_iter().chain(l.dx).chain(l.dy).chain([l.reference, l.level, 0.0])).flat_map(f32::to_le_bytes).collect();
        input.resize(groups * 64 * 48 / threads, 0);
        let buffer = |k: u64, bytes: Vec<u8>| Buffer { address: BUFFER_ADDRESS + (k << 24), bytes: bytes.into(), label: String::new(), image: None };
        let texture = ImageUse { dim, floats: true, integers: false, filtered: true, compare: s.compare, atomic: 0, channels: 1, other: None };
        let w = World {
            seed: 0,
            groups: [groups as u32, 1, 1],
            buffers: vec![
                Buffer { address: s.image.base, bytes: image.to_vec().into(), label: String::new(), image: Some(s.image) },
                buffer(1, input),
                buffer(2, vec![0; groups * 64 * 16]),
            ],
            views: vec![
                View { buffer: 0, kind: Kind::Image(texture), uav: false },
                View { buffer: 1, kind: Kind::Raw, uav: false },
                View { buffer: 2, kind: Kind::Raw, uav: true },
            ],
            tables: Vec::new(),
            heap: vec![Some(0), Some(1), Some(2)],
            roots: Vec::new(),
            constants: Vec::new(),
            drawn: None,
            samplers: vec![(0, s.sampler)],
        };
        let out = host::sample_output(host, shader, pipeline, &w, &mut transfers)?;
        let float = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
        Ok(out.chunks(16).step_by(threads).take(s.lanes.len()).map(|c| [0, 1, 2, 3].map(|k| float(&c[4 * k..4 * k + 4]))).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_order_requires_the_inverse_and_leaves_other_samples_alone() {
        for transposed in [false, true] {
            let mut probes = 0;
            let mut sampler = calibrated(Box::new(move |s, _| {
                if s.lanes.len() == 8 {
                    probes += 1;
                    assert_eq!(probes, 1);
                    return Ok(s.lanes.iter().map(|lane| {
                        let (u, v) = if transposed { (lane.dx[1], lane.dy[0]) } else { (lane.dy[0], lane.dx[1]) };
                        let rho = (16. * lane.dx[0]).max(16. * u).max(32. * v).max(32. * lane.dy[1]);
                        [rho.log2(); 4]
                    }).collect());
                }
                let lane = s.lanes[0];
                Ok(vec![[lane.dx[1], lane.dy[0], 0., 0.]])
            }));
            let mut s = interp::Sample::default();
            s.image.ty = 13;
            s.image.last_level = 2;
            s.sampler.mip_filter = 2;
            s.lanes.push(interp::SampleLane { dx: [0., 3., 0.], dy: [5., 0., 0.], ..Default::default() });
            for _ in 0..2 {
                let v = sampler(&s, &[]).unwrap();
                assert_eq!(v[0][..2], if transposed { [5., 3.] } else { [3., 5.] });
            }
            s.implicit = true;
            assert_eq!(sampler(&s, &[]).unwrap()[0][..2], [3., 5.]);
            s.implicit = false;
            s.image.ty = 10;
            assert_eq!(sampler(&s, &[]).unwrap()[0][..2], [3., 5.]);
        }
        let mut unexpected: Sampler = Box::new(|_, _| Ok(vec![[1.; 4]; 8]));
        assert!(gradient_order(&mut unexpected, 9, [0; 3]).is_err());
    }

    #[test]
    fn sampler_cache_distinguishes_explicit_level_quads_and_gradients() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set(Some(Box::new(|s, _| Ok(vec![[if s.implicit { 1.0 } else if s.explicit_level { 2.0 + s.lanes[0].level } else { 0.0 }; 4]; s.lanes.len()]))));
        let mut query = interp::Sample { lanes: vec![interp::SampleLane::default(); 4], ..Default::default() };
        let grad = sample(&query, &[]);
        query.implicit = true;
        let quad = sample(&query, &[]);
        query.implicit = false;
        query.explicit_level = true;
        let level = sample(&query, &[]);
        query.lanes[0].level = 0.5;
        let fractional = sample(&query, &[]);
        set(None);
        assert_eq!(grad, Some(Ok(vec![[0.0; 4]; 4])));
        assert_eq!(quad, Some(Ok(vec![[1.0; 4]; 4])));
        assert_eq!(level, Some(Ok(vec![[2.0; 4]; 4])));
        assert_eq!(fractional, Some(Ok(vec![[2.5; 4]; 4])));
    }

    /// Past [`until`]'s time the sampler refuses what it has not answered before, but
    /// what it has it answers still; with `None`, it answers.
    #[test]
    fn past_its_time_the_sampler_refuses_new_samples_only() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set(Some(Box::new(|s: &interp::Sample, _: &[u8]| Ok(s.lanes.iter().map(|l| [l.at[0]; 4]).collect()))));
        let ask = |x: f32| sample(&interp::Sample { lanes: vec![interp::SampleLane { at: [x; 3], ..Default::default() }], ..Default::default() }, &[]);
        assert_eq!(ask(1.0), Some(Ok(vec![[1.0; 4]])));
        until(Some(std::time::Instant::now()));
        let (old, new) = (ask(1.0), ask(2.0));
        until(None);
        let again = ask(2.0);
        set(None);
        assert_eq!(old, Some(Ok(vec![[1.0; 4]])));
        assert!(matches!(new, Some(Err(_))), "{new:?}");
        assert_eq!(again, Some(Ok(vec![[2.0; 4]])));
    }

    /// A gather takes a 2x2 image's texels (0, 1 / 2, 3 by row) in the order the model's
    /// do: (u0, v1), (u1, v1), (u1, v0), (u0, v0).
    #[cfg(windows)]
    #[test]
    fn the_sampler_gathers_in_the_models_order() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let image = interp::ImageDescriptor { base: 0xB0_0000, format: 22, ty: 9, width: 2, height: 2, dst_sel: [4, 5, 6, 7], ..Default::default() };
        let texels: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let lanes = vec![interp::SampleLane { at: [0.5, 0.5, 0.0], ..Default::default() }];
        let got = on(true)(&interp::Sample { explicit_level: false, texel_offset: [0; 3], image, sampler: interp::SamplerDescriptor::default(), lanes, implicit: false, lod: false, gather: Some(0), compare: false }, &texels).unwrap();
        assert_eq!(got, [[2.0, 3.0, 1.0, 0.0]]);
    }

    #[cfg(windows)]
    #[test]
    fn sample_offsets_select_the_neighbor_and_do_not_alias_cached_pipelines() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let image = interp::ImageDescriptor { base: 0xB0_0000, format: 22, ty: 9, width: 2, height: 2, dst_sel: [4, 5, 6, 7], ..Default::default() };
        let texels: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0].iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut sample = on(true);
        // Grow past one thread group, then change the coordinates on reuse
        // so stale input bytes cannot produce the expected results.
        for (n, x, texel_offset, expected) in [
            (1, 0.75, [0, 0, 0], 1.0),
            (65, 0.75, [-1, 1, 0], 2.0),
            (3, 0.25, [0, 1, 0], 2.0),
            (65, 0.25, [0, 0, 0], 0.0),
        ] {
            let lanes = vec![interp::SampleLane { at: [x, 0.25, 0.0], ..Default::default() }; n];
            let got = sample(&interp::Sample { image, texel_offset, lanes, ..Default::default() }, &texels).unwrap();
            assert_eq!(got.len(), n);
            assert!(got.iter().all(|lane| lane[0] == expected));
        }
    }

    #[cfg(windows)]
    #[test]
    fn implicit_array_quads_choose_mips_from_xy_and_keep_the_slice() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let image = interp::ImageDescriptor {
            base: 0xB0_0000, format: 22, ty: 13, width: 2, height: 2, depth: 1,
            last_level: 1, max_mip: 1, dst_sel: [4, 5, 6, 7], ..Default::default()
        };
        // Each mip holds both slices. The first quad varies only the slice,
        // the second moves two texels across x with the same slice pattern.
        let texels: Vec<u8> = [1.0f32, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 4.0]
            .into_iter().flat_map(f32::to_le_bytes).collect();
        let sampler = interp::SamplerDescriptor { mip_filter: 1, max_lod: 4 << 8, ..Default::default() };
        let lanes = (0..8).map(|i| interp::SampleLane {
            at: [if i >= 4 && i % 2 == 1 { 1.25 } else { 0.25 }, 0.25, (i % 2) as f32],
            ..Default::default()
        }).collect();
        let query = interp::Sample { image, sampler, lanes, implicit: true, ..Default::default() };
        let got = on(true)(&query, &texels).unwrap();
        assert_eq!(got.iter().map(|v| v[0]).collect::<Vec<_>>(), [1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    }

    /// A comparison takes each lane's reference against a 1x1 16_UNORM texel of 0.5, less
    /// (func 1): 0.25 passes, 0.75 does not, and -2 passes as 0 would.
    #[cfg(windows)]
    #[test]
    fn the_sampler_compares_with_each_lanes_reference() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let image = interp::ImageDescriptor { base: 0xB0_0000, format: 7, ty: 9, width: 1, height: 1, dst_sel: [4, 5, 6, 7], ..Default::default() };
        let sampler = interp::SamplerDescriptor { depth_compare_func: 1, ..Default::default() };
        let lanes = [0.25, 0.75, -2.0].map(|reference| interp::SampleLane { at: [0.5, 0.5, 0.0], reference, ..Default::default() }).to_vec();
        let got = on(true)(&interp::Sample { explicit_level: false, texel_offset: [0; 3], image, sampler, lanes, implicit: false, lod: false, gather: None, compare: true }, &0x8000u16.to_le_bytes()).unwrap();
        assert_eq!(got.iter().map(|v| v[0]).collect::<Vec<_>>(), [1.0, 0.0, 1.0]);
    }

    /// A cube is sampled at a direction, its level the gradients' of it: faces of 2x2 texels
    /// f (+x, -x, +y, -y, +z, -z) at level 0, 10 + f at level 1, point filtered, at a
    /// direction to each face's centre, with a change across x along a minor axis of a
    /// face's width (2 texels: level 1) or of 0 (level 0).
    #[cfg(windows)]
    #[test]
    fn the_sampler_takes_a_cube_at_a_direction() {
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let image = interp::ImageDescriptor {
            base: 0xB0_0000,
            format: 22,
            ty: 11,
            width: 2,
            height: 2,
            depth: 5,
            last_level: 1,
            max_mip: 1,
            dst_sel: [4, 5, 6, 7],
            ..Default::default()
        };
        let texels: Vec<u8> = (0..30).map(|i: u32| if i < 24 { i / 4 } else { i - 14 }).flat_map(|f| (f as f32).to_le_bytes()).collect();
        let sampler = interp::SamplerDescriptor { mip_filter: 1, max_lod: 4 << 8, ..Default::default() };
        let centres = [[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]];
        for (change, plus) in [(0.0, 0.0), (2.0, 10.0)] {
            let across = |at: [f32; 3]| std::array::from_fn(|k| if k == usize::from(at[0] != 0.0) { change } else { 0.0 });
            let lanes = centres.map(|at: [f32; 3]| interp::SampleLane { at, dx: across(at), dy: [0.0; 3], ..Default::default() }).to_vec();
            let got = on(true)(&interp::Sample { explicit_level: false, texel_offset: [0; 3], image, sampler, lanes, implicit: false, lod: false, gather: None, compare: false }, &texels).unwrap();
            assert_eq!(got.iter().map(|v| v[0]).collect::<Vec<_>>(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0].map(|f| f + plus), "change {change}");
        }
    }

    #[test]
    fn concurrent_samples_hash_outside_lock_and_share_cache() {
        use std::sync::{Arc, atomic::{AtomicUsize, Ordering}};
        let _one = shaders::emit::host::GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_ref = calls.clone();
        set(Some(Box::new(move |s, image| {
            calls_ref.fetch_add(1, Ordering::Relaxed);
            let sum = image.iter().map(|&b| f32::from(b)).sum::<f32>();
            Ok(s.lanes.iter().map(|l| [l.at[0] + sum, 0.0, 0.0, 1.0]).collect())
        })));
        let empty = interp::Sample {
            image: interp::ImageDescriptor::default(),
            sampler: interp::SamplerDescriptor::default(),
            lanes: Vec::new(),
            implicit: false,
            explicit_level: false,
            texel_offset: [0; 3],
            lod: false,
            gather: None,
            compare: false,
        };
        assert_eq!(sample(&empty, &[]).unwrap().unwrap(), Vec::<[f32; 4]>::new());
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let image = Arc::new(vec![1u8; 4096]);
        let handles: Vec<_> = (0..4)
            .map(|_| {
                let img = image.clone();
                std::thread::spawn(move || {
                    for k in 0..2 {
                        let q = interp::Sample {
                            image: interp::ImageDescriptor::default(),
                            sampler: interp::SamplerDescriptor::default(),
                            lanes: vec![interp::SampleLane { at: [k as f32, 0.0, 0.0], ..Default::default() }],
                            implicit: false,
                            explicit_level: false,
                            texel_offset: [0; 3],
                            lod: false,
                            gather: None,
                            compare: false,
                        };
                        let out = sample(&q, &img).unwrap().unwrap();
                        assert_eq!(out, vec![[k as f32 + 4096.0, 0.0, 0.0, 1.0]]);
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(asked(), 8);
        set(None);
    }
}
