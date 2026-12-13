//! The host GPU's sampler as the reference's: an `image_sample` with
//! implicit derivatives (and an `image_get_lod`'s level of detail, by
//! `CalculateLevelOfDetail`), which the reference leaves to its caller
//! ([`interp::Memory::sample`]), and an `image_sample_lz`, whose filtering
//! it takes within 2^-7 (derivatives 0: level 0), sampled with the
//! derivatives the reference
//! takes from each lane's quad by a compute shader of `SampleGrad`
//! ([`sample_grad_cs`]) on the device the translation
//! runs on (WARP for the WARP run, the card for the card's), its texture and
//! sampler bound as [`diff::host::run_with`] binds the world's for the
//! translation. A process has one such sampler at a time ([`set`]); without
//! one the reference refuses those samples.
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
    let mut guard = SAMPLER.lock().unwrap_or_else(|e| e.into_inner());
    let (sampler, asked, known) = guard.as_mut()?;
    if s.lanes.is_empty() {
        return Some(Ok(Vec::new()));
    }
    *asked += 1;
    let mut h = blake3::Hasher::new();
    let words = interp::encode_image_descriptor(&s.image).into_iter().chain(interp::encode_sampler_descriptor(&s.sampler));
    h.update(&[u8::from(s.lod)]);
    let floats = s.lanes.iter().flat_map(|l| l.at.into_iter().chain(l.dx).chain(l.dy)).map(f32::to_bits);
    for w in words.chain(floats) {
        h.update(&w.to_le_bytes());
    }
    h.update(image);
    let key = *h.finalize().as_bytes();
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
/// 6 1D array, 7 2D array) at view heap index 0 with the sampler at sampler
/// heap index 0: thread t takes 12 floats at byte 48t of the raw view at
/// index 1 (the coordinates, x, y, then z or the slice; their gradients
/// across x, then across y; 3 unused, each kept to what the kind has) and
/// writes the four channels to byte 16t of the raw view at index 2.
///
/// With `lod`, in place of sampling, the level of detail of those gradients
/// (`CalculateLevelOfDetail`): clamped, then not, in the first two channels.
/// Thread t is then quad lane t % 4 of lane t / 4, at 0 in the top left
/// (the derivatives alone set the level), the gradient across x in the top
/// right, across y in the bottom left, and their sum in the bottom right.
#[cfg(windows)]
fn sample_grad_cs(kind: u8, lod: bool) -> shaders::emit::HostShader {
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
        _ => (3, 2 + usize::from(kind == 4)),
    };
    let (at0, at1, at2) = (s.m.i32(0), s.m.i32(1), s.m.i32(2));
    let texture = s.heap_handle(b, at0, false, false, (u32::from(kind), 0x409));
    let sampler = s.heap_handle(b, at0, true, false, (14, 0));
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
        args.extend([iu; 3]);
        for at in [3, 6] {
            args.extend((0..3).map(|k| if k < spatial { floats[at + k] } else { fu }));
        }
        args.push(fu);
        let res_ret = s.t.res_ret;
        let r = s.op(b, "sampleGrad.f32", Attr::ReadOnly, res_ret, 63, &args);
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
type Devices = Vec<(bool, shaders::emit::host::Host, HashMap<u8, (shaders::emit::HostShader, crate::diff::host::Pipeline)>)>;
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
    use crate::diff::{BUFFER_ADDRESS, Buffer, ImageUse, Kind, View, World, host};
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
        let (shader, pipeline) = match pipelines.entry(kind | u8::from(s.lod) << 7) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let shader = sample_grad_cs(kind, s.lod);
                let pipeline = host::pipeline(host, &shader, None)?;
                e.insert((shader, pipeline))
            }
        };
        let threads = if s.lod { 4 } else { 1 };
        let groups = (threads * s.lanes.len()).div_ceil(64);
        let mut input: Vec<u8> = s.lanes.iter().flat_map(|l| l.at.into_iter().chain(l.dx).chain(l.dy).chain([0.0; 3])).flat_map(f32::to_le_bytes).collect();
        input.resize(groups * 64 * 48 / threads, 0);
        let buffer = |k: u64, bytes: Vec<u8>| Buffer { address: BUFFER_ADDRESS + (k << 24), bytes: bytes.into(), label: String::new(), image: None };
        let texture = ImageUse { dim, floats: true, integers: false, filtered: true, compare: false, atomic: false, channels: 1, other: None };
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
        let out = host::run_with(host, shader, pipeline, &w)?;
        let float = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 bytes"));
        Ok(out[2].chunks(16).step_by(threads).take(s.lanes.len()).map(|c| [0, 1, 2, 3].map(|k| float(&c[4 * k..4 * k + 4]))).collect())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
}
