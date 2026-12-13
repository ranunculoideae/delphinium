//! F9-only simulation. IDs are borrowed COM addresses, never dereferenced.
//! CPU-visible SRV bindings can miss shader-selected accesses. Allocation
//! sizes approximate traffic and include padding. No residency changes.
mod model;

use model::{Model, WINDOWS};
use std::sync::{
    LazyLock, Mutex,
    atomic::{AtomicBool, Ordering::Relaxed},
};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static MODEL: LazyLock<Mutex<Model>> = LazyLock::new(Default::default);

pub fn created(texture: &ID3D12Resource, bytes: u64) {
    MODEL
        .lock()
        .unwrap()
        .create(texture.as_raw() as usize, bytes);
}

pub fn destroyed(texture: &ID3D12Resource) {
    MODEL.lock().unwrap().remove(texture.as_raw() as usize);
}

#[inline]
pub fn active() -> bool {
    ACTIVE.load(Relaxed)
}

pub fn bound(texture: &ID3D12Resource) {
    MODEL.lock().unwrap().bind(texture.as_raw() as usize);
}

pub fn frame(now: Instant) {
    use crate::overlay::perf;
    static PERIOD: Mutex<Option<(Instant, u32)>> = Mutex::new(None);
    let on = perf::size() == perf::Size::Medium;
    if !on && !active() {
        return;
    }
    let mut period = PERIOD.lock().unwrap();
    if !on {
        crate::resource::survey::set_active(false);
        ACTIVE.store(false, Relaxed);
        *period = None;
        return;
    }
    let Some((start, frames)) = period.as_mut() else {
        MODEL.lock().unwrap().reset();
        *period = Some((now, 0));
        crate::resource::survey::set_active(true);
        ACTIVE.store(true, Relaxed);
        return;
    };
    let mut model = MODEL.lock().unwrap();
    model.finish();
    *frames += 1;
    let secs = now.saturating_duration_since(*start).as_secs_f64();
    if secs < 5.0 {
        return;
    }
    let n = *frames;
    *period = Some((now, 0));
    let (seen, total) = (model.seen, model.total);
    let samples = std::mem::take(&mut model.samples);
    drop(model);
    drop(period);
    let mib = |bytes: u64| bytes as f64 / 1048576.;
    tracing::info!(
        "F9 simulated streamed texture eviction over {n} frames, observed SRVs {:.1}/{:.1} MiB live, cache {:.1} MiB, allocation sizes only",
        mib(seen),
        mib(total),
        mib(crate::mips::kept_bytes())
    );
    for (w, s) in WINDOWS.into_iter().zip(samples) {
        tracing::info!(
            "F9 idle {w} frames, mean cold {:.1} MiB, {} rebinds, {:.1} MiB/s, peak {:.1} MiB/frame",
            mib(s.cold) / f64::from(n),
            s.misses,
            mib(s.reload) / secs,
            mib(s.peak)
        );
    }
}
