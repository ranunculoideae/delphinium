//! Correctness guards for the title's ray-traced GI Ultra (Q3) tier
//! (verified against retail build `b99f876b`, adapted from `larp-more-better`
//! `rtultra.rs`, GPL-3.0-or-later).
//!
//! When `global_illumination_quality = 3` (Ultra, used by `--profile max`),
//! the shipping Xbox Series binary leaves several Q3 fields unguarded:
//! - Five `[1, 1, 1, 1]` roughness/remap vectors cause `1 / (e1 - e0)` to
//!   divide by zero and inject NaNs into reflections.
//! - `SR_UPSCALE` (`+0x06B4_DF58`) stays `1` at tier 3 even though Q3 traces
//!   full-res, producing an 8x8 blue/purple dot grid on cars and metal.
//! - `Q3 + 0xF0` (radiance probe atlas) is `32` instead of `16`, blowing out
//!   interior mirror reflections neon pink/blue; Q3 probe spacing (`8`) and
//!   reflection pass caps (`16`) are also unclamped.
//! - `SR_DESTROY` (`+0x0358_D170`) double-frees aliased reflection tile-list
//!   pointers when toggling or resetting Q3.

use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicUsize,
    Ordering::{Relaxed, Release},
};

const Q3: usize = 0x06B4_DA60;
const Q3_PROBE_SPACING: usize = Q3;
const Q3_PROBE_MULT: usize = Q3 + 0x04;
const Q3_PROBE_SCALE: usize = Q3 + 0x0C;
const Q3_CAPS: [usize; 3] = [Q3 + 0x2C, Q3 + 0x30, Q3 + 0x38];
const Q3_ATLAS: usize = Q3 + 0xF0;
const Q3_ROUGH: [usize; 2] = [Q3 + 0x60, Q3 + 0x70];
const Q3_REMAP: [usize; 3] = [Q3 + 0x80, Q3 + 0x90, Q3 + 0xA0];
const LIVE_ROUGH: [usize; 3] = [0x06B4_DF70, 0x06B4_DF80, 0x06B4_DF90];
const LIVE_REMAP: [usize; 3] = [0x0876_E160, 0x0876_E170, 0x0876_E180];
const GI_TIER: usize = 0x06B4_DEF4;
const SR_UPSCALE: usize = 0x06B4_DF58;
const PROBE_CLAMP: usize = 0x06B4_DC88;
const TILE_BUF_A: usize = 0x0876_E640;
const TILE_VIEW_A: usize = 0x0876_E660;
const TILE_BUF_B: usize = 0x0876_E680;
const TILE_VIEW_B: usize = 0x0876_E6A0;

const SR_RESET: usize = 0x01EE_A9E0;
const SR_RESET_ENTRY: [u8; 7] = [0x55, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const SR_FRAME_UPDATE: usize = 0x0022_AEE0;
const SR_FRAME_UPDATE_ENTRY: [u8; 6] = [0x56, 0x53, 0x48, 0x83, 0xEC, 0x28];
const SR_DESTROY: usize = 0x0358_D170;
const SR_DESTROY_ENTRY: [u8; 16] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28,
];

const SAFE_ROUGH: [f32; 4] = [1.0, 2.0, 1.0, 1.0];
const SAFE_REMAP: [f32; 4] = [0.0, 0.25, 0.0, 0.0];

static BASE: AtomicUsize = AtomicUsize::new(0);
static Q3_READY: AtomicBool = AtomicBool::new(false);
static UPSCALE_OK: AtomicBool = AtomicBool::new(false);
static DOUBLE_FREES: AtomicU32 = AtomicU32::new(0);

fn at<T: Copy>(base: usize, rva: usize) -> *mut T {
    (base + rva) as *mut T
}

/// # Safety
/// `base` is the mapped title image and `rva` points to readable data of type `T`.
unsafe fn read<T: Copy>(base: usize, rva: usize) -> T {
    unsafe { at::<T>(base, rva).read_volatile() }
}

/// # Safety
/// `base` is the mapped title image and `rva` points to writable data of type `T`.
unsafe fn write<T: Copy + PartialEq>(base: usize, rva: usize, v: T) {
    unsafe {
        if at::<T>(base, rva).read_volatile() != v {
            at::<T>(base, rva).write_volatile(v);
        }
    }
}

fn degenerate(v: [f32; 4]) -> bool {
    v.iter().any(|value| !value.is_finite()) || ((v[1] - v[0]).abs() < 1e-4 && v[0] > 0.5)
}

unsafe fn q3_mismatches(base: usize) -> Vec<&'static str> {
    let mut bad = Vec::new();
    let i = |rva| unsafe { read::<i32>(base, rva) };
    let scale = unsafe { read::<f32>(base, Q3_PROBE_SCALE) };
    if i(Q3_PROBE_SPACING) != 8
        || i(Q3_PROBE_MULT) != 1
        || !scale.is_finite()
        || (scale - 4.0).abs() > 1e-4
    {
        bad.push("Q3 screen probes");
    }
    if Q3_CAPS.iter().any(|&c| i(c) != 16) {
        bad.push("Q3 reflection passes");
    }
    if i(PROBE_CLAMP) != 32 {
        bad.push("probe spacing clamp");
    }
    bad
}

unsafe fn guard_q3(base: usize) -> u32 {
    let mut n = 0;
    unsafe {
        for (rvas, safe) in [
            (&Q3_ROUGH[..], SAFE_ROUGH),
            (&Q3_REMAP[..], SAFE_REMAP),
            (&LIVE_ROUGH[..], SAFE_ROUGH),
            (&LIVE_REMAP[..], SAFE_REMAP),
        ] {
            for &rva in rvas {
                if degenerate(read(base, rva)) {
                    write(base, rva, safe);
                    n += 1;
                }
            }
        }
    }
    n
}

unsafe fn write_q3_row(base: usize) {
    unsafe {
        write(base, Q3_PROBE_SPACING, 32i32);
        write(base, Q3_PROBE_MULT, 4i32);
        write(base, Q3_PROBE_SCALE, 2.0f32);
        write(base, Q3_CAPS[0], 2i32);
        write(base, Q3_CAPS[1], 2i32);
        write(base, Q3_CAPS[2], 2i32);
        write(base, Q3_ATLAS, 16i32);
        write(base, PROBE_CLAMP, 32i32);
    }
}

unsafe fn sync_upscale(base: usize) {
    if UPSCALE_OK.load(Relaxed) {
        unsafe {
            let tier: i32 = read(base, GI_TIER);
            let full_res = tier == 3 && Q3_READY.load(Relaxed);
            write(base, SR_UPSCALE, u8::from(!full_res));
        }
    }
}

unsafe extern "C" fn on_sr_reset(_regs: *mut crate::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base != 0 {
        unsafe {
            guard_q3(base);
            if Q3_READY.load(Relaxed) {
                write_q3_row(base);
            }
            sync_upscale(base);
        }
    }
}

unsafe extern "C" fn on_sr_frame_update(_regs: *mut crate::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base != 0 {
        unsafe { sync_upscale(base) };
    }
}

unsafe extern "C" fn on_sr_destroy(_regs: *mut crate::callhook::Regs) {
    let base = BASE.load(Relaxed);
    if base == 0 {
        return;
    }
    let mut cleared = 0;
    unsafe {
        for (a, b) in [(TILE_BUF_A, TILE_BUF_B), (TILE_VIEW_A, TILE_VIEW_B)] {
            for k in 0..3 {
                let x: u64 = read(base, a + k * 8);
                if x != 0 && x == read::<u64>(base, b + k * 8) {
                    at::<u64>(base, a + k * 8).write_volatile(0);
                    cleared += 1;
                }
            }
        }
    }
    if cleared > 0 && DOUBLE_FREES.fetch_add(1, Relaxed) < 4 {
        tracing::info!(
            cleared,
            "RT Ultra: cleared aliased reflection tile pointers before SR_DESTROY to prevent double-free"
        );
    }
}

/// Installs always-on Q3 GI Ultra safety guards and `SR_RESET`/`SR_FRAME_UPDATE`/`SR_DESTROY` hooks.
///
/// # Safety
/// `base` must point to the mapped retail title image (`size_of_image` bytes) before title threads start.
pub unsafe fn install(base: usize, image_size: usize) -> bool {
    if image_size <= TILE_VIEW_B + 24 {
        return false;
    }
    BASE.store(base, Relaxed);
    let guarded = unsafe { guard_q3(base) };
    let upscale = unsafe { read::<u8>(base, SR_UPSCALE) };
    UPSCALE_OK.store(upscale == 1, Relaxed);
    if upscale != 1 {
        tracing::warn!(upscale, "RT Ultra: SR_UPSCALE is not retail 1; leaving upscale switch alone");
    }
    let reset = unsafe { crate::callhook::hook_entry(base + SR_RESET, &SR_RESET_ENTRY, on_sr_reset) };
    let destroy = unsafe { crate::callhook::hook_entry(base + SR_DESTROY, &SR_DESTROY_ENTRY, on_sr_destroy) };
    let frame_update = unsafe {
        crate::callhook::hook_entry(base + SR_FRAME_UPDATE, &SR_FRAME_UPDATE_ENTRY, on_sr_frame_update)
    };
    if let Err(e) = &reset {
        tracing::warn!("RT Ultra: SR_RESET hook not placed ({e})");
    }
    if let Err(e) = &destroy {
        tracing::warn!("RT Ultra: SR_DESTROY hook not placed ({e})");
    }
    if let Err(e) = &frame_update {
        tracing::warn!("RT Ultra: SR_FRAME_UPDATE hook not placed ({e})");
    }
    if reset.is_ok() && destroy.is_ok() && UPSCALE_OK.load(Relaxed) {
        let mismatch = unsafe { q3_mismatches(base) };
        if mismatch.is_empty() {
            unsafe {
                write_q3_row(base);
                Q3_READY.store(true, Release);
                sync_upscale(base);
            }
            tracing::info!(guarded, "RT Ultra: Q3 GI safety guards and SR hooks installed");
            return true;
        }
        tracing::warn!("RT Ultra: Q3 safety clamps skipped because stock values differ ({})", mismatch.join(", "));
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn degenerate_detects_unit_and_non_finite_ranges() {
        assert!(degenerate([1.0, 1.0, 1.0, 1.0]));
        assert!(degenerate([0.75, 0.75, 0.0, 0.0]));
        assert!(degenerate([f32::NAN, 1.0, 0.0, 0.0]));
        assert!(degenerate([f32::INFINITY, 2.0, 0.0, 0.0]));
        assert!(!degenerate(SAFE_ROUGH));
        assert!(!degenerate(SAFE_REMAP));
        assert!(!degenerate([0.5, 0.75, 0.0, 0.0]));
        assert!(!degenerate([0.0, 0.0, 0.0, 0.0]));
    }
}
