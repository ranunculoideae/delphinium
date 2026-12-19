//! Reads of title memory in place, without a call into the system, where we
//! know the pages are readable before touching them.
//!
//! Callers only enter here when the source range is already known mapped and
//! readable (a heap committed at reservation, the fed graphics heap, or a
//! tracked runtime view held under [`crate::watch::title_memory_reading_now`]),
//! so the copy lowers directly to an inlined `copy_nonoverlapping` (AVX2 on
//! x86-64-v3) without a VEH backstop or `ReadProcessMemory` syscall.

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
const NOT_STEP: u8 = u8::MAX;

thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    fn drop(&mut self) {
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
pub(crate) fn step() -> Step {
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
pub(crate) fn step_read(how: u8) {
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Copies `len` bytes of known-readable title memory at `src` into mapped
/// writable memory at `dst` (`len` bytes).
#[inline(always)]
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // SAFETY: callers only pass ranges proven mapped and readable (committed
    // title heaps, the fed graphics heap, or views held under
    // `watch::title_memory_reading_now`) and non-overlapping host `dst`.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    true
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// the range is not proven readable (the caller then falls back to the kernel).
#[inline(always)]
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    with_readable(src, len, || copy_known(src, dst, len))
}

/// Keep the mapping stable across one or more guarded copies of this range.
/// The callback uses `copy_known` and stops on the first failed read.
#[inline]
pub(crate) fn with_readable(src: *const u8, len: usize, copy: impl FnOnce() -> bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        // A heap the title committed at its reservation: no view of the
        // runtime's, so nothing there is remapped or guarded and neither is
        // asked.
        if crate::regions::in_committed_heap(src as usize, len) {
            let done = crate::vmcalls::timed(
                copy,
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return false;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        let done = crate::vmcalls::timed(
            copy,
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, len, copy);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, PAGE_WRITECOMBINE, VirtualAlloc, VirtualFree,
    };

    #[test]
    fn copy_known_exact_bytes_all_sizes_and_alignments() {
        let mut src = vec![0u8; 8192 + 32];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 3)) & 0xFF) as u8;
        }
        let mut dst = vec![0xAAu8; 8192 + 64];

        // Every byte length from 0..=600 plus larger ERMS sizes, across odd src/dst alignments.
        let mut sizes: Vec<usize> = (0..=600).collect();
        sizes.extend([640, 768, 1023, 1024, 1025, 4096, 8192]);
        for &len in &sizes {
            for &(src_off, dst_off) in &[(0usize, 0usize), (1, 3), (7, 13), (15, 1)] {
                let guard_lo = dst_off + 16;
                let guard_hi = guard_lo + len;
                dst[..guard_hi + 16].fill(0xCC);
                assert!(
                    copy_known(unsafe { src.as_ptr().add(src_off) }, unsafe { dst.as_mut_ptr().add(guard_lo) }, len),
                    "copy_known failed for len={len} src_off={src_off} dst_off={dst_off}"
                );
                assert_eq!(
                    &dst[guard_lo..guard_hi],
                    &src[src_off..src_off + len],
                    "byte mismatch for len={len} src_off={src_off} dst_off={dst_off}"
                );
                assert!(dst[..guard_lo].iter().all(|&b| b == 0xCC), "underwrite before dst for len={len}");
                assert!(dst[guard_hi..guard_hi + 16].iter().all(|&b| b == 0xCC), "overwrite past dst for len={len}");
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    std::arch::global_asm!(
        ".globl delphinium_bench_rep_movsb",
        "delphinium_bench_rep_movsb:",
        "push rdi",
        "push rsi",
        "mov rdi, rcx",
        "mov rsi, rdx",
        "mov rcx, r8",
        "rep movsb",
        "xor eax, eax",
        "pop rsi",
        "pop rdi",
        "ret",
    );

    #[test]
    #[ignore = "benchmark: run in --release with -- --ignored --nocapture"]
    fn bench_safecopy_small_and_large_wc() {
        use std::hint::black_box;
        use std::time::Instant;

        unsafe extern "C" {
            fn delphinium_bench_rep_movsb(dst: *mut u8, src: *const u8, len: usize) -> u32;
        }

        const BUF: usize = 2 << 20;
        let src = vec![0x5Au8; BUF];
        let wc = unsafe {
            VirtualAlloc(std::ptr::null(), BUF, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE | PAGE_WRITECOMBINE)
        } as *mut u8;
        assert!(!wc.is_null());

        for &len in &[16usize, 32, 64, 128, 256, 384, 512, 1024, 4096, 65536] {
            let iters = (64 << 20) / len;
            let mask = (BUF / len) - 1;

            let t0 = Instant::now();
            for i in 0..iters {
                let off = (i & mask) * len;
                black_box(unsafe { delphinium_bench_rep_movsb(wc.add(off), src.as_ptr().add(off), len) });
            }
            let old_s = t0.elapsed().as_secs_f64();

            let t1 = Instant::now();
            for i in 0..iters {
                let off = (i & mask) * len;
                black_box(unsafe { delphinium_read_in_place(wc.add(off), src.as_ptr().add(off), len) });
            }
            let new_s = t1.elapsed().as_secs_f64();

            let bytes = (iters * len) as f64 / 1e9;
            eprintln!(
                "WC copy len={len:5}B: rep_movsb={:5.2} GB/s vs safecopy={:5.2} GB/s ({:.2}x)",
                bytes / old_s,
                bytes / new_s,
                old_s / new_s
            );
        }

        unsafe { VirtualFree(wc.cast(), 0, MEM_RELEASE) };
    }
}
