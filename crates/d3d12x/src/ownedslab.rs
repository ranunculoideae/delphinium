//! Host copies of title memory and their hashes
//! placed in heaps shared by many (`crate::shadow`).
//!
//! Each such copy was a committed buffer of its own. Making one is a call
//! into the kernel, 1 to 3 ms on an RTX 5060, on the title's render thread
//! that binds the view asking for it. A frame reset made about 210 of them
//! in one frame (190 to 370 ms of the reset's stall), and the world's entry
//! 2,320 (640 ms). Placing a buffer in a heap made already takes
//! microseconds.
//!
//! Keep taken buffers separate from the alias pool so one long-lived pool
//! buffer cannot pin the slabs of many short-lived taken buffers.
//! A copy is placed at the next free offset of its class's last heap, and a
//! range is never placed twice: a heap is zeroed when it is made, so a copy
//! starts with zeroed bytes, as a committed buffer did. When a copy does not
//! fit, a new heap is made and the last one is let go here: each placed copy
//! holds its heap ([`hold`]), so a heap goes with the last
//! copy in it, after the card is done with that copy. A copy larger than
//! [`LARGEST`] is committed as before, and so is one whose heap or placement
//! the host refuses.
//!
//! **What heaps keep.** A copy that lives on keeps its whole heap, with the
//! ranges of copies gone before it. So the bytes of the copies alive
//! (`Counts::live`) and of the heaps they keep (`Counts::kept`) are
//! counted, and a heap is made only while the heaps kept, with it, stay
//! within twice the copies alive and [`SLACK`] ([`may_grow`]). Past that a
//! copy is committed on its own until copies are let go. So the heaps
//! kept never pass twice the most bytes of copies alive at once, the slack
//! and the heaps being filled; a committed buffer each kept the bytes alive.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Condvar, Mutex};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_CUSTOM, D3D12_MEMORY_POOL_L0,
    D3D12_HEAP_TYPE_DEFAULT, ID3D12Heap, ID3D12Resource,
};

/// The bytes of a heap.
const HEAP: u64 = 16 << 20;
/// The largest copy placed: one heap holds 16 of them at least.
const LARGEST: u64 = 1 << 20;
/// A buffer's placement alignment.
const ALIGN: u64 = 1 << 16;
/// What the heaps kept may hold past twice the copies alive.
const SLACK: u64 = 64 << 20;

/// The bytes of copies placed and alive, and of the heaps that hold them
/// (with the one placed in now).
#[derive(Default)]
struct Counts {
    live: AtomicU64,
    kept: AtomicU64,
}

static COUNTS: Counts = Counts {
    live: AtomicU64::new(0),
    kept: AtomicU64::new(0),
};

/// Unused bytes in slabs, already included in title memory copies.
pub(crate) fn unused_bytes() -> u64 {
    COUNTS.kept.load(Relaxed).saturating_sub(COUNTS.live.load(Relaxed))
}

/// A heap's share of `Counts::kept`, given back when the last copy in it
/// and the heap's turn as the one placed in are over.
struct Book {
    counts: &'static Counts,
}

impl Drop for Book {
    fn drop(&mut self) {
        self.counts.kept.fetch_sub(HEAP, Relaxed);
    }
}

/// A copy's place: kept with the copy, it counts the copy's bytes as alive
/// and its heap as kept until the copy is let go.
pub(crate) struct Placed {
    book: Arc<Book>,
    bytes: u64,
}

impl Drop for Placed {
    fn drop(&mut self) {
        self.book.counts.live.fetch_sub(self.bytes, Relaxed);
    }
}

/// Where in a heap whose next free offset is `next` a buffer of `size`
/// bytes goes (the offset, and the next free one after it); `None` if it
/// does not fit.
fn fit(next: u64, size: u64) -> Option<(u64, u64)> {
    let at = next.checked_next_multiple_of(ALIGN)?;
    let end = at.checked_add(size.checked_next_multiple_of(ALIGN)?)?;
    (end <= HEAP).then_some((at, end))
}

/// Whether one more heap may be made for a copy of `size` bytes, with
/// `live` bytes of copies alive and `kept` bytes of heaps kept.
fn may_grow(live: u64, kept: u64, size: u64) -> bool {
    kept.saturating_add(HEAP)
        <= live
            .saturating_add(size)
            .saturating_mul(2)
            .saturating_add(SLACK)
}

/// The heap placed in now, and its next free offset.
struct Now<H> {
    heap: H,
    next: u64,
    book: Arc<Book>,
}

/// The heaps copies are placed in, of `H` (a host heap; a stand-in in the
/// tests).
struct Slabs<H> {
    counts: &'static Counts,
    now: Option<Now<H>>,
    /// A thread is currently calling `CreateHeap` for this slab class; other
    /// threads short of room wait on [`READY`] instead of stampeding.
    creating: bool,
}

impl<H: Clone> Slabs<H> {
    fn carve(&mut self, bytes: u64) -> Option<(H, u64, Placed)> {
        let n = self.now.as_mut()?;
        let (at, end) = fit(n.next, bytes)?;
        n.next = end;
        self.counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: n.book.clone(),
            bytes,
        };
        Some((n.heap.clone(), at, placed))
    }

    fn install(&mut self, heap: H, bytes: u64) -> Option<(H, u64, Placed)> {
        let counts = self.counts;
        counts.kept.fetch_add(HEAP, Relaxed);
        let book = Arc::new(Book { counts });
        let (at, end) = fit(0, bytes)?;
        counts.live.fetch_add(bytes, Relaxed);
        let placed = Placed {
            book: book.clone(),
            bytes,
        };
        self.now = Some(Now {
            heap: heap.clone(),
            next: end,
            book,
        });
        Some((heap, at, placed))
    }

    /// Single-threaded helper retained for unit tests.
    #[cfg(test)]
    fn place(&mut self, size: u64, make: impl FnOnce() -> Option<H>) -> Option<(H, u64, Placed)> {
        if size == 0 || size > LARGEST {
            return None;
        }
        let bytes = size.next_multiple_of(ALIGN);
        if let Some(found) = self.carve(bytes) {
            return Some(found);
        }
        // The last heap is let go here: the copies in it hold it.
        self.now = None;
        if !may_grow(self.counts.live.load(Relaxed), self.counts.kept.load(Relaxed), bytes) {
            return None;
        }
        let heap = make()?;
        self.install(heap, bytes)
    }
}

/// Carves a piece from `lock`, releasing `lock` across `make` (`CreateHeap`)
/// and across dropping/reaping any replaced old heap so concurrent threads in
/// the other class are never stalled and waiters in the same class coalesce
/// onto a single `CreateHeap`.
fn place_in<H: Clone>(
    lock: &Mutex<Slabs<H>>,
    ready: &Condvar,
    size: u64,
    make: impl FnOnce() -> Option<H>,
    drop_old: impl FnOnce(H),
) -> Option<(H, u64, Placed)> {
    if size == 0 || size > LARGEST {
        return None;
    }
    let bytes = size.next_multiple_of(ALIGN);
    let old_heap = {
        let mut slab = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = slab.carve(bytes) {
                return Some(found);
            }
            if slab.creating {
                slab = ready.wait(slab).unwrap_or_else(|e| e.into_inner());
                continue;
            }
            // Drop `book` under the lock so `kept` updates before `may_grow`,
            // but defer dropping `old.heap` until after the lock is released.
            let old = slab.now.take().map(|n| {
                drop(n.book);
                n.heap
            });
            if !may_grow(slab.counts.live.load(Relaxed), slab.counts.kept.load(Relaxed), bytes) {
                drop(slab);
                if let Some(old) = old {
                    drop_old(old);
                }
                return None;
            }
            slab.creating = true;
            break old;
        }
    };
    if let Some(old) = old_heap {
        drop_old(old);
    }
    struct ClearCreating<'a, H>(&'a Mutex<Slabs<H>>, &'a Condvar);
    impl<H> Drop for ClearCreating<'_, H> {
        fn drop(&mut self) {
            let mut slab = self.0.lock().unwrap_or_else(|e| e.into_inner());
            slab.creating = false;
            self.1.notify_all();
        }
    }
    let _clear = ClearCreating(lock, ready);
    let heap = make()?;
    let mut slab = lock.lock().unwrap_or_else(|e| e.into_inner());
    let out = slab.install(heap, bytes);
    slab.creating = false;
    ready.notify_all();
    drop(slab);
    std::mem::forget(_clear);
    out
}

/// Keep long-lived mirrors and hashes separate from both classes of GPU-owned copies.
#[derive(Clone, Copy)]
pub(crate) enum Class {
    Alias,
    Taken,
    Copy,
}

pub(crate) type CopyBuffer = (ID3D12Resource, Option<Placed>);

static SLABS: [Mutex<Slabs<ID3D12Heap>>; 3] =
    [const { Mutex::new(Slabs { counts: &COUNTS, now: None, creating: false }) }; 3];
static READY: [Condvar; 3] = [const { Condvar::new() }; 3];

/// A heap and an offset in it, never placed before, for a buffer of
/// `size` bytes, and the place to keep with the copy; `None` for a copy to
/// commit on its own.
pub(crate) fn place(size: u64, class: Class) -> Option<(ID3D12Heap, u64, Placed)> {
    let index = class as usize;
    place_in(&SLABS[index], &READY[index], size, || make(class), |old| {
        crate::host::reap_now(0, old);
    })
}

fn make(class: Class) -> Option<ID3D12Heap> {
    let host = crate::host::host()?;
    let offload = !matches!(class, Class::Copy) && !crate::cardmem::may_place(HEAP);
    let properties = if offload {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        }
    } else {
        D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        }
    };
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: properties,
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(error = ?made.err(), "host copies: no heap to place them in: each is made on its own (said once)")
        });
        return None;
    };
    if matches!(class, Class::Copy) {
        crate::residency::set_heap(&host.device, &heap, crate::residency::Priority::Elevated);
    }
    crate::hostmem::heap(crate::hostmem::Pool::Copies, &heap);
    crate::host::name(&heap, || "host copies of title memory".to_owned());
    tracing::debug!(
        live_mb = COUNTS.live.load(Relaxed) >> 20,
        kept_mb = (COUNTS.kept.load(Relaxed) + HEAP) >> 20,
        "host copies: a heap made for copies of memory the GPU owns"
    );
    Some(heap)
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51D0C7A4E2B9);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => true,
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "placed resource could not be made to hold its heap: made on its own (said once)"));
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> &'static Counts {
        Box::leak(Box::default())
    }

    #[test]
    fn copies_are_placed_one_after_another_on_64_kib() {
        assert_eq!(fit(0, 1), Some((0, ALIGN)));
        assert_eq!(fit(ALIGN, 3 * ALIGN), Some((ALIGN, 4 * ALIGN)));
        assert_eq!(fit(ALIGN + 1, ALIGN), Some((2 * ALIGN, 3 * ALIGN)));
    }

    #[test]
    fn a_copy_that_does_not_fit_asks_for_a_new_heap() {
        assert_eq!(fit(HEAP - ALIGN, ALIGN), Some((HEAP - ALIGN, HEAP)));
        assert_eq!(fit(HEAP - ALIGN, ALIGN + 1), None);
        assert_eq!(fit(HEAP, 1), None);
        assert_eq!(fit(u64::MAX - 1, ALIGN), None);
    }

    #[test]
    fn the_largest_copy_fits_a_fresh_heap_many_times() {
        const { assert!(LARGEST <= HEAP / 16) };
        assert_eq!(fit(0, LARGEST), Some((0, LARGEST)));
    }

    #[test]
    fn a_pool_copy_per_slab_does_not_pin_transient_allocations() {
        fn retained(split: bool) -> u64 {
            let c = counts();
            let mut slabs = [(); 2].map(|_| Slabs { counts: c, now: None, creating: false });
            let mut persistent = Vec::new();
            for _ in 0..4 {
                persistent.push(slabs[0].place(ALIGN, || Some(())).unwrap());
                for _ in 1..HEAP / ALIGN {
                    drop(slabs[usize::from(split)].place(ALIGN, || Some(())).unwrap());
                }
            }
            c.kept.load(Relaxed)
        }
        assert_eq!(retained(false), 4 * HEAP);
        assert_eq!(retained(true), 2 * HEAP);
    }

    #[test]
    fn copies_and_heaps_are_counted_until_let_go() {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            creating: false,
        };
        let a = slabs.place(1, || Some(1)).unwrap();
        let b = slabs.place(ALIGN + 1, || unreachable!()).unwrap();
        assert_eq!((a.0, a.1, b.0, b.1), (1, 0, 1, ALIGN));
        assert_eq!(
            (c.live.load(Relaxed), c.kept.load(Relaxed)),
            (3 * ALIGN, HEAP)
        );
        assert!(slabs.place(LARGEST + 1, || unreachable!()).is_none());
        drop((a, b));
        assert_eq!(c.live.load(Relaxed), 0);
        // The heap placed in now is still kept.
        assert_eq!(c.kept.load(Relaxed), HEAP);
        slabs.now = None;
        assert_eq!(c.kept.load(Relaxed), 0);
    }

    /// Places 200,000 copies of 64 KiB, the `n`th let go `life(n)` copies
    /// later (never for `None`), and checks after each that the heaps kept
    /// stay within twice the most copies alive so far, the slack and the
    /// heap being filled. Returns the copies placed, those left to commit,
    /// and the bytes of copies alive and of heaps kept at the end.
    fn churn(life: impl Fn(u32) -> Option<u32>) -> (u32, u32, u64, u64) {
        let c = counts();
        let mut slabs = Slabs::<u32> {
            counts: c,
            now: None,
            creating: false,
        };
        let mut alive: std::collections::BTreeMap<u32, Vec<Placed>> = Default::default();
        let mut forever = Vec::new();
        let (mut placed, mut committed, mut most) = (0, 0, 0);
        for n in 0..200_000u32 {
            alive.remove(&n);
            match slabs.place(ALIGN, || Some(n)) {
                Some((_, _, p)) => {
                    placed += 1;
                    match life(n) {
                        Some(l) => alive.entry(n + l.max(1)).or_default().push(p),
                        None => forever.push(p),
                    }
                }
                None => committed += 1,
            }
            let (live, kept) = (c.live.load(Relaxed), c.kept.load(Relaxed));
            most = most.max(live);
            assert!(
                kept <= 2 * most + SLACK + HEAP,
                "kept {kept} most alive {most} at {n}"
            );
        }
        (
            placed,
            committed,
            c.live.load(Relaxed),
            c.kept.load(Relaxed),
        )
    }

    /// Copies let go after a few hundred others, as a frame's are: all are
    /// placed.
    #[test]
    fn short_lived_copies_are_all_placed() {
        let (placed, committed, _, kept) = churn(|n| Some(200 + n % 300));
        assert_eq!((placed, committed), (200_000, 0));
        // The copies of about two heaps alive at the end.
        assert!(kept <= 3 * HEAP, "kept {kept}");
    }

    /// Lifetimes from one copy to about 100,000, spread: the heaps kept stay
    /// within the bound, and every copy is placed or committed.
    #[test]
    fn staggered_lifetimes_stay_within_the_bound() {
        let (placed, committed, _, _) = churn(|n| Some(n.wrapping_mul(2_654_435_761) % 100_000));
        assert_eq!(placed + committed, 200_000);
    }

    /// One copy in seven kept for good pins every heap: past the bound the
    /// rest are committed on their own, and the heaps kept stay within it.
    #[test]
    fn copies_kept_for_good_fall_back_to_their_own_buffers() {
        let (placed, committed, _, _) = churn(|n| (n % 7 != 0).then_some(300));
        assert!(
            placed > 0 && committed > 0,
            "placed {placed} committed {committed}"
        );
    }

    #[test]
    fn place_in_does_not_block_other_class_or_hold_lock_during_create_heap() {
        use std::sync::Barrier;
        use std::time::{Duration, Instant};

        let c = counts();
        let classes: Arc<[Mutex<Slabs<u32>>; 2]> = Arc::new([
            Mutex::new(Slabs { counts: c, now: None, creating: false }),
            Mutex::new(Slabs { counts: c, now: None, creating: false }),
        ]);
        let ready: Arc<[Condvar; 2]> = Arc::new([Condvar::new(), Condvar::new()]);
        let in_create = Arc::new(Barrier::new(2));
        let release_create = Arc::new(Barrier::new(2));

        let c_slow = Arc::clone(&classes);
        let r_slow = Arc::clone(&ready);
        let entered = Arc::clone(&in_create);
        let release = Arc::clone(&release_create);
        let slow = std::thread::spawn(move || {
            place_in(
                &c_slow[1],
                &r_slow[1],
                ALIGN,
                || {
                    // The class's own mutex must NOT be held across CreateHeap.
                    assert!(c_slow[1].try_lock().is_ok(), "slab mutex held during CreateHeap");
                    entered.wait();
                    release.wait();
                    std::thread::sleep(Duration::from_millis(25));
                    Some(101)
                },
                |_| {},
            )
            .unwrap()
        });

        // Wait until class 1 is inside its slow CreateHeap.
        in_create.wait();

        // Class 0 must complete allocations immediately without blocking on class 1.
        let t0 = Instant::now();
        let mut kept = Vec::new();
        for _ in 0..64 {
            kept.push(
                place_in(&classes[0], &ready[0], ALIGN, || Some(202), |_| {}).unwrap(),
            );
        }
        let class0_elapsed = t0.elapsed();
        release_create.wait();
        let slow_res = slow.join().unwrap();

        assert_eq!(slow_res.0, 101);
        assert!(
            class0_elapsed < Duration::from_millis(20),
            "class 0 stalled {class0_elapsed:?} behind class 1 CreateHeap"
        );
        drop(kept);
    }

    #[test]
    fn place_in_coalesces_concurrent_waiters_onto_single_create_heap() {
        use std::sync::Barrier;
        use std::sync::atomic::AtomicUsize;
        use std::time::Duration;

        let c = counts();
        let lock = Arc::new(Mutex::new(Slabs::<u32> { counts: c, now: None, creating: false }));
        let ready = Arc::new(Condvar::new());
        let start = Arc::new(Barrier::new(6));
        let creates = Arc::new(AtomicUsize::new(0));

        let mut threads = Vec::new();
        for _ in 0..6 {
            let lock = Arc::clone(&lock);
            let ready = Arc::clone(&ready);
            let start = Arc::clone(&start);
            let creates = Arc::clone(&creates);
            threads.push(std::thread::spawn(move || {
                start.wait();
                place_in(
                    &lock,
                    &ready,
                    ALIGN,
                    || {
                        creates.fetch_add(1, Relaxed);
                        std::thread::sleep(Duration::from_millis(15));
                        Some(77)
                    },
                    |_| {},
                )
                .unwrap()
            }));
        }

        let mut offsets = Vec::new();
        let mut guards = Vec::new();
        for t in threads {
            let (heap, offset, placed) = t.join().unwrap();
            assert_eq!(heap, 77);
            offsets.push(offset);
            guards.push(placed);
        }
        offsets.sort_unstable();
        offsets.dedup();
        assert_eq!(creates.load(Relaxed), 1, "concurrent waiters must coalesce into one CreateHeap");
        assert_eq!(offsets.len(), 6, "all 6 waiters must carve distinct offsets");
        drop(guards);
    }

    #[test]
    fn place_in_drops_replaced_old_heap_outside_lock() {
        let c = counts();
        let lock = Mutex::new(Slabs::<u32> { counts: c, now: None, creating: false });
        let ready = Condvar::new();

        // Fill an entire 16 MiB slab and drop all `Placed` handles.
        for _ in 0..(HEAP / LARGEST) {
            let (h, _, placed) = place_in(&lock, &ready, LARGEST, || Some(1), |_| {}).unwrap();
            assert_eq!(h, 1);
            drop(placed);
        }

        // Next allocation rolls over to a fresh heap and must drop old heap 1
        // strictly outside `lock`.
        let mut dropped_old = None;
        let (h2, _, _placed) = place_in(
            &lock,
            &ready,
            ALIGN,
            || Some(2),
            |old| {
                assert!(lock.try_lock().is_ok(), "old heap dropped while slab mutex was held");
                dropped_old = Some(old);
            },
        )
        .unwrap();
        assert_eq!(h2, 2);
        assert_eq!(dropped_old, Some(1));
    }
}
