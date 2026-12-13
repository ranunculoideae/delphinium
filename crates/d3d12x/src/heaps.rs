//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), and a list's indirect arguments. Host copies of
//! title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary. Under pressure
//! an unused card-local spare is returned after 120 idle frames. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Condvar, Mutex};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;
/// Empty heaps retained per pool before releasing extras: one for scarce card
/// VRAM (trimmed further after 120 idle frames under pressure), three for
/// plentiful PC/shared memory so upload/readback bursts do not thrash 128 MiB
/// `CreateHeap` calls every few seconds.
const CARD_SPARES: usize = 1;
const PC_SPARES: usize = 3;

fn max_spares(kind: usize) -> usize {
    if kind == Kind::Card as usize { CARD_SPARES } else { PC_SPARES }
}

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap<H = ID3D12Heap> {
    heap: H,
    /// Free pieces: offset to length, none touching another.
    free: BTreeMap<u64, u64>,
    /// Their bytes.
    free_bytes: u64,
    empty_since: u64,
}

impl<H> Heap<H> {
    fn empty(&self) -> bool {
        self.free_bytes == HEAP
    }
}

struct Pool<H = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<H>>>,
    /// Said once: no more heaps of this kind can be made.
    refused: bool,
    /// A thread is currently calling `CreateHeap` for this pool; other
    /// threads short of room wait on [`READY`] instead of stampeding.
    creating: bool,
}
impl<H> Default for Pool<H> {
    fn default() -> Self {
        Self { heaps: Vec::new(), refused: false, creating: false }
    }
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl<H> Send for Pool<H> {}

static POOLS: [Mutex<Pool>; 4] = [
    Mutex::new(Pool { heaps: Vec::new(), refused: false, creating: false }),
    Mutex::new(Pool { heaps: Vec::new(), refused: false, creating: false }),
    Mutex::new(Pool { heaps: Vec::new(), refused: false, creating: false }),
    Mutex::new(Pool { heaps: Vec::new(), refused: false, creating: false }),
];
static READY: [Condvar; 4] = [const { Condvar::new() }; 4];

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pool_of(kind: usize) -> std::sync::MutexGuard<'static, Pool> {
    POOLS[kind].lock().unwrap_or_else(|e| e.into_inner())
}

/// Drops a released `ID3D12Heap` on a background thread so `relay_worker` and
/// `dstorage` workers never stall in `NtGdiDdDDIDestroyAllocation2`.
fn drop_heap_async(heap: ID3D12Heap) {
    struct SendHeap(#[allow(dead_code)] ID3D12Heap);
    // SAFETY: D3D12 heaps are free-threaded.
    unsafe impl Send for SendHeap {}
    static TX: std::sync::OnceLock<std::sync::mpsc::Sender<SendHeap>> = std::sync::OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<SendHeap>();
        let _ = std::thread::Builder::new().name("heaps-drop".into()).spawn(move || {
            for h in rx {
                drop(h);
            }
        });
        tx
    });
    let _ = tx.send(SendHeap(heap));
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once make a heap each; one
/// that empties goes by the rule for empty heaps, as any other.
fn take_from<H: Clone>(
    lock: &Mutex<Pool<H>>,
    ready: &Condvar,
    len: u64,
    make: impl FnOnce() -> Option<H>,
) -> Option<(H, usize, u64)> {
    {
        let mut pool = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(found) = carve(&mut pool, len) {
                return Some(found);
            }
            if pool.refused {
                return None;
            }
            if !pool.creating {
                pool.creating = true;
                break;
            }
            pool = ready.wait(pool).unwrap_or_else(|e| e.into_inner());
        }
    }
    struct ClearCreating<'a, H>(&'a Mutex<Pool<H>>, &'a Condvar);
    impl<H> Drop for ClearCreating<'_, H> {
        fn drop(&mut self) {
            let mut pool = self.0.lock().unwrap_or_else(|e| e.into_inner());
            pool.creating = false;
            self.1.notify_all();
        }
    }
    let _clear = ClearCreating(lock, ready);
    let Some(heap) = make() else {
        let mut pool = lock.lock().unwrap_or_else(|e| e.into_inner());
        pool.refused = true;
        return None;
    };
    let mut free = BTreeMap::new();
    if HEAP > len {
        free.insert(len, HEAP - len);
    }
    let made = Heap { heap: heap.clone(), free, free_bytes: HEAP - len, empty_since: 0 };
    let mut pool = lock.lock().unwrap_or_else(|e| e.into_inner());
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    Some((heap, number, 0))
}

fn carve<H: Clone>(pool: &mut Pool<H>, len: u64) -> Option<(H, usize, u64)> {
    let fullest = pool
        .heaps
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            let h = h.as_ref()?;
            let (&at, &n) = h.free.iter().find(|&(_, &n)| n >= len)?;
            Some((h.free_bytes, i, at, n))
        })
        .min_by_key(|&(free, ..)| free);
    let (_, i, at, n) = fullest?;
    let h = pool.heaps[i].as_mut()?;
    h.free.remove(&at);
    if n > len {
        h.free.insert(at + len, n - len);
    }
    h.free_bytes -= len;
    Some((h.heap.clone(), i, at))
}

fn put_back_from<H>(pool: &mut Pool<H>, heap: usize, mut at: u64, mut len: u64, spares: usize) -> Option<Heap<H>> {
    let Some(Some(h)) = pool.heaps.get_mut(heap) else { return None };
    h.free_bytes += len;
    if h.empty() {
        h.empty_since = crate::frame::current();
    }
    if let Some((&before, &n)) = h.free.range(..at).next_back()
        && before + n == at
    {
        h.free.remove(&before);
        at = before;
        len += n;
    }
    if let Some(&n) = h.free.get(&(at + len)) {
        h.free.remove(&(at + len));
        len += n;
    }
    h.free.insert(at, len);
    if pool.heaps[heap].as_ref().is_some_and(Heap::empty) {
        let empty = pool.heaps.iter().filter(|h| h.as_ref().is_some_and(Heap::empty)).count();
        if empty > spares {
            return pool.heaps[heap].take();
        }
    }
    None
}

#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    take_from(&POOLS[kind as usize], &READY[kind as usize], len, || {
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: HEAP,
            Properties: match kind {
                Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                Kind::Shared => D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_CUSTOM,
                    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                    MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                    ..Default::default()
                },
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.ok().and(heap) else {
            tracing::warn!(kind = kind as usize, "no heap for placed buffers: buffers of this kind are committed from now on");
            return None;
        };
        crate::made::at("heap of placed buffers", HEAP);
        crate::hostmem::heap_of_pieces(kind.place(), HEAP);
        crate::residency::set_heap(
            device,
            &heap,
            if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
        );
        crate::host::name(&heap, || "a heap of placed buffers".into());
        Some(heap)
    })
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    let released = {
        let mut pool = pool_of(kind);
        put_back_from(&mut pool, heap, at, len, max_spares(kind))
    };
    release(kind, released);
}

fn idle_spare<H>(pool: &mut Pool<H>, frame: u64) -> Option<Heap<H>> {
    pool.heaps.iter_mut().find(|slot| {
        slot.as_ref().is_some_and(|h| h.empty() && frame.saturating_sub(h.empty_since) >= 120)
    })?.take()
}

pub(crate) fn trim_card(frame: u64) {
    let kind = Kind::Card as usize;
    let released = idle_spare(&mut pool_of(kind), frame);
    release(kind, released);
}

fn release(kind: usize, released: Option<Heap>) {
    if let Some(h) = released {
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop_heap_async(h.heap);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = size.max(1).next_multiple_of(STEP);
    if len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// The overlay skips a busy sample instead of waiting behind an allocation.
pub(crate) fn largest_card_gap() -> Option<u64> {
    let pool = POOLS[Kind::Card as usize].try_lock().ok()?;
    Some(pool.heaps.iter().flatten().flat_map(|h| h.free.values()).copied().max().unwrap_or(0))
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = (0..4).map(|k| pool_of(k).heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Barrier};
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn spare_must_be_empty_and_idle_for_120_frames() {
        let pool = Mutex::new(Pool::default());
        let (_, i, at) = take_from(&pool, &Condvar::new(), STEP, || Some(7)).unwrap();
        let mut p = pool.lock().unwrap();
        assert!(idle_spare(&mut p, u64::MAX).is_none());
        assert!(put_back_from(&mut p, i, at, STEP, CARD_SPARES).is_none());
        let start = p.heaps[i].as_ref().unwrap().empty_since;
        assert!(idle_spare(&mut p, start + 119).is_none());
        assert_eq!(idle_spare(&mut p, start + 120).unwrap().heap, 7);
        assert!(idle_spare(&mut p, start + 121).is_none());
    }

    #[test]
    fn concurrent_take_creates_single_heap() {
        let pool = Arc::new(Mutex::new(Pool::<usize>::default()));
        let ready = Arc::new(Condvar::new());
        let barrier = Arc::new(Barrier::new(16));
        let created = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..16 {
            let pool = pool.clone();
            let ready = ready.clone();
            let barrier = barrier.clone();
            let created = created.clone();
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                take_from(&pool, &ready, 1 << 20, || {
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    Some(created.fetch_add(1, Ordering::Relaxed) + 1)
                })
                .unwrap()
            }));
        }
        let pieces: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        let heaps_created = created.load(Ordering::Relaxed);
        let mut destroyed = 0usize;
        {
            let mut g = pool.lock().unwrap();
            for (_, heap_idx, at) in pieces {
                if put_back_from(&mut g, heap_idx, at, 1 << 20, CARD_SPARES).is_some() {
                    destroyed += 1;
                }
            }
        }
        assert_eq!(heaps_created, 1, "16 concurrent 1 MiB takes should create only 1 heap");
        assert_eq!(destroyed, 0, "single spare heap should stay alive, not thrash destroy");
    }

    #[test]
    fn pc_pool_keeps_three_spares_and_avoids_burst_recreation() {
        let pool = Mutex::new(Pool::<usize>::default());
        let ready = Condvar::new();
        let created = AtomicUsize::new(0);
        let take_whole = || {
            take_from(&pool, &ready, HEAP, || Some(created.fetch_add(1, Ordering::Relaxed) + 1)).unwrap()
        };

        // Allocate 4 full PC heaps, then return all 4: 1 excess is released, 3 spares stay.
        let held = [take_whole(), take_whole(), take_whole(), take_whole()];
        assert_eq!(created.load(Ordering::Relaxed), 4);
        let mut released = 0usize;
        {
            let mut p = pool.lock().unwrap();
            for (_, idx, at) in held {
                if put_back_from(&mut p, idx, at, HEAP, max_spares(Kind::Upload as usize)).is_some() {
                    released += 1;
                }
            }
            assert_eq!(p.heaps.iter().flatten().count(), PC_SPARES);
        }
        assert_eq!(released, 1, "only empty heaps beyond PC_SPARES should be released");

        // A follow-up 3-heap burst reuses the 3 kept spares with zero new CreateHeap calls.
        let burst = [take_whole(), take_whole(), take_whole()];
        assert_eq!(created.load(Ordering::Relaxed), 4, "3-heap burst should not recreate heaps");

        // Card pools still keep only 1 spare to preserve scarce VRAM.
        let mut released_card = 0usize;
        {
            let mut p = pool.lock().unwrap();
            for (_, idx, at) in burst {
                if put_back_from(&mut p, idx, at, HEAP, max_spares(Kind::Card as usize)).is_some() {
                    released_card += 1;
                }
            }
            assert_eq!(p.heaps.iter().flatten().count(), CARD_SPARES);
        }
        assert_eq!(released_card, 2);
    }
}
