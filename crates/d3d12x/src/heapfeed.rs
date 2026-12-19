//! The title's graphics heap as one buffer in the card's memory, fed from
//! title memory at the moments the title states a range of it written.
//!
//! Title memory stays what the title reads and writes. The heap's title
//! buffer (the title's resource over its transient pool, frame heaps and
//! pools) gets one buffer in the card's memory, which shaders bind and
//! which is the layer's only copy of it (`crate::shadow`, the fed heap).
//! Its CPU-owned extents go up once when it is made ([`fill`]). After that the
//! title-side hooks call [`written`] with each range the title announces:
//! the bytes are taken from title memory into upload memory at once, on the
//! caller's thread. An announcement can be followed immediately by a raw CPU
//! overwrite of the same address, before any queue submission or fence.
//! A contained update can patch the most recent pending snapshot under the
//! feed lock. Draining the batch ends all mutation of its cuts. memmap
//! supplies the staging arena. Ahead of every host submission the copies
//! queued so far go to the copy queue as one scatter ([`record_scatter`]):
//! where copies overlap the later one's bytes win, and each 1 KiB of the card
//! buffer a copy writes is one group of a dispatch an upload buffer, however
//! many copies there are. The submission's queue waits for them
//! (`Host::behind_copies`). Nothing comes back from the card
//! and nothing is compared: the card's own writes live in the card buffer
//! alone, and the ranges the card alone writes (the title's frame heaps 4
//! and 5, [`cards_own`]) are never a copy's destination.
//!
//! The feed knows nothing of the title's structures: the hooks turn the
//! title's calls into byte ranges.
//!
//! Writers lock the staging lanes for the pages they touch. A multi-page
//! update takes those locks in lane order and queues one contiguous copy.
//!
use std::cell::RefCell;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::shadow::Shadow;
use crate::staging::{Made, Piece, Staging, Want};

/// What the title's announcement was (for the counts only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    /// A cache write-back of cached heap memory.
    WriteBack,
    /// The frame heaps' flip: what was allocated after the write-back job.
    Flip,
    /// A transient page released.
    TransientRelease,
    /// A kept transient page at a kick, up to its cursor.
    TransientKick,
    /// A transient page its context retired and still holds, at the enqueue
    /// of lists that read it.
    TransientRetired,
    /// The material constants pool.
    Material,
    /// The record pool.
    RecordPool,
    /// The instance lists a view's finish job fills (frame heap 5).
    InstanceLists,
    /// A write of the layer's own into title memory ([`layer_wrote`]).
    Layer,
}

/// How many [`Event`]s there are.
const EVENTS: usize = 9;

/// Whether the title-side hooks are all in ([`hooked`]).
static HOOKED: AtomicBool = AtomicBool::new(false);

/// Whether the heap is not fed: said once, at the first ask for its title
/// buffer that finds it cannot be ([`feeding`], [`refused`]).
static NOT_FED: AtomicBool = AtomicBool::new(false);

/// The title-side hooks are all in: announcements will come. Without this
/// the heap is not fed.
pub fn hooked() {
    HOOKED.store(true, Ordering::Relaxed);
}

/// Whether the heap is fed here (or is to be, once its title buffer is
/// asked for): otherwise a hook has nothing to tell.
pub fn on() -> bool {
    HOOKED.load(Ordering::Relaxed) && !NOT_FED.load(Ordering::Acquire)
}

/// A title buffer `[start, start + len)` of the graphics heap is asked for
/// a copy (`crate::shadow`): whether the heap is fed. Says once why not.
pub(crate) fn feeding(start: u64, len: u64) -> bool {
    if NOT_FED.load(Ordering::Acquire) {
        return false;
    }
    if made() {
        return true;
    }
    if !HOOKED.load(Ordering::Relaxed) {
        refused(
            start,
            len,
            "the heap events' hooks, the title's statements that a range of the heap is written, are not all in \
             for this build (`apps/delphinium` `heap_events`)",
        );
        return false;
    }
    if !crate::titleviews::shown(start as usize, len as usize) {
        refused(start, len, "the runtime's views do not show all of its memory");
        return false;
    }
    true
}

/// The heap is not fed from now on, for `why`: each title buffer in it has
/// a host copy of its own, as other title memory (said once).
pub(crate) fn refused(start: u64, len: u64, why: &str) {
    if !NOT_FED.swap(true, Ordering::AcqRel) {
        tracing::warn!("the title's graphics heap {start:#x}+{len:#x} is not fed, its buffers have host copies of their own: {why}");
    }
}

/// Whether the card buffer is made ([`fill`]).
pub(crate) fn made() -> bool {
    RANGE[1].load(Ordering::Acquire) != 0
}

/// A title buffer `[start, start + len)` of the graphics heap that the fed
/// heap does not hold has a host copy of its own beside it (said once: the
/// heap has one title buffer over all of it, and that is what is fed).
pub(crate) fn beside(start: u64, len: u64) {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            "the title's graphics heap: a title buffer {start:#x}+{len:#x} outside the fed heap's range has a host copy of its own (said once)"
        )
    });
}

/// A copy queued: `len` bytes from `offset` of upload buffer `buffer` (cut
/// from arena `arena`, `crate::staging::Piece`), to offset `at` of the card
/// buffer.
pub(crate) struct Queued {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) arena: Option<usize>,
    pub(crate) at: u64,
    pub(crate) len: u64,
    /// Monotonic global publication sequence for cross-thread ordering.
    seq: u64,
}

struct FeedState {
    queued: Vec<Queued>,
    staging: Staging,
    in_flight: Option<usize>,
}

/// One writer thread's pending snapshots and upload arenas. Only the owning
/// thread writes to it; `take_for_send` drains it once per submission.
struct Feed {
    state: FeedState,
    cards_gen: u64,
    cards_own: Arc<Vec<(usize, usize)>>,
}

impl Feed {
    fn new() -> Self {
        Self {
            state: FeedState {
                queued: Vec::new(),
                staging: Staging::new("upload memory of the fed graphics heap", uploads_made),
                in_flight: None,
            },
            cards_gen: 0,
            cards_own: Arc::new(Vec::new()),
        }
    }

    #[inline]
    fn refresh_cards_own(&mut self) {
        let generation = CARDS_GEN.load(Ordering::Acquire);
        if self.cards_gen != generation {
            let guard = CARDS_OWN.read().unwrap_or_else(|e| e.into_inner());
            self.cards_own = Arc::clone(&guard);
            self.cards_gen = generation;
        }
    }
}

/// Per-thread writer slot registered in [`SLOTS`].
struct Slot {
    has_queued: AtomicBool,
    feed: Mutex<Feed>,
}

impl Slot {
    fn new() -> Arc<Self> {
        let slot = Arc::new(Self {
            has_queued: AtomicBool::new(false),
            feed: Mutex::new(Feed::new()),
        });
        SLOTS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::clone(&slot));
        slot
    }
}

/// Maximum bytes per staging cut (matches `memmap::staging::ARENA_PIECE_MOST`)
/// so large announcements reuse 16 MiB arenas instead of creating standalone
/// upload buffers on the hot path.
const MAX_CHUNK: usize = 4 << 20;

#[cfg(not(target_arch = "x86_64"))]
static SEQ: AtomicU64 = AtomicU64::new(0);
static SLOTS: Mutex<Vec<Arc<Slot>>> = Mutex::new(Vec::new());
static FILL_LOCK: Mutex<()> = Mutex::new(());
static CARDS_GEN: AtomicU64 = AtomicU64::new(0);
static CARDS_OWN: std::sync::LazyLock<std::sync::RwLock<Arc<Vec<(usize, usize)>>>> =
    std::sync::LazyLock::new(|| std::sync::RwLock::new(Arc::new(Vec::new())));

thread_local! {
    static THREAD_SLOT: Arc<Slot> = Slot::new();
}

#[inline(always)]
fn next_seq() -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        // SAFETY: invariant TSC on x86-64-v3 gives monotonic global order with zero atomic contention.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        SEQ.fetch_add(1, Ordering::AcqRel) + 1
    }
}

#[inline]
fn with_thread_slot<R>(f: impl FnOnce(&Slot) -> R) -> R {
    THREAD_SLOT.with(|slot| f(slot))
}

pub(crate) fn trim_uploads(finished: u64, now: u64) {
    let slots: Vec<Arc<Slot>> = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut released = Vec::new();
    for slot in &slots {
        let Ok(mut feed) = slot.feed.try_lock() else { continue };
        released.extend(feed.state.staging.trim(finished, now));
    }
    if let Ok(mut staging) = RECORDS.try_lock() {
        released.extend(staging.trim(finished, now));
    }
    if !released.is_empty() {
        tracing::debug!(arenas = released.len(), "fed graphics heap: released idle upload arenas");
        crate::host::reap_now(0, released);
    }
}

/// The heap's title range `[start, end)` once its card buffer is made (0, 0
/// before): asked with no lock. Set once, under the feed's lock.
static RANGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether copies are queued (asked at every submission).
static QUEUED: AtomicBool = AtomicBool::new(false);

/// Since the last frame line: per [`Event`], copies queued and their bytes;
/// then ranges refused (in the card's own memory) and their bytes; ranges
/// dropped before the card buffer was made and their bytes; reads of title
/// memory that faulted and went through the kernel; microseconds the
/// feed's lock was held by announcements.
static COUNTS: [AtomicU64; 2 * EVENTS + 6] = [const { AtomicU64::new(0) }; 2 * EVENTS + 6];
const REFUSED: usize = 2 * EVENTS;
const DROPPED: usize = 2 * EVENTS + 2;
const FAULTED: usize = 2 * EVENTS + 4;
const HELD_US: usize = 2 * EVENTS + 5;

fn count(at: usize, n: u64) {
    COUNTS[at].fetch_add(n, Ordering::Relaxed);
}

/// Upload buffers made for the feed since the start: arenas, buffers of
/// their own; and their bytes.
static MADE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`Staging`]'s note of an upload buffer made.
fn uploads_made(arena: bool, bytes: u64) {
    let i = usize::from(!arena);
    MADE[i].fetch_add(1, Ordering::Relaxed);
    MADE[2 + i].fetch_add(bytes, Ordering::Relaxed);
}

/// Copies `len` bytes of title memory at `src` into `dst` (upload memory
/// of ours). The source lies in the heap's range, which the runtime's views
/// showed whole when the card buffer was made and which stays reserved for
/// the run, so it is read where it is; a fault all the same goes to the
/// kernel's read, and a range the kernel cannot read either is zeros.
#[inline]
fn take(src: usize, dst: *mut u8, len: usize) {
    crate::safecopy::copy_known(src as *const u8, dst, len);
}

/// Whether a consecutive queued copy `(arena, offset, at, len)` from the same
/// staging arena buffer can be coalesced into the previous entry `(prev_arena,
/// prev_offset, prev_at, prev_len)` without introducing any gap.
#[inline]
#[cfg(test)]
fn can_coalesce_span(
    prev_arena: Option<usize>,
    prev_offset: u64,
    prev_at: u64,
    prev_len: u64,
    arena: Option<usize>,
    offset: u64,
    at: u64,
    len: u64,
) -> Option<u64> {
    if arena.is_some()
        && prev_arena == arena
        && prev_offset.checked_add(prev_len) == Some(offset)
        && prev_at.checked_add(prev_len) == Some(at)
    {
        prev_len.checked_add(len)
    } else {
        None
    }
}

impl FeedState {
    fn push_queued(&mut self, slot_flag: &AtomicBool, piece: Piece, at: u64, len: u64) {
        let Piece { buffer, offset, arena, .. } = piece;
        let seq = next_seq();
        let was_empty = self.queued.is_empty();
        self.queued.push(Queued { buffer, offset, arena, at, len, seq });
        if was_empty {
            slot_flag.store(true, Ordering::SeqCst);
            QUEUED.store(true, Ordering::SeqCst);
        }
    }

    /// Title bytes `[from, to)` of the heap into upload memory, and their
    /// copy queued, in this thread's own feed.
    fn queue(
        &mut self,
        slot_flag: &AtomicBool,
        start: usize,
        from: usize,
        to: usize,
        made: &mut Option<Made>,
    ) -> Result<(), Want> {
        let at = (from - start) as u64;
        let len = (to - from) as u64;
        let piece = self.staging.cut_from(len, made)?;
        take(from, piece.data, to - from);
        self.push_queued(slot_flag, piece, at, len);
        Ok(())
    }
}

impl Feed {
    /// Stage the known CPU-owned extents as one allocation. Making that cut
    /// first keeps initialization atomic if Windows refuses the allocation.
    fn first_fill(
        &mut self,
        slot_flag: &AtomicBool,
        start: usize,
        end: usize,
        made: &mut Option<Made>,
    ) -> Result<(), Want> {
        self.refresh_cards_own();
        let Feed { state, cards_own, .. } = self;
        let cards: &[(usize, usize)] = cards_own;
        let bytes = outside(start, end, cards).map(|(a, b)| b - a).sum::<usize>();
        if bytes == 0 {
            return Ok(());
        }
        if bytes == end - start {
            return state.queue(slot_flag, start, start, end, made);
        }
        let piece = state.staging.cut_from(bytes as u64, made)?;
        let mut used = 0usize;
        let mut ranges = CpuRanges::new(start, end);
        while let Some((a, b)) = ranges.next(cards) {
            // SAFETY: the disjoint extents total exactly the bytes of our cut.
            let data = unsafe { piece.data.add(used) };
            take(a, data, b - a);
            let view = Piece {
                buffer: piece.buffer.clone(),
                offset: piece.offset + used as u64,
                data,
                arena: piece.arena,
            };
            state.push_queued(slot_flag, view, (a - start) as u64, (b - a) as u64);
            used += b - a;
        }
        Ok(())
    }
}

/// No upload memory could be made for a range of the heap: it did not go
/// up (said once).
fn no_upload_memory() {
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| tracing::warn!("the fed graphics heap: no upload memory; a range did not go up (said once)"));
}

/// The fed heap `shadow` (`Shadow::fed`) is made: it is registered, and its
/// CPU-owned ranges go up from title memory, under [`FILL_LOCK`] (an
/// announcement is then either before it, and inside it, or after it, and
/// queued). Its upload memory is made first with no lock held
/// ([`Feed`]); the lock is then taken again, and if another fill came first
/// what was made is dropped with the lock let go. False if no upload memory
/// could be had for it (the heap is then not fed), or if another fill came
/// first.
pub(crate) fn fill(shadow: &Arc<Shadow>) -> bool {
    let (start, len) = shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    let mut made: Option<Made> = None;
    with_thread_slot(|slot| loop {
        let _fill = FILL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if FED.get().is_some() {
            drop(_fill);
            drop(made);
            return false;
        }
        let res = {
            let mut feed = slot.feed.lock().unwrap_or_else(|e| e.into_inner());
            feed.first_fill(&slot.has_queued, start, end, &mut made)
        };
        if let Err(want) = res {
            drop(_fill);
            drop(made.take());
            match want.make() {
                Some(m) => {
                    made = Some(m);
                    continue;
                }
                None => {
                    no_upload_memory();
                    return false;
                }
            }
        }
        // (Before the range: a caller that finds the range finds the copy.)
        let _ = FED.set(shadow.clone());
        RANGE[0].store(start as u64, Ordering::Release);
        RANGE[1].store(end as u64, Ordering::Release);
        drop(_fill);
        drop(made);
        tracing::info!(
            "the title's graphics heap {start:#x}+{len:#x}: one buffer in the card's memory, fed from title memory at the \
             title's announcements through the copy queue; nothing compared, nothing fetched back, no guards"
        );
        return true;
    })
}

/// The fed heap, if it holds title memory `[start, start + len)`: another
/// title buffer inside the heap's shares its copy. Lock-free via [`FED`] and
/// [`RANGE`] (set once in [`fill`] before [`RANGE`] is published).
pub(crate) fn holding(start: u64, len: u64) -> Option<Arc<Shadow>> {
    holds(start, len).then(|| FED.get().cloned()).flatten()
}

/// Whether title memory `[at, at + len)` lies in the fed heap (two loads).
pub(crate) fn holds(at: u64, len: u64) -> bool {
    let end = RANGE[1].load(Ordering::Acquire);
    end != 0 && at >= RANGE[0].load(Ordering::Acquire) && at.saturating_add(len) <= end
}

/// The fed heap's copy once its card buffer is made, with no lock: it is
/// made once and never let go (the feed holds it for the run), so what
/// is made on its buffer or answers with it needs no count of its own.
static FED: OnceLock<Arc<Shadow>> = OnceLock::new();

/// [`FED`], if title memory `[at, at + len)` lies in the fed heap.
pub(crate) fn copy_holding(at: u64, len: u64) -> Option<&'static Arc<Shadow>> {
    if !holds(at, len) {
        return None;
    }
    FED.get()
}

/// The card buffer, with the title range it is of (start, bytes), once it
/// is made. Lock-free: `fill` initializes [`FED`] and `RANGE[0]` before
/// releasing `RANGE[1]`.
pub(crate) fn card_buffer() -> Option<(ID3D12Resource, u64, u64)> {
    let end = RANGE[1].load(Ordering::Acquire);
    if end == 0 {
        return None;
    }
    let start = RANGE[0].load(Ordering::Acquire);
    let fed = FED.get()?;
    Some((fed.buffer.clone(), start, end - start))
}

/// Walk the gaps in the sorted GPU-owned ranges. The cursor stores only
/// indices so a writer can stage each gap before asking for the next.
struct CpuRanges {
    at: usize,
    end: usize,
    index: usize,
}

impl CpuRanges {
    fn new(at: usize, end: usize) -> Self {
        Self { at, end, index: 0 }
    }

    fn next(&mut self, skip: &[(usize, usize)]) -> Option<(usize, usize)> {
        while self.at < self.end {
            let start = self.at;
            if let Some(&(a, b)) = skip.get(self.index)
                && a < self.end
            {
                self.index += 1;
                self.at = self.at.max(b);
                if start < a {
                    return Some((start, a));
                }
            } else {
                self.at = self.end;
                return Some((start, self.end));
            }
        }
        None
    }
}

fn outside(from: usize, to: usize, skip: &[(usize, usize)]) -> impl Iterator<Item = (usize, usize)> {
    let mut gaps = CpuRanges::new(from, to);
    std::iter::from_fn(move || gaps.next(skip))
}

/// Queues `[from, to)` into the calling thread's own [`Slot`] with zero
/// cross-thread writer contention. Ranges larger than [`MAX_CHUNK`] are split
/// so they reuse 16 MiB staging arenas instead of creating standalone upload
/// buffers on the hot path.
fn written_local(start: usize, from: usize, to: usize, event: Event, report: bool) {
    // Copies larger than this release `slot.feed` across the WC `memcpy` (`take`)
    // so `delphinium-submit` (`take_for_send`) never stalls behind large title writes.
    const UNLOCK_FROM: usize = 512;
    with_thread_slot(|slot| {
        let mut at = from;
        let mut made: Option<Made> = None;
        let mut refused = false;
        loop {
            let step = {
                let mut feed = slot.feed.lock().unwrap_or_else(|e| e.into_inner());
                let held = report.then(std::time::Instant::now);
                feed.refresh_cards_own();
                let Feed { state, cards_own, .. } = &mut *feed;
                let cards: &[(usize, usize)] = cards_own;
                let mut action: Option<Result<(Piece, usize, usize), (Want, usize)>> = None;
                let mut pieces = CpuRanges::new(at, to);
                let mut kept = 0;
                'pieces: while let Some((a, b)) = pieces.next(cards) {
                    let mut cur = a;
                    while cur < b {
                        let chunk_end = cur.saturating_add(MAX_CHUNK).min(b);
                        let chunk_len = chunk_end - cur;
                        if chunk_len > UNLOCK_FROM {
                            match state.staging.cut_from(chunk_len as u64, &mut made) {
                                Ok(piece) => {
                                    state.in_flight = piece.arena;
                                    action = Some(Ok((piece, cur, chunk_end)));
                                    break 'pieces;
                                }
                                Err(want) => {
                                    action = Some(Err((want, cur)));
                                    break 'pieces;
                                }
                            }
                        }
                        match state.queue(&slot.has_queued, start, cur, chunk_end, &mut made) {
                            Ok(()) => {
                                kept += chunk_len;
                                if report {
                                    count(2 * event as usize, 1);
                                    count(2 * event as usize + 1, chunk_len as u64);
                                }
                                cur = chunk_end;
                            }
                            Err(want) => {
                                action = Some(Err((want, cur)));
                                break 'pieces;
                            }
                        }
                    }
                }
                let stopped = match &action {
                    Some(Ok((_, cur, _))) => *cur,
                    Some(Err((_, cur))) => *cur,
                    None => to,
                };
                let passed = stopped - at;
                if kept < passed {
                    if !refused {
                        count(REFUSED, 1);
                        refused = true;
                    }
                    count(REFUSED + 1, (passed - kept) as u64);
                }
                if let Some(held) = held {
                    count(HELD_US, held.elapsed().as_micros() as u64);
                }
                action
            };
            drop(made.take());
            match step {
                None => return,
                Some(Ok((piece, cur, chunk_end))) => {
                    let chunk_len = chunk_end - cur;
                    take(cur, piece.data, chunk_len);
                    {
                        let mut feed = slot.feed.lock().unwrap_or_else(|e| e.into_inner());
                        feed.state.in_flight = None;
                        feed.state.push_queued(&slot.has_queued, piece, (cur - start) as u64, chunk_len as u64);
                    }
                    if report {
                        count(2 * event as usize, 1);
                        count(2 * event as usize + 1, chunk_len as u64);
                    }
                    at = chunk_end;
                    if at >= to {
                        return;
                    }
                }
                Some(Err((want, a))) => match want.make() {
                    Some(m) => {
                        made = Some(m);
                        at = a;
                    }
                    None => {
                        no_upload_memory();
                        return;
                    }
                },
            }
        }
    });
}

/// These bytes of title memory, `[address, address + len)`, are final now
/// (`event`: what the title's announcement was). Cut to the heap's range:
/// their copy into the card buffer is queued, with the bytes as they are
/// now, ahead of the next host submission; what lies in the card's own
/// ranges ([`cards_own`]) is refused (counted). Before the card buffer is
/// made they are dropped (counted): its first fill carries them. Called
/// from any title thread.
pub fn written(address: usize, len: usize, event: Event) {
    if len == 0 || !on() {
        return;
    }
    let end = address.saturating_add(len);
    // Outside the heap, once its range is known: no lock.
    let stop = RANGE[1].load(Ordering::Acquire) as usize;
    let start = RANGE[0].load(Ordering::Relaxed) as usize;
    if stop != 0 && (address >= stop || end <= start) {
        return;
    }
    let _prof = crate::host::prof::scope(crate::host::prof::HEAPFEED);
    let report = tracing::enabled!(tracing::Level::DEBUG);
    let (start, stop) = if stop != 0 {
        (start, stop)
    } else {
        // Re-check under `FILL_LOCK` so we don't miss a concurrent `fill`.
        let _fill = FILL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let stop = RANGE[1].load(Ordering::Acquire) as usize;
        if stop == 0 {
            count(DROPPED, 1);
            count(DROPPED + 1, len as u64);
            return;
        }
        (RANGE[0].load(Ordering::Relaxed) as usize, stop)
    };
    let (from, to) = (address.max(start), end.min(stop));
    if from < to {
        written_local(start, from, to, event, report);
    }
}

/// The layer itself wrote title memory `[at, at + len)` on the CPU (a value
/// a title list writes when it has run, what a card wrote put back, a title
/// copy carried out in memory: `crate::watch::our_write`,
/// `crate::queue::Written`): what of it lies in the fed heap goes up to the
/// card buffer as an announcement does, since title memory is the truth of
/// every byte the CPU writes there.
pub(crate) fn layer_wrote(at: usize, len: usize) {
    let (start, end) = (RANGE[0].load(Ordering::Acquire) as usize, RANGE[1].load(Ordering::Acquire) as usize);
    if end != 0 && at < end && at.saturating_add(len) > start {
        written(at, len, Event::Layer);
    }
}

/// The set of title address ranges `[from, to)` the card alone writes (the
/// title's frame heaps 4 and 5) is now `ranges`: what an announcement holds
/// there is refused ([`written`]). The hooks tell it at each frame flip.
pub fn cards_own(ranges: &[(usize, usize)]) {
    let mut own: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| a < b).collect();
    own.sort_unstable();
    let mut joined: Vec<(usize, usize)> = Vec::with_capacity(own.len());
    for (a, b) in own {
        match joined.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => joined.push((a, b)),
        }
    }
    *CARDS_OWN.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(joined);
    CARDS_GEN.fetch_add(1, Ordering::Release);
}

/// For the frame line, when the heap is fed: per frame, the copies queued
/// and their megabytes by [`Event`], the ranges refused and dropped, and
/// the microseconds announcements held the feed's lock. (What the copy
/// queue was sent, and the submissions put behind it: `crate::host`
/// `copy_line`.)
pub(crate) fn line(frames: f64) {
    let c: [u64; 2 * EVENTS + 6] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if !made() {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let e = |event: Event| (n(c[2 * event as usize]), mb(c[2 * event as usize + 1]));
    let [w, f, r, k, t, m, p, i, l] = [
        Event::WriteBack,
        Event::Flip,
        Event::TransientRelease,
        Event::TransientKick,
        Event::TransientRetired,
        Event::Material,
        Event::RecordPool,
        Event::InstanceLists,
        Event::Layer,
    ]
    .map(e);
    tracing::debug!(
        "the fed graphics heap per frame: copies queued (MB) at cache write-backs {:.1} ({:.2}), the frame heaps' flip \
         {:.1} ({:.2}), transient releases {:.1} ({:.2}), transient kicks {:.1} ({:.2}), retired transient pages still held at an \
         enqueue {:.1} ({:.2}), the material constants {:.1} \
         ({:.2}), the record pool {:.1} ({:.2}), views' instance lists {:.1} ({:.2}), writes of ours {:.1} ({:.2}); ranges refused in the card's own \
         memory {:.2} ({:.3} MB), dropped before \
         the card buffer was made {:.2} ({:.3} MB); the feed's lock held by announcements {:.0} microseconds; reads of \
         title memory that faulted {:.2}",
        w.0,
        w.1,
        f.0,
        f.1,
        r.0,
        r.1,
        k.0,
        k.1,
        t.0,
        t.1,
        m.0,
        m.1,
        p.0,
        p.1,
        i.0,
        i.1,
        l.0,
        l.1,
        n(c[REFUSED]),
        mb(c[REFUSED + 1]),
        n(c[DROPPED]),
        mb(c[DROPPED + 1]),
        n(c[HELD_US]),
        n(c[FAULTED]),
    );
}

/// Whether copies wait for a submission ([`take_for_send`]).
pub(crate) fn queued() -> bool {
    QUEUED.load(Ordering::Acquire)
}

/// The copies queued so far, for submission `number`, in order of publication, with the card
/// buffer they go to: every slot's, its upload arenas held to `number`.
pub(crate) fn take_for_send(number: u64) -> Option<(Vec<Queued>, ID3D12Resource)> {
    let buffer = &FED.get()?.buffer;
    QUEUED.store(false, Ordering::SeqCst);
    thread_local! {
        static ACTIVE_SLOTS: RefCell<Vec<Arc<Slot>>> = const { RefCell::new(Vec::new()) };
    }
    ACTIVE_SLOTS.with(|cell| {
        let mut active = cell.borrow_mut();
        active.clear();
        {
            let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner());
            active.extend(slots.iter().filter(|s| s.has_queued.load(Ordering::SeqCst)).cloned());
        }
        let mut batches: Vec<Vec<Queued>> = Vec::with_capacity(active.len());
        let mut total = 0usize;
        for slot in active.drain(..) {
            let batch = {
                let mut feed = slot.feed.lock().unwrap_or_else(|e| e.into_inner());
                let state = &mut feed.state;
                slot.has_queued.store(false, Ordering::Release);
                state.staging.take_all_except(number, state.in_flight);
                std::mem::take(&mut state.queued)
            };
            if !batch.is_empty() {
                total += batch.len();
                batches.push(batch);
            }
        }
        let queued = match batches.len() {
            0 => return None,
            1 => batches.pop().unwrap(),
            _ => {
                // Each slot's `queued` is already monotonically sorted by `seq`
                // (assigned under `slot.feed.lock()`), so merge in O(N) moves.
                let mut merged = Vec::with_capacity(total);
                let mut iters: Vec<std::iter::Peekable<std::vec::IntoIter<Queued>>> =
                    batches.into_iter().map(|b| b.into_iter().peekable()).collect();
                while iters.len() > 1 {
                    let mut best = 0;
                    let mut best_seq = iters[0].peek().unwrap().seq;
                    for (i, it) in iters.iter_mut().enumerate().skip(1) {
                        let seq = it.peek().unwrap().seq;
                        if seq < best_seq {
                            best = i;
                            best_seq = seq;
                        }
                    }
                    merged.push(iters[best].next().unwrap());
                    if iters[best].peek().is_none() {
                        let _ = iters.swap_remove(best);
                    }
                }
                if let Some(last) = iters.pop() {
                    merged.extend(last);
                }
                merged
            }
        };
        Some((queued, buffer.clone()))
    })
}

/// Bytes of upload memory a group of the scatter (`passes/scatter.hlsl`) puts, a lane a dword.
const WINDOW: u32 = 1024;

/// Upload memory of the scatter's piece records and windows.
static RECORDS: Mutex<Staging> = Mutex::new(Staging::new("upload memory of the fed graphics heap's scatter records", uploads_made));

/// Raw COM pointer key for comparing `ID3D12Resource`s without `QueryInterface`.
#[derive(Clone, Copy)]
struct BufPtr<'a>(&'a ID3D12Resource);

impl PartialEq for BufPtr<'_> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.as_raw() == other.0.as_raw()
    }
}

impl Eq for BufPtr<'_> {}

#[derive(Default)]
struct ScatterScratch {
    starts: Vec<(u64, usize)>,
    heap: BinaryHeap<(usize, u64)>,
    records: Vec<u32>,
    pool: Vec<Vec<[u32; 3]>>,
    dispatches: Vec<(usize, [u32; 3], u64, u32)>,
}

thread_local! {
    static SCATTER_SCRATCH: RefCell<ScatterScratch> = RefCell::new(ScatterScratch::default());
}

/// What a batch of copies `(upload buffer, upload offset, heap offset, bytes)`, in order of
/// publication, writes: of each copy, what no later one writes; as pieces `[upload offset,
/// heap offset, bytes]` by upload buffer, each buffer's in upload order.
fn pieces<'a, C, B: PartialEq + Copy>(
    batch: &'a [C],
    get: impl Fn(&'a C) -> (B, u64, u64, u64),
    scratch: &mut ScatterScratch,
) -> Vec<(B, Vec<[u32; 3]>)> {
    let mut out: Vec<(B, Vec<[u32; 3]>)> = Vec::new();
    if batch.is_empty() {
        return out;
    }
    // Only starts need sorting. The most recently published active copy
    // wins until its end or a newer start. Overwritten copies stay on the
    // heap only if they can become visible again.
    scratch.starts.clear();
    scratch.starts.reserve(batch.len());
    scratch.heap.clear();
    for (idx, item) in batch.iter().enumerate() {
        let (_, _, at, len) = get(item);
        if len != 0 {
            scratch.starts.push((at, idx));
        }
    }
    scratch.starts.sort_unstable_by_key(|&(at, _)| at);
    let mut top: Option<(usize, u64)> = None;
    let mut run_start = 0;
    let mut emit = |idx: usize, a: u64, n: u64| {
        let (buffer, offset, at, _) = get(&batch[idx]);
        let i = out.iter().position(|o| o.0 == buffer).unwrap_or_else(|| {
            let mut v = scratch.pool.pop().unwrap_or_default();
            v.clear();
            out.push((buffer, v));
            out.len() - 1
        });
        out[i].1.push([(offset + a - at) as u32, a as u32, n as u32]);
    };
    for &(pos, i) in &scratch.starts {
        // Retire winners up to this start. An older write may have
        // expired while hidden, in which case it emits nothing.
        while let Some((winner, until)) = top.filter(|&(_, end)| end <= pos) {
            if until > run_start {
                emit(winner, run_start, until - run_start);
                run_start = until;
            }
            top = scratch.heap.pop();
        }
        let end = pos + get(&batch[i]).3;
        if let Some((winner, until)) = top {
            if winner > i {
                if end > until {
                    scratch.heap.push((i, end));
                }
                continue;
            }
            if pos > run_start {
                emit(winner, run_start, pos - run_start);
            }
            if until > end {
                scratch.heap.push((winner, until));
            }
        }
        top = Some((i, end));
        run_start = pos;
    }
    while let Some((i, end)) = top {
        if end > run_start {
            emit(i, run_start, end - run_start);
            run_start = end;
        }
        top = scratch.heap.pop();
    }
    for (_, v) in &mut out {
        v.sort_unstable_by_key(|p| p[0]);
    }
    out
}

/// After resolving overlaps, a separate transfer list may take large
/// complete dword ranges. Record only the remainder in scatter dispatches.
/// Records `batch` (drained, for submission `number`) into the card buffer `heap` on `list`, an
/// open list of the copy queue: of each upload buffer the batch's copies come from, a dispatch of
/// a group a KiB of what the batch staged there, the work its bytes whatever the copies; then a
/// UAV barrier. Nothing where there is no upload memory for the records (said once). Returns
/// the records' upload buffer where it is one of its own, for the caller to keep until `number`
/// has finished; counts pieces and bytes into `count`.
pub(crate) fn record_scatter(
    list: &ID3D12GraphicsCommandList,
    batch: &[Queued],
    heap: &ID3D12Resource,
    number: u64,
    count: impl FnOnce(u64, u64),
    acquire_transfer: impl FnOnce() -> Option<ID3D12GraphicsCommandList>,
) -> Option<ID3D12Resource> {
    static PASS: OnceLock<Option<crate::rt::Pass>> = OnceLock::new();
    const CODE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/passes/scatter.dxil"));
    let shape = crate::rt::RootShape { constants: 3, srvs: 3, uavs: 1 };
    let Some(pass) = PASS.get_or_init(|| crate::rt::pass(&crate::host::host()?.device, "scatter", CODE, &shape)) else {
        crate::host::fail(format_args!("the fed graphics heap's scatter has no pipeline"));
    };
    SCATTER_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let pieces = pieces(batch, |q| (BufPtr(&q.buffer), q.offset, q.at, q.len), &mut scratch);
        let result = (|| -> Option<ID3D12Resource> {
            if pieces.is_empty() {
                count(0, 0);
                return None;
            }
            let n = pieces.iter().map(|(_, v)| v.len()).sum::<usize>();
            let total_groups: usize = pieces
                .iter()
                .map(|(_, v)| ((v[v.len() - 1][0] + v[v.len() - 1][2]) - (v[0][0] & !3)).div_ceil(WINDOW) as usize)
                .sum();
            let bytes: u64 = pieces.iter().flat_map(|(_, v)| v).map(|p| u64::from(p[2])).sum();
            count(n as u64, bytes);

            // These ranges cannot share a destination dword with scatter's
            // masked updates. Require enough work to cover the two queue waits.
            let large = |p: &[u32; 3]| p[2] >= 64 * 1024 && (p[0] | p[1] | p[2]) & 3 == 0;
            let transfer = if bytes >= 1 << 20 && pieces.iter().flat_map(|(_, v)| v)
                .filter(|p| large(p)).map(|p| u64::from(p[2])).sum::<u64>() >= 1 << 20
            {
                acquire_transfer()
            } else {
                None
            };
            if let Some(dma) = &transfer {
                let mut moved = 0;
                for (buffer, ranges) in &pieces {
                    for &[src, dst, size] in ranges.iter().filter(|p| large(p)) {
                        // SAFETY: the sweep produced disjoint output intervals.
                        // Both ends are retained through the normal upload fence.
                        unsafe { dma.CopyBufferRegion(heap, dst.into(), buffer.0, src.into(), size.into()) };
                        moved += 1;
                    }
                }
                if moved == n {
                    return None;
                }
            }
            // Each buffer's pieces, then of each of its KiB from the dword of its first byte, the first
            // piece ending past its start, then the count: the dispatch's t1 and t2.
            let ScatterScratch { records, dispatches, .. } = &mut *scratch;
            records.clear();
            records.reserve(3 * n + total_groups + pieces.len());
            dispatches.clear();
            // A transferred span also splits the scatter window table: no
            // thread groups are launched just to traverse the resulting hole.
            let remaining = pieces.iter().enumerate().flat_map(|(bi, (_, ranges))| {
                ranges.split(|p| transfer.is_some() && large(p))
                    // A dispatch searches disjoint source intervals. A repeated source
                    // needs a separate table even when the destinations are disjoint.
                    .flat_map(|v| v.chunk_by(|a, b| a[0] + a[2] <= b[0]))
                    .map(move |v| (bi, v))
            });
            for (bi, v) in remaining {
                let (base, end) = (v[0][0] & !3, v[v.len() - 1][0] + v[v.len() - 1][2]);
                let groups = (end - base).div_ceil(WINDOW);
                let at = records.len() as u64 * 4;
                records.extend(v.iter().flatten());
                let mut i = 0;
                for w in 0..groups {
                    while v[i][0] + v[i][2] <= base + w * WINDOW {
                        i += 1;
                    }
                    records.push(i as u32);
                }
                records.push(v.len() as u32);
                dispatches.push((bi, [base, end, v.len() as u32], at, groups));
            }
            let mut made = None;
            let cut = loop {
                let mut staging = RECORDS.lock().unwrap_or_else(|e| e.into_inner());
                match staging.cut_from(records.len() as u64 * 4, &mut made) {
                    Ok(cut) => {
                        staging.taken(cut.arena, number);
                        break cut;
                    }
                    Err(want) => {
                        drop(staging);
                        match want.make() {
                            Some(m) => made = Some(m),
                            None => {
                                no_upload_memory();
                                return None;
                            }
                        }
                    }
                }
            };
            // SAFETY: the cut is mapped upload memory of as many bytes, ours alone; the list is open; the
            // pass is static; the upload buffers and the card buffer stay live until `number` has
            // finished (the batch's and the records' are held to it).
            unsafe {
                std::ptr::copy_nonoverlapping(records.as_ptr(), cut.data.cast(), records.len());
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootUnorderedAccessView(4, heap.GetGPUVirtualAddress());
                let address = cut.buffer.GetGPUVirtualAddress() + cut.offset;
                for &(bi, shape, at, groups) in dispatches.iter() {
                    let buffer = pieces[bi].0.0;
                    list.SetComputeRoot32BitConstants(0, 3, shape.as_ptr().cast(), 0);
                    list.SetComputeRootShaderResourceView(1, buffer.GetGPUVirtualAddress());
                    list.SetComputeRootShaderResourceView(2, address + at);
                    list.SetComputeRootShaderResourceView(3, address + at + u64::from(shape[2]) * 12);
                    list.Dispatch(groups, 1, 1);
                }
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
            }
            cut.arena.is_none().then_some(cut.buffer)
        })();
        for (_, v) in pieces {
            if scratch.pool.len() < 32 {
                scratch.pool.push(v);
            }
        }
        result
    })
}

#[cfg(test)]
fn queued_count() -> usize {
    let slots = SLOTS.lock().unwrap_or_else(|e| e.into_inner()).clone();
    slots
        .iter()
        .map(|s| s.feed.lock().unwrap_or_else(|e| e.into_inner()).state.queued.len())
        .sum()
}

#[cfg(test)]
#[path = "heapfeed_publication_tests.rs"]
mod publication;

#[cfg(test)]
mod tests {
    use super::*;

    /// Up to `n` copies `(source, offset in it, heap offset, bytes)` in order of publication: short
    /// and long, aligned and not, many overlapping, to random spots of a `heap`-byte buffer;
    /// staged as the feed stages them, each of `sources` sources of `source` bytes filled from its
    /// start, a copy on 16 bytes or right after the one before.
    fn random_copies(seed: u64, n: usize, heap: u64, sources: usize, source: u64) -> Vec<(usize, u64, u64, u64)> {
        let mut x = seed | 1;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let mut used = vec![0u64; sources];
        let mut copies = Vec::new();
        for _ in 0..n {
            let len = 1 + next() % [7, 300, 5000, 40_000][(next() % 4) as usize];
            let s = (next() % sources as u64) as usize;
            let offset = if next() % 3 == 0 { used[s] } else { used[s].next_multiple_of(16) };
            if offset + len > source {
                break;
            }
            used[s] = offset + len;
            copies.push((s, offset, next() % (heap - len), len));
        }
        copies
    }

    #[test]
    fn overlapping_uploads_resume_only_the_visible_tails() {
        // The newest write hides all three older ones. The middle
        // write expires under it, and the first write resumes last.
        let copies = [
            (0, 0, 0, 80),
            (1, 0, 8, 56),
            (2, 0, 16, 16),
            (3, 0, 16, 32),
        ];
        let got = pieces(&copies, |&c| c, &mut ScatterScratch::default());
        assert_eq!(got, vec![
            (0, vec![[0, 0, 8], [64, 64, 16]]),
            (1, vec![[0, 8, 8], [40, 48, 16]]),
            (3, vec![[0, 16, 32]]),
        ]);
    }

    #[test]
    fn pieces_write_what_the_copies_write_in_order() {
        // A byte stands for (source, byte of it): the pieces, in any order, write what the copies
        // write one after the other, no byte twice, each source's in its order.
        const HEAP: u64 = 1 << 16;
        let mut scratch = ScatterScratch::default();
        for seed in 1..200u64 {
            let copies = random_copies(seed, 1 + seed as usize % 60, HEAP, 3, 1 << 20);
            let mut want = vec![u64::MAX; HEAP as usize];
            for &(s, offset, at, len) in &copies {
                for k in 0..len {
                    want[(at + k) as usize] = (s as u64) << 32 | (offset + k);
                }
            }
            let mut got = vec![u64::MAX; HEAP as usize];
            for (s, v) in pieces(&copies, |&c| c, &mut scratch) {
                assert!(v.is_sorted_by_key(|p| p[0]), "seed {seed}: out of upload order");
                for [offset, at, len] in v {
                    for k in 0..len {
                        let b = (at + k) as usize;
                        assert_eq!(got[b], u64::MAX, "seed {seed}: two pieces write byte {b}");
                        got[b] = (s as u64) << 32 | u64::from(offset + k);
                    }
                }
            }
            assert_eq!(got, want, "seed {seed}");
        }
        // Edge cases: empty, zero-length, touching, identical bounds, and full overwrite.
        assert!(pieces(&[] as &[(usize, u64, u64, u64)], |&c| c, &mut scratch).is_empty());
        let edge = [(0usize, 0u64, 10u64, 20u64), (1, 0, 10, 20), (0, 20, 30, 0), (0, 32, 30, 10)];
        let got = pieces(&edge, |&c| c, &mut scratch);
        assert_eq!(got, vec![(1, vec![[0, 10, 20]]), (0, vec![[32, 30, 10]])]);
    }

    #[test]
    #[ignore = "requires D3D12"]
    fn scatter_writes_what_the_copies_write_in_order() {
        use crate::{host::host, hostmem::Pool};
        const HEAP: u64 = 4 << 20;
        const SOURCE: u64 = 16 << 20;
        let h = host().expect("D3D12");
        // Records on a list of the graphics queue, runs it and waits.
        let run = |record: &dyn Fn(&ID3D12GraphicsCommandList) -> Option<ID3D12Resource>| {
            let list = h.new_list().unwrap();
            let keep = record(&list.list);
            list.close();
            h.execute(&[&list]);
            drop(keep);
        };
        let upload = |bytes: &[u8]| {
            let (buffer, ptr) = h.upload_buffer(Pool::Upload, bytes.len() as u64).unwrap();
            // SAFETY: mapped upload memory of as many bytes.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
            buffer
        };
        let heap = h.uav_buffer(Pool::Copies, HEAP).unwrap();
        let mut want: Vec<u8> = (0..HEAP).map(|i| (i * 7 + 3) as u8).collect();
        let seed = upload(&want);
        // SAFETY: both buffers are live until the run has finished.
        run(&|l| {
            unsafe { l.CopyBufferRegion(&heap, 0, &seed, 0, HEAP) };
            None
        });
        let sources: Vec<(ID3D12Resource, Vec<u8>)> = (0..3u64)
            .map(|s| (0..SOURCE).map(|i| (i.wrapping_mul(2654435761) >> (8 + s)) as u8 ^ (s as u8 * 85)).collect())
            .map(|bytes: Vec<u8>| (upload(&bytes), bytes))
            .collect();
        let rb = h.read_back_buffer(Pool::ReadBack, HEAP).unwrap();
        let transfer = std::env::var("DELPHINIUM_DMA_UPLOADS").as_deref() == Ok("1");
        for round in (1..=23u64).chain(1..=23u64) {
            let copies = match round {
                22 => vec![(0,0,0,HEAP),(1,9,65536,64),(2,123,2*65536,8),(1,255,HEAP-8192,8192)],
                23 => vec![(1,3,0,16),(0,0,16,2<<20),(2,1,16+(2<<20),1023),(0,2<<20,3<<20,1<<20)],
                20 => vec![(0,0,0,HEAP),(1,0,65536,65536),(2,3,2*65536,4096),(1,12,3*65536,5),(1,32,HEAP-1024,1024)],
                21 => vec![(0,0,0,HEAP),(1,0,0,4),(2,2,HEAP-4,4),(1,40,1<<20,32),(2,0,1<<21,4)],
                5 => vec![(0, 0, 0, HEAP)],
                6 => vec![(0, 0, 0, HEAP), (1, 3, 1023, 2), (2, 13, HEAP - 1, 1)],
                7 => vec![(1, 1, 5, 2047), (2, 0, 2052, 5120), (0, 7, 8192, 1027)],
                8 => vec![(2, 0, 0, 4096), (2, SOURCE - 4096, HEAP - 4096, 4096)],
                9 => vec![(0, 3, 1, HEAP - 2), (1, 33, 129, 5), (2, 70, HEAP - 31, 23)],
                10 => (0..64).map(|i| ((i % 3) as usize, i * 65536, (63 - i) * 65536, 65536)).collect(),
                11 => vec![(0, 1, 0, HEAP), (1, 23, 1020, HEAP - 2048), (2, 7, 1110, 32)],
                _ => random_copies(round * 0x9E37_79B9, 400 * round as usize, HEAP, 3, SOURCE),
            };
            let mut batch = Vec::new();
            for (i, &(s, offset, at, len)) in copies.iter().enumerate() {
                want[at as usize..(at + len) as usize].copy_from_slice(&sources[s].1[offset as usize..(offset + len) as usize]);
                batch.push(Queued { buffer: sources[s].0.clone(), offset, arena: Some(0), at, len, seq: i as u64 + 1 });
            }
            let moved = h.check_heap_batch(&batch, &heap);
            if matches!(round, 5 | 10 | 21 | 22 | 23) {
                assert_eq!(moved, transfer, "round {round}: unexpected transfer path");
            }
            // SAFETY: both buffers are live until the run has finished.
            run(&|l| {
                unsafe { l.CopyBufferRegion(&rb, 0, &heap, 0, HEAP) };
                None
            });
            let mut data = std::ptr::null_mut();
            // SAFETY: the read-back has landed; HEAP bytes are mapped.
            unsafe {
                rb.Map(0, None, Some(&mut data)).unwrap();
                let got = std::slice::from_raw_parts(data as *const u8, HEAP as usize);
                let first = got.iter().zip(&want).position(|(a, b)| a != b);
                rb.Unmap(0, None);
                assert_eq!(first, None, "round {round} ({} copies): first differing byte", copies.len());
            }
        }
    }

    /// Not a check: one batch of 16 MiB cut into ever more copies, as a copy each on a copy
    /// queue and as the scatter on a compute queue, timed running and recording.
    #[test]
    #[ignore = "requires D3D12; prints timings"]
    fn scatter_time_follows_bytes_not_copies() {
        use crate::{host::host, hostmem::Pool};
        const BYTES: u64 = 16 << 20;
        let h = host().expect("D3D12");
        let heap = h.uav_buffer(Pool::Copies, 4 * BYTES).unwrap();
        let (source, _) = h.upload_buffer(Pool::Upload, BYTES).unwrap();
        // Least microseconds of five runs of `record` on a new queue of `kind`, from the send to
        // the fence (less an empty list's) and while recording.
        let timed = |kind: D3D12_COMMAND_LIST_TYPE, record: &dyn Fn(&ID3D12GraphicsCommandList) -> Option<ID3D12Resource>| unsafe {
            let device = &h.device;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).unwrap();
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut value = 0;
            let mut run = |record: &dyn Fn(&ID3D12GraphicsCommandList) -> Option<ID3D12Resource>| {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                let started = std::time::Instant::now();
                let keep = record(&list);
                let recorded = started.elapsed().as_secs_f64() * 1e6;
                list.Close().unwrap();
                value += 1;
                let sent = std::time::Instant::now();
                queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast::<ID3D12CommandList>(&list).unwrap())]);
                queue.Signal(&fence, value).unwrap();
                fence.SetEventOnCompletion(value, Default::default()).unwrap();
                drop(keep);
                (sent.elapsed().as_secs_f64() * 1e6, recorded)
            };
            let empty = (0..5).map(|_| run(&|_| None).0).fold(f64::MAX, f64::min);
            (0..5).map(|_| run(record)).fold((f64::MAX, f64::MAX), |(g, c), (rg, rc)| (g.min(rg - empty), c.min(rc)))
        };
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        for n in [1u64 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20] {
            let len = BYTES / n;
            // n of the heap's 4n slots of len bytes, at random.
            let mut slots: Vec<u64> = (0..4 * n).collect();
            for i in (1..slots.len()).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                slots.swap(i, (x % (i as u64 + 1)) as usize);
            }
            let batch: Vec<Queued> = (0..n)
                .map(|i| Queued { buffer: source.clone(), offset: i * len, arena: Some(0), at: slots[i as usize] * len, len, seq: i + 1 })
                .collect();
            // SAFETY: both buffers are live until the run has finished.
            let copies = timed(D3D12_COMMAND_LIST_TYPE_COPY, &|l| {
                batch.iter().for_each(|q| unsafe { l.CopyBufferRegion(&heap, q.at, &q.buffer, q.offset, q.len) });
                None
            });
            let scatter = timed(D3D12_COMMAND_LIST_TYPE_COMPUTE, &|l| record_scatter(l, &batch, &heap, u64::MAX, |_, _| {}, || None));
            eprintln!(
                "{n:>8} copies of {len:>6} B: copy queue {:>8.0} us running, {:>7.0} us recording; scatter {:>6.0} us running, {:>6.0} us recording",
                copies.0, copies.1, scatter.0, scatter.1
            );
        }
    }

    fn old_outside(from: usize, to: usize, skip: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut at = from;
        for &(a, b) in skip.iter().filter(|&&(a, b)| a < to && b > from) {
            if a > at {
                out.push((at, a));
            }
            at = at.max(b);
        }
        if at < to {
            out.push((at, to));
        }
        out
    }

    #[test]
    fn cpu_ranges_match_reference() {
        // The entire interval lies between two GPU-owned ranges.
        let skip = [(0x1000, 0x2000), (0x5000, 0x6000)];
        let pieces = outside(0x2000, 0x5000, &skip);
        assert_eq!(pieces.collect::<Vec<_>>(), vec![(0x2000, 0x5000)]);

        // Empty range or fully skipped range.
        assert!(outside(0x1200, 0x1800, &skip).next().is_none());
        assert!(outside(0x3000, 0x3000, &skip).next().is_none());

        // Seven disjoint pieces.
        let many_skip: Vec<(usize, usize)> = (0..6).map(|i| (100 + i * 20, 110 + i * 20)).collect();
        let got: Vec<_> = outside(90, 230, &many_skip).collect();
        let expected = old_outside(90, 230, &many_skip);
        assert_eq!(got, expected);
        assert_eq!(got.len(), 7);

        // Randomized equivalence over 500 cases.
        let mut seed = 0xCAFE_BABE_1357_2468u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..500 {
            let mut skip = Vec::new();
            let mut cur = (next() % 40) as usize;
            let n = (next() % 10) as usize;
            for _ in 0..n {
                let len = 1 + (next() % 20) as usize;
                skip.push((cur, cur + len));
                cur += len + 1 + (next() % 20) as usize;
            }
            let from = (next() % 250) as usize;
            let to = from + (next() % 200) as usize;
            let pieces = outside(from, to, &skip);
            let got: Vec<_> = pieces.collect();
            let expected = old_outside(from, to, &skip);
            assert_eq!(got, expected, "from={from} to={to} skip={skip:?}");
        }
    }

    #[test]
    fn coalesce_span_merges_only_contiguous_arena_copies() {
        // Touching arena cuts merge cleanly.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, Some(0), 256, 1280, 512), Some(768));
        // Non-16-aligned previous length -> next staging cut padded, offset does not touch -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 20, Some(0), 32, 1044, 16), None);
        // Destination gap -> no merge (never overwrites gap bytes).
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, Some(0), 256, 1280 + 64, 256), None);
        // Overlapping / out-of-order destination -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, Some(0), 256, 1024, 256), None);
        // Different staging arena -> no merge.
        assert_eq!(can_coalesce_span(Some(0), 0, 1024, 256, Some(1), 256, 1280, 256), None);
        // Standalone upload buffer (`arena: None`) -> never merged (each must retire separately).
        assert_eq!(can_coalesce_span(None, 0, 1024, 256, None, 256, 1280, 256), None);
        // A merged length must still fit the native copy command.
        assert_eq!(can_coalesce_span(Some(0), 0, 0, 1, Some(0), 1, 1, u64::MAX), None);

        struct FakeQueued {
            arena: Option<usize>,
            offset: u64,
            at: u64,
            len: u64,
        }
        let mut q: Vec<FakeQueued> = Vec::new();
        let mut staging_offset = 0u64;
        let mut total_bytes = 0u64;
        for i in 0..200u64 {
            let len: u64 = if i % 11 == 0 { 20 } else { 256 };
            let at = if i % 25 == 0 { i * 1024 } else { q.last().map_or(0, |p| p.at + p.len) };
            let offset = staging_offset;
            staging_offset += len.next_multiple_of(16);
            total_bytes += len;
            if let Some(prev) = q.last_mut()
                && let Some(merged_len) =
                    can_coalesce_span(prev.arena, prev.offset, prev.at, prev.len, Some(0), offset, at, len)
            {
                prev.len = merged_len;
            } else {
                q.push(FakeQueued { arena: Some(0), offset, at, len });
            }
        }
        assert!(q.len() < 40, "expected substantial coalescing, got {} entries from 200 cuts", q.len());
        assert_eq!(q.iter().map(|e| e.len).sum::<u64>(), total_bytes);
    }

    #[test]
    fn queued_mirror_concurrent_append_and_drain_never_hides_nonempty_queue() {
        use std::sync::atomic::AtomicUsize;

        // Mirrors the exact `FEED` + `QUEUED` protocol:
        // - Producers hold mutex, either coalesce into `last_mut()` or push and
        //   set `flag.store(true, Release)` only when transitioning empty -> non-empty.
        // - Drainers gate on `flag.load(Acquire)`, take mutex, store `flag.store(false, Release)`,
        //   and drain via `mem::take`.
        struct MockFeed {
            flag: AtomicBool,
            queue: Mutex<Vec<(u64, u64, u32)>>, // (at, len, pieces)
        }

        let feed = Arc::new(MockFeed { flag: AtomicBool::new(false), queue: Mutex::new(Vec::new()) });
        let stop = Arc::new(AtomicBool::new(false));
        let drained_pieces = Arc::new(AtomicUsize::new(0));

        const PRODUCERS: usize = 4;
        const ITEMS_PER_PRODUCER: usize = 4_000;

        let mut consumers = Vec::new();
        for _ in 0..2 {
            let f = Arc::clone(&feed);
            let stop = Arc::clone(&stop);
            let drained = Arc::clone(&drained_pieces);
            consumers.push(std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    if f.flag.load(Ordering::Acquire) {
                        let batch = {
                            let mut q = f.queue.lock().unwrap();
                            f.flag.store(false, Ordering::Release);
                            if q.is_empty() {
                                continue;
                            }
                            std::mem::take(&mut *q)
                        };
                        let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
                        drained.fetch_add(pieces, Ordering::Relaxed);
                    } else {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        let mut producers = Vec::new();
        for tid in 0..PRODUCERS {
            let f = Arc::clone(&feed);
            producers.push(std::thread::spawn(move || {
                for i in 0..ITEMS_PER_PRODUCER {
                    let mut q = f.queue.lock().unwrap();
                    let at = ((tid * ITEMS_PER_PRODUCER + i) as u64) * 256;
                    // Exercise both the coalescing branch (no flag write) and the empty -> non-empty branch.
                    if let Some(prev) = q.last_mut()
                        && prev.0 + prev.1 == at
                    {
                        prev.1 += 256;
                        prev.2 += 1;
                    } else {
                        let was_empty = q.is_empty();
                        q.push((at, 256, 1));
                        if was_empty {
                            f.flag.store(true, Ordering::Release);
                        }
                    }
                }
            }));
        }

        for p in producers {
            p.join().unwrap();
        }
        stop.store(true, Ordering::Release);
        for c in consumers {
            c.join().unwrap();
        }

        // One final check using ONLY the `QUEUED` mirror: if anything remained in the queue,
        // `flag` MUST be true (never hidden behind `false`).
        if feed.flag.load(Ordering::Acquire) {
            let batch = {
                let mut q = feed.queue.lock().unwrap();
                feed.flag.store(false, Ordering::Release);
                std::mem::take(&mut *q)
            };
            let pieces: usize = batch.iter().map(|&(_, _, p)| p as usize).sum();
            drained_pieces.fetch_add(pieces, Ordering::Relaxed);
        }

        assert!(
            feed.queue.lock().unwrap().is_empty(),
            "non-empty queue was hidden behind QUEUED == false"
        );
        assert!(!feed.flag.load(Ordering::Acquire));
        assert_eq!(drained_pieces.load(Ordering::Relaxed), PRODUCERS * ITEMS_PER_PRODUCER);
    }

    #[test]
    #[ignore = "manual release benchmark"]
    fn benchmark_heapfeed_outside_and_coalesce() {
        use std::hint::black_box;
        use std::time::Instant;

        // 1. outside() on 4 cards_own ranges x 2,000,000 announcements.
        const ANNOUNCE: usize = 2_000_000;
        let skip = [(0x10_0000, 0x20_0000), (0x40_0000, 0x50_0000), (0x80_0000, 0x90_0000), (0xC0_0000, 0xD0_0000)];
        let ranges = [(0x25_0000, 0x25_1000), (0x35_0000, 0x45_0000), (0x01_0000, 0x02_0000), (0xE0_0000, 0xE1_0000)];

        let t0 = Instant::now();
        let mut old_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in old_outside(black_box(from), black_box(to), black_box(&skip)) {
                old_bytes += b - a;
            }
        }
        let old_outside_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let mut new_bytes = 0usize;
        for i in 0..ANNOUNCE {
            let (from, to) = ranges[i & 3];
            for (a, b) in outside(black_box(from), black_box(to), black_box(&skip)) {
                new_bytes += b - a;
            }
        }
        let new_outside_ms = t1.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(old_bytes, new_bytes);

        println!(
            "heapfeed outside() ({ANNOUNCE} announcements, 4 cards_own ranges): old={old_outside_ms:.2} ms -> new={new_outside_ms:.2} ms ({:.2}x)",
            old_outside_ms / new_outside_ms
        );
    }

    #[test]
    #[ignore = "manual release benchmark (requires D3D12 and fresh process)"]
    fn benchmark_heapfeed_written() {
        use crate::{host::host, hostmem::Pool, regions, shadow};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::Instant;
        use windows_sys::Win32::System::Memory::*;

        const SIZE: usize = 64 << 20;
        let h = host().expect("D3D12");
        let address = unsafe { VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(address, 0);
        let ram = unsafe { std::slice::from_raw_parts_mut(address as *mut u8, SIZE) };
        for (i, b) in ram.iter_mut().step_by(64).enumerate() {
            *b = (i & 0xff) as u8;
        }

        // 1. Raw WC upload copy throughput vs WRITE_BACK L0 custom heap throughput.
        let (_wc_buf, wc_ptr) = h.upload_buffer(Pool::Upload, 4 << 20).unwrap();
        let wb_res: Option<(ID3D12Resource, *mut u8)> = (|| {
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                CreationNodeMask: 0,
                VisibleNodeMask: 0,
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 4 << 20,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_NONE,
                ..Default::default()
            };
            let mut buf: Option<ID3D12Resource> = None;
            unsafe {
                h.device
                    .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut buf)
                    .ok()?;
                let buf = buf?;
                let mut ptr = std::ptr::null_mut();
                buf.Map(0, None, Some(&mut ptr)).ok()?;
                Some((buf, ptr.cast::<u8>()))
            }
        })();
        println!("WRITE_BACK L0 heap supported: {}", wb_res.is_some());
        for &(len, iters) in &[(96usize, 200_000usize), (512, 100_000), (4096, 50_000), (65536, 4_000), (524288, 500)] {
            let t0 = Instant::now();
            for i in 0..iters {
                let src = address + ((i * len) & ((SIZE - len) - 1));
                let dst = unsafe { wc_ptr.add((i * len) & ((4 << 20) - len)) };
                let ok = crate::safecopy::copy_known(src as *const u8, dst, len);
                debug_assert!(ok);
            }
            let rep_ns = t0.elapsed().as_nanos() as f64 / iters as f64;
            let rep_gbs = (len as f64) / rep_ns;

            if let Some((_, wb_ptr)) = wb_res {
                let t2 = Instant::now();
                for i in 0..iters {
                    let src = address + ((i * len) & ((SIZE - len) - 1));
                    let dst = unsafe { wb_ptr.add((i * len) & ((4 << 20) - len)) };
                    let ok = crate::safecopy::copy_known(src as *const u8, dst, len);
                    debug_assert!(ok);
                }
                let wb_ns = t2.elapsed().as_nanos() as f64 / iters as f64;
                let wb_gbs = (len as f64) / wb_ns;
                println!(
                    "Copy {len:>6}B: WC={rep_ns:>7.1} ns ({rep_gbs:>5.2} GB/s) vs WB_L0={wb_ns:>7.1} ns ({wb_gbs:>5.2} GB/s) ({:.2}x)",
                    rep_ns / wb_ns
                );
            }
        }

        // 2. Register fed heap and benchmark real heapfeed::written() + take_for_send().
        assert!(regions::take(address, SIZE));
        shadow::register(address, address as u64, SIZE as u64);
        let target = shadow::find(address as u64, SIZE as u64).unwrap();
        hooked();
        cards_own(&[
            (address + (1 << 20), address + (2 << 20)),
            (address + (10 << 20), address + (11 << 20)),
            (address + (20 << 20), address + (21 << 20)),
            (address + (30 << 20), address + (31 << 20)),
        ]);
        assert!(fill(&target));
        let _ = take_for_send(0);

        // Warm up arenas so allocation isn't measured.
        const PAGE: usize = 65536;
        written(address + (4 << 20), 1024, Event::Material);
        written(address + (40 << 20), 512 << 10, Event::Flip);
        let _ = take_for_send(0);

        const FRAMES: usize = 20;

        // Scenario A: single-threaded small strided + 1KB writes (4500/frame, 18 drains/frame).
        let t_a = Instant::now();
        let mut a_queued_entries = 0usize;
        for _ in 0..FRAMES {
            for batch in 0..18 {
                let base = address + (4 << 20) + batch * 4 * PAGE;
                for i in 0..167 {
                    written(base + i * 256, 96, Event::RecordPool);
                }
                for i in 0..83 {
                    written(address + (12 << 20) + ((batch * 83 + i) % 256) * 4096, 1024, Event::Material);
                }
                if let Some((q, _)) = take_for_send(0) {
                    a_queued_entries += q.len();
                }
            }
        }
        let a_ms = t_a.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "Scenario A (1T, 4500 small/strided/f): {a_ms:.2} ms/f ({:.2} us/call, {:.0} queued/f)",
            a_ms * 1000.0 / 4500.0,
            a_queued_entries as f64 / FRAMES as f64
        );

        // Scenario B: single-threaded mixed with 2-page (96KB) writes (5112/frame).
        let t_b = Instant::now();
        let mut b_queued_entries = 0usize;
        for _ in 0..FRAMES {
            for batch in 0..18 {
                let base = address + (4 << 20) + batch * 4 * PAGE;
                for i in 0..167 {
                    written(base + i * 256, 96, Event::RecordPool);
                    if i % 5 == 0 {
                        written(address + (22 << 20) + ((batch * 34 + i / 5) % 64) * 2 * PAGE, 96 << 10, Event::TransientRelease);
                    }
                }
                for i in 0..83 {
                    written(address + (12 << 20) + ((batch * 83 + i) % 256) * 4096, 1024, Event::Material);
                }
                if let Some((q, _)) = take_for_send(0) {
                    b_queued_entries += q.len();
                }
            }
        }
        let b_ms = t_b.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "Scenario B (1T, 4500 small + 612 x 96KB/f): {b_ms:.2} ms/f ({:.2} us/call, {:.0} queued/f)",
            b_ms * 1000.0 / 5112.0,
            b_queued_entries as f64 / FRAMES as f64
        );

        // Scenario C: 4 concurrent writer threads + periodic drains (5132 calls/f, 77.6 MB/f).
        let stop = AtomicBool::new(false);
        let t_c = Instant::now();
        let mut thread_ns_sum = 0u64;
        std::thread::scope(|s| {
            let drainer = s.spawn(|| {
                let mut drained = 0usize;
                while !stop.load(Ordering::Relaxed) {
                    if queued() {
                        if let Some((q, _)) = take_for_send(0) {
                            drained += q.len();
                        }
                    }
                    std::thread::yield_now();
                }
                drained
            });
            let mut handles = Vec::new();
            for tid in 0..4usize {
                handles.push(s.spawn(move || {
                    // Warm up this thread's arena before timing.
                    written(address + (4 << 20) + tid * PAGE, 1024, Event::Material);
                    let t = Instant::now();
                    for frame in 0..FRAMES {
                        let base = address + (4 << 20) + tid * 8 * PAGE;
                        for i in 0..750 {
                            written(base + (i % 128) * 256, 96, Event::RecordPool);
                        }
                        for i in 0..375 {
                            written(address + (12 << 20) + ((tid * 64 + i) % 256) * 4096, 1024, Event::Material);
                        }
                        for i in 0..150 {
                            written(address + (22 << 20) + ((tid * 16 + i) % 64) * 2 * PAGE, 96 << 10, Event::TransientRelease);
                        }
                        for i in 0..8 {
                            written(address + (36 << 20) + ((frame + tid * 8 + i) % 32) * 8 * PAGE, 512 << 10, Event::Flip);
                        }
                    }
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in handles {
                thread_ns_sum += h.join().unwrap();
            }
            stop.store(true, Ordering::Relaxed);
            let _ = drainer.join().unwrap();
        });
        let _ = take_for_send(0);
        let c_wall_ms = t_c.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let c_sum_ms = thread_ns_sum as f64 / 1e6 / FRAMES as f64;
        println!(
            "Scenario C (4T concurrent, 5132 calls/f, 77.6 MB/f): wall={c_wall_ms:.2} ms/f, thread_sum={c_sum_ms:.2} ms/f ({:.2} us/call)",
            c_sum_ms * 1000.0 / 5132.0
        );

        // Scenario D: 8 concurrent writer threads matching live Series S volume (~5136 calls/f, ~24.6 MB/f).
        let stop_d = AtomicBool::new(false);
        let t_d = Instant::now();
        let mut d_ns_sum = 0u64;
        std::thread::scope(|s| {
            let drainer = s.spawn(|| {
                let mut drained = 0usize;
                while !stop_d.load(Ordering::Relaxed) {
                    if queued() {
                        if let Some((q, _)) = take_for_send(0) {
                            drained += q.len();
                        }
                    }
                    std::thread::yield_now();
                }
                drained
            });
            let mut handles = Vec::new();
            for tid in 0..8usize {
                handles.push(s.spawn(move || {
                    written(address + (4 << 20) + tid * PAGE, 1024, Event::Material);
                    let t = Instant::now();
                    for frame in 0..FRAMES {
                        let base = address + (4 << 20) + tid * 4 * PAGE;
                        for i in 0..450 {
                            written(base + (i % 128) * 256, 96, Event::RecordPool);
                        }
                        for i in 0..160 {
                            written(address + (12 << 20) + ((tid * 32 + i) % 256) * 4096, 1024, Event::Material);
                        }
                        for i in 0..30 {
                            written(address + (22 << 20) + ((tid * 8 + i) % 64) * 2 * PAGE, 64 << 10, Event::TransientRelease);
                        }
                        for i in 0..2 {
                            written(address + (36 << 20) + ((frame + tid * 2 + i) % 32) * 8 * PAGE, 512 << 10, Event::Flip);
                        }
                    }
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in handles {
                d_ns_sum += h.join().unwrap();
            }
            stop_d.store(true, Ordering::Relaxed);
            let _ = drainer.join().unwrap();
        });
        let _ = take_for_send(0);
        let d_wall_ms = t_d.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let d_sum_ms = d_ns_sum as f64 / 1e6 / FRAMES as f64;
        println!(
            "Scenario D (8T live-like, 5136 calls/f, 24.6 MB/f): wall={d_wall_ms:.2} ms/f, thread_sum={d_sum_ms:.2} ms/f ({:.2} us/call)",
            d_sum_ms * 1000.0 / 5136.0
        );
    }

    #[test]
    fn split_feed_borrows_cards_own_without_incrementing_arc_refcount() {
        let mut feed = Feed::new();
        let shared = Arc::new(vec![(0x1000usize, 0x2000usize), (0x4000, 0x5000)]);
        feed.cards_own = Arc::clone(&shared);
        assert_eq!(Arc::strong_count(&shared), 2);

        let Feed { state, cards_own, .. } = &mut feed;
        let cards: &[(usize, usize)] = cards_own;
        let mut pieces = CpuRanges::new(0x0000, 0x6000);
        let mut gaps = Vec::new();
        while let Some(gap) = pieces.next(cards) {
            state.in_flight = Some(gap.0);
            gaps.push(gap);
        }
        assert_eq!(gaps, vec![(0x0000, 0x1000), (0x2000, 0x4000), (0x5000, 0x6000)]);
        assert_eq!(Arc::strong_count(&shared), 2, "must not clone shared cards_own Arc");
    }

    #[test]
    #[ignore = "benchmark: run in --release with -- --ignored --nocapture"]
    fn bench_cards_own_borrow_vs_arc_clone() {
        use std::hint::black_box;
        use std::time::Instant;

        const THREADS: usize = 6;
        const OPS: usize = 500_000;
        let shared = Arc::new(vec![(0x1000_0000usize, 0x1010_0000usize), (0x2000_0000, 0x2010_0000)]);

        let t0 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let local = Arc::clone(&shared);
                s.spawn(move || {
                    let mut acc = 0usize;
                    for i in 0..OPS {
                        let cards = Arc::clone(&local);
                        let mut pieces = CpuRanges::new(0x1100_0000 + (i & 0xfff), 0x1100_1000 + (i & 0xfff));
                        while let Some((a, b)) = pieces.next(&cards) {
                            acc = acc.wrapping_add(b - a);
                        }
                    }
                    black_box(acc);
                });
            }
        });
        let old_d = t0.elapsed();

        let t1 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let local = Arc::clone(&shared);
                s.spawn(move || {
                    let mut acc = 0usize;
                    let cards: &[(usize, usize)] = &local;
                    for i in 0..OPS {
                        let mut pieces = CpuRanges::new(0x1100_0000 + (i & 0xfff), 0x1100_1000 + (i & 0xfff));
                        while let Some((a, b)) = pieces.next(cards) {
                            acc = acc.wrapping_add(b - a);
                        }
                    }
                    black_box(acc);
                });
            }
        });
        let new_d = t1.elapsed();

        eprintln!(
            "heapfeed cards_own ({THREADS}T x {OPS} ops): Arc::clone={:.2}ms vs split_borrow={:.2}ms ({:.2}x)",
            old_d.as_secs_f64() * 1e3,
            new_d.as_secs_f64() * 1e3,
            old_d.as_secs_f64() / new_d.as_secs_f64(),
        );
    }
}
