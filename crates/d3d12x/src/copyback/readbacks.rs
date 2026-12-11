//! Readback objects: the buffers the title creates with the readback mark
//! (bit 2 of the GPU's kind, `(mem_flags >> 3) & 2`) and a GPU-write bind,
//! in either heap: the members of the readback rings `gbuf_readback_create`
//! 0x141D40F90 makes. The GPU
//! writes them
//! (shaders through UAV views, copies into the ring's write slot), the
//! title marks the write at its recording (`gbuf_readback_mark_written`,
//! a frame stamp, no fence) and reads the member 2 to 3 frames later
//! through `gbuf_readback_try_lock` (a `tex_lock` of mode 1, a Map for
//! reading) [V].
//!
//! Each is the GPU's from its creation to its release (taken at
//! `crate::wcheap::registering`): one card buffer, never refreshed from
//! title memory, never asked about, snapshotted or compared. The ranges the
//! lists of a submission declare written in it are copied behind the
//! submission ([`copies`], in the list `super::behind` records) and land at
//! the title's address once it has run ([`land`]), as the layer's own write.
//! A read lock waits for nothing: it finds the newest copy landed, and is
//! counted by what it finds ([`locked`]).
//!
//! The CPU writes one kind of them: the vfx triangle collection's members
//! (`pass_vfx_triangle_collection_create_q`, 2000 x 4 B, GPU's kind 3),
//! into which `sub_141F79B60` copies the CPU's records while it holds the
//! read lock, before `sub_1401DB890` unlocks it; the next GPU use of the
//! member reads them [V]. So at each lock's close title memory is compared
//! with what the layer last left there (the last landing, or the last
//! upload) and, where it differs, the whole member goes up to the card
//! ahead of the next submission ([`closing`]).

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, Ordering::Relaxed};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{Host, HostList};
use crate::shadow::{Shadow, joined};

#[cfg(test)]
#[path = "readbacks_tests.rs"]
mod tests;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// A read-back buffer mapped for its lifetime; unmapped on drop.
struct MappedBuffer {
    resource: ID3D12Resource,
    /// Persistent CPU mapping (`usize` so `Arc<MappedBuffer>` is `Send + Sync`, as in `buffers.rs`).
    data: usize,
}

impl Drop for MappedBuffer {
    fn drop(&mut self) {
        // SAFETY: mapped on creation; nothing written by the CPU.
        unsafe { self.resource.Unmap(0, Some(&D3D12_RANGE::default())) };
    }
}

/// A readback object.
pub(crate) struct Readback {
    pub(crate) start: usize,
    pub(crate) len: usize,
    /// In the coherent heap (else the write-combined heap).
    #[cfg(feature = "diagnostics")]
    coherent: bool,
    /// False once released. Holds release off while a landing is writing.
    alive: Mutex<bool>,
    /// Read-back buffers with the submission that last used each.
    buffers: Mutex<Vec<(Arc<MappedBuffer>, u64)>>,
    /// The frames the copies in the air were sent in, oldest first.
    in_air: Mutex<VecDeque<u64>>,
    /// The frame the last landed copy was sent in, plus one (0: none).
    landed_sent: AtomicU64,
    /// Copies sent.
    sent: AtomicU64,
    /// Odd while the layer writes its title memory (a landing); moved by
    /// every landing and every upload.
    seq: AtomicU64,
    /// The hash of its title memory as the layer last left it (a landing)
    /// or sent it up (an upload); `None` before either.
    hash: Mutex<Option<[u8; 32]>>,
    #[cfg(feature = "diagnostics")]
    landings: AtomicU64,
    /// Read locks by what they found ([`Found`]).
    #[cfg(feature = "diagnostics")]
    reads: [AtomicU64; FOUND],
    /// CPU writes found at a lock's close.
    #[cfg(feature = "diagnostics")]
    cpu_writes: AtomicU64,
}

/// What a read lock found.
#[cfg(feature = "diagnostics")]
const FOUND: usize = 4;

impl Readback {
    fn lock_alive(&self) -> std::sync::MutexGuard<'_, bool> {
        self.alive.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A read-back buffer of its size that no submission in the air uses,
    /// noted as used by `number`.
    fn buffer(&self, host: &Host, number: u64) -> Option<Arc<MappedBuffer>> {
        const MOST: usize = 4;
        let finished = crate::host::finished();
        let mut buffers = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = buffers.iter_mut().find(|(_, used)| *used <= finished) {
            b.1 = number;
            return Some(b.0.clone());
        }
        let resource = host.read_back_buffer(crate::hostmem::Pool::ReadBack, self.len as u64)?;
        crate::host::name(&resource, || format!("readback object {:#x}+{:#x}, copied back", self.start, self.len));
        let mut data = std::ptr::null_mut();
        // SAFETY: our read-back buffer; mapped for its lifetime so any
        // copied range may be read once the submission has finished.
        if unsafe { resource.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
            add(NOT_MAPPED, 1);
            once!("a readback object's read-back buffer could not be mapped: not written");
            return None;
        }
        add(BUFFERS, 1);
        add(BUFFER_BYTES, self.len as u64);
        let buffer = Arc::new(MappedBuffer { resource, data: data as usize });
        if buffers.len() < MOST {
            buffers.push((buffer.clone(), number));
        }
        Some(buffer)
    }

    /// Marks the start of a landing write to title memory (even -> odd `seq`).
    fn begin_land(&self) {
        self.seq.fetch_add(1, Ordering::AcqRel);
        std::sync::atomic::fence(Ordering::Release);
    }

    /// Publishes `hash` and ends a landing write (odd -> even `seq`) under
    /// `self.hash` so readers cannot compare a pre-landing byte snapshot
    /// against a post-landing hash.
    fn finish_land(&self, hash: Option<[u8; 32]>) {
        let mut slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        *slot = hash;
        self.seq.fetch_add(1, Ordering::Release);
    }

    /// Publishes an uploaded hash and advances `seq` by 2 under `self.hash`.
    fn finish_upload(&self, hash: [u8; 32]) {
        let mut slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        *slot = Some(hash);
        self.seq.fetch_add(2, Ordering::Release);
    }

    /// Evaluates `sample()` under the `seq` seqlock and compares it against
    /// `self.hash` only if `seq` remained unchanged and even across both the
    /// sample read and the `self.hash` lookup.
    fn compare_seqlocked(&self, sample: impl FnOnce() -> Option<[u8; 32]>) -> Compared {
        let seq = self.seq.load(Ordering::Acquire);
        if seq % 2 != 0 {
            return Compared::NotJudged;
        }
        let Some(now) = sample() else {
            return Compared::NotJudged;
        };
        std::sync::atomic::fence(Ordering::Acquire);
        let slot = self.hash.lock().unwrap_or_else(|e| e.into_inner());
        if self.seq.load(Ordering::Acquire) != seq {
            return Compared::NotJudged;
        }
        match *slot {
            Some(want) if want == now => Compared::Equal(now, seq),
            Some(_) => Compared::Different { now, seq, had_hash: true },
            None => Compared::Different { now, seq, had_hash: false },
        }
    }
}

/// Outcome of [`Readback::compare_seqlocked`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Compared {
    /// A landing or upload ran concurrently, or title memory was unreadable.
    NotJudged,
    /// Sample matched `self.hash` at the observed even `seq`.
    Equal([u8; 32], u64),
    /// Sample differed from `self.hash` (or `self.hash` was `None`) at an
    /// uncontested even `seq`.
    Different {
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        now: [u8; 32],
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        seq: u64,
        #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
        had_hash: bool,
    },
}

/// By start; they do not overlap.
static OBJECTS: RwLock<BTreeMap<usize, Arc<Readback>>> = RwLock::new(BTreeMap::new());
/// Whether any was made (one relaxed load at every lock otherwise).
static ANY: AtomicBool = AtomicBool::new(false);

fn objects() -> std::sync::RwLockReadGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.read().unwrap_or_else(|e| e.into_inner())
}

fn objects_mut() -> std::sync::RwLockWriteGuard<'static, BTreeMap<usize, Arc<Readback>>> {
    OBJECTS.write().unwrap_or_else(|e| e.into_inner())
}

// ----- Counts (since the start) -----

const MADE: usize = 0; // + heap (0 write-combined, 1 coherent)
const MADE_BYTES: usize = 2; // + heap
const RELEASED: usize = 4;
const OVER: usize = 5;
const WRITER_SUBMISSIONS: usize = 6;
const COPIES: usize = 7;
const COPY_BYTES: usize = 8;
const NO_BUFFER: usize = 9;
const NO_LIST: usize = 10;
const BUFFERS: usize = 11;
const BUFFER_BYTES: usize = 12;
const LANDED: usize = 13;
const LANDED_BYTES: usize = 14;
const LATENCY_FRAMES: usize = 15;
const LATENCY_MOST: usize = 16;
const GONE: usize = 17;
const NOT_MAPPED: usize = 18;
/// Read locks: every copy sent had landed; a newer copy in the air with
/// the last landed sent up to 1, 2, 3 or more frames before; a copy in the
/// air and none landed; no copy ever sent (the GPU never wrote it).
const READ_CURRENT: usize = 19;
const READ_IN_AIR: usize = 20; // + 0..3
const READ_NOTHING: usize = 23;
const READ_NEVER: usize = 24;
const WRITE_LOCKS: usize = 25;
/// At a lock's close: title memory as the layer left it; differing (a CPU
/// write), sent up whole, and its bytes; of them with a copy in the air;
/// of them before the copy was made (sent when it is); not judged (a
/// landing under way, not readable).
const CLOSES: usize = 26;
const CLOSE_UNCHANGED: usize = 27;
const CPU_WRITES: usize = 28;
const CPU_WRITE_BYTES: usize = 29;
const CPU_WRITES_IN_AIR: usize = 30;
const CPU_WRITES_NO_COPY: usize = 31;
const CLOSE_NOT_JUDGED: usize = 32;
const N: usize = 33;

static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

fn add(i: usize, n: u64) {
    EVER[i].fetch_add(n, Relaxed);
}

// ----- Naming -----

/// The title's creation of `[start, start + len)`, a readback object, was
/// taken as the GPU's (`crate::wcheap::registering`). Another one still
/// standing over its bytes (its release not seen) is let go (counted).
pub(crate) fn created(start: usize, len: usize, coherent: bool) {
    let rb = Arc::new(Readback {
        start,
        len,
        #[cfg(feature = "diagnostics")]
        coherent,
        alive: Mutex::new(true),
        buffers: Mutex::default(),
        in_air: Mutex::default(),
        landed_sent: AtomicU64::new(0),
        sent: AtomicU64::new(0),
        seq: AtomicU64::new(0),
        hash: Mutex::new(None),
        #[cfg(feature = "diagnostics")]
        landings: AtomicU64::new(0),
        #[cfg(feature = "diagnostics")]
        reads: [const { AtomicU64::new(0) }; FOUND],
        #[cfg(feature = "diagnostics")]
        cpu_writes: AtomicU64::new(0),
    });
    // What the layer leaves there to begin with is what the creation left:
    // a lock closed before the card copy is made (the title's forced reads)
    // is then judged against it, not taken for a CPU write.
    *rb.hash.lock().unwrap_or_else(|e| e.into_inner()) = title_hash(&rb);
    let end = start + len;
    let mut map = objects_mut();
    let over: Vec<usize> = map.range(..end).rev().take_while(|(s, r)| *s + r.len > start).map(|(s, _)| *s).collect();
    for s in over {
        if let Some(old) = map.remove(&s) {
            *old.lock_alive() = false;
            add(OVER, 1);
        }
    }
    map.insert(start, rb);
    ANY.store(true, Ordering::Release);
    drop(map);
    add(MADE + usize::from(coherent), 1);
    add(MADE_BYTES + usize::from(coherent), len as u64);
    tracing::debug!(
        start = format_args!("{start:#x}"),
        len,
        heap = if coherent { "coherent" } else { "write-combined" },
        "a readback object: the GPU's, copied back behind its writers"
    );
}

/// The readback object that starts at `start`.
pub(crate) fn at(start: usize) -> Option<Arc<Readback>> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    objects().get(&start).cloned()
}

/// The readback object over exactly `[start, start + len)`.
pub(crate) fn of(start: usize, len: usize) -> Option<Arc<Readback>> {
    at(start).filter(|r| r.len == len)
}

/// The readback object at `start` is released (or its creation failed):
/// its name goes and copies still in the air are not written. Whether one
/// was there.
pub(crate) fn released(start: usize) -> bool {
    if !ANY.load(Ordering::Acquire) {
        return false;
    }
    let mut map = objects_mut();
    let Some(rb) = map.remove(&start) else { return false };
    *rb.lock_alive() = false;
    add(RELEASED, 1);
    true
}

// ----- The copies -----

/// The guest-address ranges one list declared written in a card copy.
#[derive(Clone)]
pub(crate) struct Writes {
    pub(crate) shadow: Arc<Shadow>,
    /// Sorted, nonempty intervals. Overlapping and touching intervals are joined.
    pub(crate) ranges: Vec<(usize, usize)>,
}

impl Writes {
    pub(crate) fn insert(&mut self, from: usize, to: usize) {
        let first = self.ranges.partition_point(|&(_, end)| end < from);
        let after = self.ranges.partition_point(|&(start, _)| start <= to);
        if first == after {
            self.ranges.insert(first, (from, to));
        } else {
            self.ranges[first] = (from.min(self.ranges[first].0), to.max(self.ranges[after - 1].1));
            self.ranges.drain(first + 1..after);
        }
    }
}

/// One object's ranges to copy behind a submission, sharing a read-back buffer.
pub(super) struct Copy {
    rb: Arc<Readback>,
    /// Holds the card buffer until the copy has run.
    shadow: Arc<Shadow>,
    buffer: Arc<MappedBuffer>,
    /// Sorted, joined ranges copied, as offsets in the object.
    ranges: Vec<(usize, usize)>,
}

impl Copy {
    fn bytes(&self) -> u64 {
        self.ranges.iter().map(|&(from, to)| (to - from) as u64).sum()
    }
}

/// A copy recorded behind a submission, landed once it has run.
pub(crate) struct Back {
    copy: Copy,
    /// The frame it was sent in.
    frame: u64,
}

/// The ranges of readback objects the lists of `runs` declared written
/// (`HostList::readback_writes`), joined per object generation, with one
/// read-back buffer per object.
pub(super) fn copies(host: &Host, runs: &[&HostList], number: u64) -> Vec<Copy> {
    if !ANY.load(Ordering::Acquire) {
        return Vec::new();
    }
    let mut writes: Vec<(Arc<Readback>, Arc<Shadow>, Vec<_>)> = Vec::new();
    for run in runs {
        for Writes { shadow, mut ranges } in run.readback_writes() {
            let Some(rb) = shadow.readback().cloned() else { continue };
            ranges.retain_mut(|(from, to)| {
                *from = from.saturating_sub(rb.start);
                *to = to.saturating_sub(rb.start).min(rb.len);
                *from < *to
            });
            if ranges.is_empty() {
                continue;
            }
            match writes.iter_mut().find(|(object, _, _)| Arc::ptr_eq(object, &rb)) {
                Some((_, _, merged)) => merged.extend(ranges),
                None => writes.push((rb, shadow, ranges)),
            }
        }
    }
    if !writes.is_empty() {
        add(WRITER_SUBMISSIONS, 1);
    }
    let mut out = Vec::with_capacity(writes.len());
    for (rb, shadow, ranges) in writes {
        if !*rb.lock_alive() {
            continue;
        }
        let Some(buffer) = rb.buffer(host, number) else {
            add(NO_BUFFER, 1);
            continue;
        };
        out.push(Copy {
            rb,
            shadow,
            buffer,
            ranges: joined(ranges),
        });
    }
    out
}

/// Records `copies` on `list`, behind what the submission's shaders wrote.
pub(super) fn record(list: &ID3D12GraphicsCommandList, copies: &[Copy]) {
    use windows::core::Interface;
    if copies.is_empty() {
        return;
    }
    let mut seen: Vec<*mut std::ffi::c_void> = Vec::with_capacity(copies.len());
    let mut barriers: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(copies.len());
    for c in copies {
        let raw = c.shadow.buffer.as_raw();
        if !seen.contains(&raw) {
            seen.push(raw);
            barriers.push(D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        // SAFETY: borrowed pointer; `copies` keeps `c.shadow.buffer` alive
                        // across `ResourceBarrier`, and `ManuallyDrop` never releases it.
                        pResource: unsafe { std::mem::transmute_copy(&c.shadow.buffer) },
                    }),
                },
            });
        }
    }
    // SAFETY: an open list; the card buffers and read-back buffers are live
    // (the copies hold them); each range lies inside both (the read-back
    // buffer has the object's size, the card buffer at least that).
    unsafe {
        list.ResourceBarrier(&barriers);
        memmap::d3d12::record_copies(list, copies.iter().flat_map(|c| {
            c.ranges.iter().map(move |&(from, to)| {
                (&c.buffer.resource, from as u64, &c.shadow.buffer, from as u64, (to - from) as u64)
            })
        }));
    }
}

/// The list holding `copies` could not be recorded.
pub(super) fn not_recorded(copies: &[Copy]) {
    add(NO_LIST, copies.len() as u64);
}

/// `copies` are recorded behind the submission `last` ends, sent in
/// `frame`: they land with it ([`land`]).
pub(super) fn recorded(last: &HostList, copies: Vec<Copy>, frame: u64) {
    if copies.is_empty() {
        return;
    }
    let mut backs = Vec::with_capacity(copies.len());
    for c in copies {
        add(COPIES, 1);
        add(COPY_BYTES, c.bytes());
        c.rb.sent.fetch_add(1, Relaxed);
        c.rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).push_back(frame);
        backs.push(Back { copy: c, frame });
    }
    last.defer_readback_backs(backs);
}

/// The hash of the object's title memory now; `None` if not readable.
fn title_hash(rb: &Readback) -> Option<[u8; 32]> {
    thread_local! {
        static SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        s.resize(rb.len, 0);
        crate::host::read_title(rb.start as *const u8, &mut s).then(|| *blake3::hash(&s).as_bytes())
    })
}

/// The copies of a submission that has run: each range written at the
/// title's address as the layer's own write.
pub(crate) fn land(backs: Vec<Back>) {
    let frame = crate::frame::current();
    for back in backs {
        let c = &back.copy;
        let rb = &c.rb;
        rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).pop_front();
        let waited = frame.saturating_sub(back.frame);
        add(LATENCY_FRAMES, waited);
        EVER[LATENCY_MOST].fetch_max(waited, Relaxed);
        let alive = rb.lock_alive();
        if !*alive {
            add(GONE, 1);
            continue;
        }
        let data = c.buffer.data as *const u8;
        rb.begin_land();
        for &(from, to) in &c.ranges {
            let at = rb.start + from;
            let len = to - from;
            crate::watch::our_write(at, len, || {
                // SAFETY: this interval lies in the persistently mapped buffer and was copied by the GPU.
                crate::host::write_mapped(at as *mut u8, unsafe { data.add(from) }, len);
            });
        }
        // A later lock close compares title memory with this whole-object baseline.
        rb.finish_land(title_hash(rb));
        rb.landed_sent.store(back.frame + 1, Relaxed);
        #[cfg(feature = "diagnostics")]
        rb.landings.fetch_add(1, Relaxed);
        add(LANDED, 1);
        add(LANDED_BYTES, c.bytes());
    }
}

/// `bytes`, the object's title memory, went up to its card copy
/// (`crate::shadow`'s uploads): what the layer left on the card.
pub(crate) fn sent_up(rb: &Readback, bytes: &[u8]) {
    rb.finish_upload(*blake3::hash(bytes).as_bytes());
}

// ----- The title's locks -----

/// `tex_lock` returned true on the readback object `rb`; `read`: mode 1
/// (`gbuf_readback_try_lock` sets it). A read finds title memory as it is,
/// the newest copy landed, and is counted by what that is; nothing waits.
pub(crate) fn locked(rb: &Readback, read: bool) {
    if !read {
        add(WRITE_LOCKS, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::debug!(
                start = format_args!("{:#x}", rb.start),
                len = rb.len,
                "readback objects: a lock that may write on one (its close sends a CPU write up; said once; counted)"
            );
        });
        return;
    }
    let in_air = rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).front().copied();
    let landed = rb.landed_sent.load(Relaxed);
    let frame = crate::frame::current();
    let found = match (landed, in_air) {
        (0, None) => {
            add(READ_NEVER, 1);
            3
        }
        (0, Some(_)) => {
            add(READ_NOTHING, 1);
            2
        }
        (_, Some(_)) => {
            let age = frame.saturating_sub(landed - 1).clamp(1, 3);
            add(READ_IN_AIR + age as usize - 1, 1);
            1
        }
        (_, None) => {
            add(READ_CURRENT, 1);
            0
        }
    };
    #[cfg(feature = "diagnostics")]
    {
        rb.reads[found].fetch_add(1, Relaxed);
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = found;
}

/// `tex_unlock` is about to run on a lock of the readback object `rb`:
/// title memory differing from what the layer last left there is a CPU
/// write, which goes up whole to the card ahead of the next submission.
pub(crate) fn closing(rb: &Readback) {
    add(CLOSES, 1);
    match rb.compare_seqlocked(|| title_hash(rb)) {
        Compared::NotJudged => {
            add(CLOSE_NOT_JUDGED, 1);
            return;
        }
        Compared::Equal(_, _) => {
            add(CLOSE_UNCHANGED, 1);
            return;
        }
        Compared::Different { .. } => {}
    }
    add(CPU_WRITES, 1);
    add(CPU_WRITE_BYTES, rb.len as u64);
    #[cfg(feature = "diagnostics")]
    rb.cpu_writes.fetch_add(1, Relaxed);
    if !rb.in_air.lock().unwrap_or_else(|e| e.into_inner()).is_empty() {
        add(CPU_WRITES_IN_AIR, 1);
    }
    if !crate::shadow::readback_written(rb.start as u64) {
        add(CPU_WRITES_NO_COPY, 1);
    }
}

// ----- The report -----

/// The frame lines (diagnostics; `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let d: [u64; N] = {
        let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
        let d = std::array::from_fn(|i| ever[i] - last[i]);
        *last = ever;
        d
    };
    let per = |i: usize| d[i] as f64 / frames;
    let mb = |i: usize| d[i] as f64 / 1e6 / frames;
    // Now, by heap and size: objects, and since their making copies sent,
    // landed, read locks by what they found, CPU writes found.
    #[derive(Default)]
    struct Group {
        n: u64,
        sent: u64,
        landed: u64,
        reads: [u64; FOUND],
        cpu: u64,
    }
    let mut groups: BTreeMap<(bool, usize), Group> = BTreeMap::new();
    let mut now = [(0u64, 0u64); 2];
    for rb in objects().values() {
        let g = groups.entry((rb.coherent, rb.len)).or_default();
        g.n += 1;
        g.sent += rb.sent.load(Relaxed);
        g.landed += rb.landings.load(Relaxed);
        for (i, r) in rb.reads.iter().enumerate() {
            g.reads[i] += r.load(Relaxed);
        }
        g.cpu += rb.cpu_writes.load(Relaxed);
        let h = &mut now[usize::from(rb.coherent)];
        h.0 += 1;
        h.1 += rb.len as u64;
    }
    let landed = d[LANDED] + d[GONE] + d[NOT_MAPPED];
    tracing::debug!(
        "  copies back of readback objects (the GPU's from their creation, copied back behind the submissions that \
         write them; never refreshed or asked about): now {} in the coherent heap ({:.3} MB), {} in the write-combined \
         heap ({:.3} MB); since the start made {} / {} ({:.2} / {:.2} MB), released {}, let go under a creation over them \
         {} (expected 0). Per frame: submissions writing one {:.1}; copies {:.1} ({:.3} MB); not made: no read-back \
         buffer {:.2}, no list {:.2}; read-back buffers made {:.2} ({:.3} MB); landed {:.1} ({:.3} MB), frames from send \
         to landing mean {:.2} (most since the start {}); not written: released {:.2}, not mapped {:.2}",
        now[1].0,
        now[1].1 as f64 / 1e6,
        now[0].0,
        now[0].1 as f64 / 1e6,
        ever[MADE + 1],
        ever[MADE],
        ever[MADE_BYTES + 1] as f64 / 1e6,
        ever[MADE_BYTES] as f64 / 1e6,
        ever[RELEASED],
        ever[OVER],
        per(WRITER_SUBMISSIONS),
        per(COPIES),
        mb(COPY_BYTES),
        per(NO_BUFFER),
        per(NO_LIST),
        per(BUFFERS),
        mb(BUFFER_BYTES),
        per(LANDED),
        mb(LANDED_BYTES),
        if landed > 0 { d[LATENCY_FRAMES] as f64 / landed as f64 } else { 0.0 },
        ever[LATENCY_MOST],
        per(GONE),
        per(NOT_MAPPED),
    );
    tracing::debug!(
        "  readback objects' locks per frame: read locks {:.2}: every copy sent had landed (the newest GPU write \
         handed back) {:.2}, a newer copy in the air (the last landed handed back, its copy sent up to 1 frame before \
         {:.2}, 2 {:.2}, 3 or more {:.2}), a copy in the air and none landed {:.2}, no copy ever sent (the GPU never \
         wrote it) {:.2}; locks that may write {:.2} (since the start {}); at a lock's close {:.2}: title memory as the \
         layer left it {:.2}, a CPU write found and the object sent up whole {:.2} ({:.3} MB; of them with a copy in the \
         air {:.2}, before its card copy was made {:.2}), not judged {:.2}; the read waits for no copy (0 ms); since the \
         start {} read locks, {} with a copy in the air, {} CPU writes found",
        per(READ_CURRENT)
            + per(READ_IN_AIR)
            + per(READ_IN_AIR + 1)
            + per(READ_IN_AIR + 2)
            + per(READ_NOTHING)
            + per(READ_NEVER),
        per(READ_CURRENT),
        per(READ_IN_AIR),
        per(READ_IN_AIR + 1),
        per(READ_IN_AIR + 2),
        per(READ_NOTHING),
        per(READ_NEVER),
        per(WRITE_LOCKS),
        ever[WRITE_LOCKS],
        per(CLOSES),
        per(CLOSE_UNCHANGED),
        per(CPU_WRITES),
        mb(CPU_WRITE_BYTES),
        per(CPU_WRITES_IN_AIR),
        per(CPU_WRITES_NO_COPY),
        per(CLOSE_NOT_JUDGED),
        (READ_CURRENT..=READ_NEVER).map(|i| ever[i]).sum::<u64>(),
        (READ_IN_AIR..=READ_NOTHING).map(|i| ever[i]).sum::<u64>(),
        ever[CPU_WRITES],
    );
    for ((coherent, len), g) in &groups {
        tracing::debug!(
            "  readback objects of {len} B in the {} heap: {} now; since their making copies sent {}, landed {}; read \
             locks {} (every copy landed {}, a newer copy in the air {}, a copy in the air and none landed {}, never \
             written {}); CPU writes found at a lock's close {}",
            if *coherent { "coherent" } else { "write-combined" },
            g.n,
            g.sent,
            g.landed,
            g.reads.iter().sum::<u64>(),
            g.reads[0],
            g.reads[1],
            g.reads[2],
            g.reads[3],
            g.cpu,
        );
    }
}
