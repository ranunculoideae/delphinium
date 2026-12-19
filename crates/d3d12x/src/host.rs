//! The host GPU: one D3D12 device, two queues (`crate::queues`: the title's
//! graphics queue and the layer's own work on one, the title's compute
//! queues on the other), and a window to present on.
//!
//! Submissions are sent ahead and land on a thread of their own;
//! in the timing run every submission is waited for, so CPU and GPU never
//! overlap there.

use std::cell::{Cell, OnceCell, RefCell, RefMut};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Devices::Display::{
    DISPLAYCONFIG_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME, DISPLAYCONFIG_DEVICE_INFO_HEADER,
    DisplayConfigGetDeviceInfo,
};
use windows::Win32::Foundation::{HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::core::{Interface, w};

use crate::hostmem::Pool;
use crate::pipeline::{WindowsIdentity, set_windows_identity};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// The render target slots of a thread's own view heap ([`Host::rtv`]):
/// as many as a list binds at once.
const TARGET_SLOTS: u32 = D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT;

/// A thread's own host target views ([`Host::rtv`], [`Host::dsv`]):
/// [`TARGET_SLOTS`] render target slots and one depth slot, in heaps made
/// at the thread's first view. A view lives only until the command that
/// names it is recorded (`OMSetRenderTargets` or a `Clear*View`: D3D12
/// copies the descriptors at that call), and only the thread that owns a
/// slot writes it, so no other thread's view can take its place between
/// the making and the recording. Every caller records before it makes
/// another view at the same slot: the targets of a draw take one slot each,
/// by their place; a clear and a layer pass make one view and record it at
/// once. The heaps are released when the thread ends; the host device,
/// static, outlives them.
struct TargetViews {
    rtvs: ID3D12DescriptorHeap,
    dsvs: ID3D12DescriptorHeap,
}

thread_local! {
    static TARGET_VIEWS: std::cell::OnceCell<TargetViews> = const { std::cell::OnceCell::new() };
}

mod copy_wait;
mod transfer;
use copy_wait::{CopySignal, CopyWaitState};

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    /// The host queues, by `crate::queues::GRAPHICS` and `COMPUTE`.
    queues: [ID3D12CommandQueue; 2],
    /// Each queue's fence, signalled behind what goes to it.
    fences: [ID3D12Fence; 2],
    /// The last value signalled on each queue's fence, behind the
    /// submission lock.
    submitted: Mutex<[u64; 2]>,
    /// The same values once their signals are on the queues, for threads
    /// that do not hold the submission lock (the relay's fetch).
    signalled: [std::sync::atomic::AtomicU64; 2],
    /// Per queue, the value of the other queue's fence it was told to wait
    /// for last ([`Host::order`]); held while a wait is put on a queue, so
    /// that what any thread sends after it is behind it.
    waited: Mutex<[u64; 2]>,
    /// Per host queue, the other queue's fence value the title's waits put
    /// its work behind, the highest so far ([`Host::title_ordered`]).
    ordered: [std::sync::atomic::AtomicU64; 2],
    /// A send of the layer's went to the graphics queue in the submission
    /// being prepared ([`Host::graphics_send`], [`Host::sends_signal`]).
    sends_made: std::sync::atomic::AtomicBool,
    /// The graphics queue's fence value signalled behind the layer's last
    /// sends ([`Host::sends_signal`]).
    sends_at: std::sync::atomic::AtomicU64,
    /// The copy queue: copies from upload memory into buffers in the
    /// card's memory, run beside the host queues ([`Host::copy_send`]); its
    /// fence, signalled behind each send.
    copy_queue: ID3D12CommandQueue,
    transfer: Option<transfer::Transfer>,
    copy_fence: ID3D12Fence,
    /// The last value signalled on `copy_fence` (sent under the submission
    /// lock).
    copy_sent: std::sync::atomic::AtomicU64,
    /// Per host queue, the value of `copy_fence` it was told to wait for
    /// last, or found reached ([`Host::behind_copies`],
    /// [`Host::behind_copies_for`]), together with per-signal dependency
    /// metadata for pending copy-queue signals.
    copy_waited: Mutex<CopyWaitState>,
    /// Signalled on the graphics queue behind each send that maps chunks
    /// of the pieces' buffers ([`Host::geometry_tiles_sent`]): the last
    /// value signalled, and the value the copy queue was told to wait for
    /// last ([`Host::copies_behind_tiles`]). Both under the submission lock.
    tiles_fence: ID3D12Fence,
    tiles_sent: std::sync::atomic::AtomicU64,
    tiles_waited: std::sync::atomic::AtomicU64,
    /// The size of a render target descriptor, for the slots of the
    /// threads' own view heaps ([`TargetViews`]; the depth heap has one).
    rtv_size: u32,
    /// Messages from a debug layer attached to the device.
    messages: Option<ID3D12InfoQueue>,
    presenter: Mutex<Option<Presenter>>,
    /// Per-host-queue stack of open PIX `BeginEvent` scopes tagged by
    /// originating title queue owner ID (`GRAPHICS` / `COMPUTE`).
    pix_queue_events: [Mutex<crate::pix::QueueEventStack>; 2],
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

mod retire;
use retire::{FINISHED, RETIREMENTS, STARTED, bury, enter_submit_guard};
#[cfg(feature = "diagnostics")]
pub(crate) use retire::{let_go_at_null, shown_after_let_go, watch_shown};
mod present;
use present::Presenter;
pub use present::{WindowHost, ask_sync_interval, build_name, set_window_host};
pub(crate) use present::{
    shown_client_size, shown_dpi,
};
pub(crate) use retire::{finished, reap_now, retire, retire_release, retired_waiting, started, submissions};

/// A list of ours sent ahead of a submission, open, and the lease of the
/// allocator it records from (`crate::allocators`).
type Small = (crate::allocators::Lease, ID3D12GraphicsCommandList);

/// Lists by allocator kind for the layer's sends ([`Host::small_list`]:
/// readback objects' bytes up to their copies, [`Host::send_buffer_uploads`]; the
/// texture events' uploads; title lists' waits
/// recorded anew), each with the submission it went in, the lease of the
/// allocator it was recorded from and the copies it names, held until that
/// submission has finished ([`FINISHED`]); then the lease goes back and the
/// list is used again.
type SmallList = (
    u64,
    Option<crate::allocators::Lease>,
    ID3D12GraphicsCommandList,
    Vec<std::sync::Arc<crate::shadow::Shadow>>,
);
static SMALL_LISTS: [Mutex<Vec<SmallList>>; 4] = [const { Mutex::new(Vec::new()) }; 4];

/// Records one or more disjoint upload runs on `list`, inserting a `COPY_DEST`
/// global barrier between runs when `enhanced` is available.
fn record_upload_runs(
    list: &ID3D12GraphicsCommandList,
    uploads: &mut memmap::d3d12::UploadBatch<'_, '_, CopyClass>,
    run: &mut usize,
    count: usize,
    enhanced: Option<&ID3D12GraphicsCommandList7>,
    counts: &mut [u64; 2 * COPY_CLASSES],
) {
    loop {
        // SAFETY: retained snapshots, disjoint within each run, ordered below.
        unsafe {
            uploads.record_run(list, *run, |class, len| {
                counts[2 * class as usize] += 1;
                counts[2 * class as usize + 1] += len;
            });
        }
        *run += 1;
        let Some(list7) = enhanced.filter(|_| *run < count) else { break };
        let barrier = D3D12_GLOBAL_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COPY,
            SyncAfter: D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: D3D12_BARRIER_ACCESS_COPY_DEST,
        };
        // SAFETY: the single barrier lives through the call.
        unsafe {
            list7.Barrier(&[D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: 1,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
            }])
        };
    }
}

/// Keeps `small`, closed and sent ahead of submission `number`, with the
/// copies it names ([`SMALL_LISTS`]).
fn keep_small_of(kind: usize, number: u64, (lease, list): Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    lease.closed();
    SMALL_LISTS[kind].lock().unwrap_or_else(|e| e.into_inner()).push((number, Some(lease), list, held));
}

fn keep_small(number: u64, small: Small, held: Vec<std::sync::Arc<crate::shadow::Shadow>>) {
    keep_small_of(crate::allocators::DIRECT, number, small, held);
}

/// Copies were sent to the copy queue that its fence is not yet signalled
/// behind: signalled where the next host submission's queue goes behind them.
static COPIES_UNSIGNALLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Since the last frame line: host submissions whose queue was to go behind
/// copies of the copy queue it was not behind yet ([`Host::behind_copies`]),
/// and of them those for which the copy queue had not reached them (a wait
/// was put on the queue).
static COPY_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line: per [`CopyClass`], the copies the copy queue
/// was sent and their bytes; then its lists (each an `ExecuteCommandLists`
/// call of its own) and its fence signals.
static COPY_COUNTS: [std::sync::atomic::AtomicU64; 2 * COPY_CLASSES + 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2 * COPY_CLASSES + 2];
const COPY_LIST_COUNT: usize = 2 * COPY_CLASSES;
const COPY_SIGNAL_COUNT: usize = 2 * COPY_CLASSES + 1;

/// What a copy on the copy queue carries (for the counts only).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum CopyClass {
    /// The fed graphics heap (`crate::heapfeed`).
    Heap = 0,
    /// A buffer object's bytes (`crate::bufobj`, `crate::shadow::owned_sends`).
    Object = 1,
    /// A taken buffer's bytes (`crate::wcheap`, `crate::shadow::owned_sends`).
    Taken = 2,
    /// Pieces' bytes (`crate::pieces`, [`Host::send_buffer_uploads`]).
    Pieces = 3,
}

/// How many [`CopyClass`]es there are.
const COPY_CLASSES: usize = 4;

/// A copy the copy queue makes ([`Host::copy_send`]): `len` bytes from
/// `offset` of upload buffer `from` to offset `at` of buffer `to` in the
/// card's memory.
pub(crate) struct CopyUp {
    pub(crate) class: CopyClass,
    pub(crate) to: ID3D12Resource,
    pub(crate) from: ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) at: u64,
    pub(crate) len: u64,
}

/// Upload ranges borrowed from Delphinium's staging and residency owners.
pub(crate) type CopyRef<'a> = memmap::d3d12::Upload<'a, CopyClass>;

/// The report's line of the copy queue, per frame: copies and
/// megabytes by [`CopyClass`], lists and fence signals, and the host
/// submissions put behind it ([`Host::behind_copies`]) with those it had
/// not reached. Said only when there is something to say.
pub(crate) fn copy_line(frames: f64) {
    let c: [u64; 2 * COPY_CLASSES + 2] = std::array::from_fn(|i| COPY_COUNTS[i].swap(0, Ordering::Relaxed));
    let waits = COPY_WAITS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if c.iter().all(|&v| v == 0) && waits == [0, 0] {
        return;
    }
    let n = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / 1e6 / frames;
    let class = |k: CopyClass| (n(c[2 * k as usize]), mb(c[2 * k as usize + 1]));
    let [h, o, t, w] = [CopyClass::Heap, CopyClass::Object, CopyClass::Taken, CopyClass::Pieces].map(class);
    HEAP_UPLOAD_BYTES.fetch_add(c[2 * CopyClass::Heap as usize + 1], Ordering::Relaxed);
    let snapshot_bytes = c[..2 * COPY_CLASSES].chunks_exact(2).map(|pair| pair[1]).sum::<u64>();
    SNAPSHOT_QUEUE_BYTES.fetch_add(snapshot_bytes, Ordering::Relaxed);
    macro_rules! copy_say {
        ($($t:tt)*) => {
            if prof::on() {
                tracing::info!($($t)*);
            } else {
                tracing::debug!($($t)*);
            }
        };
    }
    copy_say!(
        "the copy queue per frame: copies sent (MB) of the fed graphics heap {:.1} ({:.2}), of buffer objects {:.1} \
         ({:.2}), of taken buffers {:.1} ({:.2}), of pieces {:.1} ({:.2}); {:.1} lists, {:.1} fence \
         signals; host submissions put behind it {:.1}, of them {:.1} it had not reached",
        h.0,
        h.1,
        o.0,
        o.1,
        t.0,
        t.1,
        w.0,
        w.1,
        n(c[COPY_LIST_COUNT]),
        n(c[COPY_SIGNAL_COUNT]),
        n(waits[0]),
        n(waits[1]),
    );
}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] as it was last moved ([`tick`]): at every submission, at
/// every frame begun and every 100 ms by the thread that watches for stalls
/// (`crate::stall`). 0: not moved yet. A host object is noted as used at
/// every bind that names it (a run's profile: the clock was 4% of the
/// recording threads' samples), for an idle time of seconds.
static COARSE_MS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Moves [`COARSE_MS`] to the clock (never back, whichever thread moves it
/// last).
pub(crate) fn tick() {
    COARSE_MS.fetch_max(now_ms(), Ordering::Relaxed);
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start, by [`COARSE_MS`] (the clock itself until that is
/// first moved). Host copies of title memory and host textures note when
/// they were last used with it.
pub(crate) fn moment() -> u64 {
    let ms = match COARSE_MS.load(Ordering::Relaxed) {
        0 => now_ms(),
        ms => ms,
    };
    (crate::frame::current() << 32) | ((ms / 100) & 0xffff_ffff)
}

/// A number no earlier call gave, never 0: what a container of the bind
/// path's takes each time it is emptied (a host list's [`HostList::id`] at
/// its reset), so that a note of the number says "this container, with
/// nothing emptied since", whichever list or state is pooled and used again.
pub(crate) fn fresh_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// Notes in `used` that it was used at this [`moment`]: stored only where
/// that changes, so that threads binding the same object within a tenth of
/// a second read its line and leave it shared.
pub(crate) fn note_used(used: &std::sync::atomic::AtomicU64) {
    let now = moment();
    if used.load(Ordering::Relaxed) != now {
        used.store(now, Ordering::Relaxed);
    }
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (loose
/// shadows), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// Whether new host copies may be made with `avail` bytes of free
/// physical RAM: always when the floor is off or RAM could not be asked
/// (an unanswerable host counts as room, as in Kelvaroq's gate).
fn host_ram_ok_for(avail: Option<u64>, floor_mb: u64) -> bool {
    floor_mb == 0 || avail.map_or(true, |a| (a >> 20) >= floor_mb)
}

/// Whether a new host copy may be made now: [`host_ram_ok_for`] at the
/// run's floor and the RAM available at this moment. Consulted only
/// where a copy is *optional* (a card-side shadow copy): paths that
/// return host memory (uploads) are never gated on it.
pub(crate) fn host_ram_ok() -> bool {
    host_ram_ok_for(available_physical_ram(), 768)
}

#[cfg(test)]
mod host_ram_floor_tests {
    use super::*;

    #[test]
    fn the_measured_death_state_is_not_room() {
        // 147 MiB resident free with a 768 MiB floor: no new host copies.
        assert!(!host_ram_ok_for(Some(147 << 20), 768));
        assert!(host_ram_ok_for(Some(768 << 20), 768));
        assert!(!host_ram_ok_for(Some((768 << 20) - (1 << 20)), 768));
    }

    #[test]
    fn unknown_ram_and_a_zero_floor_count_as_room() {
        assert!(host_ram_ok_for(None, 768));
        assert!(host_ram_ok_for(Some(0), 0));
        assert!(host_ram_ok_for(None, 0));
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Whether [`Host::sweep`] should run [`sweep`] before a submission starts.
#[inline]
fn should_sweep_before_submit(behind: bool, now: u64, last_swept: u64) -> bool {
    !behind || now > last_swept + SWEEP_SETTLE_MS
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of windows of title memory).
fn sweep() {
    tick();
    // Staged views, every few frames (`crate::descriptor::stage`).
    crate::descriptor::stage::sweep();
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    crate::pipeline::save_lists_soon();
    crate::shadow::let_go_idle();
    let finished = finished();
    crate::shadow::trim_uploads(finished, now);
    crate::heapfeed::trim_uploads(finished, now);
}


/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline creations and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses, in three runs, each came within 5 ms of a
/// pipeline creation that no line of the log tied to them.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]).
pub(crate) fn trail(what: impl FnOnce() -> String) {
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What the submitting thread is doing now and for how long (the stall
/// observer's report, `crate::stall::say`).
pub(crate) fn submitting_now() -> String {
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    format!(
        "the submitting thread is {phase} (of {} lists) for {:.1} ms",
        SUBMITTING[1].load(Ordering::Relaxed),
        now_us().saturating_sub(SUBMITTING[2].load(Ordering::Relaxed)) as f64 / 1000.0
    )
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline creations running,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = SUBMITTING[0].load(Ordering::Relaxed);
    // Submissions sent ahead run on the card whatever the
    // submitting thread is doing.
    let open = STARTED.load(Ordering::Relaxed).saturating_sub(FINISHED.load(Ordering::Relaxed));
    let card = match (phase, open) {
        (2, _) => String::new(),
        (_, 0) => " (nothing of ours was running on the card)".to_owned(),
        (_, n) => format!(" ({n} submissions started and not finished)"),
    };
    let phase = match phase {
        0 => "between submissions",
        1 => "preparing a submission",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote",
    };
    let mut text = format!(
        "the submitting thread was {phase}{card}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed. Then the flights still in the line, with their
/// lists' pipelines (those the relay took out of it to land are said
/// where it finds the removal, [`Host::relay_land`]); not waited for if
/// another thread holds the line.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("device removal: {}", removal_context());
    let line = match LINE.try_lock() {
        Ok(line) => line,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => {
            tracing::error!("device removal: the line of flights sent ahead was held by another thread; its flights are not said");
            return;
        }
    };
    let flights = flights_of(&line);
    if !flights.is_empty() {
        say_flights(&flights, "in the line at the removal", true);
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

pub(crate) mod prof;
pub(crate) mod work;

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued on either
/// host queue; how much of that while the thread that holds the submission
/// lock was working (the card idle behind us: preparing and copying back
/// are done with the card standing); how long that thread stood waiting for
/// the card; how long both host queues had something of ours to run with
/// neither standing at a wait for the other (the card could run both); and
/// per queue how long it stood at a wait for the other ([`card_clock_held`]).
///
/// Every send of lists to a queue is followed by a signal on a fence of the
/// clock's own for that queue ([`Host::card_sent`]). A thread of the clock
/// per queue waits for the newest signal on it and notes the moment the
/// card reached it with nothing newer sent; the next send to that queue
/// ends that queue's idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    /// Fallback fence and monotonic sequence per host queue, for sends that
    /// did not already signal a fence of their own.
    fences: [(ID3D12Fence, Mutex<u64>); 2],
    /// The host's own fence per host queue ([`Host::fences`]), which a
    /// queue's wait for the other names.
    host: [ID3D12Fence; 2],
    state: Mutex<ClockState>,
    /// Per queue: a signal was sent.
    sent: [std::sync::Condvar; 2],
    /// Per queue: a wait for the other queue was put on it.
    waits: [std::sync::Condvar; 2],
}

/// [`CardClock`]'s state.
struct ClockState {
    /// Monotonic send count per host queue (generation counter for
    /// [`card_clock_watch`]).
    sent: [u64; 2],
    /// Per queue, the fence and value most recently signalled on it.
    last: [Option<(ID3D12Fence, u64)>; 2],
    /// Per queue, true while [`card_clock_watch`] is waiting on `sent[q]`.
    watching_wait: [bool; 2],
    /// Per queue, true while [`card_clock_held`] is waiting on `waits[q]`.
    waits_waiting: [bool; 2],
    /// Per queue, since when the card has reached its last signal (`None`
    /// while something sent to it is not run).
    idle: [Option<std::time::Instant>; 2],
    /// While both are idle: since when, and what [`worked`] said then.
    none: Option<(std::time::Instant, u64)>,
    /// Per queue, the waits for the other queue put on it and not yet
    /// watched, oldest first: the fence and value last sent on its queue
    /// before the wait, and the value of the other queue's host fence it
    /// waits for.
    waits: [std::collections::VecDeque<(Option<(ID3D12Fence, u64)>, u64)>; 2],
    /// Per queue, while it stands at a wait for the other queue (what was
    /// sent to it before the wait has run, the other has not reached the
    /// wait's value): since when.
    held: [Option<std::time::Instant>; 2],
    /// While both have something sent and not run and neither stands at a
    /// wait for the other: since when.
    both: Option<std::time::Instant>,
}

/// After a change of a queue's idle or held time: starts or ends the
/// stretch in which both queues run something ([`ClockState::both`]).
fn clock_both(state: &mut ClockState) {
    let on = (0..2).all(|q| state.idle[q].is_none() && state.held[q].is_none());
    if on {
        state.both.get_or_insert_with(std::time::Instant::now);
    } else if let Some(since) = state.both.take() {
        CARD_CLOCK_US[3].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// The clock's second thread for host queue `queue`: for each wait for the
/// other queue put on it, in order, notes from when the queue stands at
/// the wait (what was sent before it has run) until the other queue has
/// reached the wait's value.
fn card_clock_held(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let reached = |fence: &ID3D12Fence, value: u64| {
        // SAFETY: a plain query; the fence and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
    };
    let other = crate::queues::other(queue);
    loop {
        let (before, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            loop {
                if let Some(wait) = state.waits[queue].pop_front() {
                    break wait;
                }
                state.waits_waiting[queue] = true;
                state = clock.waits[queue].wait(state).unwrap_or_else(|e| e.into_inner());
                state.waits_waiting[queue] = false;
            }
        };
        if let Some((fence, before)) = before {
            reached(&fence, before);
        }
        // SAFETY: a plain query.
        if unsafe { clock.host[other].GetCompletedValue() } >= value {
            continue;
        }
        {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.held[queue] = Some(std::time::Instant::now());
            clock_both(&mut state);
        }
        reached(&clock.host[other], value);
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(since) = state.held[queue].take() {
            CARD_CLOCK_US[4 + queue].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
        clock_both(&mut state);
    }
}

// SAFETY: fences (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread for host queue `queue`: waits for the newest signal
/// sent to it and notes when the card got there with nothing newer behind
/// it.
fn card_clock_watch(clock: &'static CardClock, queue: usize) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("card's clock: no event to wait on; its idle times stay 0");
        return;
    };
    CARD_CLOCK_WATCHED[queue].store(true, Ordering::Relaxed);
    let other = crate::queues::other(queue);
    let mut seen = 0u64;
    loop {
        let (target, fence, value) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            if seen != 0 && state.sent[queue] == seen && state.idle[queue].is_none() {
                let now = std::time::Instant::now();
                state.idle[queue] = Some(now);
                clock_both(&mut state);
                if state.idle[other].is_some() {
                    state.none = Some((now, worked()));
                }
            }
            let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
            while state.sent[queue] == seen {
                state.watching_wait[queue] = true;
                state = clock.sent[queue].wait(state).unwrap_or_else(|e| e.into_inner());
                state.watching_wait[queue] = false;
            }
            let (fence, value) = state.last[queue].clone().expect("sent > seen implies last is Some");
            (state.sent[queue], fence, value)
        };
        // SAFETY: the signalled fence (kept alive by our clone) and this thread's event.
        unsafe {
            if fence.GetCompletedValue() < value && fence.SetEventOnCompletion(value, event).is_ok() {
                WaitForSingleObject(event, INFINITE);
            }
        }
        seen = target;
    }
}

/// Presents sent ahead, since the last frame-rate line: how many
/// earlier ones the card had not finished at each, how long the swap
/// chain's `Present` took, and how long after that call the present's own
/// flight landed (the card had copied the frame to the back buffer). For
/// the question of how far the title's frames run ahead of the picture.
#[derive(Default)]
struct PresentsAhead {
    /// Presents in the air by the submission they flew as, and when their
    /// `Present` returned.
    flying: std::collections::VecDeque<(u64, std::time::Instant)>,
    presents: u64,
    /// Earlier presents in the air at a present: summed, the most.
    air: (u64, u64),
    /// `Present` calls, microseconds: summed, the longest.
    call: (u64, u64),
    /// From `Present` returning to the flight landing, microseconds:
    /// landings, summed, the longest.
    land: (u64, u64, u64),
}

static PRESENTS_AHEAD: Mutex<Option<PresentsAhead>> = Mutex::new(None);

fn presents_ahead() -> std::sync::MutexGuard<'static, Option<PresentsAhead>> {
    PRESENTS_AHEAD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A present sent ahead as submission `flown`, with `air` earlier ones not
/// finished, whose `Present` took `call`.
fn present_ahead(flown: u64, air: u64, call: std::time::Duration) {
    let mut p = presents_ahead();
    let p = p.get_or_insert_with(PresentsAhead::default);
    let us = call.as_micros() as u64;
    p.presents += 1;
    p.air = (p.air.0 + air, p.air.1.max(air));
    p.call = (p.call.0 + us, p.call.1.max(us));
    p.flying.push_back((flown, std::time::Instant::now()));
}

/// Submissions up to `last` have landed: the presents among them.
fn presents_landed(last: u64) {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    while let Some(&(flown, since)) = p.flying.front() {
        if flown > last {
            break;
        }
        p.flying.pop_front();
        let us = since.elapsed().as_micros() as u64;
        p.land = (p.land.0 + 1, p.land.1 + us, p.land.2.max(us));
    }
}

/// For the frame-rate line: [`PresentsAhead`].
fn presents_ahead_line() {
    let mut p = presents_ahead();
    let Some(p) = p.as_mut() else { return };
    if p.presents == 0 {
        return;
    }
    let n = p.presents as f64;
    tracing::debug!(
        "presents sent ahead: {} since the last line; earlier presents the card had not finished at each: {:.2} on \
         average, {} at most; the swap chain's Present call {:.2} ms on average, {:.1} ms the longest; from that call \
         to the present's flight landing {:.1} ms on average, {:.1} ms the longest ({} landed)",
        p.presents,
        p.air.0 as f64 / n,
        p.air.1,
        p.call.0 as f64 / n / 1000.0,
        p.call.1 as f64 / 1000.0,
        if p.land.0 == 0 { 0.0 } else { p.land.1 as f64 / p.land.0 as f64 / 1000.0 },
        p.land.2 as f64 / 1000.0,
        p.land.0,
    );
    (p.presents, p.air, p.call, p.land) = (0, (0, 0), (0, 0), (0, 0, 0));
}

/// Whether the clock's thread for each host queue watches it
/// ([`card_clock_watch`]), which is what counts the idle time in
/// [`CARD_CLOCK_US`]. The threads say so themselves: that the clock was made
/// does not say that both started and got their event. Until both watch
/// (before the first send, or for the whole run where one could not), the
/// idle time stays 0, which is not a card that was never idle.
static CARD_CLOCK_WATCHED: [std::sync::atomic::AtomicBool; 2] =
    [const { std::sync::atomic::AtomicBool::new(false) }; 2];

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time. Returns the card's busy share by this count, in percent;
/// `None`, with no line, while the clock's threads do not watch both queues
/// ([`CARD_CLOCK_WATCHED`]).
fn card_clock_line(frames: f64, ms: f64) -> Option<f64> {
    let raw = CARD_CLOCK_US.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if !CARD_CLOCK_WATCHED.iter().all(|w| w.load(Ordering::Relaxed)) {
        return None;
    }
    prof::card_clock_add(raw);
    let [idle, behind, stood, both, graphics, compute] = raw.map(|v| v as f64 / 1000.0 / frames);
    let busy = if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 };
    tracing::debug!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest while the title \
         had not submitted; the submitting thread stood waiting for the card {stood:.1} ms; both host queues had \
         something of ours to run, neither standing at a wait for the other, {both:.1} ms; standing at a wait for \
         the other queue: the graphics queue {graphics:.1} ms, the compute queue {compute:.1} ms",
        busy
    );
    Some(busy)
}

/// The line after the frame line, indented as its continuation: the
/// card's memory as the system counts it for this process
/// ([`Host::video_memory_groups`]), in the words of the memory account's
/// line (`crate::hostmem`).
fn card_memory_line([own, shared]: [[u64; 4]; 2]) -> String {
    format!(
        "  card memory, the system's count: the card's own in use {} MB of a budget of {} MB, the PC's shared with the \
         card in use {} MB of {} MB",
        own[1] >> 20,
        own[0] >> 20,
        shared[1] >> 20,
        shared[0] >> 20,
    )
}

/// The frame line's words for the card's busy share ([`card_clock_line`]).
fn busy_text(busy: Option<f64>) -> String {
    match busy {
        Some(busy) => format!("the card about {busy:.0}% busy"),
        None => "the card's busy share unknown (no card clock)".to_owned(),
    }
}

/// Of the preparing: title memory copies (microseconds, bytes), since the
/// last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 2] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of one run,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second list, for its prelude or its list
/// behind, made when it first needs one, [`HostList::prelude`]); and, in
/// diagnostics builds, the bytes the process's private memory grew by while
/// lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in one run, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in one run: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes: its committed private memory
/// (`PagefileUsage` of the short form of the counters), one counter read
/// with no walk of the working set. Around the making of lists, and the
/// performance panel's Commit row, made on the frame's path: there
/// [`private_resident`] cost a walk of every page of the working set (the
/// system counts `PrivateWorkingSetSize` so), several ms at 30 GB and more,
/// a late present then an early one each time the panel was made (every
/// 250 ms).
pub(crate) fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// The process's private memory that is in the PC's physical memory (the
/// memory lines of the log; a walk of the working set, so off the frame's
/// path: [`private_bytes`]). The private bytes are not that on
/// Windows: they count every page committed, touched or not, and whatever
/// else the system charges to the process's commit. Windows reports the
/// private working set in the longer form of the counters
/// (`PROCESS_MEMORY_COUNTERS_EX2`, Windows 10 22H2 on); a system that
/// fills only the short form leaves the field 0, or refuses the longer
/// one, and the private bytes stand in: an older Windows, and Wine, whose
/// private bytes are the anonymous memory resident or swapped out, so the
/// same thing already.
pub(crate) fn private_resident() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    /// `PROCESS_MEMORY_COUNTERS_EX2`: `cb`, the page faults, six sizes
    /// (the working set's and the quotas'), `PagefileUsage`, its peak and
    /// `PrivateUsage`, `PrivateWorkingSetSize`, `SharedCommitUsage`.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        _page_faults: u32,
        _before: [usize; 6],
        pagefile: usize,
        _between: [usize; 2],
        private_working_set: usize,
        _shared_commit: u64,
    }
    let mut c = Counters { cb: size_of::<Counters>() as u32, ..Default::default() };
    // SAFETY: our own process; the structure begins as the short form does
    // and `cb` says its whole size, which is what the call may fill.
    let filled = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0;
    if filled && c.private_working_set != 0 {
        return c.private_working_set as u64;
    }
    // The short form, which every system fills.
    c = Counters { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: as above; the short form is the structure's beginning, up
    // to the peak of `PagefileUsage`.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    c.pagefile as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// What the runtime prints with the diagnostics report, after the GPU side's
/// lines (`loader::hle`: the storage module's counts, the settings
/// manager's update), in the order they were added.
static ON_REPORT: Mutex<Vec<fn()>> = Mutex::new(Vec::new());

/// Adds to what the runtime prints with each diagnostics report.
pub fn on_report(report: fn()) {
    ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).push(report);
}

/// What the runtime prints with each report in every build, release too
/// (`loader::hle` gameinput's line).
static ON_EVERY_REPORT: OnceLock<fn()> = OnceLock::new();

/// Sets what the runtime prints with each report, in every build.
pub fn on_every_report(report: fn()) {
    let _ = ON_EVERY_REPORT.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the first error reported by an attached debug layer.
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    let mut removed = false;
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            removed = true;
            text.push_str(&format!("; device removed: {e}"));
            // A copy/upload/view thread can discover the removal before a
            // submitting thread does. Collect DRED here too, or that first
            // failure loses the fault address and command-list breadcrumbs.
            if !has_dred_report(&text) {
                text.push_str(&host.removal_data(&[]));
            }
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None => {}
        }
    }
    tracing::error!("{text}");
    // vkd3d-proton marks the device removed before it writes its fault
    // report (up to 5 s to see the loss, 1 s for the driver's report: its
    // `device.c`, `d3d12_device_report_fault`); ending the process at once
    // would cut the report off.
    if removed && let Some(config) = vkd3d_reports_faults() {
        tracing::error!("device removal: the process ends in 6 s, after vkd3d-proton's fault report (VKD3D_CONFIG={config})");
        std::thread::sleep(std::time::Duration::from_secs(6));
    }
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

/// Whether the failure text already includes a DRED report from a submission path.
fn has_dred_report(text: &str) -> bool {
    [
        "; page fault",
        "; breadcrumbs",
        "; no device-removed data",
        "; no breadcrumbs",
    ]
    .iter()
    .any(|marker| text.contains(marker))
}

#[cfg(test)]
#[test]
fn failure_text_detects_existing_dred_report() {
    for report in [
        "; page fault at 0x1234",
        "; breadcrumbs (done/count, list) []",
        "; no device-removed data from this D3D12",
        "; no breadcrumbs (0x887A0004)",
    ] {
        assert!(has_dred_report(report), "{report}");
    }
    assert!(!has_dred_report("host GPU device removed after a submission"));
}

/// `VKD3D_CONFIG`, if it asks vkd3d-proton for its fault report or its
/// breadcrumbs (`fault`, `breadcrumbs`, `breadcrumbs_sync`,
/// `breadcrumbs_trace`: whole names between commas or semicolons, as it
/// reads them).
fn vkd3d_reports_faults() -> Option<String> {
    let config = std::env::var("VKD3D_CONFIG").ok()?;
    config
        .split([',', ';'])
        .any(|o| o == "fault" || o == "breadcrumbs" || o == "breadcrumbs_sync" || o == "breadcrumbs_trace")
        .then_some(config)
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
static HOST: OnceLock<Option<Host>> = OnceLock::new();

pub(crate) fn initialized<T>(cell: &OnceLock<Option<T>>) -> Option<&T> {
    cell.get().and_then(Option::as_ref)
}

/// The host, if another caller has already created it. Telemetry must not
/// initialize D3D12 just to read optional adapter counters.
pub(crate) fn host_if_initialized() -> Option<&'static Host> {
    initialized(&HOST)
}

pub(crate) fn host_cell() -> &'static OnceLock<Option<Host>> {
    &HOST
}

pub(crate) fn host() -> Option<&'static Host> {

    HOST.get_or_init(|| match create() {
        Ok(host) => {
            require_shader_caps(&host.device);
            require_ray_queries(&host.device);
            Some(host)
        }
        Err(e) => {
            tracing::error!(error = %e, "host device: no D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// Whether the device supports `SV_Barycentrics`
/// (`D3D12_OPTIONS3.BarycentricsSupported`), `None` if the query fails.
pub(crate) fn barycentrics_supported(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS3,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    asked.is_ok().then_some(options.BarycentricsSupported.as_bool())
}

/// Whether the device runs mesh shaders at shader model 6.6
/// (`D3D12_OPTIONS7.MeshShaderTier` and `D3D12_FEATURE_SHADER_MODEL`), `None`
/// if a required query fails.
pub(crate) fn mesh_shaders_supported(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    // SAFETY: a plain query into a struct of its size.
    unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS7,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    }
    .ok()?;
    if options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
        return Some(false);
    }
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_SHADER_MODEL,
            (&raw mut model).cast(),
            size_of_val(&model) as u32,
        )
    };
    asked.is_ok().then_some(model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0)
}

/// What a host device's non-optional D3D12 shader capabilities
/// (`SV_Barycentrics` and mesh shaders at SM 6.6) mean for a run.
#[derive(Debug, PartialEq, Eq)]
enum RequiredShaderCaps {
    Supported,
    Unknown {
        barycentrics_unknown: bool,
        mesh_shaders_unknown: bool,
    },
    Refused {
        missing_barycentrics: bool,
        missing_mesh_shaders: bool,
    },
}

/// The verdict for a device's `SV_Barycentrics` and SM 6.6 mesh shader probes
/// (`None`: the query failed). Any confirmed `Some(false)` refuses startup even
/// if the other query returned `None`.
fn required_shader_caps(barycentrics: Option<bool>, mesh_shaders: Option<bool>) -> RequiredShaderCaps {
    let missing_barycentrics = barycentrics == Some(false);
    let missing_mesh_shaders = mesh_shaders == Some(false);
    if missing_barycentrics || missing_mesh_shaders {
        return RequiredShaderCaps::Refused {
            missing_barycentrics,
            missing_mesh_shaders,
        };
    }
    let barycentrics_unknown = barycentrics.is_none();
    let mesh_shaders_unknown = mesh_shaders.is_none();
    if barycentrics_unknown || mesh_shaders_unknown {
        return RequiredShaderCaps::Unknown {
            barycentrics_unknown,
            mesh_shaders_unknown,
        };
    }
    RequiredShaderCaps::Supported
}

fn shader_cap_names(barycentrics: bool, mesh_shaders: bool) -> &'static str {
    match (barycentrics, mesh_shaders) {
        (true, true) => "SV_Barycentrics and mesh shaders (SM 6.6)",
        (true, false) => "SV_Barycentrics",
        (false, true) => "mesh shaders (SM 6.6)",
        (false, false) => "required D3D12 shader capabilities",
    }
}

/// Under Wine/Proton these D3D12 shader capabilities come from vkd3d-proton
/// and the underlying Vulkan driver.
const WINE_SHADER_CAPS: &str = " Under Wine/Proton these capabilities come from vkd3d-proton: check that \
                                vkd3d-proton and the Vulkan driver are current.";

/// The text a run refused for missing `SV_Barycentrics` and/or SM 6.6 mesh
/// shaders stops with. There is no software fallback for either capability.
fn shader_caps_refusal(missing_barycentrics: bool, missing_mesh_shaders: bool, wine: bool) -> String {
    let missing = shader_cap_names(missing_barycentrics, missing_mesh_shaders);
    format!(
        "host device: unsupported GPU: it does not support {missing}, which translated pipelines require \
         (D3D12 would refuse them with E_INVALIDARG and the world would not draw). This is a missing GPU \
         capability, not a lost device. GPUs lacking required D3D12 shader capabilities (GTX 10-series, \
         RX 5000 / RDNA 1, Vega, many integrated GPUs) are not supported: {SUPPORTED_GPUS}.{}",
        if wine { WINE_SHADER_CAPS } else { "" }
    )
}

/// Stops the run on a host device missing `SV_Barycentrics` or mesh shaders
/// (SM 6.6), before `require_ray_queries` runs.
fn require_shader_caps(device: &ID3D12Device) {
    let barycentrics = barycentrics_supported(device);
    let mesh_shaders = mesh_shaders_supported(device);
    match required_shader_caps(barycentrics, mesh_shaders) {
        RequiredShaderCaps::Supported => {}
        RequiredShaderCaps::Unknown {
            barycentrics_unknown,
            mesh_shaders_unknown,
        } => {
            tracing::warn!(
                "host device: {} support could not be read; continuing without startup refusal",
                shader_cap_names(barycentrics_unknown, mesh_shaders_unknown),
            );
        }
        RequiredShaderCaps::Refused {
            missing_barycentrics,
            missing_mesh_shaders,
        } => {
            // The log is the process' stderr, so this one line reaches both.
            tracing::error!(
                "{}",
                shader_caps_refusal(missing_barycentrics, missing_mesh_shaders, on_wine())
            );
            // A test binary on such a box fails that test instead of leaving.
            if cfg!(test) {
                panic!("host device missing required shader capabilities");
            }
            std::process::exit(EXIT_UNSUPPORTED_GPU);
        }
    }
}

#[cfg(test)]
#[test]
fn required_shader_caps_covers_all_probe_combinations() {
    assert_eq!(required_shader_caps(Some(true), Some(true)), RequiredShaderCaps::Supported);

    assert_eq!(
        required_shader_caps(Some(false), Some(true)),
        RequiredShaderCaps::Refused {
            missing_barycentrics: true,
            missing_mesh_shaders: false,
        }
    );
    assert_eq!(
        required_shader_caps(Some(true), Some(false)),
        RequiredShaderCaps::Refused {
            missing_barycentrics: false,
            missing_mesh_shaders: true,
        }
    );
    assert_eq!(
        required_shader_caps(Some(false), Some(false)),
        RequiredShaderCaps::Refused {
            missing_barycentrics: true,
            missing_mesh_shaders: true,
        }
    );
    assert_eq!(
        required_shader_caps(Some(false), None),
        RequiredShaderCaps::Refused {
            missing_barycentrics: true,
            missing_mesh_shaders: false,
        }
    );
    assert_eq!(
        required_shader_caps(None, Some(false)),
        RequiredShaderCaps::Refused {
            missing_barycentrics: false,
            missing_mesh_shaders: true,
        }
    );

    assert_eq!(
        required_shader_caps(None, Some(true)),
        RequiredShaderCaps::Unknown {
            barycentrics_unknown: true,
            mesh_shaders_unknown: false,
        }
    );
    assert_eq!(
        required_shader_caps(Some(true), None),
        RequiredShaderCaps::Unknown {
            barycentrics_unknown: false,
            mesh_shaders_unknown: true,
        }
    );
    assert_eq!(
        required_shader_caps(None, None),
        RequiredShaderCaps::Unknown {
            barycentrics_unknown: true,
            mesh_shaders_unknown: true,
        }
    );
}

#[cfg(test)]
#[test]
fn shader_caps_refusal_names_missing_caps_and_cards() {
    for wine in [false, true] {
        let bary_only = shader_caps_refusal(true, false, wine);
        assert!(bary_only.contains("SV_Barycentrics"), "{bary_only}");
        assert!(!bary_only.contains("mesh shaders"), "{bary_only}");

        let mesh_only = shader_caps_refusal(false, true, wine);
        assert!(mesh_only.contains("mesh shaders (SM 6.6)"), "{mesh_only}");
        assert!(!mesh_only.contains("SV_Barycentrics"), "{mesh_only}");

        let both = shader_caps_refusal(true, true, wine);
        assert!(both.contains("SV_Barycentrics"), "{both}");
        assert!(both.contains("mesh shaders (SM 6.6)"), "{both}");

        for msg in [&bary_only, &mesh_only, &both] {
            for part in [
                "E_INVALIDARG",
                "This is a missing GPU capability, not a lost device.",
                "not a lost device",
                SUPPORTED_GPUS,
                "GTX 10-series",
                "RX 5000",
                "RDNA 1",
                "Vega",
                "integrated GPUs",
            ] {
                assert!(msg.contains(part), "{part:?} in {msg}");
            }
            assert!(!msg.contains("nodxr"), "{msg}");
            assert!(!msg.to_ascii_lowercase().contains("dxr"), "{msg}");
            if wine {
                assert!(msg.contains("vkd3d"), "{msg}");
                assert!(msg.contains("Vulkan"), "{msg}");
            } else {
                assert!(!msg.contains("vkd3d"), "{msg}");
            }
        }
    }
}

/// What a host device's ray-tracing tier means for a run.
#[derive(Debug, PartialEq, Eq)]
enum RayQueries {
    /// Tier 1.1 or above: the host runs the title's ray queries.
    Supported,
    /// Tier 1.0: the title reaches gameplay, but host ray tracing is off
    /// (`crate::rt` needs 1.1), so indirectly lit places go dark.
    Partial,
    /// The tier could not be read: the run goes on, host ray tracing off.
    Unknown,
    /// No ray tracing: the run stops before the title stalls or crashes in
    /// its first 3D scene.
    Refused,
}

/// The verdict for a device whose ray-tracing tier (`D3D12_RAYTRACING_TIER`,
/// e.g. 11 for 1.1) is `tier` (`None`: the query failed).
fn ray_queries(tier: Option<i32>) -> RayQueries {
    match tier {
        None => RayQueries::Unknown,
        Some(t) if t >= D3D12_RAYTRACING_TIER_1_1.0 => RayQueries::Supported,
        Some(t) if t >= D3D12_RAYTRACING_TIER_1_0.0 => RayQueries::Partial,
        Some(_) => RayQueries::Refused,
    }
}

/// The device's ray-tracing tier (`D3D12_OPTIONS5.RaytracingTier`), `None`
/// if the query fails.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> Option<i32> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS5, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    asked.is_ok().then_some(options.RaytracingTier.0)
}

/// A ray-tracing tier as it is written, `1.1` for 11.
pub(crate) fn tier_text(tier: i32) -> String {
    format!("{}.{}", tier / 10, tier % 10)
}

/// Where the GPUs delphinium supports are listed.
const SUPPORTED_GPUS: &str = "https://github.com/larpcity/larp/blob/main/docs/troubleshooting-and-crashes.md";

/// Under Wine/Proton the tier is vkd3d-proton's answer, which settings can
/// lower on a capable card.
const WINE_TIER: &str = " Under Wine/Proton the tier comes from vkd3d-proton: check that VKD3D_CONFIG has no \
                         `nodxr` and that the driver is current.";

/// The text a refused run stops with: the tier found, what delphinium needs, the
/// cards it hits and where the supported GPUs are listed.
fn ray_queries_refusal(tier: i32, wine: bool) -> String {
    format!(
        "host device: unsupported GPU: it reports no DirectX ray tracing (DXR tier {}), and delphinium needs DXR \
         (tier 1.1 for full lighting); without it the title stalls or crashes once it reaches its first 3D scene. \
         This is a missing GPU capability, not a lost device. GPUs below DXR 1.1 (GTX 10- and 16-series, \
         RX 5000 / RDNA 1, many integrated GPUs) are not supported: {SUPPORTED_GPUS}.{}",
        tier_text(tier),
        if wine { WINE_TIER } else { "" }
    )
}

/// The warning a tier-1.0 run goes on with.
fn ray_queries_partial(wine: bool) -> String {
    format!(
        "host device: DXR tier 1.0: the title runs, but host ray tracing needs tier 1.1 and stays off, so \
         indirectly lit places are dark. GPUs below DXR 1.1 are not supported: {SUPPORTED_GPUS}.{}",
        if wine { WINE_TIER } else { "" }
    )
}

/// Stops the run on a host device with no ray tracing: the title's ray-traced
/// work would otherwise be dropped and the title led into a stall or crash. Warns at tier 1.0 or
/// when the tier can't be read. `create()` has one caller, `host()`, which
/// runs this; shaders's `Host` makes its own device and is not checked.
fn require_ray_queries(device: &ID3D12Device) {
    let tier = raytracing_tier(device);
    let wine = on_wine();
    match ray_queries(tier) {
        RayQueries::Supported => {}
        RayQueries::Partial => tracing::warn!("{}", ray_queries_partial(wine)),
        RayQueries::Unknown => {
            tracing::warn!("host device: the ray-tracing tier could not be read; host ray tracing stays off")
        }
        RayQueries::Refused => {
            // The log is the process' stderr, so this one line reaches both.
            tracing::error!("{}", ray_queries_refusal(tier.unwrap_or(0), wine));
            // A test binary on such a box fails that test instead of leaving.
            if cfg!(test) {
                panic!("host device below DXR tier 1.0");
            }
            std::process::exit(EXIT_UNSUPPORTED_GPU);
        }
    }
}

/// The process' exit code for a GPU without ray tracing (not 3: that is
/// `abort()`'s on Windows and under Wine).
const EXIT_UNSUPPORTED_GPU: i32 = 78;

#[cfg(test)]
#[test]
fn only_a_device_without_ray_tracing_is_refused() {
    let none = Some(D3D12_RAYTRACING_TIER_NOT_SUPPORTED.0);
    assert_eq!(ray_queries(none), RayQueries::Refused);
    assert_eq!(ray_queries(Some(D3D12_RAYTRACING_TIER_1_0.0)), RayQueries::Partial);
    assert_eq!(ray_queries(Some(D3D12_RAYTRACING_TIER_1_1.0)), RayQueries::Supported);
    assert_eq!(ray_queries(Some(D3D12_RAYTRACING_TIER_1_1.0 + 1)), RayQueries::Supported);
    assert_eq!(ray_queries(None), RayQueries::Unknown);
}

#[cfg(test)]
#[test]
fn the_refusal_names_the_tier_and_the_cards() {
    let native = ray_queries_refusal(D3D12_RAYTRACING_TIER_NOT_SUPPORTED.0, false);
    for part in ["DXR tier 0.0", "tier 1.1", "RX 5000", "not a lost device", SUPPORTED_GPUS] {
        assert!(native.contains(part), "{part:?} in {native}");
    }
    assert!(!native.contains("vkd3d"), "{native}");
    assert!(ray_queries_refusal(0, true).contains("nodxr"));
    assert!(ray_queries_partial(true).contains("nodxr") && !ray_queries_partial(false).contains("nodxr"));
}

#[cfg(test)]
#[test]
fn tiers_are_written_as_their_version() {
    assert_eq!(tier_text(D3D12_RAYTRACING_TIER_1_1.0), "1.1");
    assert_eq!(tier_text(D3D12_RAYTRACING_TIER_1_0.0), "1.0");
    assert_eq!(tier_text(0), "0.0");
}

/// Native driver blob compatibility for the adapter selected by D3D12.
pub(crate) fn windows_pipeline_identity(adapter: &IDXGIAdapter3, pix: bool) -> Option<WindowsIdentity> {
    // SAFETY: the live adapter fills a descriptor with value fields.
    let desc = unsafe { adapter.GetDesc1() }.ok()?;
    // The LUID addresses this adapter in the current boot. Windows returns a
    // device interface path, which identifies the instance across boots.
    let mut name = DISPLAYCONFIG_ADAPTER_NAME {
        header: DISPLAYCONFIG_DEVICE_INFO_HEADER {
            r#type: DISPLAYCONFIG_DEVICE_INFO_GET_ADAPTER_NAME,
            size: size_of::<DISPLAYCONFIG_ADAPTER_NAME>() as u32,
            adapterId: desc.AdapterLuid,
            id: 0,
        },
        ..Default::default()
    };
    // SAFETY: the header starts a writable packet of its declared size.
    let status = unsafe { DisplayConfigGetDeviceInfo((&raw mut name).cast()) };
    let display_path = (status == 0).then_some(name.adapterDevicePath.as_slice());
    let (identity_name, used_description) = adapter_identity_name(&desc, display_path);
    if used_description {
        tracing::debug!(
            status,
            "host adapter: using DXGI description for native pipeline identity"
        );
    }
    // SAFETY: DXGI accepts this IID to report the selected adapter's driver
    // package version, shared by its D3D9, D3D11 and D3D12 UMDs since WDDM 2.3.
    let driver = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }
        .inspect_err(|error| tracing::debug!(%error, "host adapter: no driver package version"))
        .ok()? as u64;
    adapter_identity(&desc, &identity_name, driver, pix)
}

// A display-less adapter still has a stable DXGI description. Prefix it so
// it cannot collide with a display path; the identity also hashes its PCI IDs.
fn adapter_identity_name(
    desc: &DXGI_ADAPTER_DESC1,
    display_path: Option<&[u16]>,
) -> (Vec<u16>, bool) {
    if let Some(path) = display_path
        && let Some(end) = path.iter().position(|&unit| unit == 0).filter(|&end| end != 0)
    {
        return (path[..=end].to_vec(), false);
    }
    let mut name: Vec<u16> = "desc:".encode_utf16().collect();
    name.extend(
        desc.Description
            .iter()
            .copied()
            .take_while(|&unit| unit != 0),
    );
    name.push(0);
    (name, true)
}

fn adapter_identity(desc: &DXGI_ADAPTER_DESC1, name: &[u16], driver: u64, pix: bool) -> Option<WindowsIdentity> {
    if desc.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 | DXGI_ADAPTER_FLAG_REMOTE.0) as u32 != 0
        || desc.VendorId == 0
        || desc.DeviceId == 0
        || driver == 0
    {
        return None;
    }
    let end = name.iter().position(|&unit| unit == 0).filter(|&end| end != 0)?;
    let mut hash = blake3::Hasher::new();
    for id in [desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision] {
        hash.update(&id.to_le_bytes());
    }
    for &unit in &name[..end] {
        let unit = u8::try_from(unit).map_or(unit, |ascii| u16::from(ascii.to_ascii_lowercase()));
        hash.update(&unit.to_le_bytes());
    }
    Some(WindowsIdentity { adapter: *hash.finalize().as_bytes(), driver, pix })
}

#[cfg(test)]
#[test]
fn windows_pipeline_identity_uses_device_instance_across_luid_changes() {
    let mut desc = DXGI_ADAPTER_DESC1 { VendorId: 1, DeviceId: 2, ..Default::default() };
    let a = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    desc.AdapterLuid.LowPart = 3;
    desc.AdapterLuid.HighPart = 4;
    let restarted = adapter_identity(&desc, &[65, 0], 1, false).unwrap();
    let recased = adapter_identity(&desc, &[97, 0], 1, false).unwrap();
    let other_adapter = adapter_identity(&desc, &[66, 0], 1, false).unwrap();
    assert_eq!(a.adapter, restarted.adapter);
    assert_eq!(a.adapter, recased.adapter);
    assert_ne!(a.adapter, other_adapter.adapter);
    assert!(adapter_identity(&desc, &[0], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65], 1, false).is_none());
    assert!(adapter_identity(&desc, &[65, 0], 0, false).is_none());
}

#[cfg(test)]
#[test]
fn headless_adapters_are_named_by_their_description() {
    let mut desc = DXGI_ADAPTER_DESC1 {
        VendorId: 0x10de,
        DeviceId: 0x1f0b,
        ..Default::default()
    };
    desc.Description[..4].copy_from_slice(&[78, 86, 73, 0]);

    let (fallback, used_description) = adapter_identity_name(&desc, None);
    let expected: Vec<u16> = "desc:NVI".encode_utf16().chain([0]).collect();
    assert!(used_description);
    assert_eq!(fallback, expected);
    let (empty_path, used_description) = adapter_identity_name(&desc, Some(&[0, 0]));
    assert!(used_description);
    assert_eq!(empty_path, fallback);
    let (unterminated_path, used_description) = adapter_identity_name(&desc, Some(&[65]));
    assert!(used_description);
    assert_eq!(unterminated_path, fallback);
    let path = [65, 0];
    let (display_name, used_description) = adapter_identity_name(&desc, Some(&path));
    assert!(!used_description);
    assert_eq!(display_name, path);

    let identity = adapter_identity(&desc, &fallback, 1, false).unwrap();
    desc.AdapterLuid.LowPart = 3;
    desc.AdapterLuid.HighPart = 4;
    let (restarted_name, _) = adapter_identity_name(&desc, None);
    let restarted = adapter_identity(&desc, &restarted_name, 1, false).unwrap();
    assert_eq!(identity.adapter, restarted.adapter);

    desc.Description[0] = 110;
    let (recased_name, _) = adapter_identity_name(&desc, None);
    let recased = adapter_identity(&desc, &recased_name, 1, false).unwrap();
    assert_eq!(identity.adapter, recased.adapter);

    let other = DXGI_ADAPTER_DESC1 { VendorId: 0x10de, DeviceId: 0x1f02, ..desc };
    let (other_name, _) = adapter_identity_name(&other, None);
    let other_identity = adapter_identity(&other, &other_name, 1, false).unwrap();
    assert_ne!(identity.adapter, other_identity.adapter);
}

fn create() -> windows::core::Result<Host> {
    // Before the device: vkd3d-proton reads its options when it is made.
    crate::pipeline::prepare_host();
    // And PIX's capture libraries hook its making.
    // And NVIDIA's Aftermath takes no device made before it was enabled.
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        tracing::info!(build = build_name(), "Delphinium build {}", build_name());
        let native = !on_wine();
        // PIX can also launch this process with the GPU capturer already loaded.
        let pix = native
            && GetModuleHandleW(w!("WinPixGpuCapturer.dll")).is_ok();
        if pix || (native && GetModuleHandleW(w!("WinPixTimingCapturer.dll")).is_ok()) {
            crate::pix::mark_attached(pix);
        }
        let device = create_host_device()?;
        // Before anything else has a static sampler.
        crate::pipeline::samplers::prime(&device);
        crate::tdr::log();
        // The runtime's background work (the driver compiling shaders again
        // on the "D3D Background Thread"s, for minutes after pipelines were
        // made or loaded) is left as it is: while those threads ran, the
        // same shot took 1,000-1,200 ms a frame, and 830-950 ms from the
        // moment they stopped (one run), but whether
        // the card is slower with the shaders it then keeps is not known.
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host device: wave lanes");
            shaders::emit::set_host_max_wave(o1.WaveLaneCountMax);
        }
        let messages = device.cast::<ID3D12InfoQueue>().ok();
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        })?;
        let compute: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::COMPUTE_TYPE,
            ..Default::default()
        })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let compute_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let copy_queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: crate::queues::COMPUTE_TYPE,
            ..Default::default()
        })?;
        let _ = queue.SetName(windows::core::w!("delphinium_graphics"));
        let _ = compute.SetName(windows::core::w!("delphinium_compute"));
        let transfer = transfer::Transfer::configured(&device);
        let _ = copy_queue.SetName(windows::core::w!("delphinium_copy"));
        let copy_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let tiles_fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        shaders::emit::set_nvidia_wine(!native && adapter.as_ref()
            .and_then(|a| a.GetDesc1().ok())
            .is_some_and(|d| d.VendorId == 0x10de));
        if native {
            set_windows_identity(adapter.as_ref().and_then(|adapter| windows_pipeline_identity(adapter, pix)));
        }
        tracing::info!("host device: D3D12 device made");
        Ok(Host {
            device,
            queues: [queue, compute],
            fences: [fence, compute_fence],
            submitted: Mutex::new([0; 2]),
            signalled: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            waited: Mutex::new([0; 2]),
            ordered: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
            sends_made: std::sync::atomic::AtomicBool::new(false),
            sends_at: std::sync::atomic::AtomicU64::new(0),
            copy_queue,
            transfer,
            copy_fence,
            copy_sent: std::sync::atomic::AtomicU64::new(0),
            copy_waited: Mutex::new(CopyWaitState::default()),
            tiles_fence,
            tiles_sent: std::sync::atomic::AtomicU64::new(0),
            tiles_waited: std::sync::atomic::AtomicU64::new(0),
            rtv_size,
            messages,
            presenter: Mutex::new(None),
            pix_queue_events: [Mutex::default(), Mutex::default()],
            adapter,
        })
    }
}

/// Selects the first high-performance hardware D3D12 adapter that supports
/// enhanced barriers (`#852`), so hybrid-GPU laptops do not stall on an iGPU
/// that lacks `D3D12_OPTIONS12.EnhancedBarriersSupported`. Falls back to the
/// default adapter if `IDXGIFactory6` enumeration yields none.
static DRED_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[inline]
pub(crate) fn dred_on() -> bool {
    DRED_ON.load(Ordering::Relaxed)
}

unsafe fn create_host_device() -> windows::core::Result<ID3D12Device> {
    if prof::on() || std::env::var("DELPHINIUM_DRED").is_ok_and(|v| !v.is_empty() && v != "0") {
        let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
        if unsafe { D3D12GetDebugInterface(&mut dred) }.is_ok()
            && let Some(dred) = dred
        {
            // SAFETY: configured prior to `D3D12CreateDevice` per D3D12 DRED contract.
            unsafe {
                dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
            }
            DRED_ON.store(true, Ordering::Relaxed);
            tracing::info!("host device: DRED auto-breadcrumbs and page-fault reporting enabled");
        }
    }
    let mut last_err: Option<windows::core::Error> = None;
    if let Ok(factory) = unsafe { CreateDXGIFactory2::<IDXGIFactory6>(DXGI_CREATE_FACTORY_FLAGS(0)) } {
        let mut idx = 0u32;
        while let Ok(adapter) = unsafe {
            factory.EnumAdapterByGpuPreference::<IDXGIAdapter1>(idx, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE)
        } {
            idx += 1;
            let desc = unsafe { adapter.GetDesc1() }.ok();
            if let Some(ref d) = desc
                && (d.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32)) != 0
            {
                continue;
            }
            let name = desc
                .as_ref()
                .map(|d| {
                    let end = d.Description.iter().position(|&c| c == 0).unwrap_or(d.Description.len());
                    String::from_utf16_lossy(&d.Description[..end])
                })
                .unwrap_or_else(|| format!("adapter #{idx}"));
            let vendor = desc.as_ref().map_or(0, |d| d.VendorId);
            let vram_mb = desc.as_ref().map_or(0, |d| d.DedicatedVideoMemory >> 20);
            let mut candidate: Option<ID3D12Device> = None;
            let created = unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut candidate) }
                .and_then(|()| candidate.ok_or_else(windows::core::Error::empty));
            match created {
                Ok(dev) => match enhanced_barriers(&dev) {
                    Ok(()) => {
                        tracing::info!(
                            adapter = %name,
                            vendor = format_args!("{vendor:#06x}"),
                            vram_mb,
                            "host device: selected high-performance adapter"
                        );
                        return Ok(dev);
                    }
                    Err(e) => {
                        tracing::info!(
                            adapter = %name,
                            vendor = format_args!("{vendor:#06x}"),
                            vram_mb,
                            error = %e,
                            "host device: skipping adapter without what the layer requires"
                        );
                        last_err = Some(e);
                    }
                },
                Err(e) => {
                    tracing::info!(
                        adapter = %name,
                        vendor = format_args!("{vendor:#06x}"),
                        vram_mb,
                        error = %e,
                        "host device: skipping adapter (D3D12CreateDevice failed)"
                    );
                    last_err = Some(e);
                }
            }
        }
    }
    let mut device: Option<ID3D12Device> = None;
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.map_err(|e| last_err.clone().unwrap_or(e))?;
    let device = device.ok_or_else(|| last_err.clone().unwrap_or_else(windows::core::Error::empty))?;
    enhanced_barriers(&device).map_err(|e| last_err.unwrap_or(e))?;
    Ok(device)
}

/// What the host device must have for the layer's barriers: D3D12 enhanced
/// barriers (`D3D12_OPTIONS12.EnhancedBarriersSupported`), and its lists as
/// `ID3D12GraphicsCommandList7`, whose `Barrier` records them. The title's
/// barrier groups and the layer's own waits go to the host as enhanced
/// barriers (`crate::barriers`), and a title texture's host texture is
/// made in the layout the title names, which `ID3D12Device10` takes. And
/// for translated shaders: 16-bit floats of its own
/// (`D3D12_OPTIONS4.Native16BitShaderOpsSupported`), which compute the
/// console's. The error names the missing one; a device without it is no
/// host device.
fn enhanced_barriers(device: &ID3D12Device) -> windows::core::Result<()> {
    let mut halves = D3D12_FEATURE_DATA_D3D12_OPTIONS4::default();
    // SAFETY: writes `halves` of the given size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, (&raw mut halves).cast(), size_of_val(&halves) as u32)
            .is_ok()
    };
    if !ok || !halves.Native16BitShaderOpsSupported.as_bool() {
        return Err(windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no native 16-bit shader operations (D3D12_OPTIONS4.Native16BitShaderOpsSupported), \
             which translated shaders require",
        ));
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: writes `options` of the given size.
    let ok = unsafe {
        device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS12, (&raw mut options).cast(), size_of_val(&options) as u32)
            .is_ok()
    };
    if !ok || !options.EnhancedBarriersSupported.as_bool() {
        return Err(windows::core::Error::new(
            DXGI_ERROR_UNSUPPORTED,
            "the host device has no D3D12 enhanced barriers (D3D12_OPTIONS12.EnhancedBarriersSupported), which \
             the layer requires",
        ));
    }
    device.cast::<ID3D12Device10>().map_err(|e| {
        windows::core::Error::new(
            e.code(),
            "the host device is no ID3D12Device10 (D3D12 enhanced barriers: a texture made in a layout), which the \
             layer requires",
        )
    })?;
    crate::allocators::closed_list(crate::allocators::DIRECT, device)?
        .cast::<ID3D12GraphicsCommandList7>()
        .map(drop)
        .map_err(|e| {
            windows::core::Error::new(
                e.code(),
                "the host device's command lists are no ID3D12GraphicsCommandList7 (D3D12 enhanced barriers), \
                 which the layer requires",
            )
        })
}

/// Places of a list's `held_lately`.
const HELD_LATELY: usize = 32;

/// Deferred buffer touch (`Shadow::refresh` / `refresh_exact` / `gpu_writes`)
/// collected lock-free on `State` during `State::bind` / `execute_indirect` /
/// `input_buffers`, flushed once on list close/cut, and deduplicated across the
/// entire submission in `Host::submit`.
#[derive(Clone)]
pub(crate) struct BufferTouch {
    pub(crate) shadow: std::sync::Arc<crate::shadow::Shadow>,
    pub(crate) address: u64,
    pub(crate) len: u64,
    /// `0` = `refresh`, `1` = `refresh_exact`, `2` = `refresh` + `gpu_writes`.
    pub(crate) kind: u8,
}

/// A host command list, recorded from allocators of the threads that open
/// it (`crate::allocators`).
pub(crate) struct HostList {
    pub(crate) list: ID3D12GraphicsCommandList,
    /// The same list as `ID3D12GraphicsCommandList7`, for its `Barrier`
    /// (`crate::barriers`): cast once when the list is made.
    pub(crate) list7: ID3D12GraphicsCommandList7,
    /// Allocator / command list kind (`crate::allocators::DIRECT` or `COMPUTE`).
    kind: usize,
    /// Work for submission time, in recorded order.
    deferred: RefCell<Deferred>,
    alias_candidate: Cell<usize>,
    /// Copies the list holds (`Deferred::copies_held`), each at the place
    /// its address falls on, 0 for none: [`HostList::hold_copy`] of one of
    /// them returns with no borrow. Written with `deferred` borrowed, and
    /// emptied with it ([`HostList::clear`]), so a copy found here is held.
    held_lately: [Cell<usize>; HELD_LATELY],
    /// Deferred staged-descriptor touches recorded cheaply during `State::bind`
    /// and applied once per unique `(ptr, flags)` at `Host::submit`.
    deferred_touches: RefCell<Vec<crate::descriptor::stage::DeferredTouch>>,
    /// Deferred buffer touches (`Refresh` / `Exact` / `GpuWrite`) collected
    /// lock-free on `State` and deduplicated across the submission in `Host::submit`.
    buffer_touches: RefCell<Vec<BufferTouch>>,
    /// True once `defer_copy` or `defer` (`Step::Copy` / `Step::Run`) has been
    /// recorded on this list; forces subsequent buffer touches inline so CPU
    /// copy-to-draw ordering is preserved.
    has_cpu_copies: Cell<bool>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: RefCell<Scratch>,
    /// The title textures the list names, by host copy: by a use of a
    /// command of the title's ([`HostList::uses`]) or by a barrier of the
    /// title's ([`HostList::stated`]). The list moves none of them itself
    /// (`crate::barriers`): what it reads and writes is for the order
    /// between the host queues ([`Touch`]). Holding the copies keeps every
    /// texture the list names alive until it is reset, even if the title
    /// releases the resource first.
    named: RefCell<FastMap<usize, Named>>,
    /// The layouts the list's title barriers leave their textures in, in
    /// recorded order: `self.named` key, subresource range, host layout
    /// ([`HostList::layouts_submitted`]).
    entries: RefCell<Vec<(usize, [u32; 6], u32)>>,
    /// The textures of the layer's own that the list has out of their
    /// resting state now, each with the state it is in
    /// ([`HostList::own_use`]): back there before the list closes.
    away: RefCell<Vec<(std::sync::Arc<crate::resource::HostTexture>, u32)>>,
    /// True when `away` may be non-empty, so `own_back` skips borrowing `away`
    /// on lists that never moved an owned texture.
    has_away: Cell<bool>,
    /// True after a buffer/global barrier was recorded on the list, so
    /// [`HostList::skippable_after_steps`] does not skip submitting a list that
    /// carries barriers.
    has_barrier: Cell<bool>,
    /// True when `deferred.open_uses` may be non-empty, so [`Host::submit`]
    /// skips borrowing `deferred` before `submitted` on lists with no open uses.
    has_open_uses: Cell<bool>,
    /// True for title-owned command lists created by `crate::list`; false for
    /// internal layer lists (`present`, `rt`, `capture`, `passrec`), which
    /// record commands directly onto the host list without touching `deferred`.
    title: bool,
    /// True after the list has been opened for recording and not yet cleared
    /// by `clear()`, so `reset()` skips a redundant second `clear()` on lists
    /// already cleared in `release()`.
    dirty: Cell<bool>,
    /// The twins of depth textures the list's commands name
    /// ([`HostList::holds_twin`]), by twin.
    twins: RefCell<FastMap<usize, std::sync::Arc<crate::resource::Twin>>>,
    /// The pass that draws a depth plane's twin into the plane was
    /// recorded and left the list with its own heap, graphics root
    /// signature, pipeline, target, viewport, scissor and topology
    /// ([`HostList::pass_state_left`]).
    pass_state: Cell<bool>,
    /// How often the last use of a texture the list names changed
    /// ([`HostList::uses_key`]), and how often to one that writes it
    /// ([`HostList::texture_writes`]).
    uses_changed: Cell<u64>,
    texture_writes: Cell<u64>,
    /// Writes to read-only textures (`flags & 7 == 0`, e.g. via CopyTextureRegion).
    ro_texture_writes: Cell<u64>,
    /// For `crate::copyback`: the list that runs behind the submission
    /// this list ends, copying the textures read through readback buffers
    /// that it wrote, made when it is first needed.
    behind: OnceCell<Option<ID3D12GraphicsCommandList>>,
    /// The leases of the allocators the list and its list behind were last
    /// recorded from ([`LEASE_LIST`], [`LEASE_BEHIND`]), held until that
    /// recording is done with: the list is opened again, given back
    /// ([`HostList::release`]) or dropped. The list's is `None` once given
    /// back: it holds nothing to run then.
    leases: RefCell<[Option<crate::allocators::Lease>; 2]>,
    /// The pipelines the list binds, interned once per unique pipeline for reports of slow submissions.
    pipelines: RefCell<Vec<&'static str>>,
    /// Per-dispatch/execute-indirect pipeline log when `DELPHINIUM_DRED=1` is active.
    dred_ops: RefCell<Vec<(&'static str, &'static str)>>,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps.
    budget: OnceCell<Option<(ID3D12Resource, usize)>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    card_budget: OnceCell<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: RefCell<Option<(ID3D12Resource, u64)>>,
    /// A device-local buffer constant buffer views of the list read, filled by copies on the card ([`HostList::card_constants`]):
    /// the buffer, the bytes used, and whether it is in the constant buffer
    /// state (it decays to the common state when a submission has run).
    card_constants: RefCell<Option<(ID3D12Resource, u64, bool)>>,
    /// What those copies read: the host copy (its pointer) and the title
    /// addresses (from, to), for the order between the host queues
    /// ([`Touch`]).
    card_reads: RefCell<Vec<(usize, usize, usize)>>,
    /// What the title's list holds that this host list does not show, as
    /// [`Repeat`] bits; set when a submission takes it ([`HostList::mark`]).
    repeat: Cell<u8>,
    /// With [`copy_late`]: the ranges of host copies this submission's
    /// card copies write (copy, address, bytes), declared as shaders'
    /// writes are (`Step::GpuWrite`) so that the flight's landing puts
    /// them into title memory. Set anew at each submission of the list.
    card_declared: RefCell<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>>,
    /// With [`refresh_late`]: the ranges of host copies this submission's
    /// card copies write from another copy (copy, address, bytes, the
    /// other copy), kept closed until the flight lands ([`Closed`]). Set
    /// anew at each submission of the list.
    card_closed: RefCell<Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, std::sync::Arc<crate::shadow::Shadow>)>>,
    /// The list's number ([`fresh_id`]), taken anew at every reset: two
    /// equal ones are the same list with no reset between.
    id: Cell<u64>,
    /// Moved wherever `Deferred::refreshed` is emptied while the list
    /// records: with [`HostList::id`], [`HostList::refresh_key`].
    refresh_epoch: Cell<u64>,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The title's occlusion queries recorded into it (`crate::query`).
    queries: crate::query::OnList,
    /// Open PIX `BeginEvent` depth currently recorded into `list` (for balanced `close`).
    pix_depth: Cell<u32>,
    /// True if this list reads or writes host ray-tracing structures / positions pool (`crate::rt`).
    rt_read: Cell<bool>,
    rt_write: Cell<bool>,
    /// What `crate::barriers` keeps of the list's draws and barrier calls
    /// (`crate::barriers::Marks`).
    #[cfg(feature = "diagnostics")]
    barrier_marks: RefCell<crate::barriers::Marks>,
}

/// An allocator and a closed list of their own (the card copies' lists,
/// [`Host::own_pair`]).
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// The places in [`HostList::leases`].
const LEASE_LIST: usize = 0;
const LEASE_BEHIND: usize = 1;

/// What a title list submitted holds beside its host list
/// (`crate::list`'s `taking`).
#[derive(Clone, Copy, Default)]
pub(crate) struct Repeat {
    /// The title recorded a wait for earlier work (pipeline sync 0x420)
    /// into it: the title's setup lists, run before a list that reuses a
    /// transient page another queue, or this one earlier in the frame,
    /// released. Its submission goes behind everything submitted before it
    /// on both host queues.
    pub(crate) syncs: bool,
    /// It is submitted again with no reset since its last submission: its
    /// host list is one given back, which is not run, and the wait is
    /// recorded anew.
    pub(crate) again: bool,
    /// And its first submission did work besides its syncs, which is not
    /// run again.
    pub(crate) worked: bool,
}

#[derive(Clone, Copy)]
struct AliasRead {
    // Arc identities held by the list's Named entries, in source, destination order.
    pair: [usize; 2],
    revisions: [u64; 2],
    // CPU mapping in this recording's scratch, kept through its execution.
    predicate: Option<usize>,
}

/// Decide in execution order, before the detached batch is published. Each
/// scratch word belongs to exactly one recording and defaults to execute.
///
/// # Safety
/// The caller owns these closed, fresh recordings exclusively until
/// submission, and retires or resets them after the fence before further use.
/// `recordings` is the number of distinct detached lists in `runs`.
pub(crate) unsafe fn coalesce_alias_reads(runs: &[&HostList], recordings: usize) -> usize {
    // Detach includes every recording at least once. A repeated recording has
    // one predicate for multiple executions, so leave the whole batch alone.
    if runs.len() != recordings || runs.len() < 2 {
        return 0;
    }
    let mut previous = None;
    let mut skipped = 0;
    for list in runs {
        let clean = list.clean_alias();
        if let Some(read) = clean && previous == Some(read.pair) {
            // SAFETY: the list still owns this aligned scratch allocation.
            unsafe { (read.predicate.unwrap() as *mut u64).write(0) };
            skipped += 1;
        }
        previous = clean.map(|r| r.pair);
    }
    skipped
}

/// What a list does with a title texture ([`HostList::named`]).
struct Named {
    /// Held until the list is reset.
    _copy: std::sync::Arc<crate::resource::HostTexture>,
    /// The list's last use of it ([`HostList::uses`]): the legacy state
    /// of a use that writes it, [`TEXTURE_READ`] for any that reads it, 0
    /// with none yet; and the states of the uses since that last changed,
    /// together.
    last: u32,
    seen: u32,
    /// A command of the list writes it, or a barrier of the title's in the
    /// list takes it to a layout the title writes it in.
    write: bool,
    reset_first: bool,
    // Used by format aliases. Reads never erase evidence of a write.
    revision: u64,
    alias: Option<Box<AliasRead>>,
}

impl Named {
    fn of(copy: &std::sync::Arc<crate::resource::HostTexture>) -> Named {
        Named { _copy: copy.clone(), last: 0, seen: 0, write: false, reset_first: false, revision: 0, alias: None }
    }
}

/// The host states in which a texture is written (target, unordered
/// access, depth write, stream out, copy and resolve destination, video
/// writes, ray-tracing structure): a list whose uses of a texture have
/// none of them only reads it.
const WRITE_STATES: u32 = 0x4 | 0x8 | 0x10 | 0x100 | 0x400 | 0x1000 | 0x2_0000 | 0x8_0000 | 0x40_0000 | 0x80_0000;

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
pub(crate) const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
pub(crate) const PLANE_STEPS: &str = r#"
Texture2DArray<uint> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
pub(crate) const PLANE_FLOATS: &str = r#"
Texture2DArray<float> twin : register(t0);
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Views of twins the pass reads, in a heap of ours used as a ring.
/// shortcut: a view must last until its list has run; with a pass for
/// each command that writes a twin of a depth plane (a handful a frame)
/// the ring is far from coming round.
const PLANE_VIEWS: u32 = 256;

/// What the pass draws with: the heap of its views of twins, and per kind
/// of twin (16-bit steps or floats) and depth format the root signature
/// and pipeline, made when first needed (`None`: the host refused).
struct PlanePass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

fn plane_pass() -> Option<&'static PlanePass> {
    static PASS: OnceLock<Option<PlanePass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let host = host()?;
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: plain heap creation and queries.
        unsafe {
            let views: ID3D12DescriptorHeap = host
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: PLANE_VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            Some(PlanePass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: host.device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                made: Mutex::default(),
            })
        }
    })
    .as_ref()
}

/// Compiles function `entry` of `source` for `target` with the system's
/// compiler, as the indirect-argument clamp is (`crate::indirect`).
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            windows::core::s!("delphinium"),
            None,
            None,
            entry,
            target,
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe {
                std::slice::from_raw_parts(
                    errors.GetBufferPointer().cast::<u8>(),
                    errors.GetBufferSize(),
                )
            };
            tracing::warn!("shaders of ours: one did not compile: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes.
    let bytes = unsafe {
        std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize())
    };
    Ok(bytes.to_vec())
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "depth planes: no pipeline to draw one from its twin; such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let vs = compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: `range` lives through serialization inside
        // `root_signature_from_params`; the PSO points at live data.
        unsafe {
            let range = D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: 1,
                BaseShaderRegister: 0,
                RegisterSpace: 0,
                OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
            };
            let param = D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 1,
                        pDescriptorRanges: &range,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            };
            let root = root_signature_from_params(device, &[param])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Records into `list` the pass that draws `plane`, the twin of the depth
/// plane of `depth`, into that plane: `depth` in the depth-write state,
/// `plane` readable by pixel shaders. The pass sets the list's descriptor
/// heap, graphics root signature, pipeline, depth target, viewport,
/// scissor and topology and puts none of them back: the list records
/// nothing of the title's after it, or has the title's state set again
/// (`HostList::pass_state_left`).
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
) {
    let (Some(host), Some(pass)) = (host(), plane_pass()) else {
        return;
    };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = pass.pipeline(steps, format) else {
        return;
    };
    let slices = u32::from(of.DepthOrArraySize);
    let mips = u32::from(of.MipLevels);
    if slices == 0 || mips == 0 {
        return;
    }
    // Bind invariant descriptor heap, root signature, PSO and topology once
    // before the (slice, mip) loop instead of re-binding on every subresource.
    // SAFETY: an open list; the pass's heap, root signature and pipeline live
    // for the process.
    unsafe {
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&root);
        list.SetPipelineState(&pipeline);
        list.IASetPrimitiveTopology(
            windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
        );
    }
    for slice in 0..slices {
        for mip in 0..mips {
            let slot = pass.next.fetch_add(1, Ordering::Relaxed) % PLANE_VIEWS;
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT(if steps { 57 } else { 41 }),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: mip,
                        MipLevels: 1,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: pass.cpu + (slot * pass.step) as usize,
            };
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: pass.gpu + u64::from(slot * pass.step),
            };
            // SAFETY: an open list; a slot of our heap; live resources and
            // objects (the pass's own live as long as the process).
            unsafe {
                host.device
                    .CreateShaderResourceView(plane, Some(&view), cpu);
                crate::shows::wrote(cpu, Some(plane), "as a pass's view of a plane");
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of the subresources `sub` (a barrier's
/// range) of depth texture `depth` into its colour twin (`colour`) or of
/// the twin's into the depth texture, each side where a copy may read or
/// write it: textures of one size in one format family, which the host
/// copies as they are; or, for the twin of a stencil plane, that plane
/// alone and whole, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &crate::resource::HostTexture,
    twin: &crate::resource::Twin,
    sub: [u32; 6],
    colour: bool,
) {
    let whole = sub == crate::barriers::WHOLE;
    let [mips, slices, _] = depth.shape();
    let depth = &depth.texture;
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    use crate::texture::subresource;
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures of one shape.
        unsafe {
            if whole {
                list.CopyResource(to, from);
            } else if sub[1] == 0 {
                list.CopyTextureRegion(&subresource(to, sub[0]), 0, 0, 0, &subresource(from, sub[0]), None);
            } else {
                for slice in sub[2]..(sub[2] + sub[3]).min(slices) {
                    for mip in sub[0]..(sub[0] + sub[1]).min(mips) {
                        let index = mip + slice * mips;
                        list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &subresource(from, index), None);
                    }
                }
            }
        }
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let rows = &twin.through_rows;
    let planes = rows.len() as u32;
    if planes == 0 {
        return;
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    crate::texture::copy_through(list, through, from, to, [first_from, first_to], rows.iter().map(|row| (row, row)));
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The indirect budget the lists spent since the last frame line (a run
/// late, as [`MESH_GROUPS`]): the most one list's run spent, and the runs
/// that spent all of it (their later records ran empty).
static BUDGET_SPENT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the clamp noted about the records it bounded (budget words 5 and
/// 6, taken as [`MESH_GROUPS`] is): those whose counts it changed, and
/// all.
static CLAMP_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];



pub(crate) fn names_on() -> bool {
    crate::pix::capturing()
}

/// Names a host object for such a report ([`names_on`]).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    if names_on()
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of upload memory for lists' scratch data: the buffer, its
/// mapping and its host GPU address.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    /// In a GPU upload heap ([`SCRATCH_ON_CARD`]): the card may copy into it
    /// ([`fill_late`]); an upload heap's buffer may only be read.
    card: bool,
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Upload chunks handed out front to back: the chunks (each with its
/// bytes), the one in use and the bytes used in it.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
}

// SAFETY: the chunk pointers are persistent mappings of upload buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks(std::mem::take(&mut self.chunks));
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk: most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;

// Lists share their scratch chunks: a list takes a chunk when it first
// needs one, a small one first, and gives all of them back when it is
// reset or dropped, for the next list ([`SPARE`]). A list that kept every
// chunk it ever took (4 MiB each) for as long as it lived, used or not,
// and the host lists of held submissions, which live for one submission,
// each making theirs anew: some 57 upload buffers of 4 MiB made, zeroed
// and freed per frame of gameplay.

/// The lists' scratch memory (what draws read of constant buffer views
/// filled at submission, root views not on a 256-byte line, made
/// rectangles, replay tables) is in the card's memory, mapped for the CPU
/// to write, where the host has such heaps.
///
/// Upload memory is where vkd3d-proton chooses: in the card's memory
/// through the large BAR, within a budget of a sixteenth of the card, as
/// long as nothing was ever made in a GPU upload heap; from the first such
/// buffer on (the walks' page directory, `crate::memory`, or windows with
/// [`crate::shadow`]'s mapped windows) every upload buffer made is in the
/// PC's memory ("UPLOAD_HEAP memory will not use ReBar memory because the
/// game has allocated memory from the GPU_UPLOAD_HEAP in the past",
/// `libs/vkd3d/memory.c`), and every draw's constants are read over the
/// bus. A buffer asked for in a GPU upload heap is in the card's memory
/// whatever was made before. The CPU only writes scratch memory (fills at
/// submission, tables when recording); nothing reads it back.
///
/// Scratch chunks made in the card's memory, and their bytes.
pub(crate) static SCRATCH_ON_CARD: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// A buffer of `size` bytes for scratch memory: in the card's memory
/// ([`SCRATCH_ON_CARD`]) if the host can, else upload memory.
#[track_caller]
fn scratch_buffer(host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8, bool)> {
    if let Some((buffer, data)) = host.card_mapped_buffer(Pool::Bind, size) {
        crate::made::at("card-mapped buffer", size);
        SCRATCH_ON_CARD[0].fetch_add(1, Ordering::Relaxed);
        SCRATCH_ON_CARD[1].fetch_add(size, Ordering::Relaxed);
        return Some((buffer, data, true));
    }
    host.upload_buffer(Pool::Bind, size).map(|(buffer, data)| (buffer, data, false))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        let at = self.kept.iter().rposition(|(_, s)| *s == size)?;
        self.bytes -= size;
        Some(self.kept.remove(at).0)
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Scratch chunks no list holds.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// A scratch chunk of `size` bytes: one kept ([`SPARE`]) or a new one.
fn take_chunk(host: &Host, size: u64) -> Option<Chunk> {
    if let Some(chunk) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).take(size)
    {
        ALIVE[3].fetch_sub(1, Ordering::Relaxed);
        ALIVE[4].fetch_sub(size, Ordering::Relaxed);
        ALIVE[5].fetch_add(1, Ordering::Relaxed);
        return Some(chunk);
    }
    let (buffer, data, card) = scratch_buffer(host, size)?;
    name(&buffer, || "list scratch".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    Some(Chunk {
        buffer,
        data: data as usize,
        gpu,
        card,
    })
}

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            match spare.give(chunk, size, SPARE_MOST) {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

struct CardResultAlloc {
    id: u64,
    start: u32,
    len: u32,
    retired: bool,
}

/// Ring-buffer allocator over the `differs` / `inflight.table` dword space so
/// continuously pipelined `CardPlan`s reuse retired slots without draining the
/// GPU.
struct CardResultRing {
    cap: u32,
    head: u32,
    tail: u32,
    live: u32,
    next_id: u64,
    inflight: std::collections::VecDeque<CardResultAlloc>,
}

impl CardResultRing {
    fn new(cap: u32) -> Self {
        Self {
            cap,
            head: 0,
            tail: 0,
            live: 0,
            next_id: 1,
            inflight: std::collections::VecDeque::new(),
        }
    }

    fn next_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        id
    }

    fn alloc(&mut self, id: u64, len: u32) -> Option<u32> {
        if len == 0 {
            return Some(self.head);
        }
        if len > self.cap {
            return None;
        }
        let start = if self.inflight.is_empty() {
            self.head = len;
            self.tail = 0;
            0
        } else if self.head > self.tail {
            if len <= self.cap - self.head {
                let start = self.head;
                self.head += len;
                start
            } else if len <= self.tail {
                self.head = len;
                0
            } else {
                return None;
            }
        } else if self.head < self.tail {
            if len <= self.tail - self.head {
                let start = self.head;
                self.head += len;
                start
            } else {
                return None;
            }
        } else {
            return None;
        };
        self.live += len;
        self.inflight.push_back(CardResultAlloc { id, start, len, retired: false });
        Some(start)
    }

    fn release(&mut self, id: u64) {
        if id == 0 {
            return;
        }
        for slot in &mut self.inflight {
            if slot.id == id {
                slot.retired = true;
            }
        }
        while self.inflight.front().is_some_and(|s| s.retired) {
            if let Some(slot) = self.inflight.pop_front() {
                self.live = self.live.saturating_sub(slot.len);
            }
        }
        if let Some(front) = self.inflight.front() {
            self.tail = front.start;
        } else {
            self.head = 0;
            self.tail = 0;
        }
    }

    fn is_low(&self) -> bool {
        u64::from(self.live) * 2 > u64::from(self.cap)
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Marks the end of queued DMA reads from guest-owned upload sections.
    upload_fence: ID3D12Fence,
    upload_sequence: u64,
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. Per host queue (`GRAPHICS`, `COMPUTE`).
    check: [Vec<Prelude>; 2],
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
    /// Ring-buffer allocator for `differs` dwords held by plans whose results
    /// have not been retired via [`Host::card_done`] yet.
    results: CardResultRing,
    /// The fetch inside flights, if it was
    /// made.
    inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`CARD_FETCH`]).
struct CardInflight {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params` without relying on
/// HLSL `[RootSignature(...)]`, which Wine's `vkd3d-shader` drops.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there: the author's
/// `ByteAddressBuffer`/`Load4` form and embedded root signature are not
/// taken by Wine's own compiler (vkd3d-shader, `D3DCOMPILER_DLL=`); under Wine
/// Microsoft's is loaded. Whether Wine's takes the shared memory and
/// the group barrier is not checked. A compile failure turns copies in the
/// card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// The bytes of the PC's memory pieces fetched inside flights go to
///: 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight, run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s), not as the author's
/// `ByteAddressBuffer` form with an embedded root signature, which Wine's
/// own compiler does not take.
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

// Cumulative payload submitted, so reports include startup and sparse transfers.
static DIRECT_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static STAGED_SHADOW_BYTES: AtomicU64 = AtomicU64::new(0);
static HEAP_UPLOAD_BYTES: AtomicU64 = AtomicU64::new(0);
static SNAPSHOT_QUEUE_BYTES: AtomicU64 = AtomicU64::new(0);

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// Host queue (`crate::queues::GRAPHICS` or `COMPUTE`) whose `check` pool
    /// owns any compare list in `lists`.
    queue: usize,
    /// For queued submissions, the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    ///: every compared range has its [`CARD_FETCH`].
    inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    inflight_landed: u32,
    /// Allocation ID in [`CardWork::results`] released by [`Host::card_done`].
    result_id: u64,
}

/// What made a copy or fill step (`Step::Copy`, `Step::Fill`), for the
/// steps' counts (`crate::safecopy::steps_line`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum StepFrom {
    /// The title's buffer-region copy (`list.rs`, `copy_buffer_region`).
    CopyRegion,
    /// The title's copy of a whole buffer (`list.rs`, `copy_resource`).
    CopyResource,
    /// A constant buffer view in a descriptor table (`draw.rs`).
    FillTable,
    /// A root constant buffer view not on 256 bytes (`draw.rs`,
    /// `root_view`).
    FillRoot,
    /// A block the list handed out to the title (`draw.rs`,
    /// `upload_view`).
    FillUpload,
    /// A texture copy's source footprint in a buffer (`list.rs`).
    FillFootprint,
    /// A geometry's 3x4 transform for a structure build (`rt.rs`, `place_transforms`).
    FillTransform,
}

impl StepFrom {
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 7;
    #[cfg(feature = "diagnostics")]
    pub(crate) const ALL: [StepFrom; Self::N] =
        [Self::CopyRegion, Self::CopyResource, Self::FillTable, Self::FillRoot, Self::FillUpload, Self::FillFootprint, Self::FillTransform];

    #[cfg(feature = "diagnostics")]
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::CopyRegion => "title buffer-region copies",
            Self::CopyResource => "title whole-buffer copies",
            Self::FillTable => "fills for table constant views",
            Self::FillRoot => "fills for root constant views not on 256 bytes",
            Self::FillUpload => "fills of upload blocks",
            Self::FillFootprint => "fills of texture copy footprints",
            Self::FillTransform => "fills of structure builds' transforms",
        }
    }
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes, what made
    /// it): the title's buffer copies, which later refreshes must see.
    Copy(usize, usize, usize, StepFrom),
    /// A copy of title memory into the list's own upload memory
    /// (destination, source, bytes, what made it).
    Fill(usize, usize, usize, StepFrom),
    /// Brings a range (address, bytes) of a buffer's host copy up to date:
    /// once per submission, whichever lists ask, until a `Copy` or `Run`
    /// intervenes.
    Refresh(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Work that may write title memory.
    Run(Box<dyn Fn() + Send>),
    /// Work that writes host memory only.
    Host(Box<dyn Fn() + Send>),
    /// Work that writes host memory only, reading title memory `(address, bytes)`.
    HostRead(usize, usize, Box<dyn Fn() + Send>),
    /// Shaders write a range (address, bytes) of a buffer's host copy.
    GpuWrite(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
    /// Brings exactly a range (address, bytes) of a buffer's host copy up
    /// to date, copied whole from title memory with nothing asked of the
    /// guards: a root view read by the engine's size (`crate::rootsize`).
    /// The checks of submissions sent ahead take it as a read of
    /// title memory, as they take a `Refresh`; it is never done on the card
    /// behind the flights ([`plan_card_order`]).
    Exact(std::sync::Arc<crate::shadow::Shadow>, usize, usize),
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    /// Destination, source, bytes.
    copies: Vec<Step>,
    /// Length of the initial sequence of exact CopyDest refresh/write pairs.
    /// An intervening read, shader write or CPU step ends this sequence.
    full_overwrite_steps: usize,
    uploads: Vec<ID3D12Resource>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    /// The objects of `kept`, by interface pointer: each is kept once
    /// however often the list's commands name it.
    kept_ids: FastSet<usize>,
    /// Host copies whose card buffer is the layer's that the list's commands
    /// read or write, each once, by pointer ([`HostList::hold_copy`]).
    copies_held: FastMap<usize, std::sync::Arc<crate::shadow::Shadow>>,
    heap_copies: Option<std::sync::Arc<HeapCopies>>,
    /// What else the list's commands need alive until it has run: a DLSS
    /// feature it evaluated (`crate::dlss`).
    held: Vec<Box<dyn std::any::Any + Send>>,
    /// Buffer ranges refreshed since the last title copy (host copy,
    /// address, bytes): refreshing them again would find the same bytes.
    refreshed: FastSet<(usize, usize, usize)>,
    /// Buffer ranges already declared shader-written since the last copy or
    /// refresh on that copy (host copy, address, bytes).
    gpu_writes: FastSet<(usize, usize, usize)>,
    /// Textures the list has used ([`HostList::first_use`]).
    textures: FastSet<usize>,
    /// Bottom-of-pipe writes, done once the list has run: address, what,
    /// bytes.
    writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(ID3D12Resource, usize, [usize; 3])>,
    /// For `crate::copyback`: the textures the list moved into a write
    /// state, by resource, with their host copies.
    wrote: FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>,
    /// For `crate::copyback`: the copies into textures' readback buffers
    /// recorded behind the list's submission, counted once it has run.
    texture_backs: Vec<crate::copyback::Back>,
    /// For `crate::copyback`: the ranges of readback objects the list
    /// declared written, grouped by the copy for each generation.
    readbacks: Vec<crate::copyback::readbacks::Writes>,
    /// For `crate::copyback`: the copies of readback objects recorded
    /// behind the list's submission, landed once it has run.
    readback_backs: Vec<crate::copyback::readbacks::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    budget_zeroed: bool,
    /// The bytes of the indirect scratch buffer the clamps of this
    /// recording wrote, from its start ([`HostList::indirect_slot`]).
    indirect_used: u64,
    /// Buffer objects (`crate::bufobj`) the list used while a write lock
    /// on them was open, each once: their bytes go up at its submission.
    open_uses: Vec<std::sync::Arc<crate::bufobj::Object>>,
    /// Fills of table constant views done at the list's close instead of
    /// as steps (`crate::fillclose`).
    at_close: crate::fillclose::AtClose,
    /// The list ends at a bottom-of-pipe value write that a queue may wait
    /// for (`crate::list`'s cut at such a write): its submission signals
    /// the host queue's fence right behind it ([`Host::submit`]).
    ends_at_write: bool,
}

impl Deferred {
    fn refresh(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        if !self.refreshed.insert((ptr, address, len)) {
            return false;
        }
        if !self.gpu_writes.is_empty() {
            self.gpu_writes.retain(|&(p, _, _)| p != ptr);
        }
        self.copies.push(Step::Refresh(shadow.clone(), address, len));
        true
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    #[inline]
    fn note_open_use(&mut self, list: &HostList, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        if self.open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object)) {
            return false;
        }
        self.open_uses.push(object.clone());
        list.has_open_uses.set(true);
        true
    }

    #[inline]
    fn hold_copy_slot(&mut self, copy: usize, shadow: impl FnOnce() -> std::sync::Arc<crate::shadow::Shadow>) -> bool {
        if self.heap_copies.as_ref().is_some_and(|h| h.contains_key(&copy)) {
            return false;
        }
        if let std::collections::hash_map::Entry::Vacant(slot) = self.copies_held.entry(copy) {
            slot.insert(shadow());
            true
        } else {
            false
        }
    }
}

/// One entry per GPU-resident copy in a bindless heap and the number of slots using it.
pub(crate) type HeapCopies = FastMap<usize, (std::sync::Arc<crate::shadow::Shadow>, u32)>;

impl Deferred {
    /// What dropping it and taking a new one did, keeping the containers'
    /// capacity ([`Reuse`]): the counts of [`Drop`] first, then each field
    /// in the order of its declaration, the order they were dropped in.
    fn clear(&mut self) {
        let Deferred {
            copies,
            full_overwrite_steps,
            uploads,
            upload_bytes,
            kept,
            kept_ids,
            copies_held,
            heap_copies,
            held,
            refreshed,
            gpu_writes,
            textures,
            writes,
            backs,
            wrote,
            texture_backs,
            readbacks,
            readback_backs,
            budget_zeroed,
            indirect_used,
            open_uses,
            at_close,
            ends_at_write,
        } = self;
        ALIVE[6].fetch_sub(uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(*upload_bytes, Ordering::Relaxed);
        copies.reuse();
        *full_overwrite_steps = 0;
        uploads.reuse();
        *upload_bytes = 0;
        kept.reuse();
        kept_ids.reuse();
        copies_held.reuse();
        *heap_copies = None;
        held.reuse();
        refreshed.reuse();
        gpu_writes.reuse();
        textures.reuse();
        writes.reuse();
        backs.reuse();
        wrote.reuse();
        texture_backs.reuse();
        readbacks.reuse();
        readback_backs.reuse();
        *budget_zeroed = false;
        *indirect_used = 0;
        open_uses.reuse();
        at_close.reuse();
        *ends_at_write = false;
    }
}

/// The most bytes of capacity one container of a list's ([`Deferred`],
/// `crate::draw::State`) keeps across the list's reset; one that grew
/// past it is let go and starts empty, as every one did before. A list's
/// reset dropped every container, and each recording grew them again
/// (a run's profile: heap allocation 6% of the recording threads'
/// samples, with the vectors' and maps' growth among it). The bound keeps
/// one large recording from holding its memory for the run on a host list
/// that later records little (host lists move between the title's lists
/// through `crate::list`'s idle ones; rtoff1 had 887 alive), and bounds
/// what clearing a map costs (it walks the map's whole capacity). Not
/// measured: how large lists' containers grow.
pub(crate) const KEEP_BYTES: usize = 256 << 10;

/// The per-list maps' and sets' hasher: their keys are pointers,
/// addresses and small numbers the layer makes, each mixed once
/// (`crate::descriptor::stage::KeyHasher`) in place of SipHash.
pub(crate) type FastHash = std::hash::BuildHasherDefault<crate::descriptor::stage::KeyHasher>;
pub(crate) type FastMap<K, V> = std::collections::HashMap<K, V, FastHash>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, FastHash>;

/// Emptied for the next use, with its capacity kept up to [`KEEP_BYTES`].
/// The elements are dropped in the same order either way.
pub(crate) trait Reuse {
    fn reuse(&mut self);
}

impl<T> Reuse for Vec<T> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<T>()) > KEEP_BYTES {
            *self = Vec::new();
        } else {
            self.clear();
        }
    }
}

impl<K, V, S: Default> Reuse for std::collections::HashMap<K, V, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<(K, V)>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl<K, S: Default> Reuse for std::collections::HashSet<K, S> {
    fn reuse(&mut self) {
        if self.capacity().saturating_mul(std::mem::size_of::<K>()) > KEEP_BYTES {
            *self = Self::default();
        } else {
            self.clear();
        }
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Told when something joins [`LINE`], for the thread that lands flights
///; [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed: who waits for that looks
/// again, and the lander ([`lander`]) takes their lists.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// For queued submissions, the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<(u64, Option<FetchMark>)> = Mutex::new((0, None));

/// The relay's last fetch of card copies' pieces on the graphics queue
/// ([`Host::relay_card_back`]): its fence, the value signalled behind it,
/// and the value the compute queue was last told to wait for
/// ([`Host::behind_fetch`]). Stored inside [`QUEUE_ORDER`].
struct FetchMark {
    fence: ID3D12Fence,
    value: u64,
    told: u64,
}
// SAFETY: a D3D12 fence (free-threaded).
unsafe impl Send for FetchMark {}

/// Since the last frame-rate line, of the thread that lands flights
///: landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Since the last frame-rate line, for in-flight readback: pieces merged
/// from the slots their flights fetched them to, their bytes, landings that
/// went the old way because a plan's pieces overflowed the slots, and
/// landings that fetched the old way (for any reason, overflow too).
static INFLIGHT_STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The landed mark of [`CARD_FETCH`]'s tickets after ticket `k` landed: one
/// past `k` if that is ahead of `landed`, in wrapping order (tickets in the
/// air are always within 2^31 of the mark), else `landed`.
pub(crate) fn inflight_raise(landed: u32, k: u32) -> u32 {
    let next = k.wrapping_add(1);
    if (next.wrapping_sub(landed) as i32) > 0 { next } else { landed }
}

/// After a landing merged (either way): the tickets these plans' fetches took
/// are landed, and their slots may be written over. When `precomputed` is
/// `Some(raised)` (already scanned by `relay_card_inflight`), commits directly
/// without rescanning the readback table.
fn inflight_tickets_landed(plans: &[&CardPlan], precomputed: Option<u32>) {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let Some(work) = work.as_mut() else {
        return;
    };
    let dwords = (work.differs.2 / 4) as usize;
    let Some(inflight) = work.inflight.as_mut() else {
        return;
    };
    if let Some(landed) = precomputed {
        inflight.landed = landed;
    } else {
        // SAFETY: the mapping of the tickets; these plans' fetches have run.
        let table = unsafe { std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords) };
        for plan in plans.iter().filter(|p| p.inflight) {
            for r in plan.ranges.iter().filter(|r| r.compared) {
                for p in 0..r.span.pieces {
                    if let Some(&k) = table.get((r.at + p) as usize)
                        && k != INFLIGHT_NONE
                    {
                        inflight.landed = inflight_raise(inflight.landed, k);
                    }
                }
            }
        }
    }
    if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
        inflight.brought.retain(|b| b.3 > last);
    }
}

/// Of the line's things in order (a flight: its host queue and the value
/// signalled on that queue's fence behind it; a write or a signal behind a
/// flight: `None`): how many, from the front, can be landed when the card
/// has reached `completed` on each queue's fence: everything ahead of the
/// first flight it has not run. A later flight never lands before an
/// earlier one, whichever queue each ran on, and what follows a flight (its
/// bottom-of-pipe writes, signals) never before the flight.
fn landable(line: &[Option<(usize, u64)>], completed: [u64; 2]) -> usize {
    line.iter().position(|f| f.is_some_and(|(q, f)| f > completed[q])).unwrap_or(line.len())
}

/// For one plan of copies in the card's memory, with queued submissions: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range: all of them
/// flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> std::collections::HashSet<(usize, u32)> {
    flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect()
}

/// The most host lists in the air before the submitting thread waits for
/// fewer (128 stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, in three runs;
/// 32 settled the flights three times a
/// frame in one run and 64 still 1.3-1.7 times in another, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before.
const LATE_MOST: usize = 256;

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// Per host copy, ranges (address, end) a submission's card copies wrote
/// from another host copy ([`refresh_late`]), and that copy: kept closed
/// to the copy's refreshes until the submission lands, with nothing put
/// back into title memory from them (the other copy's own flight puts the
/// same bytes there). Until then they count as that other copy's writes
/// in the air.
type Closed = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>, std::sync::Arc<crate::shadow::Shadow>);

/// What flights' [`Closed`] ranges add to the line: (address, end) and
/// (owner, address, end), the owner the copy the bytes came from.
fn closed_in_line(closed: &[Closed]) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
    closed
        .iter()
        .flat_map(|(_, ranges, from)| ranges.iter().map(move |&(a, b)| (std::sync::Arc::as_ptr(from) as usize, a, b)))
}

/// Adds ranges not already present, retaining a borrowed slice when no
/// new range is needed. The callback receives each duplicate in input order.
fn merge_release_ranges(
    into: &mut std::borrow::Cow<'_, [(usize, usize)]>,
    ranges: &[(usize, usize)],
    mut duplicate: impl FnMut((usize, usize)),
) {
    for &range in ranges {
        if into.contains(&range) {
            duplicate(range);
        } else {
            into.to_mut().push(range);
        }
    }
}

#[cfg(test)]
mod release_range_tests {
    use super::merge_release_ranges;
    use std::borrow::Cow;

    #[test]
    fn duplicate_ranges_keep_the_borrowed_slice() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (12, 16)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Borrowed(_)));
        assert_eq!(&*merged, &back);
        assert_eq!(duplicates, closed);
    }

    #[test]
    fn new_ranges_clone_only_when_the_merge_is_needed() {
        let back = [(4, 8), (12, 16)];
        let closed = [(4, 8), (20, 24)];
        let mut merged = Cow::Borrowed(&back[..]);
        let mut duplicates = Vec::new();

        merge_release_ranges(&mut merged, &closed, |range| duplicates.push(range));

        assert!(matches!(merged, Cow::Owned(_)));
        assert_eq!(&*merged, &[(4, 8), (12, 16), (20, 24)]);
        assert_eq!(duplicates, [(4, 8)]);
    }
}

#[cfg(test)]
mod nvidia_blackwell_tests {
    use super::is_nvidia_blackwell_description;

    #[test]
    fn is_nvidia_blackwell_description_distinguishes_blackwell_from_ada_and_ampere() {
        for blackwell in [
            "NVIDIA GeForce RTX 5060 Laptop GPU",
            "NVIDIA GeForce RTX 5070 Ti",
            "NVIDIA GeForce RTX 5080",
            "NVIDIA GeForce RTX 5090",
            "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        ] {
            assert!(is_nvidia_blackwell_description(blackwell), "{blackwell}");
        }
        for other in [
            "NVIDIA GeForce RTX 4070 Ti SUPER",
            "NVIDIA GeForce RTX 4060 Ti",
            "NVIDIA GeForce RTX 3070 Ti",
            "Quadro RTX 5000",
            "NVIDIA RTX 5000 Ada Generation",
        ] {
            assert!(!is_nvidia_blackwell_description(other), "{other}");
        }
    }
}

/// A landed flight's declared ranges released: each declared range of a
/// copy once ([`crate::shadow::Shadow::copy_back_done`]), whether its
/// shaders write it (`back`), its card copies do ([`Closed`]), or both.
///
/// Each submission that declares a range counts once in the copy's
/// flights' counts, however it declares it (`writing` or `closing`, any
/// number of times). The landing released `back` and then each `Closed`
/// group: a range in both (a title buffer copy done on the card,
/// [`copy_late`], whose destination is also a piece of a refresh done on
/// the card, [`refresh_late`]) or in two groups was released twice, and
/// with another flight in the air holding it too, that flight's hold went
/// with it: the range open to refreshes (title bytes over what its
/// shaders write), its bytes taken again for a later snapshot, and with
/// nothing else declared the snapshot given back while that flight was
/// still to be compared with it.
///
/// The pages a flight's card copies wrote from another copy ([`Closed`])
/// keep that copy's bytes, and stay noted current, until the title writes
/// them: where the other copy's bytes were not the title's (bytes of it
/// the write watch did not flag, a merge left with title memory not
/// there), nothing takes the title's again.
///
/// With diagnostics, each range that is no longer held though a flight
/// still in the air declared it is said (`crate::shadow::RACE` 0), and
/// ranges that were released twice are counted (1) either way.
fn release(flight: &Flight) {
    // Borrow ranges in the common case; allocate only when ranges from
    // back and closed need to be merged for the same shadow.
    let mut all: Vec<(
        &std::sync::Arc<crate::shadow::Shadow>,
        std::borrow::Cow<'_, [(usize, usize)]>,
    )> = flight
        .back
        .iter()
        .map(|(shadow, ranges)| {
            (shadow, std::borrow::Cow::Borrowed(&ranges[..]))
        })
        .collect();
    for (shadow, ranges, _) in &flight.closed {
        match all.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
            Some((_, list)) => {
                let number = flight.number;
                merge_release_ranges(list, ranges, |range| {
                    crate::shadow::race(1, || {
                        format!("flight {number}: {range:x?} both written and closed, or closed twice")
                    });
                });
            }
            None => all.push((shadow, std::borrow::Cow::Borrowed(&ranges[..]))),
        }
    }
    for (shadow, ranges) in &all {
        shadow.copy_back_done(ranges);
    }
    #[cfg(feature = "diagnostics")]
    {
        let open: Vec<(&std::sync::Arc<crate::shadow::Shadow>, (usize, usize))> = all
            .iter()
            .flat_map(|(shadow, ranges)| ranges.iter().map(move |&range| (*shadow, range)))
            .filter(|(shadow, range)| !shadow.holds(*range))
            .collect();
        if open.is_empty() {
            return;
        }
        let line = line();
        for (shadow, range) in open {
            let held = line.line.iter().find_map(|item| match item {
                Late::Run(f)
                    if f.back.iter().any(|(s, r)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range))
                        || f.closed.iter().any(|(s, r, _)| std::sync::Arc::ptr_eq(s, shadow) && r.contains(&range)) =>
                {
                    Some(f.number)
                }
                _ => None,
            });
            if let Some(later) = held {
                let number = flight.number;
                crate::shadow::race(0, || format!("flight {number} released {range:x?}, which flight {later} in the air declared"));
            }
        }
    }
}

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Copies may outlive this submission's queue fence. Keep their staging
    /// allocations and command allocators until this copy fence also lands.
    copy_done: u64,
    /// Its number among the submissions started.
    number: u64,
    /// The host queue its lists went to (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// Ranges its card copies wrote from other copies ([`Closed`]).
    closed: Vec<Closed>,
    /// Title memory ranges written by its texture read-backs on landing.
    backs: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes: address, what, bytes, and the value of
    /// its host queue's fence signalled behind the list that holds the
    /// write (at most `fence`: a list that ends at a write a queue may wait
    /// for ends a group of the submission's lists, [`Host::submit`]).
    writes: Vec<(usize, crate::queue::Written, usize, u64)>,
    /// What its lists touch, for the other host queue's work sent while
    /// it may run.
    touch: Option<FlightTouch>,
}

/// A submission on the card that has not been waited for: its
/// host lists, taken from the title's (which it may reset meanwhile), and
/// what is to be done once it has run.
struct Flight {
    /// See [`Sent::copy_done`].
    copy_done: u64,
    number: u64,
    /// The host queue its lists run on (`crate::queues`), and the value
    /// signalled on that queue's fence behind them.
    queue: usize,
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    closed: Vec<Closed>,
    backs: Vec<(usize, usize)>,
    /// As [`Sent`]'s.
    touch: Option<FlightTouch>,
}

impl Flight {
    /// What this flight touches, materialized once on first cross-queue query.
    fn touch_ref(&self) -> Option<&Touch> {
        Some(self.touch.as_ref()?.get_or_build(|noted, from| {
            let runs: Vec<&HostList> = self.order.iter().map(|&i| self.lists[i].host()).collect();
            Touch::of(&runs, self.card.as_ref(), noted, from)
        }))
    }
}

/// What a flight's lists touch: materialized eagerly when the other queue has
/// flights in the air, or deferred until a cross-queue check actually inspects it.
enum FlightTouch {
    Ready(Box<Touch>),
    Pending {
        noted: PreludeNotes,
        from: u64,
        built: std::sync::OnceLock<Box<Touch>>,
    },
}

impl FlightTouch {
    fn get_or_build(&self, build: impl FnOnce(&PreludeNotes, u64) -> Box<Touch>) -> &Touch {
        match self {
            FlightTouch::Ready(t) => t,
            FlightTouch::Pending { noted, from, built } => built.get_or_init(|| build(noted, *from)),
        }
    }
}

impl Drop for FlightTouch {
    fn drop(&mut self) {
        let touch = match self {
            FlightTouch::Ready(t) => Some(std::mem::take(t)),
            FlightTouch::Pending { built, .. } => built.take(),
        };
        if let Some(mut t) = touch {
            t.clear_for_pool();
            if let Ok(mut pool) = TOUCH_POOL.try_lock()
                && pool.len() < 16
            {
                pool.push(t);
            }
        }
    }
}

static TOUCH_POOL: Mutex<Vec<Box<Touch>>> = Mutex::new(Vec::new());

/// What a submission's own work beside the title's commands did, for the
/// order between the host queues: the title textures its copies of
/// textures read back (`crate::copyback::behind`) took to a copy layout
/// and back (by host copy), and the host copies its fills on the card
/// read.
#[derive(Default)]
struct PreludeNotes {
    moves: Vec<usize>,
    read: Vec<usize>,
}

/// A texture as a submission uses it ([`Touch`]).
#[derive(Clone, Copy)]
struct TexUse {
    /// A list writes it ([`Named`]'s); else the lists only read it or
    /// state its layout.
    write: bool,
    /// The layer takes it to a copy layout and back behind the lists, for
    /// the copy of a texture read back (`crate::copyback::behind`): the
    /// one layout change that is not the title's.
    bracket: bool,
}

/// What a submission's lists and the layer's work in them touch, as far as
/// the layer tracks it: the textures they name and those the layer takes
/// to a copy layout, the ranges of host copies they bring up to date
/// and those their shaders and card copies write, what the layer's copies
/// on the card read, the copies of memory the GPU owns they name, the
/// copies their compare in the card's memory reads, the copies their fills
/// on the card read. What shaders read through views they pick from a heap
/// by a computed index is not in it.
#[derive(Default)]
struct Touch {
    textures: FastMap<usize, TexUse>,
    /// By host copy (its pointer): title address ranges, sorted and joined.
    reads: FastMap<usize, Vec<(usize, usize)>>,
    writes: FastMap<usize, Vec<(usize, usize)>>,
    /// What the layer's copies on the card read ([`HostList::card_constants`],
    /// the card copies of [`refresh_late`]).
    steps: FastMap<usize, Vec<(usize, usize)>>,
    /// Copies of memory the GPU owns and buffer objects the lists name
    /// (read or written: not told apart).
    held: FastSet<usize>,
    heaps: Vec<std::sync::Arc<HeapCopies>>,
    /// The host copies the compare in the card's memory reads.
    card: FastSet<usize>,
    /// The host copies the fills of [`fill_late`] read in the preludes.
    fills: FastSet<usize>,
    /// Whether the submission reads or writes host ray-tracing structures / positions pool.
    rt_read: bool,
    rt_write: bool,
    /// The value of its host queue's fence signalled last before its
    /// lists: its marks (the signals behind its groups,
    /// [`Host::send_groups`]) and its fence are above it, and no other
    /// signal of that queue lies between them ([`bracketed`]).
    from: u64,
}

impl Touch {
    fn clear_for_pool(&mut self) {
        self.textures.reuse();
        self.reads.reuse();
        self.writes.reuse();
        self.steps.reuse();
        self.held.reuse();
        self.heaps.clear();
        self.card.reuse();
        self.fills.reuse();
        self.rt_read = false;
        self.rt_write = false;
        self.from = 0;
    }

    /// Of the lists `runs` of a submission, with its compare `card` and
    /// what its own work did, `noted`; `from`, its host queue's fence value
    /// signalled last before its lists.
    fn of(runs: &[&HostList], card: Option<&CardPlan>, noted: &PreludeNotes, from: u64) -> Box<Touch> {
        use std::sync::Arc;
        let mut t = TOUCH_POOL.try_lock().ok().and_then(|mut p| p.pop()).unwrap_or_default();
        t.from = from;
        let add = |to: &mut FastMap<usize, Vec<(usize, usize)>>, shadow: usize, from: usize, end: usize| {
            to.entry(shadow).or_default().push((from, end));
        };
        for list in runs {
            {
                let named = list.named.borrow_mut();
                if t.textures.capacity() < t.textures.len() + named.len() {
                    t.textures.reserve(named.len());
                }
                for (&key, n) in named.iter() {
                    t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).write |= n.write;
                }
            }
            {
                let deferred = list.deferred();
                for step in &deferred.copies {
                    match step {
                        Step::Refresh(shadow, address, len) | Step::Exact(shadow, address, len) => {
                            add(&mut t.reads, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        Step::GpuWrite(shadow, address, len) => {
                            add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len)
                        }
                        _ => {}
                    }
                }
                if !deferred.copies_held.is_empty() {
                    t.held.reserve(deferred.copies_held.len());
                    t.held.extend(deferred.copies_held.keys().copied());
                }
                if let Some(heap) = &deferred.heap_copies
                    && !t.heaps.iter().any(|h| Arc::ptr_eq(h, heap))
                {
                    t.heaps.push(heap.clone());
                }
            }
            for (shadow, address, len) in list.card_declared.borrow_mut().iter() {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
            }
            for (shadow, address, len, from) in list.card_closed.borrow_mut().iter() {
                add(&mut t.writes, Arc::as_ptr(shadow) as usize, *address, *address + *len);
                add(&mut t.steps, Arc::as_ptr(from) as usize, *address, *address + *len);
            }
            for &(shadow, from, end) in list.card_reads.borrow_mut().iter() {
                add(&mut t.steps, shadow, from, end);
            }
            t.rt_read |= list.rt_read.get();
            t.rt_write |= list.rt_write.get();
        }
        // The layer's own: a texture taken to a copy layout and back.
        for &key in &noted.moves {
            t.textures.entry(key).or_insert(TexUse { write: false, bracket: false }).bracket = true;
        }
        t.fills.extend(noted.read.iter().copied());
        if let Some(plan) = card {
            t.card.extend(plan.ranges.iter().map(|r| Arc::as_ptr(&r.shadow) as usize));
        }
        for ranges in t.reads.values_mut().chain(t.writes.values_mut()).chain(t.steps.values_mut()) {
            if ranges.len() > 1 {
                *ranges = crate::shadow::joined(std::mem::take(ranges));
            }
        }
        t
    }

    #[cfg(feature = "diagnostics")]
    fn held_keys(&self) -> impl Iterator<Item = &usize> {
        self.held.iter().chain(self.heaps.iter().flat_map(|heap| heap.keys()))
    }

    /// Whether the submission names host copy `shadow` at all.
    fn names(&self, shadow: usize) -> bool {
        self.held.contains(&shadow)
            || self.heaps.iter().any(|heap| heap.contains_key(&shadow))
            || self.reads.contains_key(&shadow)
            || self.writes.contains_key(&shadow)
            || self.steps.contains_key(&shadow)
            || self.card.contains(&shadow)
            || self.fills.contains(&shadow)
    }
}

/// What a submission and a flight of the other host queue the card may
/// still run share ([`meet`]).
#[derive(Default)]
struct Shared {
    /// The submission's work goes behind the flight.
    order: bool,
    /// Of that, a texture one of the two writes by a title command, and a
    /// range of a host copy one writes and the other touches: the pairs the
    /// title's own fences are to order between its queues.
    #[cfg(feature = "diagnostics")]
    textures: bool,
    #[cfg(feature = "diagnostics")]
    ranges: bool,
    /// Both name a copy of memory the GPU owns or a buffer object (reads
    /// and writes not told apart).
    #[cfg(feature = "diagnostics")]
    held: bool,
}

/// Whether submission `a` must go behind flight `b` of the other host
/// queue, by what both touch as the layer tracks it (the rule is the same
/// either way round):
/// - a texture both name, one of the two writing it, or taking it to a
///   copy layout and back for a copy back (a layout change of the layer's
///   own on one queue may not meet a use on the other). A layout change a
///   barrier of the title's states is no reason: it stands on the host
///   where it stands on the console, and the title orders it against its
///   other queue's uses by its fences as it does there;
/// - a range of a host copy one writes and the other reads or writes;
/// - a host copy one writes that the other's layer copies on the card,
///   compare in the card's memory or fills on the card read;
/// - a fill of one over a copy the other's compare reads;
/// - two compares in the card's memory, whatever copies they read: the
///   fetch behind a compare takes its tickets on the card in the order the
///   lists run, and the landings count on that being the line's order
///   ([`inflight_tickets_landed`]).
///
/// Copies of memory the GPU owns and buffer objects both name are not a
/// reason: in a list the layer neither copies into them nor moves them
/// (its sends to them go ahead of a submission's lists, ordered by
/// [`Host::graphics_send`] and the compute queue's wait for the sends), so
/// what both do there is the title's commands, ordered by its fences as on
/// the console. They are counted.
fn meet(a: &Touch, b: &Touch) -> Shared {
    let mut s = Shared::default();
    if (!a.card.is_empty() && !b.card.is_empty())
        || (a.rt_write && (b.rt_read || b.rt_write))
        || (b.rt_write && (a.rt_read || a.rt_write))
    {
        s.order = true;
        #[cfg(not(feature = "diagnostics"))]
        return s;
    }
    let (small, large) = if a.textures.len() <= b.textures.len() { (&a.textures, &b.textures) } else { (&b.textures, &a.textures) };
    for (k, u) in small {
        let Some(v) = large.get(k) else { continue };
        if u.write || v.write {
            s.order = true;
            #[cfg(feature = "diagnostics")]
            {
                s.textures = true;
            }
            #[cfg(not(feature = "diagnostics"))]
            return s;
        } else if u.bracket || v.bracket {
            s.order = true;
            #[cfg(not(feature = "diagnostics"))]
            return s;
        }
    }
    for (x, y) in [(a, b), (b, a)] {
        for (k, w) in &x.writes {
            if y.reads.get(k).is_some_and(|r| ranges_meet(r, w)) || y.writes.get(k).is_some_and(|r| ranges_meet(r, w)) {
                s.order = true;
                #[cfg(feature = "diagnostics")]
                {
                    s.ranges = true;
                }
                #[cfg(not(feature = "diagnostics"))]
                return s;
            }
            if y.steps.get(k).is_some_and(|r| ranges_meet(r, w)) || y.card.contains(k) || y.fills.contains(k) {
                s.order = true;
                #[cfg(not(feature = "diagnostics"))]
                return s;
            }
        }
        if x.fills.iter().any(|k| y.card.contains(k)) {
            s.order = true;
            #[cfg(not(feature = "diagnostics"))]
            return s;
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        s.held = a.held_keys().any(|k| b.names(*k)) || b.held_keys().any(|k| a.names(*k));
    }
    s
}

/// The textures of submission `t` that the layer takes to a copy layout
/// and back for a copy back and that its lists do not write, which a
/// flight of the other host queue may read through a view picked from a
/// heap (which no [`Touch`] holds): each asks the wait for every flight of
/// the other queue. A texture the submission writes by the title's
/// commands is not asked about: the title orders its writes against every
/// read on its other queues by its fences. Nor is a layout change a
/// barrier of the title's states ([`meet`]). `newest` is the newest flight
/// of the other queue the submission is not behind yet: one that names the
/// texture is behind every flight before it on its queue, and [`meet`]
/// puts the submission behind it.
fn untold(t: &Touch, newest: &Touch) -> u32 {
    t.textures.iter().filter(|(k, u)| u.bracket && !u.write && !newest.textures.contains_key(*k)).count() as u32
}

/// The other way round from [`untold`]: the textures flight `f` of the
/// other host queue takes to a copy layout and back for a copy back that
/// submission `t`, sent after it, does not name, which `t`'s lists may
/// reach through a view picked from a heap: each asks the wait for all of
/// `f`. The copy back follows `f`'s last list, behind every mark of `f`'s
/// (the signals behind its groups, [`Host::send_groups`]), so a value wait
/// of the title's met at a mark of `f`'s puts `t` behind `f`'s lists up to
/// it and not behind the copy back. A texture `f` writes by the title's
/// commands is asked about only where the title's waits put `t` behind a
/// mark of `f`'s (`floor`, the fence value of `f`'s queue they put it
/// behind, [`Host::title_ordered`], above `f`'s `from`): the title orders a
/// use of it on its other queues behind the write by its fences, and a use
/// behind none of `f` would meet the write on the console. One `f` does
/// not write (a first copy into a buffer just asked for) is asked about
/// whatever the title's waits. A texture `t` names is [`meet`]'s.
fn bracketed(t: &Touch, f: &Touch, floor: u64) -> u32 {
    let into = floor > f.from;
    f.textures.iter().filter(|(k, u)| u.bracket && (into || !u.write) && !t.textures.contains_key(*k)).count() as u32
}

/// [`Host::graphics_lists`] and [`Host::compute_lists`]: submission `t` to
/// host queue `queue` against `flights` of the other queue, those above
/// the title's order (oldest first; `waited`: the other queue's fence value
/// `queue` was told to wait for so far; `floor`: the one the title's waits
/// put `t` behind, [`Host::title_ordered`]). The newest flight it shares
/// something with ([`meet`]; 0: none), and where [`untold`] found textures
/// the newest flight does not name or [`bracketed`] textures of a flight
/// `queue` is not behind yet, the newest such flight with what each found.
/// The pairs the title's waits leave unordered are counted.
fn across(
    queue: usize,
    t: &Touch,
    flights: &[(u64, Option<&Touch>)],
    waited: u64,
    floor: u64,
) -> (u64, Option<(u64, [u32; 2])>) {
    let mut shared = 0;
    #[cfg(feature = "diagnostics")]
    let mut pairs = [0u64; 3];
    let (mut latest, mut found) = (0, [0u32; 2]);
    if let Some(&(fence, Some(newest))) = flights.last()
        && fence > waited
    {
        let n = untold(t, newest);
        if n > 0 {
            latest = fence;
            found[0] = n;
        }
    }
    for &(fence, other) in flights.iter().rev() {
        let Some(other) = other else {
            if shared == 0 {
                shared = fence;
            }
            #[cfg(not(feature = "diagnostics"))]
            if latest > 0 || fence <= waited {
                break;
            }
            continue;
        };
        #[cfg(feature = "diagnostics")]
        {
            let s = meet(t, other);
            if s.order && shared == 0 {
                shared = fence;
            }
            for (n, on) in pairs.iter_mut().zip([s.textures, s.ranges, s.held]) {
                *n += u64::from(on);
            }
            if fence > waited {
                let n = bracketed(t, other, floor);
                if n > 0 {
                    if latest == 0 {
                        latest = fence;
                    }
                    found[1] += n;
                }
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        {
            if shared == 0 && meet(t, other).order {
                shared = fence;
            }
            if latest == 0 && fence > waited {
                let n = bracketed(t, other, floor);
                if n > 0 {
                    latest = fence;
                    found[1] = n;
                }
            }
            if shared > 0 && (latest > 0 || fence <= waited) {
                break;
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::queues::unordered(queue, pairs);
    #[cfg(not(feature = "diagnostics"))]
    let _ = queue;
    (shared, (latest > 0).then_some((latest, found)))
}

/// Whether `ranges` (sorted and joined, of one host copy) meet any of
/// `other`'s.
fn ranges_meet(ranges: &[(usize, usize)], other: &[(usize, usize)]) -> bool {
    other.iter().any(|&(from, to)| touches(ranges, from, to))
}

/// One thing in the line of what waits for the card, in order. (A few
/// dozen in the line at most: the flights' size is not worth a box.)
#[allow(clippy::large_enum_variant)]
enum Late {
    Run(Flight),
    /// A bottom-of-pipe write of the flight before it: address, what,
    /// bytes, and the value of the flight's host queue fence from which the
    /// card has run everything before the write ([`Sent`]'s `writes`).
    Write(usize, crate::queue::Written, usize, u64),
    /// A fence signalled behind the flights before it.
    Signal(crate::fence::FenceRef, u64),
}

struct Line {
    line: Vec<Late>,
    /// The title memory the flights' shaders and read-backs may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written` by owner (`Shadow` pointer, or `0` for read-backs), joined
    /// per owner so an aliased `Shadow` refresh sees writes of other copies.
    by_copy: Vec<(usize, usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of landed flights, with when they landed: reset and given
    /// back by the lander ([`lander`]), on no thread a settle or the frame
    /// waits for. Only the relay adds to it, once the card has run them.
    landed: Vec<(std::time::Instant, Vec<crate::list::Detached>, Vec<usize>)>,
    /// With queued submissions: the bottom-of-pipe writes of the flights being
    /// landed (taken out of `line`, not done yet), for [`late_met`].
    in_hand: Vec<(usize, crate::queue::Written, usize)>,
}

// Bottom-of-pipe writes still in flight or being landed (labels, fence
// values: `Late::Write`) do not hold back a submission whose CPU-side
// reads touch them: 18-34 such writes are in the air each frame, and if
// one sits inside a range refreshed every submission (the frame heap,
// say) nearly every submission would wait; where they lie has not been
// looked at in a run.

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

impl Line {
    const fn new() -> Self {
        Self {
            line: Vec::new(),
            written: Vec::new(),
            by_copy: Vec::new(),
            lists: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
        }
    }

    fn push_signal(&mut self, fence: crate::object::This, value: u64) -> bool {
        if self.line.is_empty() && !self.settling {
            return false;
        }
        self.line.push(Late::Signal(crate::fence::FenceRef::retain(fence), value));
        true
    }

    fn push_signal_ref(&mut self, fence: crate::fence::FenceRef, value: u64) -> Result<(), crate::fence::FenceRef> {
        if self.line.is_empty() && !self.settling {
            return Err(fence);
        }
        self.line.push(Late::Signal(fence, value));
        Ok(())
    }
}

enum SubmitItem {
    Run {
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
        queue: usize,
        after: [u64; 2],
    },
    Signal(crate::fence::FenceRef, u64),
}

struct SubmitQueue {
    items: std::collections::VecDeque<SubmitItem>,
    busy: bool,
}

// SAFETY: D3D12 COM objects are free-threaded; `Detached` is already moved
// across threads via `Line` and `lander`.
unsafe impl Send for SubmitQueue {}

static SUBMIT_QUEUE: (Mutex<SubmitQueue>, std::sync::Condvar, std::sync::Condvar) = (
    Mutex::new(SubmitQueue { items: std::collections::VecDeque::new(), busy: false }),
    std::sync::Condvar::new(),
    std::sync::Condvar::new(),
);

fn submit_worker() {
    loop {
        let item = {
            let mut q = SUBMIT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if let Some(item) = q.items.pop_front() {
                    q.busy = true;
                    break item;
                }
                if q.busy {
                    q.busy = false;
                    SUBMIT_QUEUE.2.notify_all();
                }
                q = SUBMIT_QUEUE.1.wait(q).unwrap_or_else(|e| e.into_inner());
            }
        };
        match item {
            SubmitItem::Run { lists, order, queue, after } => {
                if let Some(host) = host() {
                    host.execute_late_now(lists, order, queue, after);
                } else {
                    crate::list::recycle(lists, &order);
                }
            }
            SubmitItem::Signal(fence, value) => {
                let mut line = line();
                match line.push_signal_ref(fence, value) {
                    Ok(()) => {
                        LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
                        drop(line);
                        LINE_MOVED.notify_one();
                        RELAY_MOVED.notify_one();
                    }
                    Err(fence) => {
                        // A waiting queue may have been blocked on this fence;
                        // wake `late_helper` after setting it so it rechecks `WAITING`.
                        line.poke = true;
                        drop(line);
                        settle_late_signal(fence, value);
                        LINE_MOVED.notify_one();
                    }
                }
            }
        }
    }
}

/// Waits until all asynchronous `execute_late` / `late_signal` items have been
/// processed by `delphinium-submit`. Must be called without holding
/// `Host::submitted`.
pub(crate) fn flush_submit_worker() {
    let mut q = SUBMIT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
    while !q.items.is_empty() || q.busy {
        q = SUBMIT_QUEUE.2.wait(q).unwrap_or_else(|e| e.into_inner());
    }
}

fn settle_late_signal(fence: crate::fence::FenceRef, value: u64) {
    crate::fence::set(fence.as_this(), value);
}

static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
const WHY_SYNC: usize = 2;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_RUN: usize = 7;
const WHY_MOST: usize = 8;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..; 3, 9 and 11 unused);
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, another host copy).
static LATE_STATS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// Diagnostics, since the last frame-rate line: the settles for title
/// memory read with the relay: settles, flights in the air
/// when each began, flights still in the air when each ended, microseconds
/// waited, microseconds of the relay's waits for fetches of card copies'
/// pieces that ended meanwhile, settles that left nothing in the air (the
/// card had nothing of ours queued when the submission went on preparing).
/// Then the settles made for the sweep ([`SWEEP_SETTLE_MS`]) and their
/// microseconds. Then, of the settling submissions' steps, those before
/// the first that the flights block (which could be done while waiting),
/// and all of them.
#[cfg(feature = "diagnostics")]
static READ_SETTLES: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Diagnostics, since the last frame-rate line: the first step of a
/// settling submission that the flights block, by kind: a fill of upload
/// memory whose bytes only one host copy's shaders may write (so a copy on
/// the card, behind the flights, would read them as the fill does after
/// the settle), another fill, a title buffer copy, a read of ours, a
/// refresh of a copy over bytes another copy's shaders write, a step of
/// ours that may write title memory; then the bytes that step reads, and
/// the bytes of the declared shader writes it meets.
#[cfg(feature = "diagnostics")]
static READ_FIRST: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// Diagnostics: [`READ_FIRST`] for `step`, the first that the flights
/// block.
#[cfg(feature = "diagnostics")]
fn read_first(step: &Step, written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (kind, from, len) = match step {
        &Step::Fill(_, src, len, _) => {
            let only = crate::shadow::find(src as u64, len as u64).is_some_and(|c| {
                let owner = std::sync::Arc::as_ptr(&c) as usize;
                by_copy.iter().filter(|&&(_, a, b)| a < src + len && src < b).all(|&(o, _, _)| o == owner)
            });
            (if only { 0 } else { 1 }, src, len)
        }
        &Step::Copy(_, src, len, _) => (2, src, len),
        &Step::HostRead(src, len, _) => (3, src, len),
        &Step::Refresh(_, at, len) => (4, at, len),
        &Step::Exact(_, at, len) => (4, at, len),
        _ => (5, 0, 0),
    };
    READ_FIRST[kind].fetch_add(1, Ordering::Relaxed);
    READ_FIRST[6].fetch_add(len as u64, Ordering::Relaxed);
    let met: usize = written.iter().filter(|r| r.0 < from + len && from < r.1).map(|r| r.1 - r.0).sum();
    READ_FIRST[7].fetch_add(met as u64, Ordering::Relaxed);
}

/// Diagnostics: a settle for title memory read under way ([`READ_SETTLES`]).
#[cfg(feature = "diagnostics")]
struct ReadSettle {
    started: std::time::Instant,
    fetching: u64,
}

#[cfg(feature = "diagnostics")]
impl ReadSettle {
    fn flying() -> u64 {
        line().line.iter().filter(|l| matches!(l, Late::Run(_))).count() as u64
    }

    fn begin(runs: &[&HostList]) -> Self {
        READ_SETTLES[1].fetch_add(Self::flying(), Ordering::Relaxed);
        let (written, by_copy) = {
            let line = line();
            (line.written.clone(), line.by_copy.clone())
        };
        let (mut before, mut total) = (None, 0u64);
        for list in runs {
            for step in &list.deferred().copies {
                if before.is_none() && blocked_by_steps(&written, &by_copy, std::iter::once(step)).is_some() {
                    before = Some(total);
                    read_first(step, &written, &by_copy);
                }
                total += 1;
            }
        }
        READ_SETTLES[8].fetch_add(before.unwrap_or(total), Ordering::Relaxed);
        READ_SETTLES[9].fetch_add(total, Ordering::Relaxed);
        ReadSettle {
            started: std::time::Instant::now(),
            fetching: RELAY_STATS[3].load(Ordering::Relaxed),
        }
    }

    fn end(self) {
        let left = Self::flying();
        READ_SETTLES[0].fetch_add(1, Ordering::Relaxed);
        READ_SETTLES[2].fetch_add(left, Ordering::Relaxed);
        READ_SETTLES[3].fetch_add(self.started.elapsed().as_micros() as u64, Ordering::Relaxed);
        READ_SETTLES[4].fetch_add(RELAY_STATS[3].load(Ordering::Relaxed).saturating_sub(self.fetching), Ordering::Relaxed);
        READ_SETTLES[5].fetch_add(u64::from(left == 0), Ordering::Relaxed);
    }
}

/// With the present sent ahead: at least this many
/// milliseconds between the settles made so that the sweep finds nothing
/// in the air. Each settles every flight, with the card's work and the
/// copy-back still to wait for: one run (3.6 frames a second) made 0.2 a
/// frame, 15 ms a frame of waiting. A longer time keeps idle host objects
/// (copies of windows) that long before they are let go.
const SWEEP_SETTLE_MS: u64 = 5000;

/// What the flights in the air may write ([`Line`]'s `written` and
/// `by_copy`) as they were last changed, written under the line's lock
/// ([`in_air_changed`]): the recording threads ask at every constant view,
/// and do not wait for the line or for each other.
#[allow(clippy::type_complexity)]
static IN_AIR: std::sync::RwLock<(Vec<(usize, usize)>, Vec<(usize, usize, usize)>)> =
    std::sync::RwLock::new((Vec::new(), Vec::new()));

/// The line's `written` and `by_copy` are these now.
static IN_AIR_MIN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);
static IN_AIR_MAX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn in_air_changed(written: &[(usize, usize)], by_copy: &[(usize, usize, usize)]) {
    let (min, max) = match (written.first(), written.last()) {
        (Some(&(a, _)), Some(&(_, b))) => (a, b),
        _ => (usize::MAX, 0),
    };
    let mut now = IN_AIR.write().unwrap_or_else(|e| e.into_inner());
    now.0.clear();
    now.0.extend_from_slice(written);
    now.1.clear();
    now.1.extend_from_slice(by_copy);
    IN_AIR_MIN.store(min, Ordering::Release);
    IN_AIR_MAX.store(max, Ordering::Release);
}

/// Whether title memory `[from, to)` lies in what flights in the air may
/// write (with queued submissions).
pub(crate) fn flights_write(from: usize, to: usize) -> bool {
    let max = IN_AIR_MAX.load(Ordering::Acquire);
    if max == 0 || from >= max || to <= IN_AIR_MIN.load(Ordering::Acquire) {
        return false;
    }
    touches(&IN_AIR.read().unwrap_or_else(|e| e.into_inner()).0, from, to)
}

/// Whether what flights in the air may write of title memory `[from, to)`
/// is all written through the host copy `copy` (its shaders write that
/// copy's buffer; a texture read-back, or another copy over the same bytes,
/// lands in title memory only, so `copy`'s card side would not hold it).
pub(crate) fn flights_write_only(copy: &crate::shadow::Shadow, from: usize, to: usize) -> bool {
    let owner = copy as *const crate::shadow::Shadow as usize;
    let now = IN_AIR.read().unwrap_or_else(|e| e.into_inner());
    now.1
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .all(|&(o, _, _)| o == owner)
}

/// Since the last frame-rate line, with [`fill_late`]: fills done on the
/// card, waits before a list for its fills' flights and their time
/// (microseconds), fills that met a flight's writes when their submission
/// began; the bytes the card copied, and the preludes that did.
static FILL_LATE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Constant views whose bytes are in a buffer on the card
/// (`crate::draw` `table_constants`, `root_view`). Tables' views of what
/// flights write: bound where they are, copied for not lying on 256 bytes,
/// copied for the view's room; the same three of memory the GPU owns; root
/// views of memory the GPU owns not on 256 bytes, copied; of the tables'
/// views not on 256 bytes, those whose title address is on 256 bytes and
/// those inside a piece (`crate::pieces`); of the latter, those filled on
/// the CPU from the piece's system copy (`crate::draw` `piece_constants`;
/// not copied, so in neither count of copies), and those still copied on
/// the card: of a piece a program was declared to write, with no scratch
/// memory; tables' constant views read in place in the fed heap.
#[cfg(feature = "diagnostics")]
static CARD_CONSTANTS: [std::sync::atomic::AtomicU64; 13] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[inline]
pub(crate) fn count_card_constants(_index: usize) {
    #[cfg(feature = "diagnostics")]
    CARD_CONSTANTS[_index].fetch_add(1, Ordering::Relaxed);
}

/// A copy between host copies on the card, ahead of a submission's lists:
/// from `src`'s buffer at `from` into `dst`'s at `to`, `len` bytes. Ahead
/// of all the lists, as the title buffer copies done on the CPU and the
/// refreshes are (their bytes go up before the lists).
struct CardCopy {
    src: std::sync::Arc<crate::shadow::Shadow>,
    from: u64,
    dst: std::sync::Arc<crate::shadow::Shadow>,
    to: u64,
    len: u64,
}

/// What a submission does on the card for a step instead of settling
/// ([`copy_late`], [`refresh_late`]), by the step's address.
enum Planned {
    /// A title buffer copy: from this copy into that one; its source
    /// (address, bytes); and other copies that hold destination bytes the
    /// submission refreshes, with the destination bytes each holds
    /// (address, end), copied into from the source too.
    Copy(
        std::sync::Arc<crate::shadow::Shadow>,
        std::sync::Arc<crate::shadow::Shadow>,
        usize,
        usize,
        Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>,
    ),
    /// A refresh: these ranges (address, end) from these copies after it.
    Refresh(Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)>),
    /// A fill of upload memory ([`fill_late`]): from this copy (at this
    /// offset) into this scratch chunk (at that offset); its list in the
    /// submission and the title bytes it reads (from, to).
    Fill(std::sync::Arc<crate::shadow::Shadow>, ID3D12Resource, u64, u64, usize, usize, usize),
    /// A fill of upload memory ([`fill_late`]) that is done on the CPU as
    /// before, once the flights that write `[from, to)` have landed: they
    /// are waited for before the steps of its list (the list's index in
    /// the submission, from, to), not before the submission's.
    Wait(usize, usize, usize),
}

thread_local! {
    /// The card copies of the submission the thread prepares, sent in a
    /// list of their own right behind the send-up of host copies' changes
    /// and ahead of the submission's lists ([`Host::card_before`]).
    static CARD_COPIES: std::cell::RefCell<Vec<CardCopy>> = const { std::cell::RefCell::new(Vec::new()) };
    /// The submitting thread's plan for the submission it prepares.
    static PLANNED: std::cell::RefCell<FastMap<usize, Planned>> =
        std::cell::RefCell::new(FastMap::default());
}

/// Whether the submission's plan takes `step` to the card.
fn planned(step: &Step) -> bool {
    PLANNED.with(|p| {
        let p = p.borrow();
        !p.is_empty() && p.contains_key(&(step as *const Step as usize))
    })
}

/// Since the last frame-rate line: title buffer copies done on the card
/// ([`copy_late`]), and their bytes; such copies left to the settle;
/// refreshes followed by card copies ([`refresh_late`]), and the bytes;
/// such refreshes left to the settle; steps taken off the plan after the
/// asking ([`recheck_plan`]), and the waits that made (microseconds); card
/// copies of a title buffer copy's bytes into other copies over its
/// destination; refreshes so followed of copies not in the card's memory.
static CARD_ORDER: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// Since the last frame-rate line, [`recheck_plan`]: steps taken off the
/// plan by kind (a title buffer copy, a refresh, a fill) and why their
/// source counted as written under the flights' writes (`Shadow::stale_why`:
/// the memory not write-watched, the asking not covering it, a page of it
/// written since the copy took it), at `kind * 3 + why`.
static RECHECK: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

/// Clones the host copy named by step `step_idx` of `runs[list]`, only when
/// [`plan_card_order`] actually adds a card-planned copy or refresh for it.
fn clone_step_shadow(runs: &[&HostList], list: usize, step_idx: usize) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
    let deferred = runs.get(list)?.deferred();
    match deferred.copies.get(step_idx)? {
        Step::Refresh(shadow, ..) | Step::Exact(shadow, ..) | Step::GpuWrite(shadow, ..) => Some(shadow.clone()),
        _ => None,
    }
}

/// Before a submission sent ahead is checked against the flights: which of
/// its steps the card can do in queue order instead ([`copy_late`],
/// [`refresh_late`]); and, with [`fill_late`], counts its fills that meet
/// a flight's writes now. Returns why `runs` is still blocked against the
/// same [`LINE`] snapshot, if at all.
fn plan_card_order(runs: &[&HostList]) -> Option<usize> {
    use std::sync::Arc;
    PLANNED.with(|p| p.borrow_mut().clear());
    CARD_COPIES.with(|c| c.borrow_mut().clear());

    // The card copies go in a list of the card's own work.
    let card = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    let (written, by_copy, owners) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        let mut owners: Vec<(usize, Arc<crate::shadow::Shadow>)> = Vec::new();
        for item in &line.line {
            if let Late::Run(flight) = item {
                // (Closed ranges count as the copy's they came from.)
                for shadow in flight.back.iter().map(|(s, _)| s).chain(flight.closed.iter().map(|(_, _, from)| from)) {
                    let key = Arc::as_ptr(shadow) as usize;
                    if !owners.iter().any(|o| o.0 == key) {
                        owners.push((key, shadow.clone()));
                    }
                }
            }
        }
        (line.written.clone(), line.by_copy.clone(), owners)
    };
    let any_written = |from: usize, to: usize| touches(&written, from, to);
    // The steps, one list after another: (list, step index, step address, kind,
    // the title bytes it touches, the copy pointer it names). Kinds: 0 copy
    // (and its source second), 1 fill, 2 refresh, 3 other reads, 4 shader
    // writes, 5 a step that may write title memory anywhere.
    struct Item {
        list: usize,
        step_idx: usize,
        at: usize,
        kind: u8,
        from: usize,
        to: usize,
        src: usize,
        shadow_ptr: usize,
    }
    let mut items: Vec<Item> = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        for (step_idx, step) in list.deferred().copies.iter().enumerate() {
            let at = step as *const Step as usize;
            let item = |kind, from, len, src, shadow_ptr| Item {
                list: i,
                step_idx,
                at,
                kind,
                from,
                to: from + len,
                src,
                shadow_ptr,
            };
            items.push(match step {
                &Step::Copy(dst, src, len, _) => item(0, dst, len, src, 0),
                &Step::Fill(dst, src, len, _) => item(1, src, len, dst, 0),
                Step::Refresh(shadow, address, len) => item(2, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                Step::Exact(shadow, address, len) => item(3, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                &Step::HostRead(src, len, _) => item(3, src, len, 0, 0),
                Step::GpuWrite(shadow, address, len) => item(4, *address, *len, 0, Arc::as_ptr(shadow) as usize),
                Step::Run(_) => item(5, 0, 0, 0, 0),
                Step::Host(_) => continue,
            });
        }
    }
    // The ranges each copy's shaders write in this submission (`GpuWrite`
    // steps), by copy, as (list, from, to): asked for each fill and each
    // refresh below, where a search of all the steps cost 1.9% of the
    // submitting thread (a run's profile, `plan_card_order`'s `any`).
    let mut gpu_writes: FastMap<usize, Vec<(usize, usize, usize)>> = FastMap::default();
    for t in items.iter().filter(|t| t.kind == 4 && t.shadow_ptr != 0) {
        gpu_writes.entry(t.shadow_ptr).or_default().push((t.list, t.from, t.to));
    }
    let shaders_write = |copy: usize, before_list: usize, from: usize, to: usize| {
        gpu_writes.get(&copy).is_some_and(|w| w.iter().any(|&(l, a, b)| l < before_list && a < to && from < b))
    };
    // A step that may write title memory anywhere settles the submission
    // whatever is planned.
    if items.iter().any(|t| t.kind == 5) {
        return Some(WHY_RUN);
    }
    {
        let met = items.iter().filter(|t| t.kind == 1 && any_written(t.from, t.to)).count();
        FILL_LATE[3].fetch_add(met as u64, Ordering::Relaxed);
    }
    let one_owner = |from: usize, to: usize| -> Option<usize> {
        let mut owners = by_copy.iter().filter(|&&(_, a, b)| a < to && from < b).map(|&(o, _, _)| o);
        let first = owners.next()?;
        owners.all(|o| o == first).then_some(first)
    };
    // (Not the fed heap: the layer puts no copy of its own into it.)
    let usable = |c: &crate::shadow::Shadow, from: usize, len: usize| {
        !c.writes_stay() && c.offset_in(from as u64).is_some() && c.left(from as u64) >= len as u64
    };
    let key = |c: &Arc<crate::shadow::Shadow>| Arc::as_ptr(c) as usize;
    // Reuse `PLANNED`'s allocation (cleared at the top of `plan_card_order`).
    let mut plan: FastMap<usize, Planned> = PLANNED.with(|p| std::mem::take(&mut *p.borrow_mut()));
    // The buffers the card copies read and write: one list does them all,
    // and a buffer is not both (each stays in one state there).
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    fn take(reads: &mut Vec<usize>, writes: &mut Vec<usize>, from: &[usize], to: usize) -> bool {
        if from.iter().any(|f| writes.contains(f) || *f == to) || reads.contains(&to) {
            return false;
        }
        reads.extend(from.iter().copied());
        writes.push(to);
        true
    }
    for (n, t) in items.iter().enumerate() {
        match t.kind {
            1 => {
                let (src, len, dst) = (t.from, t.to - t.from, t.src);
                if !any_written(src, src + len) {
                    continue;
                }
                if let Some(owner) = one_owner(src, src + len)
                    && let Some(shadow) = crate::shadow::find(src as u64, len as u64)
                    && key(&shadow) == owner
                    && usable(&shadow, src, len)
                    && let Some(from) = shadow.offset_in(src as u64)
                    && let Some((chunk, at)) = runs[t.list].fill_chunk(dst, len)
                    // The prelude runs after the submission's lists before
                    // this one: none of them may write the bytes (the fill
                    // on the CPU takes them as they were before all lists).
                    && !shaders_write(owner, t.list, src, src + len)
                {
                    plan.insert(t.at, Planned::Fill(shadow, chunk, at, from, t.list, src, src + len));
                } else {
                    plan.insert(t.at, Planned::Wait(t.list, src, src + len));
                }
            }
            0 if card => {
                let (dst, src, len) = (t.from, t.src, t.to - t.from);
                if !any_written(src, src + len) && !any_written(dst, dst + len) {
                    continue;
                }
                let why: Result<Planned, &str> = (|| {
                    if touches(&written, dst, dst + len) {
                        return Err("flights write its destination");
                    }
                    let source = crate::shadow::find(src as u64, len as u64).ok_or("no host copy of its source")?;
                    let dest = crate::shadow::find(dst as u64, len as u64).ok_or("no host copy of its destination")?;
                    if !usable(&source, src, len) || !usable(&dest, dst, len) || key(&source) == key(&dest) {
                        return Err("the fed heap's copy, too short, or the same copy");
                    }
                    if by_copy.iter().any(|&(o, a, b)| a < src + len && src < b && o != key(&source)) {
                        return Err("another copy's shaders write its source");
                    }
                    // The other steps over the destination's bytes. One before
                    // the copy that reads them reads title memory as it was
                    // before the copy, as on the CPU (title memory is not
                    // written now). A refresh after it of another copy that
                    // holds them gets them from the source on the card too
                    // (the copy on the CPU would have put them into title
                    // memory before that refresh read it); anything else
                    // after it that reads them, and anything that writes
                    // them, keeps the settle.
                    let mut extra: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
                    for (m, u) in items.iter().enumerate() {
                        if m == n {
                            continue;
                        }
                        if m > n && u.kind == 0 && u.src < dst + len && dst < u.src + (u.to - u.from) {
                            return Err("another title buffer copy after it reads its destination");
                        }
                        if !(u.from < dst + len && dst < u.to) {
                            continue;
                        }
                        match (u.kind, u.shadow_ptr) {
                            (2 | 4, c_ptr) if c_ptr != 0 && c_ptr == key(&dest) => {}
                            // (Not a fill the plan may take to the card: that
                            // reads a copy's buffer after the card copies.)
                            (1, _) if m < n && !(any_written(u.from, u.to)) => {}
                            (2 | 3, _) if m < n => {}
                            (2, c_ptr) if c_ptr != 0 => {
                                if c_ptr == key(&source) {
                                    return Err("its source's copy holds its destination's bytes");
                                }
                                if extra.iter().any(|e| key(&e.0) == c_ptr) {
                                    continue;
                                }
                                let Some(c) = clone_step_shadow(runs, u.list, u.step_idx) else {
                                    return Err("another step of the submission touches its destination");
                                };
                                // All the destination's bytes the copy holds.
                                let (start, n) = c.span();
                                let (a, b) = (dst.max(start as usize), (dst + len).min((start + n) as usize));
                                if a >= b || !usable(&c, a, b - a) {
                                    return Err("another copy over its destination is the fed heap's, or too short");
                                }
                                extra.push((c, a, b));
                            }
                            (4, _) => return Err("another copy's shaders write its destination in this submission"),
                            (0, _) => return Err("another title buffer copy writes its destination"),
                            (1, _) => return Err("a fill after it reads its destination"),
                            (3, _) => return Err("a texture, a read on the CPU or an exact refresh after it reads its destination"),
                            _ => return Err("another step of the submission touches its destination"),
                        }
                    }
                    // One list does the card copies: the source is read
                    // there, each destination written, none both.
                    let tos: Vec<usize> = std::iter::once(key(&dest)).chain(extra.iter().map(|e| key(&e.0))).collect();
                    if tos.iter().any(|&to| to == key(&source) || reads.contains(&to)) || writes.contains(&key(&source)) {
                        return Err("its copies meet another card copy of the list");
                    }
                    for &to in &tos {
                        take(&mut reads, &mut writes, &[key(&source)], to);
                    }
                    Ok(Planned::Copy(source, dest, src, len, extra))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_copy(runs[t.list], dst, src, len, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[2].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            2 if card => {
                if t.shadow_ptr == 0 {
                    continue;
                }
                let (from, to) = (t.from, t.to);
                let mine = t.shadow_ptr;
                if !touches_other(&written, &by_copy, mine, from, to) {
                    continue;
                }
                let Some(copy) = clone_step_shadow(runs, t.list, t.step_idx) else {
                    continue;
                };
                let why: Result<Planned, &str> = (|| {
                    // Any host copy: in the card's memory (the CPU's side
                    // stays as the refresh leaves it), or one the card reads
                    // where the CPU writes it (a window in the PC's memory or
                    // mapped from the card's): either way the bytes are
                    // closed to its refreshes until this flight lands, so the
                    // CPU writes nothing there that the card copy wrote.
                    let mut pieces = Vec::new();
                    let mut sources = Vec::new();
                    for &(o, a, b) in by_copy.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                        let (a, b) = (a.max(from), b.min(to));
                        if o == 0 {
                            return Err("a read-back writes those bytes");
                        }
                        if by_copy.iter().any(|&(p, c, d)| p != o && c < b && a < d) {
                            return Err("two copies' shaders write the same bytes");
                        }
                        let source = owners.iter().find(|w| w.0 == o).map(|w| w.1.clone()).ok_or("the writing flight is being landed")?;
                        if !usable(&source, a, b - a) || !usable(&copy, a, b - a) {
                            return Err("the fed heap's copy, or too short");
                        }
                        if shaders_write(mine, usize::MAX, a, b) {
                            return Err("its own shaders write those bytes in this submission");
                        }
                        sources.push(o);
                        pieces.push((source, a, b));
                    }
                    if !take(&mut reads, &mut writes, &sources, mine) {
                        return Err("its copies meet another card copy of the list");
                    }
                    Ok(Planned::Refresh(pieces))
                })();
                #[cfg(feature = "diagnostics")]
                say_blocked_refresh(&copy, from, to, &by_copy, why.as_ref().err().copied());
                match why {
                    Ok(p) => {
                        plan.insert(t.at, p);
                    }
                    Err(_) => {
                        CARD_ORDER[5].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            _ => {}
        }
    }
    PLANNED.with(|p| *p.borrow_mut() = plan);
    blocked_by(&written, &by_copy, runs, true)
}

/// After the submission's write-watch asking: takes off the plan
/// ([`plan_card_order`]) each step whose source copy the title wrote under
/// the flights' declared writes since the copy took it
/// (`Shadow::stale_why`): on the card that copy holds older bytes
/// there than title memory where the flights' shaders write nothing, and
/// the card would copy those. A fill so taken off is done on the CPU once
/// its flights have landed (`Planned::Wait`); whether a copy or a refresh
/// was taken off (the submission may then be blocked).
fn recheck_plan() -> bool {
    // Whether the source piece `[a, a + n)` of `w` still holds bytes the
    // title changed after the copy took them (`kind`: 0 a copy, 1 a
    // refresh, 2 a fill; counted in `RECHECK`).
    let stale = |w: &crate::shadow::Shadow, a: usize, n: usize, kind: usize| -> bool {
        let Some(why) = w.stale_why(a, n) else {
            return false;
        };
        RECHECK[kind * 3 + why].fetch_add(1, Ordering::Relaxed);
        true
    };
    PLANNED.with(|p| {
        let mut p = p.borrow_mut();
        let before = p.len();
        let mut waits = Vec::new();
        p.retain(|at, planned| match planned {
            Planned::Copy(source, _, src, len, _) => !stale(source, *src, *len, 0),
            &mut Planned::Fill(ref shadow, _, _, _, list, from, to) => {
                if stale(shadow, from, to - from, 2) {
                    // On the CPU after all, once its flights have landed.
                    waits.push((*at, Planned::Wait(list, from, to)));
                    return false;
                }
                true
            }
            // Each piece looked at (and counted), not only up to the first
            // stale one.
            Planned::Refresh(pieces) => !pieces.iter().fold(false, |any, (w, a, b)| stale(w, *a, b - a, 1) || any),
            Planned::Wait(..) => true,
        });
        let dropped = before - p.len();
        CARD_ORDER[6].fetch_add(dropped as u64, Ordering::Relaxed);
        p.extend(waits);
        before > p.len()
    })
}

/// Diagnostics: a title buffer copy whose bytes flights write, said for
/// the first 24 (destination, source, bytes): the copies on both sides,
/// whose writes it meets, the pipelines its list binds, and why it is not
/// done on the card if it is not.
#[cfg(feature = "diagnostics")]
fn say_blocked_copy(list: &HostList, dst: usize, src: usize, len: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(dst, src, len)) {
            return;
        }
        said.push((dst, src, len));
    }
    let span = |at: usize| crate::shadow::find(at as u64, len as u64).map(|c| {
        let (a, n) = c.span();
        format!("{a:#x}+{n:#x}{}", if c.carded() { " on the card" } else { "" })
    });
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < src + len && src < b || a < dst + len && dst < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    let pipelines: Vec<_> = list.pipeline_names().into_iter().take(4).collect();
    tracing::debug!(
        dst = format_args!("{dst:#x}"),
        src = format_args!("{src:#x}"),
        len,
        source = ?span(src),
        destination = ?span(dst),
        met = ?met,
        pipelines = ?pipelines,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a title buffer copy reads or writes bytes flights' shaders write (the first 24)"
    );
}

/// Diagnostics: as [`say_blocked_copy`], for a refresh over bytes another
/// copy's shaders write (the first 24 copies and ranges).
#[cfg(feature = "diagnostics")]
fn say_blocked_refresh(copy: &crate::shadow::Shadow, from: usize, to: usize, by_copy: &[(usize, usize, usize)], why: Option<&str>) {
    static SAID: Mutex<Vec<(u64, usize, usize)>> = Mutex::new(Vec::new());
    let (start, n) = copy.span();
    {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if said.len() >= 24 || said.contains(&(start, from, to)) {
            return;
        }
        said.push((start, from, to));
    }
    let met: Vec<String> = by_copy
        .iter()
        .filter(|&&(_, a, b)| a < to && from < b)
        .map(|&(o, a, b)| format!("{a:#x}..{b:#x} by {o:#x}"))
        .collect();
    tracing::debug!(
        copy = format_args!("{start:#x}+{n:#x}{}", if copy.carded() { " on the card" } else { "" }),
        id = format_args!("{:#x}", copy as *const _ as usize),
        range = format_args!("{from:#x}..{to:#x}"),
        met = ?met,
        on_card = why.is_none(),
        why_not = why.unwrap_or(""),
        "settles: a refresh meets bytes another copy's shaders write (the first 24)"
    );
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// Whether `[from, to)` of `copy` overlaps an in-flight write belonging to
/// another host copy or to a read-back (`owner == 0`).
fn touches_other(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    copy: usize,
    from: usize,
    to: usize,
) -> bool {
    touches(written, from, to)
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner != copy && a < to && b > from)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut w = 0;
    for r in 1..ranges.len() {
        let (from, to) = ranges[r];
        if from <= ranges[w].1 {
            ranges[w].1 = ranges[w].1.max(to);
        } else {
            w += 1;
            ranges[w] = (from, to);
        }
    }
    ranges.truncate(w + 1);
}

/// `(owner, from, to)` ranges joined per `owner` where they overlap or touch.
fn join_copy_ranges(
    ranges: &mut Vec<(usize, usize, usize)>,
    more: impl IntoIterator<Item = (usize, usize, usize)>,
) {
    ranges.extend(more.into_iter().filter(|r| r.1 < r.2));
    if ranges.len() < 2 {
        return;
    }
    ranges.sort_unstable();
    let mut w = 0;
    for r in 1..ranges.len() {
        let (owner, from, to) = ranges[r];
        if ranges[w].0 == owner && from <= ranges[w].2 {
            ranges[w].2 = ranges[w].2.max(to);
        } else {
            w += 1;
            ranges[w] = (owner, from, to);
        }
    }
    ranges.truncate(w + 1);
}

/// Whether anything is in the air.
fn flying() -> bool {

    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || line.line.iter().any(|l| matches!(l, Late::Run(_)))
}

/// With flights in the air: why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures, or
/// another host copy over the same bytes) and runs steps of ours that may
/// read or write it anywhere; what the flights write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, by_copy) = {
        let line = line();
        if line.written.is_empty() {
            return None;
        }
        (line.written.clone(), line.by_copy.clone())
    };
    blocked_by(&written, &by_copy, runs, true)
}

/// [`blocked_by`] over one slice of steps against `written` (joined) and
/// `by_copy` (per owner): `(reason,
/// read_stat)`, with `WHY_RUN` taking precedence over an earlier `WHY_READ`.
/// Merges #191 (aliased refreshes, read-backs, late writes) and #207
/// (`Step::HostRead`, run-first ordering).
fn blocked_by_steps<'a>(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    steps: impl IntoIterator<Item = &'a Step>,
) -> Option<(usize, Option<usize>)> {
    if written.is_empty() {
        return None;
    }
    let any_written = |from: usize, to: usize| touches(written, from, to);
    let mut read_stat: Option<Option<usize>> = None;
    for step in steps {
        match step {
            &Step::Copy(dst, src, len, _) => {
                // Done on the card in queue order ([`copy_late`]).
                if planned(step) {
                    continue;
                }
                if read_stat.is_none() && (any_written(src, src + len) || any_written(dst, dst + len)) {
                    read_stat = Some(Some(15));
                }
            }
            &Step::Fill(_, src, len, _) => {
                // Done on the card in the list's prelude ([`fill_late`]).
                if read_stat.is_none() && !planned(step) && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            &Step::HostRead(src, len, _) => {
                if read_stat.is_none() && any_written(src, src + len) {
                    read_stat = Some(Some(16));
                }
            }
            Step::Refresh(shadow, address, len) => {
                if read_stat.is_none() && !planned(step) {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            // A refresh of exactly a range reads title memory as a refresh does.
            Step::Exact(shadow, address, len) => {
                if read_stat.is_none() {
                    let (from, to) = (*address, *address + *len);
                    let copy = std::sync::Arc::as_ptr(shadow) as usize;
                    if touches_other(written, by_copy, copy, from, to) {
                        read_stat = Some(Some(17));
                    }
                }
            }
            Step::Run(_) => return Some((WHY_RUN, None)),
            Step::GpuWrite(..) | Step::Host(_) => {}
        }
    }
    read_stat.map(|stat| (WHY_READ, stat))
}

/// [`late_blocked`] against `written` (joined) and `by_copy` (per owner);
/// `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(
    written: &[(usize, usize)],
    by_copy: &[(usize, usize, usize)],
    runs: &[&HostList],
    count: bool,
) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    let mut read_stat: Option<Option<usize>> = None;
    for list in runs {
        let deferred = list.deferred();
        if let Some((why, stat)) = blocked_by_steps(written, by_copy, &deferred.copies) {
            if why == WHY_RUN {
                return Some(WHY_RUN);
            }
            if read_stat.is_none() {
                read_stat = Some(stat);
            }
        }
    }
    if let Some(stat) = read_stat {
        if count
            && let Some(slot) = stat
        {
            LATE_STATS[slot].fetch_add(1, Ordering::Relaxed);
        }
        return Some(WHY_READ);
    }
    None
}

/// With flights in the air, after the submission's write-watch asking:
/// whether `runs` refresh a range of a host copy that a flight's shaders
/// may write and that the title wrote since it was last copied. The
/// refresh leaves ranges shaders are writing alone (`Shadow::update`), so
/// the title's bytes there would reach the card a submission late.
fn stale_under_flights(runs: &[&HostList]) -> bool {
    use std::sync::Arc;
    // Per copy, the span of what is refreshed (a flush brings that much
    // up to date at most).
    let mut spans: Vec<(Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for list in runs {
        for step in &list.deferred().copies {
            // A range brought up to date exactly by the engine's size
            // (`Step::Exact`) leaves what shaders may be writing alone just
            // as a plain refresh does.
            let refreshed = match step {
                Step::Refresh(shadow, address, len) => Some((shadow, address, len)),
                Step::Exact(shadow, address, len) => Some((shadow, address, len)),
                _ => None,
            };
            if let Some((shadow, address, len)) = refreshed
                && shadow.writes_pending()
            {
                match spans.iter_mut().find(|s| Arc::ptr_eq(&s.0, shadow)) {
                    Some(s) => (s.1, s.2) = (s.1.min(*address), s.2.max(*address + *len)),
                    None => spans.push((shadow.clone(), *address, *address + *len)),
                }
            }
        }
    }
    // The title's bytes are put in beside the flights' writes; a settle is
    // still due where that could not be done. At most this many changed
    // runs go up to copies in the card's memory, each a copy of its own
    // there.
    let mut runs_left = 512;
    spans.iter().any(|(shadow, from, to)| shadow.merge_under_writes(*from, *to - *from, &mut runs_left))
}

/// A fence signal on a queue: goes behind the flights in the
/// air, if there are any, and is set when they are settled. Whether it
/// did; if not the caller sets the fence now.
pub(crate) fn late_signal(fence: crate::object::This, value: u64) -> bool {
    {
        let mut q = SUBMIT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
        if !q.items.is_empty() || q.busy {
            q.items.push_back(SubmitItem::Signal(crate::fence::FenceRef::retain(fence), value));
            drop(q);
            SUBMIT_QUEUE.1.notify_one();
            return true;
        }
    }
    let mut line = line();
    if !line.push_signal(fence, value) {
        return false;
    }
    LATE_STATS[14].fetch_add(1, Ordering::Relaxed);
    drop(line);
    // A signal alone (behind a settle under way) has no flight to wake
    // the helper thread for it.
    LINE_MOVED.notify_one();
    RELAY_MOVED.notify_one();
    true
}

#[cfg(test)]
mod late_signal_tests {
    use super::{Late, Line, settle_late_signal};
    use crate::object::{self, S_OK, This};

    #[test]
    fn late_signal_retains_fence_until_settled_or_dropped() {
        let make_fence = |initial: u64| -> This {
            let mut out: This = std::ptr::null();
            assert_eq!(
                crate::fence::create(
                    std::ptr::null(),
                    initial,
                    0,
                    &crate::fence::FENCE_IIDS[0],
                    &mut out,
                ),
                S_OK
            );
            out
        };
        let release_com = |obj: This| -> u32 {
            let rel: extern "system" fn(This) -> u32 =
                unsafe { std::mem::transmute(*(*obj).table().add(2)) };
            rel(obj)
        };
        let refs = |obj: This| -> u32 {
            object::add_ref(obj);
            release_com(obj)
        };

        let mut line = Line::new();
        let f1 = make_fence(0);
        let f2 = make_fence(0);
        let f3 = make_fence(0);

        // Idle line does not enqueue or retain.
        assert!(!line.push_signal(f1, 7));
        assert_eq!(refs(f1), 1);

        // While a flight is settling, late signals retain their fence.
        line.settling = true;
        assert!(line.push_signal(f1, 7));
        assert_eq!(refs(f1), 2);
        assert!(line.push_signal(f2, 9));
        assert_eq!(refs(f2), 2);

        // Title releases f1 before settle: the deferred Late::Signal keeps it alive.
        assert_eq!(release_com(f1), 1);
        assert_eq!(crate::fence::value(f1), 0);

        // Settle both signals: f1 is written safely then freed on drop; f2 reaches 9 and drops to 1.
        for item in line.line.drain(..) {
            match item {
                Late::Signal(fence, value) => settle_late_signal(fence, value),
                _ => unreachable!("only Late::Signal items queued"),
            }
        }
        assert_eq!(crate::fence::value(f2), 9);
        assert_eq!(refs(f2), 1);
        assert_eq!(release_com(f2), 0);

        // Dropping an unsettled Late::Signal also releases its fence reference.
        assert!(line.push_signal(f3, 11));
        assert_eq!(refs(f3), 2);
        line.line.clear();
        assert_eq!(refs(f3), 1);
        assert_eq!(release_com(f3), 0);
    }
}

/// A queue stands at `wait`, which memory does not meet now:
/// whether it is met once the flights in the air have run. A flight's
/// bottom-of-pipe write of a value that meets it says yes without a wait
/// for the card: the part behind the wait goes to the card behind the
/// write's mark (the fence signal behind the list that holds the write,
/// [`Sent`]'s `writes`), which is the order the wait asks for; on the
/// flight's own host queue that is the queue's order, on the other a wait
/// for that value of the flight's queue's fence. If the flights may write
/// the value in a way not known here (shaders, a timestamp, another
/// width), they are settled and memory is asked again. If it is met: per
/// host queue (`crate::queues`) the fence value it waits behind (0: none).
pub(crate) fn late_met(wait: &crate::list::ValueWait) -> Option<[u64; 2]> {
    let (address, bytes) = wait.place();
    {
        let line = line();
        if line.line.is_empty() && line.in_hand.is_empty() {
            return None;
        }
        let mut unsure = touches(&line.written, address, address + bytes);
        // (With the relay: first the writes of flights being landed, which
        // the card has run.)
        // A write of a flight in the air counts from its own mark: the value
        // of the flight's host queue fence signalled behind the list that
        // holds it, which is the flight's own fence unless that list ends
        // at the write.
        let mut flight = None;
        let writes = line.in_hand.iter().map(|(at, what, n)| (None, at, what, n)).chain(line.line.iter().filter_map(|item| match item {
            Late::Run(f) => {
                flight = Some((f.queue, f.fence));
                None
            }
            Late::Write(at, what, n, mark) => Some((flight.map(|(q, f)| (q, f, *mark)), at, what, n)),
            Late::Signal(..) => None,
        }));
        for (by, at, what, n) in writes {
            if *at >= address + bytes || address >= *at + *n {
                continue;
            }
            match what {
                crate::queue::Written::Value(v) if *at == address && *n >= bytes => {
                    // Apply the same predicate as for the word in guest memory.
                    if wait.holds_for(*v) {
                        LATE_STATS[13].fetch_add(1, Ordering::Relaxed);
                        let mut after = [0; 2];
                        if let Some((queue, fence, mark)) = by {
                            after[queue] = if mark == 0 { fence } else { mark.min(fence) };
                            crate::queues::met_at(mark != 0 && mark < fence);
                        }
                        return Some(after);
                    }
                }
                _ => unsure = true,
            }
        }
        if !unsure {
            return None;
        }
    }
    relay_wait(WHY_VALUE, false, |line| {
        !touches(&line.written, address, address + bytes)
    });
    wait.met().then_some([0; 2])
}

/// Latest in-flight host fence values per queue (`[GRAPHICS, COMPUTE]`), used
/// when a queue is forced past an unmet wait at present so it still orders
/// behind already-submitted GPU work on both queues.
pub(crate) fn latest_fences() -> [u64; 2] {
    let mut latest = [0u64; 2];
    for item in &line().line {
        if let Late::Run(f) = item {
            latest[f.queue] = latest[f.queue].max(f.fence);
        }
    }
    latest
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
pub(crate) fn settle_now(why: usize) {
    flush_submit_worker();
    let Some(host) = host() else {
        return;
    };
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

/// [`settle_now`] for a fence the title blocks on.
#[cfg(test)]
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// [`settle_now`] for a queue the title suspends (`crate::queue`): what it
/// was given has run when the call returns.
pub(crate) fn settle_for_suspend() {
    settle_now(WHY_SYNC);
}

/// For tests: marks the line as being landed (a settle then waits), or
/// done and tells the waiters, as the thread that lands flights does. The
/// line is the process's: a settle in another test running meanwhile waits
/// with it, for no longer than the landing lasts.
#[cfg(test)]
pub(crate) fn set_line_landing(landing: bool) {
    line().settling = landing;
    if !landing {
        LINE_LANDED.notify_all();
    }
}

/// Since the last frame-rate line, with queued submissions: the most host lists
/// waiting in [`Line::landed`] at once, and the longest time in
/// microseconds from a flight's landing to the reset of its lists.
static LAND_STATS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The lander: resets the host lists of landed flights and keeps
/// them for reuse, as a queue does for the lists it ran
/// (`crate::list::recycle`: descriptor slots, scratch chunks, allocator
/// leases, each behind a lock of its own). A thread of its own, so that a
/// wait elsewhere (the helper's for the card or for a queue's release)
/// never leaves landed lists piling up with what they hold. It waits only
/// on the line's lock and [`LINE_LANDED`], and takes the whole list at
/// once; it is the only thread that takes from it, so nothing is given
/// back twice. No one waits for the list to drain: the count of lists in
/// the air ([`LATE_MOST`]) leaves landed lists out. It never ends; the
/// process ends it.
fn lander() {
    loop {
        let landed = {
            let mut line = line();
            while line.landed.is_empty() {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            std::mem::take(&mut line.landed)
        };
        for (at, lists, order) in landed {
            crate::list::recycle(lists, &order);
            LAND_STATS[1].fetch_max(at.elapsed().as_micros() as u64, Ordering::Relaxed);
        }
    }
}

/// The thread that looks at what queues hold once something was landed
/// away from a queue's own calls (queued submissions; it takes locks a waiter may
/// hold). It never ends; the process ends it.
fn late_helper() {
    loop {
        {
            let mut line = line();
            while !line.poke {
                let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
            line.poke = false;
        }
        crate::queue::release_held(false, crate::queue::Releaser::Helper);
    }
}

/// Starts the threads of queued submissions, once: the one that looks at what
/// queues hold, the lander, and the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("delphinium-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "submissions: no thread to look at what queues hold once flights land");
        }
        // Without it landed lists would never come back for reuse.
        if let Err(e) = std::thread::Builder::new().name("delphinium-land".into()).spawn(lander) {
            fail(format_args!("no thread to reset the lists of landed submissions: {e}"));
        }
        tracing::debug!("submissions: sent to the card without a wait for each, landed by a thread of their own");
        // Without it nothing would ever land.
        if let Err(e) = std::thread::Builder::new().name("delphinium-relay".into()).spawn(relay_worker) {
            fail(format_args!("no thread to land submissions sent ahead: {e}"));
        }
        // Dedicated submission thread so `ExecuteCommandLists` returns to the
        // title immediately instead of stalling the render-submit thread for
        // `Host::submit` (~6.5 ms/frame).
        if let Err(e) = std::thread::Builder::new().name("delphinium-submit".into()).spawn(submit_worker) {
            fail(format_args!("no thread to submit command lists asynchronously: {e}"));
        }
    });
}

/// With queued submissions: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it. Pass `pause_working = true`
/// when holding the submission lock so [`WORKING`] pauses during the wait.
fn relay_wait(why: usize, pause_working: bool, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    if line.line.iter().any(|item| matches!(item, Late::Run(f) if f.queue == crate::queues::COMPUTE)) {
        crate::queues::settled();
    }
    let was_working = pause_working && working(false);
    let waiting = std::time::Instant::now();
    let noted = crate::stall::doing(crate::stall::Doing::LineWait, why as u64);
    while !done(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(noted);
    drop(line);
    stood(waiting);
    if pause_working {
        working(was_working);
    }
    let us = waiting.elapsed().as_micros() as u64;
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
}

/// What the thread that lands flights fetches card copies' pieces with
///: a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
}

/// The thread that lands flights: as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists is left to [`lander`], looking at what queues hold to
/// [`late_helper`].
fn relay_worker() {
    let Some(host) = host() else {
        return;
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::own_thread();
    // Its merges spread over threads are counted apart from the submitting
    // thread's refreshes and snapshots.
    crate::shadow::wide_behind();
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead"));
    };
    let mut fetch: Option<RelayFetch> = None;
    let mut needs_sweep = false;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    if needs_sweep {
                        drop(line);
                        host.sweep();
                        needs_sweep = false;
                        line = self::line();
                        continue;
                    }
                    let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let fences: Vec<Option<(usize, u64)>> = line
                    .line
                    .iter()
                    .map(|l| match l {
                        Late::Run(flight) => Some((flight.queue, flight.fence)),
                        _ => None,
                    })
                    .collect();
                // SAFETY: plain queries.
                let completed = host.fences.each_ref().map(|f| unsafe { f.GetCompletedValue() });
                let n = landable(&fences, completed);
                if n == 0 {
                    // The first thing is a flight the card has not run.
                    break Err(fences[0].unwrap_or((crate::queues::GRAPHICS, 0)));
                }
                line.settling = true;
                let items: Vec<Late> = line.line.drain(..n).collect();
                line.in_hand = items
                    .iter()
                    .filter_map(|l| match l {
                        Late::Write(at, what, bytes, _) => Some((*at, *what, *bytes)),
                        _ => None,
                    })
                    .collect();
                break Ok(items);
            }
        };
        match next {
            Ok(items) => {
                // The consumer may have run before unrelated copies finished.
                // Join them here, outside the line lock, before advancing FINISHED.
                let tail = items.iter().filter_map(|item| match item {
                    Late::Run(f) => Some(f.copy_done),
                    _ => None,
                }).max().unwrap_or(0);
                // SAFETY: the signal was submitted before the flight was published.
                if tail != 0 && unsafe { host.copy_fence.GetCompletedValue() } < tail {
                    // SAFETY: the relay owns this event and waits on one fence at a time.
                    unsafe { host.copy_fence.SetEventOnCompletion(tail, event) }
                        .unwrap_or_else(|e| fail(format_args!("copy retirement fence failed ({e})")));
                    wait_card(event, "copy retirement");
                }
                host.relay_land(items, &mut fetch);
                needs_sweep = true;
            }
            Err((queue, target)) => {
                if needs_sweep {
                    host.sweep();
                    needs_sweep = false;
                    continue;
                }
                let waiting = std::time::Instant::now();
                // SAFETY: the flight's queue's fence and this thread's event.
                let waited = unsafe {
                    host.fences[queue].SetEventOnCompletion(target, event).map(|()| {
                        wait_card(event, "the relay");
                    })
                };
                if waited.is_err() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                RELAY_STATS[2].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
        }
    }
}

/// queued submissions: what shaders wrote to the declared ranges `back` of copies
/// in the PC's memory goes into title memory. As [`hand_back`], each byte
/// once, the pieces that differ found on several threads; but the merge is
/// `Shadow::relay_merge`, which does not write the copy, and the ranges
/// are not done with here (each flight's are, afterwards).
fn relay_hand_back(back: &[Declared]) {
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            continue;
        }
        let mut spans: Vec<(usize, usize)> = Vec::new();
        join_ranges(&mut spans, declared.iter().copied());
        for &(from, to) in &spans {
            shadow.relay_compared(from, to - from);
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    if work.is_empty() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    // Looked through without a lock: a piece that changes meanwhile (a
    // later flight writing, the title's bytes going in) is found now or by
    // that flight's landing, and the merge looks again under the lock.
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    let (mut now, mut title) = (Vec::new(), Vec::new());
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let mut written = 0;
        for (at, n) in found {
            written += shadow.relay_merge(at, n, &mut now, &mut title);
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
        let _ = (from, to);
    }
}

/// For the frame-rate line, with queued submissions: what the line of flights did
/// per frame since the last one.
/// Where a call's lists are cut to be sent as prepared
/// ([`Host::execute_late_now`]): at the first ends of title lists past a
/// quarter and a half of the call's weight (steps, touches and 64 KiB units
/// of bytes copied). None for a light call, or a call that runs a list
/// twice (its runs share a recording).
fn send_cuts(lists: &[crate::list::Detached], order: &[usize]) -> Vec<usize> {
    if lists.len() < 2 || order.iter().copied().ne(0..lists.len()) {
        return Vec::new();
    }
    let weights: Vec<u64> = lists
        .iter()
        .map(|l| {
            let h = l.host();
            let d = h.deferred();
            let bytes: usize = d.copies.iter().map(|s| match s { &Step::Copy(_, _, len, _) | &Step::Fill(_, _, len, _) => len, _ => 0 }).sum();
            (1 + d.copies.len() + h.deferred_touches.borrow().len() + h.buffer_touches.borrow().len() + (bytes >> 16)) as u64
        })
        .collect();
    let total: u64 = weights.iter().sum();
    let (mut cuts, mut sum) = (Vec::new(), 0);
    if total < 512 {
        return cuts;
    }
    for (i, (l, w)) in lists.iter().zip(&weights).enumerate().take(lists.len() - 1) {
        sum += w;
        if l.ends_list() && sum * 4 >= total * (cuts.len() as u64 + 1) {
            cuts.push(i + 1);
            if cuts.len() == 2 {
                break;
            }
        }
    }
    cuts
}

fn late_line(frames: f64) {

    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::debug!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles, {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         another copy {:.1}), a step of ours {:.1}, lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        s[WHY_RUN],
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let most = LAND_STATS[0].swap(0, Ordering::Relaxed);
        let longest = LAND_STATS[1].swap(0, Ordering::Relaxed) as f64 / 1000.0;
        let r = crate::queue::release_waited().map(|us| us as f64 / 1000.0 / frames);
        tracing::debug!(
            "landed lists: at most {most} waiting at once for their reset, {longest:.2} ms the longest from a landing to its reset; \
             waiting to look at what queues hold, per frame: the title's queue calls {:.2} ms, its presents {:.2}, \
             fence signals {:.2}, the thread that looks after a landing {:.2}, the memory value watcher {:.2}",
            r[0],
            r[1],
            r[2],
            r[3],
            r[4],
        );
    }
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::debug!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, a step of ours {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}",
            w[WHY_SYNC],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_RUN],
            w[WHY_MOST],
            w[WHY_FENCE],
        );
    }
    #[cfg(feature = "diagnostics")]
    {
        let r: Vec<u64> = READ_SETTLES.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        let n = r[0].max(1) as f64;
        tracing::debug!(
            "settles for title memory read per frame (with the relay): {:.1}, each {:.1} ms; flights in the air when \
             one began {:.1}, still in the air when it ended {:.1} (the card kept busy behind it), {:.1} of them \
             left nothing in the air (the card idle until the next submission is prepared); {:.1} ms of the \
             relay's waits for fetches of card copies' pieces ended inside them (a fetch runs behind every flight \
             sent before it, so pieces come down inside their own flight where they can); \
             of the settling submissions' steps, {:.0} of {:.0} came before the first one the flights block (those \
             could be done while waiting); settles for the sweep (at least {} ms apart): {:.2} a frame, {:.1} \
             ms a frame",
            r[0] as f64 / frames,
            r[3] as f64 / 1e3 / n,
            r[1] as f64 / n,
            r[2] as f64 / n,
            r[5] as f64 / frames,
            r[4] as f64 / 1e3 / frames,
            r[8] as f64 / n,
            r[9] as f64 / n,
            SWEEP_SETTLE_MS,
            r[6] as f64 / frames,
            r[7] as f64 / 1e3 / frames,
        );
        let l: Vec<u64> = FILL_LATE.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  fills of upload memory that met flights' writes when their submission began, per frame \
             (on: {}): {:.1}; done on the card in their list's prelude {:.1} ({:.3} MB, in {:.1} \
             lists' preludes, each a barrier that waits for the work before it, the copies and a barrier for the \
             scratch); the others on the CPU after the flights they meet: before their list's steps {:.1} waits \
             ({:.1} ms), the rest found those flights landed by then",
            1,
            l[3] as f64 / frames,
            l[0] as f64 / frames,
            l[4] as f64 / 1e6 / frames,
            l[5] as f64 / frames,
            l[1] as f64 / frames,
            l[2] as f64 / 1e3 / frames,
        );
        let c = CARD_CONSTANTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
        tracing::debug!(
            "  tables' constant views in the fed graphics heap, read in the heap view with no copy: {:.1} a frame",
            c[12],
        );
        tracing::debug!(
            "  constant views of bytes in a buffer on the card, a frame: tables' views of what flights write {:.1} \
             bound where they are, {:.1} copied on the card for not lying on 256 bytes, {:.1} for the view's room; \
             of memory the GPU owns {:.1} bound where they are, {:.1} copied for not lying on 256 bytes, {:.1} for \
             the view's room; root views of memory the GPU owns not on 256 bytes, copied {:.1}; of the tables' \
             views not on 256 bytes of their host buffer, {:.1} at a title address on 256 bytes, {:.1} inside a \
             piece: {:.1} filled on the CPU from its system copy (no copy), and copied on the card {:.1} of a \
             piece a program was declared to write, {:.1} with no scratch memory (a copy on the card is three \
             legacy barrier calls and ends an open render pass)",
            c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9], c[10], c[11],
        );
        let w: Vec<f64> = WIDE_REFRESH.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        let lw: Vec<f64> = crate::watch::LOCK_WAITS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64).collect();
        tracing::debug!(
            "the refreshes spread over threads per frame: {:.1} flushes, {:.1} ms of wall time, \
             {:.0} jobs (a copy each) of {:.1} ms in all (so {:.1} threads at once on average), the longest job of each \
             flush {:.1} ms summed, the submitting thread in jobs itself {:.1} ms (it stood {:.1} ms waiting for the \
             others); waits for the guards' lock {:.1} ms ({:.0} of 0.1 ms or more), for the write-watch journal's {:.1} \
             ms ({:.0}), all threads",
            w[0] / frames,
            w[1] / 1e3 / frames,
            w[2] / frames,
            w[3] / 1e3 / frames,
            w[3] / w[1].max(1.0),
            w[4] / 1e3 / frames,
            w[5] / 1e3 / frames,
            (w[1] - w[5]).max(0.0) / 1e3 / frames,
            lw[0] / 1e3 / frames,
            lw[2] / frames,
            lw[1] / 1e3 / frames,
            lw[3] / frames,
        );
        let p = crate::shadow::wide_stats().map(|v| v as f64);
        let notes = crate::stall::notes();
        tracing::debug!(
            "  the threads kept for work spread over threads, per frame: calls from the submitting side {:.1}, {:.1} ms \
             of wall time, {:.1} ms of it waiting for the kept threads after its own jobs; calls from the thread that \
             lands flights {:.1}, {:.1} ms, {:.1} ms waiting; jobs of another call run by a caller {:.1}; the stall \
             diagnostic's notes {:.0} and lock takers noted {:.0}",
            p[0] / frames,
            p[1] / 1e3 / frames,
            p[2] / 1e3 / frames,
            p[3] / frames,
            p[4] / 1e3 / frames,
            p[5] / 1e3 / frames,
            p[6] / frames,
            notes[0] as f64 / frames,
            notes[1] as f64 / frames,
        );
        let g = crate::shadow::gaps_stats().map(|v| v as f64);
        tracing::debug!(
            "  refreshes around ranges shaders of flights in the air may be writing, per frame: {:.0}, in {:.0} gaps",
            g[0] / frames,
            g[1] / frames,
        );
        let d = crate::shadow::snap_stats().map(|v| v as f64);
        tracing::debug!(
            "  shader-written ranges declared per frame: {:.0} declarations (their time: the phase \
             \"submission: shader-written ranges declared\"; {:.1} ms waiting for the copy's declared ranges' lock, {:.1} for the flights' counts', {:.1} for the snapshot's), each finding {:.1} \
             declared ranges and {:.1} flights' counted ranges in its copy on average; {:.0} found the snapshot's memory \
             without its lock, {:.1} snapshot buffers made ({:.1} ms); {:.1} MB noted for snapshots, taken in {:.1} \
             takings of {:.1} ms",
            d[0] / frames,
            d[2] / 1e3 / frames,
            d[3] / 1e3 / frames,
            d[4] / 1e3 / frames,
            d[1] / d[0].max(1.0),
            d[11] / d[0].max(1.0),
            d[12] / frames,
            d[6] / frames,
            d[7] / 1e3 / frames,
            d[10] / 1e6 / frames,
            d[8] / frames,
            d[9] / 1e3 / frames,
        );
        let k: Vec<[f64; 2]> = crate::safecopy::NOT_IN_PLACE
            .iter()
            .map(|r| [r[0].swap(0, Ordering::Relaxed) as f64 / frames, r[1].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames])
            .collect();
        tracing::debug!(
            "reads of title memory through the kernel per frame, by why not in place: into title memory {:.0} \
             ({:.1} MB), the runtime changing the mapping {:.0} ({:.1} MB), the guards' lock held {:.0} ({:.1} MB), view \
             memory not read-only by us now (open for writing, absent, an alias) {:.0} ({:.1} MB), memory the guards \
             do not keep (write-watched heaps, windows) {:.0} ({:.1} MB)",
            k[0][0], k[0][1], k[2][0], k[2][1], k[3][0], k[3][1], k[4][0], k[4][1], k[5][0], k[5][1],
        );
        let c: Vec<u64> = CARD_ORDER.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  done on the card in queue order instead of settling, per frame: title buffer copies whose bytes \
             flights write (on: {}) {:.1} ({:.3} MB; with {:.1} card copies of their bytes into other \
             copies over the destination that the submission refreshes after the copy), {:.1} left to the settle; \
             refreshes over bytes another copy's shaders write (on: {}) {:.1} followed by card \
             copies ({:.3} MB; {:.1} of them of copies not in the card's memory: windows), {:.1} left to the settle \
             (the first ones of each kind are said once, with why); {:.1} steps taken off the plan after the asking \
             (the title wrote their source under the flights' writes: copies, refreshes and fills), \
             and the waits that made {:.1} ms",
            1,
            c[0] as f64 / frames,
            c[1] as f64 / 1e6 / frames,
            c[8] as f64 / frames,
            c[2] as f64 / frames,
            1,
            c[3] as f64 / frames,
            c[4] as f64 / 1e6 / frames,
            c[9] as f64 / frames,
            c[5] as f64 / frames,
            c[6] as f64 / frames,
            c[7] as f64 / 1e3 / frames,
        );
        let r: Vec<f64> = RECHECK.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "  steps taken off the plan after the asking, per frame, by why their source counted as written under \
             the flights' writes (not write-watched / the asking did not cover it / a 64 KiB page of it written \
             since the copy took it): title buffer copies {:.1} / {:.1} / {:.1}, refreshes (by piece) {:.1} / {:.1} / \
             {:.1}, fills {:.1} / {:.1} / {:.1}",
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8],
        );
        let f: Vec<u64> = READ_FIRST.iter().map(|r| r.swap(0, Ordering::Relaxed)).collect();
        tracing::debug!(
            "  the first blocked step of those settles, per frame: a fill of upload memory only one host copy's \
             shaders may write {:.1} (a copy on the card behind the flights could take it without the settle), \
             another fill {:.1}, a title buffer copy {:.1}, a read of ours {:.1}, a refresh of a copy over bytes \
             another copy's shaders write {:.1}, a step that may write title memory {:.1}; it read {:.3} MB on \
             average, and met {:.1} MB of declared shader writes",
            f[0] as f64 / frames,
            f[1] as f64 / frames,
            f[2] as f64 / frames,
            f[3] as f64 / frames,
            f[4] as f64 / frames,
            f[5] as f64 / frames,
            f[6] as f64 / 1e6 / n,
            f[7] as f64 / 1e6 / n,
        );
    }
    {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::debug!(
            "the relay per frame: {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        {
            let i: Vec<f64> = INFLIGHT_STATS.iter().map(|i| i.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::debug!(
                "card copies' pieces fetched inside their flights per frame: {:.1} pieces \
                 ({:.2} MB) merged with no fetch of their own; {:.1} landings fetched after their flight (the wait above), {:.1} of \
                 them because a flight's pieces overflowed the slots",
                i[0],
                i[1] / (1 << 20) as f64,
                i[3],
                i[2],
            );
        }
    }
    {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::debug!(
            "title bytes put in under flights' shader writes per frame: {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

/// Appends `range` to the slot for `key` in `out`, creating the slot via
/// `make` on first sight and deduplicating identical ranges within it.
fn push_declared_range<T>(
    out: &mut Vec<(T, Vec<(usize, usize)>)>,
    by_key: &mut FastMap<usize, usize>,
    key: usize,
    make: impl FnOnce() -> T,
    range: (usize, usize),
) {
    if let Some(&idx) = by_key.get(&key) {
        let ranges = &mut out[idx].1;
        if !ranges.contains(&range) {
            ranges.push(range);
        }
    } else {
        let idx = out.len();
        by_key.insert(key, idx);
        out.push((make(), vec![range]));
    }
}

#[cfg(test)]
#[path = "host/direct_overwrite_tests.rs"]
mod direct_overwrite_tests;

/// Acquire every destination or release them all. Physical leases reject
/// overlaps across resources, list replays and different virtual aliases.
fn direct_overwrites(runs: &[&HostList], device: &ID3D12Device) -> Option<Vec<crate::copyback::DirectOverwrite>> {
    let mut batch = Vec::new();
    for list in runs {
        if list.released() {
            return None;
        }
        let d = list.deferred();
        if d.full_overwrite_steps == 0 || d.full_overwrite_steps != d.copies.len()
            || !d.backs.is_empty() || !d.writes.is_empty() || d.ends_at_write
            || !d.readbacks.is_empty() || !d.wrote.is_empty()
            || !d.at_close.is_empty() || !d.open_uses.is_empty()
        {
            return None;
        }
        for step in d.copies.iter().skip(1).step_by(2) {
            let Step::GpuWrite(shadow, at, bytes) = step else { return None };
            let span = shadow.section_span()?;
            let source = shadow.offset(*at as u64);
            let end = (source as usize).checked_add(*bytes)?;
            let lease = span.lease_write(source as usize, end)?;
            let buffer = span.gpu(device)?;
            batch.push(crate::copyback::DirectOverwrite {
                shadow: shadow.clone(), buffer, source, target: span.offset.checked_add(source)?,
                at: *at, bytes: *bytes, lease,
            });
        }
    }
    Some(batch)
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
fn declared_writes(runs: &[&HostList]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut by_shadow: FastMap<usize, usize> = FastMap::default();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        push_declared_range(
            &mut back,
            &mut by_shadow,
            std::sync::Arc::as_ptr(shadow) as usize,
            || shadow.clone(),
            (address, address + len),
        );
    };
    for list in runs {
        for step in &list.deferred().copies {
            if let Step::GpuWrite(shadow, address, len) = step {
                add(shadow, *address, *len);
            }
        }
        // What the list's card copies write ([`copy_late`]).
        for (shadow, address, len) in list.card_declared.borrow_mut().iter() {
            add(shadow, *address, *len);
        }
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    let texture_backs = std::mem::take(&mut list.deferred().texture_backs);
    if !texture_backs.is_empty() {
        crate::copyback::ran(texture_backs);
    }
    let readback_backs = std::mem::take(&mut list.deferred().readback_backs);
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, [row, rows, pitch]) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for line in 0..*rows {
                    std::ptr::copy_nonoverlapping(from.add(line * row.next_multiple_of(256)), (*at as *mut u8).add(line * pitch), *row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mesh = mesh_shaders_supported(&self.device).unwrap_or(false);
            tracing::info!(supported = mesh, "host device: mesh shaders");
            mesh
        })
    }

    /// The host device as `ID3D12Device10` if it reports relaxed format
    /// casting (`D3D12_OPTIONS12.RelaxedFormatCastingSupported`): what makes
    /// a texture castable to formats outside its family
    /// (`crate::formatviews`); with the answer and whether the device has
    /// that interface. Asked once.
    pub(crate) fn format_casting(&self) -> (Option<&'static ID3D12Device10>, bool, bool) {
        static CASTING: OnceLock<(Option<ID3D12Device10>, bool, bool)> = OnceLock::new();
        let (device, relaxed, device10) = CASTING.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS12,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let relaxed = ok && options.RelaxedFormatCastingSupported.as_bool();
            let device = self.device.cast::<ID3D12Device10>().ok();
            let device10 = device.is_some();
            (device.filter(|_| relaxed), relaxed, device10)
        });
        (device.as_ref(), *relaxed, *device10)
    }

    /// The host device as `ID3D12Device10`, whose creation calls take a
    /// texture's first layout (`crate::resource` `host_texture`).
    pub(crate) fn device10(&self) -> Option<&'static ID3D12Device10> {
        static DEVICE: OnceLock<Option<ID3D12Device10>> = OnceLock::new();
        DEVICE.get_or_init(|| self.device.cast().ok()).as_ref()
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host device: depth bounds test");
            supported
        })
    }

    /// A new list, open for recording on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_of(crate::allocators::DIRECT)
    }

    /// A new list of allocator `kind` (`crate::allocators`), open for recording
    /// on one of this thread's allocators.
    #[track_caller]
    pub(crate) fn new_list_of(&self, kind: usize) -> windows::core::Result<HostList> {
        self.counted_list(kind, true)
    }

    /// A new list of allocator `kind` (`crate::allocators`), closed and on no
    /// allocator ([`HostList::release`]): [`HostList::reset`] opens it.
    #[track_caller]
    pub(crate) fn new_closed_list_of(&self, kind: usize) -> windows::core::Result<HostList> {
        self.counted_list(kind, false)
    }

    #[track_caller]
    fn counted_list(&self, kind: usize, open: bool) -> windows::core::Result<HostList> {
        crate::made::at("host list", 0);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(kind, open);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list of their own, for the card copies'
    /// lists ([`CardWork`], [`RelayFetch`]): sent and waited for on threads
    /// of their own, they keep their allocators.
    #[track_caller]
    fn own_pair(&self, list_type: D3D12_COMMAND_LIST_TYPE) -> Option<Prelude> {
        crate::made::at("allocator and list", 0);
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(list_type)?;
                let list: ID3D12GraphicsCommandList =
                    self.device.CreateCommandList(0, list_type, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        match made {
            Ok(pair) => Some(pair),
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: no allocator and list");
                None
            }
        }
    }

    /// A closed list of `kind` (`crate::allocators`) on no allocator, for a
    /// list of ours opened on the allocators of the thread that records it
    /// (preludes, lists behind, the sends ahead of a submission).
    #[track_caller]
    fn closed_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        let label = match kind {
            crate::allocators::COPY | crate::allocators::DMA => "copy list",
            crate::allocators::COMPUTE => "compute list",
            _ => "list",
        };
        crate::made::at(label, 0);
        match crate::allocators::closed_list(kind, &self.device) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "host lists: no list of our own");
                None
            }
        }
    }

    /// [`Host::closed_list`] for a host list's prelude or list behind,
    /// counted as a prelude ([`LISTS`]).
    #[track_caller]
    fn prelude_list(&self, kind: usize) -> Option<ID3D12GraphicsCommandList> {
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        self.closed_list(kind)
    }

    /// A host list, open on one of this thread's allocators or closed on
    /// none.
    fn make_list(&self, kind: usize, open: bool) -> windows::core::Result<HostList> {
        let (lease, list) = if open {
            let (lease, list) = crate::allocators::create(kind, &self.device)?;
            (Some(lease), list)
        } else {
            (None, crate::allocators::closed_list(kind, &self.device)?)
        };
        {
            #[cfg(feature = "diagnostics")]
            crate::passes::watch(&list);
            let list7 = list.cast::<ID3D12GraphicsCommandList7>()?;
            Ok(HostList {
                list,
                list7,
                kind,
                deferred: RefCell::default(),
                alias_candidate: Cell::new(0),
                held_lately: std::array::from_fn(|_| Cell::new(0)),
                deferred_touches: RefCell::default(),
                buffer_touches: RefCell::default(),
                has_cpu_copies: Cell::new(false),
                scratch: RefCell::default(),
                named: RefCell::default(),
                entries: RefCell::default(),
                away: RefCell::default(),
                has_away: Cell::new(false),
                has_barrier: Cell::new(false),
                has_open_uses: Cell::new(false),
                title: false,
                dirty: Cell::new(lease.is_some()),
                twins: RefCell::default(),
                pass_state: Cell::new(false),
                uses_changed: Cell::new(0),
                texture_writes: Cell::new(0),
                ro_texture_writes: Cell::new(0),
                behind: OnceCell::new(),
                leases: RefCell::new([lease, None]),
                pipelines: RefCell::default(),
                dred_ops: RefCell::default(),
                budget: OnceCell::new(),
                card_budget: OnceCell::new(),
                indirect_args: RefCell::default(),
                card_constants: RefCell::default(),
                card_reads: RefCell::default(),
                repeat: Cell::new(0),
                card_declared: RefCell::default(),
                card_closed: RefCell::default(),
                id: Cell::new(fresh_id()),
                refresh_epoch: Cell::new(0),
                _alive: Counted::new(),
                queries: crate::query::OnList::default(),
                pix_depth: Cell::new(0),
                rt_read: Cell::new(false),
                rt_write: Cell::new(false),

                #[cfg(feature = "diagnostics")]
                barrier_marks: RefCell::default(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: plain fences on our device.
                let fence = || unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok();
                let now = std::time::Instant::now();
                Some(CardClock {
                    fences: [(fence()?, Mutex::new(0)), (fence()?, Mutex::new(0))],
                    host: self.fences.clone(),
                    state: Mutex::new(ClockState {
                        sent: [0; 2],
                        last: [None, None],
                        watching_wait: [false; 2],
                        waits_waiting: [false; 2],
                        idle: [Some(now); 2],
                        none: None,
                        waits: Default::default(),
                        held: [None; 2],
                        both: None,
                    }),
                    sent: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                    waits: [std::sync::Condvar::new(), std::sync::Condvar::new()],
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            for queue in [crate::queues::GRAPHICS, crate::queues::COMPUTE] {
                let name = format!("delphinium-card-clock-{}", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_watch(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its idle times stay 0");
                }
                let name = format!("delphinium-card-clock-{}-held", crate::queues::name(queue));
                if let Err(e) = std::thread::Builder::new().name(name).spawn(move || card_clock_held(clock, queue)) {
                    tracing::warn!(error = %e, "card's clock: no thread; its held times stay 0");
                }
            }
        });
        Some(clock)
    }

    /// A list for the sends ahead of a submission ([`Host::send_buffer_uploads`]
    /// and the others), open on one of this thread's allocators: one whose
    /// submission has finished, or a new one. [`keep_small`] keeps it once
    /// it is closed and sent.
    fn small_list(&self) -> Option<Small> {
        self.small_list_of(crate::allocators::DIRECT)
    }

    fn small_list_of(&self, kind: usize) -> Option<Small> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut dropped_leases = Vec::new();
        let kept = {
            let mut pool = SMALL_LISTS[kind].lock().unwrap_or_else(|e| e.into_inner());
            // Those whose submission has finished give their allocators back
            // (dropped outside SMALL_LISTS so allocator.Reset() does not hold the lock).
            for (_, lease, ..) in pool.iter_mut().filter(|(n, ..)| *n <= finished) {
                if let Some(l) = lease.take() {
                    dropped_leases.push(l);
                }
            }
            pool.iter().position(|(n, ..)| *n <= finished).map(|i| pool.swap_remove(i))
        };
        drop(dropped_leases);
        let list = match kept {
            Some((_, _, list, _held)) => list,
            None => self.closed_list(kind)?,
        };
        match crate::allocators::open(kind, &list) {
            Ok(lease) => Some((lease, list)),
            Err(e) => {
                tracing::warn!(error = %e, "submissions: a list sent ahead of one did not open");
                None
            }
        }
    }

    /// A list of ours with the title's wait for earlier work as
    /// `crate::barriers::sync_wait` records it, for a title list submitted
    /// again with no reset since ([`Repeat`]): one of the small lists, kept
    /// until submission `number` has finished, so that no list is sent
    /// again while it may be on the card. `None` where no list could be
    /// had, the wait not be recorded or the list not be closed.
    fn sync_list(&self, number: u64, queue: usize) -> Option<ID3D12CommandList> {
        let kind = if queue == crate::queues::COMPUTE {
            crate::allocators::COMPUTE
        } else {
            crate::allocators::DIRECT
        };
        let (lease, list) = self.small_list_of(kind)?;
        let recorded = crate::barriers::sync_on(&list).is_ok();
        // SAFETY: an open list of ours; closed also where nothing was
        // recorded, as a list kept is.
        let closed = unsafe { list.Close() }.is_ok();
        let out = if recorded && closed { Some(ID3D12CommandList::from(list.clone())) } else { None };
        keep_small_of(kind, number, (lease, list), Vec::new());
        out
    }

    /// Ahead of submission `number`'s lists, and of the card's other copies
    /// ([`Host::card_before`]): the bytes of taken buffers of the
    /// write-combined heap and of buffer objects waiting to go up to their
    /// copies (`crate::shadow::owned_sends`, `crate::wcheap`,
    /// `crate::bufobj`).
    ///
    /// Buffer objects' and taken buffers' go to the copy queue
    /// in publication order per destination. A submission waits through
    /// the last signal it needs ([`Host::behind_copies_for`]). Each upload
    /// was taken at the title's event for its bytes (a write lock's close, initial data, a use under
    /// an open lock), into a buffer of its own in the card's memory. On the
    /// console a CPU write there is seen by all GPU work that has not run, so
    /// the title itself keeps lists still to run from depending on those
    /// bytes as they were: a buffer object no shader writes (it leaves the
    /// class otherwise), and a taken ring member is written by the CPU again
    /// only once the lists of its last use are behind the title's latency
    /// limit, their async work joined to the graphics queue.
    /// Nothing the layer's own work in a list does reads or writes
    /// these copies (their shader writes are not declared, compared or
    /// copied back).
    ///
    /// A readback object's (`crate::copyback`) stays on the graphics queue
    /// behind every compute flight the card may still run: the layer copies
    /// it back behind its writers, and no rule of the title's read so far
    /// orders a CPU write into it against that.
    /// The fed heap goes first on the copy queue. Reserved-buffer
    /// tile mappings precede piece data.
    fn send_buffer_uploads(&self, number: u64) {
        let pieces = crate::pieces::take();
        let mut prof_t = prof::now();
        let mut up = crate::shadow::owned_sends_waiting()
            .then(|| crate::shadow::owned_sends(number))
            .unwrap_or_default();
        let owned = if up.iter().any(|s| s.copy.readback().is_some()) {
            let (owned, rest): (Vec<_>, Vec<_>) = up.into_iter().partition(|s| s.copy.readback().is_some());
            up = rest;
            owned
        } else {
            Vec::new()
        };
        prof::mark(prof::BUF_OWNED, &mut prof_t);
        let heap = if crate::heapfeed::queued() { crate::heapfeed::take_for_send(number) } else { None };
        prof::mark(prof::BUF_HEAP, &mut prof_t);
        let mut retired_bytes: usize = 0;
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_shadows: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::new();

        // Combine `heap` scatter and non-DMA `up` (`owned_sends`) onto a single COPY
        // command list so we avoid a second `small_list_of` + `Close` + `ExecuteCommandLists`.
        let up_copies: Vec<CopyRef<'_>> = up.iter().map(|send| CopyRef {
            class: if send.copy.uploaded() { CopyClass::Object } else { CopyClass::Taken },
            to: &send.copy.buffer,
            from: &send.upload,
            offset: send.offset,
            at: send.at,
            len: send.len,
        }).collect();
        let mut up_sent = false;
        if let Some((ref queued, ref buffer)) = heap {
            let (own, _, combined) = self.send_heap_batch(number, queued, buffer, &up_copies);
            up_sent = combined;
            if let Some(own) = own {
                // SAFETY: a plain query of a live buffer.
                retired_bytes = retired_bytes.saturating_add(unsafe { own.GetDesc() }.Width as usize);
                retired_up.push(own);
            }
            self.note_copy_batch(true, std::iter::empty());
        }
        // Send `up` (owned_sends) BEFORE `sparse::send` + `copies_behind_tiles` + `pieces` so
        // they never stall behind GRAPHICS tile mappings.
        if !up.is_empty() {
            // A heap batch already requires a global wait on this signal.
            if !up_sent && self.record_and_send_copies(number, &up_copies) && heap.is_none() {
                self.note_copy_batch(false, up.iter().map(|s| std::sync::Arc::as_ptr(&s.copy) as usize));
            }
            drop(up_copies);
            retired_shadows.reserve(up.len());
            for send in up {
                if send.own_buffer() {
                    retired_bytes = retired_bytes.saturating_add(send.len as usize);
                    retired_up.push(send.upload);
                }
                retired_shadows.push(send.copy);
            }
        }
        for q in heap.into_iter().flat_map(|(batch, _)| batch) {
            if q.arena.is_none() {
                retired_bytes = retired_bytes.saturating_add(q.len as usize);
                retired_up.push(q.buffer);
            }
        }
        if !pieces.is_empty() {
            crate::sparse::send(self);
            self.copies_behind_tiles();
            let copies: Vec<CopyRef<'_>> = pieces
                .iter()
                .map(|c| CopyRef { class: c.class, to: &c.to, from: &c.from, offset: c.offset, at: c.at, len: c.len })
                .collect();
            if self.record_and_send_copies(number, &copies) {
                self.note_copy_batch(true, std::iter::empty());
            }
            drop(copies);
            crate::pieces::sent(&pieces);
            for c in &pieces {
                retired_bytes = retired_bytes.saturating_add(c.len as usize);
            }
        }
        if !pieces.is_empty() || !retired_up.is_empty() || !retired_shadows.is_empty() {
            retire_release(retired_bytes, (pieces, retired_up, retired_shadows));
        }
        if owned.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_READBACK, |t| {
            owned
                .iter()
                .any(|send| t.names(std::sync::Arc::as_ptr(&send.copy) as usize))
        });
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list to send readback objects' bytes up"));
        };
        // SAFETY: the list's last submission finished; live buffers (held
        // with the list until this one has).
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    ..Default::default()
                }]);
                memmap::d3d12::record_copies(&list, owned.iter().map(|send| {
                    (&send.copy.buffer, send.at, &send.upload, send.offset, send.len)
                }));
                list.Close()?;
                self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("readback objects' bytes could not be sent up ({e})"));
        }
        let mut held: Vec<std::sync::Arc<crate::shadow::Shadow>> = Vec::with_capacity(owned.len());
        let mut retired_up: Vec<ID3D12Resource> = Vec::new();
        let mut retired_bytes: usize = 0;
        for send in owned {
            if send.own_buffer() {
                retired_bytes = retired_bytes.saturating_add(send.len as usize);
                retired_up.push(send.upload);
            }
            held.push(send.copy);
        }
        if !retired_up.is_empty() {
            retire_release(retired_bytes, retired_up);
        }
        keep_small(number, (lease, list), held);
    }

    /// Keep the existing upload completion fence for both parts. A large
    /// transfer returns to the compute upload queue before any remaining
    /// scatter dispatches run. Charge the resolved bytes only once.
    fn send_heap_batch(
        &self,
        number: u64,
        queued: &[crate::heapfeed::Queued],
        buffer: &ID3D12Resource,
        extra_copies: &[CopyRef<'_>],
    ) -> (Option<ID3D12Resource>, bool, bool) {
        let Some((lease, list)) = self.small_list_of(crate::allocators::COPY) else {
            fail(format_args!("no list for the copy queue"));
        };
        let mut counts = [0; 2 * COPY_CLASSES];
        let mut dma = None;
        let own = crate::heapfeed::record_scatter(
            &list, queued, buffer, number,
            |n, bytes| counts[2 * CopyClass::Heap as usize..][..2].copy_from_slice(&[n, bytes]),
            || {
                let transfer = self.transfer.as_ref()?;
                let small = self.small_list_of(crate::allocators::DMA)?;
                let handle = small.1.clone();
                dma = Some((transfer, small));
                Some(handle)
            },
        );
        let split = dma.is_some();
        if let Some((transfer, small)) = dma {
            // SAFETY: both open lists belong to this submission thread.
            unsafe { small.1.Close() }.unwrap_or_else(|e| fail(format_args!("closing heap transfer failed ({e})")));
            self.send_copy(number, small, [0; 2 * COPY_CLASSES], Some(transfer));
        }
        let mut combined = false;
        if !extra_copies.is_empty() {
            prof::buf_copies(extra_copies.len() as u64);
            let mut prof_t = prof::now();
            let mut uploads = memmap::d3d12::UploadBatch::new(extra_copies);
            let count = uploads.runs();
            prof::mark(prof::BUF_COPY_PLAN, &mut prof_t);
            let use_dma = self.transfer.is_some() && transfer::Transfer::eligible(count, extra_copies);
            if !use_dma && count == 1 {
                let mut run = 0;
                record_upload_runs(&list, &mut uploads, &mut run, count, None, &mut counts);
                combined = true;
                prof::mark(prof::BUF_COPY_REC, &mut prof_t);
            }
        }
        // SAFETY: this thread owns the open list.
        unsafe { list.Close() }.unwrap_or_else(|e| fail(format_args!("closing heap scatter failed ({e})")));
        self.send_copy(number, (lease, list), counts, None);
        (own, split, combined)
    }

    #[cfg(test)]
    pub(crate) fn check_heap_batch(&self, batch: &[crate::heapfeed::Queued], heap: &ID3D12Resource) -> bool {
        let (records, split, _) = self.send_heap_batch(u64::MAX, batch, heap, &[]);
        // SAFETY: keep both ends and any dedicated records alive until the
        // upload queue finishes, including the return wait from COPY.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.copy_queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, Default::default()).unwrap();
        }
        drop(records);
        split
    }

    fn send_copy(&self, number: u64, small: Small, counts: [u64; 2 * COPY_CLASSES], transfer: Option<&transfer::Transfer>) {
        let list = ID3D12CommandList::from(small.1.clone());
        let kind = if let Some(queue) = transfer {
            queue.submit(&self.copy_queue, &list);
            crate::allocators::DMA
        } else {
            // SAFETY: the list is closed and the caller retains both ends through number.
            unsafe { self.copy_queue.ExecuteCommandLists(&[Some(list)]) };
            crate::allocators::COPY
        };
        keep_small_of(kind, number, small, Vec::new());
        for (counter, value) in COPY_COUNTS.iter().zip(counts) {
            if value != 0 {
                counter.fetch_add(value, Ordering::Relaxed);
            }
        }
        COPY_COUNTS[COPY_LIST_COUNT].fetch_add(1, Ordering::Relaxed);
        COPIES_UNSIGNALLED.store(true, Ordering::Relaxed);
    }

    /// Overlapping runs need COPY_DEST barriers or separate queue calls.
    fn record_and_send_copies(&self, number: u64, copies: &[CopyRef<'_>]) -> bool {
        self.send_upload_runs(number, copies, self.transfer.as_ref())
    }

    fn send_upload_runs(&self, number: u64, copies: &[CopyRef<'_>], transfer: Option<&transfer::Transfer>) -> bool {
        prof::buf_copies(copies.len() as u64);
        let mut prof_t = prof::now();
        let mut uploads = memmap::d3d12::UploadBatch::new(copies);
        let count = uploads.runs();
        prof::mark(prof::BUF_COPY_PLAN, &mut prof_t);
        let transfer = transfer.filter(|_| transfer::Transfer::eligible(count, copies));
        let kind = if transfer.is_some() { crate::allocators::DMA } else { crate::allocators::COPY };
        let mut run = 0;
        while run < count {
            let Some((lease, list)) = self.small_list_of(kind) else {
                fail(format_args!("no list for the copy queue"));
            };
            let mut counts = [0; 2 * COPY_CLASSES];
            let enhanced = if count > 1 { list.cast::<ID3D12GraphicsCommandList7>().ok() } else { None };
            record_upload_runs(&list, &mut uploads, &mut run, count, enhanced.as_ref(), &mut counts);
            // SAFETY: this thread owns the open list.
            unsafe { list.Close() }.unwrap_or_else(|e| fail(format_args!("closing copy list failed ({e})")));
            self.send_copy(number, (lease, list), counts, transfer);
        }
        prof::mark(prof::BUF_COPY_REC, &mut prof_t);
        count != 0
    }

    /// Records what the currently-unsignalled copy-queue batch touched:
    /// `global` if any [`CopyClass::Heap`] or [`CopyClass::Pieces`] copy was
    /// sent, otherwise the `Shadow` pointers for [`CopyClass::Object`] /
    /// [`CopyClass::Taken`] uploads. Called under the submission lock.
    fn note_copy_batch(&self, global: bool, shadows: impl IntoIterator<Item = usize>) {
        let mut state = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        state.note_batch(global, shadows);
    }

    /// Signals [`Host::copy_fence`] once behind any unsignalled copy-queue
    /// work so [`Host::copy_queue`] can advance and signal concurrently with
    /// CPU submission preparation. Called under the submission lock, as
    /// [`Host::copy_send`] is.
    fn signal_copies(&self) {
        if !COPIES_UNSIGNALLED.load(Ordering::Relaxed) {
            return;
        }
        if COPIES_UNSIGNALLED.swap(false, Ordering::Relaxed) {
            let value = self.copy_sent.load(Ordering::Acquire) + 1;
            // SAFETY: our queue and its fence.
            if let Err(e) = unsafe { self.copy_queue.Signal(&self.copy_fence, value) } {
                fail(format_args!("the copy queue's fence could not be signalled ({e})"));
            }
            self.copy_sent.store(value, Ordering::Release);
            COPY_COUNTS[COPY_SIGNAL_COUNT].fetch_add(1, Ordering::Relaxed);
            // SAFETY: a plain query.
            let completed = unsafe { self.copy_fence.GetCompletedValue() };
            let mut state = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
            state.record_signal(value, completed);
        }
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// copy queue has run everything sent to it so far.
    fn behind_copies(&self, queue: usize) {
        self.behind_copies_where(queue, |_| true);
    }

    /// Collects non-heap `Shadow` pointers referenced by `runs`, their prelude
    /// fills, and their compare plan into `out`, and deduplicated `HeapCopies`
    /// handles into `heaps` (avoiding copying 4k-entry heap tables).
    fn collect_run_shadows(
        runs: &[&HostList],
        touch: Option<&FlightTouch>,
        card: Option<&CardPlan>,
        out: &mut FastSet<usize>,
        heaps: &mut Vec<std::sync::Arc<HeapCopies>>,
    ) {
        if let Some(FlightTouch::Pending { noted, .. }) = touch {
            out.extend(noted.read.iter().copied());
        }
        if let Some(plan) = card {
            out.extend(plan.ranges.iter().map(|r| std::sync::Arc::as_ptr(&r.shadow) as usize));
        }
        for list in runs {
            {
                let deferred = list.deferred();
                out.extend(deferred.copies_held.keys().copied());
                if let Some(heap) = &deferred.heap_copies
                    && !heaps.iter().any(|h| std::sync::Arc::ptr_eq(h, heap))
                {
                    heaps.push(heap.clone());
                }
                for step in &deferred.copies {
                    if let Step::Refresh(sh, ..) | Step::Exact(sh, ..) | Step::GpuWrite(sh, ..) = step {
                        out.insert(std::sync::Arc::as_ptr(sh) as usize);
                    }
                }
            }
            out.extend(
                list.card_declared
                    .borrow()
                    .iter()
                    .map(|(sh, ..)| std::sync::Arc::as_ptr(sh) as usize),
            );
            for (sh, _, _, from) in list.card_closed.borrow().iter() {
                out.insert(std::sync::Arc::as_ptr(sh) as usize);
                out.insert(std::sync::Arc::as_ptr(from) as usize);
            }
            out.extend(
                list.card_reads
                    .borrow()
                    .iter()
                    .map(|&(sh, _, _)| sh),
            );
        }
    }

    fn behind_copies_where(
        &self,
        queue: usize,
        predicate: impl FnMut(&CopySignal) -> bool,
    ) {
        self.signal_copies();
        let sent = self.copy_sent.load(Ordering::Acquire);
        let mut state = self.copy_waited.lock().unwrap_or_else(|e| e.into_inner());
        if sent <= state.waited[queue] {
            return;
        }
        // SAFETY: a plain query.
        let completed = unsafe { self.copy_fence.GetCompletedValue() };
        state.prune(completed);
        if completed >= sent {
            state.waited[queue] = sent;
            COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
            return;
        }
        let target = state.wait_target(queue, predicate);
        if target == 0 {
            return;
        }
        state.waited[queue] = target;
        COPY_WAITS[0].fetch_add(1, Ordering::Relaxed);
        // SAFETY: our queue and the copy queue's fence, at a value whose
        // signal is on the copy queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.copy_fence, target) } {
            fail(format_args!("a host queue could not be told to wait for the copy queue ({e})"));
        }
        COPY_WAITS[1].fetch_add(1, Ordering::Relaxed);
        prof::copy_wait();
    }

    /// Targeted version of [`Host::behind_copies`] for [`Host::submit`]: waits
    /// only up to the highest pending copy-queue signal that either touched
    /// `Heap`/`Pieces` (`global`) or uploaded a `Shadow` referenced by `runs`.
    /// When no pending signal matches, `waited[queue]` is left unchanged so a
    /// later submission that does reference an earlier shadow still waits.
    fn behind_copies_for(
        &self,
        queue: usize,
        runs: &[&HostList],
        touch: Option<&FlightTouch>,
        card: Option<&CardPlan>,
    ) {
        let ready_touch = touch.and_then(|ft| match ft {
            FlightTouch::Ready(t) => Some(t.as_ref()),
            FlightTouch::Pending { built, .. } => built.get().map(|t| t.as_ref()),
        });
        thread_local! {
            static RUN_SHADOWS: std::cell::RefCell<(FastSet<usize>, Vec<std::sync::Arc<HeapCopies>>)> =
                std::cell::RefCell::new((FastSet::default(), Vec::new()));
        }
        let mut collected = false;
        self.behind_copies_where(queue, |sig| {
            if sig.global {
                return true;
            }
            if sig.shadows.is_empty() {
                return false;
            }
            if let Some(t) = ready_touch {
                return sig.shadows.iter().any(|&s| t.names(s));
            }
            RUN_SHADOWS.with(|cell| {
                let (set, heaps) = &mut *cell.borrow_mut();
                if !collected {
                    set.reuse();
                    heaps.clear();
                    Self::collect_run_shadows(runs, touch, card, set, heaps);
                    collected = true;
                }
                sig.shadows
                    .iter()
                    .any(|s| set.contains(s) || heaps.iter().any(|h| h.contains_key(s)))
            })
        });
        if collected {
            RUN_SHADOWS.with(|cell| cell.borrow_mut().1.clear());
        }
    }

    /// Ahead of submission `number`'s lists: what waits in
    /// `crate::texevents`. The slots showing textures whose memory was
    /// released keep them for the lists that may still read them
    /// (`crate::texevents::linger`), and are made null last here, once
    /// those have finished; one list moves the textures filled again to
    /// the copy state, copies every upload, and moves every texture of the
    /// drain to the shader-read state, where they stay; then the slots the
    /// events wrote are made, but those held on what they showed
    /// (`crate::texevents::hold`); then the held slots whose texture's
    /// copy now runs before every list that may read them, or whose texture
    /// left the registry.
    fn texture_send(&self, number: u64) {
        // The mip handles' first: a handle's slots are made again after its
        // texture's copies, under the same holds.
        self.mips_send(number);
        if let Some(drained) = crate::texevents::take() {
            self.texture_drain(number, drained);
        }
        let due = crate::texevents::due();
        if !due.is_empty() {
            let began = std::time::Instant::now();
            for handle in due {
                crate::descriptor::mirror_now(handle);
                crate::texevents::tried(handle);
            }
            crate::texevents::flips_took(began.elapsed().as_micros() as u64);
        }
        // Last, so that a slot held on a released texture is flipped
        // first: the slots whose released texture no list reads any more.
        for (handle, hosted) in crate::texevents::lingered(finished()) {
            // (A slot shows only a texture that was made.)
            if let Some(texture) = hosted.made()
                && crate::descriptor::unmake_shown(handle, texture)
            {
                crate::slotfree::nulled(
                    handle,
                    false,
                    || "a released texture of the registry".to_string(),
                    || "by the end of a linger".to_string(),
                );
                crate::texevents::nulled();
            }
        }
    }

    /// [`Host::texture_send`]'s drain of what the events queued.
    fn texture_drain(&self, number: u64, drained: crate::texevents::Drained) {
        // Slots showing a texture whose memory was released keep it for
        // the lists that may still read them (`crate::texevents::linger`).
        for (handle, hosted) in drained.unbind {
            crate::texevents::linger(handle, hosted, number);
        }
        if !drained.uploads.is_empty() {
            // Each texture moves once to the copy state and once out of it,
            // however many uploads of it the drain has.
            let mut seen = std::collections::BTreeSet::new();
            // (Each with its texture, made here if neither the texture
            // thread nor a slot needed it yet; one the host had no memory
            // for has no copy and no state.)
            let textures: Vec<(&crate::texevents::Hosted, &ID3D12Resource)> = drained
                .uploads
                .iter()
                .map(|u| &*u.hosted)
                .filter(|h| seen.insert(std::ptr::from_ref(*h) as usize))
                .filter_map(|h| Some((h, h.texture(crate::texevents::Maker::Drain)?)))
                .collect();
            if textures.iter().any(|(h, _)| h.ready()) {
                // Overwriting an existing texture (its views live in heaps,
                // not tracked per flight): stall behind live compute flights.
                self.graphics_send(crate::queues::SEND_EVENT_TEXTURES, |_| false);
            } else {
                // First-time uploads only (`!h.ready()`): no prior compute
                // flight could have read these textures. Still mark
                // `sends_made` so future compute lists wait via `sends_signal`.
                self.sends_made.store(true, Ordering::Relaxed);
            }
            let read = crate::texevents::shader_read();
            let Some((lease, list)) = self.small_list() else {
                fail(format_args!("no host list for the texture events' uploads"));
            };
            let to_copy: Vec<D3D12_RESOURCE_BARRIER> = textures
                .iter()
                .filter(|(h, _)| h.ready())
                .map(|(_, texture)| transition(texture, read, D3D12_RESOURCE_STATE_COPY_DEST))
                .collect();
            let to_read: Vec<D3D12_RESOURCE_BARRIER> =
                textures.iter().map(|(_, texture)| transition(texture, D3D12_RESOURCE_STATE_COPY_DEST, read)).collect();
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held by the drain until then),
            // footprints inside them.
            let sent = unsafe {
                (|| -> windows::core::Result<()> {
                    if !to_copy.is_empty() {
                        list.ResourceBarrier(&to_copy);
                    }
                    // Keep all lifetimes and transitions. Only omit the overwritten copies.
                    for (i, upload) in drained.uploads.iter().enumerate() {
                        if drained.uploads.get(i + 1).is_some_and(|next| upload.overwritten_by(next)) {
                            continue;
                        }
                        let Some((buffer, copies)) = upload.copies() else { continue };
                        let Some(texture) = upload.hosted.made() else { continue };
                        for (subresource, footprint) in copies {
                            let to = crate::texture::subresource(texture, subresource);
                            let from = crate::texture::placed(buffer, footprint);
                            list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                        }
                    }
                    if !to_read.is_empty() {
                        list.ResourceBarrier(&to_read);
                    }
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
                    Ok(())
                })()
            };
            if let Err(e) = sent {
                fail(format_args!("the texture events' uploads could not be sent ({e})"));
            }
            for (h, _) in &textures {
                h.set_sent(number);
            }
            keep_small(number, (lease, list), Vec::new());
        }
        // Until this submission has finished (it is counted started).
        let mut buffers: Vec<ID3D12Resource> = Vec::new();
        for u in drained.uploads {
            if let Some(buffer) = u.buffer()
                && !buffers.iter().any(|b| b.as_raw() == buffer.as_raw())
            {
                buffers.push(buffer);
            }
        }
        if !buffers.is_empty() {
            retire_release(0, buffers);
        }
        for handle in drained.mirrors {
            crate::descriptor::mirror_now(handle);
        }
    }

    /// [`Host::texture_send`]'s part for the mip handles (`crate::mips`):
    /// one list makes their queued uploads and card copies in the order
    /// they were queued, each texture moved to the copy state it needs
    /// (destination, or source for a card copy) from the state the last op
    /// left it in (one never drained is in the copy-destination state, one
    /// drained in its resting state, `crate::texevents::Hosted::rest`), and
    /// every texture of the list to its resting state at its end. A texture
    /// that became a handle's
    /// is recorded as copied ahead of this submission, becomes the handle's
    /// entry if it waited behind it (`crate::texevents::handle_shows`:
    /// exchanged while no drain had sent it), and the slots
    /// showing the handle are made again ([`crate::texevents::hold`] keeps
    /// each on its old texture until the new one's copies run before every
    /// list that can read it).
    fn mips_send(&self, number: u64) {
        use crate::mips::Op;
        use crate::texevents::Hosted;
        // The kept textures' look at the card's memory, once a submission.
        crate::mips::submission();
        let ops = crate::mips::take();
        if ops.is_empty() {
            return;
        }
        struct Seen {
            hosted: std::sync::Arc<Hosted>,
            texture: ID3D12Resource,
            state: D3D12_RESOURCE_STATES,
        }
        // (A texture the host had no memory for has no copy and no state.)
        fn find(
            seen: &mut Vec<Seen>,
            seen_idx: &mut FastMap<usize, usize>,
            hosted: &std::sync::Arc<Hosted>,
        ) -> Option<usize> {
            let key = std::sync::Arc::as_ptr(hosted) as usize;
            if let Some(&i) = seen_idx.get(&key) {
                return Some(i);
            }
            let texture = hosted.texture(crate::texevents::Maker::Drain)?.clone();
            let state = if hosted.ready() { hosted.rest() } else { D3D12_RESOURCE_STATE_COPY_DEST };
            let i = seen.len();
            seen.push(Seen { hosted: hosted.clone(), texture, state });
            seen_idx.insert(key, i);
            Some(i)
        }
        fn move_to(seen: &mut [Seen], i: usize, state: D3D12_RESOURCE_STATES, barriers: &mut Vec<D3D12_RESOURCE_BARRIER>) {
            if seen[i].state != state {
                barriers.push(transition(&seen[i].texture, seen[i].state, state));
                seen[i].state = state;
            }
        }
        let needs_list = ops.iter().any(|op| match op {
            Op::Upload { .. } | Op::Copy { .. } => true,
            Op::Shows { hosted, .. } => !hosted.ready(),
        });
        let mut shows = Vec::new();
        if needs_list {
            if mips_ops_need_graphics_send(&ops) {
                self.graphics_send(crate::queues::SEND_MIP_HANDLES, |_| false);
            } else {
                self.sends_made.store(true, Ordering::Relaxed);
            }
            let Some((lease, list)) = self.small_list() else {
                fail(format_args!("no host list for the mip handles' copies"));
            };
            let mut seen: Vec<Seen> = Vec::new();
            let mut seen_idx: FastMap<usize, usize> = FastMap::default();
            let mut buffers: Vec<ID3D12Resource> = Vec::new();
            // SAFETY: the list's last submission finished; live textures and
            // upload buffers (retired below, held until then), footprints and
            // subresources inside them.
            let sent = unsafe {
                (|| -> windows::core::Result<()> {
                    let mut barriers = Vec::new();
                    for op in &ops {
                        match op {
                            Op::Upload { into, buffer, copies } => {
                                if !buffers.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                                    buffers.push(buffer.clone());
                                }
                                let Some(i) = find(&mut seen, &mut seen_idx, into) else { continue };
                                move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                                if !barriers.is_empty() {
                                    list.ResourceBarrier(&barriers);
                                    barriers.clear();
                                }
                                for &(subresource, footprint) in copies {
                                    let to = crate::texture::subresource(&seen[i].texture, subresource);
                                    let from = crate::texture::placed(buffer, footprint);
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            Op::Copy { from, into, subresources } => {
                                let (Some(f), Some(i)) = (
                                    find(&mut seen, &mut seen_idx, from),
                                    find(&mut seen, &mut seen_idx, into),
                                ) else {
                                    continue;
                                };
                                move_to(&mut seen, f, D3D12_RESOURCE_STATE_COPY_SOURCE, &mut barriers);
                                move_to(&mut seen, i, D3D12_RESOURCE_STATE_COPY_DEST, &mut barriers);
                                if !barriers.is_empty() {
                                    list.ResourceBarrier(&barriers);
                                    barriers.clear();
                                }
                                for &(source, destination) in subresources {
                                    let to = crate::texture::subresource(&seen[i].texture, destination);
                                    let from = crate::texture::subresource(&seen[f].texture, source);
                                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                                }
                            }
                            Op::Shows { handle, hosted } => {
                                let _ = find(&mut seen, &mut seen_idx, hosted);
                                shows.push((*handle, hosted.clone()));
                            }
                        }
                    }
                    for i in 0..seen.len() {
                        let rest = seen[i].hosted.rest();
                        move_to(&mut seen, i, rest, &mut barriers);
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(&barriers);
                    }
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
                    Ok(())
                })()
            };
            if let Err(e) = sent {
                fail(format_args!("the mip handles' copies could not be sent ({e})"));
            }
            for s in &seen {
                s.hosted.drained();
            }
            keep_small(number, (lease, list), Vec::new());
            if !buffers.is_empty() {
                retire_release(0, buffers);
            }
        } else {
            for op in &ops {
                if let Op::Shows { handle, hosted } = op {
                    shows.push((*handle, hosted.clone()));
                }
            }
        }
        drop(ops);
        if shows.is_empty() {
            return;
        }
        let shader_read = crate::texevents::shader_read();
        let mut loaded_handles = Vec::new();
        for (handle, hosted) in &shows {
            hosted.set_sent(number);
            if hosted.rest() != shader_read {
                loaded_handles.push(*handle);
            }
        }
        crate::texevents::handles_sent(&shows);
        if !loaded_handles.is_empty() {
            crate::mips::sent_batch(&loaded_handles);
        }
        let slots = crate::texevents::slots_showing_many(shows.into_iter().map(|(handle, _)| handle));
        crate::mips::remade(slots.len() as u64);
        for slot in slots {
            crate::descriptor::remake(slot, crate::descriptor::host::By::Drain);
        }
    }

    /// Ahead of submission `number`'s lists: the uploads of
    /// `crate::texevents` into title texture objects' host copies (the
    /// video planes). One list takes each texture from the layouts the
    /// lists submitted so far left it in to the copy destination layout
    /// where those do not hold a copy's write (`crate::barriers::bracket`),
    /// copies every upload in event order, and takes it back.
    fn object_send(&self, number: u64) {
        let uploads = crate::texevents::take_objects();
        if uploads.is_empty() {
            return;
        }
        self.graphics_send(crate::queues::SEND_OBJECT_TEXTURES, |t| uploads.iter().any(|u| t.textures.contains_key(&(std::sync::Arc::as_ptr(&u.host) as usize))));
        // Each texture is taken once to the copy layout and once out of it.
        let mut seen = std::collections::BTreeSet::new();
        let mut to_copy = Vec::new();
        let mut back = Vec::new();
        for u in &uploads {
            if !seen.insert(std::sync::Arc::as_ptr(&u.host) as usize) {
                continue;
            }
            let (there, from) = crate::barriers::bracket(&u.host, crate::barriers::ACCESS_COPY_DEST);
            to_copy.extend(there);
            back.extend(from);
        }
        let Some((lease, list)) = self.small_list() else {
            fail(format_args!("no host list for the texture events' uploads into texture objects"));
        };
        // SAFETY: the list's last submission finished; live textures and
        // upload buffers (retired below, held until then), footprints
        // inside them.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                crate::barriers::record_textures(&list, &to_copy);
                for (i, u) in uploads.iter().enumerate() {
                    if uploads.get(i + 1).is_some_and(|next| u.overwritten_by(next)) {
                        continue;
                    }
                    for &(subresource, footprint) in &u.copies {
                        let to = crate::texture::subresource(&u.host.texture, subresource);
                        let from = crate::texture::placed(&u.buffer, footprint);
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
                crate::barriers::record_textures(&list, &back);
                list.Close()?;
                self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(list.cast()?)]);
                Ok(())
            })()
        };
        if let Err(e) = sent {
            fail(format_args!("the texture events' uploads into texture objects could not be sent ({e})"));
        }
        keep_small(number, (lease, list), Vec::new());
        self.card_sent(crate::queues::GRAPHICS);
        // Until this submission has finished (it is counted started).
        retire_release(0, uploads);
    }

    /// Lists of ours just went to host queue `queue` and `fence` was already
    /// signalled with `value` behind them: notes that signal for the card's
    /// clock without issuing a redundant `Signal`, ends that queue's idle
    /// stretch (and the card's if the other queue was idle too), and wakes
    /// [`card_clock_watch`] only if it is sleeping on the condvar
    /// ([`CARD_CLOCK_US`]).
    fn card_sent_on(&self, queue: usize, fence: &ID3D12Fence, value: u64) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let (notify, old_fence) = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            state.sent[queue] += 1;
            let old = match &mut state.last[queue] {
                Some((prev, prev_val)) if prev.as_raw() == fence.as_raw() => {
                    *prev_val = value;
                    None
                }
                slot => slot.replace((fence.clone(), value)),
            };
            if state.idle[queue].take().is_some() {
                if let Some((since, worked_then)) = state.none.take() {
                    CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
                    CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
                }
                clock_both(&mut state);
            }
            (state.watching_wait[queue], old)
        };
        drop(old_fence);
        if notify {
            clock.sent[queue].notify_one();
        }
    }

    /// Lists of ours just went to host queue `queue` without a fence signal
    /// of their own: signals the clock's fallback fence (without holding
    /// `clock.state` across `Signal`) and records it via [`Host::card_sent_on`].
    fn card_sent(&self, queue: usize) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let (fence, seq_lock) = &clock.fences[queue];
        let signalled = {
            let mut seq = seq_lock.lock().unwrap_or_else(|e| e.into_inner());
            *seq += 1;
            let value = *seq;
            // SAFETY: our queue and the clock's fallback fence.
            unsafe { self.queues[queue].Signal(fence, value) }.ok().map(|()| value)
        };
        if let Some(value) = signalled {
            self.card_sent_on(queue, fence, value);
        }
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made at the first ask. A copy goes to the
    /// card's memory only if it has.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<bool> = OnceLock::new();
        *READY.get_or_init(|| match self.make_card_work() {
            Ok(work) => {
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "copies in the card's memory: off; the compare pass could not be made");
                false
            }
        })
    }

    fn make_card_work(&self) -> windows::core::Result<CardWork> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let mut code: Option<ID3DBlob> = None;
        let mut errors: Option<ID3DBlob> = None;
        let source = CARD_COMPARE_WIDE;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        let compiled = unsafe {
            D3DCompile(
                source.as_ptr().cast(),
                source.len(),
                windows::core::s!("card compare"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                Some(&mut errors),
            )
        };
        if let Err(e) = compiled {
            if let Some(errors) = errors {
                let text = unsafe {
                    std::slice::from_raw_parts(
                        errors.GetBufferPointer().cast::<u8>(),
                        errors.GetBufferSize(),
                    )
                };
                tracing::warn!("card compare: its shader did not compile: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let code = code.ok_or_else(windows::core::Error::empty)?;
        let list = |ty| self.own_pair(ty).ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission.
        const RESULTS: u64 = 1 << 20;
        let (differs, data) = self.shared_buffer(Pool::ReadBack, RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let root = card_compare_root_signature(&self.device)?;
        // SAFETY: the blob's own bytes.
        unsafe {
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            Ok(CardWork {
                upload_fence: self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                upload_sequence: 0,
                sync: vec![list(D3D12_COMMAND_LIST_TYPE_DIRECT)?],
                check: [vec![list(D3D12_COMMAND_LIST_TYPE_DIRECT)?], Vec::new()],
                root,
                pso,
                differs: (differs, data as usize, RESULTS),
                results: CardResultRing::new((RESULTS / 4) as u32),
                inflight: self.make_card_inflight(RESULTS),
            })
        }
    }

    /// [`CardInflight`] for `results` bytes of the compare's results; `None`
    /// (and the old fetch) if the shader or the memory cannot be had.
    fn make_card_inflight(&self, results: u64) -> Option<CardInflight> {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        let made = (|| -> windows::core::Result<CardInflight> {
            let mut code: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; the out
            // pointer is ours.
            unsafe {
                D3DCompile(
                    CARD_FETCH.as_ptr().cast(),
                    CARD_FETCH.len(),
                    windows::core::s!("card fetch in flight"),
                    None,
                    None,
                    windows::core::s!("main"),
                    windows::core::s!("cs_5_1"),
                    0,
                    0,
                    &mut code,
                    None,
                )?;
            }
            let code = code.ok_or_else(windows::core::Error::empty)?;
            let slots = inflight_slots(INFLIGHT_FETCH_BYTES);
            let (table, table_data) =
                self.shared_buffer(Pool::ReadBack, 4 + results).ok_or_else(windows::core::Error::empty)?;
            name(&table, || "card fetch in flight: tickets".into());
            let fetched_bytes = u64::from(slots) * INFLIGHT_SLOT;
            let (fetched, fetched_data) =
                self.shared_buffer(Pool::ReadBack, fetched_bytes).ok_or_else(windows::core::Error::empty)?;
            name(&fetched, || "card fetch in flight: pieces".into());
            // SAFETY: the mapping holds the counter; nothing of ours ran
            // on the card with it yet.
            unsafe { table_data.cast::<u32>().write_volatile(0) };
            let root = card_fetch_root_signature(&self.device)?;
            // SAFETY: the blob's own bytes.
            unsafe {
                let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
                let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(CardInflight {
                    root,
                    pso,
                    table: (table, table_data as usize, 4 + results),
                    fetched: (fetched, fetched_data as usize, slots),
                    landed: 0,
                    brought: Vec::new(),
                })
            }
        })();
        match made {
            Ok(inflight) => {
                tracing::debug!(
                    slots = inflight.fetched.2,
                    "card copies' pieces: flagged ones are fetched inside their flights"
                );
                Some(inflight)
            }
            Err(e) => {
                tracing::warn!(error = %e, "card copies' pieces: no fetch inside flights; they are fetched after their flight lands");
                None
            }
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    /// Prepares card-copy uploads and the post-submission compare for `back`.
    fn card_before(&self, _runs: &[&HostList], back: &[Declared], queue: usize) -> Option<CardPlan> {
        use std::sync::Arc;
        let copies = CARD_COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
        let has_dirty = crate::shadow::has_card_dirty();
        let has_declared = back.iter().any(|(s, _)| s.carded());
        if !has_declared && !has_dirty && copies.is_empty() {
            return None;
        }
        // Order sends behind live compute flights BEFORE taking `QUEUE_ORDER`
        // (`LINE` must never be locked under `QUEUE_ORDER`).
        let needs_before = back.iter().any(|(s, _)| s.card_state().is_some_and(|(b, _)| b.is_none()));
        let mut ordered_send = false;
        if has_dirty || !copies.is_empty() || needs_before {
            let mut keys: Vec<usize> = copies
                .iter()
                .flat_map(|c| [Arc::as_ptr(&c.src) as usize, Arc::as_ptr(&c.dst) as usize])
                .chain(
                    back.iter()
                        .filter(|(s, _)| s.card_state().is_some_and(|(b, _)| b.is_none()))
                        .map(|(s, _)| Arc::as_ptr(s) as usize),
                )
                .collect();
            if has_dirty {
                crate::shadow::dirty_card_keys(&mut keys);
            }
            self.graphics_send(crate::queues::SEND_COPIES, |t| keys.iter().any(|&k| t.names(k)));
            ordered_send = true;
        }
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        if !ordered_send && crate::shadow::has_card_dirty() {
            drop(order);
            let mut keys = Vec::new();
            crate::shadow::dirty_card_keys(&mut keys);
            self.graphics_send(crate::queues::SEND_COPIES, |t| keys.iter().any(|&k| t.names(k)));
            ordered_send = true;
            order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
        }
        order.0 += 1;
        let sent_as = order.0;
        let mut dirty = if ordered_send { crate::shadow::card_dirty(sent_as) } else { Vec::new() };
        if !has_declared && dirty.is_empty() && copies.is_empty() {
            return None;
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let work = work.as_mut()?;
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for (shadow, _) in back.iter().filter(|(s, _)| s.carded()) {
            if shadow.card_make_before(|size| {
                let before = self.copy_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before.0, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Vec::new()));
                }
            }
        }
        // A copy between host copies may write or read a buffer the copy
        // queue was sent bytes for (a taken buffer's copy, a buffer
        // object's): the graphics queue, which runs them, goes behind
        // those first, as the submission's lists do.
        if !copies.is_empty() {
            self.behind_copies(crate::queues::GRAPHICS);
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        if !dirty.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair(D3D12_COMMAND_LIST_TYPE_DIRECT)) else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    let mut leases = Vec::new();
                    let mut direct_bytes = 0;
                    let mut staged_bytes = 0;
                    let mut copies = |shadow: &crate::shadow::Shadow, ranges: &[(usize, usize)]| {
                        if ranges.is_empty() { return; }
                        let (source, offset, lease) = shadow.upload_source(ranges);
                        let bytes = ranges.iter().map(|&(a, b)| (b - a) as u64).sum::<u64>();
                        if lease.is_some() {
                            direct_bytes += bytes;
                        } else {
                            staged_bytes += bytes;
                        }
                        leases.extend(lease);
                        memmap::d3d12::record_copies(list, ranges.iter().map(|&(a, b)| {
                            (&shadow.buffer, a as u64, &source, offset + a as u64, (b - a) as u64)
                        }));
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                    };
                    // All copies first, then one barrier, then all passes.
                    let mut barriers = Vec::new();
                    for (shadow, ranges) in &dirty {
                        let Some((before, _)) = shadow.card_state() else {
                            continue;
                        };
                        copies(shadow, ranges);
                        if before.is_some() && !ranges.is_empty() {
                            barriers.push(transition(
                                &shadow.buffer,
                                D3D12_RESOURCE_STATE_COPY_DEST,
                                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                            ));
                        }
                    }
                    if !barriers.is_empty() {
                        list.ResourceBarrier(&barriers);
                    }
                    let mut bound_hash = false;
                    for (shadow, ranges) in &dirty {
                        let Some((Some(before), size)) = shadow.card_state() else {
                            continue;
                        };
                        if !bound_hash {
                            list.SetComputeRootSignature(&work.root);
                            list.SetPipelineState(&work.pso);
                            list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                            bound_hash = true;
                        }
                        list.SetComputeRootShaderResourceView(1, shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        let dispatch_run = |run: crate::shadow::CardSpan| {
                            CARD_PASSES[0].fetch_add(1, Ordering::Relaxed);
                            CARD_PASSES[1].fetch_add(u64::from(run.pieces), Ordering::Relaxed);
                            let constants = [run.first, run.skew, size as u32, run.pieces, 0, 0];
                            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                            list.Dispatch(run.pieces, 1, 1);
                        };
                        if whole.iter().any(|s| Arc::ptr_eq(s, shadow)) {
                            dispatch_run(shadow.card_run(0, usize::MAX));
                        } else {
                            for &(a, b) in ranges {
                                dispatch_run(shadow.card_run(a, b));
                            }
                        }
                    }
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
                    if !leases.is_empty() {
                        work.upload_sequence += 1;
                        self.queues[crate::queues::GRAPHICS].Signal(&work.upload_fence, work.upload_sequence)?;
                        for lease in leases {
                            lease.submitted(&work.upload_fence, work.upload_sequence);
                        }
                        DIRECT_UPLOAD_BYTES.fetch_add(direct_bytes, Ordering::Relaxed);
                    }
                    STAGED_SHADOW_BYTES.fetch_add(staged_bytes, Ordering::Relaxed);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        // Behind the send-up, in a list of their own (every buffer starts
        // it in the common state and is in one state there: a copy's
        // source, or its destination): the copies between host copies,
        // behind the flights' shader writes (the graphics queue's by its
        // order, the compute queue's by the wait above), ahead of the
        // submission's lists.
        if !copies.is_empty() {
            let Some(sync) = work.sync.pop().or_else(|| self.own_pair(D3D12_COMMAND_LIST_TYPE_DIRECT)) else {
                fail(format_args!("no host list for copies between host copies on the card"));
            };
            let (allocator, list) = &sync;
            // SAFETY: as for the send-up's list; the ranges lie in the
            // buffers (checked when they were planned).
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    memmap::d3d12::record_copies(list, copies.iter().map(|c| {
                        (&c.dst.buffer, c.to, &c.src.buffer, c.from, c.len)
                    }));
                    list.Close()?;
                    self.queues[crate::queues::GRAPHICS].ExecuteCommandLists(&[Some(ID3D12CommandList::from(list.clone()))]);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("copies between host copies on the card could not be sent ({e})"));
            }
            used.push((false, sync));
        }
        // The copies' buffers live until the flight lands.
        let held: Vec<Arc<crate::shadow::Shadow>> = copies.into_iter().flat_map(|c| [c.src, c.dst]).collect();
        drop(order);
        let result_id = work.results.next_id();
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).chain(held).collect(),
            lists: used,
            queue,
            sent_as,
            inflight: false,
            inflight_landed: 0,
            result_id,
        };
        // Each byte once, as the copy-back joins the declared ranges. The
        // results take slots from the ring buffer of plans still in the air.
        let mut spans = Vec::new();
        for (shadow, ranges) in back.iter().filter(|(s, _)| s.carded()) {
            spans.clear();
            join_ranges(&mut spans, ranges.iter().copied());
            let twin = shadow.card_state().is_some_and(|(before, _)| before.is_some());
            for &(from, to) in &spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                let (at, compared) = match if twin { work.results.alloc(result_id, span.pieces) } else { None } {
                    Some(at) => (at, true),
                    None => (0, false),
                };
                plan.ranges.push(CardRange {
                    shadow: shadow.clone(),
                    span,
                    at,
                    compared,
                });
            }
        }
        if plan.ranges.iter().any(|r| r.compared) {
            let check_type = if queue == crate::queues::COMPUTE {
                crate::queues::COMPUTE_TYPE
            } else {
                D3D12_COMMAND_LIST_TYPE_DIRECT
            };
            let Some(check) = work.check[queue].pop().or_else(|| self.own_pair(check_type)) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    // What the submission's shaders wrote, first.
                    let uav_barrier = [D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        ..Default::default()
                    }];
                    list.ResourceBarrier(&uav_barrier);
                    list.SetComputeRootSignature(&work.root);
                    list.SetPipelineState(&work.pso);
                    list.SetComputeRootUnorderedAccessView(3, work.differs.0.GetGPUVirtualAddress());
                    for r in plan.ranges.iter().filter(|r| r.compared) {
                        let Some((Some(before), size)) = r.shadow.card_state() else {
                            continue;
                        };
                        let constants = [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, 2];
                        list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, before.GetGPUVirtualAddress());
                        list.Dispatch(r.span.pieces, 1, 1);
                        CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                    }
                    // The fetch inside the flight: behind
                    // every compare of the list, the pieces they flagged go
                    // to slots in the PC's memory.
                    if let Some(inflight) = &work.inflight {
                        list.ResourceBarrier(&uav_barrier);
                        list.SetComputeRootSignature(&inflight.root);
                        list.SetPipelineState(&inflight.pso);
                        list.SetComputeRootUnorderedAccessView(2, work.differs.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(3, inflight.table.0.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(4, inflight.fetched.0.GetGPUVirtualAddress());
                        let mut every = true;
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let Some((Some(_), size)) = r.shadow.card_state() else {
                                every = false;
                                continue;
                            };
                            let groups = r.span.pieces.clamp(1, 65535);
                            let constants =
                                [r.span.first, r.span.skew, size as u32, r.span.pieces, r.at * 4, inflight.landed, inflight.fetched.2, groups];
                            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
                            list.SetComputeRootShaderResourceView(1, r.shadow.buffer.GetGPUVirtualAddress());
                            list.Dispatch(groups, 1, 1);
                        }
                        plan.inflight = every;
                        plan.inflight_landed = inflight.landed;
                    }
                    list.Close()?;
                    Ok(ID3D12CommandList::from(list.clone()))
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        Some(plan)
    }

    /// With queued submissions: whether the compare's result ring is more than
    /// half full of live in-flight results.
    fn card_results_low(&self) -> bool {
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| work.results.is_low())
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists and result ring slots are free for the
    /// next plan.
    fn card_done(&self, plan: CardPlan) {
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check[plan.queue].push(list) } else { work.sync.push(list) }
        }
        work.results.release(plan.result_id);
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let list = self.own_pair(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                fence,
                event,
                sent: 0,
                buffer: None,
            })
        }
    }

    /// Copies subresources of `texture` (in a state a copy reads, with no
    /// move) into a read-back buffer at their footprints (`parts`, offsets
    /// from the buffer's start; `total` its bytes), on the graphics queue
    /// behind everything sent to it so far, with a list, a fence and an
    /// event of the layer's own (one such read at a time), and waits for it:
    /// the buffer's bytes. The layer's fences and submission numbers are
    /// not touched; the card's clock hears of the list as of any of ours.
    /// For `crate::mips::level_image`, on the thread that asks.
    pub(crate) fn read_now(
        &self,
        texture: &ID3D12Resource,
        parts: &[(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)],
        total: u64,
    ) -> Option<Vec<u8>> {
        struct Own {
            list: Prelude,
            fence: ID3D12Fence,
            event: HANDLE,
            sent: u64,
        }
        // SAFETY: D3D12 objects and an event handle, used under the lock.
        unsafe impl Send for Own {}
        static OWN: Mutex<Option<Own>> = Mutex::new(None);
        let mut own = OWN.lock().unwrap_or_else(|e| e.into_inner());
        if own.is_none() {
            let list = self.own_pair(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            // SAFETY: plain objects of our own.
            *own = unsafe {
                let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Own { list, fence, event, sent: 0 })
            };
        }
        let o = own.as_mut()?;
        let buffer = self.read_back_buffer(Pool::ReadBack, total)?;
        o.sent += 1;
        let ((allocator, list), fence, event, sent) = (&o.list, &o.fence, o.event, o.sent);
        // SAFETY: the list's last run was waited for under this lock; a live
        // texture and buffer, footprints inside the buffer, subresources of
        // the texture; the fence and the event are ours.
        let ran = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                for (sub, footprint) in parts {
                    let to = crate::texture::placed(&buffer, *footprint);
                    let from = crate::texture::subresource(texture, *sub);
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.Close()?;
                let graphics = &self.queues[crate::queues::GRAPHICS];
                graphics.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>()?)]);
                graphics.Signal(fence, sent)?;
                self.card_sent_on(crate::queues::GRAPHICS, fence, sent);
                fence.SetEventOnCompletion(sent, event)?;
                wait_card(event, "a mip level read back");
                Ok(())
            })()
        };
        if let Err(e) = ran {
            tracing::warn!(error = %e, "mips: a level could not be read back from the card");
            return None;
        }
        let mut data = std::ptr::null_mut();
        let read = D3D12_RANGE { Begin: 0, End: total as usize };
        let written = D3D12_RANGE::default();
        // SAFETY: a read-back buffer of `total` bytes the card has written
        // and finished with; mapped for reading, copied, unmapped with
        // nothing written.
        unsafe {
            buffer.Map(0, Some(&raw const read), Some(&mut data)).ok()?;
            let bytes = std::slice::from_raw_parts(data.cast::<u8>(), total as usize).to_vec();
            buffer.Unmap(0, Some(&raw const written));
            Some(bytes)
        }
    }

    /// queued submissions, on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up.
    ///
    /// The pieces are first looked for where the
    /// flights' own compare lists put them ([`Host::relay_card_inflight`]);
    /// only a landing that cannot take them from there fetches, as here.
    fn relay_card_back(&self, plans: &[&CardPlan], fetch: &mut Option<RelayFetch>) {
        if self.relay_card_inflight(plans) {
            return;
        }
        inflight_tickets_landed(plans, None);
        let differs = {
            let work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            work.as_ref().map(|work| (work.differs.1, (work.differs.2 / 4) as usize))
        };
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let Some((differs, dwords)) = differs {
            // SAFETY: the mapping of the results. The compares of these
            // plans have run, and their dwords are given to no other plan
            // before these are done with (`card_done`).
            let differs = unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) };
            let mut seen = FastSet::default();
            for plan in plans {
                let flags: Vec<(usize, u32, bool)> = plan
                    .ranges
                    .iter()
                    .flat_map(|r| {
                        (0..r.span.pieces).map(move |p| {
                            let flagged = !r.compared || differs.get((r.at + p) as usize).is_none_or(|&d| d != 0);
                            (std::sync::Arc::as_ptr(&r.shadow) as usize, r.span.first + p, flagged)
                        })
                    })
                    .collect();
                let fetched = flagged_pieces(&flags);
                for r in &plan.ranges {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        if !fetched.contains(&(copy, r.span.first + p)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && seen.insert((copy, lo, hi)) {
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if pieces.is_empty() {
            // Later flights can still hold bytes captured before newer CPU writes.
            if let Some(last) = plans.iter().map(|p| p.sent_as).max() {
                crate::shadow::relay_fetched(last);
            }
            return;
        }
        {
            INFLIGHT_STATS[3].fetch_add(1, Ordering::Relaxed);
        }
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory"));
        };
        if f.buffer.as_ref().is_none_or(|b| b.2 < total) {
            let size = total.next_multiple_of(16 << 20);
            f.buffer = self.shared_buffer(Pool::ReadBack, size).map(|(buffer, data)| (buffer, data as usize, size));
        }
        let Some((buffer, data, _)) = f.buffer.clone() else {
            fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let waiting = std::time::Instant::now();
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                memmap::d3d12::record_copies(&list, pieces.iter().map(|(shadow, lo, hi, at)| {
                    (&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64)
                }));
                list.Close()?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                // In the order of the graphics queue, where every send
                // goes: the sends of title bytes so far are ahead of this
                // fetch, every later one behind it. Behind the compute
                // queue's work sent so far too: the copies it reads may be
                // written there; and the compute queue's lists sent after it
                // go behind it ([`Host::behind_fetch`]), so it never reads
                // a piece a later flight is writing.
                let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                let graphics = &self.queues[crate::queues::GRAPHICS];
                self.order(
                    crate::queues::GRAPHICS,
                    self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire),
                    crate::queues::WHY_SEND,
                );
                graphics.ExecuteCommandLists(&lists);
                graphics.Signal(&fence, sent)?;
                let told = order.1.as_ref().map_or(0, |m| m.told);
                order.1 = Some(FetchMark { fence: fence.clone(), value: sent, told });
                let after = order.0;
                drop(order);
                self.card_sent_on(crate::queues::GRAPHICS, &fence, sent);
                fence.SetEventOnCompletion(sent, event)?;
                wait_card(event, "the relay's fetch");
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})")),
        };
        // This fetch may bring bytes of flights in the air now: their own
        // slots are older than what it puts in the CPU's side there
        // (`relay_card_inflight`). Sends up to `after` are numbered, and the
        // submission numbered `after` may not have its lists on the queue
        // yet; every one before it has (the submission lock).
        if after > 1
            && let Some(inflight) = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|w| w.inflight.as_mut())
        {
            inflight.brought.extend(pieces.iter().map(|(shadow, lo, hi, _)| (shadow.clone(), *lo, *hi, after - 1)));
        }
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        // The pieces' guards opened together, copy by copy, before any is
        // put back.
        for chunk in pieces.chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
            chunk[0].0.opening(chunk.iter().map(|(_, lo, hi, _)| (*lo, *hi - *lo)));
        }
        let mut title = Vec::new();
        let mut written = 0;
        for (shadow, lo, hi, at) in &pieces {
            // SAFETY: the mapping of the fetched bytes, `total` of them;
            // the copy into it has run.
            let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
            let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
            written += merged;
        }
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        // Later flights still need the send history after the last landed plan.
        let landed = plans.iter().map(|p| p.sent_as).max();
        crate::shadow::relay_fetched(landed.map_or(0, |mark| mark.min(after)));
    }

    /// [`Host::relay_card_back`] for in-flight readback: the pieces these
    /// plans' compares flagged are taken from the slots their own compare
    /// lists copied them to ([`CARD_FETCH`]) and merged, plan by plan in the
    /// line's order, with no list or wait of ours. `false` (nothing merged)
    /// if any plan cannot land so; the caller then lands them all the old
    /// way, using the shared readback buffer.
    ///
    /// The merge's "fetched after" (`Shadow::card_merge_relay`) is the
    /// plan's own `sent_as`. `QUEUE_ORDER` is raised only in
    /// `Host::card_before`, under the submission lock, and that lock is held
    /// until the submission's lists and its compare's list are on the queue
    /// behind its sync list: so when the compare's list ran, the card had
    /// received exactly the sends 1..=`sent_as` of title bytes and no later
    /// one, which is what the merge's skip of later sends asks. (The old
    /// fetch, by contrast, ran whenever it reached the queue, and took the
    /// count at its own ExecuteCommandLists.)
    ///
    /// When a landing goes the old way instead, all of it does: a fetch the
    /// old way brings the card's bytes as they are now, newer than the slots
    /// of plans in the air then, and merging an older slot after it would
    /// put a flight's bytes back over a later flight's. For the same reason
    /// the bytes such a fetch brought (`CardInflight::brought`) are left
    /// out of the slots of flights whose lists were on the queue ahead of
    /// it: the CPU's side holds what the card held after them there. The
    /// rest of their slots is merged, newer than anything merged there
    /// before. (Left out whole, a flight sent before such a fetch would have
    /// had to land the old way, its fetch taking a later count still: one
    /// overflow kept every landing on the old way while flights were in
    /// the air.) Plans land in the line's order, each plan's slot as it was
    /// right behind its own lists, so every merge here is of bytes at least
    /// as new as the CPU's side holds.
    ///
    /// shortcut: all or nothing per landing, and a plan whose pieces overflow
    /// the slots lands the old way for all its pieces, not only the ones
    /// left out.
    fn relay_card_inflight(&self, plans: &[&CardPlan]) -> bool {
        use std::sync::Arc;
        type Piece = (Arc<crate::shadow::Shadow>, usize, usize, usize, u64);
        let mut pieces: Vec<Piece> = Vec::new();
        let last_sent = plans.iter().map(|p| p.sent_as).max();
        let raised_landed = {
            let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let Some(work) = work.as_mut() else {
                return false;
            };
            let dwords = (work.differs.2 / 4) as usize;
            let differs_ptr = work.differs.1 as *const u32;
            let Some(inflight) = work.inflight.as_mut() else {
                return false;
            };
            // SAFETY: the mappings of the results and the tickets. The
            // compares and fetches of these plans have run, and their dwords
            // are given to no other plan before these are done with
            // (`card_done`).
            let (differs, table) = unsafe {
                (
                    std::slice::from_raw_parts(differs_ptr, dwords),
                    std::slice::from_raw_parts((inflight.table.1 as *const u32).add(1), dwords),
                )
            };
            let slots = inflight.fetched.2;
            let mut next_landed = inflight.landed;
            for plan in plans {
                if plan.ranges.is_empty() {
                    continue;
                }
                if !plan.inflight || plan.ranges.iter().any(|r| !r.compared) {
                    return false;
                }
                // Pieces (copy, number) the compare flagged, with their ticket.
                let mut tickets: FastMap<(usize, u32), u32> = FastMap::default();
                let mut flags: Vec<(usize, u32, bool)> = Vec::new();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let at = (r.at + p) as usize;
                        let (Some(&flag), Some(&entry)) = (differs.get(at), table.get(at)) else {
                            return false;
                        };
                        if entry != INFLIGHT_NONE {
                            next_landed = inflight_raise(next_landed, entry);
                        }
                        if flag != 0 {
                            if entry == INFLIGHT_NONE {
                                return false;
                            }
                            if !inflight_gets_slot(entry, plan.inflight_landed, slots) {
                                INFLIGHT_STATS[2].fetch_add(1, Ordering::Relaxed);
                                return false;
                            }
                            tickets.insert((copy, r.span.first + p), entry);
                        }
                        flags.push((copy, r.span.first + p, flag != 0));
                    }
                }
                let fetched = flagged_pieces(&flags);
                let mut seen = FastSet::default();
                for r in &plan.ranges {
                    let copy = Arc::as_ptr(&r.shadow) as usize;
                    for p in 0..r.span.pieces {
                        let piece = r.span.first + p;
                        if !fetched.contains(&(copy, piece)) {
                            continue;
                        }
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo >= hi || !seen.insert((copy, lo, hi)) {
                            continue;
                        }
                        let from = inflight_piece_from(&r.span, p);
                        let Some(&k) = tickets.get(&(copy, piece)) else {
                            return false;
                        };
                        if lo < from || (hi - from) as u64 > INFLIGHT_SLOT {
                            return false;
                        }
                        let slot = inflight.fetched.1 + (k % slots) as usize * INFLIGHT_SLOT as usize;
                        // Bytes a fetch the old way brought after this flight ran.
                        let newer: Vec<(usize, usize)> = inflight
                            .brought
                            .iter()
                            .filter(|b| b.3 >= plan.sent_as && Arc::ptr_eq(&b.0, &r.shadow) && b.1 < hi && b.2 > lo)
                            .map(|b| (b.1, b.2))
                            .collect();
                        for (a, b) in crate::shadow::outside(lo, hi, newer) {
                            pieces.push((r.shadow.clone(), a, b, slot + (a - from), plan.sent_as));
                        }
                    }
                }
            }
            if pieces.is_empty() {
                // No slot reads needed after unlock: commit ticket watermark & brought trim under this same lock.
                inflight.landed = next_landed;
                if let Some(last) = last_sent {
                    inflight.brought.retain(|b| b.3 > last);
                }
                None
            } else {
                Some(next_landed)
            }
        };
        // Outside the lock: no slot of these plans is written over before
        // their tickets are landed below.
        if !pieces.is_empty() {
            let mut title = Vec::new();
            let (mut written, mut bytes) = (0, 0u64);
            for (shadow, lo, hi, at, after) in &pieces {
                // SAFETY: inside the mapping of the slots (checked above); the
                // copy into it ran in the plan's flight, which the card has run.
                let gpu = unsafe { std::slice::from_raw_parts(*at as *const u8, hi - lo) };
                written += shadow.card_merge_relay(*lo, gpu, *after, &mut title);
                bytes += (hi - lo) as u64;
            }
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            INFLIGHT_STATS[0].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            INFLIGHT_STATS[1].fetch_add(bytes, Ordering::Relaxed);
            inflight_tickets_landed(plans, raised_landed);
        }
        for plan in plans {
            for r in &plan.ranges {
                crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
            }
        }
        // The next merge is of a later plan, or a fetch the old way sent now.
        if let Some(last) = last_sent {
            crate::shadow::relay_fetched(last);
        }
        true
    }

    /// queued submissions, on the thread that lands flights: `items` are the first
    /// things of the line, flights the card has run and what follows them.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then, in the line's order, each flight's read-backs, its
    /// bottom-of-pipe writes and the fence signals behind it. Title memory
    /// is complete before the title is told anything.
    fn relay_land(&self, items: Vec<Late>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayLand);
        {
            let flights: Vec<&Flight> = items
                .iter()
                .filter_map(|l| match l {
                    Late::Run(flight) => Some(flight),
                    _ => None,
                })
                .collect();
            if !flights.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    // A removed device's fences read as reached (vkd3d-proton
                    // with its fault report and breadcrumbs off), so these are
                    // every flight the line held, the ones the card finished
                    // before the fault among them: which one it stood in is
                    // not known here, so all are named. (With the fault
                    // report on, fences stay blocked and the wait for the
                    // first unfinished flight names it, [`wait_card`].)
                    say_flights(&flights, "landing at the removal", true);
                    let runs: Vec<&HostList> = flights.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead of {} lists{}",
                        flights.len(),
                        runs.len(),
                        self.removal_data(&runs)
                    ));
                }
                let plans: Vec<&CardPlan> = flights.iter().filter_map(|f| f.card.as_ref()).collect();
                if !plans.is_empty() {
                    self.relay_card_back(&plans, fetch);
                }
                let mut back: Vec<Declared> = Vec::new();
                for flight in &flights {
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                relay_hand_back(&back);
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &flights {
                    release(flight);
                }
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(flights.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        let mut last = 0;
        let mut landed = Vec::new();
        for item in items {
            match item {
                Late::Run(flight) => {
                    last = flight.number;
                    for &i in &flight.order {
                        read_backs(flight.lists[i].host());
                    }
                    if let Some(card) = flight.card {
                        self.card_done(card);
                    }
                    landed.push((flight.lists, flight.order));
                }
                Late::Write(at, what, bytes, _) => what.write(at as *mut u8, bytes),
                Late::Signal(fence, value) => settle_late_signal(fence, value),
            }
        }
        if last > 0 {
            FINISHED.store(last, Ordering::SeqCst);
            presents_landed(last);
        }
        self.log_messages();
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                by_copy,
                lists,
                settling,
                poke,
                landed: kept,
                in_hand,
                ..
            } = &mut *line;
            if !landed.is_empty() {
                let at = std::time::Instant::now();
                kept.extend(landed.into_iter().map(|(lists, order)| (at, lists, order)));
                let waiting: usize = kept.iter().map(|(_, lists, _)| lists.len()).sum();
                LAND_STATS[0].fetch_max(waiting as u64, Ordering::Relaxed);
            }
            in_hand.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            by_copy.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut copy_ranges = Vec::new();
            for item in items.iter() {
                if let Late::Run(flight) = item {
                    *lists += flight.order.len().max(1);
                    for (shadow, r) in &flight.back {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.extend(r.iter().copied());
                        copy_ranges.extend(r.iter().map(|&(a, b)| (owner, a, b)));
                    }
                    ranges.extend(flight.backs.iter().copied());
                    copy_ranges.extend(flight.backs.iter().map(|&(a, b)| (0, a, b)));
                    for (owner, a, b) in closed_in_line(&flight.closed) {
                        ranges.push((a, b));
                        copy_ranges.push((owner, a, b));
                    }
                }
            }
            join_ranges(written, ranges);
            join_copy_ranges(by_copy, copy_ranges);
            in_air_changed(written, by_copy);
            *settling = false;
            // What queues hold is looked at by the helper thread (it takes
            // locks a waiter may hold); the landed lists are reset by the
            // lander ([`lander`]), which this landing's notice wakes: not
            // here, where every settle waits for the landing to end.
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        // Only now, with no lock held and the waiters woken: the drops need
        // neither the line's lock nor the submission lock, and no waiter
        // counts on these objects being gone when it wakes (a settle is for
        // title memory, a fence, a value or the count of lists in the air,
        // all set above; the card's budget figures are read, not waited on).
        if last > 0 {
            bury(last);
        }
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Runs closed lists on the graphics queue and waits for them to land.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        late_threads();
        flush_submit_worker();
        let (submitted, sent) = self.submit(runs, crate::queues::GRAPHICS, [0; 2]);
        self.enqueue_flight(submitted, sent, Vec::new(), Vec::new());
        settle_now(WHY_SYNC);
        for list in runs {
            read_backs(list);
        }
    }

    #[cfg(test)]
    pub(crate) fn execute_on(&self, runs: &[&HostList], queue: usize) {
        late_threads();
        flush_submit_worker();
        let (submitted, sent) = self.submit(runs, queue, [0; 2]);
        self.enqueue_flight(submitted, sent, Vec::new(), Vec::new());
    }

    /// Host queue `queue` runs nothing sent to it from here on before the
    /// other queue has run what is signalled on its fence up to `value` (a
    /// value signalled already): a wait on the queue, unless it was told
    /// to wait for that much before. Counted for `why` (a `WHY_` place of
    /// `crate::queues`) if a wait was put on the queue. Taken under the
    /// lock of [`Host::waited`], so that whatever any thread sends to the
    /// queue after it returns is behind the wait.
    fn order(&self, queue: usize, value: u64, why: usize) -> bool {
        let mut waited = self.waited.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        if value <= waited[queue] || unsafe { self.fences[crate::queues::other(queue)].GetCompletedValue() } >= value {
            return false;
        }
        // SAFETY: our queue and the other queue's fence, at a value whose
        // signal is on that queue.
        if let Err(e) = unsafe { self.queues[queue].Wait(&self.fences[crate::queues::other(queue)], value) } {
            fail(format_args!("a host queue could not be told to wait for the other ({e})"));
        }
        waited[queue] = value;
        crate::queues::waited(queue, why);
        prof::xqueue_wait(why);
        // For the card's clock: the queue stands at this wait once what
        // was sent to it so far has run, until the other reaches `value`.
        if let Some(clock) = self.card_clock() {
            let notify = {
                let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
                let before = state.last[queue].clone();
                state.waits[queue].push_back((before, value));
                state.waits_waiting[queue]
            };
            if notify {
                clock.waits[queue].notify_one();
            }
        }
        true
    }

    /// Records a PIX `SetMarker` onto the host command queue for `kind`.
    pub(crate) fn queue_pix_set_marker(&self, kind: u32, name: &str) {
        let queue = crate::queues::for_kind(kind);
        let _guard = self.pix_queue_events[queue]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: valid host queue; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.queues[queue].SetMarker(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
    }

    fn queue_begin_event_raw(host_queue: &ID3D12CommandQueue, name: &str) {
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: valid host queue; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                host_queue.BeginEvent(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
    }

    fn queue_end_event_raw(host_queue: &ID3D12CommandQueue) {
        // SAFETY: valid host queue with a matching open BeginEvent on this host queue.
        unsafe { host_queue.EndEvent() };
    }

    /// Records a PIX `BeginEvent` onto the host command queue for `kind`,
    /// tracking the scope (or rejected overflow depth) under `owner` in
    /// [`crate::pix::QueueEventStack`].
    pub(crate) fn queue_pix_begin_event(
        &self,
        kind: u32,
        owner: u64,
        name: &str,
    ) -> crate::pix::BeginOutcome {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        stack.begin(owner, name, |n| Self::queue_begin_event_raw(host_queue, n))
    }

    /// Closes the newest open PIX `BeginEvent` owned by `owner` on the host
    /// command queue for `kind`, consuming any rejected overflow depth before
    /// unwinding tracked host scopes.
    pub(crate) fn queue_pix_end_event(&self, kind: u32, owner: u64) {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        stack.end(
            owner,
            |n| Self::queue_begin_event_raw(host_queue, n),
            || Self::queue_end_event_raw(host_queue),
        );
    }

    /// Clears overflow state and closes every open PIX `BeginEvent` owned by a
    /// dropped title queue `owner` on the host command queue for `kind`,
    /// keeping other queues' scopes intact.
    pub(crate) fn queue_pix_drop_owner(&self, kind: u32, owner: u64) {
        let queue = crate::queues::for_kind(kind);
        let host_queue = &self.queues[queue];
        let mut stack = self.pix_queue_events[queue]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        stack.drop_owner(
            owner,
            |n| Self::queue_begin_event_raw(host_queue, n),
            || Self::queue_end_event_raw(host_queue),
        );
    }

    /// Signals host queue `queue`'s fence behind what was sent to it: the
    /// value (`submitted` is the submission lock's).
    fn signal(&self, submitted: &mut [u64; 2], queue: usize) -> windows::core::Result<u64> {
        submitted[queue] += 1;
        let value = submitted[queue];
        // SAFETY: our queue and its fence.
        unsafe { self.queues[queue].Signal(&self.fences[queue], value) }?;
        self.signalled[queue].store(value, Ordering::Release);
        Ok(value)
    }

    /// Sends a submission's `lists` to host queue `queue` and signals its
    /// fence behind them: the value. Counted as sent beside the other
    /// queue's work where that queue has work the card may still run that
    /// this one was not told to wait for (diagnostics).
    fn send_lists(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
    ) -> windows::core::Result<u64> {
        // (None where every list of the submission was left out: then only
        // the signal is sent.)
        if !lists.is_empty() {
            // SAFETY: closed lists and our queue.
            unsafe { self.queues[queue].ExecuteCommandLists(lists) };
        }
        #[cfg(feature = "diagnostics")]
        {
            let other = crate::queues::other(queue);
            let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[queue];
            // SAFETY: a plain query.
            let done = unsafe { self.fences[other].GetCompletedValue() };
            crate::queues::sent(queue, self.signalled[other].load(Ordering::Acquire) > waited.max(done));
        }
        #[cfg(not(feature = "diagnostics"))]
        crate::queues::sent(queue, false);
        self.signal(submitted, queue)
    }

    /// [`Host::send_lists`] in groups: `lists` up to each of `ends` (places
    /// in `lists`, rising, each below its length) go to the queue with the
    /// fence signalled behind them, then the rest as `send_lists` sends
    /// them. The fence values behind the groups that `ends` closes, in
    /// order, and the value behind the last. A group's signal is reached
    /// once the card has run everything sent to the queue up to it: the
    /// mark from which a bottom-of-pipe write at the end of its last list
    /// counts ([`late_met`]).
    fn send_groups(
        &self,
        submitted: &mut [u64; 2],
        queue: usize,
        lists: &[Option<ID3D12CommandList>],
        ends: &[usize],
    ) -> windows::core::Result<(Vec<u64>, u64)> {
        let mut marks = Vec::with_capacity(ends.len());
        let mut start = 0;
        for &end in ends {
            // SAFETY: closed lists and our queue.
            unsafe { self.queues[queue].ExecuteCommandLists(&lists[start..end]) };
            marks.push(self.signal(submitted, queue)?);
            crate::queues::marked(queue);
            start = end;
        }
        let last = self.send_lists(submitted, queue, &lists[start..])?;
        Ok((marks, last))
    }

    /// Whether host queue `of` still has work signalled above `floor` that
    /// the card has not completed, checked without taking the `waited` or line locks.
    fn has_flights(&self, of: usize, floor: u64) -> bool {
        let latest = self.signalled[of].load(Ordering::Acquire);
        if latest <= floor {
            return false;
        }
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        latest > floor.max(done)
    }

    /// The flights of host queue `of` the card may still be running whose
    /// fence value is above `floor`, oldest first, each with what it
    /// touches (`None`: not known), given to `f` under the line's lock,
    /// with the value of `of`'s fence the other queue was told to wait for
    /// so far ([`Host::order`]). `None` if there are none.
    fn flights<R>(&self, of: usize, floor: u64, f: impl FnOnce(&[(u64, Option<&Touch>)], u64) -> R) -> Option<R> {
        let latest = self.signalled[of].load(Ordering::Acquire);
        let waited = self.waited.lock().unwrap_or_else(|e| e.into_inner())[crate::queues::other(of)];
        // SAFETY: a plain query.
        let done = unsafe { self.fences[of].GetCompletedValue() };
        let floor = floor.max(done);
        if latest <= floor {
            return None;
        }
        let line = line();
        let flights: Vec<(u64, Option<&Touch>)> = line
            .line
            .iter()
            .filter_map(|item| match item {
                Late::Run(flight) if flight.queue == of && flight.fence > floor => Some((flight.fence, flight.touch_ref())),
                _ => None,
            })
            .collect();
        if flights.is_empty() {
            return None;
        }
        Some(f(&flights, waited))
    }

    /// Before a send of the layer's to the graphics queue (title bytes,
    /// textures, tile mappings, copies on the card): behind every compute
    /// flight in the air, as what the title's shaders read through views
    /// picked from a heap is not tracked. Counted as a send if `touches`
    /// says a flight names what it writes, else as could not tell, by the
    /// send's `kind` (a `SEND_` place of `crate::queues`). The send is
    /// marked for the compute queue's lists ([`Host::sends_signal`]).
    fn graphics_send(&self, kind: usize, touches: impl Fn(&Touch) -> bool) {
        self.sends_made.store(true, Ordering::Relaxed);
        let decided = self.flights(crate::queues::COMPUTE, 0, |flights, waited| {
            let live: Vec<_> = flights.iter().filter(|f| f.0 > waited).collect();
            let latest = live.last()?.0;
            Some((latest, live.iter().any(|(_, t)| t.is_none_or(&touches))))
        });
        if let Some(Some((latest, named))) = decided {
            let why = if named { crate::queues::WHY_SEND } else { crate::queues::WHY_UNTOLD };
            if self.order(crate::queues::GRAPHICS, latest, why) && !named {
                crate::queues::untold_send(kind);
            }
        }
    }

    /// After a submission's sends to the graphics queue (if it made any):
    /// the graphics queue's fence is signalled behind them, and the value is
    /// what every compute queue submission from here on goes behind
    /// ([`Host::compute_lists`]), whatever ran on the graphics queue after
    /// it.
    fn sends_signal(&self, submitted: &mut [u64; 2]) {
        if !self.sends_made.swap(false, Ordering::Relaxed) {
            return;
        }
        match self.signal(submitted, crate::queues::GRAPHICS) {
            Ok(value) => {
                self.sends_at.store(value, Ordering::Release);
                self.card_sent_on(crate::queues::GRAPHICS, &self.fences[crate::queues::GRAPHICS], value);
            }
            Err(e) => fail(format_args!("the sends to the graphics queue could not be followed by a signal ({e})")),
        }
    }

    /// Tile mappings of reserved buffers (`crate::sparse`) go to the
    /// graphics queue ahead of the submission's lists: `send` puts them on
    /// the queue it is given. With `unmaps` (mappings taken out) the queue
    /// goes behind every copy-queue write sent so far and every compute
    /// flight ([`Host::behind_copies`], [`Host::graphics_send`]): a list
    /// that holds nothing of the tiles may still read or write them there.
    /// New mappings need no wait: nothing sent before them reaches their
    /// tiles. Either way the send is marked, so that every compute submission
    /// from here on goes behind it ([`Host::sends_signal`]).
    pub(crate) fn tiles_send(&self, unmaps: bool, send: impl FnOnce(&ID3D12CommandQueue)) {
        Self::send_tile_mappings(
            unmaps,
            || self.behind_copies(crate::queues::GRAPHICS),
            || self.graphics_send(crate::queues::SEND_TILES, |_| false),
            || self.sends_made.store(true, Ordering::Relaxed),
            || send(&self.queues[crate::queues::GRAPHICS]),
        );
    }

    fn send_tile_mappings(
        unmaps: bool,
        wait_for_copies: impl FnOnce(),
        order_graphics_send: impl FnOnce(),
        mark_graphics_send: impl FnOnce(),
        send: impl FnOnce(),
    ) {
        if unmaps {
            wait_for_copies();
            order_graphics_send();
        } else {
            mark_graphics_send();
        }
        send();
    }

    /// A send mapped chunks of the pieces' buffers on the graphics queue
    /// (`crate::sparse::send`, under the submission lock): a fence of
    /// their own is signalled behind them there, for the copy queue
    /// ([`Host::copies_behind_tiles`]). The queues' own fences are left to
    /// the submissions.
    pub(crate) fn geometry_tiles_sent(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed) + 1;
        // SAFETY: our queue and a fence of ours.
        if let Err(e) = unsafe { self.queues[crate::queues::GRAPHICS].Signal(&self.tiles_fence, value) } {
            fail(format_args!("the tile mappings' fence could not be signalled on the graphics queue ({e})"));
        }
        self.tiles_sent.store(value, Ordering::Relaxed);
    }

    /// The copy queue runs nothing sent to it from here on before the
    /// graphics queue has mapped every chunk of the pieces' buffers whose
    /// mapping was sent to it so far: a wait on the copy queue for the mappings' fence,
    /// unless it waits for that much already or the fence has reached it.
    /// Under the submission lock, as the sends are. No queue waits for
    /// what is sent after its own wait: the fence's signal is on the
    /// graphics queue before this wait is on the copy queue, and a host
    /// queue's wait for the copy queue ([`Host::behind_copies`]) is for a
    /// signal the copy queue got before or gets behind this.
    fn copies_behind_tiles(&self) {
        let value = self.tiles_sent.load(Ordering::Relaxed);
        if value <= self.tiles_waited.load(Ordering::Relaxed) {
            return;
        }
        self.tiles_waited.store(value, Ordering::Relaxed);
        // SAFETY: a plain query.
        if unsafe { self.tiles_fence.GetCompletedValue() } >= value {
            return;
        }
        // SAFETY: our queue and a fence of ours, at a value whose signal is
        // on the graphics queue.
        if let Err(e) = unsafe { self.copy_queue.Wait(&self.tiles_fence, value) } {
            fail(format_args!("the copy queue could not be told to wait for the tile mappings ({e})"));
        }
        crate::pieces::copies_waited();
    }

    /// The title's waits put a submission to host queue `queue` behind the
    /// flights `after` names (per host queue, [`Host::execute_late`]): the
    /// other queue's fence value its work is behind by the title's waits,
    /// this one's or an earlier one's on the same queue. What is above it
    /// on the other queue the title left unordered against this submission.
    fn title_ordered(&self, queue: usize, after: [u64; 2]) -> u64 {
        let other = after[crate::queues::other(queue)];
        self.ordered[queue].fetch_max(other, Ordering::AcqRel).max(other)
    }

    /// Before a graphics queue submission's lists (what they touch `g`) go
    /// to the card: behind each compute flight in the air they share
    /// something with ([`meet`]), behind every compute flight if the
    /// layer takes a texture a flight may read through a view picked from
    /// a heap to a copy layout ([`untold`]), and behind a compute flight
    /// whose copy back takes a texture to a copy layout that the lists may
    /// reach so ([`bracketed`]). `floor` is the compute queue's fence value
    /// the title's waits put them behind ([`Host::title_ordered`]).
    fn graphics_lists(&self, g: &Touch, floor: u64) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let Some((shared, untold)) =
            self.flights(COMPUTE, floor, |flights, waited| across(GRAPHICS, g, flights, waited, floor))
        else {
            return;
        };
        self.order(GRAPHICS, shared, crate::queues::WHY_SHARED);
        if let Some((latest, found)) = untold {
            let waited = self.order(GRAPHICS, latest, crate::queues::WHY_UNTOLD);
            crate::queues::untold_textures(GRAPHICS, found, waited);
        }
    }

    /// Before a compute queue submission's lists (what they touch `c`) go
    /// to the card: behind what they need of the graphics queue, and no
    /// more. One wait, for the furthest of
    /// - `title`, the graphics queue's fence value behind the list that
    ///   ends at the bottom-of-pipe write that met the title's value waits
    ///   before them (the flight's own if the write did not end its list);
    /// - with `setup` (a title list with a wait for earlier work), all sent
    ///   to the graphics queue so far;
    /// - the layer's last sends ([`Host::sends_signal`]): its own, or an
    ///   earlier submission's;
    /// - each graphics flight in the air they share something with
    ///   ([`meet`]), every one if the layer takes a texture a flight may
    ///   read through a view picked from a heap to a copy layout
    ///   ([`untold`]), and one whose copy back takes a texture to a copy
    ///   layout that the lists may reach so ([`bracketed`]);
    ///
    /// counted for the reason that asked the furthest (the title's first on
    /// a tie, then a setup list's, the sends', what both touch). `floor` is
    /// the graphics queue's fence value the title's waits put them behind
    /// ([`Host::title_ordered`]).
    fn compute_lists(&self, c: Option<&Touch>, title: u64, floor: u64, setup: bool) {
        use crate::queues::{COMPUTE, GRAPHICS};
        let mut need = (title, crate::queues::WHY_TITLE);
        let mut raise = |value: u64, why: usize| {
            if value > need.0 {
                need = (value, why);
            }
        };
        if setup {
            raise(self.signalled[GRAPHICS].load(Ordering::Acquire), crate::queues::WHY_SETUP);
        }
        raise(self.sends_at.load(Ordering::Acquire), crate::queues::WHY_SEND);
        let mut found = [0; 2];
        if let Some(c) = c
            && let Some((shared, untold)) = self.flights(GRAPHICS, floor, |flights, waited| across(COMPUTE, c, flights, waited, floor))
        {
            raise(shared, crate::queues::WHY_SHARED);
            if let Some((latest, textures)) = untold {
                raise(latest, crate::queues::WHY_UNTOLD);
                found = textures;
            }
        }
        let (value, why) = need;
        let waited = self.order(COMPUTE, value, why) && why == crate::queues::WHY_UNTOLD;
        if found != [0; 2] {
            crate::queues::untold_textures(COMPUTE, found, waited);
        }
    }

    /// A compute queue submission's lists go behind the relay's last fetch
    /// of card copies' pieces on the graphics queue, if the card has not run
    /// it: a wait on the relay's own fence. Called with [`QUEUE_ORDER`] held
    /// up to the lists' `ExecuteCommandLists`, so that a fetch is either
    /// behind them (it waits for every compute flight sent before it) or ahead
    /// of them. (Not in the card's clock's waits: the compute queue counts as
    /// running while it stands there.)
    fn behind_fetch(&self, mark: &mut Option<FetchMark>) {
        let Some(m) = mark.as_mut().filter(|m| m.told < m.value) else { return };
        m.told = m.value;
        // SAFETY: a plain query.
        if unsafe { m.fence.GetCompletedValue() } >= m.value {
            return;
        }
        // SAFETY: our queue and the relay's fence, at a value whose signal
        // is on the graphics queue.
        if let Err(e) = unsafe { self.queues[crate::queues::COMPUTE].Wait(&m.fence, m.value) } {
            fail(format_args!("the compute queue could not be told to wait for the relay's fetch ({e})"));
        }
        crate::queues::waited(crate::queues::COMPUTE, crate::queues::WHY_FETCH);
    }

    /// A queue's submission with queued submissions: the host lists `lists`, taken
    /// from the title's, go to the card in `order` on host queue `queue`
    /// (`crate::queues`), behind the flights whose fence values `after`
    /// names per host queue (the title's value waits before them met by
    /// those flights' bottom-of-pipe writes), and are not waited for.
    /// They join the line of flights and are settled, with the others in
    /// the air, at the next point where what they do can be observed
    /// (queued submissions lists those points); their host lists are reset and kept
    /// for reuse then, as a queue does for the lists it ran.
    pub(crate) fn execute_late(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return;
        }
        late_threads();
        {
            let mut q = SUBMIT_QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
            q.items.push_back(SubmitItem::Run { lists, order, queue, after });
        }
        SUBMIT_QUEUE.1.notify_one();
    }

    fn execute_late_now(&self, mut lists: Vec<crate::list::Detached>, order: Vec<usize>, queue: usize, after: [u64; 2]) {
        {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            // SAFETY: detach transferred ownership; the flight holds the
            // recordings until its fence, then recycles them.
            let skipped = unsafe { coalesce_alias_reads(&runs, lists.len()) };
            if skipped > 0 {
                crate::formatviews::add(crate::formatviews::N::Skipped, skipped as u64);
            }
        }
        // A heavy call goes as up to three submissions, each sent once it is
        // prepared, so the card runs one while the next is prepared. Each is
        // a submission as any of the title's own calls: a later one is
        // prepared after the earlier are sent, and what that changes (its
        // copies and refreshes come after the earlier lists' writes, as on
        // the console, where the lists run in order) is what any two
        // submissions are ordered and settled for.
        let cuts = send_cuts(&lists, &order);
        let mut groups: Vec<_> = cuts.iter().rev().map(|&cut| lists.split_off(cut)).collect();
        groups.push(lists);
        let mut order = Some(order);
        while let Some(lists) = groups.pop() {
            let order = order.take().filter(|_| cuts.is_empty()).unwrap_or_else(|| (0..lists.len()).collect());
            let (submitted, sent) = {
                let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
                self.submit(&runs, queue, after)
            };
            self.enqueue_flight(submitted, sent, lists, order);
        }
        // (The lists of landed flights are reset by the lander, which each
        // landing wakes: not here, on the thread the frame waits for, nor
        // on the relay, whose landings every settle waits for.)
    }

    fn enqueue_flight(
        &self,
        submitted: std::sync::MutexGuard<'_, [u64; 2]>,
        sent: Sent,
        lists: Vec<crate::list::Detached>,
        order: Vec<usize>,
    ) {
        let (most, has_writes) = {
            let mut line = line();
            let Line { line: items, written, by_copy, lists: flying, poke, .. } = &mut *line;
            join_ranges(
                written,
                sent.back
                    .iter()
                    .flat_map(|(_, ranges)| ranges.iter().copied())
                    .chain(sent.backs.iter().copied())
                    .chain(closed_in_line(&sent.closed).map(|(_, a, b)| (a, b))),
            );
            join_copy_ranges(
                by_copy,
                sent.back
                    .iter()
                    .flat_map(|(shadow, ranges)| {
                        let owner = std::sync::Arc::as_ptr(shadow) as usize;
                        ranges.iter().map(move |&(a, b)| (owner, a, b))
                    })
                    .chain(sent.backs.iter().map(|&(a, b)| (0, a, b)))
                    .chain(closed_in_line(&sent.closed)),
            );
            in_air_changed(written, by_copy);
            *flying += order.len().max(1);
            items.push(Late::Run(Flight {
                number: sent.number,
                copy_done: sent.copy_done,
                queue: sent.queue,
                fence: sent.fence,
                lists,
                order,
                card: sent.card,
                back: sent.back,
                closed: sent.closed,
                backs: sent.backs,
                touch: sent.touch,
            }));
            let has_writes = !sent.writes.is_empty();
            items.extend(sent.writes.into_iter().map(|(at, what, bytes, mark)| Late::Write(at, what, bytes, mark)));
            if has_writes {
                *poke = true;
            }
            (*flying >= LATE_MOST, has_writes)
        };
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        // The flight is on `line` in submission order; drop the submission
        // lock before any backpressure wait so other queues / presents are
        // not stalled behind `LATE_MOST`.
        drop(submitted);
        RELAY_MOVED.notify_one();
        if has_writes {
            LINE_MOVED.notify_one();
        }
        if most {
            // Until there are fewer, not until there are none.
            relay_wait(WHY_MOST, false, |line| line.lists < LATE_MOST);
        } else if !has_writes {
            LINE_MOVED.notify_one();
        }
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight: not waited for, settled with the
    /// others. `textures` are the title textures the copy or plane draws
    /// read (and bracket if needed), so any active compute flight touching
    /// them finishes before the present copy runs. The caller keeps the
    /// list and does not reset it before the submission whose number comes
    /// back has finished ([`FINISHED`]).
    fn execute_own(&self, list: &HostList, textures: impl IntoIterator<Item = usize>) -> u64 {
        late_threads();
        flush_submit_worker();
        let active = enter_submit_guard();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        let was_working = working(true);
        submitting(1, 1);
        let number = active.advance_started();
        crate::queues::submitted(crate::queues::GRAPHICS);
        self.object_send(number);
        let from = submitted[crate::queues::GRAPHICS];
        let mut touch = Touch { from, ..Touch::default() };
        if self.signalled[crate::queues::COMPUTE].load(Ordering::Acquire) > 0 {
            for key in textures {
                touch.textures.insert(key, TexUse { write: false, bracket: true });
            }
            self.graphics_lists(&touch, 0);
        }
        let fence = self.send_lists(&mut submitted, crate::queues::GRAPHICS, &[list.list.cast().ok()]);
        let fence = match fence {
            Ok(fence) => fence,
            Err(e) => fail(format_args!("the present's copy could not be sent and followed by a signal ({e})")),
        };
        self.card_sent_on(crate::queues::GRAPHICS, &self.fences[crate::queues::GRAPHICS], fence);
        submitting(0, 0);
        working(was_working);
        {
            let mut line = line();
            line.lists += 1;
            line.line.push(Late::Run(Flight {
                copy_done: 0,
                number,
                queue: crate::queues::GRAPHICS,
                fence,
                lists: Vec::new(),
                order: Vec::new(),
                card: None,
                back: Vec::new(),
                closed: Vec::new(),
                backs: Vec::new(),
                touch: Some(FlightTouch::Ready(Box::new(touch))),
            }));
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        number
    }

    /// Runs [`sweep`] on [`relay_worker`] after landing flights: immediately
    /// when no flights remain in the air, or after [`SWEEP_SETTLE_MS`] while
    /// flights stay in the air.
    fn sweep(&self) {
        tick();
        let behind = flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        // When flights stay in the air beyond `SWEEP_SETTLE_MS`, run sweep
        // without draining the GPU pipeline: stage::sweep and shadow::let_go_idle
        // guard in-flight resources via IDLE_FRAMES, refcounts, and deferred
        // retirement (`retire_release`).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        if should_sweep_before_submit(behind, now, SWEPT.load(Ordering::Relaxed)) {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
    }

    /// Waits until the thread that lands flights ([`relay_worker`]) has
    /// landed everything in the air and nothing is being landed.
    /// Every point that settled the flights comes here, so each still sees
    /// title memory, fences and bottom-of-pipe values as after a settle.
    /// `submitted` is the submission lock's value (held by the caller; the
    /// landing thread never takes it); `why` one of the `WHY_` places.
    /// Nothing happens if nothing flies.
    fn settle(&self, _submitted: &mut [u64; 2], why: usize) {
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
        relay_wait(why, true, |line| line.line.is_empty() && !line.settling);
        PLANNED.with(|p| p.borrow_mut().clear());
    }

    /// Prepares and sends `runs` to host queue `queue` behind the flights
    /// `after` names, returning the submission lock and what the relay needs
    /// to land once they have run.
    fn submit<'a>(
        &'a self,
        runs: &[&HostList],
        queue: usize,
        after: [u64; 2],
    ) -> (std::sync::MutexGuard<'a, [u64; 2]>, Sent) {
        let active = enter_submit_guard();
        let mut prof_t = prof::now();
        prof::submitted(queue);

        // Apply deferred staged-descriptor and buffer touches once per unique
        // key across all lists in this submission BEFORE `OPEN_USES` (which
        // uploads open-locked `bufobj`s noted by `Shadow::refresh`),
        // `plan_card_order` (which inspects `Step::Refresh` / `Step::GpuWrite`),
        // `ask_once`, `run_deferred`, and `Touch::of`.
        {
            #[derive(Default)]
            struct TouchScratch {
                seen: FastSet<crate::descriptor::stage::DeferredTouch>,
                buf_seen: FastSet<(usize, u64, u64, u8)>,
                slow_bufs: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64, bool)>,
                slow: Vec<BufferTouch>,
            }
            thread_local! {
                static TOUCH_SCRATCH: std::cell::RefCell<TouchScratch> = std::cell::RefCell::new(TouchScratch::default());
            }
            TOUCH_SCRATCH.with(|cell| {
                let s = &mut *cell.borrow_mut();
                let mut seen_cleared = false;
                let mut buf_cleared = false;
                let dedup = runs.len() > 1;
                for list in runs {
                    s.slow_bufs.clear();
                    s.slow.clear();
                    {
                        let mut touches = list.deferred_touches.borrow_mut();
                        let mut buf_touches = list.buffer_touches.borrow_mut();
                        if touches.is_empty() && buf_touches.is_empty() {
                            continue;
                        }
                        let mut deferred = list.deferred();
                        if !touches.is_empty() {
                            if dedup && !seen_cleared {
                                s.seen.reuse();
                                seen_cleared = true;
                            }
                            let mut named = list.named.borrow_mut();
                            let len = touches.len();
                            let mut last_owned_buf = 0usize;
                            for i in 0..len {
                                #[cfg(target_arch = "x86_64")]
                                if i + 4 < len {
                                    let p = (touches[i + 4].0 & !7) as *const i8;
                                    unsafe {
                                        std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0);
                                        std::arch::x86_64::_mm_prefetch(p.add(64), std::arch::x86_64::_MM_HINT_T0);
                                    }
                                }
                                let touch = touches[i];
                                if !dedup || s.seen.insert(touch) {
                                    // SAFETY: `list`'s `stage::Live` guard stays alive until after
                                    // this submission finishes on the GPU.
                                    match unsafe { touch.resolve() } {
                                        crate::descriptor::stage::ResolvedTouch::OwnedBuf(shadow) => {
                                            let copy = std::sync::Arc::as_ptr(shadow) as usize;
                                            if copy != last_owned_buf {
                                                last_owned_buf = copy;
                                                deferred.hold_copy_slot(copy, || shadow.clone());
                                                if let Some(object) = shadow.open_uploaded() {
                                                    deferred.note_open_use(list, object);
                                                }
                                            }
                                        }
                                        crate::descriptor::stage::ResolvedTouch::SlowBuf(shadow, address, len, gpu_write) => {
                                            s.slow_bufs.push((shadow.clone(), address, len, gpu_write));
                                        }
                                        crate::descriptor::stage::ResolvedTouch::Tex(resource, copy, is_uav) => {
                                            const SHADER_READ: u32 = 0x40 | 0x80;
                                            const UNORDERED_ACCESS: u32 = 0x8;
                                            let wanted = if is_uav { UNORDERED_ACCESS } else { SHADER_READ };
                                            if is_uav && crate::copyback::writes(legal_for(copy.flags(), wanted)) {
                                                deferred.wrote.entry(resource as usize).or_insert_with(|| copy.clone());
                                            }
                                            let class = use_class(wanted);
                                            let n = named
                                                .entry(std::sync::Arc::as_ptr(copy) as usize)
                                                .or_insert_with(|| Named::of(copy));
                                            if std::mem::replace(&mut n.last, class) != class {
                                                n.seen = 0;
                                            }
                                            n.seen |= wanted;
                                            n.write |= is_uav;
                                            n.revision += u64::from(is_uav);
                                        }
                                        crate::descriptor::stage::ResolvedTouch::None => {}
                                    }
                                }
                            }
                            touches.clear();
                        }
                        if !buf_touches.is_empty() {
                            if !buf_cleared {
                                s.buf_seen.reuse();
                                buf_cleared = true;
                            }
                            for t in buf_touches.drain(..) {
                                let ptr = std::sync::Arc::as_ptr(&t.shadow) as usize;
                                let only_held = t.shadow.only_held();
                                let key = if only_held && t.kind != 2 { (ptr, 0, 0, 0) } else { (ptr, t.address, t.len, t.kind) };
                                if !s.buf_seen.insert(key) {
                                    continue;
                                }
                                if only_held && t.kind != 2 {
                                    if let Some(object) = t.shadow.open_uploaded() {
                                        deferred.note_open_use(list, object);
                                    }
                                    deferred.hold_copy_slot(ptr, || t.shadow);
                                } else {
                                    s.slow.push(t);
                                }
                            }
                        }
                    }
                    for (shadow, address, len, gpu_write) in s.slow_bufs.drain(..) {
                        if shadow.only_held() {
                            shadow.owned_use(list, address, len);
                        } else {
                            shadow.refresh(list, address, len);
                        }
                        if gpu_write {
                            shadow.gpu_writes(list, address, len);
                        }
                    }
                    for t in s.slow.drain(..) {
                        match t.kind {
                            1 => t.shadow.refresh_exact(list, t.address, t.len),
                            2 => {
                                t.shadow.refresh(list, t.address, t.len);
                                t.shadow.gpu_writes(list, t.address, t.len);
                            }
                            _ => t.shadow.refresh(list, t.address, t.len),
                        }
                    }
                }
            });
        }

        // Buffer objects (`crate::bufobj`) used under an open write lock:
        // upload their current title bytes via WC `memcpy` (`owned_upload`)
        // BEFORE taking `self.submitted`, so concurrent submissions on other
        // queues / presents are not serialized behind these copies. Each
        // object goes up once per submission; `send_buffer_uploads` drains
        // `OWNED_SENDS` onto the copy queue ahead of the lists.
        let mut had_open_uses = false;
        if runs.iter().any(|l| l.has_open_uses.get()) {
            thread_local! {
                static SENT_OBJECTS: std::cell::RefCell<FastSet<usize>> = std::cell::RefCell::new(FastSet::default());
            }
            SENT_OBJECTS.with(|cell| {
                let mut sent_objects = cell.borrow_mut();
                sent_objects.reuse();
                for l in runs {
                    if !l.has_open_uses.get() {
                        continue;
                    }
                    let used = l.take_open_uses();
                    if !used.is_empty() {
                        had_open_uses = true;
                    }
                    for object in used.iter().filter(|o| o.in_class()) {
                        if !sent_objects.insert(std::sync::Arc::as_ptr(object) as usize) {
                            continue;
                        }
                        crate::bufobj::lock_event(object);
                        let (how, bytes) = match object.open_span() {
                            Some((ptr, size)) => (crate::shadow::object_written_range(object, ptr, size), size as u64),
                            None => (crate::shadow::object_written(object), object.len as u64),
                        };
                        if matches!(how, crate::bufobj::Closed::Sent) {
                            crate::bufobj::sent_at_submission(bytes);
                        }
                    }
                    #[cfg(feature = "diagnostics")]
                    if !used.is_empty() {
                        crate::bufobj::submitting(used);
                    }
                }
            });
        }
        prof::mark(prof::OPEN_USES, &mut prof_t);

        // The title's freed view slots whose lists have finished go back to its pool
        // outside `self.submitted` so descriptor mirroring does not stall submitters.
        crate::slotfree::send();
        #[cfg(feature = "diagnostics")]
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        // Diagnostics: the phases of the submission (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Begin);
        // One submission at a time from preparation to copy-back: snapshots
        // and the ranges shaders write are per host copy, not per submission.
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        prof::mark(prof::LOCK, &mut prof_t);
        #[cfg(feature = "diagnostics")]
        let locked = std::time::Instant::now();
        let was_working = working(true);
        submitting(1, runs.len());
        // Flights in the air: settle only if preparing this submission reads
        // what they write.
        if let Some(why) = plan_card_order(runs) {
            if why == WHY_READ {
                #[cfg(feature = "diagnostics")]
                let read_settle = ReadSettle::begin(runs);
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, true, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                #[cfg(feature = "diagnostics")]
                read_settle.end();
            } else {
                self.settle(&mut submitted, why);
            }
        }
        prof::mark(prof::SETTLE, &mut prof_t);
        let behind = flying();
        if !behind {
            PLANNED.with(|p| p.borrow_mut().clear());
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        let this_submission = active.advance_started();
        // The graphics queue's work of this submission (its sends, and its
        // lists if they run there) goes behind a compute flight the title's
        // value waits before it wait for. Otherwise it waits for compute
        // flights only where a send or the lists touch what they touch
        // ([`Host::graphics_send`], [`Host::graphics_lists`]). Compute
        // lists go behind the graphics queue's work they need, and no more
        // ([`Host::compute_lists`]).
        if queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, after[crate::queues::COMPUTE], crate::queues::WHY_TITLE);
        }
        let floor = self.title_ordered(queue, after);
        crate::queues::submitted(queue);
        // A title list with a wait for earlier work (its setup lists): the
        // submission goes behind everything submitted before it on both
        // host queues (on the compute queue at [`Host::compute_lists`]); on
        // its own queue the wait is the list's, recorded anew where the
        // list was submitted before with no reset ([`Host::sync_list`]).
        let setup = runs.iter().any(|r| r.repeat().syncs);
        for r in runs {
            let repeat = r.repeat();
            if repeat.again {
                crate::queues::repeated(queue, repeat.syncs, repeat.worked);
            }
        }
        if setup && queue == crate::queues::GRAPHICS {
            self.order(crate::queues::GRAPHICS, submitted[crate::queues::COMPUTE], crate::queues::WHY_SETUP);
        }
        // Uploads into title texture objects at the title's events
        // (`crate::texevents`, the video planes): on the queue ahead of
        // every list of this submission.
        self.object_send(this_submission);
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        prof::mark(prof::SWEEP, &mut prof_t);
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let (lock, before) = ((locked - called).as_micros() as u64, (started - locked).as_micros() as u64);
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        // Reuse the submitting thread's `Batch` and per-submission `Vec`s across submissions.
        #[derive(Default)]
        struct SubmitScratch {
            batch: Batch,
            lists: Vec<Option<ID3D12CommandList>>,
            ends: Vec<usize>,
            groups_of: Vec<usize>,
            run_flags: Vec<DeferredFlags>,
        }
        thread_local! {
            static SUBMIT_POOL: std::cell::RefCell<SubmitScratch> = std::cell::RefCell::new(SubmitScratch::default());
        }
        let SubmitScratch { mut batch, mut lists, mut ends, mut groups_of, mut run_flags } =
            SUBMIT_POOL.with(|b| std::mem::take(&mut *b.borrow_mut()));
        lists.clear();
        ends.clear();
        groups_of.clear();
        run_flags.clear();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (one run showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        crate::vmcalls::set(crate::vmcalls::Phase::AskOnce);
        // One write-watch asking for everything the submission refreshes
        // (`crate::watch::ask_once`): per copy, the span of its refreshed
        // ranges.
        {
            thread_local! {
                static ASK_SCRATCH: std::cell::RefCell<(FastMap<usize, (usize, usize)>, Vec<(usize, usize)>)> =
                    std::cell::RefCell::new((FastMap::default(), Vec::new()));
            }
            ASK_SCRATCH.with(|cell| {
                let (spans, ranges) = &mut *cell.borrow_mut();
                spans.reuse();
                ranges.reuse();
                let mut add_span = |shadow: &std::sync::Arc<crate::shadow::Shadow>, a: usize, b: usize| {
                    if shadow.unwatched() {
                        return;
                    }
                    let span = spans.entry(std::sync::Arc::as_ptr(shadow) as usize).or_insert((a, b));
                    *span = (span.0.min(a), span.1.max(b));
                };
                for list in runs {
                    for step in &list.deferred().copies {
                        if let Step::Refresh(shadow, address, len) = step {
                            add_span(shadow, *address, *address + *len);
                        }
                    }
                }
                // The sources of steps done on the card ([`copy_late`],
                // [`refresh_late`]): whether the title wrote them under the
                // flights' writes is told by this asking.
                PLANNED.with(|p| {
                    for planned in p.borrow().values() {
                        match planned {
                            Planned::Copy(source, _, src, len, _) => add_span(source, *src, *src + *len),
                            Planned::Refresh(pieces) => {
                                for (w, a, b) in pieces {
                                    add_span(w, *a, *b);
                                }
                            }
                            Planned::Fill(shadow, _, _, _, _, from, to) => add_span(shadow, *from, *to),
                            Planned::Wait(..) => {}
                        }
                    }
                });
                ranges.extend(spans.values().copied());
                crate::watch::ask_once(ranges);
                // Steps planned for the card whose source the title wrote under
                // the flights' writes: off the plan, and if that blocks the
                // submission now, the wait it would have had before its steps
                // (only for the flights that write what it reads), and the
                // asking again (the landing wrote title memory).
                if recheck_plan() && late_blocked(runs) == Some(WHY_READ) {
                    let settling = std::time::Instant::now();
                    {
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                        relay_wait(WHY_READ, true, |line| blocked_by(&line.written, &line.by_copy, runs, false).is_none());
                    }
                    let waited = settling.elapsed();
                    CARD_ORDER[7].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                    settled += waited;
                    crate::watch::ask_once(ranges);
                }
                // Behind flights: the title wrote memory that a flight's shaders
                // may write too, and this submission refreshes it. The flights
                // are settled, and the asking made again: the copy-back wrote
                // title memory, which other copies of it must see.
                if behind && stale_under_flights(runs) {
                    let settling = std::time::Instant::now();
                    self.settle(&mut submitted, WHY_STALE);
                    settled += settling.elapsed();
                    crate::watch::ask_once(ranges);
                }
            });
        }
        crate::vmcalls::set(crate::vmcalls::Phase::Refresh);
        prof::mark(prof::ASK_ONCE, &mut prof_t);
        let mut noted = PreludeNotes::default();
        let mut card_fills: Vec<CardFill> = Vec::new();
        // All participating steps must be unconditional VRAM copies with
        // disjoint, managed physical destinations. Otherwise keep every merge.
        let mut direct = if had_open_uses {
            Vec::new()
        } else {
            direct_overwrites(runs, &self.device).unwrap_or_default()
        };
        let any_waits = PLANNED.with(|p| p.borrow().values().any(|v| matches!(v, Planned::Wait(..))));
        for (i, list) in runs.iter().enumerate() {
            // Fills of this list to be done on the CPU once the flights
            // that write their bytes have landed ([`fill_late`]): waited
            // for here, with no list's steps under way.
            if any_waits {
                let waits: Vec<(usize, usize)> = PLANNED.with(|p| {
                    p.borrow().values().filter_map(|v| match v {
                        &Planned::Wait(l, a, b) if l == i => Some((a, b)),
                        _ => None,
                    }).collect()
                });
                if !waits.is_empty() {
                    let met = |line: &Line| waits.iter().any(|&(a, b)| touches(&line.written, a, b));
                    if met(&line()) {
                        let waiting = std::time::Instant::now();
                        {
                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RelayWait);
                            relay_wait(WHY_READ, true, |line| !met(line));
                        }
                        let waited = waiting.elapsed();
                        FILL_LATE[1].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[2].fetch_add(waited.as_micros() as u64, Ordering::Relaxed);
                        settled += waited;
                    }
                }
            }
            let flags = list.run_deferred(&mut batch, !direct.is_empty(), &mut card_fills);
            run_flags.push(flags);
            let repeat = list.repeat();
            if repeat.again
                && repeat.syncs
                && let Some(sync) = self.sync_list(this_submission, queue)
            {
                lists.push(Some(sync));
            }
            // A list given back with nothing recorded since (that of a
            // title list submitted again with no reset) is not run: its
            // allocator may have been reset since.
            if list.released() {
                crate::allocators::skipped();
            } else if !crate::pix::capturing()
                && list.is_title()
                && !flags.had_deferred
                && list.skippable_after_steps()
            {
                // Only skip empty title-owned command lists (never internal layer
                // lists such as present(), rt, capture, or passrec, which record
                // directly onto the host list without touching `deferred`). Kept
                // in `runs` for normal allocator reset.
                #[cfg(feature = "diagnostics")]
                crate::allocators::skipped_untouched();
            } else {
                // Its title barriers run, in this order: the layouts they
                // leave are the textures' from here.
                list.layouts_submitted(queue);
                lists.push(Some(ID3D12CommandList::from(list.list.clone())));
            }
            // A list that ends at a bottom-of-pipe value write a queue may
            // wait for ends a group: the fence is signalled behind it, and
            // the write counts from there, not from the end of the flight.
            groups_of.push(ends.len());
            if flags.ends_at_write {
                ends.push(lists.len());
            }
        }
        // Copies of the textures the title reads by raw address
        // (`crate::copyback`), behind the lists that wrote them; every
        // host texture's layouts are as the lists leave them.
        if let Some(behind) = crate::copyback::behind(self, runs, this_submission, &mut noted.moves, &direct) {
            lists.push(Some(behind));
        } else if !direct.is_empty() {
            // The side list could not be recorded. No GPU command has
            // been submitted; restore the usual refresh and preimage.
            direct.clear();
            for (i, list) in runs.iter().enumerate() {
                run_flags[i] = list.run_deferred(&mut batch, false, &mut card_fills);
            }
        }
        if !card_fills.is_empty() {
            noted.read.extend(card_fills.iter().map(|(_, _, shadow, _, _)| std::sync::Arc::as_ptr(shadow) as usize));
            let alloc_kind = if queue == crate::queues::COMPUTE { crate::allocators::COMPUTE } else { crate::allocators::DIRECT };
            let Some((lease, list)) = self.small_list_of(alloc_kind) else {
                fail(format_args!("no host list for a prelude"));
            };
            let read_state = if queue == crate::queues::COMPUTE {
                D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
                    | D3D12_RESOURCE_STATE_COPY_SOURCE
            } else {
                D3D12_RESOURCE_STATE_GENERIC_READ
            };
            // SAFETY: `list` is open on `alloc_kind`; scratch chunks and shadows stay live until `this_submission` finishes.
            let recorded = unsafe {
                FILL_LATE[5].fetch_add(1, Ordering::Relaxed);
                list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER { Type: D3D12_RESOURCE_BARRIER_TYPE_UAV, ..Default::default() }]);
                let mut chunks: Vec<&ID3D12Resource> = Vec::new();
                for (chunk, at, shadow, from, len) in &card_fills {
                    list.CopyBufferRegion(chunk, *at, &shadow.buffer, *from, *len);
                    if !chunks.iter().any(|c| c.as_raw() == chunk.as_raw()) {
                        chunks.push(chunk);
                    }
                }
                let read: Vec<D3D12_RESOURCE_BARRIER> = chunks.iter().map(|c| transition(c, D3D12_RESOURCE_STATE_COPY_DEST, read_state)).collect();
                list.ResourceBarrier(&read);
                list.Close()
            };
            if let Err(e) = recorded {
                fail(format_args!("a host prelude did not record ({e})"));
            }
            let prelude = Some(ID3D12CommandList::from(list.clone()));
            let held = card_fills.into_iter().map(|(_, _, shadow, _, _)| shadow).collect();
            keep_small_of(alloc_kind, this_submission, (lease, list), held);
            if let Some(prelude) = prelude {
                lists.insert(0, Some(prelude));
                for e in &mut ends { *e += 1; }
            }
        }
        batch.flush();
        batch.refreshes.reuse();
        batch.index.reuse();
        batch.gpu_writes.reuse();
        crate::watch::ask_once_end();
        prof::mark(prof::DEFERRED, &mut prof_t);
        crate::vmcalls::set(crate::vmcalls::Phase::Snapshot);
        // The snapshots of the ranges shaders may write, left for now
        // (`crate::shadow::take_snapshots`): the refreshes are done, the
        // lists have not gone to the card.
        {
            #[cfg(feature = "diagnostics")]
            let snapshots = std::time::Instant::now();
            crate::shadow::take_snapshots();
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::SnapshotUs, snapshots.elapsed().as_micros() as u64);
        }
        crate::vmcalls::set(crate::vmcalls::Phase::CardBefore);
        prof::mark(prof::SNAPSHOTS, &mut prof_t);
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        if self.card_results_low() {
            let settling = std::time::Instant::now();
            relay_wait(WHY_MOST, true, |_| !self.card_results_low());
            settled += settling.elapsed();
        }
        // Textures of the title's events (`crate::texevents`): their copies
        // ahead of this submission's lists, then the slots the events wrote.
        self.texture_send(this_submission);
        prof::mark(prof::TEX_SEND, &mut prof_t);
        #[cfg(feature = "diagnostics")]
        for l in runs.iter() {
            // Diagnostics: the list's uses of textures against the title's
            // barriers, in the order of submission.
            crate::barriers::submitted(l);
        }
        self.send_buffer_uploads(this_submission);
        // Signal the copy fence immediately after all copy uploads for this
        // submission are sent so the copy queue completes and signals
        // concurrently with sparse/card_before/Touch::of prep work.
        self.signal_copies();
        let copy_done = self.copy_sent.load(Ordering::Acquire);
        // Tile mappings of reserved buffers (`crate::sparse`): the memory of
        // what the lists of this submission and later ones use, on the
        // graphics queue ahead of them.
        crate::sparse::send(self);
        prof::mark(prof::BUF_UPLOADS, &mut prof_t);
        let back = if direct.is_empty() { declared_writes(runs) } else { Vec::new() };
        let card = self.card_before(runs, &back, queue);
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        self.sends_signal(&mut submitted);
        prof::mark(prof::CARD_BEFORE, &mut prof_t);
        let prepared = std::time::Instant::now();
        // What the lists touch, kept with the flight for the other queue's
        // work while they may run; the lists behind the other queue's
        // flights they need. (Every signal of a host queue is made under the
        // submission lock: the next on `queue` is this submission's first.)
        let from = submitted[queue];
        let other = crate::queues::other(queue);
        let touch = if self.has_flights(other, floor) {
            let t = Touch::of(runs, card.as_ref(), &noted, from);
            if queue == crate::queues::GRAPHICS {
                self.graphics_lists(&t, floor);
            } else {
                self.compute_lists(Some(&t), after[crate::queues::GRAPHICS], floor, setup);
            }
            Some(FlightTouch::Ready(t))
        } else {
            if queue == crate::queues::COMPUTE {
                self.compute_lists(None, after[crate::queues::GRAPHICS], floor, setup);
            }
            Some(FlightTouch::Pending { noted, from, built: std::sync::OnceLock::new() })
        };
        prof::mark(prof::TOUCH_ORDER, &mut prof_t);
        // A group that would end with the submission's last list
        // is the submission itself.
        ends.retain(|&end| end < lists.len());
        // Wait for the last signal whose destinations the submission names.
        // A later submission may still need a signal skipped here.
        if !lists.is_empty() {
            self.behind_copies_for(queue, runs, touch.as_ref(), card.as_ref());
        }
        let signalled = {
            // The compute queue's lists and the relay's fetch go to the
            // queues one at a time ([`Host::behind_fetch`]).
            let _order = (queue == crate::queues::COMPUTE).then(|| {
                let mut order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                self.behind_fetch(&mut order.1);
                order
            });
            self.send_groups(&mut submitted, queue, &lists, &ends)
        };
        let (marks, fence) = match signalled {
            Ok(sent) => sent,
            Err(e) => fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")),
        };
        self.card_sent_on(queue, &self.fences[queue], fence);
        let mut closed: Vec<Closed> = Vec::new();
        let mut backs: Vec<(usize, usize)> = Vec::new();
        for d in direct.drain(..) {
            backs.push((d.at, d.at + d.bytes));
            drop(d.buffer);
            d.lease.submitted(&self.fences[queue], fence);
        }
        let mut writes: Vec<(usize, crate::queue::Written, usize, u64)> = Vec::new();
        for ((&list, &group), &flags) in runs.iter().zip(&groups_of).zip(&run_flags) {
            if flags.has_card_closed {
                for (copy, address, len, from) in list.card_closed.borrow_mut().iter() {
                    let range = (*address, *address + *len);
                    match closed
                        .iter_mut()
                        .find(|(c, _, f)| std::sync::Arc::ptr_eq(c, copy) && std::sync::Arc::ptr_eq(f, from))
                    {
                        Some((_, ranges, _)) => {
                            if !ranges.contains(&range) {
                                ranges.push(range);
                            }
                        }
                        None => closed.push((copy.clone(), vec![range], from.clone())),
                    }
                }
            }
            if flags.has_backs || flags.has_writes {
                // Each write counts from the signal behind its list's group.
                let mark = marks.get(group).copied().unwrap_or(fence);
                let deferred = list.deferred();
                for &(_, at, [row, rows, pitch]) in &deferred.backs {
                    if row > 0 && rows > 0 {
                        let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                        backs.push((at, at.saturating_add(span)));
                    }
                }
                for &(at, what, bytes) in &deferred.writes {
                    writes.push((at, what, bytes, mark));
                }
            }
        }
        SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
        lists.clear();
        SUBMIT_POOL.with(|b| *b.borrow_mut() = SubmitScratch { batch, lists, ends, groups_of, run_flags });
        prof::mark(prof::SEND, &mut prof_t);
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock, before);
        let sent = Sent {
            copy_done,
            number: this_submission,
            queue,
            fence,
            card,
            back,
            closed,
            backs,
            writes,
            touch,
        };
        working(was_working);
        (submitted, sent)
    }

    /// If the driver supplies removal data, the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (the whole
    /// command in a diagnostics build, the program in one without; or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            // vkd3d-proton has only the settings, as stubs: no data.
            return String::new();
        };
        let mut text = String::new();
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            let mut reported_fault = false;
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let raw = fault.PageFaultVA;
                // What we name is matched against the address the GPU used:
                // Intel's runtime hands it back cut to 48 bits.
                reported_fault = true;
                let va = sign_extended_fault(raw).unwrap_or(raw);
                text.push_str(&format!("; page fault at {raw:#x}"));
                if va != raw {
                    text.push_str(&format!(
                        " (read as {va:#x}: the runtime gave the address without its sign-extended top 16 bits)"
                    ));
                }
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                if let Some(pool) = crate::rt::pool() {
                    text.push_str(&format!("; rt positions pool {pool:#x} (delta {:#x})", va.wrapping_sub(pool)));
                }
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            // No list in flight and no faulting address: the GPU was not
            // stopped in a command of ours. The removal came from outside the
            // lists (the driver itself, e.g. NVIDIA's shader heap filled, or
            // a reset), which a switch on what the lists do will not change.
            if progress.is_empty() && !reported_fault {
                text.push_str(
                    "; no list was in flight and no page fault: the device was removed outside our command \
                     lists (on NVIDIA check the shader heap: delphinium.exe nv-profile)",
                );
            }
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    if done > 0 {
                        text.push_str(&in_flight(history, done as usize));
                        if let Some(r) = run {
                            let ops = r.dred_ops.borrow();
                            if !ops.is_empty() {
                                let exec_idx = history[..done as usize]
                                    .iter()
                                    .filter(|op| **op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT || **op == D3D12_AUTO_BREADCRUMB_OP_DISPATCH)
                                    .count();
                                let lo = exec_idx.saturating_sub(4);
                                let hi = (exec_idx + 4).min(ops.len());
                                text.push_str(&format!("; dred_ops[{lo}..{hi} / {}, at {exec_idx}]:", ops.len()));
                                for (k, (kind, name)) in ops[lo..hi].iter().enumerate() {
                                    text.push_str(&format!(" #{}:{kind}={name}", lo + k));
                                }
                            }
                        }
                    }
                    if let Some(r) = run {
                        let pipelines = r.pipeline_names();
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12 debug layer: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// This thread's own view heaps ([`TargetViews`]): the start of each,
    /// render target and depth.
    fn target_views(&self) -> (D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_CPU_DESCRIPTOR_HANDLE) {
        TARGET_VIEWS.with(|views| {
            let views = views.get_or_init(|| {
                let heap = |kind, count| {
                    // SAFETY: a plain creation on our device.
                    unsafe {
                        self.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: kind,
                            NumDescriptors: count,
                            ..Default::default()
                        })
                    }
                    .unwrap_or_else(|e| fail(format_args!("no heap for a thread's target views ({e})")))
                };
                TargetViews {
                    rtvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, TARGET_SLOTS),
                    dsvs: heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, 1),
                }
            });
            // SAFETY: plain queries of live heaps.
            unsafe { (views.rtvs.GetCPUDescriptorHandleForHeapStart(), views.dsvs.GetCPUDescriptorHandleForHeapStart()) }
        })
    }

    /// A host render target view of `resource` in this thread's render
    /// target slot `slot` (below [`TARGET_SLOTS`]), valid until it is
    /// recorded or this thread makes another view at that slot
    /// ([`TargetViews`]).
    pub(crate) fn rtv(
        &self,
        slot: u32,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        debug_assert!(slot < TARGET_SLOTS, "render target slot {slot}");
        // (A list binds no more targets than there are slots.)
        let slot = slot % TARGET_SLOTS;
        // A view of a mip or slice the host texture does not have is a
        // typed null view instead (`descriptor::host::in_texture`: a render
        // target view's description is laid out as an unordered access
        // view's): the host would draw into memory that is not the
        // texture's.
        let resource = match (resource, desc) {
            (Some(texture), Some(d))
                if !crate::descriptor::host::in_texture(
                    texture,
                    &crate::descriptor::host::view_words(d),
                    2,
                    true,
                ) =>
            {
                None
            }
            _ => resource,
        };
        // SAFETY: a slot of this thread's heap and a live resource, or none
        // with a description (a typed null view).
        unsafe {
            let mut handle = self.target_views().0;
            handle.ptr += (slot * self.rtv_size) as usize;
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource` in this thread's depth slot, valid
    /// until it is recorded or this thread makes another depth view
    /// ([`TargetViews`]).
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: this thread's depth slot and a live resource.
        unsafe {
            let handle = self.target_views().1;
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }
}

impl HostList {

    /// Appends deferred staged-descriptor touches collected on `State` into
    /// this `HostList` (once per list close/cut, not per descriptor).
    pub(crate) fn push_deferred_touches(&self, touches: &mut Vec<crate::descriptor::stage::DeferredTouch>) {
        if touches.is_empty() {
            return;
        }
        let mut dst = self.deferred_touches.borrow_mut();
        if dst.is_empty() {
            std::mem::swap(&mut *dst, touches);
        } else {
            dst.extend(touches.drain(..));
        }
    }

    /// Appends deferred buffer touches collected on `State` into this `HostList`.
    pub(crate) fn push_buffer_touches(&self, touches: &mut Vec<BufferTouch>) {
        if touches.is_empty() {
            return;
        }
        let mut dst = self.buffer_touches.borrow_mut();
        if dst.is_empty() {
            std::mem::swap(&mut *dst, touches);
        } else {
            dst.extend(touches.drain(..));
        }
    }

    /// Whether a CPU `Step::Copy` or `Step::Run` has been recorded on this list.
    #[inline]
    pub(crate) fn has_cpu_copies(&self) -> bool {
        self.has_cpu_copies.get()
    }

    pub(crate) fn close(&self) {
        crate::query::close(self);
        self.card_budget_out();
        // The fills held for the close (`crate::fillclose`), on the thread
        // that closes the list.
        self.deferred().at_close.run(true);
        // After everything else the list records.
        self.own_back();
        let open = self.pix_depth.replace(0);
        for _ in 0..open {
            // SAFETY: an open host list; balances open BeginEvent calls before Close.
            unsafe { self.list.EndEvent() };
        }
        // SAFETY: our list.
        if let Err(e) = unsafe { self.list.Close() } {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        self.closed_side(LEASE_LIST);
    }

    /// Opens the list for recording on one of this thread's allocators,
    /// with nothing of its last recording kept. Only after the list's last
    /// submission finished (a host list is submitted again only after
    /// that), and with the list closed.
    pub(crate) fn reset(&self) {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        self._alive.used();
        if self.dirty.get() {
            self.clear();
        }
        self.open();
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
    }

    /// [`HostList::reset`] for a list given back ([`HostList::release`]) or
    /// with nothing recorded since: it is opened, and holds nothing of what
    /// it held before.
    pub(crate) fn open(&self) {
        if let Err(e) = self.open_side(LEASE_LIST, &self.list) {
            fail(format_args!("a host command list did not reset ({e})"));
        }
    }

    /// Once the list's last submission finished, with the list closed: what
    /// it kept for its commands goes, as at [`HostList::reset`], and its
    /// recording, its prelude's and its list behind's give their
    /// allocators back. It stays closed and holds nothing to run
    /// ([`HostList::released`]) until it is opened again.
    pub(crate) fn release(&self) {
        self.clear();
        *self.leases.borrow_mut() = [None, None];
    }

    /// Whether the list was given back ([`HostList::release`]) and not
    /// opened since: it holds nothing, and its allocator may have been
    /// reset, so it is not to be run.
    pub(crate) fn released(&self) -> bool {
        self.leases.borrow_mut()[LEASE_LIST].is_none()
    }

    /// Whether this list is a hardware compute command list
    /// (`D3D12_COMMAND_LIST_TYPE_COMPUTE`).
    pub(crate) fn is_compute(&self) -> bool {
        self.kind == crate::allocators::COMPUTE
    }

    /// Opens `list` (this list, its prelude or its list behind: `side`, a
    /// place in [`HostList::leases`]) on one of this thread's allocators;
    /// the side's last recording gives its allocator back first. Only once
    /// the side's last submission has finished.
    fn open_side(&self, side: usize, list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
        let mut leases = self.leases.borrow_mut();
        leases[side] = None;
        let lease = crate::allocators::open(self.kind, list)?;
        leases[side] = Some(lease);
        if side == LEASE_LIST {
            self.dirty.set(true);
        }
        Ok(())
    }

    /// The side `side` was closed ([`HostList::open_side`]).
    fn closed_side(&self, side: usize) {
        if let Some(lease) = &self.leases.borrow_mut()[side] {
            lease.closed();
        }
    }

    /// What the list kept for its last recording goes. Only after the
    /// list's last submission finished.
    fn clear(&self) {
        self._alive.used();
        self.id.set(fresh_id());
        self.alias_candidate.set(0);
        {
            let mut deferred = self.deferred();
            deferred.clear();
            for held in &self.held_lately {
                held.set(0);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::texlevels::reset(std::ptr::from_ref(self) as usize);
        crate::query::reset(self);
        self.named.borrow_mut().clear();
        self.deferred_touches.borrow_mut().clear();
        self.buffer_touches.borrow_mut().clear();
        self.has_cpu_copies.set(false);
        self.entries.borrow_mut().clear();
        self.away.borrow_mut().clear();
        self.has_away.set(false);
        self.has_barrier.set(false);
        self.has_open_uses.set(false);
        self.dirty.set(false);
        self.twins.borrow_mut().clear();
        self.pass_state.set(false);
        self.pipelines.borrow_mut().clear();
        self.dred_ops.borrow_mut().clear();
        self.card_reads.borrow_mut().clear();
        self.repeat.set(0);
        if let Some(c) = self.card_constants.borrow_mut().as_mut() {
            // Every submission of the list has run: the buffer is free, and
            // in the common state again.
            (c.1, c.2) = (0, false);
        }
        self.pix_depth.set(0);
        self.rt_read.set(false);
        self.rt_write.set(false);
        {
            let mut scratch = self.scratch.borrow_mut();
            (scratch.current, scratch.used) = (0, 0);
            // Every submission of the list has run: nothing reads its
            // scratch memory any more, and the next list to ask takes it.
            give_chunks(std::mem::take(&mut scratch.chunks));
        }
    }

    /// A command of the title's about to be recorded uses title texture
    /// `resource`, host copy `copy`, in a way that needs legacy state
    /// `wanted` (a target, a depth target read or written, a shader's read
    /// or unordered access, a copy's or resolve's side). The list records
    /// no layout change for it: the title's barriers have the texture in a
    /// layout that holds the use (`crate::barriers`; diagnostics count a
    /// use they do not, `crate::barriers::used`). Noted: that the list
    /// names the texture and whether it writes it ([`Touch`]), and a write
    /// for the copy back (`crate::copyback`). A texture of the layer's own
    /// (an object at a loaded handle) is moved for the use
    /// ([`HostList::own_use`]).
    ///
    /// Whether the use is another than the list's last of the texture: a
    /// write after a read or another write, a read after a write, or the
    /// first ([`Named::last`]).
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uses(&self, resource: crate::object::This, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> bool {
        let legal = legal_for(copy.flags(), wanted);
        if copy.rest().is_some() {
            self.own_use(copy, wanted);
        }
        if crate::copyback::writes(legal) {
            self.deferred().wrote.entry(resource as usize).or_insert_with(|| copy.clone());
            // Diagnostics: a GPU writer of a texture whose lock writes go
            // into its host copy (`crate::texevents` `lock_written`).
            #[cfg(feature = "diagnostics")]
            copy.note_list_write();
        }
        // (By what the title asks: unordered access to a depth texture,
        // which its host copy's flags do not allow, writes its twin.)
        let write = wanted & WRITE_STATES != 0;
        if write {
            copy.invalidate_video();
        }
        let class = use_class(wanted);
        let (before, _new) = {
            let mut named = self.named.borrow_mut();
            let n = named.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| Named::of(copy));
            let before = std::mem::replace(&mut n.last, class);
            if before != class {
                n.seen = 0;
            }
            let new = n.seen & wanted != wanted || wanted == 0 && before != class;
            n.seen |= wanted;
            n.write |= write;
            n.revision += u64::from(write);
            (before, new)
        };
        // Diagnostics: what the title's barriers say of the texture where
        // the use stands. (Unordered access asked of a depth texture is
        // its twin's: the title has the texture in that layout all the
        // same.)
        #[cfg(feature = "diagnostics")]
        if _new && copy.rest().is_none() {
            const UNORDERED_ACCESS: u32 = 0x8;
            let needed = if wanted == UNORDERED_ACCESS { wanted } else { legal };
            crate::barriers::used(self, resource as usize, needed, std::panic::Location::caller());
        }
        if before == class {
            return false;
        }
        self.uses_changed.set(self.uses_changed.get() + 1);
        // (A texture the list names first has no draw of the list that
        // made it readable.)
        if write && before != 0 {
            self.texture_writes.set(self.texture_writes.get() + 1);
            if copy.flags() & 7 == 0 {
                self.ro_texture_writes.set(self.ro_texture_writes.get() + 1);
            }
        }
        true
    }

    pub(crate) fn alias_state(&self, pair: [usize; 2]) -> ([u64; 2], bool) {
        let named = self.named.borrow_mut();
        let revisions = pair.map(|id| named.get(&id).map_or(0, |n| n.revision));
        let current = named.get(&pair[1]).and_then(|n| n.alias.as_deref())
            .is_some_and(|r| r.pair == pair && r.revisions == revisions);
        (revisions, current)
    }

    pub(crate) fn alias_refreshed(&self, pair: [usize; 2], revisions: [u64; 2], predicate: Option<usize>) {
        let mut named = self.named.borrow_mut();
        let dest = named.get_mut(&pair[1]).expect("refresh names its destination");
        let read = AliasRead { pair, revisions: [revisions[0], dest.revision], predicate };
        if let Some(slot) = &mut dest.alias {
            **slot = read;
        } else {
            dest.alias = Some(Box::new(read));
        }
        if predicate.is_some() {
            self.alias_candidate.set(pair[1]);
        }
    }

    /// The last eligible alias this list refreshed. A pristine pair ends at
    /// [0, 1]: its only modification was the refresh of its destination.
    fn clean_alias(&self) -> Option<AliasRead> {
        let id = self.alias_candidate.get();
        if id == 0 || self.repeat().syncs || self.ends_at_write() { return None; }
        let named = self.named.borrow_mut();
        let dest = named.get(&id)?;
        let read = **dest.alias.as_ref()?;
        (read.predicate.is_some() && dest.revision == 1 && named.get(&read.pair[0])?.revision == 0).then_some(read)
    }

    /// How often a texture the list names went from another use to one
    /// that writes it (a target, unordered access, a copy or resolve
    /// destination, a clear): while it and [`HostList::id`] stand, what a
    /// draw did to make a texture readable for its shaders still holds
    /// (`crate::draw`'s `Seen`).
    pub(crate) fn texture_writes(&self) -> u64 {
        self.texture_writes.get()
    }

    pub(crate) fn ro_texture_writes(&self) -> u64 {
        self.ro_texture_writes.get()
    }

    /// The list's last use of `copy` ([`HostList::uses`]), if it has one:
    /// for the diagnostics that read a texture inside the list.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn last_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let named = self.named.borrow_mut();
        named.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|n| n.last).filter(|&last| last != 0)
    }

    /// The list's number and how often the last use of a texture it names
    /// changed since: while the key is the same, the last use noted of
    /// every texture is the one noted when the key was read.
    pub(crate) fn uses_key(&self) -> (u64, u64) {
        (self.id(), self.uses_changed.get())
    }

    /// Batched barrier state recording: acquires `self.named` and `self.entries`
    /// once for all texture entries in a `BarrierX` call.
    pub(crate) fn stated_batch<'a>(
        &self,
        items: impl IntoIterator<Item = (&'a std::sync::Arc<crate::resource::HostTexture>, [u32; 6], u32, bool, bool, bool)>,
    ) {
        let mut iter = items.into_iter().peekable();
        if iter.peek().is_none() {
            return;
        }
        let mut named = self.named.borrow_mut();
        let mut entries = self.entries.borrow_mut();
        entries.reserve(iter.size_hint().0);
        for (copy, sub, layout, written, invalidates, reset) in iter {
            let key = std::sync::Arc::as_ptr(copy) as usize;
            let n = named.entry(key).or_insert_with(|| Named { reset_first: reset, ..Named::of(copy) });
            n.write |= written;
            if invalidates {
                copy.invalidate_video();
            }
            n.revision += u64::from(invalidates);
            entries.push((key, sub, layout));
        }
    }

    /// The list is submitted, in the title's order: its textures are in
    /// the layouts its barriers leave them in
    /// (`crate::resource::HostTexture::stated`).
    fn layouts_submitted(&self, queue: usize) {
        let (entries, named) = (self.entries.borrow(), self.named.borrow());
        if let Some(stamp) = crate::resource::survey::list(queue) {
            for n in named.values() {
                n._copy.observe(stamp, n.reset_first);
            }
        }
        for &(key, sub, layout) in entries.iter() {
            // SAFETY: every `key` in `entries` is an `Arc::as_ptr` held live in `named`.
            unsafe { (&*(key as *const crate::resource::HostTexture)).stated(sub, layout) };
        }
    }

    /// A texture of the layer's own (`crate::resource::HostTexture::rest`)
    /// is about to be used in this list in a way that needs legacy state
    /// `wanted`: moved there from the state the list has it in, its resting
    /// state where that holds the use. [`HostList::own_back`] brings it
    /// back before the list closes, so every list finds it resting.
    fn own_use(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        if let Some(barrier) = self.own_transition(copy, wanted) {
            // SAFETY: an open list and a live texture.
            unsafe { self.list.ResourceBarrier(&[barrier]) };
        }
    }

    /// Update the list's state tracking. The caller records the returned
    /// transition before the next command accessing this texture.
    fn own_transition(
        &self,
        copy: &std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<D3D12_RESOURCE_BARRIER> {
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let rest = copy.rest()?;
        let compute = self.is_compute();
        let rest_eff = if compute { rest & !PIXEL_SHADER_RESOURCE } else { rest };
        let mut wanted = legal_for(copy.flags(), wanted);
        if compute {
            wanted &= !PIXEL_SHADER_RESOURCE;
        }
        let to = if wanted & !rest_eff == 0 { rest_eff } else { wanted };
        let from = {
            let mut away = self.away.borrow_mut();
            let at = away.iter().position(|(c, _)| std::sync::Arc::ptr_eq(c, copy));
            let from = at.map_or(rest_eff, |at| away[at].1);
            match at {
                _ if from == to => return None,
                Some(at) if to == rest_eff => drop(away.swap_remove(at)),
                Some(at) => away[at].1 = to,
                None => {
                    away.push((copy.clone(), to));
                    self.has_away.set(true);
                }
            }
            from
        };
        Some(transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32)))
    }

    /// Before the close: every texture of the layer's own the list has out
    /// of its resting state goes back to it ([`HostList::own_use`]).
    fn own_back(&self) {
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if !self.has_away.replace(false) {
            return;
        }
        let compute = self.is_compute();
        let away = std::mem::take(&mut *self.away.borrow_mut());
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = away
            .iter()
            .filter_map(|(copy, state)| {
                let rest = copy.rest()?;
                let (from, to) = if compute {
                    (*state & !PIXEL_SHADER_RESOURCE, rest & !PIXEL_SHADER_RESOURCE)
                } else {
                    (*state, rest)
                };
                if from == to {
                    return None;
                }
                Some(transition(&copy.texture, D3D12_RESOURCE_STATES(from as i32), D3D12_RESOURCE_STATES(to as i32)))
            })
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live textures (`away`).
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
    }

    /// The list's commands name the twin of a depth texture (a view of it,
    /// a copy): held until the list is reset, whatever the title releases.
    pub(crate) fn holds_twin(&self, twin: &std::sync::Arc<crate::resource::Twin>) {
        self.twins.borrow_mut().entry(std::sync::Arc::as_ptr(twin) as usize).or_insert_with(|| twin.clone());
    }

    /// Records the copy of the subresources `sub` of depth texture `depth`
    /// into its colour twin (`colour`) or of the twin's into the depth
    /// texture, the depth texture in the common layout
    /// (`crate::barriers`); the twin from its resting state and back.
    /// False, counted and said once, for a range of a depth texture with a
    /// stencil plane: its planes' twins are copied whole.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        colour: bool,
        writes: u64,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        if twin.through.is_some() && sub != crate::barriers::WHOLE {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_NOT, 1);
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    ?sub,
                    "title barriers: one takes a range of a depth texture with a stencil plane into or out of \
                     unordered access; the planes' twins are copied whole, and this one is not (said once; counted)"
                );
            });
            return false;
        }
        self.holds_twin(twin);
        if !colour {
            let mut named = self.named.borrow_mut();
            let n = named.entry(std::sync::Arc::as_ptr(depth) as usize).or_insert_with(|| Named::of(depth));
            n.write = true;
            // Preserve the logical write count when a whole-array copy
            // replaces several layer copies. Alias tracking checks for
            // exactly one destination write.
            n.revision += writes;
        }
        self.own_use(&twin.colour, if colour { COPY_DEST } else { COPY_SOURCE });
        record_twin_copy(&self.list, depth, twin, sub, colour);
        self.own_use(&twin.colour, UNORDERED_ACCESS);
        true
    }

    /// Each destination is a distinct committed colour texture. Keep the
    /// copies in title order and share the two sets of state transitions.
    pub(crate) fn twin_inputs(
        &self,
        copies: &[std::sync::Arc<crate::resource::HostTexture>],
        entries: &[crate::barriers::TwinEntry],
    ) {
        let mut barriers = Vec::with_capacity(entries.len());
        for (_, _, twin, _) in entries {
            self.holds_twin(twin);
            barriers.extend(self.own_transition(&twin.colour, D3D12_RESOURCE_STATE_COPY_DEST.0 as u32));
        }
        if !barriers.is_empty() {
            // SAFETY: the open list holds every twin through completion.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
        barriers.clear();
        for (_, at, twin, sub) in entries {
            record_twin_copy(&self.list, &copies[*at], twin, *sub, true);
            barriers.extend(self.own_transition(&twin.colour, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0 as u32));
        }
        if !barriers.is_empty() {
            // SAFETY: the same held twins, after all copies.
            unsafe { self.list.ResourceBarrier(&barriers) };
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, entries.len() as u64);
    }

    /// Behind a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` into UNORDERED_ACCESS: its twin, which the
    /// shaders write and read from here, is given what the texture holds.
    pub(crate) fn twin_in(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
    ) {
        if self.twin_copy(depth, twin, sub, true, 0) {
            #[cfg(feature = "diagnostics")]
            crate::barriers::stats::add(crate::barriers::stats::TWINS_IN, 1);
        }
    }

    /// Ahead of a barrier of the title's that takes the subresources `sub`
    /// of depth texture `depth` out of UNORDERED_ACCESS: the texture is
    /// given what the shaders wrote to its twin. A depth plane's twin is
    /// drawn into the plane by a pass ([`record_plane_pass`]), outside the
    /// title's occlusion queries, the whole texture taken to
    /// DEPTH_STENCIL_WRITE for it and back; the pass leaves the list with
    /// its own state, which the next draw or dispatch replaces with the
    /// title's before it sets anything ([`HostList::pass_state_left`]).
    pub(crate) fn twin_out(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &std::sync::Arc<crate::resource::Twin>,
        sub: [u32; 6],
        writes: u64,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        if !self.twin_copy(depth, twin, sub, false, writes) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        crate::barriers::stats::add(crate::barriers::stats::TWINS_OUT, 1);
        let Some(plane) = &twin.plane else { return };
        if self.is_compute() {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| {
                tracing::warn!(
                    "title barriers: depth plane twin_out on a compute list skipped (record_plane_pass is graphics-only; said once)"
                );
            });
            return;
        }
        crate::query::outside(self, || {
            let [write, back] = crate::barriers::depth_written(depth);
            crate::barriers::record_textures(&self.list, &[write]);
            self.own_use(plane, PIXEL_SHADER_RESOURCE);
            record_plane_pass(&self.list, &depth.texture, &plane.texture);
            self.own_use(plane, UNORDERED_ACCESS);
            crate::barriers::record_textures(&self.list, &[back]);
        });
        self.pass_state.set(true);
    }

    /// Before a draw or dispatch sets anything on the list: whether the
    /// list holds the state of the pass that draws a depth plane's twin
    /// into the plane ([`HostList::twin_out`]), which the caller replaces
    /// with the title's.
    pub(crate) fn pass_state_left(&self) -> bool {
        self.pass_state.replace(false)
    }

    /// Records a title PIX `SetMarker` with UTF-16LE NUL-terminated `name`.
    pub(crate) fn pix_set_marker(&self, name: &str) {
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: an open host list; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.list.SetMarker(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
    }

    /// Records a title PIX `BeginEvent` with UTF-16LE NUL-terminated `name`.
    pub(crate) fn pix_begin_event(&self, name: &str) {
        crate::pix::with_utf16_nul(name, |wide| {
            // SAFETY: an open host list; the runtime copies the UTF-16LE buffer on record.
            unsafe {
                self.list.BeginEvent(
                    crate::pix::METADATA_UNICODE,
                    Some(wide.as_ptr().cast()),
                    (wide.len() * 2) as u32,
                );
            }
        });
        self.pix_depth.set(self.pix_depth.get() + 1);
    }

    /// Records a matching PIX `EndEvent` if an open PIX `BeginEvent` exists on this list.
    pub(crate) fn pix_end_event(&self) {
        if let Some(next) = self.pix_depth.get().checked_sub(1) {
            self.pix_depth.set(next);
            // SAFETY: an open host list with a matching open BeginEvent on this list.
            unsafe { self.list.EndEvent() };
        }
    }

    #[cfg(test)]
    pub(crate) fn pix_depth(&self) -> u32 {
        self.pix_depth.get()
    }

    /// A submission takes this host list for a title list holding `repeat`.
    pub(crate) fn mark(&self, repeat: Repeat) {
        let bits = u8::from(repeat.syncs) | (u8::from(repeat.again) << 1) | (u8::from(repeat.worked) << 2);
        self.repeat.set(bits);
    }

    /// What [`HostList::mark`] was told.
    fn repeat(&self) -> Repeat {
        let bits = self.repeat.get();
        Repeat { syncs: bits & 1 != 0, again: bits & 2 != 0, worked: bits & 4 != 0 }
    }

    /// Marks this host list as title-owned so `Host::submit` may skip it when untouched.
    pub(crate) fn mark_title(&mut self) {
        self.title = true;
    }

    /// Whether this host list is owned by a title command list (`crate::list`).
    pub(crate) fn is_title(&self) -> bool {
        self.title
    }

    /// Notes that a buffer or global barrier was recorded on this list.
    pub(crate) fn noted_barrier(&self) {
        self.has_barrier.set(true);
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or name a texture), no barrier
    /// of a texture, no bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.heap_copies.is_none()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty())
            {
                return false;
            }
        }
        self.named.borrow_mut().is_empty()
    }

    /// Whether nothing recorded since the list was opened does any work
    /// (see [`HostList::untouched`]), and no buffer or global barrier or
    /// occlusion query was recorded either: the list may be left out of its
    /// submission. Checked in [`Host::submit`] alongside `had_deferred` from
    /// [`HostList::run_deferred`] to avoid re-locking `self.deferred` after
    /// `at_close.run(false)`.
    fn skippable_after_steps(&self) -> bool {
        !self.has_barrier.get()
            && !self.queries.has_work()
            && self.named.borrow_mut().is_empty()
    }

    /// Retaining the name keeps its address unique until the list is reset.
    pub(crate) fn mark_rt_read(&self) {
        self.rt_read.set(true);
    }

    pub(crate) fn mark_rt_write(&self) {
        self.rt_write.set(true);
    }

    pub(crate) fn used_pipeline(&self, name: &'static str) {
        self.pipelines.borrow_mut().push(name);
    }

    #[inline]
    pub(crate) fn note_dred_op(&self, kind: &'static str, name: &'static str) {
        if dred_on() {
            self.dred_ops.borrow_mut().push((kind, name));
        }
    }

    /// Distinct shader names in display order, when a submission needs reporting.
    fn pipeline_names(&self) -> std::collections::BTreeSet<&'static str> {
        self.pipelines.borrow().iter().copied().collect()
    }

    fn deferred(&self) -> RefMut<'_, Deferred> {
        self.deferred.borrow_mut()
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    ///
    /// Each copy is done at submission through the kernel, which reports a
    /// page that is not there instead of faulting (`copy_mapped`), tells
    /// the write watch and the guards, and ends the refreshes gathered so
    /// far: a call into the kernel for some 480 bytes, 14,042 times a frame
    /// in one run (6.8 MB; "moves 19 ms" with the refreshes' own reads).
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        let mut deferred = self.deferred();
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len, from));
        deferred.refreshed.clear();
        deferred.gpu_writes.clear();
        self.has_cpu_copies.set(true);
        self.refresh_epoch.set(self.refresh_epoch.get() + 1);
    }

    /// `len` bytes of the host copy `shadow` from title
    /// address `address`, copied on the card where the list stands into its
    /// device-local constants buffer: the GPU address of the bytes there (on
    /// 256 bytes, for a constant buffer view), or `None` (no buffer, no room).
    ///
    /// A fill of upload memory reads title memory on the CPU at submission,
    /// and a submission whose fill reads what a flight's shaders write waits
    /// for the flight to land (52-80 ms a frame in the world, one table
    /// constant buffer of 512 bytes). Read on the card, behind the flight (on
    /// the same host queue by its order, on the other by a wait for what the
    /// list's copies on the card read, [`meet`]), those bytes are what the
    /// shaders wrote without the wait; title writes to them reach the copy
    /// first, through its refresh.
    pub(crate) fn card_constants(&self, shadow: &crate::shadow::Shadow, address: u64, len: u64) -> Option<u64> {
        let (buffer, at) = self.card_constants_at(shadow, address, len)?;
        // SAFETY: a live buffer.
        Some(unsafe { buffer.GetGPUVirtualAddress() } + at)
    }

    /// [`Self::card_constants`], as the buffer and the byte in it (on 256
    /// bytes) the copy is at: what a raw view of the bytes is made from (a
    /// table's constants, `crate::draw`).
    pub(crate) fn card_constants_at(
        &self,
        shadow: &crate::shadow::Shadow,
        address: u64,
        len: u64,
    ) -> Option<(ID3D12Resource, u64)> {
        const SIZE: u64 = 1 << 20;
        let host = host()?;
        let offset = shadow.offset_in(address)?;
        if len == 0 || shadow.left(address) < len {
            return None;
        }
        let room = len.next_multiple_of(256);
        let mut c = self.card_constants.borrow_mut();
        if c.is_none() {
            let buffer = host.uav_buffer(Pool::Bind, SIZE)?;
            name(&buffer, || "list constants on the card".into());
            *c = Some((buffer, 0, false));
        }
        let (buffer, used, readable) = c.as_mut()?;
        let buffer: &ID3D12Resource = buffer;
        if *used + room > SIZE {
            return None;
        }
        let at = *used;
        *used += room;
        // Read as a constant buffer (a root view) and through a raw view (a
        // table's constants): every read state a shader's buffer takes.
        let constants = if self.is_compute() {
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
        } else {
            D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER
                | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
                | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
        };
        // SAFETY: an open list; both buffers are live and the ranges inside
        // them (checked above).
        unsafe {
            if *readable {
                self.list.ResourceBarrier(&[transition(buffer, constants, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
            // What shaders of this list wrote to the copy before, first.
            self.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                ..Default::default()
            }]);
            self.list.CopyBufferRegion(buffer, at, &shadow.buffer, offset, len);
            self.list.ResourceBarrier(&[transition(buffer, D3D12_RESOURCE_STATE_COPY_DEST, constants)]);
            *readable = true;
            self.card_reads.borrow_mut().push((
                std::ptr::from_ref(shadow) as usize,
                address as usize,
                (address + len) as usize,
            ));
            Some((buffer.clone(), at))
        }
    }

    /// [`copy_late`], at a title buffer copy the submission's plan takes to
    /// the card: both copies' ranges brought up to date, the destination's
    /// declared written by this submission, and the copy recorded for the
    /// list's prelude.
    fn copy_on_card(
        &self,
        source: &std::sync::Arc<crate::shadow::Shadow>,
        dest: &std::sync::Arc<crate::shadow::Shadow>,
        dst: usize,
        src: usize,
        len: usize,
        batch: &mut Batch,
    ) {
        let (Some(from), Some(to)) = (source.offset_in(src as u64), dest.offset_in(dst as u64)) else {
            return;
        };
        // The source's title bytes around what the flights' shaders write.
        batch.add(source, src, len);
        // The destination as title memory has it, then declared written:
        // what changes there is found after the flight and put back, as
        // for a shader's write (`Step::GpuWrite`).
        batch.add(dest, dst, len);
        batch.flush_one(dest);
        {
            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
            dest.writing(dst, len);
        }
        self.card_declared.borrow_mut().push((dest.clone(), dst, len));
        CARD_COPIES.with(|c| {
            c.borrow_mut().push(CardCopy {
                src: source.clone(),
                from,
                dst: dest.clone(),
                to,
                len: len as u64,
            })
        });
    }

    /// The scratch chunk of this list in a GPU upload heap that holds
    /// `[dst, dst + len)`, and the offset there ([`fill_late`]).
    fn fill_chunk(&self, dst: usize, len: usize) -> Option<(ID3D12Resource, u64)> {
        let s = self.scratch.borrow_mut();
        s.chunks
            .iter()
            .find(|(c, size)| c.card && c.data <= dst && dst + len <= c.data + *size as usize)
            .map(|(c, _)| (c.buffer.clone(), (dst - c.data) as u64))
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    /// (Or at the list's close, on the recording thread, for a table's
    /// constant view whose source is in the transient pool:
    /// `crate::fillclose`.)
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize, from: StepFrom) {
        // A piece's address is not memory: its system copy is read
        // (`crate::pieces`).
        let src = crate::pieces::readable(src as u64, len as u64, crate::pieces::Reader::Fill) as *const u8;
        let mut deferred = self.deferred();
        if deferred.at_close.hold(dst as usize, src as usize, len, from) {
            return;
        }
        deferred.copies.push(Step::Fill(dst as usize, src as usize, len, from));
    }

    /// Brings `[address, address + len)` of a buffer's host copy up to date
    /// when the list is submitted (once per range until a title copy
    /// intervenes), keeping the copy alive until the list is reset.
    pub(crate) fn defer_refresh(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,

    ) {
        self.deferred().refresh(shadow, address, len);
    }

    /// Record the ordinary destination refresh and GPU write together, so
    /// only steps introduced by this exact unconditional copy can be elided.
    pub(crate) fn defer_full_overwrite(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, at: usize, bytes: usize) {
        let mut d = self.deferred();
        let pure = d.copies.len() == d.full_overwrite_steps;
        let fresh = d.refresh(shadow, at, bytes);
        d.gpu_writes.insert((std::sync::Arc::as_ptr(shadow) as usize, at, bytes));
        d.copies.push(Step::GpuWrite(shadow.clone(), at, bytes));
        if pure && fresh {
            d.full_overwrite_steps = d.copies.len();
        }
    }

    /// Brings exactly `[address, address + len)` of a buffer's host copy up
    /// to date when the list is submitted, copied whole (`Step::Exact`),
    /// once per range until a title copy intervenes; keeps the copy alive
    /// until the list is reset.
    pub(crate) fn defer_exact(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,

    ) {
        let mut deferred = self.deferred();
        // Apart from a plain refresh of the same range.
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        if deferred.refreshed.insert((ptr, address, len | 1 << 63)) {
            if !deferred.gpu_writes.is_empty() {
                deferred.gpu_writes.retain(|&(p, _, _)| p != ptr);
            }
            deferred.copies.push(Step::Exact(shadow.clone(), address, len));
        }
    }

    /// Shaders of the list write `[address, address + len)` of a buffer's
    /// host copy: copied back into title memory once the list has run.
    pub(crate) fn defer_gpu_write(
        &self,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: usize,
        len: usize,
    ) {
        let mut deferred = self.deferred();
        let key = (std::sync::Arc::as_ptr(shadow) as usize, address, len);
        if deferred.gpu_writes.insert(key) {
            deferred.copies.push(Step::GpuWrite(shadow.clone(), address, len));
        }
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back(&self, buffer: ID3D12Resource, dst: *mut u8, [row, rows, pitch]: [usize; 3]) {
        self.deferred().backs.push((buffer, dst as usize, [row, rows, pitch]));
    }

    /// For `crate::copyback`: visits the textures the list moved into a write
    /// state since its reset, by resource, without allocating or cloning non-matches.
    pub(crate) fn with_wrote(&self, f: impl FnOnce(&FastMap<usize, std::sync::Arc<crate::resource::HostTexture>>)) {
        f(&self.deferred().wrote);
    }

    /// For `crate::copyback`: records the list that runs behind the
    /// submission this list ends (`record` fills it) and returns it closed.
    /// As for the prelude, the list is not executing: a host list is
    /// submitted again only once its last submission has run.
    pub(crate) fn record_behind(&self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> Option<ID3D12CommandList> {
        let list = self.behind.get_or_init(|| host().and_then(|h| h.prelude_list(self.kind))).as_ref()?;
        // SAFETY: as above; the caller records commands on live objects.
        let recorded = unsafe {
            self.open_side(LEASE_BEHIND, list).and_then(|()| {
                record(list);
                list.Close()
            })
        };
        if let Err(e) = recorded {
            fail(format_args!("a host list of texture copies back did not record ({e})"));
        }
        self.closed_side(LEASE_BEHIND);
        list.cast().ok()
    }

    /// For `crate::copyback`: copies into textures' readback buffers
    /// recorded behind this submission of the list, counted once it has run
    /// (`read_backs`).
    pub(crate) fn defer_texture_backs(&self, backs: Vec<crate::copyback::Back>) {
        self.deferred().texture_backs.extend(backs);
    }

    /// For `crate::copyback`: the list declares `[address, address + len)`
    /// of the readback object whose copy is `shadow` written (shader
    /// writes, a copy into it): copied back behind its submission.
    pub(crate) fn note_readback(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address.saturating_add(len);
        if address == end {
            return;
        }
        let mut d = self.deferred();
        match d.readbacks.iter_mut().find(|writes| std::sync::Arc::ptr_eq(&writes.shadow, shadow)) {
            Some(writes) => writes.insert(address, end),
            None => {
                d.readbacks.push(crate::copyback::readbacks::Writes {
                    shadow: shadow.clone(),
                    ranges: vec![(address, end)],
                });
            }
        }
    }

    /// For `crate::copyback`: the readback objects' ranges the list
    /// declared written since its reset ([`HostList::note_readback`]).
    pub(crate) fn readback_writes(&self) -> Vec<crate::copyback::readbacks::Writes> {
        self.deferred().readbacks.clone()
    }

    /// For `crate::copyback`: copies of readback objects recorded behind
    /// this submission of the list, landed once it has run (`read_backs`).
    pub(crate) fn defer_readback_backs(&self, backs: Vec<crate::copyback::readbacks::Back>) {
        self.deferred().readback_backs.extend(backs);
    }

    #[cfg(test)]
    pub(crate) fn land_readbacks_for_test(&self) {
        read_backs(self);
    }

    /// Stores `what` (`bytes` of it) at `dst` once the list has run.
    pub(crate) fn defer_write(&self, dst: *mut u8, what: crate::queue::Written, bytes: usize) {
        self.deferred().writes.push((dst as usize, what, bytes));
    }

    /// The list ends at a bottom-of-pipe value write a queue may wait for
    /// (`crate::list`'s cut there): its submission signals the host queue's
    /// fence behind it, and the write counts from that signal.
    pub(crate) fn end_at_write(&self) {
        self.deferred().ends_at_write = true;
    }

    /// Whether [`HostList::end_at_write`] was said since the list's reset.
    pub(crate) fn ends_at_write(&self) -> bool {
        self.deferred().ends_at_write
    }

    /// A mapped upload buffer of `size` bytes, alive until the list is
    /// reset.
    ///
    /// shortcut: one buffer per copy; pool them once uploads are frequent.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        let (buffer, data) = host.upload_buffer(Pool::Upload, size)?;
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of upload memory (256-byte aligned) until the list is
    /// reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        self.scratch_at(len, 256, false).map(|(_, gpu, data)| (gpu, data))
    }

    /// As [`Self::scratch`], for a view of the bytes: the buffer they are
    /// in and their offset there, the host GPU address and the CPU pointer.
    ///
    /// The buffer is lent, not counted (no AddRef, and no Release when the
    /// caller is done: a count every recording thread's binds changed
    /// under vkd3d-proton). The list holds it until it is reset or released
    /// (`HostList::clear`: its chunks given back, its uploads let go), and
    /// that is done only with the list closed after its submissions ran,
    /// never while a recording call holds the list: within the caller's
    /// recording call the buffer lives. A caller that keeps it past that
    /// takes a count of its own (`InterfaceRef::to_owned`).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view(&self, len: u64) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        self.scratch_view_aligned(len, 256)
    }

    /// As [`Self::scratch_view`], aligned to `align` bytes (a power of two,
    /// e.g. 16 for raw table lists instead of the 256-byte CBV alignment).
    #[allow(clippy::type_complexity)]
    pub(crate) fn scratch_view_aligned(
        &self,
        len: u64,
        align: u64,
    ) -> Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64, u64, *mut u8)> {
        let (place, gpu, data) = self.scratch_at(len, align, true)?;
        let (buffer, offset) = place?;
        Some((buffer, offset, gpu, data))
    }

    /// [`Self::scratch`]; with `place`, also the buffer, lent as
    /// [`Self::scratch_view`] says, and the offset in it.
    #[allow(clippy::type_complexity)]
    fn scratch_at(&self, len: u64, align: u64, place: bool) -> Option<(Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)>, u64, *mut u8)> {
        debug_assert!(align.is_power_of_two());
        // SAFETY: a buffer the list holds until its reset or release, which
        // a recording call that borrows the list does not see happen
        // ([`Self::scratch_view`]).
        let lent = |buffer: &ID3D12Resource| unsafe {
            windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(buffer.as_raw()))
        };
        let host = host()?;
        let mut s = self.scratch.borrow_mut();
        let len = len.max(1).next_multiple_of(align);
        if len > SCRATCH_CHUNK {
            let (buffer, data, _) = scratch_buffer(host, len)?;
            name(&buffer, || format!("list scratch {len:#x}"));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let place = place.then(|| (lent(&buffer), 0));
            self.deferred().hold_upload(buffer, len);
            return Some((place, gpu, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used.next_multiple_of(align) + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let chunk = take_chunk(host, size)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let (data, gpu) = (s.chunks[s.current].0.data, s.chunks[s.current].0.gpu);
        let at = s.used.next_multiple_of(align);
        s.used = at + len;
        let place = place.then(|| (lent(&s.chunks[s.current].0.buffer), at));
        Some((place, gpu + at, (data + at as usize) as *mut u8))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none).
    pub(crate) fn scratch_kept(&self) -> u64 {
        let scratch = self.scratch.borrow_mut();
        scratch.chunks.iter().map(|c| c.1).sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    pub(crate) fn budget(&self) -> Option<u64> {
        let (buffer, data) = self
            .budget
            .get_or_init(|| {
                let (b, d) = host()?.shared_buffer(Pool::Bind, 256)?;
                Some((b, d as usize))
            })
            .as_ref()?;
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = *data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            deferred.copies.push(Step::Host(Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                // Word 0: the budget the last run spent (with the card's
                // copy, as the list's end copied it here).
                let spent = u64::from(words.read_volatile());
                BUDGET_SPENT[0].fetch_max(spent, Ordering::Relaxed);
                if spent >= 1 << 27 {
                    BUDGET_SPENT[1].fetch_add(1, Ordering::Relaxed);
                }
                for (k, note) in CLAMP_NOTES.iter().enumerate() {
                    note.fetch_add(u64::from(words.add(5 + k).read_volatile()), Ordering::Relaxed);
                }
                // Words 7 and 8: the check of records executed as made
                // (`crate::indirect::record_check`).
                #[cfg(feature = "diagnostics")]
                {
                    let asked = &crate::indirect::EXEMPT_ASKED;
                    asked[0].fetch_add(u64::from(words.add(7).read_volatile()), Ordering::Relaxed);
                    asked[1].fetch_max(u64::from(words.add(8).read_volatile()), Ordering::Relaxed);
                    asked[2].fetch_max(u64::from(words.add(9).read_volatile()), Ordering::Relaxed);
                }
                for k in 0..10 {
                    words.add(k).write_volatile(0);
                }
            })));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer.
        Some(unsafe { card.unwrap_or(buffer).GetGPUVirtualAddress() })
    }

    /// The budget's words in the card's own memory, if the list can zero
    /// them itself (`WriteBufferImmediate`). The clamp charges them with
    /// atomics, at least two in a row for every clamp; in mapped memory on
    /// a card of its own each of them crosses the bus.
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = host()?.uav_buffer(Pool::Bind, 256)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16, 20, 24, 28, 32, 36].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            list2.WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed {
            return;
        }
        let (Some(Some(card)), Some(Some((mapped, _)))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            // The budget spent too, for the frame line (`BUDGET_SPENT`).
            self.list.CopyBufferRegion(mapped, 0, card, 0, 40);
            self.list.ResourceBarrier(&[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(64 << 10);
        let mut slot = self.indirect_args.borrow_mut();
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = prev
            .saturating_mul(2)
            .max(needed)
            .next_multiple_of(64 << 10);
        // A piece of a heap of ours (`crate::heaps`): a clamp writes a place
        // of it before the execution it is for fetches there.
        let host = host()?;
        let buffer = crate::heaps::buffer(
            &host.device,
            crate::heaps::Kind::Card,
            Pool::Bind,
            alloc,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        )
        .or_else(|| host.uav_buffer(Pool::Bind, alloc))?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, _)) = old {
            self.keep(&old_buf);
        }
        Some(buffer)
    }

    /// A place of `size` bytes in the list's indirect scratch buffer
    /// ([`HostList::indirect_scratch`]) that no earlier clamp of this
    /// recording wrote: from where the last one's ended, in a bigger buffer
    /// when the one in use is full (nothing of this recording read that
    /// one). A clamp's write is ordered after nothing, so it must not land
    /// where an earlier execution of the list fetches. The buffer and the
    /// offset.
    pub(crate) fn indirect_slot(&self, size: u64) -> Option<(ID3D12Resource, u64)> {
        let at = self.deferred().indirect_used;
        let buffer = self.indirect_scratch(at.checked_add(size)?)?;
        self.deferred().indirect_used = at + size;
        Some((buffer, at))
    }

    /// The list uses the buffer object `object` (`crate::bufobj`) while a
    /// write lock on it is open: noted once per object, and counted.
    /// Whether this was the list's first such use of it.
    pub(crate) fn note_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        if !self.deferred().note_open_use(self, object) {
            return false;
        }
        #[cfg(feature = "diagnostics")]
        crate::bufobj::used_open(object);
        true
    }

    /// Diagnostics (the repeat check): whether the list noted a use of
    /// `object` under an open write lock ([`HostList::note_open_use`]) not
    /// yet taken.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn noted_open_use(&self, object: &std::sync::Arc<crate::bufobj::Object>) -> bool {
        self.deferred().open_uses.iter().any(|o| std::sync::Arc::ptr_eq(o, object))
    }

    /// The buffer objects noted by [`HostList::note_open_use`] since the
    /// reset, taken (at the list's submission).
    pub(crate) fn take_open_uses(&self) -> Vec<std::sync::Arc<crate::bufobj::Object>> {
        let mut d = self.deferred();
        self.has_open_uses.set(false);
        std::mem::take(&mut d.open_uses)
    }

    /// What the list's refreshes are at: its number and how often
    /// `refreshed` was emptied since. While the key is the same, a refresh
    /// the list asked for is in `refreshed`.
    pub(crate) fn refresh_key(&self) -> (u64, u64) {
        (self.id(), self.refresh_epoch.get())
    }

    /// Diagnostics (the repeat check): whether the list asked a refresh of
    /// `len` bytes at `address` of `shadow` since `refreshed` was last
    /// emptied.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn refresh_asked(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) -> bool {
        self.deferred().refreshed.contains(&(std::sync::Arc::as_ptr(shadow) as usize, address, len))
    }

    /// The bindless pass runs once per recording. Later edits to the heap cannot
    /// change which resources this list retains or reports to the submission planner.
    pub(crate) fn hold_heap_copies(&self, heap: std::sync::Arc<HeapCopies>) {
        if heap.is_empty() {
            return;
        }
        let mut deferred = self.deferred();
        for (shadow, _) in heap.values() {
            if let Some(object) = shadow.open_uploaded()
                && deferred.note_open_use(self, object)
            {
                #[cfg(feature = "diagnostics")]
                crate::bufobj::used_open(object);
            }
        }
        debug_assert!(deferred.heap_copies.is_none());
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            let again = deferred.copies_held.keys().filter(|k| heap.contains_key(*k)).count() as u64;
            drawstat::add(drawstat::COPIES_HELD, heap.len() as u64 - again);
            drawstat::add(drawstat::COPIES_HELD_AGAIN, again);
        }
        deferred.heap_copies = Some(heap);
    }

    /// Holds host copy `shadow` (one whose card buffer is the layer's,
    /// `crate::shadow::Shadow::only_held`) until the list is reset, once
    /// however often it is asked: the copy holds its buffer, and the
    /// submission's plan counts it as read by the list. Whether this was
    /// the list's first hold of it. A copy asked again while it is at its
    /// place in `held_lately` takes no lock (a table's entries ask once per
    /// list and view, `crate::draw`'s `Seen`; root views, vertex buffers
    /// and the heap pass ask at their every use).
    pub(crate) fn hold_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let copy = std::sync::Arc::as_ptr(shadow) as usize;
        // (A copy is its own line of memory at least: the bits above 6.)
        let lately = &self.held_lately[(copy >> 6) % HELD_LATELY];
        let first = if lately.get() == copy {
            false
        } else {
            let first = self.deferred().hold_copy_slot(copy, || shadow.clone());
            lately.set(copy);
            first
        };
        #[cfg(feature = "diagnostics")]
        {
            use crate::descriptor::host::drawstat;
            drawstat::add(if first { drawstat::COPIES_HELD } else { drawstat::COPIES_HELD_AGAIN }, 1);
        }
        first
    }

    /// Diagnostics (the repeat check): whether the list holds `shadow`.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds_copy(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        let deferred = self.deferred();
        deferred.copies_held.contains_key(&key) || deferred.heap_copies.as_ref().is_some_and(|heap| heap.contains_key(&key))
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep<T: Interface>(&self, object: &T) {
        let mut deferred = self.deferred();
        if deferred.kept_ids.insert(object.as_raw() as usize) {
            let unknown = if T::UNKNOWN {
                // SAFETY: `T::UNKNOWN` guarantees an `IUnknown`-derived vtable; clone calls AddRef directly.
                Some(unsafe { <windows::core::IUnknown as Interface>::from_raw(object.clone().into_raw()) })
            } else {
                object.cast::<windows::core::IUnknown>().ok()
            };
            deferred.kept.extend(unknown);
        }
    }

    #[cfg(test)]
    pub(crate) fn kept_for_test(&self, object: &impl Interface) -> bool {
        self.deferred().kept_ids.contains(&(object.as_raw() as usize))
    }

    /// Whether this is the list's first sight of `id` since its reset: the
    /// address of a thing alive that the list then holds as one
    /// ([`HostList::hold`]), among the objects' own ([`HostList::keep`]).
    pub(crate) fn first(&self, id: usize) -> bool {
        self.deferred().kept_ids.insert(id)
    }

    /// Keeps `thing` until the list is reset (after it has run, or without
    /// running).
    pub(crate) fn hold(&self, thing: Box<dyn std::any::Any + Send>) {
        self.deferred().held.push(thing);
    }

    /// The title's occlusion queries on the list (`crate::query`).
    pub(crate) fn queries(&self) -> &crate::query::OnList {
        &self.queries
    }

    /// The list's number since its last reset ([`HostList::id`]).
    pub(crate) fn id(&self) -> u64 {
        self.id.get()
    }

    /// What `crate::barriers` keeps of the list's draws and barrier calls.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn barrier_marks(&self) -> RefMut<'_, crate::barriers::Marks> {
        self.barrier_marks.borrow_mut()
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Runs `work` when the list is submitted, in order with its copies.
    /// `work` may write title memory (refreshes after it copy again).
    pub(crate) fn defer(&self, work: impl Fn() + Send + 'static) {
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Run(Box::new(work)));
        deferred.refreshed.clear();
        deferred.gpu_writes.clear();
        self.has_cpu_copies.set(true);
        self.refresh_epoch.set(self.refresh_epoch.get() + 1);
    }

    /// As [`HostList::defer`], for work that writes only host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work)));
    }

    /// As [`HostList::defer_host`], recording the title-memory range
    /// `[src, src + len)` read by `work` so late-wait / relay waits for
    /// in-flight writes to that range.
    pub(crate) fn defer_host_read(&self, src: *const u8, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred()
            .copies
            .push(Step::HostRead(src as usize, len, Box::new(work)));
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges).
    /// Runs deferred host steps on this list and returns whether `deferred`
    /// contained any queued work (checked before `at_close.run(false)` clears
    /// close-time fills).
    fn run_deferred(&self, batch: &mut Batch, direct_overwrite: bool, card_fills: &mut Vec<CardFill>) -> DeferredFlags {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        #[cfg(feature = "diagnostics")]
        {
            crate::texlevels::submitted(std::ptr::from_ref(self) as usize, started());
            // Diagnostics: the pass recorder's executions on the list get their
            // submission (`crate::passrec`).
            crate::passrec::submitted(self);
        }
        self.card_declared.borrow_mut().clear();
        self.card_closed.borrow_mut().clear();
        let mut deferred = self.deferred();
        let mut flags = DeferredFlags {
            had_deferred: !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.copies_held.is_empty()
                && deferred.heap_copies.is_none()
                && deferred.held.is_empty()
                && deferred.textures.is_empty()
                && deferred.writes.is_empty()
                && deferred.backs.is_empty()
                && deferred.at_close.is_empty()),
            ends_at_write: deferred.ends_at_write,
            has_backs: !deferred.backs.is_empty(),
            has_writes: !deferred.writes.is_empty(),
            has_card_closed: false,
        };
        // Fills held for a close that did not come; with the check,
        // those done at the close against their sources now.
        deferred.at_close.run(false);
        if !flags.had_deferred || direct_overwrite {
            return flags;
        }
        let has_planned = PLANNED.with(|p| !p.borrow().is_empty());
        for step in &deferred.copies {
            // Timed only where it is counted (the CPU's copies, fills and
            // steps of ours): most steps are refreshes and shader-write
            // declarations, 14,000 a frame, and a clock read each was part
            // of a run's 2.3% of the submitting thread in the clock.
            #[cfg(feature = "diagnostics")]
            let started = matches!(step, Step::Copy(..) | Step::Fill(..) | Step::Run(_) | Step::Host(_) | Step::HostRead(..))
                .then(std::time::Instant::now);
            #[cfg(not(feature = "diagnostics"))]
            let started = matches!(step, Step::Copy(..) | Step::Fill(..)).then(std::time::Instant::now);
            let since = || started.map_or(0, |s| s.elapsed().as_micros() as u64);
            let copied = match step {
                &Step::Copy(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, behind the flights ([`copy_late`]).
                    if has_planned
                        && let Some((source, dest, extra)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                            Some(Planned::Copy(a, b, _, _, extra)) => Some((a.clone(), b.clone(), extra.clone())),
                            _ => None,
                        })
                    {
                        self.copy_on_card(&source, &dest, dst, src, len, batch);
                        CARD_ORDER[0].fetch_add(1, Ordering::Relaxed);
                        CARD_ORDER[1].fetch_add(len as u64, Ordering::Relaxed);
                        // Other copies over the destination's bytes that the
                        // submission refreshes after the copy: the same.
                        for (other, a, b) in &extra {
                            self.copy_on_card(&source, other, *a, src + (a - dst), b - a, batch);
                            CARD_ORDER[8].fetch_add(1, Ordering::Relaxed);
                        }
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    batch.title_written();
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, true);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    len
                }
                &Step::Fill(dst, src, len, made) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Copies, 1);
                        add(C::CopyBytes, len as u64);
                    }
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = made;
                    // On the card, in the submission's prelude ([`fill_late`]).
                    if has_planned
                        && let Some((shadow, chunk, at, from)) = PLANNED.with(|p| match p.borrow().get(&(step as *const Step as usize)) {
                            Some(Planned::Fill(shadow, chunk, at, from, ..)) => Some((shadow.clone(), chunk.clone(), *at, *from)),
                            _ => None,
                        })
                    {
                        // The title's bytes there first (the refresh leaves
                        // what the shaders are writing alone); they go up
                        // ahead of the lists.
                        batch.add(&shadow, src, len);
                        card_fills.push((chunk, at, shadow, from, len as u64));
                        FILL_LATE[0].fetch_add(1, Ordering::Relaxed);
                        FILL_LATE[4].fetch_add(len as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::safecopy::count_step(made, crate::safecopy::how::CARD, len);
                        continue;
                    }
                    let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    // Its source in place where views the runtime mapped
                    // show it (`crate::safecopy::read`).
                    let read = crate::safecopy::step();
                    copy_mapped(dst as *mut u8, src as *const u8, len, false);
                    #[cfg(feature = "diagnostics")]
                    crate::safecopy::count_step(made, read.how(), len);
                    drop(read);
                    len
                }
                Step::Refresh(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    // What other copies' shaders write there, from them on
                    // the card behind the flights ([`refresh_late`]): those
                    // bytes closed to this copy's refreshes first (the
                    // refresh leaves them as they are), until this flight
                    // lands.
                    if has_planned {
                        PLANNED.with(|p| {
                            if let Some(Planned::Refresh(pieces)) = p.borrow().get(&(step as *const Step as usize)) {
                                for (source, a, b) in pieces {
                                    if let (Some(from), Some(to)) = (source.offset_in(*a as u64), shadow.offset_in(*a as u64)) {
                                        {
                                            let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                                            shadow.closing(*a, b - a);
                                        }
                                        self.card_closed.borrow_mut().push((
                                            shadow.clone(),
                                            *a,
                                            b - a,
                                            source.clone(),
                                        ));
                                        flags.has_card_closed = true;
                                        CARD_COPIES.with(|c| {
                                            c.borrow_mut().push(CardCopy {
                                                src: source.clone(),
                                                from,
                                                dst: shadow.clone(),
                                                to,
                                                len: (b - a) as u64,
                                            })
                                        });
                                        CARD_ORDER[4].fetch_add((b - a) as u64, Ordering::Relaxed);
                                    }
                                }
                                CARD_ORDER[3].fetch_add(1, Ordering::Relaxed);
                                if !shadow.carded() {
                                    CARD_ORDER[9].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        });
                    }
                    batch.add(shadow, *address, *len);
                    continue;
                }
                Step::Exact(shadow, address, len) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Refreshes, 1);
                        add(C::RefreshBytes, *len as u64);
                    }
                    batch.add_exact(shadow, *address, *len);
                    continue;
                }
                Step::Run(work) | Step::Host(work) | Step::HostRead(_, _, work) => {
                    if matches!(step, Step::Run(_)) {
                        batch.title_written();
                    }
                    let phase = crate::vmcalls::enter(crate::vmcalls::Phase::Steps);
                    work();
                    drop(phase);
                    // It wrote title memory, where is not known here: the
                    // submission's one asking ends, later refreshes ask anew.
                    if matches!(step, Step::Run(_)) {
                        crate::watch::ask_once_end();
                    }
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, since());
                    }
                    continue;
                }
                Step::GpuWrite(shadow, address, len) => {
                    // The shaders start from the title's data: this copy's
                    // pending refresh first. The other copies' wait for
                    // the next flush of all (flushing all of them at every
                    // range a dispatch writes made thousands of write-watch
                    // askings a frame).
                    let key = (std::sync::Arc::as_ptr(shadow) as usize, *address, *len);
                    let first_write = batch.gpu_writes.insert(key);
                    if first_write || batch.has_pending(shadow) {
                        batch.flush_one(shadow);
                    }
                    if first_write {
                        #[cfg(feature = "diagnostics")]
                        let snapshot = std::time::Instant::now();
                        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::Declare);
                        shadow.writing(*address, *len);
                        #[cfg(feature = "diagnostics")]
                        {
                            add(C::GpuWrites, 1);
                            add(C::SnapshotUs, snapshot.elapsed().as_micros() as u64);
                        }
                    }
                    continue;
                }
            };
            PREPARING[0].fetch_add(since(), Ordering::Relaxed);
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
        flags
    }
}

/// Summary flags returned by [`HostList::run_deferred`] so [`Host::submit`]
/// can skip re-locking `card_closed` and `deferred` in the send path.
#[derive(Clone, Copy, Default)]
struct DeferredFlags {
    had_deferred: bool,
    ends_at_write: bool,
    has_backs: bool,
    has_writes: bool,
    has_card_closed: bool,
}

/// A card-side prelude fill: scratch chunk, destination offset, source shadow,
/// source offset, and byte length.
type CardFill = (ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64);

/// A submission's refreshes of host copies run on several threads, a copy
/// to a thread, when a flush holds four or more.
///
/// A submission brings some sixty copies up to date: for each, the pages
/// the title wrote are asked for and read through the kernel into the
/// copy. One after the other on the submitting thread that was the frame
/// line's "copies", 45-50 ms a frame, and the copies have nothing to do
/// with one another: each refresh writes its own copy and its own notes,
/// and reads title memory. So the copies of a flush are spread over the
/// threads kept for the snapshots (`crate::shadow::wide`). The write-watch
/// journal and the guards are behind their own locks, as they are for the
/// title's threads.
const WIDE_FROM: usize = 4;

/// Since the last frame-rate line: flushes spread
/// over threads, their wall time (us), their jobs (a copy each), the jobs'
/// summed time, the longest job of each flush summed, and the time the
/// submitting thread spent in jobs itself.
#[cfg(feature = "diagnostics")]
static WIDE_REFRESH: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// A submission's refreshes not done yet, merged per buffer copy into the
/// range that covers them: done before a step that writes title memory or
/// gives a range to shaders, and before the lists run.
///
/// Also the textures brought up to date in the submission so far: most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    refreshes: Vec<Gathered>,
    /// Where each copy (by address) is in `refreshes`: the list that makes
    /// the heap's buffers ready adds some 4,100 copies, and searching them
    /// for every refresh of a submission was tens of millions of
    /// comparisons a frame.
    index: FastMap<usize, usize>,
    /// 1-entry MRU cache `(shadow_ptr, idx)` for consecutive steps on the same copy.
    last: Option<(usize, usize)>,
    /// `(shadow_ptr, address, len)` ranges already declared via `Step::GpuWrite`
    /// in this submission.
    gpu_writes: FastSet<(usize, usize, usize)>,
}

/// What a batch has gathered for one copy.
struct Gathered {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// The span that covers its plain refreshes (`Step::Refresh`; `from >
    /// to`: none).
    from: usize,
    to: usize,
    /// The ranges to bring up to date exactly (`Step::Exact`).
    exact: Vec<(usize, usize)>,
}

impl Batch {
    fn has_pending(&self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> bool {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        self.last.is_some_and(|(k, _)| k == key) || self.index.contains_key(&key)
    }

    /// The copy's entry, made if it has none.
    fn entry(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) -> &mut Gathered {
        let key = std::sync::Arc::as_ptr(shadow) as usize;
        if let Some((last_key, at)) = self.last
            && last_key == key
        {
            return &mut self.refreshes[at];
        }
        let at = match self.index.get(&key) {
            Some(&at) => at,
            None => {
                let at = self.refreshes.len();
                self.index.insert(key, at);
                self.refreshes.push(Gathered {
                    shadow: shadow.clone(),
                    from: usize::MAX,
                    to: 0,
                    exact: Vec::new(),
                });
                at
            }
        };
        self.last = Some((key, at));
        &mut self.refreshes[at]
    }

    fn add(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let end = address + len;
        let r = self.entry(shadow);
        (r.from, r.to) = (r.from.min(address), r.to.max(end));
    }

    /// A range of `shadow`'s copy to bring up to date exactly
    /// (`Step::Exact`).
    fn add_exact(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize) {
        let r = self.entry(shadow);
        r.exact.push((address, address + len));
    }

    /// Before shaders are given a range of `shadow`'s copy: its pending
    /// refresh is done, the others stay pending.
    fn flush_one(&mut self, shadow: &std::sync::Arc<crate::shadow::Shadow>) {
        let Some(at) = self.index.remove(&(std::sync::Arc::as_ptr(shadow) as usize)) else {
            return;
        };
        self.last = None;
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::RefreshOne);
        let gathered = self.refreshes.swap_remove(at);
        // The last entry took its place.
        if let Some(moved) = self.refreshes.get(at) {
            self.index.insert(std::sync::Arc::as_ptr(&moved.shadow) as usize, at);
        }
        let started = std::time::Instant::now();
        Self::update(&gathered);
        PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// Brings what was gathered for a copy up to date.
    fn update(gathered: &Gathered) {
        let Gathered { shadow, from, to, .. } = gathered;
        let mut copied = 0usize;
        // (Plain refreshes there were: `from` is their lowest address.)
        if from <= to {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            copied += shadow.update(*from, to - from);
            #[cfg(feature = "diagnostics")]
            crate::copystat::range(*from, to - from, started.elapsed().as_micros() as u64, 0);
        }
        if !gathered.exact.is_empty() {
            #[cfg(feature = "diagnostics")]
            let started = std::time::Instant::now();
            let (ranges, exact_copied, busy) = shadow.take_exact(&gathered.exact);
            copied += exact_copied;
            #[cfg(feature = "diagnostics")]
            crate::rootsize::taken_exact(ranges, exact_copied as u64, busy as u64, started.elapsed().as_micros() as u64);
            #[cfg(not(feature = "diagnostics"))]
            let _ = (ranges, busy);
        }
        if copied > 0 {
            PREPARING[1].fetch_add(copied as u64, Ordering::Relaxed);
        }
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first.
    fn title_written(&mut self) {
        self.flush();
    }

    fn flush(&mut self) {
        self.index.clear();
        self.last = None;
        if self.refreshes.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        let _phase = crate::vmcalls::enter(if self.refreshes.len() >= WIDE_FROM {
            crate::vmcalls::Phase::RefreshWide
        } else {
            crate::vmcalls::Phase::RefreshSmall
        });
        // One write-watch asking for the copies that lie close together,
        // not one per copy (skipped when `ask_once` already covers the submission).
        let ahead = self.refreshes.len() > 1 && !crate::watch::kept();
        if ahead {
            let ranges: Vec<(usize, usize)> = self
                .refreshes
                .iter()
                .filter(|r| r.from <= r.to && !r.shadow.unwatched())
                .map(|r| (r.from, r.to))
                .collect();
            crate::watch::ask_ahead(&ranges);
        }
        if self.refreshes.len() >= WIDE_FROM {
            // Each copy on its own, several at a time: a copy's refresh
            // writes that copy and reads title memory, nothing of another's.
            // The time counted is the time it took, not the threads' sum.
            let refreshes = std::mem::take(&mut self.refreshes);
            #[cfg(feature = "diagnostics")]
            {
                let wide_started = std::time::Instant::now();
                // Diagnostics ([`WIDE_REFRESH`]): each job's time, the longest,
                // and the submitting thread's own share.
                let me = std::thread::current().id();
                let times = std::sync::Arc::new([const { std::sync::atomic::AtomicU64::new(0) }; 3]);
                let n = refreshes.len() as u64;
                let times_ref = times.clone();
                crate::shadow::wide_slice(refreshes, move |gathered| {
                    let at = std::time::Instant::now();
                    Self::update(gathered);
                    let us = at.elapsed().as_micros() as u64;
                    times_ref[0].fetch_add(us, Ordering::Relaxed);
                    times_ref[1].fetch_max(us, Ordering::Relaxed);
                    if std::thread::current().id() == me {
                        times_ref[2].fetch_add(us, Ordering::Relaxed);
                    }
                });
                let wall = wide_started.elapsed().as_micros() as u64;
                for (i, v) in [1, wall, n, times[0].load(Ordering::Relaxed), times[1].load(Ordering::Relaxed), times[2].load(Ordering::Relaxed)]
                    .into_iter()
                    .enumerate()
                {
                    WIDE_REFRESH[i].fetch_add(v, Ordering::Relaxed);
                }
            }
            #[cfg(not(feature = "diagnostics"))]
            crate::shadow::wide_slice(refreshes, Self::update);
        } else {
            for gathered in self.refreshes.drain(..) {
                Self::update(&gathered);
            }
        }
        if ahead {
            crate::watch::ask_ahead_done();
        }
        PREPARING[0].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    // A title copy to or from a piece's address (`crate::pieces`) is made
    // on the card (`crate::list` `copy_owned`); here it is refused.
    if title_dst && (crate::pieces::holds(dst as u64, len as u64) || crate::pieces::holds(src as u64, len as u64)) {
        crate::pieces::refused(crate::pieces::Refused::TitleCopy, dst as u64, len as u64);
        return;
    }
    // Into a live piece's system copy: the piece does not see it (counted).
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::pieces::ours(dst as usize, len, crate::pieces::Ours::TitleCopy);
    }
    // A source in a buffer the GPU owns (`crate::wcheap`): its bytes there
    // are not the GPU's; counted by reader.
    if crate::regions::touches_taken(src as usize, len) {
        crate::regions::stale_read(src as usize, len, std::panic::Location::caller());
    }
    if len == 0 {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, len);
    #[cfg(feature = "diagnostics")]
    if title_dst {
        crate::regions::into(dst as usize, len);
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (one run: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // The kernel writes the destination: it must not be guarded. Its
    // consumers are told when this is dropped, at the function's end,
    // whichever way below the bytes went in.
    let _written = title_dst.then(|| {
        // A title copy carried out in title memory: buffer objects of
        // `crate::bufobj`'s class there leave it.
        crate::bufobj::layer_writes(dst as usize, len);
        crate::watch::writing(dst as usize, len)
    });
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    // Into title memory: through the kernel (its protection is the
    // title's, or ours just given back; `crate::safecopy` reads in place
    // only into memory of ours).
    let whole = read_to(src, dst, len, !title_dst);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !crate::texture::committed(dst, len) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len, !title_dst);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(remaining);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining, true);
            break;
        }
        // Diagnostics: a guard page in a copy's range (a thread's stack
        // beside title memory), said once per region.
        #[cfg(feature = "diagnostics")]
        if info.State == MEM_COMMIT && info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0 {
            static SAID: Mutex<Vec<usize>> = Mutex::new(Vec::new());
            let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
            if said.len() < 64 && !said.contains(&(info.AllocationBase as usize)) {
                said.push(info.AllocationBase as usize);
                tracing::debug!(
                    copy = format_args!("{:#x}+{:#x}", src as usize, len),
                    region = format_args!("{:#x}+{:#x}", info.BaseAddress as usize, info.RegionSize),
                    allocation = format_args!("{:#x}", info.AllocationBase as usize),
                    "title memory copies: a copy spans a guard page, read as zeros (said once per region, the first 64)"
                );
            }
        }
        // A guard page (a thread's stack beside title memory)
        // holds nothing of the title's GPU data: zeros, without touching it
        // (reading it takes the guard off, or overflows a stack). Two runs
        // found copies of title memory reaching ten guard pages at
        // the bottom of thread stacks (a window at 0, windows in the low
        // heaps), each read through the kernel.
        let guard = info.Protect & windows_sys::Win32::System::Memory::PAGE_GUARD != 0;
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS || guard {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n, true);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize, in_place: bool) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read_to(at as *const u8, to, n, in_place) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read_to(at as *const u8, to, n, in_place) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    // SAFETY: inside the destination, which is mapped.
                    unsafe { to.write_bytes(0, n) };
                }
            });
        }
    });
}

/// The flights in `line`, oldest first.
fn flights_of(line: &Line) -> Vec<&Flight> {
    line.line
        .iter()
        .filter_map(|l| match l {
            Late::Run(flight) => Some(flight),
            _ => None,
        })
        .collect()
}

/// Says `flights` (oldest first, the order they land in; each host queue
/// runs its own in that order): their numbers, then each one's lists in
/// the order they run, each with its
/// pipelines (the title's programs it binds, and of the layer's own passes
/// the host ray-tracing builds and position copies).
fn say_flights(flights: &[&Flight], what: &str, error: bool) {
    macro_rules! say {
        ($($t:tt)*) => {
            if error { tracing::error!($($t)*) } else { tracing::warn!($($t)*) }
        };
    }
    let numbers: Vec<u64> = flights.iter().map(|f| f.number).collect();
    say!("{what}: {} flights, oldest first (the order they land in): submissions {numbers:?}", flights.len());
    for f in flights {
        for (k, &n) in f.order.iter().enumerate() {
            let Some(list) = f.lists.get(n).map(crate::list::Detached::host) else { continue };
            let pipelines = list.pipeline_names();
            say!(
                "{what}, submission {} ({} queue, fence {}), list {n} ({} of {} as they run): pipelines {pipelines:?}",
                f.number,
                crate::queues::name(f.queue),
                f.fence,
                k + 1,
                f.order.len()
            );
        }
    }
}

/// Diagnostics: the flights the card has not finished, as the line holds
/// them now, each with its lists' pipelines and host queue, and the first
/// one's noted commands (each host queue runs its flights in order, so the
/// card stands in that one or in the first of the other queue's). Said
/// when a wait for the card does not end ([`wait_card`]).
#[cfg(feature = "diagnostics")]
fn unfinished_flights() {
    let line = line();
    let flights = flights_of(&line);
    if flights.is_empty() {
        tracing::warn!("unfinished: no flight in the line");
        return;
    }
    say_flights(&flights, "unfinished", false);
}

/// Diagnostics: the rest of a wait for the card that already took long, in
/// 1 s slices; a removed host device ends the run here. With vkd3d-proton's
/// fault report or breadcrumbs on (`VKD3D_CONFIG=fault`, `breadcrumbs`) a
/// removed device's fences stay where they were (its `command.c`,
/// `d3d12_device_removed_unblocks_fences`), so the wait would never end.
#[cfg(feature = "diagnostics")]
fn wait_long(event: HANDLE, what: &str) {
    loop {
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 1000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        // SAFETY: a plain query.
        if let Some(host) = host()
            && unsafe { host.device.GetDeviceRemovedReason() }.is_err()
        {
            fail(format_args!("host GPU device removed while {what} waited for the card"));
        }
    }
}

/// Waits for `event`, which the card sets at a fence value. With the
/// debugging aids, a wait of more than 10 s is said (once per wait, and
/// again when it ends): a title that stops making frames with no other
/// line then shows whether the card is what it waits for (a shader that
/// does not end, a fence nothing signals) or not; a removed device found
/// after that ends the run ([`wait_long`]).
fn wait_card(event: HANDLE, what: &'static str) {
    let _noted = crate::stall::doing(crate::stall::Doing::CardWait, 0);
    #[cfg(feature = "diagnostics")]
    {
        let started = std::time::Instant::now();
        // SAFETY: an event of ours.
        if unsafe { WaitForSingleObject(event, 10_000) } != windows::Win32::Foundation::WAIT_TIMEOUT {
            return;
        }
        tracing::warn!(what, "card wait: not ended after 10 s");
        unfinished_flights();
        wait_long(event, what);
        tracing::warn!(what, ms = started.elapsed().as_millis() as u64, "card wait: ended after all");
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = what;
        // SAFETY: an event of ours.
        unsafe { WaitForSingleObject(event, INFINITE) };
    }
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    // In a buffer the GPU owns (`crate::wcheap`): counted by reader.
    if crate::regions::touches_taken(src as usize, dst.len()) {
        crate::regions::stale_read(src as usize, dst.len(), std::panic::Location::caller());
    }
    read_title(src, dst)
}

/// [`read_into`] with no count of reads inside buffers the GPU owns: for
/// the one reader that is meant to read them, the upload of a taken
/// buffer's bytes to its copy on the card (`crate::shadow`).
pub(crate) fn read_title(src: *const u8, dst: &mut [u8]) -> bool {
    #[cfg(feature = "diagnostics")]
    crate::regions::read_any(src as usize, dst.len());
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_to(src, dst, len, true)
}

/// [`read`]; in place ([`crate::safecopy`]) only with `in_place` (the
/// destination is memory of ours) and where the source is known readable.
fn read_to(src: *const u8, dst: *mut u8, len: usize, in_place: bool) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // In place, with no call into the system (`crate::safecopy`), where
    // the source is known readable; else the kernel, as before.
    if in_place && crate::safecopy::read(src, dst, len) {
        return true;
    }
    if !in_place {
        crate::safecopy::not_in_place(0, len);
        crate::safecopy::step_read(crate::safecopy::how::TITLE_DST);
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    // (timed with `crate::vmcalls` in diagnostics builds)
    crate::vmcalls::timed(
        || unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) },
        |_| crate::vmcalls::Vm::Read,
    ) != 0
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether we run under Wine (ntdll exports `wine_get_version`).
pub(crate) fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // Under Wine, writes into our own process (`NtWriteVirtualMemory`,
    // `WriteProcessMemory`) are wineserver requests, thousands a second
    // in gameplay behind one busy server thread; a read of our own process
    // is copied in place, and checks that its destination is writable
    // first. So there the write is a read from the host copy into the
    // title page.
    let wine = on_wine();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        let mut done = 0;
        if wine {
            // SAFETY: the source is our mapped host copy; Wine checks the
            // destination before it copies.
            return unsafe {
                ReadProcessMemory(GetCurrentProcess(), from.cast(), at as _, n, &mut done) != 0
            };
        }
        // Elsewhere with the kernel's own call (`NtWriteVirtualMemory`) and
        // not `WriteProcessMemory`, which first asks what the pages are (as
        // `VirtualQuery` does: about 2 ms a call in the title's big pools,
        // see [`copy_mapped`]): putting back what shaders wrote cost
        // 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their
        // size.
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination and writes nothing it cannot (the caller opened its
        // guards: `crate::watch::writing`).
        unsafe { NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0 }
    };
    // (timed with `crate::vmcalls` in diagnostics builds)
    let write = |at: usize, n: usize| crate::vmcalls::timed(|| write(at, n), |_| crate::vmcalls::Vm::Write);
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if !write(at, n) {
                    crate::shadow::race(7, || format!("our write into title memory at {at:#x}+{n:#x} failed"));
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn read_back_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        // A piece of a heap of ours (`crate::heaps`): a copy fills what is
        // read from it.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::ReadBack,
            pool,
            size,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_FLAG_NONE,
        ) {

            return Some(buffer);
        }
        crate::made::at("read-back buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a read-back buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);

            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no read-back buffer");
                None
            }
        }
    }

    /// A buffer in the upload heap, mapped for writing, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn upload_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        // A piece of a heap of ours (`crate::heaps`): the CPU fills what it
        // sends, so what the piece held before does not matter.
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Upload,
            pool,
            size,
            D3D12_RESOURCE_STATE_GENERIC_READ,
            D3D12_RESOURCE_FLAG_NONE,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live upload buffer, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {

                return Some((buffer, data.cast()));
            }
        }
        crate::made::at("upload buffer", size);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);

                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no upload buffer");
                None
            }
        }
    }
}


/// What a list notes as its last use of a texture for every use that
/// reads it ([`use_class`]): by shaders through a view (both shader read
/// states), by a depth view that writes no plane (the depth read state),
/// as a copy's or resolve's source. One for every read: a depth texture
/// one draw tests and another's shaders read is used the same way by
/// both.
pub(crate) const TEXTURE_READ: u32 = 0x20 | 0x40 | 0x80;

/// A use that needs legacy state `state` as a list notes it
/// (`HostList::uses`): the state for one that writes the texture,
/// [`TEXTURE_READ`] for one that reads it.
pub(crate) fn use_class(state: u32) -> u32 {
    if state & WRITE_STATES != 0 { state } else { TEXTURE_READ }
}

/// `state` without the bits a host texture's flags `flags` forbid: the
/// console lets the title name states its own resources allow (unordered
/// access on a depth target, whose host copy cannot have both).
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in seven runs, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::debug!(
                "card memory: the system changed its budget from {} MB to {} MB (frame {}); at the last look {} MB of \
                 the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        Some([own.Budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// The host adapter's dedicated video memory in bytes (its physical
    /// size), or 0 where it cannot be asked. Unlike [`Self::video_memory`]'s
    /// budget this does not move with other processes or `--card-budget`.
    pub(crate) fn adapter_memory(&self) -> u64 {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .map_or(0, |d| d.DedicatedVideoMemory as u64)
    }

    /// Whether the host GPU adapter is a discrete NVIDIA GPU (`VendorId == 0x10de`).
    pub(crate) fn is_discrete_nvidia(&self) -> bool {
        self.adapter
            .as_ref()
            .and_then(|a| unsafe { a.GetDesc1() }.ok())
            .is_some_and(|d| d.VendorId == 0x10de && d.DedicatedVideoMemory > 0)
    }

    pub(crate) fn is_nvidia_wine(&self) -> bool {
        on_wine() && self.adapter.as_ref().is_some_and(|adapter| {
            // SAFETY: plain DXGI descriptor query on a live adapter.
            unsafe { adapter.GetDesc1() }.is_ok_and(|desc| desc.VendorId == 0x10de)
        })
    }

    /// Whether the active adapter is a native Windows NVIDIA Blackwell GPU
    /// (used to scope `#249`'s `ptxas` OOM workaround away from Ada/Ampere `#1201`).
    pub(crate) fn is_nvidia_blackwell(&self) -> bool {
        static BLACKWELL: OnceLock<bool> = OnceLock::new();
        *BLACKWELL.get_or_init(|| {
            if on_wine() {
                return false;
            }
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI descriptor query on live adapter.
            let Ok(desc) = (unsafe { adapter.GetDesc1() }) else {
                return false;
            };
            if desc.VendorId != 0x10de {
                return false;
            }
            let len = desc
                .Description
                .iter()
                .position(|&c| c == 0)
                .unwrap_or(desc.Description.len());
            let name = String::from_utf16_lossy(&desc.Description[..len]);
            is_nvidia_blackwell_description(&name)
        })
    }

    /// Converts the UMD version returned by DXGI to NVIDIA's public driver version.
    fn nvidia_driver_version_from_umd(umd: u64) -> u32 {
        let build = ((umd >> 16) & 0xffff) as u32;
        let revision = (umd & 0xffff) as u32;
        (build % 10) * 10_000 + revision
    }

    /// NVIDIA display driver version (e.g. `61664` for `616.64`) on native
    /// Windows (`VendorId == 0x10de` and `!on_wine()`), via `IDXGIAdapter::CheckInterfaceSupport`.
    pub(crate) fn nvidia_driver_version(&self) -> Option<u32> {
        static VERSION: OnceLock<Option<u32>> = OnceLock::new();
        *VERSION.get_or_init(|| {
            if on_wine() {
                return None;
            }
            let adapter = self.adapter.as_ref()?;
            // SAFETY: plain DXGI descriptor query on live adapter.
            let desc = unsafe { adapter.GetDesc1() }.ok()?;
            if desc.VendorId != 0x10de {
                return None;
            }
            // SAFETY: queries the UMD version for IDXGIDevice on this adapter.
            let umd = unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.ok()? as u64;
            Some(Self::nvidia_driver_version_from_umd(umd))
        })
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::debug!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be \
             reserved, {} MB reserved",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    /// [`Host::shared_buffer`] for a taker that writes every byte it later
    /// reads: a piece of a heap of ours (`crate::heaps`), not zeroed; a
    /// committed one where none can be placed.
    #[track_caller]
    pub(crate) fn shared_scratch(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        if let Some(buffer) = crate::heaps::buffer(
            &self.device,
            crate::heaps::Kind::Shared,
            pool,
            size,
            D3D12_RESOURCE_STATE_COMMON,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ) {
            let mut data = std::ptr::null_mut();
            // SAFETY: a live buffer in memory the CPU maps, mapped whole.
            if unsafe { buffer.Map(0, None, Some(&mut data)) }.is_ok() {
                return Some((buffer, data.cast()));
            }
        }
        self.shared_buffer(pool, size)
    }

    /// A buffer in system memory the CPU maps and shaders read and write,
    /// counted in `pool` (`crate::hostmem`); committed, so zeroed.
    #[track_caller]
    pub(crate) fn shared_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        crate::made::at("shared buffer", size);
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &heap, b);
                    crate::residency::set_resource(&self.device, b, crate::residency::Priority::Low);

                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no shared buffer");
                None
            }
        }
    }

    /// A buffer in the card's memory that the CPU maps (write-combined, over
    /// the bus: the CPU should write it and not read it) and shaders read,
    /// if the host has such heaps (`GPUUploadHeapSupported`; a large BAR).
    /// Starts in the common state. Counted in `pool` (`crate::hostmem`).
    pub(crate) fn card_mapped_buffer(&self, pool: Pool, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        self.card_mapped_buffer_as(pool, size, false)
    }

    /// [`Host::card_mapped_buffer`], with `uav` one shaders may also write
    /// (unordered access). Uses `D3D12_HEAP_TYPE_GPU_UPLOAD` when advertised,
    /// or opt-in NVAPI CPU-visible VRAM (`nvapi_cvv = on` / `DELPHINIUM_CVV=1`) on
    /// discrete NVIDIA cards whose BAR1 exceeds 256 MiB (e.g. RTX 20 Turing
    /// with expanded BAR1 or Windows 10 / pre-24H2 RTX 30/40/50 with ReBAR).
    pub(crate) fn card_mapped_buffer_as(
        &self,
        pool: Pool,
        size: u64,
        uav: bool,
    ) -> Option<(ID3D12Resource, *mut u8)> {
        #[derive(Clone, Copy)]
        enum Kind {
            GpuUpload,
            Cvv,
        }
        static KIND: OnceLock<Option<Kind>> = OnceLock::new();
        let kind = (*KIND.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS16::default();
            // SAFETY: a plain query into a struct of its size.
            let asked = unsafe {
                self.device.CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS16,
                    (&raw mut options).cast(),
                    size_of_val(&options) as u32,
                )
            };
            if asked.is_ok() && options.GPUUploadHeapSupported.as_bool() {
                tracing::info!(supported = true, way = "GPU_UPLOAD", "card memory the CPU maps");
                crate::nvapi::note_status("D3D12 GPU_UPLOAD already active (CVV not needed)");
                Some(Kind::GpuUpload)
            } else if self.is_discrete_nvidia()
                && let Some(total) = crate::nvapi::cpu_visible_vidmem(&self.device)
            {
                if crate::nvapi::has_expanded_bar(total) {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = true,
                        way = "NVAPI CVV",
                        cvv_mib = mib,
                        "card memory the CPU maps"
                    );
                    crate::nvapi::note_status(format!("active: NVAPI CVV ({mib} MiB BAR1)"));
                    Some(Kind::Cvv)
                } else {
                    let mib = total >> 20;
                    tracing::info!(
                        supported = false,
                        cvv_mib = mib,
                        "card memory the CPU maps (NVAPI CVV is not larger than 256 MiB)"
                    );
                    crate::nvapi::note_status(format!("inactive: BAR1 only {mib} MiB (needs > 256 MiB)"));
                    None
                }
            } else {
                tracing::info!(supported = false, "card memory the CPU maps");
                crate::nvapi::note_status("off or unavailable");
                None
            }
        }))?;
        let reported_heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if uav { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
            ..Default::default()
        };
        // Keep `placed_heap` declared before `buffer` so on any error path `buffer` drops first.
        let mut placed_heap: Option<ID3D12Heap> = None;
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            let created = match kind {
                Kind::GpuUpload => self.device.CreateCommittedResource(
                    &reported_heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                ),
                Kind::Cvv => {
                    let heap = crate::nvapi::create_cpu_visible_heap(&self.device, size);
                    match heap {
                        Ok(heap) => {
                            let r = self.device.CreatePlacedResource(
                                &heap,
                                0,
                                &desc,
                                D3D12_RESOURCE_STATE_COMMON,
                                None,
                                &mut buffer,
                            );
                            placed_heap = Some(heap);
                            r
                        }
                        Err(e) => Err(e),
                    }
                }
            };
            created.and_then(|()| {
                let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                if let Some(heap) = &placed_heap {
                    // Keep the NVAPI CVV heap alive at least as long as its placed buffer.
                    const CVV_HEAP_KEY: windows::core::GUID =
                        windows::core::GUID::from_u128(0x4f78_1c83_9b0a_4d62_a3f1_28e9_6c0d_5a11);
                    b.SetPrivateDataInterface(&CVV_HEAP_KEY, heap)?;
                }
                b.Map(0, None, Some(&mut data))
            })
        };
        match made {
            Ok(()) => Some((
                buffer.inspect(|b| {
                    crate::hostmem::committed(pool, &reported_heap, b);
                    if let Some(heap) = &placed_heap {
                        crate::residency::set_heap(&self.device, heap, crate::residency::Priority::Elevated);
                    } else {
                        crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);
                    }

                })?,
                data.cast(),
            )),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no buffer in the card's memory that the CPU maps");
                None
            }
        }
    }

    fn uav_desc(size: u64) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        }
    }

    /// Small committed buffers can cost 256 KiB each. Use fresh, zeroed ranges
    /// and preserve the COMMON initial state used by the copy and hash passes.
    pub(crate) fn copy_buffer(&self, size: u64) -> Option<crate::ownedslab::CopyBuffer> {
        use crate::ownedslab::{self, Class};
        if !size.is_multiple_of(256 << 10)
            && let Some((heap, offset, placed)) = ownedslab::place(size, Class::Copy)
        {
            let mut buffer = None;
            // SAFETY: this aligned range has never been used. The resource holds
            // its heap even if a command list keeps it longer than the shadow.
            let result = unsafe {
                self.device.CreatePlacedResource(
                    &heap, offset, &Self::uav_desc(size), D3D12_RESOURCE_STATE_COMMON, None, &mut buffer,
                )
            };
            if result.is_ok() && let Some(b) = buffer.filter(|b| ownedslab::hold(b, &heap)) {
                return Some((b, Some(placed)));
            }
        }
        self.uav_buffer(Pool::Copies, size).map(|b| (b, None))
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state, counted in `pool`
    /// (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer(&self, pool: Pool, size: u64) -> Option<ID3D12Resource> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = Self::uav_desc(size);
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        match made {
            Ok(()) => buffer.inspect(|b| {
                crate::hostmem::committed(pool, &heap, b);
                crate::residency::set_resource(&self.device, b, crate::residency::Priority::Elevated);

            }),
            Err(e) => {
                tracing::warn!(error = %e, size, "host buffers: no unordered-access buffer");
                None
            }
        }
    }

    /// Title memory synchronized with enhanced barriers. Creating the buffer
    /// with an initial layout keeps copies and shader accesses in the same
    /// barrier model, including when a copy destination becomes a source in
    /// one ExecuteCommandLists scope.
    pub(crate) fn owned_title_buffer(
        &self,
        size: u64,
        placement: Option<(&ID3D12Heap, u64)>,
    ) -> Option<ID3D12Resource> {
        let device = self.device.cast::<ID3D12Device10>().ok()?;
        let desc = D3D12_RESOURCE_DESC1 {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: a plain buffer, with a live heap for a placed allocation.
        let made = unsafe {
            if let Some((heap, offset)) = placement {
                device.CreatePlacedResource2(heap, offset, &desc, D3D12_BARRIER_LAYOUT_UNDEFINED, None, None, &mut buffer)
            } else {
                crate::made::at("card buffer", size);
                MADE[4].fetch_add(1, Ordering::Relaxed);
                MADE[5].fetch_add(size, Ordering::Relaxed);
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource3(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_BARRIER_LAYOUT_UNDEFINED,
                    None,
                    None,
                    None,
                    &mut buffer,
                ).map(|()| {
                    if let Some(buffer) = &buffer {
                        crate::hostmem::committed(Pool::Copies, &heap, buffer);
                        crate::residency::set_resource(&self.device, buffer, crate::residency::Priority::Elevated);

                    }
                })
            }
        };
        match made {
            Ok(()) => buffer,
            Err(error) => {
                tracing::warn!(%error, size, placed = placement.is_some(), "host buffers: no GPU-owned title buffer");
                None
            }
        }
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes (a multiple of
    /// 64 KiB) placed at byte `lead` (a multiple of 64 KiB) of a heap of its
    /// own in the card's memory, `lead + size` bytes, running to its end,
    /// with the heap: the buffer's bytes are the heap's, so a further buffer
    /// placed in the heap shows the same bytes from another first byte
    /// ([`Host::uav_buffer_from`]), also one from below the buffer's.
    /// Zeroed, as a committed buffer is: the heap is new and made zeroed.
    /// The heap is counted in `pool` (`crate::hostmem`).
    #[track_caller]
    pub(crate) fn uav_buffer_in_heap(&self, pool: Pool, size: u64, lead: u64) -> Option<(ID3D12Resource, ID3D12Heap)> {
        crate::made::at("card buffer", size);
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: lead.saturating_add(size).max(1),
            Properties: D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { self.device.CreateHeap(&desc, &mut heap) };
        let heap = match made.ok().and(heap) {
            Some(heap) => heap,
            None => {
                tracing::warn!(size, "host buffers: no heap in the card's memory for an unordered-access buffer");
                return None;
            }
        };
        crate::hostmem::heap(pool, &heap);
        crate::residency::set_heap(&self.device, &heap, crate::residency::Priority::Elevated);
        let buffer = self.uav_buffer_from(&heap, lead, size)?;

        Some((buffer, heap))
    }

    /// A buffer as [`Host::uav_buffer`]'s of `size` bytes placed at byte
    /// `from` (a multiple of 64 KiB) of `heap`, a heap of
    /// [`Host::uav_buffer_in_heap`]'s: it takes no memory of its own and
    /// shows the heap's bytes from `from` on.
    pub(crate) fn uav_buffer_from(&self, heap: &ID3D12Heap, from: u64, size: u64) -> Option<ID3D12Resource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation in a live heap.
        let made =
            unsafe { self.device.CreatePlacedResource(heap, from, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer) };
        match made {
            Ok(()) => buffer,
            Err(e) => {
                tracing::warn!(error = %e, from, size, "host buffers: no unordered-access buffer placed in its heap");
                None
            }
        }
    }
}

/// The address a device-removed page fault really was at, when the
/// runtime reports it cut to 48 bits: bit 47 set and nothing above it.
/// Intel's runtime gives `0xb80210040000` for an allocation it lists at
/// `0xffffb80210040000` (#2246). No host hands out GPU addresses past
/// 128 TiB without the sign-extended top bits, so such a value is always the
/// cut form; anything else is the address as it is (`None`).
fn sign_extended_fault(va: u64) -> Option<u64> {
    (va >> 47 == 1).then_some(va | 0xffff_0000_0000_0000)
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), grouped by the surrounding barriers.
fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th.
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        text.push_str(&format!("; command {i} (op {})", op.0));
    }
    text
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}


pub(crate) fn is_nvidia_blackwell_description(description: &str) -> bool {
    let upper = description.to_ascii_uppercase();
    if upper.contains("BLACKWELL") {
        return true;
    }
    if upper.contains("QUADRO")
        || upper.contains("RTX 5000")
        || upper
            .split(|c: char| !c.is_ascii_alphanumeric())
            .any(|w| w == "ADA")
    {
        return false;
    }
    upper.contains("RTX 50")
}

#[cfg(test)]
mod lazy_touch_and_submit_tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn sparse_tile_mappings_wait_only_before_unmaps() {
        let operations = |unmaps| {
            let calls = std::cell::RefCell::new(Vec::new());
            let record = |name| calls.borrow_mut().push(name);
            Host::send_tile_mappings(
                unmaps,
                || record("wait for copies"),
                || record("order graphics after compute"),
                || record("mark graphics send"),
                || record("update tile mappings"),
            );
            calls.into_inner()
        };
        assert_eq!(
            operations(true),
            ["wait for copies", "order graphics after compute", "update tile mappings"]
        );
        assert_eq!(
            operations(false),
            ["mark graphics send", "update tile mappings"]
        );
    }

    fn linear_push_declared(out: &mut Vec<(usize, Vec<(usize, usize)>)>, key: usize, range: (usize, usize)) {
        match out.iter_mut().find(|(k, _)| *k == key) {
            Some((_, ranges)) => {
                if !ranges.contains(&range) {
                    ranges.push(range);
                }
            }
            None => out.push((key, vec![range])),
        }
    }

    #[test]
    fn declared_writes_dedup_matches_linear_reference() {
        let fixed = [
            (0x100usize, (0usize, 64usize)),
            (0x200, (128, 256)),
            (0x100, (0, 64)),
            (0x100, (0, 128)),
            (0x300, (64, 96)),
            (0x200, (128, 256)),
            (0x200, (512, 640)),
            (0x100, (256, 512)),
        ];
        let mut fast: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key: FastMap<usize, usize> = FastMap::default();
        let mut linear: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for &(key, range) in &fixed {
            push_declared_range(&mut fast, &mut by_key, key, || key, range);
            linear_push_declared(&mut linear, key, range);
        }
        assert_eq!(fast, linear);

        // Deterministic fuzz over interleaved keys and partially repeated ranges.
        let mut seed: u64 = 0x5EED_CAFE_BABE_1234;
        let mut next = || -> usize {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as usize
        };
        let mut fast_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut by_key_fuzz: FastMap<usize, usize> = FastMap::default();
        let mut linear_fuzz: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for _ in 0..300 {
            let key = 0x1000 + (next() % 17) * 8;
            let addr = (next() % 12) * 64;
            let len = ((next() % 4) + 1) * 64;
            let range = (addr, addr + len);
            push_declared_range(&mut fast_fuzz, &mut by_key_fuzz, key, || key, range);
            linear_push_declared(&mut linear_fuzz, key, range);
        }
        assert_eq!(fast_fuzz, linear_fuzz);
    }

    #[test]
    fn flight_touch_pending_materializes_lazily_and_caches() {
        let touch = FlightTouch::Pending {
            noted: PreludeNotes { moves: vec![11, 22], read: vec![33, 44] },
            from: 42,
            built: std::sync::OnceLock::new(),
        };
        match &touch {
            FlightTouch::Pending { built, .. } => assert!(built.get().is_none()),
            FlightTouch::Ready(_) => panic!("expected Pending"),
        }
        let calls = AtomicUsize::new(0);
        let first = touch.get_or_build(|noted, from| {
            calls.fetch_add(1, Ordering::Relaxed);
            Touch::of(&[], None, noted, from)
        });
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert_eq!(first.from, 42);
        assert!(first.textures.get(&11).is_some_and(|u| u.bracket && !u.write));
        assert!(first.textures.get(&22).is_some_and(|u| u.bracket && !u.write));
        assert!(first.fills.contains(&33));
        assert!(first.fills.contains(&44));

        let second = touch.get_or_build(|_, _| panic!("builder must not run twice"));
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(std::ptr::eq(first, second));
    }

    #[test]
    fn flight_touch_ready_returns_without_invoking_builder() {
        let touch = FlightTouch::Ready(Box::new(Touch { from: 99, ..Touch::default() }));
        let got = touch.get_or_build(|_, _| panic!("Ready touch must not invoke builder"));
        assert_eq!(got.from, 99);
    }

    #[test]
    fn clone_step_shadow_returns_none_for_out_of_bounds() {
        assert!(clone_step_shadow(&[], 0, 0).is_none());
    }
}

#[cfg(test)]
pub(crate) mod wait_test_support;

#[cfg(test)]
mod initialized_host_tests {
    use super::initialized;
    use std::sync::OnceLock;

    #[test]
    fn optional_lookup_does_not_initialize_the_cell() {
        let cell = OnceLock::<Option<u8>>::new();
        assert_eq!(initialized(&cell), None);
        assert!(cell.get().is_none());
        cell.set(Some(7)).expect("set test host");
        assert_eq!(initialized(&cell), Some(&7));
    }
}

#[cfg(test)]
pub(crate) mod pix_test_support {
    use super::*;
    use std::ffi::c_void;
    use std::mem::{offset_of, size_of};
    use std::sync::Arc;

    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) enum MockListPixOp {
        SetMarker(String),
        BeginEvent(String),
        EndEvent,
        Close,
    }

    const VTBL_SLOTS: usize = size_of::<ID3D12GraphicsCommandList7_Vtbl>() / size_of::<*const ()>();
    const SLOT_ADD_REF: usize = 1;
    const SLOT_RELEASE: usize = 2;
    const SLOT_CLOSE: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, Close) / size_of::<*const ()>();
    const SLOT_OM_SET_RENDER_TARGETS: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, OMSetRenderTargets) / size_of::<*const ()>();
    const SLOT_SET_MARKER: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, SetMarker) / size_of::<*const ()>();
    const SLOT_BEGIN_EVENT: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, BeginEvent) / size_of::<*const ()>();
    const SLOT_END_EVENT: usize =
        offset_of!(ID3D12GraphicsCommandList_Vtbl, EndEvent) / size_of::<*const ()>();

    #[repr(C)]
    struct MockD3D12List {
        vtbl: *const [*const (); VTBL_SLOTS],
        refs: AtomicU32,
        ops: Arc<Mutex<Vec<MockListPixOp>>>,
        failures: Arc<Mutex<Vec<String>>>,
    }

    pub(crate) struct MockListLog {
        pub(crate) ops: Arc<Mutex<Vec<MockListPixOp>>>,
        pub(crate) failures: Arc<Mutex<Vec<String>>>,
    }

    static UNEXPECTED_MOCK_CALLS: AtomicU32 = AtomicU32::new(0);

    impl MockListLog {
        pub(crate) fn assert_no_failures(&self) {
            let failures = self.failures.lock().unwrap_or_else(|e| e.into_inner());
            assert!(
                failures.is_empty(),
                "mock D3D12 command list failures: {failures:?}"
            );
            assert_eq!(
                UNEXPECTED_MOCK_CALLS.load(Ordering::Relaxed),
                0,
                "unexpected D3D12 command list vtable call in unit test"
            );
        }
    }

    fn decode_wide_arg(metadata: u32, data: *const c_void, size: u32) -> Result<String, String> {
        if metadata != 0 {
            return Err(format!(
                "host list must forward UTF-16LE (metadata 0), got {metadata}"
            ));
        }
        if data.is_null() || size < 2 || !size.is_multiple_of(2) {
            return Err(format!(
                "invalid wide marker buffer: is_null={}, size={size}",
                data.is_null()
            ));
        }
        // SAFETY: checked non-null and even `size >= 2` matching UTF-16LE buffer.
        let units = unsafe { std::slice::from_raw_parts(data.cast::<u16>(), (size / 2) as usize) };
        let end = units.iter().position(|&u| u == 0).unwrap_or(units.len());
        Ok(String::from_utf16_lossy(&units[..end]))
    }

    unsafe extern "system" fn mock_add_ref(this: *mut c_void) -> u32 {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn mock_release(this: *mut c_void) -> u32 {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
        if prev == 1 {
            drop(unsafe { Box::from_raw(this.cast::<MockD3D12List>()) });
        }
        prev - 1
    }

    unsafe extern "system" fn mock_close(this: *mut c_void) -> windows::core::HRESULT {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.ops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(MockListPixOp::Close);
        windows::core::HRESULT(0)
    }

    unsafe extern "system" fn mock_om_set_render_targets(
        _this: *mut c_void,
        _num: u32,
        _rtvs: *const D3D12_CPU_DESCRIPTOR_HANDLE,
        _single_handle: i32,
        _dsv: *const D3D12_CPU_DESCRIPTOR_HANDLE,
    ) {
    }

    unsafe extern "system" fn mock_set_marker(
        this: *mut c_void,
        metadata: u32,
        data: *const c_void,
        size: u32,
    ) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        match decode_wide_arg(metadata, data, size) {
            Ok(text) => obj
                .ops
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(MockListPixOp::SetMarker(text)),
            Err(err) => obj
                .failures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(format!("SetMarker: {err}")),
        }
    }

    unsafe extern "system" fn mock_begin_event(
        this: *mut c_void,
        metadata: u32,
        data: *const c_void,
        size: u32,
    ) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        match decode_wide_arg(metadata, data, size) {
            Ok(text) => obj
                .ops
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(MockListPixOp::BeginEvent(text)),
            Err(err) => obj
                .failures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(format!("BeginEvent: {err}")),
        }
    }

    unsafe extern "system" fn mock_end_event(this: *mut c_void) {
        let obj = unsafe { &*this.cast::<MockD3D12List>() };
        obj.ops
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(MockListPixOp::EndEvent);
    }

    unsafe extern "system" fn mock_unexpected(this: *mut c_void) -> usize {
        UNEXPECTED_MOCK_CALLS.fetch_add(1, Ordering::Relaxed);
        if !this.is_null() {
            let obj = unsafe { &*this.cast::<MockD3D12List>() };
            obj.failures
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push("unexpected D3D12 command list vtable call in unit test".to_owned());
        }
        0
    }

    const fn build_mock_vtbl() -> [*const (); VTBL_SLOTS] {
        let mut t = [mock_unexpected as *const (); VTBL_SLOTS];
        t[SLOT_ADD_REF] = mock_add_ref as *const ();
        t[SLOT_RELEASE] = mock_release as *const ();
        t[SLOT_CLOSE] = mock_close as *const ();
        t[SLOT_OM_SET_RENDER_TARGETS] = mock_om_set_render_targets as *const ();
        t[SLOT_SET_MARKER] = mock_set_marker as *const ();
        t[SLOT_BEGIN_EVENT] = mock_begin_event as *const ();
        t[SLOT_END_EVENT] = mock_end_event as *const ();
        t
    }

    #[repr(C)]
    struct SyncVtbl([*const (); VTBL_SLOTS]);
    unsafe impl Sync for SyncVtbl {}

    static MOCK_VTBL: SyncVtbl = SyncVtbl(build_mock_vtbl());

    /// Builds a standalone [`HostList`] backed by an in-memory COM vtable so
    /// list PIX marker/depth/close unit tests never create a hardware D3D12 device.
    pub(crate) fn mock_host_list() -> (HostList, MockListLog) {
        let ops = Arc::new(Mutex::new(Vec::new()));
        let failures = Arc::new(Mutex::new(Vec::new()));
        let raw = Box::into_raw(Box::new(MockD3D12List {
            vtbl: &raw const MOCK_VTBL.0,
            refs: AtomicU32::new(2),
            ops: Arc::clone(&ops),
            failures: Arc::clone(&failures),
        }));
        let list = unsafe { ID3D12GraphicsCommandList::from_raw(raw.cast()) };
        let list7 = unsafe { ID3D12GraphicsCommandList7::from_raw(raw.cast()) };
        let host_list = HostList {
            list,
            list7,
            kind: crate::allocators::DIRECT,
            deferred: RefCell::default(),
            alias_candidate: Cell::new(0),
            held_lately: std::array::from_fn(|_| Cell::new(0)),
            deferred_touches: RefCell::default(),
            buffer_touches: RefCell::default(),
            has_cpu_copies: Cell::new(false),
            scratch: RefCell::default(),
            named: RefCell::default(),
            entries: RefCell::default(),
            away: RefCell::default(),
            has_away: Cell::new(false),
            has_barrier: Cell::new(false),
            has_open_uses: Cell::new(false),
            title: false,
            dirty: Cell::new(false),
            twins: RefCell::default(),
            pass_state: Cell::new(false),
            uses_changed: Cell::new(0),
            texture_writes: Cell::new(0),
            ro_texture_writes: Cell::new(0),
            behind: OnceCell::new(),
            leases: RefCell::new([None, None]),
            pipelines: RefCell::default(),
            dred_ops: RefCell::default(),
            budget: OnceCell::new(),
            card_budget: OnceCell::new(),
            indirect_args: RefCell::default(),
            card_constants: RefCell::default(),
            card_reads: RefCell::default(),
            repeat: Cell::new(0),
            card_declared: RefCell::default(),
            card_closed: RefCell::default(),
            id: Cell::new(fresh_id()),
            refresh_epoch: Cell::new(0),
            _alive: Counted::new(),
            queries: crate::query::OnList::default(),
            pix_depth: Cell::new(0),
            rt_read: Cell::new(false),
            rt_write: Cell::new(false),

            #[cfg(feature = "diagnostics")]
            barrier_marks: RefCell::default(),
        };
        (host_list, MockListLog { ops, failures })
    }

    #[test]
    fn rt_read_write_touch_orders_cross_queue_submissions() {
        let mut r = Touch::default();
        r.rt_read = true;
        let mut w = Touch::default();
        w.rt_write = true;
        assert!(meet(&w, &r).order);
        assert!(meet(&r, &w).order);
        assert!(meet(&w, &w).order);
        assert!(!meet(&r, &r).order);
        assert!(!meet(&Touch::default(), &r).order);
    }

    #[test]
    fn host_list_pix_depth_tracks_scopes_and_balances_unclosed_begins_on_close() {
        let (host_list, log) = mock_host_list();
        assert_eq!(host_list.pix_depth(), 0);

        // Unmatched EndEvent at depth 0 is a no-op and never underflows.
        host_list.pix_end_event();
        assert_eq!(host_list.pix_depth(), 0);
        assert!(log.ops.lock().unwrap().is_empty());

        host_list.pix_begin_event("Frame");
        host_list.pix_set_marker("Checkpoint");
        host_list.pix_begin_event("GBuffer");
        host_list.pix_begin_event("Opaque");
        assert_eq!(host_list.pix_depth(), 3);

        // Close one inner scope explicitly, leaving 2 unclosed BeginEvents.
        host_list.pix_end_event();
        assert_eq!(host_list.pix_depth(), 2);

        // Closing the HostList emits 2 matching EndEvents right before Close
        // and resets pix_depth to 0.
        host_list.close();
        assert_eq!(host_list.pix_depth(), 0);
        log.assert_no_failures();
        assert_eq!(
            *log.ops.lock().unwrap(),
            vec![
                MockListPixOp::BeginEvent("Frame".to_owned()),
                MockListPixOp::SetMarker("Checkpoint".to_owned()),
                MockListPixOp::BeginEvent("GBuffer".to_owned()),
                MockListPixOp::BeginEvent("Opaque".to_owned()),
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::EndEvent,
                MockListPixOp::Close,
            ]
        );
    }

    #[test]
    fn skippable_after_steps_guards_barriers_queries_and_preserves_untouched() {
        let (mut host_list, _log) = mock_host_list();
        assert!(!host_list.is_title());
        assert!(host_list.untouched());
        assert!(host_list.skippable_after_steps());

        host_list.mark_title();
        assert!(host_list.is_title());

        // Buffer/global barriers guard `skippable_after_steps()` without altering
        // `untouched()` (so `list.rs` cut/end_at_write/taking keep main's semantics).
        host_list.noted_barrier();
        assert!(host_list.untouched());
        assert!(!host_list.skippable_after_steps());

        host_list.clear();
        assert!(host_list.skippable_after_steps());

        // Occlusion query activity guards `skippable_after_steps()` without altering
        // `untouched()`, and clears on query reset.
        host_list.queries().mark_touched_for_test();
        assert!(host_list.untouched());
        assert!(!host_list.skippable_after_steps());

        crate::query::reset(&host_list);
        assert!(host_list.skippable_after_steps());
    }
}

#[cfg(test)]
mod nvidia_driver_version_tests {
    use super::Host;

    #[test]
    fn decodes_the_public_version_from_the_umd_build_components() {
        // UMD 32.0.15.7628 is NVIDIA public driver version 576.28.
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x0020_0000_000f_1dcc),
            57_628
        );
        // UMD 31.0.15.4617 is NVIDIA public driver version 546.17.
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x001f_0000_000f_1209),
            54_617
        );
        // UMD 32.0.16.1664 is NVIDIA public driver version 616.64 (pins the build digit).
        assert_eq!(
            Host::nvidia_driver_version_from_umd(0x0020_0000_0010_0680),
            61_664
        );
    }
}

#[cfg(test)]
mod fault_address_tests {
    use super::*;

    #[test]
    fn a_fault_cut_to_48_bits_reads_as_the_sign_extended_address() {
        // The B580 report in #2246: DRED lists the allocation at the full
        // address and gives the fault without its top 16 bits.
        assert_eq!(
            sign_extended_fault(0xb802_1004_0000),
            Some(0xffff_b802_1004_0000)
        );
        assert_eq!(
            sign_extended_fault(0x8000_0000_0000),
            Some(0xffff_8000_0000_0000)
        );
        assert_eq!(sign_extended_fault(0xffff_ffff_ffff), Some(u64::MAX));
    }

    #[test]
    fn other_faults_are_taken_as_they_are() {
        // Below bit 47 (NVIDIA, AMD), already sign-extended, or past
        // 48 bits without the extension: nothing to undo.
        for va in [
            0x1_2345_6000,
            0x7fff_ffff_ffff,
            0xffff_b802_1004_0000,
            0x1_8000_0000_0000,
        ] {
            assert_eq!(sign_extended_fault(va), None, "{va:#x}");
        }
    }

}

/// Whether a drained batch of mip ops touches any texture already drained
/// (`ready()`), which may still be read by in-flight compute work and thus
/// requires a [`Host::graphics_send`] barrier before recording its copies.
fn mips_ops_need_graphics_send(ops: &[crate::mips::Op]) -> bool {
    ops.iter().any(|op| match op {
        crate::mips::Op::Upload { into, .. } => into.ready(),
        crate::mips::Op::Copy { from, into, .. } => from.ready() || into.ready(),
        crate::mips::Op::Shows { .. } => false,
    })
}

#[cfg(test)]
mod submission_opt_tests {
    use super::*;
    use std::ffi::c_void;
    use std::sync::atomic::AtomicU32;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::core::{GUID, HRESULT, Interface};

    fn make_test_hosted() -> std::sync::Arc<crate::texevents::Hosted> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Alignment: 0,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
            Flags: D3D12_RESOURCE_FLAG_NONE,
        };
        // SAFETY: D3D12_RESOURCE_DESC is 56 bytes (14 u32s), matching the title key layout.
        let key: [u32; 14] = unsafe { std::mem::transmute(desc) };
        let shape = crate::texevents::handle_shape(&key, 0).expect("valid 2D texture shape");
        crate::texevents::Hosted::for_handle(&shape).expect("valid Hosted")
    }

    fn mock_resource() -> ID3D12Resource {
        #[repr(C)]
        struct MockRes {
            vtbl: *const [*const (); 3],
            refs: AtomicU32,
        }
        unsafe extern "system" fn qi(_: *mut c_void, _: *const GUID, out: *mut *mut c_void) -> HRESULT {
            if !out.is_null() {
                unsafe { *out = std::ptr::null_mut() };
            }
            windows::Win32::Foundation::E_NOINTERFACE
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            let obj = unsafe { &*this.cast::<MockRes>() };
            obj.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let obj = unsafe { &*this.cast::<MockRes>() };
            let prev = obj.refs.fetch_sub(1, Ordering::AcqRel);
            if prev == 1 {
                drop(unsafe { Box::from_raw(this.cast::<MockRes>()) });
            }
            prev - 1
        }
        #[repr(transparent)]
        struct SyncVtbl([*const (); 3]);
        // SAFETY: immutable function pointer table.
        unsafe impl Sync for SyncVtbl {}
        static VTBL: SyncVtbl = SyncVtbl([qi as *const (), add_ref as *const (), release as *const ()]);
        let raw = Box::into_raw(Box::new(MockRes { vtbl: &VTBL.0, refs: AtomicU32::new(1) }));
        // SAFETY: valid IUnknown-compatible vtable; only AddRef/Release are invoked on drop.
        unsafe { ID3D12Resource::from_raw(raw.cast()) }
    }

    #[test]
    fn mips_ops_need_graphics_send_skips_first_time_uploads() {
        use crate::mips::Op;

        let fresh_a = make_test_hosted();
        let fresh_b = make_test_hosted();
        let ready = make_test_hosted();
        ready.set_sent(1);

        // First-time upload + shows + copy between unready textures need no graphics_send.
        let ops_fresh = vec![
            Op::Upload { into: fresh_a.clone(), buffer: mock_resource(), copies: Vec::new() },
            Op::Copy { from: fresh_a.clone(), into: fresh_b.clone(), subresources: Vec::new() },
            Op::Shows { handle: 1, hosted: ready.clone() },
        ];
        assert!(!mips_ops_need_graphics_send(&ops_fresh));

        // Upload into an already-ready texture needs graphics_send.
        let ops_overwrite = vec![
            Op::Upload { into: ready.clone(), buffer: mock_resource(), copies: Vec::new() },
        ];
        assert!(mips_ops_need_graphics_send(&ops_overwrite));

        // Copy from or into an already-ready texture needs graphics_send.
        let ops_copy_from_ready = vec![
            Op::Copy { from: ready.clone(), into: fresh_a.clone(), subresources: Vec::new() },
        ];
        assert!(mips_ops_need_graphics_send(&ops_copy_from_ready));

        let ops_copy_into_ready = vec![
            Op::Copy { from: fresh_a.clone(), into: ready.clone(), subresources: Vec::new() },
        ];
        assert!(mips_ops_need_graphics_send(&ops_copy_into_ready));
    }

    #[test]
    fn card_result_ring_never_saturates_under_continuous_overlapping_plans() {
        // Capacity of 100 dwords; 50% threshold is > 50 live dwords.
        // With the old bump-only allocator, 200 overlapping plans of 10 dwords
        // each (always keeping 2 plans in flight, so `out` never hits 0) would
        // bump `taken` to 2000 and hit `taken > 50` on plan 6.
        let mut ring = CardResultRing::new(100);
        let mut live_ranges: std::collections::VecDeque<(u64, u32, u32)> = std::collections::VecDeque::new();

        for _ in 0..200 {
            let id = ring.next_id();
            let start = ring.alloc(id, 10).expect("ring must wrap and allocate");
            // Verify no overlap with any currently-live allocation.
            for &(_, s, len) in &live_ranges {
                assert!(
                    start + 10 <= s || s + len <= start,
                    "new [{start}..{}) overlaps live [{s}..{})",
                    start + 10,
                    s + len
                );
            }
            live_ranges.push_back((id, start, 10));
            // Keep 2 plans continuously in flight (overlapping, never draining to 0).
            if live_ranges.len() > 2 {
                let (old_id, _, _) = live_ranges.pop_front().unwrap();
                ring.release(old_id);
            }
            assert!(!ring.is_low(), "20/100 live dwords must not trigger card_results_low");
        }

        // Drain the remaining 2 plans.
        while let Some((old_id, _, _)) = live_ranges.pop_front() {
            ring.release(old_id);
        }
        assert_eq!(ring.live, 0);
        assert_eq!(ring.head, 0);
        assert_eq!(ring.tail, 0);

        // Exceeding 50% *live* in-flight results DOES trigger `is_low()`.
        let a = ring.next_id();
        let b = ring.next_id();
        assert_eq!(ring.alloc(a, 30), Some(0));
        assert!(!ring.is_low());
        assert_eq!(ring.alloc(b, 25), Some(30));
        assert!(ring.is_low());
        // Out-of-order release of `b` before `a` keeps `a` protected until `a` retires.
        ring.release(b);
        assert!(ring.is_low());
        ring.release(a);
        assert!(!ring.is_low());
        assert_eq!(ring.live, 0);
    }

    #[test]
    fn keep_direct_addref_avoids_query_interface_and_balances_refs() {
        #[repr(C)]
        struct CountingObj {
            vtbl: *const [*const (); 3],
            refs: AtomicU32,
            qi_calls: AtomicU32,
            add_calls: AtomicU32,
            rel_calls: AtomicU32,
        }
        unsafe extern "system" fn qi(this: *mut c_void, _: *const GUID, out: *mut *mut c_void) -> HRESULT {
            let obj = unsafe { &*this.cast::<CountingObj>() };
            obj.qi_calls.fetch_add(1, Ordering::Relaxed);
            if !out.is_null() {
                unsafe { *out = this };
            }
            obj.refs.fetch_add(1, Ordering::Relaxed);
            HRESULT(0)
        }
        unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
            let obj = unsafe { &*this.cast::<CountingObj>() };
            obj.add_calls.fetch_add(1, Ordering::Relaxed);
            obj.refs.fetch_add(1, Ordering::Relaxed) + 1
        }
        unsafe extern "system" fn release(this: *mut c_void) -> u32 {
            let obj = unsafe { &*this.cast::<CountingObj>() };
            obj.rel_calls.fetch_add(1, Ordering::Relaxed);
            obj.refs.fetch_sub(1, Ordering::AcqRel) - 1
        }
        #[repr(transparent)]
        struct SyncVtbl([*const (); 3]);
        unsafe impl Sync for SyncVtbl {}
        static VTBL: SyncVtbl = SyncVtbl([qi as *const (), add_ref as *const (), release as *const ()]);

        let backing = Box::new(CountingObj {
            vtbl: &VTBL.0,
            refs: AtomicU32::new(1),
            qi_calls: AtomicU32::new(0),
            add_calls: AtomicU32::new(0),
            rel_calls: AtomicU32::new(0),
        });
        let ptr = &*backing as *const CountingObj as *mut c_void;
        // Borrow as ID3D12Resource without taking ownership of backing's ref=1.
        let res = unsafe { ID3D12Resource::from_raw_borrowed(&ptr).expect("non-null") };

        // Simulate `HostList::keep`'s exact fast-path conversion into `IUnknown`.
        assert!(<ID3D12Resource as Interface>::UNKNOWN);
        let kept = unsafe { <windows::core::IUnknown as Interface>::from_raw(res.clone().into_raw()) };
        assert_eq!(backing.qi_calls.load(Ordering::Relaxed), 0, "keep must not call QueryInterface");
        assert_eq!(backing.add_calls.load(Ordering::Relaxed), 1, "keep must AddRef once");
        assert_eq!(backing.refs.load(Ordering::Relaxed), 2);
        drop(kept);
        assert_eq!(backing.rel_calls.load(Ordering::Relaxed), 1, "drop must Release once");
        assert_eq!(backing.refs.load(Ordering::Relaxed), 1);
    }

    #[test]
    #[ignore = "benchmark: run in --release with -- --ignored --nocapture"]
    fn bench_keep_and_used_pipeline() {
        use std::hint::black_box;
        use std::sync::Arc;
        use std::time::Instant;

        // 1. Measure direct AddRef vs QueryInterface cast on a real hardware D3D12 object if available,
        //    or on a realistic COM vtable.
        let count = 200_000usize;
        if let Some(h) = host() {
            let root = root_signature_from_params(
                &h.device,
                &[root_param_constants(0, 4)],
            )
            .expect("root sig");
            let mut kept_old = Vec::with_capacity(64);
            let t0 = Instant::now();
            for _ in 0..count {
                if let Ok(u) = root.cast::<windows::core::IUnknown>() {
                    kept_old.push(u);
                }
                if kept_old.len() == 64 {
                    kept_old.clear();
                }
            }
            kept_old.clear();
            let old_d = t0.elapsed();

            let mut kept_new = Vec::with_capacity(64);
            let t1 = Instant::now();
            for _ in 0..count {
                let u = unsafe { <windows::core::IUnknown as Interface>::from_raw(root.clone().into_raw()) };
                kept_new.push(u);
                if kept_new.len() == 64 {
                    kept_new.clear();
                }
            }
            kept_new.clear();
            let new_d = t1.elapsed();
            eprintln!(
                "HostList::keep ({count} D3D12 COM objects): cast/QI={:.2}ms ({:.1}ns) vs direct_AddRef={:.2}ms ({:.1}ns) ({:.2}x)",
                old_d.as_secs_f64() * 1e3,
                old_d.as_secs_f64() * 1e9 / count as f64,
                new_d.as_secs_f64() * 1e3,
                new_d.as_secs_f64() * 1e9 / count as f64,
                old_d.as_secs_f64() / new_d.as_secs_f64(),
            );
        }

        // 2. Measure 5-thread contention of Arc<str>::clone+drop vs &'static str copy+clear.
        const THREADS: usize = 5;
        const OPS: usize = 400_000;
        let arc_names: Arc<Vec<Arc<str>>> = Arc::new((0..32).map(|i| Arc::<str>::from(format!("pipeline_{i}"))).collect());
        let static_names: Vec<&'static str> = (0..32).map(|i| -> &'static str { Box::leak(format!("pipeline_{i}").into_boxed_str()) }).collect();

        let t2 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let names = arc_names.clone();
                s.spawn(move || {
                    let mut v: Vec<Arc<str>> = Vec::with_capacity(64);
                    for i in 0..OPS {
                        v.push(names[i & 31].clone());
                        if v.len() == 64 {
                            black_box(v.len());
                            v.clear();
                        }
                    }
                });
            }
        });
        let arc_d = t2.elapsed();

        let t3 = Instant::now();
        std::thread::scope(|s| {
            for _ in 0..THREADS {
                let names = &static_names;
                s.spawn(move || {
                    let mut v: Vec<&'static str> = Vec::with_capacity(64);
                    for i in 0..OPS {
                        v.push(names[i & 31]);
                        if v.len() == 64 {
                            black_box(v.len());
                            v.clear();
                        }
                    }
                });
            }
        });
        let static_d = t3.elapsed();

        eprintln!(
            "used_pipeline ({THREADS} threads x {OPS} ops): Arc<str>={:.2}ms vs &'static str={:.2}ms ({:.2}x)",
            arc_d.as_secs_f64() * 1e3,
            static_d.as_secs_f64() * 1e3,
            arc_d.as_secs_f64() / static_d.as_secs_f64(),
        );
    }
}
