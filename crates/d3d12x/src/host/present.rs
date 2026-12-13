//! Host swap-chain presentation and frame-rate metering (`Meter`, `Headline`).

use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{CloseHandle, E_FAIL, HANDLE, HWND};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::Threading::WaitForSingleObjectEx;
use windows::core::Interface;

#[cfg(feature = "diagnostics")]
use super::ON_REPORT;
use super::{
    BUDGET_SPENT, CARD_PASSES, CLAMP_NOTES, COPY_BACK, DIRECT_UPLOAD_BYTES, FINISHED,
    HEAP_UPLOAD_BYTES, Host, HostList, MESH_GROUPS, ON_EVERY_REPORT, PREPARING, SCRATCH_ON_CARD,
    SNAPSHOT_QUEUE_BYTES, STAGED_SHADOW_BYTES, SUBMISSION_US, WHY_SYNC, busy_text,
    card_clock_line, card_memory_line, copy_line, host_if_initialized, late_line,
    present_ahead, presents_ahead_line, prof, retire_release, settle_now, transition,
};

/// Host window lifecycle and display-chrome callbacks supplied by the frontend
/// binary (`delphinium::window`) so `d3d12x` stays focused on D3D12/DXGI
/// presentation without owning Win32 window creation, icons, or borderless state.
pub trait WindowHost: Send + Sync {
    /// Finds an existing title window or creates a new presenter window of the
    /// requested client dimensions.
    fn acquire_window(&self, width: u32, height: u32) -> windows::core::Result<HWND>;
    /// Whether `hwnd` still names a live window.
    fn is_alive(&self, hwnd: HWND) -> bool;
    /// Monitor dimensions in physical pixels for the monitor containing `hwnd`.
    fn monitor_size(&self, hwnd: HWND) -> Option<(u32, u32)>;
    /// Called once a DXGI swap chain has been created for `hwnd`.
    fn on_swap_chain_attached(&self, hwnd: HWND, oversized: bool);
    /// Called when the swap chain is torn down (e.g. its window was destroyed).
    fn on_swap_chain_detached(&self);
    /// Client-area dimensions (`[width, height]`) of the currently shown window.
    fn client_size(&self) -> Option<[u32; 2]>;
    /// `(dpi, client_height)` in monitor pixels for the currently shown window.
    fn dpi(&self) -> Option<(u32, u32)>;
}

static WINDOW_HOST: OnceLock<&'static dyn WindowHost> = OnceLock::new();

/// Registers the frontend's [`WindowHost`] implementation.
pub fn set_window_host(host: &'static dyn WindowHost) {
    let _ = WINDOW_HOST.set(host);
}

fn window_host() -> Option<&'static dyn WindowHost> {
    WINDOW_HOST.get().copied()
}

/// Client-area dimensions (`[width, height]`) of the window the swap chain presents into.
pub(crate) fn shown_client_size() -> Option<[u32; 2]> {
    window_host()?.client_size()
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`crate::overlay`).
pub(crate) fn shown_dpi() -> Option<(u32, u32)> {
    window_host()?.dpi()
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

const BUFFERS: u32 = 3;

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) {
        DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT | DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING
    } else {
        DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT
    }
}

/// The refreshes each present waits for (`0`: none, tearing where [`TEARING`];
/// `1..=4`: DXGI sync interval). One refresh until settings apply.
static SYNC_INTERVAL: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

pub fn ask_sync_interval(interval: u32) {
    SYNC_INTERVAL.store(interval.min(4), Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn sync_interval() -> u32 {
    SYNC_INTERVAL.load(Ordering::Relaxed)
}

/// Resolves `(sync_interval, flags)` for `IDXGISwapChain::Present`.
/// `DXGI_PRESENT_ALLOW_TEARING` is valid only at interval 0.
#[inline]
fn present_args(interval: u32, tearing: bool) -> (u32, DXGI_PRESENT) {
    let interval = interval.min(4);
    let flags = if interval == 0 && tearing {
        DXGI_PRESENT_ALLOW_TEARING
    } else {
        DXGI_PRESENT(0)
    };
    (interval, flags)
}

pub(super) struct Presenter {
    swap_chain: IDXGISwapChain3,
    waitable: HANDLE,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    /// With presents sent ahead: a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
}

// SAFETY: `Presenter` is held behind `Host::presenter`'s `Mutex`; its swap
// chain and Win32 handles are only accessed under that lock.
unsafe impl Send for Presenter {}

impl Drop for Presenter {
    fn drop(&mut self) {
        if !self.waitable.is_invalid() {
            // SAFETY: `waitable` was returned by `GetFrameLatencyWaitableObject`
            // and is owned by this `Presenter`.
            unsafe {
                let _ = CloseHandle(self.waitable);
            }
        }
    }
}

/// The figures of the logged frame-rate line, summed over every second
/// since it was last logged ([`Meter::frame`]): each second adds its totals,
/// so the line is of all those seconds and not of the last one alone.
#[derive(Default, Clone, Copy, Debug, PartialEq)]
struct Headline {
    secs: f64,
    frames: f64,
    /// Per [`HEADLINE_FIGURES`]: the totals.
    sums: [f64; HEADLINE_FIGURES],
    /// The card's busy percent times the seconds it was counted for, and
    /// those seconds.
    busy: f64,
    busy_secs: f64,
}

/// The per-frame figures of the line, in order: ms preparing, ms waiting
/// for the GPU, ms of copies and their MB, ms copying back and its MB,
/// draws, draws dropped, indirect executions.
const HEADLINE_FIGURES: usize = 9;

impl Headline {
    /// A second `secs` long of `frames` frames, with these per-frame
    /// figures and the card's busy percent where it was counted.
    fn add(&mut self, secs: f64, frames: f64, per_frame: [f64; HEADLINE_FIGURES], busy: Option<f64>) {
        self.secs += secs;
        self.frames += frames;
        for (sum, figure) in self.sums.iter_mut().zip(per_frame) {
            *sum += figure * frames;
        }
        if let Some(busy) = busy {
            self.busy += busy * secs;
            self.busy_secs += secs;
        }
    }

    /// Over all its seconds: frames a second, ms a frame, the per-frame
    /// figures, the card's busy percent (if any second counted it).
    fn figures(&self) -> (f64, f64, [f64; HEADLINE_FIGURES], Option<f64>) {
        let frames = self.frames.max(1.0);
        let fps = if self.secs > 0.0 { self.frames / self.secs } else { 0.0 };
        let ms = self.secs * 1000.0 / frames;
        let busy = (self.busy_secs > 0.0).then(|| self.busy / self.busy_secs);
        (fps, ms, self.sums.map(|sum| sum / frames), busy)
    }
}

/// The frame rate, logged every few seconds.
struct Meter {
    since: std::time::Instant,
    frames: u32,
    /// The frames presented since the last logged line: what the counters
    /// that only that line takes are divided by. `frames` is the last
    /// second's, and the line is logged every fifth second.
    line_frames: u64,
    /// The logged line's figures since it was last logged.
    headline: Headline,
    drawn: u64,
    logged: std::time::Instant,
    /// When the frame before was presented, and the times between
    /// presents since the last logged line, in microseconds
    /// ([`Meter::intervals_line`]).
    presented: Option<std::time::Instant>,
    intervals: Vec<u32>,
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Meter {
            since: now,
            frames: 0,
            line_frames: 0,
            headline: Headline::default(),
            drawn: crate::draw::drawn(),
            logged: now,
            presented: None,
            intervals: Vec::new(),
        }
    }

    /// The line of the times between the title's presents since the last
    /// such line, each taken where the present call returned: how even
    /// the frames reach the screen, which the frame line's average does
    /// not say. The title moves its world by the time its frame before took,
    /// so what shows as uneven motion is the change from
    /// one time to the next.
    fn intervals_line(&mut self) {
        let mut times = std::mem::take(&mut self.intervals);
        if times.len() >= 2 {
            let mut steps: Vec<u32> = times.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
            times.sort_unstable();
            steps.sort_unstable();
            let at = |sorted: &[u32], share: f64| {
                f64::from(sorted[((sorted.len() - 1) as f64 * share).round() as usize]) / 1e3
            };
            tracing::info!(
                "times between presents over {} frames: shortest {:.1} ms, median {:.1}, 95th percentile {:.1}, 99th \
                 {:.1}, longest {:.1}; change from one to the next: median {:.1} ms, 95th percentile {:.1}, largest {:.1}",
                times.len(),
                at(&times, 0.0),
                at(&times, 0.5),
                at(&times, 0.95),
                at(&times, 0.99),
                at(&times, 1.0),
                at(&steps, 0.5),
                at(&steps, 0.95),
                at(&steps, 1.0),
            );
        }
        times.clear();
        self.intervals = times;
    }

    /// Counts a presented frame.
    fn frame(&mut self) {
        self.frame_at(std::time::Instant::now());
    }

    /// Counts a frame at `now`, also allowing the meter's interval boundaries
    /// to be tested without depending on how long the test machine takes.
    fn frame_at(&mut self, now: std::time::Instant) {
        if let Some(before) = self.presented.replace(now) {
            self.intervals.push((now - before).as_micros().min(u128::from(u32::MAX)) as u32);
        }
        #[cfg(feature = "diagnostics")]
        tracing::trace!(target: "d3d12x::frame", token = crate::frame::current(), "present: counted");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        self.frames += 1;
        self.line_frames += 1;
        crate::mip_sim::frame(now);
        crate::overlay::perf::frame();
        let elapsed = now.saturating_duration_since(self.since);
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (now, 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb] = [0, 1].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        let indirect = crate::list::take_indirect() as f64 / frames;
        let mesh_largest = MESH_GROUPS[0].swap(0, Ordering::Relaxed);
        let mesh_groups = MESH_GROUPS[1].swap(0, Ordering::Relaxed) as f64 / frames;
        let [spent, full] = [0, 1].map(|i| BUDGET_SPENT[i].swap(0, Ordering::Relaxed));
        tracing::debug!(
            "indirect mesh dispatches: the largest group count asked for {mesh_largest} (run: at most 65535), {mesh_groups:.0} groups asked per frame \
             by records clamped for their own draw (alone or replayed); the most of a list's indirect budget one run spent {:.2}%, \
             {full} runs spent all of it (their later records ran empty)",
            spent as f64 * 100.0 / f64::from(1u32 << 27),
        );
        {
            let n = CLAMP_NOTES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
            tracing::debug!(
                "indirect records the clamp bounded per frame: for their own execution {:.1}, the counts of {:.2} of them \
                 changed (bounds or budget)",
                n[1],
                n[0],
            );
        }
        {
            let m = |i: usize| crate::shadow::MAPPED[i].load(Ordering::Relaxed);
            let c = |i: usize| SCRATCH_ON_CARD[i].load(Ordering::Relaxed);
            tracing::debug!(
                "buffers in the card's memory that the CPU maps (GPU upload heaps), since the start: windows outside buffers \
                 {} MB alive ({} made, {} left in the PC's memory for room), {} declarations of \
                 shader writes to them (the CPU reads those over the bus); list scratch {} chunks {} MB",
                m(0) >> 20,
                m(1),
                m(2),
                m(3),
                c(0),
                c(1) >> 20
            );
            let r = crate::shadow::MAPPED_READ.each_ref().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
            tracing::debug!(
                "  read by the CPU from copies mapped in the card's memory (write-combined, over the bus; each megabyte \
                 costs some tens of milliseconds), MB per frame: snapshots of declared ranges {:.3}, the compare after \
                 the card {:.3}, the landing's merges {:.3}, diagnostics {:.3}",
                r[0],
                r[1],
                r[3],
                r[4],
            );
        }
        {
            let r = crate::shadow::RACE.each_ref().map(|r| r.swap(0, Ordering::Relaxed));
            tracing::debug!(
                "  shader-written bytes at risk since the last line (each kind warned the first 8 times): declared ranges \
                 released while a flight in the air still declared them {} (diagnostics builds), released twice by one \
                 landing {}, snapshots given back with parts not yet taken {}, compares or merges that \
                 found no snapshot {}, merges left with title memory not there {}; snapshot parts taken {}; \
                 4 KiB pieces of our writes into title memory that failed {}",
                r[0],
                r[1],
                r[2],
                r[4],
                r[5],
                r[6],
                r[7],
            );
        }
        late_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::queues::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::safecopy::steps_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::fillclose::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::descriptor::stage::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::list::dispatch_x_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::skinstat::line(frames);
        #[cfg(feature = "diagnostics")]
        crate::nullviews::line(frames);
        let busy = card_clock_line(frames, ms);
        self.headline.add(
            elapsed.as_secs_f64(),
            frames,
            [cpu, gpu, copy_ms, copy_mb, back_ms, back_mb, draws, dropped, indirect],
            busy,
        );
        crate::overlay::perf::second(busy, copy_mb);
        crate::hostmem::second();
        crate::heapfeed::line(frames);
        copy_line(frames);
        presents_ahead_line();
        crate::shadow::back_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if passes + compares > 0.0 {
                tracing::debug!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up, {compares:.0} compare passes"
                );
            }
        }
        {
            #[cfg(feature = "diagnostics")]
            crate::texture::unfed_line(frames);
            let [changes, waiting, under_way] = [0, 1, 2].map(|i| {
                crate::watch::REMAPS[i].swap(0, Ordering::Relaxed) as f64 / [1.0, 1e3, 1e3][i] / frames
            });
            if changes > 0.0 {
                let [maps, mapped, unmaps, unmapped, cuts, again, faults, late, section, place, singly, joined] =
                    crate::watch::VIEW_CALLS.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::debug!(
                    "changes of title memory's mapping per frame: {changes:.0}, {waiting:.1} ms of them waiting for reads in place, \
                     {under_way:.1} ms under way (each holds the bytes it changes); views mapped {maps:.1} showing {mapped:.1} \
                     pages, taken away {unmaps:.1} showing {unmapped:.1} pages, of them {cuts:.1} for a part only ({again:.1} \
                     pages mapped again) and {joined:.1} to be mapped again as part of a longer view; views that \
                     ended short of the pages asked for: {section:.1} at a page of another section, {place:.1} at a page not at the next place of the section, {singly:.1} pages \
                     mapped one by one over placeholders that would not join; title threads' faults in such a gap: \
                     {faults:.2} waited out, {late:.2} that found the address mapped again; views alive now {}",
                    crate::watch::VIEWS_ALIVE.load(Ordering::Relaxed)
                );
            }
            // The layer's allocator makes no such changes: its own line.
            crate::pager::line(frames);
            crate::mips::line(frames);
            crate::slotfree::line(frames);
            #[cfg(feature = "diagnostics")]
            crate::shows::line();
            #[cfg(feature = "diagnostics")]
            crate::tableslots::line(frames);
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        let [picked_views, picked_copies] =
            [0, 1].map(|i| crate::draw::HEAP_PASS_VIEWS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if now.saturating_duration_since(self.logged) >= std::time::Duration::from_secs(5) {
            self.logged = now;
            // Counts taken only here span the frames since the last logged
            // line, not the last second's `frames`.
            let line_frames = std::mem::take(&mut self.line_frames) as f64;
            self.intervals_line();
            #[cfg(feature = "diagnostics")]
            crate::descriptor::makings_line();
            #[cfg(feature = "diagnostics")]
            tracing::debug!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            {
                use crate::shadow::SMALL;
                let taken: [f64; 2] = std::array::from_fn(|i| {
                    SMALL[1 + i].swap(0, Ordering::Relaxed) as f64 / line_frames
                });
                let merge: [f64; 4] = std::array::from_fn(|i| {
                    crate::shadow::MERGE_SETTLES[i].swap(0, Ordering::Relaxed) as f64 / line_frames
                });
                tracing::debug!(
                    "small title buffers' copies (under the least size of a copy in the card's memory) alive: {} in the \
                     PC's memory; per frame: {:.0} asked for in the card's memory, {:.0} in the PC's memory only; \
                     settles asked by the merge of title bytes under flights' writes, per frame, by why: not \
                     write-watched {:.2}, the journal could not say {:.2}, no snapshot {:.2}, too many changed runs for \
                     copies in the card's memory {:.2}",
                    SMALL[0].load(Ordering::Relaxed),
                    taken[0],
                    taken[1],
                    merge[0],
                    merge[1],
                    merge[2],
                    merge[3],
                );
            }
            {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::debug!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            crate::made::log(line_frames);
            crate::allocators::log(line_frames);
            {
                let why = [0, 1, 2, 3, 4].map(|i| {
                    crate::draw::HEAP_PASS_WHY[i].swap(0, Ordering::Relaxed) as f64 / line_frames
                });
                let freed = [0, 1].map(|i| {
                    crate::descriptor::host::FREED_SLOTS[i].swap(0, Ordering::Relaxed) as f64
                        / line_frames
                });
                // The sweep is a diagnostics build's (`crate::draw`'s pass).
                #[cfg(feature = "diagnostics")]
                let sweep = {
                    let found = [0, 1, 2, 3, 4].map(|i| crate::draw::HEAP_SWEEP_FOUND[i].load(Ordering::Relaxed));
                    format!(
                        "{:.0} as the sweep's share; slots the sweep found changed that none of those had named, so far: {} \
                         whose view had ended, {} whose memory has no copy any more, {} with a copy where there was none, {} \
                         with another copy, {} reading another range of the same copy",
                        why[4], found[0], found[1], found[2], found[3], found[4],
                    )
                };
                #[cfg(not(feature = "diagnostics"))]
                let sweep = "no sweep in this build";
                tracing::debug!(
                    "buffer views picked by index, looked at per frame by what named them: {:.0} written, {:.0} whose \
                     view a release ended, {:.0} whose memory's host copies changed, {:.0} in a pass over all of them, \
                     {sweep}; view slots the title freed per frame: {:.0}, {:.0} of them holding a buffer view (named as \
                     written)",
                    why[0],
                    why[1],
                    why[2],
                    why[3],
                    freed[0],
                    freed[1],
                );
            }
            tracing::debug!(
                "heap buffer views picked by index per frame: {picked:.1} passes, {picked_ms:.1} ms, {picked_views:.0} \
                 buffer views looked at, {picked_copies:.0} host copies refreshed; texture slots written so far: {placed} \
                 placed, {objects} of objects; buffer views left null as the host would refuse them, so far: {refused}",
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed),
                refused = crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
            );
            tracing::debug!(
                "depth textures with unordered access, so far: {du0} made, bound as depth {du1} times, cleared as depth \
                 {du2} times, unordered views refused {du3} times; depth twins: {} alive, {} depth textures left without \
                 one; per frame: twin copies {twin_to_depth:.1} into depth textures and {twin_to_colour:.1} into twins, \
                 depth planes drawn from their twins {planes:.1}; depth planes not given back to a twin, so far: {}",
                crate::resource::TWINS[0].load(Ordering::Relaxed),
                crate::resource::TWINS[1].load(Ordering::Relaxed),
                crate::resource::PLANES[1].load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
            );
            // Of every second since the last line, not the last one alone.
            let (fps, ms, [cpu, gpu, copy_ms, copy_mb, back_ms, back_mb, draws, dropped, indirect], busy) =
                std::mem::take(&mut self.headline).figures();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} ms preparing: copies {copy_ms:.1} ms {copy_mb:.1} MB; {gpu:.1} ms \
                 on the GPU; {back_ms:.1} ms copying back {back_mb:.1} MB), {draws:.0} draws/frame; dropped per frame: \
                 {dropped:.0} without a host pipeline ({making} being made), {indirect:.0} indirect executions; {busy}",
                making = crate::pipeline::making(),
                busy = busy_text(busy),
            );
            if let Some(groups) = host_if_initialized().and_then(|h| h.video_memory_groups()) {
                tracing::info!("{}", card_memory_line(groups));
            }
            tracing::info!(
                direct_upload_bytes = DIRECT_UPLOAD_BYTES.load(Ordering::Relaxed),
                direct_download_bytes = crate::section_ram::DIRECT_DOWNLOAD_BYTES.load(Ordering::Relaxed),
                staged_shadow_upload_bytes = STAGED_SHADOW_BYTES.load(Ordering::Relaxed),
                fed_heap_upload_bytes = HEAP_UPLOAD_BYTES.load(Ordering::Relaxed),
                snapshot_copy_queue_bytes = SNAPSHOT_QUEUE_BYTES.load(Ordering::Relaxed),
                "GPU buffer transfers since launch"
            );
            crate::shadow::memory_line();
            prof::report(line_frames);
            super::work::report(line_frames);
            if let Some(report) = ON_EVERY_REPORT.get() {
                report();
            }
            #[cfg(feature = "diagnostics")]
            {
                crate::copystat::log(line_frames);
                let reports = ON_REPORT.lock().unwrap_or_else(|e| e.into_inner()).clone();
                for report in reports {
                    report();
                }
                for (why, n) in drops.iter().take(40) {
                    tracing::debug!(
                        "draws dropped without a host pipeline: {:.1} a frame, {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
    }
}

/// The release this executable was built as, for the log: what
/// `DELPHINIUM_BUILD` said when it was compiled (a release build sets it, as `v1.2.4-amd`), or
/// "dev" for any other build.
pub fn build_name() -> &'static str {
    match option_env!("DELPHINIUM_BUILD") {
        Some(name) if !name.trim().is_empty() => name.trim(),
        _ => "dev",
    }
}

#[cfg(test)]
mod headline_tests {
    use super::*;

    #[test]
    fn the_build_name_is_never_empty() {
        let name = super::build_name();
        assert!(!name.is_empty());
        assert_eq!(name, name.trim());
    }

    #[test]
    fn the_logged_line_is_of_every_second_since_the_last_and_not_the_last_alone() {
        // Four seconds in the world at ~31.5 ms and 8,000 draws, then one
        // second of 59 frames and 2 draws (a load screen): the line was
        // "59.4 fps, 2 draws/frame" when it took the last second alone.
        let mut h = Headline::default();
        for _ in 0..4 {
            h.add(1.0, 32.0, [5.0, 0.0, 0.0, 0.2, 0.0, 0.0, 8000.0, 0.0, 0.0], Some(98.0));
        }
        h.add(1.0, 59.0, [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0], Some(10.0));
        let (fps, ms, figures, busy) = h.figures();
        assert!((fps - 187.0 / 5.0).abs() < 1e-9);
        assert!((ms - 5000.0 / 187.0).abs() < 1e-9);
        // Draws a frame weighted by frames: (4 * 32 * 8000 + 59 * 2) / 187.
        assert!((figures[6] - (4.0 * 32.0 * 8000.0 + 59.0 * 2.0) / 187.0).abs() < 1e-9);
        assert!((figures[0] - (4.0 * 32.0 * 5.0 + 59.0 * 3.0) / 187.0).abs() < 1e-9);
        // Busy weighted by the seconds it was counted.
        assert!((busy.unwrap() - (4.0 * 98.0 + 10.0) / 5.0).abs() < 1e-9);
    }

    #[test]
    fn seconds_without_the_cards_count_leave_busy_unsaid_and_nothing_divides_by_zero() {
        let mut h = Headline::default();
        assert_eq!(h.figures().0, 0.0);
        h.add(1.0, 60.0, [0.0; HEADLINE_FIGURES], None);
        assert_eq!(h.figures().3, None);
        assert!((h.figures().0 - 60.0).abs() < 1e-9);
    }
}

#[cfg(test)]
mod meter_tests {
    use std::sync::Arc;
    use super::super::host;
    use std::time::Duration;

    use tracing::span::{Attributes, Id, Record};

    use super::*;

    /// A line logged: its level and its text.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct Logged {
        level: tracing::Level,
        text: String,
    }

    /// The texts of `logged`, in order.
    fn texts(logged: &[Logged]) -> Vec<String> {
        logged.iter().map(|l| l.text.clone()).collect()
    }

    /// The texts of the lines of `logged` that are at `level` exactly: what
    /// a test of a line's level and place reads. A thread logs on its own
    /// subscriber, but not only what the test drives: the first call of
    /// `host()` on the thread logs at error if there is no device, between
    /// the lines of the report.
    fn texts_at(logged: &[Logged], level: tracing::Level) -> Vec<String> {
        logged
            .iter()
            .filter(|l| l.level == level)
            .map(|l| l.text.clone())
            .collect()
    }

    /// Keeps every line logged at the level or above (info: what a release
    /// build shows), as it was logged.
    struct Lines(Arc<Mutex<Vec<Logged>>>, tracing::Level);

    impl tracing::Subscriber for Lines {
        fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
            *metadata.level() <= self.1
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}

        fn record_follows_from(&self, _: &Id, _: &Id) {}

        fn event(&self, event: &tracing::Event<'_>) {
            struct Text(String);
            impl tracing::field::Visit for Text {
                fn record_debug(
                    &mut self,
                    field: &tracing::field::Field,
                    value: &dyn std::fmt::Debug,
                ) {
                    if field.name() == "message" {
                        self.0 = format!("{value:?}");
                    }
                }
            }
            let mut text = Text(String::new());
            event.record(&mut text);
            self.0
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(Logged {
                    level: *event.metadata().level(),
                    text: text.0,
                });
        }

        fn enter(&self, _: &Id) {}

        fn exit(&self, _: &Id) {}
    }

    #[test]
    fn a_capture_has_its_threads_lines_and_texts_at_reads_one_level() {
        let lines = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::INFO), || {
            tracing::info!("first");
            // Another thread logs on its own subscriber, not this one.
            std::thread::spawn(|| tracing::info!("another thread's"))
                .join()
                .expect("a thread that logged");
            // This thread's own lines of other levels are kept as logged.
            tracing::error!("an error on this thread");
            tracing::info!("second");
        });
        let logged = lines.lock().unwrap();
        assert_eq!(
            texts(&logged),
            ["first", "an error on this thread", "second"]
        );
        assert_eq!(texts_at(&logged, tracing::Level::INFO), ["first", "second"]);
        assert_eq!(
            texts_at(&logged, tracing::Level::ERROR),
            ["an error on this thread"]
        );
    }

    /// Presents `frames` frames over exactly one simulated second;
    /// the last finds `since_logged` since the last logged line. No wall-clock
    /// time spent by the test runner can move a frame across an interval edge.
    fn second(meter: &mut Meter, frames: u32, since_logged: Duration) {
        let start = meter.since;
        for frame in 1..frames {
            let elapsed =
                Duration::from_nanos(1_000_000_000 * u64::from(frame) / u64::from(frames));
            meter.frame_at(start + elapsed);
        }
        let now = start + Duration::from_secs(1);
        meter.logged = now
            .checked_sub(since_logged)
            .expect("a clock past the time between logged lines");
        meter.frame_at(now);
    }

    /// Held by a test for as long as it drives a Meter or changes what one
    /// reads: a Meter takes process-wide counters, so two driven at once
    /// under the parallel runner take each other's counts. No test outside
    /// this module may drive one or bump the counters these tests read.
    ///
    /// The host is made before it returns (`host()`, once per process): a
    /// Meter's report asks for it, and the first ask logs on the asking
    /// thread, inside whichever test's capture it is: at error with no D3D12
    /// device ("no D3D12 device"), at info with one ("selected
    /// high-performance adapter" and others), which no level filter drops.
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        static SERIAL: Mutex<()> = Mutex::new(());
        let held = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _ = host();
        held
    }

    #[test]
    fn the_busy_share_is_said_unknown_without_the_cards_clock() {
        assert_eq!(busy_text(Some(96.6)), "the card about 97% busy");
        assert_eq!(
            busy_text(None),
            "the card's busy share unknown (no card clock)"
        );
    }

    /// The lines logged from the frame line on.
    fn from_the_frame_line(lines: &[String]) -> &[String] {
        let at = lines.iter().position(|l| l.starts_with("10.0 fps, "));
        &lines[at.unwrap_or_else(|| panic!("no frame line in {lines:#?}"))..]
    }

    #[test]
    fn the_card_memory_line_says_use_and_budget_in_megabytes() {
        let mb = |n: u64| n << 20;
        assert_eq!(
            card_memory_line([[mb(10_300), mb(9_012), 1, 2], [mb(15_000), mb(312), 3, 4]]),
            "  card memory, the system's count: the card's own in use 9012 MB of a budget of 10300 MB, the PC's \
             shared with the card in use 312 MB of 15000 MB"
        );
    }

    #[test]
    #[ignore = "requires a D3D12 adapter"]
    fn the_card_memory_line_follows_the_frame_line_at_info() {
        let _serial = serial();
        host().expect("a D3D12 device");
        let lines = Arc::new(Mutex::new(Vec::new()));
        tracing::subscriber::with_default(Lines(lines.clone(), tracing::Level::INFO), || {
            let mut meter = Meter::new();
            second(&mut meter, 10, Duration::from_secs(5));
        });
        let lines = texts_at(&lines.lock().unwrap(), tracing::Level::INFO);
        let memory = &from_the_frame_line(&lines)[1];
        let start = "  card memory, the system's count: the card's own in use ";
        assert!(
            memory.starts_with(start) && memory.contains(" MB of a budget of "),
            "{lines:#?}"
        );
    }
}

/// Computes the swap-chain back buffer's end-of-present transitions around
/// `overlay::record`: `(to_overlay, to_present)`, where `to_overlay` moves
/// `back` into `COPY_DEST` only when `overlay_shown` is true, and
/// `to_present` returns `back` to `PRESENT` from `COPY_DEST` (when the
/// overlay ran) or directly from `state` (otherwise).
fn present_back_end_transitions(
    state: D3D12_RESOURCE_STATES,
    overlay_shown: bool,
) -> (
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
    Option<(D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>,
) {
    if overlay_shown {
        let to_overlay =
            (state != D3D12_RESOURCE_STATE_COPY_DEST).then_some((state, D3D12_RESOURCE_STATE_COPY_DEST));
        // `overlay::record` expects `back` in `COPY_DEST` and leaves it there.
        let to_present = Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT));
        (to_overlay, to_present)
    } else {
        let to_present =
            (state != D3D12_RESOURCE_STATE_PRESENT).then_some((state, D3D12_RESOURCE_STATE_PRESENT));
        (None, to_present)
    }
}

#[cfg(test)]
mod present_back_transitions_tests {
    use super::*;
    use super::super::{TexUse, Touch, meet};

    fn post_frame_back_state(whole: bool, drawn: bool, capture: bool) -> D3D12_RESOURCE_STATES {
        let mut state = D3D12_RESOURCE_STATE_PRESENT;
        if whole {
            state = D3D12_RESOURCE_STATE_COPY_DEST;
        }
        if drawn {
            state = D3D12_RESOURCE_STATE_RENDER_TARGET;
        }
        if capture && drawn {
            state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        }
        state
    }

    #[test]
    fn skips_copy_dest_bounce_when_overlay_is_hidden() {
        for whole in [false, true] {
            for drawn in [false, true] {
                for capture in [false, true] {
                    let state = post_frame_back_state(whole, drawn, capture);

                    let hidden = present_back_end_transitions(state, false);
                    assert_eq!(hidden.0, None, "whole={whole} drawn={drawn} capture={capture}");
                    match (whole, drawn, capture) {
                        (_, true, true) => {
                            assert_eq!(hidden.1, Some((D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_PRESENT)));
                        }
                        (_, true, false) => {
                            assert_eq!(hidden.1, Some((D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_PRESENT)));
                        }
                        (true, false, _) => {
                            assert_eq!(hidden.1, Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)));
                        }
                        (false, false, _) => {
                            assert_eq!(hidden.1, None);
                        }
                    }

                    let shown = present_back_end_transitions(state, true);
                    match (whole, drawn, capture) {
                        (true, false, _) => assert_eq!(shown.0, None),
                        _ => assert_eq!(shown.0, Some((state, D3D12_RESOURCE_STATE_COPY_DEST))),
                    }
                    assert_eq!(shown.1, Some((D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT)));
                }
            }
        }
    }

    #[test]
    fn present_touch_orders_compute_writes_to_presented_textures() {
        let mut present = Touch { from: 4, ..Touch::default() };
        present.textures.insert(0x1000, TexUse { write: false, bracket: true });
        present.textures.insert(0x2000, TexUse { write: false, bracket: true });

        let mut compute_writes_shown = Touch::default();
        compute_writes_shown.textures.insert(0x1000, TexUse { write: true, bracket: false });
        let shared = meet(&present, &compute_writes_shown);
        assert!(shared.order);
        #[cfg(feature = "diagnostics")]
        assert!(shared.textures);

        let mut compute_writes_other = Touch::default();
        compute_writes_other.textures.insert(0x3000, TexUse { write: true, bracket: false });
        let disjoint = meet(&present, &compute_writes_other);
        assert!(!disjoint.order);
        #[cfg(feature = "diagnostics")]
        assert!(!disjoint.textures);
    }
}


impl Host {
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved
    /// if captures are on), with the planes `over` laid over it in their
    /// order (`crate::planes`), at the selected output size or, without an
    /// override, the size of the largest plane. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. Returns `Some(())` after presentation.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[std::sync::Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> Option<()> {
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "present: a picture of this format cannot be presented");
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it.
        let over: Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)> = over
            .iter()
            .filter_map(|plane| {
                // SAFETY: a live resource.
                let of = unsafe { plane.texture.GetDesc() };
                let Some(viewed) = swap_format(of.Format) else {
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::warn!(format = of.Format.0, "present: a plane of this format is not shown (said once)");
                    }
                    return None;
                };
                Some((&**plane, viewed, of.Width as u32, of.Height))
            })
            .collect();
        let own = (desc.Width as u32, desc.Height);
        let (width, height) = crate::output_mode::for_planes(own, over.iter().map(|p| (p.2, p.3)));
        if crate::NATIVE_OUTPUT.get() == Some(&own) {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| println!("resolution     title presented a {}x{} primary plane", own.0, own.1));
        }
        // The first plane is copied where it has the picture's size; otherwise
        // it is drawn through `planes`.
        let whole = own == (width, height)
            && crate::planes::aspect_viewport([width, height]).is_none();
        if !over.is_empty() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    first = ?own,
                    over = ?over.iter().map(|plane| (plane.2, plane.3)).collect::<Vec<_>>(),
                    picture = ?(width, height),
                    frame,
                    "present: the title presents more than one plane; the later ones are blended over the first"
                );
            }
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        // The window the swap chain was made for can be destroyed after it
        // (#1325: the title's first window went at frame 3 and another took
        // its place). Presents to a dead window show nothing, so the visible
        // one stayed white: make the swap chain again for the current window.
        if let Some(p) = presenter.as_ref()
            && !window_host().is_some_and(|wh| wh.is_alive(p.hwnd))
        {
            tracing::warn!(
                hwnd = format_args!("{:p}", p.hwnd.0),
                frame,
                "swap chain: its window was destroyed; making it again for the title's current window"
            );
            // As before a resize: nothing of ours still holds a back buffer.
            settle_now(WHY_SYNC);
            // Not the window shown in any more: until a swap chain is made
            // for another, the helpers that read it find none.
            if let Some(wh) = window_host() {
                wh.on_swap_chain_detached();
            }
            *presenter = None;
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(BUFFERS, width, height, format, swap_chain_flags())
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "swap chain: buffers made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    return None;
                }
            }
        }
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            if !p.waitable.is_invalid() {
                WaitForSingleObjectEx(p.waitable, 1000, false);
            }
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Always sent ahead on a list whose last flight has finished (or a new one).
            let finished = FINISHED.load(Ordering::Acquire);
            let air = p.ahead.iter().filter(|(_, flown)| *flown > finished).count() as u64;
            let slot = p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                let list = self.new_list().ok()?;
                list.close();
                p.ahead.push((list, 0));
                Some(p.ahead.len() - 1)
            })?;
            let copy = &p.ahead[slot].0;
            copy.reset();
            let list = &copy.list;
            // Its card time under its own name; it goes with the
            let reads = if whole { crate::barriers::ACCESS_COPY_SOURCE } else { crate::barriers::ACCESS_SHADER_RESOURCE };
            let (mut read, mut unread) = crate::barriers::bracket(shown, reads);
            for plane in &over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            // The picture: the first plane, then the others over it.
            let drawn = !whole || !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            if whole {
                to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                list.CopyResource(&back, texture);
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                if !whole {
                    crate::planes::record(self, list, &back, [width, height], format, texture, format, false);
                }
                for plane in &over {
                    crate::planes::record(self, list, &back, [width, height], format, &plane.0.texture, plane.1, true);
                }
            }
            let overlay_shown = crate::overlay::shown();
            let (to_overlay, to_present) = present_back_end_transitions(state, overlay_shown);
            if let Some((before, after)) = to_overlay {
                debug_assert_eq!(before, state);
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            // The layer's panel over the frame, if one shows.
            let overlay =
                if overlay_shown { crate::overlay::record(self, list, &back, format, width, height) } else { None };
            crate::barriers::record_textures(list, &unread);
            if let Some((before, after)) = to_present {
                list.ResourceBarrier(&[transition(&back, before, after)]);
            }
            copy.close();
            let textures = std::iter::once(std::ptr::from_ref(shown) as usize)
                .chain(over.iter().map(|plane| std::ptr::from_ref(plane.0) as usize));
            let flown = self.execute_own(copy, textures);
            p.ahead[slot].1 = flown;
            if let Some(panel) = overlay {
                // Until the list that copies from it has run.
                retire_release(0, panel);
            }
            {
                let called = std::time::Instant::now();
                let (interval, flags) = present_args(
                    SYNC_INTERVAL.load(Ordering::Relaxed),
                    TEARING.load(Ordering::Relaxed),
                );
                presented(p.swap_chain.Present(interval, flags));
                present_ahead(flown, air, called.elapsed());
            }
            p.meter.frame();
            Some(())
        }
    }

    fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let Some(wh) = window_host() else {
            return Err(windows::core::Error::new(E_FAIL, "no WindowHost registered"));
        };
        let hwnd = wh.acquire_window(width, height)?;
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Presents that the screen's refresh does not hold, where the
            // system has them ([`TEARING`]).
            let mut tearing = windows::core::BOOL(0);
            let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                f.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing).cast(),
                    std::mem::size_of::<windows::core::BOOL>() as u32,
                )
            });
            let oversized = if let Some((mw, mh)) = wh.monitor_size(hwnd) {
                tracing::info!(
                    "swap chain {width}x{height} on a {mw}x{mh} monitor{}",
                    if width > mw || height > mh {
                        " (larger than the monitor: scaled down to show)"
                    } else {
                        ""
                    }
                );
                width > mw || height > mh
            } else {
                false
            };
            // Borderless/windowed flip-model with DXGI_MWA_NO_ALT_ENTER never enters
            // exclusive fullscreen mode switches, so ALLOW_TEARING is safe even when the
            // swap chain is scaled onto a smaller monitor.
            TEARING.store(asked.is_ok() && tearing.as_bool(), Ordering::Relaxed);
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queues[crate::queues::GRAPHICS], hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            let _ = swap_chain.SetMaximumFrameLatency(2);
            let waitable = swap_chain.GetFrameLatencyWaitableObject();
            let waitable = if waitable.is_invalid() { HANDLE::default() } else { waitable };
            crate::hdr::apply_swap_chain(&swap_chain, format);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. The frontend window host takes the key itself.
            // On the factory the swap chain names as its parent, which is the
            // one whose association counts.
            let associated = swap_chain
                .GetParent::<IDXGIFactory1>()
                .and_then(|parent| parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER));
            if let Err(e) = associated {
                tracing::warn!(error = %e, "window: DXGI still handles Alt+Enter (its full-screen state shows nothing)");
            }
            wh.on_swap_chain_attached(hwnd, oversized);
            tracing::info!(
                width,
                height,
                format = format.0,
                tearing = TEARING.load(Ordering::Relaxed),
                hwnd = ?hwnd,
                client = ?wh.client_size(),
                "swap chain: presenting to a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                waitable,
                width,
                height,
                format,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
            })
        }
    }
}

/// The result of a swap chain's Present: one other than plain success is
/// said once for each result, since a swap chain that shows nothing says
/// why only there.
pub(crate) fn presented(result: windows::core::HRESULT) {
    crate::overlay::perf::presented();
    if result.0 == 0 {
        return;
    }
    static SAID: Mutex<Vec<i32>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if !said.contains(&result.0) {
        said.push(result.0);
        tracing::warn!(
            result = format_args!("{:#010x}", result.0 as u32),
            message = %result.message(),
            "swap chain: Present did not plainly succeed (said once per result)"
        );
    }
}

#[cfg(test)]
mod frame_latency_pacing_tests {
    use std::collections::VecDeque;
    use std::time::{Duration, Instant};

    use windows::Win32::Foundation::WAIT_OBJECT_0;
    use windows::Win32::UI::WindowsAndMessaging::{
        CreateWindowExW, DestroyWindow, WS_EX_NOACTIVATE, WS_POPUP,
    };
    use windows::core::w;

    use super::*;

    /// Simulates GPU-bound frame presentation (CPU = 13 ms, GPU = 26.5 ms)
    /// into a `Meter` and returns the steady-state present-to-present
    /// intervals in microseconds (after the first 3 warmup frames).
    fn simulate_intervals_us(frames: usize, cpu_us: u64, gpu_us: u64, paced_max_latency: Option<usize>) -> Vec<u32> {
        let mut meter = Meter::new();
        let origin = meter.since;
        let mut cpu_now: u64 = 0;
        let mut gpu_free: u64 = 0;
        let mut in_flight: VecDeque<u64> = VecDeque::new();

        for _ in 0..frames {
            cpu_now += cpu_us;
            match paced_max_latency {
                Some(max_latency) => {
                    // Frame-latency waitable object: wait before acquiring the
                    // next back buffer whenever `max_latency` presents are
                    // already in flight.
                    if in_flight.len() >= max_latency
                        && let Some(oldest_done) = in_flight.pop_front()
                    {
                        cpu_now = cpu_now.max(oldest_done);
                    }
                    let gpu_done = gpu_free.max(cpu_now) + gpu_us;
                    gpu_free = gpu_done;
                    in_flight.push_back(gpu_done);
                }
                None => {
                    // 2-buffer unpaced flip-model swap chain: when 2 frames are
                    // already queued (one on screen, one queued), the next
                    // Present stalls until the queued frame completes and
                    // releases the displayed buffer; by then both prior frames
                    // have finished on the GPU, so the following frame submits
                    // without stalling (bimodal 13 ms / 40 ms oscillation).
                    if in_flight.len() >= 2
                        && let Some(&queued_done) = in_flight.back()
                    {
                        cpu_now = cpu_now.max(queued_done);
                    }
                    while in_flight.front().is_some_and(|&done| done <= cpu_now) {
                        in_flight.pop_front();
                    }
                    let gpu_done = gpu_free.max(cpu_now) + gpu_us;
                    gpu_free = gpu_done;
                    in_flight.push_back(gpu_done);
                }
            }
            meter.frame_at(origin + Duration::from_micros(cpu_now));
        }

        // Keep total simulated time under 1 s so `Meter::frame_at` does not
        // sweep process-wide counters.
        assert!(
            Instant::now().saturating_duration_since(origin) < Duration::from_secs(5),
            "test took unexpectedly long"
        );
        meter.intervals.into_iter().skip(3).collect()
    }

    #[test]
    fn present_args_allows_tearing_only_at_interval_zero_and_clamps_interval() {
        assert_eq!(present_args(0, true), (0, DXGI_PRESENT_ALLOW_TEARING));
        assert_eq!(present_args(0, false), (0, DXGI_PRESENT(0)));
        assert_eq!(present_args(1, true), (1, DXGI_PRESENT(0)));
        assert_eq!(present_args(2, true), (2, DXGI_PRESENT(0)));
        assert_eq!(present_args(4, true), (4, DXGI_PRESENT(0)));
        assert_eq!(present_args(9, true), (4, DXGI_PRESENT(0)));

        let prev = sync_interval();
        ask_sync_interval(2);
        assert_eq!(sync_interval(), 2);
        ask_sync_interval(99);
        assert_eq!(sync_interval(), 4);
        ask_sync_interval(prev);
    }

    #[test]
    fn two_buffer_unpaced_oscillates_while_waitable_max_latency_two_is_steady() {
        assert_eq!(BUFFERS, 3);
        let flags = swap_chain_flags();
        assert_ne!(
            flags.0 & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0,
            0,
            "swap_chain_flags() must always include FRAME_LATENCY_WAITABLE_OBJECT"
        );

        const CPU_US: u64 = 13_000;
        const GPU_US: u64 = 26_500;
        // 30 frames * 26.5 ms = 795 ms < 1000 ms (stays within a single Meter second).
        let unpaced = simulate_intervals_us(30, CPU_US, GPU_US, None);
        let paced = simulate_intervals_us(30, CPU_US, GPU_US, Some(2));

        assert!(unpaced.len() >= 20);
        assert!(paced.len() >= 20);

        // Unpaced 2-buffer oscillates bimodally between 13.0 ms and 40.0 ms
        // (27.0 ms frame-to-frame swing).
        let unpaced_min = *unpaced.iter().min().unwrap();
        let unpaced_max = *unpaced.iter().max().unwrap();
        let unpaced_steps: Vec<u32> = unpaced.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
        let unpaced_max_step = *unpaced_steps.iter().max().unwrap();
        assert_eq!(unpaced_min, 13_000, "expected 13 ms short interval, got {unpaced:?}");
        assert_eq!(unpaced_max, 40_000, "expected 40 ms long interval, got {unpaced:?}");
        assert_eq!(unpaced_max_step, 27_000, "expected 27 ms bimodal step, got {unpaced_steps:?}");

        // Max-latency-2 waitable pacing locks steady-state intervals to 26.5 ms
        // with zero frame-to-frame oscillation.
        let paced_min = *paced.iter().min().unwrap();
        let paced_max = *paced.iter().max().unwrap();
        let paced_steps: Vec<u32> = paced.windows(2).map(|w| w[0].abs_diff(w[1])).collect();
        let paced_max_step = *paced_steps.iter().max().unwrap();
        assert_eq!(paced_min, 26_500, "expected steady 26.5 ms intervals, got {paced:?}");
        assert_eq!(paced_max, 26_500, "expected steady 26.5 ms intervals, got {paced:?}");
        assert_eq!(paced_max_step, 0, "expected 0 ms step-to-step jitter, got {paced_steps:?}");
    }

    #[test]
    #[ignore = "requires D3D12 adapter"]
    fn triple_buffered_waitable_swap_chain_creates_waits_and_resizes() {
        let host = super::super::host().expect("a D3D12 device");
        // SAFETY: creates a temporary offscreen popup window and DXGI swap chain
        // on the real host graphics queue, then releases all handles before returning.
        unsafe {
            let hwnd = CreateWindowExW(
                WS_EX_NOACTIVATE,
                w!("STATIC"),
                w!("Delphinium waitable swap chain test"),
                WS_POPUP,
                -30000,
                -30000,
                128,
                128,
                None,
                None,
                None,
                None,
            )
            .expect("create temporary window");

            let factory: IDXGIFactory2 =
                CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).expect("CreateDXGIFactory2");
            let flags = swap_chain_flags();
            assert_ne!(
                flags.0 & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0,
                0
            );
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: 128,
                Height: 128,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: flags.0 as u32,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(
                    &host.queues[crate::queues::GRAPHICS],
                    hwnd,
                    &desc,
                    None,
                    None,
                )
                .expect("CreateSwapChainForHwnd")
                .cast::<IDXGISwapChain3>()
                .expect("cast to IDXGISwapChain3");

            swap_chain
                .SetMaximumFrameLatency(2)
                .expect("SetMaximumFrameLatency(2)");
            let waitable = swap_chain.GetFrameLatencyWaitableObject();
            assert!(!waitable.is_invalid(), "waitable handle must be valid");

            let wait_res = WaitForSingleObjectEx(waitable, 1000, false);
            assert_eq!(wait_res, WAIT_OBJECT_0, "initial waitable object must be signaled");

            let index = swap_chain.GetCurrentBackBufferIndex();
            assert!(index < BUFFERS);
            {
                let _back = swap_chain
                    .GetBuffer::<ID3D12Resource>(index)
                    .expect("GetBuffer");
            }

            swap_chain
                .ResizeBuffers(BUFFERS, 256, 256, DXGI_FORMAT_R8G8B8A8_UNORM, swap_chain_flags())
                .expect("ResizeBuffers with swap_chain_flags()");

            let resized_desc = swap_chain.GetDesc1().expect("GetDesc1 after resize");
            assert_eq!(resized_desc.BufferCount, 3);
            assert_eq!(resized_desc.Width, 256);
            assert_eq!(resized_desc.Height, 256);
            assert_ne!(
                resized_desc.Flags & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT.0 as u32,
                0,
                "FRAME_LATENCY_WAITABLE_OBJECT flag must be preserved across ResizeBuffers"
            );

            let _ = CloseHandle(waitable);
            drop(swap_chain);
            let _ = DestroyWindow(hwnd);
        }
    }
}
