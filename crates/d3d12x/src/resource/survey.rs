//! Detailed F9 only. List mentions include barriers and deferred views, but
//! can miss shader-selected reads. The estimates must never drive residency.
use super::{Backing, HostTexture, KIB_64, Resource, TEXTURES};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static START: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn set_active(on: bool) {
    if on {
        let _ = START.compare_exchange(u64::MAX, crate::frame::current(), Relaxed, Relaxed);
    } else {
        START.store(u64::MAX, Relaxed);
    }
}

// Each frame has its own sequence of submitted lists. Saturating merges
// excess lists into one interval, so it cannot create artificial gaps.
const MASK: u64 = (1 << 15) - 1;
const RESET: u64 = 1 << 30;
const COMPUTE: u64 = 1 << 31;

pub(crate) fn list(queue: usize) -> Option<u64> {
    if START.load(Relaxed) == u64::MAX {
        return None;
    }
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    // Under the submission lock.
    let prev = SERIAL.load(Relaxed);
    let index = if prev >> 32 == frame { ((prev & MASK) + 1).min(MASK) } else { 1 };
    let stamp = frame << 32 | index;
    SERIAL.store(stamp, Relaxed);
    Some(stamp | if queue == crate::queues::GRAPHICS { 0 } else { COMPUTE })
}

// Alternate slots let the overlay read the last complete frame. High 32
// bits identify the frame. Low bits contain first and last list indices,
// a whole-resource reset on first mention and any compute queue mention.
#[derive(Default)]
pub(super) struct History([AtomicU64; 2]);

impl HostTexture {
    pub(crate) fn observe(&self, stamp: u64, reset: bool) {
        self.history.note(stamp, reset);
    }
}

impl History {
    fn note(&self, stamp: u64, reset: bool) {
        let frame = stamp >> 32;
        let slot = &self.0[frame as usize % 2];
        let prev = slot.load(Relaxed);
        let first = if prev >> 32 == frame && prev & MASK != 0 {
            prev & (MASK | RESET | COMPUTE)
        } else {
            (stamp & MASK) | if reset { RESET } else { 0 }
        };
        slot.store((frame << 32) | first | (stamp & COMPUTE) | ((stamp & MASK) << 15), Relaxed);
    }
}

#[derive(Default, Clone, Copy)]
pub(crate) struct Report {
    pub kinds: [u64; 4],
    pub twins: u64,
    pub scratch: u64,
    pub pool: u64,
    pub largest_mib: [u64; 3],
    pub idle: [Option<u64>; 3],
    pub transient: Option<[u64; 2]>,
}

#[derive(Default)]
struct Spans(Vec<(u64, i64)>);
impl Spans {
    fn add(&mut self, stamp: u64, bytes: u64) {
        if stamp & (RESET | COMPUTE) != RESET {
            return;
        }
        // All starts precede ends on the same list. No within-list reuse.
        self.0.push(((stamp & MASK) * 2, bytes as i64));
        self.0.push((((stamp >> 15) & MASK) * 2 + 1, -(bytes as i64)));
    }

    fn estimate(mut self) -> [u64; 2] {
        self.0.sort_unstable();
        let (mut total, mut live, mut peak) = (0, 0, 0);
        for (_, delta) in self.0 {
            total += delta.max(0);
            live += delta;
            peak = peak.max(live);
        }
        [total as u64, (total - peak) as u64]
    }
}

const WINDOWS: [u64; 3] = [1, 30, 300];

impl Report {
    fn idle_for(&mut self, frames: u64, bytes: u64) {
        for (idle, n) in self.idle.iter_mut().zip(WINDOWS) {
            if frames > n
                && let Some(v) = idle
            {
                *v += bytes;
            }
        }
    }
}

pub(crate) fn sample() -> Option<Report> {
    let start = START.load(Relaxed);
    let now = crate::frame::current();
    if start > now {
        return None;
    }
    let age = now - start;
    let ranges = crate::regions::pool_ranges();
    let mut report = Report { idle: WINDOWS.map(|n| (age > n).then_some(0)), ..Default::default() };
    let mut spans = Spans::default();
    let mut largest = Vec::new();
    let skipped = 0u32;
    let objects = TEXTURES.try_read().ok()?;
    for &at in objects.iter() {
        // SAFETY: Resource::drop removes the object under this lock before freeing it.
        let r = unsafe { &*(at as *const Resource) };
        let Some((host, twin)) = r.host.made.get() else { continue };
        let bytes = host.bytes;
        if bytes == 0 {
            continue;
        }
        let flags = r.desc.flags;
        let kind = if flags & 2 != 0 {
            0
        } else if flags & 1 != 0 {
            1
        } else if flags & 4 != 0 {
            2
        } else {
            3
        };
        report.kinds[kind] += bytes;
        if let Backing::Address(address) = r.backing
            && ranges.iter().any(|&(lo, hi)| (lo..hi).contains(&(address as usize)))
        {
            report.pool += bytes;
        }
        if bytes >= 1 << 20 {
            largest.push((bytes >> 20, r.desc.width, r.desc.height, r.desc.depth_or_array_size, r.desc.format, flags));
        }
        let twin = twin.get().and_then(Option::as_ref);
        if let Some(t) = twin {
            report.twins += t.colour.bytes + t.plane.as_ref().map_or(0, |p| p.bytes);
            report.scratch += t.through_bytes;
        }
        let alias_bytes = host.alias_copy_bytes.load(Relaxed);
        if alias_bytes != 0 {
            report.scratch += alias_bytes.next_multiple_of(KIB_64);
        }
        let stamps = host.history.0.each_ref().map(|s| s.load(Relaxed));
        let last = (stamps[0].max(stamps[1]) >> 32).max(host.created).max(start);
        // Neither the frame of the last mention nor the one in progress is idle.
        report.idle_for(now.saturating_sub(last), bytes);
        if age >= 2 && kind < 3 && twin.is_none() && !host.filled && !r.host.placed.load(Relaxed) {
            let stamp = stamps[(now - 1) as usize % 2];
            if stamp >> 32 == now - 1 {
                spans.add(stamp, bytes);
            }
        }
    }
    drop(objects);
    if crate::frame::current() != now || START.load(Relaxed) != start {
        return None;
    }
    if age >= 2 {
        report.transient = Some(spans.estimate());
    }
    largest.sort_unstable_by(|a, b| b.cmp(a));
    largest.truncate(8);
    for (dest, entry) in report.largest_mib.iter_mut().zip(&largest) {
        *dest = entry.0;
    }
    tracing::info!(frame = now, depth_rt_uav_other = ?report.kinds.map(|v| v >> 20),
        twins = report.twins >> 20, scratch = report.scratch >> 20, skipped, pool = report.pool >> 20,
        idle_1_30_300 = ?report.idle.map(|v| v.map(|n| n >> 20)),
        reset_and_ideal_reuse = ?report.transient.map(|p| p.map(|n| n >> 20)),
        ?largest, "F9 texture objects (MiB), largest by MiB, width, height, slices/depth, format, flags");
    Some(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_counts_only_complete_frames() {
        let mut report = Report { idle: [Some(0), Some(0), None], ..Default::default() };
        for elapsed in [1, 2, 30, 31, 301] {
            report.idle_for(elapsed, 5);
        }
        assert_eq!(report.idle, [Some(20), Some(10), None]);
    }

    #[test]
    fn first_mention_and_queue_exclusions() {
        let history = History::default();
        let mut spans = Spans::default();
        for (frame, first, second) in [(1u64, false, 0), (2, true, COMPUTE), (3, true, 0)] {
            history.note(frame << 32 | 1, first);
            history.note(frame << 32 | 3 | second, true);
            spans.add(history.0[frame as usize % 2].load(Relaxed), 10);
        }
        assert_eq!(spans.estimate(), [10, 0]);
    }
    #[test]
    fn reuse_only_between_disjoint_lists() {
        let mut spans = Spans::default();
        for (first, last, bytes) in [(1, 3, 30), (3, 4, 20), (5, 6, 40)] {
            spans.add(RESET | first | (last << 15), bytes);
        }
        assert_eq!(spans.estimate(), [90, 40]);
    }
}
