//! With the profiler on (`DELPHINIUM_PROFILE=1`, [`super::prof`]): the work each
//! set of console programs does (a pipeline's stages, by hash), printed with
//! each 5-second frame line, most work first.
//!
//! Every draw and dispatch is counted where it is recorded, with a
//! dispatch's threads where the CPU knows them (its groups times the
//! program's group size). What only the card knows (a draw's pixel and
//! vertex invocations, the threads of an indirect dispatch or of a program
//! with no group size) it counts for the executions recorded during one
//! presented frame in [`EVERY`]: each runs inside a pipeline-statistics
//! query of its own on its host list, resolved when the list closes and
//! read when the list is reset, its submissions run (nothing waits for a
//! count). A program's figure per frame is its executions per frame, of
//! every frame, times the mean count of those the card counted.
//!
//! The lines ([`lines`]), a stage as `vs`, `ps`, `ms` or `cs`, `#` and its
//! program's hash (then `*` if its host code is a replacement's):
//! `shader work: cs #<hash> <n> dispatches/frame <n> threads/frame`, with
//! ` (<n>/frame indirect or unsized: <n> sampled)` if the card counts some;
//! `shader work: vs #<hash> ps #<hash> <n> draws/frame <n> ps/frame <n>
//! vs/frame (<n> sampled)`; and first `shader work, all programs: ...`.
//!
//! On the same frames every draw and dispatch, on graphics and compute
//! lists, is timed: a timestamp before and after it on its list, resolved
//! and read with the statistics, in ticks of its queue's
//! `GetTimestampFrequency`. A program's time per frame is its executions per
//! frame times the mean span of those the card timed. Timestamps on one
//! queue are taken back to back while the card overlaps neighbouring calls,
//! so a span holds the overlap with its neighbours too (and the compute
//! queue runs beside the graphics queue): the figures attribute the card's
//! time approximately, they are not each call's exclusive cost, and their sum
//! can pass the frame's. The lines ([`times`]), the [`TIMES_MOST`] longest
//! first: `shader time: <stages> <us> us/frame <share>% (<n> sampled)`, the
//! share being of the sum of all programs', which comes first in
//! `shader time, all programs: <us> us/frame in draws and dispatches ...`.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_QUERY_DATA_PIPELINE_STATISTICS as Stats, D3D12_QUERY_HEAP_TYPE, D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS,
    D3D12_QUERY_HEAP_TYPE_TIMESTAMP, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, D3D12_QUERY_TYPE_TIMESTAMP, ID3D12Device,
    ID3D12GraphicsCommandList,
};

use crate::pipeline::host::HostPipeline;
use crate::query::{CHUNK, Chunk};

/// The card counts during one presented frame in this many (odd, so that
/// work done every other frame is met).
const EVERY: u64 = 17;

/// The most programs a report lists of each kind (compute, graphics).
const MOST: usize = 30;

/// The most programs the report of their time lists.
const TIMES_MOST: usize = 60;

// The places of a program's counts: its draws or dispatches; the threads of
// the dispatches the CPU knows the size of, and the dispatches it does not;
// the executions the card counted, and the invocations it counted in them.
const RUNS: usize = 0;
const THREADS: usize = 1;
const UNSIZED: usize = 2;
const SAMPLED: usize = 3;
const PS: usize = 4;
const VS: usize = 5;
const CS: usize = 6;
// The executions the card timed, and the nanoseconds of their spans.
const TIMED: usize = 7;
const NS: usize = 8;
const N: usize = 9;

/// The work of the pipelines of one set of programs since the last report.
pub(crate) struct Entry {
    /// Its stages as the report names them: `vs #<hash> ps #<hash>`.
    name: String,
    compute: bool,
    /// The threads of one group of a compute program (0: not known).
    group: u64,
    n: [AtomicU64; N],
}

/// Every program set executed so far, by its pipelines' name. Kept for good:
/// host lists name them until their reset.
static ENTRIES: Mutex<BTreeMap<&'static str, &'static Entry>> = Mutex::new(BTreeMap::new());

/// The entry of `p`'s programs.
fn entry(p: &HostPipeline) -> &'static Entry {
    p.work.get_or_init(|| {
        let mut entries = ENTRIES.lock().unwrap_or_else(|e| e.into_inner());
        entries.entry(p.name).or_insert_with(|| {
            let stage = |s: &crate::pipeline::host::Stage| {
                format!("{}s #{}{}", &s.shader.stage[..1], s.shader.hash, if s.translated().replaced { "*" } else { "" })
            };
            let group = p.stages.first().filter(|_| p.compute).and_then(|s| s.translated().threads);
            Box::leak(Box::new(Entry::new(
                p.stages.iter().map(stage).collect::<Vec<_>>().join(" "),
                p.compute,
                group.map_or(0, |g| g.iter().map(|&n| u64::from(n)).product()),
            )))
        })
    })
}

impl Entry {
    fn new(name: String, compute: bool, group: u64) -> Entry {
        Entry { name, compute, group, n: Default::default() }
    }

    /// Counts an execution, of `groups` thread groups if it is a dispatch
    /// the CPU knows them of. Whether only the card knows its work.
    fn ran(&self, groups: Option<u64>) -> bool {
        self.n[RUNS].fetch_add(1, Relaxed);
        match groups.filter(|_| self.group != 0) {
            Some(groups) => self.n[THREADS].fetch_add(groups * self.group, Relaxed),
            None => self.n[UNSIZED].fetch_add(u64::from(self.compute), Relaxed),
        };
        groups.is_none() || self.group == 0
    }

    /// Takes what the card counted of one execution, unless its list never
    /// ran (the slot is as [`Slots::begin`] left it).
    fn land(&self, stats: &Stats) {
        if stats.PSInvocations != u64::MAX {
            self.n[SAMPLED].fetch_add(1, Relaxed);
            self.n[PS].fetch_add(stats.PSInvocations, Relaxed);
            self.n[VS].fetch_add(stats.VSInvocations, Relaxed);
            self.n[CS].fetch_add(stats.CSInvocations, Relaxed);
        }
    }

    /// Takes the span the card timed of one execution: `before` and `after`
    /// in ticks of `freq` a second, unless its list never ran (`after` is as
    /// [`Slots::stamp`] left it).
    fn timed(&self, before: u64, after: u64, freq: u64) {
        if after != u64::MAX && freq != 0 {
            self.n[TIMED].fetch_add(1, Relaxed);
            let ns = u128::from(after.saturating_sub(before)) * 1_000_000_000 / u128::from(freq);
            self.n[NS].fetch_add(ns as u64, Relaxed);
        }
    }

    /// The counts since the last report.
    fn take(&self) -> [u64; N] {
        self.n.each_ref().map(|n| n.swap(0, Relaxed))
    }
}

/// The slots of an execution the card counts or times ([`begin`]).
#[derive(Debug, PartialEq)]
pub(crate) struct Sampled {
    stats: Option<u32>,
    stamp: Option<u32>,
}

/// Before an execution of the title pipeline `pipeline` is recorded on
/// `list` (`groups`: a dispatch's thread groups, where the CPU knows them):
/// it is counted, and if this is a frame the card counts, its timing begins,
/// and its count where only the card knows it. [`end`] takes what this
/// returns once it is recorded.
#[inline]
pub(crate) fn begin(list: &super::HostList, pipeline: usize, groups: Option<[u32; 3]>) -> Option<Sampled> {
    if !super::prof::on() {
        return None;
    }
    let e = entry(crate::pipeline::host_pipeline(pipeline as crate::object::This)?);
    let unknown = e.ran(groups.map(|g| g.iter().map(|&n| u64::from(n)).product()));
    if crate::queue::presented() % EVERY != 0 {
        return None;
    }
    let host = super::host()?;
    let mut slots = list.queries().work.slots();
    let stamp = slots.stamp(&host.device, &list.list, frequency(host, list.is_compute()), e);
    // (a compute list takes no statistics query)
    let stats = if unknown && !list.is_compute() && super::prof::pipeline_statistics() {
        slots.begin(&host.device, &list.list, e)
    } else {
        None
    };
    Some(Sampled { stats, stamp })
}

/// After the execution [`begin`] was told of is recorded on `list`.
#[inline]
pub(crate) fn end(list: &super::HostList, sampled: Option<Sampled>) {
    if let Some(Sampled { stats, stamp }) = sampled {
        let slots = list.queries().work.slots();
        if let Some(slot) = stats {
            slots.end(&list.list, slot);
        }
        if let Some(slot) = stamp {
            slots.stamp_end(&list.list, slot);
        }
    }
}

/// The timestamp ticks a second of the host's compute queue, or of its
/// graphics queue.
fn frequency(host: &super::Host, compute: bool) -> u64 {
    static FREQUENCY: std::sync::OnceLock<[u64; 2]> = std::sync::OnceLock::new();
    // SAFETY: plain queries of the host's queues.
    let ticks = |q: usize| unsafe { host.queues[q].GetTimestampFrequency() }.unwrap_or(0);
    FREQUENCY.get_or_init(|| [crate::queues::GRAPHICS, crate::queues::COMPUTE].map(ticks))[usize::from(compute)]
}

/// A host list's statistics and timestamp queries (`crate::query::OnList::work`).
#[derive(Default)]
pub(crate) struct OnList(Mutex<Slots>);

impl OnList {
    fn slots(&self) -> MutexGuard<'_, Slots> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Before `list` closes: its queries' counts are resolved into their
    /// chunks' buffers.
    pub(crate) fn close(&self, list: &ID3D12GraphicsCommandList) {
        if super::prof::on() {
            self.slots().close(list);
        }
    }

    /// The list is reset, its submissions run: the counts go to their
    /// programs, and the slots are free.
    pub(crate) fn reset(&self) {
        if super::prof::on() {
            self.slots().reset();
        }
    }
}

#[derive(Default)]
struct Slots {
    /// Statistics heaps and mapped read-back buffers leased to this recording.
    chunks: Vec<Chunk>,
    /// The program each slot taken since the reset counts, from the first
    /// chunk's first on.
    of: Vec<&'static Entry>,
    /// Timestamp heaps and their read-back buffers, two slots an execution:
    /// before it and after it.
    stamps: Vec<Chunk>,
    /// The program each pair of timestamp slots times.
    timed: Vec<&'static Entry>,
    /// The ticks a second of the list's queue's timestamps.
    frequency: u64,
}

// The heaps the profiler leases: of statistics, of timestamps.
const STATISTICS: usize = 0;
const TIMESTAMPS: usize = 1;
const HEAPS: [(D3D12_QUERY_HEAP_TYPE, u64, &str); 2] = [
    (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, 11, "host pipeline statistics"),
    (D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 1, "host timestamps"),
];

// The host device is process-wide; a chunk belongs to one recording until
// its reset.
static SPARE_CHUNKS: [Mutex<Vec<Chunk>>; 2] = [const { Mutex::new(Vec::new()) }; 2];

fn spare(heap: usize) -> MutexGuard<'static, Vec<Chunk>> {
    SPARE_CHUNKS[heap].lock().unwrap_or_else(|e| e.into_inner())
}

/// A chunk of slots of [`HEAPS`]`[heap]`, if the host makes such heaps.
fn chunk(device: &ID3D12Device, heap: usize) -> Option<Chunk> {
    static REFUSED: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    if let Some(chunk) = spare(heap).pop() {
        return Some(chunk);
    }
    if REFUSED[heap].load(Relaxed) {
        return None;
    }
    let (kind, words, name) = HEAPS[heap];
    crate::query::chunk_of(device, kind, words, name)
        .inspect_err(|e| {
            REFUSED[heap].store(true, Relaxed);
            tracing::warn!(error = %e, "shader work: no {name} heap, the card neither counts nor times what it lacks");
        })
        .ok()
}

/// Lends `chunks` back to the spare [`HEAPS`]`[heap]`, up to 64 of them.
fn release(chunks: &mut Vec<Chunk>, heap: usize) {
    let mut spare = spare(heap);
    let keep = chunks.len().min(64usize.saturating_sub(spare.len()));
    spare.extend(chunks.drain(..keep));
    drop(spare);
    chunks.clear();
}

/// The spans timed in `stamps`, pairs of a timestamp before and after each
/// execution in ticks of `frequency` a second, go to the programs `timed`
/// (one a pair).
fn land_times(stamps: &[u64], timed: &[&'static Entry], frequency: u64) {
    for (pair, e) in stamps.chunks_exact(2).zip(timed) {
        e.timed(pair[0], pair[1], frequency);
    }
}

impl Slots {
    /// The chunk of `slot` and where its count is read back.
    fn place(&self, slot: u32) -> (&Chunk, *mut Stats) {
        let chunk = &self.chunks[(slot / CHUNK) as usize];
        // SAFETY: inside the chunk's mapping, 11 qwords a slot.
        (chunk, unsafe { chunk.data.cast::<Stats>().cast_mut().add((slot % CHUNK) as usize) })
    }

    /// Begins the card's count of an execution of `e`'s programs on `list`:
    /// its slot, if there is one.
    fn begin(&mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList, e: &'static Entry) -> Option<u32> {
        let slot = self.of.len() as u32;
        if (slot / CHUNK) as usize >= self.chunks.len() {
            self.chunks.push(chunk(device, STATISTICS)?);
        }
        let (chunk, stats) = self.place(slot);
        // SAFETY: the slot's place, which the card writes only when the
        // list's resolve runs; an open list and our heap, with no other
        // statistics query active on it.
        unsafe {
            (&raw mut (*stats).PSInvocations).write_volatile(u64::MAX);
            list.BeginQuery(&chunk.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot % CHUNK);
        }
        self.of.push(e);
        Some(slot)
    }

    fn end(&self, list: &ID3D12GraphicsCommandList, slot: u32) {
        // SAFETY: an open list; our heap, the slot begun on it.
        unsafe { list.EndQuery(&self.place(slot).0.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, slot % CHUNK) };
    }

    /// The chunk of timestamp slot `slot` and where its pair is read back.
    fn stamp_place(&self, slot: u32) -> (&Chunk, *mut u64) {
        let chunk = &self.stamps[(slot / CHUNK) as usize];
        // SAFETY: inside the chunk's mapping, a qword a slot.
        (chunk, unsafe { chunk.data.cast_mut().add((slot % CHUNK) as usize) })
    }

    /// Takes the timestamp before an execution of `e`'s programs on `list`,
    /// whose queue's timestamps tick `frequency` times a second: the first
    /// of its pair of slots, if there is one.
    fn stamp(
        &mut self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        frequency: u64,
        e: &'static Entry,
    ) -> Option<u32> {
        // (an even slot: a pair never straddles two chunks)
        let slot = 2 * self.timed.len() as u32;
        if (slot / CHUNK) as usize >= self.stamps.len() {
            self.stamps.push(chunk(device, TIMESTAMPS)?);
        }
        let (chunk, at) = self.stamp_place(slot);
        // SAFETY: the pair's place, which the card writes only when the
        // list's resolve runs; an open list and our heap.
        unsafe {
            at.add(1).write_volatile(u64::MAX);
            list.EndQuery(&chunk.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot % CHUNK);
        }
        self.timed.push(e);
        self.frequency = frequency;
        Some(slot)
    }

    /// Takes the timestamp after the execution [`Slots::stamp`] gave `slot`.
    fn stamp_end(&self, list: &ID3D12GraphicsCommandList, slot: u32) {
        // SAFETY: an open list; our heap, the pair's second slot.
        unsafe { list.EndQuery(&self.stamp_place(slot).0.heap, D3D12_QUERY_TYPE_TIMESTAMP, slot % CHUNK + 1) };
    }

    fn close(&self, list: &ID3D12GraphicsCommandList) {
        for (chunk, used) in self.chunks.iter().zip(self.of.chunks(CHUNK as usize)) {
            // SAFETY: an open list; our heap and read-back buffer, the slots
            // begun and ended on this list.
            unsafe {
                list.ResolveQueryData(&chunk.heap, D3D12_QUERY_TYPE_PIPELINE_STATISTICS, 0, used.len() as u32, &chunk.back, 0)
            };
        }
        for (chunk, used) in self.stamps.iter().zip(self.timed.chunks(CHUNK as usize / 2)) {
            // SAFETY: as above, two timestamp slots an execution.
            unsafe { list.ResolveQueryData(&chunk.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2 * used.len() as u32, &chunk.back, 0) };
        }
    }

    /// What the card counted in each slot goes to its program.
    fn land(&mut self) {
        for (slot, e) in self.of.iter().enumerate() {
            // SAFETY: the slot's place; the list's submissions have run.
            e.land(&unsafe { self.place(slot as u32).1.read_volatile() });
        }
        self.of.clear();
        for (chunk, timed) in self.stamps.iter().zip(self.timed.chunks(CHUNK as usize / 2)) {
            // SAFETY: the chunk's mapping, its first pairs' slots; the
            // list's submissions have run.
            let stamps = unsafe { std::slice::from_raw_parts(chunk.data, 2 * timed.len()) };
            land_times(stamps, timed, self.frequency);
        }
        self.timed.clear();
    }

    fn reset(&mut self) {
        self.land();
        release(&mut self.chunks, STATISTICS);
        release(&mut self.stamps, TIMESTAMPS);
    }
}

/// With the frame line: the programs that did the most work in its `frames`
/// frames.
pub(crate) fn report(frames: f64) {
    if !super::prof::on() || frames <= 0.0 {
        return;
    }
    let rows: Vec<_> = ENTRIES.lock().unwrap_or_else(|e| e.into_inner()).values().map(|e| (*e, e.take())).collect();
    for line in times(&rows, frames) {
        tracing::info!("{line}");
    }
    // Without statistics, unknown invocation counts would show up as zeros.
    if super::prof::pipeline_statistics() {
        for line in lines(rows, frames) {
            tracing::info!("{line}");
        }
    }
    crate::rt::profile(frames);
    crate::barriers::undefined::profile(frames);
}

/// The report of `rows` (each program's counts over `frames` frames): the
/// sums, then the [`MOST`] compute programs and graphics programs that ran
/// the most invocations (threads, pixels), most first.
fn lines(mut rows: Vec<(&Entry, [u64; N])>, frames: f64) -> Vec<String> {
    // Per frame: a count of the card's in the executions it counted, for all `runs` of them.
    let all = |n: &[u64; N], what: usize, runs: usize| {
        if n[SAMPLED] == 0 { 0.0 } else { n[what] as f64 / n[SAMPLED] as f64 * n[runs] as f64 / frames }
    };
    let work = |e: &Entry, n: &[u64; N]| {
        if e.compute { n[THREADS] as f64 / frames + all(n, CS, UNSIZED) } else { all(n, PS, RUNS) }
    };
    rows.retain(|(_, n)| n[RUNS] != 0);
    rows.sort_by(|a, b| work(b.0, &b.1).total_cmp(&work(a.0, &a.1)).then_with(|| a.0.name.cmp(&b.0.name)));
    // Of graphics, then compute: programs, executions and invocations per frame.
    let mut sums = [(0usize, 0.0, 0.0); 2];
    let mut out = vec![String::new()];
    for (e, n) in &rows {
        let (runs, work) = (n[RUNS] as f64 / frames, work(e, n));
        let sum = &mut sums[usize::from(e.compute)];
        *sum = (sum.0 + 1, sum.1 + runs, sum.2 + work);
        if sum.0 > MOST {
            continue;
        }
        out.push(if !e.compute {
            let vs = all(n, VS, RUNS);
            format!("shader work: {} {runs:.1} draws/frame {work:.0} ps/frame {vs:.0} vs/frame ({} sampled)", e.name, n[SAMPLED])
        } else if n[UNSIZED] == 0 {
            format!("shader work: {} {runs:.1} dispatches/frame {work:.0} threads/frame", e.name)
        } else {
            format!(
                "shader work: {} {runs:.1} dispatches/frame {work:.0} threads/frame ({:.1}/frame indirect or unsized: {} sampled)",
                e.name,
                n[UNSIZED] as f64 / frames,
                n[SAMPLED]
            )
        });
    }
    let [(graphics, draws, ps), (compute, dispatches, threads)] = sums;
    out[0] = format!(
        "shader work, all programs: {compute} compute {dispatches:.1} dispatches/frame {threads:.0} threads/frame; \
         {graphics} graphics {draws:.1} draws/frame {ps:.0} ps/frame; the card counts 1 frame in {EVERY}"
    );
    out
}

/// The report of the card's time in `rows` (each program's counts over
/// `frames` frames): the sum, then the [`TIMES_MOST`] programs the card
/// timed the longest, longest first.
fn times(rows: &[(&Entry, [u64; N])], frames: f64) -> Vec<String> {
    // Per frame, in microseconds: the mean span of the executions the card timed, for all of them.
    let mut rows: Vec<_> = rows
        .iter()
        .filter(|(_, n)| n[TIMED] != 0)
        .map(|(e, n)| (e.name.as_str(), n[NS] as f64 / n[TIMED] as f64 * n[RUNS] as f64 / frames / 1000.0, n[TIMED]))
        .collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let all: f64 = rows.iter().map(|r| r.1).sum();
    let share = |us: f64| if all > 0.0 { 100.0 * us / all } else { 0.0 };
    let mut out = vec![format!(
        "shader time, all programs: {all:.1} us/frame in draws and dispatches ({} programs, {} sampled; \
         overlapping spans, summed); the card times 1 frame in {EVERY}",
        rows.len(),
        rows.iter().map(|r| r.2).sum::<u64>()
    )];
    out.extend(
        rows.iter()
            .take(TIMES_MOST)
            .map(|(name, us, n)| format!("shader time: {name} {us:.1} us/frame {:.1}% ({n} sampled)", share(*us))),
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stats(vs: u64, ps: u64, cs: u64) -> Stats {
        Stats { VSInvocations: vs, PSInvocations: ps, CSInvocations: cs, ..Default::default() }
    }

    #[test]
    fn counts_become_lines_per_frame_most_work_first() {
        let cs = Entry::new("cs #dd24ff46af3ae6ee".into(), true, 64);
        // Sized on the CPU: 2 dispatches of 8x4x1 and 2x1x1 groups of 64 threads.
        assert!(!cs.ran(Some(32)));
        assert!(!cs.ran(Some(2)));
        let indirect = Entry::new("cs #00000000000000aa".into(), true, 64);
        // 4 indirect dispatches, the card counted 1 of them (640 threads).
        for _ in 0..4 {
            assert!(indirect.ran(None));
        }
        indirect.land(&stats(0, 0, 640));
        // A program with no group size is the card's to count, groups or not.
        let unsized_ = Entry::new("cs #00000000000000bb*".into(), true, 0);
        assert!(unsized_.ran(Some(9)));
        let draws = Entry::new("vs #1111111111111111 ps #2222222222222222".into(), false, 0);
        // 6 draws, the card counted 2 of them; one more was on a list that never ran.
        for _ in 0..6 {
            assert!(draws.ran(None));
        }
        draws.land(&stats(3, 1000, 0));
        draws.land(&stats(5, 3000, 0));
        draws.land(&stats(0, u64::MAX, 0));
        let idle = Entry::new("vs #3333333333333333".into(), false, 0);
        let rows = [&idle, &unsized_, &draws, &indirect, &cs].map(|e| (e, e.take())).to_vec();
        assert_eq!(
            lines(rows, 2.0),
            [
                "shader work, all programs: 3 compute 3.5 dispatches/frame 2368 threads/frame; \
                 1 graphics 3.0 draws/frame 6000 ps/frame; the card counts 1 frame in 17",
                "shader work: vs #1111111111111111 ps #2222222222222222 3.0 draws/frame 6000 ps/frame 12 vs/frame (2 sampled)",
                "shader work: cs #00000000000000aa 2.0 dispatches/frame 1280 threads/frame (2.0/frame indirect or unsized: 1 sampled)",
                "shader work: cs #dd24ff46af3ae6ee 1.0 dispatches/frame 1088 threads/frame",
                "shader work: cs #00000000000000bb* 0.5 dispatches/frame 0 threads/frame (0.5/frame indirect or unsized: 0 sampled)",
            ]
        );
        // Taken: the next report starts from nothing.
        assert_eq!(draws.take(), [0; N]);
    }

    #[test]
    fn a_report_lists_the_most_of_each_kind() {
        let entries: Vec<Entry> = (0..2 * MOST + 4)
            .map(|i| Entry::new(format!("{} #{i:016x}", if i % 2 == 0 { "cs" } else { "vs" }), i % 2 == 0, 1))
            .collect();
        for (i, e) in entries.iter().enumerate() {
            e.ran((i % 2 == 0).then_some(i as u64));
            e.land(&stats(1, i as u64, 0));
        }
        let lines = lines(entries.iter().map(|e| (e, e.take())).collect(), 1.0);
        assert_eq!(lines.len(), 1 + 2 * MOST);
        assert!(lines[0].starts_with(&format!("shader work, all programs: {0} compute {0}.0 dispatches/frame", MOST + 2)));
        // The most work first, whatever its kind; the least of each kind left out.
        assert!(lines[1].starts_with(&format!("shader work: vs #{:016x} 1.0 draws/frame {} ps/frame", 2 * MOST + 3, 2 * MOST + 3)));
        assert!(lines[2].starts_with(&format!("shader work: cs #{:016x} 1.0 dispatches/frame {} threads/frame", 2 * MOST + 2, 2 * MOST + 2)));
        assert!(!lines.iter().any(|l| l.contains(&format!("#{:016x} ", 3))));
    }

    #[test]
    fn spans_go_to_their_programs_as_time_per_frame_longest_first() {
        let leak = |name: &str, compute| -> &'static Entry { Box::leak(Box::new(Entry::new(name.into(), compute, 0))) };
        let (sky, blur, post) = (leak("vs #01 ps #02", false), leak("cs #03*", true), leak("vs #04 ps #05", false));
        // 4 frames: the sky drawn 3 times a frame, the blur dispatched twice
        // a frame, the post pass once a frame; never timed on the last.
        for _ in 0..4 {
            sky.ran(None);
            sky.ran(None);
            sky.ran(None);
            blur.ran(Some(1));
            blur.ran(Some(1));
        }
        post.ran(None);
        // Pairs of a list in recorded order, at 10 MHz (100 ns a tick): the
        // sky's spans 20 and 40 us, the blur's 100 us; a pair of a list that
        // never ran (after as `Slots::stamp` left it) counts nothing.
        let stamps = [1000, 1200, 1300, 2300, 2300, 2700, 5000, u64::MAX];
        land_times(&stamps, &[sky, blur, sky, blur], 10_000_000);
        // On the compute queue at 25 MHz: the blur once more, 50 us.
        land_times(&[100, 1350], &[blur], 25_000_000);
        let rows: Vec<_> = [sky, blur, post].map(|e| (e, e.take())).to_vec();
        assert_eq!(rows[0].1[TIMED..], [2, 60_000]);
        assert_eq!(rows[1].1[TIMED..], [2, 150_000]);
        assert_eq!(
            times(&rows, 4.0),
            [
                "shader time, all programs: 240.0 us/frame in draws and dispatches (2 programs, 4 sampled; \
                 overlapping spans, summed); the card times 1 frame in 17",
                "shader time: cs #03* 150.0 us/frame 62.5% (2 sampled)",
                "shader time: vs #01 ps #02 90.0 us/frame 37.5% (2 sampled)",
            ]
        );
        let many: Vec<_> = (0..TIMES_MOST as u64 + 5)
            .map(|i| {
                let e = leak(&format!("cs #{i:02}"), true);
                e.ran(Some(1));
                land_times(&[0, 1 + i], &[e], 1_000_000);
                (e, e.take())
            })
            .collect();
        let lines = times(&many, 1.0);
        assert_eq!(lines.len(), 1 + TIMES_MOST);
        assert!(lines[1].starts_with(&format!("shader time: cs #{} {}.0 us/frame", TIMES_MOST + 4, TIMES_MOST + 5)));
        assert!(!lines.iter().any(|l| l.contains("cs #04 ")));
    }

    #[test]
    fn nothing_is_counted_with_the_profiler_off() {
        if super::super::prof::on() {
            return;
        }
        let (list, log) = super::super::pix_test_support::mock_host_list();
        // (not a pipeline: never looked at)
        assert_eq!(begin(&list, 1, Some([1, 1, 1])), None);
        end(&list, None);
        let e: &'static Entry = Box::leak(Box::new(Entry::new("vs #4444444444444444".into(), false, 0)));
        e.ran(None);
        ENTRIES.lock().unwrap().insert("nothing_is_counted_with_the_profiler_off".into(), e);
        list.queries().work.slots().of.push(e);
        list.queries().work.close(&list.list);
        list.queries().work.reset();
        report(1.0);
        // No query recorded, no count landed or taken.
        assert_eq!(list.queries().work.slots().of.len(), 1);
        assert_eq!(e.take(), [1, 0, 0, 0, 0, 0, 0, 0, 0]);
        log.assert_no_failures();
        assert!(log.ops.lock().unwrap().is_empty());
        list.queries().work.slots().of.clear();
    }

    #[test]
    #[ignore = "requires D3D12 (runs on the WARP adapter)"]
    fn warp_counts_draws_and_a_dispatch() {
        counts_draws_and_a_dispatch(true);
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter"]
    fn the_card_counts_draws_and_a_dispatch() {
        counts_draws_and_a_dispatch(false);
    }

    /// Draws and a dispatch on WARP or the default adapter, each in a
    /// statistics query and between two timestamps, and a dispatch timed on
    /// a compute queue: the counts that come back are each draw's pixels and
    /// vertices and the dispatch's threads, and a span for each; a list that
    /// never ran lands nothing.
    fn counts_draws_and_a_dispatch(warp: bool) {
        use windows::Win32::Graphics::Direct3D::{D3D_FEATURE_LEVEL_11_0, D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
        use windows::core::{Interface, s};

        const SIZE: (u32, u32) = (64, 32);
        const SOURCE: &str = "
            float4 corner(uint id : SV_VertexID) : SV_Position { return float4(float(id & 1) * 4 - 1, float(id >> 1) * 4 - 1, 0, 1); }
            float4 white() : SV_Target { return 1; }
            RWByteAddressBuffer output : register(u0);
            [numthreads(8, 4, 1)] void store(uint3 id : SV_GroupThreadID) { output.Store(4 * (id.x + 8 * id.y), 1); }
        ";
        let bytecode = |code: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() };
        let [vs, ps, cs] = [(s!("corner"), s!("vs_5_0")), (s!("white"), s!("ps_5_0")), (s!("store"), s!("cs_5_0"))]
            .map(|(entry, target)| crate::host::compile(SOURCE, entry, target).expect("compiled"));
        // SAFETY: plain creations on a device of the test's own; everything
        // the list names lives until its fence is reached.
        unsafe {
            let factory = CreateDXGIFactory1::<IDXGIFactory4>().expect("factory");
            let adapter = warp.then(|| factory.EnumWarpAdapter::<windows::core::IUnknown>().expect("WARP"));
            let mut device: Option<ID3D12Device> = None;
            D3D12CreateDevice(adapter.as_ref(), D3D_FEATURE_LEVEL_11_0, &mut device).expect("a device");
            let device = device.expect("device");
            let on = factory.EnumAdapterByLuid::<IDXGIAdapter>(device.GetAdapterLuid()).and_then(|a| a.GetDesc());
            eprintln!("on {}", String::from_utf16_lossy(&on.expect("the adapter").Description).trim_end_matches('\0'));
            let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let [queue, compute]: [ID3D12CommandQueue; 2] = [kind, D3D12_COMMAND_LIST_TYPE_COMPUTE]
                .map(|kind| device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() }).expect("queue"));
            let [frequency, compute_frequency] = [&queue, &compute].map(|q| q.GetTimestampFrequency().expect("a frequency"));
            eprintln!("timestamps: {frequency} Hz on the graphics queue, {compute_frequency} Hz on the compute queue");
            let allocators: [ID3D12CommandAllocator; 2] = [(); 2].map(|()| device.CreateCommandAllocator(kind).expect("allocator"));
            let [list, never_run]: [ID3D12GraphicsCommandList; 2] =
                [0, 1].map(|i| device.CreateCommandList(0, kind, &allocators[i], None).expect("list"));

            let resource = |desc: D3D12_RESOURCE_DESC, state| {
                let mut made: Option<ID3D12Resource> = None;
                let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
                device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made).expect("resource");
                made.expect("resource")
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(SIZE.0),
                Height: SIZE.1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let target = resource(desc, D3D12_RESOURCE_STATE_RENDER_TARGET);
            let output = resource(
                D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: 4 * 8 * 4,
                    Height: 1,
                    Format: Default::default(),
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    ..desc
                },
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            );
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                .expect("view heap");
            let view = views.GetCPUDescriptorHandleForHeapStart();
            device.CreateRenderTargetView(&target, None, view);

            let draw_root = crate::host::root_signature_from_params(&device, &[]).expect("root");
            let mut g = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(draw_root.clone())),
                VS: bytecode(&vs),
                PS: bytecode(&ps),
                SampleMask: u32::MAX,
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            g.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
            g.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
            g.BlendState.RenderTarget[0].RenderTargetWriteMask = 15;
            g.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
            let draw: ID3D12PipelineState = device.CreateGraphicsPipelineState(&g).expect("graphics pipeline");
            drop(std::mem::ManuallyDrop::into_inner(g.pRootSignature));
            let dispatch_root = crate::host::root_signature_from_params(
                &device,
                &[crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0)],
            )
            .expect("root");
            let c = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::ManuallyDrop::new(Some(dispatch_root.clone())),
                CS: bytecode(&cs),
                ..Default::default()
            };
            let dispatch: ID3D12PipelineState = device.CreateComputePipelineState(&c).expect("compute pipeline");
            drop(std::mem::ManuallyDrop::into_inner(c.pRootSignature));

            let drawn: &'static Entry = Box::leak(Box::new(Entry::new("vs ps".into(), false, 0)));
            let dispatched: &'static Entry = Box::leak(Box::new(Entry::new("cs".into(), true, 32)));
            let mut slots = Slots::default();
            list.OMSetRenderTargets(1, Some(&view), false, None);
            list.RSSetViewports(&[D3D12_VIEWPORT { Width: SIZE.0 as f32, Height: SIZE.1 as f32, MaxDepth: 1.0, ..Default::default() }]);
            list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: SIZE.0 as i32, bottom: SIZE.1 as i32 }]);
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.SetGraphicsRootSignature(&draw_root);
            list.SetPipelineState(&draw);
            // The same draw twice, each in its own query, and one outside any.
            for _ in 0..2 {
                let stamp = slots.stamp(&device, &list, frequency, drawn).expect("a pair");
                let slot = slots.begin(&device, &list, drawn).expect("a slot");
                list.DrawInstanced(3, 1, 0, 0);
                slots.end(&list, slot);
                slots.stamp_end(&list, stamp);
            }
            list.DrawInstanced(3, 1, 0, 0);
            list.SetComputeRootSignature(&dispatch_root);
            list.SetPipelineState(&dispatch);
            list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
            let stamp = slots.stamp(&device, &list, frequency, dispatched).expect("a pair");
            let slot = slots.begin(&device, &list, dispatched).expect("a slot");
            list.Dispatch(3, 2, 1);
            slots.end(&list, slot);
            slots.stamp_end(&list, stamp);
            assert_eq!((slot, stamp), (2, 4));
            slots.close(&list);
            list.Close().expect("closed");

            // A list that is recorded and closed, and never runs.
            let mut idle = Slots::default();
            never_run.SetComputeRootSignature(&dispatch_root);
            never_run.SetPipelineState(&dispatch);
            never_run.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
            let stamp = idle.stamp(&device, &never_run, frequency, dispatched).expect("a pair");
            let slot = idle.begin(&device, &never_run, dispatched).expect("a slot");
            never_run.Dispatch(1, 1, 1);
            idle.end(&never_run, slot);
            idle.stamp_end(&never_run, stamp);
            idle.close(&never_run);
            never_run.Close().expect("closed");

            // A dispatch timed on a compute list, on the compute queue.
            let compute_allocator: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE).expect("allocator");
            let compute_list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, &compute_allocator, None).expect("list");
            let mut on_compute = Slots::default();
            let beside: &'static Entry = Box::leak(Box::new(Entry::new("cs".into(), true, 32)));
            compute_list.SetComputeRootSignature(&dispatch_root);
            compute_list.SetPipelineState(&dispatch);
            compute_list.SetComputeRootUnorderedAccessView(0, output.GetGPUVirtualAddress());
            let stamp = on_compute.stamp(&device, &compute_list, compute_frequency, beside).expect("a pair");
            compute_list.Dispatch(64, 64, 1);
            on_compute.stamp_end(&compute_list, stamp);
            on_compute.close(&compute_list);
            compute_list.Close().expect("closed");

            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
            for (value, (queue, list)) in [(&queue, &list), (&compute, &compute_list)].into_iter().enumerate() {
                let value = value as u64 + 1;
                queue.Wait(&fence, value - 1).expect("ordered");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("a command list"))]);
                queue.Signal(&fence, value).expect("signalled");
            }
            let event = CreateEventW(None, false, false, None).expect("event");
            fence.SetEventOnCompletion(2, event).expect("waits");
            assert_eq!(WaitForSingleObject(event, 30_000), windows::Win32::Foundation::WAIT_OBJECT_0, "the lists ran");
            device.GetDeviceRemovedReason().expect("the device is there");

            // (landed, not reset: the chunks are this device's, not for another recording)
            idle.land();
            assert_eq!(dispatched.take(), [0; N], "a list that never ran counts nothing");
            slots.land();
            let pixels = u64::from(SIZE.0 * SIZE.1);
            let [_, _, _, sampled, ps, vs, cs, timed, ns] = drawn.take();
            eprintln!("2 draws of a triangle over {}x{}: {ps} pixel and {vs} vertex invocations, {ns} ns", SIZE.0, SIZE.1);
            assert_eq!((sampled, vs, cs, timed), (2, 6, 0, 2));
            assert!(ns < 1_000_000_000, "{ns} ns for 2 draws");
            // (an RX 7900 XTX counts the target's pixels, 2048 a draw; WARP's rasterizer 2176)
            assert!((2 * pixels..=2 * pixels * 9 / 8).contains(&ps), "{ps} pixel invocations for 2 draws over {pixels} pixels");
            let [_, _, _, sampled, ps, vs, cs, timed, ns] = dispatched.take();
            eprintln!("a dispatch of 3x2x1 groups of 8x4x1 threads: {cs} compute invocations, {ns} ns");
            assert_eq!((sampled, ps, vs, cs, timed), (1, 0, 0, 3 * 2 * 32, 1));
            assert!(ns < 1_000_000_000, "{ns} ns for a dispatch");
            on_compute.land();
            let [.., timed, ns] = beside.take();
            eprintln!("a dispatch of 64x64x1 groups on the compute queue: {ns} ns");
            assert_eq!(timed, 1, "the compute queue timed its dispatch");
            assert!((1..1_000_000_000).contains(&ns), "{ns} ns for a dispatch of 4096 groups");
        }
    }
}
