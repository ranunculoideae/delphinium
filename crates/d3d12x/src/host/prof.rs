//! Lightweight opt-in submission/wait profiler (`DELPHINIUM_PROFILE=1`): prints a
//! per-phase ms/frame and GPU-wait breakdown alongside each 5-second frame line.
//! Only in builds with the `profile` feature: in others [`on`] is false as
//! compiled, and nothing of it is left.
//! `DELPHINIUM_PROFILE=timings` retains GPU timestamps and omits per-draw
//! pipeline statistics queries, which can distort timings under vkd3d.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

pub(crate) const LOCK: usize = 0;
pub(crate) const SETTLE: usize = 1;
pub(crate) const SWEEP: usize = 2;
pub(crate) const ASK_ONCE: usize = 3;
pub(crate) const DEFERRED: usize = 4;
pub(crate) const SNAPSHOTS: usize = 5;
pub(crate) const TEX_SEND: usize = 6;
pub(crate) const OPEN_USES: usize = 7;
pub(crate) const BUF_UPLOADS: usize = 8;
pub(crate) const CARD_BEFORE: usize = 9;
pub(crate) const TOUCH_ORDER: usize = 10;
pub(crate) const SEND: usize = 11;
pub(crate) const BUF_OWNED: usize = 12;
pub(crate) const BUF_HEAP: usize = 13;
pub(crate) const BUF_COPY_PLAN: usize = 14;
pub(crate) const BUF_COPY_REC: usize = 15;
pub(crate) const DRAW_BIND: usize = 16;
pub(crate) const DRAW_INPUT: usize = 17;
pub(crate) const HEAPFEED: usize = 18;
pub(crate) const FENCE_WAIT: usize = 19;
pub(crate) const FRAME_WAIT: usize = 20;
pub(crate) const BIND_TABLES: usize = 21;
pub(crate) const BIND_PSO: usize = 22;
pub(crate) const BIND_USER: usize = 23;
pub(crate) const BIND_ROOTS: usize = 24;
const PHASES: usize = 25;

pub(crate) const TBL_BUILT: usize = 0;
pub(crate) const TBL_STOOD: usize = 1;
pub(crate) const TBL_RETAKEN: usize = 2;
pub(crate) const TBL_QUICK: usize = 3;
pub(crate) const TBL_STAGED: usize = 4;
pub(crate) const TBL_BYTES: usize = 5;
pub(crate) const TBL_CONST: usize = 6;
pub(crate) const TBL_DIRECT: usize = 7;
pub(crate) const TBL_MADE: usize = 8;
pub(crate) const TBL_CONST_AT: usize = 9;
const TBL_COUNTERS: usize = 10;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Off,
    Cpu,
    Timings,
    Full,
}

fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    let trimmed = value.and_then(|s| s.to_str()).map(str::trim);
    if trimmed.is_some_and(|s| s.eq_ignore_ascii_case("cpu")) {
        Mode::Cpu
    } else if trimmed.is_some_and(|s| s.eq_ignore_ascii_case("timings")) {
        Mode::Timings
    } else if crate::switch::value_on("DELPHINIUM_PROFILE", value) {
        Mode::Full
    } else {
        Mode::Off
    }
}

#[inline]
fn mode() -> Mode {
    if !cfg!(feature = "profile") {
        return Mode::Off;
    }
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| parse_mode(std::env::var_os("DELPHINIUM_PROFILE").as_deref()))
}

#[test]
fn timing_mode_preserves_profile_switch_words() {
    assert_eq!(parse_mode(None), Mode::Off);
    for (word, expected) in [
        ("0 ", Mode::Off),
        ("on", Mode::Full),
        ("1", Mode::Full),
        (" Timings ", Mode::Timings),
        (" cpu ", Mode::Cpu),
    ] {
        assert_eq!(parse_mode(Some(word.as_ref())), expected);
    }
}
static PHASE_NS: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static PHASE_COUNT: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static TBL_COUNT: [AtomicU64; TBL_COUNTERS] = [const { AtomicU64::new(0) }; TBL_COUNTERS];
static SUBMITS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static COALESCED: AtomicU64 = AtomicU64::new(0);
static COPY_WAIT: AtomicU64 = AtomicU64::new(0);
static XQUEUE_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BUF_COPIES: AtomicU64 = AtomicU64::new(0);
static CARD_CLOCK_SUM: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

#[inline]
pub(crate) fn card_clock_add(us: [u64; 6]) {
    if on() {
        for (dst, v) in CARD_CLOCK_SUM.iter().zip(us) {
            if v != 0 {
                dst.fetch_add(v, Ordering::Relaxed);
            }
        }
    }
}

#[inline]
pub(crate) fn on() -> bool {
    mode() != Mode::Off
}

#[inline]
pub(crate) fn gpu_timings() -> bool {
    matches!(mode(), Mode::Timings | Mode::Full)
}

#[inline]
pub(crate) fn pipeline_statistics() -> bool {
    mode() == Mode::Full
}

#[inline]
pub(crate) fn now() -> Option<Instant> {
    on().then(Instant::now)
}

#[inline]
pub(crate) fn mark(slot: usize, since: &mut Option<Instant>) {
    if let Some(prev) = since {
        let now = Instant::now();
        PHASE_NS[slot].fetch_add(now.saturating_duration_since(*prev).as_nanos() as u64, Ordering::Relaxed);
        *prev = now;
    }
}

struct TlsProf {
    phase_ns: [std::cell::Cell<u64>; PHASES],
    phase_cnt: [std::cell::Cell<u64>; 5],
    tbl: [std::cell::Cell<u64>; TBL_COUNTERS],
    ops: std::cell::Cell<u32>,
}

impl TlsProf {
    fn flush(&self) {
        for (dst, src) in PHASE_NS.iter().zip(&self.phase_ns) {
            let v = src.replace(0);
            if v != 0 {
                dst.fetch_add(v, Ordering::Relaxed);
            }
        }
        for (dst, src) in PHASE_COUNT.iter().zip(&self.phase_cnt) {
            let v = src.replace(0);
            if v != 0 {
                dst.fetch_add(v, Ordering::Relaxed);
            }
        }
        for (dst, src) in TBL_COUNT.iter().zip(&self.tbl) {
            let v = src.replace(0);
            if v != 0 {
                dst.fetch_add(v, Ordering::Relaxed);
            }
        }
        self.ops.set(0);
    }

    #[inline]
    fn tick(&self) {
        let n = self.ops.get() + 1;
        if n >= 256 {
            self.flush();
        } else {
            self.ops.set(n);
        }
    }
}

thread_local! {
    static TLS: TlsProf = const {
        TlsProf {
            phase_ns: [const { std::cell::Cell::new(0) }; PHASES],
            phase_cnt: [const { std::cell::Cell::new(0) }; 5],
            tbl: [const { std::cell::Cell::new(0) }; TBL_COUNTERS],
            ops: std::cell::Cell::new(0),
        }
    };
}

pub(crate) struct Scope {
    slot: usize,
    since: Option<Instant>,
}

impl Drop for Scope {
    #[inline]
    fn drop(&mut self) {
        if let Some(prev) = self.since {
            let ns = prev.elapsed().as_nanos() as u64;
            let slot = self.slot;
            let _ = TLS.try_with(|t| {
                let c = &t.phase_ns[slot];
                c.set(c.get() + ns);
                t.tick();
            });
        }
    }
}

#[inline]
pub(crate) fn scope(slot: usize) -> Scope {
    let since = now();
    if since.is_some() && (DRAW_BIND..=FRAME_WAIT).contains(&slot) {
        let idx = slot - DRAW_BIND;
        let _ = TLS.try_with(|t| {
            let c = &t.phase_cnt[idx];
            c.set(c.get() + 1);
        });
    }
    Scope { slot, since }
}

#[inline]
pub(crate) fn submitted(queue: usize) {
    if on() && queue < SUBMITS.len() {
        SUBMITS[queue].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn coalesced(n: u64) {
    if n > 0 && on() {
        COALESCED.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn copy_wait() {
    if on() {
        COPY_WAIT.fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn xqueue_wait(why: usize) {
    if on() {
        let idx = why.min(XQUEUE_WHY.len() - 1);
        XQUEUE_WHY[idx].fetch_add(1, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn buf_copies(n: u64) {
    if n > 0 && on() {
        BUF_COPIES.fetch_add(n, Ordering::Relaxed);
    }
}

#[inline]
pub(crate) fn tbl(slot: usize) {
    if on() {
        let _ = TLS.try_with(|t| {
            let c = &t.tbl[slot];
            c.set(c.get() + 1);
            t.tick();
        });
    }
}

pub(crate) fn report(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let ms = |slot: usize| PHASE_NS[slot].swap(0, Ordering::Relaxed) as f64 / 1_000_000.0 / frames;
    let g = SUBMITS[0].swap(0, Ordering::Relaxed) as f64 / frames;
    let c = SUBMITS[1].swap(0, Ordering::Relaxed) as f64 / frames;
    let coal = COALESCED.swap(0, Ordering::Relaxed) as f64 / frames;
    let cw = COPY_WAIT.swap(0, Ordering::Relaxed) as f64 / frames;
    let xq = [0, 1, 2, 3, 4].map(|i| XQUEUE_WHY[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let xq_tot: f64 = xq.iter().sum();
    let buf_copies = BUF_COPIES.swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "profile (ms/frame): submits {:.1}/f (G {:.1}, C {:.1}, coalesced {:.1}) | lock {:.2}, settle {:.2}, sweep {:.2}, ask_once {:.2}, deferred {:.2}, snapshots {:.2}, tex_send {:.2}, open_uses {:.2}, buf_uploads {:.2}, card_before {:.2}, touch_order {:.2}, send {:.2}",
        g + c, g, c, coal,
        ms(LOCK), ms(SETTLE), ms(SWEEP), ms(ASK_ONCE), ms(DEFERRED),
        ms(SNAPSHOTS), ms(TEX_SEND), ms(OPEN_USES), ms(BUF_UPLOADS),
        ms(CARD_BEFORE), ms(TOUCH_ORDER), ms(SEND),
    );
    tracing::info!(
        "profile (buf_uploads): owned {:.2} ms, heap {:.2} ms, copy_plan {:.2} ms, copy_rec {:.2} ms, copies {:.0}/f",
        ms(BUF_OWNED), ms(BUF_HEAP), ms(BUF_COPY_PLAN), ms(BUF_COPY_REC), buf_copies,
    );
    tracing::info!(
        "profile (waits/frame): copy_waits {:.1}, xqueue_waits {:.1} (title {:.1}, shared {:.1}, send {:.1}, untold {:.1}, other {:.1})",
        cw, xq_tot, xq[0], xq[1], xq[2], xq[3], xq[4],
    );
    let cnt = |slot: usize| PHASE_COUNT[slot - DRAW_BIND].swap(0, Ordering::Relaxed) as f64 / frames;
    let tc = |slot: usize| TBL_COUNT[slot].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::info!(
        "profile (recording/waits): draw_bind {:.2} ms ({:.0}/f) [pso {:.2}, tables {:.2}, user {:.2}, roots {:.2}], draw_input {:.2} ms ({:.0}/f), heapfeed {:.2} ms ({:.0}/f), fence_wait {:.2} ms ({:.1}/f), frame_wait {:.2} ms ({:.1}/f)",
        ms(DRAW_BIND), cnt(DRAW_BIND),
        ms(BIND_PSO), ms(BIND_TABLES), ms(BIND_USER), ms(BIND_ROOTS),
        ms(DRAW_INPUT), cnt(DRAW_INPUT),
        ms(HEAPFEED), cnt(HEAPFEED),
        ms(FENCE_WAIT), cnt(FENCE_WAIT),
        ms(FRAME_WAIT), cnt(FRAME_WAIT),
    );
    tracing::info!(
        "profile (tables/f): built {:.0}, stood {:.0}, retaken {:.0} | entries: quick {:.0}, staged {:.0} (made {:.0}), bytes {:.0}, const {:.0} (at {:.0}), direct {:.0}",
        tc(TBL_BUILT), tc(TBL_STOOD), tc(TBL_RETAKEN),
        tc(TBL_QUICK), tc(TBL_STAGED), tc(TBL_MADE), tc(TBL_BYTES), tc(TBL_CONST), tc(TBL_CONST_AT), tc(TBL_DIRECT),
    );
    let [idle, behind, stood, both, graphics, compute] =
        CARD_CLOCK_SUM.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "profile (card_clock): idle {:.2} ms (behind_submit {:.2}, title_idle {:.2}), submit_wait {:.2}, both_queues {:.2}, gfx_wait_cmp {:.2}, cmp_wait_gfx {:.2}",
        idle, behind, (idle - behind).max(0.0), stood, both, graphics, compute,
    );
}
