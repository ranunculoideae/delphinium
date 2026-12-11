use crate::{
    hip::{self, Buffer, Kind, Result, Stream, MIB},
    percentile,
};
use std::time::{Duration, Instant};

const BURSTS: usize = 4;
const PERIOD: Duration = Duration::from_millis(33);
const WARM: usize = 6;
#[derive(Clone, Copy)]
struct Shape {
    name: &'static str,
    width: usize,
    rows: usize,
    pitch: usize,
    overwrite: bool,
}
impl Shape {
    fn useful(self) -> usize {
        self.width * self.rows * if self.overwrite { 1 } else { BURSTS }
    }
    fn offset(self, i: usize) -> usize {
        if self.overwrite {
            0
        } else {
            i * self.rows * self.pitch
        }
    }
    fn merged(self) -> (usize, usize, usize) {
        if self.rows == 1 {
            (self.useful(), 1, self.useful())
        } else {
            (self.width, self.useful() / self.width, self.pitch)
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    PageableEager,
    RegisteredEager,
    Batch20,
    Batch25,
    Rolling,
    Slab25,
    Budget,
    Mapped,
    Scatter25,
    ScatterBudget,
    Tiled25,
    TiledBudget,
}
impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::PageableEager => "pageable_eager",
            Self::RegisteredEager => "registered_eager",
            Self::Batch20 => "registered_batch20",
            Self::Batch25 => "registered_batch25",
            Self::Rolling => "registered_rolling",
            Self::Slab25 => "pinned_slab25",
            Self::Budget => "budgeted_registered",
            Self::Mapped => "mapped_producer",
            Self::Scatter25 => "scatter_batch25",
            Self::ScatterBudget => "scatter_budget",
            Self::Tiled25 => "tiled_batch25",
            Self::TiledBudget => "tiled_budget",
        }
    }
    fn eager(self) -> bool {
        matches!(self, Self::PageableEager | Self::RegisteredEager)
    }
}

fn until(deadline: Instant) {
    // Sleep for the bulk of the delay; the short final spin avoids a whole timer tick.
    const MARGIN: Duration = Duration::from_micros(300);
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining > MARGIN {
        std::thread::sleep(remaining - MARGIN);
    }
    while Instant::now() < deadline {
        std::hint::spin_loop();
    }
}

fn rectangle(
    s: &Stream,
    dst: (&Buffer, usize, usize),
    src: (&Buffer, usize, usize),
    width: usize,
    rows: usize,
) -> Result<()> {
    if rows == 1 || (dst.2 == width && src.2 == width) {
        s.copy(dst.0, dst.1, src.0, src.1, width * rows)
    } else {
        s.rows(dst, src, width, rows)
    }
}

struct Fixture {
    publisher: Option<hip::Publisher>,
    pattern: Buffer,
    source: Buffer,
    target: Buffer,
    slab: Buffer,
    stream: Stream,
}
impl Fixture {
    fn new(optimized: bool) -> Result<Self> {
        let mut pattern = Buffer::new(Kind::Pinned, 96 * MIB)?;
        hip::fill(pattern.host_mut());
        let source = Buffer::new(Kind::Device, pattern.len)?;
        let target = Buffer::new(Kind::Device, 64 * MIB)?;
        let slab = Buffer::new(Kind::Pinned, 8 * MIB)?;
        let stream = Stream::new()?;
        stream.copy(&source, 0, &pattern, 0, source.len)?;
        stream.wait()?;
        Ok(Self {
            publisher: if optimized {
                Some(hip::Publisher::load()?)
            } else {
                None
            },
            pattern,
            source,
            target,
            slab,
            stream,
        })
    }
    fn src(&self, shape: Shape, frame: usize, burst: usize) -> usize {
        ((frame * 8191 + burst * 1973) % ((self.source.len - shape.width * shape.rows) / 4096))
            * 4096
    }
    fn produce(&self, w: Shape, f: usize, b: usize) -> Result<()> {
        rectangle(
            &self.stream,
            (&self.target, w.offset(b), w.pitch),
            (&self.source, self.src(w, f, b), w.width),
            w.width,
            w.rows,
        )
    }
    fn direct(
        &self,
        host: &Buffer,
        off: usize,
        width: usize,
        rows: usize,
        pitch: usize,
    ) -> Result<()> {
        rectangle(
            &self.stream,
            (host, off, pitch),
            (&self.target, off, pitch),
            width,
            rows,
        )
    }
    fn staged(&self, host: &mut Buffer, w: Shape) -> Result<(f64, usize)> {
        let (width, rows, pitch) = w.merged();
        let mut land_ms = 0.0;
        let mut calls = 0;
        if rows == 1 {
            for off in (0..width).step_by(self.slab.len) {
                let n = self.slab.len.min(width - off);
                self.stream.copy(&self.slab, 0, &self.target, off, n)?;
                self.stream.wait()?;
                let t = Instant::now();
                host.host_mut()[off..off + n].copy_from_slice(&self.slab.host()[..n]);
                land_ms += hip::ms(t);
                calls += 1;
            }
        } else {
            assert!(rows * width <= self.slab.len);
            rectangle(
                &self.stream,
                (&self.slab, 0, width),
                (&self.target, 0, pitch),
                width,
                rows,
            )?;
            self.stream.wait()?;
            let t = Instant::now();
            for r in 0..rows {
                host.host_mut()[r * pitch..r * pitch + width]
                    .copy_from_slice(&self.slab.host()[r * width..(r + 1) * width]);
            }
            land_ms += hip::ms(t);
            calls = 1;
        }
        Ok((land_ms, calls))
    }
    fn verify(&self, host: &Buffer, w: Shape, f: usize, full: bool) -> Result<()> {
        for b in (if w.overwrite { BURSTS - 1 } else { 0 })..BURSTS {
            for r in 0..w.rows {
                let off = w.offset(b) + r * w.pitch;
                let src = self.src(w, f, b) + r * w.width;
                let a = &host.host()[off..off + w.width];
                let expected = &self.pattern.host()[src..src + w.width];
                if if full {
                    a != expected
                } else {
                    a[..8] != expected[..8] || a[a.len() - 8..] != expected[a.len() - 8..]
                } {
                    return Err(format!("frame {f} burst {b} row {r}: stale output"));
                }
            }
        }
        Ok(())
    }
}

fn sample(fix: &Fixture, policy: Policy, w: Shape, n: usize) -> Result<()> {
    sample_with_copy(fix, policy, w, n, None)
}

fn sample_with_copy(
    fix: &Fixture,
    policy: Policy,
    w: Shape,
    n: usize,
    kernels: Option<&hip::scatter_gpu::Indexed>,
) -> Result<()> {
    let kind = if matches!(policy, Policy::PageableEager | Policy::Slab25) {
        Kind::WriteWatch
    } else {
        Kind::RegisteredWatch
    };
    let mut host = Buffer::new(kind, 64 * MIB)?;
    let ids = if kernels.is_some() && w.pitch != w.width {
        let mut table = Buffer::new(Kind::Registered, w.rows * BURSTS * 4)?;
        for (r, word) in table
            .host_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            word.copy_from_slice(&((r * w.pitch / w.width) as u32).to_ne_bytes());
        }
        table.alias()?;
        Some(table)
    } else {
        None
    };
    let copy = |host: &Buffer, offset: usize, width: usize, rows: usize, pitch: usize| {
        if let Some(k) = kernels {
            if matches!(policy, Policy::Tiled25 | Policy::TiledBudget) {
                let list = ids.as_ref().map(|table| (table, offset / pitch));
                let base = if list.is_some() { 0 } else { offset };
                return k.tuned(
                    &fix.stream,
                    (host, base),
                    (&fix.target, base),
                    list,
                    (width, pitch, rows),
                );
            }
            if width == pitch {
                k.tuned(
                    &fix.stream,
                    (host, offset),
                    (&fix.target, offset),
                    None,
                    (width, pitch, rows),
                )
            } else {
                k.copy(
                    &fix.stream,
                    host,
                    &fix.target,
                    (
                        ids.as_ref().expect("pitched frame page list"),
                        offset / pitch,
                    ),
                    width,
                    rows,
                )
            }
        } else {
            fix.direct(host, offset, width, rows, pitch)
        }
    };
    host.reset_watch()?;
    let mut origin = Instant::now();
    let mut slot = 0u32;
    let mut skipped = 0usize;
    let mut misses = 0usize;
    let mut ready = vec![];
    let mut flush = vec![];
    let mut starts = vec![];
    let mut transferred = 0usize;
    let mut lands = 0.;
    let mut calls = 0usize;
    let mut last_ready = origin;
    for f in 0..n + WARM {
        if f == WARM {
            origin = Instant::now();
            slot = 0;
            skipped = 0;
        }
        let mut frame = origin + PERIOD * slot;
        while Instant::now() >= frame + PERIOD {
            slot += 1;
            skipped += 1;
            frame += PERIOD;
        }
        let mut copied = 0usize;
        let mut issued = 0usize;
        let mut cpu_ms = 0.0;
        let mut flush_start = frame;
        let mut pending_first = 0;
        for b in 0..BURSTS {
            until(frame + Duration::from_millis(b as u64 * 6));
            if policy == Policy::Mapped {
                fix.publisher.as_ref().expect("publish kernel").write(
                    &fix.stream,
                    (&fix.source, fix.src(w, f, b)),
                    (&fix.target, w.offset(b)),
                    &host.alias()?,
                    (w.width, w.pitch, w.rows),
                )?;
                copied += w.rows * w.width;
            } else {
                fix.produce(w, f, b)?;
            }
            if b == BURSTS - 1 {
                flush_start = Instant::now();
            }
            if policy.eager() || policy == Policy::Rolling {
                fix.direct(&host, w.offset(b), w.width, w.rows, w.pitch)?;
                copied += w.width * w.rows;
                issued += 1;
                if policy.eager() {
                    fix.stream.wait()?;
                }
            }
            if matches!(
                policy,
                Policy::Budget | Policy::ScatterBudget | Policy::TiledBudget
            ) {
                let bursts = if w.overwrite {
                    1
                } else {
                    b - pending_first + 1
                };
                let total = bursts * w.rows * w.width;
                if total >= 16 * MIB || b == BURSTS - 1 {
                    if b == BURSTS - 1 && total < 16 * MIB {
                        // Reserve 7 ms scheduling headroom plus transfer time at 3 GB/s.
                        let cutoff = (0.033 - 0.007 - total as f64 / 3e9).clamp(0., 0.025);
                        until(frame + Duration::from_secs_f64(cutoff));
                        flush_start = Instant::now();
                    }
                    copy(
                        &host,
                        w.offset(pending_first),
                        w.width,
                        w.rows * bursts,
                        w.pitch,
                    )?;
                    copied += total;
                    issued += 1;
                    pending_first = b + 1;
                }
            }
        }
        if matches!(
            policy,
            Policy::Batch20
                | Policy::Batch25
                | Policy::Slab25
                | Policy::Scatter25
                | Policy::Tiled25
        ) {
            let cutoff = if policy == Policy::Batch20 { 20 } else { 25 };
            until(frame + Duration::from_millis(cutoff));
            flush_start = Instant::now();
            if policy == Policy::Slab25 {
                (cpu_ms, issued) = fix.staged(&mut host, w)?;
            } else {
                let (width, rows, pitch) = w.merged();
                copy(&host, 0, width, rows, pitch)?;
                issued = 1;
            }
            copied = w.useful();
        }
        fix.stream.wait()?;
        host.reset_watch()?;
        last_ready = Instant::now();
        if f >= WARM {
            let end = (last_ready - frame).as_secs_f64() * 1000.;
            ready.push(end);
            starts.push((flush_start - frame).as_secs_f64() * 1000.);
            flush.push((last_ready - flush_start).as_secs_f64() * 1000.);
            misses += usize::from(last_ready > frame + PERIOD);
            transferred += copied;
            lands += cpu_ms;
            calls += issued;
        }
        // Lightweight sentinels between ticks. Verify every output byte after the last frame.
        fix.verify(&host, w, f, f + 1 == n + WARM)?;
        slot += 1;
    }
    if policy == Policy::Mapped {
        // Independently check the GPU-local result as well as the host alias.
        let back = Buffer::new(Kind::Pinned, host.len)?;
        fix.stream.copy(&back, 0, &fix.target, 0, host.len)?;
        fix.stream.wait()?;
        fix.verify(&back, w, n + WARM - 1, true)?;
    }
    let wall = (last_ready - origin).max(PERIOD * slot).as_secs_f64();
    let cadence_mib_s = w.useful() as f64 * n as f64 / MIB as f64 / wall;
    println!(
        "{},{},{n},{},{:.0},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3},{misses},{skipped},{:.2},{:.3},{:.2}",
        w.name,
        policy.name(),
        w.useful(),
        transferred as f64 / n as f64,
        calls as f64 / n as f64,
        percentile(&starts, 95),
        percentile(&flush, 50),
        percentile(&flush, 95),
        percentile(&ready, 50),
        percentile(&ready, 95),
        cadence_mib_s,
        lands / n as f64,
        cadence_mib_s * (n - misses) as f64 / n as f64
    );
    Ok(())
}

const HEADER:&str="workload,policy,frames,useful_bytes,mean_d2h_bytes,mean_d2h_calls,p95_flush_start_ms,p50_flush_ms,p95_flush_ms,p50_ready_ms,p95_ready_ms,late_frames,skipped_slots,cadence_useful_MiB_s,mean_cpu_scatter_ms,on_time_useful_MiB_s";

pub fn scatter_clock(n: usize) -> Result<()> {
    let fix = Fixture::new(false)?;
    let kernels = hip::scatter_gpu::Indexed::load()?;
    println!("{HEADER}");
    let policies = [
        Policy::TiledBudget,
        Policy::Budget,
        Policy::ScatterBudget,
        Policy::Tiled25,
        Policy::Scatter25,
        Policy::Batch25,
    ];
    for (i, w) in [
        Shape {
            name: "4KiB_in_16KiB",
            width: 4096,
            rows: 256,
            pitch: 16384,
            overwrite: false,
        },
        Shape {
            name: "64KiB_in_256KiB",
            width: 65536,
            rows: 32,
            pitch: 262144,
            overwrite: false,
        },
        Shape {
            name: "hot_8MiB",
            width: 8 * MIB,
            rows: 1,
            pitch: 8 * MIB,
            overwrite: true,
        },
        Shape {
            name: "dense_64MiB",
            width: 16 * MIB,
            rows: 1,
            pitch: 16 * MIB,
            overwrite: false,
        },
    ]
    .into_iter()
    .enumerate()
    {
        for j in 0..policies.len() {
            let policy = policies[(i + j) % policies.len()];
            let custom = matches!(
                policy,
                Policy::Scatter25 | Policy::ScatterBudget | Policy::Tiled25 | Policy::TiledBudget
            );
            sample_with_copy(&fix, policy, w, n, custom.then_some(&kernels))?;
        }
        eprintln!("verified clock {}", w.name);
    }
    Ok(())
}

pub fn run(n: usize, optimized: bool) -> Result<()> {
    let fix = Fixture::new(optimized)?;
    let shapes = [
        Shape {
            name: "sparse_hot",
            width: 1024,
            rows: 64,
            pitch: 65536,
            overwrite: true,
        },
        Shape {
            name: "sparse_disjoint",
            width: 1024,
            rows: 64,
            pitch: 65536,
            overwrite: false,
        },
        Shape {
            name: "hot_8MiB",
            width: 8 * MIB,
            rows: 1,
            pitch: 8 * MIB,
            overwrite: true,
        },
        Shape {
            name: "dense_8MiB",
            width: 2 * MIB,
            rows: 1,
            pitch: 2 * MIB,
            overwrite: false,
        },
        Shape {
            name: "dense_32MiB",
            width: 8 * MIB,
            rows: 1,
            pitch: 8 * MIB,
            overwrite: false,
        },
        Shape {
            name: "dense_64MiB",
            width: 16 * MIB,
            rows: 1,
            pitch: 16 * MIB,
            overwrite: false,
        },
    ];
    let policies: &[Policy] = if optimized {
        &[
            Policy::Batch25,
            Policy::Rolling,
            Policy::Budget,
            Policy::Mapped,
            Policy::RegisteredEager,
        ]
    } else {
        &[
            Policy::PageableEager,
            Policy::RegisteredEager,
            Policy::Batch25,
            Policy::Batch20,
            Policy::Rolling,
            Policy::Slab25,
        ]
    };
    println!("{HEADER}");
    for (i, w) in shapes.into_iter().enumerate() {
        for j in 0..policies.len() {
            sample(&fix, policies[(i + j) % policies.len()], w, n)?;
        }
        eprintln!("verified {}", w.name);
    }
    Ok(())
}
