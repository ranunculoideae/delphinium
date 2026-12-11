use super::{
    backend_error, percentile, Device, Sample, Span, Workload, NAMES, PAGE_BYTES, WORKLOADS,
};
use memmap::hip::{
    self,
    interop::{ImportedBuffer, SharedMirror},
    scatter_gpu::Indexed,
    Buffer, Kind, Stream,
};
use std::{
    ffi::c_void,
    ptr,
    time::{Duration, Instant},
};

type Callback = extern "C" fn(*mut c_void, i32, *const Span, u32, u32) -> i32;
type MetadataCallback = extern "C" fn(*mut c_void, u32, *const Span, u32) -> *const u32;
type WriterCallback = extern "C" fn(*mut c_void, u32, u32, u32, u32, i32) -> i32;
#[path = "mirror_clock.rs"]
mod clock;
#[path = "mirror_stress.rs"]
mod stress;
extern "C" {
    fn dp_frame_sleep(micros: u32);
    fn dp_frame_thread_begin() -> *mut c_void;
    fn dp_frame_thread_end(registration: *mut c_void);
    fn dp_wait_first_tile(tile: *mut Span, capture: i32) -> i32;
    fn dp_queue_profile(out: *mut f64);
    fn dp_shared_pointers(handle: *mut *mut c_void, host: *mut *mut c_void, luid: *mut u64) -> i32;
    fn dp_shared_mask(handle: *mut *mut c_void, size: *mut u32) -> i32;
    fn dp_initial_words() -> *const u32;
    fn dp_configure_transfer(
        callback: Option<Callback>,
        metadata: Option<MetadataCallback>,
        writer: Option<WriterCallback>,
        context: *mut c_void,
        edits: u32,
        defer: i32,
        routes: u32,
    ) -> i32;
    fn dp_verify_batch(verify_via_d3d: i32) -> i32;
}

#[derive(Clone, Copy, PartialEq)]
enum Path {
    Staging,
    Native,
    Adaptive,
    Hybrid,
    Direct,
    Bitmap,
    Publish,
    Queue,
}
impl Path {
    fn name(self) -> &'static str {
        match self {
            Self::Staging => "d3d_staging",
            Self::Native => "hip_ranges",
            Self::Adaptive => "hip_adaptive",
            Self::Hybrid => "hybrid",
            Self::Direct => "no_d3d_staging",
            Self::Bitmap => "gpu_bitmap_copy",
            Self::Publish => "hip_writer_publish",
            Self::Queue => "d3d12_store_packets",
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Counts {
    native: usize,
    tiled: usize,
    bytes: usize,
    flushes: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Flush {
    Immediate,
    AtConsumer,
    SizeAware,
    GpuUnion,
    GpuAdaptive,
    Producer,
}

struct Transport<'a> {
    stream: Stream,
    mirror: SharedMirror,
    direct: Option<DirectReadback>,
    ids: Buffer,
    kernel: &'a Indexed,
    policy: Path,
    profiling: bool,
    stats: [Counts; 2],
    record_count: usize,
    publish_mask: Vec<u32>,
    flush: Flush,
    at_consumer: bool,
    pending: Vec<Span>,
    error: Option<String>,
}
struct DirectReadback {
    mask: ImportedBuffer,
    // Reused for packed mask words and for untimed, chunked oracle checks.
    scratch: Buffer,
}
impl DirectReadback {
    fn open() -> hip::Result<Self> {
        let mut handle = ptr::null_mut();
        let mut size = 0;
        if unsafe { dp_shared_mask(&mut handle, &mut size) } == 0 {
            return Err(backend_error());
        }
        Ok(Self {
            mask: unsafe { ImportedBuffer::open(handle, size as usize) }?,
            scratch: Buffer::new(Kind::Pinned, (size as usize).max(1 << 20))?,
        })
    }
}

impl Transport<'_> {
    fn transfer(&mut self, upload: bool, ranges: &[Span], unit: usize) -> hip::Result<()> {
        if !upload && matches!(self.policy, Path::Publish | Path::Queue) {
            return Ok(());
        }
        if !upload && self.policy == Path::Bitmap {
            // The GPU already landed the payload while returning its bitmap.
            self.stats[1].bytes += ranges.iter().map(|r| (r.hi - r.lo) as usize).sum::<usize>();
            return Ok(());
        }
        if upload
            || matches!(
                self.flush,
                Flush::Immediate | Flush::GpuUnion | Flush::GpuAdaptive
            )
        {
            return self.issue(upload, ranges, unit);
        }
        self.pending.extend_from_slice(ranges);
        self.pending.sort_unstable_by_key(|r| r.lo);
        self.pending.dedup_by(|next, prev| {
            if next.lo <= prev.hi {
                prev.hi = prev.hi.max(next.hi);
                true
            } else {
                false
            }
        });
        let bytes: u32 = self.pending.iter().map(|r| r.hi - r.lo).sum();
        if !self.at_consumer && (self.flush == Flush::AtConsumer || bytes < 16 << 20) {
            return Ok(());
        }
        let mut pending = std::mem::take(&mut self.pending);
        let result = self.issue(false, &pending, unit);
        pending.clear();
        self.pending = pending;
        result
    }
    fn issue(&mut self, upload: bool, ranges: &[Span], unit: usize) -> hip::Result<()> {
        if ranges.is_empty() {
            return Ok(());
        }
        // A single contiguous DMA can carry an entire dense frame. Indexed
        // dispatch amortizes submission when discovery returns many short runs.
        let tile = (self.policy == Path::Publish && upload)
            || matches!(
                self.policy,
                Path::Adaptive | Path::Hybrid | Path::Direct | Path::Bitmap
            ) && ranges
                .iter()
                .filter(|r| r.hi - r.lo < 1 << 20)
                .take(16)
                .count()
                == 16;
        let mut indices = 0;
        let counts = &mut self.stats[usize::from(!upload)];
        let (src, dst) = if upload {
            (self.mirror.host(), &self.mirror.gpu.buffer)
        } else {
            (&self.mirror.gpu.buffer, self.mirror.host())
        };
        for r in ranges {
            let lo = r.lo as usize;
            let hi = r.hi as usize;
            if lo >= hi || hi > src.len || !lo.is_multiple_of(unit) || !hi.is_multiple_of(unit) {
                return Err("invalid discovered copy range".into());
            }
            counts.bytes += hi - lo;
            if tile && hi - lo < 1 << 20 {
                let ids = self.ids.host_mut().as_chunks_mut::<4>().0;
                for page in lo / unit..hi / unit {
                    ids[indices] = (page as u32).to_ne_bytes();
                    indices += 1;
                }
            } else {
                self.stream.copy(dst, lo, src, lo, hi - lo)?;
                counts.native += 1;
            }
        }
        if indices != 0 {
            self.kernel.tuned(
                &self.stream,
                (dst, 0),
                (src, 0),
                Some((&self.ids, 0)),
                (unit, unit, indices),
            )?;
            counts.tiled += 1;
        }
        // H2D hands the buffer to the D3D writer; D2H hands the mirror to the CPU.
        if self.policy != Path::Publish {
            self.stream.wait()?;
        }
        counts.flushes += 1;
        Ok(())
    }
}
extern "C" fn publish(
    context: *mut c_void,
    count: u32,
    stride: u32,
    width: u32,
    seed: u32,
    first: i32,
) -> i32 {
    let t = unsafe { &mut *context.cast::<Transport<'_>>() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> hip::Result<()> {
        let d = t.direct.as_ref().ok_or("missing producer record buffer")?;
        if first != 0 {
            t.record_count = 0;
        }
        let local = &t.mirror.gpu.buffer;
        let host = t.mirror.host();
        let dense = width == 16384 && stride == 1;
        t.kernel.mirror_writer(
            &t.stream,
            (local, (!dense).then_some(host)),
            (&d.scratch, t.record_count),
            [count, stride, width, seed],
        )?;
        if dense {
            let bytes = count as usize * 65536;
            let offset = if bytes == local.len {
                0
            } else {
                (seed as usize % (local.len / 65536)) * 65536
            };
            let first = bytes.min(local.len - offset);
            t.stream.copy(host, offset, local, offset, first)?;
            t.stats[1].native += 1;
            if first < bytes {
                t.stream.copy(host, 0, local, 0, bytes - first)?;
                t.stats[1].native += 1;
            }
        }
        t.record_count += count as usize;
        t.stream.poll()?;
        t.stats[1].bytes += count as usize * width as usize * 4;
        Ok(())
    }))
    .unwrap_or_else(|_| Err("panic in HIP producer".into()));
    match result {
        Ok(()) => 1,
        Err(e) => {
            let _ = t.stream.wait();
            t.error = Some(e);
            0
        }
    }
}
extern "C" fn read_mask(
    context: *mut c_void,
    _detector: u32,
    ptr: *const Span,
    count: u32,
) -> *const u32 {
    let t = unsafe { &mut *context.cast::<Transport<'_>>() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(
        || -> hip::Result<*const u32> {
            let d = t.direct.as_ref().ok_or("missing direct mask")?;
            if t.policy == Path::Publish {
                t.stream.wait()?;
                t.stats[1].flushes += 1;
                t.publish_mask.fill(0);
                for bytes in d.scratch.host()[..t.record_count * 4].as_chunks::<4>().0 {
                    let record = u32::from_ne_bytes(*bytes);
                    let page = (record >> 16) as usize;
                    let word = t
                        .publish_mask
                        .get_mut(page / 2)
                        .ok_or("invalid producer record")?;
                    *word |= (record & 65535) << ((page & 1) * 16);
                }
                return Ok(t.publish_mask.as_ptr());
            }
            let spans = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
            if t.policy == Path::Bitmap {
                t.kernel.copy_dirty_bitmap(
                    &t.stream,
                    (t.mirror.host(), &t.mirror.gpu.buffer),
                    (&d.mask.buffer, &d.scratch),
                )?;
                t.stream.wait()?;
                t.stats[1].flushes += 1;
                t.stats[1].tiled += 1;
                return Ok(d.scratch.host().as_ptr().cast());
            }
            let mut dest = 0;
            for span in spans {
                let bytes = (span.hi - span.lo) as usize;
                t.stream
                    .copy(&d.scratch, dest, &d.mask.buffer, span.lo as usize, bytes)?;
                dest += bytes;
            }
            t.stream.wait()?;
            Ok(d.scratch.host().as_ptr().cast())
        },
    ))
    .unwrap_or_else(|_| Err("panic while copying GPU mask".into()));
    match result {
        Ok(words) => words,
        Err(e) => {
            let _ = t.stream.wait();
            t.error = Some(e);
            ptr::null()
        }
    }
}
extern "C" fn copy(
    context: *mut c_void,
    upload: i32,
    ptr: *const Span,
    count: u32,
    unit: u32,
) -> i32 {
    let transport = unsafe { &mut *context.cast::<Transport<'_>>() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let spans = unsafe { std::slice::from_raw_parts(ptr, count as usize) };
        transport.transfer(upload != 0, spans, unit as usize)
    }))
    .unwrap_or_else(|_| Err("panic during mirror transfer".into()));
    if let Err(e) = result {
        let _ = transport.stream.wait();
        transport.error = Some(e);
        return 0;
    }
    1
}

impl Transport<'_> {
    fn record_queue(&mut self, sample: &Sample) {
        if self.policy == Path::Queue {
            self.stats[1].bytes += sample.queue_payload_bytes as usize;
            self.stats[1].flushes += 1;
            self.stats[1].native += sample.queue_dma_calls as usize;
            self.stats[0].tiled += usize::from(sample.uploaded != 0);
        }
    }
    fn verify_batch(&self) -> hip::Result<()> {
        if unsafe { dp_verify_batch(i32::from(self.direct.is_none())) } == 0 {
            return Err(backend_error());
        }
        if self.policy == Path::Queue {
            return Ok(());
        }
        if let Some(direct) = &self.direct {
            let gpu = &self.mirror.gpu.buffer;
            let oracle =
                unsafe { std::slice::from_raw_parts(dp_initial_words().cast::<u8>(), gpu.len) };
            for (i, expected) in oracle.chunks(direct.scratch.len).enumerate() {
                self.stream.copy(
                    &direct.scratch,
                    0,
                    gpu,
                    i * direct.scratch.len,
                    expected.len(),
                )?;
                self.stream.wait()?;
                if direct.scratch.host()[..expected.len()] != *expected {
                    return Err("GPU mirror mismatch via HIP".into());
                }
            }
        }
        Ok(())
    }
    fn configure(&mut self, policy: Path, cpu: u32, defer: bool) -> hip::Result<()> {
        self.policy = policy;
        let cb = if policy == Path::Staging {
            None
        } else {
            Some(copy as Callback)
        };
        // Defer policies must see every dirty range to preserve overwrites.
        let routes = if policy == Path::Hybrid {
            if self.flush == Flush::Immediate {
                3
            } else {
                1
            }
        } else if policy == Path::Queue {
            if self.profiling {
                12
            } else {
                4
            }
        } else if matches!(policy, Path::Direct | Path::Bitmap) {
            // Put small uploads on the D3D writer's command queue.
            1
        } else {
            0
        };
        if unsafe {
            dp_configure_transfer(
                cb,
                self.direct.as_ref().map(|_| read_mask as MetadataCallback),
                (policy == Path::Publish).then_some(publish as WriterCallback),
                (self as *mut Self).cast(),
                cpu,
                i32::from(defer),
                routes,
            )
        } == 0
        {
            return Err(backend_error());
        }
        Ok(())
    }
}
// The C++ benchmark serializes callbacks on this thread. Detach before the
// Rust transport releases either shared mapping.
impl Drop for Transport<'_> {
    fn drop(&mut self) {
        let _ = self.stream.wait();
        unsafe { dp_configure_transfer(None, None, None, ptr::null_mut(), 8, 0, 0) };
    }
}

const PERIOD: Duration = Duration::from_millis(33);
fn wait_for(at: Instant) {
    let remaining = at.saturating_duration_since(Instant::now());
    if remaining > Duration::from_millis(7) {
        unsafe {
            dp_frame_sleep((remaining.as_micros() - 1500) as u32);
        }
    }
    while Instant::now() < at {
        std::hint::spin_loop();
    }
}
fn quantile(mut v: Vec<f64>, p: usize) -> f64 {
    v.sort_by(f64::total_cmp);
    percentile(&v, p)
}

fn measure(
    gpu: &mut Device,
    transport: &mut Transport<'_>,
    w: &Workload,
    cpu: u32,
    mode: usize,
    policy: Path,
    n: u32,
) -> hip::Result<()> {
    let kib = if mode == 9 { 4 } else { 64 };
    transport.configure(policy, cpu, false)?;
    let mut samples: Vec<Sample> = Vec::with_capacity(n as usize);
    let mut ready = Vec::with_capacity(n as usize);
    let mut releases = Vec::with_capacity(n as usize);
    let mut slot = 0;
    let mut late = 0;
    let mut skipped = 0;
    let mut origin = Instant::now();
    let mut last = origin;
    for i in 0..n + 4 {
        if i == 4 {
            transport.configure(policy, cpu, true)?;
            transport.stats = Default::default();
            origin = Instant::now();
        }
        let mut tick = origin;
        if i >= 4 {
            tick += PERIOD * slot;
            let missed_slots = (Instant::now().saturating_duration_since(tick).as_millis()
                / PERIOD.as_millis()) as u32;
            slot += missed_slots;
            skipped += missed_slots;
            tick += PERIOD * missed_slots;
            wait_for(tick);
        }
        let start = Instant::now();
        let result = gpu
            .submit(mode, kib * 1024, w, 19 + 73 * i)
            .and_then(|s| s.collect());
        let sample = result.map_err(|e| transport.error.take().unwrap_or(e))?;
        transport.record_queue(&sample);
        if i >= 4 {
            // Native elapsed stops when the mirror is ready, before oracle checks.
            last = start + Duration::from_secs_f64(sample.elapsed_ms / 1000.);
            let latency = (last - tick).as_secs_f64() * 1000.;
            late += u32::from(last > tick + PERIOD);
            ready.push(latency);
            releases.push((start - tick).as_secs_f64() * 1000.);
            samples.push(sample);
            slot += 1;
        }
    }
    transport.verify_batch()?;
    let useful = f64::from(w.pages * w.words * 4) / (1 << 20) as f64;
    let wall = (last - origin).max(PERIOD * slot).as_secs_f64();
    let sum_ms: f64 = samples.iter().map(|s| s.elapsed_ms).sum();
    let nf = f64::from(n);
    let mean = |f: fn(&Sample) -> f64| samples.iter().map(f).sum::<f64>() / nf;
    let over_target = ready.iter().filter(|&&ms| ms >= 30.).count();
    println!("{},{},{cpu},{},{},{n},{:.3},{:.3},{:.3},{late},{skipped},{:.3},{:.3},{:.0},{:.0},{:.2},{:.3},{:.3},{:.3},{:.2},{:.2},{:.2},{:.2},{over_target},{:.3}",
        gpu.pages/16,w.name,NAMES[mode],policy.name(),
        quantile(samples.iter().map(|s|s.elapsed_ms).collect(),50),
        quantile(samples.iter().map(|s|s.elapsed_ms).collect(),95),quantile(ready,95),
        useful*nf*1000./sum_ms,useful*f64::from(n-late)/wall,
        mean(|s|s.uploaded as f64),mean(|s|s.downloaded as f64),mean(|s|s.runs as f64),
        mean(|s|s.metadata_ms),mean(|s|s.payload_wait_ms),mean(|s|s.cpu_land_ms),
        transport.stats[0].native as f64/nf,transport.stats[0].tiled as f64/nf,
        transport.stats[1].native as f64/nf,transport.stats[1].tiled as f64/nf,
        quantile(releases,95));
    Ok(())
}

pub fn run(
    n: u32,
    suite: &str,
    no_staging: bool,
    reverse: bool,
    selected: &[String],
) -> hip::Result<()> {
    let bursts = suite == "--mirror-clock";
    let stress = suite == "--stress";
    struct FrameThread(*mut c_void);
    impl Drop for FrameThread {
        fn drop(&mut self) {
            unsafe { dp_frame_thread_end(self.0) };
        }
    }
    let registration = FrameThread(unsafe { dp_frame_thread_begin() });
    eprintln!(
        "Frame thread scheduling: {}",
        if registration.0.is_null() {
            "normal"
        } else {
            "MMCSS Games"
        }
    );
    if stress {
        println!("{}", stress::HEADER);
    } else if bursts {
        println!("{}", clock::HEADER)
    } else {
        println!("resident_MiB,workload,cpu_edits,detector,transport,frames,p50_transaction_ms,p95_transaction_ms,p95_frame_ready_ms,late_frames,skipped_slots,useful_MiB_s,on_time_MiB_s,mean_upload_bytes,mean_readback_bytes,mean_dirty_runs,mean_metadata_ms,mean_payload_wait_ms,mean_cpu_land_ms,mean_H2D_native_calls,mean_H2D_tiled_calls,mean_D2H_native_calls,mean_D2H_tiled_calls,frames_at_or_over_30ms,p95_release_delay_ms");
    }
    let variants: &[(usize, Path)] = if no_staging {
        &[
            (9, Path::Direct),
            (9, Path::Bitmap),
            (9, Path::Publish),
            (9, Path::Queue),
        ]
    } else {
        &[
            (9, Path::Staging),
            (9, Path::Native),
            (9, Path::Adaptive),
            (9, Path::Hybrid),
        ]
    };
    let mut kernel = None;
    for pages in [128, 1024, 2048] {
        if (bursts && pages != 1024) || (stress && pages != 2048) {
            continue;
        }
        let size = pages as usize * PAGE_BYTES as usize;
        let backend = if stress {
            4
        } else if no_staging {
            3
        } else {
            2
        };
        let mut gpu = Device::open_backend(pages, size as u64, backend)?;
        let (mut handle, mut host, mut luid) = (ptr::null_mut(), ptr::null_mut(), 0);
        if unsafe { dp_shared_pointers(&mut handle, &mut host, &mut luid) } == 0 {
            return Err(backend_error());
        }
        hip::interop::select_adapter(luid)?;
        if kernel.is_none() {
            kernel = Some(Indexed::load()?);
        }
        let mirror = unsafe { SharedMirror::open(handle, host, size) }?;
        let mut t = Transport {
            stream: Stream::new()?,
            mirror,
            direct: if no_staging {
                Some(DirectReadback::open()?)
            } else {
                None
            },
            ids: Buffer::new(Kind::Registered, size / 4096 * 4)?,
            kernel: kernel.as_ref().unwrap(),
            policy: Path::Staging,
            profiling: stress,
            stats: Default::default(),
            record_count: 0,
            publish_mask: vec![0; pages as usize / 2],
            pending: Vec::new(),
            flush: Flush::Immediate,
            at_consumer: true,
            error: None,
        };
        t.ids.alias()?;
        if stress {
            return stress::run(&mut gpu, &mut t, n, reverse, selected);
        }
        if bursts {
            clock::run(&mut gpu, &mut t, n, reverse)?;
            continue;
        }
        let mut cases = WORKLOADS.to_vec();
        if pages == 1024 {
            cases.push(Workload {
                name: "gpu_page_scatter",
                pages,
                stride: 131,
                words: 1024,
            });
            cases.push(Workload {
                name: "cpu_scatter",
                pages: 8,
                stride: 131,
                words: 256,
            })
        }
        for (i, mut w) in cases.into_iter().enumerate() {
            if pages != 1024 && !matches!(w.name, "sparse_scatter" | "dense_stream") {
                continue;
            }
            if w.name == "dense_stream" {
                w.pages = pages;
            }
            let edits = if w.name == "cpu_scatter" { pages } else { 8 };
            for j in 0..variants.len() {
                let j = if reverse { variants.len() - 1 - j } else { j };
                let (mode, path) = variants[(j + i) % variants.len()];
                measure(&mut gpu, &mut t, &w, edits, mode, path, n)?;
            }
            eprintln!("verified {} MiB {}", size >> 20, w.name);
        }
    }
    Ok(())
}
