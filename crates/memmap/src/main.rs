mod mirror;
mod pages;
use pages::{Span, PAGES, PAGE_BYTES};
use std::{
    env,
    ffi::{c_char, CStr},
    os::windows::ffi::OsStrExt,
    path::Path,
    process::ExitCode,
};

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sample {
    elapsed_ms: f64,
    metadata_ms: f64,
    submit_ms: f64,
    uploaded: u64,
    downloaded: u64,
    runs: u64,
    payload_wait_ms: f64,
    cpu_land_ms: f64,
    rearm_ms: f64,
    queue_dma_calls: u64,
    queue_payload_bytes: u64,
}

extern "C" {
    fn dp_open(pages: u32, logical_bytes: u64, scale: i32, shader: *const u16) -> *const c_char;
    fn dp_error() -> *const c_char;
    fn dp_submit(mode: u32, count: u32, stride: u32, width: u32, seed: u32) -> i32;
    fn dp_dirty_mask(words: *mut u32) -> *const u32;
    fn dp_collect_mirror(ranges: *const Span, count: u32, copy_bytes: u32, out: *mut Sample)
        -> i32;
    fn dp_close();
    fn dp_dedicated_bytes() -> u64;
}

// The native context owns the AMD device, the write-watched CPU allocation and
// the readback resources. Only this thread calls the backend.
struct Device {
    pages: u32,
    ranges: Vec<Span>,
}

#[must_use = "collect the submission before reusing the CPU mirror"]
struct Submission<'a> {
    device: &'a mut Device,
    mode: usize,
    copy_bytes: u32,
}

fn backend_error() -> String {
    unsafe { CStr::from_ptr(dp_error()).to_string_lossy().into_owned() }
}

impl Device {
    fn open(pages: u32, logical_bytes: u64, scale: bool) -> Result<Self, String> {
        Self::open_backend(pages, logical_bytes, i32::from(scale))
    }
    fn open_backend(pages: u32, logical_bytes: u64, flags: i32) -> Result<Self, String> {
        let shader = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/pages.hlsl");
        let wide: Vec<u16> = shader.as_os_str().encode_wide().chain(Some(0)).collect();
        let adapter = unsafe { dp_open(pages, logical_bytes, flags, wide.as_ptr()) };
        if adapter.is_null() {
            return Err(backend_error());
        }
        eprintln!(
            "Adapter: {}",
            unsafe { CStr::from_ptr(adapter) }.to_string_lossy()
        );
        Ok(Self {
            pages,
            ranges: Vec::with_capacity(pages as usize),
        })
    }

    fn submit(
        &mut self,
        mode: usize,
        copy_bytes: u32,
        w: &Workload,
        seed: u32,
    ) -> Result<Submission<'_>, String> {
        let ok = unsafe { dp_submit(mode as u32, w.pages, w.stride, w.words, seed) };
        if ok == 0 {
            Err(backend_error())
        } else {
            Ok(Submission {
                device: self,
                mode,
                copy_bytes,
            })
        }
    }
}

impl Submission<'_> {
    fn collect(self) -> Result<Sample, String> {
        let ranges = &mut self.device.ranges;
        if self.mode == 10 {
            ranges.clear();
        } else if self.mode == 0 || self.mode == 4 {
            ranges.clear();
            ranges.push(Span {
                lo: 0,
                hi: self.device.pages * PAGE_BYTES,
            });
        } else {
            let mut words = 0;
            let mask = unsafe { dp_dirty_mask(&mut words) };
            if mask.is_null() {
                return Err(backend_error());
            }
            let bit_bytes = if self.mode == 9 { 4096 } else { PAGE_BYTES };
            // The native page producer returns an empty slice after its fence.
            if !(self.mode == 9 && words == 0)
                && words != self.device.pages * PAGE_BYTES / bit_bytes / 32
            {
                return Err("unexpected dirty bitmap size".into());
            }
            // The single-threaded backend keeps this array valid until the next submission.
            pages::dirty_ranges(
                unsafe { std::slice::from_raw_parts(mask, words as usize) },
                bit_bytes,
                self.copy_bytes,
                ranges,
            );
        }
        let mut sample = Sample::default();
        let ok = unsafe {
            dp_collect_mirror(
                ranges.as_ptr(),
                ranges.len() as u32,
                self.copy_bytes,
                &mut sample,
            )
        };
        if ok == 0 {
            Err(backend_error())
        } else {
            Ok(sample)
        }
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        unsafe { dp_close() };
    }
}

#[derive(Clone, Copy)]
struct Workload {
    name: &'static str,
    pages: u32,
    stride: u32,
    words: u32,
}

const WORKLOADS: [Workload; 4] = [
    Workload {
        name: "sparse_scatter",
        pages: 8,
        stride: 131,
        words: 256,
    },
    Workload {
        name: "medium_cluster",
        pages: 128,
        stride: 1,
        words: 256,
    },
    Workload {
        name: "medium_scatter",
        pages: 128,
        stride: 131,
        words: 256,
    },
    Workload {
        name: "dense_stream",
        pages: 1024,
        stride: 1,
        words: 16384,
    },
];

const NAMES: [&str; 12] = [
    "cpu_diff",
    "gpu_diff",
    "store_bitmap",
    "group_bitmap",
    "bulk",
    "gpu_hash",
    "",
    "", // Reserved historical mode IDs.
    "flat_logical",
    "compact_4k",
    "defer_unread",
    "hierarchical",
];

fn percentile(sorted: &[f64], percent: usize) -> f64 {
    sorted[(sorted.len() * percent).div_ceil(100) - 1]
}

fn measure(
    gpu: &mut Device,
    suite: &str,
    logical: u64,
    w: &Workload,
    variants: &[(usize, u32)],
    samples: u32,
    consumed: bool,
) -> Result<(), String> {
    let mut results = vec![Vec::new(); variants.len()];
    for round in 0..samples + 8 {
        for slot in 0..variants.len() {
            let i = (slot + round as usize) % variants.len();
            let (mode, kib) = variants[i];
            let seed = round * 73 + 19;
            let sample = gpu.submit(mode, kib * 1024, w, seed)?.collect()?;
            if round >= 8 {
                results[i].push(sample);
            }
        }
    }
    for (&(mode, kib), rows) in variants.iter().zip(results) {
        let mut times: Vec<_> = rows.iter().map(|s| s.elapsed_ms).collect();
        times.sort_by(f64::total_cmp);
        let n = f64::from(samples);
        let elapsed: f64 = times.iter().sum();
        let useful = if consumed { w.pages * w.words * 4 } else { 0 };
        let throughput = f64::from(useful) * n * 1000.0 / (1048576.0 * elapsed);
        println!("{suite},{},{},{},{},{kib},{samples},{:.3},{:.3},{:.3},{useful},{throughput:.3},{:.0},{:.0},{:.2},{:.3},{:.3},{:.3},{:.3},{:.3}",
            logical >> 20, w.name, if consumed { "immediate" } else { "unread" }, NAMES[mode],
            percentile(&times,50), percentile(&times,95), percentile(&times,99),
            rows.iter().map(|r| r.uploaded).sum::<u64>() as f64/n,
            rows.iter().map(|r| r.downloaded).sum::<u64>() as f64/n,
            rows.iter().map(|r| r.runs).sum::<u64>() as f64/n,
            rows.iter().map(|r| r.metadata_ms).sum::<f64>()/n,
            rows.iter().map(|r| r.submit_ms).sum::<f64>()/n,
            rows.iter().map(|r| r.payload_wait_ms).sum::<f64>()/n,
            rows.iter().map(|r| r.cpu_land_ms).sum::<f64>()/n,
            rows.iter().map(|r| r.rearm_ms).sum::<f64>()/n);
    }
    Ok(())
}

fn run() -> Result<(), String> {
    let usage = "usage: memmap [samples per variant, 1..10000] [--mirror|--mirror-clock|--stress] [--reverse-order] [stress workload names...], or use --staging-controls with a mirror suite, or --baseline|--scale|--resident";
    let mut args = env::args().skip(1).peekable();
    let samples: u32 = args
        .next_if(|arg| !arg.starts_with("--"))
        .map_or(Ok(64), |s| s.parse().map_err(|_| usage))?;
    let suite = args.next_if(|arg| {
        matches!(
            arg.as_str(),
            "--baseline" | "--scale" | "--resident" | "--mirror" | "--mirror-clock" | "--stress"
        )
    });
    if !(1..=10000).contains(&samples) {
        return Err(usage.into());
    }
    if matches!(
        suite.as_deref(),
        None | Some("--mirror" | "--mirror-clock" | "--stress")
    ) {
        let staging_controls = args.next_if(|s| s == "--staging-controls").is_some();
        let reverse = args.next_if(|s| s == "--reverse-order").is_some();
        let selected: Vec<_> = args.collect();
        let stress = suite.as_deref() == Some("--stress");
        if (!selected.is_empty() && !stress) || (stress && staging_controls) {
            return Err(usage.into());
        }
        return mirror::run(
            samples,
            suite.as_deref().unwrap_or("--mirror"),
            !staging_controls,
            reverse,
            &selected,
        );
    }
    if args.next().is_some() {
        return Err(usage.into());
    }
    println!("suite,logical_mib,workload,consumer,mode,copy_kib,n,p50_ms,p95_ms,p99_ms,useful_bytes,useful_mib_s,mean_upload_bytes,mean_readback_bytes,mean_ranges,mean_metadata_wait_and_decode_ms,mean_submit_ms,mean_payload_copy_and_map_ms,mean_cpu_land_ms,mean_rearm_ms");
    let physical = u64::from(PAGES * PAGE_BYTES);
    if suite.as_deref() == Some("--resident") {
        for pages in [128, 512, 1024, 2048] {
            let bytes = u64::from(pages) * u64::from(PAGE_BYTES);
            let mut gpu = Device::open(pages, bytes, true)?;
            let variants = [(3, 64), (9, 4), (4, 64)];
            for mut w in WORKLOADS
                .into_iter()
                .filter(|w| matches!(w.name, "sparse_scatter" | "dense_stream"))
            {
                if w.name == "dense_stream" {
                    w.pages = pages;
                }
                measure(&mut gpu, "resident", bytes, &w, &variants, samples, true)?;
            }
        }
        return Ok(());
    }
    if suite.as_deref() == Some("--baseline") {
        let mut gpu = Device::open(PAGES, physical, false)?;
        let variants: Vec<_> = (0..6).map(|mode| (mode, 64)).collect();
        for w in WORKLOADS {
            measure(&mut gpu, "baseline", physical, &w, &variants, samples, true)?;
        }
        return Ok(());
    }
    // Four sparse regions, each aligned to a 32-page mask word.
    let limit = {
        let _probe = Device::open(PAGES, physical, false)?;
        (unsafe { dp_dedicated_bytes() }) / (8 << 20) * (8 << 20)
    };
    let mut coverages = vec![physical, 4 << 30, 16 << 30, limit];
    coverages.retain(|&v| v >= physical && v <= limit);
    coverages.sort_unstable();
    coverages.dedup();
    for logical in coverages {
        let mut gpu = Device::open(PAGES, logical, true)?;
        let variants = [(8, 64), (11, 64), (3, 64), (9, 4), (4, 64)];
        for w in WORKLOADS {
            measure(&mut gpu, "address", logical, &w, &variants, samples, true)?;
        }
        if logical == physical {
            let mut copies = vec![(9, 4), (4, 64)];
            for size in [64, 256, 2048, 16384] {
                copies.push((3, size));
            }
            for w in WORKLOADS {
                measure(&mut gpu, "copy", logical, &w, &copies, samples, true)?;
            }
            let w = WORKLOADS[0];
            measure(
                &mut gpu,
                "demand",
                logical,
                &w,
                &[(3, 64), (10, 64)],
                samples,
                false,
            )?;
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
