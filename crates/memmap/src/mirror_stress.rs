use super::*;
use crate::Submission;

pub(super) const HEADER: &str = "workload,detector,transport,frame,seed,useful_bytes,upload_bytes,d2h_payload_bytes,last_burst_bytes,last_release_ms,last_release_delay_ms,first_submit_ms,ready_ms,skipped_slots,last_gpu_prepare_ms,last_gpu_writer_ms,last_gpu_copy_ms,frame_gpu_work_ms,first_gpu_prepare_ms,cpu_decode_ms,deadline_ms,first_tile_bytes,first_tile_ready_ms";

#[derive(Clone, Copy)]
enum Case {
    Calibration,
    NoChange,
    HalfChanged,
    Tiny,
    Duplex,
    Fragmented,
    Late,
    Churn,
    CacheLines,
    CpuPages,
    Opaque64,
    Opaque128,
    Mixed128,
    Switching128,
    CpuBulk,
    BulkRoundTrip,
    BulkRoundTripOpaque,
    CpuAliases,
}
impl Case {
    fn name(self) -> &'static str {
        match self {
            Self::NoChange => "same_values_128MiB",
            Self::HalfChanged => "alternate_changed_pages_128MiB",
            Self::Calibration => "contiguous_calibration",
            Self::Tiny => "one_dword_per_4k",
            Self::Duplex => "32MiB_upload_then_48MiB_final",
            Self::Fragmented => "48MiB_fragmented_final",
            Self::Late => "12MiB_scattered_at_26ms",
            Self::Churn => "changing_hot_ranges",
            Self::CacheLines => "one_dword_per_cache_line_at_18ms",
            Self::CpuPages => "16384_cpu_page_faults",
            Self::Opaque64 => "opaque_64MiB",
            Self::Opaque128 => "opaque_128MiB",
            Self::Mixed128 => "mixed_128MiB",
            Self::Switching128 => "switching_128MiB",
            Self::CpuBulk => "64MiB_cpu_bulk_then_2MiB_gpu",
            Self::BulkRoundTrip => "64MiB_round_trip_regular",
            Self::BulkRoundTripOpaque => "64MiB_round_trip_opaque",
            Self::CpuAliases => "repeated_cpu_dwords_then_2MiB_gpu",
        }
    }
    fn frame(self, frame: u32, reverse: bool) -> Plan {
        let mut hash = frame.wrapping_add(if reverse { 0x35a2b } else { 0x9d3c7 });
        hash ^= hash >> 16;
        hash = hash.wrapping_mul(0x7feb352d);
        hash ^= hash >> 15;
        let base = hash & 0x00ff_ffff;
        let stride = ((hash >> 16) & 2047) | 1;
        let mut plan = Plan {
            bursts: [Burst::default(); 4],
            length: 4,
            edits: 8,
            useful: 0,
        };
        let mut consumed = 0;
        for (i, b) in plan.bursts.iter_mut().enumerate() {
            let last = i == 3;
            b.release = [0, 6, 12, 18][i];
            b.words = 16384;
            b.stride = stride;
            let mut offset = None;
            match self {
                Self::Calibration
                | Self::NoChange
                | Self::HalfChanged
                | Self::Opaque64
                | Self::Opaque128
                | Self::Mixed128
                | Self::Switching128 => {
                    plan.length = 1;
                    b.pages = if matches!(self, Self::Opaque64) {
                        1024
                    } else {
                        2048
                    };
                    b.stride = 1;
                }
                Self::CacheLines => {
                    plan.length = 1;
                    b.release = 18;
                    b.pages = 2048;
                    b.words = 1024;
                }
                Self::CpuPages => {
                    plan.edits = 16384;
                    b.pages = 32;
                    b.stride = 1;
                }
                Self::CpuBulk
                | Self::CpuAliases
                | Self::BulkRoundTrip
                | Self::BulkRoundTripOpaque => {
                    plan.length = 1;
                    plan.edits = if matches!(self, Self::CpuAliases) {
                        9 * 2048
                    } else {
                        16384
                    };
                    b.pages = if matches!(self, Self::BulkRoundTrip | Self::BulkRoundTripOpaque) {
                        1024
                    } else {
                        32
                    };
                    b.stride = 1;
                }
                Self::Tiny => {
                    b.pages = 512;
                    b.words = 16;
                }
                Self::Duplex => {
                    b.stride = 1;
                    b.pages = if last { 768 } else { 64 };
                    plan.edits = 8192;
                }
                Self::Fragmented => {
                    b.pages = if last { 1536 } else { 64 };
                    if last {
                        b.words = 8192;
                    }
                }
                Self::Late => {
                    b.release = [0, 9, 18, 26][i];
                    b.pages = if last { 192 } else { 64 };
                }
                Self::Churn => {
                    b.pages = 128;
                    b.stride = 1;
                    let (starts, unique) = match (hash >> 20) & 3 {
                        0 => ([0, 0, 0, 0], 128),
                        1 => ([0, 0, 64, 256], 320),
                        2 => ([0, 128, 256, 384], 512),
                        _ => ([0, 1, 2, 3], 131),
                    };
                    offset = Some(starts[i]);
                    plan.useful = unique * PAGE_BYTES;
                }
            }
            // A single odd stride per frame permutes pages without collisions.
            // Bumping the seed by a whole pool varies values on exact rewrites.
            b.seed = base + offset.unwrap_or(consumed * b.stride) + i as u32 * 2048;
            // Alternate runs of incompressible, structured and mixed changes.
            // Compressibility changes while the dirty extent stays fixed.
            b.seed |= match self {
                Self::CpuBulk | Self::BulkRoundTrip => 0x0200_0000,
                Self::BulkRoundTripOpaque => 0x0a00_0000,
                Self::CpuAliases => 0x0400_0000,
                Self::Opaque64 | Self::Opaque128 => 0x0800_0000,
                Self::Mixed128 => 0x1800_0000,
                Self::Switching128 => {
                    [0x0800_0000, 0, 0x1800_0000][((frame / 5 + u32::from(reverse)) % 3) as usize]
                }
                Self::NoChange => 0x8000_0000,
                Self::HalfChanged => 0x9000_0000,
                Self::Tiny => 0x4000_0000,
                Self::CacheLines => 0x2000_0000,
                _ => 0,
            };
            consumed += b.pages;
            if !matches!(self, Self::Churn) {
                plan.useful += b.bytes();
            }
            if plan.length == 1 {
                break;
            }
        }
        if matches!(self, Self::NoChange) {
            plan.useful = 0;
        }
        if matches!(self, Self::HalfChanged) {
            plan.useful /= 2;
        }
        plan
    }
}
#[derive(Clone, Copy, Default)]
struct Burst {
    seed: u32,
    pages: u32,
    stride: u32,
    words: u32,
    release: u32,
}
impl Burst {
    fn bytes(self) -> u32 {
        self.pages * self.words * 4
    }
}
struct Plan {
    bursts: [Burst; 4],
    length: usize,
    edits: u32,
    useful: u32,
}
struct Observation {
    seed: u32,
    useful: u32,
    uploaded: u64,
    payload: usize,
    last: Burst,
    lag: f64,
    submit: f64,
    ready: f64,
    skipped: u32,
    profile: Option<[f64; 5]>,
    first_tile: Option<(u32, f64)>,
}
fn ms(d: Duration) -> f64 {
    d.as_secs_f64() * 1000.
}

pub(super) fn run(
    gpu: &mut Device,
    t: &mut Transport<'_>,
    n: u32,
    reverse: bool,
    selected: &[String],
) -> hip::Result<()> {
    let variants = [(9, Path::Bitmap), (9, Path::Queue)];
    t.flush = Flush::GpuUnion;
    let cases = [
        Case::Calibration,
        Case::NoChange,
        Case::HalfChanged,
        Case::Tiny,
        Case::Duplex,
        Case::Fragmented,
        Case::Late,
        Case::Churn,
        Case::CacheLines,
        Case::CpuPages,
        Case::Opaque64,
        Case::Mixed128,
        Case::Opaque128,
        Case::Switching128,
        Case::CpuBulk,
        Case::CpuAliases,
        Case::BulkRoundTrip,
        Case::BulkRoundTripOpaque,
    ];
    if let Some(bad) = selected
        .iter()
        .find(|name| !cases.iter().any(|case| case.name() == name.as_str()))
    {
        return Err(format!("unknown stress workload {bad}"));
    }
    for (case_index, case) in cases.into_iter().enumerate() {
        if !selected.is_empty() && !selected.iter().any(|name| name == case.name()) {
            continue;
        }
        for j in 0..variants.len() {
            let j = if reverse { variants.len() - 1 - j } else { j };
            let (mode, path) = variants[(case_index + j) % variants.len()];
            let mut rows = Vec::with_capacity(n as usize);
            let mut origin = Instant::now();
            let mut slot = 0;
            for frame in 0..n + 4 {
                let p = case.frame(frame, reverse);
                t.configure(path, p.edits, true)?;
                if frame == 4 {
                    origin = Instant::now();
                }
                let mut tick = if frame < 4 {
                    Instant::now()
                } else {
                    origin + PERIOD * slot
                };
                let skipped =
                    (Instant::now().saturating_duration_since(tick).as_millis() / 33) as u32;
                tick += PERIOD * skipped;
                let before = t.stats[1].bytes;
                let mut start = tick;
                let mut first_submit = 0.;
                for (i, b) in p.bursts[..p.length].iter().enumerate() {
                    let due = tick + Duration::from_millis(b.release.into());
                    wait_for(due);
                    let issued = Instant::now();
                    if i == 0 {
                        start = issued;
                    }
                    let final_burst = i + 1 == p.length;
                    if unsafe {
                        clock::dp_submit_group(
                            mode as u32,
                            b.pages,
                            b.stride,
                            b.words,
                            b.seed,
                            i32::from(final_burst),
                        )
                    } == 0
                    {
                        return Err(t.error.take().unwrap_or_else(backend_error));
                    }
                    if i == 0 {
                        first_submit = ms(issued.elapsed());
                    }
                    if !final_burst {
                        continue;
                    }
                    let first_tile = if path == Path::Queue {
                        let mut tile = Span { lo: 0, hi: 0 };
                        if unsafe { dp_wait_first_tile(&mut tile, i32::from(frame < 4)) } == 0 {
                            return Err(backend_error());
                        }
                        (tile.hi > tile.lo).then(|| (tile.hi - tile.lo, ms(issued.elapsed())))
                    } else {
                        None
                    };
                    let s = Submission {
                        device: gpu,
                        mode,
                        copy_bytes: if mode == 9 { 4096 } else { 65536 },
                    }
                    .collect()
                    .map_err(|e| t.error.take().unwrap_or(e))?;
                    if path == Path::Queue
                        && matches!(case, Case::NoChange | Case::HalfChanged)
                        && s.queue_payload_bytes != u64::from(p.useful)
                    {
                        return Err(format!(
                            "incorrect changed-page byte count for {}",
                            case.name()
                        ));
                    }
                    t.record_queue(&s);
                    if frame >= 4 {
                        let profile = if path == Path::Queue {
                            let mut values = [0.; 5];
                            unsafe { dp_queue_profile(values.as_mut_ptr()) };
                            Some(values)
                        } else {
                            None
                        };
                        rows.push(Observation {
                            seed: p.bursts[0].seed,
                            useful: p.useful,
                            uploaded: s.uploaded,
                            payload: t.stats[1].bytes - before,
                            last: *b,
                            lag: ms(issued - due),
                            submit: first_submit,
                            ready: ms(start - tick) + s.elapsed_ms,
                            skipped,
                            profile,
                            first_tile,
                        });
                    }
                }
                if frame < 4 {
                    t.verify_batch()?;
                } else {
                    slot += skipped + 1;
                }
            }
            t.verify_batch()?;
            // Keep CSV formatting and output outside every measured slot.
            for (frame, r) in rows.iter().enumerate() {
                let profile = r
                    .profile
                    .map(|p| {
                        format!(
                            "{:.4},{:.4},{:.4},{:.4},{:.4}",
                            p[0], p[1], p[2], p[3], p[4]
                        )
                    })
                    .unwrap_or_else(|| ",,,,".into());
                let tile = r
                    .first_tile
                    .map(|(bytes, ms)| format!("{bytes},{ms:.4}"))
                    .unwrap_or_else(|| ",".into());
                println!(
                    "{},{},{},{frame},{},{},{},{},{},{},{:.4},{:.4},{:.4},{},{profile},0.0000,{},{tile}",
                    case.name(),
                    NAMES[mode],
                    path.name(),
                    r.seed,
                    r.useful,
                    r.uploaded,
                    r.payload,
                    r.last.bytes(),
                    r.last.release,
                    r.lag,
                    r.submit,
                    r.ready,
                    r.skipped,
                    PERIOD.as_millis()
                );
            }
        }
        eprintln!("verified deadline stress {}", case.name());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn changing_ranges_credit_each_final_page_once() {
        for reverse in [false, true] {
            let mut totals = std::collections::BTreeSet::new();
            for frame in 0..128 {
                let plan = Case::Churn.frame(frame, reverse);
                let mut touched = [false; 2048];
                for b in plan.bursts {
                    for i in 0..b.pages {
                        touched[((b.seed + i * b.stride) & 2047) as usize] = true;
                    }
                }
                let pages = touched.iter().filter(|&&v| v).count() as u32;
                assert_eq!(plan.useful, pages * PAGE_BYTES);
                totals.insert(pages);
            }
            assert_eq!(totals.into_iter().collect::<Vec<_>>(), [128, 131, 320, 512]);
        }
    }
}
