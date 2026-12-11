use super::*;
use crate::Submission;
extern "C" {
    pub(super) fn dp_submit_group(
        mode: u32,
        count: u32,
        stride: u32,
        width: u32,
        seed: u32,
        final_burst: i32,
    ) -> i32;
}
pub(super) const HEADER:&str="workload,detector,transport,flush_policy,frames,useful_bytes,mean_D2H_payload_bytes,mean_flushes,p50_ready_ms,p95_ready_ms,late_frames,skipped_slots,on_time_MiB_s,mean_D2H_tiled_calls,frames_at_or_over_30ms,p95_last_release_delay_ms";

pub(super) fn run(
    gpu: &mut Device,
    t: &mut Transport<'_>,
    n: u32,
    reverse: bool,
) -> hip::Result<()> {
    let variants: &[(usize, Path, Flush)] = if t.direct.is_some() {
        &[
            (9, Path::Direct, Flush::GpuAdaptive),
            (9, Path::Bitmap, Flush::GpuAdaptive),
            (9, Path::Publish, Flush::Producer),
            (9, Path::Queue, Flush::Producer),
        ]
    } else {
        &[
            (9, Path::Staging, Flush::Immediate),
            (9, Path::Adaptive, Flush::Immediate),
            (9, Path::Adaptive, Flush::AtConsumer),
            (9, Path::Adaptive, Flush::SizeAware),
            (9, Path::Hybrid, Flush::SizeAware),
            (9, Path::Hybrid, Flush::GpuUnion),
            (9, Path::Hybrid, Flush::GpuAdaptive),
        ]
    };
    for (case, w) in [
        Workload {
            name: "scattered_4bursts",
            pages: 128,
            stride: 131,
            words: 256,
        },
        Workload {
            name: "hot_8MiB_4bursts",
            pages: 128,
            stride: 1,
            words: 16384,
        },
        Workload {
            name: "dense_64MiB_4bursts",
            pages: 256,
            stride: 1,
            words: 16384,
        },
        Workload {
            name: "overlap_then_move_4bursts",
            pages: 128,
            stride: 1,
            words: 16384,
        },
    ]
    .into_iter()
    .enumerate()
    {
        let hot = w.name.starts_with("hot");
        let overlap = w.name == "overlap_then_move_4bursts";
        // The overlapping case touches pages [0,128) twice, [64,192) and
        // [256,384), relative to the first writer. The union is 320 pages.
        let useful = if overlap {
            320 * PAGE_BYTES
        } else {
            w.words * w.pages * 4 * if hot { 1 } else { 4 }
        };
        for j in 0..variants.len() {
            let j = if reverse { variants.len() - 1 - j } else { j };
            let (mode, path, flush) = variants[(case + j) % variants.len()];
            t.flush = flush;
            let mut ready = Vec::with_capacity(n as usize);
            let mut releases = Vec::with_capacity(n as usize);
            let (mut late, mut skipped, mut slot) = (0, 0, 0);
            let mut staging_bytes = 0u64;
            let mut origin = Instant::now();
            let mut last = origin;
            let mut previous_bytes = 0;
            for frame in 0..n + 4 {
                if frame == 4 {
                    t.stats = Default::default();
                    origin = Instant::now();
                }
                let tick = if frame < 4 {
                    Instant::now()
                } else {
                    let due = origin + PERIOD * slot;
                    let lost =
                        (Instant::now().saturating_duration_since(due).as_millis() / 33) as u32;
                    slot += lost;
                    skipped += lost;
                    origin + PERIOD * slot
                };
                let group_size = match flush {
                    Flush::GpuAdaptive if previous_bytes >= 32 << 20 => 2,
                    Flush::GpuUnion | Flush::GpuAdaptive | Flush::Producer => 4,
                    _ => 1,
                };
                let bytes_before = t.stats[1].bytes;
                let mut group_start = tick;
                for b in 0..4 {
                    wait_for(tick + Duration::from_millis(6 * u64::from(b)));
                    if frame >= 4 && b == 3 {
                        releases.push(
                            (Instant::now() - (tick + Duration::from_millis(18))).as_secs_f64()
                                * 1000.,
                        );
                    }
                    t.at_consumer = b == 3;
                    // The CPU can edit only after the last frame's consumer fence.
                    if b % group_size == 0 {
                        t.configure(path, if b == 0 { 8 } else { 0 }, true)?;
                        group_start = Instant::now();
                    }
                    let offset = if overlap {
                        [0, gpu.pages, 64, 256][b as usize]
                    } else {
                        b * if hot { gpu.pages } else { w.pages * w.stride }
                    };
                    let seed = 19 + 73 * frame + offset;
                    let kib = if mode == 9 { 4 } else { 64 };
                    let sub = if group_size == 1 {
                        gpu.submit(mode, kib * 1024, &w, seed)
                    } else {
                        let final_burst = (b + 1) % group_size == 0;
                        if unsafe {
                            dp_submit_group(
                                mode as u32,
                                w.pages,
                                w.stride,
                                w.words,
                                seed,
                                i32::from(final_burst),
                            )
                        } == 0
                        {
                            return Err(t.error.take().unwrap_or_else(backend_error));
                        }
                        if !final_burst {
                            continue;
                        }
                        Ok(Submission {
                            device: gpu,
                            mode,
                            copy_bytes: kib * 1024,
                        })
                    };
                    let s = sub
                        .and_then(|sub| sub.collect())
                        .map_err(|e| t.error.take().unwrap_or(e))?;
                    t.record_queue(&s);
                    if b == 3 {
                        last = group_start + Duration::from_secs_f64(s.elapsed_ms / 1000.);
                    }
                    if frame >= 4 && path == Path::Staging {
                        // The fixed geometry fetches one bitmap/flag entry per unit.
                        let metadata = gpu.pages * 2;
                        staging_bytes += s.downloaded - u64::from(metadata);
                    }
                }
                previous_bytes = t.stats[1].bytes - bytes_before;
                if !t.pending.is_empty() {
                    return Err("consumer reached with outstanding dirty ranges".into());
                }
                if frame < 4 {
                    t.verify_batch()?;
                } else {
                    ready.push((last - tick).as_secs_f64() * 1000.);
                    late += u32::from(last > tick + PERIOD);
                    slot += 1;
                }
            }
            t.verify_batch()?;
            let wall = (last - origin).max(PERIOD * slot).as_secs_f64();
            let d2h = t.stats[1];
            let nf = f64::from(n);
            let (bytes, flushes) = if path == Path::Staging {
                (staging_bytes as f64 / nf, 4.)
            } else {
                (d2h.bytes as f64 / nf, d2h.flushes as f64 / nf)
            };
            let label = match flush {
                Flush::Immediate => "each_burst",
                Flush::AtConsumer => "final_producer",
                Flush::SizeAware => "16MiB_or_final",
                Flush::GpuUnion => "gpu_union_final",
                Flush::GpuAdaptive => "gpu_union_adaptive",
                Flush::Producer if path == Path::Queue => "coalesce_rewrites",
                Flush::Producer => "publish_each_burst",
            };
            ready.sort_by(f64::total_cmp);
            let over_target = ready.iter().filter(|&&ms| ms >= 30.).count();
            println!("{},{},{},{label},{n},{useful},{bytes:.0},{flushes:.2},{:.3},{:.3},{late},{skipped},{:.2},{:.2},{over_target},{:.3}",w.name,NAMES[mode],path.name(),percentile(&ready,50),percentile(&ready,95),f64::from(useful)*f64::from(n-late)/(1<<20) as f64/wall,d2h.tiled as f64/nf,quantile(releases,95));
        }
        eprintln!("verified four-burst {}", w.name);
    }
    Ok(())
}
