#[path = "../transfer/frame.rs"]
mod frame;
use memmap::hip;
#[path = "../transfer/scatter.rs"]
mod scatter;
#[path = "../transfer/scatter_cpu.rs"]
mod scatter_cpu;
use hip::{Buffer, Event, Kind, Result, Stream, MIB};
use std::time::Instant;

fn percentile(values: &[f64], pct: usize) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    sorted[(sorted.len() * pct).div_ceil(100) - 1]
}

fn bandwidth(n: usize) -> Result<()> {
    let size = 64 * MIB;
    let gpu = Buffer::new(Kind::Device, size)?;
    let mut source = Buffer::new(Kind::Pinned, size)?;
    let verify = Buffer::new(Kind::Pinned, size)?;
    hip::fill(source.host_mut());
    let stream = Stream::new()?;
    let begin = Event::new()?;
    let end = Event::new()?;
    println!("host,direction,bytes_per_copy,copies_per_fence,samples,p50_ms,p95_ms,wall_GB_s,stream_GB_s,mean_submit_ms,pin_ms");
    for kind in [
        Kind::Pageable,
        Kind::WriteWatch,
        Kind::Registered,
        Kind::RegisteredWatch,
        Kind::Pinned,
    ] {
        let mut host = Buffer::new(kind, size)?;
        eprintln!(
            "{}: allocated {} MiB, registration/allocation {:.3} ms",
            kind.name(),
            size / MIB,
            host.pin_ms
        );
        if kind.watched() {
            host.reset_watch()?;
            host.host_mut()[0] = 12;
            let cpu = host.watched_pages()?;
            host.reset_watch()?;
            stream.copy(&gpu, 0, &source, 0, 4096)?;
            stream.copy(&host, 0, &gpu, 0, 4096)?;
            stream.wait()?;
            let dma = host.watched_pages()?;
            if cpu != 1 || host.host()[..4096] != source.host()[..4096] {
                return Err("write-watch probe failed".into());
            }
            eprintln!(
                "{}: CPU store dirtied {cpu} OS page; 4 KiB D2H dirtied {dma}",
                kind.name()
            );
        }
        for upload in [true, false] {
            for (bytes, depth) in [
                (4096, 1),
                (256 * 1024, 1),
                (MIB, 1),
                (8 * MIB, 1),
                (8 * MIB, 4),
                (32 * MIB, 1),
                (size, 1),
            ] {
                let total = bytes * depth;
                host.host_mut()[..total].copy_from_slice(&source.host()[..total]);
                stream.copy(&gpu, 0, &source, 0, total)?;
                stream.wait()?;
                let mut times = Vec::new();
                let mut stream_ms = 0.;
                let mut submit_ms = 0.;
                for i in 0..n + 4 {
                    // Force a distinguishable result every iteration; poison the consumer token.
                    let token = i as u8;
                    source.host_mut()[0] = token;
                    if upload {
                        host.host_mut()[0] = token;
                    } else {
                        stream.copy(&gpu, 0, &source, 0, 1)?;
                        stream.wait()?;
                        host.host_mut()[0] = !token;
                    }
                    host.reset_watch()?;
                    let t = Instant::now();
                    begin.record(&stream)?;
                    for part in 0..depth {
                        let off = part * bytes;
                        if upload {
                            stream.copy(&gpu, off, &host, off, bytes)?
                        } else {
                            stream.copy(&host, off, &gpu, off, bytes)?
                        }
                    }
                    end.record(&stream)?;
                    let issue = hip::ms(t);
                    stream.wait()?;
                    let wall = hip::ms(t);
                    if i >= 4 {
                        times.push(wall);
                        submit_ms += issue;
                        stream_ms += begin.elapsed(&end)?;
                    }
                    if !upload && host.host()[0] != token {
                        return Err("stale DMA result".into());
                    }
                }
                if upload {
                    stream.copy(&verify, 0, &gpu, 0, total)?;
                    stream.wait()?;
                    if verify.host()[..total] != host.host()[..total] {
                        return Err("upload mismatch".into());
                    }
                } else if host.host()[..total] != source.host()[..total] {
                    return Err("download mismatch".into());
                }
                let volume = total as f64 * n as f64 / 1e6;
                println!(
                    "{},{},{bytes},{depth},{n},{:.4},{:.4},{:.3},{:.3},{:.4},{:.3}",
                    kind.name(),
                    if upload { "H2D" } else { "D2H" },
                    percentile(&times, 50),
                    percentile(&times, 95),
                    volume / times.iter().sum::<f64>(),
                    volume / stream_ms,
                    submit_ms / n as f64,
                    host.pin_ms
                );
            }
        }
    }
    Ok(())
}

// Back-to-back transfers to disjoint slots of a 256 MiB region. Keep event
// recording and correctness checks outside the timed stream.
fn streaming(n: usize) -> Result<()> {
    let region = 256 * MIB;
    let device = Buffer::new(Kind::Device, region)?;
    let mut reference = Buffer::new(Kind::Pinned, region)?;
    hip::fill(reference.host_mut());
    let stream = Stream::new()?;
    println!("host,direction,bytes_per_copy,copies_per_fence,bytes_per_fence,samples,p50_ms,p95_ms,wall_GB_s,mean_issue_ms");
    for kind in [Kind::Pageable, Kind::RegisteredWatch] {
        let mut host = Buffer::new(kind, region)?;
        for upload in [true, false] {
            for (chunk, depth) in [
                (256 * 1024, 1),
                (256 * 1024, 128),
                (8 * MIB, 1),
                (8 * MIB, 32),
                (64 * MIB, 1),
                (64 * MIB, 4),
            ] {
                let total = chunk * depth;
                host.host_mut()[..total].copy_from_slice(&reference.host()[..total]);
                stream.copy(&device, 0, &reference, 0, total)?;
                stream.wait()?;
                let mut times = Vec::new();
                let mut issue = 0.;
                for i in 0..n + 3 {
                    for j in 0..depth {
                        let k = j * chunk;
                        let token = (i + j) as u8;
                        reference.host_mut()[k] = token;
                        if upload {
                            host.host_mut()[k] = token;
                        } else {
                            host.host_mut()[k] = !token;
                            stream.copy(&device, k, &reference, k, 1)?;
                        }
                    }
                    stream.wait()?;
                    host.reset_watch()?;
                    let start = Instant::now();
                    for j in 0..depth {
                        let k = j * chunk;
                        if upload {
                            stream.copy(&device, k, &host, k, chunk)?;
                        } else {
                            stream.copy(&host, k, &device, k, chunk)?;
                        }
                    }
                    let queued = hip::ms(start);
                    stream.wait()?;
                    if i >= 3 {
                        times.push(hip::ms(start));
                        issue += queued;
                    }
                }
                if upload {
                    host.host_mut()[..total].fill(0);
                    stream.copy(&host, 0, &device, 0, total)?;
                    stream.wait()?;
                }
                if host.host()[..total] != reference.host()[..total] {
                    return Err("streaming data mismatch".into());
                }
                println!(
                    "{},{},{chunk},{depth},{total},{n},{:.3},{:.3},{:.3},{:.3}",
                    kind.name(),
                    if upload { "H2D" } else { "D2H" },
                    percentile(&times, 50),
                    percentile(&times, 95),
                    total as f64 * n as f64 / 1e6 / times.iter().sum::<f64>(),
                    issue / n as f64
                );
            }
        }
    }
    Ok(())
}

// Equal-size independent transfers. Serial and concurrent trials have the
// same two physical buffers in each domain, with no producer/consumer alias.
fn duplex(n: usize) -> Result<()> {
    let size = 128 * MIB;
    let mut input = Buffer::new(Kind::RegisteredWatch, size)?;
    let output = Buffer::new(Kind::RegisteredWatch, size)?;
    let mut expected = Buffer::new(Kind::Pinned, size)?;
    let up_device = Buffer::new(Kind::Device, size)?;
    let down_device = Buffer::new(Kind::Device, size)?;
    let up = Stream::new()?;
    let down = Stream::new()?;
    hip::fill(input.host_mut());
    for (dst, &src) in expected.host_mut().iter_mut().zip(input.host()) {
        *dst = !src;
    }
    println!("mode,H2D_bytes,D2H_bytes,frame,elapsed_ms");
    for bytes in [64 * MIB, size] {
        let mut rows = Vec::new();
        for frame in 0..n + 4 {
            for i in 0..4 {
                let mode = (i + frame) % 4;
                let upload = mode != 1;
                let download = mode != 0;
                let tag = (4 * frame + i + 1) as u32;
                input.host_mut()[..4].copy_from_slice(&tag.to_le_bytes());
                expected.host_mut()[..4].copy_from_slice(&(!tag).to_le_bytes());
                // Prime the immutable source outside the measurement. Change
                // one token per trial so a stale consumer is detectable.
                if frame == 0 && i == 0 {
                    down.copy(&down_device, 0, &expected, 0, bytes)?;
                } else {
                    down.copy(&down_device, 0, &expected, 0, 4)?;
                }
                down.wait()?;
                let start = Instant::now();
                if upload {
                    up.copy(&up_device, 0, &input, 0, bytes)?;
                }
                let reader = if mode == 2 { &up } else { &down };
                if download {
                    reader.copy(&output, 0, &down_device, 0, bytes)?;
                }
                if upload {
                    up.wait()?;
                }
                if download && mode != 2 {
                    down.wait()?;
                }
                let elapsed = hip::ms(start);
                if download && output.host()[..4] != expected.host()[..4] {
                    return Err("stale duplex download".into());
                }
                if upload {
                    down.copy(&output, 0, &up_device, 0, 4)?;
                    down.wait()?;
                    if output.host()[..4] != input.host()[..4] {
                        return Err("stale duplex upload".into());
                    }
                }
                if frame >= 4 {
                    rows.push((mode, frame - 4, elapsed));
                }
            }
        }
        // Tokens vary every trial. The remainder must be identical bytewise.
        if output.host()[4..bytes] != expected.host()[4..bytes] {
            return Err("duplex download mismatch".into());
        }
        down.copy(&output, 0, &up_device, 0, bytes)?;
        down.wait()?;
        if output.host()[4..bytes] != input.host()[4..bytes] {
            return Err("duplex upload mismatch".into());
        }
        for (mode, frame, elapsed) in rows {
            let name = ["upload", "download", "serial", "concurrent"][mode];
            println!(
                "{name},{},{},{frame},{elapsed:.4}",
                usize::from(mode != 1) * bytes,
                usize::from(mode != 0) * bytes
            );
        }
    }
    Ok(())
}

// Five successive full-image epochs. The producer assigns precomputed values
// through a GPU kernel; page detection is deliberately excluded from this ceiling.
fn pipeline(n: usize) -> Result<()> {
    const SIZE: usize = 128 * MIB;
    const EPOCHS: usize = 5;
    let writer = Stream::new()?;
    let copier = Stream::new()?;
    let kernel = hip::scatter_gpu::Indexed::load()?;
    let mirror = Buffer::new(Kind::Device, SIZE)?;
    let host = Buffer::new(Kind::RegisteredWatch, SIZE)?;
    let verify = Buffer::new(Kind::Pinned, SIZE)?;
    let inputs = [
        Buffer::new(Kind::Device, SIZE)?,
        Buffer::new(Kind::Device, SIZE)?,
    ];
    let mut images = [
        Buffer::new(Kind::Pinned, SIZE)?,
        Buffer::new(Kind::Pinned, SIZE)?,
    ];
    hip::fill(images[0].host_mut());
    let (a, b) = images.split_at_mut(1);
    for (dst, src) in b[0].host_mut().iter_mut().zip(a[0].host()) {
        *dst = !*src;
    }
    for (input, image) in inputs.iter().zip(&images) {
        writer.copy(input, 0, image, 0, SIZE)?;
    }
    writer.wait()?;
    let ready: Vec<_> = (0..SIZE / (8 * MIB))
        .map(|_| Event::new())
        .collect::<Result<_>>()?;
    let consumed: Vec<_> = (0..ready.len())
        .map(|_| Event::new())
        .collect::<Result<_>>()?;
    let cases = [
        ("ready_dma", SIZE),
        ("serial_writer_dma", SIZE),
        ("serial_writer_dma", 8 * MIB),
        ("serial_writer_dma", 32 * MIB),
        ("serial_writer_dma", 64 * MIB),
        ("two_streams", 8 * MIB),
        ("two_streams", 32 * MIB),
        ("two_streams", 64 * MIB),
    ];
    println!("method,tile_bytes,sample,epochs,bytes,elapsed_ms,submit_ms");
    for sample in 0..n + 3 {
        for j in 0..cases.len() {
            let (mode, tile) = cases[(j + sample) % cases.len()];
            let initial = (sample + 1) % 2;
            copier.copy(&host, 0, &inputs[initial], 0, SIZE)?;
            copier.copy(&mirror, 0, &inputs[initial], 0, SIZE)?;
            copier.wait()?;
            let start = Instant::now();
            for epoch in 0..EPOCHS {
                let input = &inputs[(sample + epoch) % 2];
                if mode == "ready_dma" {
                    copier.copy(&host, 0, input, 0, SIZE)?;
                    continue;
                }
                for (i, off) in (0..SIZE).step_by(tile).enumerate() {
                    if mode == "two_streams" && epoch > 0 {
                        consumed[i].wait_on(&writer)?;
                    }
                    kernel.tuned(
                        &writer,
                        (&mirror, off),
                        (input, off),
                        None,
                        (4096, 4096, tile / 4096),
                    )?;
                    if mode == "two_streams" {
                        ready[i].record(&writer)?;
                        ready[i].wait_on(&copier)?;
                        copier.copy(&host, off, &mirror, off, tile)?;
                        consumed[i].record(&copier)?;
                    } else {
                        writer.copy(&host, off, &mirror, off, tile)?;
                    }
                }
            }
            let submit_ms = hip::ms(start);
            if mode == "serial_writer_dma" {
                writer.wait()?;
            } else {
                copier.wait()?;
            }
            let elapsed = hip::ms(start);
            let expected = images[(sample + EPOCHS - 1) % 2].host();
            if host.host() != expected {
                return Err(format!("{mode}: RAM mismatch"));
            }
            if mode != "ready_dma" {
                copier.copy(&verify, 0, &mirror, 0, SIZE)?;
                copier.wait()?;
                if verify.host() != expected {
                    return Err(format!("{mode}: VRAM mismatch"));
                }
            }
            if sample >= 3 {
                println!(
                    "{mode},{tile},{},{EPOCHS},{},{elapsed:.4},{submit_ms:.4}",
                    sample - 3,
                    SIZE * EPOCHS
                );
            }
        }
    }
    Ok(())
}

fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let n = args.get(1).map_or(Ok(48), |v| {
        v.parse::<usize>().map_err(|_| "invalid sample count")
    })?;
    if args.len() > 2 || !(1..=10000).contains(&n) {
        return Err("expected suite and 1..10000 samples".into());
    }
    eprintln!("HIP device: {}", hip::select_device()?);
    match args.first().map(String::as_str) {
        Some("bandwidth") => bandwidth(n),
        Some("clock") => frame::run(n, false),
        Some("optimized") => frame::run(n, true),
        Some("region") => hip::region_profile(),
        Some("streaming") => streaming(n),
        Some("duplex") => duplex(n),
        Some("pipeline") => pipeline(n),
        Some("scatter") => scatter::run(n),
        Some("scatter-cpu") => scatter_cpu::run(n),
        Some("scatter-clock") => frame::scatter_clock(n),
        _ => Err(
            "usage: transfer_profile bandwidth|streaming|duplex|pipeline|clock|optimized|region|scatter|scatter-cpu|scatter-clock [samples]".into(),
        ),
    }
}
fn main() -> std::process::ExitCode {
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            std::process::ExitCode::FAILURE
        }
    }
}
