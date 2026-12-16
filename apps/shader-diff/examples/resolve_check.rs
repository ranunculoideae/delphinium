//! Byte-exact checks for the standard and two-layer ray-traced material resolves.
//!
//! `cargo run --release -p shader-diff --example resolve_check -- CONTAINER [DXIL]`
//! Run on Windows with the console container and optionally a replacement DXIL file.
//! The replacement must use the translator's root signature and resource layout.
use shader_diff::{
    diff::{host, reference, shaped, world},
    oracle,
};
use std::path::PathBuf;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let input = std::fs::read(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected CONTAINER [DXIL]"))?,
    )?;
    let replacement = args.next();
    anyhow::ensure!(args.next().is_none(), "expected CONTAINER [DXIL]");
    // Both variants share the pass constants and output UAV layout checked below.
    let hash = blake3::hash(&input).to_hex();
    anyhow::ensure!(
        hash.starts_with("230256e20bfd61ab") || hash.starts_with("9a6eb0b35e956927"),
        "expected the standard or two-layer ray resolve"
    );
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    let lanes = gpu.wave_lanes().ok_or_else(|| anyhow::anyhow!("unknown device wave size"))?;
    println!("Device wave lanes {lanes:?}");
    shaders::emit::set_host_max_wave(lanes.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let mut p = shaped(&input).map_err(anyhow::Error::msg)?;
    if let Some(path) = replacement {
        p.shader.dxil = std::fs::read(path)?;
    }
    println!("DXIL {}", blake3::hash(&p.shader.dxil));
    oracle::set(Some(oracle::on(false)));
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;

    // These seeds populate the resolve queue in diff::world. Pass 2 writes
    // the two material buffers. Passes 4 through 6 write screen pixels.
    let mut failures = 0;
    let mut checked = 0;
    for seed in 1..=20 {
        let queued = world(&p.native, &p.shape, (1 << 30) | seed);
        for mode in [4, 2, 5, 6] {
            let mut w = queued.clone();
            let constants = &mut w
                .constants
                .iter_mut()
                .find(|(slot, _)| *slot == 2)
                .ok_or_else(|| anyhow::anyhow!("missing resolve constants"))?
                .1;
            anyhow::ensure!(constants.get(1) == Some(&2), "missing resolve hit");
            constants[1] = mode;
            let cpu = reference(&p.native, &p.shape, &w, false).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
                "ambiguous output at seed {seed} mode {mode}"
            );
            let table = w
                .tables
                .iter()
                .find(|t| t.slot == 1)
                .ok_or_else(|| anyhow::anyhow!("missing resolve table"))?;
            let outputs: &[usize] = if mode == 2 { &[18, 20] } else { &[22] };
            let mut writes = 0;
            for &entry in outputs {
                let i = table
                    .entries
                    .get(entry)
                    .copied()
                    .flatten()
                    .and_then(|v| w.views.get(v))
                    .ok_or_else(|| anyhow::anyhow!("missing output at entry {entry}"))?
                    .buffer;
                let before = &w.buffers[i].bytes;
                let changed = before
                    .chunks_exact(4)
                    .zip(cpu.buffers[i].chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                anyhow::ensure!(
                    changed > 0,
                    "no output at seed {seed} mode {mode} entry {entry}"
                );
                writes += changed;
            }
            checked += writes;
            let mut errors = 0;
            for run in 1..=2 {
                let gpu_result =
                    host::run_with(&gpu, &p.shader, &pipe, &w).map_err(anyhow::Error::msg)?;
                anyhow::ensure!(gpu_result.len() == cpu.buffers.len(), "wrong buffer count");
                for (i, (a, b)) in cpu.buffers.iter().zip(&gpu_result).enumerate() {
                    anyhow::ensure!(a.len() == b.len(), "wrong length for buffer {i}");
                    if a.as_slice() == b.as_slice() {
                        continue;
                    }
                    let Some(offset) = a.iter().zip(b).position(|(x, y)| x != y) else {
                        unreachable!("different buffers of equal length")
                    };
                    eprintln!(
                        "seed {seed} mode {mode} run {run} buffer {i} byte {offset} expected {:02x} got {:02x}",
                        a[offset], b[offset]
                    );
                    errors += 1;
                }
            }
            println!(
                "seed {seed} mode {mode} changed {writes} mismatching buffers over two runs {errors}"
            );
            failures += errors;
        }
    }
    println!("checked {checked} changed words");
    anyhow::ensure!(failures == 0, "{failures} mismatching buffer comparisons");
    Ok(())
}
