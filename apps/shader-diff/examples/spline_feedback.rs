//! `cargo run -p shader-diff --release --example spline_feedback -- CONTAINER`
//!
//! For one spline kernel, compare 32 dispatches feeding
//! back the sole writable buffer with a control reset to console state
//! before every dispatch. A difference from the control means a previous
//! step affected the current output. Inspect its growth separately.
//! The GPU path includes all host arithmetic differences, so it cannot
//! by itself identify a cause. A third GPU path replaces the three packed
//! halves with reference values after measuring the raw output each step.
//! Any difference from the unmodified GPU before replacement warrants
//! checking for propagation or unstable GPU output.
mod spline;
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, run_console, shaped, world};
use std::sync::Arc;

fn changed(a: &[u8], b: &[u8]) -> usize {
    assert_eq!(a.len(), b.len());
    a.chunks_exact(4)
        .zip(b.chunks_exact(4))
        .filter(|(x, y)| x != y)
        .count()
}

fn main() -> Result<()> {
    let file = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("expected CONTAINER"))?;
    let bytes = std::fs::read(file)?;
    let hash = blake3::hash(&bytes).to_hex();
    ensure!(
        spline::KERNELS
            .iter()
            .flatten()
            .any(|&key| key == &hash[..16]),
        "expected a checked spline kernel"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    println!(
        "seed\tstep\twritten_changes\trtz_delta\tcontrol_delta\tinherited_delta\tgpu_delta\tgpu_vs_rtz\tgpu_control_delta\tgpu_inherited_delta\trestored_halves\tgpu_vs_restored"
    );
    let mut exercised = false;
    let mut excluded = 0;
    for seed in 1..=16 {
        let mut console = world(&p.native, &p.shape, seed);
        let i = spline::output(&console)?;
        let check = run_console(&p.native, &console).map_err(Error::msg)?;
        if !check.raced.is_empty() {
            eprintln!("seed {seed} excluded, {} raced words", check.raced.len());
            excluded += 1;
            continue;
        }
        let mut truncated = console.clone();
        let mut gpu = console.clone();
        let mut restored = console.clone();
        for step in 1..=32 {
            let reference = rounding_step(&p.native, &console, false).map_err(Error::msg)?;
            let control = rounding_step(&p.native, &console, true).map_err(Error::msg)?;
            let rtz = rounding_step(&p.native, &truncated, true).map_err(Error::msg)?;
            let mut actual =
                host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            let reset =
                host::run_with(&card, &p.shader, &pipeline, &console).map_err(Error::msg)?;
            let (r, c, t, h) = (&reference[i], &control[i], &rtz[i], &actual[i]);
            exercised |= r != t;
            let mut fixed = host::run_with(&card, &p.shader, &pipeline, &restored)
                .map_err(Error::msg)?
                .swap_remove(i);
            let propagated = changed(h, &fixed);
            // The high half at byte 30 is separate from these conversions.
            let mut halves = 0;
            for (a, b) in fixed.chunks_exact_mut(36).zip(r.chunks_exact(36)) {
                for j in [24, 26, 28] {
                    halves += usize::from(a[j..j + 2] != b[j..j + 2]);
                }
                a[24..30].copy_from_slice(&b[24..30]);
            }
            restored.buffers[i].bytes = Arc::new(fixed);
            println!(
                "{seed}\t{step}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{halves}\t{propagated}",
                changed(r, &console.buffers[i].bytes),
                changed(r, t),
                changed(r, c),
                changed(t, c),
                changed(r, h),
                changed(t, h),
                changed(r, &reset[i]),
                changed(h, &reset[i])
            );
            console.buffers[i].bytes = r.clone();
            truncated.buffers[i].bytes = t.clone();
            gpu.buffers[i].bytes = Arc::new(std::mem::take(&mut actual[i]));
        }
    }
    ensure!(excluded == 0, "{excluded} seeds excluded from replay");
    ensure!(exercised, "no narrowing difference observed");
    Ok(())
}
