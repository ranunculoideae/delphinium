//! Isolate feedback in the first float3 of smh_sim wave records (seed 6).
//! Run with the original 1ea7e2dbf731c8dc container.
mod spline;
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, run_console, shaped, world};
use std::sync::Arc;

fn peak(a: &[u8], b: &[u8]) -> Result<f64> {
    let mut max = 0f64;
    for (x, y) in a.chunks_exact(36).zip(b.chunks_exact(36)) {
        for j in [0, 4, 8] {
            let f = |v: &[u8]| f32::from_le_bytes(v[j..j + 4].try_into().unwrap());
            if x[j..j + 4] == y[j..j + 4] {
                continue;
            }
            let delta = f64::from(f(x)) - f64::from(f(y));
            ensure!(delta.is_finite(), "nonfinite vector difference");
            max = max.max(delta.abs());
        }
    }
    Ok(max)
}

fn main() -> Result<()> {
    let bytes = std::fs::read(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("expected CONTAINER"))?,
    )?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == spline::KERNELS[1][1],
        "unexpected wave kernel"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let draw = |w: &shader_diff::diff::World| {
        host::run_with(&card, &p.shader, &pipeline, w).map_err(Error::msg)
    };
    let mut console = world(&p.native, &p.shape, 6);
    let i = spline::output(&console)?;
    ensure!(
        run_console(&p.native, &console)
            .map_err(Error::msg)?
            .raced
            .is_empty(),
        "raced seed"
    );
    let mut gpu = console.clone();
    let mut restored = console.clone();
    println!("step\tpeak\treset_peak\tinherited_peak\trestored_peak\tchanged_records");
    for step in 1..=256 {
        let reference = rounding_step(&p.native, &console, false).map_err(Error::msg)?;
        let r = &reference[i];
        let h = draw(&gpu)?.swap_remove(i);
        ensure!(draw(&gpu)?[i] == h, "unstable GPU output at step {step}");
        let reset = draw(&console)?.swap_remove(i);
        let mut fixed = draw(&restored)?.swap_remove(i);
        ensure!(
            [h.len(), reset.len(), fixed.len()] == [r.len(); 3],
            "output length mismatch"
        );
        // The store at 0xa18 covers bytes 24..32. Preserve the
        // high half of the second word, which is not a conversion result.
        let mut changed = 0;
        for (a, b) in fixed.chunks_exact_mut(36).zip(r.chunks_exact(36)) {
            changed += usize::from(a[24..30] != b[24..30]);
            a[24..30].copy_from_slice(&b[24..30]);
        }
        println!(
            "{step}\t{:e}\t{:e}\t{:e}\t{:e}\t{changed}",
            peak(&h, r)?,
            peak(&reset, r)?,
            peak(&h, &reset)?,
            peak(&h, &fixed)?
        );
        console.buffers[i].bytes = r.clone();
        gpu.buffers[i].bytes = Arc::new(h);
        restored.buffers[i].bytes = Arc::new(fixed);
    }
    Ok(())
}
