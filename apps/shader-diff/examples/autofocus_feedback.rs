//! Pass the original autofocus .dxbc. Feed back only focus history, then
//! compare against a GPU dispatch starting from the current reference state.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
use std::sync::Arc;

fn state(b: &[u8]) -> [f32; 2] {
    [0, 4].map(|i| f32::from_le_bytes(b[i..i + 4].try_into().unwrap()))
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("expected autofocus .dxbc"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "2bfdc19dc1f25b3a",
        "wrong autofocus container"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    for seed in 1..=4 {
        let mut cpu = world(&p.native, &p.shape, (1 << 25) | seed);
        ensure!(cpu.groups == [1; 3]);
        let t = cpu.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| cpu.views[t.entries[i].unwrap()].buffer;
        let (image, h, a, b) = (at(0), at(1), at(2), at(3));
        let mut gpu = cpu.clone();
        let mut peaks = [[0f32; 2]; 3];
        for step in 1..=240 {
            if step == 121 {
                for w in [&mut cpu, &mut gpu] {
                    let texel = Arc::make_mut(&mut w.buffers[image].bytes);
                    texel[..4].copy_from_slice(&2f32.to_le_bytes());
                    texel[4..8].copy_from_slice(&4f32.to_le_bytes());
                }
            }
            let r = rounding_step(&p.native, &cpu, false).map_err(Error::msg)?;
            let mut g = host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            let fresh = host::run_with(&card, &p.shader, &pipeline, &cpu).map_err(Error::msg)?;
            let [x, y, z] = [state(&r[h]), state(&g[h]), state(&fresh[h])];
            if matches!(step, 1 | 120 | 121 | 240) {
                println!("{seed} {step} ref {x:?} gpu {y:?} fresh {z:?}");
            }
            for (history, left, right) in [
                (&r[h][..], &r[a][..], &r[b][..]),
                (&g[h][..], &g[a][..], &g[b][..]),
                (&fresh[h][..], &fresh[a][..], &fresh[b][..]),
            ] {
                ensure!(
                    left[..32] == right[..32] && left[36..40] == right[36..40],
                    "lens disagreement {seed} {step}"
                );
                ensure!(left[..4] == history[..4], "lens distance {seed} {step}");
                let s = state(history);
                ensure!(s.into_iter().all(f32::is_finite));
                if step == 1 {
                    match seed {
                        1 => ensure!(s[0] > 2. && s[0] < 8.),
                        2 => ensure!(s[0] < 16. && s[0] > 8.),
                        3 => ensure!((s[0] - 8.).abs() < 1e-5 && s[1] == 0.),
                        _ => (),
                    }
                }
                if seed != 4 && matches!(step, 120 | 240) {
                    let target = if step == 120 { 8. } else { 3. };
                    ensure!(
                        (s[0] - target).abs() < 0.5,
                        "missed target {seed} {step} {s:?}"
                    );
                }
                if seed == 4 {
                    ensure!(s == [4., 0.25]);
                }
            }
            for i in 0..2 {
                for (peak, delta) in peaks
                    .iter_mut()
                    .zip([y[i] - x[i], z[i] - x[i], y[i] - z[i]])
                {
                    peak[i] = peak[i].max(delta.abs());
                }
            }
            cpu.buffers[h].bytes = Arc::clone(&r[h]);
            gpu.buffers[h].bytes = Arc::new(std::mem::take(&mut g[h]));
        }
        println!("{seed} peak [distance,velocity] total/fresh/inherited {peaks:?}");
    }
    Ok(())
}
