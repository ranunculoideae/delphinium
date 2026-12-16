//! Replay the cutscene water decoder with independent console and GPU histories.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected decoder container"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "13bb8f0b03f87385",
        "expected 13bb8f0b03f87385"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    // Expected clipped rectangles in the four directed BUFFER_CASE worlds.
    for (seed, width, xs, ys) in [
        (1, 16, 0..8, 0..8),
        (2, 16, 11..16, 12..16),
        (3, 16, 2..16, 3..16),
        (4, 64, 0..64, 0..32),
    ] {
        let mut reference = world(&p.native, &p.shape, (1 << 25) | seed);
        let table = reference.tables.iter().find(|t| t.slot == 0).unwrap();
        let b = reference.views[table.entries[1].unwrap()].buffer;
        let mut gpu = reference.clone();
        for pass in 1..=32 {
            let expected = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
            let mut actual =
                host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            ensure!(
                *expected[b] == actual[b],
                "different image at seed {seed} pass {pass}"
            );
            ensure!(actual[b].len() == width * ys.end.max(16) * 4);
            for (i, (old, new)) in gpu.buffers[b]
                .bytes
                .chunks_exact(4)
                .zip(actual[b].chunks_exact(4))
                .enumerate()
            {
                let inside = xs.contains(&(i % width)) && ys.contains(&(i / width));
                ensure!(
                    (old != new) == inside,
                    "unexpected change mask at seed {seed} pass {pass} pixel {i}"
                );
                ensure!(f32::from_le_bytes(new.try_into().unwrap()).is_finite());
            }
            reference.buffers[b].bytes = expected[b].clone();
            gpu.buffers[b].bytes = std::sync::Arc::new(std::mem::take(&mut actual[b]));
        }
        println!(
            "seed {seed} matched 32 passes with {} changed pixels each",
            xs.len() * ys.len()
        );
    }
    Ok(())
}
