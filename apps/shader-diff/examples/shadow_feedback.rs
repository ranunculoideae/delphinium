//! Stress repeated shadow filtering by returning only the written tile to the
//! source atlas. The neighboring tiles stay unchanged. This synthetic loop
//! measures sensitivity to feedback independently of the game's frame graph.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
use std::sync::Arc;

fn set_pattern(data: &mut Arc<Vec<u8>>, value: impl Fn(u32) -> u32) {
    for (i, word) in Arc::make_mut(data).chunks_exact_mut(4).enumerate() {
        word.copy_from_slice(&value(i as u32).to_le_bytes());
    }
}

fn error(tile: &[u8], reference: &[u8], width: usize) -> (i32, i32, i32) {
    let mut sum = 0;
    let mut absolute = 0;
    let mut peak = 0;
    for y in 0..8 {
        for x in 0..8 {
            let sample = |data: &[u8]| {
                let byte = data[4 * (16 * y + x * width / 8)];
                if width == 8 {
                    byte
                } else {
                    (byte >> (x % 2 * 4)) & 15
                }
            };
            let delta = i32::from(sample(tile)) - i32::from(sample(reference));
            sum += delta;
            absolute += delta.abs();
            peak = peak.max(delta.abs());
        }
    }
    (sum, absolute, peak)
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected CONTAINER"))?;
    let bytes = std::fs::read(path)?;
    let hash = blake3::hash(&bytes).to_hex();
    let width = match &hash[..16] {
        "a7ea75e2653e54d1" => 8,
        "0ea6fac38d096770" => 4,
        _ => anyhow::bail!("expected an LDS shadow mask denoiser"),
    };
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let mut mismatches = 0;
    println!("pattern step rtz_sum rtz_abs rtz_peak control_abs gpu_abs");
    // Cases 2 and 3 write the first tile. For the eight additional
    // gradients use the depth edge from case 4 and select tile zero.
    for pattern in [2u32, 3, 5, 6, 7, 8, 9, 10, 11, 12] {
        let mut reference = world(&p.native, &p.shape, (1 << 25) | u64::from(pattern.min(4)));
        let table = reference.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| reference.views[table.entries[i].unwrap()].buffer;
        let (src, dst, map) = (at(1), at(2), at(3));
        if pattern >= 5 {
            set_pattern(&mut reference.buffers[map].bytes, |_| 256);
            set_pattern(&mut reference.buffers[src].bytes, |i| {
                (i * (pattern * 2 + 1) + pattern * 17) & 255
            });
        }
        let mut rtz = reference.clone();
        let mut gpu = reference.clone();
        for step in 1..=32 {
            let expected = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
            let truncated = rounding_step(&p.native, &rtz, true).map_err(Error::msg)?;
            let control = rounding_step(&p.native, &reference, true).map_err(Error::msg)?;
            let actual = host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            let (sum, abs, peak) = error(&truncated[dst], &expected[dst], width);
            let control_abs = error(&control[dst], &expected[dst], width).1;
            let gpu_abs = error(&actual[dst], &expected[dst], width).1;
            println!("{pattern} {step} {sum} {abs} {peak} {control_abs} {gpu_abs}");
            mismatches += usize::from(gpu_abs != 0);
            for (state, tile) in [
                (&mut reference, &expected[dst][..]),
                (&mut rtz, &truncated[dst][..]),
                (&mut gpu, &actual[dst][..]),
            ] {
                let data = Arc::make_mut(&mut state.buffers[src].bytes);
                for y in 0..8 {
                    let row = y * 64..y * 64 + width * 4;
                    ensure!(
                        tile[row.clone()]
                            .chunks_exact(4)
                            .all(|x| x[1..] == [0, 0, 0]),
                        "expected a byte per output word"
                    );
                    data[row.clone()].copy_from_slice(&tile[row]);
                }
            }
        }
    }
    ensure!(mismatches == 0, "{mismatches} dispatches differed");
    Ok(())
}
