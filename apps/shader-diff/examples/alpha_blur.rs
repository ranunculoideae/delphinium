//! Check the half-precision accumulation order of both alpha transmission
//! blurs. A control checks whether input rounding changes the result.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
use shaders::emit::validator::Validator;

fn main() -> Result<()> {
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let mut validator =
        Validator::load(Validator::default_path().as_deref()).map_err(Error::msg)?;
    let mut paths = std::env::args_os().skip(1);
    let mut differences = 0;
    for key in ["3d002bca51069e01", "f753697c1c03772b"] {
        let path = paths
            .next()
            .ok_or_else(|| Error::msg(format!("expected container {key}")))?;
        let bytes = std::fs::read(path)?;
        ensure!(
            &blake3::hash(&bytes).to_hex()[..16] == key,
            "expected {key}"
        );
        let p = shaped(&bytes).map_err(Error::msg)?;
        validator
            .validate(&mut p.shader.dxil.clone())
            .map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        for pattern in 0usize..16 {
            let mut w = world(&p.native, &p.shape, 8);
            w.groups = [1; 3];
            let at = |slot, entry: usize| {
                let table = w.tables.iter().find(|t| t.slot == slot).unwrap();
                w.views[table.entries[entry].unwrap()].buffer
            };
            let (params, scale, flags, src, dst) =
                (at(1, 0), at(0, 38), at(1, 3), at(1, 1), at(1, 2));
            for (index, offset, value) in [
                (params, 0, 8u32),
                (params, 4, 8),
                (scale, 0, 1f32.to_bits()),
                (scale, 4, 1f32.to_bits()),
                (flags, 56, 0),
            ] {
                std::sync::Arc::make_mut(&mut w.buffers[index].bytes)[offset..offset + 4]
                    .copy_from_slice(&value.to_le_bytes());
            }
            for index in [src, dst] {
                let buffer = &mut w.buffers[index];
                let image = buffer.image.as_mut().unwrap();
                image.format = 77;
                image.width = 8;
                image.height = 8;
                image.dst_sel = [4, 5, 6, 7];
                image.max_mip = 0;
                image.last_level = 0;
                let mut data = vec![0; 8 * 8 * 16];
                if index == src {
                    for (i, word) in data.chunks_exact_mut(4).enumerate() {
                        let value = if pattern < 8 {
                            [1., 0.125, 0.5, 0.75, 0.8, 1.25, 2.5, 3.][pattern]
                        } else {
                            ((i * 37 + pattern * 31) % 257) as f32 / 128.
                        };
                        word.copy_from_slice(&value.to_le_bytes());
                    }
                }
                buffer.bytes = data.into();
            }
            let mut truncated = w.clone();
            let mut device = w.clone();
            let mut errors = 0;
            for step in 1..=32 {
                let reference = rounding_step(&p.native, &w, false).map_err(Error::msg)?;
                let rtz = rounding_step(&p.native, &truncated, true).map_err(Error::msg)?;
                let mut gpu =
                    host::run_with(&card, &p.shader, &pipeline, &device).map_err(Error::msg)?;
                ensure!(gpu[dst].len() == 1024 && reference[dst].len() == 1024);
                ensure!(
                    reference[dst]
                        .chunks_exact(16)
                        .all(|pixel| pixel[12..] == 1f32.to_le_bytes())
                );
                errors += reference[dst]
                    .chunks_exact(4)
                    .zip(gpu[dst].chunks_exact(4))
                    .filter(|(a, b)| a != b)
                    .count();
                if step == 1 {
                    ensure!(
                        reference[dst] == rtz[dst],
                        "input rounding affected pattern {pattern}"
                    );
                }
                if step == 32 {
                    let control = rounding_step(&p.native, &w, true).map_err(Error::msg)?;
                    let peak = |data: &[u8]| {
                        reference[dst]
                            .chunks_exact(4)
                            .zip(data.chunks_exact(4))
                            .map(|(a, b)| {
                                (f32::from_le_bytes(a.try_into().unwrap())
                                    - f32::from_le_bytes(b.try_into().unwrap()))
                                .abs()
                            })
                            .fold(0f32, f32::max)
                    };
                    println!(
                        "{key} pattern {pattern} differences {errors} RTZ peak {} fresh {}",
                        peak(&rtz[dst]),
                        peak(&control[dst])
                    );
                    if pattern == 15 {
                        ensure!(
                            peak(&rtz[dst]) > peak(&control[dst]),
                            "control did not exercise drift"
                        );
                    }
                }
                w.buffers[src].bytes = reference[dst].clone();
                truncated.buffers[src].bytes = rtz[dst].clone();
                device.buffers[src].bytes = std::mem::take(&mut gpu[dst]).into();
            }
            differences += errors;
        }
    }
    ensure!(
        differences == 0,
        "{differences} differences in 262,144 words"
    );
    Ok(())
}
