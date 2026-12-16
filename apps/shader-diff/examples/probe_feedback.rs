//! Stress repeated spatial filtering by feeding the 56-byte output records
//! back to the matching input. This assumes no particular frame schedule.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{Kind, host, rounding_step, shaped, world};
use std::sync::Arc;

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected a shader container"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "09b5889f51b2bf19",
        "expected CS_IrradianceCache_SpatialFilter"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let mut witnessed = false;
    for pattern in 0..12 {
        let mut reference = world(&p.native, &p.shape, 15);
        let record_buffer = |uav| {
            reference
                .views
                .iter()
                .find(|v| v.kind == Kind::Structured(56) && v.uav == uav)
                .map(|v| v.buffer)
                .ok_or_else(|| Error::msg("missing probe records"))
        };
        let src = record_buffer(false)?;
        let dst = record_buffer(true)?;
        ensure!(
            src != dst && reference.buffers[src].bytes.len() == reference.buffers[dst].bytes.len()
        );
        // Vary the first 18 half values, preserving the rest of each record.
        for (j, record) in Arc::make_mut(&mut reference.buffers[src].bytes)
            .chunks_exact_mut(56)
            .enumerate()
        {
            for (i, h) in record[..36].chunks_exact_mut(2).enumerate() {
                let bits = 0x3000u16 + ((i * 79 + j * (1 + pattern * 79)) % 3072) as u16;
                h.copy_from_slice(&bits.to_le_bytes());
            }
        }
        reference.buffers[dst].bytes = reference.buffers[src].bytes.clone();
        let mut truncated = reference.clone();
        let mut gpu = reference.clone();
        let mut initial = 0;
        for step in 1..=32 {
            let x = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
            let y = rounding_step(&p.native, &truncated, true).map_err(Error::msg)?;
            let control = rounding_step(&p.native, &reference, true).map_err(Error::msg)?;
            let mut actual =
                host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            ensure!(
                x[dst].as_slice() == actual[dst],
                "probe mismatch at pattern {pattern} step {step}"
            );
            let differences = |other: &[u8]| {
                x[dst]
                    .chunks_exact(56)
                    .zip(other.chunks_exact(56))
                    .map(|(a, b)| {
                        a[..36]
                            .chunks_exact(2)
                            .zip(b[..36].chunks_exact(2))
                            .filter(|(a, b)| a != b)
                            .count()
                    })
                    .sum::<usize>()
            };
            let drift = differences(&y[dst]);
            let fresh = differences(&control[dst]);
            if step == 1 {
                initial = drift;
            }
            if step == 32 {
                println!("pattern {pattern} initial {initial} repeated {drift} fresh {fresh}");
                witnessed |= drift > initial && drift > 2 * fresh;
            }
            reference.buffers[dst].bytes = x[dst].clone();
            truncated.buffers[dst].bytes = y[dst].clone();
            gpu.buffers[dst].bytes = std::mem::take(&mut actual[dst]).into();
            for history in [&mut reference, &mut truncated, &mut gpu] {
                history.buffers[src].bytes = history.buffers[dst].bytes.clone();
            }
        }
    }
    ensure!(
        witnessed,
        "inputs no longer expose propagation of RTZ error"
    );
    Ok(())
}
