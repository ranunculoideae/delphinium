//! Replay pose updates with the original byte offsets and with 16-byte
//! records aligned to the same field boundaries. Pass a directory of
//! archive containers named by their 16-digit program keys plus .dxbc.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
use std::sync::Arc;

// All differences are byte counts except position, which counts records.
fn changed(x: &[u8], y: &[u8]) -> usize {
    assert_eq!(x.len(), y.len());
    x.iter().zip(y).filter(|(a, b)| a != b).count()
}

fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("expected directory"))?,
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    println!(
        "key seed mode output_offset step changed rtz inherited position gpu_inherited gpu_vs_rtz"
    );
    for key in ["0102eac428002832", "da1656ad2910e4c7", "d3e44e754b3eb6aa"] {
        let bytes = std::fs::read(dir.join(format!("{key}.dxbc")))?;
        ensure!(
            &blake3::hash(&bytes).to_hex()[..16] == key,
            "wrong container for {key}"
        );
        let p = shaped(&bytes).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        for seed in 1..=20 {
            let mut base = world(&p.native, &p.shape, seed);
            base.groups = [1; 3];
            let table = base.tables.iter().find(|t| t.slot == 0).unwrap();
            let input = base.views[table.entries[21].unwrap()].buffer;
            let out = base.views[table.entries[36].unwrap()].buffer;
            let constants = &base.constants[0].1;
            // The fourth constant selects a 336-byte descriptor. Its
            // destination is a byte offset into the raw pose buffer.
            let field = constants[3] as usize * 336 + 252;
            let offset =
                u32::from_le_bytes(base.buffers[input].bytes[field..field + 4].try_into()?);
            let first = rounding_step(&p.native, &base, false).map_err(Error::msg)?;
            if first[out] == base.buffers[out].bytes {
                println!("idle {key} {seed}");
                continue;
            }
            ensure!(
                offset as usize + 16 <= base.buffers[out].bytes.len(),
                "invalid output offset"
            );
            for (mode, start) in [("original", offset), ("aligned", offset & !15)] {
                let mut reference = base.clone();
                Arc::make_mut(&mut reference.buffers[input].bytes)[field..field + 4]
                    .copy_from_slice(&start.to_le_bytes());
                let mut truncated = reference.clone();
                let mut gpu = reference.clone();
                for step in 1..=32 {
                    let r = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
                    let t = rounding_step(&p.native, &truncated, true).map_err(Error::msg)?;
                    // Both controls start from the current reference state.
                    let fresh = rounding_step(&p.native, &reference, true).map_err(Error::msg)?;
                    let mut g =
                        host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
                    let reset = host::run_with(&card, &p.shader, &pipeline, &reference)
                        .map_err(Error::msg)?;
                    // The position loads read the first two words of each
                    // record. Compare these separately from the packed halves.
                    let pos = r[out][start as usize..]
                        .chunks_exact(16)
                        .zip(t[out][start as usize..].chunks_exact(16))
                        .filter(|(a, b)| a[..8] != b[..8])
                        .count();
                    println!(
                        "{key} {seed} {mode} {start} {step} {} {} {} {pos} {} {}",
                        changed(&r[out], &reference.buffers[out].bytes),
                        changed(&r[out], &t[out]),
                        changed(&t[out], &fresh[out]),
                        changed(&g[out], &reset[out]),
                        changed(&g[out], &t[out])
                    );
                    reference.buffers[out].bytes = r[out].clone();
                    truncated.buffers[out].bytes = t[out].clone();
                    gpu.buffers[out].bytes = Arc::new(std::mem::take(&mut g[out]));
                }
            }
        }
    }
    Ok(())
}
