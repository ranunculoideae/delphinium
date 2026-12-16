//! Check irradiance-cache queue compaction, including packed NaNs and unused slots.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{World, host, run_console, shaped, world};

fn queue(w: &World, entry: usize) -> usize {
    let table = w.tables.iter().find(|t| t.slot == 1).unwrap();
    w.views[table.entries[entry].unwrap()].buffer
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected a shader container"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "5a51983c7d66607b",
        "expected CS_IrradianceCache_ShadeVerify"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    for (case, count) in [(1, 1), (2, 17), (3, 32), (4, 32)] {
        let w = world(&p.native, &p.shape, (1 << 25) | case);
        let slots = [13, 14, 15].map(|entry| queue(&w, entry));
        let [mut invalidated, mut pending, mut counters] =
            slots.map(|i| w.buffers[i].bytes.as_ref().clone());
        let mut next = 3usize;
        for lane in 0..count {
            if case == 4 || (case == 3 && lane % 3 == 1) {
                continue;
            }
            invalidated[16 * lane..16 * lane + 16].fill(0xff);
            let id = lane as u32;
            for (i, value) in [id, 0, id, id].into_iter().enumerate() {
                let offset = 16 * next + 4 * i;
                pending[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            next += 1;
        }
        counters[72..76].copy_from_slice(&(next as u32).to_le_bytes());
        let reference = run_console(&p.native, &w).map_err(Error::msg)?;
        ensure!(
            reference.raced.is_empty(),
            "ambiguous writes in case {case}"
        );
        let gpu = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
        for (i, expected) in slots.into_iter().zip([invalidated, pending, counters]) {
            ensure!(
                reference.buffers[i].as_slice() == expected,
                "reference case {case} buffer {i}"
            );
            ensure!(gpu[i] == expected, "GPU case {case} buffer {i}");
        }
        println!(
            "case {case} matched {} appends from {count} lanes",
            next - 3
        );
    }
    Ok(())
}
