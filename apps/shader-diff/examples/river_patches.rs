//! Pass a directory containing both RiverSimPacket encoder containers,
//! named by their 16-digit keys. Compare raw packed bits, including the
//! untouched regions before and after each append.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
fn main() -> Result<()> {
    let dir = std::path::PathBuf::from(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| Error::msg("expected container directory"))?,
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    for (key, lanes) in [("01d0c7a8cab915bd", 32usize), ("6a5aa8dcd8f459e5", 64)] {
        let bytes = std::fs::read(dir.join(format!("{key}.dxbc")))?;
        ensure!(&blake3::hash(&bytes).to_hex()[..16] == key);
        let p = shaped(&bytes).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        for (seed, first, count) in [(1, 1, 1), (2, 32, 1), (3, 1, lanes / 2), (4, 31, lanes / 2)] {
            let w = world(&p.native, &p.shape, (1 << 25) | seed);
            let t = w.tables.iter().find(|t| t.slot == 0).unwrap();
            let r = rounding_step(&p.native, &w, false).map_err(Error::msg)?;
            let g = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
            for (entry, stride) in [(3, 16), (4, 4)] {
                let b = w.views[t.entries[entry].unwrap()].buffer;
                ensure!(
                    r[b].len() == 96 * stride && *r[b] == g[b],
                    "{key} seed {seed} packed output {entry}"
                );
                for (i, record) in g[b].chunks_exact(stride).enumerate() {
                    let changed = record != &w.buffers[b].bytes[i * stride..(i + 1) * stride];
                    ensure!(
                        changed == (first..first + count).contains(&i),
                        "{key} seed {seed} entry {entry} slot {i}"
                    );
                }
            }
            println!("{key} seed {seed} matched {count} patches at slot {first}");
        }
    }
    Ok(())
}
