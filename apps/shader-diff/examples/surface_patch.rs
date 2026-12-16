//! Compare complete water triangles with live heap textures on both surface kernels.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, run_console, shaped, world};
use std::sync::Arc;

fn records(bytes: &[u8]) -> Vec<&[u8]> {
    let mut v = bytes[44..129 * 44].chunks_exact(44).collect::<Vec<_>>();
    v.sort_unstable();
    v
}

fn main() -> Result<()> {
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let mut paths = std::env::args_os().skip(1).peekable();
    ensure!(paths.peek().is_some(), "expected water surface containers");
    for path in paths {
        let data = std::fs::read(path)?;
        let key = blake3::hash(&data).to_hex();
        let key = &key[..16];
        ensure!(
            matches!(key, "3c5dd31989876547" | "f4f7181d6c0206d6"),
            "expected a water surface shader"
        );
        let p = shaped(&data).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        for slope in [false, true] {
            let mut w = world(&p.native, &p.shape, 33554436);
            let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
            let [patch, triangles, counters] =
                [2, 7, 8].map(|i: usize| w.views[t.entries[i].unwrap()].buffer);
            ensure!(w.heap.len() == 5 && w.heap[0].is_none());
            let bytes = Arc::make_mut(&mut w.buffers[patch].bytes);
            for (offset, value) in [
                (4, 1u32),
                (8, 2),
                (12, 4),
                (52, 3),
                (48, 0x100010),
                (68, 0xfffff),
            ] {
                bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            for (index, v) in w.heap.iter().enumerate().skip(1) {
                let b = &mut w.buffers[w.views[v.unwrap()].buffer];
                let d = b.image.as_mut().unwrap();
                d.width = 16;
                d.height = 16;
                d.last_level = 0;
                d.max_mip = 0;
                d.format = 77;
                d.dst_sel = [4, 5, 6, 7];
                b.bytes = Arc::new(
                    (0..256)
                        .flat_map(|i| {
                            let value = if slope {
                                (i % 16 + i / 16 + 41 + index) as f32 / 128.
                            } else {
                                0.25
                            };
                            value.to_le_bytes().repeat(4)
                        })
                        .collect(),
                );
            }
            let c = run_console(&p.native, &w).map_err(Error::msg)?;
            ensure!(c.raced.is_empty());
            ensure!(c.buffers[counters][..8] == 128u32.to_le_bytes().repeat(2));
            let rtz = rounding_step(&p.native, &w, true).map_err(Error::msg)?;
            let expected = records(&c.buffers[triangles]);
            for _ in 0..2 {
                let gpu = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
                ensure!(gpu[counters] == *c.buffers[counters], "counter mismatch");
                let b = &gpu[triangles];
                ensure!(
                    b[..44] == c.buffers[triangles][..44]
                        && b[129 * 44..] == c.buffers[triangles][129 * 44..],
                    "unexpected writes"
                );
                let actual = records(b);
                let count = expected.iter().zip(&actual).filter(|(x, y)| x != y).count();
                ensure!(
                    count == 0 || records(&rtz[triangles]) == actual,
                    "triangle mismatch beyond RTZ"
                );
                println!(
                    "{key} slope={slope} matched 128 triangles, {count} sorted records differ before RTZ"
                );
            }
        }
    }
    Ok(())
}
