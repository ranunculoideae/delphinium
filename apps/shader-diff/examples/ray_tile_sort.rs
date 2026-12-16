//! Check CS_SortRayTiles independently of the interpreter's atomic ordering.
//! Pass the archive container and the default replacement DXIL. Omit the
//! DXIL to exercise the translation. Check both scatters, including ties.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, ray_tile_sort, shaped, world};
use std::sync::Arc;

const CAPACITY: usize = 1024;
const GROUPS: usize = 32;
const COUNTS: [usize; 21] = [
    0, 1, 2, 31, 32, 33, 63, 64, 65, 127, 128, 129, 253, 254, 255, 256, 257, 511, 512, 513, 1024,
];

fn keys(bytes: &[u8], count: usize) -> Vec<u32> {
    bytes
        .chunks_exact(16)
        .take(count)
        .map(|item| u32::from_le_bytes(item[..4].try_into().unwrap()))
        .collect()
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let bytes = std::fs::read(
        args.next()
            .ok_or_else(|| Error::msg("expected CONTAINER [DXIL]"))?,
    )?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "a1bf269d5b19f025",
        "expected CS_SortRayTiles"
    );
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let mut p = shaped(&bytes).map_err(Error::msg)?;
    ensure!(
        ray_tile_sort(&p.native.code, &p.shape),
        "unexpected tile sort layout"
    );
    if let Some(path) = args.next() {
        let first = if shaders::spill::is_spilled(&p.native) { 16 } else { 0 };
        shaders::emit::as_replaced(&mut p.shader, &p.native.layout, first, None);
        p.shader.dxil = std::fs::read(path)?;
    }
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    for tied in [false, true] {
        for count in COUNTS {
            let mut w = world(&p.native, &p.shape, 1);
            let index = |slot, entry: usize| {
                let t = w.tables.iter().find(|t| t.slot == slot).unwrap();
                w.views[t.entries[entry].unwrap()].buffer
            };
            let [params, counts, a, b] = [index(0, 101), index(1, 0), index(1, 1), index(1, 2)];
            let cb = Arc::make_mut(&mut w.buffers[params].bytes);
            cb[0x970..0x974].copy_from_slice(&(CAPACITY as u32).to_le_bytes());
            cb[0x974..0x978].copy_from_slice(&1u32.to_le_bytes());
            for record in Arc::make_mut(&mut w.buffers[counts].bytes)
                .chunks_exact_mut(32)
                .take(GROUPS)
            {
                record[..4].copy_from_slice(&(count as u32).to_le_bytes());
            }
            for buffer in [a, b] {
                let data = Arc::make_mut(&mut w.buffers[buffer].bytes);
                *data = data
                    .iter()
                    .copied()
                    .cycle()
                    .take(GROUPS * CAPACITY * 16)
                    .collect();
            }
            // Keep each word unique even when all keys collide in one bin.
            let data = Arc::make_mut(&mut w.buffers[b].bytes);
            for (i, item) in data.chunks_exact_mut(16).take(count).enumerate() {
                let x = if tied {
                    64
                } else {
                    (i as u32 * 71 + 11) % 254 + 1
                };
                let word = (x << 24) | ((255 - x) << 16) | i as u32;
                item[..4].copy_from_slice(&word.to_le_bytes());
            }
            let mut input = keys(data, count);
            input.sort_unstable();
            w.groups = [GROUPS as u32, 1, 1];
            let result = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
            for (j, buffer) in result.iter().enumerate() {
                let before = &w.buffers[j].bytes;
                let label = format!("count {count}, tied {tied}, buffer {j}");
                if j != a && j != b {
                    ensure!(buffer[..] == before[..], "unexpected write in {label}");
                    continue;
                }
                let mut output = keys(buffer, count);
                let shift = if j == a { 16 } else { 24 };
                let byte = |word: u32| (word >> shift) & 255;
                ensure!(
                    output.windows(2).all(|p| byte(p[0]) >= byte(p[1])),
                    "wrong byte order in {label}"
                );
                output.sort_unstable();
                ensure!(input == output, "lost or duplicated key in {label}");
                // The console's global thread index makes groups 1..31 idle.
                let end = count * 16;
                ensure!(
                    buffer[end..] == before[end..],
                    "write past active list in {label}"
                );
                for i in (0..end).step_by(16) {
                    ensure!(
                        buffer[i + 4..i + 16] == before[i + 4..i + 16],
                        "changed payload at {i} in {label}"
                    );
                }
            }
        }
    }
    println!(
        "Both scatter passes matched for {} dispatches",
        COUNTS.len() * 2
    );
    Ok(())
}
