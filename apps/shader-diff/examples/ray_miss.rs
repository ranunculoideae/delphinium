//! Check the far V-buffer ID in CS_RayMiss independently of material resolve.
//! A synthetic queue supplies the pixel. Frame bindings remain unknown.
use anyhow::{Context, ensure};
use shader_diff::{
    diff::{World, host, run_console, shaped, world},
    oracle,
};
use std::sync::Arc;

fn buffer(w: &World, slot: u8, entry: usize) -> anyhow::Result<usize> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == slot)
        .context("missing ray miss table")?;
    let view = table
        .entries
        .get(entry)
        .copied()
        .flatten()
        .context("missing ray miss entry")?;
    Ok(w.views[view].buffer)
}

fn put(w: &mut World, slot: u8, entry: usize, byte: usize, value: u32) -> anyhow::Result<()> {
    let i = buffer(w, slot, entry)?;
    Arc::make_mut(&mut w.buffers[i].bytes)
        .get_mut(byte..byte + 4)
        .context("short ray miss input")?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}

fn main() -> anyhow::Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .context("expected 06bb6e728c7c99bf container")?;
    let input = std::fs::read(path)?;
    ensure!(
        blake3::hash(&input)
            .to_hex()
            .starts_with("06bb6e728c7c99bf"),
        "unexpected ray miss program"
    );
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    oracle::set(Some(oracle::on(false)));
    let p = shaped(&input).map_err(anyhow::Error::msg)?;
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut w = world(&p.native, &p.shape, 35);
    w.groups = [1; 3];
    let constants = &mut w
        .constants
        .iter_mut()
        .find(|(slot, _)| *slot == 2)
        .context("missing pass constants")?
        .1;
    constants.copy_from_slice(&[1, 0, 0, 0]);
    // One queued pixel at (14, 0). Use the tag and three packed fields
    // from the far V-buffer discrepancy at record 14 of seed 1040.
    const X: usize = 14;
    const RECORD: usize = 12 * X;
    for (entry, byte, value) in [
        (7, 0, 0),
        (5, 0, 1),
        (9, 0, 0),
        (10, 0, X as u32),
        (3, RECORD + 4, 0xfffe03ff),
        (3, RECORD + 8, 0x0ffff800),
    ] {
        put(&mut w, 1, entry, byte, value)?;
    }
    for (entry, format, channels) in [(11, 20, 1), (13, 77, 4)] {
        let idx = buffer(&w, 1, entry)?;
        let b = &mut w.buffers[idx];
        let d = b.image.as_mut().context("missing image")?;
        d.width = 29;
        d.height = 29;
        d.depth = 0;
        d.max_mip = 0;
        d.last_level = 0;
        d.format = format; // R32_UINT screen tag and RGBA32_FLOAT output.
        d.dst_sel = if channels == 1 {
            [4, 0, 0, 1]
        } else {
            [4, 5, 6, 7]
        };
        b.bytes = vec![0; 29 * 29 * 4 * channels].into();
    }
    put(&mut w, 1, 11, X * 4, 0xc05c77b6)?;
    let output = buffer(&w, 1, 13)?;
    let hit = w.buffers[buffer(&w, 1, 3)?].address + RECORD as u64;
    // Producer seed 1040, table 0 entry 20. The low five bits of
    // (node << 3) | 6 repeat after four 64-byte layout shifts.
    const ELEMENTS: [(u32, u32); 4] = [
        (30, 0xbec3f860),
        (6, 0x3e937640),
        (14, 0xbf841e70),
        (22, 0x3f7f27b6),
    ];
    for (id, word) in ELEMENTS {
        put(&mut w, 0, 20, id as usize * 4, word)?;
    }
    let mut baseline = None;
    for (selected, original) in ELEMENTS {
        let lookup = w.buffers[buffer(&w, 0, 20)?].address + selected as u64 * 4;
        // Original table word, the fallback value (-1000), then +1 as half.
        for word in [original, 0xe3d0, 0x3c00] {
            put(&mut w, 0, 20, selected as usize * 4, word)?;
            for packed in [0xf8003c00, (selected << 27) | 0x3c00] {
                put(&mut w, 1, 3, RECORD, packed)?;
                let c = run_console(&p.native, &w).map_err(anyhow::Error::msg)?;
                ensure!(
                    c.raced.is_empty() && c.unstreamed.is_empty(),
                    "ambiguous miss result"
                );
                let id = packed >> 27;
                let ran = |pc| c.took.ran.contains(&pc);
                ensure!(
                    ran(0x3f8) && c.took.read.contains(&hit) && ran(0x50c) && ran(0x5948),
                    "incomplete miss path"
                );
                ensure!(
                    ran(0x51c) == (id == 31)
                        && ran(0x670) == (id == selected)
                        && c.took.read.contains(&lookup) == (id == selected),
                    "unexpected lookup for ID {id}"
                );
                for run in 1..=2 {
                    let actual =
                        host::run_with(&gpu, &p.shader, &pipe, &w).map_err(anyhow::Error::msg)?;
                    ensure!(actual.len() == c.buffers.len(), "buffer count mismatch");
                    for (i, (a, b)) in c.buffers.iter().zip(actual).enumerate() {
                        ensure!(
                            a.as_slice() == b.as_slice(),
                            "table {word:x} ID {id} run {run} buffer {i} mismatch"
                        );
                    }
                }
                let value = f32::from_le_bytes(c.buffers[output][X * 16..X * 16 + 4].try_into()?);
                let changes =
                    id == selected && (word == 0x3c00 || (word == original && selected != 30));
                ensure!(
                    value.is_finite()
                        && value != 0.0
                        && (value != *baseline.get_or_insert(value)) == changes,
                    "unexpected miss output {value}"
                );
                println!("element {selected} table {word:08x} ID {id} output {value}");
            }
        }
        put(&mut w, 0, 20, selected as usize * 4, original)?;
    }
    Ok(())
}
