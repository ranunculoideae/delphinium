//! Verify the four atomic reductions in the two-group HDR luminance dispatch.
//! The ordinary race filter excludes every counter shared between groups.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{World, host, rounding_step, shaped, world};
use std::sync::Arc;

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected HDR luminance container"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "53c21e950d143cc7",
        "expected 53c21e950d143cc7"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let both = world(&p.native, &p.shape, (1 << 25) | 4);
    ensure!(both.groups == [2, 1, 1]);
    let table = both.tables.iter().find(|t| t.slot == 1).unwrap();
    let at = |i: usize| both.views[table.entries[i].unwrap()].buffer;
    let out = at(4);
    let check = |w: &World| -> Result<[u32; 4]> {
        let expected = rounding_step(&p.native, w, false).map_err(Error::msg)?;
        ensure!(expected[out][16..] == w.buffers[out].bytes[16..]);
        for run in 1..=8 {
            let actual = host::run_with(&card, &p.shader, &pipeline, w).map_err(Error::msg)?;
            ensure!(
                actual[out] == *expected[out],
                "counter buffer differed on run {run}"
            );
        }
        Ok(std::array::from_fn(|i| {
            u32::from_le_bytes(expected[out][4 * i..4 * i + 4].try_into().unwrap())
        }))
    };
    let mut merged = [0u32, 0, u32::MAX, 0];
    // Each group samples a 16-texel diagonal. Move the second diagonal to
    // the first without changing the sample scale or the shader constants.
    for offset in [0, 16] {
        let mut single = both.clone();
        single.groups[0] = 1;
        for plane in 0..4 {
            let buffer = &mut single.buffers[at(plane)];
            ensure!(buffer.bytes.len() == 32 * 32 * 4);
            for j in 0..16 {
                let src = (j + offset) * 33 * 4;
                let dst = j * 33 * 4;
                Arc::make_mut(&mut buffer.bytes)[dst..dst + 4]
                    .copy_from_slice(&both.buffers[at(plane)].bytes[src..src + 4]);
            }
        }
        let [sum, max, min, count] = check(&single)?;
        ensure!(count == 1 && max >= min);
        merged = [
            merged[0].wrapping_add(sum),
            merged[1].max(max),
            merged[2].min(min),
            merged[3] + count,
        ];
    }
    let combined = check(&both)?;
    ensure!(combined == merged, "combined {combined:?} split {merged:?}");
    println!("Matched sum, maximum, minimum and count {combined:?}");
    Ok(())
}
