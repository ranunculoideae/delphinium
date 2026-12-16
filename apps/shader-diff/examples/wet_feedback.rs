//! Run PS_WaterUpdateWet repeatedly on a synthetic 8x8 float history.
//! Each step compares independent reference and GPU histories and a GPU
//! control starting from reference history. This exercises arithmetic
//! feedback. It does not establish the game's texture format or bindings.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{SIDE, Shaped, World, host, run_pixel, shaped, world};
use std::sync::Arc;

fn setup(p: &Shaped, seed: u64) -> Result<(World, usize)> {
    let mut w = world(&p.native, &p.shape, seed);
    let drawn = w.drawn.unwrap();
    let pixel = p.shape.draw.as_ref().unwrap().pixel.as_ref().unwrap();
    ensure!(
        SIDE == 8 && pixel.attributes == [(0, 1)] && w.tables[0].slot == 0,
        "unexpected wetness draw"
    );
    let table = |entry: usize| w.views[w.tables[0].entries[entry].unwrap()].buffer;
    let history = table(1);
    let constants = table(2);
    let vertices = Arc::make_mut(&mut w.buffers[drawn.vertices].bytes);
    for (triangle, vertex) in vertices.chunks_exact_mut(drawn.stride as usize).enumerate() {
        // One triangle per pixel except for the diagonal whole quads,
        // which share the UV of their first pixel, as in diff::pixels.
        let at = triangle / 3;
        let (mut x, mut y) = (at % 8, at / 8);
        if x / 2 == y / 2 {
            x &= !1;
            y &= !1;
        }
        for (uv, coord) in vertex[16..24].chunks_exact_mut(4).zip([x, y]) {
            uv.copy_from_slice(&((coord as f32 + 0.5) / 8.0).to_le_bytes());
        }
    }
    let bytes = Arc::make_mut(&mut w.buffers[constants].bytes);
    // Fixed update coefficients, no translation of the history UVs.
    for (offset, value) in [(0, 0.01f32), (4, 0.7), (24, 0.0), (28, 0.0)] {
        bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    }
    let desc = w.buffers[history].image.as_mut().unwrap();
    desc.width = 8;
    desc.height = 8;
    desc.format = 77; // 32_32_32_32_FLOAT, matching the readback stream
    desc.dst_sel = [4, 5, 6, 7];
    desc.max_mip = 0;
    desc.last_level = 0;
    let values = (0..256).map(|j| ((j * 173 + seed * 17) % 509) as f32 / 509.0);
    w.buffers[history].bytes = Arc::new(values.flat_map(f32::to_le_bytes).collect());
    Ok((w, history))
}

fn delta(a: &[u8], b: &[u8]) -> Result<String> {
    ensure!(
        a.len() == 1024 && b.len() == 1024,
        "expected 64 RGBA pixels"
    );
    let (mut count, mut peak, mut sum) = (0, 0f64, 0f64);
    for (x, y) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        let f = |v: &[u8]| f64::from(f32::from_le_bytes(v.try_into().unwrap()));
        let error = f(y) - f(x);
        ensure!(error.is_finite(), "nonfinite history");
        count += usize::from(error != 0.0);
        peak = peak.max(error.abs());
        sum += error;
    }
    Ok(format!("{count}\t{peak}\t{sum}"))
}

fn main() -> Result<()> {
    let file = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("expected CONTAINER"))?;
    let bytes = std::fs::read(file)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "3a006d62d81ca297",
        "expected PS_WaterUpdateWet"
    );
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let draw = p.shape.draw.as_ref().unwrap();
    let pipeline = host::pipeline(&card, &p.shader, Some(draw)).map_err(Error::msg)?;
    let gpu = |w: &World| {
        let mut out = host::run_with(&card, &p.shader, &pipeline, w).map_err(Error::msg)?;
        Ok::<_, Error>(std::mem::take(&mut out[w.drawn.unwrap().stream]))
    };
    println!(
        "seed\tstep\twords\tpeak\tsigned\treset_words\treset_peak\treset_signed\tinherited_words\tinherited_peak\tinherited_signed"
    );
    for seed in 1..=8 {
        let (mut reference, i) = setup(&p, seed)?;
        let mut actual = reference.clone();
        for step in 1..=128 {
            let r = run_pixel(&p.native, draw, &reference).map_err(Error::msg)?;
            ensure!(
                r.raced.is_empty(),
                "excluded words in seed {seed} step {step}"
            );
            let expected = &r.buffers[reference.drawn.unwrap().stream];
            let reset = gpu(&reference)?;
            let result = gpu(&actual)?;
            ensure!(step != 1 || reset == result, "unstable initial draw");
            println!(
                "{seed}\t{step}\t{}\t{}\t{}",
                delta(expected, &result)?,
                delta(expected, &reset)?,
                delta(&reset, &result)?
            );
            reference.buffers[i].bytes = expected.clone();
            actual.buffers[i].bytes = Arc::new(result);
        }
    }
    Ok(())
}
