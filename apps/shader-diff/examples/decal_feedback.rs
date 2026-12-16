//! Replay both independent 8x8 decal histories and a control dispatch
//! from the reference state. All six G-buffer textures use float storage.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, probe_buffers, shaped, world};

fn delta(x: &[u8], y: &[u8]) -> String {
    assert_eq!(x.len(), y.len());
    let mut peak = 0f32;
    let mut sum = 0f64;
    let mut count = 0;
    for (a, b) in x.chunks_exact(4).zip(y.chunks_exact(4)) {
        let d =
            f32::from_le_bytes(a.try_into().unwrap()) - f32::from_le_bytes(b.try_into().unwrap());
        assert!(d.is_finite());
        if d != 0.0 {
            count += 1;
        }
        peak = peak.max(d.abs());
        sum += f64::from(d);
    }
    format!("{count} {peak:e} {sum:e}")
}

fn main() -> Result<()> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "expected CONTAINER DXIL");
    let bytes = std::fs::read(&args[0])?;
    let hash = blake3::hash(&bytes).to_hex();
    let key = &hash[..16];
    ensure!(
        matches!(key, "c4183d3cbee28e8e" | "e4a9f58e3acfcf7b"),
        "expected a projected decal resolve"
    );
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let mut p = shaped(&bytes).map_err(Error::msg)?;
    let first = if shaders::spill::is_spilled(&p.native) {
        16
    } else {
        0
    };
    shaders::emit::as_replaced(&mut p.shader, &p.native.layout, first, None);
    p.shader.dxil = std::fs::read(&args[1])?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    println!(
        "shader case step entry history_count history_peak history_sum control_count control_peak control_sum inherited_count inherited_peak inherited_sum"
    );
    for case in 1..=4 {
        let mut reference = world(&p.native, &p.shape, (1 << 25) | case);
        let mut gpu = reference.clone();
        let table = reference.tables.iter().find(|t| t.slot == 1).unwrap();
        let indices = (6..12)
            .map(|entry| reference.views[table.entries[entry].unwrap()].buffer)
            .collect::<Vec<_>>();
        for step in 1..=32 {
            let expected = probe_buffers(&p.native, &reference).map_err(Error::msg)?;
            let control =
                host::run_with(&card, &p.shader, &pipeline, &reference).map_err(Error::msg)?;
            let actual = host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            for (entry, &i) in (6..12).zip(&indices) {
                println!(
                    "{key} {case} {step} {entry} {} {} {}",
                    delta(&actual[i], &expected[i]),
                    delta(&control[i], &expected[i]),
                    delta(&actual[i], &control[i])
                );
                reference.buffers[i].bytes = expected[i].clone();
                gpu.buffers[i].bytes = actual[i].clone().into();
            }
        }
    }
    Ok(())
}
