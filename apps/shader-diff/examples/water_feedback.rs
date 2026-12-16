//! Synthetic shallow-water feedback. Each history feeds its own RGBA field
//! through height alone or the velocity sequence with or without height.
//! The test does not assume a particular dispatch order in a game frame.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};

fn main() -> Result<()> {
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));

    let mut paths = std::env::args_os().skip(1);
    let keys: &[&str] = match paths.len() {
        1 => &["a7c5e60ad381023f"],
        3 => &["9500f3f3d562eaed", "4548cef90aedb117", "a90923c87088d4db"],
        4 => &[
            "9500f3f3d562eaed",
            "4548cef90aedb117",
            "a7c5e60ad381023f",
            "a90923c87088d4db",
        ],
        _ => anyhow::bail!("expected HEIGHT or ADVECTION VELOCITY [HEIGHT] FINAL"),
    };
    let mut passes = Vec::new();
    for &key in keys {
        let path = paths
            .next()
            .ok_or_else(|| Error::msg(format!("expected container {key}")))?;
        let bytes = std::fs::read(path)?;
        ensure!(
            &blake3::hash(&bytes).to_hex()[..16] == key,
            "expected {key}"
        );
        let p = shaped(&bytes).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        passes.push((p, pipeline));
    }
    let mut failures = 0;
    println!("pattern cycle pass differing_words peak_abs signed_sum");
    for pattern in 1..=4 {
        let mut history = None;
        for cycle in 1..=128 {
            for (pass, (p, pipeline)) in passes.iter().enumerate() {
                let mut reference = world(&p.native, &p.shape, (1 << 25) | pattern);
                ensure!(reference.groups == [4, 1, 1], "expected four tiles");
                let table = reference.tables.iter().find(|t| t.slot == 0).unwrap();
                let src = reference.views[table.entries[2].unwrap()].buffer;
                let dst = reference.views.iter().find(|v| v.uav).unwrap().buffer;
                let mut gpu = reference.clone();
                if let Some((cpu_field, gpu_field)) = history.take() {
                    reference.buffers[src].bytes = cpu_field;
                    gpu.buffers[src].bytes = gpu_field;
                }
                let expected = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
                let actual =
                    host::run_with(&card, &p.shader, pipeline, &gpu).map_err(Error::msg)?;
                ensure!(
                    expected[dst].len() == 32 * 32 * 16 && actual[dst].len() == expected[dst].len()
                );
                let mut count = 0;
                let mut peak = 0f32;
                let mut signed = 0f64;
                for (a, b) in expected[dst]
                    .chunks_exact(4)
                    .zip(actual[dst].chunks_exact(4))
                {
                    let value = |v: &[u8]| f32::from_le_bytes(v.try_into().unwrap());
                    let delta = value(b) - value(a);
                    ensure!(
                        a != [0xa5; 4] && b != [0xa5; 4] && delta.is_finite(),
                        "missing or nonfinite output at {pattern}/{cycle}/{pass}"
                    );
                    count += usize::from(a != b);
                    peak = peak.max(delta.abs());
                    signed += f64::from(delta);
                }
                if count != 0 || cycle == 128 {
                    println!("{pattern} {cycle} {pass} {count} {peak} {signed}");
                }
                failures += usize::from(count != 0);
                history = Some((expected[dst].clone(), actual[dst].clone().into()));
            }
        }
    }
    let total = 4 * 128 * passes.len();
    ensure!(failures == 0, "{failures} of {total} dispatches differed");
    Ok(())
}
