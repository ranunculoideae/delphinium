//! Replay the one replicated luminance in CS_SetDirectionalVisibleBuffer.
//! Pass the archive container and the built DXIL with its adjacent .user file.
use anyhow::{Context, Error, Result, ensure};
use shader_diff::{
    diff::{self, World, host},
    oracle,
};
use std::{path::PathBuf, sync::Arc};

#[derive(Default)]
struct Errors {
    lower: usize,
    higher: usize,
    sum: f64,
    peak: f32,
}

impl Errors {
    fn record(&mut self, expected: f32, actual: f32) -> Result<()> {
        ensure!(
            expected.is_finite() && actual.is_finite(),
            "nonfinite luminance"
        );
        self.lower += usize::from(actual < expected);
        self.higher += usize::from(actual > expected);
        self.sum += f64::from(actual) - f64::from(expected);
        self.peak = self.peak.max((actual - expected).abs());
        Ok(())
    }
}

fn buffer(w: &World, slot: u8, entry: usize) -> Result<usize> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == slot)
        .context("missing table")?;
    let view = table
        .entries
        .get(entry)
        .copied()
        .flatten()
        .context("missing view")?;
    Ok(w.views[view].buffer)
}

fn vary_constants(w: &mut World) -> Result<()> {
    let seed = w.seed as usize;
    let sample = buffer(w, 1, 2)?;
    let x =
        f32::from_bits((((seed - 3073) % 32 + 112) as u32) << 23) * ((seed % 31 + 1) as f32 / 16.);
    Arc::make_mut(&mut w.buffers[sample].bytes)[184..188].copy_from_slice(&x.to_le_bytes());
    let lighting = buffer(w, 0, 12)?;
    let bytes = Arc::make_mut(&mut w.buffers[lighting].bytes);
    let scale = [0.0_f32, 0.0625, 1., 8., 1024., 16384., 0.0009765625, -0.25][seed % 8];
    bytes[84..88].copy_from_slice(&scale.to_le_bytes());
    for channel in 0..3 {
        let bias = [0.0_f32, 0.000001, 1., 4., 0.25, 100., -0.25, 0.5][(channel + seed / 8) % 8];
        let start = 204 + 4 * channel;
        bytes[start..start + 4].copy_from_slice(&bias.to_le_bytes());
    }
    Ok(())
}

fn luminance(b: &[u8]) -> Result<f32> {
    let b = b.get(..16).context("missing luminance")?;
    let word = &b[..4];
    ensure!(b.chunks_exact(4).all(|x| x == word), "channels differ");
    Ok(f32::from_le_bytes(word.try_into()?))
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    ensure!(args.len() == 2, "expected CONTAINER DXIL");
    let bytes = std::fs::read(&args[0])?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "413a52a2e694f25c",
        "expected CS_SetDirectionalVisibleBuffer"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    oracle::set(Some(oracle::on(false)));
    let p = diff::shaped(&bytes).map_err(Error::msg)?;
    let user = std::fs::read_to_string(args[1].with_extension("user"))?;
    let mut hand = p.shader.clone();
    shaders::emit::as_replaced(&mut hand, &p.native.layout, 0, Some(&user));
    ensure!(
        shaders::emit::unmet(&user, &hand.user_data).is_none(),
        "incompatible user data"
    );
    hand.dxil = std::fs::read(&args[1])?;
    let pipeline = |s| host::pipeline(&card, s, None).map_err(Error::msg);
    let programs = [
        ("translation", &p.shader, pipeline(&p.shader)?),
        ("replacement", &hand, pipeline(&hand)?),
    ];
    for (label, seeds) in [("ordinary", 1..=3072), ("varied", 3073..=4096)] {
        let count = seeds.clone().count();
        let mut stats = [Errors::default(), Errors::default()];
        for seed in seeds {
            let mut w = diff::world(&p.native, &p.shape, seed);
            if seed > 3072 {
                vary_constants(&mut w)?;
            }
            let out = buffer(&w, 1, 1)?;
            let c = diff::run_console(&p.native, &w).map_err(Error::msg)?;
            ensure!(c.raced.is_empty(), "excluded words at seed {seed}");
            let expected = luminance(&c.buffers[out])?;
            for ((name, s, pipeline), errors) in programs.iter().zip(&mut stats) {
                let run = || host::run_with(&card, s, pipeline, &w).map_err(Error::msg);
                let actual = run()?;
                ensure!(actual.len() == c.buffers.len(), "buffer count changed");
                ensure!(actual == run()?, "unstable {name} at {seed}");
                for (b, (x, y)) in c.buffers.iter().zip(&actual).enumerate() {
                    let first = if b == out { 16 } else { 0 };
                    ensure!(
                        x[first..] == y[first..],
                        "unexpected {name} write at {seed} buffer {b}"
                    );
                }
                errors.record(expected, luminance(&actual[out])?)?;
            }
        }
        for ((name, _, _), e) in programs.iter().zip(stats) {
            println!(
                "{label} {name} n={count} lower={} higher={} mean={:e} peak={:e}",
                e.lower,
                e.higher,
                e.sum / count as f64,
                e.peak
            );
        }
    }
    Ok(())
}
