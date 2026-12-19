//! Compare the original ACES LUT failures with one parameter change at a time.
//! Pass an SGD5 archive containing the eight LUT programs. These diagnostics
//! leave the ordinary verification verdicts and their inputs intact.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{self, AgreementStats, Prepared, World};
use std::sync::Arc;

const KEYS: [&str; 8] = [
    "0a7786dbdb402c02",
    "1a0a305c61e851fe",
    "1f4ca3208920a79e",
    "474db64ab6b90210",
    "58ff7d703cd65090",
    "705dcca53f3f0188",
    "c381deaed1adb29e",
    "f5f3e7a4fd114860",
];

fn controls(
    w: &mut World,
    scale: bool,
    range: Option<(f32, f32)>,
    gamma: Option<f32>,
) -> Result<usize> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == 1)
        .ok_or_else(|| anyhow::anyhow!("missing LUT table"))?;
    let index = |entry: usize| -> Result<usize> {
        let view = table
            .entries
            .get(entry)
            .copied()
            .flatten()
            .ok_or_else(|| anyhow::anyhow!("missing view {entry}"))?;
        Ok(w.views[view].buffer)
    };
    let (params, output, constants) = (index(0)?, index(1)?, index(2)?);
    ensure!(w.buffers[params].bytes.len() >= 376 && w.buffers[constants].bytes.len() >= 16);
    if scale {
        // The largest dispatch here has two groups of 16 threads along X.
        // Linear/log shapers also subtract word 3 and divide by word 2.
        let cb = Arc::make_mut(&mut w.buffers[constants].bytes);
        cb[..4].copy_from_slice(&(1.0f32 / 31.0).to_le_bytes());
        cb[8..12].copy_from_slice(&1.0f32.to_le_bytes());
        cb[12..16].copy_from_slice(&0.0f32.to_le_bytes());
    }
    let data = Arc::make_mut(&mut w.buffers[params].bytes);
    if let Some((low, high)) = range {
        // (channel - low) / (high - low) after the color transform.
        data[0x10c..0x110].copy_from_slice(&low.to_le_bytes());
        data[0x110..0x114].copy_from_slice(&high.to_le_bytes());
    }
    if let Some(power) = gamma {
        // exp2(gamma * log2(max(Y, 0))) in the luminance branch.
        data[0x120..0x124].copy_from_slice(&power.to_le_bytes());
    }
    Ok(output)
}

fn main() -> Result<()> {
    let archive = std::fs::read(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| anyhow::anyhow!("expected SGD5 path"))?,
    )?;
    let adapter = || shaders::emit::host::adapter(false).map_err(Error::msg);
    let hosts = [adapter()?, adapter()?];
    shaders::emit::set_host_max_wave(hosts[0].wave_lanes().map_or(0, |l| l.1));
    let mut seen = std::collections::BTreeSet::new();
    for record in loader::game::sgd5::records(&archive) {
        if !record
            .name
            .is_some_and(|n| n.starts_with("postfx_aces:CS_Bake"))
        {
            continue;
        }
        let bytes = record
            .unpack()
            .ok_or_else(|| anyhow::anyhow!("invalid LUT record"))?;
        let key = blake3::hash(&bytes).to_hex()[..16].to_owned();
        if !KEYS.contains(&key.as_str()) || !seen.insert(key.clone()) {
            continue;
        }
        let diff::Shaped {
            native,
            shape,
            shader,
        } = diff::shaped(&bytes).map_err(Error::msg)?;
        let mut p = Prepared {
            native,
            shape,
            shader,
            runs: vec![],
        };
        for seed in [3, 7, 14, 15] {
            let base = diff::world(&p.native, &p.shape, seed);
            for (mode, scale, range, gamma) in [
                ("original", false, None, None),
                ("scale", true, None, None),
                ("range", false, Some((0., 1.)), None),
                ("gamma", false, None, Some(1.)),
                ("combined", true, Some((0., 1.)), Some(1.)),
                // The minimum is also a clamp before the color transform.
                // Exercise cancellation when that same minimum is subtracted.
                ("floor", true, Some((0.01, 1.)), Some(1.)),
                ("wide", true, Some((0.01, 100.)), Some(1.)),
                ("power", true, Some((0.01, 100.)), Some(0.45)),
            ] {
                let mut w = base.clone();
                let out = controls(&mut w, scale, range, gamma)?;
                let c = diff::reference(&p.native, &p.shape, &w, false).map_err(Error::msg)?;
                // Exclude untouched texels. Track nonfinite reference channels separately.
                let mut rgb = 0;
                let mut finite = 0;
                for (old, new) in w.buffers[out]
                    .bytes
                    .chunks_exact(16)
                    .zip(c.buffers[out].chunks_exact(16))
                {
                    if old == new {
                        continue;
                    }
                    for b in new[..12].chunks_exact(4) {
                        rgb += 1;
                        finite += usize::from(f32::from_le_bytes(b.try_into()?).is_finite());
                    }
                }
                p.runs = vec![(w, Ok(c))];
                let mut stats = AgreementStats::default();
                let verdict = p.verdict_with_stats(&hosts, || {}, |_| {}, &mut stats);
                let (status, detail) = verdict.said();
                println!(
                    "{key}\t{seed}\t{mode}\t{status}\t{finite}/{rgb}\t{detail}{}",
                    stats.detail()
                );
                ensure!(
                    !matches!(status, "host-failed" | "failed" | "unsupported"),
                    "{detail}"
                );
            }
        }
    }
    ensure!(
        seen.len() == KEYS.len(),
        "found only {} LUT programs",
        seen.len()
    );
    Ok(())
}
