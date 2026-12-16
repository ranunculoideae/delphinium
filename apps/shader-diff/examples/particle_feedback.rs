//! Replay in-place particle records against a fresh GPU control at every step.
//! Supply the PreRenderSprite and/or PreRenderTrail containers.
use anyhow::{Context, Error, Result, ensure};
use shader_diff::{
    diff::{self, World, host},
    oracle,
};
use std::{path::PathBuf, sync::Arc};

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

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).map(PathBuf::from).collect();

    ensure!(!args.is_empty(), "expected particle containers");
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    oracle::set(Some(oracle::on(false)));

    for path in args {
        let bytes = std::fs::read(path)?;
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let entry = match key {
            "c9da71da40af2e28" => 9,
            "77095215a4b360e5" => 7,
            _ => anyhow::bail!("unknown particle container {key}"),
        };
        let p = diff::shaped(&bytes).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        let run = |w: &World| host::run_with(&card, &p.shader, &pipeline, w).map_err(Error::msg);
        let mut counts = [0usize; 32];
        for seed in 1..=16 {
            let mut reference = diff::world(&p.native, &p.shape, seed);
            let mut feedback = reference.clone();
            let out = buffer(&reference, 1, entry)?;
            for (step, count) in counts.iter_mut().enumerate() {
                let c = diff::run_console(&p.native, &reference).map_err(Error::msg)?;
                ensure!(
                    c.raced.iter().all(|&(b, _)| b != out),
                    "excluded words at {key} {seed} {step}"
                );
                let control = run(&reference)?;
                let mut actual = run(&feedback)?;
                ensure!(actual == control, "inherited error at {key} {seed} {step}");
                ensure!(actual.len() == c.buffers.len(), "buffer count changed");
                for (b, (x, y)) in c.buffers.iter().zip(&actual).enumerate() {
                    if x[..] == y[..] {
                        continue;
                    }
                    ensure!(
                        b == out && x.len() == y.len() && x.len() % 4 == 0,
                        "unexpected buffer {b} at {key} {seed} {step}"
                    );
                    for (i, (a, z)) in x.chunks_exact(4).zip(y.chunks_exact(4)).enumerate() {
                        if a == z {
                            continue;
                        }
                        let offset = i * 4 % 164;
                        ensure!(
                            offset == 88 || entry == 9 && matches!(offset, 72 | 76 | 92),
                            "unexpected offset {offset} at {key} {seed} {step}"
                        );
                        for (r, h) in a.chunks_exact(2).zip(z.chunks_exact(2)) {
                            let r = u16::from_le_bytes(r.try_into()?);
                            let h = u16::from_le_bytes(h.try_into()?);
                            ensure!(
                                r == h
                                    || (r & 0x7c00 != 0x7c00
                                        && r.checked_sub(1) == Some(h)
                                        && (r ^ h) & 0x8000 == 0),
                                "unexpected half {r:x} -> {h:x} at {key} {seed} {step} offset {offset}"
                            );
                        }
                        *count += 1;
                    }
                }
                reference.buffers[out].bytes = Arc::clone(&c.buffers[out]);
                feedback.buffers[out].bytes = Arc::new(std::mem::take(&mut actual[out]));
            }
        }
        println!("{key} differing packed words per update {counts:?}");
    }
    Ok(())
}
