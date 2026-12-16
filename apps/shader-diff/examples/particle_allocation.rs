//! Replay the two static particle emitters with competing group reservations.
//! Pass the original static model and box compute containers as arguments.
use anyhow::{Error, Result, bail, ensure};
use shader_diff::{
    diff::{self, Verdict, host},
    oracle,
};

fn main() -> Result<()> {
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    oracle::set(Some(oracle::on(false)));
    let mut seen = std::collections::HashSet::new();
    for path in std::env::args_os().skip(1) {
        let bytes = std::fs::read(path)?;
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let seed = match key {
            "9662515112a3f961" => 11,
            "cd5aaf9ca7c2d8ee" => 8,
            _ => bail!("unexpected shader {key}"),
        };
        ensure!(seen.insert(key.to_owned()), "duplicate shader {key}");
        let p = diff::shaped(&bytes).map_err(Error::msg)?;
        let pipe = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        let w = diff::world(&p.native, &p.shape, seed);
        let reference = diff::run_console(&p.native, &w).map_err(Error::msg)?;
        ensure!(
            reference
                .allocations
                .as_ref()
                .is_some_and(|a| a.len() == 1 && !a[0].is_empty()),
            "{key} expected two distinct schedules"
        );
        let worlds = vec![(w, Ok(reference))];
        let mut ordinary = 0;
        let mut alternate = 0;
        // Compare one dispatch at a time so memory use stays bounded.
        for index in 0..40 {
            let verdict = diff::judge_runs(
                &worlds,
                |w| Ok(vec![host::run_with(&card, &p.shader, &pipe, w)?]),
                |_| Default::default(),
                diff::Tolerance::default(),
            );
            match verdict {
                Verdict::Equal {
                    approximate: 0,
                    noisy: 0,
                    raced: 0,
                    ..
                } => ordinary += 1,
                Verdict::AllocationOrder { alternate: 1, .. } => alternate += 1,
                other => bail!("{key} seed {seed} dispatch {index} {other:?}"),
            }
        }
        println!("{key} seed={seed} ordinary={ordinary} alternate={alternate}");
    }
    ensure!(
        !seen.is_empty(),
        "supply static model or box shader containers"
    );
    Ok(())
}
