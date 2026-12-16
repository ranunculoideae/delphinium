//! Replay the far V-buffer miss through compatible CS_RaytracingResolve programs.
//! Pass unpacked containers. This tests console-side reads and stores in isolation.
use anyhow::{Context, Result, ensure};
use shader_diff::diff::{Place, Word, shaped, took, world};
use std::sync::Arc;

fn check(bytes: &[u8]) -> Result<()> {
    let p = shaped(bytes).map_err(anyhow::Error::msg)?;
    let field = |entry, lo, width| {
        let word = Word::Field {
            place: Place::Table { slot: 1, entry },
            byte: 0,
        };
        p.shape
            .fields
            .iter()
            .any(|f| (f.0, f.1, f.2) == (word, lo, width))
    };
    let hit = (5..=7)
        .find(|&i| field(i, 16, 11) || field(i, 0, 15) && field(i, 0, 10))
        .context("missing packed hit fields")?;
    // The signs material can exit before reading the hit on the first seed.
    for seed in [3, 19] {
        let mut w = world(&p.native, &p.shape, (1 << 30) | seed);
        w.groups = [1; 3];
        let view = w
            .tables
            .iter()
            .find(|t| t.slot == 1)
            .and_then(|t| t.entries.get(hit as usize))
            .copied()
            .flatten()
            .context("missing hit descriptor")?;
        let b = w.views[view].buffer;
        let addr = w.buffers[b].address;
        let mut replay = |first: u32| -> Result<_> {
            let dst = Arc::make_mut(&mut w.buffers[b].bytes)
                .get_mut(..12)
                .context("short hit buffer")?;
            for (dst, x) in dst.chunks_exact_mut(4).zip([first, 0xfffe03ff, 0x0ffff800]) {
                dst.copy_from_slice(&x.to_le_bytes());
            }
            took(&p.native, &p.shape, &w).map_err(anyhow::Error::msg)
        };
        let a = replay(0xf0003c00)?;
        let b = replay(0xf8003c00)?;
        ensure!(a.stored.is_empty() && b.stored.is_empty(), "store on miss");
        ensure!(
            a.ran == b.ran && a.steps == b.steps && a.read == b.read && a.length == b.length,
            "execution or reads changed with bit 27"
        );
        if (0..3).all(|i| a.read.contains(&(addr + i * 4))) {
            let hash = blake3::hash(bytes).to_hex();
            println!("{} entry {hit} seed {seed} steps {}", &hash[..16], a.length);
            return Ok(());
        }
    }
    anyhow::bail!("neither seed read the full record")
}

fn main() -> Result<()> {
    shaders::emit::set_host_max_wave(64);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let mut count = 0;
    for path in std::env::args_os().skip(1) {
        check(&std::fs::read(&path)?).with_context(|| format!("{path:?}"))?;
        count += 1;
    }
    ensure!(count > 0, "expected resolve containers");
    println!("{count} programs read both records without stores");
    Ok(())
}
