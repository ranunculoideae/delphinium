//! Compare the packed primary positions in standard and position-only pedestrian skinning
//! programs. Run with one or more console containers on the target GPU.
//! This is a diagnostic alongside the archive checks. It reports every
//! difference in integer coordinate units, including values that happen
//! to encode NaNs as floats. For standard variants a second pass gives secondary stores a
//! nonzero stride and compares the entire output buffer bit for bit.
use anyhow::{Context, Result, ensure};
use shader_diff::{
    diff::{self, World, host},
    oracle,
};

fn buffer(w: &World, slot: u8, index: usize) -> Result<usize> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == slot)
        .context("missing table")?;
    let view = table
        .entries
        .get(index)
        .copied()
        .flatten()
        .context("missing view")?;
    Ok(w.views[view].buffer)
}

// v_perm puts Y's low byte below X. The second dword holds Y's
// remaining two bytes and the 16-bit Z value.
fn position(bytes: &[u8]) -> [i32; 3] {
    let a = u32::from_le_bytes(bytes[..4].try_into().unwrap());
    let b = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    [
        (a >> 8) as i32,
        ((a & 255) | ((b & 65535) << 8)) as i32,
        (b >> 16) as i32,
    ]
}

fn main() -> Result<()> {
    let paths: Vec<_> = std::env::args_os().skip(1).collect();
    ensure!(!paths.is_empty(), "expected at least one console container");
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    oracle::set(Some(oracle::on(false)));
    for path in paths {
        let bytes = std::fs::read(path)?;
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let position_only = matches!(key, "53af89c0e1dccd2a" | "c0105b973dae7e43");
        ensure!(
            position_only
                || matches!(
                    key,
                    "3a79195f06d3ed85"
                        | "12eae112b559091c"
                        | "2bba29bbd7c019bc"
                        | "a1d865bdfb3559eb"
                        | "9e574a1f1ca33f54"
                        | "24f989b98dcb03f0"
                        | "a97f7e8b86eb064f"
                        | "fb332f777bae57fb"
                        | "512416d975ace48b"
                        | "ebe4e53f031f5249"
                        | "af2fa61072fabb44"
                        | "36e010b53acffd77"
                        | "a31407f77c16d796"
                ),
            "unexpected shader {key}"
        );
        let p = diff::shaped(&bytes).map_err(anyhow::Error::msg)?;
        let pipeline = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
        let (mut changed, mut different) = (0, 0);
        let (mut low, mut high, mut sum) = ([0_i32; 3], [0_i32; 3], [0_i64; 3]);
        let (mut extra_words, mut stream_diffs) = (0, 0);
        let (entry, seeds) = if position_only { (2, 128) } else { (8, 64) };
        for seed in 1..=seeds {
            let mut w = diff::world(&p.native, &p.shape, seed);
            let cb = buffer(&w, 1, entry)?;
            let constants = &w.buffers[cb].bytes;
            let flags = u32::from_le_bytes(constants[52..56].try_into()?);
            let count = u32::from_le_bytes(constants[56..60].try_into()?);
            ensure!(
                flags >> 24 == 0,
                "{key} seed {seed} uses a different packing or output"
            );
            let b = buffer(&w, 0, 24)?;
            let start = ((flags as usize) << 4) + 32;
            let end = start + 8 * count.min(w.groups[0] * 32) as usize;
            // The primary records are disjoint. The secondary stream can
            // have zero stride here. Replay it separately below.
            let cpu = diff::probe_buffers(&p.native, &w).map_err(anyhow::Error::msg)?;
            let card =
                host::run_with(&gpu, &p.shader, &pipeline, &w).map_err(anyhow::Error::msg)?;
            ensure!(cpu[b].len() == card[b].len() && cpu[b].len() == w.buffers[b].bytes.len());
            ensure!(
                end <= cpu[b].len(),
                "{key} seed {seed} position range outside view"
            );
            for offset in (start..end).step_by(8) {
                let range = offset..offset + 8;
                let a = position(&cpu[b][range.clone()]);
                let z = position(&card[b][range.clone()]);
                if a != position(&w.buffers[b].bytes[range]) {
                    changed += 1;
                }
                if a == z {
                    continue;
                }
                different += 1;
                let delta: [i32; 3] = std::array::from_fn(|i| z[i] - a[i]);
                for i in 0..3 {
                    low[i] = low[i].min(delta[i]);
                    high[i] = high[i].max(delta[i]);
                    sum[i] += i64::from(delta[i]);
                }
                println!(
                    "{key} seed {seed} word {} GPU minus reference {delta:?}",
                    offset / 4
                );
            }

            if position_only {
                continue;
            }
            // Bit 30 advances the secondary output by 12 bytes per vertex.
            // Without it, different lanes can write to the same location.
            let bytes = std::sync::Arc::make_mut(&mut w.buffers[cb].bytes);
            bytes[52..56].copy_from_slice(&(flags | (1 << 30)).to_le_bytes());
            let cpu = diff::probe_buffers(&p.native, &w).map_err(anyhow::Error::msg)?;
            let card =
                host::run_with(&gpu, &p.shader, &pipeline, &w).map_err(anyhow::Error::msg)?;
            let initial = &w.buffers[b].bytes;
            ensure!(initial.len() == cpu[b].len() && initial.len() == card[b].len());
            ensure!(initial.len() % 4 == 0, "partial output word");
            for offset in (0..initial.len()).step_by(4) {
                let range = offset..offset + 4;
                let reference = &cpu[b][range.clone()];
                let actual = &card[b][range.clone()];
                if !(start..end).contains(&offset) && reference != &initial[range] {
                    extra_words += 1;
                }
                if reference != actual {
                    stream_diffs += 1;
                    println!(
                        "{key} seed {seed} strided word {} reference {reference:02x?} GPU {actual:02x?}",
                        offset / 4
                    );
                }
            }
        }
        if !position_only {
            ensure!(
                extra_words > 0,
                "{key} wrote no words outside the primary positions"
            );
            println!(
                "{key} strided additional words {extra_words} differing words in buffer {stream_diffs}"
            );
        }
        ensure!(changed > 0, "{key} wrote no positions");
        println!(
            "{key} changed {changed} different {different} min {low:?} max {high:?} signed sum {sum:?}"
        );
    }
    Ok(())
}

#[test]
fn split_y_survives_carries_and_nan_bit_patterns() {
    assert_eq!(
        position(&[0xff, 0xff, 0xff, 0x7f, 0xff, 0x7f, 0xff, 0x7f]),
        [0x7fffff, 0x7fffff, 0x7fff]
    );
    assert_eq!(
        position(&[0, 0xff, 0xff, 0x7f, 0, 0x80, 0xff, 0x7f]),
        [0x7fffff, 0x800000, 0x7fff]
    );
}
