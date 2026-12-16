//! Check in-place fire and projected decal classification independently of
//! wave scheduling. Pass one or more scalar or vector shader containers.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;

fn word(bytes: &[u8], index: usize) -> u32 {
    u32::from_le_bytes(bytes[4 * index..4 * index + 4].try_into().unwrap())
}

fn main() -> Result<()> {
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |lanes| lanes.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let args = std::env::args_os().skip(1);
    ensure!(args.len() > 0, "expected CONTAINER ...");
    for path in args {
        let bytes = std::fs::read(path)?;
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let (counter, reverse) = match key {
            "2365ac7d30dd6f0c" => (0, true),
            "4869d261ac95b961" => (0, false),
            "dbf247e6efc048df" => (1, false),
            "ea5d5c9a44e9cd1f" => (1, true),
            _ => anyhow::bail!("unexpected classification shader {key}"),
        };
        let p = shaped(&bytes).map_err(Error::msg)?;
        let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        let mut checked = 0;
        for count in [
            0usize, 1, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2047, 2048,
        ] {
            for pattern in 0..4 {
                let mut w = world(&p.native, &p.shape, 1);
                w.groups = [1; 3];
                let table = w.tables.iter().find(|t| t.slot == 1).unwrap();
                let at = |i: usize| w.views[table.entries[i].unwrap()].buffer;
                let (counts, items) = (at(counter), at(1 - counter));
                let offset = if reverse { 32 } else { 0 };
                Arc::make_mut(&mut w.buffers[counts].bytes)[offset..offset + 4]
                    .copy_from_slice(&(count as u32).to_le_bytes());
                if reverse {
                    let dims = Arc::make_mut(&mut w.buffers[at(2)].bytes);
                    dims[8..12].copy_from_slice(&64u32.to_le_bytes());
                    dims[12..16].copy_from_slice(&32u32.to_le_bytes());
                }
                let slot = |i: usize| if reverse { 2047 - i } else { i };
                let mut input = vec![0xff; 2048 * 4];
                let mut expected = Vec::new();
                for i in 0..count {
                    let value = match pattern {
                        0 => continue,
                        1 => i as u32,
                        2 if i % 3 == 1 => i as u32,
                        3 if i % 7 < 2 => (i % 13) as u32,
                        _ => continue,
                    };
                    let start = slot(i) * 4;
                    input[start..start + 4].copy_from_slice(&value.to_le_bytes());
                    expected.push(value);
                }
                expected.sort_unstable();
                w.buffers[items].bytes = input.into();
                let check = |counter: &[u8], list: &[u8]| -> Result<()> {
                    let n = word(counter, offset / 4) as usize;
                    ensure!(
                        n == expected.len(),
                        "{key} {count}/{pattern} survivor count"
                    );
                    let mut actual: Vec<_> = (0..n).map(|i| word(list, slot(i))).collect();
                    actual.sort_unstable();
                    ensure!(actual == expected, "{key} {count}/{pattern} survivors");
                    ensure!(
                        (n..2048)
                            .all(|i| word(list, slot(i)) == word(&w.buffers[items].bytes, slot(i))),
                        "{key} {count}/{pattern} write outside compacted range"
                    );
                    Ok(())
                };
                let cpu = run_console(&p.native, &w).map_err(Error::msg)?;
                check(&cpu.buffers[counts], &cpu.buffers[items])?;
                for _ in 0..4 {
                    let gpu =
                        host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
                    check(&gpu[counts], &gpu[items])?;
                    checked += 1;
                }
            }
        }
        println!("{key} passed {checked} GPU dispatches");
    }
    Ok(())
}
