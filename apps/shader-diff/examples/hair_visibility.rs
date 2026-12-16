//! Pass the two VisHair containers. Overlap segments at the same depth
//! and compare every packed visibility pixel, including the winning ID.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;
fn main() {
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let paths = std::env::args_os().skip(1);
    assert!(paths.len() > 0, "expected CONTAINER ...");
    for path in paths {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        assert!(matches!(key, "b6df66af105d8b2d" | "edc43d3e658a4b9d"));
        let p = shaped(&bytes).unwrap();
        let pipe = host::pipeline(&card, &p.shader, None).unwrap();
        for seed in 1..=4 {
            let mut w = world(&p.native, &p.shape, (1 << 25) + seed);
            let at = |slot, entry: usize| {
                let t = w.tables.iter().find(|t| t.slot == slot).unwrap();
                w.views[t.entries[entry].unwrap()].buffer
            };
            let (points, strand, out) = (at(0, 15), at(0, 21), at(1, 0));
            for count in [2usize, 8, 32] {
                let data = Arc::make_mut(&mut w.buffers[points].bytes);
                for i in 1..count {
                    data.copy_within(0..32, i * 32);
                }
                Arc::make_mut(&mut w.buffers[strand].bytes)[260..264]
                    .copy_from_slice(&(count as u32).to_le_bytes());
                let c = run_console(&p.native, &w).unwrap();
                let pixels = c.buffers[out]
                    .chunks_exact(8)
                    .filter(|s| s.iter().any(|&x| x != 0))
                    .count();
                let winner = c.buffers[out]
                    .chunks_exact(8)
                    .map(|s| u32::from_le_bytes(s[..4].try_into().unwrap()))
                    .max()
                    .unwrap();
                // The low bits encode the stream and validity. The last
                // strand must win at least one equal-depth comparison.
                assert_eq!(
                    winner,
                    ((count as u32 - 1) << 4) | if seed > 2 { 3 } else { 1 }
                );
                for rep in 0..4 {
                    let g = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
                    assert!(
                        g[out][..] == c.buffers[out][..],
                        "{key} seed={seed} strands={count} repeat={rep}"
                    );
                }
                println!("{key} seed={seed} strands={count} pixels={pixels} winner={winner}");
            }
        }
    }
}
