//! Check entity fire classification with one visible pixel at every
//! viewport position. Pass the scalar or vector archive containers.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;
fn main() {
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let paths = std::env::args_os().skip(1);
    assert!(paths.len() > 0, "expected CONTAINER ...");
    for path in paths {
        let b = std::fs::read(path).unwrap();
        let hash = blake3::hash(&b).to_hex();
        let key = &hash[..16];
        assert!(matches!(key, "e5ac0f572b96838e" | "ff8fe948b132510f"));
        let p = shaped(&b).unwrap();
        let pipeline = host::pipeline(&card, &p.shader, None).unwrap();
        let mut w = world(&p.native, &p.shape, (1 << 25) + 4);
        let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| w.views[t.entries[i].unwrap()].buffer;
        let (image, list) = (at(0), at(1));
        let input = w.buffers[list].bytes.clone();
        println!(
            "{key} {} bytes",
            w.buffers.iter().map(|b| b.bytes.len()).sum::<usize>()
        );
        for y in 0..13 {
            for x in 0..19 {
                let pixels = Arc::make_mut(&mut w.buffers[image].bytes);
                pixels.fill(0);
                pixels[16 * (y * 19 + x) + 4] = 1;
                // Only the tile containing this pixel can survive. An absent
                // tile stays absent. Everything past the list must be untouched.
                let tile = ((y / 8) << 16 | x / 8) as u32;
                let mut expected = input.as_ref().clone();
                for item in expected[..24].chunks_exact_mut(4) {
                    if item != tile.to_le_bytes() {
                        item.fill(255);
                    }
                }
                let cpu = run_console(&p.native, &w).unwrap();
                let gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
                assert!(
                    cpu.buffers[list][..] == expected,
                    "reference {key} ({x}, {y})"
                );
                assert!(gpu[list][..] == expected, "GPU {key} ({x}, {y})");
            }
        }
        println!("ok {key}");
    }
}
