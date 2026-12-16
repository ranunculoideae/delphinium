//! Pass the depth-of-field neighborhood boundary container. Check the
//! packed output, including rows fed by explicitly inactive wave lanes.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;

fn main() {
    let b = std::fs::read(std::env::args_os().nth(1).expect("expected CONTAINER")).unwrap();
    assert_eq!(&blake3::hash(&b).to_hex()[..16], "f8a6133bfedc5759");
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&b).unwrap();
    let pipeline = host::pipeline(&card, &p.shader, None).unwrap();
    for pattern in 0..68 {
        let seed = if pattern < 64 { 3 } else { pattern - 63 };
        let mut w = world(&p.native, &p.shape, (1 << 25) + seed as u64);
        let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| w.views[t.entries[i].unwrap()].buffer;
        let (image, list, counts, alloc) = (at(1), at(3), at(2), at(4));
        let mut expected = w.buffers[list].bytes.as_ref().clone();
        let pixels = Arc::make_mut(&mut w.buffers[image].bytes);
        if pattern < 64 {
            pixels.fill(0);
            pixels[pattern * 4..pattern * 4 + 4].copy_from_slice(&1f32.to_le_bytes());
        }
        let hot = |i: usize| f32::from_le_bytes(pixels[i * 4..i * 4 + 4].try_into().unwrap()) > 0.5;
        let mut n = 0usize;
        for i in 0..64usize {
            let (x, y) = (i % 8, i / 8);
            if hot(i)
                || !(0..64usize).any(|j| hot(j) && x.abs_diff(j % 8) <= 1 && y.abs_diff(j / 8) <= 1)
            {
                continue;
            }
            for j in 0..9 {
                let word = (((y * 3 + j / 3) << 19) | ((x * 3 + j % 3) << 3)) as u32;
                let dst = (seed * 2 + n) * 16;
                for b in expected[dst..dst + 16].chunks_exact_mut(4) {
                    b.copy_from_slice(&word.to_le_bytes());
                }
                n += 1;
            }
        }
        let cpu = run_console(&p.native, &w).unwrap();
        let gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
        for (index, mut want) in [
            (list, expected),
            (counts, w.buffers[counts].bytes.as_ref().clone()),
            (alloc, w.buffers[alloc].bytes.as_ref().clone()),
        ] {
            if index != list {
                let pos = if index == counts { 44 } else { 64 };
                want[pos..pos + 4].copy_from_slice(&(n as u32).to_le_bytes());
            }
            assert!(
                cpu.buffers[index][..] == want,
                "reference pattern {pattern} buffer {index} count {n}"
            );
            assert!(
                gpu[index] == want,
                "GPU pattern {pattern} buffer {index} count {n}"
            );
        }
    }
    println!("passed all 68 patterns");
}
