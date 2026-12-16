//! Check packed vehicle-light IDs, wave compaction and the untouched
//! prefix and tail of the append list. Pass the two archive containers.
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
        assert!(matches!(key, "2cfa4a6ad9ef005a" | "cf0742ec8079a6eb"));
        let p = shaped(&bytes).unwrap();
        let pipeline = host::pipeline(&card, &p.shader, None).unwrap();
        let base = world(&p.native, &p.shape, (1 << 25) + 4);
        let t = base.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| base.views[t.entries[i].unwrap()].buffer;
        let (segments, args, list) = (at(0), at(2), at(3));
        let mut took = shader_diff::diff::Took::default();
        for seed in 1..=4 {
            let w = world(&p.native, &p.shape, (1 << 25) + seed);
            took.add(&run_console(&p.native, &w).unwrap().took);
        }
        println!(
            "base {key} {:?}",
            shader_diff::fuzz::coverage(&p.native, &took)
        );
        let mut runs = 0;
        for count in [1, 31, 32, 33, 63, 64] {
            for mask in [
                0u64,
                1,
                1 << 31,
                1 << 32,
                1 << 63,
                0xaaaa_aaaa_aaaa_aaaa,
                !0,
            ] {
                let mut w = base.clone();
                w.constants.iter_mut().find(|c| c.0 == 2).unwrap().1[0] = count;
                let rows = Arc::make_mut(&mut w.buffers[segments].bytes);
                // Segment 3 has both directions, segment 1 is beyond the far cutoff.
                // Keep the last lane single-direction to leave space for the prefix.
                for (i, row) in rows.chunks_exact_mut(32).take(64).enumerate() {
                    let source = if mask & (1 << i) == 0 {
                        1
                    } else if i == 63 {
                        0
                    } else {
                        3
                    };
                    row.copy_from_slice(
                        &base.buffers[segments].bytes[32 * source..32 * (source + 1)],
                    );
                }
                let prefix = 2u32;
                Arc::make_mut(&mut w.buffers[args].bytes)[4..8]
                    .copy_from_slice(&prefix.to_le_bytes());
                Arc::make_mut(&mut w.buffers[list].bytes).fill(0xff);
                let mut expected = w.buffers[list].bytes.as_ref().clone();
                let mut n = prefix;
                for direction in [0, 1] {
                    for sample in [0, 0x8000_0000u32] {
                        for i in 0..count {
                            if mask & (1 << i) == 0 || (direction == 1 && i == 63) {
                                continue;
                            }
                            let id = sample | (direction << 16) | i;
                            let offset = n as usize * 4;
                            expected[offset..offset + 4].copy_from_slice(&id.to_le_bytes());
                            n += 1;
                        }
                    }
                }
                let mut indirect = w.buffers[args].bytes.as_ref().clone();
                indirect[4..8].copy_from_slice(&n.to_le_bytes());
                let cpu = run_console(&p.native, &w).unwrap();
                assert!(cpu.raced.is_empty());
                took.add(&cpu.took);
                let gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
                for (i, want) in [(args, indirect), (list, expected)] {
                    assert!(
                        cpu.buffers[i][..] == want,
                        "reference {key} {count} {mask:x} {i}"
                    );
                    assert!(gpu[i] == want, "GPU {key} {count} {mask:x} {i}");
                }
                runs += 1;
            }
        }
        // Cross projection, view flags and clip planes on the same six
        // segments. The alternate projection looks down negative Z.
        let view = base.views
            [base.tables.iter().find(|t| t.slot == 0).unwrap().entries[40].unwrap()]
        .buffer;
        let occlusion = key == "cf0742ec8079a6eb";
        for (flags, perspective, planes, second_depth) in [
            (0u32, false, false, false),
            (4, false, false, false),
            (0x402, false, false, false),
            (0, true, false, false),
            (0, false, true, false),
            (4, false, true, false),
            (32, false, false, true),
            (4, false, true, true),
        ] {
            if !occlusion && !perspective {
                continue;
            }
            let mut w = base.clone();
            let b = Arc::make_mut(&mut w.buffers[view].bytes);
            let mut put = |i: usize, x: u32| b[i..i + 4].copy_from_slice(&x.to_le_bytes());
            put(276, flags);
            if planes {
                put(884, 1);
                put(888, 1);
                put(952, 1);
                put(4, 1);
                put(500, 1f32.to_bits());
            }
            if second_depth {
                put(928, 1);
                put(888, 0x8000);
            }
            if perspective {
                put(280, 0);
                for chunk in Arc::make_mut(&mut w.buffers[segments].bytes)
                    .chunks_exact_mut(32)
                    .take(6)
                {
                    for j in [8, 20] {
                        chunk[j..j + 4].copy_from_slice(&(-3f32).to_le_bytes());
                    }
                }
            }
            if second_depth {
                let first = w.views[w.heap[0].unwrap()].buffer;
                let second = w.views[w.heap[1].unwrap()].buffer;
                let desc = w.buffers[first].image.unwrap();
                let dest = &mut w.buffers[second];
                dest.image = Some(shader_diff::interp::ImageDescriptor {
                    base: dest.address,
                    ..desc
                });
                let mut pixels = vec![0; 16 * 16 * 16];
                for pixel in pixels.chunks_exact_mut(16) {
                    pixel[..4].copy_from_slice(&1f32.to_le_bytes());
                }
                dest.bytes = Arc::new(pixels);
            }
            let cpu = run_console(&p.native, &w).unwrap();
            assert!(cpu.raced.is_empty());
            took.add(&cpu.took);
            let gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
            for i in [args, list] {
                assert!(
                    cpu.buffers[i][..] == gpu[i],
                    "{key} {flags:x} {perspective} {planes} {second_depth} {i}"
                );
            }
            runs += 1;
        }
        println!(
            "{key} {runs} passed {:?}",
            shader_diff::fuzz::coverage(&p.native, &took)
        );
    }
}
