//! Replay the six heap maintenance shaders against expected heap layouts.
//! Pass one or more archive containers. Check the reference once and the
//! selected GPU eight times per input, including the rejected allocation.
use shader_diff::diff::{Shaped, host, run_console, shaped, world};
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
        let free_requests = match key {
            "8bb272e763f76148" | "91caf91cfd11d512" => true,
            "39998898c90889b2" | "c042a10ed3428758" | "d89ff746914b8cf7" | "e5d3e62bd4dfc1fb" => {
                false
            }
            _ => panic!("unexpected heap shader {key}"),
        };
        let Shaped {
            native,
            shader,
            shape,
        } = shaped(&b).unwrap();
        let p = host::pipeline(&card, &shader, None).unwrap();
        for (s, extra) in (1..=4usize).flat_map(|s| [(s, false), (s, true)]) {
            let seed = s as u64 + if extra { 1 << 25 } else { 0 };
            let w = world(&native, &shape, seed);
            let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
            let at = |i: usize| w.views[t.entries[i].unwrap()].buffer;
            let cpu = run_console(&native, &w).unwrap();

            let orig = |i| &w.buffers[at(i)].bytes[..];
            for rep in 0..=8 {
                let gpu = if rep == 0 {
                    None
                } else {
                    Some(host::run_with(&card, &shader, &p, &w).unwrap())
                };
                let buf = |i| {
                    if let Some(ref g) = gpu {
                        &g[at(i)][..]
                    } else {
                        &cpu.buffers[at(i)][..]
                    }
                };
                let word = |i, o: usize| u32::from_le_bytes(buf(i)[o..o + 4].try_into().unwrap());
                if !extra {
                    for i in 0..t.entries.len() - 1 {
                        // The console reads LDS byte 8 without a prior write on
                        // rejection. Only its first bucket is indeterminate here.
                        // The GPU must leave every bucket unchanged.
                        if rep == 0 && i == 3 {
                            assert_eq!(&buf(i)[4..], &orig(i)[4..]);
                            continue;
                        }
                        assert!(
                            buf(i) == orig(i),
                            "{key} seed {seed} run {rep} modified buffer {i}"
                        );
                    }
                } else if free_requests {
                    // Case three joins across page boundaries. Case four
                    // collapses eight pages into one block.
                    let pages = 1 << (s - 1);
                    if s == 4 {
                        assert_eq!(word(0, 256), 126);
                        assert_eq!(word(0, 2288), 126);
                        for i in 1..8 {
                            assert_eq!(word(1, i * 4), u32::MAX);
                        }
                    } else {
                        for i in 0..pages {
                            let base = 256 + i * 256;
                            let start = if i > 0 && s == 3 { base - 64 } else { base };
                            let size = if start == base { 6 } else { 10 };
                            assert_eq!(word(0, start), size);
                            assert_eq!(word(0, base + 112), size);
                            assert_eq!(
                                &buf(0)[base + 128..base + 192],
                                &orig(0)[base + 128..base + 192]
                            );
                        }
                    }
                } else {
                    // The split leaves two payload units plus header and
                    // footer at the high end of the original free block.
                    let n = [0, 4, 16, 64, 84][s];
                    let dst = 3968 - n * 16;
                    for i in [dst - 16, 3968] {
                        assert_eq!(word(2, i), 0x81000000 | n as u32);
                        assert_eq!(
                            word(2, i + 4),
                            if i == 3968 { 0xf0070000 } else { s as u32 * 4 }
                        );
                    }
                    assert_eq!(word(2, 4032), 0x1000002);
                    assert_eq!(word(2, 8240), n as u32);
                    assert_eq!(word(2, 8256 + n * 16), n as u32);
                    assert_eq!(&buf(2)[dst..3968], &orig(2)[8256..8256 + n * 16]);
                    assert_eq!(word(3, 12), 3984);
                    assert_eq!(word(3, 32), 8240);
                    match key {
                        "39998898c90889b2" => assert_eq!(word(4, 4 * s), dst as u32 / 2),
                        "e5d3e62bd4dfc1fb" => {
                            assert_eq!(word(4, 800 * s + 16), dst as u32);
                            assert_eq!(word(5, 64 * s + 8), dst as u32 / 64);
                        }
                        _ => assert_eq!(word(4, 4 * s), dst as u32),
                    }
                }
            }
        }
        println!("ok {key}");
    }
}
