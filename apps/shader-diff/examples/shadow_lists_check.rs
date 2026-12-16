//! Pass CS_WriteRTClassificationResults and the replacement DXIL.
//! Cover all 16-bit tile words and all combinations of the four option bits.
//! An optional third argument selects one combination for a smaller run.
use shader_diff::diff::{host, shaped, world};
use std::sync::Arc;
fn main() {
    let mut args = std::env::args_os().skip(1);
    let b = std::fs::read(args.next().expect("expected CONTAINER DXIL")).unwrap();
    assert_eq!(&blake3::hash(&b).to_hex()[..16], "4e9b58cc637d9272");
    let dxil = std::fs::read(args.next().expect("expected DXIL")).unwrap();
    let options = match args.next() {
        Some(arg) => {
            let value: u32 = arg.to_str().unwrap().parse().expect("expected an option number from 0 to 15");
            assert!(value < 16, "expected an option number from 0 to 15");
            value..value + 1
        }
        None => 0..16,
    };
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&b).unwrap();
    let mut hand = p.shader.clone();
    shaders::emit::as_replaced(&mut hand, &p.native.layout, 0, None);
    hand.dxil = dxil;
    let programs = [&p.shader, &hand].map(|s| (s, host::pipeline(&card, s, None).unwrap()));
    let mut w = world(&p.native, &p.shape, (1 << 25) + 4);
    let at = |slot, entry: usize| {
        let t = w.tables.iter().find(|t| t.slot == slot).unwrap();
        w.views[t.entries[entry].unwrap()].buffer
    };
    let words = at(0, 60);
    let cb = at(1, 3);
    // Use all 1,101 slots, including a partial second group. Multiplication
    // by an odd number permutes the low 16 bits, mixing classes in each wave.
    for opts in options {
        let flags = (opts & 3) << 22 | (opts & 4) << 16 | (opts & 8) << 4;
        Arc::make_mut(&mut w.buffers[cb].bytes)[..4].copy_from_slice(&flags.to_le_bytes());
        for batch in 0..60 {
            let bytes = Arc::make_mut(&mut w.buffers[words].bytes);
            for tile in 0..1101 {
                let x = ((batch * 1101 + tile) as u32 * 40503) & 0xffff;
                let start = (2202 + tile) * 16;
                bytes[start..start + 4].copy_from_slice(&x.to_le_bytes());
            }
            let mut expected = bytes.clone();
            // Direct class lookup indexed by bits 1, 10, 11 and 15.
            let primary = [1, 0, 6, 4, 10, 9, 15, 13, 7, 0, 8, 4, 16, 9, 17, 13];
            for group in 0..2 {
                let mut counts = [0usize; 25];
                for tile in group * 1024..1101.min((group + 1) * 1024) {
                    let start = (2202 + tile) * 16;
                    let x = u32::from_le_bytes(bytes[start..start + 4].try_into().unwrap());
                    if x & 1 == 0 {
                        continue;
                    }
                    let i = (x >> 1 & 1) | (x >> 9 & 6) | (x >> 12 & 8);
                    let mut q = opts & 3;
                    if opts & 4 != 0 && x & 64 != 0 {
                        q = q.saturating_sub(1);
                    }
                    if opts & 8 != 0 {
                        q = (q + (x >> 4 & 1) + (x >> 5 & 1)).min(2);
                    }
                    let value = (x << 16) | ((tile as u32 / 64) << 8) | (tile as u32 % 64);
                    for c in [primary[i as usize], 22 + q as usize] {
                        if c >= 25 {
                            continue;
                        }
                        let dst = ((3 + c) * 1101 + group * 1024 + counts[c]) * 16;
                        counts[c] += 1;
                        for word in expected[dst..dst + 16].chunks_exact_mut(4) {
                            word.copy_from_slice(&value.to_le_bytes());
                        }
                    }
                }
            }
            for (j, (s, pipeline)) in programs.iter().enumerate() {
                let out = host::run_with(&card, s, pipeline, &w).unwrap();
                assert_eq!(out[words].len(), expected.len());
                if let Some(byte) = out[words].iter().zip(&expected).position(|(a, b)| a != b) {
                    panic!(
                        "program {j} options {opts} batch {batch} byte {byte} got {} expected {}",
                        out[words][byte], expected[byte]
                    );
                }
            }
        }
        println!("passed options {opts}");
    }
}
