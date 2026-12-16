//! Pass the OBB vegetation spawn container. Compare new directions while
//! each path appends to its own list, then sample independent random seeds.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;

fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).expect("expected CONTAINER")).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "e75ab410050ae3e0");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let pipe = host::pipeline(&card, &p.shader, None).unwrap();
    let word =
        |bytes: &[u8], i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    let mut total = 0;
    let mut changed = [0; 3];
    let mut signed = [0.; 3];
    let mut magnitude = [0.; 3];
    let mut peak = [0f64; 3];
    for sample in 0..=1024u32 {
        let mut w = world(&p.native, &p.shape, (1 << 25) + 3);
        let t = w.tables.iter().find(|t| t.slot == 0).unwrap();
        let at = |i: usize| w.views[t.entries[i].unwrap()].buffer;
        let (list, batch, cursor, params) = (at(2), at(3), at(4), at(5));
        let repeat = sample == 0;
        if !repeat {
            Arc::make_mut(&mut w.buffers[params].bytes)[44..48]
                .copy_from_slice(&sample.wrapping_mul(0x9e3779b9).to_le_bytes());
        }
        let mut gpu = w.clone();
        for step in 0..if repeat { 8 } else { 1 } {
            let c = run_console(&p.native, &w).unwrap();
            let h = host::run_with(&card, &p.shader, &pipe, &gpu).unwrap();
            let first = step * 4;
            let end = first + 4;
            for i in [cursor, batch] {
                assert_eq!(&c.buffers[i][..], &h[i][..]);
            }
            assert_eq!(word(&h[cursor], 0) as usize, end);
            assert_eq!(word(&h[batch], 0), 0);
            assert_eq!(word(&h[batch], 1) as usize, end);
            for (before, after) in [
                (&w.buffers[list].bytes[..], &c.buffers[list][..]),
                (&gpu.buffers[list].bytes[..], &h[list][..]),
            ] {
                assert_eq!(&after[..first * 48], &before[..first * 48]);
                assert_eq!(&after[end * 48..], &before[end * 48..]);
                if step > 0 {
                    assert_eq!(&after[first * 48..end * 48], &after[..4 * 48]);
                }
            }
            for record in first..end {
                for field in 0..12 {
                    let i = record * 12 + field;
                    let a = word(&c.buffers[list], i);
                    let b = word(&h[list], i);
                    if !(4..7).contains(&field) {
                        assert_eq!(a, b, "sample {sample} record {record} field {field}");
                        continue;
                    }
                    let x = f32::from_bits(a) as f64;
                    let y = f32::from_bits(b) as f64;
                    assert!(x.is_finite() && y.is_finite());
                    if !repeat {
                        let j = field - 4;
                        changed[j] += usize::from(a != b);
                        signed[j] += y - x;
                        magnitude[j] += y.abs() - x.abs();
                        peak[j] = peak[j].max((y - x).abs());
                    }
                }
                if !repeat {
                    total += 1;
                }
            }
            for i in [list, batch, cursor] {
                w.buffers[i].bytes = c.buffers[i].clone();
                gpu.buffers[i].bytes = h[i].clone().into();
            }
        }
    }
    println!("{total} records, changed {changed:?}, max absolute error {peak:?}");
    println!(
        "mean signed error {:?}, mean magnitude change {:?}",
        signed.map(|x| x / total as f64),
        magnitude.map(|x| x / total as f64)
    );
}
