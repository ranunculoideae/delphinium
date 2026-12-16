//! Compare WaterSim emission as whole 48-byte particles after append reordering.
//! Pass one or both archive containers and optionally a number of extra samples
//! in the first argument (each varies the frame seed of the third case).
use shader_diff::diff::{host, run_console, same, shaped, world};
use std::sync::Arc;

fn records(bytes: &[u8], count: usize) -> Vec<[u32; 12]> {
    let mut rows: Vec<_> = bytes[..count * 48]
        .chunks_exact(48)
        .map(|row| {
            std::array::from_fn(|i| u32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap()))
        })
        .collect();
    rows.sort_unstable_by_key(|r: &[u32; 12]| (r[0], r[1]));
    assert!(
        rows.windows(2).all(|p| p[0][..2] != p[1][..2]),
        "ambiguous horizontal position"
    );
    rows
}

fn main() {
    let mut paths = std::env::args_os().skip(1).peekable();
    let extra = paths.peek().and_then(|p| p.to_str()?.parse::<u32>().ok());
    if extra.is_some() {
        paths.next();
    }
    assert!(paths.peek().is_some(), "expected [SAMPLES] CONTAINER ...");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    for path in paths {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        assert!(matches!(key, "c6a4ca484a40cc64" | "fd6e1cbec58e93a9"));
        let p = shaped(&bytes).unwrap();
        let pipe = host::pipeline(&card, &p.shader, None).unwrap();
        // Keep a software-filtered control alongside the normal card verifier.
        for (device, samples) in [(false, 0), (true, 0)]
            .into_iter()
            .chain(extra.filter(|&n| n > 0).map(|n| (true, n)))
        {
            shader_diff::oracle::set(device.then(|| shader_diff::oracle::on(false)));
            let mut total = 0usize;
            let (mut higher, mut lower, mut outside) = (0, 0, 0);
            let (mut sum, mut peak) = (0f64, 0f64);
            for i in 1..=if samples == 0 { 4 } else { samples } {
                let seed = if samples == 0 { i } else { 3 };
                let mut w = world(&p.native, &p.shape, (1 << 25) + u64::from(seed));
                let at = |slot, entry: usize| {
                    let t = w.tables.iter().find(|t| t.slot == slot).unwrap();
                    w.views[t.entries[entry].unwrap()].buffer
                };
                let (out, range, cursor, scene) = (at(1, 4), at(1, 5), at(1, 6), at(0, 55));
                if samples > 0 {
                    Arc::make_mut(&mut w.buffers[scene].bytes)[0x5f0..0x5f4]
                        .copy_from_slice(&i.wrapping_mul(0x9e3779b9).to_le_bytes());
                }
                let c = run_console(&p.native, &w).unwrap();
                let g = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
                for b in [range, cursor] {
                    assert_eq!(&c.buffers[b][..], &g[b][..]);
                }
                let n = u32::from_le_bytes(g[cursor][..4].try_into().unwrap()) as usize;
                assert!(n > 0 && n <= w.buffers[out].bytes.len() / 48);
                let tail = &w.buffers[out].bytes[n * 48..];
                assert_eq!(&c.buffers[out][n * 48..], tail);
                assert_eq!(&g[out][n * 48..], tail);
                let a = records(&c.buffers[out], n);
                let b = records(&g[out], n);
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(x[..2], y[..2]);
                    assert_eq!(x[3..], y[3..]);
                    if x[2] == y[2] {
                        continue;
                    }
                    let delta = f32::from_bits(y[2]) as f64 - f32::from_bits(x[2]) as f64;
                    assert!(delta.is_finite());
                    higher += usize::from(delta > 0.);
                    lower += usize::from(delta < 0.);
                    outside += usize::from(!same(x[2], y[2], p.shape.tolerance()));
                    sum += delta;
                    peak = peak.max(delta.abs());
                }
                total += n;
            }
            println!(
                "{key} device_sampler={device} extra={samples} records={total} higher={higher} lower={lower} outside={outside} mean={} peak={peak}",
                sum / total as f64
            );
            if device {
                assert_eq!(outside, 0);
            }
        }
    }
}
