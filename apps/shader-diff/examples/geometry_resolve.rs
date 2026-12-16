//! Feed a checked geometry image into PS_Resolve via CPU readback.
//! Arguments are rasterizer and resolve containers in that order.
use shader_diff::diff::{Prepared, Verdict, host, reference, run_console, shaped, world};
use std::sync::Arc;
fn main() {
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let mut paths = std::env::args_os().skip(1);
    let mut load = |key: &str| {
        let bytes = std::fs::read(paths.next().expect("expected RASTERIZER RESOLVE")).unwrap();
        assert_eq!(&blake3::hash(&bytes).to_hex()[..16], key);
        shaped(&bytes).unwrap()
    };
    let raster = load("2d6bfdace895de59");
    let key = "57632f2eb0635dde";
    let resolve = load(key);
    let pipe = host::pipeline(&card, &raster.shader, None).unwrap();
    let ps = host::pipeline(&card, &resolve.shader, resolve.shape.draw.as_ref()).unwrap();
    let mut prepared = Prepared {
        native: resolve.native,
        shader: resolve.shader,
        shape: resolve.shape,
        runs: vec![],
    };
    for seed in 1..=4 {
        let source = world(&raster.native, &raster.shape, (1 << 25) + seed);
        let cpu = run_console(&raster.native, &source).unwrap();
        let gpu = host::run_with(&card, &raster.shader, &pipe, &source).unwrap();
        let inputs = source.tables.iter().find(|t| t.slot == 0).unwrap();
        let [positions, planes] = [2, 4].map(|i| source.views[inputs.entries[i].unwrap()].buffer);
        assert_eq!(&cpu.buffers[planes][..], &gpu[planes][..]);
        for flip in [false, true] {
            let mut w = world(
                &prepared.native,
                &prepared.shape,
                seed + 4 * u64::from(flip),
            );
            let at = |slot, i: usize| {
                let t = w.tables.iter().find(|t| t.slot == slot).unwrap();
                w.views[t.entries[i].unwrap()].buffer
            };
            let constants = at(0, 0);
            let [scene, pos, packed, projection, transform, extra] =
                [1, 2, 3, 4, 5, 6].map(|i| at(1, i));
            for (dst, src) in [(pos, positions), (packed, planes)] {
                let mut img = source.buffers[src].image.unwrap();
                img.base = w.buffers[dst].address;
                w.buffers[dst].image = Some(img);
                w.buffers[dst].bytes = gpu[src].clone().into();
            }
            // Move the same 8x8 crop to the origin of each horizontal 32x32 plane.
            // The last patch crosses the clip edge and covers only half the draw.
            let raw = Arc::make_mut(&mut w.buffers[packed].bytes);
            let shift = if seed == 4 { 12 } else { 8 };
            for y in 0..8 {
                for plane in 0..3 {
                    let dst = 4 * (y * 96 + plane * 32);
                    let src = dst + 4 * (8 * 96 + shift);
                    raw.copy_within(src..src + 32, dst);
                }
            }
            for k in [constants, scene, projection, transform, extra] {
                Arc::make_mut(&mut w.buffers[k].bytes).fill(0);
            }
            let mut put = |k: usize, i: usize, x: u32| {
                Arc::make_mut(&mut w.buffers[k].bytes)[i..i + 4].copy_from_slice(&x.to_le_bytes())
            };
            for i in 0..4 {
                put(
                    projection,
                    416 + 20 * i,
                    if flip && i < 2 {
                        (-1f32).to_bits()
                    } else {
                        1f32.to_bits()
                    },
                );
                put(transform, 20 * i, 1f32.to_bits());
            }
            for i in [80, 84] {
                put(transform, i, 32);
            }
            for (i, f) in [
                (8, 1f32),
                (16, 1.),
                (32, 1.),
                (48, 1.),
                (68, 32.),
                (72, 32.),
                (76, 1. / 32.),
                (80, 1. / 32.),
            ] {
                put(scene, i, f.to_bits());
            }
            let r = reference(&prepared.native, &prepared.shape, &w, false).unwrap();
            let out = host::run_with(&card, &prepared.shader, &ps, &w).unwrap();
            let index = w.drawn.unwrap().stream;
            // Four RGBA targets, one RG target, then depth.
            let bytes = &r.buffers[index];
            assert_eq!(bytes.len(), out[index].len());
            let (mut lower, mut higher, mut sum, mut peak) = (0, 0, 0f64, 0f64);
            for (i, (a, b)) in bytes
                .chunks_exact(4)
                .zip(out[index].chunks_exact(4))
                .enumerate()
            {
                if a == b {
                    continue;
                }
                // Windows AMD also rounds the last pixel of MRT3.x up one ULP.
                if i == 63 * 19 + 12 {
                    let before = f32::from_le_bytes(a.try_into().unwrap());
                    let after = f32::from_le_bytes(b.try_into().unwrap());
                    assert!(before.is_finite() && after == before.next_up());
                    eprintln!("seed={seed} flip={flip} MRT3.x {before} -> {after}");
                    continue;
                }
                assert!(matches!(i % 19, 16 | 17), "unexpected change at word {i}");
                let delta = f32::from_le_bytes(b.try_into().unwrap()) as f64
                    - f32::from_le_bytes(a.try_into().unwrap()) as f64;
                assert!(delta.is_finite() && delta != 0.);
                if delta > 0. {
                    higher += 1
                } else {
                    lower += 1
                }
                sum += delta;
                peak = peak.max(delta.abs());
            }
            eprintln!(
                "seed={seed} flip={flip} lower={lower} higher={higher} sum={sum:e} peak={peak:e}"
            );
            prepared.runs.push((w, Ok(r)));
        }
    }
    let result = prepared.verdict(std::slice::from_ref(&card));
    assert!(
        matches!(
            result,
            Verdict::Equal {
                seeds: 8,
                dropped: 0,
                noisy: 0,
                raced: 0,
                written: 8512,
                console: 8512,
                ..
            } | Verdict::Regrouped {
                seeds: 8,
                dropped: 0,
                dwords: 8,
                written: 8512
            }
        ),
        "{result:?}"
    );
    let (kind, detail) = result.said();
    println!("{key}\t{kind}\t@0x0\t{detail}");
}
