//! Exercise the eight unmasked glare passes with and without sample jitter.
//! Pass one or more original containers. Each runs sixteen paired angles.
//! When given multiple passes, also feed each jittered draw into the next
//! in argument order. This is a synthetic feedback stress test.
use shader_diff::diff::{host, run_pixel, shaped, world};
use std::sync::Arc;
fn main() {
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let mut paths = std::env::args_os().skip(1).peekable();
    assert!(paths.peek().is_some(), "expected glare container(s)");
    let mut history = vec![None::<(Arc<Vec<u8>>, Arc<Vec<u8>>)>; 16];
    for path in paths {
        let data = std::fs::read(path).unwrap();
        let digest = blake3::hash(&data).to_hex();
        let key = &digest[..16];
        let passes = [
            "691ab0d539b9f51e",
            "1fce7acf22f4114c",
            "09232bae5a0a5570",
            "33752667e35cad09",
            "357225cb9dbd788c",
            "839fde69821ee364",
            "736a6cca2e05cb59",
            "5760126ef26add10",
        ];
        let pass = passes
            .iter()
            .position(|&k| k == key)
            .expect("unrecognized glare pass");
        let p = shaped(&data).unwrap();
        let draw = p.shape.draw.as_ref().unwrap();
        let pipe = host::pipeline(&card, &p.shader, Some(draw)).unwrap();
        let base = world(&p.native, &p.shape, 1);
        let at = |i: usize| {
            let t = base.tables.iter().find(|t| t.slot == 1).unwrap();
            base.views[t.entries[i].unwrap()].buffer
        };
        let tex = at(0);
        let params = at(2);
        let d = base.drawn.unwrap();
        let row = draw
            .pixel
            .as_ref()
            .unwrap()
            .attributes
            .iter()
            .find(|a| a.0 == 0)
            .unwrap()
            .1 as usize
            * 16;
        // Two ramps measure each axis independently. The checkerboard makes
        // small changes visible where the fractional noise wraps around.
        let mut total = 0;
        let mut net = 0.;
        let mut absolute = 0.;
        let mut maximum = 0f64;
        for seed in 0..32 {
            let mut w = base.clone();
            let image = w.buffers[tex].image.as_mut().unwrap();
            image.format = 77;
            image.dst_sel = [4, 5, 6, 7];
            image.width = 8;
            image.height = 8;
            image.last_level = 0;
            image.max_mip = 0;
            let mut pix = Vec::new();
            for i in 0..64 {
                let x = i % 8;
                let y = i / 8;
                for f in [x as f32 / 7., y as f32 / 7., ((x + y) & 1) as f32, 1.] {
                    pix.extend_from_slice(&f.to_le_bytes());
                }
            }
            w.buffers[tex].bytes = Arc::new(pix);
            // One enabled direction, four taps, LOD zero. Keep the same UVs
            // and inputs across each control and its jittered companion.
            let a = Arc::make_mut(&mut w.buffers[params].bytes);
            for (i, f) in [
                (24, 0.125f32),
                (28, 0.125),
                (0x4e4, if seed % 2 == 0 { 0. } else { 0.75 }),
                (0x4e8, 0.),
                (0x4ec, 0.),
                (0x4f0, 4.),
                (0x4f4, 1.),
                (0x510, 0.),
                (0x514, 4.),
                (0x518, (seed / 2) as f32 * 0.37),
                (0x520, 8.),
                (0x524, 1.),
                (0x528, 1.),
                (0x52c, 1.),
            ] {
                let i = if i >= 0x510 { i + 32 * pass } else { i };
                a[i..i + 4].copy_from_slice(&f.to_le_bytes());
            }
            a[0x51c + 32 * pass..0x520 + 32 * pass].copy_from_slice(&1u32.to_le_bytes());
            for (j, v) in Arc::make_mut(&mut w.buffers[d.vertices].bytes)
                .chunks_exact_mut(d.stride as usize)
                .enumerate()
            {
                // The harness shares one triangle across each diagonal quad.
                let i = j / 3;
                let (mut x, mut y) = (i % 8, i / 8);
                if x / 2 == y / 2 {
                    x &= !1;
                    y &= !1;
                }
                v[row..row + 4].copy_from_slice(&((x as f32 + 0.5) / 8.).to_le_bytes());
                v[row + 4..row + 8].copy_from_slice(&((y as f32 + 0.5) / 8.).to_le_bytes());
            }
            let r = run_pixel(&p.native, draw, &w).unwrap();
            let out = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
            let (mut signed, mut abs, mut peak, mut count) = (0f64, 0f64, 0f64, 0);
            assert_eq!(r.buffers[d.stream].len(), 64 * 16);
            assert_eq!(out[d.stream].len(), 64 * 16);
            for (i, (a, b)) in r.buffers[d.stream]
                .chunks_exact(4)
                .zip(out[d.stream].chunks_exact(4))
                .enumerate()
            {
                let x = f32::from_le_bytes(a.try_into().unwrap());
                let y = f32::from_le_bytes(b.try_into().unwrap());
                assert!(x.abs() < 2. && y.abs() < 2.);
                if i % 4 == 3 {
                    assert_eq!(x, y);
                    continue;
                }
                if x == y {
                    continue;
                }
                let delta = y as f64 - x as f64;
                signed += delta;
                abs += delta.abs();
                peak = peak.max(delta.abs());
                count += 1;
            }
            if seed % 2 == 0 {
                assert_eq!(count, 0, "{key} no-jitter control {seed}");
            } else {
                total += count;
                net += signed;
                absolute += abs;
                maximum = maximum.max(peak);
                println!(
                    "{key} angle={} changed={count} signed={signed} absolute={abs} peak={peak}",
                    seed / 2
                );
                let state = &mut history[seed / 2];
                if let Some((cpu, gpu)) = state {
                    // Replay the new pass on both histories. The GPU run on
                    // the interpreter's input isolates the fresh error.
                    w.buffers[tex].bytes = cpu.clone();
                    let next = run_pixel(&p.native, draw, &w).unwrap().buffers[d.stream].clone();
                    let fresh = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
                    w.buffers[tex].bytes = gpu.clone();
                    let mut device = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
                    let peak_delta = |a: &[u8], b: &[u8]| {
                        assert_eq!(a.len(), 64 * 16);
                        assert_eq!(a.len(), b.len());
                        a.chunks_exact(4)
                            .zip(b.chunks_exact(4))
                            .map(|(x, y)| {
                                let diff = f32::from_le_bytes(x.try_into().unwrap())
                                    - f32::from_le_bytes(y.try_into().unwrap());
                                assert!(diff.is_finite());
                                diff.abs()
                            })
                            .fold(0f32, f32::max)
                    };
                    let control = &fresh[d.stream];
                    let feedback = &device[d.stream];
                    println!(
                        "{key} chain={} peak={} fresh={} inherited={}",
                        seed / 2,
                        peak_delta(feedback, &next),
                        peak_delta(control, &next),
                        peak_delta(feedback, control)
                    );
                    *cpu = next;
                    *gpu = Arc::new(device.swap_remove(d.stream));
                } else {
                    *state = Some((r.buffers[d.stream].clone(), Arc::new(out[d.stream].clone())));
                }
            }
        }
        println!("{key} total={total} signed={net} absolute={absolute} peak={maximum}");
    }
}
