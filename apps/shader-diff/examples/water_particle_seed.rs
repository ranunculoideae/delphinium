//! Compare WaterSim particle seeds using the exact coordinates supplied to
//! the hash. Run with the original GenerateParticles container as argument.
use shader_diff::diff::{host, run_console, shaped, world};

// Native bytes 5508..5696. Rounding after each fused operation matters.
fn particle_seed(x: f32, y: f32) -> u32 {
    let k = f32::from_bits(0x3dd32618);
    let fract = |z: f32| z - z.floor();
    let (u, v) = (fract(x * k), fract(y * k));
    let c = f32::from_bits(0x420551ec);
    let t = u.mul_add(u + c, u.mul_add(v + c, v * (u + c)));
    (65535. * fract(2.0f32.mul_add(t, u + v) * (t + u))) as u32
}
fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).unwrap()).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "1ca2cb0b96ae8daf");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let pipe = host::pipeline(&card, &p.shader, None).unwrap();
    // The stores normally add a displacement after hashing. Set only
    // the displacement operand of each v_add_f32 to inline zero so the
    // first two fields expose the pre-displacement hash coordinates.
    let mut native = p.native.clone();
    for (pc, word) in [(7568, 0x0654050fu32), (7572, 0x06560710)] {
        assert_eq!(native.code[pc..pc + 4], word.to_le_bytes());
        native.code[pc..pc + 4].copy_from_slice(&((word & !511) | 128).to_le_bytes());
    }
    let c = shaders::Container::parse(&bytes).unwrap();
    let ir = shaders::spill::build(&native).unwrap();
    let st = shaders::structure::structure(&ir).unwrap();
    let res = shaders::resource::track(&ir, &native.layout, native.stage, Some(&st)).unwrap();
    let io = shaders::io::raise(&ir, &native).unwrap();
    let probe = shaders::emit::emit(&c, &native, &ir, &st, &io, &res).unwrap();
    let pp = host::pipeline(&card, &probe, None).unwrap();
    for device in [true, false] {
        shader_diff::oracle::set(device.then(|| shader_diff::oracle::on(false)));
        let mut total = 0;
        let mut input_diffs = 0;
        let mut seed_diffs = 0;
        let mut arithmetic_diffs = 0;
        for seed in 1..=4 {
            let w = world(&p.native, &p.shape, (1 << 25) + seed);
            let at = |e: usize| {
                w.views[w.tables.iter().find(|x| x.slot == 1).unwrap().entries[e].unwrap()].buffer
            };
            let out = at(1);
            let original = run_console(&p.native, &w).unwrap();
            let g = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
            let a = run_console(&native, &w).unwrap();
            let b = host::run_with(&card, &probe, &pp, &w).unwrap();
            for k in [at(2), at(3)] {
                assert_eq!(&original.buffers[k][..], &g[k][..]);
                assert_eq!(g[k], b[k]);
                assert_eq!(&b[k][..], &a.buffers[k][..]);
            }
            let n = u32::from_le_bytes(g[at(3)][..4].try_into().unwrap()) as usize;
            assert!((1..=32).contains(&n));
            let tail = &w.buffers[out].bytes[n * 48..];
            for buf in [
                &original.buffers[out][..],
                &g[out][..],
                &a.buffers[out][..],
                &b[out][..],
            ] {
                assert_eq!(&buf[n * 48..], tail);
            }
            total += n;
            for i in 0..n {
                let read = |v: &[u8], off: usize| {
                    u32::from_le_bytes(v[i * 48 + off..i * 48 + off + 4].try_into().unwrap())
                };
                // Reject any change to the seed or attributes in the probe.
                for j in (8..48).step_by(4) {
                    assert_eq!(read(&original.buffers[out], j), read(&a.buffers[out], j));
                    assert_eq!(read(&g[out], j), read(&b[out], j));
                }

                let fields = |v: &[u8]| {
                    let (x, y) = (read(v, 0), read(v, 4));
                    (
                        (x, y),
                        read(v, 32),
                        particle_seed(f32::from_bits(x), f32::from_bits(y)),
                    )
                };
                let (xy, h, m) = fields(&a.buffers[out]);
                let (gpu_xy, gpu_h, gpu_m) = fields(&b[out]);
                assert_eq!(h, m);
                input_diffs += usize::from(xy != gpu_xy);
                seed_diffs += usize::from(h != gpu_h);
                arithmetic_diffs += usize::from(gpu_h != gpu_m);
            }
        }
        println!(
            "device_sampler={device} records={total} inputs_differ={input_diffs} seeds_differ={seed_diffs} gpu_hash_errors={arithmetic_diffs}"
        );
        assert_eq!(arithmetic_diffs, 0, "GPU hash differs on its own inputs");
    }
    // Exercise additional random worlds with the same emission controls.
    // Use the original stores here so the probe cannot influence codegen.
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let mut records = 0;
    let mut different = 0;
    for seed in 5..=68 {
        let mut w = world(&p.native, &p.shape, (1 << 25) + seed);
        shader_diff::diff::water_generate(&mut w).expect("particle buffers");
        let table = w.tables.iter().find(|t| t.slot == 1).unwrap();
        let at = |i: usize| w.views[table.entries[i].unwrap()].buffer;
        let a = run_console(&p.native, &w).unwrap();
        let b = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
        for k in [at(2), at(3)] {
            assert_eq!(&a.buffers[k][..], &b[k][..], "seed {seed}");
        }
        let n = u32::from_le_bytes(b[at(3)][..4].try_into().unwrap()) as usize;
        assert!(n <= 32);
        let out = at(1);
        for i in 0..n {
            let off = i * 48 + 32;
            different += usize::from(a.buffers[out][off..off + 4] != b[out][off..off + 4]);
        }
        records += n;
    }
    println!("extra device worlds=64 records={records} seeds_differ={different}");
    assert!(records > 0);
}
