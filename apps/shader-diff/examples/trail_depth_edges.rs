//! Exercise signed remainders along the top and left edges of the
//! masked trail depth prepass. Pass d5cb9b9e4bae6429.dxbc.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;

fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).expect("expected CONTAINER")).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "d5cb9b9e4bae6429");
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let pipeline = host::pipeline(&card, &p.shader, None).unwrap();
    let base = world(&p.native, &p.shape, 3);
    let table = base.tables.iter().find(|t| t.slot == 0).unwrap();
    let at = |i: usize| base.views[table.entries[i].unwrap()].buffer;
    let (params, out) = (at(5), at(4));
    let (mut lower, mut higher, mut large) = (0, 0, 0);
    let mut peak = 0.0f32;
    for y in -10..=-6 {
        for x in -10..=-6 {
            let mut w = base.clone();
            // A period of eight keeps the divisor nonzero. After adding
            // the period, the center of the first footprint spans -2..2.
            let b = Arc::make_mut(&mut w.buffers[params].bytes);
            for (dst, value) in b[..12]
                .chunks_exact_mut(4)
                .zip([0.125f32, x as f32, y as f32])
            {
                dst.copy_from_slice(&value.to_le_bytes());
            }
            let cpu = run_console(&p.native, &w).unwrap();
            assert!(cpu.raced.is_empty());
            let gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
            assert_ne!(cpu.buffers[out], base.buffers[out].bytes);
            assert_eq!(cpu.buffers[out].len(), gpu[out].len());
            for (a, b) in cpu.buffers[out]
                .chunks_exact(4)
                .zip(gpu[out].chunks_exact(4))
            {
                if a == b {
                    continue;
                }
                let delta = f32::from_le_bytes(b.try_into().unwrap())
                    - f32::from_le_bytes(a.try_into().unwrap());
                assert!(delta.is_finite());
                lower += usize::from(delta < 0.);
                higher += usize::from(delta > 0.);
                peak = peak.max(delta.abs());
                large += usize::from(delta.abs() > 0.0001);
            }
        }
    }
    println!(
        "25 offsets, {lower} lower, {higher} higher, peak absolute error {peak}, {large} above 0.0001"
    );
    assert_eq!(large, 0);
}
