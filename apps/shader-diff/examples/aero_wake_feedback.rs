//! Pass the ApplyAeroWakesToWindField container. Compare feedback against
//! dispatching from the reference field at every step.
use shader_diff::diff::{host, run_console, shaped, world};
use std::sync::Arc;

fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).expect("expected CONTAINER")).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "cc7b23cc0b6a8eba");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let pipe = host::pipeline(&card, &p.shader, None).unwrap();
    for seed in 1..=4 {
        let mut w = world(&p.native, &p.shape, (1 << 25) + seed);
        let mut gpu = w.clone();
        let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
        let field = w.views[t.entries[2].unwrap()].buffer;
        for step in 1..=64 {
            let c = run_console(&p.native, &w).unwrap();
            let g = host::run_with(&card, &p.shader, &pipe, &gpu).unwrap();
            let reset = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
            let mut peak = [0f64; 3];
            let mut sum = 0f64;
            let mut changed = 0;
            let mut cells = 0;
            let read =
                |v: &[u8], i: usize| f32::from_le_bytes(v[i..i + 4].try_into().unwrap()) as f64;
            for i in (0..c.buffers[field].len()).step_by(16) {
                let written = read(&c.buffers[field], i + 12) == 1.;
                cells += usize::from(written);
                for j in (i..i + 16).step_by(4) {
                    let x = read(&c.buffers[field], j);
                    let y = read(&g[field], j);
                    let z = read(&reset[field], j);
                    assert!(x.is_finite() && y.is_finite() && z.is_finite());
                    if !written || j == i + 12 {
                        assert_eq!((x, x), (y, z));
                    }
                    changed += usize::from(x != y);
                    sum += y - x;
                    for (m, d) in peak.iter_mut().zip([y - x, z - x, y - z]) {
                        *m = m.max(d.abs());
                    }
                }
            }
            assert_eq!(cells, seed.pow(3) as usize);
            println!(
                "seed={seed} step={step} changed={changed} sum={sum} peak={} reset={} inherited={}",
                peak[0], peak[1], peak[2]
            );
            w.buffers[field].bytes = c.buffers[field].clone();
            gpu.buffers[field].bytes = Arc::new(g[field].clone());
        }
    }
}
