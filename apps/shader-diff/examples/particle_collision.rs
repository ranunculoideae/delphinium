//! Reuse particle records after a depth collision. Keep the previous positions
//! and the scene fixed, and compare against a GPU reset to the reference state.
use shader_diff::diff::{host, run_console, same, shaped, world};
use std::sync::Arc;

fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).expect("expected CONTAINER")).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "8dbbdc8470b9ab03");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let pipe = host::pipeline(&card, &p.shader, None).unwrap();
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    for seed in 1..=4 {
        let mut w = world(&p.native, &p.shape, (1 << 25) + seed);
        let mut gpu = w.clone();
        let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
        let counter = w.views[t.entries[11].unwrap()].buffer;
        let field = w.views[t.entries[10].unwrap()].buffer;
        for step in 1..=12 {
            let c = run_console(&p.native, &w).unwrap();
            let g = host::run_with(&card, &p.shader, &pipe, &gpu).unwrap();
            let reset = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
            assert_eq!(&c.buffers[counter][..], &w.buffers[counter].bytes[..]);
            assert_eq!(g[counter], reset[counter]);
            assert_eq!(&g[counter][..], &c.buffers[counter][..]);
            let mut changed = 0;
            let mut differences = 0;
            let mut peak = [0f64; 3];
            for j in (0..w.buffers[field].bytes.len()).step_by(4) {
                let read = |v: &[u8]| u32::from_le_bytes(v[j..j + 4].try_into().unwrap());
                let x = read(&c.buffers[field]);
                let y = read(&g[field]);
                let z = read(&reset[field]);
                changed += usize::from(x != read(&w.buffers[field].bytes));
                if x == y && x == z {
                    continue;
                }
                // Only Z in an active record may differ.
                assert_eq!(j % 96, 8);
                assert!(j / 96 < seed as usize);
                assert!(same(x, y, p.shape.tolerance()) && same(x, z, p.shape.tolerance()));
                let [a, b, d] = [x, y, z].map(|v| f32::from_bits(v) as f64);
                for (m, delta) in peak.iter_mut().zip([b - a, d - a, b - d]) {
                    assert!(delta.is_finite());
                    *m = m.max(delta.abs());
                }
                differences += usize::from(x != y);
            }
            assert_eq!(changed, if step == 1 { 5 * seed as usize } else { 0 });
            println!(
                "seed={seed} step={step} changed={changed} differences={differences} peak={} reset={} inherited={}",
                peak[0], peak[1], peak[2]
            );
            w.buffers[field].bytes = c.buffers[field].clone();
            gpu.buffers[field].bytes = Arc::new(g[field].clone());
        }
    }
}
