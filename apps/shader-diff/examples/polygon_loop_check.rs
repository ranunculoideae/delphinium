//! Pass one or more AreaPolySdf or AreaDecalPolySdf containers. A final
//! off-axis vertex makes truncation visible at both 129 and 1,024 points.
use shader_diff::diff::{host, run_pixel, shaped, world};
use std::sync::Arc;

fn main() {
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let paths = std::env::args_os().skip(1);
    assert!(paths.len() > 0, "expected CONTAINER ...");
    for path in paths {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let entry = match key {
            "31a0cfaee03ab8e3" | "c1ea1e2128c1df16" => 4,
            "8ba6dc001a563515" | "9ed15d16f0051f28" => 3,
            _ => panic!("unexpected polygon shader {key}"),
        };
        let p = shaped(&bytes).unwrap();
        let draw = p.shape.draw.as_ref().unwrap();
        let pipeline = host::pipeline(&card, &p.shader, Some(draw)).unwrap();
        for count in [129usize, 1024] {
            let mut changes = 0;
            for seed in 1..=4 {
                let mut w = world(&p.native, &p.shape, seed);
                let t = w.tables.iter().find(|t| t.slot == 0).unwrap();
                let cb = w.views[t.entries[entry].unwrap()].buffer;
                let points = w.views[t.entries[0].unwrap()].buffer;
                let stream = w.drawn.unwrap().stream;
                let input = Arc::make_mut(&mut w.buffers[points].bytes);
                input.resize(count * 8, 0);
                // All earlier vertices lie on the same line. The last closes a triangle.
                for (i, v) in input.chunks_exact_mut(8).enumerate() {
                    let (x, y) = if i + 1 == count {
                        (4.0f32, 0.0)
                    } else {
                        (-2.0, i as f32 * 8.0 / (count - 2) as f32 - 4.0)
                    };
                    v[..4].copy_from_slice(&x.to_le_bytes());
                    v[4..].copy_from_slice(&y.to_le_bytes());
                }
                let mut previous = None;
                for n in count - 1..=count + usize::from(count == 1024) {
                    Arc::make_mut(&mut w.buffers[cb].bytes)[256..260]
                        .copy_from_slice(&(n as u32).to_le_bytes());
                    let cpu = run_pixel(&p.native, draw, &w).unwrap();
                    let mut gpu = host::run_with(&card, &p.shader, &pipeline, &w).unwrap();
                    let output = std::mem::take(&mut gpu[stream]);
                    assert!(
                        cpu.buffers[stream][..] == output,
                        "{key} seed {seed} count {n}"
                    );
                    if let Some(last) = previous {
                        if n == count {
                            changes += usize::from(last != output);
                        } else {
                            assert!(last == output, "{key} seed {seed} exceeded 1,024 points");
                        }
                    }
                    previous = Some(output);
                }
            }
            assert!(changes > 0, "{key} final vertex at {count} had no effect");
            println!("{key} count {count} changed {changes} draws");
        }
    }
}
