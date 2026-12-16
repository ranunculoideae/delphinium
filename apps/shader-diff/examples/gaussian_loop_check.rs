//! Run with the horizontal and vertical masked Gaussian pixel containers.
//! Make only the final tap contribute so stopping one iteration early fails.
use shader_diff::diff::{host, shaped, world};
use std::sync::Arc;

fn main() -> Result<(), String> {
    let card = shaders::emit::host::adapter(false)?;
    let paths = std::env::args_os().skip(1);
    assert!(paths.len() > 0, "expected CONTAINER ...");
    for path in paths {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        assert!(matches!(key, "467e87cc8691a377" | "a8c15d25bd5372b5"));
        let p = shaped(&bytes)?;
        let draw = p.shape.draw.as_ref().unwrap();
        let pipeline = host::pipeline(&card, &p.shader, Some(draw))?;
        for n in [1usize, 127, 128, 129, 240, 255, 256, 257] {
            let mut w = world(&p.native, &p.shape, 3);
            let table = w.tables.iter().find(|t| t.slot == 0).unwrap();
            let [taps, indices, mask, image, constants] =
                [0usize, 1, 2, 5, 6].map(|i| w.views[table.entries[i].unwrap()].buffer);
            let stream = w.drawn.unwrap().stream;
            let taps = Arc::make_mut(&mut w.buffers[taps].bytes);
            taps.resize(257 * 8, 0);
            taps.fill(0);
            taps[n * 8 - 4..n * 8].copy_from_slice(&1f32.to_le_bytes());
            let indices = Arc::make_mut(&mut w.buffers[indices].bytes);
            indices.fill(0);
            indices[4..8].copy_from_slice(&(n as u32).to_le_bytes());
            // A white mask selects the first range. Each tap samples
            // both sides of the center from a constant UNORM texture.
            for channel in Arc::make_mut(&mut w.buffers[mask].bytes).chunks_exact_mut(4) {
                channel.copy_from_slice(&1f32.to_le_bytes());
            }
            Arc::make_mut(&mut w.buffers[image].bytes).fill(60);
            let cb = Arc::make_mut(&mut w.buffers[constants].bytes);
            cb.fill(0);
            for (offset, value) in [(12, 3f32), (20, 1.), (132, 1.)] {
                cb[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
            let gpu = host::run_with(&card, &p.shader, &pipeline, &w)?;
            assert_eq!(gpu[stream].len(), 64 * 16);
            if n > 256 {
                assert_eq!(gpu[stream][..], w.buffers[stream].bytes[..], "{key} {n}");
                continue;
            }
            for (i, word) in gpu[stream].chunks_exact(4).enumerate() {
                let value = f32::from_le_bytes(word.try_into().unwrap());
                let expected = if i % 4 == 3 { 1.0 } else { 120.0 / 255.0 };
                assert!((value - expected).abs() <= f32::EPSILON, "{key} {n} word {i} got {value}");
            }
        }
        println!("{key} passed all eight tap counts");
    }
    Ok(())
}
