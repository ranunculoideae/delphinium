//! Run EarlyComposite_Downsample on one full-screen triangle. The 8x8
//! input varies across both axes so every quad has four distinct samples.
use shader_diff::diff::{host, shaped, world};
use std::sync::Arc;
fn main() {
    let bytes = std::fs::read(std::env::args_os().nth(1).unwrap()).unwrap();
    assert_eq!(&blake3::hash(&bytes).to_hex()[..16], "648649ea01675fc3");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    let p = shaped(&bytes).unwrap();
    let d = p.shape.draw.as_ref().unwrap();
    let pipe = host::pipeline(&card, &p.shader, Some(d)).unwrap();
    let mut w = world(&p.native, &p.shape, 1);
    let draw = w.drawn.unwrap();
    let mut vertices = vec![];
    for (u, v) in [(0f32, 0f32), (2., 0.), (0., 2.)] {
        for row in 0..d.item_dwords / 4 {
            let value = if row == d.position_row {
                [2. * u - 1., 1. - 2. * v, 0.5, 1.]
            } else {
                [u, v, 0., 1.]
            };
            vertices.extend(value.into_iter().flat_map(f32::to_le_bytes));
        }
    }
    assert_eq!(vertices.len(), 3 * draw.stride as usize);
    w.buffers[draw.vertices].bytes = Arc::new(vertices);
    let t = w.tables.iter().find(|t| t.slot == 1).unwrap();
    let at = |e: usize| w.views[t.entries[e].unwrap()].buffer;
    let (src, dst) = (at(1), at(2));
    for (i, n) in [(src, 8), (dst, 4)] {
        let desc = w.buffers[i].image.as_mut().unwrap();
        desc.width = n;
        desc.height = n;
        desc.format = 77;
        desc.dst_sel = [4, 5, 6, 7];
        desc.max_mip = 0;
        desc.last_level = 0;
        w.buffers[i].bytes = Arc::new(vec![0; (n * n * 16) as usize]);
    }
    let pixel = |x: usize, y: usize| [x as f32, y as f32, (8 * y + x) as f32, 1.0];
    w.buffers[src].bytes = Arc::new(
        (0..64)
            .flat_map(|i| pixel(i % 8, i / 8))
            .flat_map(f32::to_le_bytes)
            .collect(),
    );
    let result = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
    for (i, texel) in result[dst].chunks_exact(16).enumerate() {
        let got: [f32; 4] = std::array::from_fn(|j| {
            f32::from_le_bytes(texel[j * 4..j * 4 + 4].try_into().unwrap())
        });
        let [x, y, z, _] = pixel(2 * (i % 4), 2 * (i / 4));
        assert_eq!(got, [x + 0.5, y + 0.5, z + 4.5, x + 0.5], "texel {i}");
    }
    println!("16 quad averages matched");
}
