//! Sweep the material byte feeding target 2 of PS_HairStrandGBuffer.
//! Pass either or both archive containers.
use shader_diff::diff::{host, run_pixel, shaped, world};
use std::sync::Arc;
fn main() {
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let mut args = std::env::args_os().skip(1).peekable();
    assert!(args.peek().is_some(), "expected CONTAINER ...");
    for path in args {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        assert!(matches!(key, "0ce887704e52e51d" | "4454eab1bf64eca9"));
        let p = shaped(&bytes).unwrap();
        let d = p.shape.draw.as_ref().unwrap();
        let pipe = host::pipeline(&card, &p.shader, Some(d)).unwrap();
        let mut w = world(&p.native, &p.shape, (1 << 26) + 0x701);
        let out = w.drawn.unwrap().stream;
        let table = w.tables.iter().find(|t| t.slot == 0).unwrap();
        let strand = w.views[table.entries[81].unwrap()].buffer;
        let mut count = 0;
        for byte in 0..=255u8 {
            Arc::make_mut(&mut w.buffers[strand].bytes)[0x8b] = byte;
            let reference = run_pixel(&p.native, d, &w).unwrap();
            let gpu = host::run_with(&card, &p.shader, &pipe, &w).unwrap();
            // The six targets occupy 22 words per pixel. RGB on target 2
            // follows the first two four-component outputs.
            let input = f32::from_bits(0xb93f0ce6).mul_add(byte as f32, 1.);
            let expected = (1. - input.sqrt()).sqrt().to_bits();
            assert_eq!(gpu[out].len(), 64 * 88);
            let before = count;
            for (i, pixel) in reference.buffers[out].chunks_exact(88).enumerate() {
                let at = 88 * i;
                if pixel == &w.buffers[out].bytes[at..at + 88] {
                    assert_eq!(pixel, &gpu[out][at..at + 88]);
                    continue;
                }
                for off in [32, 36, 40] {
                    assert_eq!(
                        pixel[off..off + 4],
                        expected.to_le_bytes(),
                        "reference {key} {byte} pixel {i}"
                    );
                    assert_eq!(
                        gpu[out][at + off..at + off + 4],
                        expected.to_le_bytes(),
                        "GPU {key} {byte} pixel {i}"
                    );
                }
                count += 1;
            }
            assert!(count > before, "no pixels for {key} byte {byte}");
        }
        println!("{key} 256 values, {count} active pixels");
    }
}
