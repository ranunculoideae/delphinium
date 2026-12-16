//! Validate the production and captured DXIL of every distinct mesh shader
//! in shaders.rpf using shader-diff's default descriptor heap layout.
use shader_diff::diff::{capture_slot, shaped};
use shaders::{emit::validator::Validator, native::HwStage};
use std::collections::HashSet;
fn main() {
    let path = std::env::args_os().nth(1).expect("expected shaders.rpf");
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    // Keep these limits aligned with HOST_VIEWS and HOST_ROOM in main.rs.
    shaders::emit::set_view_heap_limit((1 << 14) - 1);
    shaders::emit::set_view_title_limit((1 << 14) - 2 - 256);
    let mut validator = Validator::load(Validator::default_path().as_deref()).unwrap();
    let archive = std::fs::read(path).unwrap();
    let mut seen = HashSet::new();
    let (mut count, mut failures) = (0, 0);
    for b in loader::game::sgd5::records(&archive).filter_map(|r| r.unpack()) {
        let Ok(c) = shaders::Container::parse(&b) else {
            continue;
        };
        let hash = blake3::hash(c.raw);
        if !seen.insert(hash) {
            continue;
        }
        let Ok(native) = shaders::emit::translated_program(&c) else {
            continue;
        };
        if native.stage != HwStage::Ms {
            continue;
        }
        let key = &hash.to_hex()[..16];
        let result = (|| -> Result<(), String> {
            let p = shaped(c.raw).map_err(|e| format!("shape {e}"))?;
            let mut dxil = p.shader.dxil;
            let mut captured = shader_diff::capture::capture(&dxil, capture_slot())
                .map_err(|e| format!("capture {e}"))?;
            validator
                .validate(&mut dxil)
                .map_err(|e| format!("production {e}"))?;
            validator
                .validate(&mut captured)
                .map_err(|e| format!("instrumented {e}"))?;
            Ok(())
        })();
        count += 1;
        if result.is_err() {
            failures += 1;
        }
        println!("{key}\t{result:?}");
    }
    eprintln!("mesh programs {count}, failures {failures}");
    assert_eq!(count, 8765, "unexpected mesh inventory");
    assert_eq!(failures, 0);
}
