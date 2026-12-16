//! Replay hair resolve and cascade shadow tiles with independent output histories.
//! Pass the two unpacked containers in either order. All non-output inputs stay fixed.
use shader_diff::diff::{host, run_console, shaped, world};
use shader_diff::oracle;

fn main() {
    shaders::emit::set_view_heap_limit(16_383);
    shaders::emit::set_view_title_limit(16_382 - 256);
    let card = shaders::emit::host::adapter(false).unwrap();
    shaders::emit::set_host_max_wave(card.wave_lanes().unwrap().1);
    oracle::set(Some(oracle::on(false)));
    let paths: Vec<_> = std::env::args_os().skip(1).collect();
    assert!(
        !paths.is_empty(),
        "pass a hair resolve or cascade alpha container"
    );
    for path in paths {
        let bytes = std::fs::read(path).unwrap();
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        let (slot, outputs) = match key {
            "738350c1a01b713a" => (1, 4..=12),
            "d7db57731ada919b" => (0, 62..=63),
            _ => panic!("unexpected program {key}"),
        };
        let p = shaped(&bytes).unwrap();
        let pipe = host::pipeline(&card, &p.shader, None).unwrap();
        for seed in 1..=4 {
            let mut reference = world(&p.native, &p.shape, (1 << 25) | seed);
            let mut gpu = reference.clone();
            let table = reference.tables.iter().find(|t| t.slot == slot).unwrap();
            let targets: Vec<_> = outputs
                .clone()
                .map(|entry: usize| (entry, reference.views[table.entries[entry].unwrap()].buffer))
                .collect();
            for step in 1..=8 {
                let c = run_console(&p.native, &reference).unwrap();
                let mut actual = host::run_with(&card, &p.shader, &pipe, &gpu).unwrap();
                // Use the same device and pipeline on the current reference
                // state to isolate differences inherited from earlier writes.
                let reset = host::run_with(&card, &p.shader, &pipe, &reference).unwrap();
                for &(entry, i) in &targets {
                    let mut up = 0;
                    let mut down = 0;
                    let mut inherited = 0;
                    let mut sum = 0f64;
                    let mut peak = 0f64;
                    let mut changed = 0;
                    let a = &actual[i];
                    assert_eq!(a.len(), reset[i].len());
                    assert_eq!(a.len(), c.buffers[i].len());
                    for (j, word) in a.chunks_exact(4).enumerate() {
                        let at = 4 * j..4 * j + 4;
                        if word != &reset[i][at.clone()] {
                            inherited += 1;
                        }
                        let r = &c.buffers[i][at];
                        if word == r {
                            continue;
                        }
                        changed += 1;
                        let y = f32::from_le_bytes(word.try_into().unwrap());
                        let x = f32::from_le_bytes(r.try_into().unwrap());
                        let error = f64::from(y) - f64::from(x);
                        assert!(error.is_finite());
                        if error > 0. {
                            up += 1;
                        }
                        if error < 0. {
                            down += 1;
                        }
                        sum += error;
                        peak = peak.max(error.abs());
                    }
                    println!(
                        "{key} seed={seed} step={step} entry={entry} words={changed} up={up} down={down} signed={sum:.8e} peak={peak:.8e} inherited={inherited}"
                    );
                    reference.buffers[i].bytes = c.buffers[i].clone();
                    gpu.buffers[i].bytes = std::mem::take(&mut actual[i]).into();
                }
            }
        }
    }
}
