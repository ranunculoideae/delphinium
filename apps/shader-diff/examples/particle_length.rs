//! Check all particle words and measure length at byte 48 across independent emissions.
//! Supply the original CS_Emit_Dynamic_Model containers in any order.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, particle_triangle, run_console, shaped, world};

#[derive(Default)]
struct Lengths {
    total: usize,
    lower: usize,
    higher: usize,
    sum: f64,
    peak: f64,
}

impl Lengths {
    fn record(&mut self, reference: f32, gpu: f32) -> Result<()> {
        ensure!(reference.is_finite() && gpu.is_finite(), "nonfinite length");
        let error = f64::from(gpu) - f64::from(reference);
        self.lower += usize::from(error < 0.);
        self.higher += usize::from(error > 0.);
        self.total += 1;
        self.sum += error;
        self.peak = self.peak.max(error.abs());
        Ok(())
    }

    fn report(&self, name: &str) {
        println!(
            "{name} records={} lower={} higher={} mean={:.6e} max_abs={:.6e}",
            self.total,
            self.lower,
            self.higher,
            self.sum / self.total as f64,
            self.peak
        );
    }
}

fn main() -> Result<()> {
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |lanes| lanes.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let mut all = Lengths::default();
    let mut differences = 0;
    let mut seen = std::collections::HashSet::new();
    for path in std::env::args_os().skip(1) {
        let bytes = std::fs::read(path)?;
        let hash = blake3::hash(&bytes).to_hex();
        let key = &hash[..16];
        ensure!(
            matches!(
                key,
                "18d957e62926ed3e"
                    | "407eca669212d400"
                    | "57f1b81de55c2842"
                    | "5e3dd99e0f067aee"
                    | "9fe711566bec0d0a"
                    | "ae0deeafe219c15c"
            ),
            "unexpected shader {key}"
        );
        ensure!(seen.insert(key.to_owned()), "duplicate shader {key}");
        let p = shaped(&bytes).map_err(Error::msg)?;
        let pipe = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
        let mut lengths = Lengths::default();
        for seed in 5..=36 {
            let mut w = world(&p.native, &p.shape, seed);
            // Keep the fresh random attributes. Fix only the emitter geometry,
            // region and allocation parameters, with space for four records.
            particle_triangle(&mut w, false, 4).ok_or_else(|| anyhow::anyhow!("missing mesh"))?;
            let table = w.tables.iter().find(|t| t.slot == 1).unwrap();
            let at = |entry: usize| w.views[table.entries[entry].unwrap()].buffer;
            let (out, counter) = (at(13), at(14));
            let c = run_console(&p.native, &w).map_err(Error::msg)?;
            // Keep the full reference inputs. Only upload the prefixes needed
            // by this one-triangle dispatch, checking for overlapping reads.
            for (slot, entry, limit) in [(0, 47, 4096), (1, 3, 164 * 512), (1, 9, 1420 * 512)] {
                let Some(id) = w
                    .tables
                    .iter()
                    .find(|t| t.slot == slot)
                    .and_then(|t| t.entries.get(entry))
                    .copied()
                    .flatten()
                else {
                    continue;
                };
                let view = w.views[id];
                let buffer = &mut w.buffers[view.buffer];
                if buffer.bytes.len() <= limit {
                    continue;
                }
                ensure!(!view.uav && buffer.image.is_none());
                let start = buffer.address + limit as u64 - 3;
                let end = buffer.address + buffer.bytes.len() as u64;
                ensure!(
                    c.took.read.range(start..end).next().is_none(),
                    "{key} seed {seed} reads past table {slot} entry {entry} prefix"
                );
                buffer.bytes = std::sync::Arc::new(buffer.bytes[..limit].to_vec());
            }
            let run = || host::run_with(&card, &p.shader, &pipe, &w).map_err(Error::msg);
            let gpu = run()?;
            ensure!(gpu == run()?, "{key} seed {seed} unstable");
            for data in [&c.buffers[counter][..], &gpu[counter][..]] {
                ensure!(data[..4] == 4u32.to_le_bytes(), "{key} seed {seed} count");
            }
            for data in [&c.buffers[out][..], &gpu[out][..]] {
                ensure!(
                    data[384..] == w.buffers[out].bytes[384..],
                    "{key} seed {seed} extra records"
                );
            }
            for pos in (0..384).step_by(4) {
                let word = |data: &[u8]| u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                let expected = word(&c.buffers[out]);
                let actual = word(&gpu[out]);
                if expected != actual {
                    if differences < 10 {
                        eprintln!(
                            "{key} seed {seed} byte {pos} expected {expected:08x} got {actual:08x}"
                        );
                    }
                    differences += 1;
                }
            }
            for i in 0..4 {
                let pos = 96 * i + 48;
                let length =
                    |data: &[u8]| f32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
                let pair = (length(&c.buffers[out]), length(&gpu[out]));
                lengths.record(pair.0, pair.1)?;
                all.record(pair.0, pair.1)?;
            }
        }
        lengths.report(key);
    }
    ensure!(!seen.is_empty(), "supply dynamic model shader containers");
    all.report("total");
    ensure!(differences == 0, "{differences} particle words differ");
    Ok(())
}
