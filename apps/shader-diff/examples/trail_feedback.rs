//! Repeated updates of the packed pair at byte 100 of a projected decal trail.
//! Each history keeps its own state. The control truncates a fresh reference input.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{Kind, host, rounding_step, run_console, shaped, world};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected a shader container"))?;
    let bytes = std::fs::read(path)?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == "42b9793b4aab6445",
        "expected CS_UpdateProjDecalTrails"
    );
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let mut errors = 0;
    let mut checked = 0;
    for seed in 1..=10 {
        let mut reference = world(&p.native, &p.shape, seed);
        reference.groups = [1; 3];
        let first = run_console(&p.native, &reference).map_err(Error::msg)?;
        ensure!(
            first.raced.is_empty(),
            "ambiguous starting state for seed {seed}"
        );
        let records = reference
            .views
            .iter()
            .find(|v| v.uav && v.kind == Kind::Structured(200))
            .ok_or_else(|| Error::msg("missing trail records"))?
            .buffer;
        let mut truncated = reference.clone();
        let mut gpu = reference.clone();
        for step in 1..=32 {
            let x = rounding_step(&p.native, &reference, false).map_err(Error::msg)?;
            let y = rounding_step(&p.native, &truncated, true).map_err(Error::msg)?;
            let mut actual =
                host::run_with(&card, &p.shader, &pipeline, &gpu).map_err(Error::msg)?;
            ensure!(actual[records].len() == x[records].len() && actual[records].len() >= 64 * 200);
            for lane in 0..64 {
                checked += 1;
                let at = lane * 200 + 100;
                if x[records][at..at + 4] != actual[records][at..at + 4] {
                    errors += 1;
                    eprintln!("seed {seed} step {step} lane {lane}");
                }
            }
            if seed == 1 && step <= 5 {
                let control = rounding_step(&p.native, &reference, true).map_err(Error::msg)?;
                let high = |b: &[u8]| {
                    let at = 34 * 200 + 102;
                    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
                };
                let expected = high(&x[records]);
                let drift = expected.abs_diff(high(&y[records]));
                let fresh = expected.abs_diff(high(&control[records]));
                println!("step {step} RTZ error {drift} fresh {fresh}");
                ensure!(
                    drift == step && fresh == 1,
                    "expected cumulative RTZ drift of {step} half steps and one fresh step"
                );
            }
            for i in 0..x.len() {
                reference.buffers[i].bytes = x[i].clone();
                truncated.buffers[i].bytes = y[i].clone();
                gpu.buffers[i].bytes = std::mem::take(&mut actual[i]).into();
            }
        }
    }
    ensure!(errors == 0, "{errors} packed trail mismatches");
    println!("{checked} packed trail pairs matched");
    Ok(())
}
