//! Byte-exact checks for the hair shadow mask and two ray resolve variants.
//!
//! `cargo run --release -p shader-diff --example register_check -- CONTAINER [DXIL]`
//! Run on Windows with the console container and optionally a replacement DXIL file.
//! The replacement must use the translator's root signature and resource layout.
use shader_diff::{
    diff::{Console, World, host, prepare_shaped, reference, shaped, world},
    oracle,
};
use std::{path::PathBuf, sync::Arc};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1).map(PathBuf::from);
    let input = std::fs::read(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected CONTAINER [DXIL]"))?,
    )?;
    let replacement = args.next();
    anyhow::ensure!(args.next().is_none(), "expected CONTAINER [DXIL]");
    // These are the three wave32 programs with register pressure rules.
    let hash = blake3::hash(&input).to_hex();
    let expected = match &hash[..16] {
        "0a5ecfee6b79e13b" => None,
        "9a6eb0b35e956927" => Some(10),
        "a47d0bb7c7e1e8ca" => Some(9),
        _ => anyhow::bail!("unexpected container {hash}"),
    };
    shaders::emit::set_host_max_wave(32);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let mut p = shaped(&input).map_err(anyhow::Error::msg)?;
    if let Some(path) = replacement {
        p.shader.dxil = std::fs::read(path)?;
    }
    println!("DXIL {}", blake3::hash(&p.shader.dxil));
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    oracle::set(Some(oracle::on(false)));
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;

    let shader = p.shader.clone();
    let check = |w: &World, cpu: &Console, mode: usize| -> anyhow::Result<()> {
        let seed = w.seed;
        anyhow::ensure!(
            cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
            "ambiguous reference at seed {seed} mode {mode}"
        );
        for run in 1..=2 {
            let result = host::run_with(&gpu, &shader, &pipe, w).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(result.len() == cpu.buffers.len(), "wrong buffer count");
            for (i, (a, b)) in cpu.buffers.iter().zip(result).enumerate() {
                anyhow::ensure!(
                    a.as_slice() == b.as_slice(),
                    "seed {seed} mode {mode} run {run} differs in buffer {i}"
                );
            }
        }
        Ok(())
    };
    if let Some(minimum) = expected {
        let prepared = prepare_shaped(p, &(1..=16).collect::<Vec<_>>())
            .map_err(|_| anyhow::anyhow!("could not prepare resolve inputs"))?;
        let mut written = 0;
        for (w, cpu) in prepared.runs {
            let cpu = cpu.map_err(anyhow::Error::msg)?;
            check(&w, &cpu, 0)?;
            if w.buffers
                .iter()
                .zip(&cpu.buffers)
                .any(|(a, b)| a.bytes.as_slice() != b.as_slice())
            {
                written += 1;
            }
        }
        anyhow::ensure!(
            written >= minimum,
            "only {written} resolve cases produced output"
        );
        println!("Verified {written} resolve cases with writes, two GPU executions each");
        return Ok(());
    }

    // Random tiles normally skip the shadow list. Select one tile and give
    // it a valid list head. The three cases clear progressively more inputs.
    let mut checked = 0;
    for seed in [1, 2, 3, 4, 6, 7, 8] {
        let base = world(&p.native, &p.shape, seed);
        for mode in 0..3 {
            let mut w = base.clone();
            w.groups = [1, 1, 1];
            anyhow::ensure!(w.buffers.len() > 34, "unexpected buffer layout");
            Arc::make_mut(&mut w.buffers[23].bytes).fill(0x40);
            let dim = if seed % 2 == 0 { 4.0_f32 } else { 8.0 };
            let constants = Arc::make_mut(&mut w.buffers[22].bytes);
            for (word, value) in
                constants[68..84]
                    .chunks_exact_mut(4)
                    .zip([dim, dim, 1.0 / dim, 1.0 / dim])
            {
                word.copy_from_slice(&value.to_le_bytes());
            }
            let list = Arc::make_mut(&mut w.buffers[24].bytes);
            for entry in list.chunks_exact_mut(8) {
                entry.copy_from_slice(&1u64.to_le_bytes());
            }
            list[..8].fill(0);
            let clear = [
                20, 21, 25, 26, 27, 18, 19, 31, 32, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 33, 34,
            ];
            for &i in &clear[..[5, 9, clear.len()][mode]] {
                Arc::make_mut(&mut w.buffers[i].bytes).fill(0);
            }
            let cpu = reference(&p.native, &p.shape, &w, false).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(
                cpu.buffers[30].as_slice() != w.buffers[30].bytes.as_slice(),
                "no shadow output at seed {seed} mode {mode}"
            );
            check(&w, &cpu, mode)?;
            checked += 1;
        }
    }
    println!("Verified {checked} cases with two GPU executions each");
    Ok(())
}
