//! Check pedestrian skinning against the console interpreter on a wave32 translation.
//! Run with the console shader container as the sole argument on a D3D12 host.
use shader_diff::{
    diff::{host, reference, shaped, world},
    oracle,
};

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args_os().skip(1);
    let input = std::fs::read(
        args.next()
            .ok_or_else(|| anyhow::anyhow!("expected CONTAINER"))?,
    )?;
    anyhow::ensure!(args.next().is_none(), "expected CONTAINER");
    let key = blake3::hash(&input).to_hex();
    anyhow::ensure!(&key[..16] == "3a79195f06d3ed85", "unexpected shader {key}");
    shaders::emit::set_host_max_wave(32);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let p = shaped(&input).map_err(anyhow::Error::msg)?;
    println!("DXIL {}", blake3::hash(&p.shader.dxil));
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    oracle::set(Some(oracle::on(false)));
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut changed = 0;
    let mut verified = 0;
    let mut ambiguous = 0;
    for seed in (1..=128).chain(1025..=1184) {
        let mut w = world(&p.native, &p.shape, seed);
        let constants = w.buffers.iter_mut().find(|b| b.label.starts_with("table 1 entry 8 "))
            .ok_or_else(|| anyhow::anyhow!("missing skinning constants"))?;
        let bytes = std::sync::Arc::make_mut(&mut constants.bytes);
        // Exercise the packed stride selectors, both output views, and
        // work ending before, at and after a 32-lane group boundary.
        let mode = if seed <= 128 { seed % 8 } else { 4 + seed % 4 };
        let flags = ((mode as u32) << 28) | (((seed / 8 % 4) as u32) << 24) | (seed as u32 % 16);
        let count = [1, 15, 31, 32, 63][seed as usize % 5];
        let values = [0u32, flags, count, seed as u32 % 32, 0, 1, 0, 0];
        for (dst, word) in bytes[48..80].chunks_exact_mut(4).zip(values) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        w.groups = [count.div_ceil(32), 1, 1];
        let cpu = reference(&p.native, &p.shape, &w, false).map_err(anyhow::Error::msg)?;
        anyhow::ensure!(cpu.unstreamed.is_empty(), "unstreamed input at {seed}");
        if !cpu.raced.is_empty() {
            anyhow::ensure!(seed <= 128, "ambiguous holdout at {seed}");
            ambiguous += 1;
            continue;
        }
        verified += 1;
        let before = changed;
        for (input, output) in w.buffers.iter().zip(&cpu.buffers) {
            changed += input
                .bytes
                .chunks_exact(4)
                .zip(output.chunks_exact(4))
                .filter(|(a, b)| a != b)
                .count();
        }
        anyhow::ensure!(changed > before, "no output at seed {seed}");
        for run in 1..=2 {
            let result = host::run_with(&gpu, &p.shader, &pipe, &w).map_err(anyhow::Error::msg)?;
            anyhow::ensure!(result.len() == cpu.buffers.len(), "wrong buffer count");
            for (i, (a, b)) in cpu.buffers.iter().zip(result).enumerate() {
                anyhow::ensure!(a.len() == b.len(), "wrong size for buffer {i}");
                if let Some(j) = a.iter().zip(&b).position(|(x, y)| x != y) {
                    anyhow::bail!(
                        "seed {seed} run {run} buffer {i} byte {j} expected {} got {}",
                        a[j],
                        b[j]
                    );
                }
            }
        }
    }
    anyhow::ensure!(verified >= 237, "only {verified} unambiguous inputs");
    println!("Excluded {ambiguous} raced inputs");
    println!("Verified {verified} inputs with {changed} changed words and two GPU executions per input");
    Ok(())
}
