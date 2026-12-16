//! Check reflective caustics against the console interpreter on a wave32 translation.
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
    anyhow::ensure!(&key[..16] == "34fb51b8a0312e82", "unexpected shader {key}");
    shaders::emit::set_host_max_wave(32);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    let p = shaped(&input).map_err(anyhow::Error::msg)?;
    println!("DXIL {}", blake3::hash(&p.shader.dxil));
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    oracle::set(Some(oracle::on(false)));
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut changed = 0;
    // Seeds 62, 108 and 230 exercise reciprocal and reciprocal-square-root
    // corrections. Seeds 241 and 402 also need the square-root correction.
    for seed in 1..=512 {
        let mut w = world(&p.native, &p.shape, seed);
        w.groups = [1, 1, 1];
        let cpu = reference(&p.native, &p.shape, &w, false).map_err(anyhow::Error::msg)?;
        anyhow::ensure!(
            cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
            "ambiguous reference at seed {seed}"
        );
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
    println!("Verified 512 inputs with {changed} changed words and two GPU executions per input");
    Ok(())
}
