//! Pass synthetic EstimateStartPosition results to each matching constraint
//! shader independently. Only the producer varies its rounding. The consumers
//! use the same console arithmetic so they cannot introduce fresh RTZ errors.
//! Run with a directory containing the twelve <archive key>.dxbc containers.
mod spline;

use anyhow::{Error, Result, ensure};
use shader_diff::diff::{Shaped, World, rounding_step, run_console, shaped, world};
use std::{path::Path, sync::Arc};

fn load(dir: &Path, key: &str) -> Result<Shaped> {
    let bytes = std::fs::read(dir.join(format!("{key}.dxbc")))?;
    ensure!(
        &blake3::hash(&bytes).to_hex()[..16] == key,
        "wrong container for {key}"
    );
    shaped(&bytes).map_err(Error::msg)
}

fn check(p: &Shaped, w: &World) -> Result<()> {
    let reference = run_console(&p.native, w).map_err(Error::msg)?;
    ensure!(reference.raced.is_empty(), "excluded words");
    Ok(())
}

fn replay(p: &Shaped, seed: u64, r: Arc<Vec<u8>>, t: Arc<Vec<u8>>) -> Result<String> {
    let mut a = world(&p.native, &p.shape, seed);
    let i = spline::output(&a)?;
    ensure!(
        a.buffers[i].bytes.len() == r.len() && r.len() == t.len() && r.len() % 36 == 0,
        "incompatible buffers"
    );
    a.buffers[i].bytes = r;
    let mut b = a.clone();
    b.buffers[i].bytes = t;
    check(p, &a)?;
    check(p, &b)?;
    let initial_a = a.buffers[i].bytes.clone();
    let initial_b = b.buffers[i].bytes.clone();
    let mut rows = String::new();
    for step in 0..=8 {
        let mut fields = [0; 3];
        let mut new = 0;
        for (n, (x, y)) in a.buffers[i]
            .bytes
            .chunks_exact(4)
            .zip(b.buffers[i].bytes.chunks_exact(4))
            .enumerate()
        {
            if x != y {
                fields[match n % 9 {
                    0..=5 => 0,
                    6 | 7 => 1,
                    _ => 2,
                }] += 1;
                if step > 0
                    && (x != &initial_a[4 * n..4 * n + 4] || y != &initial_b[4 * n..4 * n + 4])
                {
                    new += 1;
                }
            }
        }
        rows.push_str(&format!(
            "{step}\t{}\t{}\t{}\t{new}\n",
            fields[0], fields[1], fields[2]
        ));
        if fields == [0; 3] || step == 8 {
            break;
        }
        a.buffers[i].bytes = rounding_step(&p.native, &a, false).map_err(Error::msg)?[i].clone();
        b.buffers[i].bytes = rounding_step(&p.native, &b, false).map_err(Error::msg)?[i].clone();
    }
    Ok(rows)
}

fn main() -> Result<()> {
    let dir = std::env::args_os()
        .nth(1)
        .ok_or_else(|| anyhow::anyhow!("expected directory"))?;
    let dir = Path::new(&dir);
    println!("producer\tconsumer\tseed\tstep\tposition\tpacked\tflags\tchanged_pairs");
    let mut excluded = 0;
    for [start, wave, solve] in spline::KERNELS {
        let estimate = load(dir, start)?;
        let consumers = [(wave, load(dir, wave)?), (solve, load(dir, solve)?)];
        for seed in 1..=16 {
            let a = world(&estimate.native, &estimate.shape, seed);
            let i = spline::output(&a)?;
            check(&estimate, &a)?;
            let r = rounding_step(&estimate.native, &a, false).map_err(Error::msg)?;
            let t = rounding_step(&estimate.native, &a, true).map_err(Error::msg)?;
            for (key, p) in &consumers {
                match replay(p, seed, r[i].clone(), t[i].clone()) {
                    Ok(rows) => {
                        for row in rows.lines() {
                            println!("{start}\t{key}\t{seed}\t{row}");
                        }
                    }
                    Err(e) => {
                        eprintln!("{start} {key} seed {seed} excluded: {e}");
                        excluded += 1;
                    }
                }
            }
        }
    }
    eprintln!("{excluded} sequences excluded");
    ensure!(excluded == 0, "incomplete replay");
    Ok(())
}
