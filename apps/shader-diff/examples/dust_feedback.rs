//! Follow both packed dust decal normals through repeated draws.
//! Run with the original container and one seed. Each path consumes all
//! six of its own writable textures. A third draw uses reference inputs
//! on the GPU to separate single-draw differences from inherited ones.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{World, host, prepare, reference};

fn unpack(bytes: &[u8]) -> Option<[u32; 2]> {
    let mut bits = 0;
    for (i, component) in bytes.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes(component.try_into().unwrap()) * 255.0;
        // Untouched synthetic texels need not represent packed data.
        if !(0.0..=255.0).contains(&v.round()) || (v - v.round()).abs() > 0.0001 {
            return None;
        }
        bits |= (v.round() as u32) << (8 * i);
    }
    Some([bits & 4095, bits >> 12])
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    ensure!(args.len() == 2, "expected CONTAINER SEED");
    let data = std::fs::read(&args[0])?;
    ensure!(
        &blake3::hash(&data).to_hex()[..16] == "19b016f8eefc8642",
        "expected the dust skin decal"
    );
    let seed = args[1].parse::<u64>()?;
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let mut p = prepare(&data, &[seed]).map_err(|v| Error::msg(v.said().1))?;
    ensure!(p.runs.len() == 1, "expected one draw");
    let (mut cpu, first) = p.runs.pop().unwrap();
    let mut first = Some(first);
    let mut compared = 0usize;
    let mut skipped = 0usize;
    let mut gpu = cpu.clone();
    let table = cpu.tables.iter().find(|t| t.slot == 1).unwrap();
    let mut entries = Vec::new();
    for (entry, view) in table.entries.iter().enumerate() {
        if let Some(i) = *view
            && cpu.views[i].uav
        {
            entries.push((entry, cpu.views[i].buffer));
        }
    }
    ensure!(
        entries.iter().map(|v| v.0).eq(11..=16),
        "unexpected writable textures"
    );
    let pipe = host::pipeline(&card, &p.shader, p.shape.draw.as_ref()).map_err(Error::msg)?;
    let run = |w: &World| host::run_with(&card, &p.shader, &pipe, w).map_err(Error::msg);
    println!("seed step entry pixel ref_x ref_y gpu_x gpu_y reset_x reset_y excluded");
    for step in 1..=16 {
        let c = first
            .take()
            .unwrap_or_else(|| reference(&p.native, &p.shape, &cpu, false))
            .map_err(Error::msg)?;
        let reset = run(&cpu)?;
        let mut out = run(&gpu)?;
        let repeat = run(&gpu)?;
        for &(entry, i) in &entries {
            ensure!(
                out[i] == repeat[i],
                "unstable output at draw {step}, entry {entry}"
            );
            ensure!(
                out[i].len() == c.buffers[i].len() && reset[i].len() == out[i].len(),
                "inconsistent buffer size"
            );
            if entry == 14 || entry == 16 {
                let offset = if entry == 14 { 0 } else { 4 };
                for pixel in 0..out[i].len() / 16 {
                    let start = pixel * 16 + offset;
                    let read = |buf: &[u8]| unpack(&buf[start..start + 12]);
                    let (Some([x, y]), Some([a, b]), Some([u, v])) =
                        (read(&c.buffers[i]), read(&out[i]), read(&reset[i]))
                    else {
                        skipped += 1;
                        continue;
                    };
                    compared += 1;
                    // Include the full seed 8 regression trace even on exact draws.
                    if (x, y) != (a, b)
                        || (x, y) != (u, v)
                        || (seed == 8 && entry == 16 && pixel == 9)
                    {
                        let excluded =
                            (start / 4..start / 4 + 3).any(|j| c.raced.contains(&(i, j)));
                        println!(
                            "{seed} {step} {entry} {pixel} {x} {y} {a} {b} {u} {v} {excluded}"
                        );
                    }
                }
            }
            cpu.buffers[i].bytes = c.buffers[i].clone();
            gpu.buffers[i].bytes = std::mem::take(&mut out[i]).into();
        }
    }
    eprintln!("seed {seed}: {compared} packed comparisons, {skipped} unrepresentable triples");
    Ok(())
}
