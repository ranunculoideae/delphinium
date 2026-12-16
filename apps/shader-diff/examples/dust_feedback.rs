//! Follow packed weathering decal normals and sRGB values through repeated draws.
//! Run with the original container and one seed. Each path consumes all
//! six of its own writable textures. A third draw uses reference inputs
//! on the GPU to separate single-draw differences from inherited ones.
//! For two known drift cases also isolate one normal's history in both
//! directions. Write those controls to stderr to preserve the data table.
//! A separate history replaces only contested words after each draw. Read
//! it before applying the current draw's corrections to test inheritance.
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
    let seed = args[1].parse::<u64>()?;
    let hash = blake3::hash(&data).to_hex();
    let target = match (&hash[..16], seed) {
        ("33076f25f1436137", 2) => Some((201, 1)),
        ("bc4241ef52a0fcea", 3) => Some((136, 0)),
        ("19b016f8eefc8642" | "33076f25f1436137" | "bc4241ef52a0fcea", _) => None,
        _ => anyhow::bail!("expected a supported weathering decal"),
    };
    // Two unchanged colors darkened on each round trip. Dust seed 18
    // also drifts when only the decode exp2 uses native precision.
    let color_word = match (&hash[..16], seed) {
        ("33076f25f1436137", 7) | ("bc4241ef52a0fcea", 23) => Some(126usize),
        ("bc4241ef52a0fcea", 18) => Some(25),
        _ => None,
    };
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
    let mut controlled: Option<World> = None;
    let mut isolated = cpu.clone();
    let mut restored = cpu.clone();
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
        let mut control = controlled.as_ref().map(run).transpose()?;
        // On RTX PRO 6000 the first color difference on dust seed 18
        // follows a five-ULP difference in entry 15 after the second draw.
        // Exchange only that input word in both directions before draw 3.
        if (&hash[..16], seed, step) == ("bc4241ef52a0fcea", 18, 3) {
            let color = entries[0].1;
            let source = entries[4].1;
            let span = 50 * 4..51 * 4;
            ensure!(
                span.end <= cpu.buffers[source].bytes.len(),
                "missing feedback word"
            );
            let exchange = |base: &World, donor: &World| -> Result<u32> {
                let mut mixed = base.clone();
                std::sync::Arc::make_mut(&mut mixed.buffers[source].bytes)[span.clone()]
                    .copy_from_slice(&donor.buffers[source].bytes[span.clone()]);
                let result = run(&mixed)?;
                let value = result[color]
                    .get(25 * 4..26 * 4)
                    .ok_or_else(|| Error::msg("missing color"))?;
                Ok(u32::from_le_bytes(value.try_into().unwrap()))
            };
            let input = |w: &World| {
                u32::from_le_bytes(w.buffers[source].bytes[span.clone()].try_into().unwrap())
            };
            eprintln!(
                "feedback {step} entry=15 word=50 ref_in={:08x} gpu_in={:08x} isolated={:08x} restored={:08x}",
                input(&cpu),
                input(&gpu),
                exchange(&cpu, &gpu)?,
                exchange(&gpu, &cpu)?
            );
        }
        if let Some((pixel, axis)) = target {
            let only = run(&isolated)?;
            let mut rest = run(&restored)?;
            for &(entry, i) in &entries {
                isolated.buffers[i].bytes = c.buffers[i].clone();
                if entry == 16 {
                    // GBA encodes both 12-bit coordinates. Keep R independent.
                    let start = 16 * pixel + 4;
                    let span = start..start + 12;
                    ensure!(span.end <= c.buffers[i].len(), "missing normal");
                    ensure!(
                        !(start / 4..start / 4 + 3).any(|j| c.raced.contains(&(i, j))),
                        "contested normal on draw {step}"
                    );
                    let code = |b: &[u8]| {
                        unpack(&b[span.clone()])
                            .map(|v| v[axis])
                            .ok_or_else(|| Error::msg("invalid normal"))
                    };
                    eprintln!(
                        "normal {step} ref={} gpu={} reset={} isolated={} restored={}",
                        code(&c.buffers[i])?,
                        code(&out[i])?,
                        code(&reset[i])?,
                        code(&only[i])?,
                        code(&rest[i])?
                    );
                    std::sync::Arc::make_mut(&mut isolated.buffers[i].bytes)[span.clone()]
                        .copy_from_slice(&only[i][span.clone()]);
                    rest[i][span.clone()].copy_from_slice(&c.buffers[i][span]);
                }
                restored.buffers[i].bytes = std::mem::take(&mut rest[i]).into();
            }
        }
        for &(entry, i) in &entries {
            ensure!(
                out[i] == repeat[i],
                "unstable output at draw {step}, entry {entry}"
            );
            ensure!(
                out[i].len() == c.buffers[i].len() && reset[i].len() == out[i].len(),
                "inconsistent buffer size"
            );
            if entry == 11
                && let Some(word) = color_word
            {
                let end = (word + 1) * 4;
                ensure!(end <= out[i].len(), "missing color");
                ensure!(
                    !c.raced.contains(&(i, word)),
                    "contested color on draw {step}"
                );
                let bits = |buf: &[u8]| u32::from_le_bytes(buf[end - 4..end].try_into().unwrap());
                eprintln!(
                    "color {step} word={word} ref={:08x} gpu={:08x} reset={:08x}",
                    bits(&c.buffers[i]),
                    bits(&out[i]),
                    bits(&reset[i])
                );
            }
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
                        if !excluded
                            && (x, y) != (a, b)
                            && let Some(history) = &control
                        {
                            eprintln!(
                                "prior contested writes reset: draw {step} entry {entry} pixel {pixel} normal {:?}",
                                read(&history[i])
                            );
                        }
                    }
                }
            }
            cpu.buffers[i].bytes = c.buffers[i].clone();
            gpu.buffers[i].bytes = std::mem::take(&mut out[i]).into();
            if let (Some(w), Some(history)) = (&mut controlled, &mut control) {
                w.buffers[i].bytes = std::mem::take(&mut history[i]).into();
            }
        }
        // Until a contested word differs the original history is the control.
        // Keep the measured GPU outputs intact, including all contested writes.
        for &(i, word) in &c.raced {
            if !entries.iter().any(|&(_, buffer)| buffer == i) {
                continue;
            }
            let span = word * 4..word * 4 + 4;
            let expected = &c.buffers[i][span.clone()];
            if &controlled.as_ref().unwrap_or(&gpu).buffers[i].bytes[span.clone()] != expected {
                let w = controlled.get_or_insert_with(|| gpu.clone());
                std::sync::Arc::make_mut(&mut w.buffers[i].bytes)[span].copy_from_slice(expected);
            }
        }
    }
    eprintln!("seed {seed}: {compared} packed comparisons, {skipped} unrepresentable triples");
    Ok(())
}
