//! Follow packed weathering decal normals and sRGB values through repeated draws.
//! Run with the original container and one seed. Each path consumes all
//! six of its own writable textures. A third draw uses reference inputs
//! on the GPU to separate single-draw differences from inherited ones.
//! For two known drift cases also isolate one normal's history in both
//! directions. Write those controls to stderr to preserve the data table.
//! A separate history replaces only contested words after each draw. Read
//! it before applying the current draw's corrections to test inheritance.
//! The wet underwater decal also gets a synthetic UNORM8 round trip with
//! fresh component normals. This does not establish the game's bindings.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{Prepared, World, host, prepare, reference};
use std::sync::Arc;

fn unorm8(word: &[u8]) -> u8 {
    let x = f32::from_le_bytes(word.try_into().unwrap());
    // A rounded f32 product can create a spurious halfway case.
    (f64::from(x.clamp(0., 1.)) * 255.).round_ties_even() as u8
}

fn store_unorm8(bytes: &mut [u8]) {
    for word in bytes.chunks_exact_mut(4) {
        word.copy_from_slice(&(f32::from(unorm8(word)) / 255.).to_le_bytes());
    }
}

fn wet_history(
    p: &Prepared,
    mut cpu: World,
    entries: &[(usize, usize)],
    run: &impl Fn(&World) -> Result<Vec<Vec<u8>>>,
) -> Result<()> {
    // The shader decodes sRGB at 0x210, a paired square-root encoding at
    // 0x20a4 and two 12-bit coordinates from three bytes at 0x52c.
    let normalized = |entry| matches!(entry, 11 | 14 | 15 | 16);
    for &(entry, i) in entries {
        if normalized(entry) {
            store_unorm8(Arc::make_mut(&mut cpu.buffers[i].bytes).as_mut_slice());
        }
    }
    let mut gpu = cpu.clone();
    for step in 1..=16 {
        let c = reference(&p.native, &p.shape, &cpu, false).map_err(Error::msg)?;
        let reset = run(&cpu)?;
        let mut out = run(&gpu)?;
        ensure!(out == run(&gpu)?, "unstable UNORM8 draw {step}");
        for &(entry, i) in entries {
            let expected = &c.buffers[i];
            ensure!(expected.len() == out[i].len() && expected.len() == reset[i].len());
            if normalized(entry) {
                let (mut changed, mut direct, mut inherited, mut excluded, mut nonfinite) =
                    (0, 0, 0, 0, 0);
                for (j, a) in expected.chunks_exact(4).enumerate() {
                    let b = &out[i][4 * j..4 * j + 4];
                    let r = &reset[i][4 * j..4 * j + 4];
                    if c.raced.contains(&(i, j)) {
                        excluded += 1;
                        continue;
                    }
                    if [a, b, r]
                        .iter()
                        .any(|&w| !f32::from_le_bytes(w.try_into().unwrap()).is_finite())
                    {
                        nonfinite += 1;
                    }
                    let codes = [a, b, r].map(unorm8);
                    if (codes[0] != codes[1] || codes[0] != codes[2]) && changed + direct == 0 {
                        let bits = [a, b, r].map(|w| u32::from_le_bytes(w.try_into().unwrap()));
                        eprintln!(
                            "first-byte seed={} draw={step} entry={entry} word={j} reference_gpu_reset={codes:?} bits={bits:08x?}",
                            cpu.seed
                        );
                    }
                    let [a, b, r] = codes;
                    changed += usize::from(a != b);
                    direct += usize::from(a != r);
                    inherited += usize::from(b != r);
                }
                eprintln!(
                    "unorm8 seed={} draw={step} entry={entry} changed={changed} direct={direct} inherited={inherited} excluded={excluded} nonfinite={nonfinite}",
                    cpu.seed
                );
                // Entry 14 consumes XYZ at 0x22b8 but exports octahedral
                // bytes at 0x52e8. Compare that output, then refresh XYZ.
                if entry == 14 {
                    continue;
                }
                cpu.buffers[i].bytes = Arc::clone(expected);
                store_unorm8(Arc::make_mut(&mut cpu.buffers[i].bytes).as_mut_slice());
                store_unorm8(&mut out[i]);
            } else {
                cpu.buffers[i].bytes = Arc::clone(expected);
            }
            gpu.buffers[i].bytes = std::mem::take(&mut out[i]).into();
        }
    }
    Ok(())
}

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
    if &hash[..16] == "33076f25f1436137" {
        wet_history(&p, cpu.clone(), &entries, &run)?;
    }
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

#[test]
fn normalized_bytes_survive_feedback_and_round_once() {
    for code in 0..=255u8 {
        let mut word = (f32::from(code) / 255.).to_le_bytes();
        let before = word;
        store_unorm8(&mut word);
        assert_eq!(word, before);
    }
    for (x, code) in [(-1., 0), (0.5, 128), (2., 255), (0.5 / 255., 1)] {
        assert_eq!(unorm8(&f32::to_le_bytes(x)), code);
    }
}
