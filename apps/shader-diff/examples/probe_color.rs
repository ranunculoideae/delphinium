//! Pass ffdb43445541c981 then 92646708c3651a59 to test probe queue addressing.
//! Exercise two diffuse lighting readers and interior ray resolves.
//! Replay shared far probe and far V-buffer records. This checks
//! each compatible reader in isolation. It does not establish a resource binding
//! between those two passes in a frame. Pass multiple interior containers to
//! check each layout, or just 92646708c3651a59 for the color controls.
use anyhow::{Context, ensure};
use shader_diff::{
    diff::{PROBE_RECORDS as RECORDS, World, host, run_console, shaped, world},
    oracle,
};
use std::sync::Arc;

// The second probe has 128 rays of its own. Word offsets can recur
// across scenes, so keep the input seed alongside each record pair.
#[rustfmt::skip]
const SECOND_PROBE: [(u64, usize, [u32; 3], [u32; 3]); 7] = [
    (49105, 1596, [0xf829c4c2, 0x00007c00, 0xe0006759], [0xf82944c2, 0, 0xe0006759]),
    (49105, 1612, [0xf800bc00, 0xfffefbff, 0x1ffff800], [0xf800bc00, 0xfffe03ff, 0x1ffff800]),
    (49105, 1624, [0xf800bc00, 0xfffe3bff, 0x1ffff800], [0xf800bc00, 0xfffe03ff, 0x1ffff800]),
    (49206, 1612, [0xf8003c00, 0xfffffbff, 0x0ffff800], [0xf8003c00, 0xfffe03ff, 0x0ffff800]),
    (49207, 1600, [0x0800bc00, 0xfffe7fff, 0x1ffff800], [0x0800bc00, 0xfffe03ff, 0x1ffff800]),
    (49207, 1612, [0x08003c00, 0xfffefbff, 0x0ffff800], [0x08003c00, 0xfffe03ff, 0x0ffff800]),
    (49207, 1624, [0x08003c00, 0xfffe3bff, 0x0ffff800], [0x08003c00, 0xfffe03ff, 0x0ffff800]),
];

fn records() -> impl Iterator<Item = (usize, [u32; 3], [u32; 3])> {
    RECORDS
        .into_iter()
        .chain(SECOND_PROBE.into_iter().map(|(seed, word, a, b)| {
            println!("producer {seed} word {word}");
            (word, a, b)
        }))
}

// The resolve binds over 80 MiB of read-only input. Keep the same
// snapshots for the reference and both GPU runs, including in comparisons.
fn dispatch(
    gpu: &shaders::emit::host::Host,
    shader: &shaders::emit::HostShader,
    pipe: &host::Pipeline,
    world: &World,
) -> anyhow::Result<Vec<Arc<Vec<u8>>>> {
    host::run_shared(gpu, shader, pipe, world, None, &|_, _, _| false).map_err(anyhow::Error::msg)
}

fn buffer(w: &World, slot: u8, entry: usize) -> anyhow::Result<usize> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == slot)
        .context("missing resolve table")?;
    let view = table
        .entries
        .get(entry)
        .copied()
        .flatten()
        .context("missing resolve entry")?;
    Ok(w.views[view].buffer)
}

fn put(w: &mut World, slot: u8, entry: usize, byte: usize, value: u32) -> anyhow::Result<()> {
    let i = buffer(w, slot, entry)?;
    Arc::make_mut(&mut w.buffers[i].bytes)
        .get_mut(byte..byte + 4)
        .context("short resolve input")?
        .copy_from_slice(&value.to_le_bytes());
    Ok(())
}

// Keep the same queue and compare the two record sets on each device
// independently. Also report CPU/GPU differences common to both sets.
fn diffuse_reader(input: &[u8], miss: bool) -> anyhow::Result<()> {
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    oracle::set(Some(oracle::on(false)));
    let p = shaped(input).map_err(anyhow::Error::msg)?;
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut differences = 0;
    let second = SECOND_PROBE.map(|(_, i, a, b)| (i, a, b));
    for (seed, batch) in [1, 2, 3, 4]
        .into_iter()
        .flat_map(|seed| [(seed, RECORDS), (seed, second)])
    {
        let mut base = world(&p.native, &p.shape, seed);
        base.groups = [1; 3];
        let hit = if miss {
            // One bin. The queue packs ray X in the high half.
            for (_, values) in &mut base.constants {
                values.fill(0);
            }
            for (entry, value) in [(8, 0), (6, 7), (10, 0)] {
                put(&mut base, 1, entry, 0, value)?;
            }
            for i in 0..batch.len() {
                put(&mut base, 1, 11, i * 4, (i as u32) << 16)?;
            }
            4
        } else {
            put(&mut base, 1, 12, 0, 7f32.to_bits())?;
            put(&mut base, 1, 12, 4, 1f32.to_bits())?;
            let directions = buffer(&base, 1, 7)?;
            Arc::make_mut(&mut base.buffers[directions].bytes).fill(0);
            3
        };
        let addr = base.buffers[buffer(&base, 1, hit)?].address;
        let outputs: &[usize] = if miss { &[13, 14] } else { &[9] };
        let mut baseline = None;
        for replacement in [false, true] {
            let mut w = base.clone();
            for (i, (_, a, b)) in batch.into_iter().enumerate() {
                let record = if replacement { b } else { a };
                for (j, word) in record.into_iter().enumerate() {
                    put(&mut w, 1, hit, 12 * i + 4 * j, word)?;
                }
            }
            let cpu = run_console(&p.native, &w).map_err(anyhow::Error::msg)?;
            ensure!(
                cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
                "ambiguous result"
            );
            for (i, (_, record, _)) in batch.into_iter().enumerate() {
                let read = |byte| cpu.took.read.contains(&(addr + 12 * i as u64 + byte));
                ensure!(
                    read(8) && !read(4) && read(0) == (miss || record[2] >> 31 != 0),
                    "unexpected hit reads for {i}"
                );
            }
            let actual = dispatch(&gpu, &p.shader, &pipe, &w)?;
            let repeat = dispatch(&gpu, &p.shader, &pipe, &w)?;
            ensure!(actual == repeat, "unstable GPU result");
            let mut snapshot = Vec::new();
            for &entry in outputs {
                let k = buffer(&w, 1, entry)?;
                let expected = &cpu.buffers[k];
                ensure!(
                    expected != &w.buffers[k].bytes && actual[k] != w.buffers[k].bytes,
                    "no output at {entry}"
                );
                ensure!(expected.len() == actual[k].len());
                let mut count = 0;
                for (i, (a, b)) in expected
                    .chunks_exact(4)
                    .zip(actual[k].chunks_exact(4))
                    .enumerate()
                {
                    if a != b {
                        if count == 0 {
                            println!(
                                "seed {seed} replacement {replacement} entry {entry} word {i} CPU {:08x} GPU {:08x}",
                                u32::from_le_bytes(a.try_into()?),
                                u32::from_le_bytes(b.try_into()?)
                            );
                        }
                        count += 1;
                    }
                }
                differences += count;
                snapshot.push((Arc::clone(expected), Arc::clone(&actual[k])));
            }
            if let Some(first) = baseline {
                ensure!(first == snapshot, "record effect at seed {seed}");
            }
            baseline = Some(snapshot);
        }
        println!(
            "seed {seed} batch starting at word {} identical outputs across record sets",
            batch[0].0
        );
    }
    ensure!(
        differences == 0,
        "{differences} CPU/GPU word differences across both sets"
    );
    Ok(())
}

fn queue_interior(w: &mut World) -> anyhow::Result<()> {
    w.groups = [1, 1, 1];
    // One queued hit at pixel zero, dispatch key and material zero, mode two.
    let constants = &mut w
        .constants
        .iter_mut()
        .find(|(s, _)| *s == 2)
        .context("missing pass constants")?
        .1;
    constants[..2].copy_from_slice(&[0, 2]);
    for (s, e, at, value) in [
        (1, 9, 0, 0),
        (1, 11, 0, 0),
        (1, 8, 52, 0),
        (0, 36, 0, 0),
        (0, 36, 8, 0),
        (0, 52, 0x710, 0),
        (1, 7, 0, 1),
        (1, 12, 0, 0),
        (1, 6, 0, 0),
        (1, 6, 8, 1 << 31),
        (1, 14, 0, (-0.5f32).to_bits()),
        (1, 25, 64, 1f32.to_bits()),
    ] {
        // The variants without a screen tag omit this descriptor.
        if e != 14 || buffer(w, s, e).is_ok() {
            put(w, s, e, at, value)?;
        }
    }

    Ok(())
}

// Compare every output on both devices. A change caused by the record
// and a difference between devices are independent observations.
fn interior_records(input: &[u8]) -> anyhow::Result<usize> {
    let hash = blake3::hash(input).to_hex();
    let key = &hash[..16];
    // Use a fixed input per layout with a live queue and finite texture coordinates.
    let seed = match key {
        "08f914eec26d44e7" | "631d7f5bc2692fd2" | "e82463dae16a79ee" => 6,
        "245c03778498b495" | "5dc7c4abc75d1545" | "c60a8cc2683470c3" | "d84645aebf8dca8f"
        | "d91b2ffb8db48ce4" => 7,
        "9aa61fc93f91d095" => 12,
        "d69f75770edf6e01" => 16,
        "8d7bf99583310094" | "8ddb224ef5dd08ab" | "92646708c3651a59" | "d46dfa0a902264ca"
        | "de63a341789daddc" => 53,
        _ => anyhow::bail!("unexpected interior resolve {key}"),
    };
    println!("{key} seed {seed}");
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    oracle::set(Some(oracle::on(false)));
    let p = shaped(input).map_err(anyhow::Error::msg)?;
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut w = world(&p.native, &p.shape, seed);

    let mut differences = 0;
    queue_interior(&mut w)?;
    let material = buffer(&w, 0, 52)?;
    // Replay all three words together. The producers replicate each word
    // across a float4. This resolve reads one channel from each element.
    // Bit 29 of word two selects the other instance table at entry 4.
    Arc::make_mut(&mut w.buffers[material].bytes)[0x70e] |= 16;
    for instance in [0, 2] {
        put(&mut w, 1, 4, 64 * instance + 52, 0)?;
    }
    for (index, reference, replacement) in records() {
        let valid = reference[2] >> 31 != 0;
        let color = (reference[1] >> 10) & 127;
        ensure!(
            reference[2] == replacement[2] && (!valid || color != 0),
            "bad fixture {index}"
        );

        let hit = w.buffers[buffer(&w, 1, 6)?].address;
        let addr = w.buffers[buffer(&w, 0, 15)?].address;
        if valid {
            put(&mut w, 0, 15, (color as usize - 1) * 4, 0xff4080)?;
        }
        let mut first = None;
        for record in [reference, replacement] {
            for (i, word) in record.into_iter().enumerate() {
                put(&mut w, 1, 6, 4 * i, word)?;
            }
            let cpu = run_console(&p.native, &w).map_err(anyhow::Error::msg)?;
            ensure!(
                cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
                "ambiguous replay"
            );
            ensure!(
                (0..3).all(|i| cpu.took.read.contains(&(hit + 4 * i))),
                "hit unread"
            );
            ensure!(cpu.took.stored.is_empty() == !valid, "store mismatch");
            if valid {
                ensure!(
                    cpu.took.read.contains(&(addr + 4 * (color - 1) as u64))
                        == (record == reference),
                    "lookup mismatch"
                );
            }
            let run = || dispatch(&gpu, &p.shader, &pipe, &w);
            let actual = run()?;
            ensure!(actual == run()?, "unstable dispatch at record {index}");
            ensure!(actual.len() == cpu.buffers.len(), "buffer count mismatch");
            let mut snapshot = Vec::new();
            for (i, (a, b)) in cpu.buffers.iter().zip(&actual).enumerate() {
                ensure!(
                    a.len() == b.len()
                        && a.chunks_exact(4).remainder() == b.chunks_exact(4).remainder(),
                    "buffer {i} size or trailing bytes differ"
                );
                if a.as_slice() != b.as_slice() {
                    for (j, (x, y)) in a
                        .chunks_exact(4)
                        .zip(b.chunks_exact(4))
                        .enumerate()
                        .filter(|(_, (x, y))| x != y)
                    {
                        if differences < 8 {
                            println!(
                                "word {index} buffer {i} offset {j} {:08x} {:08x}",
                                u32::from_le_bytes(x.try_into()?),
                                u32::from_le_bytes(y.try_into()?)
                            );
                        }
                        differences += 1;
                    }
                }
                if w.views.iter().any(|v| v.uav && v.buffer == i) {
                    snapshot.push((Arc::clone(a), Arc::clone(b)));
                }
            }
            ensure!(!snapshot.is_empty(), "missing outputs");
            if let Some(previous) = first.take() {
                let mut cpu_changed = false;
                let mut gpu_changed = false;
                for ((x, y), (a, b)) in snapshot.iter().zip(previous) {
                    cpu_changed |= *x != a;
                    gpu_changed |= *y != b;
                }
                ensure!(
                    cpu_changed == gpu_changed && (valid || !cpu_changed),
                    "record effect mismatch at {index}"
                );
                ensure!(
                    cpu_changed == (valid && key == "92646708c3651a59"),
                    "unexpected record effect at {index}"
                );
                if cpu_changed {
                    println!("changed output at {index}");
                }
            } else {
                first = Some(snapshot);
            }
        }
    }
    println!("{key} {differences} differing words");
    Ok(differences)
}

fn routed_hits(scene: &mut World, probe: u32, replacement: bool) -> anyhow::Result<u64> {
    let tag = buffer(scene, 1, 14)?;
    for x in Arc::make_mut(&mut scene.buffers[tag].bytes).chunks_exact_mut(4) {
        x.copy_from_slice(&(-0.5f32).to_le_bytes());
    }
    let hit = buffer(scene, 1, 6)?;
    scene.buffers[hit].bytes = Arc::new(vec![0; 256 * 12]);
    let addr = scene.buffers[hit].address;
    let material = buffer(scene, 0, 52)?;
    Arc::make_mut(&mut scene.buffers[material].bytes)[0x70e] |= 16;
    for instance in [0, 2] {
        put(scene, 1, 4, 64 * instance + 52, 0)?;
    }
    let (_, index, a, b) = SECOND_PROBE[0];
    let hits = if probe == 0 {
        &RECORDS[1..4]
    } else {
        &[(index, a, b)][..]
    };
    for &(index, a, b) in hits {
        put(
            scene,
            0,
            15,
            (((a[1] >> 10) & 127) - 1) as usize * 4,
            0xff4080,
        )?;
        for (j, bits) in (if replacement { b } else { a }).into_iter().enumerate() {
            put(scene, 1, 6, 12 * (index / 12) + 4 * j, bits)?;
        }
    }
    Ok(addr)
}

fn probe_bins(input: &[u8], reader: &[u8]) -> anyhow::Result<()> {
    ensure!(
        blake3::hash(reader)
            .to_hex()
            .starts_with("92646708c3651a59")
    );
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    oracle::set(Some(oracle::on(false)));
    let p = shaped(input).map_err(anyhow::Error::msg)?;
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut w = world(&p.native, &p.shape, 1);
    w.groups = [8, 1, 1];
    for (slot, e, at, x) in [(0, 28, 0x704, 2), (0, 28, 0x708, 1), (1, 4, 0x1f4, 1)] {
        put(&mut w, slot, e, at, x)?;
    }
    for e in 0..4 {
        let b = buffer(&w, 1, e)?;

        Arc::make_mut(&mut w.buffers[b].bytes).fill(0);
    }
    let r = shaped(reader).map_err(anyhow::Error::msg)?;
    let resolver = host::pipeline(&gpu, &r.shader, None).map_err(anyhow::Error::msg)?;
    // Entry 10 in the two probe traces, collapsed from four channels to R32.
    // Seed 49141 uses miss bin 0 and seed 49105 uses 32.
    for miss in [0, 32] {
        let mut bins = vec![Vec::new(); 33];
        for probe in 0..2 {
            for ray in 0..128 {
                let bin = match ray {
                    1..=3 | 5 => 1,
                    4 | 8 => 5,
                    13..=15 => 9,
                    0 | 6 | 7 | 9..=12 => miss,
                    _ => 65535,
                };
                put(&mut w, 1, 1, 4 * (128 * probe + ray), bin)?;
                if bin != 65535 {
                    bins[bin as usize].push(((ray as u32) << 16) | probe as u32);
                }
            }
        }
        let mut start = 0;
        for (bin, list) in bins.iter().enumerate() {
            put(&mut w, 1, 0, 4 * bin, start)?;
            start += list.len() as u32;
        }
        let cpu = run_console(&p.native, &w).map_err(anyhow::Error::msg)?;
        let actual = dispatch(&gpu, &p.shader, &pipe, &w)?;
        let q = buffer(&w, 1, 2)?;
        let count = buffer(&w, 1, 3)?;
        let word = |v: &[u8], i: usize| u32::from_le_bytes(v[4 * i..4 * i + 4].try_into().unwrap());
        let mut start = 0;
        // Workgroups can append in either order within a bin.
        for (bin, list) in bins.iter_mut().enumerate() {
            list.sort_unstable();
            for (counts, queue) in [
                (&cpu.buffers[count][..], &cpu.buffers[q][..]),
                (&actual[count][..], &actual[q][..]),
            ] {
                ensure!(
                    word(counts, bin) as usize == list.len(),
                    "bin {bin} count {}",
                    word(counts, bin)
                );
                let mut got = (start..start + list.len())
                    .map(|i| word(queue, i * 4))
                    .collect::<Vec<_>>();
                got.sort_unstable();
                ensure!(&got == list, "bin {bin} {got:?} expected {list:?}");
            }
            start += list.len();
        }
        // Isolate one queued coordinate at its GPU append offset.
        // Binding this queue to the interior shader is a hypothetical control.
        for (probe, ray, bin) in [(0, 2, 1), (0, 4, 5), (0, 5, 1), (1, 5, 1)] {
            if (probe == 0) != (miss == 0) {
                continue;
            }
            let start = word(&w.buffers[buffer(&w, 1, 0)?].bytes, bin) as usize;
            let offset = (start..start + bins[bin].len())
                .find(|&i| word(&actual[q], 4 * i) == ((ray << 16) | probe))
                .context("missing hit")?;
            let coord = word(&actual[q], 4 * offset);
            let mut scene = world(&r.native, &r.shape, 53);
            queue_interior(&mut scene)?;
            put(&mut scene, 1, 9, 0, bin as u32)?;
            put(&mut scene, 1, 7, 4 * bin, 1)?;
            put(&mut scene, 1, 11, 4 * bin, offset as u32)?;
            put(&mut scene, 1, 12, 4 * offset, coord)?;
            // The resolve uses ray * width + probe. Preserve the producer's
            // probe * 128 + ray layout and check for reads of a different hit.
            for width in [2, 6] {
                put(&mut scene, 1, 25, 0, (width as f32).to_bits())?;
                let mut previous = None;
                let reads_disputed_hit = width == 2 && ray == 2 && probe == 0;
                for replacement in [false, true] {
                    let addr = routed_hits(&mut scene, probe, replacement)?;
                    let cpu = run_console(&r.native, &scene).map_err(anyhow::Error::msg)?;
                    let read: Vec<_> = (0..256 * 3)
                        .filter(|i| cpu.took.read.contains(&(addr + 4 * i)))
                        .collect();
                    let at = 3 * u64::from(ray * width + probe);
                    ensure!(
                        read == [at, at + 1, at + 2],
                        "coord {coord:x} read {read:?}"
                    );
                    ensure!(
                        cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
                        "ambiguous resolve"
                    );
                    let run = || dispatch(&gpu, &r.shader, &resolver, &scene);
                    let gpu_out = run()?;
                    ensure!(
                        gpu_out == run()? && gpu_out.len() == cpu.buffers.len(),
                        "unstable or incomplete resolve"
                    );
                    ensure!(
                        cpu.buffers.iter().zip(&gpu_out).all(|(x, y)| x == y),
                        "mismatch {coord:x} {width}"
                    );
                    ensure!(
                        cpu.took.stored.is_empty() != reads_disputed_hit,
                        "unexpected store"
                    );
                    let output = &gpu_out[buffer(&scene, 1, 22)?];
                    if let Some(old) = previous {
                        ensure!(
                            (output != &old) == reads_disputed_hit,
                            "unexpected record effect"
                        );
                        println!(
                            "coord {coord:x} width {width} read {read:?} changed {}",
                            output != &old
                        );
                    }
                    previous = Some(Arc::clone(output));
                }
            }
        }
        println!("miss {miss} queue ok");
    }
    Ok(())
}

fn main() -> anyhow::Result<()> {
    if std::env::args_os().len() == 3 {
        let input = std::fs::read(std::env::args_os().nth(1).unwrap())?;
        if blake3::hash(&input)
            .to_hex()
            .starts_with("ffdb43445541c981")
        {
            return probe_bins(&input, &std::fs::read(std::env::args_os().nth(2).unwrap())?);
        }
    }
    if std::env::args_os().len() > 2 {
        let mut total = 0;
        for file in std::env::args_os().skip(1) {
            total +=
                interior_records(&std::fs::read(&file)?).with_context(|| format!("{file:?}"))?;
        }
        ensure!(total == 0, "{total} differing words");
        return Ok(());
    }
    let path = std::env::args_os()
        .nth(1)
        .context("expected a probe reader container")?;
    let input = std::fs::read(path)?;
    match &blake3::hash(&input).to_hex()[..16] {
        "b48d48f8304e5bd3" => return diffuse_reader(&input, true),
        "d1dd30f425ea54d4" => return diffuse_reader(&input, false),
        "92646708c3651a59" => {}
        _ => {
            let differences = interior_records(&input)?;
            ensure!(differences == 0, "{differences} differing words");
            return Ok(());
        }
    }
    let gpu = shaders::emit::host::adapter(false).map_err(anyhow::Error::msg)?;
    shaders::emit::set_host_max_wave(gpu.wave_lanes().context("unknown wave size")?.1);
    shaders::emit::set_view_heap_limit(999999);
    shaders::emit::set_view_title_limit(606782);
    oracle::set(Some(oracle::on(false)));
    let p = shaped(&input).map_err(anyhow::Error::msg)?;
    let pipe = host::pipeline(&gpu, &p.shader, None).map_err(anyhow::Error::msg)?;
    let mut w = world(&p.native, &p.shape, 53);
    queue_interior(&mut w)?;
    let material = buffer(&w, 0, 52)?;
    let output = buffer(&w, 1, 22)?;
    let check = |w: &World| -> anyhow::Result<_> {
        let cpu = run_console(&p.native, w).map_err(anyhow::Error::msg)?;
        ensure!(
            cpu.raced.is_empty() && cpu.unstreamed.is_empty(),
            "ambiguous result"
        );
        for run in 1..=2 {
            let actual = dispatch(&gpu, &p.shader, &pipe, w)?;
            ensure!(actual.len() == cpu.buffers.len(), "buffer count mismatch");
            for (i, (a, b)) in cpu.buffers.iter().zip(&actual).enumerate() {
                ensure!(
                    a.as_slice() == b.as_slice(),
                    "buffer {i} mismatch on run {run}"
                );
            }
        }
        Ok(cpu)
    };
    let mut baseline = None;
    // The select at 0x4b0c keeps the lookup when material bit 20 is set.
    for enabled in [false, true] {
        let flags = &mut Arc::make_mut(&mut w.buffers[material].bytes)[0x70e];
        *flags = (*flags & !16) | (u8::from(enabled) << 4);
        for rgb in [0, 0xff4080] {
            put(&mut w, 0, 15, 93 * 4, rgb)?;
            for packed in [0, 0x17800] {
                put(&mut w, 1, 6, 4, packed)?;
                let cpu = check(&w).with_context(|| {
                    format!("enabled {enabled}, RGB {rgb:x}, packed {packed:x}")
                })?;
                ensure!(
                    cpu.took.ran.contains(&0x560)
                        && cpu.took.ran.contains(&0x27f0) == (packed != 0),
                    "unexpected lookup path"
                );
                let bytes = &cpu.buffers[output];
                let value = f32::from_le_bytes(bytes[..4].try_into()?);
                let original = baseline.get_or_insert(value);
                let changes = enabled && rgb != 0 && packed != 0;
                ensure!(
                    value.is_finite() && (value != *original) == changes,
                    "unexpected color response {value}"
                );
                println!("enabled {enabled} RGB {rgb:06x} packed {packed:08x} output {value}");
            }
        }
    }
    // Replay all three words together. The producers replicate each word
    // across a float4. This resolve reads one channel from each element.
    // Bit 29 of word two selects the other instance table at entry 4.
    Arc::make_mut(&mut w.buffers[material].bytes)[0x70e] |= 16;
    for instance in [0, 2] {
        put(&mut w, 1, 4, 64 * instance + 52, 0)?;
    }
    for (index, reference, replacement) in records() {
        let valid = reference[2] >> 31 != 0;
        let color = (reference[1] >> 10) & 127;
        ensure!(
            reference[2] == replacement[2] && (!valid || color != 0),
            "bad fixture {index}"
        );
        let mut black = None;
        for rgb in [0, 0xff4080] {
            if valid {
                put(&mut w, 0, 15, (color as usize - 1) * 4, rgb)?;
            }
            for record in [reference, replacement] {
                for (i, word) in record.into_iter().enumerate() {
                    put(&mut w, 1, 6, i * 4, word)?;
                }
                let cpu = check(&w).with_context(|| format!("record {index} RGB {rgb:x}"))?;
                let ran = |pc| cpu.took.ran.contains(&pc);
                ensure!(
                    ran(0x560) && ran(0x568) && ran(0x570),
                    "incomplete read {index}"
                );
                ensure!(
                    ran(0x27f0) == (valid && record == reference),
                    "wrong lookup for {index}"
                );
                ensure!(ran(0x17f24) == valid, "wrong store for {index}");
                // Seed 49105 changes both bit 15 in the first word and
                // the color index. Swap only the first word to isolate it.
                if reference[0] != replacement[0] && reference[1] != replacement[1] {
                    put(&mut w, 1, 6, 0, record[0] ^ (reference[0] ^ replacement[0]))?;
                    let other = check(&w)?;
                    ensure!(
                        other.buffers[output] == cpu.buffers[output],
                        "first word changed color at {index}"
                    );
                }
                let bytes = &cpu.buffers[output];
                if valid {
                    let value = f32::from_le_bytes(bytes[..4].try_into()?);
                    let changed = record == reference && rgb != 0;
                    ensure!(
                        value.is_finite() && (value != *black.get_or_insert(value)) == changed,
                        "unexpected response for {index}"
                    );
                    println!("word {index} record {record:08x?} RGB {rgb:06x} output {value}");
                } else {
                    ensure!(
                        bytes == &w.buffers[output].bytes,
                        "miss wrote output for {index}"
                    );
                }
            }
            if !valid {
                println!("word {index} both records skipped");
                break;
            }
        }
    }
    Ok(())
}
