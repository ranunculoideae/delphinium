//! Check the lists assigned to individual disturbances even when the
//! atomic allocator gives each group a different starting offset.
use anyhow::{Error, Result, ensure};
use shader_diff::diff::{host, rounding_step, shaped, world};
use std::sync::Arc;

fn check(lists: &[u8], headers: &[u8], counter: &[u8], boxes: &[[f32; 4]]) -> Result<Vec<u32>> {
    let word = |b: &[u8], n: usize| u32::from_le_bytes(b[n * 4..n * 4 + 4].try_into().unwrap());
    let mut used = vec![false; lists.len() / 4];
    let mut offsets = Vec::new();
    for (i, a) in boxes.iter().enumerate() {
        let neighbors: Vec<_> = boxes
            .iter()
            .enumerate()
            .filter(|(j, b)| {
                i != *j && a[0] <= b[1] && a[1] >= b[0] && a[2] <= b[3] && a[3] >= b[2]
            })
            .map(|(j, _)| j as u32)
            .collect();
        let start = word(headers, 4 * i + 1) as usize;
        offsets.push(start as u32);
        ensure!(
            word(headers, 4 * i) == u32::from(!neighbors.is_empty()),
            "flag for {i}"
        );
        ensure!(
            word(headers, 4 * i + 2) as usize == neighbors.len(),
            "count for {i}"
        );
        ensure!(start <= used.len() - neighbors.len(), "range for {i}");
        for (k, expected) in neighbors.into_iter().enumerate() {
            ensure!(!used[start + k], "slot reused for {i}");
            used[start + k] = true;
            ensure!(
                word(lists, start + k) == expected,
                "wrong neighbor for {i} at {k}"
            );
        }
    }
    let end = word(counter, 0) as usize;
    ensure!(
        end <= used.len() && used.iter().enumerate().all(|(i, &v)| v == (i < end)),
        "allocation gaps"
    );
    ensure!(
        lists[4 * end..].iter().all(|&v| v == 0xa5),
        "write after list"
    );
    Ok(offsets)
}

fn main() -> Result<()> {
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    let bytes = std::fs::read(
        std::env::args_os()
            .nth(1)
            .ok_or_else(|| Error::msg("expected CS_GenerateDisturbOverlappingPairs"))?,
    )?;
    ensure!(&blake3::hash(&bytes).to_hex()[..16] == "25328ea424d08c00");
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let mut w = world(&p.native, &p.shape, 1);
    let t = w.tables.iter().find(|t| t.slot == 0).unwrap();
    let [input, list, header, count, params] =
        [0usize, 1, 2, 3, 4].map(|i| w.views[t.entries[i].unwrap()].buffer);
    for (n, extent) in [(8, 0.5), (8, 1.0), (9, 1.5), (16, 8.0)] {
        let boxes: Vec<_> = (0..n)
            .map(|i| {
                // Leave one isolated box alongside overlapping ones.
                let x = if n == 9 && i == 8 {
                    9.0
                } else {
                    (i % 4) as f32
                };
                let y = (i / 4) as f32;
                [x, x + extent, y, y + extent]
            })
            .collect();
        w.groups = [n, 1, 1];
        for (dst, v) in Arc::make_mut(&mut w.buffers[input].bytes)
            .chunks_exact_mut(4)
            .zip(boxes.iter().flatten())
        {
            dst.copy_from_slice(&v.to_le_bytes());
        }
        Arc::make_mut(&mut w.buffers[params].bytes)[..4].copy_from_slice(&n.to_le_bytes());
        for b in [list, header, count] {
            Arc::make_mut(&mut w.buffers[b].bytes).fill(if b == list { 0xa5 } else { 0 });
        }
        let cpu = rounding_step(&p.native, &w, false).map_err(Error::msg)?;
        let reference = check(&cpu[list], &cpu[header], &cpu[count], &boxes)?;
        // A permutation keeps the multiset but can break an individual list.
        if n == 16 {
            let mut wrong = cpu[list].as_ref().clone();
            // Box zero starts with neighbor one and box one with zero.
            for byte in 0..4 {
                wrong.swap(
                    4 * reference[0] as usize + byte,
                    4 * reference[1] as usize + byte,
                );
            }
            ensure!(check(&wrong, &cpu[header], &cpu[count], &boxes).is_err());
        }
        let mut reordered = 0;
        for _ in 0..16 {
            let gpu = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
            let offsets = check(&gpu[list], &gpu[header], &gpu[count], &boxes)?;
            reordered += usize::from(reference != offsets);
        }
        println!("{n} boxes, extent {extent}, {reordered}/16 allocations reordered");
    }
    Ok(())
}
