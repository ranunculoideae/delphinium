//! Replay the pedestrian alpha prepasses with the generated constants, then
//! with the 3D texture's actual width and height. Pass a known DXBC regression
//! or an SGD5 archive followed by a 16-digit shader key.
//! The second verdict is a diagnostic and leaves the archive verdict intact.
use anyhow::{Context, Error, Result, ensure};
use shader_diff::diff::{World, prepare, reference};
use std::sync::Arc;

fn set_dimensions(w: &mut World) -> Result<()> {
    let table = w
        .tables
        .iter()
        .find(|t| t.slot == 0)
        .context("missing table 0")?;
    let buffer = |entry: usize| -> Result<usize> {
        let view = table
            .entries
            .get(entry)
            .copied()
            .flatten()
            .context("missing volume binding")?;
        Ok(w.views[view].buffer)
    };
    let image = w.buffers[buffer(120)?].image.context("missing volume")?;
    ensure!(image.ty == 10, "expected a 3D texture");
    // The jitter offsets scale by 4 / width and 4 / height. A zero
    // dimension can send an infinite coordinate into image_sample_lz.
    let constants = buffer(253)?;
    let bytes = Arc::make_mut(&mut w.buffers[constants].bytes);
    let dims = bytes
        .get_mut(0xb50..0xb58)
        .context("missing volume dimensions")?;
    let old = |i| u32::from_le_bytes(dims[i..i + 4].try_into().unwrap());
    println!(
        "seed {} dimensions {}x{} -> {}x{}",
        w.seed,
        old(0),
        old(4),
        image.width,
        image.height
    );
    dims[..4].copy_from_slice(&(image.width as u32).to_le_bytes());
    dims[4..].copy_from_slice(&(image.height as u32).to_le_bytes());
    Ok(())
}

fn container() -> Result<Vec<u8>> {
    let mut args = std::env::args_os().skip(1);
    let path = args
        .next()
        .context("expected a pedestrian prepass container or archive")?;
    let data = std::fs::read(path)?;
    if loader::game::sgd5::is_sgd5(&data) {
        let key = args
            .next()
            .context("expected a 16-digit shader key after the archive")?;
        let key = key.to_str().context("invalid shader key")?;
        ensure!(
            args.next().is_none() && key.len() == 16 && key.bytes().all(|c| c.is_ascii_hexdigit()),
            "expected one 16-digit shader key"
        );
        for record in loader::game::sgd5::records(&data) {
            if record
                .name
                .is_some_and(|n| n.starts_with("PS_PedAlphaPrepass_"))
            {
                let bytes = record.unpack().context("corrupt pedestrian prepass")?;
                if blake3::hash(&bytes).to_hex()[..16].eq_ignore_ascii_case(key) {
                    return Ok(bytes);
                }
            }
        }
        anyhow::bail!("no pedestrian alpha prepass with key {key}");
    }
    let key = blake3::hash(&data).to_hex();
    ensure!(
        args.next().is_none() && matches!(&key[..16], "01832317032258b4" | "01a5cee320e55f84"),
        "expected a known prepass regression or an SGD5 archive and key"
    );
    Ok(data)
}

fn main() -> Result<()> {
    let data = container()?;
    println!("prepass {}", &blake3::hash(&data).to_hex()[..16]);
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    shader_diff::oracle::set(Some(shader_diff::oracle::on(false)));
    let mut p = prepare(&data, &[1, 2, 3, 4]).map_err(|v| Error::msg(v.said().1))?;
    let hosts = std::slice::from_ref(&card);
    let (kind, detail) = p.verdict(hosts).said();
    println!("original {kind} {detail}");
    for (w, result) in &mut p.runs {
        set_dimensions(w)?;
        *result = reference(&p.native, &p.shape, w, false);
    }
    let (kind, detail) = p.verdict(hosts).said();
    println!("control {kind} {detail}");
    Ok(())
}
