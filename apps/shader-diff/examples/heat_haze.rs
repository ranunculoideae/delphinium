//! Check the fourth lane's heat haze result under every combination of
//! active neighbors. The two kernels use different mask texel strides.
use anyhow::{Error, Result, ensure};
use shader_diff::{
    diff::{host, probe_buffers, shaped, world},
    oracle,
};

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::msg("expected a heat haze container"))?;
    let bytes = std::fs::read(path)?;
    let digest = blake3::hash(&bytes).to_hex();
    let (seed, stride, row, entry, word) = match &digest[..16] {
        "2c2075d881142585" => (2, 4, 6, 10, 108),
        "731a39171b568298" => (1, 8, 4, 12, 188),
        _ => anyhow::bail!("expected a direct or indirect heat haze pass"),
    };
    let card = shaders::emit::host::adapter(false).map_err(Error::msg)?;
    shaders::emit::set_host_max_wave(card.wave_lanes().map_or(0, |l| l.1));
    oracle::set(Some(oracle::on(false)));
    let p = shaped(&bytes).map_err(Error::msg)?;
    let pipeline = host::pipeline(&card, &p.shader, None).map_err(Error::msg)?;
    let base = world(&p.native, &p.shape, seed);
    let index = |slot, entry: usize| -> Option<usize> {
        let t = base.tables.iter().find(|t| t.slot == slot)?;
        Some(base.views.get((*t.entries.get(entry)?)?)?.buffer)
    };
    let mask = index(0, 71).ok_or_else(|| Error::msg("missing mask"))?;
    let output = index(1, entry).ok_or_else(|| Error::msg("missing output"))?;
    let read = |b: &[u8]| f32::from_le_bytes(b[word * 4..word * 4 + 4].try_into().unwrap());
    let mut reference = vec![];
    for off in 0u8..8 {
        let mut w = base.clone();
        let flags = std::sync::Arc::make_mut(&mut w.buffers[mask].bytes);
        ensure!(flags[3 * stride] & (1 << row) == 0, "fourth lane is masked");
        for x in 0..3 {
            let b = &mut flags[x * stride];
            *b = (*b & !(1 << row)) | (((off >> x) & 1) << row);
        }
        let console = probe_buffers(&p.native, &w).map_err(Error::msg)?;
        let actual = host::run_with(&card, &p.shader, &pipeline, &w).map_err(Error::msg)?;
        let expected = read(&console[output]);
        let gpu = read(&actual[output]);
        println!("disabled {off:03b} reference {expected} GPU {gpu}");
        ensure!(
            (expected - gpu).abs() <= 0.00001,
            "heat haze gradient mismatch"
        );
        reference.push(expected);
    }
    ensure!(
        (reference[0] - reference[1]).abs() > 0.1 && reference[0] == reference[7],
        "mask no longer exercises the isolated fourth lane"
    );
    Ok(())
}
