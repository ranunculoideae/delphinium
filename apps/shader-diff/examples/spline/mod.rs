//! Archive keys for each smh_sim variant in estimate, wave, solve order.
pub const KERNELS: [[&str; 3]; 4] = [
    ["b8c6ee7eb35f23ea", "5da83868971acee9", "d474a0f15cd0f545"],
    ["deec5fb86d9cc5f3", "1ea7e2dbf731c8dc", "889d32cc4e668148"],
    ["ab82f8d3b0809138", "4e0a71f8c27a9b74", "7353bdc4c2c79fd1"],
    ["418f3fdf020b9eda", "e35b7de6a9d2bfd4", "9faf21803c0d8eea"],
];

pub fn output(w: &shader_diff::diff::World) -> anyhow::Result<usize> {
    use shader_diff::diff::Kind;
    let mut outputs = w.views.iter().filter(|v| v.uav);
    let output = outputs
        .next()
        .ok_or_else(|| anyhow::anyhow!("missing spline buffer"))?;
    anyhow::ensure!(
        output.kind == Kind::Structured(36) && outputs.next().is_none(),
        "unexpected spline layout"
    );
    Ok(output.buffer)
}
