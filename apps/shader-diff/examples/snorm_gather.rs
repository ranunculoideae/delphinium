//! Run with cargo run -p shader-diff --example snorm_gather on the target adapter.
//! Measure GatherRed on every RGBA8_SNORM code independently of any shader verdict.
use shader_diff::interp::{ImageDescriptor, Sample, SampleLane};

fn main() -> Result<(), String> {
    shaders::emit::set_view_heap_limit(999_999);
    shaders::emit::set_view_title_limit(999_998 - (1 << 17) - (1 << 18));
    let mut sample = shader_diff::oracle::on(false);
    let mut pixels = vec![0; 32 * 32 * 4];
    let mut request = Sample {
        image: ImageDescriptor {
            ty: 9,
            width: 32,
            height: 32,
            format: 57,
            dst_sel: [4, 5, 6, 7],
            ..Default::default()
        },
        gather: Some(0),
        ..Default::default()
    };
    // Center each gather on four copies of one code, so tap order is immaterial.
    for code in 0..256 {
        let (x, y) = ((code % 16) * 2, (code / 16) * 2);
        for dy in 0..2 {
            for dx in 0..2 {
                pixels[((y + dy) * 32 + x + dx) * 4] = code as u8;
            }
        }
        request.lanes.push(SampleLane {
            at: [(x + 1) as f32 / 32., (y + 1) as f32 / 32., 0.],
            ..Default::default()
        });
    }
    let results = sample(&request, &pixels)?;
    if results.len() != request.lanes.len() {
        return Err("incomplete gather readback".into());
    }
    let mut direct = 0;
    let mut expanded = 0;
    let mut max_error = 0f64;
    let mut sum = 0.;
    for (i, taps) in results.iter().enumerate() {
        let code = i32::from((i as i8).max(-127));
        let ideal = f64::from(code) / 127.;
        // Observed on RTX PRO 6000 Blackwell. The final correction switches
        // at +64 and -65, so simply rounding ideal * 32767 misses -64.
        let via16 = f64::from(code * 258 + ((code + 64) >> 7)) / 32767.;
        for &tap in taps {
            if !tap.is_finite() {
                return Err(format!("nonfinite gather for code {}", i as i8));
            }
            direct += usize::from(tap.to_bits() == (ideal as f32).to_bits());
            expanded += usize::from(tap.to_bits() == (via16 as f32).to_bits());
            let error = f64::from(tap) - ideal;
            max_error = max_error.max(error.abs());
            sum += error;
        }
        if !taps.iter().all(|&v| v == ideal as f32 || v == via16 as f32) {
            println!("other code {} {taps:?}", i as i8);
        }
    }
    let count = results.len() * 4;
    println!(
        "{count} taps, direct {direct}, expanded {expanded}, max absolute error {max_error:e}, mean signed error {:e}",
        sum / count as f64
    );
    Ok(())
}
