use crate::{
    hip::{self, Buffer, Kind, Result, Stream, MIB},
    percentile,
    scatter::{Shape, SHAPES},
};
use std::{
    arch::x86_64::*,
    ffi::{c_char, CStr},
    os::windows::ffi::OsStrExt,
    path::Path,
    time::Instant,
};

extern "C" {
    fn dp_open(pages: u32, bytes: u64, scale: i32, shader: *const u16) -> *const c_char;
    fn dp_staging_map(bytes: u32) -> *const u8;
    fn dp_staging_unmap();
    fn dp_initial_words() -> *const u8;
    fn dp_error() -> *const c_char;
    fn dp_close();
}
struct D3d;
impl Drop for D3d {
    fn drop(&mut self) {
        unsafe { dp_close() }
    }
}
impl D3d {
    fn open() -> Result<Self> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("native/pages.hlsl");
        let wide: Vec<_> = p.as_os_str().encode_wide().chain(Some(0)).collect();
        if unsafe { dp_open(1024, (64 * MIB) as u64, 0, wide.as_ptr()) }.is_null() {
            return Err(error());
        }
        Ok(Self)
    }
}
fn error() -> String {
    unsafe { CStr::from_ptr(dp_error()) }
        .to_string_lossy()
        .into_owned()
}

#[target_feature(enable = "avx2")]
unsafe fn vectors<const STREAMING: bool>(src: &[u8], dst: &mut [u8], g: Shape) {
    for (row, source) in src.chunks_exact(g.width).enumerate() {
        let at = g.offset(row);
        let dest = &mut dst[at..at + g.width];
        let prefix = if STREAMING {
            dest.as_ptr().align_offset(32).min(g.width)
        } else {
            0
        };
        dest[..prefix].copy_from_slice(&source[..prefix]);
        let end = prefix + (g.width - prefix) / 32 * 32;
        for k in (prefix..end).step_by(32) {
            let v = _mm256_loadu_si256(source.as_ptr().add(k).cast());
            let to = dest.as_mut_ptr().add(k).cast();
            if STREAMING {
                _mm256_stream_si256(to, v)
            } else {
                _mm256_storeu_si256(to, v)
            }
        }
        dest[end..].copy_from_slice(&source[end..]);
    }
    if STREAMING {
        _mm_sfence();
    }
}
fn land(method: usize, src: &[u8], dst: &mut [u8], g: Shape) {
    match method {
        0 => {
            for (i, row) in src.chunks_exact(g.width).enumerate() {
                let at = g.offset(i);
                dst[at..at + g.width].copy_from_slice(row);
            }
        }
        1 => unsafe { vectors::<false>(src, dst, g) },
        _ => unsafe { vectors::<true>(src, dst, g) },
    }
}

pub fn run(n: usize) -> Result<()> {
    if !is_x86_feature_detected!("avx2") {
        return Err("CPU profiler needs AVX2".into());
    }
    let _device = D3d::open()?;
    let original = unsafe { std::slice::from_raw_parts(dp_initial_words(), 64 * MIB) };
    let mut pinned = Buffer::new(Kind::Pinned, 64 * MIB)?;
    pinned.host_mut().copy_from_slice(original);
    let gpu = Buffer::new(Kind::Device, 64 * MIB)?;
    let stream = Stream::new()?;
    stream.copy(&gpu, 0, &pinned, 0, 64 * MIB)?;
    stream.wait()?;
    println!("shape,source,method,useful_bytes,samples,land_p50_ms,land_p95_ms,land_GB_s,complete_p50_ms,complete_p95_ms,complete_GB_s");
    for g in SHAPES.into_iter().filter(|g| g.width >= 1024) {
        let mut host = Buffer::new(Kind::WriteWatch, g.extent())?;
        let mut expected = vec![0xa5; g.extent()];
        land(0, &original[..g.bytes()], &mut expected, g);
        for d3d in [true, false] {
            let mut times: [Vec<f64>; 3] = Default::default();
            let mut wall: [Vec<f64>; 3] = Default::default();
            for lap in 0..n + 4 {
                for j in 0..3 {
                    let method = (j + lap) % 3;
                    let verify = lap == 0 || lap == n + 3;
                    if verify {
                        host.host_mut().fill(0xa5);
                    }
                    host.reset_watch()?;
                    let start = Instant::now();
                    let src = if d3d {
                        let p = unsafe { dp_staging_map(g.bytes() as u32) };
                        if p.is_null() {
                            return Err(error());
                        }
                        unsafe { std::slice::from_raw_parts(p, g.bytes()) }
                    } else {
                        stream.copy(&pinned, 0, &gpu, 0, g.bytes())?;
                        stream.wait()?;
                        &pinned.host()[..g.bytes()]
                    };
                    let mapped = Instant::now();
                    land(method, src, host.host_mut(), g);
                    let landing = hip::ms(mapped);
                    if d3d {
                        unsafe { dp_staging_unmap() };
                    }
                    let complete = hip::ms(start);
                    if lap >= 4 {
                        times[method].push(landing);
                        wall[method].push(complete);
                    }
                    if verify && host.host() != expected {
                        return Err(format!("CPU landing mismatch {}", g.name));
                    }
                }
            }
            for (i, name) in ["memcpy_rows", "avx2_cached", "avx2_stream"]
                .iter()
                .enumerate()
            {
                let total = g.bytes() as f64 * n as f64 / 1e6;
                let t = &times[i];
                let w = &wall[i];
                println!(
                    "{},{},{name},{},{n},{:.4},{:.4},{:.3},{:.4},{:.4},{:.3}",
                    g.name,
                    if d3d { "d3d11_staging" } else { "hip_pinned" },
                    g.bytes(),
                    percentile(t, 50),
                    percentile(t, 95),
                    total / t.iter().sum::<f64>(),
                    percentile(w, 50),
                    percentile(w, 95),
                    total / w.iter().sum::<f64>()
                );
            }
        }
        eprintln!("verified CPU landing {}", g.name);
    }
    Ok(())
}
