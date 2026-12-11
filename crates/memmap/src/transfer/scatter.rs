use crate::{
    hip::{self, scatter_gpu::Indexed, Buffer, Kind, Result, Stream, MIB},
    percentile,
};
use std::time::Instant;

#[derive(Clone, Copy)]
pub struct Shape {
    pub name: &'static str,
    pub width: usize,
    pub pitch: usize,
    pub rows: usize,
    pub indexed: bool,
}
impl Shape {
    pub fn bytes(self) -> usize {
        self.width * self.rows
    }
    pub fn extent(self) -> usize {
        self.pitch * self.rows
    }
    pub fn offset(self, row: usize) -> usize {
        if self.indexed {
            // One page from each group of four. All ranges stay disjoint and
            // unmergeable. Source and destination use the same guest offsets.
            let bit = (row as u32).wrapping_mul(2654435761) >> 31;
            (4 * row + bit as usize) * self.width
        } else {
            row * self.pitch
        }
    }
}
pub const SHAPES: [Shape; 8] = [
    Shape {
        name: "3B_in_16B",
        width: 3,
        pitch: 16,
        rows: 8192,
        indexed: false,
    },
    Shape {
        name: "61B_in_257B",
        width: 61,
        pitch: 257,
        rows: 16384,
        indexed: false,
    },
    Shape {
        name: "1KiB_in_64KiB",
        width: 1024,
        pitch: 65536,
        rows: 1024,
        indexed: false,
    },
    Shape {
        name: "4KiB_in_16KiB",
        width: 4096,
        pitch: 16384,
        rows: 1024,
        indexed: false,
    },
    Shape {
        name: "64KiB_in_256KiB",
        width: 65536,
        pitch: 262144,
        rows: 128,
        indexed: false,
    },
    Shape {
        name: "dense_64MiB",
        width: 64 * MIB,
        pitch: 64 * MIB,
        rows: 1,
        indexed: false,
    },
    Shape {
        name: "indexed_4KiB",
        width: 4096,
        pitch: 16384,
        rows: 1024,
        indexed: true,
    },
    Shape {
        name: "indexed_64KiB",
        width: 65536,
        pitch: 262144,
        rows: 128,
        indexed: true,
    },
];

pub fn run(n: usize) -> Result<()> {
    let stream = Stream::new()?;
    let indexed = Indexed::load()?;
    check_edges(&stream, &indexed)?;
    println!("shape,direction,method,row_bytes,rows,extent_bytes,useful_bytes,samples,p50_ms,p95_ms,wall_GB_s");
    for g in SHAPES {
        let len = g.extent();
        let payload = g.bytes();
        let mut original = Buffer::new(Kind::Pinned, len)?;
        hip::fill(original.host_mut());
        let mut mirror = Buffer::new(Kind::RegisteredWatch, len)?;
        let gpu = Buffer::new(Kind::Device, len)?;
        let mut scratch = Buffer::new(Kind::Pinned, len)?;
        let mut ids = Buffer::new(Kind::Registered, g.rows * 4)?;
        for (i, word) in ids.host_mut().as_chunks_mut::<4>().0.iter_mut().enumerate() {
            word.copy_from_slice(&((g.offset(i) / g.width) as u32).to_ne_bytes());
        }
        let mut expected = vec![0xa5; len];
        for row in 0..g.rows {
            let offset = g.offset(row);
            let source = if g.indexed { offset } else { row * g.width };
            expected[offset..offset + g.width]
                .copy_from_slice(&original.host()[source..source + g.width]);
        }
        for upload in [true, false] {
            if upload {
                mirror.host_mut().copy_from_slice(original.host());
            } else {
                stream.copy(&gpu, 0, &original, 0, len)?;
                stream.wait()?;
            }
            mirror.alias()?;
            ids.alias()?;
            let methods = if !upload && g.width <= 64 { 4 } else { 3 };
            let mut times = vec![Vec::with_capacity(n); methods];
            for lap in 0..n + 4 {
                for j in 0..methods {
                    let method = (lap + j) % methods;
                    if method == 1 && !g.indexed {
                        continue;
                    }
                    let verify = lap < 2 || lap == n + 3;
                    if verify {
                        if upload {
                            scratch.host_mut().fill(0xa5);
                            stream.copy(&gpu, 0, &scratch, 0, len)?;
                            stream.wait()?;
                        } else {
                            mirror.host_mut().fill(0xa5);
                        }
                    }
                    mirror.reset_watch()?;
                    let (src, dst) = if upload {
                        (&mirror, &gpu)
                    } else {
                        (&gpu, &mirror)
                    };
                    let start = Instant::now();
                    if method == 3 {
                        stream.copy(&scratch, 0, src, 0, payload)?;
                        stream.wait()?;
                        let target = mirror.host_mut();
                        for (row, bytes) in
                            scratch.host()[..payload].chunks_exact(g.width).enumerate()
                        {
                            let at = row * g.pitch;
                            target[at..at + g.width].copy_from_slice(bytes);
                        }
                    } else if method == 2 {
                        indexed.tuned(
                            &stream,
                            (dst, 0),
                            (src, 0),
                            g.indexed.then_some((&ids, 0)),
                            (g.width, g.pitch, g.rows),
                        )?;
                    } else if method == 1 {
                        indexed.copy(&stream, dst, src, (&ids, 0), g.width, g.rows)?;
                    } else if g.indexed {
                        for word in ids.host().as_chunks::<4>().0 {
                            let offset = u32::from_ne_bytes(*word) as usize * g.width;
                            stream.copy(dst, offset, src, offset, g.width)?;
                        }
                    } else if g.pitch == g.width {
                        stream.copy(dst, 0, src, 0, payload)?;
                    } else {
                        stream.rows((dst, 0, g.pitch), (src, 0, g.width), g.width, g.rows)?;
                    }
                    if method != 3 {
                        stream.wait()?;
                    }
                    if lap >= 4 {
                        times[method].push(hip::ms(start));
                    }
                    if verify {
                        let got = if upload {
                            stream.copy(&scratch, 0, &gpu, 0, len)?;
                            stream.wait()?;
                            scratch.host()
                        } else {
                            mirror.host()
                        };
                        if got != expected {
                            let at = got.iter().zip(&expected).position(|(a, b)| a != b).unwrap();
                            return Err(format!(
                                "{} upload={upload} method={method} mismatch at {at}",
                                g.name
                            ));
                        }
                    }
                }
            }
            for (method, t) in times.iter().enumerate() {
                if t.is_empty() {
                    continue;
                }
                let label = match (g.indexed, method, g.rows) {
                    (_, 3, _) => "packed_dma_cpu_rows",
                    (_, 2, _) if g.width <= 64 => "short_row_kernel",
                    (_, 2, _) => "tiled_kernel",
                    (true, 0, _) => "hip_queued_ranges",
                    (true, _, _) => "indexed_kernel",
                    (false, 0, 1) => "hip_linear",
                    (false, 0, _) => "hip_2d",
                    _ => unreachable!(),
                };
                println!(
                    "{},{},{label},{},{},{len},{payload},{n},{:.4},{:.4},{:.3}",
                    g.name,
                    if upload { "H2D" } else { "D2H" },
                    g.width,
                    g.rows,
                    percentile(t, 50),
                    percentile(t, 95),
                    payload as f64 * n as f64 / 1e6 / t.iter().sum::<f64>()
                );
            }
        }
        eprintln!("verified {}", g.name);
    }
    Ok(())
}

// The timed shapes mostly fill complete groups. Exercise partial groups and
// mismatched pointer alignments separately, including guards at either end.
fn check_edges(stream: &Stream, kernel: &Indexed) -> Result<()> {
    const SIZE: usize = 64 * 1024;
    let mut source = Buffer::new(Kind::Registered, SIZE)?;
    hip::fill(source.host_mut());
    let gpu = Buffer::new(Kind::Device, SIZE)?;
    let mut host = Buffer::new(Kind::RegisteredWatch, SIZE)?;
    let mut expected = vec![0xa5; SIZE];
    for (width, pitch, rows, src, dst) in [
        (1, 3, 19, 1, 3),
        (2, 7, 17, 3, 1),
        (3, 9, 31, 1, 2),
        (4, 11, 17, 2, 3),
        (59, 67, 19, 1, 3),
        (61, 71, 17, 3, 1),
        (64, 75, 29, 3, 2),
        (128, 256, 19, 16, 32),
        (1024, 2048, 7, 32, 16),
    ] {
        expected.fill(0xa5);
        for row in 0..rows {
            let at = dst + row * pitch;
            let from = src + row * width;
            expected[at..at + width].copy_from_slice(&source.host()[from..from + width]);
        }
        for upload in [false, true] {
            host.host_mut().fill(0xa5);
            if upload {
                stream.copy(&gpu, 0, &host, 0, SIZE)?;
                kernel.tuned(
                    stream,
                    (&gpu, dst),
                    (&source, src),
                    None,
                    (width, pitch, rows),
                )?;
                stream.copy(&host, 0, &gpu, 0, SIZE)?;
            } else {
                stream.copy(&gpu, 0, &source, 0, SIZE)?;
                kernel.tuned(
                    stream,
                    (&host, dst),
                    (&gpu, src),
                    None,
                    (width, pitch, rows),
                )?;
            }
            stream.wait()?;
            if host.host() != expected {
                return Err(format!(
                    "scatter edge mismatch width={width}, upload={upload}"
                ));
            }
        }
    }
    eprintln!("verified partial groups, offset pointers and guard bytes");
    Ok(())
}
