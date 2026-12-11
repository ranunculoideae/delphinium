//! The CPU reference of a legacy geometry program ([`shaders::geometry`]):
//! [`reference`] runs a whole GS wave and its copy shader.

use crate::interp::{self, Ranges, Start};
use shaders::NativeProgram;
use shaders::geometry::{TABLE_RING, io};

/// Where the runs here keep the table at user data 0-1 whose dword
/// [`TABLE_RING`] is the GS-VS ring's LDS offset / 256.
const TABLE: u64 = 0x1_0000;

/// Runs the copy shader `copy` once per lane of `vertices` (each emitted
/// vertex's ring dword offset, v0), from `start`, with the ring at LDS byte
/// `ring * 256` of `lds`.
fn copy_wave(copy: &NativeProgram, mut start: Start, ring: u32, vertices: &[u32], lds: &mut [u8]) -> Result<interp::Ran, interp::Error> {
    let mut mem = Ranges::default();
    let mut table = vec![0u8; TABLE_RING as usize + 4];
    table[TABLE_RING as usize..].copy_from_slice(&ring.to_le_bytes());
    mem.map(TABLE, table);
    start.sgprs.extend([(0, TABLE as u32), (1, (TABLE >> 32) as u32)]);
    start.vgprs.push((0, vertices.to_vec()));
    interp::run_wave(copy, &start, lds, &mut mem)
}

/// An emitted vertex as the copy shader exports it: per `exp`, its target
/// and channels.
pub type Vertex = Vec<(u8, [Option<u32>; 4])>;

/// What a GS wave of `gs` emits, run as the console runs it: lane n takes
/// the triangle `prims[n]` of the ES items `items` (one each vertex, in LDS
/// from dword 0), with user data dword k in its SGPR (`user`, (k, value))
/// and `mem` as memory. Then the copy shader runs on each vertex emitted,
/// over the LDS as the wave left it. Per lane, the triangles of its strips,
/// in D3D11's order (an odd triangle of a strip has its first two vertices
/// swapped, as stream output writes it).
pub fn reference(
    gs: &NativeProgram,
    items: &[Vec<u32>],
    prims: &[[usize; 3]],
    user: &[(u8, u32)],
    mem: &mut dyn interp::Memory,
) -> Result<Vec<Vec<[Vertex; 3]>>, interp::Error> {
    let unsupported = |what: &str| interp::Error::Unsupported { offset: 0, what: what.into() };
    let io = io(gs).ok_or_else(|| unsupported("a program that is not a geometry program"))?;
    let lanes = if gs.wave64 { 64 } else { 32 };
    let item = items.first().map_or(4, Vec::len) as u32;
    if prims.is_empty() || prims.len() > lanes || items.len() > 0xFF || items.iter().any(|i| i.len() as u32 != item) {
        return Err(unsupported("a wave of that many lanes or vertices"));
    }
    let ring = (item * items.len() as u32).div_ceil(64);
    let mut lds = vec![0u8; 0x1_0000];
    for (k, words) in items.iter().enumerate() {
        for (d, w) in words.iter().enumerate() {
            let at = 4 * (k * item as usize + d);
            lds[at..at + 4].copy_from_slice(&w.to_le_bytes());
        }
    }
    let per_lane = |f: &dyn Fn(&[usize; 3], usize) -> u32| prims.iter().enumerate().map(|(n, p)| f(p, n)).collect();
    let offset = |v: usize| v as u32 * item;
    let mut sgprs: Vec<(u8, u32)> = user.iter().map(|&(k, v)| (gs.stage.user_sgpr(k), v)).collect();
    // User data 0-1 are the runtime's table, whatever the root parameters say.
    sgprs.extend([(2, 0), (3, items.len() as u32 | (prims.len() as u32) << 8), (8, TABLE as u32), (9, (TABLE >> 32) as u32)]);
    let start = Start {
        sgprs,
        vgprs: vec![
            (0, per_lane(&|p, _| offset(p[0]) | offset(p[1]) << 16)),
            (1, per_lane(&|p, _| offset(p[2]))),
            (2, per_lane(&|_, n| n as u32)),
        ],
        exec: u64::MAX,
        ..Start::default()
    };
    let mut mem = WithTable { inner: mem, ring };
    let ran = interp::run_wave(gs, &start, &mut lds, &mut mem)?;
    // Per lane: each vertex emitted (its ring dword) and where strips end.
    let mut emitted: Vec<Vec<Option<u32>>> = vec![Vec::new(); prims.len()];
    for sent in &ran.sent {
        let (msg, op, stream) = (sent.imm & 0xF, sent.imm >> 4 & 3, sent.imm >> 8 & 3);
        match (msg, stream) {
            (3, _) => continue,
            (2, 0) => {}
            _ => return Err(unsupported("a message other than GS_EMIT, GS_CUT and GS_DONE on stream 0")),
        }
        for (lane, events) in emitted.iter_mut().enumerate().filter(|(l, _)| sent.exec >> l & 1 != 0) {
            if op & 2 != 0 {
                let n = events.iter().flatten().count() as u32;
                events.push(Some(io.lane_dwords * lane as u32 + n * io.vertex_dwords));
            }
            if op & 1 != 0 {
                events.push(None);
            }
        }
    }
    let at: Vec<u32> = emitted.iter().flatten().flatten().copied().collect();
    let mut exported: Vec<Vertex> = Vec::new();
    for chunk in at.chunks(lanes) {
        let start = Start { exec: u64::MAX >> (64 - chunk.len()), ..Start::default() };
        let ran = copy_wave(&io.copy, start, ring, chunk, &mut lds)?;
        let mut vertices = vec![Vertex::new(); chunk.len()];
        for e in ran.exports {
            for (lane, channels) in e.lanes {
                vertices[lane].push((e.target, channels));
            }
        }
        exported.extend(vertices);
    }
    let mut next = exported.into_iter();
    Ok(emitted
        .iter()
        .map(|events| {
            let mut triangles = Vec::new();
            for strip in events.split(Option::is_none) {
                let strip: Vec<Vertex> = strip.iter().map(|_| next.next().expect("one each")).collect();
                for (i, w) in strip.windows(3).enumerate() {
                    let (a, b) = if i % 2 == 0 { (0, 1) } else { (1, 0) };
                    triangles.push([w[a].clone(), w[b].clone(), w[2].clone()]);
                }
            }
            triangles
        })
        .collect())
}

/// `inner` with the runtime's table at [`TABLE`] (the ring at LDS byte
/// `ring * 256`).
struct WithTable<'a> {
    inner: &'a mut dyn interp::Memory,
    ring: u32,
}

impl interp::Memory for WithTable<'_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Result<(), interp::Fault> {
        match addr.checked_sub(TABLE) {
            Some(at) if at + out.len() as u64 <= 0x100 => {
                for (k, b) in out.iter_mut().enumerate() {
                    let d = at as usize + k;
                    *b = if d / 4 == TABLE_RING as usize / 4 { self.ring.to_le_bytes()[d % 4] } else { 0 };
                }
                Ok(())
            }
            _ => self.inner.read(addr, out),
        }
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> Result<(), interp::Fault> {
        self.inner.write(addr, data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shaders::geometry::tests::mirror_gs;

    fn f(x: f32) -> u32 {
        x.to_bits()
    }

    /// ES items of a position and a value at dword 4, as [`mirror_gs`] reads them.
    pub(crate) fn items() -> Vec<Vec<u32>> {
        [(-1.0, 1.0, 0.25), (-1.0, -1.0, 0.5), (0.0, 1.0, 0.75), (0.5, 0.5, 1.0)]
            .iter()
            .map(|&(x, y, v)| vec![f(x), f(y), f(0.5), f(1.0), f(v), 0, 0, 0])
            .collect()
    }

    #[test]
    fn the_reference_emits_each_lanes_triangle_from_its_ring() {
        let prims = [[0, 1, 2], [3, 2, 1]];
        let out = reference(&mirror_gs(), &items(), &prims, &[], &mut Ranges::default()).expect("reference");
        let items = items();
        for (lane, p) in prims.iter().enumerate() {
            assert_eq!(out[lane].len(), 1, "lane {lane}: one triangle");
            for (vertex, &k) in out[lane][0].iter().zip(p) {
                let i = &items[k];
                let position = [i[0] ^ 0x8000_0000, i[1], i[2], i[3]].map(Some);
                assert_eq!(vertex, &vec![(12, position), (32, [Some(i[4]), Some(0), Some(0), Some(f(1.0))])]);
            }
        }
    }
}
