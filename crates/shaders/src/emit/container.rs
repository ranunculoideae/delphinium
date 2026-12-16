//! The PC container around emitted DXIL: feature flags (`SFI0`), the
//! signatures (`ISG1`, `OSG1`), pipeline state validation (`PSV0`) and the
//! program (`DXIL`), laid out as validator versions 1.6 and 1.7 expect, plus
//! the container hash that D3D12 checks (`container/hash.rs`).

mod hash;
pub(crate) use hash::hash;

/// One signature element: one row (D3D12 links stages by semantic).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigElement {
    pub name: String,
    pub index: u32,
    /// DXIL semantic kind (0 arbitrary, 1 vertex id, 3 position, 16 target...).
    pub kind: u8,
    /// DXIL component type (4 i32, 5 u32, 9 f32, 1 i1).
    pub comp: u8,
    /// DXIL interpolation mode (0 for none).
    pub interp: u8,
    /// Start row, if the element has a register.
    pub row: Option<u32>,
    pub col: u8,
    pub cols: u8,
    /// Components read (inputs) or written (outputs), relative to `col`.
    pub usage: u8,
    /// 16-bit on the console (declared 32-bit here).
    pub half: bool,
}

impl SigElement {
    fn system_value(&self) -> u32 {
        match self.kind {
            1 => 6,  // vertex id
            2 => 8,  // instance id
            3 => 1,  // position
            4 => 4,  // render target array index
            5 => 5,  // viewport array index
            6 => 2,  // clip distance
            7 => 3,  // cull distance
            10 => 7, // primitive id
            12 => 10,
            13 => 9, // front face
            14 => 66,
            15 => 70,
            16 => 64, // target
            17 => 65, // depth
            18 => 68,
            19 => 67,
            20 => 69,
            28 => 23, // barycentrics
            30 => 25, // cull primitive
            _ => 0,
        }
    }

    fn sig_comp(&self) -> u32 {
        match self.comp {
            1 | 5 => 1, // bool and u32
            4 => 2,
            9 => 3,
            _ => 0,
        }
    }

    pub(crate) fn mask(&self) -> u8 {
        ((1u8 << self.cols) - 1) << self.col
    }

    /// The element where a mesh pipeline's stages exchange only what its pixel program reads
    /// ([`super::feeding`]), `reads` the components read of the element's register: a system
    /// value whole, another element the span of its read components, or not at all.
    pub(crate) fn kept(&self, reads: u8) -> Option<SigElement> {
        if self.kind != 0 {
            return Some(self.clone());
        }
        let read = reads & self.mask();
        let col = read.trailing_zeros() as u8;
        let cols = (8 - read.leading_zeros() as u8).saturating_sub(col);
        (read != 0).then(|| SigElement {
            col,
            cols,
            usage: (self.usage << self.col >> col) & ((1 << cols) - 1),
            ..self.clone()
        })
    }
}

/// `ISG1`/`OSG1`: 32-byte rows, then the names.
pub fn signature(elements: &[SigElement], input: bool) -> Vec<u8> {
    versioned_signature(elements, input, false)
}

pub fn versioned_signature(elements: &[SigElement], input: bool, v17: bool) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend((elements.len() as u32).to_le_bytes());
    out.extend(8u32.to_le_bytes());
    // Validator 1.6 writes one name per element in element order, repeats
    // included, except that system values share theirs (it keys names by
    // the semantic's string, which is one static string per system value);
    // the rows sorted by register (unallocated last), then by name offset
    // (element order, not column). Validator 1.7 shares all identical names
    // and pads the signature chunk to a whole number of dwords.
    let mut offsets: Vec<u32> = Vec::new();
    let mut next = 8 + 32 * elements.len() as u32;
    let mut names = Vec::new();
    for (i, e) in elements.iter().enumerate() {
        let shared = if v17 {
            (0..i).find(|&j| elements[j].name == e.name)
        } else {
            (0..i).find(|&j| e.kind != 0 && elements[j].kind == e.kind)
        };
        match shared {
            Some(j) => offsets.push(offsets[j]),
            None => {
                offsets.push(next);
                next += e.name.len() as u32 + 1;
                names.push(&e.name);
            }
        }
    }
    let mut order: Vec<usize> = (0..elements.len()).collect();
    order.sort_by_key(|&i| (elements[i].row.unwrap_or(u32::MAX), offsets[i]));
    for i in order {
        let (e, offset) = (&elements[i], offsets[i]);
        let used = e.usage << e.col;
        let rw = if input { used } else { !used & 0xf };
        for v in [
            0,
            offset,
            e.index,
            e.system_value(),
            e.sig_comp(),
            e.row.unwrap_or(u32::MAX),
        ] {
            out.extend(v.to_le_bytes());
        }
        out.extend([e.mask(), rw, 0, 0]);
        out.extend(0u32.to_le_bytes());
    }
    for name in names {
        out.extend(name.as_bytes());
        out.push(0);
    }
    if v17 {
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}

/// DXIL takes one interpolation mode per row, where the console's parameters may mix them
/// (it reads each attribute on its own). Rows stay the console's: stages link by semantic
/// and register both. A pixel shader's read elements of a row agree (`lower` reads a row of
/// two modes per vertex), and its other elements take their mode; only the pixel shader
/// interpolates, so another stage's row of two modes is constant.
pub(crate) fn one_mode_per_row(elements: &mut [SigElement], pixel: bool) {
    for i in 0..elements.len() {
        let row = elements[i].row;
        let mut of_row = elements.iter().filter(|e| row.is_some() && e.row == row);
        let read = of_row.clone().find(|e| pixel && e.usage != 0).map(|e| e.interp);
        let mixed = of_row.any(|e| e.interp != elements[i].interp);
        if let Some(mode) = read.or(mixed.then_some(1)) {
            if !pixel || elements[i].usage == 0 {
                elements[i].interp = mode;
            }
        }
    }
}

/// The most a mesh shader's outputs may take, in bytes (D3D12).
pub(crate) const MESH_OUTPUT_LIMIT: u64 = 32 * 1024;

/// A mesh shader's output size as the DXIL validator measures it against
/// [`MESH_OUTPUT_LIMIT`]: 4 bytes per component of every vertex element
/// and primitive element, times the maxima rounded up to multiples of 32.
pub(crate) fn mesh_output_bytes(
    vertex: &[SigElement],
    primitive: &[SigElement],
    max_vertices: u32,
    max_primitives: u32,
) -> u64 {
    let scalars = |els: &[SigElement]| els.iter().map(|e| u64::from(e.cols)).sum::<u64>();
    let align = |n: u32| u64::from(n).next_multiple_of(32);
    4 * (scalars(vertex) * align(max_vertices) + scalars(primitive) * align(max_primitives))
}

/// A resource bound by register, as `PSV0` lists it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Binding {
    /// PSV resource type: 1 sampler, 2 CBV, 4 raw SRV, 7 raw UAV.
    pub kind: u32,
    pub space: u32,
    pub register: u32,
    /// DXIL resource kind (13 cbuffer, 14 sampler).
    pub dxil_kind: u32,
}

pub(crate) struct Psv<'a> {
    /// PSV shader kind: 0 pixel, 1 vertex, 2 geometry, 5 compute.
    pub stage: u8,
    /// Vertex: writes `SV_Position`. Pixel: writes depth.
    pub flag: bool,
    pub inputs: &'a [SigElement],
    pub outputs: &'a [SigElement],
    /// Mesh: per-primitive outputs.
    pub prims: &'a [SigElement],
    /// Mesh: its state and the group-shared bytes it declares.
    pub mesh: Option<(super::shader::Mesh, u32)>,
    /// Geometry (triangles in, triangle strips out on stream 0): its
    /// maximum vertex count. `flag`: writes `SV_Position`.
    pub geometry: Option<u32>,
    pub bindings: &'a [Binding],
    /// Compute: thread-group size and required wave size.
    pub threads: [u32; 3],
    pub wave_size: Option<u32>,
}

/// `PSV0` with runtime info version 2 (validator 1.6).
pub(crate) fn psv(p: &Psv) -> Vec<u8> {
    let vectors = |els: &[SigElement]| {
        els.iter()
            .filter_map(|e| e.row)
            .map(|r| r + 1)
            .max()
            .unwrap_or(0)
    };
    let (in_vectors, out_vectors) = (vectors(p.inputs), vectors(p.outputs));
    let mut out = Vec::new();
    let u32s = |out: &mut Vec<u8>, vs: &[u32]| {
        for v in vs {
            out.extend(v.to_le_bytes());
        }
    };
    u32s(&mut out, &[48]);
    let mut info = [0u8; 48];
    info[0] = u8::from(p.flag);
    if p.stage == 0 {
        // PSInfo.SampleFrequency: an input interpolated per sample, or the
        // sample index.
        info[1] = u8::from(
            p.inputs
                .iter()
                .any(|e| matches!(e.interp, 6 | 7) || e.kind == 12),
        );
    }
    let (min, max) = p.wave_size.map_or((0, u32::MAX), |n| (n, n));
    info[16..20].copy_from_slice(&min.to_le_bytes());
    info[20..24].copy_from_slice(&max.to_le_bytes());
    info[24] = p.stage;
    for (k, n) in p.threads.into_iter().enumerate() {
        info[36 + 4 * k..40 + 4 * k].copy_from_slice(&n.to_le_bytes());
    }
    info[28] = p.inputs.len() as u8;
    info[29] = p.outputs.len() as u8;
    info[31] = in_vectors as u8;
    info[32] = out_vectors as u8;
    if let Some((mesh, shared)) = p.mesh {
        info[0..4].copy_from_slice(&shared.to_le_bytes());
        info[12..14].copy_from_slice(&(mesh.max_vertices as u16).to_le_bytes());
        info[14..16].copy_from_slice(&(mesh.max_primitives as u16).to_le_bytes());
        info[26] = vectors(p.prims) as u8;
        info[27] = mesh.topology;
        info[30] = p.prims.len() as u8;
    }
    if let Some(max_vertices) = p.geometry {
        // Input primitive (3: triangles), output topology (5: triangle
        // strips), stream mask, position written; the vertex maximum.
        info[0..4].copy_from_slice(&3u32.to_le_bytes());
        info[4..8].copy_from_slice(&5u32.to_le_bytes());
        info[8..12].copy_from_slice(&1u32.to_le_bytes());
        info[12] = u8::from(p.flag);
        info[26..28].copy_from_slice(&(max_vertices as u16).to_le_bytes());
    }
    out.extend(info);
    u32s(&mut out, &[p.bindings.len() as u32]);
    if !p.bindings.is_empty() {
        u32s(&mut out, &[24]);
        for b in p.bindings {
            u32s(
                &mut out,
                &[b.kind, b.space, b.register, b.register, b.dxil_kind, 0],
            );
        }
    }
    // Names of arbitrary semantics, one per element with repeats included
    // as validator 1.6 writes them (system values use ""), then indices.
    let mut strings = vec![0u8];
    let mut indices: Vec<u32> = Vec::new();
    let mut elements = Vec::new();
    for e in p.inputs.iter().chain(p.outputs).chain(p.prims) {
        let name = if e.kind == 0 {
            let at = strings.len();
            strings.extend(e.name.bytes().chain([0]));
            at
        } else {
            0
        };
        let index = match indices.iter().position(|&i| i == e.index) {
            Some(at) => at,
            None => {
                indices.push(e.index);
                indices.len() - 1
            }
        };
        let (start, alloc) = match e.row {
            Some(r) => (r as u8, 0x40 | (e.col << 4)),
            None => (0, 0),
        };
        elements.push((name as u32, index as u32, start, e.cols | alloc, e));
    }
    strings.resize(strings.len().next_multiple_of(4), 0);
    u32s(&mut out, &[strings.len() as u32]);
    out.extend(&strings);
    u32s(&mut out, &[indices.len() as u32]);
    u32s(&mut out, &indices);
    if !elements.is_empty() {
        u32s(&mut out, &[16]);
        for (name, index, start, cols, e) in elements {
            u32s(&mut out, &[name, index]);
            out.extend([1, start, cols, e.kind, e.sig_comp() as u8, e.interp, 0, 0]);
        }
    }
    // Input-to-output dependencies, as the view-id state declares them:
    // every output scalar on every input scalar.
    if in_vectors > 0 && out_vectors > 0 {
        let scalars = |els: &[SigElement]| {
            els.iter()
                .filter_map(|e| e.row.map(|r| r * 4 + u32::from(e.col + e.cols)))
                .max()
                .unwrap_or(0)
        };
        let (ni, no) = (scalars(p.inputs), scalars(p.outputs));
        let per = (out_vectors * 4).div_ceil(32);
        for i in 0..in_vectors * 4 {
            for k in 0..per {
                let bits = if i < ni {
                    no.saturating_sub(32 * k).min(32)
                } else {
                    0
                };
                let mask = if bits == 32 {
                    u32::MAX
                } else {
                    (1u32 << bits) - 1
                };
                u32s(&mut out, &[mask]);
            }
        }
    }
    out
}

/// The container: parts in order, hashed.
pub fn build(parts: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let table = 0x20 + 4 * parts.len();
    let total = table + parts.iter().map(|(_, d)| 8 + d.len()).sum::<usize>();
    let mut out = Vec::with_capacity(total);
    out.extend(b"DXBC");
    out.extend([0; 16]);
    out.extend(1u16.to_le_bytes());
    out.extend(0u16.to_le_bytes());
    out.extend((total as u32).to_le_bytes());
    out.extend((parts.len() as u32).to_le_bytes());
    let mut offset = table;
    for (_, d) in parts {
        out.extend((offset as u32).to_le_bytes());
        offset += 8 + d.len();
    }
    for (fourcc, d) in parts {
        out.extend(*fourcc);
        out.extend((d.len() as u32).to_le_bytes());
        out.extend(*d);
    }
    let digest = hash(&out[20..]);
    out[4..20].copy_from_slice(&digest);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validator_17_shares_semantic_names_and_pads_signatures() {
        let tex = |index| SigElement {
            name: "TEXCOORD".into(), index, kind: 0, comp: 9, interp: 2,
            row: Some(index), col: 0, cols: 4, usage: 15, half: false,
        };
        let rows = [tex(0), tex(1)];
        let old = signature(&rows, true);
        let new = versioned_signature(&rows, true, true);
        assert_eq!(&old[72..], b"TEXCOORD\0TEXCOORD\0");
        assert_eq!(&new[72..], b"TEXCOORD\0\0\0\0");
        assert_eq!(&new[12..16], &new[44..48]);
        assert_ne!(&old[12..16], &old[44..48]);
    }

    /// Original reference implementation (dynamic `sin()` + `Vec` allocations).
    fn hash_reference(data: &[u8]) -> [u8; 16] {
        const S: [u32; 16] = [7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21];
        let len = data.len();
        let left = len % 64;
        let mut tail = Vec::with_capacity(128);
        if left < 56 {
            tail.extend(((len as u32) << 3).to_le_bytes());
            tail.extend(&data[len - left..]);
            tail.push(0x80);
            tail.resize(60, 0);
        } else {
            tail.extend(&data[len - left..]);
            tail.push(0x80);
            tail.resize(64, 0);
            tail.extend(((len as u32) << 3).to_le_bytes());
            tail.resize(124, 0);
        }
        tail.extend(((len as u32) << 1 | 1).to_le_bytes());
        let mut state = [0x6745_2301u32, 0xefcd_ab89, 0x98ba_dcfe, 0x1032_5476];
        for block in data[..len - left]
            .as_chunks::<64>()
            .0
            .iter()
            .chain(tail.as_chunks::<64>().0)
        {
            let x: Vec<u32> = block.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
            let [mut a, mut b, mut c, mut d] = state;
            for i in 0..64 {
                let (f, g) = match i / 16 {
                    0 => ((b & c) | (!b & d), i),
                    1 => ((d & b) | (!d & c), (5 * i + 1) % 16),
                    2 => (b ^ c ^ d, (3 * i + 5) % 16),
                    _ => (c ^ (b | !d), (7 * i) % 16),
                };
                let k = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
                let rotated = a
                    .wrapping_add(f)
                    .wrapping_add(k)
                    .wrapping_add(x[g])
                    .rotate_left(S[(i / 16) * 4 + i % 4]);
                (a, b, c, d) = (d, b.wrapping_add(rotated), b, c);
            }
            for (s, v) in state.iter_mut().zip([a, b, c, d]) {
                *s = s.wrapping_add(v);
            }
        }
        let mut out = [0; 16];
        for (o, s) in out.as_chunks_mut::<4>().0.iter_mut().zip(state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    #[test]
    fn md5_constants_and_container_hash_are_bit_exact() {
        for (i, &k) in hash::MD5_K.iter().enumerate() {
            let expected = ((i as f64 + 1.0).sin().abs() * 4_294_967_296.0) as u32;
            assert_eq!(k, expected, "MD5_K[{i}] mismatch");
        }
        // Exhaustively verify every tail-padding boundary (0..=200) plus a large blob.
        let buf: Vec<u8> = (0..4096usize).map(|i| ((i * 131 + 17) & 0xff) as u8).collect();
        for len in (0..=200).chain([511, 512, 1023, 1024, 4096]) {
            assert_eq!(hash(&buf[..len]), hash_reference(&buf[..len]), "mismatch at len={len}");
        }
    }

    /// `PSV0` names each arbitrary element apart, repeats and suffixes of earlier names
    /// included, with offsets in element order: the table dxc 1.7 writes for validator 1.6
    /// (a shared name fails validation: "Container part 'Pipeline State Validation' does not
    /// match expected for module").
    #[test]
    fn psv_writes_every_arbitrary_elements_name() {
        let el = |name: &str, index, kind, row| SigElement {
            name: name.into(),
            index,
            kind,
            comp: 9,
            interp: 2,
            row: Some(row),
            col: 0,
            cols: 4,
            usage: 0xf,
            half: false,
        };
        let inputs = [el("TEXCOORD", 0, 0, 0), el("TEXCOORD", 1, 0, 1)];
        let outputs = [el("SV_Position", 0, 3, 0), el("TEXCOORD", 0, 0, 1), el("COORD", 0, 0, 2)];
        let b = psv(&Psv {
            stage: 1,
            flag: true,
            inputs: &inputs,
            outputs: &outputs,
            prims: &[],
            mesh: None,
            geometry: None,
            bindings: &[],
            threads: [0; 3],
            wave_size: None,
        });
        let word = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        // The runtime info's size and itself, no bindings, then the strings.
        let at = 4 + 48 + 4;
        let len = word(at);
        assert_eq!(&b[at + 4..at + 4 + len], b"\0TEXCOORD\0TEXCOORD\0TEXCOORD\0COORD\0\0\0");
        let at = at + 4 + len;
        assert_eq!((word(at), word(at + 4), word(at + 8)), (2, 0, 1), "semantic indices");
        let at = at + 12;
        assert_eq!(word(at), 16, "element size");
        let names: Vec<usize> = (0..5).map(|k| word(at + 4 + 16 * k)).collect();
        assert_eq!(names, [1, 10, 0, 19, 28]);
    }

    /// A row keeps its place: a pixel shader's unread elements take the mode of its read
    /// ones; another stage's row of two modes is constant.
    #[test]
    fn a_row_holds_one_interpolation_mode() {
        let el = |row, col, interp, usage| SigElement {
            name: "TEXCOORD".into(),
            index: row * 4 + u32::from(col),
            kind: 0,
            comp: 9,
            interp,
            row: Some(row),
            col,
            cols: 1,
            usage,
            half: false,
        };
        let els = [el(5, 0, 2, 0), el(5, 1, 1, 1), el(5, 2, 2, 0), el(6, 0, 2, 0), el(6, 1, 2, 0)];
        let mut pixel = els.clone();
        one_mode_per_row(&mut pixel, true);
        let modes: Vec<_> = pixel.iter().map(|e| (e.row, e.interp)).collect();
        assert_eq!(modes, [(Some(5), 1), (Some(5), 1), (Some(5), 1), (Some(6), 2), (Some(6), 2)]);
        let mut vertex = els;
        one_mode_per_row(&mut vertex, false);
        let modes: Vec<_> = vertex.iter().map(|e| (e.row, e.interp)).collect();
        assert_eq!(modes, [(Some(5), 1), (Some(5), 1), (Some(5), 1), (Some(6), 2), (Some(6), 2)]);
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_container_md5_hash() {
        use std::time::Instant;
        let payload: Vec<u8> = (0..(512 << 10)).map(|i| ((i * 73 + 11) & 0xff) as u8).collect();
        let iters = 100usize;

        let t0 = Instant::now();
        let mut ref_digest = [0u8; 16];
        for _ in 0..iters {
            ref_digest = hash_reference(&payload);
        }
        let old_dt = t0.elapsed();

        let t1 = Instant::now();
        let mut new_digest = [0u8; 16];
        for _ in 0..iters {
            new_digest = hash(&payload);
        }
        let new_dt = t1.elapsed();
        assert_eq!(ref_digest, new_digest);
        eprintln!(
            "container::hash ({iters} x 512 KiB): old={:.2} ms -> new={:.2} ms, speedup={:.2}x",
            old_dt.as_secs_f64() * 1e3,
            new_dt.as_secs_f64() * 1e3,
            old_dt.as_secs_f64() / new_dt.as_secs_f64(),
        );
    }
}
