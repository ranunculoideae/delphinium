//! The ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, for the reference: what [`shaders::bvh`] says
//! the instruction returns, computed with the float operations and in the
//! order of the emitter's lowering (`emit/intersect.rs`), so that a program
//! that walks a structure itself runs here as its translation does.
//!
//! [`node_test`] is the instruction for one lane and knows nothing of the
//! interpreter: it reads the node through a closure. The rest of the walk
//! (the stack, the instance's transform, the hit distance) is the program's
//! own code, which the interpreter runs as any other.
//!
//! # The structures the title's programs walk
//!
//! What a walk reads of a structure besides its box and triangle nodes, read
//! from the walks themselves (f607780aa8e502d0's, of the 64-bit node test,
//! and 32ed072b9f845048's, of the 32-bit one), and what a program reads of the
//! instance it met (8e5d070d8d4793ea's, and five others'). Nothing else of the
//! layout is known here.
//!
//! A structure view's first two dwords are the structure's address, on 256
//! bytes. At the address, a header:
//!
//! | byte | |
//! |---|---|
//! | 48 | the root's node pointer; a walk starts only above 0 |
//! | 52 | the byte of the structure's first node |
//! | 56 | the byte of its parent pointers, a dword for each 64 bytes from the first node on |
//!
//! A walk keeps 16 node pointers a lane (8 in a bottom level, with the
//! 32-bit node test); only when it has dropped some does it read a parent
//! pointer, and go on from the last box's parent (not above 0: the root's).
//!
//! An instance node (kind 6) is 128 bytes of the top level:
//!
//! | byte | |
//! |---|---|
//! | 0 | object to world: three rows of four floats, D3D12's 3x4 (read after the walk, as a normal's transform) |
//! | 48 | InstanceID in bits 0-23, the instance mask above |
//! | 52 | the contribution to the hit group index in bits 0-23, D3D12's instance flags above |
//! | 56 | the bottom level's root pointer in bits 0-29 (all set: none); bit 31: the rows below are the identity and are not read |
//! | 60 | the bottom level's address in 256-byte units |
//! | 64 | world to object: the translation, three floats |
//! | 76 | world to object: the rows of its 3x3, nine floats |
//! | 112 | InstanceIndex |
//! | 116 | the node's own parent pointer |
//!
//! A triangle node holds up to two triangles (kinds 0 and 1) in four
//! vertices, and in the bytes of the fifth:
//!
//! | byte | |
//! |---|---|
//! | 48 | bit 0: the geometry is opaque; bit 7: the node has a second triangle; GeometryIndex from bit 8 |
//! | 52 | PrimitiveIndex of triangle 0 |
//! | 56 | PrimitiveIndex of triangle 1 |

use shaders::bvh;

/// A node's bytes (a box node of 32-bit floats: two nodes' worth).
pub const NODE: u64 = 64;
/// A box node's first box coordinate, after its four child pointers.
pub const BOXES_AT: usize = 16;
/// A triangle node's dword of vertex numbers, a byte per triangle.
pub const TRIANGLE_IDS_AT: usize = 60;

/// The byte past a structure's base of the node `pointer` names.
pub fn node_offset(pointer: u64) -> u64 {
    (pointer >> 3) << 6
}

/// The base address a descriptor names, from its first two dwords.
pub fn descriptor_base(word0: u32, word1: u32) -> u64 {
    (u64::from(word0) | u64::from(word1 & 0xff) << 32) << 8
}

/// A structure's header ("The structures the title's programs walk").
pub const HEADER_ROOT: usize = 48;

/// An instance node.
pub const INSTANCE_TO_WORLD: usize = 0;
pub const INSTANCE_ID_MASK: usize = 48;
pub const INSTANCE_CONTRIBUTION_FLAGS: usize = 52;
pub const INSTANCE_ROOT: usize = 56;
pub const INSTANCE_BASE: usize = 60;
pub const INSTANCE_TRANSLATION: usize = 64;
pub const INSTANCE_ROWS: usize = 76;
pub const INSTANCE_INDEX: usize = 112;
/// [`INSTANCE_ROOT`]: the root pointer's bits, and the bit that says the rows are the identity.
pub const INSTANCE_ROOT_BITS: u32 = 0x3fff_ffff;
pub const INSTANCE_NO_ROWS: u32 = 1 << 31;

/// A triangle node's own data.
pub const TRIANGLE_FLAGS: usize = 48;
pub const TRIANGLE_PRIMITIVES: usize = 52;
/// [`TRIANGLE_FLAGS`]: an opaque geometry, a second triangle, and GeometryIndex's first bit.
pub const TRIANGLE_OPAQUE: u32 = 1;
pub const TRIANGLE_SECOND: u32 = 1 << 7;
pub const TRIANGLE_GEOMETRY_SHIFT: u32 = 8;

/// The ray operands of one lane.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    pub extent: f32,
    pub origin: [f32; 3],
    pub direction: [f32; 3],
    pub inverse: [f32; 3],
}

/// A 16-bit float widened.
pub fn half_to_f32(h: u16) -> f32 {
    let (sign, exponent, fraction) = (
        u32::from(h >> 15),
        u32::from(h >> 10 & 31),
        u32::from(h & 0x3ff),
    );
    let magnitude = match exponent {
        0 => fraction as f32 * f32::from_bits(0x3380_0000),
        31 => f32::from_bits(0x7f80_0000 | fraction << 13),
        _ => f32::from_bits((exponent + 112) << 23 | fraction << 13),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// The four result dwords for the node `pointer` names in the structure at
/// `base`: `read` fills a buffer from an address. `sort`: the descriptor
/// returns boxes nearest first ([`bvh::BOX_SORT`]).
pub fn node_test<E>(
    read: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), E>,
    base: u64,
    pointer: u64,
    sort: bool,
    ray: &Ray,
) -> Result<[u32; 4], E> {
    test_node(read, base, pointer, sort, ray, false)
}

fn test_node<E>(
    read: &mut dyn FnMut(u64, &mut [u8]) -> Result<(), E>,
    base: u64,
    pointer: u64,
    sort: bool,
    ray: &Ray,
    precise_edges: bool,
) -> Result<[u32; 4], E> {
    let kind = (pointer & 7) as u32;
    if kind > 5 {
        // (an instance, a procedural primitive: as the lowering, a triangle miss)
        return Ok(bvh::MISS.map(f32::to_bits));
    }
    let at = base.wrapping_add(node_offset(pointer));
    let mut node = [0u8; 2 * NODE as usize];
    let len = if kind == 5 {
        node.len()
    } else {
        NODE as usize
    };
    read(at, &mut node[..len])?;
    let dword = |byte: usize| u32::from_le_bytes(node[byte..byte + 4].try_into().expect("4 bytes"));
    let float = |byte: usize| f32::from_bits(dword(byte));
    if kind < 4 {
        return Ok(triangle(&float, dword(TRIANGLE_IDS_AT), kind, ray, precise_edges).map(f32::to_bits));
    }
    let coordinate = |n: usize| match kind {
        5 => float(BOXES_AT + 4 * n),
        _ => half_to_f32((dword(BOXES_AT + 4 * (n / 2)) >> (16 * (n % 2))) as u16),
    };
    Ok(boxes(&|n| dword(4 * n), &coordinate, sort, ray))
}

/// The box test: the child pointers of the boxes the ray enters before its
/// extent, [`bvh::NONE`] for the others. A box whose minimum x is NaN is
/// switched off; any other NaN misses.
fn boxes(
    child: &dyn Fn(usize) -> u32,
    coordinate: &dyn Fn(usize) -> f32,
    sort: bool,
    ray: &Ray,
) -> [u32; 4] {
    // (the inverse direction held finite, maximum then minimum: an origin on a face with a
    // direction component of 0 is then no NaN)
    let inverse = ray.inverse.map(|x| x.max(-f32::MAX).min(f32::MAX));
    let mut ids = [bvh::NONE; 4];
    let mut distances = [f32::INFINITY; 4];
    for n in 0..4 {
        let (mut near, mut far) = ([0f32; 3], [0f32; 3]);
        for a in 0..3 {
            let low = (coordinate(6 * n + a) - ray.origin[a]) * inverse[a];
            let high = (coordinate(6 * n + 3 + a) - ray.origin[a]) * inverse[a];
            (near[a], far[a]) = (low.min(high), low.max(high));
        }
        let enter = near[0].max(near[1]).max(near[2]);
        let leave = far[0].min(far[1]).min(far[2]);
        if leave >= enter.max(0.0) && enter < ray.extent && !coordinate(6 * n).is_nan() {
            (ids[n], distances[n]) = (child(n), enter);
        }
    }
    if sort {
        for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
            if distances[b] < distances[a] {
                distances.swap(a, b);
                ids.swap(a, b);
            }
        }
    }
    ids
}

/// The watertight triangle test: the hit distance's numerator, the
/// denominator and the numerators of I and J, or [`bvh::MISS`]. `float`
/// reads a float of the node, `ids` its dword of vertex numbers.
fn triangle(float: &dyn Fn(usize) -> f32, ids: u32, kind: u32, ray: &Ray, precise_edges: bool) -> [f32; 4] {
    let id = ids >> (8 * kind);
    let (i, j) = (id & 3, id >> 2 & 3);
    let first = 3u32.wrapping_sub(i).wrapping_sub(j) & 3;
    let map = bvh::vertex_map(kind);
    // The ray's largest axis z, and x and y after it in an order that keeps the winding.
    let size = ray.direction.map(f32::abs);
    let z0 = size[0] >= size[1] && size[0] >= size[2];
    let z1 = !(size[0] >= size[1]) && size[1] >= size[2];
    let pick = |q: [f32; 3], n: usize| {
        if z0 {
            q[n % 3]
        } else if z1 {
            q[(1 + n) % 3]
        } else {
            q[(2 + n) % 3]
        }
    };
    let backwards = pick(ray.direction, 0) < 0.0;
    let axes = |q: [f32; 3]| {
        let (x, y) = (pick(q, 1), pick(q, 2));
        if backwards {
            [y, x, pick(q, 0)]
        } else {
            [x, y, pick(q, 0)]
        }
    };
    let d = axes(ray.direction);
    let sz = pick(ray.inverse, 0);
    let (sx, sy) = (d[0] * sz, d[1] * sz);
    let sheared = [first, i, j].map(|n| {
        let byte = 12 * (map >> (4 * n) & 15) as usize;
        let r = axes(std::array::from_fn(|a| float(byte + 4 * a) - ray.origin[a]));
        (r[0] - sx * r[2], r[1] - sy * r[2], sz * r[2])
    });
    let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = sheared;
    let (u, v, w) = (cx * by - cy * bx, ax * cy - ay * cx, bx * ay - by * ax);
    let any = |test: &dyn Fn(f32) -> bool| test(u) || test(v) || test(w);
    let inside = !(any(&|x| x < 0.0) && any(&|x| x > 0.0));
    // Only reconsider hits on an edge in the f32 projection. Evaluate
    // each oriented edge against the original ray without its rounded
    // reciprocal. A true shared edge remains inclusive on both triangles.
    if precise_edges && inside && [u, v, w].contains(&0.0) {
        let [a, b, c] = [first, i, j].map(|n| {
            let byte = 12 * (map >> (4 * n) & 15) as usize;
            std::array::from_fn(|k| f64::from(float(byte + 4 * k)) - f64::from(ray.origin[k]))
        });
        let d = ray.direction.map(f64::from);
        let edge = |a: [f64; 3], b: [f64; 3]| {
            d[0] * (a[1] * b[2] - a[2] * b[1])
                + d[1] * (a[2] * b[0] - a[0] * b[2])
                + d[2] * (a[0] * b[1] - a[1] * b[0])
        };
        let edges = [edge(a, b), edge(b, c), edge(c, a)];
        if edges.iter().all(|e| e.is_finite()) && edges.iter().any(|&e| e < 0.0) && edges.iter().any(|&e| e > 0.0) {
            return bvh::MISS;
        }
    }
    let det = u + (v + w);
    let t = u * az + v * bz + w * cz;
    // (the distance is not negative; a denominator of 0 or a NaN is a miss)
    let ahead = (det > 0.0 && t >= 0.0) || (det < 0.0 && t <= 0.0);
    if inside && ahead {
        [t, det, v, w]
    } else {
        bvh::MISS
    }
}

impl super::Machine {
    /// The instruction, in the lanes of EXEC.
    pub(super) fn node_test(
        &self,
        w: &mut super::Wave,
        name: &str,
        f: &super::Fields,
        mem: &mut super::Mem,
    ) -> super::R<()> {
        use super::{Fields, Operand, unsupported};
        let Fields::Image {
            data,
            addr,
            rsrc,
            dmask,
            a16,
            d16,
            tfe,
            lwe,
            ..
        } = f
        else {
            unreachable!()
        };
        let wide = name == "image_bvh64_intersect_ray";
        let mut regs = Vec::new();
        for a in addr {
            if let Operand::Vector { reg, dwords } = *a {
                regs.extend((0..usize::from(dwords)).map(|k| usize::from(reg) + k));
            }
        }
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf || regs.len() != if wide { 12 } else { 11 }
        {
            return unsupported(format!(
                "{name} with 16-bit operands, a partial result or other operands"
            ));
        }
        let dst = Self::vreg(&Some(*data))?.0;
        let d = self.sgprs(w, rsrc)?;
        let [word0, word1, _, word3, ..] = d[..] else {
            return unsupported(format!("{name} through a short descriptor"));
        };
        // (what the descriptor's values decide is no fault of the instruction's words)
        if !self.probe
            && (word3 >> 28 != bvh::DESCRIPTOR_TYPE || word3 & bvh::RETURN_BARYCENTRICS == 0)
        {
            return unsupported(format!(
                "{name} through a descriptor that is no structure's, or returns triangle ids"
            ));
        }
        let base = descriptor_base(word0, word1);
        let exec = w.exec(self.lanes);
        for lane in (0..self.lanes).filter(|l| exec >> l & 1 == 1) {
            let x: Vec<u32> = regs.iter().map(|&r| w.vgpr(r, lane)).collect();
            let pointer = u64::from(x[0]) | if wide { u64::from(x[1]) << 32 } else { 0 };
            let r: Vec<f32> = x[1 + usize::from(wide)..]
                .iter()
                .map(|&v| f32::from_bits(v))
                .collect();
            let ray = Ray {
                extent: r[0],
                origin: [r[1], r[2], r[3]],
                direction: [r[4], r[5], r[6]],
                inverse: [r[7], r[8], r[9]],
            };
            mem.inner.ray(base.wrapping_add(node_offset(pointer)), &ray);
            let precise_edges = mem.inner.precise_edges();
            let out = test_node(
                &mut |at, out| mem.read(at, out),
                base,
                pointer,
                word1 & bvh::BOX_SORT != 0,
                &ray,
                precise_edges,
            )?;
            for (k, v) in out.into_iter().enumerate() {
                w.set_vgpr(dst + k, lane, v);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::image::tests::{mimg_s, mov, run_image};
    use super::super::tests::out;
    use super::super::{Error, Ranges, unmodelled};
    use super::*;

    const MISS: [u32; 4] = [0x7f80_0000, 0x3f80_0000, 0, 0];

    /// A node of `floats` from byte `at`, with `dwords` at their bytes.
    fn node(at: usize, floats: &[f32], dwords: &[(usize, u32)]) -> Vec<u8> {
        let mut n = vec![0u8; 128];
        for (k, f) in floats.iter().enumerate() {
            n[at + 4 * k..][..4].copy_from_slice(&f.to_bits().to_le_bytes());
        }
        for &(byte, d) in dwords {
            n[byte..byte + 4].copy_from_slice(&d.to_le_bytes());
        }
        n
    }

    /// The test of the node `n` as pointer kind `kind`.
    fn test(n: &[u8], kind: u64, sort: bool, ray: &Ray) -> [u32; 4] {
        let mut read = |at: u64, out: &mut [u8]| -> Result<(), ()> {
            out.copy_from_slice(&n[at as usize - 0x100..][..out.len()]);
            Ok(())
        };
        // (the node is the structure's fifth)
        node_test(&mut read, 0, 4 << 3 | kind, sort, ray).expect("reads")
    }

    fn along_z(x: f32, y: f32, extent: f32) -> Ray {
        Ray {
            extent,
            origin: [x, y, 0.0],
            direction: [0.0, 0.0, 1.0],
            inverse: [f32::INFINITY, f32::INFINITY, 1.0],
        }
    }

    /// Two triangles in the plane z = `z` that share the edge from (1, 0) to (0, 1): the
    /// node's vertices 0 1 2 and 1 3 2, I weighing each triangle's second vertex and J its
    /// third.
    fn pair(z: f32) -> Vec<u8> {
        node(
            0,
            &[0.0, 0.0, z, 1.0, 0.0, z, 0.0, 1.0, z, 1.0, 1.0, z],
            &[(TRIANGLE_IDS_AT, 0x0909)],
        )
    }

    #[test]
    fn a_triangle_returns_the_numerators_over_one_denominator() {
        let f = |r: [u32; 4]| r.map(f32::from_bits);
        // t = 5, and the weights of the second and third vertices a quarter each.
        assert_eq!(
            f(test(&pair(5.0), 0, true, &along_z(0.25, 0.25, 1.0))),
            [-5.0, -1.0, -0.25, -0.25]
        );
        // The other winding: the denominator's sign turns.
        let turned = node(
            0,
            &[0.0, 0.0, 5.0, 0.0, 1.0, 5.0, 1.0, 0.0, 5.0],
            &[(TRIANGLE_IDS_AT, 9)],
        );
        assert_eq!(
            f(test(&turned, 0, true, &along_z(0.25, 0.25, 1.0))),
            [5.0, 1.0, 0.25, 0.25]
        );
        // Beside it, behind the origin, and seen edge-on: a miss. Past the extent: a hit.
        assert_eq!(test(&pair(5.0), 0, true, &along_z(2.0, 2.0, 100.0)), MISS);
        assert_eq!(
            test(&pair(-5.0), 0, true, &along_z(0.25, 0.25, 100.0)),
            MISS
        );
        let flat = Ray {
            extent: 100.0,
            origin: [-1.0, 0.25, 5.0],
            direction: [1.0, 0.0, 0.0],
            inverse: [1.0, f32::INFINITY, f32::INFINITY],
        };
        assert_eq!(test(&pair(5.0), 0, true, &flat), MISS);
        assert_ne!(test(&pair(5.0), 0, true, &along_z(0.25, 0.25, 1.0)), MISS);
    }

    #[test]
    fn edge_replay_separates_rounded_and_exact_hits() {
        let vertices = [-3., -1., 4., -3., 1., 4., 3., 0., 4.];
        let hit = |x: f32, z: f32, precise| {
            let ray = Ray {
                direction: [x, 0., z],
                inverse: [x.recip(), f32::INFINITY, z.recip()],
                ..along_z(0., 0., 10.)
            };
            triangle(&|byte| vertices[byte / 4], 9, 0, &ray, precise) != bvh::MISS
        };
        assert!(hit(-0.6, 0.8, false));
        assert!(!hit(-0.6, 0.8, true));
        assert!(hit(-0.75, 1., true));
        assert!(hit((-0.6f32).next_up(), 0.8, true));
        assert!(!hit((-0.6f32).next_down(), 0.8, true));
    }

    #[test]
    fn a_ray_through_a_shared_edge_hits_both_triangles() {
        for kind in 0..2 {
            let [t, det, ..] =
                test(&pair(5.0), kind, true, &along_z(0.5, 0.5, 100.0)).map(f32::from_bits);
            assert_eq!(t / det, 5.0, "triangle {kind}");
        }
        // (and a corner of the pair only the triangle that has it)
        assert_ne!(test(&pair(5.0), 1, true, &along_z(0.9, 0.9, 100.0)), MISS);
        assert_eq!(test(&pair(5.0), 0, true, &along_z(0.9, 0.9, 100.0)), MISS);
    }

    /// Four boxes over the unit square: at z 10 to 11, at z 4 to 5, one beside the ray, one
    /// switched off.
    fn four(wide: bool) -> Vec<u8> {
        let boxes: [f32; 24] = [
            0.0,
            0.0,
            10.0,
            1.0,
            1.0,
            11.0,
            0.0,
            0.0,
            4.0,
            1.0,
            1.0,
            5.0,
            3.0,
            3.0,
            4.0,
            4.0,
            4.0,
            5.0,
            f32::NAN,
            0.0,
            4.0,
            1.0,
            1.0,
            5.0,
        ];
        let children = [(0, 0x100), (4, 0x200), (8, 0x300), (12, 0x400)];
        if wide {
            return node(BOXES_AT, &boxes, &children);
        }
        let half = |f: f32| {
            if f.is_nan() {
                0x7e00
            } else {
                (0x3c00..0x4a00).find(|&h| half_to_f32(h) == f).unwrap_or(0)
            }
        };
        let halves: Vec<(usize, u32)> = (0..12)
            .map(|n| {
                (
                    BOXES_AT + 4 * n,
                    u32::from(half(boxes[2 * n])) | u32::from(half(boxes[2 * n + 1])) << 16,
                )
            })
            .collect();
        node(0, &[], &[&children[..], &halves[..]].concat())
    }

    #[test]
    fn boxes_come_nearest_first_before_the_extent() {
        for (wide, kind) in [(true, 5), (false, 4)] {
            let n = four(wide);
            assert_eq!(
                test(&n, kind, true, &along_z(0.5, 0.5, 100.0)),
                [0x200, 0x100, bvh::NONE, bvh::NONE]
            );
            assert_eq!(
                test(&n, kind, false, &along_z(0.5, 0.5, 100.0)),
                [0x100, 0x200, bvh::NONE, bvh::NONE]
            );
            assert_eq!(
                test(&n, kind, false, &along_z(0.5, 0.5, 8.0)),
                [bvh::NONE, 0x200, bvh::NONE, bvh::NONE]
            );
            // An origin on a face, with no direction along that axis, is in the box.
            assert_eq!(
                test(&n, kind, true, &along_z(0.0, 0.5, 100.0)),
                [0x200, 0x100, bvh::NONE, bvh::NONE]
            );
        }
    }

    #[test]
    fn an_instance_or_a_procedural_node_is_not_read() {
        for kind in [6, 7] {
            let mut read = |_: u64, _: &mut [u8]| -> Result<(), ()> { panic!("read") };
            assert_eq!(
                node_test(&mut read, 0, kind, true, &along_z(0.0, 0.0, 1.0)),
                Ok(MISS)
            );
        }
    }

    #[test]
    fn the_instruction_tests_each_lanes_node() {
        const BASE: u64 = 0x2_0000;
        let mut mem = Ranges::default();
        // Lane 0 tests triangle 0 of the structure's third node, lane 1 its triangle 1.
        mem.map(BASE, [vec![0u8; 128], pair(5.0)].concat());
        let mut body: Vec<u32> = vec![];
        // v10 = 16 | lane: v0 is the thread id.
        body.push(super::super::tests::vop2("v_or_b32", 10, 128 + 16, 0));
        let floats = [
            100.0f32,
            0.9,
            0.9,
            0.0,
            0.0,
            0.0,
            1.0,
            f32::INFINITY,
            f32::INFINITY,
            1.0,
        ];
        body.extend(mov(11, 0));
        for (k, f) in floats.iter().enumerate() {
            body.extend(mov(12 + k as u32, f.to_bits()));
        }
        // image_bvh64_intersect_ray v[22:25], v[10:21], s[4:7] (r128).
        let test = mimg_s("image_bvh64_intersect_ray", 22, 10, 0xf, 0, 1 << 15, 0);
        body.extend(test);
        let descriptor = |word3: u32| [(BASE >> 8) as u32, bvh::BOX_SORT, 0, word3];
        let structure = bvh::DESCRIPTOR_TYPE << 28 | bvh::RETURN_BARYCENTRICS;
        run_image(&body, 2, &descriptor(structure), &[22, 23], &mut mem).expect("runs");
        assert_eq!([out(&mem, 0, 0), out(&mem, 1, 0)], [MISS[0], MISS[1]]);
        assert_eq!(
            f32::from_bits(out(&mem, 0, 1)) / f32::from_bits(out(&mem, 1, 1)),
            5.0
        );
        // A descriptor that returns triangle ids is refused; the instruction's words are not.
        let refused = run_image(
            &body,
            2,
            &descriptor(bvh::DESCRIPTOR_TYPE << 28),
            &[],
            &mut mem,
        );
        assert!(
            matches!(refused, Err(Error::Unsupported { .. })),
            "{refused:?}"
        );
        let code: Vec<u8> = test
            .iter()
            .chain(&[super::super::tests::ENDPGM])
            .flat_map(|w| w.to_le_bytes())
            .collect();
        let inst = shaders::gfx10::decode(&code).expect("decodes");
        assert_eq!(unmodelled(&inst[0], false), None);
    }
}
