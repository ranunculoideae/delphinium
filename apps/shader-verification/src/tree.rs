//! A scene as the console's structures in memory: what a program's walk
//! reads, by the layout `shader_diff::interp::bvh` documents. A top level of
//! instance nodes under boxes of 32-bit floats, and a bottom level a mesh of
//! triangle nodes under boxes of 16-bit floats.

use shader_diff::interp::bvh;
use shaders::bvh::NONE;

use crate::scene::{Scene, Triangle};

/// The structures of a scene: `bytes` lie at `address`, the top level first (where a
/// structure view names it), its `top` bytes, then the bottom levels.
pub struct Tree {
    pub address: u64,
    pub top: usize,
    pub bytes: Vec<u8>,
}

/// The least and the greatest coordinates of some points.
type Bounds = [[f64; 3]; 2];

fn bounds(points: impl IntoIterator<Item = [f64; 3]>) -> Bounds {
    let mut b = [[f64::INFINITY; 3], [f64::NEG_INFINITY; 3]];
    for p in points {
        for a in 0..3 {
            (b[0][a], b[1][a]) = (b[0][a].min(p[a]), b[1][a].max(p[a]));
        }
    }
    b
}

/// A node under a box: its bytes, its pointer's kind and the bounds of what it holds.
struct Leaf(Vec<u8>, u32, Bounds);

const NODE: usize = bvh::NODE as usize;

fn put(bytes: &mut [u8], at: usize, dwords: &[u32]) {
    for (k, d) in dwords.iter().enumerate() {
        bytes[at + 4 * k..][..4].copy_from_slice(&d.to_le_bytes());
    }
}

fn bits(floats: &[f32]) -> Vec<u32> {
    floats.iter().map(|x| x.to_bits()).collect()
}

/// `x`, NaN or a multiple of 1/64 under 16, as a 16-bit float.
fn half(x: f64) -> u32 {
    let f = (x as f32).to_bits();
    let grid = x.abs() < 16.0 && f & 0x1fff == 0;
    assert!(x.is_nan() || grid, "{x} is no 16-bit float of the grid");
    if x.is_nan() {
        0x7e00
    } else if x == 0.0 {
        0
    } else {
        f >> 16 & 0x8000 | ((f >> 23 & 0xff) - 112) << 10 | f >> 13 & 0x3ff
    }
}

/// A box node over up to four `children`, each box moved outwards to what the node holds:
/// 32-bit floats (`wide`), or 16-bit floats on the grid of 1/64. No child: no box (NaN),
/// which the node test gives last.
fn box_node(children: &[(u32, Bounds)], wide: bool) -> Vec<u8> {
    let mut node = vec![0u8; if wide { 2 * NODE } else { NODE }];
    let none = (NONE, [[f64::NAN; 3]; 2]);
    for n in 0..4 {
        let (pointer, [low, high]) = children.get(n).copied().unwrap_or(none);
        put(&mut node, 4 * n, &[pointer]);
        if wide {
            let l = low.map(|x| (x as f32).next_down());
            let h = high.map(|x| (x as f32).next_up());
            put(&mut node, bvh::BOXES_AT + 24 * n, &bits(&[l, h].concat()));
        } else {
            let l = low.map(|x| half((x * 64.0).floor() / 64.0));
            let h = high.map(|x| half((x * 64.0).ceil() / 64.0));
            let halves = [l[0] | l[1] << 16, l[2] | h[0] << 16, h[1] | h[2] << 16];
            put(&mut node, bvh::BOXES_AT + 12 * n, &halves);
        }
    }
    node
}

/// A structure's root pointer, but for its kind: the node after the header.
const ROOT: u32 = 1 << 3;

/// A structure: its header, the root box over boxes of four leaves each, then the
/// leaves. Two levels of boxes whatever the leaves, so that a walk never holds more than
/// six of the structure's node pointers. With `ties` ([`build`]), each child's box is its
/// box node's own.
fn structure(leaves: &[Leaf], wide: bool, ties: Option<bool>) -> Vec<u8> {
    assert!(leaves.len() <= 16, "{} leaves", leaves.len());
    let (kind, size) = if wide { (5, 2) } else { (4, 1) };
    let mut leaves: Vec<&Leaf> = leaves.iter().collect();
    if ties == Some(true) {
        leaves.reverse();
    }
    let tie = |children: &mut [(u32, Bounds)]| {
        if ties.is_some() {
            let all = bounds(children.iter().flat_map(|c| c.1));
            children.iter_mut().for_each(|c| c.1 = all);
        }
    };
    let groups: Vec<&[&Leaf]> = leaves.chunks(4).collect();
    // In 64-byte nodes: the header, the root, the groups' boxes, the leaves.
    let mut next = 1 + size * (1 + groups.len());
    let mut header = vec![0u8; NODE];
    put(&mut header, bvh::HEADER_ROOT, &[ROOT | kind]);
    let (mut boxes, mut nodes, mut under_root) = (Vec::new(), Vec::new(), Vec::new());
    for (g, group) in groups.iter().enumerate() {
        let mut children = Vec::new();
        for Leaf(node, leaf_kind, leaf_bounds) in group.iter().copied() {
            children.push(((next as u32) << 3 | leaf_kind, *leaf_bounds));
            next += node.len() / NODE;
            nodes.extend(node);
        }
        tie(&mut children);
        let pointer = ((1 + size * (1 + g)) as u32) << 3 | kind;
        under_root.push((pointer, bounds(children.iter().flat_map(|c| c.1))));
        boxes.extend(box_node(&children, wide));
    }
    tie(&mut under_root);
    [header, box_node(&under_root, wide), boxes, nodes].concat()
}

/// The triangle node of `triangles`, of the geometry `geometry` from PrimitiveIndex
/// `first`: a triangle, or the halves [a, b, c] [a, c, d] of a quad.
fn triangle_node(opaque: bool, geometry: usize, first: usize, triangles: &[Triangle]) -> Leaf {
    // The node's vertices, and a byte a triangle (0: of vertices 0 1 2; 1: of 1 3 2) of
    // where among its three its second vertex lies, and its third (bits 3:2).
    let (vertices, ids) = match *triangles {
        [t] => (t.to_vec(), 0x09),
        [[a, b, c], [_, _, d]] => (vec![b, c, a, d], 0x0404),
        _ => unreachable!("a triangle node of one or two triangles"),
    };
    let mut node = vec![0u8; NODE];
    put(&mut node, 0, &bits(&vertices.concat()));
    let second = triangles.len() == 2;
    let flags = u32::from(opaque)
        | if second { bvh::TRIANGLE_SECOND } else { 0 }
        | (geometry as u32) << bvh::TRIANGLE_GEOMETRY_SHIFT;
    put(&mut node, bvh::TRIANGLE_FLAGS, &[flags]);
    let primitives = [first as u32, if second { first as u32 + 1 } else { 0 }];
    put(&mut node, bvh::TRIANGLE_PRIMITIVES, &primitives);
    put(&mut node, bvh::TRIANGLE_IDS_AT, &[ids]);
    Leaf(node, 0, bounds(vertices.iter().map(|v| v.map(f64::from))))
}

/// The structures of `scene`, for memory at `address`: the top level, then a bottom level
/// a mesh, each on 256 bytes. With `ties`, every child's box is its box node's own, so that
/// a walk meets the children in their order (`Some(false)`) or the reverse (`Some(true)`):
/// which of two hits on a ray an accept-first walk takes, which the console's own builder
/// decides.
pub fn build(scene: &Scene, address: u64, ties: Option<bool>) -> Tree {
    assert!(address.is_multiple_of(256), "a structure lies on 256 bytes");
    let (mut bottom, mut bottoms) = (Vec::new(), Vec::new());
    for mesh in &scene.meshes {
        let mut leaves = Vec::new();
        for (g, geometry) in mesh.iter().enumerate() {
            let (t, mut k) = (&geometry.triangles, 0);
            while k < t.len() {
                let quad = k + 1 < t.len() && t[k + 1][..2] == [t[k][0], t[k][2]];
                let n = 1 + usize::from(quad);
                leaves.push(triangle_node(geometry.opaque, g, k, &t[k..k + n]));
                k += n;
            }
        }
        bottoms.push(bottom.len() as u64);
        bottom.extend(structure(&leaves, false, ties));
        bottom.resize(bottom.len().next_multiple_of(256), 0);
    }
    // The top level with the bottom levels from `at` on.
    let top_level = |at: u64| {
        let mut instances = Vec::new();
        for (index, i) in scene.instances.iter().enumerate() {
            let m = i.to_object().map(|r| r.map(|x| x as f32));
            let rows: Vec<f32> = m.iter().flat_map(|r| &r[..3]).copied().collect();
            let identity = rows == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            let root = ROOT | 4 | if identity { bvh::INSTANCE_NO_ROWS } else { 0 };
            let mut node = vec![0u8; 2 * NODE];
            let id_mask = i.id | u32::from(i.mask) << 24;
            let flags = i.contribution | u32::from(i.flags) << 24;
            let base = ((at + bottoms[i.mesh]) >> 8) as u32;
            let to_world = bits(&i.transform.concat());
            put(&mut node, bvh::INSTANCE_TO_WORLD, &to_world);
            put(&mut node, bvh::INSTANCE_ID_MASK, &[id_mask]);
            put(&mut node, bvh::INSTANCE_CONTRIBUTION_FLAGS, &[flags]);
            put(&mut node, bvh::INSTANCE_ROOT, &[root]);
            put(&mut node, bvh::INSTANCE_BASE, &[base]);
            put(
                &mut node,
                bvh::INSTANCE_TRANSLATION,
                &bits(&m.map(|r| r[3])),
            );
            put(&mut node, bvh::INSTANCE_ROWS, &bits(&rows));
            put(&mut node, bvh::INSTANCE_INDEX, &[index as u32]);
            // The mesh's bounds in the world.
            let vertices = scene.meshes[i.mesh]
                .iter()
                .flat_map(|g| g.triangles.iter().flatten());
            let world = bounds(vertices.map(|v| i.to_world(v.map(f64::from))));
            instances.push(Leaf(node, 6, world));
        }
        structure(&instances, true, ties)
    };
    let top = top_level(0).len().next_multiple_of(256);
    let mut bytes = top_level(address + top as u64);
    bytes.resize(top, 0);
    bytes.extend(bottom);
    Tree {
        address,
        top,
        bytes,
    }
}

#[cfg(test)]
mod tests {
    use shader_diff::interp::bvh::{Ray, half_to_f32, node_test};

    use super::*;
    use crate::scene::{Hit, NEAR, cross, sub};

    /// Every triangle the tree holds on the ray, with whether its geometry is opaque and
    /// its instance node's dwords to +60: a walk with a stack of its own,
    /// through each instance's transform as the programs' walks apply it
    /// (f607780aa8e502d0's). On the way, that a box node has no box where it has no child
    /// and is of the first two levels of boxes of its structure.
    fn walk(tree: &Tree, origin: [f32; 3], direction: [f32; 3]) -> Vec<(Hit, bool, [u32; 15])> {
        let dword = |at: u64| {
            let at = (at - tree.address) as usize;
            u32::from_le_bytes(tree.bytes[at..at + 4].try_into().expect("4 bytes"))
        };
        let mut read = |at: u64, out: &mut [u8]| {
            let at = (at - tree.address) as usize;
            out.copy_from_slice(tree.bytes.get(at..at + out.len()).ok_or(())?);
            Ok::<(), ()>(())
        };
        let mut found = Vec::new();
        let root = dword(tree.address + bvh::HEADER_ROOT as u64);
        // A node pointer, its structure, the ray there, its instance node, its level.
        let mut stack = vec![(root, tree.address, origin, direction, 0, 0)];
        while let Some((pointer, base, o, d, instance, level)) = stack.pop() {
            let inverse = d.map(|x| 1.0 / x);
            let ray = Ray {
                extent: f32::INFINITY,
                origin: o,
                direction: d,
                inverse,
            };
            let result = node_test(&mut read, base, u64::from(pointer), true, &ray).expect("read");
            let node = base + bvh::node_offset(u64::from(pointer));
            let at = |at: usize| dword(node + at as u64);
            if pointer & 6 == 4 {
                assert!(level < 2, "a third level of boxes");
                let wide = pointer & 1 == 1;
                for n in (0..4).filter(|&n| at(4 * n) == NONE) {
                    let low = at(bvh::BOXES_AT + n * if wide { 24 } else { 12 });
                    let low = if wide {
                        f32::from_bits(low)
                    } else {
                        half_to_f32(low as u16)
                    };
                    assert!(low.is_nan(), "a box with no child");
                }
                let children = result.into_iter().filter(|&c| c != NONE);
                stack.extend(children.map(|c| (c, base, o, d, instance, level + 1)));
            } else if pointer & 7 == 6 {
                let float = |a: usize| f32::from_bits(at(a));
                let rows = |v: [f32; 3]| -> [f32; 3] {
                    std::array::from_fn(|r| match at(bvh::INSTANCE_ROOT) & bvh::INSTANCE_NO_ROWS {
                        0 => (0..3)
                            .map(|c| float(bvh::INSTANCE_ROWS + 12 * r + 4 * c) * v[c])
                            .sum(),
                        _ => v[r],
                    })
                };
                let o =
                    std::array::from_fn(|a| rows(o)[a] + float(bvh::INSTANCE_TRANSLATION + 4 * a));
                let root = at(bvh::INSTANCE_ROOT) & bvh::INSTANCE_ROOT_BITS;
                let base = u64::from(at(bvh::INSTANCE_BASE)) << 8;
                stack.push((root, base, o, rows(d), node, 0));
            } else {
                let flags = at(bvh::TRIANGLE_FLAGS);
                if pointer & 7 == 0 && flags & bvh::TRIANGLE_SECOND != 0 {
                    stack.push((pointer | 1, base, o, d, instance, level));
                }
                let [t, denominator, i, j] = result.map(|x| f64::from(f32::from_bits(x)));
                if t.is_finite() {
                    let hit = Hit {
                        instance: dword(instance + bvh::INSTANCE_INDEX as u64) as usize,
                        geometry: (flags >> bvh::TRIANGLE_GEOMETRY_SHIFT) as usize,
                        primitive: at(bvh::TRIANGLE_PRIMITIVES + 4 * (pointer & 7) as usize)
                            as usize,
                        t: t / denominator,
                        barycentrics: [i / denominator, j / denominator],
                        clockwise: denominator > 0.0,
                        inside: 0.0,
                    };
                    let dwords = std::array::from_fn(|k| dword(instance + 4 * k as u64));
                    found.push((hit, flags & bvh::TRIANGLE_OPAQUE != 0, dwords));
                }
            }
        }
        found
    }

    /// The walk and the brute force agree on the ray from `origin` through `to`: every
    /// triangle the scene has on it away from its edges is found once, as it is; nothing
    /// else is. The triangles met.
    fn agree(scene: &Scene, tree: &Tree, origin: [f32; 3], to: [f32; 3]) -> Vec<Hit> {
        let direction = std::array::from_fn(|a| to[a] - origin[a]);
        let found = walk(tree, origin, direction);
        let traced = scene.trace(origin.map(f64::from), direction.map(f64::from));
        let at = format!("from {origin:?} along {direction:?}");
        let near = |a: f64, b: f64| (a - b).abs() <= 1e-3 * a.abs().max(1.0);
        let key = |h: &Hit| (h.instance, h.geometry, h.primitive);
        for (f, opaque, dwords) in &found {
            let [id_mask, flags, root] = [12, 13, 14].map(|k| dwords[k]);
            let hit = traced.iter().find(|h| key(h) == key(f));
            let hit = hit.unwrap_or_else(|| panic!("found and not there: {f:?} {at}"));
            let (i, [u, v]) = (&scene.instances[hit.instance], hit.barycentrics);
            let close =
                near(hit.t, f.t) && near(u, f.barycentrics[0]) && near(v, f.barycentrics[1]);
            assert!(
                close && hit.clockwise == f.clockwise,
                "{f:?} for {hit:?} {at}"
            );
            assert_eq!(*opaque, scene.meshes[i.mesh][hit.geometry].opaque);
            assert_eq!(dwords[..12], bits(&i.transform.concat()));
            assert_eq!(id_mask, i.id | u32::from(i.mask) << 24);
            assert_eq!(flags, i.contribution | u32::from(i.flags) << 24);
            // (the rows are not read only where they are the identity)
            let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
            let rows = i.transform.map(|r| [r[0], r[1], r[2]]);
            assert_eq!(root & bvh::INSTANCE_NO_ROWS != 0, rows == identity);
        }
        let sure: Vec<Hit> = traced.into_iter().filter(|h| h.inside > NEAR).collect();
        for hit in &sure {
            let times = found.iter().filter(|f| key(&f.0) == key(hit)).count();
            assert_eq!(times, 1, "there and not found once: {hit:?} {at}");
        }
        sure
    }

    #[test]
    fn with_ties_a_walk_meets_the_triangles_on_a_ray_in_the_leaves_order_or_the_reverse() {
        // Down through instance 4's floor, the top and the bottom of instance 1's cube and
        // instance 0's floor.
        let (origin, direction) = ([1.5, 10.0, 1.0], [0.01, -1.0, 0.013]);
        let met = |ties| -> Vec<(usize, usize)> {
            let tree = build(&Scene::standard(), 0x12_3456_7800, ties);
            walk(&tree, origin, direction)
                .iter()
                .map(|h| (h.0.instance, h.0.geometry))
                .collect()
        };
        let (forward, mut reversed) = (met(Some(false)), met(Some(true)));
        reversed.reverse();
        assert_eq!((forward.len(), forward), (4, reversed));
    }

    #[test]
    fn a_walk_of_the_tree_finds_what_the_scene_has_on_a_ray() {
        let scene = Scene::standard();
        let tree = build(&scene, 0x12_3456_7800, None);
        // Rays between points of a box about the scene, by a generator of its own.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut point = || -> [f32; 3] {
            std::array::from_fn(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (state >> 40) as f32 / (1u64 << 24) as f32 * 16.0 - 8.0
            })
        };
        let mut met = std::collections::BTreeSet::new();
        for _ in 0..4000 {
            let (from, to) = (point(), point());
            for hit in agree(&scene, &tree, from, to) {
                met.insert((hit.instance, hit.geometry, hit.clockwise));
            }
        }
        // Each geometry of each instance from both sides.
        let geometries: usize = scene
            .instances
            .iter()
            .map(|i| scene.meshes[i.mesh].len())
            .sum();
        assert_eq!(met.len(), 2 * geometries);
        // And a ray at each corner of each triangle, along its normal tilted, finds it (a
        // box drawn in by its 16-bit floats would hide a corner).
        for (n, instance) in scene.instances.iter().enumerate() {
            for (g, geometry) in scene.meshes[instance.mesh].iter().enumerate() {
                for (p, t) in geometry.triangles.iter().enumerate() {
                    let t = t.map(|v| v.map(f64::from));
                    let (ab, ac) = (sub(t[1], t[0]), sub(t[2], t[0]));
                    if cross(ab, ac) == [0.0; 3] {
                        continue; // (no area: a ray in its line is no ray at it)
                    }
                    let along: [f64; 3] = std::array::from_fn(|a| cross(ab, ac)[a] + 0.25 * ab[a]);
                    for corner in 0..3 {
                        let weight = |k: usize| if k == corner { 0.999 } else { 0.0005 };
                        let point: [f64; 3] =
                            std::array::from_fn(|a| (0..3).map(|k| weight(k) * t[k][a]).sum());
                        let to_world = |q| instance.to_world(q).map(|x| x as f32);
                        let hits =
                            agree(&scene, &tree, to_world(sub(point, along)), to_world(point));
                        let key = (n, g, p);
                        let met = hits
                            .iter()
                            .any(|h| (h.instance, h.geometry, h.primitive) == key);
                        assert!(met, "corner {corner} of {key:?}");
                    }
                }
            }
        }
    }
}
