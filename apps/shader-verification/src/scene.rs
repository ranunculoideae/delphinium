//! A scene, as both builds take it: meshes of triangles in geometries, and
//! instances of them; and every triangle a ray meets, by brute force.

/// D3D12's instance flags.
pub const CULL_DISABLE: u8 = 1;
pub const FRONT_COUNTERCLOCKWISE: u8 = 2;
pub const FORCE_OPAQUE: u8 = 4;
pub const FORCE_NON_OPAQUE: u8 = 8;

pub type Triangle = [[f32; 3]; 3];

/// A geometry of a mesh: PrimitiveIndex is a triangle's place in it.
#[derive(Clone)]
pub struct Geometry {
    pub opaque: bool,
    pub triangles: Vec<Triangle>,
}

/// An instance of the mesh `mesh` (a bottom level; GeometryIndex is a geometry's place in
/// it): InstanceIndex is its place among the scene's.
#[derive(Clone)]
pub struct Instance {
    pub mesh: usize,
    /// Object to world, as D3D12 takes it: three rows of four.
    pub transform: [[f32; 4]; 3],
    /// InstanceID and the contribution to the hit group index, 24 bits each.
    pub id: u32,
    pub contribution: u32,
    pub mask: u8,
    pub flags: u8,
}

#[derive(Clone)]
pub struct Scene {
    pub meshes: Vec<Vec<Geometry>>,
    pub instances: Vec<Instance>,
}

/// A triangle a ray meets ([`Scene::trace`]).
#[derive(Debug, Clone, Copy)]
pub struct Hit {
    pub instance: usize,
    pub geometry: usize,
    pub primitive: usize,
    /// The distance, in lengths of the ray's direction.
    pub t: f64,
    /// The weights of the triangle's second and third vertex at the point.
    pub barycentrics: [f64; 2],
    /// Whether the triangle's vertices turn clockwise seen from the ray's origin, in the
    /// instance's own space (D3D12's front face without [`FRONT_COUNTERCLOCKWISE`]).
    pub clockwise: bool,
    /// The least of the point's three weights: under [`NEAR`], the point is as good as on
    /// an edge, and whether a traversal reports the triangle is its own affair.
    pub inside: f64,
}

/// [`Hit::inside`] of a point too near an edge to call.
pub const NEAR: f64 = 1e-4;

pub(crate) fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub(crate) fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Instance {
    /// `p` of the instance's mesh in the world.
    pub fn to_world(&self, p: [f64; 3]) -> [f64; 3] {
        self.transform
            .map(|r| dot([r[0], r[1], r[2]].map(f64::from), p) + f64::from(r[3]))
    }

    /// World to object: the inverse of [`Instance::transform`], its translation last in
    /// each row.
    pub fn to_object(&self) -> [[f64; 4]; 3] {
        let m = self.transform.map(|r| r.map(f64::from));
        let column = |a: usize| [m[0][a], m[1][a], m[2][a]];
        let det = dot(column(0), cross(column(1), column(2)));
        std::array::from_fn(|a| {
            let row = cross(column((a + 1) % 3), column((a + 2) % 3)).map(|x| x / det);
            [row[0], row[1], row[2], -dot(row, column(3))]
        })
    }
}

impl Scene {
    /// Every triangle the ray from `origin` along `direction` meets at a distance of 0 or
    /// more, and those it passes within [`NEAR`] of: no mask, no flag, no culling. A
    /// triangle of no area is met by no ray.
    pub fn trace(&self, origin: [f64; 3], direction: [f64; 3]) -> Vec<Hit> {
        let mut hits = Vec::new();
        for (instance, i) in self.instances.iter().enumerate() {
            let m = i.to_object();
            let o = m.map(|r| dot([r[0], r[1], r[2]], origin) + r[3]);
            let d = m.map(|r| dot([r[0], r[1], r[2]], direction));
            for (geometry, g) in self.meshes[i.mesh].iter().enumerate() {
                for (primitive, triangle) in g.triangles.iter().enumerate() {
                    let [a, b, c] = triangle.map(|v| v.map(f64::from));
                    let (ab, ac, from) = (sub(b, a), sub(c, a), sub(o, a));
                    let det = dot(ab, cross(d, ac));
                    let u = dot(from, cross(d, ac)) / det;
                    let v = dot(d, cross(from, ab)) / det;
                    let t = dot(ac, cross(from, ab)) / det;
                    let inside = u.min(v).min(1.0 - u - v);
                    // (a determinant of 0 leaves NaNs, which pass neither test)
                    if inside >= -NEAR && t >= 0.0 {
                        let (barycentrics, clockwise) = ([u, v], det > 0.0);
                        hits.push(Hit {
                            instance,
                            geometry,
                            primitive,
                            t,
                            barycentrics,
                            clockwise,
                            inside,
                        });
                    }
                }
            }
        }
        hits
    }

    /// The scene the programs are verified on: 35 triangles in three meshes, five
    /// instances. A floor of quads (opaque); a cube, half its faces opaque and half not;
    /// and a mesh of odd triangles (one behind another and facing the other way, one with
    /// two vertices the same, one with its three in a line; not opaque) with an opaque
    /// one beside them. The instances differ in mask, in every instance flag, and in
    /// transform (a move, a rotation, a scale an axis, a mirror).
    pub fn standard() -> Scene {
        let quad = |a, b, c, d| [[a, b, c], [a, c, d]];
        let at = |x: usize, z: usize| [x as f32 * 2.0 - 3.0, 0.0, z as f32 * 2.0 - 3.0];
        let floor = (0..9).flat_map(|k| {
            let (x, z) = (k % 3, k / 3);
            quad(at(x, z), at(x, z + 1), at(x + 1, z + 1), at(x + 1, z))
        });
        // The cube's three faces at `side`, wound to face outwards.
        let faces = |side: f32| {
            (0..3).flat_map(move |axis| {
                let at = |u: i8, v: i8| {
                    let mut p = [0f32; 3];
                    (p[axis], p[(axis + 1) % 3]) = (side, f32::from(u) * side);
                    p[(axis + 2) % 3] = f32::from(v);
                    p
                };
                quad(at(-1, -1), at(1, -1), at(1, 1), at(-1, 1))
            })
        };
        let odd = vec![
            [[0.2, 0.2, 0.0], [1.3, 0.3, 0.0], [0.3, 1.7, 0.0]],
            [[0.2, 0.2, 0.5], [0.3, 1.7, 0.5], [1.3, 0.3, 0.5]],
            [[2.0, 0.0, 0.0], [3.0, 1.0, 0.0], [3.0, 1.0, 0.0]],
            [[2.0, 0.0, 1.0], [2.5, 0.5, 1.0], [3.0, 1.0, 1.0]],
        ];
        let beside = vec![[[-2.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [-2.0, 2.0, 0.0]]];
        let geometry = |opaque, triangles| Geometry { opaque, triangles };
        let cube = |opaque, side| geometry(opaque, faces(side).collect());
        let meshes = vec![
            vec![geometry(true, floor.collect())],
            vec![cube(true, 1.0), cube(false, -1.0)],
            vec![geometry(false, odd), geometry(true, beside)],
        ];
        // Scaled along its own axes by `scale`, turned by `degrees` about `axis`, then moved
        // by `to`.
        let placed = |axis: usize, degrees: f32, scale: [f32; 3], to: [f32; 3]| {
            let (s, c) = degrees.to_radians().sin_cos();
            let (a, b) = ((axis + 1) % 3, (axis + 2) % 3);
            let mut m = [[0f32; 4]; 3];
            m[axis][axis] = 1.0;
            (m[a][a], m[a][b], m[b][a], m[b][b]) = (c, -s, s, c);
            for (row, to) in m.iter_mut().zip(to) {
                (0..3).for_each(|k| row[k] *= scale[k]);
                row[3] = to;
            }
            m
        };
        let transforms = [
            placed(0, 0.0, [1.0; 3], [0.0, -2.0, 0.0]),
            placed(1, 30.0, [1.5; 3], [2.0, 0.0, 1.0]),
            placed(2, 0.0, [0.5, 1.0, 2.0], [-3.0, 0.5, 0.0]),
            placed(0, 60.0, [1.0; 3], [0.0, 0.0, 4.0]),
            placed(0, 0.0, [-1.0, 1.0, 1.0], [0.0, 4.0, 0.0]),
        ];
        let flags = [
            0,
            FORCE_NON_OPAQUE,
            FORCE_OPAQUE,
            CULL_DISABLE,
            FRONT_COUNTERCLOCKWISE,
        ];
        let instances = (0..5).map(|k| Instance {
            mesh: [0, 1, 1, 2, 0][k],
            transform: transforms[k],
            id: 0x10 + 0x11 * k as u32,
            contribution: 2 * k as u32 + 1,
            mask: [0xff, 0x01, 0x42, 0x14, 0x88][k],
            flags: flags[k],
        });
        Scene {
            meshes,
            instances: instances.collect(),
        }
    }
}
