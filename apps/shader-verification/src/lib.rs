//! The verification of the title's ray-tracing programs: one scene
//! ([`scene`]) built as the console's structures in memory for the
//! reference interpreter ([`tree`]), and as host structures for the host
//! shader ([`host`]), so that a program's own walk and the host
//! ray queries in its place trace the same triangles. The program `main.rs`
//! runs them, and every hand-written replacement.
//!
//! Not covered:
//! * Programs with no translation (an `.interface` beside the replacement),
//!   structures a program picks from the view heap (`heap`), any but compute
//!   programs, and those whose world `shader_diff` cannot make.
//! * Distinct structures in one program: every structure view shows the one
//!   scene.
//! * The replacements' variants for the wide view heap and NVIDIA's `-Od`:
//!   the heap is 1,000,000 views, as the base files are compiled for.
//! * A walk that drops node pointers and goes on through parent pointers.
//!   The structures have two levels of boxes each, so a walk holds at most
//!   12 pointers of the 16 it keeps (6 of 8 in a bottom level, with the
//!   32-bit node test), and no parent pointer is written.
//! * Structures of any other shape (there is no general builder): a deeper
//!   tree, more than 16 leaves, a node of two triangles but a quad's halves,
//!   a procedural primitive.
//! * Bottom-level coordinates of 16 or more: the boxes there are 16-bit
//!   floats on a grid of 1/64.
//! * By a test: that the top level's boxes are rounded outwards to 32-bit
//!   floats (only a ray at an edge could tell).

pub mod host;
pub mod scene;
pub mod tree;
