//! What the `shader-diff` program is made of: a console program's world run
//! on the reference and its translation on the host GPU, compared ([`diff`]).

pub mod capture;
pub mod diff;
pub mod fuzz;
pub mod geometry;
pub mod interp;
pub mod oracle;
pub mod pairs;
