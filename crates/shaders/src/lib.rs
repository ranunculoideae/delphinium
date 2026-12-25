//! Xbox Series shaders to host shaders.
//!
//! An Xbox Series shader is a standard DXBC container ([`dxbc`]). Its `DXIL`
//! part ([`dxil`]) may carry Xbox additions around the LLVM bitcode: an
//! `XDAT` table before it indexing blobs after it, among them `xbop`
//! (compiler options) and the zlib-compressed GFX10 code. The bitcode may use
//! console-only intrinsics, so the GFX10 code is translated in general.

pub mod bvh;
pub mod cache;
pub mod dxbc;
pub mod dxil;
pub mod emit;
pub mod geometry;
pub mod gfx10;
pub mod io;
pub mod ir;
pub mod native;
pub mod resource;
pub mod spill;
pub mod structure;

pub use cache::{Cache, CacheKey};
pub use dxbc::{Container, FourCC, Part};
pub use dxil::{DxilProgram, ShaderKind, XboxExtras};
pub use native::{
    HwStage, NativeProgram, ResourceType, RootParam, RootType, UsedResource, native_programs,
};

/// Runs `f` with the thread-local `key` set to `value`; the value before is back when `f`
/// returns or unwinds (a compile worker that catches a panic goes on translating on the same
/// thread).
pub(crate) fn scoped<T: Copy, R>(
    key: &'static std::thread::LocalKey<std::cell::Cell<T>>,
    value: T,
    f: impl FnOnce() -> R,
) -> R {
    struct Restore<T: Copy + 'static>(&'static std::thread::LocalKey<std::cell::Cell<T>>, T);
    impl<T: Copy + 'static> Drop for Restore<T> {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }
    let _restore = Restore(key, key.replace(value));
    f()
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum ShaderError {
    #[error("not a DXBC container")]
    NotDxbc,
    #[error("malformed shader: {0}")]
    Malformed(&'static str),
    #[error("GFX10 code at {offset:#x}: {reason}")]
    Isa { offset: usize, reason: &'static str },
    /// Valid code the translator cannot handle yet: an opcode name or a construct.
    #[error("GFX10 code at {offset:#x}: {what} is not supported")]
    Unsupported { offset: usize, what: &'static str },
}

/// The translator's own sources, by which translations kept on disk tell
/// whether this translator made them (`larp-gpu` `shader_cache`): a
/// rebuild that changed no file here keeps them (the fork larp-amd,
/// 4436f8f1). Every source file of the crate but the data files of the
/// rules by hash (`emit/by_hash/*.rs`, the tables read by the code of
/// `emit::by_hash` and `emit::sites`) and
/// the files of the tests alone (`emit/buffer_tests.rs`, `emit/render_tests.rs`,
/// `emit/sites/derive_tests.rs`, `emit/test_gpu.rs`): each translation is kept by what of them applies to
/// its program instead ([`emit::rules_for`]). Nor the checks of translations that no
/// translation runs (`emit/host.rs`, `emit/validator.rs`).
pub fn sources() -> &'static [&'static str] {
    &[
        include_str!("bvh.rs"),
        include_str!("cache.rs"),
        include_str!("dxbc.rs"),
        include_str!("dxil.rs"),
        include_str!("emit/alike.rs"),
        include_str!("emit/bitcode.rs"),
        include_str!("emit/bitcode/opt.rs"),
        include_str!("emit/bitcode/opt/pedestrian.rs"),
        include_str!("emit/bitcode/pairs.rs"),
        include_str!("emit/by_hash.rs"),
        include_str!("emit/census.rs"),
        include_str!("emit/container.rs"),
        include_str!("emit/container/hash.rs"),
        include_str!("emit/counted.rs"),
        include_str!("emit/feedback.rs"),
        include_str!("emit/halves.rs"),
        include_str!("emit/intersect.rs"),
        include_str!("emit/lower.rs"),
        include_str!("emit/lower/geometry.rs"),
        include_str!("emit/lower/perm.rs"),
        include_str!("emit/made.rs"),
        include_str!("emit/mod.rs"),
        include_str!("emit/own_bits.rs"),
        include_str!("emit/pixel_loops.rs"),
        include_str!("emit/rect.rs"),
        include_str!("emit/rayquery.rs"),
        include_str!("emit/sampler.rs"),
        include_str!("emit/shader.rs"),
        include_str!("emit/sites.rs"),
        include_str!("emit/sites/derive.rs"),
        include_str!("emit/threading.rs"),
        include_str!("emit/wave.rs"),
        include_str!("geometry.rs"),
        include_str!("gfx10/fields.rs"),
        include_str!("gfx10/mod.rs"),
        include_str!("gfx10/opcodes.rs"),
        include_str!("gfx10/sp3.rs"),
        include_str!("io.rs"),
        include_str!("ir.rs"),
        include_str!("ir/relative.rs"),
        include_str!("lib.rs"),
        include_str!("native.rs"),
        include_str!("resource.rs"),
        include_str!("spill.rs"),
        include_str!("structure.rs"),
    ]
}
