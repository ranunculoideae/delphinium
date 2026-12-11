//! Native tests of the actual HLE audio module, including its XMA decoder.
//! Test stand-ins supply export registration and HRESULT constants.
#![allow(dead_code)]

#[cfg(windows)]
compile_error!("On Windows, run cargo test -p loader hle::modules::audio instead");

#[derive(Debug)]
pub struct HleExport {
    pub name: &'static str,
    pub address: usize,
}

#[derive(Debug)]
pub struct HleModule {
    pub name: &'static str,
    pub dlls: &'static [&'static str],
    pub exports: Vec<HleExport>,
}

mod export_shim {
    macro_rules! hle_export {
        ($f:ident) => {
            $crate::HleExport {
                name: stringify!($f),
                address: $f as *const () as usize,
            }
        };
    }
    pub(crate) use hle_export;
}
pub(crate) use export_shim::hle_export;

#[cfg(test)]
macro_rules! assert_layout {
    ($t:ty, $size:expr, { $($field:ident: $offset:expr),* $(,)? }) => {{
        assert_eq!(::core::mem::size_of::<$t>(), $size);
        $(assert_eq!(::core::mem::offset_of!($t, $field), $offset);)*
    }};
}

pub mod xasync {
    pub const E_INVALIDARG: i32 = 0x8007_0057_u32 as i32;
    pub const E_NOTIMPL: i32 = 0x8000_4001_u32 as i32;
}

pub mod xgameruntime {
    pub type HRESULT = i32;
    pub const S_OK: i32 = 0;
}

#[path = "../../../crates/loader/src/hle/modules/xma/mod.rs"]
mod xma;

#[path = "../../../crates/loader/src/hle/modules/audio.rs"]
mod audio;

// One existing ABI test references the main workspace module path.
pub mod modules {
    pub use crate::xasync;
}

// Match the production namespace used by the included audio source.
pub mod hle {
    pub use crate::{HleModule, modules};
    pub(crate) use crate::hle_export;
}
