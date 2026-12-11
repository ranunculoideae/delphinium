//! The title's thread placement, dropped.
//!
//! The title places its threads by the console's processor numbers (its
//! recording threads share 8 to 12; the video library pins its own to one).
//! Those numbers mean nothing on a host, so neither call is passed on and
//! the host's scheduler places every thread.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;

use crate::hle::modules::files::host;
use crate::hle::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// Not passed on; the answer, the "previous" mask, is the one asked for.
pub extern "system" fn SetThreadAffinityMask(_thread: *mut c_void, mask: usize) -> usize {
    mask
}

/// Not passed on; the previous affinity, when asked for, is the thread's.
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    if previous.is_null() {
        return 1;
    }
    let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
    get(thread, previous)
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-processtopology-*", "api-ms-win-core-processthreads-*"],
        exports: vec![hle_export!(SetThreadGroupAffinity), hle_export!(SetThreadAffinityMask)],
    }
}
