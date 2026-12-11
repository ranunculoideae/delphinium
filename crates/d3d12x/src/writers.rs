//! Guest stack attribution for diagnostic reports.

use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleHandleExW,
    GetModuleHandleW,
};

/// Frames kept per chain.
pub(crate) const DEPTH: usize = 6;

/// The calling thread's frames outside our module, nearest first: the
/// title's above a method or a detour of ours.
pub(crate) fn title_chain() -> [u64; DEPTH] {
    title_chain_within::<16>()
}

/// [`title_chain`] from the nearest `FRAMES` frames of the stack, ours
/// among them: for asks made deep in the layer.
pub(crate) fn title_chain_within<const FRAMES: usize>() -> [u64; DEPTH] {
    let mut frames = [std::ptr::null_mut(); FRAMES];
    // SAFETY: room for the frames asked for.
    let n = unsafe { RtlCaptureStackBackTrace(1, frames.len() as u32, frames.as_mut_ptr(), std::ptr::null_mut()) };
    let ours = ours();
    let mut chain = [0u64; DEPTH];
    for (slot, &f) in chain.iter_mut().zip(frames[..n as usize].iter().filter(|&&f| module_of(f as usize) != ours)) {
        *slot = f as u64;
    }
    chain
}

/// A chain as the reports print it.
pub(crate) fn chain_text(chain: &[u64; DEPTH]) -> String {
    chain.iter().take_while(|&&f| f != 0).map(|f| format!("{f:#x}")).collect::<Vec<_>>().join(" < ")
}

pub(crate) fn module_of(address: usize) -> usize {
    let mut module = std::ptr::null_mut();
    // SAFETY: a lookup by address that takes no reference.
    unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    module as usize
}

fn ours() -> usize {
    static OURS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    // SAFETY: our own executable's handle.
    *OURS.get_or_init(|| unsafe { GetModuleHandleW(std::ptr::null()) } as usize)
}
