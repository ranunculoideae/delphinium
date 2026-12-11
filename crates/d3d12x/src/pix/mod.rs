//! Forward Xbox PIX markers when a PIX capture tool is attached.
mod events;
mod format;
mod wire;

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

#[cfg(test)]
pub(crate) use events::MAX_QUEUE_EVENT_DEPTH;
pub(crate) use events::{BeginOutcome, QueueEventStack};
#[cfg(test)]
pub(crate) use wire::MarkerColor;
pub(crate) use wire::{
    DecodedMarker, EventKind, METADATA_UNICODE, decode_gpu_marker, decode_marker, wire_bytes,
};

/// Hard cap on tracked per-command-list open PIX `BeginEvent` scopes so
/// unbalanced title markers cannot grow `List::open_events` or `HostList::pix_depth`
/// without bound.
pub(crate) const MAX_LIST_EVENT_DEPTH: usize = 1024;

static CAPTURING: AtomicBool = AtomicBool::new(false);
static ATTACHED: AtomicBool = AtomicBool::new(false);
pub(crate) fn capturing() -> bool {
    CAPTURING.load(Ordering::Relaxed)
}
pub(crate) fn mark_attached(gpu: bool) {
    CAPTURING.store(gpu, Ordering::Relaxed);
    ATTACHED.store(true, Ordering::Relaxed);
}
pub(crate) fn enabled() -> bool {
    forward_enabled()
}
pub(crate) fn forward_enabled() -> bool {
    ATTACHED.load(Ordering::Relaxed)
}

/// Encodes `text` as a bounded, NUL-terminated UTF-16LE slice in thread-local scratch
/// storage and passes it to `f` (zero allocations in steady state).
pub(crate) fn with_utf16_nul<R>(text: &str, f: impl FnOnce(&[u16]) -> R) -> R {
    thread_local! {
        static SCRATCH: RefCell<Vec<u16>> = const { RefCell::new(Vec::new()) };
    }
    SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        buf.clear();
        buf.extend(
            text.encode_utf16()
                .filter(|&unit| unit != 0)
                .take(wire::MAX_OUTPUT_CHARS),
        );
        buf.push(0);
        f(&buf)
    })
}

/// Decodes a `SetMarker` or `BeginEvent` wire payload if PIX markers are [`enabled`].
///
/// # Safety
/// Caller must uphold the safety contract of [`wire_bytes`].
pub(crate) unsafe fn decode_marker_ptr(
    default_kind: EventKind,
    metadata: u32,
    data: *const std::ffi::c_void,
    size: u32,
) -> Option<DecodedMarker> {
    if !enabled() {
        return None;
    }
    // SAFETY: caller upholds `wire_bytes`.
    let bytes = unsafe { wire_bytes(data, size) };
    decode_marker(default_kind, metadata, bytes)
}

/// Decodes an Xbox `InsertGpuMarker(opcode, pData, Size)` payload if PIX markers are [`enabled`].
///
/// # Safety
/// Caller must uphold the safety contract of [`wire_bytes`].
pub(crate) unsafe fn decode_gpu_marker_ptr(
    opcode: u8,
    data: *const std::ffi::c_void,
    size: u32,
) -> Option<DecodedMarker> {
    if !enabled() {
        return None;
    }
    // SAFETY: caller upholds `wire_bytes`.
    let bytes = unsafe { wire_bytes(data, size) };
    decode_gpu_marker(opcode, bytes)
}
