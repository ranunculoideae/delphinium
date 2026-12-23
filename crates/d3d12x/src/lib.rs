//! D3D12.X on host D3D12.
//!
//! D3D12.X records commands from code inlined into the title, which writes
//! packets into the command list while its put pointer is below a limit and
//! calls the list's method otherwise. Our lists keep the limits at zero, so
//! every command arrives here as a call, to be run on host D3D12. The
//! title's GPU addresses are CPU addresses (console memory is unified).
//!
//! [`device`] is the device object titles create, [`dxgi`] its adapter side,
//! [`resource`] heaps and resources, [`fence`] fences, [`queue`] command
//! queues, [`list`] command allocators and lists, [`descriptor`]
//! descriptor heaps, [`root`] root signatures, [`query`] query heaps,
//! [`signature`] command signatures, [`pipeline`] pipeline states,
//! [`frame`] frame pacing, [`object`] what all console graphics objects
//! share, [`console`] which console model the title sees. Planned:
//! `present` (swap chain).

mod allocators;
mod texheap;
mod barriers;
mod byteviews;
mod pix;
mod heaps;
mod sparse;
pub mod cardmem;
mod hostmem;
mod ownedslab;
pub mod heapfeed;
/// What ends the host's render passes, counted.
pub mod pager;
pub mod pieces;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
mod bufobj;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
pub mod bvh;
pub mod dlss;
pub mod ffx;
pub mod fsr;
pub mod capture;
pub mod console;
pub mod copyback;
pub mod descriptor;
pub mod device;
mod draw;
pub mod dxgi;
pub mod fence;
pub mod frame;
mod finals;
mod fillclose;
mod formatviews;
mod halves;
pub mod hdr;
mod host;
pub mod nvapi;
mod indirect;
pub mod list;
pub mod object;
pub mod overlay;
pub mod switch;
mod output_mode;
pub mod pipeline;
mod primitive;
pub mod query;
pub mod queue;
mod queues;
pub mod regions;
mod residency;
pub mod resource;
pub mod root;
pub mod rootsize;
mod rt;
pub mod rt_shadow_unpack;
mod sampler;
pub mod shader_cache;
pub mod shader_replace;
mod memory;
mod shadow;
mod shadow_atlas;
pub mod section_ram;
mod safecopy;
mod staging;
pub mod signature;
pub mod texevents;
mod tdr;
mod texture;
pub mod texture_layout;
mod titleviews;
pub mod planes;
mod stall;
pub mod streamed;
pub mod tablefill;
mod watch;
pub mod wcheap;
pub mod wcdemand;

pub use host::{
    WindowHost, ask_sync_interval, on_every_report, on_failure, on_report, set_window_host,
};
pub use output_mode::{NATIVE_OUTPUT, set_present_size};
pub use hostmem::title_wc_heap;
pub use titleviews::title_memory_view;
/// For the runtime's changes of mapping (`loader::hle` xmem): `f`, a call
/// that maps (`unmap` false) or takes away (true) a view of title memory,
/// timed with our own memory-map calls in diagnostics builds.
pub fn mapping_call<T>(_unmap: bool, f: impl FnOnce() -> T) -> T {
    f()
}
/// The runtime's memory-map calls other than mapping a view into a
/// placeholder and taking one away ([`mapping_call`]).
#[derive(Clone, Copy)]
pub enum MappingCall {
    /// Splitting a placeholder around a range before mapping a view there,
    /// or joining the placeholders a range lies over.
    Split,
}
pub fn mapping_call_of<T>(_kind: MappingCall, f: impl FnOnce() -> T, _ok: impl FnOnce(&T) -> bool) -> T {
    f()
}
pub fn mapping_note(_what: usize, _n: u64) {}
/// Where a change of title memory's mapping comes from ([`mapping_change`]).
#[derive(Clone, Copy)]
pub enum MappingOrigin {
    /// `XMemMapPhysicalPages` called by `XMemMapPhysicalPagesScatter`, page
    /// by page.
    Scatter,
    /// `XMemMapPhysicalPages` called by the title, returning to `at`; the
    /// title's image is at `image` (0 unknown).
    Title { at: usize, image: usize },
}
pub fn mapping_change(_origin: MappingOrigin, _map: bool, _pages: u64) {}
pub use watch::{
    ViewShort, kernel_write_begins, kernel_wrote, title_memory_reading, title_memory_remapped,
    title_memory_remapping,
    title_memory_view_again, title_memory_view_call, title_memory_view_cut, title_memory_view_short,
};

pub mod hud_layout;
