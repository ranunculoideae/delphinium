//! The sizes of root views, as the engine has them, and the use of them.
//!
//! The title binds a root view by address alone, so a view is taken as all
//! that is left of its buffer (`crate::draw`: `root_srv`, `root_uav`,
//! `root_view`), and all of that is brought up to date for every draw. The
//! engine knows the size: its setters store it beside the address before
//! the bind. The front end replaces those setters (`apps/delphinium`
//! `pieces.rs`) and passes on what each stores ([`learned`]): the address
//! as it will be bound, the size, and whether it is the compute setter or
//! the graphics one.
//!
//! **Carried, not looked up.** What a setter stored is kept for the thread
//! that ran it and for its kind (compute or graphics), and the next root
//! shader resource view bind of that kind on that thread takes it if it
//! binds that very address, in the same frame or the next ([`bound`]); it
//! is then used up. The size travels with the bound root
//! (`crate::draw::Root::View`) to every draw or dispatch that uses it. An
//! address-to-size map, as this module first kept, gave sizes to binds the
//! setters never saw: the structure builder's compute binds (pulls1: 74 of
//! its 620 slot 7 binds a frame) matched an address some other view of
//! some other size once had. The binds are counted both ways in the report
//! (diagnostics). What is left to chance: code of the title other than the
//! engine's view setup binding, on the same thread, the same address
//! between the setter and the engine's own bind; it would take the
//! engine's size.
//!
//! **What it is used for.** A root shader resource view with a size is
//! brought up to date for exactly that many bytes, copied whole from title
//! memory with nothing asked of the guards or the write watch
//! (`crate::host`'s `Step::Exact`, `Shadow::take_exact`); the view itself
//! still runs to the copy's end. Without a size (no setter ran for it,
//! another address, a bind on another thread, an unordered access view, a
//! constant buffer, a build without the hooks) the view is brought up to
//! date as before, all that is left of its buffer, and counted as a
//! fallback (diagnostics). With submissions sent ahead the checks of what
//! flights in the air may write take the exact ranges as reads of title
//! memory, as they take plain refreshes (`crate::host`: `blocked_by_steps`,
//! `stale_under_flights`); they are never done on the card behind the
//! flights.
//!
//! What a size cannot cover: memory a shader reaches through a descriptor
//! table (the title's buffer views there run to the heap's end), through an
//! unsized root view (the compute views but slot 0, the builder's, every
//! unordered access view), through a root constant buffer (taken as 64
//! KiB), through the directory of title memory by address
//! (`crate::memory`, which takes every copy it names whole), or through
//! offsets the shader reads from a buffer and adds to an address. All of
//! that is brought up to date as before.
//!
//! What it assumes: a shader reads no further than the engine's size. A
//! console root view has no bound, and the size is the engine's own
//! bookkeeping. If a shader reads past it, the bytes there stay what they
//! were at an earlier refresh, and nothing here can see that. Cutting root
//! views at 1 MiB once left mesh streams stale ("meshes without bodies,
//! exploded triangles"); the sizes seen so far reach 0.58 MB.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

static HOOKED: AtomicBool = AtomicBool::new(false);

thread_local! {
    /// What the setters of each kind (graphics, compute) last stored on
    /// this thread and no bind has taken yet: (address, size, frame);
    /// address 0 for none.
    static SET: [Cell<(u64, u64, u64)>; 2] = const { [Cell::new((0, 0, 0)), Cell::new((0, 0, 0))] };
}




/// The setters are replaced: binds take the sizes they store from here on
/// (and binds and uses are counted, diagnostics).
pub fn hooked() {
    HOOKED.store(true, Relaxed);
}

/// A setter of the compute kind (`compute`) or the graphics one stored
/// `address` for a bind to come on this thread, with the view's `size` in
/// bytes.
pub fn learned(compute: bool, address: u64, size: u64) {
    if address == 0 {
        return;
    }
    let frame = crate::frame::current();
    let before = SET.with(|set| set[usize::from(compute)].replace((address, size, frame)));
    let _ = before;
}


/// The title bound a root shader resource view (or, with `uav`, an
/// unordered access view) at `address` at root parameter `slot`, on this
/// thread. Returns the size the engine's setter of that kind stored on
/// this thread for this address in this frame or the last, if one did and
/// no bind took it yet (it is used up now); never for an unordered access
/// view. Nothing without the hooks.
pub(crate) fn bound(compute: bool, uav: bool, slot: u32, address: u64) -> Option<u64> {
    if !HOOKED.load(Relaxed) {
        return None;
    }
    let size = if uav || address == 0 {
        None
    } else {
        SET.with(|set| {
            let entry = &set[usize::from(compute)];
            let (at, size, frame) = entry.get();
            (at == address && crate::frame::current().saturating_sub(frame) <= 1).then(|| {
                entry.set((0, 0, 0));
                size
            })
        })
        .filter(|&size| size > 0)
    };
    let _ = slot;
    size
}




