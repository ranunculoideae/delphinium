//! Importable GPU-coherent and write-combined XMem reservations. Keep the
//! guest's VirtualAlloc backing, protections, address and write-watch state.
use d3d12x::section_ram::{self, Backing, Span, Writer};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

struct Reservation {
    len: usize,
    backing: Arc<Backing>,
}

static HEAPS: RwLock<BTreeMap<usize, Reservation>> = RwLock::new(BTreeMap::new());

pub(super) fn register(base: usize, len: usize) {
    // SAFETY: XMem just reserved this entire committed private allocation.
    // The guest's free hook drains and detaches native access before Windows
    // can free or decommit any page. Import is lazy on the first queued DMA.
    let Some(backing) = (unsafe { Backing::from_private(base, len) }) else { return };
    section_ram::install_private_resolver(lookup, writer);
    HEAPS.write().unwrap().insert(base, Reservation { len, backing });
}

fn find(heaps: &BTreeMap<usize, Reservation>, address: usize, bytes: usize) -> Option<Span> {
    let (&base, allocation) = heaps.range(..=address).next_back()?;
    allocation.backing.span(address, address - base, bytes)
}

fn lookup(address: usize, bytes: usize) -> Option<Span> {
    find(&HEAPS.read().unwrap(), address, bytes)
}

fn writer(address: usize, bytes: usize) -> Option<Writer> {
    let heaps = HEAPS.read().unwrap();
    let span = find(&heaps, address, bytes)?;
    // SAFETY: a private VirtualAlloc reservation has a single guest VA.
    // The caller is the runtime's buffer-object lock tracker, which revokes
    // ownership when another writer or resource can access the buffer.
    unsafe { section_ram::automatic_writer(span) }
}

pub(super) fn detach(address: usize) {
    let allocation = {
        let mut heaps = HEAPS.write().unwrap();
        let Some((&base, allocation)) = heaps.range(..=address).next_back() else { return };
        if address - base >= allocation.len {
            return;
        }
        heaps.remove(&base).unwrap()
    };
    // Release the registry lock before waiting for a recording thread. The
    // allocation stops accepting work and releases its native heap after DMA.
    allocation.backing.detach();
}
