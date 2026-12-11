//! Title memory by address, for translated shaders that read and write
//! through raw 40-bit addresses (`shaders::emit::SLOT_MEMORY`: the
//! title's programs that walk the console's ray-tracing structures, the
//! only ones whose translations do; the structures lie in plain title
//! memory, in no buffer object, and nothing builds them).
//!
//! The copies are the ones every other access uses ([`crate::shadow`]: a
//! title buffer's copy, or the 4 MiB window of memory outside buffers), so
//! a root view and a raw address reach the same host bytes. This module
//! keeps what a shader needs to find them:
//!
//! - the **directory**: per 64 KiB page of title address space the number
//!   of the copy that holds the page (0: none) and the page's byte offset
//!   in it; one buffer for all lists, entries only ever go from empty to
//!   filled;
//! - per view heap a run of slots with a raw unordered access view of each
//!   numbered copy (slot 0 of the run: a null view, for pages without a
//!   copy);
//! - the **faults**: the page numbers shaders found empty, read back here
//!   once a frame, so the copies exist from the next frame on. A pointer a
//!   shader takes out of memory cannot be known before it runs; the
//!   addresses a dispatch is given as root views are made ready before it.
//!
//! **A page that is not there when a shader touches it is a lost access**:
//! the read gives 0, the store is dropped, and the fault note only helps
//! the next frame. So before a dispatch the host makes ready everything it
//! can see the dispatch name: the whole copy around each root view, around
//! each pair of root constants that is a title address and around each
//! root constant that is one in 256-byte units, and the 4 MiB after each
//! (a structure may cross a window's end).
//!
//! shortcut: a copy that is numbered is kept until nothing named it for
//! [`IDLE_FRAMES`] frames, and there are at most [`COPIES`] of them (4 MiB
//! windows mostly: 4 GiB at most). Every list of such a shader brings up
//! to date the numbered copies something named in the last [`IDLE_FRAMES`]
//! frames and, if it can store by address, declares them written (the
//! bytes are compared on the CPU afterwards, as for any unordered access
//! view): a dirty-page mask written by the shader would bound both.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use shaders::emit::{MEMORY_FAULTS, MEMORY_PAGES};
use windows::Win32::Graphics::Direct3D12::*;

use crate::descriptor::host::HostHeap;
use crate::host::{HostList, host};
use crate::shadow::Shadow;

/// Copies that can be numbered (the run of heap slots is one longer). A
/// listed frame of the opening cutscene names about 50 windows.
const COPIES: u32 = 1023;
type CopyNumber = u16;
const _: () = assert!(COPIES <= CopyNumber::MAX as u32);
/// A window of memory outside buffers (`shadow.rs`).
const CELL: u64 = 4 << 20;
/// A directory page.
const PAGE: u64 = 1 << 16;
/// A buffer of pieces (`crate::pieces`) is numbered in sections of this
/// size (a large one is one section): a raw view reaches 2^27 dwords at
/// most, and a directory offset is 32 bits.
const SECTION: u64 = crate::pieces::LARGE;

struct Memory {
    /// Buffer, its mapping, its GPU address.
    directory: (ID3D12Resource, *mut u32, u64),
    /// CPU mirror of directory copy numbers only. Zero means no copy;
    /// page offsets live only in the GPU-facing directory.
    copy_numbers: Vec<CopyNumber>,
    faults: (ID3D12Resource, *mut u32, u64),
    /// Copy `n` is `copies[n - 1]`; None: a number given back
    /// ([`Memory::give_back`]), free for the next copy.
    copies: Vec<Option<Numbered>>,
    /// Numbered copies by their `Arc` (its address while numbered) and
    /// section ([`Numbered::section`]; `u64::MAX` for a whole copy).
    by_shadow: HashMap<(usize, u64), CopyNumber>,
    /// Zero-based copy indices given back, free.
    free: Vec<CopyNumber>,
    /// Numbers handed out so far: each hand-out's id (`Numbered::id`).
    handed: u64,
    /// Per host view heap (by address): the first slot of its run, the
    /// hand-out whose view each slot shows (0: the null view), and
    /// `handed` when the run was last brought up to date.
    heaps: HashMap<usize, HeapRun>,
    /// The frame the faults were last read in.
    frame: u64,
    /// The frame now, for `Numbered::used`.
    now: u64,
    /// Pages asked for this frame that are not the title's memory.
    refused: std::collections::HashSet<u64>,
}

/// A numbered copy.
struct Numbered {
    shadow: Arc<Shadow>,
    /// Which hand-out of its number this is (unique over the run).
    id: u64,
    /// The last frame something named one of its pages (a root view, a
    /// constant, a fault).
    used: AtomicU64,
    /// The directory pages that show it.
    pages: Vec<u32>,
    /// Of a buffer of pieces: the section numbered, as its offset in the
    /// copy and its bytes; the directory's offsets and the
    /// raw view are the section's.
    section: Option<(u64, u64)>,
}

impl Numbered {
    /// The title memory the number stands for: the copy's, or its section's.
    fn span(&self) -> (u64, u64) {
        let (start, len) = self.shadow.span();
        self.section.map_or((start, len), |(at, n)| (start + at, n))
    }

    fn key(&self) -> (usize, u64) {
        (Arc::as_ptr(&self.shadow) as usize, self.section.map_or(u64::MAX, |s| s.0))
    }
}

struct HeapRun {
    base: u32,
    shown: Vec<u64>,
    handed: u64,
}

/// A number is given back only if nothing named its copy for this many
/// frames: lists recorded since have run by then, and none of those after
/// reaches the copy through the directory (they find the page empty, note
/// a fault, and it gets a number again).
const IDLE_FRAMES: u64 = 8;

/// Per frame: numbers given back, pages left without a copy for want of a
/// number (diagnostics).
static GIVEN_BACK: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static NO_NUMBER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// For the memory line (`crate::shadow::memory_line`): the copies numbered
/// now and their bytes, of them those nothing named in the last
/// [`IDLE_FRAMES`] frames and their bytes.
pub(crate) fn held() -> [u64; 4] {
    let mut out = [0u64; 4];
    if let Some(m) = memory_read().as_ref() {
        let now = crate::frame::current();
        for c in m.copies.iter().flatten() {
            let (_, len) = c.span();
            out[0] += 1;
            out[1] += len;
            if c.used.load(Ordering::Relaxed) + IDLE_FRAMES <= now {
                out[2] += 1;
                out[3] += len;
            }
        }
    }
    out
}

/// Per frame, what the lists of shaders that read title memory by address
/// asked of the refreshes ([`ready`]): lists that looked over the numbered
/// copies, then copies and bytes brought up to date, and left out as idle.
static WHOLE: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];
const W_LISTS: usize = 0;
const W_REFRESHED: usize = 1;
const W_IDLE: usize = 3;

// SAFETY: the mappings are of buffers the struct owns; all mutation is under
// the write lock and shared-read access only reads immutable fields or updates
// `Numbered::used` atomically.
unsafe impl Send for Memory {}
// SAFETY: as above.
unsafe impl Sync for Memory {}

static MEMORY: RwLock<Option<Memory>> = RwLock::new(None);

/// What a draw binds.
pub(crate) struct Ready {
    pub(crate) directory: u64,
    pub(crate) faults: u64,
    /// The view heap slot of the null view; copy `n`'s view is `n` further.
    pub(crate) base: u32,
}

impl Memory {
    fn new() -> Option<Memory> {
        let host = host()?;
        let make = |dwords: u64, what: &str| {
            let (buffer, data) = host.shared_buffer(crate::hostmem::Pool::Bind, dwords * 4)?;
            crate::host::name(&buffer, || format!("title memory by address: {what}"));
            // SAFETY: a fresh mapping of at least that many bytes.
            unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            Some((buffer, data.cast::<u32>(), gpu))
        };
        tracing::debug!("title memory by address: a shader reads or writes through raw addresses");
        let dwords = u64::from(MEMORY_PAGES) * 2;
        // The directory is in the card's memory where the host can map it
        // there: every access of a shader that walks a structure reads it
        // first, and the next node's address waits for the read. In the
        // PC's memory each was a trip over the bus.
        let directory = match host.card_mapped_buffer(crate::hostmem::Pool::Bind, dwords * 4) {
            Some((buffer, data)) => {
                crate::host::name(&buffer, || "title memory by address: directory, in the card's memory".into());
                // SAFETY: a fresh mapping of that many bytes.
                unsafe { std::ptr::write_bytes(data, 0, (dwords * 4) as usize) };
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                tracing::debug!("title memory by address: the directory is in the card's memory");
                (buffer, data.cast::<u32>(), gpu)
            }
            None => {
                tracing::debug!(
                    "title memory by address: the host maps no buffer in the card's memory; the directory is in the PC's"
                );
                make(dwords, "directory")?
            }
        };
        debug_assert_eq!(directory.1 as usize % std::mem::align_of::<u64>(), 0);
        // The faults: in the PC's memory. Shaders store to them only for a
        // page that has no copy, and the host reads them once a frame (16
        // KiB; from the card's write-combined memory that is a read over the
        // bus).
        let fault_dwords = u64::from(MEMORY_FAULTS);
        let faults = make(fault_dwords, "faults")?;
        Some(Memory {
            directory,
            copy_numbers: vec![0; MEMORY_PAGES as usize],
            faults,
            copies: Vec::new(),
            by_shadow: HashMap::new(),
            free: Vec::new(),
            handed: 0,
            heaps: HashMap::new(),
            frame: u64::MAX,
            now: crate::frame::current(),
            refused: Default::default(),
        })
    }

    /// Gives the page of `address` its copy, if it has none and the memory
    /// is the title's; why not, if it has none after. A page that has one is
    /// noted used this frame.
    fn map(&mut self, address: u64) -> Result<(), &'static str> {
        let page = address / PAGE;
        // The last entry stays empty: addresses past the directory read it.
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return Err("past the directory");
        }
        let n = self.copy_number(page);
        if n != 0 {
            if let Some(Some(c)) = self.copies.get(usize::from(n) - 1) {
                c_used(c, self.now);
            }
            return Ok(());
        }
        let start = page * PAGE;
        // A shader's pointer, or a constant taken for an address, may be
        // anything: only memory the title has.
        if self.refused.contains(&page) {
            return Err("not the title's memory");
        }
        // A piece's address is no memory of the process's (`crate::pieces`).
        if !crate::pieces::holds(start, PAGE) && !crate::texture::committed(start as *const u8, PAGE as usize) {
            self.refused.insert(page);
            return Err("not the title's memory");
        }
        // The copy a root view at that address would get; a buffer that
        // ends inside the page is passed over for what holds all of it.
        let whole = |s: &Arc<Shadow>| s.offset_in(start).is_some_and(|_| s.left(start) >= PAGE);
        let Some(shadow) = crate::shadow::find(start, 1)
            .filter(whole)
            .or_else(|| crate::shadow::find(start, PAGE).filter(whole))
        else {
            return Err("no copy holds the page");
        };
        // SAFETY: a live buffer.
        let flags = unsafe { shadow.buffer.GetDesc() }.Flags;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            return Err("its copy cannot be written by shaders");
        }
        // A buffer of pieces: the section around the page.
        let section = shadow.pieces_buffer().then(|| {
            let (first, len) = shadow.span();
            let at = (start - first) / SECTION * SECTION;
            (at, SECTION.min(len - at))
        });
        let key = (Arc::as_ptr(&shadow) as usize, section.map_or(u64::MAX, |s| s.0));
        let n = match self.by_shadow.get(&key) {
            Some(&n) => usize::from(n),
            None => {
                let Some(n) = self.number() else {
                    NO_NUMBER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!(
                            COPIES,
                            "title memory by address: no number left for another copy (none given back: every \
                             numbered copy was named in the last frames); its pages read zeros"
                        )
                    });
                    return Err("no number left for another copy");
                };
                self.handed += 1;
                self.by_shadow.insert(
                    key,
                    CopyNumber::try_from(n).expect("copy index is bounded by COPIES"),
                );
                // Every page the copy holds whole, not only the one asked
                // for: a structure is more than 64 KiB.
                // shortcut: a page of a title buffer inside this one that
                // has a copy of its own is given this copy too.
                let mut pages = Vec::new();
                let (first, len) = {
                    let (first, len) = shadow.span();
                    section.map_or((first, len), |(at, n)| (first + at, n))
                };
                let mut at = first.next_multiple_of(PAGE);
                while at + PAGE <= first + len && at / PAGE < u64::from(MEMORY_PAGES) - 1 {
                    if self.copy_number(at / PAGE) == 0 {
                        self.fill(
                            at / PAGE,
                            CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES"),
                            (at - first) as u32,
                        );
                        pages.push((at / PAGE) as u32);
                    }
                    at += PAGE;
                }
                self.copies[n] = Some(Numbered {
                    shadow: shadow.clone(),
                    id: self.handed,
                    used: AtomicU64::new(self.now),
                    pages,
                    section,
                });
                n
            }
        };
        let offset = shadow.offset_in(start).unwrap_or(0) - section.map_or(0, |s| s.0);
        if self.copy_number(page) == 0 {
            self.fill(
                page,
                CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES"),
                offset as u32,
            );
            if let Some(Some(c)) = self.copies.get_mut(n) {
                c.pages.push(page as u32);
            }
        }
        if let Some(Some(c)) = self.copies.get(n) {
            c_used(c, self.now);
        }
        Ok(())
    }

    /// Copy number for a directory page (0: no copy).
    fn copy_number(&self, page: u64) -> CopyNumber {
        self.copy_numbers[page as usize]
    }

    /// Fills directory entry `page` with a single aligned 64-bit write
    /// (`number` in the low dword, `offset` in the high dword). A single
    /// naturally aligned 64-bit store is atomic on x86-64, so shaders never
    /// observe a torn `(number, offset)` pair and no per-page fence is needed
    /// even when the directory resides in write-combined card memory.
    fn fill(&mut self, page: u64, n: CopyNumber, offset: u32) {
        let page = page as usize;
        let at = page * 2;
        self.copy_numbers[page] = n;
        let packed = u64::from(u32::from(n)) | (u64::from(offset) << 32);
        // SAFETY: `at = page * 2` is an even `u32` index inside the
        // 64 KiB-aligned directory mapping, so `entry` is 8-byte aligned and
        // in bounds.
        unsafe {
            let entry = self.directory.1.add(at).cast::<u64>();
            debug_assert_eq!(entry as usize % std::mem::align_of::<u64>(), 0);
            entry.write_volatile(packed);
        }
    }

    /// Empties directory entry `page` with a single aligned 64-bit write of
    /// zero. Because the aligned 64-bit store is atomic on x86-64, shaders
    /// never observe a torn `(number, offset)` pair.
    fn empty(&mut self, page: u64) {
        let page = page as usize;
        let at = page * 2;
        self.copy_numbers[page] = 0;
        // SAFETY: `at = page * 2` is an even `u32` index inside the
        // 64 KiB-aligned directory mapping, so `entry` is 8-byte aligned and
        // in bounds.
        unsafe {
            let entry = self.directory.1.add(at).cast::<u64>();
            debug_assert_eq!(entry as usize % std::mem::align_of::<u64>(), 0);
            entry.write_volatile(0);
        }
    }

    /// A free number (index into `copies`, whose entry is then None): a
    /// new one while there are, else one given back, else the one whose
    /// copy was named longest ago, if that was [`IDLE_FRAMES`] or more ago.
    fn number(&mut self) -> Option<usize> {
        if let Some(n) = self.free.pop() {
            return Some(usize::from(n));
        }
        if self.copies.len() < COPIES as usize {
            self.copies.push(None);
            return Some(self.copies.len() - 1);
        }
        let n = self
            .copies
            .iter()
            .enumerate()
            .filter_map(|(n, c)| c.as_ref().map(|c| (n, c)))
            .filter(|(_, c)| c.used.load(Ordering::Relaxed) + IDLE_FRAMES <= self.now)
            .min_by_key(|(_, c)| c.used.load(Ordering::Relaxed))
            .map(|(n, _)| n)?;
        self.give_back(n);
        self.free.pop().map(usize::from)
    }

    /// Takes number `n` (an index) from its copy: the directory pages that
    /// show it are emptied (a shader that reaches one notes a fault), the
    /// view heaps' slots show the next copy given the number when they are
    /// next brought up to date, and the copy is let go by its other holders
    /// in their time.
    fn give_back(&mut self, n: usize) {
        drop(self.take_back(n));
    }

    /// [`Memory::give_back`], with the copy that had the number.
    fn take_back(&mut self, n: usize) -> Option<Numbered> {
        let c = self.copies.get_mut(n).and_then(Option::take)?;
        let number = CopyNumber::try_from(n + 1).expect("copy number is bounded by COPIES");
        for &page in &c.pages {
            if self.copy_number(u64::from(page)) == number {
                self.empty(u64::from(page));
            }
        }
        self.by_shadow.remove(&c.key());
        self.free
            .push(CopyNumber::try_from(n).expect("copy index is bounded by COPIES"));
        GIVEN_BACK.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Some(c)
    }

    /// The pages shaders found empty since the last frame: each gets its
    /// copy now.
    fn take_faults(&mut self) {
        let mut pages = Vec::new();
        for i in 1..MEMORY_FAULTS as usize {
            // SAFETY: inside the faults' mapping; the GPU may be writing, a
            // number missed now is written again next frame.
            let at = unsafe { self.faults.1.add(i) };
            // SAFETY: as above.
            let page = unsafe { at.read_volatile() };
            if page != 0 {
                pages.push(page);
                // SAFETY: as above.
                unsafe { at.write_volatile(0) };
            }
        }
        if !pages.is_empty() {
            // Each is an access that read 0 or was dropped.
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 50 {
                tracing::warn!(
                    pages = pages.len(),
                    first = format_args!("{:#x}", u64::from(pages[0]) * PAGE),
                    "title memory by address: shaders touched pages that had no copy (those accesses read 0 or were dropped); the copies are made now"
                );
            }
        }
        for page in pages {
            let _ = self.map(u64::from(page) * PAGE);
        }
    }

    /// Whether `address` and its following 4 MiB cell are already mapped,
    /// refused this frame, or past the directory (so no write lock is needed).
    fn page_known(&self, address: u64, now: u64) -> bool {
        let page = address / PAGE;
        if page >= u64::from(MEMORY_PAGES) - 1 {
            return true;
        }
        let n = self.copy_number(page);
        if n != 0 {
            if let Some(Some(c)) = self.copies.get(usize::from(n) - 1) {
                c_used(c, now);
            }
            return true;
        }
        self.refused.contains(&page)
    }

    fn named_known(&self, address: u64, now: u64) -> bool {
        self.page_known(address, now) && self.page_known((address & !(CELL - 1)) + CELL, now)
    }

    /// What a dispatch names: the copy around `address` and the 4 MiB
    /// after it.
    fn name(&mut self, address: u64) {
        let _ = self.map(address);
        let _ = self.map((address & !(CELL - 1)) + CELL);
    }
}

/// Notes copy `c` named in frame `now`.
fn c_used(c: &Numbered, now: u64) {
    if c.used.load(Ordering::Relaxed) < now {
        c.used.fetch_max(now, Ordering::Relaxed);
    }
}

fn memory_read() -> std::sync::RwLockReadGuard<'static, Option<Memory>> {
    MEMORY.read().unwrap_or_else(|e| e.into_inner())
}

fn memory_write() -> std::sync::RwLockWriteGuard<'static, Option<Memory>> {
    MEMORY.write().unwrap_or_else(|e| e.into_inner())
}

/// Drops the per-heap run record when a title descriptor heap's `HostHeap`
/// is destroyed (`crate::descriptor::Heap::drop`). Rare enough that the
/// lock is fine even when `MEMORY` was never made.
pub(crate) fn forget_heap(host: &HostHeap) {
    let gone = memory_write()
        .as_mut()
        .and_then(|m| m.heaps.remove(&(std::ptr::from_ref(host) as usize)));
    drop(gone);
}

/// Copies numbered now, of them named in the last [`IDLE_FRAMES`] frames,
/// how many can be, and since the last call: numbers given back, pages
/// left without a copy for want of a number (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn numbered() -> (usize, usize, u32, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let (now, recent) = memory_read().as_ref().map_or((0, 0), |m| {
        let now = crate::frame::current();
        let live = m.copies.iter().flatten();
        (live.clone().count(), live.filter(|c| c.used.load(Relaxed) + IDLE_FRAMES > now).count())
    });
    (now, recent, COPIES, GIVEN_BACK.swap(0, Relaxed), NO_NUMBER.swap(0, Relaxed))
}

/// The report's line of title memory by address (diagnostics): the numbered copies and what
/// the lists of shaders that read it asked of the refreshes ([`WHOLE`]) since the last call.
#[cfg(feature = "diagnostics")]
pub(crate) fn report(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    if memory_read().is_none() {
        return;
    }
    let (copies, recent, cap, given_back, no_number) = numbered();
    let w: [u64; 5] = std::array::from_fn(|i| WHOLE[i].swap(0, Relaxed));
    let per = |v: u64| v as f64 / frames;
    let mb = |v: u64| v as f64 / frames / (1 << 20) as f64;
    tracing::debug!(
        "  title memory by address: numbered copies {copies} of {cap}, {recent} of them named in the last \
         {IDLE_FRAMES} frames; per frame {:.1} numbers given back, {:.1} pages left without a copy for want of a \
         number, {:.1} lists looked over the numbered copies and brought {:.0} copies up to date ({:.1} MB), left \
         out {:.0} named by none in the last {IDLE_FRAMES} frames ({:.1} MB)",
        per(given_back),
        per(no_number),
        per(w[W_LISTS]),
        per(w[W_REFRESHED]),
        mb(w[W_REFRESHED + 1]),
        per(w[W_IDLE]),
        mb(w[W_IDLE + 1]),
    );
}

fn finish_ready(m: &Memory, list: &HostList, base: u32, writes: bool, now: u64) -> Ready {
    const READ: usize = usize::MAX - 0x6d;
    let first_read = list.first_use(READ);
    let key = |kind: usize, value: u64| 3 << 62 | kind << 59 | (value as usize & ((1 << 59) - 1));
    let looks = [(0, 2, true), (1, 3, writes)];
    for (epoch, each, wanted) in looks {
        if !wanted || !list.first_use(key(epoch, m.handed)) {
            continue;
        }
        let count = |w: usize, bytes: u64| {
            WHOLE[w].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            WHOLE[w + 1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
        };
        if each == 2 {
            WHOLE[W_LISTS].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        for c in m.copies.iter().flatten() {
            if !list.first_use(key(each, c.id)) {
                continue;
            }
            let (start, len) = c.span();
            if c.used.load(Ordering::Relaxed) + IDLE_FRAMES <= now {
                if each == 2 {
                    count(W_IDLE, len);
                }
                continue;
            }
            if each == 2 {
                count(W_REFRESHED, len);
                c.shadow.refresh(list, start, len);
            } else if c.shadow.uploaded() {
                crate::bufobj::directory_declared();
            } else {
                c.shadow.gpu_writes(list, start, len);
            }
        }
    }
    if first_read {
        list.keep(&m.directory.0);
        list.keep(&m.faults.0);
    }
    Ready { directory: m.directory.2, faults: m.faults.2, base }
}

/// Before a draw whose shader reads title memory by address: what its
/// root arguments name gets its copies (`addresses`: its root views;
/// `constants`: its root constants, see the module), every numbered copy
/// has its view in `heap`'s run and is brought up to date when `list` is
/// submitted (and, with `writes`, copied back after). None if the host
/// cannot hold it; the draw is then dropped.
pub(crate) fn ready(
    list: &HostList,
    heap: &HostHeap,
    addresses: &[u64],
    constants: &[u32],
    writes: bool,
) -> Option<Ready> {
    let frame = crate::frame::current();
    let heap_key = std::ptr::from_ref(heap) as usize;
    // Shared-read fast path: avoids serializing concurrent recording threads
    // when the frame, heap run, and all named pages are already up to date.
    {
        let guard = memory_read();
        if let Some(m) = guard.as_ref()
            && m.frame == frame
            && let Some(run) = m.heaps.get(&heap_key)
            && run.handed == m.handed
        {
            let mut all_known = addresses.iter().all(|&a| m.named_known(a, frame));
            if all_known {
                for (i, &c) in constants.iter().enumerate() {
                    if let Some(&high) = constants.get(i + 1)
                        && (1..=0xFF).contains(&high)
                        && c >= 0x1_0000
                        && !m.named_known(u64::from(c) | u64::from(high) << 32, frame)
                    {
                        all_known = false;
                        break;
                    }
                    if c >= 0x0100_0000 && !m.named_known(u64::from(c) << 8, frame) {
                        all_known = false;
                        break;
                    }
                }
            }
            if all_known {
                return Some(finish_ready(m, list, run.base, writes, frame));
            }
        }
    }
    let mut guard = memory_write();
    if guard.is_none() {
        *guard = Memory::new();
    }
    let m = guard.as_mut()?;
    m.now = frame;
    if m.frame != frame {
        m.frame = frame;
        m.refused.clear();
        m.take_faults();
    }
    for &address in addresses {
        m.name(address);
    }
    for (i, &c) in constants.iter().enumerate() {
        if let Some(&high) = constants.get(i + 1)
            && (1..=0xFF).contains(&high)
            && c >= 0x1_0000
        {
            m.name(u64::from(c) | u64::from(high) << 32);
        }
        if c >= 0x0100_0000 {
            m.name(u64::from(c) << 8);
        }
    }
    if !m.heaps.contains_key(&heap_key) {
        // Held for the heap's life: not given back with a list's slots.
        let base = heap.dynamic(COPIES + 1)?;
        heap.null_raw_uav_at(base);
        m.heaps.insert(heap_key, HeapRun { base, shown: Vec::new(), handed: 0 });
    }
    let (handed, copies) = (m.handed, &m.copies);
    let run = m.heaps.get_mut(&heap_key)?;
    if run.handed != handed {
        run.shown.resize(copies.len(), 0);
        for (n, c) in copies.iter().enumerate() {
            let id = c.as_ref().map_or(0, |c| c.id);
            if run.shown[n] == id {
                continue;
            }
            match c {
                Some(c) => {
                    let (_, len) = c.span();
                    let at = c.section.map_or(0, |s| s.0);
                    heap.raw_uav_at(run.base + 1 + n as u32, &c.shadow.buffer, at, len);
                }
                None => heap.null_raw_uav_at(run.base + 1 + n as u32),
            }
            run.shown[n] = id;
        }
        run.handed = handed;
    }
    let base = run.base;
    let now = m.now;
    Some(finish_ready(m, list, base, writes, now))
}

#[cfg(test)]
mod rwlock_tests {
    use super::*;

    #[test]
    fn memory_rwlock_allows_concurrent_readers() {
        let g1 = memory_read();
        let ok = std::thread::spawn(|| MEMORY.try_read().is_ok()).join().unwrap();
        drop(g1);
        assert!(ok, "MEMORY RwLock must allow concurrent shared readers");
    }

    #[test]
    fn atomic_used_updates_monotonically() {
        let used = &AtomicU64::new(5);
        // Simulate concurrent frame bumps from multiple recording threads.
        std::thread::scope(|s| {
            for frame in [3u64, 10, 7, 12, 9, 12, 11] {
                s.spawn(move || {
                    if used.load(Ordering::Relaxed) < frame {
                        used.fetch_max(frame, Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(used.load(Ordering::Relaxed), 12);
    }
}
