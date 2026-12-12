//! Native file-section backing and explicit CPU publication for guest buffers.
//! A raw mapping has no complete-write contract. Only an explicitly owned
//! writer can authorize skipping uploads or directly using RAM through a fence.
use std::collections::BTreeMap;
use std::ops::Range;
use std::os::windows::io::{AsHandle, BorrowedHandle, OwnedHandle};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use windows::Win32::Foundation::HANDLE;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

type Resolve = fn(usize, usize) -> Option<Span>;
static RESOLVE: OnceLock<Resolve> = OnceLock::new();
type Unique = fn(usize, usize) -> Option<Writer>;
static UNIQUE: OnceLock<Unique> = OnceLock::new();
static PRIVATE: OnceLock<(Resolve, Unique)> = OnceLock::new();
pub fn install_private_resolver(f: Resolve, u: Unique) {
    PRIVATE.get_or_init(|| (f, u));
}
static AUTO: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
pub fn has_automatic_writers() -> bool {
    AUTO.load(std::sync::atomic::Ordering::Acquire) != 0
}
pub fn install_resolver(f: Resolve, u: Unique) {
    RESOLVE.get_or_init(|| f);
    UNIQUE.get_or_init(|| u);
}
pub(crate) fn buffer_writer(at: usize, len: usize) -> Option<Writer> {
    PRIVATE
        .get()
        .and_then(|p| p.1(at, len))
        .or_else(|| UNIQUE.get().and_then(|f| f(at, len)))
}
pub fn lookup(at: usize, len: usize) -> Option<Span> {
    at.checked_add(len)?;
    if len == 0 {
        return None;
    }
    PRIVATE
        .get()
        .and_then(|p| p.0(at, len))
        .or_else(|| RESOLVE.get().and_then(|f| f(at, len)))
}
fn intersects(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start < b.end && b.start < a.end
}
fn contains(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.start <= b.start && a.end >= b.end
}

/// One Windows section object, independent of changes to guest virtual views.
enum Storage {
    Section(OwnedHandle),
    Private(usize),
}
pub struct Backing {
    storage: Storage,
    bytes: usize,
    imports: Mutex<BTreeMap<usize, ID3D12Resource>>,
    state: Mutex<State>,
    changed: Condvar,
    may_have_aliases: std::sync::atomic::AtomicBool,
    detached: std::sync::atomic::AtomicBool,
}
#[derive(Default)]
struct State {
    next: u64,
    owners: BTreeMap<u64, Range<usize>>,
    automatic: Vec<u64>,
    uses: BTreeMap<u64, Use>,
    subscribers: BTreeMap<u64, Journal>,
}
#[derive(Clone, Copy, PartialEq)]
enum Access {
    Read,
    GpuWrite,
    CpuCopy,
    TitleWriteLock,
}
impl Access {
    fn writes(self) -> bool {
        self != Self::Read
    }
    fn cpu_writer(self) -> bool {
        matches!(self, Self::CpuCopy | Self::TitleWriteLock)
    }
}

struct Use {
    range: Range<usize>,
    access: Access,
    fence: Option<(ID3D12Fence, u64)>,
}
impl State {
    fn id(&mut self) -> u64 {
        self.next = self.next.checked_add(1).unwrap();
        self.next
    }
    fn owner(&self, r: &Range<usize>) -> Option<u64> {
        self.owners
            .iter()
            .find(|(_, owner)| contains(owner, r))
            .map(|(&id, _)| id)
    }
    fn reap(&mut self) {
        let mut completed = Vec::new();
        self.uses.retain(|_, u| {
            let done = u
                .fence
                .as_ref()
                .is_some_and(|(f, v)| unsafe { f.GetCompletedValue() } >= *v);
            if done && u.access.writes() {
                completed.push(u.range.clone());
            }
            !done
        });
        for r in completed {
            self.publish(r);
        }
    }
    fn publish(&mut self, range: Range<usize>) {
        for j in self.subscribers.values_mut() {
            let a = j.range.start.max(range.start);
            let b = j.range.end.min(range.end);
            if a < b {
                j.add(a, b);
            }
        }
    }
}
impl Backing {
    /// # Safety
    /// The handle identifies a live, fully committed writable pagefile section
    /// of at least `bytes` bytes; the allocation granularity is 64 KiB.
    pub unsafe fn from_handle(handle: *mut std::ffi::c_void, bytes: usize) -> Option<Arc<Self>> {
        if handle.is_null() || bytes == 0 || bytes % 65536 != 0 {
            return None;
        }
        // SAFETY: caller retains the live borrowed handle across duplication.
        let handle = unsafe { BorrowedHandle::borrow_raw(handle) }
            .try_clone_to_owned()
            .ok()?;
        Some(Self::new(Storage::Section(handle), bytes))
    }
    /// # Safety
    /// address begins a dedicated committed VirtualAlloc region. Its owner
    /// calls detach and releases every native reference before decommit/free.
    pub unsafe fn from_private(address: usize, bytes: usize) -> Option<Arc<Self>> {
        if address == 0
            || address % 65536 != 0
            || bytes == 0
            || bytes % 65536 != 0
            || address.checked_add(bytes).is_none()
        {
            return None;
        }
        Some(Self::new(Storage::Private(address), bytes))
    }
    fn new(storage: Storage, bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            storage,
            bytes,
            imports: Mutex::default(),
            state: Mutex::default(),
            changed: Condvar::new(),
            may_have_aliases: Default::default(),
            detached: Default::default(),
        })
    }
    fn detached(&self) -> bool {
        self.detached.load(std::sync::atomic::Ordering::Acquire)
    }
    pub fn detach(&self) {
        let mut s = self.state.lock().unwrap();
        self.detached
            .store(true, std::sync::atomic::Ordering::Release);
        AUTO.fetch_sub(s.automatic.len(), std::sync::atomic::Ordering::AcqRel);
        s.automatic.clear();
        s.owners.clear();
        // A title lock is a borrowed pointer, not a CPU operation executing
        // inside the runtime. Freeing the allocation invalidates that pointer
        // even when this thread is the one that opened it. A short Writer::write
        // and every DMA/snapshot still have to finish before releasing the VA.
        s.uses.retain(|_, u| u.access != Access::TitleWriteLock);
        self.changed.notify_all();
        drop(self.wait(s, &(0..self.bytes), false));
        self.imports.lock().unwrap().clear();
    }
    pub fn reused_page(&self) {
        self.may_have_aliases
            .store(true, std::sync::atomic::Ordering::Release);
    }
    pub fn span(self: &Arc<Self>, at: usize, offset: usize, len: usize) -> Option<Span> {
        if len == 0 || offset.checked_add(len)? > self.bytes || at.checked_add(len).is_none() {
            return None;
        }
        Some(Span {
            backing: self.clone(),
            at,
            offset: offset as u64,
            len,
        })
    }
    fn imported(&self, device: &ID3D12Device) -> Option<ID3D12Resource> {
        let mut cache = self.imports.lock().unwrap();
        // vkd3d-proton cannot import a section, yet hands back a heap of its own.
        if self.detached() || crate::host::on_wine() {
            return None;
        }
        let key = device.as_raw() as usize;
        if let Some(buffer) = cache.get(&key) {
            return Some(buffer.clone());
        }
        // SAFETY: the owning section handle remains live, sizes are checked,
        // and the placed resource explicitly retains its originating heap.
        let source = match &self.storage {
            Storage::Section(handle) => memmap::d3d12::HostMemory::FileMapping(handle.as_handle()),
            Storage::Private(address) => memmap::d3d12::HostMemory::Committed(*address as *const _),
        };
        let resource = unsafe { memmap::d3d12::import_host_buffer(device, source, self.bytes as u64) }.ok()?;
        cache.insert(key, resource.clone());
        Some(resource)
    }
    pub fn remapping(&self, offset: usize, len: usize) {
        let r = offset..offset + len;
        let mut s = self.state.lock().unwrap();
        let revoked: Vec<_> = s
            .automatic
            .iter()
            .filter(|id| s.owners.get(id).is_some_and(|owner| intersects(owner, &r)))
            .copied()
            .collect();
        for id in revoked {
            s.owners.remove(&id);
            s.automatic.retain(|i| *i != id);
            AUTO.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
        }
        // Physical storage survives remaps in a retained native Span. Do
        // not expose new aliases while DMA can still access these bytes.
        drop(self.wait(s, &r, true));
    }
    fn wait<'a>(
        &'a self,
        mut state: std::sync::MutexGuard<'a, State>,
        r: &Range<usize>,
        gpu_only: bool,
    ) -> std::sync::MutexGuard<'a, State> {
        loop {
            state.reap();
            let Some(u) = state
                .uses
                .values()
                .find(|u| (!gpu_only || !u.access.cpu_writer()) && intersects(&u.range, r))
            else {
                return state;
            };
            if let Some((fence, value)) = u.fence.clone() {
                drop(state);
                // SAFETY: a null event blocks directly on the actual queue fence.
                // Fall back to polling if event registration is out of memory.
                if unsafe { fence.SetEventOnCompletion(value, HANDLE::default()) }.is_err() {
                    while unsafe { fence.GetCompletedValue() } < value {
                        std::thread::yield_now();
                    }
                }
                state = self.state.lock().unwrap();
            } else {
                state = self.changed.wait(state).unwrap();
            }
        }
    }
}

#[derive(Clone)]
pub struct Span {
    backing: Arc<Backing>,
    at: usize,
    pub offset: u64,
    pub len: usize,
}
impl Span {
    /// Includes alias history: an alias that was later removed could already
    /// have written unobserved bytes. Reuse conservatively loses the proof.
    pub fn unique(&self, at: usize, len: usize) -> bool {
        self.is_current(at, len)
            && !self
                .backing
                .may_have_aliases
                .load(std::sync::atomic::Ordering::Acquire)
    }
    fn range(&self, start: usize, end: usize) -> Option<Range<usize>> {
        (start < end && end <= self.len)
            .then(|| self.offset as usize + start..self.offset as usize + end)
    }
    pub fn is_current(&self, at: usize, len: usize) -> bool {
        !self.backing.detached()
            && at == self.at
            && len == self.len
            && lookup(at, len)
                .is_some_and(|s| s.offset == self.offset && Arc::ptr_eq(&self.backing, &s.backing))
    }
    /// Probe the actual driver import without handing out an unleased native resource.
    pub fn importable(&self, device: &ID3D12Device) -> bool {
        self.backing.imported(device).is_some()
    }
    pub(crate) fn gpu(&self, device: &ID3D12Device) -> Option<ID3D12Resource> {
        self.backing.imported(device)
    }
    pub fn managed(&self, from: usize, to: usize) -> bool {
        self.range(from, to)
            .is_some_and(|r| self.backing.state.lock().unwrap().owner(&r).is_some())
    }
    pub fn subscribe(&self) -> WriteSubscription {
        let journal = Journal {
            range: self.range(0, self.len).unwrap(),
            owner: None,
            dirty: BTreeMap::new(),
        };
        let mut state = self.backing.state.lock().unwrap();
        let id = state.id();
        state.subscribers.insert(id, journal);
        WriteSubscription {
            span: self.clone(),
            id,
        }
    }
    fn lease(&self, from: usize, to: usize, write: bool) -> Option<Lease> {
        let range = self.range(from, to)?;
        let mut state = self.backing.state.lock().unwrap();
        state.owner(&range)?;
        state.reap();
        if state
            .uses
            .values()
            .any(|u| intersects(&range, &u.range) && (write || u.access.writes()))
        {
            return None;
        }
        let id = state.id();
        state.uses.insert(
            id,
            Use {
                range,
                access: if write {
                    Access::GpuWrite
                } else {
                    Access::Read
                },
                fence: None,
            },
        );
        Some(Lease {
            backing: self.backing.clone(),
            id,
        })
    }
    /// Pin a stable CPU snapshot against managed writes and queued DMA. A
    /// caller holding an open title write lock may submit on the same thread;
    /// return None then instead of waiting for that same thread to unlock.
    pub fn snapshot_read(&self, from: usize, to: usize) -> Option<Lease> {
        let range = self.range(from, to)?;
        let mut state = self.backing.state.lock().unwrap();
        loop {
            state.reap();
            if self.backing.detached() {
                return None;
            }
            // An open guest lock may overlap only part of the request. A GPU
            // writer elsewhere in it must complete before even a legacy
            // snapshot of that open buffer can read the bytes.
            let pending = state.uses.values().find(|u| {
                matches!(u.access, Access::GpuWrite | Access::CpuCopy)
                    && intersects(&u.range, &range)
            });
            let Some(w) = pending else {
                if state
                    .uses
                    .values()
                    .any(|u| u.access == Access::TitleWriteLock && intersects(&u.range, &range))
                {
                    return None;
                }
                break;
            };
            if let Some((f, v)) = w.fence.clone() {
                drop(state);
                if unsafe { f.SetEventOnCompletion(v, HANDLE::default()) }.is_err() {
                    while unsafe { f.GetCompletedValue() } < v {
                        std::thread::yield_now();
                    }
                }
                state = self.backing.state.lock().unwrap();
            } else {
                state = self.backing.changed.wait(state).unwrap();
            }
        }
        let id = state.id();
        state.uses.insert(
            id,
            Use {
                range,
                access: Access::Read,
                fence: None,
            },
        );
        Some(Lease {
            backing: self.backing.clone(),
            id,
        })
    }
    pub fn lease_read(&self, from: usize, to: usize) -> Option<Lease> {
        self.lease(from, to, false)
    }
    pub fn lease_write(&self, from: usize, to: usize) -> Option<Lease> {
        self.lease(from, to, true)
    }
}
pub struct Lease {
    backing: Arc<Backing>,
    id: u64,
}
pub(crate) static DIRECT_DOWNLOAD_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
impl Lease {
    pub fn submitted(mut self, fence: &ID3D12Fence, value: u64) {
        let mut state = self.backing.state.lock().unwrap();
        let u = state.uses.get_mut(&self.id).unwrap();
        u.fence = Some((fence.clone(), value));
        if u.access == Access::GpuWrite {
            DIRECT_DOWNLOAD_BYTES.fetch_add(u.range.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.id = 0;
        self.backing.changed.notify_all();
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if self.id != 0 {
            self.backing.state.lock().unwrap().uses.remove(&self.id);
            self.backing.changed.notify_all();
        }
    }
}

struct Journal {
    range: Range<usize>,
    owner: Option<u64>,
    dirty: BTreeMap<usize, usize>,
}
impl Journal {
    fn add(&mut self, mut start: usize, mut end: usize) {
        while let Some((&a, &b)) = self.dirty.range(..=end).next_back() {
            if b < start {
                break;
            }
            start = start.min(a);
            end = end.max(b);
            self.dirty.remove(&a);
        }
        self.dirty.insert(start, end);
    }
}
pub struct WriteSubscription {
    span: Span,
    id: u64,
}
impl WriteSubscription {
    /// Half-open input and output byte intervals are relative to the Span.
    /// None means full refresh required. Each subscriber drains independently.
    pub fn take(&self, from: usize, to: usize) -> Option<Vec<(usize, usize)>> {
        let range = self.span.range(from, to)?;
        let mut state = self.span.backing.state.lock().unwrap();
        state.reap();
        let owner = state.owner(&self.span.range(0, self.span.len)?)?;
        if state
            .uses
            .values()
            .any(|u| u.access.writes() && intersects(&u.range, &range))
        {
            return None;
        }
        let j = state.subscribers.get_mut(&self.id)?;
        if j.owner != Some(owner) {
            j.owner = Some(owner);
            j.dirty.clear();
            let r = j.range.clone();
            j.add(r.start, r.end);
        }
        let touched: Vec<_> = j
            .dirty
            .range(..range.end)
            .filter(|(_, b)| **b > range.start)
            .map(|(&a, &b)| (a, b))
            .collect();
        let mut result = Vec::with_capacity(touched.len());
        for (a, b) in touched {
            j.dirty.remove(&a);
            let start = a.max(range.start);
            let end = b.min(range.end);
            if a < start {
                j.dirty.insert(a, start);
            }
            if b > end {
                j.dirty.insert(end, b);
            }
            result.push((start - j.range.start, end - j.range.start));
        }
        Some(result)
    }
}
impl Drop for WriteSubscription {
    fn drop(&mut self) {
        self.span.backing.state.lock().unwrap().subscribers.remove(&self.id);
    }
}
pub struct Writer {
    span: Span,
    id: u64,
}
/// Claim a complete producer contract over a physical interval.
/// # Safety
/// All stores through every alias must acquire a writer guard before touching
/// RAM, including kernel writes. CPU reads of GPU outputs require guest fences.
/// Release this registration before exposing uncoordinated raw access.
pub unsafe fn writer(at: usize, len: usize) -> Option<Writer> {
    let span = lookup(at, len)?;
    writer_for(span, false)
}
/// # Safety
/// Called only under the mapper lock for a verified single-view buffer whose
/// producer brackets every write. New aliases must revoke before installation.
pub unsafe fn automatic_writer(span: Span) -> Option<Writer> {
    writer_for(span, true)
}
fn writer_for(span: Span, automatic: bool) -> Option<Writer> {
    let range = span.range(0, span.len)?;
    let mut state = span.backing.state.lock().unwrap();
    if span.backing.detached() {
        return None;
    }
    if state.owners.values().any(|v| intersects(&range, v)) {
        return None;
    }
    let id = state.id();
    state.owners.insert(id, range);
    if automatic {
        state.automatic.push(id);
        AUTO.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
    }
    drop(state);
    Some(Writer { span, id })
}
impl Writer {
    pub(crate) fn begin(&self, offset: usize, len: usize, gpu_only: bool) -> Option<CpuWrite> {
        let range = self.span.range(offset, offset.checked_add(len)?)?;
        let backing = &self.span.backing;
        let mut state = backing.wait(backing.state.lock().unwrap(), &range, gpu_only);
        if state.owner(&range) != Some(self.id) {
            return None;
        }
        let id = state.id();
        state.uses.insert(
            id,
            Use {
                range: range.clone(),
                access: if gpu_only {
                    Access::TitleWriteLock
                } else {
                    Access::CpuCopy
                },
                fence: None,
            },
        );
        Some(CpuWrite {
            backing: backing.clone(),
            id,
            range,
        })
    }
    pub fn write(&self, offset: usize, bytes: &[u8]) -> bool {
        if bytes.is_empty() {
            return offset <= self.span.len;
        }
        let Some(_guard) = self.begin(offset, bytes.len(), false) else {
            return false;
        };
        let Some(_mapping) =
            crate::watch::title_memory_reading_now(self.span.at + offset, bytes.len())
        else {
            return false;
        };
        if !self.span.is_current(self.span.at, self.span.len) {
            return false;
        }
        // SAFETY: guard covers the complete CPU write and excludes native DMA,
        // mapping changes and other reported writers on overlapping bytes.
        unsafe {
            std::ptr::copy(
                bytes.as_ptr(),
                (self.span.at + offset) as *mut u8,
                bytes.len(),
            );
        }
        true
    }
}
impl Drop for Writer {
    fn drop(&mut self) {
        let b = &self.span.backing;
        let mut s = b.state.lock().unwrap();
        if let Some(r) = s.owners.remove(&self.id) {
            let automatic = s.automatic.contains(&self.id);
            s.automatic.retain(|i| *i != self.id);
            drop(b.wait(s, &r, true));
            // A new physical alias must still wait on those native leases
            // while this retiring writer drains the end of its contract.
            if automatic {
                AUTO.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            }
        }
    }
}
pub(crate) struct CpuWrite {
    backing: Arc<Backing>,
    id: u64,
    range: Range<usize>,
}
impl Drop for CpuWrite {
    fn drop(&mut self) {
        let mut s = self.backing.state.lock().unwrap();
        if s.uses.remove(&self.id).is_some() {
            s.publish(self.range.clone());
        }
        self.backing.changed.notify_all();
    }
}
/// Report only after the bytes are visible. This cannot establish a complete
/// producer contract, and does not replace taking a guard before a DMA race.
pub fn report_write(at: usize, len: usize) {
    if let Some(s) = lookup(at, len) {
        s.backing
            .state
            .lock()
            .unwrap()
            .publish(s.range(0, len).unwrap());
    }
}
