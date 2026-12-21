//! The title's write-combined heap: a buffer there is final from the end
//! of a write of the title's to the next one. The mechanism is
//! `crate::finals` (class [`Class::WcHeap`]); this module holds what the
//! title's calls say.
//!
//! **What the title says.** A buffer
//! lies in the heap when its creator's cpu_kind (mem_flags & 3) is 0 or 1
//! and `gbuf_create_resource` (0x14006DC20) allocated its memory
//! (`xmem_alloc_gpu_memory` 0x142474690 -> `xmem_alloc_from_wc_heap`;
//! mem_flags bit 2 says so). Every CPU write to such a buffer the analysis
//! found is inside a window that ends at `tex_unlock` (0x144E8ABE0): a
//! `gbuf_ring_lock_write` (0x145121550) or a `tex_lock` (0x145121690)
//! window, or the initial-data copy inside `gbuf_create_resource`. The
//! unlock carries the whole locked range (the lock's pointer and size, the
//! whole buffer); its written range is never set. A buffer's memory goes
//! back to the heap through `gbuf_release_parts` (0x144FAFE10), which names
//! it.
//!
//! **What is done with it.** The front end detours those functions
//! (`loader::game::hooks`, per build). A write lock opened over the heap
//! ends what is final there and is noted open ([`locked`]); its unlock
//! ([`unlocking`]) makes the locked part of the buffer final with a new
//! generation, if the lock was seen open, it was a write lock (mode 2)
//! and this was its last opener. A creation with initial data makes the
//! buffer final ([`created`]); one without, and a release ([`released`]),
//! end what is final there. Only
//! ranges in the heap's reservation (`crate::regions::in_wc_heap`) are
//! touched; ranges that never had an event are as before.
//!
//! Diagnostics builds count the events and classify the heap's refreshes
//! in the frame lines ([`report`]).
//!
//! **Buffers the GPU writes** (with the hooks above). A buffer
//! `gbuf_create_resource` allocates in the heap with the unordered-access
//! bind (0x80) or a copy-destination bind (0x104, 0x108), that is not a
//! readback ring (bit 2 of the GPU's kind, `(mem_flags >> 3) & 2`) and not
//! a ring member (made inside `gbuf_ring_fill` 0x1424959D0, through which
//! every buffer ring makes its members, whatever their bind), is the GPU's
//! from its creation to its release, as the alias pool is
//! (`crate::regions::take`): its host copy is a buffer in the card's memory
//! that nothing refreshes, snapshots, compares or writes back. So are the
//! members with that bind of the rings made inside three functions
//! ([`taken_rings_making`]):
//! the shallow-water simulation's two rings (`sub_145D158A0`), which no CPU
//! code writes or locks after their creation; the ray-tracing scene
//! objects' instance rings (`gbuf_rtobj_create_instance_rings_q`); and the
//! rings of `gbuf_ring_create_rw_uav3_q`, ring 14AB1A5A8+0x10 and the
//! per-view record writer's ring. The CPU writes the last three under the
//! ring lock and unlocks before the work that reads them is recorded,
//! shaders rewrite them in place and later shaders read them, and no CPU
//! code reads them. The members of the rings made inside
//! [`object_rings_making`]'s functions (the rec64 ring,
//! `gbuf_rec64_ring_create`: bind 0x108, written whole by the CPU under the
//! ring lock, only read by the GPU) are buffer objects of `crate::bufobj`'s
//! class, their copy-destination bind notwithstanding. Every other ring
//! member is not taken. A buffer is taken
//! where the layer registers its resource, inside the title's creation
//! ([`creating`] at its entry, [`taking`] from `crate::shadow::register`),
//! so no copy or view of it is made before. Its initial data, and the whole
//! buffer at the close of each write lock on it ([`unlocking`]), go up from
//! title memory to the copy ahead of the next submission
//! (`crate::shadow::owned_sends`). Its release ([`released`]) gives the
//! range back and lets the copy go.
//!
//! The registry of the heap's buffers (bind, initial data, write locks,
//! ring membership, creation chain: [`registry`]) is kept in diagnostics
//! builds.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use crate::finals::{Class, Ended};

/// What the title's creation of a buffer under way on this thread says
/// ([`creating`]), and what was taken inside it.
#[derive(Clone, Copy)]
struct Creating {
    bind: u16,
    mem_flags: u16,
    /// The creation allocates the memory (from the heap for cpu_kind 0/1).
    allocates: bool,
    initial_data: bool,
    /// Inside `gbuf_ring_fill`: a ring member.
    ring: bool,
    /// Inside the creation of rings whose members are taken
    /// ([`taken_rings_making`]).
    taken_ring: bool,
    /// Inside the creation of rings whose members are buffer objects
    /// ([`object_rings_making`]).
    object_ring: bool,
    /// The resource the layer registered inside it: (start, bytes), and
    /// whether it was taken.
    registered: Option<(usize, usize, bool)>,
    /// Taken as a readback object (`crate::copyback::readbacks`).
    readback: bool,
    /// The class's rule for it (`crate::bufobj`), once its memory is
    /// known (the heap, or why it is left out).
    decided: Option<Result<crate::bufobj::Heap, crate::bufobj::Out>>,
}

thread_local! {
    static CREATING: Cell<Option<Creating>> = const { Cell::new(None) };
    /// The buffer object of `crate::bufobj` the layer registered inside the
    /// creation under way on this thread.
    static OBJECT: std::cell::RefCell<Option<std::sync::Arc<crate::bufobj::Object>>> =
        const { std::cell::RefCell::new(None) };
    /// `gbuf_ring_fill` calls open on this thread.
    static RING_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Calls open on this thread of the functions that make the rings whose
    /// members are taken.
    static TAKEN_RING_DEPTH: Cell<u32> = const { Cell::new(0) };
    /// Calls open on this thread of the functions that make the rings whose
    /// members are buffer objects.
    static OBJECT_RING_DEPTH: Cell<u32> = const { Cell::new(0) };
}

/// `gbuf_ring_fill` begins (`entering`) or ends on this thread: the buffers
/// made between are ring members.
pub fn ring_filling(entering: bool) {
    RING_DEPTH.with(|d| d.set(if entering { d.get() + 1 } else { d.get().saturating_sub(1) }));
}

/// A function that makes rings whose members are taken (the shallow-water
/// rings, the ray-tracing instance rings, the rings of
/// `gbuf_ring_create_rw_uav3_q`) begins (`entering`) or ends on
/// this thread: the ring members with a GPU-write bind made between are
/// taken as the GPU's.
pub fn taken_rings_making(entering: bool) {
    TAKEN_RING_DEPTH.with(|d| d.set(if entering { d.get() + 1 } else { d.get().saturating_sub(1) }));
}

/// A function that makes rings whose members are buffer objects of
/// `crate::bufobj`'s class despite their copy-destination bind (the rec64
/// ring) begins (`entering`) or ends on this thread: the ring members made
/// between are in the class if its other rules hold. The title's code
/// gives no member of such a ring to a copy or an unordered view; were one
/// to write it, the object leaves the class as any other does
/// (`crate::bufobj::Leave`).
pub fn object_rings_making(entering: bool) {
    OBJECT_RING_DEPTH.with(|d| d.set(if entering { d.get() + 1 } else { d.get().saturating_sub(1) }));
}

/// The bind flags the take is for: unordered access, or a copy destination.
fn take_bind(bind: u16) -> bool {
    bind & 0x80 != 0 || bind == 0x104 || bind == 0x108
}

/// The bind the class's rule (`crate::bufobj::decide`) is asked with for
/// the creation `c`: a member of a ring made inside
/// [`object_rings_making`]'s functions is asked without its
/// copy-destination bit (0x100), which no GPU write of the title's uses on
/// it.
fn class_bind(c: &Creating) -> u16 {
    if c.object_ring && c.bind & 0x80 == 0 { c.bind & !0x100 } else { c.bind }
}

/// `gbuf_create_resource` is about to run for a buffer with these bind
/// flags and mem_flags; `allocates`: its init has no memory, so it
/// allocates; `initial_data`: it copies initial data in.
pub fn creating(bind: u16, mem_flags: u16, allocates: bool, initial_data: bool) {
    let ring = RING_DEPTH.with(Cell::get) > 0;
    let taken_ring = ring && TAKEN_RING_DEPTH.with(Cell::get) > 0;
    let object_ring = ring && OBJECT_RING_DEPTH.with(Cell::get) > 0;
    CREATING.with(|c| {
        c.set(Some(Creating {
            bind,
            mem_flags,
            allocates,
            initial_data,
            ring,
            taken_ring,
            object_ring,
            registered: None,
            readback: false,
            decided: None,
        }))
    });
    OBJECT.with(|o| o.borrow_mut().take());
}

/// Why a candidate of the creation under way is not taken (diagnostics).
#[derive(Clone, Copy)]
#[repr(u8)]
enum Left {
    /// A ring member of a ring whose members are not taken.
    Ring,
    /// A readback ring.
    Readback,
    /// Its range is the GPU's in part already.
    Overlap,
}


/// The layer registers a buffer resource over `[start, start + len)`
/// (`crate::shadow::register`): if it is the buffer the title is creating
/// on this thread and the take's rule holds, the range is the GPU's from
/// now on (taken, with whether it has initial data); else, with the
/// class's rule of `crate::bufobj` holding, it is that object's
/// registration.
pub(crate) fn registering(start: usize, len: usize) -> crate::shadow::Registered {
    use crate::shadow::Registered;
    let Some(mut c) = CREATING.with(Cell::get) else { return Registered::Mirrored };
    if c.registered.is_some() {
        return Registered::Mirrored;
    }
    // A readback object (`crate::copyback::readbacks`), in either heap: the
    // readback mark and a GPU-write bind, memory the creation allocated.
    // The GPU's from now on; title memory gets what the lists declare
    // written, copied back behind their submissions. Its title bytes go up
    // once when its copy is made.
    if c.allocates
        && c.bind & 0x80 != 0
        && (c.mem_flags >> 3) & 2 != 0
        && c.mem_flags & 0x1F80 != 0x980
        && len > 0
    {
        let coherent = crate::regions::in_coherent(start, len);
        if (coherent || crate::regions::in_wc_heap(start, len)) && crate::regions::take(start, len) {
            c.registered = Some((start, len, true));
            c.readback = true;
            c.decided = Some(Err(crate::bufobj::Out::ReadbackObject));
            CREATING.with(|cell| cell.set(Some(c)));
            crate::copyback::readbacks::created(start, len, coherent);
            return Registered::Taken(true);
        }
    }
    let candidate = c.allocates
        && take_bind(class_bind(&c))
        && c.mem_flags & 3 <= 1
        && c.mem_flags & 0x1F80 != 0x980
        && crate::regions::in_wc_heap(start, len);
    let left = if !candidate {
        None
    } else if c.ring && !c.taken_ring {
        Some(Left::Ring)
    } else if (c.mem_flags >> 3) & 2 != 0 {
        Some(Left::Readback)
    } else if !crate::regions::take(start, len) {
        Some(Left::Overlap)
    } else {
        None
    };
    let taken = candidate && left.is_none();
    c.registered = Some((start, len, taken));
    // A buffer object of `crate::bufobj` (the API's creation is its
    // registration). A taken buffer is left out of that class for its
    // GPU-write bind.
    let object = if taken {
        c.decided = Some(Err(crate::bufobj::Out::GpuWrite));
        None
    } else if c.allocates && len > 0 && c.mem_flags & 0x1F80 != 0x980 {
        let decided = crate::bufobj::decide(class_bind(&c), c.mem_flags, start, len);
        c.decided = Some(decided);
        decided.ok().map(|heap| crate::bufobj::Object::new(start, len, c.bind, c.mem_flags, heap, true, false))
    } else {
        None
    };
    CREATING.with(|cell| cell.set(Some(c)));
    let _ = left;
    if let Some(object) = object {
        OBJECT.with(|o| *o.borrow_mut() = Some(object.clone()));
        return Registered::Uploaded(object);
    }
    if taken { Registered::Taken(c.initial_data) } else { Registered::Mirrored }
}

/// At the return of a creation that allocated `resource`'s memory: the
/// object of `crate::bufobj`'s class, if the creation made one,
/// goes into its registry at the start its registration gave (registered
/// now, with count x stride, if no resource of the API was), and objects
/// still registered over its memory whose release was not seen are let
/// go. Whether it is of the class and at the buffer's memory.
fn object_created(resource: &Resource) -> bool {
    let Some(mut c) = CREATING.with(Cell::get) else { return false };
    let object = match OBJECT.with(|o| o.borrow_mut().take()) {
        Some(object) => {
            if object.start != resource.memory {
                object.relinquish();
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        registered = format_args!("{:#x}", object.start),
                        memory = format_args!("{:#x}", resource.memory),
                        "buffer objects: the resource registered inside a creation is not at the buffer's memory (said once)"
                    );
                });
            }
            Some(object)
        }
        None if c.registered.is_none() && resource.memory != 0 && resource.len > 0 && !resource.texture() => {
            let decided = crate::bufobj::decide(class_bind(&c), c.mem_flags, resource.memory, resource.len);
            c.decided = Some(decided);
            CREATING.with(|cell| cell.set(Some(c)));
            decided.ok().map(|heap| {
                let object =
                    crate::bufobj::Object::new(resource.memory, resource.len, c.bind, c.mem_flags, heap, false, false);
                crate::shadow::register_object(object.clone());
                object
            })
        }
        None => None,
    };
    let stale = match &object {
        Some(object) => crate::bufobj::created(object),
        None => crate::bufobj::allocated_over(resource.memory, resource.len),
    };
    for gone in stale {
        crate::shadow::let_go_object(&gone);
    }
    object.is_some_and(|o| o.start == resource.memory)
}

/// `gbuf_create_resource` returned (`ok`: it succeeded) on this thread: a
/// take inside a creation that failed is given back.
pub fn create_ended(ok: bool) {
    // An object registered inside a creation that failed: its resource's
    // release takes its entry out.
    OBJECT.with(|o| o.borrow_mut().take());
    let Some(c) = CREATING.with(Cell::take) else { return };
    if ok && let Some(Err(why)) = c.decided {
        crate::bufobj::left_out(why);
    }
    if let Some((start, len, true)) = c.registered {
        if c.readback {
            // Counted as readback objects, not as taken buffers.
            if !ok {
                crate::copyback::readbacks::released(start);
                crate::regions::untake(start);
                crate::shadow::let_go_taken(start as u64);
            }
            let _ = len;
        } else if ok {
            let _ = len;
        } else {
            crate::regions::untake(start);
            crate::shadow::let_go_taken(start as u64);
        }
    } else if ok && c.registered.is_none() && c.allocates && take_bind(class_bind(&c)) && c.mem_flags & 3 <= 1 {
        // A candidate the layer registered no resource for.
    }
}

/// `gbuf_create_resource` returned true for `resource` without allocating:
/// its memory is the caller's (the init's memory field). With the memory
/// starting in one of the two heaps, it is a candidate of `crate::bufobj`'s
/// class by the same rule as one that allocated
/// ([`crate::bufobj::decide`]: no GPU-write bind, no readback mark, all of it
/// in one heap), and two more: no resource of the API was registered
/// inside the creation (it stays a mirrored buffer, as before), and no
/// registered buffer or object holds a byte of it (an alias over a live
/// owner, whose events say when the bytes change; nothing is let go). In
/// the class it is registered at the return with count x stride, and its
/// release is seen at `gbuf_release` ([`buffer_releasing`]).
pub fn created_borrowed(resource: Resource) {
    use crate::bufobj::Out;
    if !BORROWED_RELEASES.load(Relaxed)
        || resource.memory == 0
        || resource.len == 0
        || resource.texture()
    {
        return;
    }
    let (start, len) = (resource.memory, resource.len);
    if !crate::regions::in_wc_heap(start, 0) && !crate::regions::in_coherent(start, 0) {
        return;
    }
    let Some(c) = CREATING.with(Cell::get) else { return };
    let decided = if c.registered.is_some() {
        Err(Out::Api)
    } else {
        crate::bufobj::decide(class_bind(&c), c.mem_flags, start, len).and_then(|heap| {
            if crate::shadow::meets_registered(start, len) || crate::bufobj::meets(start, len) {
                Err(Out::Over)
            } else {
                Ok(heap)
            }
        })
    };
    let object = decided.ok().map(|heap| crate::bufobj::Object::new(start, len, c.bind, c.mem_flags, heap, false, true));
    let decided = match &object {
        Some(object) if crate::bufobj::created_borrowed(object) => {
            crate::shadow::register_object(object.clone());
            decided
        }
        Some(_) => Err(Out::Over),
        None => decided,
    };
    if let Err(why) = decided {
        crate::bufobj::borrowed_out(why);
    }
}

/// Whether the releases of buffers on borrowed memory are seen
/// ([`buffer_releasing`]): without them none is registered.
static BORROWED_RELEASES: AtomicBool = AtomicBool::new(false);

/// The hook that tells [`buffer_releasing`] is placed.
pub fn borrowed_releases_seen() {
    BORROWED_RELEASES.store(true, Relaxed);
}

/// `gbuf_release(buffer)` is about to run for `resource`: if its memory is
/// borrowed (the creation did not allocate it, so `gbuf_release_parts`
/// is not told it), the object of `crate::bufobj` on it, if any, goes.
pub fn buffer_releasing(resource: Resource) {
    if resource.memory == 0 || resource.mem_flags & 4 != 0 {
        return;
    }
    if let Some(object) = crate::bufobj::released_borrowed(resource.memory) {
        crate::shadow::let_go_object(&object);
    }
}

/// Whether `resource` is a taken buffer (its range is the GPU's).
fn is_taken(resource: &Resource) -> bool {
    resource.len > 0
        && crate::regions::touches_taken(resource.memory, resource.len)
        && crate::regions::in_taken(resource.memory, resource.len)
}

/// Read locks on taken buffers since the start (must be 0).
static READ_LOCKS_TAKEN: AtomicU64 = AtomicU64::new(0);


/// Creations over a taken buffer whose release was not seen, since the
/// start (must be 0): [`created`] gives the old one back.
static STALE_TAKES: AtomicU64 = AtomicU64::new(0);

/// Another title buffer was still registered over a buffer being taken,
/// and was let go (`crate::shadow::register`); `copy`: it had a host copy.
pub(crate) fn stale_entry(copy: bool) {
    let _ = copy;
}

// ----- The registry of the heap's buffers -----





/// A title resource as its object says (`rage_gpu_buffer`: mem_flags at
/// +0x10, memory at +0x18, count at +8 and stride at +0xC give `len`, the
/// bind flags at +0xE).
#[derive(Clone, Copy, Debug)]
pub struct Resource {
    pub mem_flags: u16,
    /// The bind flags (0x80: unordered access, written by shaders).
    pub bind: u16,
    pub memory: usize,
    /// count * stride: the buffer's bytes.
    pub len: usize,
}

impl Resource {
    /// `mem_flags & 0x1F80` (format << 7) is 0x980 for textures; `tex_lock`
    /// and `tex_unlock` dispatch on it.
    fn texture(&self) -> bool {
        self.mem_flags & 0x1F80 == 0x980
    }

    /// Memory `gbuf_create_resource` allocated (bit 2), from the
    /// write-combined heap (cpu_kind 0 or 1).
    fn owned_here(&self) -> bool {
        self.mem_flags & 4 != 0 && self.mem_flags & 3 <= 1
    }
}

/// A title lock (`rage_tex_lock`: ptr +0, size +0x18, resource +0x30,
/// mode +0x3C) as it is at a call.
#[derive(Clone, Copy, Debug)]
pub struct Lock {
    pub ptr: usize,
    pub size: usize,
    /// 1 read, 2 write, 3 read-write, 4 discard, 5 no-overwrite.
    pub mode: u8,
    /// `None` for a null resource.
    pub resource: Option<Resource>,
}

/// A write lock seen open, by its pointer.
struct Open {
    end: usize,
    /// Locks opened on the range and not yet unlocked.
    openers: u32,
}

static OPEN: Mutex<BTreeMap<usize, Open>> = Mutex::new(BTreeMap::new());

fn open() -> std::sync::MutexGuard<'static, BTreeMap<usize, Open>> {
    OPEN.lock().unwrap_or_else(|e| e.into_inner())
}

/// `tex_lock` returned true for `lock`: a lock that may write (any mode
/// but read) over the heap ends what is final there before the title has
/// its pointer, and is noted open.
pub fn locked(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 {
        return;
    }
    // A readback object: a read lock finds the newest copy landed, counted
    // by what that is (`crate::copyback::readbacks`).
    if let Some(rb) = lock.resource.and_then(|r| crate::copyback::readbacks::at(r.memory)) {
        crate::copyback::readbacks::locked(&rb, lock.mode == 1);
        return;
    }
    // A buffer object of `crate::bufobj`: a read lock takes it out of the
    // class (the CPU reads GPU output there); a write lock is noted open on
    // it. Nothing is final in it.
    if let Some(object) = lock_object(&lock) {
        if lock.mode == 1 {
            object.leave(crate::bufobj::Leave::ReadLock);
        } else {
            object.begin_write(lock.ptr, lock.size);
            crate::bufobj::lock_opened(&object);
        }
        return;
    }
    // A read lock on a buffer the GPU owns: the title reads GPU output
    // there, which title memory does not hold (must be 0).
    if lock.mode == 1 {
        if let Some(resource) = lock.resource
            && is_taken(&resource)
        {
            if READ_LOCKS_TAKEN.fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    memory = format_args!("{:#x}", resource.memory),
                    len = resource.len,
                    bind = format_args!("{:#x}", resource.bind),
                    "a read lock on a buffer the GPU owns: the title reads GPU output that \
                     title memory does not hold (said once; counted)"
                );
            }
        }
        return;
    }
    let Some(end) = lock.ptr.checked_add(lock.size) else { return };
    if !crate::regions::meets_wc_heap(lock.ptr, lock.size) {
        return;
    }
    crate::finals::end(lock.ptr, end, Ended::LockOpened);
    let mut open = open();
    let entry = open.entry(lock.ptr).or_insert(Open { end, openers: 0 });
    entry.end = entry.end.max(end);
    entry.openers += 1;
}

/// The buffer object of `crate::bufobj`'s class that `lock` is on: the
/// object at the lock's resource's memory, else the one holding its
/// pointer.
fn lock_object(lock: &Lock) -> Option<std::sync::Arc<crate::bufobj::Object>> {
    let object = lock
        .resource
        .and_then(|resource| crate::bufobj::at(resource.memory))
        .or_else(|| crate::bufobj::holding(lock.ptr))?;
    object.in_class().then_some(object)
}

/// Why an unlock in the heap made nothing final (diagnostics).
#[derive(Clone, Copy)]
#[repr(u8)]
enum NotFinal {
    /// No lock was seen open at its pointer (a lock that failed).
    NoLock,
    /// Another lock on the range is still open.
    StillOpen,
    /// Not a write lock (mode other than 2).
    NotWrite,
    /// A texture.
    Texture,
    /// Not memory the buffer owns from this heap, or the range lies
    /// outside the buffer or the heap.
    NotOwned,
}


/// `tex_unlock(lock)` is about to run: the end of a write window. The
/// locked part of the buffer becomes final with a new generation if
/// nothing says otherwise ([`NotFinal`]).
pub fn unlocking(lock: Lock) {
    if lock.ptr == 0 || lock.size == 0 {
        return;
    }
    // A readback object: a CPU write found at the close goes up whole.
    if let Some(rb) = lock.resource.and_then(|r| crate::copyback::readbacks::at(r.memory)) {
        crate::copyback::readbacks::closing(&rb);
        return;
    }
    // A paired write lock publishes its byte range on managed backing.
    // An unmatched close revokes that contract and requires a fresh snapshot.
    if lock.mode != 1
        && let Some(object) = lock_object(&lock)
    {
        object.finish_write(lock.ptr, lock.size);
        crate::bufobj::lock_closing(&object);
        let how = crate::shadow::object_written_range(&object, lock.ptr, lock.size);
        crate::bufobj::closed(how);
        return;
    }
    let Some(resource) = lock.resource else { return };
    if !crate::regions::meets_wc_heap(lock.ptr, lock.size) {
        return;
    }
    let seen = {
        let mut open = open();
        match open.get_mut(&lock.ptr) {
            None => None,
            Some(entry) => {
                entry.openers -= 1;
                let last = entry.openers == 0;
                if last {
                    open.remove(&lock.ptr);
                }
                Some(last)
            }
        }
    };
    // A taken buffer: no final range; the written range goes up from title
    // memory to its copy ahead of the next submission.
    if seen.is_some() && lock.mode != 1 && is_taken(&resource) {
        let now = crate::shadow::taken_written_range(resource.memory as u64, lock.ptr, lock.size);
        let _ = now;
        return;
    }
    let (start, end) = (
        lock.ptr.max(resource.memory),
        lock.ptr.saturating_add(lock.size).min(resource.memory.saturating_add(resource.len)),
    );
    let why = match seen {
        None => Some(NotFinal::NoLock),
        Some(false) => Some(NotFinal::StillOpen),
        _ if lock.mode != 2 => Some(NotFinal::NotWrite),
        _ if resource.texture() => Some(NotFinal::Texture),
        _ if !resource.owned_here() || start >= end || !crate::regions::in_wc_heap(start, end - start) => {
            Some(NotFinal::NotOwned)
        }
        _ => None,
    };
    match why {
        Some(why) => {
            let _ = why;
        }
        None => {
            crate::finals::make(Class::WcHeap, start, end, resource.memory);
        }
    }
}

/// `gbuf_create_resource` returned true for `resource`, having allocated
/// its memory; `initial_data`: it copied initial data in. With it the
/// buffer is final with a new generation; without, what is final there
/// ends (a fresh allocation: a final range there was another buffer's,
/// which [`released`] should have ended).
pub fn created(resource: Resource, initial_data: bool) {
    // A buffer object of `crate::bufobj`: no final range is made for it.
    let uploaded = object_created(&resource);
    let mine = stale_takes(&resource);
    if resource.memory == 0 || resource.len == 0 || !resource.owned_here() {
        return;
    }
    let Some(end) = resource.memory.checked_add(resource.len) else { return };
    if !crate::regions::in_wc_heap(resource.memory, resource.len) {
        return;
    }
    let taken = mine.is_some() && crate::regions::in_taken(resource.memory, resource.len);
    // A taken buffer and a buffer object have no final range: nothing
    // refreshes their copies.
    if taken || uploaded {
        crate::finals::end(resource.memory, end, Ended::Allocated);
        return;
    }
    if initial_data {
        crate::finals::make(Class::WcHeap, resource.memory, end, resource.memory);
    } else {
        crate::finals::end(resource.memory, end, Ended::Allocated);
    }
}

/// `gbuf_release_parts` is about to give the buffer memory at `memory`
/// (cpu_kind `cpu_kind`) back to its heap: the buffer's final ranges end.
pub fn released(memory: usize, cpu_kind: u8) {
    if memory == 0 {
        return;
    }
    // A buffer object of `crate::bufobj` (either heap, in the class or
    // not): its entry goes, however it was registered.
    if let Some(object) = crate::bufobj::released(memory) {
        crate::shadow::let_go_object(&object);
    }
    // A readback object (either heap): no longer the GPU's.
    if crate::copyback::readbacks::released(memory) {
        crate::regions::untake(memory);
        crate::shadow::let_go_taken(memory as u64);
        return;
    }
    if cpu_kind > 1 {
        return;
    }
    if crate::regions::untake(memory) {
        crate::shadow::let_go_taken(memory as u64);
    }
    crate::finals::end_origin(Class::WcHeap, memory, Ended::BufferReleased);
}

/// At the return of a creation that allocated `resource`'s memory (mem_flags
/// bit 2: `gbuf_create_resource` sets it only when it allocates),
/// in either heap: the take this
/// creation made, if any ([`registering`]), returned. Takes exist only in
/// the write-combined heap (taken buffers, readback objects) and the
/// coherent heap (readback objects), and the title allocates a buffer's
/// memory only from memory no live buffer holds; so another take still
/// standing over memory just allocated is one whose release was not seen:
/// the title has handed its memory out again, and it is given back
/// (counted; must not happen). A creation that did not allocate may lie
/// over a take rightly (its memory is the caller's), and is left alone.
fn stale_takes(resource: &Resource) -> Option<usize> {
    let mine = CREATING.with(Cell::get).and_then(|c| c.registered).filter(|r| r.2).map(|r| r.0);
    if resource.memory == 0 || resource.len == 0 || resource.mem_flags & 4 == 0 {
        return mine;
    }
    for start in crate::regions::taken_meeting(resource.memory, resource.len) {
        if Some(start) == mine {
            continue;
        }
        // A readback object's entry goes with its take, as at its release.
        crate::copyback::readbacks::released(start);
        crate::regions::untake(start);
        crate::shadow::let_go_taken(start as u64);
        if STALE_TAKES.fetch_add(1, Relaxed) == 0 {
            tracing::warn!(
                taken = format_args!("{start:#x}"),
                memory = format_args!("{:#x}", resource.memory),
                len = resource.len,
                bind = format_args!("{:#x}", resource.bind),
                "a buffer was created over a buffer the GPU owns whose release was not seen: the old one is given \
                 back (said once; counted)"
            );
        }
    }
    mine
}












