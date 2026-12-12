//! Submission-ordered object retirement, background release reaper, and
//! diagnostics leak-watcher (`Gone`, `watch_shown`, `let_go_at_null`,
//! `shown_after_let_go`).

use std::sync::atomic::Ordering;
use std::sync::{Mutex, OnceLock};

#[cfg(feature = "diagnostics")]
use std::sync::atomic::AtomicU32;
#[cfg(feature = "diagnostics")]
use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
#[cfg(feature = "diagnostics")]
use windows::core::Interface;

#[cfg(feature = "diagnostics")]
use super::{FastMap, name, references};

/// A retired object, dropped on whatever thread finishes the submission.
struct Retired(#[allow(dead_code)] Box<dyn std::any::Any>);
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
static RETIRED: Mutex<Vec<(u64, Retired)>> = Mutex::new(Vec::new());
/// Count of objects currently stored in [`RETIRED`] and [`RETIRED_RELEASE`],
/// updated under their mutexes so [`retired_waiting`] can return `0` lock-free
/// when truly idle.
static RETIRED_QUEUED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
/// Submissions started and finished (waited for).
pub(super) static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(super) static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Packed pre-[`STARTED`] registration and idle retire-gate state:
/// - bits `0..40` (`& REG_TOKEN_MASK`): monotonic submit registration token issued atomically
///   with the active pre-[`STARTED`] submitter count increment on [`enter_submit_guard`] entry;
/// - bits `40..52` (`& REG_COUNT_MASK`, `>> REG_SHIFT`): count of [`super::Host::submit`] /
///   [`super::Host::execute_own`] calls currently between [`enter_submit_guard`] entry and post-stamp
///   completion;
/// - bits `52..64` (`& RETIRE_GATE_MASK`, `>> RETIRE_GATE_SHIFT`): re-entrant idle retire-gate
///   depth held across inline `drop(object)` in [`retire`] and [`retire_release`] (re-entrant so
///   completion drops such as `rt::Remake::drop` that recursively call [`retire`] stay lock-free
///   without self-deadlocking while keeping new submitters blocked until the outermost idle drop
///   finishes).
static REGISTERING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const REG_SHIFT: u32 = 40;
const REG_ONE: u64 = 1u64 << REG_SHIFT;
const REG_TOKEN_MASK: u64 = (1u64 << REG_SHIFT) - 1;
const REG_COUNT_MAX: u64 = (1u64 << 12) - 1;
const REG_COUNT_MASK: u64 = REG_COUNT_MAX << REG_SHIFT;
const RETIRE_GATE_SHIFT: u32 = 52;
const RETIRE_GATE_ONE: u64 = 1u64 << RETIRE_GATE_SHIFT;
const RETIRE_GATE_MAX: u64 = (1u64 << 12) - 1;
const RETIRE_GATE_MASK: u64 = RETIRE_GATE_MAX << RETIRE_GATE_SHIFT;
const _: () = {
    assert!((REG_TOKEN_MASK & REG_COUNT_MASK) == 0);
    assert!((REG_TOKEN_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_COUNT_MASK & RETIRE_GATE_MASK) == 0);
    assert!((REG_TOKEN_MASK | REG_COUNT_MASK | RETIRE_GATE_MASK) == u64::MAX);
};

#[inline]
const fn reg_count(raw: u64) -> u64 {
    (raw & REG_COUNT_MASK) >> REG_SHIFT
}

#[inline]
const fn retire_gate_count(raw: u64) -> u64 {
    (raw & RETIRE_GATE_MASK) >> RETIRE_GATE_SHIFT
}

#[cfg(test)]
#[inline]
fn registering_count() -> usize {
    reg_count(REGISTERING.load(Ordering::SeqCst)) as usize
}

#[cfg(test)]
#[inline]
fn retire_gate_depth() -> usize {
    retire_gate_count(REGISTERING.load(Ordering::SeqCst)) as usize
}

/// Removes and returns all elements satisfying `ready` while keeping the rest
/// in-place in `vec`. Avoids allocating a second `Vec` (and allocates nothing
/// when `vec` is empty, all elements are ready, or none are ready).
fn take_settled<T>(vec: &mut Vec<T>, mut ready: impl FnMut(&T) -> bool) -> Vec<T> {
    if vec.is_empty() {
        return Vec::new();
    }
    if vec.iter().all(&mut ready) {
        return std::mem::take(vec);
    }
    let mut done = Vec::new();
    let mut i = 0;
    while i < vec.len() {
        if ready(&vec[i]) {
            done.push(vec.swap_remove(i));
        } else {
            i += 1;
        }
    }
    done
}

/// Panic-safe RAII guard holding one unit of [`RETIRE_GATE_ONE`] in [`REGISTERING`]
/// until the inline idle `drop(object)` has finished.
struct IdleRetireGateGuard;

impl Drop for IdleRetireGateGuard {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(RETIRE_GATE_ONE, Ordering::SeqCst);
    }
}

/// Lock-free idle retire gate acquisition.
///
/// Soundness under the `SeqCst` total order:
/// - `compare_exchange` increments `retire_gate_count` only when `reg_count == 0` (and below
///   [`RETIRE_GATE_MAX`]).
/// - Any submitter that exited `reg_count` earlier released [`DisarmRegisteringOnDrop`] strictly
///   after advancing [`STARTED`] in [`ActiveGuard::advance_started`] (or aborted in
///   [`ActiveGuard::drop`] under [`SUBMIT_WINDOW`] without submitting), so its [`STARTED`] update
///   is visible to the post-CAS `STARTED <= FINISHED` check.
/// - While `retire_gate_count > 0`, no new submitter can pass [`enter_submit_guard`]'s gate CAS,
///   so [`STARTED`] cannot advance and no new submission can begin using host resources until
///   [`IdleRetireGateGuard`] drops strictly after `drop(object)` completes.
#[inline]
fn try_enter_idle_retire_gate() -> Option<IdleRetireGateGuard> {
    if STARTED.load(Ordering::SeqCst) > FINISHED.load(Ordering::SeqCst) {
        return None;
    }
    let guard = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if reg_count(cur) != 0 || retire_gate_count(cur) >= RETIRE_GATE_MAX {
            return None;
        }
        #[cfg(test)]
        run_retire_after_zero_reg_hook();
        if REGISTERING
            .compare_exchange(cur, cur + RETIRE_GATE_ONE, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break IdleRetireGateGuard;
        }
        std::hint::spin_loop();
    };
    if STARTED.load(Ordering::SeqCst) <= FINISHED.load(Ordering::SeqCst) {
        Some(guard)
    } else {
        drop(guard);
        None
    }
}

struct SubmitWindow {
    active: Vec<u64>,
    retired_contiguous: u64,
    retired_out_of_order: Vec<u64>,
    pending_retired: Vec<(u64, Retired)>,
    pending_release: Vec<ReleaseEntry>,
}

impl SubmitWindow {
    const fn new() -> Self {
        Self {
            active: Vec::new(),
            retired_contiguous: 0,
            retired_out_of_order: Vec::new(),
            pending_retired: Vec::new(),
            pending_release: Vec::new(),
        }
    }

    fn complete_token(&mut self, token: u64) {
        if let Some(pos) = self.active.iter().position(|&t| t == token) {
            self.active.swap_remove(pos);
        }
        if token == self.retired_contiguous + 1 {
            self.retired_contiguous = token;
            while let Some(pos) = self
                .retired_out_of_order
                .iter()
                .position(|&t| t == self.retired_contiguous + 1)
            {
                self.retired_out_of_order.swap_remove(pos);
                self.retired_contiguous += 1;
            }
        } else if token > self.retired_contiguous + 1 {
            self.retired_out_of_order.push(token);
        }
    }

    fn drain_ready(&mut self) -> (Vec<Retired>, Vec<ReleaseEntry>) {
        let settled = self.retired_contiguous;
        let ready_retired = take_settled(&mut self.pending_retired, |(need, _)| *need <= settled)
            .into_iter()
            .map(|(_, obj)| obj)
            .collect();
        let ready_release = take_settled(&mut self.pending_release, |(need, ..)| *need <= settled);
        (ready_retired, ready_release)
    }
}

static SUBMIT_WINDOW: Mutex<SubmitWindow> = Mutex::new(SubmitWindow::new());

struct DisarmRegisteringOnDrop;

impl Drop for DisarmRegisteringOnDrop {
    fn drop(&mut self) {
        REGISTERING.fetch_sub(REG_ONE, Ordering::SeqCst);
    }
}

pub(super) struct ActiveGuard {
    token: Option<u64>,
}

impl ActiveGuard {
    pub(super) fn advance_started(mut self) -> u64 {
        let token = self.token.take().expect("active submit guard already consumed");
        let _disarm = DisarmRegisteringOnDrop;
        let (number, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            let number = STARTED.fetch_add(1, Ordering::SeqCst) + 1;
            win.complete_token(token);
            let (ready_retired, ready_release) = win.drain_ready();
            (number, ready_retired, ready_release)
        };
        stamp_ready_retirements(number, ready_retired, ready_release);
        number
    }
}

impl Drop for ActiveGuard {
    fn drop(&mut self) {
        let Some(token) = self.token.take() else {
            return;
        };
        let _disarm = DisarmRegisteringOnDrop;
        let (stamp, ready_retired, ready_release) = {
            let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
            win.complete_token(token);
            let stamp = STARTED.load(Ordering::SeqCst);
            let (ready_retired, ready_release) = win.drain_ready();
            (stamp, ready_retired, ready_release)
        };
        if ready_retired.is_empty() && ready_release.is_empty() {
            return;
        }
        if stamp <= FINISHED.load(Ordering::SeqCst) {
            drop((ready_retired, ready_release));
        } else {
            stamp_ready_retirements(stamp, ready_retired, ready_release);
        }
    }
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum GuardHookStage {
    BlockedOnRetireGate,
    BeforeLock,
    AfterLock,
    AfterActivePush,
}

#[cfg(test)]
thread_local! {
    static ENTER_SUBMIT_GUARD_HOOK: std::cell::Cell<Option<(GuardHookStage, Box<dyn FnOnce()>)>> =
        const { std::cell::Cell::new(None) };
    static RETIRE_ENTRY_HOOK: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
    static RETIRE_AFTER_ZERO_REG_HOOK: std::cell::Cell<Option<Box<dyn FnOnce()>>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn run_enter_submit_guard_hook(stage: GuardHookStage) {
    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
        if let Some((wanted, hook)) = slot.take() {
            if wanted == stage {
                hook();
            } else {
                slot.set(Some((wanted, hook)));
            }
        }
    });
}

#[cfg(test)]
fn run_retire_entry_hook() {
    if let Some(hook) = RETIRE_ENTRY_HOOK.with(|slot| slot.take()) {
        hook();
    }
}

#[cfg(test)]
fn run_retire_after_zero_reg_hook() {
    if let Some(hook) = RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| slot.take()) {
        hook();
    }
}

pub(super) fn enter_submit_guard() -> ActiveGuard {
    let mut spins = 0u32;
    let token = loop {
        let cur = REGISTERING.load(Ordering::SeqCst);
        if retire_gate_count(cur) != 0 || reg_count(cur) >= REG_COUNT_MAX {
            #[cfg(test)]
            if retire_gate_count(cur) != 0 {
                run_enter_submit_guard_hook(GuardHookStage::BlockedOnRetireGate);
            }
            if spins < 64 {
                spins += 1;
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            continue;
        }
        assert!((cur & REG_TOKEN_MASK) < REG_TOKEN_MASK, "REGISTERING token overflow");
        if REGISTERING
            .compare_exchange(cur, cur + REG_ONE + 1, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
        {
            break (cur & REG_TOKEN_MASK) + 1;
        }
        std::hint::spin_loop();
    };
    let guard = ActiveGuard { token: Some(token) };
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::BeforeLock);
    let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::AfterLock);
    win.active.push(token);
    #[cfg(test)]
    run_enter_submit_guard_hook(GuardHookStage::AfterActivePush);
    drop(win);
    guard
}

fn stamp_ready_retirements(
    stamp: u64,
    ready_retired: Vec<Retired>,
    ready_release: Vec<ReleaseEntry>,
) {
    if !ready_retired.is_empty() {
        let drop_now = {
            let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_retired
            } else {
                let count = ready_retired.len();
                retired.extend(ready_retired.into_iter().map(|obj| (stamp, obj)));
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
    if !ready_release.is_empty() {
        let drop_now = {
            let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
            if stamp <= FINISHED.load(Ordering::SeqCst) {
                ready_release
            } else {
                let count = ready_release.len();
                retired.extend(ready_release.into_iter().map(|(_, bytes, obj)| (stamp, bytes, obj)));
                RETIRED_QUEUED.fetch_add(count, Ordering::SeqCst);
                Vec::new()
            }
        };
        drop(drop_now);
    }
}

/// Host submissions started so far, and the number up to which they have
/// finished: what is noted at the first is read by no list the card may
/// still run once the second has reached it.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// The number of the last submission finished (waited for, or landed).
pub(crate) fn finished() -> u64 {
    FINISHED.load(Ordering::Acquire)
}

/// The number of the last submission started.
pub(crate) fn started() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// What a noted host object was, logged when the host destroys the object:
/// kept as private data of the object, which the host releases when it
/// destroys it, after it gave back the object's memory (vkd3d-proton
/// `d3d12_resource_destroy`, as D3D12 does). A minimal COM object: its first
/// field is the table of `IUnknown`'s three methods.
#[cfg(feature = "diagnostics")]
#[repr(C)]
struct Gone {
    methods: &'static GoneMethods,
    refs: AtomicU32,
    what: &'static str,
    shape: String,
    /// The object, as [`LET_GO`] has it.
    object: usize,
}

#[cfg(feature = "diagnostics")]
#[repr(C)]
struct GoneMethods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

#[cfg(feature = "diagnostics")]
static GONE_METHODS: GoneMethods = GoneMethods { query: Gone::query, add_ref: Gone::add_ref, release: Gone::release };

#[cfg(feature = "diagnostics")]
impl Gone {
    /// [`Gone::attach_as`] under `key`: an object has one `Gone` for each key.
    fn attach_as(object: &ID3D12Resource, key: &windows::core::GUID, what: &'static str, shape: String) {
        let gone = Box::into_raw(Box::new(Gone {
            methods: &GONE_METHODS,
            refs: AtomicU32::new(1),
            what,
            shape,
            object: object.as_raw() as usize,
        }));
        // SAFETY: a COM object of ours, its first field its method table;
        // the `IUnknown` made here owns the reference it was made with.
        let unknown = unsafe { windows::core::IUnknown::from_raw(gone.cast()) };
        // SAFETY: a plain call on a live object; the host takes a reference
        // of its own.
        if let Err(e) = unsafe { object.SetPrivateDataInterface(key, &unknown) } {
            tracing::warn!(error = %e, what, "noted host objects: one takes no private data; its end is not said");
        }
    }

    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller passes an interface id and a place for the answer.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Gone::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        unsafe { &*this.cast::<Gone>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Gone`.
        let left = unsafe { &*this.cast::<Gone>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let gone = unsafe { Box::from_raw(this.cast::<Gone>()) };
            if gone.what == crate::shows::WHAT {
                crate::shows::gone(gone.object, &gone.shape);
                return left;
            }
            tracing::debug!(what = gone.what, "noted host objects: one gone, {}", gone.shape);
            if gone.what == LET_GO_WHAT {
                let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(map) = let_go.as_mut() {
                    map.remove(&gone.object);
                    LET_GO_N.store(map.len(), Ordering::Relaxed);
                }
            }
        }
        left
    }
}

/// The key of `crate::shows`'s [`Gone`] in an object's private data.
#[cfg(feature = "diagnostics")]
const SHOWN_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f16);

/// Diagnostics (`crate::shows`): `object`, written into a descriptor for
/// the first time, tells that record its end, with `shape`.
#[cfg(feature = "diagnostics")]
pub(crate) fn watch_shown(object: &ID3D12Resource, shape: String) {
    Gone::attach_as(object, &SHOWN_KEY, crate::shows::WHAT, shape);
}

/// Diagnostics: the host textures a freed slot's host slot showed when it
/// was made null with the slot still held back from the title's pool
/// (`crate::descriptor::host`, `HostHeap::make_from`; `crate::slotfree`),
/// by the object's address with what was said of it, from that null until
/// the host destroys the texture ([`Gone`] under [`LET_GO_KEY`]). A card
/// fault's dump has named destroyed textures of the sizes such nulls let
/// go, read by a program half a minute after: the lines say whether the
/// null is what ends the texture (who else holds it then), when the host
/// destroys it, and whether a slot is made of it again in between
/// ([`shown_after_let_go`]); named objects carry the null in their name,
/// so a dump says whether its texture is one of these.
#[cfg(feature = "diagnostics")]
static LET_GO: Mutex<Option<FastMap<usize, String>>> = Mutex::new(None);
#[cfg(feature = "diagnostics")]
static LET_GO_N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
const LET_GO_WHAT: &str = "a texture let go at a held slot's null";
/// The key of [`LET_GO`]'s [`Gone`] in a texture's private data.
#[cfg(feature = "diagnostics")]
const LET_GO_KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5d1c_7a3e_9b42_4f0e_8c61_2a7d_e3b9_0f15);

/// Diagnostics ([`LET_GO`]): the host slot `slot` of the title slot at
/// `handle` is made null while the title's pool has not the slot back, and
/// lets go of `texture`, which it showed (the caller holds `texture` by a
/// reference of its own beside the slot's). `others`: the other slots of
/// the heap that keep the texture, how many and the first of them; asked
/// only when something beside the slot holds it, and at most
/// [`LET_GO_LOOKS`] times a frame (it walks the heap's slots).
#[cfg(feature = "diagnostics")]
pub(crate) fn let_go_at_null(texture: &ID3D12Resource, slot: u32, handle: u64, showed: &str, others: impl FnOnce() -> (usize, Vec<u32>)) {
    /// The walks of the heap a frame, and the lines since the start.
    const LET_GO_LOOKS: u64 = 8;
    const LET_GO_SAID: u64 = 4000;
    static LOOKS: Mutex<(u64, u64)> = Mutex::new((u64::MAX, 0));
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let raw = texture.as_raw() as usize;
    let frame = crate::frame::current();
    // (The slot's reference and the caller's.)
    let beside = references(texture).saturating_sub(2);
    // SAFETY: a plain query of a live texture.
    let d = unsafe { texture.GetDesc() };
    let shape = format!(
        "{}x{}x{} levels={} format={} flags={:#x}",
        d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0
    );
    let slots = if beside == 0 {
        "none looked for".to_string()
    } else {
        let look = {
            let mut looks = LOOKS.lock().unwrap_or_else(|e| e.into_inner());
            if looks.0 != frame {
                *looks = (frame, 0);
            }
            looks.1 += 1;
            looks.1 <= LET_GO_LOOKS
        };
        if look {
            let (n, first) = others();
            format!("{n} {first:?}")
        } else {
            "not looked for (the frame's walks are spent)".to_string()
        }
    };
    let said = format!(
        "slot {slot} at {handle:#x}, frame {frame}, {shape}, object {raw:#x}; it showed {showed}; references beside the slot's {beside} (other slots of the heap, lists, staged views, the texture's owner); other slots that keep it: {slots}"
    );
    let first = {
        let mut let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
        let map = let_go.get_or_insert_with(Default::default);
        let first = map.insert(raw, said.clone()).is_none();
        LET_GO_N.store(map.len(), Ordering::Relaxed);
        first
    };
    if SAID.fetch_add(1, Ordering::Relaxed) < LET_GO_SAID {
        tracing::trace!("freed view slots: a held slot's null lets go of a host texture{}: {said}", if first { "" } else { " (let go by another such null before)" });
    }
    if first {
        name(texture, || format!("let go at null: slot {slot} frame {frame} {shape}"));
        Gone::attach_as(texture, &LET_GO_KEY, LET_GO_WHAT, said);
    }
}

/// Diagnostics ([`LET_GO`]): host slot `slot` is made of `texture`; said
/// if a held slot's null let go of that texture and the host has not
/// destroyed it since.
#[cfg(feature = "diagnostics")]
pub(crate) fn shown_after_let_go(texture: &ID3D12Resource, slot: u32, by: &str) {
    if LET_GO_N.load(Ordering::Relaxed) == 0 {
        return;
    }
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let let_go = LET_GO.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(said) = let_go.as_ref().and_then(|map| map.get(&(texture.as_raw() as usize)))
        && SAID.fetch_add(1, Ordering::Relaxed) < 400
    {
        tracing::debug!(
            "freed view slots: slot {slot} is made ({by}) of a host texture a held slot's null let go of (frame {}): {said}",
            crate::frame::current()
        );
    }
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    #[cfg(test)]
    run_retire_entry_hook();
    if let Some(_gate) = try_enter_idle_retire_gate() {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let started = {
        let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let last_token = REGISTERING.load(Ordering::SeqCst) & REG_TOKEN_MASK;
        if last_token > win.retired_contiguous {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            win.pending_retired.push((last_token, Retired(Box::new(object))));
            return;
        }
        STARTED.load(Ordering::SeqCst)
    };
    if started <= FINISHED.load(Ordering::SeqCst) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let drop_now = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        if started <= FINISHED.load(Ordering::SeqCst) {
            Some(object)
        } else {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            retired.push((started, Retired(Box::new(object))));
            RETIRED_QUEUED.fetch_add(1, Ordering::SeqCst);
            None
        }
    };
    if let Some(object) = drop_now {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
    }
}

/// Bounded background reaper for release-only GPU objects (upload buffers,
/// shadow Arcs) whose `Drop` performs only COM `Release()` / memory free —
/// never completion side effects such as `rt::Remake`.
type ReleaseEntry = (u64, usize, Box<dyn std::any::Any + Send>);
static RETIRED_RELEASE: Mutex<Vec<ReleaseEntry>> = Mutex::new(Vec::new());
/// Approximate upload bytes currently queued in `delphinium-reaper`; batches that
/// would push retained memory over `REAPER_BYTE_BUDGET` drop inline instead.
static REAPER_BYTES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
const REAPER_BYTE_BUDGET: usize = 64 * 1024 * 1024;

pub(crate) fn retire_release<T: Send + 'static>(bytes: usize, object: T) {
    #[cfg(test)]
    run_retire_entry_hook();
    if let Some(_gate) = try_enter_idle_retire_gate() {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let started = {
        let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        let last_token = REGISTERING.load(Ordering::SeqCst) & REG_TOKEN_MASK;
        if last_token > win.retired_contiguous {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            win.pending_release.push((last_token, bytes, Box::new(object)));
            return;
        }
        STARTED.load(Ordering::SeqCst)
    };
    if started <= FINISHED.load(Ordering::SeqCst) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    let drop_now = {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        if started <= FINISHED.load(Ordering::SeqCst) {
            Some(object)
        } else {
            RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
            retired.push((started, bytes, Box::new(object)));
            RETIRED_QUEUED.fetch_add(1, Ordering::SeqCst);
            None
        }
    };
    if let Some(object) = drop_now {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
    }
}

fn reaper_tx() -> Option<&'static std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>> {
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(usize, Vec<ReleaseEntry>)>>> =
        OnceLock::new();
    TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Vec<ReleaseEntry>)>(256);
        std::thread::Builder::new()
            .name("delphinium-reaper".into())
            .spawn(move || {
                #[cfg(windows)]
                unsafe {
                    use windows::Win32::System::Threading::{
                        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
                    };
                    let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
                }
                while let Ok((bytes, batch)) = rx.recv() {
                    drop(batch);
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                }
            })
            .ok()
            .map(|_| tx)
    })
    .as_ref()
}

/// Drops what waited for submissions up to `finished`.
/// `RETIRED` (which may hold completion actions like `rt::Remake`) is always
/// dropped synchronously before returning; `RETIRED_RELEASE` (release-only COM
/// uploads/shadows) is handed to the bounded `delphinium-reaper` worker when enabled
/// and within `REAPER_BYTE_BUDGET`, falling back to inline drop otherwise.
pub(super) fn bury(finished: u64) {
    let done: Vec<(u64, Retired)> = {
        let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
        let done = take_settled(&mut retired, |(at, _)| *at <= finished);
        if !done.is_empty() {
            RETIRED_QUEUED.fetch_sub(done.len(), Ordering::SeqCst);
        }
        done
    };
    drop(done);
    let release_done: Vec<ReleaseEntry> = {
        let mut retired = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
        let done = take_settled(&mut retired, |(at, ..)| *at <= finished);
        if !done.is_empty() {
            RETIRED_QUEUED.fetch_sub(done.len(), Ordering::SeqCst);
        }
        done
    };
    if release_done.is_empty() {
        return;
    }
    let batch_bytes = release_done
        .iter()
        .fold(0usize, |acc, (_, b, _)| acc.saturating_add(*b));
    if let Some(tx) = reaper_tx() {
        if batch_bytes <= REAPER_BYTE_BUDGET {
            let prev = REAPER_BYTES.fetch_add(batch_bytes, Ordering::Relaxed);
            if prev.saturating_add(batch_bytes) <= REAPER_BYTE_BUDGET {
                if let Err(
                    std::sync::mpsc::TrySendError::Full((bytes, batch))
                    | std::sync::mpsc::TrySendError::Disconnected((bytes, batch)),
                ) = tx.try_send((batch_bytes, release_done))
                {
                    if bytes != 0 {
                        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
                    }
                    drop(batch);
                }
                return;
            }
            REAPER_BYTES.fetch_sub(batch_bytes, Ordering::Relaxed);
        }
        // Budgeted upload bytes exceeded REAPER_BYTE_BUDGET: still offload
        // unbudgeted COM drops (placed textures, host textures, descriptor
        // views) so `relay_worker` never stalls in `NtGdiDdDDIDestroyAllocation2`.
        let (unbudgeted, budgeted): (Vec<_>, Vec<_>) =
            release_done.into_iter().partition(|(_, b, _)| *b == 0);
        if !unbudgeted.is_empty()
            && let Err(
                std::sync::mpsc::TrySendError::Full((_, batch))
                | std::sync::mpsc::TrySendError::Disconnected((_, batch)),
            ) = tx.try_send((0, unbudgeted))
        {
            drop(batch);
        }
        drop(budgeted);
        return;
    }
    drop(release_done);
}

/// Immediately offloads an already-settled release-only object to `delphinium-reaper`
/// when the reaper has capacity, falling back to an inline drop.
pub(crate) fn reap_now<T: Send + 'static>(bytes: usize, object: T) {
    if bytes <= REAPER_BYTE_BUDGET
        && let Some(tx) = reaper_tx()
    {
        let prev = REAPER_BYTES.fetch_add(bytes, Ordering::Relaxed);
        if prev.saturating_add(bytes) <= REAPER_BYTE_BUDGET {
            let entry: ReleaseEntry = (0, bytes, Box::new(object));
            if let Err(
                std::sync::mpsc::TrySendError::Full((b, batch))
                | std::sync::mpsc::TrySendError::Disconnected((b, batch)),
            ) = tx.try_send((bytes, vec![entry]))
            {
                if b != 0 {
                    REAPER_BYTES.fetch_sub(b, Ordering::Relaxed);
                }
                drop(batch);
            }
            return;
        }
        REAPER_BYTES.fetch_sub(bytes, Ordering::Relaxed);
    }
    drop(object);
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
pub(super) static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// For the memory line (`crate::shadow::memory_line`): the objects that
/// wait for a submission to finish now ([`RETIRED`], [`RETIRED_RELEASE`],
/// and any pre-[`STARTED`] [`SUBMIT_WINDOW`] items).
///
/// Lock-free when truly idle: masking [`REGISTERING`] to active submitter
/// count plus monotonic token (`ACTIVE_OR_TOKEN_MASK`) ignores concurrent idle
/// retire-gate depth; if `reg_count == 0` both before and after observing
/// `RETIRED_QUEUED == 0` with identical registration token, no submitter was
/// active or entered anywhere in that interval, so `SUBMIT_WINDOW` and
/// in-transit batches were empty at the instant `RETIRED_QUEUED == 0` was read.
pub(crate) fn retired_waiting() -> usize {
    const ACTIVE_OR_TOKEN_MASK: u64 = REG_COUNT_MASK | REG_TOKEN_MASK;
    let reg = REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK;
    if reg_count(reg) == 0
        && RETIRED_QUEUED.load(Ordering::SeqCst) == 0
        && (REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK) == reg
    {
        return 0;
    }
    let pending = if reg_count(reg) == 0
        && (REGISTERING.load(Ordering::SeqCst) & ACTIVE_OR_TOKEN_MASK) == reg
    {
        0
    } else {
        let win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
        win.pending_retired.len() + win.pending_release.len()
    };
    let retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner()).len();
    let release = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner()).len();
    retired + release + pending
}

#[cfg(test)]
mod execute_own_retirement_tests {
    use std::collections::BTreeSet;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Mutex};
    use std::time::{Duration, Instant};

    use super::*;

    static LOCK: Mutex<()> = Mutex::new(());

    struct StateGuard {
        _lock: std::sync::MutexGuard<'static, ()>,
        started: u64,
        finished: u64,
        registering: u64,
        retired_contiguous: u64,
    }

    impl StateGuard {
        fn clear_thread_hooks() {
            ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                let _ = slot.take();
            });
            RETIRE_ENTRY_HOOK.with(|slot| {
                let _ = slot.take();
            });
            RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                let _ = slot.take();
            });
        }

        fn enter(started: u64, finished: u64) -> Self {
            let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
            Self::clear_thread_hooks();
            let prev_started = STARTED.swap(started, Ordering::SeqCst);
            let prev_finished = FINISHED.swap(finished, Ordering::SeqCst);
            let prev_registering = REGISTERING.swap(0, Ordering::SeqCst);
            let retired_contiguous = {
                let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
                let prev = win.retired_contiguous;
                win.retired_contiguous = 0;
                win.retired_out_of_order.clear();
                win.active.clear();
                win.pending_retired.clear();
                win.pending_release.clear();
                prev
            };
            {
                let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
                let mut release = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
                retired.clear();
                release.clear();
                RETIRED_QUEUED.store(0, Ordering::SeqCst);
            }
            Self {
                _lock: lock,
                started: prev_started,
                finished: prev_finished,
                registering: prev_registering,
                retired_contiguous,
            }
        }
    }

    impl Drop for StateGuard {
        fn drop(&mut self) {
            Self::clear_thread_hooks();
            {
                let mut retired = RETIRED.lock().unwrap_or_else(|e| e.into_inner());
                let mut release = RETIRED_RELEASE.lock().unwrap_or_else(|e| e.into_inner());
                retired.clear();
                release.clear();
                RETIRED_QUEUED.store(0, Ordering::SeqCst);
            }
            {
                let mut win = SUBMIT_WINDOW.lock().unwrap_or_else(|e| e.into_inner());
                win.active.clear();
                win.retired_out_of_order.clear();
                win.pending_retired.clear();
                win.pending_release.clear();
                win.retired_contiguous = self.retired_contiguous;
            }
            REGISTERING.store(self.registering, Ordering::SeqCst);
            STARTED.store(self.started, Ordering::SeqCst);
            FINISHED.store(self.finished, Ordering::SeqCst);
        }
    }

    struct FlagOnDrop(Arc<AtomicBool>);
    impl Drop for FlagOnDrop {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    fn wait_for_flag(flag: &AtomicBool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        while !flag.load(Ordering::SeqCst) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    #[test]
    fn execute_own_active_guard_defers_retire_until_submission_finishes() {
        let _state = StateGuard::enter(10, 10);

        // Idle: immediate drop when no submit/execute_own is active and STARTED <= FINISHED.
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        let idle = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(idle.clone()));
        assert!(idle.load(Ordering::SeqCst));

        // Simulate `execute_own` active before `STARTED` advances (`started == finished == 10`).
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));
        let guard = enter_submit_guard();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);

        retire(FlagOnDrop(retired.clone()));
        retire_release(64, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // Advancing `STARTED` to 11 drains pending items and stamps them 11.
        assert_eq!(guard.advance_started(), 11);
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

        // `bury(10)` must keep items stamped for submission 11; `bury(11)` drops them.
        bury(10);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(11, Ordering::SeqCst);
        bury(11);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));

        // Unwind inside guarded scope releases pending items without stranding when idle.
        let unwound = Arc::new(AtomicBool::new(false));
        let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = enter_submit_guard();
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            retire(FlagOnDrop(unwound.clone()));
            panic!("simulated unwind before STARTED");
        }));
        assert!(panicked.is_err());
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert!(unwound.load(Ordering::SeqCst));
    }

    #[test]
    fn execute_own_active_guard_concurrent_retire_in_pre_started_window() {
        let _state = StateGuard::enter(20, 20);
        let entered_window = Arc::new(Barrier::new(2));
        let retired_queued = Arc::new(Barrier::new(2));
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));

        let submitter = {
            let entered_window = Arc::clone(&entered_window);
            let retired_queued = Arc::clone(&retired_queued);
            std::thread::spawn(move || {
                let guard = enter_submit_guard();
                entered_window.wait();
                retired_queued.wait();
                assert_eq!(guard.advance_started(), 21);
            })
        };

        entered_window.wait();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        retire(FlagOnDrop(retired.clone()));
        retire_release(128, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));
        retired_queued.wait();
        submitter.join().unwrap();

        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(STARTED.load(Ordering::SeqCst), 21);

        bury(20);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(21, Ordering::SeqCst);
        bury(21);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));
    }

    #[test]
    fn execute_own_active_guard_covers_multiple_concurrent_submitters_and_barging() {
        let _state = StateGuard::enter(30, 30);
        let both_entered = Arc::new(Barrier::new(3));
        let release_t1 = Arc::new(Barrier::new(2));
        let release_t2 = Arc::new(Barrier::new(2));
        let retired = Arc::new(AtomicBool::new(false));
        let retired_release = Arc::new(AtomicBool::new(false));

        let t1 = {
            let both_entered = Arc::clone(&both_entered);
            let release_t1 = Arc::clone(&release_t1);
            std::thread::spawn(move || {
                let g1 = enter_submit_guard();
                both_entered.wait();
                release_t1.wait();
                assert_eq!(g1.advance_started(), 32);
            })
        };
        let t2 = {
            let both_entered = Arc::clone(&both_entered);
            let release_t2 = Arc::clone(&release_t2);
            std::thread::spawn(move || {
                let g2 = enter_submit_guard();
                both_entered.wait();
                release_t2.wait();
                assert_eq!(g2.advance_started(), 33);
            })
        };

        both_entered.wait();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 2);
        retire(FlagOnDrop(retired.clone()));
        retire_release(128, FlagOnDrop(retired_release.clone()));
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // Third submitter enters AFTER retire and barges ahead to claim submission 31 first.
        let barger = enter_submit_guard();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 3);
        assert_eq!(barger.advance_started(), 31);
        FINISHED.store(31, Ordering::SeqCst);
        bury(31);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // T1 advances to 32 while T2 is still pre-STARTED; objects remain protected through 32.
        release_t1.wait();
        t1.join().unwrap();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
        FINISHED.store(32, Ordering::SeqCst);
        bury(32);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        // T2 finally claims 33; pending items stamp at 33 and survive until 33 completes.
        release_t2.wait();
        t2.join().unwrap();
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(STARTED.load(Ordering::SeqCst), 33);
        bury(32);
        assert!(!retired.load(Ordering::SeqCst));
        assert!(!retired_release.load(Ordering::SeqCst));

        FINISHED.store(33, Ordering::SeqCst);
        bury(33);
        assert!(retired.load(Ordering::SeqCst));
        assert!(wait_for_flag(&retired_release));
    }

    #[test]
    fn execute_own_retire_synchronizes_with_mid_registration_guard_entry() {
        fn check_mid_registration_window(
            base: u64,
            stage: GuardHookStage,
            do_retire: impl FnOnce(FlagOnDrop),
        ) {
            let _state = StateGuard::enter(base, base);
            let guard_paused = Arc::new(Barrier::new(2));
            let retire_entered = Arc::new(Barrier::new(2));
            let guard_ready = Arc::new(Barrier::new(2));
            let before_advance = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let submitter = {
                let guard_paused = Arc::clone(&guard_paused);
                let retire_entered = Arc::clone(&retire_entered);
                let guard_ready = Arc::clone(&guard_ready);
                let before_advance = Arc::clone(&before_advance);
                std::thread::spawn(move || {
                    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                        slot.set(Some((
                            stage,
                            Box::new(move || {
                                assert_eq!(registering_count(), 1);
                                if stage == GuardHookStage::BeforeLock {
                                    assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
                                }
                                guard_paused.wait();
                                retire_entered.wait();
                                for _ in 0..64 {
                                    std::thread::yield_now();
                                }
                            }),
                        )));
                    });
                    let guard = enter_submit_guard();
                    guard_ready.wait();
                    before_advance.wait();
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            guard_paused.wait();
            assert!(try_enter_idle_retire_gate().is_none());
            RETIRE_ENTRY_HOOK.with(|slot| {
                slot.set(Some(Box::new(move || {
                    assert!(try_enter_idle_retire_gate().is_none());
                    retire_entered.wait();
                })));
            });

            do_retire(FlagOnDrop(Arc::clone(&dropped)));
            assert!(!dropped.load(Ordering::SeqCst));
            guard_ready.wait();
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            assert_eq!(retired_waiting(), 1);

            before_advance.wait();
            submitter.join().unwrap();

            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            bury(base);
            assert!(!dropped.load(Ordering::SeqCst));

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        for (i, stage) in [
            GuardHookStage::BeforeLock,
            GuardHookStage::AfterLock,
            GuardHookStage::AfterActivePush,
        ]
        .into_iter()
        .enumerate()
        {
            let base = 40 + (i as u64) * 20;
            check_mid_registration_window(base, stage, retire);
            check_mid_registration_window(base + 10, stage, |item| retire_release(128, item));
        }
    }

    #[test]
    fn idle_fast_path_is_genuinely_lock_free_when_mutexes_are_held() {
        let _state = StateGuard::enter(120, 120);
        {
            let gate = try_enter_idle_retire_gate();
            assert!(gate.is_some());
            assert_eq!(retire_gate_depth(), 1);
        }
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

        let all_locked = Arc::new(Barrier::new(2));
        let release_all_locks = Arc::new(Barrier::new(2));

        let holder = {
            let all_locked = Arc::clone(&all_locked);
            let release_all_locks = Arc::clone(&release_all_locks);
            std::thread::spawn(move || {
                let win = SUBMIT_WINDOW.lock().unwrap();
                let retired = RETIRED.lock().unwrap();
                let release = RETIRED_RELEASE.lock().unwrap();
                all_locked.wait();
                release_all_locks.wait();
                drop((release, retired, win));
            })
        };

        all_locked.wait();

        // `retire`, `retire_release`, and `retired_waiting` must all complete
        // without locking `SUBMIT_WINDOW`, `RETIRED`, or `RETIRED_RELEASE` when
        // truly idle (all three mutexes are currently held by `holder`).
        let dropped_retired = Arc::new(AtomicBool::new(false));
        let dropped_release = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(Arc::clone(&dropped_retired)));
        retire_release(64, FlagOnDrop(Arc::clone(&dropped_release)));
        assert!(dropped_retired.load(Ordering::SeqCst));
        assert!(dropped_release.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(retired_waiting(), 0);
        {
            // Holding an idle retire gate must not cause `retired_waiting()` to
            // fall back to locking `SUBMIT_WINDOW` / `RETIRED` / `RETIRED_RELEASE`.
            let _gate = try_enter_idle_retire_gate().expect("idle gate should enter");
            assert_eq!(retire_gate_depth(), 1);
            assert_eq!(retired_waiting(), 0);
        }
        assert_eq!(retire_gate_depth(), 0);

        release_all_locks.wait();
        holder.join().unwrap();

        // When an item IS queued in `RETIRED` (not truly idle) while no submitter
        // is registering, `retired_waiting` must NOT falsely return `0` and must
        // still avoid locking `SUBMIT_WINDOW`.
        STARTED.store(121, Ordering::SeqCst);
        let queued = Arc::new(AtomicBool::new(false));
        retire(FlagOnDrop(Arc::clone(&queued)));
        assert!(!queued.load(Ordering::SeqCst));

        let win_locked = Arc::new(Barrier::new(2));
        let release_win = Arc::new(Barrier::new(2));
        let win_holder = {
            let win_locked = Arc::clone(&win_locked);
            let release_win = Arc::clone(&release_win);
            std::thread::spawn(move || {
                let _win = SUBMIT_WINDOW.lock().unwrap();
                win_locked.wait();
                release_win.wait();
            })
        };
        win_locked.wait();
        assert_eq!(retired_waiting(), 1);
        release_win.wait();
        win_holder.join().unwrap();

        FINISHED.store(121, Ordering::SeqCst);
        bury(121);
        assert!(queued.load(Ordering::SeqCst));
        assert_eq!(retired_waiting(), 0);
    }

    #[test]
    fn concurrent_submit_registration_and_retire_stress_never_drops_early() {
        const MAX_RETIRES: usize = 6000;

        struct DropClearsAlive {
            idx: usize,
            alive: Arc<Vec<AtomicBool>>,
        }
        impl Drop for DropClearsAlive {
            fn drop(&mut self) {
                self.alive[self.idx].store(false, Ordering::SeqCst);
            }
        }

        let _state = StateGuard::enter(200, 200);
        let premature = Arc::new(AtomicBool::new(false));
        let alive = Arc::new(
            (0..=MAX_RETIRES)
                .map(|_| AtomicBool::new(true))
                .collect::<Vec<_>>(),
        );
        let current_slot = Arc::new(AtomicUsize::new(0));
        let start = Arc::new(Barrier::new(4));
        let done = Arc::new(AtomicBool::new(false));
        let completions = Arc::new(Mutex::new((200u64, BTreeSet::<u64>::new())));

        let mut handles = Vec::new();
        for s in 0..2usize {
            let start = Arc::clone(&start);
            let alive = Arc::clone(&alive);
            let current_slot = Arc::clone(&current_slot);
            let premature = Arc::clone(&premature);
            let completions = Arc::clone(&completions);
            handles.push(std::thread::spawn(move || {
                start.wait();
                for step in 0..1200u32 {
                    let early_observed = Arc::new(AtomicUsize::new(MAX_RETIRES));
                    let mode = (step as usize + s) & 3;
                    if mode == 1 || mode == 2 {
                        let stage = if mode == 1 {
                            GuardHookStage::BeforeLock
                        } else {
                            GuardHookStage::AfterLock
                        };
                        let current_slot = Arc::clone(&current_slot);
                        let early_observed = Arc::clone(&early_observed);
                        ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                            slot.set(Some((
                                stage,
                                Box::new(move || {
                                    early_observed
                                        .store(current_slot.load(Ordering::SeqCst), Ordering::SeqCst);
                                    std::thread::yield_now();
                                }),
                            )));
                        });
                    }

                    let guard = enter_submit_guard();
                    let early_idx = early_observed.load(Ordering::SeqCst);
                    let pre_started_idx = current_slot.load(Ordering::SeqCst);
                    if !alive[early_idx].load(Ordering::SeqCst)
                        || !alive[pre_started_idx].load(Ordering::SeqCst)
                    {
                        premature.store(true, Ordering::SeqCst);
                    }
                    if step & 7 == 0 {
                        std::thread::yield_now();
                    }
                    if !alive[early_idx].load(Ordering::SeqCst)
                        || !alive[pre_started_idx].load(Ordering::SeqCst)
                    {
                        premature.store(true, Ordering::SeqCst);
                    }

                    let number = guard.advance_started();
                    if step & 3 == 0 {
                        std::thread::yield_now();
                    }

                    {
                        let mut comp = completions.lock().unwrap();
                        // `number` has not been marked completed yet, so `FINISHED < number`
                        // holds strictly here; neither `early_idx` nor `pre_started_idx`
                        // may have been dropped yet.
                        assert!(FINISHED.load(Ordering::SeqCst) < number);
                        if !alive[early_idx].load(Ordering::SeqCst)
                            || !alive[pre_started_idx].load(Ordering::SeqCst)
                        {
                            premature.store(true, Ordering::SeqCst);
                        }
                        let (settled, pending_set) = &mut *comp;
                        pending_set.insert(number);
                        loop {
                            let next = *settled + 1;
                            if !pending_set.remove(&next) {
                                break;
                            }
                            *settled = next;
                            FINISHED.store(next, Ordering::SeqCst);
                            bury(next);
                        }
                    }

                    // Periodically pause briefly when caught up so `try_enter_idle_retire_gate`
                    // and `retired_waiting` exercise the idle lock-free path under contention.
                    if step & 15 == 0 {
                        std::thread::yield_now();
                    }
                }
            }));
        }

        for r in 0..2usize {
            let start = Arc::clone(&start);
            let done = Arc::clone(&done);
            let alive = Arc::clone(&alive);
            let current_slot = Arc::clone(&current_slot);
            handles.push(std::thread::spawn(move || {
                start.wait();
                let mut iter = 0u64;
                loop {
                    let claimed =
                        current_slot.fetch_update(Ordering::SeqCst, Ordering::SeqCst, |cur| {
                            if cur < MAX_RETIRES && (!done.load(Ordering::Relaxed) || cur < 400) {
                                Some(cur + 1)
                            } else {
                                None
                            }
                        });
                    let Ok(idx) = claimed else {
                        if done.load(Ordering::Relaxed) || current_slot.load(Ordering::Relaxed) >= MAX_RETIRES {
                            break;
                        }
                        std::thread::yield_now();
                        continue;
                    };
                    let item = DropClearsAlive {
                        idx,
                        alive: Arc::clone(&alive),
                    };
                    if (iter + r as u64) & 1 == 0 {
                        retire(item);
                    } else {
                        retire_release(32, item);
                    }
                    if iter & 15 == 0 {
                        let _ = retired_waiting();
                    }
                    iter += 1;
                }
            }));
        }

        for h in handles.drain(..2) {
            h.join().unwrap();
        }
        done.store(true, Ordering::SeqCst);
        for h in handles {
            h.join().unwrap();
        }

        let final_started = STARTED.load(Ordering::SeqCst);
        FINISHED.store(final_started, Ordering::SeqCst);
        bury(final_started);

        let retired_total = current_slot.load(Ordering::SeqCst);
        assert!(retired_total >= 400);
        for flag in alive.iter().take(retired_total) {
            assert!(wait_for_cleared(flag), "retired object remained stranded after final bury");
        }
        assert!(alive[MAX_RETIRES].load(Ordering::SeqCst));

        assert!(
            !premature.load(Ordering::SeqCst),
            "retired object dropped before concurrent submission finished"
        );
        assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);
        assert_eq!(registering_count(), 0);
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(retired_waiting(), 0);
    }

    #[test]
    fn retire_defers_when_submitter_enters_after_zero_registering_observation() {
        fn check_after_zero_reg_race(
            base: u64,
            do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let zero_reg_observed = Arc::new(Barrier::new(2));
            let submitter_registered = Arc::new(Barrier::new(2));
            let before_advance = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let retirer = {
                let zero_reg_observed = Arc::clone(&zero_reg_observed);
                let submitter_registered = Arc::clone(&submitter_registered);
                let dropped = Arc::clone(&dropped);
                std::thread::spawn(move || {
                    RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                        slot.set(Some(Box::new(move || {
                            assert_eq!(registering_count(), 0);
                            assert_eq!(retire_gate_depth(), 0);
                            zero_reg_observed.wait();
                            submitter_registered.wait();
                        })));
                    });
                    do_retire(FlagOnDrop(dropped));
                })
            };

            // Pause retiring thread strictly after observing `reg_count == 0` and before its CAS.
            zero_reg_observed.wait();

            let submitter = {
                let submitter_registered = Arc::clone(&submitter_registered);
                let before_advance = Arc::clone(&before_advance);
                std::thread::spawn(move || {
                    let guard = enter_submit_guard();
                    assert_eq!(registering_count(), 1);
                    assert_eq!(retire_gate_depth(), 0);
                    submitter_registered.wait();
                    before_advance.wait();
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            // Retirer resumes, loses its gate CAS against the new submitter, and defers.
            retirer.join().unwrap();
            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(registering_count(), 1);
            assert_eq!(STARTED.load(Ordering::SeqCst), base);
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 1);
            assert_eq!(retired_waiting(), 1);

            before_advance.wait();
            submitter.join().unwrap();

            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(SUBMIT_WINDOW.lock().unwrap().active.len(), 0);

            bury(base);
            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retired_waiting(), 1);

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        check_after_zero_reg_race(300, retire);
        check_after_zero_reg_race(310, |item| retire_release(128, item));

        // Also cover the case where the racing submitter completes `advance_started()`
        // (`reg_count` returns to 0 while `STARTED > FINISHED`) before the paused
        // retirer retries its gate CAS: the post-CAS `STARTED <= FINISHED` check must
        // roll back `IdleRetireGateGuard` and defer until `FINISHED` catches up.
        fn check_after_zero_reg_completed_submit_race(
            base: u64,
            do_retire: impl FnOnce(FlagOnDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let zero_reg_observed = Arc::new(Barrier::new(2));
            let submit_started = Arc::new(Barrier::new(2));
            let dropped = Arc::new(AtomicBool::new(false));

            let retirer = {
                let zero_reg_observed = Arc::clone(&zero_reg_observed);
                let submit_started = Arc::clone(&submit_started);
                let dropped = Arc::clone(&dropped);
                std::thread::spawn(move || {
                    RETIRE_AFTER_ZERO_REG_HOOK.with(|slot| {
                        slot.set(Some(Box::new(move || {
                            assert_eq!(registering_count(), 0);
                            assert_eq!(retire_gate_depth(), 0);
                            zero_reg_observed.wait();
                            submit_started.wait();
                        })));
                    });
                    do_retire(FlagOnDrop(dropped));
                })
            };

            zero_reg_observed.wait();

            let guard = enter_submit_guard();
            assert_eq!(guard.advance_started(), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(FINISHED.load(Ordering::SeqCst), base);

            submit_started.wait();
            retirer.join().unwrap();

            assert!(!dropped.load(Ordering::SeqCst));
            assert_eq!(retire_gate_depth(), 0);
            assert_eq!(registering_count(), 0);
            assert_eq!(retired_waiting(), 1);

            bury(base);
            assert!(!dropped.load(Ordering::SeqCst));

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1);
            assert!(wait_for_flag(&dropped));
            assert_eq!(retired_waiting(), 0);
        }

        check_after_zero_reg_completed_submit_race(312, retire);
        check_after_zero_reg_completed_submit_race(316, |item| retire_release(128, item));
    }

    #[test]
    fn submitter_honors_retire_gate_until_idle_drop_completes() {
        struct PauseInDrop {
            in_drop: Arc<Barrier>,
            release_drop: Arc<Barrier>,
            drop_done: Arc<AtomicBool>,
        }

        impl Drop for PauseInDrop {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                self.in_drop.wait();
                self.release_drop.wait();
                self.drop_done.store(true, Ordering::SeqCst);
            }
        }

        fn check_gate_blocks_submitter(
            base: u64,
            do_retire: impl FnOnce(PauseInDrop) + Send + 'static,
        ) {
            let _state = StateGuard::enter(base, base);
            let in_drop = Arc::new(Barrier::new(2));
            let release_drop = Arc::new(Barrier::new(2));
            let blocked_on_gate = Arc::new(AtomicBool::new(false));
            let drop_done = Arc::new(AtomicBool::new(false));
            let submit_entered = Arc::new(AtomicBool::new(false));

            let retirer = {
                let in_drop = Arc::clone(&in_drop);
                let release_drop = Arc::clone(&release_drop);
                let drop_done = Arc::clone(&drop_done);
                std::thread::spawn(move || {
                    do_retire(PauseInDrop {
                        in_drop,
                        release_drop,
                        drop_done,
                    });
                })
            };

            in_drop.wait();
            assert_eq!(retire_gate_depth(), 1);
            assert!(!drop_done.load(Ordering::SeqCst));

            let submitter = {
                let blocked_on_gate = Arc::clone(&blocked_on_gate);
                let drop_done = Arc::clone(&drop_done);
                let submit_entered = Arc::clone(&submit_entered);
                std::thread::spawn(move || {
                    ENTER_SUBMIT_GUARD_HOOK.with(|slot| {
                        slot.set(Some((
                            GuardHookStage::BlockedOnRetireGate,
                            Box::new(move || {
                                blocked_on_gate.store(true, Ordering::SeqCst);
                            }),
                        )));
                    });
                    let guard = enter_submit_guard();
                    let saw_drop_done = drop_done.load(Ordering::SeqCst);
                    submit_entered.store(true, Ordering::SeqCst);
                    assert!(
                        saw_drop_done,
                        "enter_submit_guard returned before idle drop completed"
                    );
                    assert_eq!(retire_gate_depth(), 0);
                    assert_eq!(guard.advance_started(), base + 1);
                })
            };

            let deadline = Instant::now() + Duration::from_secs(2);
            while !blocked_on_gate.load(Ordering::SeqCst)
                && !submit_entered.load(Ordering::SeqCst)
            {
                assert!(
                    Instant::now() < deadline,
                    "timed out waiting for submitter to reach retire gate"
                );
                std::thread::yield_now();
            }
            for _ in 0..128 {
                std::thread::yield_now();
            }
            let saw_blocked = blocked_on_gate.load(Ordering::SeqCst);
            let entered_early = submit_entered.load(Ordering::SeqCst);
            let drop_finished_early = drop_done.load(Ordering::SeqCst);
            let mid_reg_count = registering_count();
            let mid_gate_depth = retire_gate_depth();

            release_drop.wait();
            retirer.join().unwrap();
            submitter.join().unwrap();

            assert!(saw_blocked, "submitter did not observe active retire gate");
            assert!(!entered_early, "submitter entered while retire gate was held");
            assert!(!drop_finished_early);
            assert_eq!(mid_reg_count, 0);
            assert_eq!(mid_gate_depth, 1);

            assert!(drop_done.load(Ordering::SeqCst));
            assert!(submit_entered.load(Ordering::SeqCst));
            assert_eq!(STARTED.load(Ordering::SeqCst), base + 1);
            assert_eq!(registering_count(), 0);
            assert_eq!(retire_gate_depth(), 0);

            FINISHED.store(base + 1, Ordering::SeqCst);
            bury(base + 1);
            assert_eq!(retired_waiting(), 0);
        }

        check_gate_blocks_submitter(320, retire);
        check_gate_blocks_submitter(330, |item| retire_release(128, item));
    }

    #[test]
    fn reentrant_idle_retire_inside_drop_does_not_deadlock() {
        struct Leaf {
            expected_depth: usize,
            dropped: Arc<AtomicBool>,
        }

        impl Drop for Leaf {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), self.expected_depth);
                self.dropped.store(true, Ordering::SeqCst);
            }
        }

        struct InnerRetiresLeaf {
            inner_dropped: Arc<AtomicBool>,
            leaf_dropped: Arc<AtomicBool>,
        }

        impl Drop for InnerRetiresLeaf {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 2);
                retire(Leaf {
                    expected_depth: 3,
                    dropped: Arc::clone(&self.leaf_dropped),
                });
                assert!(self.leaf_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 2);
                self.inner_dropped.store(true, Ordering::SeqCst);
            }
        }

        struct OuterRetiresInner {
            outer_dropped: Arc<AtomicBool>,
            inner_dropped: Arc<AtomicBool>,
            leaf_dropped: Arc<AtomicBool>,
            release_leaf_dropped: Arc<AtomicBool>,
        }

        impl Drop for OuterRetiresInner {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                retire(InnerRetiresLeaf {
                    inner_dropped: Arc::clone(&self.inner_dropped),
                    leaf_dropped: Arc::clone(&self.leaf_dropped),
                });
                assert!(self.inner_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 1);

                retire_release(
                    64,
                    Leaf {
                        expected_depth: 2,
                        dropped: Arc::clone(&self.release_leaf_dropped),
                    },
                );
                assert!(self.release_leaf_dropped.load(Ordering::SeqCst));
                assert_eq!(retire_gate_depth(), 1);
                self.outer_dropped.store(true, Ordering::SeqCst);
            }
        }

        let _state = StateGuard::enter(340, 340);
        let all_locked = Arc::new(Barrier::new(2));
        let release_all_locks = Arc::new(Barrier::new(2));
        let holder = {
            let all_locked = Arc::clone(&all_locked);
            let release_all_locks = Arc::clone(&release_all_locks);
            std::thread::spawn(move || {
                let win = SUBMIT_WINDOW.lock().unwrap();
                let retired = RETIRED.lock().unwrap();
                let release = RETIRED_RELEASE.lock().unwrap();
                all_locked.wait();
                release_all_locks.wait();
                drop((release, retired, win));
            })
        };
        all_locked.wait();

        let outer_dropped = Arc::new(AtomicBool::new(false));
        let inner_dropped = Arc::new(AtomicBool::new(false));
        let leaf_dropped = Arc::new(AtomicBool::new(false));
        let release_leaf_dropped = Arc::new(AtomicBool::new(false));

        retire(OuterRetiresInner {
            outer_dropped: Arc::clone(&outer_dropped),
            inner_dropped: Arc::clone(&inner_dropped),
            leaf_dropped: Arc::clone(&leaf_dropped),
            release_leaf_dropped: Arc::clone(&release_leaf_dropped),
        });

        assert!(outer_dropped.load(Ordering::SeqCst));
        assert!(inner_dropped.load(Ordering::SeqCst));
        assert!(leaf_dropped.load(Ordering::SeqCst));
        assert!(release_leaf_dropped.load(Ordering::SeqCst));
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 0);
        assert_eq!(retired_waiting(), 0);

        release_all_locks.wait();
        holder.join().unwrap();

        // Panic inside an idle `Drop::drop` must still unwind `IdleRetireGateGuard`
        // so `retire_gate_depth` returns to 0 and subsequent submitters do not hang.
        struct PanicInDrop;
        impl Drop for PanicInDrop {
            fn drop(&mut self) {
                assert_eq!(retire_gate_depth(), 1);
                panic!("simulated panic in idle drop");
            }
        }
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            retire(PanicInDrop);
        }));
        assert!(unwound.is_err());
        assert_eq!(retire_gate_depth(), 0);

        let guard = enter_submit_guard();
        assert_eq!(guard.advance_started(), 341);
        FINISHED.store(341, Ordering::SeqCst);
        bury(341);
        assert_eq!(retire_gate_depth(), 0);
        assert_eq!(registering_count(), 0);
    }

    fn wait_for_cleared(flag: &AtomicBool) -> bool {
        let deadline = Instant::now() + Duration::from_secs(2);
        while flag.load(Ordering::SeqCst) {
            if Instant::now() >= deadline {
                return false;
            }
            std::thread::yield_now();
        }
        true
    }

    #[test]
    fn execute_own_texture_chain_and_sweep_cadence() {
        let shown_key = 0x1000usize;
        let empty_over: [usize; 0] = [];
        let single: Vec<usize> = std::iter::once(shown_key)
            .chain(empty_over.iter().copied())
            .collect();
        assert_eq!(single, vec![0x1000]);

        let multi_over = [0x2000usize, 0x3000usize];
        let chained: Vec<usize> = std::iter::once(shown_key)
            .chain(multi_over.iter().copied())
            .collect();
        assert_eq!(chained, vec![0x1000, 0x2000, 0x3000]);

        // Present-only or drained frames (`behind == false`) always sweep;
        // frames behind active flights sweep only after `super::super::SWEEP_SETTLE_MS`.
        assert!(super::super::should_sweep_before_submit(false, 100, 100));
        assert!(!super::super::should_sweep_before_submit(true, 100 + super::super::SWEEP_SETTLE_MS, 100));
        assert!(super::super::should_sweep_before_submit(true, 100 + super::super::SWEEP_SETTLE_MS + 1, 100));
    }

    #[test]
    fn stamp_ready_retirements_drops_immediately_when_finished_already_caught_up() {
        let _state = StateGuard::enter(80, 80);
        let dropped_retired = Arc::new(AtomicBool::new(false));
        let dropped_release = Arc::new(AtomicBool::new(false));

        // Simulate `FINISHED` having already caught up to (and buried) `stamp`
        // before a preempted thread reaches `stamp_ready_retirements`.
        stamp_ready_retirements(
            80,
            vec![Retired(Box::new(FlagOnDrop(Arc::clone(&dropped_retired))))],
            vec![(0, 64, Box::new(FlagOnDrop(Arc::clone(&dropped_release))))],
        );

        assert!(dropped_retired.load(Ordering::SeqCst));
        assert!(dropped_release.load(Ordering::SeqCst));
        assert_eq!(retired_waiting(), 0);
    }

    #[test]
    fn bury_offloads_unbudgeted_drops_even_when_upload_budget_exceeded() {
        let _state = StateGuard::enter(500, 499);
        let dropped_on_reaper = Arc::new(AtomicUsize::new(0));
        let dropped_total = Arc::new(AtomicUsize::new(0));
        let upload_dropped = Arc::new(AtomicBool::new(false));

        struct SlowTextureDrop {
            on_reaper: Arc<AtomicUsize>,
            total: Arc<AtomicUsize>,
        }
        impl Drop for SlowTextureDrop {
            fn drop(&mut self) {
                if std::thread::current().name() == Some("delphinium-reaper") {
                    self.on_reaper.fetch_add(1, Ordering::SeqCst);
                }
                std::thread::sleep(Duration::from_millis(3));
                self.total.fetch_add(1, Ordering::SeqCst);
            }
        }

        // Queue an oversized upload batch (> REAPER_BYTE_BUDGET) alongside 24
        // slow unbudgeted texture drops (24 * 3 ms = 72 ms total).
        retire_release(REAPER_BYTE_BUDGET + (16 << 20), FlagOnDrop(Arc::clone(&upload_dropped)));
        for _ in 0..24 {
            retire_release(
                0,
                SlowTextureDrop {
                    on_reaper: Arc::clone(&dropped_on_reaper),
                    total: Arc::clone(&dropped_total),
                },
            );
        }

        FINISHED.store(500, Ordering::SeqCst);
        let t0 = Instant::now();
        bury(500);
        let bury_elapsed = t0.elapsed();

        // Budgeted upload item drops inline to enforce upload memory backpressure,
        // while `bury()` returns immediately without stalling on the 72 ms texture burst.
        assert!(upload_dropped.load(Ordering::SeqCst));
        assert!(
            bury_elapsed < Duration::from_millis(25),
            "bury() stalled {bury_elapsed:?} instead of offloading unbudgeted texture drops"
        );

        let deadline = Instant::now() + Duration::from_secs(3);
        while dropped_total.load(Ordering::SeqCst) < 24 {
            assert!(Instant::now() < deadline, "reaper did not drain texture drops in time");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(dropped_on_reaper.load(Ordering::SeqCst), 24);
    }
}
