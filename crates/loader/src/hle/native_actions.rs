//! The title's own PC controls, fed from mouse and keyboard (build 1.0.2.1;
//! ported from VODKA's `native_actions.rs`, GPL-3.0-or-later).
//!
//! The pad emulation (`gameinput::mouse`) cannot express a few PC actions:
//! the console layout has no button for them, or only one shared with
//! another action. A hook on the title's per-frame input update
//! (`INPUT_UPDATE`) subscribes its control system to the keyboard-and-mouse
//! device and gives these controls sources of their own, which it then feeds:
//!
//! - the wheel: `INPUT_NEXT_WEAPON` / `INPUT_PREV_WEAPON` on foot (mappings
//!   created here, active while `INPUT_JUMP` is), and
//!   `INPUT_HUD_QUICK_SELECT_NEXT/PREV_ITEM` on the weapon wheel;
//! - `headlights`: `INPUT_VEH_HEADLIGHT_NEXT` (a toggle without ducking);
//! - `quick_throw`: `INPUT_QUICK_THROW_AIM`, `INPUT_DETONATE`, `INPUT_SCOPED_DETONATE`;
//! - `switch_shoulder`: `INPUT_SWITCH_SHOULDER`;
//! - `dive`: `INPUT_DIVE`;
//! - the right mouse button at the wheel: `INPUT_VEH_CAR_AIM`, `INPUT_VEH_BOAT_AIM`
//!   (drive-by aim without braking).
//!
//! The same hook reads which right-stick controls are active, so a minigame
//! that takes the right stick (lockpicking, hotwiring, fishing) is known on
//! its first frame ([`right_stick_minigame`]).
//!
//! A patched mapping gets a copy of its source set (and, for a plain mapping,
//! of its states) from the title's allocator; no set the title shares is changed.

use std::collections::{HashMap, VecDeque};
use std::ops::{ControlFlow, RangeInclusive};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::callhook::{self, Regs};
use crate::hle::vehicle::Seat;

/// The build these addresses belong to.
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const INPUT_UPDATE: usize = 0x0223_2ff0;
const INPUT_UPDATE_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xec, 0x48];
const SUBSCRIBE: usize = 0x041c_9310;
const SUBSCRIBE_PROLOGUE: [u8; 8] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x20, 0x80];
const LOCK_FN: usize = 0x0000_4b40;
const LOCK_FN_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
const UNLOCK_FN: usize = 0x04d9_dab0;
const UNLOCK_FN_PROLOGUE: [u8; 6] = [0x48, 0x8b, 0x01, 0xff, 0x49, 0x10];
const GAME_ALLOC: usize = 0x04d9_c140;
const GAME_ALLOC_PROLOGUE: [u8; 6] = [0x48, 0x89, 0xc8, 0x48, 0x89, 0xd1];
const MAP_FIND_INSERT: usize = 0x0509_1ff0;
const MAP_FIND_INSERT_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
const LIST_APPEND: usize = 0x001d_69d0;
const LIST_APPEND_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
const MAPPING_CTOR: usize = 0x0140_5630;
const MAPPING_CTOR_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x53, 0x48];
const MAPPING_SET_ACTIVE: usize = 0x001d_6990;
const MAPPING_SET_ACTIVE_PROLOGUE: [u8; 6] = [0x88, 0x51, 0x41, 0x8b, 0x41, 0x1c];
const KBM_SET_SOURCE: usize = 0x00a7_5a50;
const KBM_SET_SOURCE_PROLOGUE: [u8; 7] = [0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x70];

/// The control system's globals.
const SYSTEM_LOCK: usize = 0x0ab7_7b98;
const CONTROLS_COUNT: usize = 0x0ab7_7bd4;
const SOURCES_CAP: usize = 0x0ab7_7e80;
const SUB_SLOTS: usize = 0x0ab7_a0c0;
const KBM_DEVICE: usize = 0x09ab_1bc0;

/// A control: its mappings (count at +4, list at +8), its hash (+0x128)
/// and its flags (+0x158), whose bit 1 `DISABLE_CONTROL_ACTION` clears.
const CONTROL_SIZE: usize = 0x160;
const CONTROL_HASH: usize = 0x128;
const CONTROL_FLAGS: usize = 0x158;
const CONTROL_ENABLED: u8 = 0x02;

/// Mapping classes (vtable offsets).
const CLASS_PLAIN: u64 = 0x065b_4c80;
const CLASS_STEPS: u64 = 0x065b_4e00;
const CLASS_THRESHOLD: u64 = 0x065b_4f20;

/// No second source, in a 12-byte source entry.
const NO_SOURCE: u32 = 0xf000;
/// The pad's sources; its sticks are the last four.
const PAD_SOURCES: RangeInclusive<u32> = 0x3000..=0x3013;
const STICKS: RangeInclusive<u32> = 0x3010..=0x3013;
const RIGHT_STICK: RangeInclusive<u32> = 0x3012..=0x3013;
/// The sources fed here: a button per slot, and a second source per slot
/// for the step and threshold mappings (clear of the cursor's 0x1040).
const BUTTON_SRC: u32 = 0x1020;
const COMBO_SRC: u32 = 0x2200;

/// New mappings are looked for every this many frames.
const SCAN_FRAMES: u32 = 30;

/// Rockstar's one-at-a-time hash of a control's name (case ignored).
const fn joaat(name: &str) -> u32 {
    let bytes = name.as_bytes();
    let mut h: u32 = 0;
    let mut i = 0;
    while i < bytes.len() {
        h = h.wrapping_add(bytes[i].to_ascii_lowercase() as u32);
        h = h.wrapping_add(h << 10);
        h ^= h >> 6;
        i += 1;
    }
    h = h.wrapping_add(h << 3);
    h ^= h >> 11;
    h.wrapping_add(h << 15)
}

const JUMP: u32 = joaat("INPUT_JUMP");
/// The radio station list, which also takes the right stick from the camera.
const RADIO_STICK: u32 = 0x69cf_4b1f;

/// Right-stick controls of minigames that want a steady stick.
const MINIGAME_STICK: &[u32] = &[
    joaat("INPUT_LOCKPICK_RIGHT_LR"),
    joaat("INPUT_LOCKPICK_RIGHT_UD"),
    joaat("INPUT_LOCKPICK_LR"),
    joaat("INPUT_LOCKPICK_UD"),
    joaat("INPUT_LOCKPICK_X"),
    joaat("INPUT_LOCKPICK_Y"),
    joaat("INPUT_LOCKPICK_AXIS_X"),
    joaat("INPUT_LOCKPICK_AXIS_Y"),
    joaat("INPUT_LOCKPICK_ROTATE_X"),
    joaat("INPUT_LOCKPICK_ROTATE_Y"),
    joaat("INPUT_SLIMJIM_LR"),
    joaat("INPUT_SLIMJIM_UD"),
    joaat("INPUT_SLIMJIM_RIGHT_LR"),
    joaat("INPUT_SLIMJIM_RIGHT_UD"),
    joaat("INPUT_SLIMJIM_X"),
    joaat("INPUT_SLIMJIM_Y"),
    joaat("INPUT_VEH_LOCKPICK_LR"),
    joaat("INPUT_VEH_LOCKPICK_UD"),
    joaat("INPUT_VEH_LOCKPICK_RIGHT_LR"),
    joaat("INPUT_VEH_LOCKPICK_RIGHT_UD"),
    joaat("INPUT_VEH_SLIMJIM_LR"),
    joaat("INPUT_VEH_SLIMJIM_UD"),
    joaat("INPUT_VEH_HOTWIRE_LR"),
    joaat("INPUT_VEH_HOTWIRE_UD"),
    joaat("INPUT_VEH_HOTWIRE_RIGHT_LR"),
    joaat("INPUT_VEH_HOTWIRE_RIGHT_UD"),
    joaat("INPUT_VEHICLE_LOCKPICK_LR"),
    joaat("INPUT_VEHICLE_LOCKPICK_UD"),
    joaat("INPUT_CARJACK_LR"),
    joaat("INPUT_CARJACK_UD"),
    joaat("INPUT_HIJACK_LR"),
    joaat("INPUT_HIJACK_UD"),
    joaat("INPUT_DOOR_LOCKPICK_LR"),
    joaat("INPUT_DOOR_LOCKPICK_UD"),
    joaat("INPUT_HOTWIRE_RIGHT_LR"),
    joaat("INPUT_HOTWIRE_RIGHT_UD"),
    joaat("INPUT_HOTWIRE_LR"),
    joaat("INPUT_HOTWIRE_UD"),
    joaat("INPUT_SAFE_CRACK_LR"),
    joaat("INPUT_SAFE_CRACK_UD"),
    joaat("INPUT_SAFE_DIAL_LR"),
    joaat("INPUT_SAFE_DIAL_UD"),
    joaat("INPUT_MINIGAME_FISHING_RIGHT_AXIS_X"),
    joaat("INPUT_MINIGAME_FISHING_RIGHT_AXIS_Y"),
    joaat("INPUT_MINIGAME_ROTATE_RIGHT_STICK_X"),
    joaat("INPUT_MINIGAME_ROTATE_RIGHT_STICK_Y"),
    joaat("INPUT_MINIGAME_RIGHT_AXIS_X"),
    joaat("INPUT_MINIGAME_RIGHT_AXIS_Y"),
    joaat("INPUT_MINIGAME_RIGHT_LR"),
    joaat("INPUT_MINIGAME_RIGHT_UD"),
    joaat("INPUT_MINIGAME_RIGHT_STICK_X"),
    joaat("INPUT_MINIGAME_RIGHT_STICK_Y"),
    joaat("INPUT_MINIGAME_RIGHT_X"),
    joaat("INPUT_MINIGAME_RIGHT_Y"),
    joaat("INPUT_MINIGAME_STICK_LR"),
    joaat("INPUT_MINIGAME_STICK_UD"),
    // The van's slim jim break-in (names unknown): it disables `INPUT_LOOK_LR` /
    // `INPUT_LOOK_UD` but leaves `INPUT_LOOK_*_ONLY` enabled.
    0x8ca2_e22a,
    0xbba2_a415,
];

/// The camera's right-stick controls. None of them enabled while another
/// right-stick control is: the title gave the stick to a minigame, named
/// here or not.
const CAMERA_STICK: &[u32] = &[
    joaat("INPUT_LOOK_LR"),
    joaat("INPUT_LOOK_UD"),
    joaat("INPUT_LOOK_UP_ONLY"),
    joaat("INPUT_LOOK_DOWN_ONLY"),
    joaat("INPUT_LOOK_LEFT_ONLY"),
    joaat("INPUT_LOOK_RIGHT_ONLY"),
    joaat("INPUT_VEH_LOOK_LR"),
    joaat("INPUT_VEH_LOOK_UD"),
    joaat("INPUT_VEH_GUN_LR"),
    joaat("INPUT_VEH_GUN_UD"),
    joaat("INPUT_VEH_TURRET_LR"),
    joaat("INPUT_VEH_TURRET_UD"),
    joaat("INPUT_VEH_SUB_TURN_LR"),
    joaat("INPUT_VEH_SUB_PITCH_UD"),
    joaat("INPUT_AIM_LOOK_LR"),
    joaat("INPUT_AIM_LOOK_UD"),
];

/// The actions' slots, a bit each in [`update`]'s `held`.
const NEXT_WEAPON: usize = 0;
const PREV_WEAPON: usize = 1;
const NEXT_ITEM: usize = 2;
const PREV_ITEM: usize = 3;
pub(crate) const HEADLIGHTS: u32 = 1 << 4;
pub(crate) const QUICK_THROW: u32 = 1 << 5;
pub(crate) const SWITCH_SHOULDER: u32 = 1 << 6;
pub(crate) const DIVE: u32 = 1 << 7;
pub(crate) const VEHICLE_AIM: u32 = 1 << 8;
const SLOTS: usize = 9;

/// The title's mapped controls each slot drives.
const PATCHED: [(u32, usize); 10] = [
    (joaat("INPUT_HUD_QUICK_SELECT_NEXT_ITEM"), NEXT_ITEM),
    (joaat("INPUT_HUD_QUICK_SELECT_PREV_ITEM"), PREV_ITEM),
    (joaat("INPUT_VEH_HEADLIGHT_NEXT"), 4),
    (joaat("INPUT_QUICK_THROW_AIM"), 5),
    (joaat("INPUT_DETONATE"), 5),
    (joaat("INPUT_SCOPED_DETONATE"), 5),
    (joaat("INPUT_SWITCH_SHOULDER"), 6),
    (joaat("INPUT_DIVE"), 7),
    (joaat("INPUT_VEH_CAR_AIM"), 8),
    (joaat("INPUT_VEH_BOAT_AIM"), 8),
];

/// The PC-only controls, which the console build leaves unmapped: created here.
const CREATED: [(u32, usize); 2] =
    [(joaat("INPUT_NEXT_WEAPON"), NEXT_WEAPON), (joaat("INPUT_PREV_WEAPON"), PREV_WEAPON)];

fn slot_of(hash: u32) -> Option<usize> {
    PATCHED.iter().find(|&&(h, _)| h == hash).map(|&(_, slot)| slot)
}

fn ptr_ok(at: u64) -> bool {
    at >= 0x1_0000 && (at >> 47) == 0 && (at & 3) == 0
}

/// Reads a `T` at `at`.
///
/// # Safety
/// `at` is readable.
unsafe fn read<T: Copy>(at: u64) -> T {
    // SAFETY: the caller's promise.
    unsafe { (at as *const T).read_unaligned() }
}

// --- The wheel: each notch a press of 100 ms, then 60 ms let go. -------------

const WHEEL_DELTA: i32 = 120;
const WHEEL_HOLD_MS: u64 = 100;
const WHEEL_GAP_MS: u64 = 60;
const WHEEL_QUEUE_MAX: usize = 8;

#[derive(Default)]
struct Wheel {
    /// Delta short of a whole notch.
    rest: i32,
    /// The slots of the notches waiting.
    queue: VecDeque<usize>,
    /// The slot pressed now, until when (ms).
    pressed: Option<(usize, u64)>,
    /// No new press before this (ms).
    free_at: u64,
}

impl Wheel {
    /// A delta (positive: up, the previous weapon), on the weapon wheel or
    /// not. A turn the other way drops what was left of the last one.
    fn scroll(&mut self, delta: i32, hud: bool) {
        if delta == 0 {
            return;
        }
        let slot = match (delta > 0, hud) {
            (true, false) => PREV_WEAPON,
            (false, false) => NEXT_WEAPON,
            (true, true) => PREV_ITEM,
            (false, true) => NEXT_ITEM,
        };
        if self.rest != 0 && (delta < 0) != (self.rest < 0) {
            self.rest = 0;
        }
        if self.queue.front().is_some_and(|&s| s != slot) {
            self.queue.clear();
        }
        self.rest = self.rest.saturating_add(delta);
        let notches = (self.rest / WHEEL_DELTA).unsigned_abs() as usize;
        self.rest %= WHEEL_DELTA;
        for _ in 0..notches.min(WHEEL_QUEUE_MAX - self.queue.len().min(WHEEL_QUEUE_MAX)) {
            self.queue.push_back(slot);
        }
    }

    /// The slot pressed at `ms`, if any.
    fn poll(&mut self, ms: u64) -> Option<usize> {
        if let Some((slot, until)) = self.pressed {
            if ms < until {
                return Some(slot);
            }
            self.pressed = None;
            self.free_at = until + WHEEL_GAP_MS;
        }
        if ms >= self.free_at
            && let Some(slot) = self.queue.pop_front()
        {
            self.pressed = Some((slot, ms + WHEEL_HOLD_MS));
            return Some(slot);
        }
        None
    }
}

fn wheel() -> std::sync::MutexGuard<'static, Wheel> {
    static WHEEL: Mutex<Wheel> = Mutex::new(Wheel {
        rest: 0,
        queue: VecDeque::new(),
        pressed: None,
        free_at: 0,
    });
    WHEEL.lock().unwrap_or_else(|e| e.into_inner())
}

fn now_ms() -> u64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_millis() as u64
}

// --- State -------------------------------------------------------------------

static BASE: AtomicUsize = AtomicUsize::new(0);
static SUBSCRIBED: AtomicBool = AtomicBool::new(false);
static FRAME: AtomicU32 = AtomicU32::new(0);
static RESCAN: AtomicBool = AtomicBool::new(false);
/// The actions held now (slot bits), from the mouse-and-keyboard poll.
static HELD: AtomicU32 = AtomicU32::new(0);
/// The slots with a patched or created plain mapping, and those with a step
/// or threshold mapping.
static USES_BUTTON: AtomicU32 = AtomicU32::new(0);
static USES_COMBO: AtomicU32 = AtomicU32::new(0);
/// The slots last sent down, per source kind.
static SENT_BUTTON: AtomicU32 = AtomicU32::new(0);
static SENT_COMBO: AtomicU32 = AtomicU32::new(0);
static CONTEXT: AtomicU8 = AtomicU8::new(Context::Idle as u8);

/// Who has the right stick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Context {
    Idle,
    Minigame,
    Radio,
}

/// The input-update thread's own state (a lock for soundness only).
#[derive(Default)]
struct Engine {
    /// The control count the indices below were found for.
    controls: usize,
    minigame: Vec<u16>,
    camera: Vec<u16>,
    jump: Option<u16>,
    /// Mapping to the set patched in, so each is patched once and a mapping
    /// the title gave a fresh set is patched again.
    patched: HashMap<u64, u64>,
    /// The created mappings and their slots.
    created: Vec<(u64, usize)>,
    /// The fed sources are in the title's source map.
    registered: bool,
}

fn engine() -> std::sync::MutexGuard<'static, Engine> {
    static ENGINE: OnceLock<Mutex<Engine>> = OnceLock::new();
    ENGINE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

// --- What the mouse-and-keyboard poll calls -----------------------------------

/// The actions held now ([`HEADLIGHTS`] .. [`VEHICLE_AIM`]); out of the
/// world (`in_world` false) nothing is, and the wheel's notches are dropped.
pub(crate) fn update(in_world: bool, held: u32) {
    HELD.store(if in_world { held } else { 0 }, Ordering::Relaxed);
    if !in_world && BASE.load(Ordering::Relaxed) != 0 {
        *wheel() = Wheel::default();
    }
}

/// Takes a wheel delta for weapon cycling (`hud`: on the weapon wheel);
/// false while the title has no mapping for it here.
pub(crate) fn scroll(delta: i32, hud: bool) -> bool {
    let slots = if hud { 1 << NEXT_ITEM | 1 << PREV_ITEM } else { 1 << NEXT_WEAPON | 1 << PREV_WEAPON };
    if !SUBSCRIBED.load(Ordering::Relaxed) || (USES_BUTTON.load(Ordering::Relaxed) | USES_COMBO.load(Ordering::Relaxed)) & slots != slots {
        return false;
    }
    wheel().scroll(delta, hud);
    true
}

/// Whether the title's own headlights control is fed here, so the
/// `headlights` key need not press the pad's X.
pub(crate) fn feeds_headlights() -> bool {
    SUBSCRIBED.load(Ordering::Relaxed) && (USES_BUTTON.load(Ordering::Relaxed) | USES_COMBO.load(Ordering::Relaxed)) & HEADLIGHTS != 0
}

/// Whether a minigame has the right stick (the radio station list too, on
/// foot; in a vehicle it keeps the free stick).
pub(crate) fn right_stick_minigame(seat: impl FnOnce() -> Seat) -> bool {
    match CONTEXT.load(Ordering::Acquire) {
        c if c == Context::Minigame as u8 => true,
        c if c == Context::Radio as u8 => seat() == Seat::None,
        _ => false,
    }
}

// --- The hook ----------------------------------------------------------------

/// Hooks the title's input update when mouse and keyboard is on and the
/// image is build 1.0.2.1.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize) {
    if !crate::hle::modules::gameinput::mouse::mnk_enabled() || !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return;
    }
    let checks: [(usize, &[u8]); 10] = [
        (INPUT_UPDATE, &INPUT_UPDATE_PROLOGUE),
        (SUBSCRIBE, &SUBSCRIBE_PROLOGUE),
        (LOCK_FN, &LOCK_FN_PROLOGUE),
        (UNLOCK_FN, &UNLOCK_FN_PROLOGUE),
        (GAME_ALLOC, &GAME_ALLOC_PROLOGUE),
        (MAP_FIND_INSERT, &MAP_FIND_INSERT_PROLOGUE),
        (LIST_APPEND, &LIST_APPEND_PROLOGUE),
        (MAPPING_CTOR, &MAPPING_CTOR_PROLOGUE),
        (MAPPING_SET_ACTIVE, &MAPPING_SET_ACTIVE_PROLOGUE),
        (KBM_SET_SOURCE, &KBM_SET_SOURCE_PROLOGUE),
    ];
    for (rva, expected) in checks {
        // SAFETY: the caller's promise: the image is mapped.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, expected.len()) };
        if found != expected {
            tracing::warn!(rva = format_args!("{rva:#x}"), "native actions: a function differs; not installed");
            return;
        }
    }
    BASE.store(base, Ordering::Release);
    // SAFETY: the caller's promise; `hook_entry` checks the prologue again.
    match unsafe { callhook::hook_entry(base + INPUT_UPDATE, &INPUT_UPDATE_PROLOGUE, input_update) } {
        Ok(()) => tracing::info!("native actions: input update hooked"),
        Err(e) => {
            BASE.store(0, Ordering::Release);
            tracing::warn!(error = %e, "native actions: input update not hooked");
        }
    }
}

/// The title's input update (its own thread), on entry.
unsafe extern "C" fn input_update(_regs: *mut Regs) {
    let base = BASE.load(Ordering::Acquire);
    if base == 0 {
        return;
    }
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: the addresses of `BUILD`, checked at install, on the title's input thread.
        unsafe {
            subscribe_keyboard(base);
            let scan = RESCAN.swap(false, Ordering::AcqRel) || FRAME.fetch_add(1, Ordering::Relaxed) % SCAN_FRAMES == 0;
            let lock: extern "win64" fn(usize) = std::mem::transmute(base + LOCK_FN);
            let unlock: extern "win64" fn(usize) = std::mem::transmute(base + UNLOCK_FN);
            lock(base + SYSTEM_LOCK);
            let mut st = engine();
            find_controls(base, &mut st);
            let context = stick_context(source_map(base), controls(base), &st.minigame, &st.camera);
            if context as u8 != CONTEXT.swap(context as u8, Ordering::Release) {
                tracing::debug!(?context, "native actions: right stick");
            }
            if SUBSCRIBED.load(Ordering::Acquire) {
                if scan {
                    bind(base, &mut st);
                }
                sync_created(base, &st);
            }
            drop(st);
            unlock(base + SYSTEM_LOCK);
            if SUBSCRIBED.load(Ordering::Acquire) {
                feed(base);
            }
        }
    });
}

/// Subscribes the control system to the keyboard-and-mouse device (index 0)
/// once a pad (1..0x20) has one of its 8 slots and a slot is free.
unsafe fn subscribe_keyboard(base: usize) {
    // SAFETY: the caller's promise.
    let slots: [u8; 8] = std::array::from_fn(|n| unsafe { read((base + SUB_SLOTS + n * 0x30 + 0x28) as u64) });
    let pad = slots.iter().any(|s| (1..0x20).contains(s));
    if pad && slots.contains(&0) {
        if !SUBSCRIBED.swap(true, Ordering::AcqRel) {
            RESCAN.store(true, Ordering::Release);
            tracing::info!("native actions: keyboard subscribed");
        }
        return;
    }
    if SUBSCRIBED.swap(false, Ordering::AcqRel) {
        SENT_BUTTON.store(0, Ordering::Relaxed);
        SENT_COMBO.store(0, Ordering::Relaxed);
    }
    if pad {
        // SAFETY: the caller's promise; the title's subscribe is idempotent.
        let subscribe: extern "win64" fn(u8) = unsafe { std::mem::transmute(base + SUBSCRIBE) };
        subscribe(0);
    }
}

// --- Reading the control system ----------------------------------------------

/// The controls array: its count and address.
unsafe fn controls(base: usize) -> (usize, u64) {
    let at = (base + CONTROLS_COUNT) as u64;
    // SAFETY: the caller's promise.
    let (count, ptr) = unsafe { (read::<u32>(at) as usize, read::<u64>(at + 4)) };
    if count == 0 || count >= 100_000 || !ptr_ok(ptr) { (0, 0) } else { (count, ptr) }
}

/// The source map: its group count and address.
unsafe fn source_map(base: usize) -> (usize, u64) {
    let at = (base + SOURCES_CAP) as u64;
    // SAFETY: the caller's promise.
    let (groups, ptr) = unsafe { ((read::<u32>(at) & 0x0fff_ffff) as usize, read::<u64>(at + 8)) };
    if groups == 0 || groups >= 4096 || !ptr_ok(ptr) { (0, 0) } else { (groups, ptr) }
}

/// The controls' indices (a mapping names its control by a `u16`).
fn indices((count, _): (usize, u64)) -> std::ops::Range<u16> {
    0..u16::try_from(count).unwrap_or(u16::MAX)
}

unsafe fn control_hash((count, ptr): (usize, u64), ctl: u16) -> Option<u32> {
    // SAFETY: the caller's promise: `ptr` holds `count` controls.
    (usize::from(ctl) < count).then(|| unsafe { read(ptr + (usize::from(ctl) * CONTROL_SIZE + CONTROL_HASH) as u64) })
}

/// Whether the title has not disabled `ctl` (unknown controls are enabled).
unsafe fn control_enabled((count, ptr): (usize, u64), ctl: u16) -> bool {
    // SAFETY: the caller's promise.
    usize::from(ctl) >= count
        || unsafe { read::<u8>(ptr + (usize::from(ctl) * CONTROL_SIZE + CONTROL_FLAGS) as u64) } & CONTROL_ENABLED != 0
}

/// A mapping's control and whether it is active.
unsafe fn mapping(m: u64) -> (u16, bool) {
    // SAFETY: the caller's promise: `m` is a mapping.
    unsafe { (read(m + 0x18), read::<u8>(m + 0x41) == 1) }
}

/// Calls `each` with every mapping listed (lists A and B) under a source of
/// `keys` in the source map, until it breaks.
unsafe fn each_mapping(
    (groups, gptr): (usize, u64),
    keys: RangeInclusive<u32>,
    mut each: impl FnMut(u64) -> ControlFlow<()>,
) -> ControlFlow<()> {
    for g in 0..groups {
        let block = gptr + (g * 0x790) as u64;
        for j in 0..16u64 {
            // SAFETY: the caller's promise: the map's groups are readable.
            if unsafe { read::<u8>(block + j) } >= 0x80 {
                continue;
            }
            let record = block + 0x10 + j * 0x78;
            if !keys.contains(&unsafe { read::<u32>(record) }) {
                continue;
            }
            for (count, list) in [(0x0c, 0x10), (0x1c, 0x20)] {
                let (n, p) = unsafe { (read::<u32>(record + count) as usize, read::<u64>(record + list)) };
                if n == 0 || n > 256 || !ptr_ok(p) {
                    continue;
                }
                for q in 0..n as u64 {
                    let m = unsafe { read::<u64>(p + q * 8) };
                    if ptr_ok(m) {
                        each(m)?;
                    }
                }
            }
        }
    }
    ControlFlow::Continue(())
}

/// Finds the minigame, camera and jump controls again when the control
/// count changes (once, normally).
unsafe fn find_controls(base: usize, st: &mut Engine) {
    // SAFETY: the caller's promise.
    let all = unsafe { controls(base) };
    if st.controls == all.0 {
        return;
    }
    st.controls = all.0;
    st.minigame.clear();
    st.camera.clear();
    st.jump = None;
    for ctl in indices(all) {
        match unsafe { control_hash(all, ctl) } {
            Some(JUMP) => st.jump = Some(ctl),
            Some(h) if MINIGAME_STICK.contains(&h) => st.minigame.push(ctl),
            Some(h) if CAMERA_STICK.contains(&h) => st.camera.push(ctl),
            _ => {}
        }
    }
}

/// Who has the right stick: a named minigame control active and enabled
/// under it; else, with no camera control enabled there, the radio station
/// list, or any other control.
unsafe fn stick_context(map: (usize, u64), all: (usize, u64), minigame: &[u16], camera: &[u16]) -> Context {
    let mut camera_on = false;
    let mut radio = false;
    let mut other = false;
    let mut found = Context::Idle;
    // SAFETY: the caller's promise.
    let _ = unsafe {
        each_mapping(map, RIGHT_STICK, |m| {
            let (ctl, active) = mapping(m);
            if !active || !control_enabled(all, ctl) {
                return ControlFlow::Continue(());
            }
            if minigame.contains(&ctl) {
                found = Context::Minigame;
                return ControlFlow::Break(());
            }
            if camera.contains(&ctl) {
                camera_on = true;
            } else {
                other = true;
                radio |= control_hash(all, ctl) == Some(RADIO_STICK);
            }
            ControlFlow::Continue(())
        })
    };
    match () {
        _ if found != Context::Idle || camera.is_empty() || camera_on => found,
        _ if radio => Context::Radio,
        _ if other => Context::Minigame,
        _ => Context::Idle,
    }
}

// --- Patching mappings (under the system's lock) ------------------------------

/// The title's source-map insert: the record of `key`, made if missing.
type FindInsert = extern "win64" fn(usize, *mut u8, *const u32) -> usize;
type Append = extern "win64" fn(usize, usize, usize);

/// The value of `key`'s source record (its lists A, B at +0, +0x10).
unsafe fn record(find_insert: FindInsert, base: usize, key: u32) -> Option<u64> {
    let mut out = [0u8; 0x40];
    find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
    let group = u64::from_le_bytes(out[0..8].try_into().ok()?);
    let idx = u64::from(u32::from_le_bytes(out[0xc..0x10].try_into().ok()?));
    if !ptr_ok(group) {
        return None;
    }
    let value = group + (idx >> 4) * 0x790 + (idx & 0xf) * 0x78 + 0x18;
    // SAFETY: the record the title just returned.
    (unsafe { read::<u32>(value - 8) } == key).then_some(value)
}

/// Whether list `list` holds `m` (an unreadable list counts as holding it,
/// so nothing is appended to it).
unsafe fn list_has(list: u64, m: u64) -> bool {
    if !ptr_ok(list) {
        return true;
    }
    // SAFETY: the caller's promise.
    let (n, p) = unsafe { (read::<u32>(list + 4) as usize, read::<u64>(list + 8)) };
    n != 0 && (n > 4096 || !ptr_ok(p) || (0..n as u64).any(|q| unsafe { read::<u64>(p + q * 8) } == m))
}

/// The mappings of the patched controls and of `INPUT_JUMP`: their own
/// lists, and those listed under the pad's sources.
unsafe fn targets(base: usize, all: (usize, u64), jump: Option<u16>) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::with_capacity(64);
    let wanted = |ctl: u16| jump == Some(ctl) || unsafe { control_hash(all, ctl) }.and_then(slot_of).is_some();
    for ctl in indices(all) {
        if !wanted(ctl) {
            continue;
        }
        let at = all.1 + (usize::from(ctl) * CONTROL_SIZE) as u64;
        // SAFETY: the caller's promise.
        let (n, list) = unsafe { (read::<u32>(at + 4) as usize, read::<u64>(at + 8)) };
        if n == 0 || n > 16 || !ptr_ok(list) {
            continue;
        }
        for k in 0..n as u64 {
            let m = unsafe { read::<u64>(list + k * 8) };
            if ptr_ok(m) && !out.contains(&m) {
                out.push(m);
            }
        }
    }
    let _ = unsafe {
        each_mapping(source_map(base), PAD_SOURCES, |m| {
            if wanted(mapping(m).0) && !out.contains(&m) {
                out.push(m);
            }
            ControlFlow::Continue(())
        })
    };
    out
}

/// Lists active mapping `m` under `src` wherever it is listed under one of
/// its pad sources.
unsafe fn mirror_listing(find_insert: FindInsert, append: Append, base: usize, m: u64, entries: &[[u32; 3]], src: u32) {
    // SAFETY: the caller's promise.
    let Some(to) = (unsafe { record(find_insert, base, src) }) else {
        return;
    };
    for &[pad, ..] in entries.iter().filter(|e| PAD_SOURCES.contains(&e[0])) {
        let Some(from) = (unsafe { record(find_insert, base, pad) }) else {
            continue;
        };
        for list in [0, 0x10] {
            if unsafe { list_has(from + list, m) && !list_has(to + list, m) } {
                append(to as usize, (to + list) as usize, m as usize);
            }
        }
    }
}

/// Writes a source set of `entries` into a fresh allocation.
unsafe fn new_set(alloc: extern "win64" fn(usize, usize) -> usize, entries: &[[u32; 3]]) -> Option<u64> {
    let set = alloc(8, 0x10 + entries.len() * 12) as u64;
    if set == 0 {
        return None;
    }
    // SAFETY: the fresh allocation.
    unsafe {
        let n = entries.len() as u32;
        (set as *mut [u32; 2]).write_unaligned([n, n]);
        ((set + 8) as *mut u64).write_unaligned(set + 0x10);
        std::ptr::copy_nonoverlapping(entries.as_ptr().cast::<u8>(), (set + 0x10) as *mut u8, entries.len() * 12);
    }
    Some(set)
}

/// Gives the patched controls' mappings a source of their slot, and makes
/// the PC-only controls' mappings.
unsafe fn bind(base: usize, st: &mut Engine) {
    // SAFETY: the caller's promise: the addresses of `BUILD`, under the system's lock.
    let (alloc, find_insert, append): (extern "win64" fn(usize, usize) -> usize, FindInsert, Append) = unsafe {
        (
            std::mem::transmute(base + GAME_ALLOC),
            std::mem::transmute(base + MAP_FIND_INSERT),
            std::mem::transmute(base + LIST_APPEND),
        )
    };
    // Every fed source first, so the source map does not grow mid-walk.
    if !st.registered {
        for slot in 0..SLOTS as u32 {
            for key in [BUTTON_SRC + slot, COMBO_SRC + slot] {
                let mut out = [0u8; 0x40];
                find_insert(base + SOURCES_CAP, out.as_mut_ptr(), &key);
            }
        }
        st.registered = true;
    }
    let all = unsafe { controls(base) };
    if all.0 == 0 {
        return;
    }
    let targets = unsafe { targets(base, all, st.jump) };
    for &m in &targets {
        let Some(slot) = (unsafe { control_hash(all, mapping(m).0) }).and_then(slot_of) else {
            continue;
        };
        let set = unsafe { read::<u64>(m + 0x10) };
        if !ptr_ok(set) || st.patched.get(&m) == Some(&set) {
            continue;
        }
        let (cap, cnt, ptr) = unsafe { (read::<u32>(set) as usize, read::<u32>(set + 4) as usize, read::<u64>(set + 8)) };
        if cnt == 0 || cnt > 32 || cap < cnt || !ptr_ok(ptr) {
            continue;
        }
        let entries: Vec<[u32; 3]> = (0..cnt as u64).map(|j| unsafe { read(ptr + j * 12) }).collect();
        let active = unsafe { mapping(m).1 };
        let bit = 1 << slot;
        match unsafe { read::<u64>(m) }.wrapping_sub(base as u64) {
            CLASS_PLAIN => {
                // One more entry, the slot's button, with a state of its own.
                let src = BUTTON_SRC + slot as u32;
                if entries.iter().any(|e| e[0] == src || e[1] == src) {
                    st.patched.insert(m, set);
                    USES_BUTTON.fetch_or(bit, Ordering::Release);
                    continue;
                }
                let (states_n, states, results_n, owner) =
                    unsafe { (read::<u32>(m + 0x4c) as usize, read::<u64>(m + 0x50), read::<u32>(m + 0x2c) as usize, read::<u64>(m + 8)) };
                if states_n != cnt || results_n != cnt || !ptr_ok(states) || !ptr_ok(owner) {
                    continue;
                }
                let fresh = u64::from(unsafe { read::<u32>(owner + 0x10) });
                let mode = entries.iter().find(|e| e[0] >= 0x3000 && !STICKS.contains(&e[0])).map_or(0, |e| e[2]);
                let mut grown = entries.clone();
                grown.push([src, NO_SOURCE, mode]);
                let new_states = alloc(8, grown.len() * 8) as u64;
                let Some(grown_set) = (new_states != 0).then(|| unsafe { new_set(alloc, &grown) }).flatten() else {
                    continue;
                };
                // SAFETY: fresh allocations; the states before the set, so
                // the set never has more entries than states. The results
                // (+0x28) are left as they are.
                unsafe {
                    std::ptr::copy_nonoverlapping(states as *const u8, new_states as *mut u8, cnt * 8);
                    ((new_states + cnt as u64 * 8) as *mut u64).write_unaligned(fresh);
                    std::sync::atomic::fence(Ordering::Release);
                    ((m + 0x50) as *mut u64).write_volatile(new_states);
                    ((m + 0x48) as *mut u32).write_volatile(grown.len() as u32);
                    ((m + 0x4c) as *mut u32).write_volatile(grown.len() as u32);
                    std::sync::atomic::fence(Ordering::Release);
                    ((m + 0x10) as *mut u64).write_volatile(grown_set);
                }
                if active {
                    unsafe { mirror_listing(find_insert, append, base, m, &entries, src) };
                }
                USES_BUTTON.fetch_or(bit, Ordering::Release);
                st.patched.insert(m, grown_set);
            }
            CLASS_STEPS | CLASS_THRESHOLD => {
                // The same entries (the mapping's stage arrays stay right),
                // the slot's source the second of each pad button's.
                let src = COMBO_SRC + slot as u32;
                if entries.iter().any(|e| e[1] == src) {
                    st.patched.insert(m, set);
                    USES_COMBO.fetch_or(bit, Ordering::Release);
                    continue;
                }
                let mut paired = entries.clone();
                let mut changed = false;
                for e in &mut paired {
                    if e[1] == NO_SOURCE && e[0] >= 0x3000 && !STICKS.contains(&e[0]) {
                        e[1] = src;
                        changed = true;
                    }
                }
                let Some(paired_set) = changed.then(|| unsafe { new_set(alloc, &paired) }).flatten() else {
                    continue;
                };
                // SAFETY: a fresh allocation, published after it is written.
                unsafe {
                    std::sync::atomic::fence(Ordering::Release);
                    ((m + 0x10) as *mut u64).write_volatile(paired_set);
                }
                if active {
                    unsafe { mirror_listing(find_insert, append, base, m, &entries, src) };
                }
                USES_COMBO.fetch_or(bit, Ordering::Release);
                st.patched.insert(m, paired_set);
            }
            _ => {}
        }
    }

    // The PC-only controls, once, in `INPUT_JUMP`'s context (an active one first).
    let Some(jump) = st.jump.filter(|_| st.created.len() < CREATED.len()) else {
        return;
    };
    let mut anchor: Option<(u64, u8)> = None;
    for &m in &targets {
        let (ctl, active) = unsafe { mapping(m) };
        let owner = unsafe { read::<u64>(m + 8) };
        if ctl == jump && ptr_ok(owner) && (anchor.is_none() || active) {
            anchor = Some((owner, unsafe { read::<u8>(m + 0x1a) }));
            if active {
                break;
            }
        }
    }
    let Some((context, stamp)) = anchor else {
        return;
    };
    let ctor: extern "win64" fn(usize, usize, *const u8) -> usize = unsafe { std::mem::transmute(base + MAPPING_CTOR) };
    for (hash, slot) in CREATED {
        if st.created.iter().any(|&(_, s)| s == slot) {
            continue;
        }
        let Some(ctl) = indices(all).find(|&c| unsafe { control_hash(all, c) } == Some(hash)) else {
            continue;
        };
        // Only where the console build left the control unmapped.
        if unsafe { read::<u32>(all.1 + (usize::from(ctl) * CONTROL_SIZE) as u64 + 4) } != 0 {
            continue;
        }
        let Some(set) = (unsafe { new_set(alloc, &[[BUTTON_SRC + slot as u32, NO_SOURCE, 0]]) }) else {
            continue;
        };
        let id = [ctl as u8, (ctl >> 8) as u8, stamp, 0];
        let m = ctor(context as usize, set as usize, id.as_ptr()) as u64;
        if ptr_ok(m) {
            USES_BUTTON.fetch_or(1 << slot, Ordering::Release);
            st.created.push((m, slot));
        }
    }
    if st.created.len() == CREATED.len() {
        tracing::info!(patched = st.patched.len(), "native actions: weapon cycling mapped");
    }
}

/// Keeps the created mappings active while `INPUT_JUMP` is, and listed
/// under their sources then.
unsafe fn sync_created(base: usize, st: &Engine) {
    let Some(jump) = st.jump.filter(|_| !st.created.is_empty()) else {
        return;
    };
    // SAFETY: the caller's promise.
    let all = unsafe { controls(base) };
    if usize::from(jump) >= all.0 {
        return;
    }
    let at = all.1 + (usize::from(jump) * CONTROL_SIZE) as u64;
    let (n, list) = unsafe { (read::<u32>(at + 4) as usize, read::<u64>(at + 8)) };
    let mut jump_active = n > 0
        && n <= 16
        && ptr_ok(list)
        && (0..n as u64).any(|k| {
            let m = unsafe { read::<u64>(list + k * 8) };
            ptr_ok(m) && unsafe { mapping(m).1 }
        });
    if !jump_active {
        jump_active = unsafe {
            each_mapping(source_map(base), PAD_SOURCES, |m| {
                if mapping(m) == (jump, true) { ControlFlow::Break(()) } else { ControlFlow::Continue(()) }
            })
        }
        .is_break();
    }
    let (set_active, find_insert, append): (extern "win64" fn(usize, u8), FindInsert, Append) = unsafe {
        (
            std::mem::transmute(base + MAPPING_SET_ACTIVE),
            std::mem::transmute(base + MAP_FIND_INSERT),
            std::mem::transmute(base + LIST_APPEND),
        )
    };
    for &(m, slot) in &st.created {
        if unsafe { mapping(m).1 } != jump_active {
            set_active(m as usize, u8::from(jump_active));
        }
        if jump_active
            && let Some(value) = unsafe { record(find_insert, base, BUTTON_SRC + slot as u32) }
            && !unsafe { list_has(value, m) }
        {
            append(value as usize, value as usize, m as usize);
        }
    }
}

/// Sends the slots' sources to the keyboard-and-mouse device as they change.
unsafe fn feed(base: usize) {
    let wheel = wheel().poll(now_ms()).map_or(0, |slot| 1 << slot);
    let held = HELD.load(Ordering::Relaxed) | wheel;
    // SAFETY: the caller's promise.
    let set: extern "win64" fn(usize, *mut f32, u32, *const u32, f32) = unsafe { std::mem::transmute(base + KBM_SET_SOURCE) };
    for (uses, sent, src, down_flags, up_flags) in
        [(&USES_BUTTON, &SENT_BUTTON, BUTTON_SRC, 7u32, 0xbu32), (&USES_COMBO, &SENT_COMBO, COMBO_SRC, 3, 3)]
    {
        let changed = (held ^ sent.load(Ordering::Relaxed)) & uses.load(Ordering::Acquire);
        for slot in (0..SLOTS as u32).filter(|s| changed & 1 << s != 0) {
            let down = held & 1 << slot != 0;
            let mut state = if down { 0.0f32 } else { 1.0 };
            set(base + KBM_DEVICE, &mut state, src + slot, if down { &down_flags } else { &up_flags }, if down { 1.0 } else { 0.0 });
            sent.fetch_xor(1 << slot, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn control_hashes_are_the_titles() {
        assert_eq!(joaat("INPUT_NEXT_WEAPON"), 0xfd0f_0c2c);
        assert_eq!(joaat("INPUT_PREV_WEAPON"), 0xcc10_75a7);
        assert_eq!(JUMP, 0xd9d0_e1c0);
        assert_eq!(joaat("INPUT_HUD_QUICK_SELECT_NEXT_ITEM"), 0x1dfc_62af);
        assert_eq!(joaat("INPUT_VEH_HEADLIGHT_NEXT"), 0xde54_e22b);
        assert_eq!(joaat("INPUT_SWITCH_SHOULDER"), 0x827e_9ee8);
        assert_eq!(joaat("INPUT_DIVE"), 0x0605_2d11);
        assert_eq!(joaat("INPUT_VEH_BOAT_AIM"), 0x92f5_f01e);
        assert!(MINIGAME_STICK.contains(&0xbd20_44f6)); // INPUT_LOCKPICK_RIGHT_LR
        assert!(MINIGAME_STICK.contains(&0x4fd4_e558)); // INPUT_MINIGAME_FISHING_RIGHT_AXIS_X
        assert_eq!(joaat("input_next_weapon"), joaat("INPUT_NEXT_WEAPON"));
        // The slots' bits.
        for (hash, slot) in PATCHED {
            assert_eq!(slot_of(hash), Some(slot));
        }
        assert_eq!(slot_of(joaat("INPUT_VEH_HEADLIGHT_NEXT")), Some(HEADLIGHTS.trailing_zeros() as usize));
        assert_eq!(slot_of(joaat("INPUT_QUICK_THROW_AIM")), Some(QUICK_THROW.trailing_zeros() as usize));
        assert_eq!(slot_of(joaat("INPUT_SWITCH_SHOULDER")), Some(SWITCH_SHOULDER.trailing_zeros() as usize));
        assert_eq!(slot_of(joaat("INPUT_DIVE")), Some(DIVE.trailing_zeros() as usize));
        assert_eq!(slot_of(joaat("INPUT_VEH_CAR_AIM")), Some(VEHICLE_AIM.trailing_zeros() as usize));
        assert_eq!(VEHICLE_AIM.trailing_zeros() as usize, SLOTS - 1);
    }

    #[test]
    fn a_notch_presses_100_ms_then_lets_go_60_ms() {
        let mut w = Wheel::default();
        w.scroll(-240, false);
        assert_eq!(w.poll(1000), Some(NEXT_WEAPON));
        assert_eq!(w.poll(1099), Some(NEXT_WEAPON));
        assert_eq!(w.poll(1100), None);
        assert_eq!(w.poll(1159), None);
        assert_eq!(w.poll(1160), Some(NEXT_WEAPON));
        assert_eq!(w.poll(1260), None);
        // A turn the other way drops the notches left.
        w.scroll(-360, false);
        w.scroll(120, false);
        assert_eq!(w.poll(1400), Some(PREV_WEAPON));
        assert_eq!(w.poll(1600), None);
        // On the weapon wheel, its items.
        w.scroll(120, true);
        assert_eq!(w.poll(2000), Some(PREV_ITEM));
        // Half notches add up.
        w.scroll(-60, true);
        w.scroll(-60, true);
        assert_eq!(w.poll(3000), Some(NEXT_ITEM));
    }

    #[repr(C, align(8))]
    struct Block<const N: usize>([u8; N]);

    fn put<T: Copy, const N: usize>(b: &mut Block<N>, at: usize, v: T) {
        // SAFETY: inside the block (slices check the bounds).
        unsafe { b.0[at..at + size_of::<T>()].as_mut_ptr().cast::<T>().write_unaligned(v) };
    }

    #[test]
    fn the_right_stick_is_a_minigames_when_its_control_is_active() {
        let mut m = Block([0u8; 0x60]);
        let lockpick: u16 = 0x3d;
        put(&mut m, 0x18, lockpick);
        let list = [std::ptr::addr_of!(m) as u64];
        let mut group = Block([0xffu8; 0x790]);
        // Slot 2: `RIGHT_X`, list A holding the mapping.
        group.0[2] = 1;
        let rec = 0x10 + 2 * 0x78;
        put(&mut group, rec, 0x3012u32);
        put(&mut group, rec + 0x0c, 1u32);
        put(&mut group, rec + 0x10, list.as_ptr() as u64);
        put(&mut group, rec + 0x1c, 0u32);
        let map = (1, std::ptr::addr_of!(group) as u64);
        let none = (0, 0);
        let ctx = |minigame: &[u16], camera: &[u16]| unsafe { stick_context(map, none, minigame, camera) };

        assert_eq!(ctx(&[lockpick], &[7]), Context::Idle);
        put(&mut m, 0x41, 1u8);
        assert_eq!(ctx(&[lockpick], &[7]), Context::Minigame);
        // The camera's own control: the camera's.
        put(&mut m, 0x18, 7u16);
        assert_eq!(ctx(&[lockpick], &[7]), Context::Idle);
        // An unnamed control with the camera's off: a minigame's.
        put(&mut m, 0x18, 0x2bbu16);
        assert_eq!(ctx(&[lockpick], &[7]), Context::Minigame);
        // No camera controls known: no guess.
        assert_eq!(ctx(&[lockpick], &[]), Context::Idle);
    }

    #[test]
    fn a_camera_control_the_title_disabled_leaves_the_stick_to_a_minigame() {
        #[derive(Clone)]
        #[repr(C, align(8))]
        struct Control([u8; CONTROL_SIZE]);
        let mut controls = vec![Control([0; CONTROL_SIZE]); 16];
        let (cam, script): (u16, u16) = (3, 5);
        controls[3].0[CONTROL_FLAGS] = CONTROL_ENABLED;
        controls[5].0[CONTROL_FLAGS] = CONTROL_ENABLED;
        let mut cam_map = Block([0u8; 0x60]);
        put(&mut cam_map, 0x18, cam);
        put(&mut cam_map, 0x41, 1u8);
        let mut script_map = Block([0u8; 0x60]);
        put(&mut script_map, 0x18, script);
        put(&mut script_map, 0x41, 1u8);
        let list = [std::ptr::addr_of!(cam_map) as u64, std::ptr::addr_of!(script_map) as u64];
        let mut group = Block([0xffu8; 0x790]);
        group.0[0] = 1;
        let rec = 0x10;
        put(&mut group, rec, 0x3013u32);
        put(&mut group, rec + 0x0c, 2u32);
        put(&mut group, rec + 0x10, list.as_ptr() as u64);
        put(&mut group, rec + 0x1c, 0u32);
        let map = (1, std::ptr::addr_of!(group) as u64);
        let all = (controls.len(), controls.as_ptr() as u64);
        let ctx = |minigame: &[u16], camera: &[u16], all| unsafe { stick_context(map, all, minigame, camera) };

        assert_eq!(ctx(&[], &[cam], all), Context::Idle);
        controls[3].0[CONTROL_FLAGS] = 0;
        assert_eq!(ctx(&[], &[cam], all), Context::Minigame);
        // The radio station list's control: the radio's.
        controls[5].0[CONTROL_HASH..CONTROL_HASH + 4].copy_from_slice(&RADIO_STICK.to_le_bytes());
        assert_eq!(ctx(&[], &[cam], all), Context::Radio);
        assert_eq!(ctx(&[script], &[cam], all), Context::Minigame);
        // A camera control the title has not disabled: the camera's.
        controls[3].0[CONTROL_FLAGS] = CONTROL_ENABLED;
        assert_eq!(ctx(&[], &[cam], all), Context::Idle);
    }

    #[test]
    fn the_radio_list_is_a_minigame_on_foot_only() {
        CONTEXT.store(Context::Radio as u8, Ordering::Release);
        assert!(right_stick_minigame(|| Seat::None));
        assert!(!right_stick_minigame(|| Seat::Driver));
        CONTEXT.store(Context::Minigame as u8, Ordering::Release);
        assert!(right_stick_minigame(|| unreachable!()));
        CONTEXT.store(Context::Idle as u8, Ordering::Release);
        assert!(!right_stick_minigame(|| unreachable!()));
    }
}
