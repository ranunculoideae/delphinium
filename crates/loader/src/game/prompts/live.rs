//! Zero-restart Scaleform GFx 4 button-prompt hot-swap engine.
//!
//! Lets the title load its stock Xbox icon movie natively and redirects icon
//! `Render::ShapeMeshProvider` instances on the Scaleform render thread across:
//! - Stock Xbox prompts (uses original `p_orig` directly),
//! - PlayStation prompts (cached once),
//! - PC KeyCaps (cached per `keys_rev`, retiring stale revisions after 8 frames).
//!
//! All 7 Scaleform hook sites are byte-verified before patching any byte; any
//! mismatch refuses live installation atomically and falls back to the static
//! boot-time movie redirect in [`super::hook`].

use std::cell::{Cell, OnceCell, UnsafeCell};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::callhook::{self, Regs};
use crate::LoadedImage;

use super::font::Fonts;
use super::gfx::{ShapeBody, SolidShapeParts};
use super::{LiveHookOffsets, Style, active_style, bound_keys_revision, icon_shape_ids};

/// Expected x86-64 prologues verified before installing live Scaleform hooks (1.0.2.1).
const PROLOGUE_PUSH8: [u8; 12] = [
    0x41, 0x57, // push r15
    0x41, 0x56, // push r14
    0x41, 0x55, // push r13
    0x41, 0x54, // push r12
    0x56, // push rsi
    0x57, // push rdi
    0x55, // push rbp
    0x53, // push rbx
];
const PROLOGUE_TCS_DTOR: [u8; 6] = [
    0x56, // push rsi
    0x57, // push rdi
    0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
];

const SHAPE_DATA_DEFS_BYTES: usize = 0x50;
const SHAPE_FLAG_WITH_STYLE: u8 = 0x10;
const FILL_STYLE_BYTES: usize = 0x10;
const SHAPE_MESH_PROVIDER_BYTES: usize = 0x90;
const TREE_CACHE_SHAPE_BYTES: usize = 0xa0;
const TREE_CACHE_STAT_ID: u32 = 0x47;
const TREE_SHAPE_NODE_DATA_BYTES: usize = 0xa0;
const SF_STRING_FLAG_MASK: usize = 3;
const SF_STRING_TEXT_OFFSET: usize = 0x0c;

const RETIRE_DELAY_FRAMES: u64 = 8;
const MAX_RETIRED_VARIANTS: usize = 16;

#[derive(Clone, Copy)]
struct LiveAddrs {
    global_heap_ptr: usize,
    shape_data_defs_vtable: usize,
    shape_mesh_provider_ctor: usize,
    refcount_add_ref: usize,
    refcount_release: usize,
    tree_cache_shape_ctor: usize,
    tree_cache_shape_update_subtree: usize,
    tree_node_get_data: usize,
    state_bag_get_state: usize,
    tree_cache_root_add_to_update: usize,
    tree_cache_root_flush_updates: usize,
    tree_cache_root_update_tree_data: usize,
}

static LIVE_ADDRS: OnceLock<LiveAddrs> = OnceLock::new();
static LIVE_ACTIVE: AtomicBool = AtomicBool::new(false);
static DESIRED_GEN: AtomicU64 = AtomicU64::new(1);
static APPLIED_GEN: AtomicU64 = AtomicU64::new(0);
static SWAP_COUNT: AtomicU64 = AtomicU64::new(0);
static MIN_ORIG_PROVIDER: AtomicUsize = AtomicUsize::new(usize::MAX);
static MAX_ORIG_PROVIDER: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VariantKey {
    Xbox,
    PlayStation,
    KeyCaps { keys_rev: u64 },
}

impl VariantKey {
    fn resolve(style: Option<Style>, keys_rev: u64) -> Self {
        match style {
            None => Self::Xbox,
            Some(Style::PlayStation) => Self::PlayStation,
            Some(Style::KeyCaps) => Self::KeyCaps { keys_rev },
        }
    }

    const fn signature(self) -> u64 {
        match self {
            Self::Xbox => 1,
            Self::PlayStation => 2,
            Self::KeyCaps { keys_rev } => 3 | (keys_rev.wrapping_add(1) << 2),
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Xbox => "xbox",
            Self::PlayStation => "playstation",
            Self::KeyCaps { .. } => "keycaps",
        }
    }
}

struct RetireQueue<T> {
    items: VecDeque<(u64, T)>,
}

impl<T> RetireQueue<T> {
    fn new() -> Self {
        Self { items: VecDeque::new() }
    }

    fn push(&mut self, current_frame: u64, item: T) -> Option<T> {
        let evicted = if self.items.len() >= MAX_RETIRED_VARIANTS {
            self.items.pop_front().map(|(_, old)| old)
        } else {
            None
        };
        self.items.push_back((current_frame, item));
        evicted
    }

    fn drain_ready(&mut self, current_frame: u64) -> Vec<T> {
        let mut ready = Vec::new();
        while let Some(&(retired_frame, _)) = self.items.front() {
            if current_frame.saturating_sub(retired_frame) >= RETIRE_DELAY_FRAMES {
                if let Some((_, item)) = self.items.pop_front() {
                    ready.push(item);
                }
            } else {
                break;
            }
        }
        ready
    }
}

#[derive(Default)]
struct IconRegistry {
    stock_movie: Option<Box<[u8]>>,
    icon_shapes: HashSet<u16>,
    url_tags: Vec<String>,
    orig_to_shape: HashMap<usize, u16>,
}

static ICON_REGISTRY: Mutex<Option<IconRegistry>> = Mutex::new(None);

fn lock_registry() -> std::sync::MutexGuard<'static, Option<IconRegistry>> {
    ICON_REGISTRY.lock().unwrap_or_else(|e| e.into_inner())
}

/// Native Scaleform `Render::ShapeMeshProvider*` backed by Rust-owned SWF path bytes.
/// `RefCountImpl::Release(provider)` runs in `Drop` BEFORE `_path_bytes` is freed.
struct OwnedShapeProvider {
    provider: usize,
    _path_bytes: Box<[u8]>,
}

impl Drop for OwnedShapeProvider {
    fn drop(&mut self) {
        if self.provider != 0
            && let Some(addrs) = LIVE_ADDRS.get()
        {
            // SAFETY: `self.provider` is a live native `ShapeMeshProvider` owned by us.
            unsafe {
                let release: unsafe extern "system" fn(*mut u8) =
                    std::mem::transmute(addrs.refcount_release);
                release(self.provider as *mut u8);
            }
            self.provider = 0;
        }
    }
}

struct BuiltVariant {
    shapes: HashMap<u16, OwnedShapeProvider>,
}

struct RenderState {
    playstation: Option<BuiltVariant>,
    keycaps: Option<(u64, BuiltVariant)>,
    retired: RetireQueue<BuiltVariant>,
    active_sig: u64,
    active_map: HashMap<usize, usize>,
    synced_orig_count: usize,
    live_nodes: HashMap<usize, u64>,
    display_frame: u64,
}

impl RenderState {
    fn new() -> Self {
        Self {
            playstation: None,
            keycaps: None,
            retired: RetireQueue::new(),
            active_sig: 0,
            active_map: HashMap::new(),
            synced_orig_count: 0,
            live_nodes: HashMap::new(),
            display_frame: 0,
        }
    }
}

static RENDER_STATE: Mutex<Option<RenderState>> = Mutex::new(None);

fn lock_render_state() -> std::sync::MutexGuard<'static, Option<RenderState>> {
    RENDER_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn is_active() -> bool {
    LIVE_ACTIVE.load(Ordering::Acquire)
}

pub(crate) fn mark_dirty() {
    DESIRED_GEN.fetch_add(1, Ordering::Release);
}

pub(crate) fn register_stock_movie(stock_movie: Box<[u8]>, full_url: &str, tag: &str) {
    let Some(shapes) = icon_shape_ids(&stock_movie) else {
        return;
    };
    let shape_count = shapes.len();
    let movie_len = stock_movie.len();
    let mut guard = lock_registry();
    let reg = guard.get_or_insert_with(IconRegistry::default);
    if reg.stock_movie.is_none() {
        reg.stock_movie = Some(stock_movie);
        reg.icon_shapes = shapes;
        tracing::info!(
            bytes = movie_len,
            icon_shapes = shape_count,
            tag,
            "prompts(live): captured stock Xbox icon movie for zero-restart switching"
        );
    }
    for hint in [full_url, tag] {
        if !hint.is_empty() && !reg.url_tags.iter().any(|t| t == hint) {
            reg.url_tags.push(hint.to_owned());
        }
    }
    drop(guard);
    mark_dirty();
}

pub(crate) fn register_icon_url_hint(tag: &str) {
    if tag.is_empty() {
        return;
    }
    let mut guard = lock_registry();
    let reg = guard.get_or_insert_with(IconRegistry::default);
    if !reg.url_tags.iter().any(|t| t == tag) {
        reg.url_tags.push(tag.to_owned());
    }
}

/// Installs all 7 byte-verified Scaleform GFx 4 live hot-swap hooks atomically.
///
/// # Safety
/// `image` must be the mapped and bound title image with no title threads running yet.
pub(crate) unsafe fn install(image: &LoadedImage, offsets: LiveHookOffsets) -> Result<(), String> {
    if LIVE_ACTIVE.load(Ordering::Acquire) {
        return Ok(());
    }
    let base = image.base();
    let code_va = |off: super::CodeOffset, name: &str| -> Result<usize, String> {
        image
            .code_address(off.0)
            .map_err(|e| format!("{name} ({:#x}): {e}", off.0))
    };
    let ptr_va = |off: super::PointerOffset| -> usize { base.wrapping_add(off.0 as usize) };

    let define_call_va = code_va(offsets.define_shape_register_call, "define_shape_register_call")?;
    let define_callee_va = code_va(offsets.define_shape_register_callee, "define_shape_register_callee")?;
    let update_cache_va = code_va(offsets.tree_shape_update_cache, "tree_shape_update_cache")?;
    let update_subtree_va = code_va(offsets.tree_cache_shape_update_subtree, "tree_cache_shape_update_subtree")?;
    let tcs_dtor_va = code_va(offsets.tree_cache_shape_dtor, "tree_cache_shape_dtor")?;
    let sort_key_va = code_va(offsets.build_shape_sort_key, "build_shape_sort_key")?;
    let mesh_key_va = code_va(offsets.create_mesh_key, "create_mesh_key")?;
    let display_va = code_va(offsets.renderer2d_display, "renderer2d_display")?;

    let addrs = LiveAddrs {
        global_heap_ptr: ptr_va(offsets.global_heap_ptr),
        shape_data_defs_vtable: ptr_va(offsets.shape_data_defs_vtable),
        shape_mesh_provider_ctor: code_va(offsets.shape_mesh_provider_ctor, "shape_mesh_provider_ctor")?,
        refcount_add_ref: code_va(offsets.refcount_add_ref, "refcount_add_ref")?,
        refcount_release: code_va(offsets.refcount_release, "refcount_release")?,
        tree_cache_shape_ctor: code_va(offsets.tree_cache_shape_ctor, "tree_cache_shape_ctor")?,
        tree_cache_shape_update_subtree: update_subtree_va,
        tree_node_get_data: code_va(offsets.tree_node_get_data, "tree_node_get_data")?,
        state_bag_get_state: code_va(offsets.state_bag_get_state, "state_bag_get_state")?,
        tree_cache_root_add_to_update: code_va(offsets.tree_cache_root_add_to_update, "tree_cache_root_add_to_update")?,
        tree_cache_root_flush_updates: code_va(offsets.tree_cache_root_flush_updates, "tree_cache_root_flush_updates")?,
        tree_cache_root_update_tree_data: code_va(offsets.tree_cache_root_update_tree_data, "tree_cache_root_update_tree_data")?,
    };

    // Pre-verify ALL 7 hook sites before patching any byte.
    // SAFETY: every VA was validated inside mapped code sections by `image.code_address`.
    unsafe {
        let call_bytes = std::slice::from_raw_parts(define_call_va as *const u8, 5);
        if !callhook::is_call_to(call_bytes, define_call_va, define_callee_va) {
            return Err(format!(
                "define_shape_register_call at {define_call_va:#x} ({call_bytes:02x?}) does not call {define_callee_va:#x}"
            ));
        }
        for (name, va, expected) in [
            ("tree_shape_update_cache", update_cache_va, &PROLOGUE_PUSH8[..]),
            ("tree_cache_shape_update_subtree", update_subtree_va, &PROLOGUE_PUSH8[..]),
            ("tree_cache_shape_dtor", tcs_dtor_va, &PROLOGUE_TCS_DTOR[..]),
            ("build_shape_sort_key", sort_key_va, &PROLOGUE_PUSH8[..]),
            ("create_mesh_key", mesh_key_va, &PROLOGUE_PUSH8[..]),
            ("renderer2d_display", display_va, &PROLOGUE_PUSH8[..]),
        ] {
            let actual = std::slice::from_raw_parts(va as *const u8, expected.len());
            if actual != expected {
                return Err(format!(
                    "{name} at {va:#x} bytes {actual:02x?} != expected {expected:02x?}"
                ));
            }
        }
    }

    let _ = LIVE_ADDRS.set(addrs);

    // SAFETY: all 7 sites passed exact byte verification and no title thread runs yet.
    unsafe {
        callhook::redirect_call(define_call_va, define_callee_va, on_define_shape_register)
            .map_err(|e| format!("hook define_shape_register: {e}"))?;
        callhook::hook_entry(update_cache_va, &PROLOGUE_PUSH8, on_tree_shape_update_cache)
            .map_err(|e| format!("hook tree_shape_update_cache: {e}"))?;
        callhook::hook_entry(update_subtree_va, &PROLOGUE_PUSH8, on_tree_cache_shape_update_subtree)
            .map_err(|e| format!("hook tree_cache_shape_update_subtree: {e}"))?;
        callhook::hook_entry(tcs_dtor_va, &PROLOGUE_TCS_DTOR, on_tree_cache_shape_dtor)
            .map_err(|e| format!("hook tree_cache_shape_dtor: {e}"))?;
        callhook::hook_entry(sort_key_va, &PROLOGUE_PUSH8, on_build_shape_sort_key)
            .map_err(|e| format!("hook build_shape_sort_key: {e}"))?;
        callhook::hook_entry(mesh_key_va, &PROLOGUE_PUSH8, on_create_mesh_key)
            .map_err(|e| format!("hook create_mesh_key: {e}"))?;
        callhook::hook_entry(display_va, &PROLOGUE_PUSH8, on_renderer2d_display)
            .map_err(|e| format!("hook renderer2d_display: {e}"))?;
    }

    LIVE_ACTIVE.store(true, Ordering::Release);
    tracing::info!("prompts(live): installed 7 byte-verified Scaleform GFx 4 live hot-swap hooks");
    Ok(())
}

#[inline]
fn maybe_icon_provider(ptr: usize) -> bool {
    let min = MIN_ORIG_PROVIDER.load(Ordering::Acquire);
    let max = MAX_ORIG_PROVIDER.load(Ordering::Acquire);
    ptr >= min && ptr <= max && min <= max
}

unsafe fn read_sf_string(raw_desc: usize) -> Option<String> {
    let desc = raw_desc & !SF_STRING_FLAG_MASK;
    if desc < 0x10000 {
        return None;
    }
    let ptr = desc.checked_add(SF_STRING_TEXT_OFFSET)? as *const u8;
    let mut buf = [0u8; 512];
    for (i, slot) in buf.iter_mut().enumerate() {
        // SAFETY: Scaleform `String::DataDesc` stores NUL-terminated UTF-8 at `+0x0c`.
        let b = unsafe { ptr.add(i).read() };
        if b == 0 {
            return std::str::from_utf8(&buf[..i]).ok().map(str::to_owned);
        }
        *slot = b;
    }
    None
}

unsafe fn sf_global_alloc(addrs: &LiveAddrs, size: usize) -> *mut u8 {
    unsafe {
        let heap = *(addrs.global_heap_ptr as *const *mut u8);
        if heap.is_null() {
            return std::ptr::null_mut();
        }
        let vtable = *(heap as *const *const usize);
        let alloc_fn: unsafe extern "system" fn(*mut u8, usize, *const u32) -> *mut u8 =
            std::mem::transmute(*vtable.add(0x50 / 8));
        alloc_fn(heap, size, std::ptr::null())
    }
}

unsafe fn sf_alloc_auto_heap(
    addrs: &LiveAddrs,
    near_obj: *const u8,
    size: usize,
    stat: u32,
) -> *mut u8 {
    unsafe {
        let heap = *(addrs.global_heap_ptr as *const *mut u8);
        if heap.is_null() {
            return std::ptr::null_mut();
        }
        let vtable = *(heap as *const *const usize);
        let alloc_fn: unsafe extern "system" fn(*mut u8, *const u8, usize, *const u32) -> *mut u8 =
            std::mem::transmute(*vtable.add(0x70 / 8));
        let stat_id = stat;
        alloc_fn(heap, near_obj, size, &raw const stat_id)
    }
}

unsafe fn build_native_shape_provider(
    addrs: &LiveAddrs,
    parts: SolidShapeParts,
) -> Option<OwnedShapeProvider> {
    let path_bytes = parts.path_bytes.into_boxed_slice();
    let path_ptr = path_bytes.as_ptr();

    unsafe {
        let fill_mem = sf_global_alloc(addrs, FILL_STYLE_BYTES);
        if fill_mem.is_null() {
            return None;
        }
        let [r, g, b, a] = parts.rgba;
        let bgra = u32::from_le_bytes([b, g, r, a]);
        fill_mem.cast::<u32>().write(bgra);
        fill_mem.add(8).cast::<u64>().write(0);

        let data_mem = sf_global_alloc(addrs, SHAPE_DATA_DEFS_BYTES);
        if data_mem.is_null() {
            let heap = *(addrs.global_heap_ptr as *const *mut u8);
            let vtable = *(heap as *const *const usize);
            let free_fn: unsafe extern "system" fn(*mut u8, *mut u8) =
                std::mem::transmute(*vtable.add(0x60 / 8));
            free_fn(heap, fill_mem);
            return None;
        }
        std::ptr::write_bytes(data_mem, 0, SHAPE_DATA_DEFS_BYTES);
        data_mem.cast::<usize>().write(addrs.shape_data_defs_vtable);
        data_mem.add(0x08).cast::<u32>().write(1);
        data_mem.add(0x10).cast::<*const u8>().write(path_ptr);
        data_mem.add(0x18).write(SHAPE_FLAG_WITH_STYLE);
        data_mem.add(0x20).cast::<*mut u8>().write(fill_mem);
        data_mem.add(0x28).cast::<u32>().write(1);
        data_mem.add(0x2c).cast::<u32>().write(0);
        let rect: [f32; 4] = [
            parts.bounds_twips[0] as f32,
            parts.bounds_twips[1] as f32,
            parts.bounds_twips[2] as f32,
            parts.bounds_twips[3] as f32,
        ];
        data_mem.add(0x30).cast::<[f32; 4]>().write(rect);
        data_mem.add(0x40).cast::<[f32; 4]>().write(rect);

        let provider_mem = sf_global_alloc(addrs, SHAPE_MESH_PROVIDER_BYTES);
        if provider_mem.is_null() {
            let release: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.refcount_release);
            release(data_mem);
            return None;
        }

        let ctor: unsafe extern "system" fn(*mut u8, *mut u8, *mut u8) -> *mut u8 =
            std::mem::transmute(addrs.shape_mesh_provider_ctor);
        ctor(provider_mem, data_mem, std::ptr::null_mut());

        let release: unsafe extern "system" fn(*mut u8) =
            std::mem::transmute(addrs.refcount_release);
        release(data_mem);

        Some(OwnedShapeProvider {
            provider: provider_mem as usize,
            _path_bytes: path_bytes,
        })
    }
}

fn build_variant(addrs: &LiveAddrs, stock_movie: &[u8], key: VariantKey) -> Option<BuiltVariant> {
    let fonts = OnceCell::new();
    let glyph = |ch: char| fonts.get_or_init(Fonts::open).glyph(ch);
    let bodies: Vec<ShapeBody> = match key {
        VariantKey::Xbox => return Some(BuiltVariant { shapes: HashMap::new() }),
        VariantKey::PlayStation => super::playstation::playstation_shapes(stock_movie, &glyph).ok()?,
        VariantKey::KeyCaps { .. } => super::key_cap_shapes(stock_movie, &glyph).ok()?,
    };
    let mut shapes = HashMap::with_capacity(bodies.len());
    for body in bodies {
        let Some(parts) = body.solid_parts() else {
            continue;
        };
        let id = parts.id;
        // SAFETY: called on the Scaleform render thread with verified `LiveAddrs`.
        if let Some(owned) = unsafe { build_native_shape_provider(addrs, parts) } {
            shapes.insert(id, owned);
        }
    }
    (!shapes.is_empty()).then_some(BuiltVariant { shapes })
}

fn desired_variant_key() -> VariantKey {
    VariantKey::resolve(active_style(), bound_keys_revision())
}

fn sync_active_variant(
    rs: &mut RenderState,
    addrs: &LiveAddrs,
    stock_movie: &[u8],
    orig_to_shape: &HashMap<usize, u16>,
    target_key: VariantKey,
) -> (bool, Vec<BuiltVariant>) {
    let target_sig = target_key.signature();
    if rs.active_sig == target_sig && rs.synced_orig_count == orig_to_shape.len() {
        return (false, Vec::new());
    }

    let mut drop_now = Vec::new();
    match target_key {
        VariantKey::Xbox => {}
        VariantKey::PlayStation => {
            if rs.playstation.is_none() {
                rs.playstation = build_variant(addrs, stock_movie, target_key);
            }
        }
        VariantKey::KeyCaps { keys_rev } => {
            let stale = rs.keycaps.as_ref().is_none_or(|(rev, _)| *rev != keys_rev);
            if stale {
                if let Some((_, old)) = rs.keycaps.take()
                    && let Some(evicted) = rs.retired.push(rs.display_frame, old)
                {
                    drop_now.push(evicted);
                }
                if let Some(built) = build_variant(addrs, stock_movie, target_key) {
                    rs.keycaps = Some((keys_rev, built));
                }
            }
        }
    }

    rs.active_map.clear();
    let variant_shapes = match target_key {
        VariantKey::Xbox => None,
        VariantKey::PlayStation => rs.playstation.as_ref().map(|v| &v.shapes),
        VariantKey::KeyCaps { .. } => rs.keycaps.as_ref().map(|(_, v)| &v.shapes),
    };
    if let Some(shapes) = variant_shapes {
        for (&orig_ptr, &shape_id) in orig_to_shape {
            if let Some(owned) = shapes.get(&shape_id) {
                rs.active_map.insert(orig_ptr, owned.provider);
            }
        }
    }

    let changed = rs.active_sig != target_sig;
    rs.active_sig = target_sig;
    rs.synced_orig_count = orig_to_shape.len();
    (changed, drop_now)
}

#[inline]
fn resolve_active_provider(orig_provider: usize) -> Option<usize> {
    if !maybe_icon_provider(orig_provider) {
        return None;
    }
    let guard = lock_render_state();
    guard.as_ref()?.active_map.get(&orig_provider).copied()
}

unsafe fn destroy_tree_cache_shape_children(tcs: *mut u8) {
    unsafe {
        let sentinel = tcs.add(0x60) as usize;
        loop {
            let child = *(tcs.add(0x78) as *const *mut u8);
            if child.is_null() || (child as usize) == sentinel {
                break;
            }
            let prev = *(child.add(0x10) as *const *mut u8);
            let next = *(child.add(0x18) as *const *mut u8);
            *(prev.add(0x18) as *mut *mut u8) = next;
            *(next.add(0x10) as *mut *mut u8) = prev;
            *(child.add(0x18) as *mut usize) = usize::MAX;
            *(child.add(0x10) as *mut usize) = 0;
            *(child.add(0x30) as *mut usize) = 0;
            let vtable = *(child as *const *const usize);
            let dtor: unsafe extern "system" fn(*mut u8, u32) = std::mem::transmute(*vtable);
            dtor(child, 1);
        }
    }
}

unsafe fn compute_tcs_flags(addrs: &LiveAddrs, node_data: *const u8, parent: *const u8) -> u32 {
    unsafe {
        let nd_flags = u32::from(*(node_data.add(0x0a) as *const u16));
        let mut flags = (nd_flags & 0x21) | ((nd_flags << 1) & 0x40);
        let (parent_4a, parent_edge_aa) = if !parent.is_null() {
            let p4a = u32::from(*(parent.add(0x4a) as *const u16));
            (p4a, p4a & 0x0c)
        } else {
            (0, 4)
        };
        let edge_aa = if parent_edge_aa == 0x0c {
            0x0c
        } else {
            let own = nd_flags & 0x0c;
            if own != 0 { own } else { parent_edge_aa }
        };
        flags |= (nd_flags & 0x200) | (parent_4a & 0xc0) | edge_aa;
        let get_state: unsafe extern "system" fn(*const u8, u32) -> *const u8 =
            std::mem::transmute(addrs.state_bag_get_state);
        if !get_state(node_data.add(0x40), 2).is_null() {
            flags |= 0x80;
        }
        flags
    }
}

/// Hook 1: Captures every stock icon `ShapeMeshProvider*` (`p_orig`) -> `shape_id`.
unsafe extern "C" fn on_define_shape_register(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };
    let (load_task_data, res_id_ptr, shape_def) = unsafe {
        let f = &*regs;
        (f.rcx as *const u8, f.rdx as *const u32, f.r8 as *const u8)
    };
    if load_task_data.is_null() || res_id_ptr.is_null() || shape_def.is_null() {
        return;
    }
    let url_desc = unsafe { *(load_task_data.add(0x48) as *const usize) };
    let Some(url) = (unsafe { read_sf_string(url_desc) }) else {
        return;
    };
    let Ok(shape_id) = u16::try_from(unsafe { *res_id_ptr }) else {
        return;
    };

    let mut guard = lock_registry();
    let Some(reg) = guard.as_mut() else {
        return;
    };
    if !reg.icon_shapes.contains(&shape_id) || !reg.url_tags.iter().any(|tag| url.contains(tag.as_str())) {
        return;
    }
    let orig_provider = unsafe { *(shape_def.add(0x20) as *const usize) };
    if orig_provider == 0 {
        return;
    }
    if reg.orig_to_shape.insert(orig_provider, shape_id).is_none() {
        unsafe {
            let add_ref: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.refcount_add_ref);
            add_ref(orig_provider as *mut u8);
        }
        let _ = MIN_ORIG_PROVIDER.fetch_min(orig_provider, Ordering::AcqRel);
        let _ = MAX_ORIG_PROVIDER.fetch_max(orig_provider, Ordering::AcqRel);
        let captured = reg.orig_to_shape.len();
        let total = reg.icon_shapes.len();
        if captured == 1 || captured == total {
            tracing::info!(captured, total, "prompts(live): captured stock icon ShapeMeshProviders");
        }
        drop(guard);
        mark_dirty();
    }
}

/// Hook 2: Ensures every icon `TreeShape` is backed by a `TreeCacheShape` container.
unsafe extern "C" fn on_tree_shape_update_cache(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };
    let (node_data, parent, p_node) = unsafe {
        let f = &*regs;
        let entry_rsp = std::ptr::addr_of!(f.ret) as usize;
        let p_node = *((entry_rsp + 0x28) as *const *mut u8);
        (f.rcx as *const u8, f.r8 as *const u8, p_node)
    };
    if node_data.is_null() || p_node.is_null() {
        return;
    }
    if unsafe { *(p_node.add(0x28) as *const usize) } != 0 {
        return;
    }
    let orig_provider = unsafe { *(node_data.add(0x90) as *const usize) };
    if !maybe_icon_provider(orig_provider) {
        return;
    }

    let (stock_clone, orig_map) = {
        let guard = lock_registry();
        let Some(reg) = guard.as_ref() else {
            return;
        };
        if !reg.orig_to_shape.contains_key(&orig_provider) {
            return;
        }
        let Some(stock) = reg.stock_movie.as_ref() else {
            return;
        };
        (stock.clone(), reg.orig_to_shape.clone())
    };

    let target_key = desired_variant_key();
    let (current_sig, drop_later) = {
        let mut guard = lock_render_state();
        let rs = guard.get_or_insert_with(RenderState::new);
        let (_, dropped) = sync_active_variant(rs, addrs, &stock_clone, &orig_map, target_key);
        (rs.active_sig, dropped)
    };
    drop(drop_later);

    let tcs = unsafe {
        let flags = compute_tcs_flags(addrs, node_data, parent);
        let mem = sf_alloc_auto_heap(addrs, parent, TREE_CACHE_SHAPE_BYTES, TREE_CACHE_STAT_ID);
        if mem.is_null() {
            return;
        }
        let ctor: unsafe extern "system" fn(*mut u8, *mut u8, u32) -> *mut u8 =
            std::mem::transmute(addrs.tree_cache_shape_ctor);
        ctor(mem, p_node, flags);
        *(p_node.add(0x28) as *mut *mut u8) = mem;
        mem as usize
    };

    let mut guard = lock_render_state();
    let rs = guard.get_or_insert_with(RenderState::new);
    rs.live_nodes.insert(tcs, current_sig);
}

#[repr(C, align(16))]
struct AlignedNodeData([u8; TREE_SHAPE_NODE_DATA_BYTES]);

thread_local! {
    static TEMP_NODE_DATA_RING: UnsafeCell<[AlignedNodeData; 8]> =
        const { UnsafeCell::new([const { AlignedNodeData([0; TREE_SHAPE_NODE_DATA_BYTES]) }; 8]) };
    static TEMP_NODE_DATA_IDX: Cell<usize> = const { Cell::new(0) };
}

/// Hook 3: Substitutes `[node_data + 0x90]` with the active variant's `ShapeMeshProvider*`.
unsafe extern "C" fn on_tree_cache_shape_update_subtree(regs: *mut Regs) {
    let (tcs, node_data) = unsafe {
        let f = &*regs;
        (f.rcx as usize, f.r8 as *const u8)
    };
    if tcs == 0 || node_data.is_null() {
        return;
    }
    let orig_provider = unsafe { *(node_data.add(0x90) as *const usize) };
    if !maybe_icon_provider(orig_provider) {
        return;
    }

    let (stale_children, active_provider) = {
        let mut guard = lock_render_state();
        let Some(rs) = guard.as_mut() else {
            return;
        };
        let active_sig = rs.active_sig;
        let stale = rs.live_nodes.get_mut(&tcs).is_some_and(|slot_sig| {
            let changed = *slot_sig != active_sig;
            *slot_sig = active_sig;
            changed
        });
        (stale, rs.active_map.get(&orig_provider).copied())
    };

    if stale_children {
        unsafe { destroy_tree_cache_shape_children(tcs as *mut u8) };
    }

    let Some(replacement) = active_provider else {
        return;
    };
    if replacement == orig_provider {
        return;
    }

    let temp_ptr = TEMP_NODE_DATA_RING.with(|cell| {
        let idx = TEMP_NODE_DATA_IDX.with(|c| {
            let cur = c.get();
            c.set(cur.wrapping_add(1));
            cur & 7
        });
        unsafe {
            let slot = &mut (*cell.get())[idx].0;
            std::ptr::copy_nonoverlapping(node_data, slot.as_mut_ptr(), TREE_SHAPE_NODE_DATA_BYTES);
            slot.as_mut_ptr().add(0x90).cast::<usize>().write(replacement);
            slot.as_mut_ptr() as u64
        }
    });
    unsafe { (*regs).r8 = temp_ptr };
}

/// Hook 4: Untracks destroyed `TreeCacheShape` nodes immediately.
unsafe extern "C" fn on_tree_cache_shape_dtor(regs: *mut Regs) {
    let tcs = unsafe { (*regs).rcx as usize };
    if tcs != 0
        && let Some(rs) = lock_render_state().as_mut()
    {
        rs.live_nodes.remove(&tcs);
    }
}

/// Hook 5: Redirects `BuildShapeSortKey` stack arg 5 (`pMeshProvider`).
unsafe extern "C" fn on_build_shape_sort_key(regs: *mut Regs) {
    let arg5_ptr = unsafe {
        let entry_rsp = std::ptr::addr_of!((*regs).ret) as usize;
        (entry_rsp + 0x28) as *mut usize
    };
    let orig_provider = unsafe { *arg5_ptr };
    if let Some(replacement) = resolve_active_provider(orig_provider) {
        unsafe { *arg5_ptr = replacement };
    }
}

/// Hook 6: Redirects `CreateMeshKey` `r8` (`pMeshProvider`).
unsafe extern "C" fn on_create_mesh_key(regs: *mut Regs) {
    let orig_provider = unsafe { (*regs).r8 as usize };
    if let Some(replacement) = resolve_active_provider(orig_provider) {
        unsafe { (*regs).r8 = replacement as u64 };
    }
}

/// Hook 7: Hot-swaps all live on-screen icon `TreeCacheShape`s at a clean frame boundary.
unsafe extern "C" fn on_renderer2d_display(regs: *mut Regs) {
    let Some(addrs) = LIVE_ADDRS.get() else {
        return;
    };
    let desired_gen = DESIRED_GEN.load(Ordering::Acquire);
    let applied_gen = APPLIED_GEN.load(Ordering::Acquire);
    let renderer = unsafe { (*regs).rcx as *mut u8 };
    if renderer.is_null() {
        return;
    }

    if desired_gen == applied_gen {
        let ready_to_drop = {
            let mut guard = lock_render_state();
            if let Some(rs) = guard.as_mut() {
                rs.display_frame = rs.display_frame.wrapping_add(1);
                rs.retired.drain_ready(rs.display_frame)
            } else {
                Vec::new()
            }
        };
        drop(ready_to_drop);
        return;
    }

    let started = Instant::now();
    let (stock_movie, orig_map) = {
        let guard = lock_registry();
        let Some(reg) = guard.as_ref() else {
            return;
        };
        let Some(stock) = reg.stock_movie.as_ref() else {
            return;
        };
        if reg.orig_to_shape.is_empty() {
            return;
        }
        (stock.clone(), reg.orig_to_shape.clone())
    };

    let target_key = desired_variant_key();
    let (changed, target_sig, stale_nodes, mut to_drop) = {
        let mut guard = lock_render_state();
        let rs = guard.get_or_insert_with(RenderState::new);
        rs.display_frame = rs.display_frame.wrapping_add(1);
        let (changed, mut dropped) =
            sync_active_variant(rs, addrs, &stock_movie, &orig_map, target_key);
        dropped.extend(rs.retired.drain_ready(rs.display_frame));
        let cur_sig = rs.active_sig;
        let mut nodes = Vec::new();
        for (&tcs, sig) in &mut rs.live_nodes {
            if *sig != cur_sig {
                *sig = cur_sig;
                nodes.push(tcs);
            }
        }
        (changed, cur_sig, nodes, dropped)
    };

    APPLIED_GEN.store(desired_gen, Ordering::Release);

    if !stale_nodes.is_empty() {
        let mut dirty_roots: Vec<usize> = Vec::new();
        let mut updated_count = 0usize;
        unsafe {
            let get_node_data: unsafe extern "system" fn(*mut u8) -> *const u8 =
                std::mem::transmute(addrs.tree_node_get_data);
            let update_subtree: unsafe extern "system" fn(*mut u8, *mut u8, *const u8, u16) =
                std::mem::transmute(addrs.tree_cache_shape_update_subtree);
            let add_to_update: unsafe extern "system" fn(*mut u8, *mut u8, u32) =
                std::mem::transmute(addrs.tree_cache_root_add_to_update);
            let flush_updates: unsafe extern "system" fn(*mut u8) =
                std::mem::transmute(addrs.tree_cache_root_flush_updates);
            let update_tree_data: unsafe extern "system" fn(*mut u8, *mut u8) =
                std::mem::transmute(addrs.tree_cache_root_update_tree_data);

            for &tcs_addr in &stale_nodes {
                let p_root = *((tcs_addr as *mut u8).add(0x20) as *const usize);
                if p_root != 0 && !dirty_roots.contains(&p_root) {
                    dirty_roots.push(p_root);
                }
            }
            for &root_addr in &dirty_roots {
                let root = root_addr as *mut u8;
                if *(root.add(0xb0) as *const usize) != 0 {
                    flush_updates(root);
                    update_tree_data(root, renderer);
                }
            }

            for &tcs_addr in &stale_nodes {
                let tcs = tcs_addr as *mut u8;
                let p_root = *(tcs.add(0x20) as *const *mut u8);
                let p_node = *(tcs.add(0x28) as *const *mut u8);
                let p_parent = *(tcs.add(0x30) as *const *mut u8);
                let depth = *(tcs.add(0x48) as *const u16);

                destroy_tree_cache_shape_children(tcs);
                if p_root.is_null() || p_node.is_null() {
                    if let Some(rs) = lock_render_state().as_mut()
                        && let Some(sig) = rs.live_nodes.get_mut(&tcs_addr)
                    {
                        *sig = 0;
                    }
                    continue;
                }
                let node_data = get_node_data(p_node);
                if node_data.is_null() {
                    continue;
                }
                update_subtree(tcs, renderer, node_data, depth.saturating_add(1));
                add_to_update(p_root, tcs, 0x100_0003);
                if !p_parent.is_null() {
                    add_to_update(p_root, p_parent, 0x100_0001);
                }
                updated_count += 1;
            }

            for &root_addr in &dirty_roots {
                let root = root_addr as *mut u8;
                flush_updates(root);
                update_tree_data(root, renderer);
            }
        }

        let swaps = SWAP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            swaps,
            variant = target_key.label(),
            sig = target_sig,
            live_icons = updated_count,
            roots = dirty_roots.len(),
            elapsed_us = started.elapsed().as_micros() as u64,
            "prompts(live): hot-swapped Scaleform button prompts live"
        );
    } else if changed {
        let swaps = SWAP_COUNT.fetch_add(1, Ordering::Relaxed) + 1;
        tracing::info!(
            swaps,
            variant = target_key.label(),
            sig = target_sig,
            elapsed_us = started.elapsed().as_micros() as u64,
            "prompts(live): switched active prompt variant"
        );
    }

    to_drop.clear();
}
