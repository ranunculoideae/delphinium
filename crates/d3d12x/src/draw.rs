//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::sync::atomic::{AtomicU64, Ordering};

use shaders::{ResourceType, RootType, UsedResource};

use crate::descriptor::View;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;
use crate::tablefill::Described;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    Constants(Vec<u32>),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    static CAST_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 12] = [
    // PS_BakeDecorations_*
    "c0a7fe77b1862e10",
    "0d1575a396dfe513",
    "b7cfd8dda91ebb6b",
    "280967ad158cee0b",
    // PS_DecorationBlend_* (one-time character decoration passes, #335)
    "fcee612943c008e0",
    "d126bcae5d5d8d26",
    // One-time env BRDF / area light / hair phase LUT integration (e4d137db, #335):
    // dropped once, these targets stay zeroed (black skin, crushed interiors).
    "a467d848ace5810d",
    "8992ac65c3b6b5eb",
    "f9b6e2728e0628b0",
    "1b86ffadd1d70850",
    "8919e24c5ce2816a",
    "2a0d503ba0532798",
];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    let seen = seen.get_or_insert_with(Default::default);
    if seen.len() < 1024 && seen.insert(mask) {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// The indirect lines (diagnostics): root views inside list blocks, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_report(frames: f64) {
    split_report(frames);
    quad_report(frames);
    let views = UPLOAD_VIEWS[0].swap(0, Ordering::Relaxed);
    let bytes = UPLOAD_VIEWS[1].swap(0, Ordering::Relaxed);
    if views > 0 {
        tracing::debug!(
            "  root views inside a block their list handed out (the list's allocation method): {:.1} a frame, {:.3} MB \
             a frame of blocks shown from the list's upload memory, no copy of title memory",
            views as f64 / frames,
            bytes as f64 / 1e6 / frames,
        );
    }
}

/// Diagnostics: an unordered access view a command binds, as
/// [`State::note_views`] tells them apart: title memory `[start, end)`, or a
/// texture by the title's resource (a placed one by its memory's address).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum ViewKey {
    Range(u64, u64),
    Texture(usize),
}

#[cfg(feature = "diagnostics")]
impl ViewKey {
    /// Whether the two name memory in common.
    fn meets(&self, other: &ViewKey) -> bool {
        match (self, other) {
            (ViewKey::Range(a, b), ViewKey::Range(c, d)) => a < d && c < b,
            (ViewKey::Texture(a), ViewKey::Texture(b)) => a == b,
            _ => false,
        }
    }
}

/// Diagnostics: a view bound in a host list: the title's barrier calls
/// ordering execute-indirect recorded into the list before its last bind,
/// and the barrier calls of any kind before its last bind by a command
/// that may store, if one did (`crate::barriers::epochs`).
#[cfg(feature = "diagnostics")]
struct Bound {
    key: ViewKey,
    ordering: u64,
    stored: Option<u64>,
}

/// Diagnostics: the unordered access views bound in one host list (its
/// number, [`HostList::id`]), whether an indirect execution of the title's
/// record was recorded into it, and the keys of the command in hand.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Views {
    list: u64,
    bound: Vec<Bound>,
    indirect: bool,
    keys: Vec<ViewKey>,
}

#[cfg(feature = "diagnostics")]
impl crate::host::Reuse for Views {
    fn reuse(&mut self) {
        self.list = 0;
        self.bound.reuse();
        self.indirect = false;
        self.keys.reuse();
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires D3D12; two real shader-visible heaps, no title"]
fn every_rebound_stride_table_lives_until_the_list_is_released() {
    let list = crate::host::host().unwrap().new_list().unwrap();
    let heaps = [crate::descriptor::test_view_heap(), crate::descriptor::test_view_heap()];
    let mut state = Box::<State>::default();
    for heap in &heaps {
        state.set_heaps(&[std::ptr::from_ref(heap.as_ref()).cast()]);
        let host = heap.host().unwrap();
        assert_eq!(state.heap_buffers(&list), host.strides_gpu());
    }
    for heap in &heaps {
        assert!(list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    list.close();
    list.release();
    for heap in &heaps {
        assert!(!list.kept_for_test(heap.host().unwrap().strides_buffer().unwrap()));
    }
    let host_pointers: Vec<usize> = heaps
        .iter()
        .map(|heap| std::ptr::from_ref(heap.host().unwrap()) as usize)
        .collect();
    {
        let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.get_or_insert_with(Default::default);
        for &at in &host_pointers {
            picks.entry(at).or_insert_with(Picks::default);
        }
    }
    drop(heaps);
    let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
    for &at in &host_pointers {
        assert!(
            !guard.as_ref().is_some_and(|picks| picks.contains_key(&at)),
            "a destroyed heap's picks must go"
        );
    }
}

/// What one title list has set, and what its host list was last given.
#[derive(Default)]
pub(crate) struct State {
    pipeline: usize,
    cached_pipeline: (usize, usize),
    /// View heap, sampler heap.
    heaps: [usize; 2],
    graphics: Vec<Root>,
    compute: Vec<Root>,
    vertex: [VertexView; 32],
    index: IndexView,
    /// Bound render target and depth resources, for their host states.
    targets: Vec<usize>,
    depth: usize,
    /// What the bound depth view needs of its texture ([`depth_state`]):
    /// `DEPTH_WRITE` or `DEPTH_READ`.
    depth_state: u32,
    /// The host list's last uses of its textures (`HostList::uses_key`)
    /// and the depth view's use when the targets were last noted as used:
    /// while both are the same they are not noted again
    /// ([`State::targets_used`]). Dropped whenever the targets are set.
    targets_noted: Option<((u64, u64), u32)>,
    /// The title's primitive topology (the host's may differ).
    topology: u32,
    /// What the title set that goes straight onto the host list, kept for
    /// the host list that continues this one after a cut ([`State::replay`]):
    /// whether a topology was set, the render target and depth handles, the
    /// viewports, the scissors, the blend factor and the stencil reference.
    topology_set: bool,
    target_handles: Vec<u64>,
    depth_handle: u64,
    targets_set: bool,
    /// The views those handles named when the title set the targets: what
    /// the host list is given when the targets are set on it again
    /// ([`State::set_again`]), whatever the title wrote into the
    /// descriptors since.
    target_views: Vec<crate::descriptor::RtvRecord>,
    depth_view: Option<crate::descriptor::RtvRecord>,
    viewports: Vec<D3D12_VIEWPORT>,
    scissors: Vec<RECT>,
    blend: Option<[f32; 4]>,
    stencil: Option<u32>,
    depth_bounds: Option<[f32; 2]>,
    /// The quad sample mask the title set since it last set a pipeline
    /// ([`State::set_quad_mask`]); none: the pipeline's own sample mask on all
    /// four pixels of the quad. A host list that continues this one after a
    /// cut needs nothing of it: every draw picks its pipeline and sets the
    /// mask's dword ([`State::quad_pipeline`]).
    quad_mask: Option<u64>,
    /// What the mask does to a draw with the host pipeline at this address
    /// ([`State::quad_class`]), until the title sets a mask or a pipeline.
    quad_classed: Option<(usize, Quad)>,
    /// The pixels of the quad the draw being bound enables, for its pixel
    /// stage's dword (`shaders::emit::USER_QUAD_MASK`).
    quad_bits: u32,
    /// Diagnostics: a quad sample mask not all enabled was set and no draw has
    /// used it yet.
    #[cfg(feature = "diagnostics")]
    quad_unused: bool,
    /// Diagnostics: the unordered access views bound in the host list
    /// ([`State::note_views`]).
    #[cfg(feature = "diagnostics")]
    views: Views,
    /// What the host list has: pipeline, root signature, heaps.
    host_pipeline: usize,
    /// Graphics, compute.
    host_roots: [usize; 2],
    /// The root arguments the host list has under those root signatures.
    sent: Sent,
    host_heaps: [usize; 2],
    /// The host list ([`HostList::id`]) and the view heap's table (its GPU
    /// address) that [`State::heap_buffers`] and [`State::view_shifts`] last
    /// asked the list about: a bind of the same takes no lock of the list's.
    /// Cached `(list_id, heaps, gpu)` for `heap_buffers` ([0]) and `view_shifts` ([1]).
    heap_tables: [(u64, [usize; 2], u64); 2],
    /// The dynamic slots the list holds: title heap, first, count; given
    /// back when the list has run, is reset or released.
    dynamic: Vec<(usize, u32, u32)>,
    /// The host resources of the views made at single slots of the list's
    /// own that its tables' lists name (views not staged, unsigned twins):
    /// held until the list has run.
    held: Vec<HeldResource>,
    /// The state's place in the order of lists
    /// (`crate::descriptor::stage::Live`): live from its first bind of
    /// tables through lists until the list has run or is reset, so the
    /// staged slots its lists name stay what they show meanwhile, with
    /// nothing held for them.
    live: crate::descriptor::stage::Live,
    /// The staged slots the host list's tables named and made readable
    /// ([`Seen`]).
    seen: Seen,
    /// Root UAVs bound as one-view tables in this list: (title heap, title
    /// address; 0 for none, 0) → dynamic slot, and the host copy the slot
    /// shows: later draws of the list bring that one up to date, whatever
    /// copy the address would find by then (`shadow.rs` `tails`).
    root_uav_slots: crate::host::FastMap<(usize, u64, u64), RootSlot>,
    /// Graphics, compute: by root parameter, the view table the title bound
    /// there last, what describes it, and the list of a transient one
    /// ([`SlotTable`]).
    table_slots: [Vec<SlotTable>; 2],
    /// The lists of the title's persistent tables, by the table's index in
    /// its array (`crate::tablefill`): a persistent table is bound again
    /// at whatever slot with no fill, and its list stands while nothing
    /// wrote into it.
    persistent: Vec<Option<Box<Built>>>,
    /// Recycled [`Built`] allocations for [`State::persistent`], capped so
    /// idle lists do not retain per-table scratch buffers indefinitely.
    built_pool: Vec<Box<Built>>,
    /// What stands in a list's place while [`State::stand`] has it: a list
    /// is taken out and put back by its pointer, at every bind of a table.
    lent: Option<Box<Built>>,
    /// Single dynamic slots the list took and has not used yet, and the
    /// title heap they are of.
    singles: (usize, Vec<u32>),
    /// The raw view of each scratch chunk that holds lists, by the title
    /// heap and the chunk's buffer: its dynamic slot; under chunk 0, the
    /// slot that reads zeros for null constant views
    /// ([`State::null_constants`]).
    list_views: Vec<((usize, usize), u32)>,
    /// The list ran and its dynamic slots were given back.
    tables_gone: bool,
    /// The blocks the list handed out to the title (`list.rs`,
    /// `allocate_upload`) since its reset.
    upload_blocks: Vec<UploadBlock>,
    /// Bounding `[min, max)` address span of `upload_blocks` (`(0, 0)` when empty).
    upload_bounds: (u64, u64),
    /// The host lists the recording was continued on (cuts at waits).
    part: u64,
    /// Vectors a bind fills and empties again ([`Scratch`]).
    scratch: Scratch,
    /// Host copies the list's draws found by address ([`Memo`]).
    memo: Memo,
    /// What the host list's vertex buffers and its index buffer were recorded
    /// from ([`InputKey`]); none: the next draw that reads them records them.
    input_vertex: Option<InputKey>,
    input_index: Option<InputKey>,
    /// The host copies those recordings named (whether the index buffer's,
    /// the copy, the address and bytes asked): a draw that records nothing
    /// again still notes its use of each ([`crate::shadow::Shadow::used_by`]).
    input_copies: Vec<(bool, std::sync::Arc<crate::shadow::Shadow>)>,
    /// Local 4 KiB bump slab taken from `list.scratch_view_aligned` for table
    /// lists: `(list_id, heap_key, chunk, offset, ptr_addr, bytes_left)`.
    table_slab: (u64, usize, usize, u64, usize, u64),
    /// PSOs already kept and named on the current host list: `(list_id, pso_ptrs)`.
    seen_psos: (u64, Vec<usize>),
    /// Per-list cache of raw SRV slots created for `Constants::At`:
    /// `(heap_key, buffer_raw, offset, aligned_size) -> single_slot_index`.
    /// Cleared on `reset` and `tables_done`.
    const_views: crate::host::FastMap<(usize, usize, u64, u64), u32>,
    /// Staged descriptor touches collected during `State::bind` (1 bitset check
    /// + 1 `Vec::push`) and flushed to `HostList` on close/cut for deduplicated
    /// application in `Host::submit`.
    deferred_touches: Vec<crate::descriptor::stage::DeferredTouch>,
    /// 16-slot direct-mapped per-list dedup filter for `deferred_touches`.
    deferred_touch_recent: [usize; 16],
    /// Lock-free per-list buffer touch log (`Refresh`/`Exact`/`GpuWrite`),
    /// flushed on close/cut and deduplicated across the submission in `Host::submit`.
    touches: BufferTouchLog,
}

/// Per-list lock-free buffer touch accumulator with a 16-slot inline direct-mapped
/// dedup cache (zero heap alloc, zero `Arc::clone` on repeats).
struct BufferTouchLog {
    entries: Vec<crate::host::BufferTouch>,
    seen: [(usize, u64, u64, u8); 16],
    fed_held_list: u64,
}

impl Default for BufferTouchLog {
    fn default() -> Self {
        Self { entries: Vec::new(), seen: [(0, 0, 0, 0); 16], fed_held_list: 0 }
    }
}

impl BufferTouchLog {
    fn clear(&mut self) {
        self.entries.clear();
        self.seen = [(0, 0, 0, 0); 16];
        self.fed_held_list = 0;
    }

    fn flush(&mut self, list: &HostList) {
        if !self.entries.is_empty() {
            list.push_buffer_touches(&mut self.entries);
        }
        self.seen = [(0, 0, 0, 0); 16];
        self.fed_held_list = 0;
    }

    #[inline]
    fn dedup_key(ptr: usize, only_held: bool, address: u64, len: u64, kind: u8) -> (usize, u64, u64, u8) {
        if only_held && kind != 2 { (ptr, 0, 0, 0) } else { (ptr, address, len, kind) }
    }

    #[inline]
    fn slot(key: (usize, u64, u64, u8)) -> usize {
        let h = (key.0 as u64 ^ key.1.rotate_left(17) ^ key.2.rotate_left(31) ^ u64::from(key.3))
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (h >> 60) as usize
    }

    /// Records a buffer touch (`0` = refresh, `1` = refresh_exact, `2` = refresh + gpu_writes).
    /// Falls back inline when `list.has_cpu_copies()` is set so CPU copy-to-draw
    /// ordering is preserved.
    #[inline]
    fn record(
        &mut self,
        list: &HostList,
        shadow: &std::sync::Arc<crate::shadow::Shadow>,
        address: u64,
        len: u64,
        kind: u8,
    ) {
        if list.has_cpu_copies() {
            match kind {
                1 => shadow.refresh_exact(list, address, len),
                2 => {
                    shadow.refresh(list, address, len);
                    shadow.gpu_writes(list, address, len);
                }
                _ => shadow.refresh(list, address, len),
            }
            return;
        }
        if shadow.is_fed() && kind != 2 {
            let lid = list.id();
            if self.fed_held_list == lid {
                return;
            }
            self.fed_held_list = lid;
        }
        let ptr = std::sync::Arc::as_ptr(shadow) as usize;
        let key = Self::dedup_key(ptr, shadow.only_held(), address, len, kind);
        let slot = Self::slot(key);
        if self.seen[slot] == key {
            return;
        }
        self.seen[slot] = key;
        self.entries.push(crate::host::BufferTouch {
            shadow: shadow.clone(),
            address,
            len,
            kind,
        });
    }
}

/// What a recording of the vertex buffers or the index buffer on a host list
/// rests on, beside the title's own set calls (which empty the note): the
/// list and its refreshes ([`HostList::refresh_key`]: another host list has
/// nothing set, and after the list's refreshes were emptied each copy is
/// asked again), the count of changes and the frame the host copies were
/// found at (as [`Memo`] keeps its answers), and the pipeline's vertex slots
/// (0 for the index buffer).
type InputKey = ((u64, u64), u64, u64, u32);

/// The host resource of a view made at a single slot of a list's own
/// ([`State::held`]).
struct HeldResource(#[allow(dead_code)] ID3D12Resource);
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HeldResource {}

/// The repeat check found a skipped push of `what` (at `at`, under the
/// note `note`) missing: counted, the first 16 said.
#[cfg(feature = "diagnostics")]
fn repeat_differs(what: &str, at: u64, note: u64) {
    use crate::descriptor::host::drawstat;
    drawstat::add(drawstat::REPEAT_DIFFERENT, 1);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
        tracing::warn!(
            at = format_args!("{at:#x}"),
            note,
            "bind path check: {what} was skipped as a repeat but its list does not have it (the first 16 are said)"
        );
    }
}

/// Who asks the bind path for a host copy by address, for the counts
/// (`drawstat::FINDS` + this, but for the last).
#[derive(Clone, Copy)]
enum Asker {
    Vertex,
    Index,
    RootCbv,
    ViewBias,
    Constants,
    Indirect,
    /// A buffer view of a table, resolved by `buffer_copy` (one or two
    /// finds).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    TableView,
    /// Counted apart (`drawstat::FIND_ROOT_SRV`).
    RootSrv,
    RootUav,
}

impl Asker {
    #[cfg(feature = "diagnostics")]
    fn words(self) -> &'static str {
        match self {
            Asker::Vertex => "a vertex buffer",
            Asker::Index => "an index buffer",
            Asker::RootCbv => "a root constant view",
            Asker::RootSrv => "a root shader resource view",
            Asker::RootUav => "a root unordered access view",
            Asker::ViewBias => "a root view's bias",
            Asker::Constants => "a table's constant view",
            Asker::Indirect => "indirect arguments or count",
            Asker::TableView => "a table's buffer view",
        }
    }
}

/// Slots of a [`Memo`].

/// The host copies `crate::shadow::find` gave a list's draws, by (address,
/// length), one per slot by a hash of the two (a later answer takes the
/// slot); bytes of the fed heap are answered ahead of it ([`Memo::find`]). An answer stands while no change was told
/// (`crate::descriptor::stage::seq`: every change of what `find` answers
/// for an address is told, `crate::shadow`), in the frame it was given in.
/// Emptied when the count moves or the frame changes (at the next ask), and
/// when the list's tables are done or its state cleared: it holds copies no
/// longer than the list's own refreshes do, and never keeps a window of
/// memory outside buffers from being let go once its list has run
/// (`crate::shadow::let_go_idle` lets one go only when nothing else holds
/// it).
/// Per-list interval-span memo of host copies (`crate::shadow::find_span`).
///
/// Stores up to `MEMO_SPANS` non-overlapping validity spans `[from, until)`
/// with `copy_end`, so any address striding through the same buffer (indirect
/// args, root CBVs/SRVs, vertex/index buffers) hits in L1 without touching
/// `shadow::BUFFERS` or cloning an `Arc`. Invalidated whenever
/// `stage::seq()`, `shadow::opened()`, or `frame::current()` advances.
const MEMO_SPANS: usize = 16;

#[derive(Default)]
struct MemoSpan {
    from: u64,
    until: u64,
    end: u64,
    shadow: Option<std::sync::Arc<crate::shadow::Shadow>>,
}

#[derive(Default)]
struct Memo {
    spans: [MemoSpan; MEMO_SPANS],
    /// Active entries in `spans[..len]`.
    len: usize,
    /// Next eviction index (round-robin once full).
    next: usize,
    /// Change generations and frame the spans were resolved at.
    seq: u64,
    opened: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.len > 0 {
            for s in &mut self.spans[..self.len] {
                s.shadow = None;
            }
            self.len = 0;
            self.next = 0;
        }
    }

    /// Syncs `seq`, `opened`, and `frame` once per bind / execute_indirect.
    #[inline]
    fn sync(&mut self) {
        let seq = crate::descriptor::stage::seq();
        let opened = crate::shadow::opened();
        let frame = crate::frame::current();
        if seq != self.seq || opened != self.opened || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.opened = opened;
            self.frame = frame;
        }
    }

    /// Borrows the host copy holding `[address, address + len)` without
    /// cloning the `Arc`, avoiding cross-thread refcount bouncing on shared
    /// copies and avoiding `shadow::BUFFERS` BTreeMap lookups on striding
    /// addresses within the same buffer.
    #[track_caller]
    fn find_ref(&mut self, address: u64, len: u64, asker: Asker) -> Option<&std::sync::Arc<crate::shadow::Shadow>> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        if let Some(fed) = crate::heapfeed::copy_holding(address, len) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_FED, 1);
                let stamp = crate::descriptor::stage::seq();
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the fed heap",
                    address,
                    len,
                    stamp,
                    None,
                    Some((fed, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            return Some(fed);
        }
        let end = address.checked_add(len.max(1))?;
        for i in 0..self.len {
            let s = &self.spans[i];
            if s.from <= address && address < s.until && end <= s.end {
                let shadow = s.shadow.as_ref().unwrap();
                #[cfg(feature = "diagnostics")]
                {
                    drawstat::add(drawstat::RESOLVED_MEMO, 1);
                    let fresh = crate::shadow::find(address, len);
                    resolved_check::compare(
                        asker.words(),
                        "the draw state's memo",
                        address,
                        len,
                        self.seq,
                        None,
                        Some((shadow, address, len)),
                        fresh.as_ref().map(|f| (f, address, len)),
                    );
                }
                shadow.used_again();
                return self.spans[i].shadow.as_ref();
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv | Asker::RootUav => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let (found, from, until, copy_end) = crate::shadow::find_span(address, len)?;
        let idx = if self.len < MEMO_SPANS {
            let i = self.len;
            self.len += 1;
            i
        } else {
            let i = self.next;
            self.next = (i + 1) % MEMO_SPANS;
            i
        };
        self.spans[idx] = MemoSpan { from, until, end: copy_end, shadow: Some(found) };
        self.spans[idx].shadow.as_ref()
    }

    /// Owned clone of [`Self::find_ref`] for callers that store the `Arc`.
    #[track_caller]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<std::sync::Arc<crate::shadow::Shadow>> {
        self.find_ref(address, len, asker).cloned()
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so that a bind
/// allocates none (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    /// [`State::table_lists`]: the words of the stage's own lists, where
    /// the stage reads each table's list, and the entries one table
    /// selects.
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { addresses, constants, rtvs, words, starts, selected } = self;
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        words.reuse();
        starts.reuse();
        selected.reuse();
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// Host GPU address of the block's bytes in the host list's upload memory.
    /// Made at the first bind, and again after a cut (the part before keeps
    /// its own memory).
    copy: Option<u64>,
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        self.memo.clear();
        self.input_vertex = None;
        self.input_index = None;
        self.input_copies.clear();
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        self.held.clear();
        self.root_uav_slots.clear();
        self.const_views.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(|s| s.built.reuse());
        for mut b in self.persistent.drain(..).flatten() {
            b.reuse();
            if self.built_pool.len() < BUILT_POOL_MOST {
                self.built_pool.push(b);
            }
        }
        self.singles.1.clear();
        self.list_views.clear();
        self.tables_gone = true;
    }
}

/// A table slot index. `tablefill::INDEX` is the complete index field in
/// an entry, so the byte-slot lists need no wider integer.
type TableSlot = u16;
const _: () = assert!(crate::tablefill::INDEX <= TableSlot::MAX as u32);

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed, a depth texture, unordered access to a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    owing: Vec<u64>,
    /// Slot -> index in `entries` (`u16::MAX` if absent).
    slot_to_entry: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<TableSlot>,
    /// Bitmask of `Lasts` values present in `entries` (`1 << (lasts as u8)`),
    /// used by `update_counts` to skip linear scans when unaffected.
    lasts_mask: u8,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
}

/// The counts a list's entries were walked under ([`Built`]):
/// `stage::moved`, and [`Seen`]'s of the bits of buffer views, of texture
/// views and of buffer objects' views emptied.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Counts {
    moved: u64,
    buffers: u64,
    textures: u64,
    ro_textures: u64,
    objects: u64,
}

/// The entries of a table a stage reads: those it names (`TablePlan::named`,
/// by entry, and as bits) and those a bind selects beside them (by a root
/// constant, or moved halves through), in order.
#[derive(Clone, Copy)]
struct Reads<'a> {
    bits: &'a [u64],
    picks: &'a [u32],
}

impl Reads<'_> {
    #[inline(always)]
    fn names(&self, k: u32) -> bool {
        self.bits.get(k as usize / 64).is_some_and(|w| w & (1u64 << (k & 63)) != 0)
    }

    #[inline(always)]
    fn has(&self, k: u32) -> bool {
        self.names(k) || (!self.picks.is_empty() && self.picks.binary_search(&k).is_ok())
    }
}

/// The view table a root parameter has, as the title last bound it there:
/// its address, what describes it, and its list if it is a transient table
/// (a persistent table's is the state's, [`State::persistent`]).
#[derive(Default)]
struct SlotTable {
    table: u64,
    described: Described,
    built: Box<Built>,
}

/// Max capacity kept per vector inside a [`Built`] across list resets.
const BUILT_KEEP_BYTES: usize = 4 << 10;
/// Max recycled [`Built`] boxes kept per idle [`State`].
const BUILT_POOL_MOST: usize = 8;

fn reuse_built_vec<T>(v: &mut Vec<T>) {
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) > BUILT_KEEP_BYTES {
        *v = Vec::new();
    } else {
        v.clear();
    }
}

impl Built {
    /// Empties the built list and drops oversized per-vector capacities so
    /// idle command lists do not retain megabytes of descriptor-table scratch.
    fn reuse(&mut self) {
        self.made = false;
        self.owed = 0;
        self.lasts_mask = 0;
        reuse_built_vec(&mut self.entries);
        reuse_built_vec(&mut self.owing);
        reuse_built_vec(&mut self.words);
        reuse_built_vec(&mut self.bytes);
    }
}

impl SlotTable {
    fn forget(&mut self) {
        self.table = 0;
        self.described = Described::None;
        self.built.reuse();
    }
}

/// What an entry's word in a list is, for a walk again of the list
/// ([`State::list_entry`]): a staged view's slot or the null slot, found
/// again at every walk; or the list's own, which stands: a single slot
/// with a view of the entry's record made in it, a single slot with the
/// null view made for a view staging refused, the place of a constant
/// view's constants or of a view's bytes ([`bytes_word`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Own {
    None = 0,
    View = 1,
    Refused = 2,
    Place = 3,
}

const OWN_SHIFT: u32 = 30;
/// In an entry of [`Built::entries`]: making its memory readable is owed at
/// its next read by a stage ([`Built`]).
const OWED: u32 = 1 << 29;
/// In an entry of [`Built::entries`]: where its [`Lasts`] is (two bits).
const LASTS_SHIFT: u32 = 27;
/// This entry names bytes by their heap offset. Constants use the same shader
/// word tag, but only byte views participate in slot-only overrides.
const BYTE_VIEW: u32 = 1 << 26;

/// How long the work of making an entry's memory readable stands in its
/// list ([`Built`], [`Seen`]): until the list's bits of the view's kind are
/// emptied (a mirrored copy, a texture); until a write
/// lock on a buffer object opens (a buffer object's copy, whose read under
/// an open lock the list must note, `crate::bufobj::opened`); while the
/// list stands (a copy whose card buffer is the layer's, held by the list;
/// a constant view's place; the null slot).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum Lasts {
    Counts = 0,
    Opening = 1,
    List = 2,
    ReadOnly = 3,
}

impl Lasts {
    fn of(entry: u32) -> Lasts {
        match entry >> LASTS_SHIFT & 3 {
            1 => Lasts::Opening,
            2 => Lasts::List,
            3 => Lasts::ReadOnly,
            _ => Lasts::Counts,
        }
    }
}

impl Own {
    fn of(entry: u32) -> Own {
        match entry >> OWN_SHIFT {
            1 => Own::View,
            2 => Own::Refused,
            3 => Own::Place,
            _ => Own::None,
        }
    }
}

/// An entry of a list ([`State::list_entry`]): its word, whether its
/// memory's work is owed again at its next use, how long the work done
/// stands, and what the word is.
struct Entry {
    word: u32,
    owed: bool,
    lasts: Lasts,
    own: Own,
}

/// Where a table's list is, for [`State::built_mut`]: in the root slot,
/// or the state's for a persistent table.
#[derive(Clone, Copy)]
enum At {
    Slot(u8),
    Persistent(u32),
}

/// Where a stage's bind reads a table's list ([`State::table_lists`]): the
/// root parameter, the list's words (the table's, or the stage's own: the
/// table's with unsigned twins in place, or longer than the table), and
/// where they lie.
struct Placed {
    slot: u8,
    source: Source,
    len: usize,
    chunk: usize,
    offset: u64,
}

#[derive(Clone, Copy)]
enum Source {
    Table(At),
    /// From this word of `Scratch::words` on.
    Own(usize),
}

/// List word `word` as the card reads it: a view slot past the view heap's last slot, its null
/// slot ([`shaders::emit::view_heap_limit`]), as a word with the in-heap bit
/// ([`shaders::emit::CONSTANTS_IN_HEAP`]) stays an offset. Every list word the card reads
/// passes here.
fn bounded(word: u32) -> u32 {
    match shaders::emit::view_heap_limit() {
        limit if limit != 0 && word & shaders::emit::CONSTANTS_IN_HEAP == 0 => word.min(limit),
        _ => word,
    }
}

/// List word `word` as user data of kind `kind` gives it: [`bounded`] for
/// `shaders::emit::USER_VIEW_SLOT`; for `USER_VIEW_HOST_SLOT` and `USER_VIEW_AT` the heap view's
/// slot and the byte there where it names bytes in that view, else the slot [`bounded`] and 0.
/// The translation takes the slot as it is (`Lower::user_slot`).
fn slot_word(kind: u32, word: u32) -> u32 {
    use shaders::emit::{CONSTANTS_IN_HEAP, USER_VIEW_AT, USER_VIEW_SLOT, heap_view_slot};
    match (kind, word & CONSTANTS_IN_HEAP != 0) {
        (USER_VIEW_SLOT, _) => bounded(word),
        (USER_VIEW_AT, in_heap) => if in_heap { word << 4 } else { 0 },
        (_, in_heap) => if in_heap { heap_view_slot() } else { bounded(word) },
    }
}

/// `words` into the list's scratch memory at `to`, each [`bounded`].
///
/// # Safety
/// `to` has room for `words.len()` words nothing else writes.
unsafe fn put_bounded(words: &[u32], to: *mut u32, limit: u32) {
    // The heap limit is fixed at device setup. A signed minimum preserves
    // tagged offsets (negative) and lets LLVM clamp multiple slots at once.
    const { assert!(shaders::emit::CONSTANTS_IN_HEAP == 1 << 31) };
    let ceiling = match limit {
        0 => i32::MAX,
        n => n.min(i32::MAX as u32) as i32,
    };
    // Masked stores to upload memory are expensive on the EPYC Wine host.
    // Keep the full vectors unmasked and handle the final 0..7 slots separately.
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    let (words, to) = {
        use std::arch::x86_64::*;
        let (blocks, tail) = words.as_chunks::<8>();
        // SAFETY: AVX2 is enabled. Each unaligned load and store covers exactly
        // one full block. The caller provides space for all words including tail.
        unsafe {
            let max = _mm256_set1_epi32(ceiling);
            for (i, block) in blocks.iter().enumerate() {
                let v = _mm256_loadu_si256(block.as_ptr().cast());
                _mm256_storeu_si256(to.add(i * 8).cast(), _mm256_min_epi32(v, max));
            }
            let dst = to.add(blocks.len() * 8);
            if let Some((four, rest)) = tail.split_first_chunk::<4>() {
                let v = _mm_loadu_si128(four.as_ptr().cast());
                _mm_storeu_si128(dst.cast(), _mm_min_epi32(v, _mm256_castsi256_si128(max)));
                (rest, dst.add(4))
            } else {
                (tail, dst)
            }
        }
    };
    for (k, &w) in words.iter().enumerate() {
        let value = (w as i32).min(ceiling) as u32;
        // SAFETY: within the room the caller names. With AVX2 at most
        // three words remain. Keep these scalar even under PGO, which
        // otherwise emits a masked vector store to write-combined memory.
        unsafe {
            #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
            to.add(k).write_volatile(value);
            #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
            to.add(k).write(value);
        }
    }
}

#[test]
fn list_copy_clamps_only_untagged_slots() {
    use shaders::emit::CONSTANTS_IN_HEAP as TAG;
    let words = [0, 1, 6, 7, 8, TAG - 1, TAG, TAG + 8, u32::MAX].repeat(33);
    let mut out = vec![0; words.len() + 2];
    for limit in [0, 1, 7, 999_999, TAG - 1, TAG, u32::MAX] {
        for len in 0..=words.len() {
            out.fill(42);
            // SAFETY: the separate destination has room for len words after the guard.
            unsafe { put_bounded(&words[..len], out[1..].as_mut_ptr(), limit) };
            assert_eq!(out[0], 42);
            assert_eq!(out[len + 1], 42);
            for (&word, &actual) in words[..len].iter().zip(&out[1..]) {
                let expected = if limit != 0 && word & TAG == 0 { word.min(limit) } else { word };
                assert_eq!(actual, expected);
            }
        }
    }
}

#[inline]
fn find_placed<'a>(starts: &'a [Placed], start_by_slot: &[u8], slot: u8) -> Option<&'a Placed> {
    if let Some(&idx) = start_by_slot.get(usize::from(slot)) {
        if idx != u8::MAX {
            return starts.get(usize::from(idx));
        }
        if starts.len() < u8::MAX as usize {
            return None;
        }
    }
    starts.iter().find(|p| p.slot == slot)
}

/// The word the list of the table at root parameter `slot` holds for entry `k`.
#[inline]
fn listed_word<'a>(
    starts: &[Placed],
    start_by_slot: &[u8],
    words: &'a [u32],
    built: impl Fn(At) -> &'a [u32],
    slot: u8,
    k: usize,
) -> Option<u32> {
    let p = find_placed(starts, start_by_slot, slot)?;
    match p.source {
        Source::Table(at) => built(at).get(k).copied(),
        Source::Own(start) => words.get(start + k).copied().filter(|_| k < p.len),
    }
}

#[test]
fn a_slot_word_is_its_entrys_word_in_the_tables_list() {
    let placed = |slot, source, len| Placed { slot, source, len, chunk: 0, offset: 0 };
    let starts = [placed(1, Source::Own(2), 3), placed(4, Source::Table(At::Slot(4)), 2)];
    let mut by_slot = [u8::MAX; 64];
    for (i, p) in starts.iter().enumerate() { by_slot[usize::from(p.slot)] = i as u8; }
    let (words, standing) = ([9, 9, 10, 11, 12, 9], [20, 21]);
    let word = |slot, k| listed_word(&starts, &by_slot, &words, |_| &standing[..], slot, k);
    let found = [word(1, 0), word(1, 2), word(1, 3), word(4, 1), word(4, 2), word(2, 0)];
    assert_eq!(found, [Some(10), Some(12), None, Some(21), None, None]);
}

/// The staged slots (`crate::descriptor::stage::numbered`) a draw state's
/// tables named in its host list, a bit each: named (the state's lists
/// named the slot since it was made live, [`State::live`]), and made
/// readable with nothing left to do at a later use in the list
/// ([`Steady`]). A slot named is the same view, of the same copy, while the
/// state stays live, so the bits are emptied when it is made live again (a
/// new serial); the made-readable bits also at another host list (a
/// reset, a cut). Within the list: the bits of a copy whose card buffer is
/// the layer's (`owned_read`, `owned_write`) stand, as the list holds the
/// copy; those of a buffer object's copy (`object_read`) are emptied when
/// a write lock on an object has opened since (`crate::bufobj::opened`,
/// looked at before a bind's first entry); those of the other buffer
/// views when the list's refreshes are emptied (a title copy,
/// `HostList::refresh_key`); the textures' when a texture of the list goes
/// from another use to one that writes it (`HostList::texture_writes`).
#[derive(Default)]
struct Seen {
    /// The state's serial in the order of lists the bits stand under.
    live: u64,
    list: u64,
    refresh: u64,
    textures: u64,
    ro_textures: u64,
    /// `crate::bufobj::opened` as last looked at.
    opened: u64,
    named: Bits,
    /// Buffer views ready for a read, for unordered access; texture views
    /// ready for a read (writable textures vs immutable read-only textures).
    read: Bits,
    write: Bits,
    texture: Bits,
    ro_texture: Bits,
    /// Buffer views of a copy whose card buffer is the layer's, held by the
    /// list: ready for a read, for any use (the fed heap's, whose shader
    /// writes stay in it).
    owned_read: Bits,
    owned_write: Bits,
    /// Buffer views of a buffer object's copy ready for a read.
    object_read: Bits,
    /// How often the buffer views' bits (`read`, `write`), the texture
    /// views' (`texture`), read-only textures (`ro_texture`), and the buffer
    /// objects' (`object_read`) were emptied, each with `named` too.
    buffers_emptied: u64,
    textures_emptied: u64,
    ro_textures_emptied: u64,
    objects_emptied: u64,
}

/// What a later use of a view made readable needs in the same list
/// (`readable`'s answer): nothing until the list's refreshes are emptied, for
/// a read ([`Steady::Read`]) or any use ([`Steady::Any`]: a view of
/// nothing); nothing while the
/// list stands, for a read or (`writes`: the fed heap's) any use
/// ([`Steady::Held`]: a copy whose card buffer is the layer's, which the
/// list holds); nothing until a write lock on a buffer object opens, for a
/// read ([`Steady::Object`]); nothing until a texture of the list is
/// written, for a read ([`Steady::Texture`]).
#[derive(Clone, Copy)]
enum Steady {
    Read,
    Any,
    Held { writes: bool },
    Object,
    Texture,
    ReadOnlyTexture,
}

impl Steady {
    fn lasts(self) -> Lasts {
        match self {
            Steady::Read | Steady::Any | Steady::Texture => Lasts::Counts,
            Steady::Held { .. } => Lasts::List,
            Steady::Object => Lasts::Opening,
            Steady::ReadOnlyTexture => Lasts::ReadOnly,
        }
    }
}

impl Seen {
    fn clear(&mut self) {
        (self.live, self.list, self.refresh, self.textures, self.ro_textures) = (0, 0, 0, 0, 0);
        self.named.clear();
        self.empty_list_bits();
    }

    /// Every made-readable bit, at another host list or serial.
    fn empty_list_bits(&mut self) {
        self.read.clear();
        self.write.clear();
        self.texture.clear();
        self.ro_texture.clear();
        self.owned_read.clear();
        self.owned_write.clear();
        self.object_read.clear();
        self.buffers_emptied += 1;
        self.textures_emptied += 1;
        self.ro_textures_emptied += 1;
        self.objects_emptied += 1;
    }

    /// Before a bind of `list`'s tables, the state live with serial `live`.
    fn begin(&mut self, list: &HostList, live: u64) {
        if self.live != live {
            self.clear();
            self.live = live;
        }
        let id = list.id();
        if self.list != id {
            self.list = id;
            self.empty_list_bits();
            self.refresh = list.refresh_key().1;
            self.textures = list.texture_writes();
            self.ro_textures = list.ro_texture_writes();
        }
    }

    /// Like [`Self::ready`], assuming `stage_lists` already synced list counters.
    #[inline]
    fn ready_cached(&self, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            if texture {
                return None;
            }
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if texture {
                if kind != ResourceType::Srv {
                    return None;
                }
                if self.ro_texture.test(n) {
                    return Some(Lasts::ReadOnly);
                }
                self.texture.test(n).then_some(Lasts::Counts)
            } else {
                if self.object_read.test(n) {
                    return Some(Lasts::Opening);
                }
                self.read.test(n).then_some(Lasts::Counts)
            }
        }
    }

    /// Whether slot `n`'s view was made readable for a use of `kind` in
    /// `list`, with nothing left to do now, and how long that stands;
    /// `texture`: it views a texture.
    fn ready(&mut self, list: &HostList, n: usize, kind: ResourceType, texture: bool) -> Option<Lasts> {
        if kind == ResourceType::Uav {
            if self.owned_write.test(n) {
                return Some(Lasts::List);
            }
            if texture {
                return None;
            }
            self.refreshes_now(list);
            self.write.test(n).then_some(Lasts::Counts)
        } else {
            if self.owned_read.test(n) {
                return Some(Lasts::List);
            }
            if texture {
                if kind != ResourceType::Srv {
                    return None;
                }
                self.ro_textures_now(list);
                if self.ro_texture.test(n) {
                    return Some(Lasts::ReadOnly);
                }
                self.textures_now(list);
                self.texture.test(n).then_some(Lasts::Counts)
            } else {
                if self.object_read.test(n) {
                    return Some(Lasts::Opening);
                }
                self.refreshes_now(list);
                self.read.test(n).then_some(Lasts::Counts)
            }
        }
    }

    /// Slot `n`'s view was made readable in `list`, `steady` so.
    fn made_ready(&mut self, list: &HostList, n: usize, steady: Steady) {
        match steady {
            Steady::Held { writes } => {
                self.owned_read.set(n);
                if writes {
                    self.owned_write.set(n);
                }
            }
            Steady::Object => self.object_read.set(n),
            Steady::Read | Steady::Any => {
                self.refreshes_now(list);
                self.read.set(n);
                if matches!(steady, Steady::Any) {
                    // (A view of nothing is a texture view to `quick` too.)
                    self.textures_now(list);
                    self.write.set(n);
                    self.texture.set(n);
                }
            }
            Steady::Texture => {
                self.textures_now(list);
                self.texture.set(n);
            }
            Steady::ReadOnlyTexture => {
                self.ro_textures_now(list);
                self.ro_texture.set(n);
            }
        }
    }

    fn ro_textures_now(&mut self, list: &HostList) {
        let writes = list.ro_texture_writes();
        if writes != self.ro_textures {
            self.ro_textures = writes;
            self.ro_texture.clear();
            self.ro_textures_emptied += 1;
        }
    }

    fn refreshes_now(&mut self, list: &HostList) {
        let epoch = list.refresh_key().1;
        if epoch != self.refresh {
            self.refresh = epoch;
            self.read.clear();
            self.write.clear();
            self.buffers_emptied += 1;
        }
    }

    fn textures_now(&mut self, list: &HostList) {
        let writes = list.texture_writes();
        if writes != self.textures {
            self.textures = writes;
            self.texture.clear();
            self.textures_emptied += 1;
        }
    }

    /// Before a bind's first entry (and only then: an ask of a buffer
    /// object's copy at that bind saw every lock this count includes).
    fn objects_now(&mut self) {
        let opened = crate::bufobj::opened();
        if opened != self.opened {
            self.opened = opened;
            self.object_read.clear();
            self.objects_emptied += 1;
        }
    }
}

/// A staged entry of a list, for the report's counts (diagnostics builds):
/// its slot answered by the kept views' table, by the slot its record
/// carried, by the fallback (the binding thread's views of per-frame
/// memory, the views of placed memory kept by address), made now; the
/// list's first sight of the slot, a later one.
#[derive(Clone, Copy)]
enum Sight {
    Table,
    Carried,
    Fallback,
    Made,
    First,
    Repeat,
}

#[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))]
fn count_view(sight: Sight) {
    #[cfg(feature = "diagnostics")]
    crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SIGHTS + sight as usize, 1);
}

/// Bits by number, grown as set; emptied by the words set since.
#[derive(Default)]
struct Bits {
    words: Vec<u64>,
    set: Vec<u32>,
}

impl Bits {
    fn test(&self, n: usize) -> bool {
        self.words.get(n / 64).is_some_and(|w| w & 1 << (n % 64) != 0)
    }

    fn set(&mut self, n: usize) {
        let at = n / 64;
        if at >= self.words.len() {
            self.words.resize(at + 1, 0);
        }
        if self.words[at] == 0 {
            self.set.push(at as u32);
        }
        self.words[at] |= 1 << (n % 64);
    }

    fn clear(&mut self) {
        for at in self.set.drain(..) {
            self.words[at as usize] = 0;
        }
    }
}

/// Single dynamic slots a list takes at a time (`State::single`).
const SINGLES_AT_ONCE: u32 = 16;

/// The most entries a table's list has: a selected entry past it (an index
/// from a root constant) is not written.
const LIST_MOST: u32 = 1 << 14;

/// How many of the entries of `table`, a handle that lies in `heap`
/// ([`crate::descriptor::Heap::index`]), lie in the heap: the first so
/// many. Entry k, at `table` + 32·k, is at or past the heap's start as
/// `table` is, so it lies in the heap exactly when it is below the heap's
/// end ([`crate::descriptor::Heap::end`]): when k < ceil((end − table) / 32).
/// Found once for a table, so that no entry's test divides; past these, an
/// entry has no record (`State::list_entry` names the null slot).
fn entries_in(heap: &crate::descriptor::Heap, table: u64) -> u32 {
    u32::try_from(heap.end().saturating_sub(table).div_ceil(32)).unwrap_or(u32::MAX)
}

/// A table's constant view of `size` bytes at `address` inside a piece
/// (`crate::pieces`), not on 256 bytes of its buffer: where no program was
/// declared to write the piece, its bytes are its system copy's, read into
/// the list's scratch memory now, and the view reads them there. A piece's
/// system copy is final while the piece lives (a placed buffer's from its
/// place to its release; a vertex copy is not filled again after a bind).
/// None where a program was declared to write it (the card's bytes are not
/// the system copy's) or with no scratch memory: the copy on the card is
/// kept.
fn piece_constants(list: &HostList, address: u64, size: u32) -> Option<Constants> {
    let Some(from) = crate::pieces::readable_unwritten(address, u64::from(size), crate::pieces::Reader::Constants) else {
        crate::host::count_card_constants(10);
        return None;
    };
    let Some((buffer, offset, _, to)) = list.scratch_view(u64::from(size)) else {
        crate::host::count_card_constants(11);
        return None;
    };
    // SAFETY: `size` bytes of the list's scratch memory, which it holds
    // until its reset.
    let into = unsafe { std::slice::from_raw_parts_mut(to, size as usize) };
    if !crate::host::read_title(from as *const u8, into) {
        return None;
    }
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Where a draw reads the constants of a table's constant view
/// ([`table_constants`]).
enum Constants {
    /// In the heap view (`HostHeap::heap_view`), at this offset in units of
    /// 16 bytes: the card reads the fed heap's bytes where they are.
    InHeap(u32),
    /// At this byte of a buffer of the host's, on 256 bytes with room for
    /// the view: a raw view is made of them at a slot of the list's own.
    At(ID3D12Resource, u64),
}

/// Where a table's constant view of `size` bytes at `address` reads its
/// constants for a draw of `list`: in the heap view of `host`, the title's
/// graphics heap fed in the card's memory; the copy on the card where
/// flights write them; the host copy of memory the GPU owns (inside a
/// piece, off 256 bytes: the list's scratch memory, filled now from the
/// piece's system copy); else the list's scratch memory, filled
/// when it is submitted (none without scratch memory).
fn table_constants(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    heap_view: Option<(u64, u64)>,
    memo: &mut Memo,
    address: u64,
    size: u32,
    touches: &mut BufferTouchLog,
) -> Option<Constants> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    // Fast path: hoisted heap_view range + fed_held_list avoids atomic loads
    // and `heapfeed::copy_holding` on repeat InHeap constant views.
    if let Some(units) = in_heap_units(list, None, heap_view, address, size, touches) {
        #[cfg(feature = "diagnostics")]
        {
            crate::host::count_card_constants(12);
            drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
        }
        return Some(Constants::InHeap(units));
    }
    // Fed in the card's memory (`crate::heapfeed`): read where it is, at its
    // offset in the heap view. Its bytes are complete before the list is
    // closed (announced before, and the list's submission goes behind their
    // copies). The ask for its refresh moves no bytes: the submission reads
    // it as the list's read of that memory.
    if let Some(shadow) = crate::heapfeed::copy_holding(address, u64::from(size)) {
        if let Some(units) = host.heap_view(address, size) {
            touches.record(list, shadow, address, u64::from(size), 0);
            #[cfg(feature = "diagnostics")]
            {
                crate::host::count_card_constants(12);
                drawstat::add(drawstat::CONSTANTS_OFF_256, u64::from(!address.is_multiple_of(256)));
            }
            return Some(Constants::InHeap(units));
        }
        // No heap view: on 256 bytes with the view's room, bound in the card
        // buffer where it is, as a root view is; else filled from title
        // memory below.
        if shadow.room(address) >= u64::from(size).next_multiple_of(256)
            && let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256))
        {
            touches.record(list, shadow, address, u64::from(size), 0);
            return Some(Constants::At(shadow.buffer.clone(), offset));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::CONSTANTS_NOT_VIEWED, 1);
    }
    // Memory whose bytes are in a buffer on the card (what flights' shaders
    // write, or memory the GPU owns): read there. On 256 bytes with the
    // view's room they are read where they are, as the console reads them
    // and as a root view is (`root_view`): the title's barriers order the
    // read behind the write. Elsewhere the bytes are copied on the card
    // into the list's constants buffer, a copy between two transitions
    // behind a wait for every earlier store; or, inside a piece no program
    // writes, read on the CPU from its system copy.
    let mut on_card = |shadow: &std::sync::Arc<crate::shadow::Shadow>, which: usize| {
        touches.record(list, shadow, address, u64::from(size), 0);
        let gpu = shadow.gpu(address);
        let reason = if !gpu.is_multiple_of(256) {
            if address.is_multiple_of(256) {
                crate::host::count_card_constants(7);
            }
            // Inside a piece: its system copy's bytes, read on the CPU with
            // no copy on the card where no program writes the piece
            // ([`piece_constants`]).
            if shadow.pieces_buffer() {
                crate::host::count_card_constants(8);
                if let Some(at) = piece_constants(list, address, size) {
                    crate::host::count_card_constants(9);
                    return Some(at);
                }
            }
            crate::host::count_card_constants(which + 1);
            "not on 256 bytes of the host buffer"
        } else if shadow.room(address) < u64::from(size).next_multiple_of(256) {
            crate::host::count_card_constants(which + 2);
            "no room for the view in the host buffer"
        } else if let Some(offset) = shadow.offset_in(address).filter(|at| at.is_multiple_of(256)) {
            crate::host::count_card_constants(which);
            return Some(Constants::At(shadow.buffer.clone(), offset));
        } else {
            "not on 256 bytes of the host buffer's own bytes"
        };
        // The first copies in each 64 KiB of title memory, named: what the
        // title keeps there says what would let the view be bound.
        static NAMED: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
        static NAMED_FULL: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !NAMED_FULL.load(Ordering::Relaxed) {
            let mut named = NAMED.lock().unwrap_or_else(|e| e.into_inner());
            if named.len() < 32 && !named.contains(&(address >> 16)) {
                named.push(address >> 16);
                if named.len() >= 32 {
                    NAMED_FULL.store(true, Ordering::Relaxed);
                }
                let (start, len) = shadow.span();
                tracing::debug!(
                    "constant view: copied on the card ({reason}): title {address:#x}, {size} bytes, {:#x} bytes into \
                     the copy of {start:#x}+{len:#x}",
                    address - start,
                );
            }
        }
        list.card_constants_at(shadow, address, u64::from(size)).map(|(buffer, at)| Constants::At(buffer, at))
    };
    if crate::host::flights_write(address as usize, address as usize + size as usize)
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)
        && !shadow.writes_stay()
        && crate::host::flights_write_only(shadow, address as usize, address as usize + size as usize)
        && let Some(at) = on_card(shadow, 0)
    {
        return Some(at);
    }
    if (crate::regions::owned(address as usize, size as usize) || crate::pieces::holds(address, u64::from(size)))
        && let Some(shadow) = memo.find_ref(address, u64::from(size), Asker::Constants)
        && shadow.owned()
        && let Some(at) = on_card(shadow, 3)
    {
        return Some(at);
    }
    if crate::regions::touches_owned(address as usize, size as usize) {
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, size as usize);
    }
    let (buffer, offset, _, to) = list.scratch_view(u64::from(size))?;
    list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
    #[cfg(feature = "diagnostics")]
    drawstat::add(drawstat::CONSTANTS_FILLED, 1);
    Some(Constants::At(buffer.to_owned(), offset))
}

/// Diagnostics: the hash of the program of `pipeline` translated as `t`.
#[cfg(feature = "diagnostics")]
fn program_of(pipeline: usize, t: &crate::pipeline::Translated) -> String {
    crate::pipeline::host_pipeline(pipeline as This)
        .and_then(|p| p.stages.iter().find(|s| std::ptr::eq(s.translated(), t)))
        .map_or_else(|| "?".to_owned(), |s| s.shader.hash.to_string())
}

/// Draws recorded on the host GPU so far, give or take the last 63 of
/// each recording thread ([`count_drawn`]).
static DRAWN: AtomicU64 = AtomicU64::new(0);

pub(crate) fn drawn() -> u64 {
    DRAWN.load(Ordering::Relaxed)
}

/// A draw recorded on the host: counted on the thread and added to
/// [`DRAWN`] 64 at a time, so the recording threads do not pass its cache
/// line between them at every draw.
fn count_drawn() {
    thread_local!(static COUNT: std::cell::Cell<u8> = const { std::cell::Cell::new(0) });
    COUNT.with(|c| {
        let n = c.get().wrapping_add(1) % 64;
        c.set(n);
        if n == 0 {
            DRAWN.fetch_add(64, Ordering::Relaxed);
        }
    });
}

/// Draws, mesh dispatches and dispatches recorded but not run on the host
/// (no host pipeline) since the last call.
pub(crate) fn take_dropped() -> u64 {
    DROPPED.swap(0, Ordering::Relaxed)
}

/// A root SRV's dynamic slot in a list, and the host copy it shows.
type RootSlot = (u32, Option<std::sync::Arc<crate::shadow::Shadow>>);

/// Buffer views of the heap whose slot showed another host buffer than
/// the copy the pass brought up to date for them, since the start
/// (diagnostics; for the memory line). It stays 0 while the pass and the
/// slots agree.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_VIEWS_ELSEWHERE: AtomicU64 = AtomicU64::new(0);
/// Draws that recorded their vertex buffers or index buffer on the host
/// list, and draws that found both as recorded ([`State::input_buffers`]).
#[cfg(feature = "diagnostics")]
static INPUT_SETS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The diagnostics report's line of [`INPUT_SETS`].
#[cfg(feature = "diagnostics")]
pub(crate) fn input_report(frames: f64) {
    let n = |k: usize| INPUT_SETS[k].swap(0, Ordering::Relaxed) as f64 / frames;
    tracing::debug!(
        "vertex and index buffers per frame: draws that recorded them on their host list {:.0}, draws that found them as \
         recorded {:.0}",
        n(0),
        n(1)
    );
}
/// Passes over the view heap's buffer views for shaders that pick them by
/// index ([`State::heap_buffers`]), and the microseconds they took.
pub(crate) static HEAP_BUFFER_PASSES: AtomicU64 = AtomicU64::new(0);
pub(crate) static HEAP_BUFFER_MICROS: AtomicU64 = AtomicU64::new(0);
/// Buffer views the pass looked at, and the host copies it refreshed.
pub(crate) static HEAP_PASS_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Of the views looked at, by what named them: the slot was written; a
/// release ended its view; the host copies of its memory changed; a pass
/// over every slot (a heap's first, or after more releases or changes than
/// their logs keep); in a diagnostics build, the sweep's share
/// (`SWEEP_PASSES`).
pub(crate) static HEAP_PASS_WHY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// What the sweep's looks found that none of the events had named
/// ([`Picks::unheard`]): a view that had ended; a view whose memory has no
/// copy any more; a copy where there was none; another copy; another range
/// of the same copy. While these stay 0 the events name every slot whose
/// answer changes, and the sweep finds nothing.
#[cfg(feature = "diagnostics")]
pub(crate) static HEAP_SWEEP_FOUND: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
/// Passes in which the sweep comes round to every buffer view of the heap
/// once.
#[cfg(feature = "diagnostics")]
const SWEEP_PASSES: usize = 16;

/// What the pass over the buffer views shaders pick by index
/// ([`State::heap_buffers`]) keeps of a title slot from pass to pass.
struct Picked {
    /// The host copy the slot's view reads and the range `[from, to)` it
    /// reads there; none while its memory has no copy.
    copy: Option<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)>,
    /// The title memory whose host copies decide `copy`
    /// (`descriptor::host::buffer_copy_watched`).
    watch: (u64, u64),
    /// The view table's entry the slot's record names, if it names one.
    entry: Option<u32>,
}

impl PartialEq for Picked {
    fn eq(&self, other: &Self) -> bool {
        self.entry == other.entry && self.watch == other.watch && match (&self.copy, &other.copy) {
            (Some((a, from, to)), Some((b, other_from, other_to))) => {
                from == other_from && to == other_to && std::sync::Arc::ptr_eq(a, b)
            }
            (None, None) => true,
            _ => false,
        }
    }
}

/// The pass's slots of one host heap, with what names the ones to look at
/// again: a release by the entry of the view it ends, a change of host
/// copies by the memory it is told for.
#[derive(Default)]
struct Picks {
    passes: u64,
    /// The counts of copy changes (`descriptor::stage::seq`) and of ended
    /// views (`descriptor::ended_count`) the last pass began at.
    seq: u64,
    ended: u64,
    /// Where the sweep's next share begins.
    #[cfg(feature = "diagnostics")]
    cursor: u32,
    slots: crate::host::FastMap<u32, Picked>,
    /// (entry, slot) of the slots whose record names a table entry.
    by_entry: std::collections::BTreeSet<(u32, u32)>,
    /// The slots of each watched range.
    by_watch: Watches,
    /// Per host copy that slots' views read (by the copy's address): what
    /// they read of it ([`Span`]). Kept as slots are taken and put: a pass
    /// refreshes each copy over the span its views cover, and working the
    /// spans out from every slot at every pass was most of the pass (some
    /// 80,000 slots for 6,400 copies, each hashed into a map made anew).
    spans: crate::host::FastMap<usize, Span>,
    /// GPU-resident copies with no per-range work. Each recording keeps its own snapshot.
    held: std::sync::Arc<crate::host::HeapCopies>,
    /// The slots whose view reads a copy.
    views: u32,
}

#[derive(Default)]
struct Watches {
    by_length: std::collections::BTreeMap<u32, std::collections::BTreeSet<(u64, u64, u32)>>,
}

impl Watches {
    fn class((from, to): (u64, u64)) -> u32 {
        to.saturating_sub(from).max(1).ilog2()
    }

    fn insert(&mut self, range: (u64, u64), slot: u32) {
        self.by_length.entry(Self::class(range)).or_default().insert((range.0, range.1, slot));
    }

    fn remove(&mut self, range: (u64, u64), slot: u32) {
        let class = Self::class(range);
        if let Some(watches) = self.by_length.get_mut(&class) {
            watches.remove(&(range.0, range.1, slot));
            if watches.is_empty() {
                self.by_length.remove(&class);
            }
        }
    }

    /// Appends slots intersecting the sorted, disjoint ranges from [`joined`].
    fn affected(&self, changes: &[(u64, u64)], slots: &mut Vec<u32>) {
        for (&class, watches) in &self.by_length {
            // A watch in this class can start at most max_len - 1 bytes before a changed range and overlap it.
            let max_len = u64::MAX >> (63 - class);
            let mut previous_end = 0;
            for &(from, to) in changes {
                // A watch starting before the previous change ended was already reported if it reaches this change.
                let first = previous_end.max(from.saturating_sub(max_len - 1));
                previous_end = to;
                if first < to {
                    let possible = watches.range((first, 0, 0)..(to, 0, 0));
                    slots.extend(possible.filter_map(|&(_, end, slot)| (end > from).then_some(slot)));
                }
            }
        }
    }
}

/// The views of [`Picks`]' slots that read one host copy: where they begin
/// and end in title memory, each with the number of views there. The span
/// they cover is from the lowest beginning to the highest end.
struct Span {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    from: std::collections::BTreeMap<u64, u32>,
    to: std::collections::BTreeMap<u64, u32>,
}

/// Per host view heap: what each slot's buffer view reads, kept from pass to
/// pass ([`Picks`]). A heap's entry is dropped with the heap
/// ([`forget_heap`]). Without that, entries for destroyed heaps outlive them
/// for the run, and a recycled `HostHeap` address would reuse stale passes,
/// slots, spans and copies — the stale state is the worse half of the bug.
static HEAP_PICKS: std::sync::Mutex<Option<std::collections::HashMap<usize, Picks>>> =
    std::sync::Mutex::new(None);

/// Drops the per-heap buffer-view cache when a title descriptor heap's
/// `HostHeap` is destroyed (`crate::descriptor::Heap::drop`).
pub(crate) fn forget_heap(host: &crate::descriptor::host::HostHeap) {
    forget_heap_at(std::ptr::from_ref(host) as usize);
}

/// [`forget_heap`] by the address `heap_buffers` keys `Picks` by.
fn forget_heap_at(host_ptr: usize) {
    // Take the entry out under the lock and drop it after: a large view
    // heap's `Picks` holds tens of thousands of entries and `Arc<Shadow>`s,
    // and every recording thread passes through this mutex.
    let gone = HEAP_PICKS
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .and_then(|kept| kept.remove(&host_ptr));
    drop(gone);
}

impl Picks {
    fn take(&mut self, slot: u32) -> Option<Picked> {
        let was = self.slots.remove(&slot)?;
        if let Some(entry) = was.entry {
            self.by_entry.remove(&(entry, slot));
        }
        if let Some((shadow, from, to)) = &was.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if shadow.heap_hold() {
                let held = std::sync::Arc::make_mut(&mut self.held);
                let count = &mut held.get_mut(&key).expect("picked heap copy").1;
                *count -= 1;
                if *count == 0 {
                    held.remove(&key);
                }
            } else if let Some(span) = self.spans.get_mut(&key) {
                for (ends, at) in [(&mut span.from, from), (&mut span.to, to)] {
                    if let Some(n) = ends.get_mut(at) {
                        *n -= 1;
                        if *n == 0 {
                            ends.remove(at);
                        }
                    }
                }
                if span.from.is_empty() {
                    self.spans.remove(&key);
                }
            }
            self.views -= 1;
        }
        self.by_watch.remove(was.watch, slot);
        Some(was)
    }

    fn put(&mut self, slot: u32, picked: Picked) {
        if let Some(entry) = picked.entry {
            self.by_entry.insert((entry, slot));
        }
        if let Some((shadow, from, to)) = &picked.copy {
            let key = std::sync::Arc::as_ptr(shadow) as usize;
            if shadow.heap_hold() {
                std::sync::Arc::make_mut(&mut self.held).entry(key).or_insert_with(|| (shadow.clone(), 0)).1 += 1;
            } else {
                let span = self.spans.entry(key).or_insert_with(|| Span {
                    shadow: shadow.clone(),
                    from: Default::default(),
                    to: Default::default(),
                });
                *span.from.entry(*from).or_default() += 1;
                *span.to.entry(*to).or_default() += 1;
            }
            self.views += 1;
        }
        self.by_watch.insert(picked.watch, slot);
        self.slots.insert(slot, picked);
    }

    /// What a look at a slot no event named found changed, as an index of
    /// [`HEAP_SWEEP_FOUND`]: `before` and `now` what was kept of the slot
    /// and what is, `alive` whether its record names a view now.
    #[cfg(feature = "diagnostics")]
    fn unheard(before: Option<&Picked>, alive: bool, now: Option<&Picked>) -> Option<usize> {
        let had = before.and_then(|p| p.copy.as_ref());
        let has = now.and_then(|p| p.copy.as_ref());
        match (had, has) {
            (_, None) if before.is_some() && !alive => Some(0),
            (Some(_), None) => Some(1),
            (None, Some(_)) => Some(2),
            (Some(a), Some(b)) if !std::sync::Arc::ptr_eq(&a.0, &b.0) => Some(3),
            (Some(a), Some(b)) if (a.1, a.2) != (b.1, b.2) => Some(4),
            _ => None,
        }
    }
}

/// `ranges` in order, those that meet joined.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.sort_unstable();
    let mut write = 0;
    for read in 0..ranges.len() {
        let (start, end) = ranges[read];
        if write > 0 && start <= ranges[write - 1].1 {
            ranges[write - 1].1 = ranges[write - 1].1.max(end);
        } else {
            ranges[write] = (start, end);
            write += 1;
        }
    }
    ranges.truncate(write);
    ranges
}

#[cfg(test)]
mod joined_in_place_tests {
    use super::joined;

    #[test]
    fn joins_overlapping_adjacent_and_nested_ranges_in_place() {
        let mut ranges = Vec::with_capacity(16);
        ranges.extend([
            (20, 30),
            (10, 20),
            (12, 15),
            (35, 40),
            (35, 38),
            (50, 60),
        ]);
        let capacity = ranges.capacity();

        let joined = joined(ranges);

        assert_eq!(joined, [(10, 30), (35, 40), (50, 60)]);
        assert_eq!(joined.capacity(), capacity);
    }

    #[test]
    fn watch_lookup_matches_a_scan_and_reports_each_slot_once() {
        let end = u64::MAX;
        let ranges = [(0, end), (0, 8), (8, 24), (8, 24), (32, 33), (end - 2, end), (end, end)];
        let mut watches = super::Watches::default();
        for (slot, &range) in ranges.iter().enumerate() {
            watches.insert(range, slot as u32);
        }
        watches.remove(ranges[2], 2);
        for changes in [vec![], vec![(8, 9)], vec![(2, 3), (23, 32), (end - 1, end)], vec![(0, end)]] {
            let mut actual = Vec::new();
            watches.affected(&changes, &mut actual);
            actual.sort_unstable();
            let expected: Vec<_> = ranges.iter().enumerate().filter_map(|(slot, &(start, end))| {
                (slot != 2 && changes.iter().any(|&(from, to)| start < to && end > from)).then_some(slot as u32)
            }).collect();
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn joins_empty_ranges_without_allocating() {
        let ranges = Vec::new();
        let joined = joined(ranges);
        assert!(joined.is_empty());
    }
}

#[cfg(feature = "diagnostics")]
/// Whether one of the ranges of [`joined`] meets `[start, end)`.
fn meets(joined: &[(u64, u64)], (start, end): (u64, u64)) -> bool {
    // The first that ends past `start`: they are apart, so in order by
    // their ends too.
    let k = joined.partition_point(|r| r.1 <= start);
    joined.get(k).is_some_and(|r| r.0 < end)
}
static DROPPED: AtomicU64 = AtomicU64::new(0);


/// The host address of a root constant buffer view: its buffer's host
/// copy, or for a constant buffer not 256-byte aligned there (the console
/// needs 16) a copy in upload memory.
/// shortcut: a root view has no size; constant buffers are taken as 64 KiB
/// (cut at their buffer's end).
///
/// `size`: what the engine's setter stored for the view (0: nothing).
fn root_view(list: &HostList, memo: &mut Memo, touches: &mut BufferTouchLog, address: u64) -> Option<u64> {
    // A root view at a null address: a buffer of zeros, what a null view
    // reads, and no copy of the memory from 0 on.
    if crate::shadow::in_null_page(address) {
        return crate::shadow::zeros();
    }
    let shadow = memo.find_ref(address, 1, Asker::RootCbv)?;
    let len = shadow.left(address).min(1 << 16);
    let gpu = shadow.gpu(address);
    if gpu % 256 == 0 {
        touches.record(list, shadow, address, len, 0);
        return Some(gpu);
    }
    // Memory the GPU owns: from its host copy, on the card where the list
    // stands.
    if shadow.owned() {
        touches.record(list, shadow, address, len, 0);
        if let Some(gpu) = list.card_constants(shadow, address, len) {
            crate::host::count_card_constants(6);
            return Some(gpu);
        }
        crate::regions::refused(crate::regions::Refused::Constants, address as usize, len as usize);
    }
    let (gpu, to) = list.scratch(len)?;
    list.defer_fill(to, address as *const u8, len as usize, crate::host::StepFrom::FillRoot);
    Some(gpu)
}

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
fn refresh_root_srv(
    list: &HostList,
    touches: &mut BufferTouchLog,
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    size: u64,
    len: u64,
) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        touches.record(list, shadow, address, len, 1);
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    touches.record(list, shadow, address, len, 0);
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

/// One root parameter's argument as the host list has it.
#[derive(Default)]
struct Had {
    /// 0 while not known, else the [`Arg`].
    kind: u8,
    /// A view's address or a table's handle.
    value: u64,
    /// A block of constants.
    words: Vec<u32>,
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and vkd3d-proton does not compare
/// them: every set marks its parameter dirty, and the next draw sends the
/// driver what is dirty (the constants, the tables' offsets, the root
/// descriptors), equal or not.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A dword written
/// alone into a block of constants leaves the block not known
/// ([`Sent::forget`]).
#[derive(Default)]
struct Sent {
    had: [Vec<Had>; 2],
}

impl Sent {
    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    fn begin(&mut self, compute: bool) {
        self.had[usize::from(compute)].iter_mut().for_each(|h| h.kind = 0);
    }

    fn forget(&mut self, compute: bool, param: u32) {
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = 0;
        }
    }

    fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        &mut had[param as usize]
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        let table = kind == Arg::Table;
        let had = self.at(compute, param);
        if (had.kind, had.value) == (kind as u8, value) {
            add(if table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return;
        }
        (had.kind, had.value) = (kind as u8, value);
        add(if table { N::RootTables } else { N::RootViews }, 1);
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants use Sent::constants"),
            }
        }
    }

    /// Update the same per-list state used by begin and forget, returning
    /// the word range the caller must write at this bind point.
    fn update_constants(&mut self, compute: bool, param: u32, values: &[u32]) -> std::ops::Range<usize> {
        let had = self.at(compute, param);
        let previous = (had.kind == Arg::Constants as u8).then_some(had.words.as_slice());
        let range = constant_span(previous, values);
        if range.is_empty() {
            return range;
        }
        had.kind = Arg::Constants as u8;
        let changed = &values[range.clone()];
        if had.words.len() == values.len() {
            had.words[range.clone()].copy_from_slice(changed);
        } else {
            had.words.clear();
            had.words.extend_from_slice(values);
        }
        range
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        let range = self.update_constants(compute, param, values);
        if range.is_empty() {
            add(N::RootConstantsSame, 1);
            return;
        }
        let changed = &values[range.clone()];
        add(N::RootConstants, 1);
        let (l, count, offset) = (&list.list, changed.len() as u32, range.start as u32);
        // SAFETY: the caller covers the parameter. Words outside the span are
        // already set on this list for this signature and bind point.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, changed.as_ptr().cast(), offset);
            }
        }
    }
}

// D3D12 preserves untouched root constants. Keep one call even when
// unchanged words separate the first and last changed word.
fn constant_span(old: Option<&[u32]>, new: &[u32]) -> std::ops::Range<usize> {
    let Some(old) = old.filter(|v| v.len() == new.len()) else {
        return 0..new.len();
    };
    if old == new {
        return 0..0;
    }
    let first = old.iter().zip(new).position(|(a, b)| a != b).unwrap();
    let tail = old[first + 1..]
        .iter()
        .rev()
        .zip(new.iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    first..new.len() - tail
}
#[cfg(test)]
mod constant_span_tests {
    use super::{State, constant_span};

    #[test]
    fn root_changes_and_list_reset_invalidate_cached_words() {
        let mut state = State::default();
        let a = [1, 2, 3, 4];
        let b = [1, 9, 3, 4];
        // Stand in only for the D3D12 call. Use the real signature cache,
        // invalidation operations and range selection on both bind points.
        state.bind_root_if_changed(false, 1, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &a), 0..4);
        state.bind_root_if_changed(false, 1, || panic!("same signature rebound"));
        assert_eq!(state.sent.update_constants(false, 0, &b), 1..2);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..0);

        // An isolated word write invalidates just its parameter.
        state.sent.forget(false, 0);
        assert_eq!(state.sent.update_constants(false, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..0);

        // A graphics signature change leaves the compute arguments intact.
        state.bind_root_if_changed(false, 2, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(false, 1, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 1..2);
        state.host_compute_lost();
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..0);

        // Reset and reuse the same list, signatures and values.
        state.reset(std::ptr::null());
        state.bind_root_if_changed(false, 2, || {});
        state.bind_root_if_changed(true, 1, || {});
        assert_eq!(state.sent.update_constants(false, 0, &a), 0..4);
        assert_eq!(state.sent.update_constants(true, 0, &b), 0..4);
    }

    #[test]
    fn root_invalidation_and_constant_span() {
        let a = [1, 2, 3, 4, 5, 6];
        let b = [1, 7, 3, 8, 5, 6];
        assert_eq!(constant_span(None, &a), 0..6);
        assert_eq!(constant_span(Some(&a[..3]), &a), 0..6);
        assert_eq!(constant_span(Some(&a), &a), 0..0);
        assert_eq!(constant_span(Some(&a), &b), 1..4);
    }
    #[test]
    fn changing_constants_reconstruct_every_word() {
        let mut seed = 23u64;
        for len in 1..=64 {
            let mut old = vec![0; len];
            for i in 0..500 {
                let mut new = old.clone();
                for _ in 0..i % 9 {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    new[(seed >> 32) as usize % len] = seed as u32;
                }
                let r = constant_span((i % 13 != 0).then_some(old.as_slice()), &new);
                if i % 13 == 0 {
                    assert_eq!(r, 0..len);
                }
                old[r.clone()].copy_from_slice(&new[r]);
                assert_eq!(old, new);
            }
        }
    }
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The scratch (or vertex-range) size `rects * factor * stride`, refusing
/// overflow instead of wrapping: a wrapped size would hand the GPU a tiny
/// buffer for a huge draw.
fn rects_scratch_len(rects: u64, factor: u64, stride: u64) -> Option<u64> {
    rects.checked_mul(factor)?.checked_mul(stride)
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

impl State {
    fn bind_root_if_changed(&mut self, compute: bool, root: usize, set: impl FnOnce()) {
        if self.host_roots[usize::from(compute)] != root {
            set();
            self.host_roots[usize::from(compute)] = root;
            self.sent.begin(compute);
        }
    }

    pub(crate) fn reset(&mut self, pipeline: This) {
        self.clear();
        self.pipeline = pipeline as usize;
    }

    /// What dropping it and taking `State::default()` did, keeping the
    /// containers' capacity (`crate::host::Reuse`): the dynamic slots given
    /// back first, as [`Drop`] does, then each field in the order of its
    /// declaration, the order they were dropped in (what the slots showed,
    /// `held`, the state's place in the order of lists and the root slots'
    /// copies, goes after the slots).
    pub(crate) fn clear(&mut self) {
        use crate::host::Reuse;
        let State {
            pipeline,
            cached_pipeline,
            heaps,
            graphics,
            compute,
            vertex,
            index,
            targets,
            depth,
            depth_state,
            targets_noted,
            topology,
            topology_set,
            target_handles,
            depth_handle,
            targets_set,
            target_views,
            depth_view,
            viewports,
            scissors,
            blend,
            stencil,
            depth_bounds,
            quad_mask,
            quad_classed,
            quad_bits,
            #[cfg(feature = "diagnostics")]
            quad_unused,
            #[cfg(feature = "diagnostics")]
            views,
            host_pipeline,
            host_roots,
            sent: _,
            host_heaps,
            heap_tables,
            dynamic,
            held,
            live,
            seen,
            root_uav_slots,
            table_slots,
            persistent,
            built_pool,
            lent,
            singles,
            list_views,
            tables_gone,
            upload_blocks,
            upload_bounds,
            part,
            scratch,
            memo,
            input_vertex,
            input_index,
            input_copies,
            table_slab,
            seen_psos,
            const_views,
            deferred_touches,
            deferred_touch_recent,
            touches,
        } = self;
        for &(heap, first, n) in dynamic.iter() {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        *pipeline = 0;
        *cached_pipeline = (0, 0);
        *heaps = [0; 2];
        graphics.reuse();
        compute.reuse();
        *vertex = [VertexView::default(); 32];
        *index = IndexView::default();
        targets.reuse();
        *depth = 0;
        *depth_state = 0;
        *targets_noted = None;
        *topology = 0;
        *topology_set = false;
        target_handles.reuse();
        *depth_handle = 0;
        *targets_set = false;
        target_views.reuse();
        *depth_view = None;
        viewports.reuse();
        scissors.reuse();
        *blend = None;
        *stencil = None;
        *depth_bounds = None;
        *quad_mask = None;
        *quad_classed = None;
        *quad_bits = 0;
        #[cfg(feature = "diagnostics")]
        {
            *quad_unused = false;
        }
        #[cfg(feature = "diagnostics")]
        views.reuse();
        *host_pipeline = 0;
        *host_roots = [0; 2];
        *host_heaps = [0; 2];
        *heap_tables = [(0, [0; 2], 0); 2];
        dynamic.reuse();
        held.reuse();
        live.end();
        seen.clear();
        root_uav_slots.reuse();
        // (Kept with bounded vectors' room: a list reset forgets them.)
        table_slots.iter_mut().flatten().for_each(SlotTable::forget);
        for mut b in persistent.drain(..).flatten() {
            b.reuse();
            if built_pool.len() < BUILT_POOL_MOST {
                built_pool.push(b);
            }
        }
        persistent.reuse();
        if let Some(b) = lent.as_mut() {
            b.reuse();
        }
        singles.0 = 0;
        singles.1.reuse();
        list_views.reuse();
        *tables_gone = false;
        upload_blocks.reuse();
        *upload_bounds = (0, 0);
        *part = 0;
        scratch.clear();
        memo.clear();
        *input_vertex = None;
        *input_index = None;
        input_copies.reuse();
        *table_slab = (0, 0, 0, 0, 0, 0);
        seen_psos.0 = 0;
        seen_psos.1.clear();
        const_views.clear();
        deferred_touches.clear();
        *deferred_touch_recent = [0; 16];
        touches.clear();
    }

    #[inline]
    fn push_deferred_touch(&mut self, touch: crate::descriptor::stage::DeferredTouch) {
        let raw = touch.0;
        let slot = &mut self.deferred_touch_recent[(raw >> 6) & 15];
        if *slot == raw {
            return;
        }
        *slot = raw;
        self.deferred_touches.push(touch);
    }

    /// Flushes staged descriptor and buffer touches collected on this `State`
    /// into `list` before `list` is closed or cut.
    #[inline]
    pub(crate) fn flush_deferred_touches(&mut self, list: &HostList) {
        if !self.deferred_touches.is_empty() {
            list.push_deferred_touches(&mut self.deferred_touches);
        }
        self.deferred_touch_recent = [0; 16];
        self.touches.flush(list);
    }

    /// The list handed `[at, at + len)` out to the title (`list.rs`,
    /// `allocate_upload`).
    pub(crate) fn upload_block(&mut self, at: u64, len: u64) {
        if len > 0 {
            let end = at.saturating_add(len);
            if self.upload_blocks.is_empty() {
                self.upload_bounds = (at, end);
            } else {
                self.upload_bounds.0 = self.upload_bounds.0.min(at);
                self.upload_bounds.1 = self.upload_bounds.1.max(end);
            }
            self.upload_blocks.push(UploadBlock { start: at, len, copy: None });
        }
    }

    /// Whether `address` lies in a block the list handed out.
    #[inline]
    fn in_upload_block(&self, address: u64) -> bool {
        address >= self.upload_bounds.0
            && address < self.upload_bounds.1
            && self.upload_blocks.iter().any(|b| b.start <= address && address - b.start < b.len)
    }

    /// For a root view at `address` inside a block the list handed out:
    /// its host GPU address in `list`'s upload memory. The bytes are filled
    /// when the list is submitted, once per block and host list.
    fn upload_view(&mut self, list: &HostList, address: u64) -> Option<u64> {
        if address < self.upload_bounds.0 || address >= self.upload_bounds.1 {
            return None;
        }
        let block = self.upload_blocks.iter_mut().find(|b| b.start <= address && address - b.start < b.len)?;
        let gpu = match block.copy {
            Some(gpu) => gpu,
            None => {
                let (gpu, to) = list.scratch(block.len)?;
                list.defer_fill(to, block.start as *const u8, block.len as usize, crate::host::StepFrom::FillUpload);
                block.copy = Some(gpu);
                gpu
            }
        };
        let into = address - block.start;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(block.len - into, Ordering::Relaxed);
        }
        Some(gpu + into)
    }

    /// The title's topology; console-only ones become host lists (see
    /// [`crate::primitive`]).
    fn cache_topology(&mut self, topology: u32) -> bool {
        if self.topology_set && self.topology == topology {
            return false;
        }
        self.topology = topology;
        self.topology_set = true;
        true
    }

    pub(crate) fn set_topology(&mut self, list: &HostList, topology: u32) {
        if self.cache_topology(topology) {
            emit_topology(list, topology);
        }
    }

    pub(crate) fn set_pipeline(&mut self, pipeline: This) {
        let p = pipeline as usize;
        if self.pipeline != p {
            self.pipeline = p;
            self.cached_pipeline = (0, 0);
        }
        // A pipeline set puts its own sample mask back on the four pixels of
        // the quad.
        #[cfg(feature = "diagnostics")]
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::ResetUnused, 1);
        }
        self.quad_mask = None;
        self.quad_classed = None;
    }

    /// The title's quad sample mask (slot 142, vt+0x470): sixteen bits of
    /// sample enables for each pixel of a 2 x 2 quad, from the low bits up the
    /// pixels at (x even, y even), (x odd, y even), (x even, y odd) and (x odd,
    /// y odd) of the window. In place of the pipeline's sample mask until the
    /// next pipeline set. (The order of the four is inferred from the
    /// hardware's layout of these masks, not read in code.)
    pub(crate) fn set_quad_mask(&mut self, mask: u64) {
        self.quad_mask = Some(mask);
        self.quad_classed = None;
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Set, 1);
            if mask != u64::MAX {
                quad_count(QuadN::SetOther, 1);
                self.quad_unused = true;
            }
            quad_value_seen(mask);
        }
    }

    /// What the quad sample mask does to a draw with `p`.
    fn quad_class(&mut self, p: &HostPipeline) -> Quad {
        let Some(mask) = self.quad_mask else {
            return Quad::Whole;
        };
        // The mask and the pipeline's samples and sample mask say it all: kept
        // until the title sets either.
        let key = std::ptr::from_ref(p) as usize;
        if let Some((k, class)) = self.quad_classed
            && k == key
        {
            return class;
        }
        let class = Self::quad_class_of(mask, p);
        self.quad_classed = Some((key, class));
        class
    }

    fn quad_class_of(mask: u64, p: &HostPipeline) -> Quad {
        // Only the target's samples count: bit 0 alone for one sample.
        let all = if p.samples >= 16 { 0xffff } else { (1u32 << p.samples) - 1 };
        let fields = [0, 1, 2, 3].map(|i| (mask >> (16 * i)) as u32 & all);
        if fields.iter().all(|&f| f == p.sample_mask & all) {
            return Quad::Whole;
        }
        let pixels = fields.iter().enumerate().fold(0, |b, (i, &f)| b | u32::from(f != 0) << i);
        Quad::Pixels(pixels, fields.iter().any(|&f| f != 0 && f != all))
    }

    /// A draw with the bound pipeline whose quad sample mask enables no pixel
    /// and whose first stage stores nothing: it is not recorded (no pixel of
    /// it exists, and its vertices leave nothing behind).
    fn masked_out(&mut self) -> bool {
        if self.quad_mask.is_none() {
            return false;
        }
        let Some(p) = self.current_pipeline() else {
            return false;
        };
        let out = matches!(self.quad_class(p), Quad::Pixels(0, _))
            && !p.stages.first().is_some_and(|s| s.translated().stores || s.translated().stores_images);
        #[cfg(feature = "diagnostics")]
        if out {
            quad_count(QuadN::Skipped, 1);
            self.quad_used();
        }
        out
    }

    /// The host pipeline a draw with `p`, the bound pipeline's, runs with:
    /// its quad mask variant (`crate::pipeline::quad_pipeline`) when the quad
    /// sample mask leaves out pixels of the quad, with their bits for its
    /// pixel stage; `p` itself otherwise, and while the variant is being made
    /// or when it cannot be (drawn whole, as without the mask).
    fn quad_pipeline<'p>(&mut self, p: &'p HostPipeline) -> &'p HostPipeline {
        #[cfg(feature = "diagnostics")]
        if self.quad_mask.is_some() {
            self.quad_used();
        }
        let Quad::Pixels(pixels, _partial) = self.quad_class(p) else {
            return p;
        };
        #[cfg(feature = "diagnostics")]
        {
            quad_count(QuadN::Pixels0 as usize + pixels.count_ones() as usize, 1);
            if _partial {
                quad_count(QuadN::Partial, 1);
            }
        }
        match crate::pipeline::quad_pipeline(self.pipeline as This) {
            // (the same geometry stage, or none, as the draw was checked for)
            Some(v) if v.rects == p.rects && v.mesh == p.mesh => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Variant, 1);
                self.quad_bits = pixels;
                v
            }
            _ => {
                #[cfg(feature = "diagnostics")]
                quad_count(QuadN::Whole, 1);
                p
            }
        }
    }

    /// Diagnostics: a draw used the quad sample mask set last.
    #[cfg(feature = "diagnostics")]
    fn quad_used(&mut self) {
        if std::mem::take(&mut self.quad_unused) {
            quad_count(QuadN::UsedSets, 1);
        }
    }

    pub(crate) fn set_heaps(&mut self, heaps: &[This]) {
        self.heaps = [0; 2];
        self.heap_tables = Default::default();
        for &h in heaps {
            if !h.is_null() {
                let samplers = crate::descriptor::heap(h).samplers();
                self.heaps[usize::from(samplers)] = h as usize;
            }
        }
    }

    fn roots(&mut self, compute: bool) -> &mut Vec<Root> {
        if compute {
            &mut self.compute
        } else {
            &mut self.graphics
        }
    }

    /// The title binds the view table at `handle` at root parameter `slot`:
    /// the slot takes what describes it (`crate::tablefill`). A table the
    /// thread has just filled is a new table with that fill's layout,
    /// whatever the slot had. With no fill before it, the address the slot
    /// had last is the table it had (the title binds a table again with no
    /// fill only within the list it filled it in) and nothing changes;
    /// another address is a persistent table's or nothing described it,
    /// and a slot nothing described asks again at its next bind (the
    /// persistent tables are read once the title has made them).
    pub(crate) fn set_table_noted(&mut self, compute: bool, slot: u32, handle: u64, noted: Option<u64>) {
        let slots = &mut self.table_slots[usize::from(compute)];
        let s = slot as usize;
        if slots.len() <= s {
            slots.resize_with(s + 1, SlotTable::default);
        }
        let at = &mut slots[s];
        if let Some(layout) = noted {
            (at.table, at.described, at.built.made) = (handle, Described::Transient(layout), false);
        } else if at.table != handle || at.described == Described::None {
            (at.table, at.described, at.built.made) = (handle, crate::tablefill::unfilled(handle), false);
        }
        set(self.roots(compute), slot, Root::Table(handle));
    }

    pub(crate) fn set_view(&mut self, compute: bool, slot: u32, address: u64, size: u64) {
        set(self.roots(compute), slot, Root::View(address, size));
    }

    pub(crate) fn set_constants(&mut self, compute: bool, slot: u32, values: &[u32], offset: u32) {
        let roots = self.roots(compute);
        let s = slot as usize;
        if !matches!(roots.get(s), Some(Root::Constants(_))) {
            set(roots, slot, Root::Constants(Vec::new()));
        }
        if let Root::Constants(c) = &mut roots[s] {
            let end = offset as usize + values.len();
            if c.len() < end {
                c.resize(end, 0);
            }
            c[offset as usize..end].copy_from_slice(values);
        }
    }

    pub(crate) fn set_vertex_buffers(&mut self, start: u32, views: &[VertexView]) {
        let mut changed = false;
        for (i, v) in views.iter().enumerate() {
            if let Some(slot) = self.vertex.get_mut(start as usize + i)
                && *slot != *v
            {
                *slot = *v;
                changed = true;
            }
        }
        if changed {
            self.input_vertex = None;
        }
    }

    pub(crate) fn clear_vertex_buffers(&mut self, start: u32, count: u32) {
        let mut changed = false;
        for slot in self.vertex.iter_mut().skip(start as usize).take(count as usize) {
            if *slot != VertexView::default() {
                *slot = VertexView::default();
                changed = true;
            }
        }
        if changed {
            self.input_vertex = None;
        }
    }

    pub(crate) fn set_index_buffer(&mut self, view: Option<&IndexView>) {
        let next = view.copied().unwrap_or_default();
        if self.index != next {
            self.index = next;
            self.input_index = None;
        }
    }

    /// Render targets and depth, set on the host list at once.
    pub(crate) fn set_targets(&mut self, list: &HostList, handles: &[u64], depth: u64) {
        if crate::host::host().is_none() {
            return;
        }
        self.target_handles.clear();
        self.target_handles.extend_from_slice(handles);
        self.depth_handle = depth;
        self.targets_set = true;
        self.target_views.clear();
        for &h in handles {
            match crate::descriptor::rtv_record(h) {
                Some(record) => self.target_views.push(record),
                None => once!(
                    handle = format_args!("{h:#x}"),
                    "render target: no recorded view"
                ),
            }
        }
        self.depth_view = crate::descriptor::dsv_record(depth);
        if self.depth_view.is_some_and(|record| crate::resource::depth_and_unordered(record.resource)) {
            crate::resource::DEPTH_UNORDERED[1].fetch_add(1, Ordering::Relaxed);
        }
        self.targets_viewed(list);
    }

    /// The targets the title set last, set on `list`: host views of the
    /// views its handles named then.
    fn targets_viewed(&mut self, list: &HostList) {
        let Some(host) = crate::host::host() else {
            return;
        };
        self.targets_noted = None;
        self.targets.clear();
        let mut rtvs = std::mem::take(&mut self.scratch.rtvs);
        rtvs.clear();
        for record in &self.target_views {
            let Some(texture) = crate::resource::host_resource(record.resource) else {
                // A typed null view (or a target without a host copy) still
                // takes its slot: left out, the next live target would move
                // into it and the pixel shader's outputs reach the wrong
                // targets.
                // shortcut: a view without a description or a format has no
                // null view to stand for it and is left out, as before.
                let null = record
                    .desc()
                    .filter(|d| d.Format.0 != 0 && d.ViewDimension.0 != 0);
                if let Some(desc) = null {
                    rtvs.push(host.rtv(rtvs.len() as u32, None, Some(&desc)));
                }
                continue;
            };
            self.targets.push(record.resource as usize);
            rtvs.push(host.rtv(rtvs.len() as u32, Some(texture), record.desc().as_ref()));
        }
        self.depth = 0;
        self.depth_state = DEPTH_WRITE;
        let dsv = self.depth_view.and_then(|record| {
            let texture = crate::resource::host_resource(record.resource)?;
            let desc = record.depth_desc();
            self.depth = record.resource as usize;
            self.depth_state = depth_state(texture, desc.as_ref());
            Some(host.dsv(texture, desc.as_ref()))
        });
        // SAFETY: an open list; the views were just made.
        unsafe {
            list.list.OMSetRenderTargets(
                rtvs.len() as u32,
                (!rtvs.is_empty()).then_some(rtvs.as_ptr()),
                false,
                dsv.as_ref().map(std::ptr::from_ref),
            )
        };
        self.scratch.rtvs = rtvs;
    }

    /// Viewports, scissors, the blend factor and the stencil reference: set
    /// on the host list at once, and kept for [`State::replay`].
    fn cache_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) -> bool {
        if !self.viewports.is_empty() && viewports_eq(&self.viewports, viewports) {
            return false;
        }
        self.viewports.clear();
        self.viewports.extend_from_slice(viewports);
        true
    }

    pub(crate) fn set_viewports(&mut self, list: &HostList, viewports: &[D3D12_VIEWPORT]) {
        if self.cache_viewports(viewports) {
            crate::draw::viewports(list, viewports);
        }
    }

    fn cache_scissors(&mut self, rects: &[RECT]) -> bool {
        if !self.scissors.is_empty() && rects_eq(&self.scissors, rects) {
            return false;
        }
        self.scissors.clear();
        self.scissors.extend_from_slice(rects);
        true
    }

    pub(crate) fn set_scissors(&mut self, list: &HostList, rects: &[RECT]) {
        if self.cache_scissors(rects) {
            crate::draw::scissors(list, rects);
        }
    }

    fn cache_blend_factor(&mut self, factor: Option<&[f32; 4]>) -> bool {
        if let (Some(prev), Some(next)) = (self.blend, factor)
            && f32_array_eq(&prev, next)
        {
            return false;
        }
        self.blend = factor.copied();
        true
    }

    pub(crate) fn set_blend_factor(&mut self, list: &HostList, factor: Option<&[f32; 4]>) {
        if self.cache_blend_factor(factor) {
            crate::draw::blend_factor(list, factor);
        }
    }

    fn cache_stencil_ref(&mut self, reference: u32) -> bool {
        if self.stencil == Some(reference) {
            return false;
        }
        self.stencil = Some(reference);
        true
    }

    pub(crate) fn set_stencil_ref(&mut self, list: &HostList, reference: u32) {
        if self.cache_stencil_ref(reference) {
            crate::draw::stencil_ref(list, reference);
        }
    }

    fn cache_depth_bounds(&mut self, min: f32, max: f32) -> bool {
        if let Some(prev) = self.depth_bounds
            && f32_array_eq(&prev, &[min, max])
        {
            return false;
        }
        self.depth_bounds = Some([min, max]);
        true
    }

    pub(crate) fn set_depth_bounds(&mut self, list: &HostList, min: f32, max: f32) {
        if self.cache_depth_bounds(min, max) {
            crate::draw::depth_bounds(list, min, max);
        }
    }

    /// Work of the layer's recorded on the host list set its own compute root signature and
    /// pipeline (`crate::rt`): the next dispatch sets the title's again.
    pub(crate) fn host_compute_lost(&mut self) {
        self.host_pipeline = 0;
        self.host_roots[1] = 0;
    }

    /// `list` is a new host list that continues the title's list (it was
    /// cut at a wait for a memory value, `crate::list::cut`): a new host
    /// list has nothing set, so what the title set so far is set again.
    /// The pipeline, the root signatures and the heaps are set by the next
    /// draw or dispatch (`bind`, which is told here that the host list has
    /// none); root arguments, vertex and index buffers are set by every
    /// draw anyway. The dynamic descriptor slots and the lists that name
    /// them stay: the parts before the cut have not run yet, and they are
    /// given back when the title's list has run or is reset.
    pub(crate) fn replay(&mut self, list: &HostList) {
        self.part += 1;
        for block in &mut self.upload_blocks {
            block.copy = None;
        }
        self.set_again(list);
    }

    /// Something not of ours recorded into `list` and left it in a state of
    /// its own (NGX, `crate::dlss`): as for a new list ([`Self::replay`]),
    /// the next draw or dispatch sets the heaps, root signatures and
    /// pipeline, and the fixed-function state the title set is set again.
    pub(crate) fn after_foreign(&mut self, list: &HostList) {
        self.set_again(list);
    }

    fn set_again(&mut self, list: &HostList) {
        self.host_pipeline = 0;
        self.host_roots = [0; 2];
        self.host_heaps = [0; 2];
        self.input_vertex = None;
        self.input_index = None;
        if !list.is_compute() {
            if self.targets_set {
                self.targets_viewed(list);
            } else {
                // The title set none: none of ours stays set (the depth target
                // of the pass that draws a twin into its depth plane).
                // SAFETY: an open list.
                unsafe { list.list.OMSetRenderTargets(0, None, false, None) };
            }
            if self.topology_set {
                emit_topology(list, self.topology);
            }
            if !self.viewports.is_empty() {
                crate::draw::viewports(list, &self.viewports);
            }
            if !self.scissors.is_empty() {
                crate::draw::scissors(list, &self.scissors);
            }
            if let Some(factor) = self.blend {
                crate::draw::blend_factor(list, Some(&factor));
            }
            if let Some(reference) = self.stencil {
                crate::draw::stencil_ref(list, reference);
            }
            if let Some([min, max]) = self.depth_bounds {
                crate::draw::depth_bounds(list, min, max);
            }
        }
    }

    /// The user-data value of a root argument, as translated shaders read
    /// it: a table's byte offset in its heap, a constant's value.
    fn user_value(&self, compute: bool, slot: u8, root: RootType, dword: u32) -> u32 {
        match (self.roots_ref(compute).get(usize::from(slot)), root) {
            (Some(Root::Table(handle)), RootType::Table) => match self.heap_of(*handle) {
                Some(heap) => (handle - heap.start) as u32,
                None => {
                    once!(
                        handle = format_args!("{handle:#x}"),
                        "descriptor table: outside the bound heaps, read as 0"
                    );
                    0
                }
            },
            (Some(Root::Constants(c)), RootType::Constants) => {
                c.get(dword as usize).copied().unwrap_or(0)
            }
            // The host's own ([`Self::host_word`]): no root argument.
            (_, RootType::Other(_)) => 0,
            _ => {
                once!(
                    slot,
                    ?root,
                    "root argument: a shader reads one the title did not set, it reads 0"
                );
                0
            }
        }
    }

    /// The title address of the ray-tracing structure the view at dword `dword` of the
    /// descriptor table of root parameter `slot` names (`crate::bvh::structure_view`).
    fn structure_view_address(&self, compute: bool, slot: u8, dword: u32) -> Option<u64> {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
            return None;
        };
        crate::descriptor::view(table + u64::from(dword) * 4).as_ref().and_then(crate::bvh::structure_view)
    }

    /// A user-data dword the host computes for a translated shader
    /// (`shaders::emit::USER_MEMORY_BASE`, `USER_VIEW_ADDRESS`).
    fn host_word(
        &self,
        compute: bool,
        kind: u32,
        slot: u8,
        dword: u32,
        memory: Option<&crate::memory::Ready>,
        start_by_slot: &[u8],
        title_null: &mut Option<u32>,
    ) -> u32 {
        use shaders::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS,
        };
        if kind == USER_GROUP_BASE {
            return 0;
        }
        if kind == USER_QUAD_MASK {
            return self.quad_bits;
        }
        if kind == USER_MEMORY_BASE {
            return memory.map_or(0, |m| m.base);
        }
        if kind.wrapping_sub(shaders::emit::sites::USER_RTAS) < u32::from(shaders::emit::sites::RTAS_VIEWS) {
            return 0;
        }
        use shaders::emit::{USER_VIEW_AT, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT};
        if kind == USER_VIEW_SLOT || kind == USER_VIEW_HOST_SLOT || kind == USER_VIEW_AT {
            let built = |at| &self.built_ref(compute, at).words[..];
            let word = listed_word(&self.scratch.starts, start_by_slot, &self.scratch.words, built, slot, dword as usize / 8)
                .unwrap_or_else(|| *title_null.get_or_insert_with(|| {
                    (self.heaps[0] != 0).then(|| crate::descriptor::heap(self.heaps[0] as This).host()).flatten().map_or(0, |h| h.title_null())
                }));
            return slot_word(kind, word);
        }
        if kind != USER_VIEW_ADDRESS && kind != USER_VIEW_ADDRESS + 1 {
            once!(kind, "host value: a shader reads one this build does not know, it reads 0");
            return 0;
        }
        // The title address of the buffer view at that dword of the table,
        // or of the ray-tracing structure a view names (the passes that walk
        // structures read the view's address dwords as numbers).
        let view = match self.roots_ref(compute).get(usize::from(slot)) {
            Some(&Root::Table(table)) => crate::descriptor::view(table + u64::from(dword) * 4),
            _ => None,
        };
        let address = view
            .as_ref()
            .and_then(|view| {
                crate::descriptor::host::buffer_range(view)
                    .map(|range| range.0)
                    .or_else(|| crate::bvh::structure_view(view))
            })
            .unwrap_or(0);
        if address == 0 {
            once!(slot, dword, view = ?view, "buffer view address: a shader takes it of a view that is not there, it reads 0");
        }
        if kind == USER_VIEW_ADDRESS {
            address as u32
        } else {
            (address >> 32) as u32
        }
    }

    /// For a shader that reads title memory by address
    /// ([`crate::memory`]): its directory, fault notes and view slots,
    /// with the pages of the root views the list has set made ready.
    fn memory_ready(
        &mut self,
        list: &HostList,
        compute: bool,
        writes: bool,
    ) -> Option<crate::memory::Ready> {
        let heap = match self.heaps[0] {
            0 => None,
            h => crate::descriptor::heap(h as This).host(),
        }?;
        let mut addresses = std::mem::take(&mut self.scratch.addresses);
        let mut constants = std::mem::take(&mut self.scratch.constants);
        addresses.clear();
        constants.clear();
        for root in self.roots_ref(compute) {
            match root {
                Root::View(address, _) => addresses.push(*address),
                Root::Constants(values) => constants.extend_from_slice(values),
                _ => {}
            }
        }
        let ready = crate::memory::ready(list, heap, &addresses, &constants, writes);
        self.scratch.addresses = addresses;
        self.scratch.constants = constants;
        ready
    }

    /// The bound heap holding `handle`.
    fn heap_of(&self, handle: u64) -> Option<&'static crate::descriptor::Heap> {
        self.heaps
            .iter()
            .filter(|&&h| h != 0)
            .map(|&h| crate::descriptor::heap(h as This))
            .find(|h| h.index(handle).is_some())
    }

    /// Cached host pipeline for `self.pipeline` (cleared on `set_pipeline`/`clear`).
    #[inline]
    fn current_pipeline(&mut self) -> Option<&'static HostPipeline> {
        let key = self.pipeline;
        if key == 0 {
            return None;
        }
        if self.cached_pipeline.0 == key {
            let ptr = self.cached_pipeline.1 as *const HostPipeline;
            // SAFETY: title pipeline stays live while bound on this command list;
            // `cached_pipeline` is cleared in `set_pipeline` and `clear`.
            return (!ptr.is_null()).then(|| unsafe { &*ptr });
        }
        let resolved = crate::pipeline::host_pipeline(key as This);
        if let Some(p) = resolved {
            self.cached_pipeline = (key, std::ptr::from_ref(p) as usize);
        }
        resolved
    }

    /// Brings the host list up to date for a draw; false if the draw cannot
    /// run on the host.
    fn prepare(&mut self, list: &HostList, indexed: bool) -> bool {
        self.prepare_for(list, indexed, false)
    }

    /// As [`State::prepare`], for draws (`mesh` false) or mesh dispatches.
    fn prepare_for(&mut self, list: &HostList, indexed: bool, mesh: bool) -> bool {
        let Some(p) = self.current_pipeline() else {
            return false;
        };
        if p.compute || p.mesh != mesh {
            once!(mesh, "draw: a draw or mesh dispatch with another kind of pipeline is dropped");
            return false;
        }
        if p.rects && self.topology != RECTANGLES {
            // Its geometry stage would turn each triangle into a rectangle.
            once!("rectangle pipeline: drawn with another topology");
        }
        let p = self.quad_pipeline(p);
        if !self.bind(list, p, false) {
            return false;
        }
        if !self.input_buffers(list, p.slots, indexed) {
            return false;
        }
        self.targets_used(list);
        #[cfg(feature = "diagnostics")]
        {
            use std::hash::{Hash, Hasher};
            let mut key = std::collections::hash_map::DefaultHasher::new();
            (&self.target_handles, self.depth_handle).hash(&mut key);
            crate::barriers::drawn(list, key.finish());
        }
        true
    }

    /// The vertex buffers the pipeline's input layout reads (`slots`) and,
    /// for an indexed draw, the index buffer, on the host list, each brought
    /// up to date when the list is submitted. Recorded where the title set
    /// them anew or what a recording rests on moved ([`InputKey`]); a draw
    /// that finds both as recorded notes its use of the copies and records
    /// nothing. False if the index buffer has no host copy (the draw is
    /// dropped).
    fn input_buffers(&mut self, list: &HostList, slots: u32, indexed: bool) -> bool {
        let _prof = crate::host::prof::scope(crate::host::prof::DRAW_INPUT);
        let l = &list.list;
        // Before the finds: a change they do not see moves the count after.
        let at = (list.refresh_key(), crate::descriptor::stage::seq(), crate::frame::current());
        let vertex_key = (at.0, at.1, at.2, slots);
        let index_key = (at.0, at.1, at.2, 0);
        let vertex_stands = self.input_vertex == Some(vertex_key);
        let index_stands = !indexed || self.input_index == Some(index_key);
        // What stands: its copies' use noted.
        for (index, shadow) in &self.input_copies {
            let stands = if *index { indexed && index_stands } else { vertex_stands };
            if stands {
                shadow.used_by(list);
            }
        }
        #[cfg(feature = "diagnostics")]
        INPUT_SETS[usize::from(vertex_stands && index_stands)].fetch_add(1, Ordering::Relaxed);
        if !vertex_stands {
            self.input_vertex = None;
            self.input_copies.retain(|c| c.0);
            // Whether every slot the layout reads got its host copy (one
            // without is asked again by the next draw).
            let mut whole = true;
            let mut views = [D3D12_VERTEX_BUFFER_VIEW::default(); 32];
            let mut count = 0;
            for (slot, (view, &v)) in views.iter_mut().zip(&self.vertex).enumerate() {
                if slots & 1 << slot == 0 {
                    continue;
                }
                count = slot + 1;
                if v.address == 0 || v.size == 0 {
                    continue;
                }
                let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Vertex) else {
                    whole = false;
                    continue;
                };
                self.touches.record(list, &shadow, v.address, u64::from(v.size), 0);
                *view = D3D12_VERTEX_BUFFER_VIEW {
                    BufferLocation: shadow.gpu(v.address),
                    SizeInBytes: v.size,
                    StrideInBytes: v.stride,
                };
                self.input_copies.push((false, shadow));
            }
            // SAFETY: an open list; the views name live host buffers.
            unsafe {
                if count > 0 {
                    l.IASetVertexBuffers(0, Some(&views[..count]));
                }
            }
            if whole {
                self.input_vertex = Some(vertex_key);
            }
        }
        if !index_stands {
            self.input_index = None;
            self.input_copies.retain(|c| !c.0);
            let v = self.index;
            let Some(shadow) = self.memo.find(v.address, u64::from(v.size), Asker::Index) else {
                return false;
            };
            self.touches.record(list, &shadow, v.address, u64::from(v.size), 0);
            let view = D3D12_INDEX_BUFFER_VIEW {
                BufferLocation: shadow.gpu(v.address),
                SizeInBytes: v.size,
                Format: DXGI_FORMAT(v.format as i32),
            };
            // SAFETY: an open list; the view names a live host buffer.
            unsafe { l.IASetIndexBuffer(Some(&view)) };
            self.input_copies.push((true, shadow));
            self.input_index = Some(index_key);
        }
        true
    }

    /// The render targets and the depth texture noted as the draw uses
    /// them (`HostList::uses`: the title's barriers have them in the
    /// layouts it needs), unless the list's last uses are as the last note
    /// of these targets left them.
    fn targets_used(&mut self, list: &HostList) {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        const RENDER_TARGET: u32 = 0x4;
        let depth_state = if self.depth == 0 { 0 } else { self.depth_state };
        if self.targets_noted == Some((list.uses_key(), depth_state)) {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::TARGETS_SKIPPED, 1);
                self.check_targets(list, RENDER_TARGET, depth_state);
            }
            return;
        }
        for &t in &self.targets {
            crate::list::uses(list, t as This, RENDER_TARGET);
        }
        if self.depth != 0 {
            crate::list::uses(list, self.depth as This, depth_state);
        }
        self.targets_noted = Some((list.uses_key(), depth_state));
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::TARGETS_NOTED, 1);
    }

    /// Diagnostics builds, at skipped notes: each target and the
    /// depth texture looked up in the list's last uses; one whose last use
    /// is another than the draw's counted, the first 16 said.
    #[cfg(feature = "diagnostics")]
    fn check_targets(&self, list: &HostList, target_state: u32, depth_state: u32) {
        use crate::descriptor::host::drawstat;
        let wanted = self
            .targets
            .iter()
            .map(|&t| (t, target_state))
            .chain((self.depth != 0).then_some((self.depth, depth_state)));
        for (t, state) in wanted {
            let Some(copy) = crate::resource::host_copy_made(t as This) else { continue };
            drawstat::add(drawstat::TARGETS_COMPARED, 1);
            let want = crate::host::use_class(crate::host::legal_for(copy.flags(), state));
            let found = list.last_use(&copy);
            if found == Some(want) {
                continue;
            }
            drawstat::add(drawstat::TARGETS_DIFFERENT, 1);
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 16 {
                tracing::warn!(
                    texture = format_args!("{t:#x}"),
                    wanted = format_args!("{want:#x}"),
                    found = ?found,
                    key = ?list.uses_key(),
                    "bind path check: a draw skipped the note of its targets with a target last used otherwise (the \
                     first 16 are said)"
                );
            }
        }
    }

    /// A descriptor a shader reads through a table: its host slot made if
    /// it changed, constant data copied, textures made readable.
    /// What draws and dispatches share: heaps, our root signature, the
    /// pipeline, and per stage the user data, root views and the
    /// descriptors its tables hold.
    /// False if the draw or dispatch must not run: a root SRV it reads
    /// could not be given a view.
    pub(crate) fn bind(&mut self, list: &HostList, p: &HostPipeline, compute: bool) -> bool {
        let _prof = crate::host::prof::scope(crate::host::prof::DRAW_BIND);
        self.memo.sync();
        // The pass that gave a depth plane what shaders wrote to its twin
        // (`HostList::twin_out`) left the list with state of its own.
        if list.pass_state_left() {
            self.set_again(list);
        }
        let l = &list.list;
        if CAST_DIRTY.get() {
            CAST_USE.with_borrow_mut(CastUse::clear);
            CAST_DIRTY.set(false);
        }
        // Heaps first: a root signature with directly indexed heaps must be
        // set after them.
        {
            let _pp = crate::host::prof::scope(crate::host::prof::BIND_PSO);
            if self.host_heaps != self.heaps {
                let mut heaps: [Option<ID3D12DescriptorHeap>; 2] = [None, None];
                let mut n = 0usize;
                for &h in &self.heaps {
                    if h != 0
                        && let Some(host_heap) = crate::descriptor::heap(h as This).host()
                    {
                        list.keep(&host_heap.heap);
                        if n < heaps.len() {
                            heaps[n] = Some(host_heap.heap.clone());
                            n += 1;
                        }
                    }
                }
                // SAFETY: an open list and shader-visible heaps.
                unsafe { l.SetDescriptorHeaps(&heaps[..n]) };
                self.host_heaps = self.heaps;
                self.host_roots = [0; 2];
            }
            let root = p.root.as_raw() as usize;
            self.bind_root_if_changed(compute, root, || {
                // SAFETY: an open list and a live root signature.
                unsafe {
                    if compute {
                        l.SetComputeRootSignature(&p.root);
                    } else {
                        l.SetGraphicsRootSignature(&p.root);
                    }
                }
            });
            // By host object: a title pipeline released and another made at its
            // address is another host pipeline (the list keeps the old one).
            let pso_raw = p.pso.as_raw() as usize;
            if self.host_pipeline != pso_raw {
                // SAFETY: an open list and a live pipeline.
                unsafe { l.SetPipelineState(&p.pso) };
                self.host_pipeline = pso_raw;
                let lid = list.id();
                if self.seen_psos.0 != lid {
                    self.seen_psos.0 = lid;
                    self.seen_psos.1.clear();
                }
                if !self.seen_psos.1.contains(&pso_raw) {
                    self.seen_psos.1.push(pso_raw);
                    list.used_pipeline(p.name);
                    // The title may release the pipeline before it submits the list.
                    list.keep(&p.pso);
                    list.keep(&p.root);
                }
            }
        }
        for stage in &p.stages {
            let plan = &stage.plan;
            #[cfg(feature = "diagnostics")]
            if plan.memory || plan.structures {
                crate::bvh::walker_bound(&stage.shader.hash);
            }
            if stage.walks_listed {
                crate::rt::walks_bound(stage.walks_program, &stage.shader.hash, &stage.warned);
            }
            // Structures it picks from the view heap: kept for the list, or the dispatch is
            // dropped before the host side is ready.
            if stage.heap_structures && !crate::rt::heap_structures(list, &stage.shader.hash) {
                return false;
            }
            // A program that reads title memory by address and traces no host structure walks
            // the console's structures, which nothing builds.
            if plan.memory && !plan.structures {
                crate::rt::walks_unbuilt(&stage.shader.hash, &stage.warned);
            }
            STORES.set(plan.stores);
            #[cfg(feature = "diagnostics")]
            crate::nullviews::begin();
            // A stage that reads a view descriptor through a table reads
            // its view tables through lists (`t<SLOT_TABLES>`).
            let list_view = {
                let _pt = crate::host::prof::scope(crate::host::prof::BIND_TABLES);
                if plan.lists {
                    self.table_lists(list, stage, plan, compute)
                } else {
                    #[cfg(feature = "diagnostics")]
                    if !plan.table_used.is_empty() {
                        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_NONE, 1);
                    }
                    self.sampler_tables(list, &plan.table_used, compute);
                    None
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::nullviews::end(stage.shader.stage, &stage.shader.hash);
            STORES.set(true);
            if plan.lists && list_view.is_none() {
                once!(
                    "draw: dropped, its tables' lists could not be made (a table nothing described, no scratch memory or \
                     no free slot)"
                );
                return false;
            }
            // What the shader stores through root views and raw addresses is
            // copied back into title memory afterwards.
            let writes = plan.stores;
            // Title memory by address: what the shader finds it by.
            let memory = if plan.memory {
                // A shader that stores only through its views declares no copy of title memory
                // by address written (every one was, each list: GBs a frame compared on the
                // CPU).
                let writes = writes && plan.stores_by_address;
                let Some(ready) = self.memory_ready(list, compute, writes) else {
                    once!("draw: dropped, its shader reads title memory by address and no view heap holds its views");
                    return false;
                };
                Some(ready)
            } else {
                None
            };
            // Bind root views before `user_data` so `USER_VIEW_BIAS` reuses each view's offset.
            let (mut root_biases, mut bias_mask) = ([0u8; 64], 0u64);
            let _pr = crate::host::prof::scope(crate::host::prof::BIND_ROOTS);
            let mut arrays = [None; shaders::emit::sites::RTAS_VIEWS as usize];
            for &(slot, param) in &stage.root_cbvs {
                let Some(&Root::View(address, _)) = self.roots_ref(compute).get(usize::from(slot)) else {
                    once!(slot, "root view: a shader reads one the title did not set");
                    continue;
                };
                let block = self.upload_view(list, address).filter(|gpu| gpu % 256 == 0);
                let Some(gpu) = block.or_else(|| root_view(list, &mut self.memo, &mut self.touches, address)) else {
                    continue;
                };
                // SAFETY: an open list; the address is in live memory.
                unsafe { self.sent.set(list, compute, param, Arg::Cbv, gpu) };
            }
            for &(slot, param) in &stage.root_srvs {
                if slot < shaders::emit::SLOT_CONSTANT_VIEWS {
                    let Some(&Root::View(address, size)) = self.roots_ref(compute).get(usize::from(slot)) else {
                        once!(slot, "root view: a shader reads one the title did not set");
                        if slot < 64 {
                            bias_mask |= 1u64 << slot;
                        }
                        if !root_srv_at(&mut self.sent, list, None, param, compute) {
                            return false;
                        }
                        continue;
                    };
                    #[cfg(feature = "diagnostics")]
                    crate::nullviews::clear();
                    let (gpu, bias) = self.root_srv(list, address, size, plan.biased(slot));
                    if let Some(b) = bias && slot < 64 {
                        bias_mask |= 1u64 << slot;
                        root_biases[usize::from(slot)] = b;
                    }
                    if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                        return false;
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
                    continue;
                }
                match slot {
                    shaders::emit::SLOT_MEMORY => {
                        if let Some(m) = &memory {
                            // SAFETY: an open list; the directory lives as long as the process.
                            unsafe { self.sent.set(list, compute, param, Arg::Srv, m.directory) };
                        }
                    }
                    shaders::emit::SLOT_TABLES => {
                        if let Some(handle) = list_view {
                            // SAFETY: an open list; the handle is in the bound view heap.
                            unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
                        }
                    }
                    shaders::emit::SLOT_STRIDES => match self.heap_buffers(list) {
                        // SAFETY: an open list; `heap_buffers` kept the buffer on the list.
                        Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                        None => once!("view heap: a shader picks buffers from one that is not set"),
                    },
                    shaders::emit::SLOT_SHIFTS => match self.view_shifts(list) {
                        // SAFETY: an open list; `view_shifts` kept the buffer on the list.
                        Some(gpu) => unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) },
                        None => once!("view heap: a shader reads buffers through one that is not set"),
                    },
                    s if shaders::emit::sites::is_rtas_slot(s) => {
                        let k = u32::from(s - shaders::emit::sites::SLOT_RTAS);
                        let title = plan.structure_user[k as usize]
                            .and_then(|(slot, dword)| self.structure_view_address(compute, slot, dword));
                        let Some((gpu, array)) = crate::rt::structure(list, title, &stage.shader.hash, k) else {
                            return false;
                        };
                        arrays[k as usize] = Some(array);
                        // SAFETY: an open list; the list holds the structure.
                        unsafe { self.sent.set(list, compute, param, Arg::Srv, gpu) };
                    }
                    s => {
                        if let Some(&(table, dword, end)) = s
                            .checked_sub(shaders::emit::SLOT_CONSTANT_VIEWS)
                            .and_then(|k| plan.constant_views.get(usize::from(k)))
                        {
                            let view = match self.roots_ref(compute).get(usize::from(table)) {
                                Some(&Root::Table(at)) => crate::descriptor::view(at + u64::from(dword) * 4),
                                _ => None,
                            };
                            let (address, size) = match view {
                                Some(View::Constant(address, size)) if address != 0 => (address, size),
                                Some(View::Constant(..)) | None => (0, 0),
                                Some(_) => {
                                    once!("constant view: a table entry the shader reads constants from holds another view; read as zeros");
                                    (0, 0)
                                }
                            };
                            let room = size.next_multiple_of(256);
                            let gpu = if size != 0 && room >= end {
                                self.constants_gpu(list, address, size, room)
                            } else {
                                None
                            };
                            let gpu = match gpu {
                                None if size != 0 || u64::from(end) > crate::shadow::NULL_PAGE => {
                                    padded_constants(list, address, size, end)
                                }
                                gpu => gpu,
                            };
                            if !root_srv_at(&mut self.sent, list, gpu, param, compute) {
                                return false;
                            }
                        }
                    }
                }
            }
            for &(slot, param) in &stage.root_uavs {
                if crate::rt::is_positions_slot(slot) {
                    let gpu = match crate::rt::instances_view(slot) {
                        Some(k) => arrays[k],
                        None => crate::rt::pool(),
                    };
                    let Some(gpu) = gpu else {
                        once!(slot, "dispatch: dropped, its shader reads positions the host side does not have (or its structure view is not bound)");
                        return false;
                    };
                    // SAFETY: an open list; the pool/array lives while the list holds it.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == shaders::emit::sites::SLOT_RT_COUNTS {
                    let Some(gpu) = crate::rt::counters() else { return false };
                    // SAFETY: an open list; the counters buffer lives as long as the process.
                    unsafe { self.sent.set(list, compute, param, Arg::Uav, gpu) };
                    continue;
                }
                if slot == shaders::emit::SLOT_FAULTS {
                    if let Some(m) = &memory {
                        // SAFETY: an open list; the faults buffer lives as long as the process.
                        unsafe { self.sent.set(list, compute, param, Arg::Uav, m.faults) };
                    }
                    continue;
                }
                let address = match self.roots_ref(compute).get(usize::from(slot)) {
                    Some(&Root::View(address, _)) => Some(address),
                    _ => {
                        once!(slot, "root view: a shader writes through one the title did not set");
                        None
                    }
                };
                #[cfg(feature = "diagnostics")]
                crate::nullviews::clear();
                let (ok, bias) = self.root_uav(list, address, param, compute, writes);
                if !ok { return false; }
                if let Some(b) = bias && slot < 64 {
                    bias_mask |= 1u64 << slot;
                    root_biases[usize::from(slot)] = b;
                }
                #[cfg(feature = "diagnostics")]
                crate::nullviews::root_made(stage.shader.stage, &stage.shader.hash);
            }
            drop(_pr);
            if let Some((param, dwords)) = stage.user_data {
                let _pu = crate::host::prof::scope(crate::host::prof::BIND_USER);
                let mut start_by_slot_buf = [std::mem::MaybeUninit::<u8>::uninit(); 64];
                let start_by_slot: &[u8] = if self.scratch.starts.len() > 4 {
                    for slot in &mut start_by_slot_buf {
                        slot.write(u8::MAX);
                    }
                    // SAFETY: all 64 bytes were just initialized to `u8::MAX`.
                    let buf = unsafe { std::slice::from_raw_parts_mut(start_by_slot_buf.as_mut_ptr().cast::<u8>(), 64) };
                    for (idx, p) in self.scratch.starts.iter().enumerate() {
                        if usize::from(p.slot) < 64 && idx < u8::MAX as usize {
                            buf[usize::from(p.slot)] = idx as u8;
                        }
                    }
                    buf
                } else {
                    &[]
                };
                let mut title_null = None;
                let mut values_buf = [std::mem::MaybeUninit::<u32>::uninit(); 64];
                let n = dwords as usize;
                for slot in &mut values_buf[..n] {
                    slot.write(0);
                }
                // SAFETY: `values_buf[..n]` was just initialized to 0.
                let values = unsafe { std::slice::from_raw_parts_mut(values_buf.as_mut_ptr().cast::<u32>(), n) };
                for u in &plan.user_data {
                    values[u.index as usize] = match u.root {
                        RootType::Other(shaders::emit::USER_VIEW_BIAS) => {
                            if u.slot < 64 && (bias_mask & (1u64 << u.slot)) != 0 {
                                u32::from(root_biases[usize::from(u.slot)])
                            } else if let Some(&Root::View(a, _)) = self.roots_ref(compute).get(usize::from(u.slot)) {
                                if self.in_upload_block(a) {
                                    (a & 15) as u32
                                } else {
                                    self.memo.find_ref(a, 1, Asker::ViewBias).map_or(0, |s| (s.offset(a) & 15) as u32)
                                }
                            } else {
                                0
                            }
                        }
                        RootType::Other(kind) => self.host_word(
                            compute, kind, u.slot, u.dword, memory.as_ref(), start_by_slot, &mut title_null,
                        ),
                        RootType::Table => {
                            if list_view.is_some()
                                && let Some(p) = find_placed(&self.scratch.starts, start_by_slot, u.slot)
                            {
                                (p.offset * 8) as u32
                            } else {
                                self.user_value(compute, u.slot, RootType::Table, u.dword)
                            }
                        }
                        RootType::Constants => match self.roots_ref(compute).get(usize::from(u.slot)) {
                            Some(Root::Constants(c)) => c.get(u.dword as usize).copied().unwrap_or(0),
                            _ => self.user_value(compute, u.slot, RootType::Constants, u.dword),
                        },
                        other => self.user_value(compute, u.slot, other, u.dword),
                    };
                }
                // SAFETY: an open list; `values` covers the parameter.
                unsafe { self.sent.constants(list, compute, param, values) };
            }
        }
        #[cfg(feature = "diagnostics")]
        if CAST_USE.with_borrow(|c| c.both) {
            crate::formatviews::both_ways(p.name);
        }
        true
    }

    /// Binds a root UAV: a raw unordered access view of the title buffer's
    /// host copy from `address` on, as a one-view table (a null view
    /// without an address, without a host copy shaders can write, or at an
    /// address not on 16 bytes). With `writes`, what the shader stored is copied
    /// back into title memory when the list has run. False if the draw
    /// must be dropped.
    /// shortcut: a root view has no size: the view, the refresh and the
    /// copy back cover all that is left of the title's buffer.
    fn root_uav(&mut self, list: &HostList, address: Option<u64>, param: u32, compute: bool, writes: bool) -> (bool, Option<u8>) {
        const UNORDERED: i32 = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0;
        let find = |memo: &mut Memo, a: u64| {
            let s = memo.find(a, 1, Asker::RootUav)?;
            let flags = s.host_shape().1;
            if flags.0 & UNORDERED == 0 {
                once!("root UAV: of a buffer whose host copy shaders cannot write");
                return None;
            }
            Some(s)
        };
        let ready = |touches: &mut BufferTouchLog, a: u64, s: &std::sync::Arc<crate::shadow::Shadow>| {
            let len = s.left(a);
            #[cfg(feature = "diagnostics")]
            crate::rootsize::used(true, a, 0, len, s.left(a));
            touches.record(list, s, a, len, if writes { 2 } else { 0 });
        };
        let heap = match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        };
        let Some((heap, host)) = heap.and_then(|h| Some((h, h.host()?))) else {
            once!("draw: dropped, a root UAV without a bound view heap");
            return (false, None);
        };
        let key = (std::ptr::from_ref(heap) as usize, address.unwrap_or(0), 0);
        let (index, bias) = if let Some((index, shadow)) = self.root_uav_slots.get(&key) {
            let bias = match (address, shadow) {
                (Some(a), Some(s)) => { ready(&mut self.touches, a, s); Some((s.offset(a) & 15) as u8) }
                (None, _) => Some(0),
                _ => None,
            };
            (*index, bias)
        } else {
            let shadow = address.and_then(|a| find(&mut self.memo, a).map(|s| (a, s)));
            let Some(index) = self.single(key.0, host) else {
                return (false, None);
            };
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::SLOTS_ROOT_UAVS, 1);
            let bias = if let Some((a, s)) = &shadow {
                let offset = s.offset(*a);
                // Raw views start on 16 bytes: from the 16 bytes
                // below, and the shader adds the rest to its offsets
                // (`shaders::emit::USER_VIEW_BIAS`).
                let bias = offset & 15;
                let len = s.left(*a);
                host.raw_uav_at(index, &s.buffer, offset - bias, len + bias);
                ready(&mut self.touches, *a, s);
                Some(bias as u8)
            } else {
                host.null_raw_uav_at(index);
                #[cfg(feature = "diagnostics")]
                if let Some(a) = address {
                    use crate::descriptor::host::buffer_null as w;
                    crate::nullviews::path(crate::nullviews::PATH_ROOT);
                    crate::nullviews::made_null(if crate::shadow::find(a, 1).is_some() { w::NOT_WRITABLE } else { w::NO_COPY });
                }
                if address.is_none() { Some(0) } else { None }
            };
            self.root_uav_slots
                .insert(key, (index, shadow.map(|(_, s)| s)));
            (index, bias)
        };
        let handle = host.gpu_handle(index);
        // SAFETY: an open list; the slot is in the bound view heap.
        unsafe { self.sent.set(list, compute, param, Arg::Table, handle.ptr) };
        (true, bias)
    }

    /// The host address a root SRV at `address` is bound at
    /// ([`root_srv_at`]): of its bytes in a block the list handed out
    /// (`UploadBlock`: the block's bytes in this host list's upload memory,
    /// no copy of title memory, nothing to bring up to date), or in the
    /// title buffer's host copy, brought up to date and held by the list
    /// ([`refresh_root_srv`]); from the 16 bytes below for a shader that
    /// adds the rest (`shaders::emit::USER_VIEW_BIAS`). None, for
    /// zeros: a null address, no host copy, or an address not on 16 bytes
    /// of a shader that adds nothing (its every read would be shifted).
    ///
    /// A root descriptor, not a view: the title binds a root SRV at every
    /// draw by its address alone, and a descriptor is that address in the
    /// host copy, with no slot taken and no view made for a bind. Nothing
    /// bounds the shader's reads; the copy reaches to its buffer's end.
    /// shortcut: a root view has no size; without the engine's
    /// (`crate::rootsize`) all that is left of its buffer is brought up to
    /// date. (Root views were taken as 1 MiB: 1,452 of the 2,021 mesh vertex
    /// streams of a cutscene frame reach further, and what lay past the
    /// first megabyte was never brought up to date - meshes without bodies,
    /// exploded triangles.)
    fn root_srv(&mut self, list: &HostList, address: u64, size: u64, biased: bool) -> (Option<u64>, Option<u8>) {
        #[cfg(feature = "diagnostics")]
        let null = |why: u8| {
            crate::nullviews::path(crate::nullviews::PATH_ROOT);
            crate::nullviews::made_null(why);
        };
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::buffer_null;
        if crate::shadow::in_null_page(address) {
            return (None, Some(0));
        }
        let (gpu, offset) = if self.in_upload_block(address) {
            let Some(gpu) = self.upload_view(list, address) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return (None, None);
            };
            (gpu, gpu)
        } else {
            let Some(s) = self.memo.find_ref(address, 1, Asker::RootSrv) else {
                #[cfg(feature = "diagnostics")]
                null(buffer_null::NO_COPY);
                return (None, Some(0));
            };
            refresh_root_srv(list, &mut self.touches, s, address, size, s.left(address));
            (s.gpu(address), s.offset(address))
        };
        let bias = offset & 15;
        let bound = match (biased, bias) {
            (true, bias) => Some(gpu - bias),
            (false, 0) => Some(gpu),
            (false, _) => {
                once!(address = format_args!("{address:#x}"), "root SRV: not on 16 bytes, it reads zeros");
                #[cfg(feature = "diagnostics")]
                null(buffer_null::ROOT_OFF_16);
                None
            }
        };
        (bound, Some(bias as u8))
    }

    /// The host address of a table's constant view of `size` bytes at `address`, read
    /// through a root view (`shaders::emit::SLOT_CONSTANT_VIEWS`) up to byte `room`: where a
    /// list's raw view of them reads them ([`table_constants`]), if `room` bytes lie there.
    fn constants_gpu(&mut self, list: &HostList, address: u64, size: u32, room: u32) -> Option<u64> {
        let heap = self.heaps.iter().filter(|&&h| h != 0).map(|&h| crate::descriptor::heap(h as This)).find(|h| !h.samplers())?;
        let host = heap.host()?;
        match table_constants(list, host, host.heap_view_range(), &mut self.memo, address, size, &mut self.touches)? {
            Constants::InHeap(_) => crate::heapfeed::copy_holding(address, u64::from(room)).map(|s| s.gpu(address)),
            // SAFETY: a buffer the list holds.
            Constants::At(buffer, offset) => Some(unsafe { buffer.GetGPUVirtualAddress() } + offset),
        }
    }

    /// Looks up a cached per-heap auxiliary table (`idx`: 0 = strides, 1 = shifts),
    /// returning `(gpu, Some((heap, host)))` on a cache miss so the caller can keep its buffer.
    fn heap_table(
        &mut self,
        list: &HostList,
        idx: usize,
    ) -> Option<(u64, Option<(&'static crate::descriptor::Heap, &'static crate::descriptor::host::HostHeap)>)> {
        let id = list.id();
        if self.heap_tables[idx].0 == id && self.heap_tables[idx].1 == self.heaps && self.heap_tables[idx].2 != 0 {
            return Some((self.heap_tables[idx].2, None));
        }
        let heap = self.heaps.iter().filter(|&&h| h != 0).map(|&h| crate::descriptor::heap(h as This)).find(|h| !h.samplers())?;
        let host = heap.host()?;
        let gpu = if idx == 0 { host.strides_gpu()? } else { host.shifts_gpu()? };
        self.heap_tables[idx] = (id, self.heaps, gpu);
        Some((gpu, Some((heap, host))))
    }

    fn view_shifts(&mut self, list: &HostList) -> Option<u64> {
        let (gpu, miss) = self.heap_table(list, 1)?;
        if let Some((_, host)) = miss
            && let Some(buffer) = host.shifts_buffer()
            && list.first_use(buffer.as_raw() as usize)
        {
            list.keep(buffer);
        }
        Some(gpu)
    }

    fn heap_buffers(&mut self, list: &HostList) -> Option<u64> {
        let (gpu, miss) = self.heap_table(list, 0)?;
        let Some((heap, host)) = miss else {
            return Some(gpu);
        };
        if let Some(buffer) = host.strides_buffer() {
            list.keep(buffer);
        }
        // One key per list, as textures have: no title resource is there.
        const ONCE: usize = usize::MAX - 0x5e;
        if !list.first_use(ONCE) {
            return Some(gpu);
        }
        // The pass itself once per frame: per list it ran up to 51 times a
        // frame over 81,000 views and 4,100 host copies, 18 s of every
        // frame.
        // shortcut: what the title writes into such buffers between lists
        // of one frame is seen a frame late.
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Ordering::Relaxed) == frame {
            return Some(gpu);
        }
        let started = std::time::Instant::now();
        // Diagnostics: the pass is a phase of its own (`crate::vmcalls`).
        let _phase = crate::vmcalls::enter(crate::vmcalls::Phase::HeapPass);
        // Per host heap: what each slot's buffer view reads, kept from pass
        // to pass ([`Picks`]; to look at all 83,000 slots takes 0.1 s at
        // best). A pass looks again at the slots something named since the
        // last one: the title wrote the slot (`HostHeap::buffer_changes`),
        // a release ended its view (`descriptor::ended_in`), or the host
        // copies of its memory changed (`descriptor::stage::changes_in`).
        // At a heap's first pass, and after more releases or changes than
        // their logs keep, it looks at all of them.
        let mut kept = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = kept
            .get_or_insert_with(Default::default)
            .entry(std::ptr::from_ref(host) as usize)
            .or_default();
        // The counts before anything is resolved: what this pass finds
        // shows every change and release up to them, and a later one names
        // its slots at the next pass.
        let seq = crate::descriptor::stage::seq();
        let ended = crate::descriptor::ended_count();
        let changes = crate::descriptor::stage::changes_in(picks.seq, seq);
        let entries = crate::descriptor::ended_in(picks.ended, ended);
        let mut slots = host.buffer_changes();
        let mut why = [0u64; 5];
        let all = match (picks.passes, changes, entries) {
            (1.., Some(changes), Some(entries)) => {
                let written = slots.len();
                for entry in entries {
                    slots.extend(picks.by_entry.range((entry, 0)..=(entry, u32::MAX)).map(|&(_, slot)| slot));
                }
                let released = slots.len();
                if !changes.is_empty() {
                    picks.by_watch.affected(&joined(changes), &mut slots);
                }
                why[0] = written as u64;
                why[1] = (released - written) as u64;
                why[2] = (slots.len() - released) as u64;
                false
            }
            _ => {
                slots.extend(host.buffer_slots());
                slots.extend(picks.slots.keys().copied());
                true
            }
        };
        slots.sort_unstable();
        slots.dedup();
        if all {
            why[3] = slots.len() as u64;
        }
        picks.seq = seq;
        picks.ended = ended;
        picks.passes += 1;
        // In a diagnostics build, the sweep: a share of the heap's buffer
        // slots at every pass, named or not, so that each is looked at once
        // in `SWEEP_PASSES` passes. It checks the events above: a slot it
        // finds changed that none of them named is counted and said
        // (`HEAP_SWEEP_FOUND`), and brought up to date as a named one is.
        // (One run: none found in 45 reports, 16,000 slots swept a frame.)
        // Without it a slot is looked at when an event names it, and at no
        // other time.
        #[cfg(feature = "diagnostics")]
        let named = slots.len();
        #[cfg(feature = "diagnostics")]
        if !all {
            let share = host.buffer_slot_count().div_ceil(SWEEP_PASSES);
            let swept = host.buffer_slots_from(picks.cursor, share);
            picks.cursor = match swept.last() {
                Some(&last) if swept.len() == share => last.saturating_add(1),
                _ => 0,
            };
            for slot in swept {
                if slots[..named].binary_search(&slot).is_err() {
                    slots.push(slot);
                }
            }
            why[4] = (slots.len() - named) as u64;
        }
        for (count, n) in HEAP_PASS_WHY.iter().zip(why) {
            count.fetch_add(n, Ordering::Relaxed);
        }
        // Whether the device was there before the pass: a view that removes
        // it is named below.
        static GONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        let mut alive = !GONE.load(Ordering::Relaxed) && crate::descriptor::host::device_removed().is_none();
        for (n, &index) in slots.iter().enumerate() {
            // For a slot of the sweep's share: whether the title wrote it
            // since the pass began, and the counts now. Taken before the
            // look, which may make a copy itself.
            #[cfg(feature = "diagnostics")]
            let swept = (n >= named)
                .then(|| (host.buffer_changed(index), crate::descriptor::stage::seq(), crate::descriptor::ended_count()));
            let handle = heap.handle(index);
            let view = handle.and_then(|handle| host.mirror(index, handle, true));
            let now = match (&view, handle) {
                (Some(view), Some(handle)) => {
                    // Every 64 views while the device lives (a cheap query).
                    if alive
                        && n % 64 == 63
                        && let Some(why) = crate::descriptor::host::device_removed()
                    {
                        alive = false;
                        GONE.store(true, Ordering::Relaxed);
                        let last: Vec<String> = slots[n - 63..=n]
                            .iter()
                            .filter_map(|&i| crate::descriptor::view(heap.handle(i)?).map(|v| format!("{i}: {v:?}")))
                            .map(|s| s.chars().take(200).collect())
                            .collect();
                        tracing::error!(why, slot = index, "host device: removed while buffer views of the heap were made; one of: {last:#?}");
                        crate::host::log_removal_context();
                    }
                    // The copy the slot shows (`buffer_copy`), not the one
                    // the view's range alone would find.
                    crate::descriptor::host::buffer_copy_watched(view).map(|(found, watch)| {
                        let copy = found.map(|((shadow, address, len), _)| {
                            #[cfg(feature = "diagnostics")]
                            if host.shows(index, &shadow.buffer) == Some(false) {
                                HEAP_VIEWS_ELSEWHERE.fetch_add(1, Ordering::Relaxed);
                            }
                            (shadow.shared(), address, address + len)
                        });
                        Picked { copy, watch, entry: crate::descriptor::entry_at(handle) }
                    })
                }
                _ => None,
            };
            let before = picks.slots.get(&index);
            if before == now.as_ref() {
                continue;
            }
            #[cfg(feature = "diagnostics")]
            if let Some((written, seq_then, ended_then)) = swept
                && let Some(what) = Picks::unheard(before, view.is_some(), now.as_ref())
                && !written
            {
                // Named since the pass began, for the next pass: by a
                // change of the copies of its memory, or by a release that
                // ended its view. (A log that lost some counts as naming.)
                let watches = [before.map(|p| p.watch), now.as_ref().map(|p| p.watch)];
                let changed = crate::descriptor::stage::changes_in(seq, seq_then).is_none_or(|told| {
                    let told = joined(told);
                    watches.iter().flatten().any(|watch| meets(&told, *watch))
                });
                let released = crate::descriptor::ended_in(ended, ended_then).is_none_or(|gone| {
                    before.and_then(|p| p.entry).is_some_and(|entry| gone.contains(&entry))
                });
                if !changed && !released {
                    HEAP_SWEEP_FOUND[what].fetch_add(1, Ordering::Relaxed);
                    static SAID: AtomicU64 = AtomicU64::new(0);
                    if SAID.fetch_add(1, Ordering::Relaxed) < 32 {
                        const WHAT: [&str; 5] = [
                            "its view had ended",
                            "its memory has no copy any more",
                            "its memory has a copy where it had none",
                            "its memory has another copy",
                            "its view reads another range of the same copy",
                        ];
                        let text: String =
                            view.as_ref().map(|v| format!("{v:?}")).unwrap_or_default().chars().take(200).collect();
                        tracing::warn!(
                            slot = index,
                            found = WHAT[what],
                            watched = ?before.map(|p| format!("{:#x}..{:#x}", p.watch.0, p.watch.1)),
                            entry = ?before.and_then(|p| p.entry),
                            view = %text,
                            "buffer views picked by index: the sweep found a slot changed that no event had named (the \
                             first 32 are said)"
                        );
                    }
                }
            }
            picks.take(index);
            if let Some(now) = now {
                picks.put(index, now);
            }
        }
        // Per host copy, the span its picked views cover ([`Picks`]' own).
        let views = picks.views;
        let held = picks.held.clone();
        let spans: Vec<(std::sync::Arc<crate::shadow::Shadow>, u64, u64)> = picks
            .spans
            .values()
            .filter_map(|span| Some((span.shadow.clone(), *span.from.keys().next()?, *span.to.keys().next_back()?)))
            .collect();
        drop(kept);
        let copies = held.len() + spans.len();
        list.hold_heap_copies(held);
        // Memory that is not write-watched is copied whole by every refresh.
        // It was once refreshed only every 120 frames (unmapped pages read
        // one by one cost 14 GB a frame in one run, before they were
        // remembered): streamed geometry then drew from stale buffers, and
        // the garbage ended runs (the card stopped answering 14-90 frames
        // into the opening cutscene; with every frame it ran on). The pass
        // costs some 30 ms a frame this way.
        static WHOLE: std::sync::Mutex<Option<crate::host::FastMap<usize, u64>>> = std::sync::Mutex::new(None);
        let mut whole = WHOLE.lock().unwrap_or_else(|e| e.into_inner());
        let whole = whole.get_or_insert_with(Default::default);
        for (shadow, from, to) in &spans {
            if shadow.unwatched() {
                // By the copy's number: a copy made where one let go was
                // (`shadow::let_go_idle`) has never been refreshed.
                let key = shadow.id() as usize;
                // At most one whole refresh of it a frame.
                const EVERY: u64 = 1;
                match whole.get(&key) {
                    Some(&last) if frame < last + EVERY => continue,
                    _ => {
                        whole.insert(key, frame);
                    }
                }
            }
            shadow.refresh(list, *from, to - from);
        }
        HEAP_PASS_VIEWS[0].fetch_add(slots.len() as u64, Ordering::Relaxed);
        HEAP_PASS_VIEWS[1].fetch_add(copies as u64, Ordering::Relaxed);
        HEAP_BUFFER_PASSES.fetch_add(1, Ordering::Relaxed);
        HEAP_BUFFER_MICROS.fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        // The first pass and every growth of the set by half.
        let seen = LOGGED.load(Ordering::Relaxed);
        if u64::from(views) > seen + seen / 2 {
            LOGGED.store(u64::from(views), Ordering::Relaxed);
            tracing::debug!(
                slots = slots.len(),
                views,
                copies,
                refresh_mb = spans.iter().map(|s| s.2 - s.1).sum::<u64>() >> 20,
                ms = started.elapsed().as_millis(),
                "buffer views picked by index: those of the heap made ready"
            );
        }
        Some(gpu)
    }

    /// Diagnostics: a draw, dispatch or indirect execution was recorded
    /// into `list` (`compute`: with the compute roots). Its unordered access
    /// views ([`State::view_keys`]) are compared with those bound earlier in
    /// the host list (`crate::barriers` counts):
    /// - `indirect`, an indirect execution of the title's record: `None`
    ///   when clamped, else the record's range. As
    ///   [`crate::barriers::Execution`] has it: the record in a view bound
    ///   earlier in the list, and
    ///   whether a title barrier ordering execute-indirect stands after the
    ///   last such bind; or bound nowhere earlier in it.
    /// - Whether a command that may store bound one of the views earlier in
    ///   the list with no barrier call since: on the host nothing orders the
    ///   two (texture transitions the layer records at binds are not
    ///   counted as barrier calls: an upper bound).
    #[cfg(feature = "diagnostics")]
    fn note_views(&mut self, list: &HostList, compute: bool, indirect: Option<Option<(u64, u64)>>) {
        let (calls, ordering) = crate::barriers::epochs(list);
        let id = list.id();
        let mut views = std::mem::take(&mut self.views);
        if views.list != id {
            views.bound.clear();
            views.indirect = false;
            views.list = id;
        }
        views.keys.clear();
        let stores = self.view_keys(compute, &mut views.keys);
        if let Some(record) = indirect {
            use crate::barriers::Execution;
            let first = !std::mem::replace(&mut views.indirect, true);
            let e = match record {
                None => Execution::Clamped,
                Some((at, len)) => {
                    let r = ViewKey::Range(at, at.saturating_add(len.max(1)));
                    match views.bound.iter().filter(|b| b.key.meets(&r)).map(|b| b.ordering).max() {
                        Some(last) => Execution::Bound(last < ordering),
                        None => Execution::Elsewhere,
                    }
                }
            };
            crate::barriers::execution(e, first);
        }
        if views.keys.iter().any(|k| views.bound.iter().any(|b| b.stored == Some(calls) && b.key.meets(k))) {
            crate::barriers::unordered(indirect.is_some());
        }
        let Views { bound, keys, .. } = &mut views;
        for k in keys.iter() {
            match bound.iter_mut().find(|b| b.key == *k) {
                Some(b) => {
                    b.ordering = ordering;
                    if stores {
                        b.stored = Some(calls);
                    }
                }
                None => bound.push(Bound { key: *k, ordering, stored: stores.then_some(calls) }),
            }
        }
        self.views = views;
    }

    /// Diagnostics: the unordered access views the bound pipeline's stages
    /// name, into `keys`: root views by the title's address and the size
    /// its setter stored (4 bytes when none), the first view of each table
    /// entry the program reads as unordered access (buffers by the range
    /// they view, textures by resource); the layer's own slots and the views
    /// a program picks from the heap by index are not seen. Whether a stage
    /// may store.
    #[cfg(feature = "diagnostics")]
    fn view_keys(&self, compute: bool, keys: &mut Vec<ViewKey>) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let roots = self.roots_ref(compute);
        let mut stores = false;
        for stage in &p.stages {
            let t = stage.translated();
            stores |= t.stores || t.stores_images;
            for &(slot, _) in &stage.root_uavs {
                if slot >= shaders::emit::sites::SLOT_RTAS {
                    continue;
                }
                if let Some(&Root::View(address, size)) = roots.get(usize::from(slot)) {
                    keys.push(ViewKey::Range(address, address.saturating_add(size.max(4))));
                }
            }
            for u in t.used.iter().filter(|u| u.root == RootType::Table && u.kind == ResourceType::Uav) {
                let Some(&Root::Table(table)) = roots.get(usize::from(u.slot)) else {
                    continue;
                };
                let Some(view) = crate::descriptor::view(table + u64::from(u.table_offset_dwords) * 4) else {
                    continue;
                };
                let key = match (crate::descriptor::host::buffer_range(&view), &view) {
                    (Some((at, len)), _) => ViewKey::Range(at, at.saturating_add(len.max(1))),
                    (None, View::Unordered(r, _, desc)) => match crate::resource::buffer_bytes(*r as This) {
                        Some((base, size)) if desc.is_none() => {
                            ViewKey::Range(base as u64, (base as u64).saturating_add(size.max(1)))
                        }
                        _ => ViewKey::Texture(*r),
                    },
                    (None, View::Placed(true, _, desc)) => {
                        ViewKey::Texture((u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize)
                    }
                    _ => continue,
                };
                keys.push(key);
            }
        }
        stores
    }

    /// Runs a dispatch on the host. `threads`: x, y and z count threads
    /// (`DispatchX` with the hardware's `USE_THREAD_DIMENSIONS`), else
    /// thread groups.
    pub(crate) fn dispatch(&mut self, list: &HostList, x: u32, y: u32, z: u32, threads: bool) {
        // The console's structure builder never runs (`crate::bvh`): reached only with its
        // calls not hooked.
        if crate::pipeline::is_builder(self.pipeline as This) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            once!("ray-tracing structure builder: a stage of the console's is dispatched (its calls are not hooked), not run");
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_why(
                "a stage of the console's ray-tracing structure builder, which never runs".to_owned(),
            );
            return;
        }
        let Some(p) = self.current_pipeline() else {
            once!(
                pipeline = format_args!("{:#x}", self.pipeline),
                "dispatch: dropped, no host pipeline"
            );
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return;
        };
        if !p.compute {
            once!("dispatch: dropped, with a graphics pipeline");
            return;
        }
        if !self.bind(list, p, true) {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let asked = [x, y, z];
        let [x, y, z] = if threads { groups_of(p, asked) } else { asked };
        #[cfg(feature = "diagnostics")]
        if threads {
            let all = |n: [u32; 3]| n.iter().map(|n| u64::from(*n)).product();
            crate::list::note_dispatch_x(all(asked), all([x, y, z]));
        }

        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, true, || format!("dispatch {x}x{y}x{z}"));
        let work = crate::host::work::begin(list, self.pipeline, Some([x, y, z]));
        match p.group_base {
            Some((param, dword)) if x > crate::indirect::PART => {
                // More than the host runs in one dimension: in parts.
                // SAFETY: an open list with everything set; the parameter
                // and dword are the pipeline's.
                unsafe {
                    let mut base = 0;
                    while base < x {
                        list.list.SetComputeRoot32BitConstant(param, base, dword);
                        list.note_dred_op("dispatch_part", p.name);
                        list.list.Dispatch((x - base).min(crate::indirect::PART), y, z);
                        base += crate::indirect::PART;
                    }
                    list.list.SetComputeRoot32BitConstant(param, 0, dword);
                }
                self.sent.forget(true, param);
            }
            // SAFETY: an open list with everything set.
            _ => {
                list.note_dred_op("dispatch", p.name);
                unsafe { list.list.Dispatch(x, y, z) };
            }
        }
        crate::host::work::end(list, work);
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, true, None);
    }

    /// With the pass recorder on (`crate::passrec`), before an execution of
    /// the bound pipeline (`what`: the command as recorded): what it reads
    /// is recorded, and what [`crate::passrec::after`] copies of what it
    /// writes.
    #[cfg(feature = "diagnostics")]
    fn record_before(&self, list: &HostList, compute: bool, what: impl FnOnce() -> String) -> Option<crate::passrec::Token> {
        if !crate::passrec::on() {
            return None;
        }
        let p = crate::pipeline::host_pipeline(self.pipeline as This)?;
        let (targets, depth): (&[usize], _) =
            if compute { (&[], None) } else { (&self.targets, Some((self.depth, self.depth_state != DEPTH_READ))) };
        crate::passrec::before(list, p, what, || self.record_views(p, compute), targets, depth)
    }

    /// The views the tables of `p`'s stages name, as the title's records
    /// have them now: each table's entries the stage names and those it
    /// picks by a root constant (a range of several views is named by its
    /// first; a view the program reaches by a heap index it computes is not
    /// here).
    #[cfg(feature = "diagnostics")]
    fn record_views(&self, p: &HostPipeline, compute: bool) -> Vec<crate::passrec::Named> {
        let roots = self.roots_ref(compute);
        let mut out = Vec::new();
        for stage in &p.stages {
            for table_plan in &stage.plan.tables {
                let Some(&Root::Table(table)) = roots.get(usize::from(table_plan.slot)) else {
                    continue;
                };
                let mut entries: Vec<u32> = table_plan
                    .named
                    .iter()
                    .enumerate()
                    .filter(|(_, n)| n.is_some())
                    .map(|(k, _)| k as u32)
                    .collect();
                for index in &table_plan.indexed {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    entries.push(index.byte_offset.wrapping_add(constant << index.shift) / 32);
                }
                entries.sort_unstable();
                entries.dedup();
                for k in entries.into_iter().filter(|&k| k < LIST_MOST) {
                    if let Some(view) = crate::descriptor::view(table + u64::from(k) * 32) {
                        out.push(crate::passrec::Named { stage: stage.shader.stage, slot: table_plan.slot, entry: k, view });
                    }
                }
            }
        }
        out
    }

    /// Runs a mesh dispatch of `x` groups on the host (the title's mesh
    /// programs are one-dimensional).
    pub(crate) fn dispatch_mesh(&mut self, list: &HostList, x: u32) {
        if self.masked_out() {
            return;
        }
        // More than 65,535 groups in a dimension is undefined on the host
        // (D3D12's limit); cut to that, said once.
        let x = if x > 65_535 {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(groups = x, "a mesh dispatch over 65,535 groups is cut to 65,535"));
            65_535
        } else {
            x
        };
        #[cfg(feature = "diagnostics")]
        self.trace("mesh", x, 0);
        let ran = self.prepare_for(list, false, true);
        if ran {
            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || format!("mesh {x}"));
            let work = crate::host::work::begin(list, self.pipeline, None);
            // SAFETY: an open list7 (inherits ID3D12GraphicsCommandList6) with everything set.
            unsafe { list.list7.DispatchMesh(x, 1, 1) };
            crate::host::work::end(list, work);
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            count_drawn();
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
        }
    }

    fn roots_ref(&self, compute: bool) -> &Vec<Root> {
        if compute {
            &self.compute
        } else {
            &self.graphics
        }
    }

    /// The host slot of the title's slot that the table entry `u` names,
    /// made from the title's record, and the memory of its view made
    /// readable for the draw.
    fn table_entry(&self, list: &HostList, u: &UsedResource, compute: bool) {
        let Some(Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return;
        };
        let handle = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(handle) else {
            return;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(handle)) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        if let Some(view) = host.mirror(index, handle, true) {
            // Why the slot reads nothing: as made now, or as made before.
            #[cfg(feature = "diagnostics")]
            {
                let now = crate::nullviews::last();
                let why = if now != 0 { now } else { host.null_why(index) };
                crate::nullviews::note(why, u.slot, u.table_offset_dwords, &view);
            }
            readable(list, u.kind, &view, None);
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::is_texture_view(&view) {
                crate::texlevels::bind(std::ptr::from_ref(list) as usize, handle);
            }
        }
    }

    /// Whether the table entry `u` names lies at or past the host heap's
    /// count: the title's slot there has no host slot of its own.
    fn past_host(&self, u: &UsedResource, compute: bool) -> bool {
        let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
            return false;
        };
        let end = table + u64::from(u.table_offset_dwords) * 4;
        let Some(heap) = self.heap_of(table) else {
            return false;
        };
        let (Some(host), Some(index)) = (heap.host(), heap.index(end)) else {
            return false;
        };
        index >= host.count()
    }

    /// For a stage that reads no table through lists: the host slots of
    /// the entries `used` names in sampler tables, made from the title's
    /// records. (The translator reads every view descriptor of a table
    /// through the stage's lists; such a stage reads samplers alone through
    /// its tables.)
    fn sampler_tables(&self, _list: &HostList, used: &[UsedResource], compute: bool) {
        #[cfg(feature = "diagnostics")]
        let _whole = {
            use crate::descriptor::host::drawstat;
            drawstat::span(drawstat::TABLES, drawstat::TABLES_T)
        };
        // (The plan's entries read through tables.)
        for u in used {
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(u.slot)) else {
                continue;
            };
            if let Some(heap) = self.heap_of(table)
                && heap.samplers()
                && let Some(host) = heap.host()
                && let Some(index) = heap.index(table + u64::from(u.table_offset_dwords) * 4)
            {
                host.ensure_sampler(index, table + u64::from(u.table_offset_dwords) * 4);
            }
        }
    }

    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and leaves each table's slot and byte offset in `scratch.starts`
    /// for its user-data dword. None if the stage cannot run (no view heap,
    /// a table nothing described, no scratch memory, no single slot). `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    fn table_lists(
        &mut self,
        list: &HostList,
        stage: &crate::pipeline::host::Stage,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let mut words = std::mem::take(&mut self.scratch.words);
        let mut starts = std::mem::take(&mut self.scratch.starts);
        let mut selected = std::mem::take(&mut self.scratch.selected);
        words.clear();
        starts.clear();
        let lists = (&mut words, &mut starts, &mut selected);
        let handle = self.stage_lists(list, stage, plan, compute, lists);
        self.scratch.words = words;
        self.scratch.starts = starts;
        self.scratch.selected = selected;
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    fn stage_lists(
        &mut self,
        list: &HostList,
        _stage: &crate::pipeline::host::Stage,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        (words, starts, selected): (&mut Vec<u32>, &mut Vec<Placed>, &mut Vec<u32>),
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let Some(heap) = (match self.heaps[0] {
            0 => None,
            h => Some(crate::descriptor::heap(h as This)),
        }) else {
            once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            return None;
        };
        let host = heap.host()?;
        let heap_key = std::ptr::from_ref(heap) as usize;
        let stage_bounds = crate::descriptor::stage::region_bounds_in(&host.heap);
        let heap_view = host.heap_view_range();
        // Live from here, before any look at a staged view
        // (`crate::descriptor::stage::Live`): what the lists name and made
        // readable stands while the state stays live.
        let live = self.live.begin();
        self.seen.begin(list, live);
        // The counts the lists stand under, before any record's slot is
        // loaded: a count that moves after this is found moved at the next
        // bind.
        let now = {
            let moved = crate::descriptor::stage::moved();
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            self.seen.ro_textures_now(list);
            self.seen.objects_now();
            Counts {
                moved,
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                ro_textures: self.seen.ro_textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        if plan.has_half_views {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                if let Some(other) = self.heap_of(table)
                    && let Some(other_host) = other.host()
                {
                    if other.samplers() {
                        for u in &table_plan.used {
                            let handle = table + u64::from(u.table_offset_dwords) * 4;
                            if let Some(index) = other.index(handle) {
                                other_host.ensure_sampler(index, handle);
                            }
                        }
                    } else {
                        for u in &table_plan.used {
                            if !self.past_host(u, compute) {
                                self.table_entry(list, u, compute);
                            }
                        }
                    }
                }
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.indexed.iter().map(|index| {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(slot, "table entry: one selected past the most a list holds is not written");
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads { bits: &table_plan.named_bits, picks };
            let placed = self.with_built(compute, at, |state, built| {
                state.stand(list, host, heap, heap_key, stage_bounds, heap_view, (table, first, described), now, reads, built)?;
                let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
                // The entries at which the shader is shown the unsigned twin of
                // a 16-bit float or signed view (`crate::halves`).
                let twins = if table_plan.half_dwords.is_empty() {
                    Vec::new()
                } else {
                    half_twins(heap, &state.live, table, &table_plan.half_dwords)
                };
                let len = built.words.len();
                // The entries named by their bytes' place that the stage reads
                // and whose word its program takes as a slot alone
                // (`slot_views`): each with the class the layout names it as.
                let bytes = if table_plan.every_slot || !table_plan.slot_bits.is_empty() { &built.bytes[..] } else { &[] };
                let mut viewed = bytes
                    .iter()
                    .filter(|&&k| {
                        let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                        (table_plan.every_slot || slot) && reads.has(u32::from(k))
                    })
                    .filter_map(|&k| Some((u32::from(k), built.kind_at(u32::from(k))?)))
                    .peekable();
                if twins.is_empty() && viewed.peek().is_none() && reach as usize <= len {
                    return Some(Placed { slot, source: Source::Table(at), len, chunk: built.chunk, offset: built.offset });
                }
                if reach > built.count {
                    once!(
                        slot,
                        reach,
                        count = built.count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                // Each twin made readable as the kind the layout names its
                // entry as. A place the layout does not name has no twin:
                // the title wrote no record there, and it reads the null
                // slot as in the table's list.
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                for (k, view, twin) in &twins {
                    let Some(kind) = built.kind_at(*k) else {
                        continue;
                    };
                    let word = state.twin_entry(list, host, heap_key, view, twin, kind)?;
                    if let Some(w) = words.get_mut(start + *k as usize) {
                        *w = word;
                    }
                }
                for (k, kind) in viewed {
                    if table_plan.every_slot {
                        crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, 1);
                    }
                    let word = state.view_entry(list, host, heap_key, table + u64::from(k) * 32, kind)?;
                    if let Some(w) = words.get_mut(start + k as usize) {
                        *w = word;
                    }
                }
                Some(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 })
            })?;
            starts.push(placed);
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
        }
        // One chunk: that of the stage's own lists, written just now, else
        // that of the first table's list. Lists elsewhere are copied into
        // room taken for them together; if that room is in another chunk
        // (the list's scratch memory has gone on to its next), that chunk
        // is the bind's and the rest follow: three rounds at most, the
        // lists in the first chunk, then those in the second.
        let mut target = starts.iter().find(|p| matches!(p.source, Source::Own(_))).unwrap_or(&starts[0]).chunk;
        for _ in 0..3 {
            let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
            if away == 0 {
                break;
            }
            let (chunk, offset, to) = self.place(list, heap_key, host, away)?;
            let mut at = 0;
            for p in starts.iter_mut().filter(|p| p.chunk != target) {
                {
                    let from: &[u32] = match p.source {
                        Source::Table(table) => &self.built_ref(compute, table).words,
                        Source::Own(start) => &words[start..start + p.len],
                    };
                    // SAFETY: room for `away` words at `to`, of the list's
                    // scratch memory, which nothing else writes; `at` and
                    // the list's length are within it.
                    unsafe { put_bounded(&from[..p.len], to.add(at), shaders::emit::view_heap_limit()) };
                }
                (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                if let Source::Table(table) = p.source {
                    let built = self.built_mut(compute, table);
                    (built.chunk, built.offset) = (p.chunk, p.offset);
                    crate::tablefill::add(crate::tablefill::N::Copied, 1);
                }
                at += p.len;
            }
            target = chunk;
        }
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => &self.built_ref(compute, table).words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |slot| host.cpu(slot).ptr, || program_of(self.pipeline, _stage.translated()));
            }
        }
        let view = match self.list_views.iter().find(|&&(k, _)| k == (heap_key, target)).map(|&(_, v)| v) {
            Some(view) if starts.iter().all(|p| p.chunk == target) => view,
            _ => {
                once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                return None;
            }
        };
        if lone {
            // The null view has no corresponding title root parameter.
            starts.clear();
        }
        Some(host.gpu_handle(view))
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, or there is no
    /// scratch memory.
    #[allow(clippy::too_many_arguments)]
    fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        stage_bounds: Option<(u32, u32)>,
        heap_view: Option<(u64, u64)>,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let (writes, is_persistent) = match described {
            Described::Persistent(i) => (tablefill::writes(i), true),
            _ => (0, false),
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        // The entries with a record: those in the heap ([`entries_in`]).
        let in_heap = entries_in(heap, table);
        let title = |k: u32| (k < in_heap).then_some(first + k);
        let handle = |k: u32| table + u64::from(k) * 32;
        let words = |k| title(k).map(|_| read_table_words(handle(k), is_persistent));
        if !stands {
            crate::host::prof::tbl(crate::host::prof::TBL_BUILT);
            let can_reuse_place = built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key
                && built.counts.moved == now.moved
                && built.chunk != 0;
            built.made = false;
            built.entries.clear();
            built.bytes.clear();
            let count = tablefill::entries(described, &mut built.entries)?;
            let want_len = count.max(1) as usize;
            let same_len = can_reuse_place && count == built.count && built.words.len() == want_len;
            if !same_len {
                built.words.clear();
                built.words.resize(want_len, host.title_null());
            }
            built.slot_to_entry.clear();
            let mut changed = !same_len;
            let mut any_owed = false;
            let mut lasts_mask = 0u8;
            for i in 0..built.entries.len() {
                #[cfg(target_arch = "x86_64")]
                if i + 2 < built.entries.len() {
                    let nk = built.entries[i + 2] & tablefill::INDEX;
                    if nk < in_heap {
                        unsafe {
                            std::arch::x86_64::_mm_prefetch(
                                handle(nk) as *const i8,
                                std::arch::x86_64::_MM_HINT_T0,
                            );
                        }
                    }
                }
                let mut e = built.entries[i];
                let k = e & tablefill::INDEX;
                let slot = k as TableSlot;
                let record = words(k);
                let entry = if !cfg!(feature = "diagnostics")
                    && let Some(w) = record
                    && let Some((address, size)) = crate::descriptor::constant_from_words([w[0], w[1], w[2]])
                    && address != 0
                    && size != 0
                    && let Some(units) = in_heap_units(list, None, heap_view, address, size, &mut self.touches)
                {
                    crate::host::prof::tbl(crate::host::prof::TBL_CONST);
                    Entry { word: shaders::emit::CONSTANTS_IN_HEAP | units, owed: false, lasts: Lasts::List, own: Own::Place }
                } else {
                    let parsed = record.and_then(crate::descriptor::staged_from_words);
                    match parsed.as_ref().and_then(|r| bytes_word_of(list, host, heap_view, r, &mut self.touches)) {
                        Some(word) => {
                            crate::host::prof::tbl(crate::host::prof::TBL_BYTES);
                            e |= BYTE_VIEW;
                            built.bytes.push(slot);
                            Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }
                        }
                        None => {
                            self.list_entry(list, record, parsed.as_ref(), host, heap_key, stage_bounds, heap_view, entry_kind(e), reads.has(k), None)?
                        }
                    }
                };
                any_owed |= entry.owed;
                lasts_mask |= 1u8 << (entry.lasts as u8);
                changed |= entry.word != built.words[k as usize];
                built.words[k as usize] = entry.word;
                built.entries[i] = walked(e, &entry);
            }
            built.lasts_mask = lasts_mask;
            if any_owed {
                built.owe();
                if built.entries.len() > 8 {
                    built.slot_to_entry.resize(want_len, u16::MAX);
                    for (i, &e) in built.entries.iter().enumerate() {
                        let k = (e & tablefill::INDEX) as usize;
                        if i < u16::MAX as usize && k < built.slot_to_entry.len() {
                            built.slot_to_entry[k] = i as u16;
                        }
                    }
                }
            } else {
                built.owed = 0;
                built.owing.clear();
            }
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.made) = (now, count, true);
            tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            return Some(());
        }
        if built.counts.moved != now.moved {
            crate::host::prof::tbl(crate::host::prof::TBL_RETAKEN);
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            let mut lasts_mask = 0u8;
            for e in &mut built.entries {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run.)
                if *e & BYTE_VIEW != 0 {
                    lasts_mask |= 1u8 << (Lasts::List as u8);
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, *word)),
                };
                let rec = words(k);
                let parsed = rec.and_then(crate::descriptor::staged_from_words);
                let entry =
                    self.list_entry(list, rec, parsed.as_ref(), host, heap_key, stage_bounds, heap_view, entry_kind(*e), reads.has(k), kept);
                let Some(entry) = entry else {
                    built.made = false;
                    return None;
                };
                lasts_mask |= 1u8 << (entry.lasts as u8);
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
            }
            built.lasts_mask = lasts_mask;
            built.owe();
            if changed {
                let Some(place) = self.put(list, heap_key, host, &built.words) else {
                    built.made = false;
                    return None;
                };
                (built.chunk, built.offset) = place;
            }
            built.counts = now;
            return Some(());
        }
        crate::host::prof::tbl(crate::host::prof::TBL_STOOD);
        built.update_counts(now);
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            tablefill::add(N::Found, 1);
            tablefill::add(N::Skipped, 1);
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let Some(i) = built.entry_index(k) else {
                return;
            };
            let e = built.entries[i];
            worked += 1;
            if let Some(lasts) = state.read_entry(list, title(k), built.words[k as usize], handle(k), entry_kind(e), is_persistent) {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.lasts_mask |= 1u8 << (lasts as u8);
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
        };
        for at in 0..built.owing.len().min(reads.bits.len()) {
            let mut both = built.owing[at] & reads.bits[at];
            while both != 0 {
                work(self, built, at as u32 * 64 + both.trailing_zeros());
                both &= both - 1;
            }
        }
        for &k in reads.picks {
            if !reads.names(k) && built.owes(k) {
                work(self, built, k);
            }
        }
        if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the record at `handle`, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view. `title`: as for [`State::list_entry`].
    fn read_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        word: u32,
        handle: u64,
        kind: ResourceType,
        is_persistent: bool,
    ) -> Option<Lasts> {
        use crate::descriptor::stage;
        if title.is_none() {
            return Some(Lasts::List);
        }
        let words = read_table_words(handle, is_persistent);
        if let Some(r) = crate::descriptor::staged_from_words(words)
            && let Some(q) = stage::quick(&r)
            && q.index == word
            && let Some(n) = stage::numbered(word)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Some(lasts);
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && taken.index() == word
            {
                if let Some(lasts) = self.try_defer_staged_touch(&taken, kind, self.seen.named.test(n).then_some(n)) {
                    return lasts;
                }
                return match readable(list, kind, taken.view(), Some(&taken)) {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                };
            }
        }
        match crate::descriptor::view_from_words([words[0], words[1], words[2]]) {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None).map(Steady::lasts),
        }
    }

    /// Lend the table to a bind so it can create views using the rest of the
    /// draw state. Put it back even when the bind runs out of scratch space.
    fn with_built<R>(&mut self, compute: bool, at: At, use_table: impl FnOnce(&mut Self, &mut Built) -> R) -> R {
        let spare = self.lent.take().unwrap_or_default();
        let mut table = std::mem::replace(self.built_mut(compute, at), spare);
        let result = use_table(self, &mut table);
        self.lent = Some(std::mem::replace(self.built_mut(compute, at), table));
        result
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => &mut self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => {
                let idx = i as usize;
                if self.persistent.len() <= idx {
                    self.persistent.resize_with(idx + 1, || None);
                }
                let pool = &mut self.built_pool;
                self.persistent[idx].get_or_insert_with(|| pool.pop().unwrap_or_default())
            }
        }
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => &self.table_slots[usize::from(compute)][usize::from(slot)].built,
            At::Persistent(i) => self.persistent[i as usize].as_deref().expect("persistent built"),
        }
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        n: usize,
    ) -> Option<(usize, u64, *mut u32)> {
        const SLAB_BYTES: u64 = 4096;
        let need = (n as u64 * 4).max(1).next_multiple_of(16);
        let lid = list.id();
        if need <= SLAB_BYTES {
            let (s_lid, s_heap, s_chunk, s_off, s_ptr, s_left) = self.table_slab;
            if s_lid == lid && s_heap == heap_key && s_left >= need {
                self.table_slab = (s_lid, s_heap, s_chunk, s_off + need, s_ptr + need as usize, s_left - need);
                return Some((s_chunk, s_off, s_ptr as *mut u32));
            }
        }
        // (The chunk's buffer is lent for this call, not counted: the list
        // holds the chunk until its reset, `HostList::scratch_view`.)
        let (buffer, offset, _, to, is_slab) = if need <= SLAB_BYTES
            && let Some((b, o, g, p)) = list.scratch_view_aligned(SLAB_BYTES, 16)
        {
            (b, o, g, p, true)
        } else if let Some((b, o, g, p)) = list.scratch_view_aligned(need, 16) {
            (b, o, g, p, false)
        } else {
            once!("draw: dropped, no scratch memory for a stage's table lists");
            return None;
        };
        let chunk = buffer.as_raw() as usize;
        if !self.list_views.iter().any(|&(k, _)| k == (heap_key, chunk)) {
            let view = self.single(heap_key, host)?;
            // SAFETY: a live buffer.
            let width = unsafe { buffer.GetDesc() }.Width;
            host.raw_at(view, &buffer, 0, width);
            self.list_views.push(((heap_key, chunk), view));
        }
        if is_slab {
            self.table_slab = (lid, heap_key, chunk, offset + need, to as usize + need as usize, SLAB_BYTES - need);
        }
        Some((chunk, offset, to.cast()))
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, words.len())?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { put_bounded(words, to, shaders::emit::view_heap_limit()) };
        Some((chunk, offset))
    }

    /// Defer a staged view's touch and mark it ready in `seen` when possible.
    /// Returns `Some(ready)` if deferred (caller skips `readable`).
    fn try_defer_staged_touch(
        &mut self,
        taken: &crate::descriptor::stage::Taken,
        kind: ResourceType,
        n: Option<usize>,
    ) -> Option<Option<Lasts>> {
        if cfg!(feature = "diagnostics") {
            return None;
        }
        let is_uav = kind == ResourceType::Uav;
        let stores = STORES.get();
        let maybe_touch = taken.deferred_touch(is_uav, stores)?;
        if !is_uav && crate::mip_sim::active() {
            taken.observe_mip();
        }
        if let Some(touch) = maybe_touch {
            self.push_deferred_touch(touch);
        }
        let ready = n.and_then(|n| {
            if is_uav {
                (stores || taken.is_texture()).then(|| {
                    self.seen.owned_write.set(n);
                    Lasts::List
                })
            } else {
                self.seen.owned_read.set(n);
                Some(Lasts::List)
            }
        });
        Some(ready)
    }

    /// The word a table's list holds for a descriptor record, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `words` is absent past the heap's end ([`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work: its record's slot is found with one load
    /// (`crate::descriptor::stage::quick`). Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    fn list_entry(
        &mut self,
        list: &HostList,
        words: Option<[u32; 8]>,
        record: Option<&crate::descriptor::Record>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        stage_bounds: Option<(u32, u32)>,
        heap_view: Option<(u64, u64)>,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        let Some(words) = words else {
            count(null_kind);
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        };
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { None }
        };
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let numbered = |index: u32| -> Option<usize> {
            let (base, slots) = stage_bounds?;
            index.checked_sub(base).filter(|&n| n < slots).map(|n| n as usize)
        };
        let view = match record {
            Some(r) if stage_bounds.is_some() => {
                let mut quick_entry: Option<Entry> = None;
                let mut quick_touch: Option<stage::DeferredTouch> = None;
                let seen = &mut self.seen;
                let got = stage::resolve(r, &self.live, |q| {
                    let Some(n) = numbered(q.index) else {
                        return false;
                    };
                    if seen.named.test(n) {
                        let ready = seen.ready_cached(n, kind, q.texture);
                        if ready.is_some() || !read {
                            #[cfg(feature = "diagnostics")]
                            self.repeat_checked(list, r, read && !q.texture);
                            count_view(if q.carried { Sight::Carried } else { Sight::Table });
                            count_view(Sight::Repeat);
                            count(staged_kind);
                            as_constants();
                            let lasts = ready.unwrap_or(Lasts::Counts);
                            quick_entry = Some(Entry { word: q.index, owed: ready.is_none(), lasts, own: Own::None });
                            crate::host::prof::tbl(crate::host::prof::TBL_QUICK);
                            return true;
                        }
                    }
                    if q.fast_defer != 0 && !cfg!(feature = "diagnostics") && !crate::mip_sim::active() {
                        seen.named.set(n);
                        let ready = if !read {
                            None
                        } else {
                            let is_uav = kind == ResourceType::Uav;
                            let stores = STORES.get();
                            if (q.fast_defer & 3) == 1 {
                                let bits = (usize::from(is_uav) << 1) | (usize::from(is_uav && stores) << 2);
                                quick_touch = Some(stage::DeferredTouch((q.fast_defer & !3) | bits));
                            }
                            if is_uav {
                                (stores || q.texture).then(|| {
                                    seen.owned_write.set(n);
                                    Lasts::List
                                })
                            } else {
                                seen.owned_read.set(n);
                                Some(Lasts::List)
                            }
                        };
                        let lasts = ready.unwrap_or(Lasts::Counts);
                        quick_entry = Some(Entry { word: q.index, owed: ready.is_none(), lasts, own: Own::None });
                        crate::host::prof::tbl(crate::host::prof::TBL_QUICK);
                        return true;
                    }
                    false
                });
                if let Some(touch) = quick_touch {
                    self.push_deferred_touch(touch);
                }
                if let Some(entry) = quick_entry {
                    return Some(entry);
                }
                match got.unwrap_or(Got::Gone) {
                Got::Staged(taken) => {
                    crate::host::prof::tbl(crate::host::prof::TBL_STAGED);
                    if taken.made {
                        crate::host::prof::tbl(crate::host::prof::TBL_MADE);
                    }
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                    }
                    let index = taken.index();
                    let n = numbered(index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = taken.is_texture();
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    let mut ready = n.and_then(|n| self.seen.ready_cached(n, kind, texture));
                    if ready.is_none() {
                        if read && let Some(deferred) = self.try_defer_staged_touch(&taken, kind, n) {
                            ready = deferred;
                        } else {
                            if let Some(steady) = after(taken.view(), Some(&taken))
                                && let Some(n) = n
                                && why == 0
                            {
                                self.seen.made_ready(list, n, steady);
                                ready = Some(steady.lasts());
                            }
                            if kind == ResourceType::Uav && texture {
                                self.seen.textures_now(list);
                            }
                        }
                    }
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(Lasts::Counts);
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
                Got::Direct(view) | Got::Other(view) => Some(*view),
                Got::Refused(view) => {
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None);
                    count(single_kind);
                    as_constants();
                    return Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
                }
                Got::Gone => None,
            }
            }
            _ => {
                let view = crate::descriptor::view_from_words([words[0], words[1], words[2]]);
                if record.is_some() && view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`shaders::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, heap_view, &mut self.memo, address, size, &mut self.touches) {
                Some(Constants::InHeap(units)) => {
                    crate::host::prof::tbl(crate::host::prof::TBL_CONST);
                    count(constant_kind);
                    // Count entries whose declared type cannot read this dword.
                    #[cfg(feature = "diagnostics")]
                    {
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(shaders::emit::CONSTANTS_IN_HEAP | units)
                }
                Some(Constants::At(buffer, offset)) => {
                    crate::host::prof::tbl(crate::host::prof::TBL_CONST);
                    let aligned = u64::from(size).next_multiple_of(256);
                    let ckey = (heap_key, buffer.as_raw() as usize, offset, aligned);
                    let index = if let Some(&cached) = self.const_views.get(&ckey) {
                        cached
                    } else {
                        crate::host::prof::tbl(crate::host::prof::TBL_CONST_AT);
                        let index = self.single(heap_key, host)?;
                        // (With the room a constant buffer view of them had:
                        // each source holds them on 256 bytes.)
                        host.raw_at(index, &buffer, offset, aligned);
                        self.const_views.insert(ckey, index);
                        count(constant_made_kind);
                        index
                    };
                    count(constant_kind);
                    constants(index)
                }
                None => {
                    count(null_kind);
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                crate::host::prof::tbl(crate::host::prof::TBL_DIRECT);
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => {
                        let index = self.single(heap_key, host)?;
                        if let Some(resource) = host.make_held(index, &view) {
                            self.held.push(HeldResource(resource));
                        }
                        index
                    }
                };
                null_read(&view);
                let steady = after(&view, None);
                count(single_kind);
                as_constants();
                Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
            }
        }
    }

    /// A list's entry for the view whose record is at `handle`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        handle: u64,
        kind: ResourceType,
    ) -> Option<u32> {
        let Some(view) = crate::descriptor::view(handle) else {
            return Some(host.title_null());
        };
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, &view) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, &view, None);
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.single(heap_key, host)?;
        if let Some(resource) = host.make_held(index, twin) {
            self.held.push(HeldResource(resource));
        }
        readable(list, kind, view, None);
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(index)
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(index) = self.list_views.iter().find(|&&(k, _)| k == (heap_key, 0)).map(|&(_, v)| v) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.push(((heap_key, 0), index));
        Some(index)
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if self.singles.0 != heap_key {
            self.singles.0 = heap_key;
            self.singles.1.clear();
        }
        if let Some(index) = self.singles.1.pop() {
            return Some(index);
        }
        let (first, n) = match host.dynamic(SINGLES_AT_ONCE) {
            Some(first) => (first, SINGLES_AT_ONCE),
            None => (host.dynamic(1)?, 1),
        };
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles.1.extend((first + 1..first + n).rev());
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::wanted(crate::queue::presented() + 1);
        if !listed && TRACED.fetch_add(1, Ordering::Relaxed) >= 64 {
            return;
        }
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        tracing::debug!("draw {line}");
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let ready = self.prepare(list, false);
        // A pipeline with the rectangle geometry stage draws the title's
        // vertices as they are; any other gets its rectangles expanded.
        let rects = self.topology == RECTANGLES && !self.completes_rects();
        let ran = ready && (!rects || self.rectangles(list, vertices, first));
        if rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.input_vertex = None;
        }
        if ran {
            // Rectangles were expanded into their own vertex buffers.
            let (count, from) = if rects {
                (vertices / 3 * 6, 0)
            } else {
                (vertices, first)
            };

            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            let frontend = if count == 3 && instances == 1 { self.native_frontend_viewport() } else { None };
            if let Some(viewport) = frontend {
                viewports(list, &[viewport]);
            }
            let work = crate::host::work::begin(list, self.pipeline, None);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            crate::host::work::end(list, work);
            if frontend.is_some() {
                viewports(list, &self.viewports);
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            count_drawn();
        }
        self.finish_draw(list, ran);
    }

    fn finish_draw(&self, list: &HostList, ran: bool) {
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
        }
    }

    /// A title draw on `list`, recorded on the host if `ran`: the title's
    /// occlusion queries open there note it (`crate::query::drawn`), with
    /// the host pipeline's depth, stencil and blend state and the targets
    /// it drew into (diagnostics).
    pub(crate) fn queried(&self, list: &HostList, ran: bool) {
        if !list.queries().open() {
            return;
        }
        crate::query::drawn(list, ran, || match crate::pipeline::host_pipeline(self.pipeline as This) {
            Some(p) if ran => format!(
                "{}; {} colour targets, depth target {}",
                if p.state.is_empty() { "no state" } else { &p.state },
                self.targets.len(),
                self.depth != 0
            ),
            _ => "not drawn".to_owned(),
        });
    }

    /// Whether the bound pipeline completes rectangles itself, in the
    /// geometry stage rectangle pipelines get (`HostPipeline::rects`).
    fn completes_rects(&self) -> bool {
        crate::pipeline::host_pipeline(self.pipeline as This).is_some_and(|p| p.rects)
    }

    /// Draw the legacy frontend projection on its authored canvas (Darner / DexNom).
    fn native_frontend_viewport(&self) -> Option<D3D12_VIEWPORT> {
        let &(width, height) = crate::NATIVE_OUTPUT.get()?;
        if self.depth != 0 {
            return None;
        }
        let [viewport] = self.viewports.as_slice() else {
            return None;
        };
        if (viewport.TopLeftX, viewport.TopLeftY, viewport.Width, viewport.Height) != (0.0, 0.0, width as f32, height as f32) {
            return None;
        }
        let pipeline = crate::pipeline::host_pipeline(self.pipeline as This)?;
        if !pipeline.stages.iter().any(|stage| stage.shader.hash == "0602c2384acbb3b2")
            || !pipeline.stages.iter().any(|stage| stage.shader.hash == "a78d088fa55aa495")
        {
            return None;
        }
        let Root::Table(table) = self.roots_ref(false).first()? else {
            return None;
        };
        let View::Constant(address, 480) = crate::descriptor::view(table.checked_add(64)?)? else {
            return None;
        };
        let mut matrix = [0u8; 64];
        if !crate::host::read_into(address.checked_add(64)? as *const u8, &mut matrix) {
            return None;
        }
        #[rustfmt::skip]
        let legacy_projection: [f32; 16] = [
            2.0 / 3840.0, 0.0, 0.0, 0.0,
            0.0, -2.0 / 2160.0, 0.0, 0.0,
            0.0, 0.0, -1.0, 0.0,
            -1.0, 1.0, 0.0, 1.0,
        ];
        if !matrix.as_chunks::<4>().0.iter().zip(legacy_projection).all(|(word, expected)| f32::from_le_bytes(*word) == expected)
        {
            return None;
        }
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| tracing::info!("the frontend's legacy 4K projection drawn on the 1440p target"));
        Some(D3D12_VIEWPORT { Width: 3840.0, Height: 2160.0, ..*viewport })
    }

    /// Binds vertex buffers holding the rectangles of vertices `first..first
    /// + count` as triangles, made when the list is submitted.
    fn rectangles(&self, list: &HostList, count: u32, first: u32) -> bool {
        let Some(p) = crate::pipeline::host_pipeline(self.pipeline as This) else {
            return false;
        };
        let rects = u64::from(count / 3);
        for slot in 0..32 {
            let elements: Vec<(u32, u32)> = p
                .inputs
                .iter()
                .filter(|e| e.slot == slot && !e.per_instance)
                .map(|e| (e.offset, e.format))
                .collect();
            if elements.is_empty() {
                continue;
            }
            let v = self.vertex[slot as usize];
            let stride = u64::from(v.stride);
            let from = v.address + u64::from(first) * stride;
            // A product that overflows u64 is refused, not wrapped: a
            // wrapped size would hand the GPU a tiny buffer for a huge
            // draw.
            let (Some(vertex_len), Some(scratch_len)) = (
                rects_scratch_len(rects, 3, stride),
                rects_scratch_len(rects, 6, stride),
            ) else {
                once!(slot, "rectangles: scratch size overflows, not drawn");
                return false;
            };
            // The view's `SizeInBytes` is u32: a scratch that does not fit
            // in u32 would truncate there, so the view would not describe
            // the bytes the CPU filled. Refused before any allocation.
            if scratch_len > u64::from(u32::MAX) {
                once!(slot, "rectangles: scratch size exceeds u32, not drawn");
                return false;
            }
            if v.address == 0
                || stride == 0
                || u64::from(first + count) * stride > u64::from(v.size)
                || crate::shadow::find(from, vertex_len).is_none()
            {
                once!(slot, "rectangles: vertices outside their buffer, not drawn");
                return false;
            }
            // Vertices in memory the GPU owns: title memory there holds
            // nothing (said once, counted).
            if crate::regions::touches_owned(from as usize, vertex_len as usize) {
                crate::regions::refused(crate::regions::Refused::Rects, from as usize, vertex_len as usize);
                return false;
            }
            let Some((gpu, to)) = list.scratch(scratch_len) else {
                return false;
            };
            // A piece's address is not memory: its system copy is read
            // (`crate::pieces`).
            let address = from;
            let from = crate::pieces::readable(from, vertex_len, crate::pieces::Reader::Rects);
            // No live piece behind a piece's address: nothing to read.
            if crate::pieces::holds(from, 1) {
                once!(slot, "rectangles: vertices at a piece's address with no piece, not drawn");
                return false;
            }
            // A piece's system copy lies in the streaming allocator's arena,
            // whose blocks' pages are decommitted at their release
            // (`crate::pager`), which nothing orders with the submission
            // that reads them.
            let system_copy = from != address;
            let (from, to, stride) = (from as usize, to as usize, stride as usize);
            let n = rects as usize;
            list.defer_host_read(from as *const u8, n * 3 * stride, move || {
                // The vertices are read in place, at submission: no change
                // of mapping under the read (see
                // `crate::watch::title_memory_reading`).
                let _mapped = crate::watch::title_memory_reading(from, n * 3 * stride);
                // SAFETY: the scratch memory is the list's.
                let dst = unsafe { std::slice::from_raw_parts_mut(to as *mut u8, n * 6 * stride) };
                if system_copy {
                    // A piece's system copy may be gone by now: copied with
                    // a read that fails instead of faulting. Gone, the
                    // vertices are zeros: every vertex the same, triangles
                    // of no area, nothing drawn (but by a vertex shader
                    // that places vertices by `SV_VertexID`).
                    let mut src = vec![0u8; n * 3 * stride];
                    if crate::host::read_title(from as *const u8, &mut src) {
                        crate::primitive::expand_rects(&src, dst, stride, &elements);
                    } else {
                        dst.fill(0);
                        crate::pieces::rects_gone();
                    }
                    return;
                }
                // SAFETY: the vertices lie in a title buffer (checked when
                // recorded).
                let src = unsafe { std::slice::from_raw_parts(from as *const u8, n * 3 * stride) };
                crate::primitive::expand_rects(src, dst, stride, &elements);
            });
            let view = D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: gpu,
                SizeInBytes: scratch_len as u32,
                StrideInBytes: v.stride,
            };
            // SAFETY: an open list; the view names live scratch memory.
            unsafe { list.list.IASetVertexBuffers(slot, Some(&[view])) };
        }
        true
    }

    pub(crate) fn draw_indexed(
        &mut self,
        list: &HostList,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("indexed", indices, first);
        // Indexed rectangles are drawn by the rectangle geometry stage
        // alone (nothing expands them on the CPU).
        let lost = self.topology == RECTANGLES && !self.completes_rects();
        if lost {
            once!("rectangles: indexed ones not drawn");
        }
        let ran = !lost && self.prepare(list, true);
        if ran {

            #[cfg(feature = "diagnostics")]
            let recorded = self.record_before(list, false, || {
                format!("indexed {indices}x{instances} from {first} base {base} instance {first_instance}")
            });
            let work = crate::host::work::begin(list, self.pipeline, None);
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawIndexedInstanced(indices, instances, first, base, first_instance)
            };
            crate::host::work::end(list, work);
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            count_drawn();
        }
        self.finish_draw(list, ran);
    }
}

#[inline]
fn read_table_words(handle: u64, is_persistent: bool) -> [u32; 8] {
    if is_persistent {
        crate::descriptor::read_record::<8>(handle)
    } else {
        // SAFETY: transient descriptor table in title memory filled on this thread.
        unsafe { (handle as *const [u32; 8]).read_unaligned() }
    }
}

impl State {
    /// Indirect execution of a one-argument signature of `kind` (PC
    /// numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch) with
    /// records `stride` bytes apart at title address `arguments`, and the
    /// record count at `count` if the title gives one: the GPU reads them
    /// from the buffer's host copy, where earlier dispatches may have
    /// written them. False if it cannot run on the host.
    pub(crate) fn execute_indirect(
        &mut self,
        list: &HostList,
        layout: &crate::signature::Signature,
        (kind, max): (u32, u32),
        arguments: u64,
        count: Option<u64>,
    ) -> bool {
        // Skip before the argument clamp can mutate the indirect buffer.
        if crate::pipeline::is_builder(self.pipeline as This) {
            return false;
        }
        const DRAW: u32 = 0;
        const INDEXED: u32 = 1;
        const DISPATCH: u32 = 2;
        const MESH: u32 = 10;
        // (done: nothing of it exists)
        if kind != DISPATCH && self.masked_out() {
            return true;
        }
        #[cfg(feature = "diagnostics")]
        let why = |what: &str| crate::pipeline::note_why(format!("indirect kind {kind}: {what}"));
        #[cfg(not(feature = "diagnostics"))]
        let why = |_: &str| {};
        let Some(p) = self.current_pipeline() else {
            #[cfg(feature = "diagnostics")]
            crate::pipeline::note_drop(self.pipeline as This);
            return false;
        };
        // Indirect rectangles (the title's tiled lighting, 256
        // indirect draws a frame, makes their corners from the vertex
        // number) are completed by the pipeline's geometry stage: the
        // arguments stay the title's, three vertices a rectangle. They
        // cannot be expanded on the CPU, which does not know their count.
        // shortcut: in a pipeline without that stage, a rectangle with no
        // per-vertex inputs is drawn as its first triangle (three vertices,
        // half of it), and one with vertex buffers is not drawn.
        let made_rects = !p.rects
            && kind == DRAW
            && self.topology == RECTANGLES
            && !p.inputs.iter().any(|e| !e.per_instance);
        if made_rects {
            once!("rectangles: indirect ones without vertex inputs drawn as their first triangle");
        }
        let matches_kind = match kind {
            DRAW | INDEXED => {
                (self.topology != RECTANGLES || made_rects || p.rects) && !p.compute && !p.mesh
            }
            MESH => !p.compute && p.mesh,
            DISPATCH => p.compute,
            _ => false,
        };
        if !matches_kind {
            why(&format!(
                "pipeline mismatch (compute {}, mesh {}, topology {})",
                p.compute, p.mesh, self.topology
            ));
            return false;
        }
        let stride = layout.stride;
        let len = u64::from(stride) * u64::from(max.max(1));
        self.memo.sync();
        let (args_raw, offset) = {
            let Some(args) = self.memo.find_ref(arguments, len, Asker::Indirect) else {
                why("arguments outside title buffers");
                return false;
            };
            self.touches.record(list, args, arguments, len, 0);
            (args.buffer.as_raw(), args.offset(arguments))
        };
        let counter_raw = match count {
            Some(at) => {
                let Some(s) = self.memo.find_ref(at, 4, Asker::Indirect) else {
                    why("count outside title buffers");
                    return false;
                };
                self.touches.record(list, s, at, 4, 0);
                Some((s.buffer.as_raw(), s.offset(at)))
            }
            None => None,
        };
        // SAFETY: `refresh` above registered both shadows on `list`, keeping
        // their `ID3D12Resource` buffers alive until `list` is reset.
        let args_buf: windows::core::InterfaceRef<'_, ID3D12Resource> =
            unsafe { windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(args_raw)) };
        let counter_buf: Option<(windows::core::InterfaceRef<'_, ID3D12Resource>, u64)> = counter_raw.map(|(raw, off)| {
            (unsafe { windows::core::InterfaceRef::from_raw(std::ptr::NonNull::new_unchecked(raw)) }, off)
        });
        let Some(signature) = layout.native(kind) else {
            why("no host signature");
            return false;
        };
        // A dispatch by a program that takes the number of its first group,
        // which may have more groups than the host runs in one dimension:
        // in parts if its program's record can pass that
        // (`crate::indirect::bounded` says no), else as the title made it.
        let based = if kind == DISPATCH && max == 1 && count.is_none() {
            p.group_base
        } else {
            None
        };
        let exempt = based
            .and(p.stages.first())
            .and_then(|stage| crate::indirect::bounded(stage.shader.hash.as_str()));
        let parts = based.filter(|_| exempt.is_none());
        let signature = if parts.is_some() {
            let Some(split) = crate::signature::split_dispatch() else { return false };
            split
        } else {
            signature
        };
        let scratch;
        let (bounded, at) = {
            // The title's own record is executed where it is, in its host
            // copy: an indirect execution as the title made it. By the
            // title's ordering a record holds what its writer put there when
            // it is executed (its barrier to execute-indirect after the
            // write, passed through, or its wait for the writer's value: a
            // barrier at the start of the host list after it, `crate::list`
            // `cut`), and the title bounds nothing itself;
            // a clamp pass per such
            // record changed the counts of none. The list's budget does not
            // apply to it. Records executed in parts are clamped: a clamp
            // binds a compute pipeline of its own and copies clamped active
            // records into a place of a scratch buffer.
            let (bounded, at) = if parts.is_some() {
                let Some((buffer, at)) = crate::indirect::bound_split(list, (&*args_buf, offset)) else {
                    why("not bounded (no clamp, or arguments not 4-byte aligned)");
                    return false;
                };
                scratch = buffer;
                (&scratch, at)
            } else {
                (&*args_buf, offset)
            };
            #[cfg(feature = "diagnostics")]
            note_based(exempt, parts.is_some().then_some(p));
            // Diagnostics: whether a record executed as made by its count's
            // bound asks more than the host runs.
            #[cfg(feature = "diagnostics")]
            let checked = exempt.is_some() && {
                let tag = p.stages.first().and_then(|s| u32::from_str_radix(s.shader.hash.get(..8)?, 16).ok());
                crate::indirect::record_check(list, (bounded, at), tag.unwrap_or(u32::MAX))
            };
            #[cfg(not(feature = "diagnostics"))]
            let checked = false;
            // (A clamp or a check bound its own compute pipeline and root.)
            if parts.is_some() || checked {
                self.host_pipeline = 0;
                self.host_roots[1] = 0;
            }
            // Where the record is in what the execution reads: in the
            // scratch buffer, or in the host copy itself.
            (bounded, at)
        };
        let ran = match kind {
            DRAW | INDEXED => self.prepare(list, kind == INDEXED),
            MESH => self.prepare_for(list, false, true),
            DISPATCH => self.bind(list, p, true),
            _ => false,
        };
        if !ran {
            why("prepare failed");
            return false;
        }

        #[cfg(feature = "diagnostics")]
        let recorded = self.record_before(list, kind == DISPATCH, || {
            format!("indirect kind {kind} max {max} stride {stride} at {arguments:#x}{}", if parts.is_some() { " in parts" } else { "" })
        });
        let work = crate::host::work::begin(list, self.pipeline, None);
        // SAFETY: an open list with everything set; the scratch buffer and
        // host copies are kept alive by the list, and the signature is cached.
        unsafe {
            if let Some((param, dword)) = &parts {
                for part in 0..crate::indirect::SPLIT {
                    list.list.SetComputeRoot32BitConstant(*param, part * crate::indirect::PART, *dword);
                    let at = at + u64::from(part) * crate::indirect::PART_BYTES;
                    list.note_dred_op("exec_ind_part", p.name);
                    list.list.ExecuteIndirect(signature, 1, bounded, at, None, 0);
                }
                list.list.SetComputeRoot32BitConstant(*param, 0, *dword);
                self.sent.forget(true, *param);
            } else {
                list.note_dred_op("exec_ind", p.name);
                list.list.ExecuteIndirect(
                    signature,
                    max,
                    bounded,
                    at,
                    counter_buf.as_ref().map(|(b, _)| &**b),
                    counter_buf.as_ref().map_or(0, |(_, off)| *off),
                )
            }
        };
        crate::host::work::end(list, work);
        #[cfg(feature = "diagnostics")]
        crate::passrec::after(list, recorded);
        #[cfg(feature = "diagnostics")]
        self.note_views(list, kind == DISPATCH, Some(if parts.is_some() { None } else { Some((arguments, len)) }));
        if kind != DISPATCH {
            count_drawn();
        }
        true
    }
}

/// The thread groups that hold `threads` threads in each dimension of a
/// compute pipeline's program: each count divided by the console program's
/// group size, rounded up. The host starts every lane of the last group.
fn groups_of(p: &HostPipeline, threads: [u32; 3]) -> [u32; 3] {
    let Some(stage) = p.stages.first() else { return threads };
    let Some(group) = stage.translated().threads.filter(|g| !g.contains(&0)) else {
        once!(
            pipeline = %p.name,
            "dispatch: counted in threads, of a program without a thread-group size; the counts are dispatched as \
             groups"
        );
        return threads;
    };
    std::array::from_fn(|d| threads[d].div_ceil(group[d]))
}

/// Diagnostics: indirect dispatches of programs with a group base executed
/// as made, by [`crate::indirect::Bound`], and those split, by program.
#[cfg(feature = "diagnostics")]
static BASED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
#[cfg(feature = "diagnostics")]
static SPLIT_BY: std::sync::Mutex<Option<std::collections::HashMap<String, u64>>> = std::sync::Mutex::new(None);

/// Diagnostics: an indirect dispatch of a program with a group base,
/// executed as made by its count's bound (`exempt`), or split (`split`,
/// its pipeline).
#[cfg(feature = "diagnostics")]
fn note_based(exempt: Option<crate::indirect::Bound>, split: Option<&crate::pipeline::host::HostPipeline>) {
    if let Some(b) = exempt {
        BASED[b as usize].fetch_add(1, Ordering::Relaxed);
    }
    if let Some(p) = split {
        let hash = p.stages.first().map_or("?", |s| s.shader.hash.as_str());
        let mut by = SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(Default::default);
        match by.get_mut(hash) {
            Some(n) => *n += 1,
            None => {
                by.insert(hash.to_owned(), 1);
            }
        }
    }
}

/// The split lines (diagnostics): indirect dispatches of programs with a
/// group base, executed as made or in parts, and the check of those
/// executed as made, per frame.
#[cfg(feature = "diagnostics")]
fn split_report(frames: f64) {
    let [cpu, writer, screen, unread] = [0, 1, 2, 3].map(|i| BASED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let mut by: Vec<(String, u64)> =
        SPLIT_BY.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let split = by.iter().map(|(_, n)| *n).sum::<u64>() as f64 / frames;
    let most: Vec<String> = by.iter().take(16).map(|(h, n)| format!("{h} {:.1}", *n as f64 / frames)).collect();
    tracing::debug!(
        "  indirect dispatches of programs that take their first group's number, per frame: {:.1} executed as the \
         title made them ({cpu:.1} bounded by the CPU's caps, {writer:.1} by their writer's groups, {screen:.1} by \
         the screen's tiles, {unread:.1} with no bound read and nothing read that passes the limit); {split:.1} \
         executed in two parts through our clamp pass ({} programs), by program, most first: {}",
        cpu + writer + screen + unread,
        by.len(),
        most.join(", "),
    );
    let asked = &crate::indirect::EXEMPT_ASKED;
    let [over, largest, tag] = [0, 1, 2].map(|i| asked[i].swap(0, Ordering::Relaxed));
    tracing::debug!(
        "  indirect records executed as made that asked more than 65,535 groups in a dimension (must be 0; a \
         program that does belongs in indirect.rs OVER): {:.1} per frame; the most groups in x one asked: \
         {largest}; a program one of them was of: {}",
        over as f64 / frames,
        if over == 0 { "none".to_owned() } else { format!("{tag:08x}") },
    );
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
fn half_twins(
    heap: &crate::descriptor::Heap,
    live: &crate::descriptor::stage::Live,
    table: u64,
    halves: &[u32],
) -> Vec<(u32, View, View)> {
    let mut twins = Vec::new();
    for &dword in halves {
        let k = dword / 8;
        let handle = table + u64::from(k) * 32;
        // (An entry past the heap's end has no record: the list names the null slot.)
        let view = if heap.index(handle).is_none() {
            None
        } else if let Some(r) = crate::descriptor::staged_record(handle)
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            crate::descriptor::view(handle)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
    twins
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`shaders::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
#[inline]
fn in_heap_units(
    list: &HostList,
    host: Option<&crate::descriptor::host::HostHeap>,
    heap_view: Option<(u64, u64)>,
    at: u64,
    len: u32,
    touches: &mut BufferTouchLog,
) -> Option<u32> {
    let units = if let Some((start, end)) = heap_view {
        let span = end - start;
        let off = at.wrapping_sub(start);
        (off < span && u64::from(len) <= span - off && (off & 15) == 0).then_some((off >> 4) as u32)?
    } else {
        host?.heap_view(at, len)?
    };
    let lid = list.id();
    if touches.fed_held_list != lid {
        let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
        touches.record(list, copy, at, u64::from(len), 0);
        touches.fed_held_list = lid;
    }
    Some(units)
}

fn bytes_word_of(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    heap_view: Option<(u64, u64)>,
    r: &crate::descriptor::Record,
    touches: &mut BufferTouchLog,
) -> Option<u32> {
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    Some(shaders::emit::BYTES_IN_HEAP | in_heap_units(list, Some(host), heap_view, at, len, touches)?)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(3 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    #[inline]
    fn entry_index(&self, slot: u32) -> Option<usize> {
        match self.slot_to_entry.get(slot as usize).copied() {
            Some(idx) if idx != u16::MAX => Some(usize::from(idx)),
            Some(_) if self.entries.len() < u16::MAX as usize => None,
            _ => self.entries.iter().position(|&e| (e & crate::tablefill::INDEX) == slot),
        }
    }

    fn kind_at(&self, slot: u32) -> Option<ResourceType> {
        self.entry_index(slot).map(|i| entry_kind(self.entries[i]))
    }

    /// Mark entries whose cached reads expired since the previous bind.
    fn update_counts(&mut self, now: Counts) {
        use crate::tablefill::{self, N};
        if self.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let emptied = (self.counts.buffers, self.counts.textures) != (now.buffers, now.textures);
            let ro_emptied = self.counts.ro_textures != now.ro_textures;
            let opened = self.counts.objects != now.objects;
            if emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            let affected_mask = (u8::from(emptied) << (Lasts::Counts as u8))
                | (u8::from(ro_emptied) << (Lasts::ReadOnly as u8))
                | (u8::from(opened) << (Lasts::Opening as u8));
            let mut newly_owed = false;
            if self.lasts_mask == 0 || (self.lasts_mask & affected_mask) != 0 {
                for e in &mut self.entries {
                    match Lasts::of(*e) {
                        Lasts::Counts if emptied => {
                            *e |= OWED;
                            newly_owed = true;
                        }
                        Lasts::ReadOnly if ro_emptied => {
                            *e |= OWED;
                            newly_owed = true;
                        }
                        Lasts::Opening if opened => {
                            *e |= OWED;
                            newly_owed = true;
                        }
                        _ => {}
                    }
                }
            }
            if newly_owed {
                self.owe();
            }
            self.counts = now;
        }
    }

    /// Sets `owed` and `owing` by the entries that are [`OWED`].
    fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        for &e in &self.entries {
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Whether the entry at slot `k` of the table is owed.
    fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Counts, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Option<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    if kind != ResourceType::Uav && crate::mip_sim::active() {
        match staged {
            Some(taken) => taken.observe_mip(),
            None => crate::texevents::observe_mip(view),
        }
    }
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Some(Steady::Any);
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::buffer_copy(view);
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list, address, len);
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_OWNED;
                drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
                drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
            }
        } else {
            shadow.refresh(list, address, len);
            if !declared {
                steady = Some(Steady::Read);
            }
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_REFRESH;
                drawstat::add(drawstat::REFRESHES, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast
                    && (CAST_DIRTY.get() || cfg!(feature = "diagnostics"))
                    && CAST_USE.with_borrow_mut(|c| {
                        #[cfg(feature = "diagnostics")]
                        CAST_DIRTY.set(true);
                        c.read(*resource)
                    });
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                // Read again in the list, the note stands until a texture
                // of the list is written: but a view placed by the title,
                // an alias's copy, and a depth texture (a draw between may
                // write it) are asked at every use.
                const WRITABLE: u32 = 0x1 | 0x2 | 0x4;
                const DEPTH_STENCIL: u32 = 0x2;
                if alias.is_none() {
                    if copy.flags() & WRITABLE == 0 {
                        steady = Some(Steady::ReadOnlyTexture);
                    } else if placed.is_none() && copy.flags() & DEPTH_STENCIL == 0 {
                        steady = Some(Steady::Texture);
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => list.holds_twin(twin),
                    None => {
                        CAST_DIRTY.set(true);
                        CAST_USE.with_borrow_mut(|c| c.wrote(*resource));
                    }
                }
            }
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    steady
}

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
const TRIANGLE_FAN: u32 = 6;
const RECTANGLES: u32 = 17;
const LINE_LOOP: u32 = 18;
const QUADS: u32 = 19;
const QUAD_STRIP: u32 = 20;

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
struct CastUse {
    written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    both: bool,
}

impl CastUse {
    fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Fixed-function state, straight onto the host list.
pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // SAFETY: an open list7 (inherits ID3D12GraphicsCommandList1) on a device that supports depth bounds.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

fn emit_topology(list: &HostList, topology: u32) {
    let host = match topology {
        RECTANGLES => 4,
        TRIANGLE_FAN | LINE_LOOP | QUADS | QUAD_STRIP => {
            once!(topology, "topology: a console topology is drawn as a triangle list");
            4
        }
        t => t,
    };
    // SAFETY: an open list.
    unsafe {
        list.list
            .IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY(host as i32))
    };
}

fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

#[cfg(test)]
mod fixed_state_tests {
    use super::*;

    #[test]
    fn f32_array_eq_is_bitwise_exact() {
        assert!(f32_array_eq(&[0.0, 1.0, -0.0, 2.5], &[0.0, 1.0, -0.0, 2.5]));
        assert!(!f32_array_eq(&[0.0, 1.0], &[-0.0, 1.0]));
        assert!(f32_array_eq(&[f32::NAN], &[f32::NAN]));
    }

    #[test]
    fn viewports_eq_checks_length_and_all_fields() {
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 3840.0,
            Height: 2160.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        assert!(viewports_eq(&[vp], &[vp]));
        assert!(!viewports_eq(&[vp], &[vp, vp]));
        let mut neg_zero = vp;
        neg_zero.TopLeftX = -0.0;
        assert!(!viewports_eq(&[vp], &[neg_zero]));
        let mut diff_depth = vp;
        diff_depth.MaxDepth = 0.5;
        assert!(!viewports_eq(&[vp], &[diff_depth]));
    }

    #[test]
    fn empty_viewport_and_scissor_updates_are_never_suppressed() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 1920.0,
            Height: 1080.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 1920, bottom: 1080 };

        // Empty cache + empty update must always emit (not suppressed).
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));

        // Non-empty update emits once, then deduplicates.
        assert!(state.cache_viewports(&[vp]));
        assert!(!state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(!state.cache_scissors(&[rect]));

        // Bitwise difference (-0.0 vs +0.0) must emit.
        let mut neg_vp = vp;
        neg_vp.TopLeftX = -0.0;
        assert!(state.cache_viewports(&[neg_vp]));
        assert!(!state.cache_viewports(&[neg_vp]));

        // Explicit empty update after non-empty must emit, clear cache, and let next non-empty emit.
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[]));
        assert!(state.cache_viewports(&[vp]));

        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[]));
        assert!(state.cache_scissors(&[rect]));
    }

    #[test]
    fn pipeline_switch_and_clear_preserve_and_reset_cached_fixed_state() {
        let mut state = State::default();
        let vp = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let rect = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let blend = [1.0, 0.5, 0.25, 1.0];

        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));

        // Pipeline switch keeps fixed-function cache intact for subsequent deduplication.
        state.set_pipeline(0xDEAD_BEEF as crate::object::This);
        assert!(!state.cache_topology(4));
        assert!(!state.cache_viewports(&[vp]));
        assert!(!state.cache_scissors(&[rect]));
        assert!(!state.cache_blend_factor(Some(&blend)));
        assert!(!state.cache_stencil_ref(0x7F));
        assert!(!state.cache_depth_bounds(0.1, 0.9));

        // State::clear() (on list reset) invalidates every fixed-function cache entry.
        state.clear();
        assert!(state.cache_topology(4));
        assert!(state.cache_viewports(&[vp]));
        assert!(state.cache_scissors(&[rect]));
        assert!(state.cache_blend_factor(Some(&blend)));
        assert!(state.cache_stencil_ref(0x7F));
        assert!(state.cache_depth_bounds(0.1, 0.9));
    }

    #[test]
    #[ignore = "benchmark"]
    fn benchmark_fixed_state_cache_and_qi() {
        use std::hint::black_box;
        use std::time::Instant;

        const CALLS: usize = 12_000;
        let mut state = State::default();
        let vp_a = D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: 2560.0,
            Height: 1440.0,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        };
        let vp_b = D3D12_VIEWPORT { Width: 1280.0, Height: 720.0, ..vp_a };
        let rect_a = RECT { left: 0, top: 0, right: 2560, bottom: 1440 };
        let rect_b = RECT { left: 0, top: 0, right: 1280, bottom: 720 };

        let t0 = Instant::now();
        let mut emitted = 0usize;
        for i in 0..CALLS {
            // ~22% unique changes (every ~9th call), ~78% duplicates matching observed frame traffic.
            let changed = i % 9 == 0;
            let vp = if changed && (i / 9) % 2 == 1 { vp_b } else { vp_a };
            let rect = if changed && (i / 9) % 2 == 1 { rect_b } else { rect_a };
            emitted += usize::from(state.cache_topology(if changed && (i / 9) % 2 == 1 { 3 } else { 4 }));
            emitted += usize::from(state.cache_viewports(black_box(&[vp])));
            emitted += usize::from(state.cache_scissors(black_box(&[rect])));
            emitted += usize::from(state.cache_stencil_ref(if changed && (i / 9) % 2 == 1 { 1 } else { 0 }));
            emitted += usize::from(state.cache_depth_bounds(0.0, if changed && (i / 9) % 2 == 1 { 0.5 } else { 1.0 }));
        }
        let us = t0.elapsed().as_secs_f64() * 1_000_000.0;
        println!(
            "fixed_state_cache ({} setter checks across 5 states = {} total): {us:.1} us ({:.2} ns/check), emitted={emitted}",
            CALLS,
            CALLS * 5,
            (us * 1000.0) / (CALLS * 5) as f64
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_word_of_bytes_in_the_heap_view_takes_that_view_and_the_byte_there() {
        use shaders::emit::{CONSTANTS_IN_HEAP, USER_VIEW_AT, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT, heap_view_slot};
        // 16-byte units 5 of the heap view: byte 80 there.
        let in_heap = CONSTANTS_IN_HEAP | 5;
        assert_eq!(slot_word(USER_VIEW_HOST_SLOT, in_heap), heap_view_slot());
        assert_eq!(slot_word(USER_VIEW_AT, in_heap), 80);
        // (the list's word as it is, which the program tells apart itself)
        assert_eq!(slot_word(USER_VIEW_SLOT, in_heap), in_heap);
        // A slot: itself, from its first byte.
        assert_eq!(slot_word(USER_VIEW_HOST_SLOT, 7), bounded(7));
        assert_eq!(slot_word(USER_VIEW_AT, 7), 0);
    }

    #[test]
    fn failed_table_override_preserves_the_bound_entries() {
        let mut state = State::default();
        state.table_slots[0].resize_with(1, SlotTable::default);
        for at in [At::Slot(0), At::Persistent(7)] {
            let placed: Option<Placed> = state.with_built(false, at, |_, built| {
                let byte_view = Entry { word: shaders::emit::BYTES_IN_HEAP | 4, owed: false, lasts: Lasts::List, own: Own::Place };
                let constants = Entry { word: shaders::emit::CONSTANTS_IN_HEAP | 4, ..byte_view };
                built.entries = vec![
                    walked(BYTE_VIEW | (crate::tablefill::SRV << crate::tablefill::CLASS_SHIFT), &byte_view),
                    walked(2 | (crate::tablefill::CBV << crate::tablefill::CLASS_SHIFT), &constants),
                ];
                None
            });
            assert!(placed.is_none());
            let built = state.built_ref(false, at);
            assert_ne!(built.entries[0] & BYTE_VIEW, 0);
            assert_eq!(built.entries[1] & BYTE_VIEW, 0);
            assert_eq!(built.kind_at(0), Some(ResourceType::Srv));
            assert_eq!(built.kind_at(1), None);
            assert_eq!(built.kind_at(2), Some(ResourceType::Cbv));
            assert_eq!(built.kind_at(3), None);
        }
    }

    #[test]
    #[cfg(not(feature = "diagnostics"))]
    #[ignore = "requires D3D12"]
    fn bindless_recording_retains_its_original_heap_membership() {
        use std::sync::Arc;
        let host = crate::host::host().expect("D3D12");
        let list = host.new_list().unwrap();
        let buffer = host.uav_buffer(crate::hostmem::Pool::Bind, 65536).unwrap();
        let a = Arc::new(crate::shadow::Shadow::pieces(buffer.clone(), 0x10000, 65536));
        let b = Arc::new(crate::shadow::Shadow::pieces(buffer, 0x20000, 65536));
        let mut picks = Picks::default();
        let view = |shadow: &Arc<crate::shadow::Shadow>, from| Picked {
            copy: Some((shadow.clone(), from, from + 256)), watch: (from, from + 256), entry: None,
        };
        picks.put(0, view(&a, 0x10000));
        picks.put(1, view(&a, 0x10200));
        list.hold_heap_copies(picks.held.clone());
        picks.take(0);
        assert_eq!(picks.held[&(Arc::as_ptr(&a) as usize)].1, 1);
        picks.take(1);
        picks.put(0, view(&b, 0x20000));
        assert!(!list.hold_copy(&a));
        assert!(list.hold_copy(&b));
        let weak = Arc::downgrade(&a);
        drop(a);
        assert!(weak.upgrade().is_some());
        list.close();
        host.execute(&[&list]);
        list.release();
        assert!(weak.upgrade().is_none());
    }

    /// Valid draws keep the exact products the unchecked code computed:
    /// `rects * 3 * stride` (vertices) and `rects * 6 * stride` (scratch).
    #[test]
    fn rects_scratch_len_keeps_valid_products() {
        for &(rects, stride) in &[
            (0u64, 16u64),
            (1, 16),
            (1, u64::MAX / 6),
            (1_431_655_765, 16),
            (u64::from(u32::MAX) / 3, 2),
            (1_000_000, 1024),
        ] {
            let vertex = rects.checked_mul(3).unwrap().checked_mul(stride).unwrap();
            let scratch = rects.checked_mul(6).unwrap().checked_mul(stride).unwrap();
            assert_eq!(rects_scratch_len(rects, 3, stride), Some(vertex));
            assert_eq!(rects_scratch_len(rects, 6, stride), Some(scratch));
        }
    }

    /// The evidence's inputs: `rects = u32::MAX / 3`, `stride = u32::MAX`.
    /// Pre-fix, `rects * 6 * stride` wrapped to a wrong small u64; the
    /// helper must refuse instead.
    #[test]
    fn rects_scratch_len_refuses_overflow() {
        let rects = u64::from(u32::MAX) / 3;
        let stride = u64::from(u32::MAX);
        assert_eq!(
            rects.checked_mul(6).and_then(|v| v.checked_mul(stride)),
            None,
            "the pre-fix unchecked product must overflow"
        );
        // The pre-fix unchecked `rects * 6 * stride` wraps to this wrong
        // small value: a tiny scratch buffer for a huge draw.
        assert_eq!(rects.wrapping_mul(6).wrapping_mul(stride), 18446744056529682434);
        assert_eq!(rects_scratch_len(rects, 6, stride), None);
        // The vertex product `rects * 3 * stride` does not overflow here
        // (it wraps only past u64::MAX at the scratch factor 6); the
        // helper keeps it exact.
        assert_eq!(
            rects_scratch_len(rects, 3, stride),
            Some(rects.wrapping_mul(3).wrapping_mul(stride))
        );
    }

    /// A scratch product that fits u64 but not u32 (the reviewer's case:
    /// `rects = 699_050`, `stride = 2_048`) must be refused by the u32 cap
    /// before `list.scratch`: `SizeInBytes` is u32, so an unchecked
    /// `scratch_len as u32` would truncate the view.
    #[test]
    fn rects_scratch_len_refuses_u32_narrowing() {
        let rects = 699_050u64;
        let stride = 2_048u64;
        let vertex = rects_scratch_len(rects, 3, stride).unwrap();
        let scratch = rects_scratch_len(rects, 6, stride).unwrap();
        // The vertex span fits u32 (the source limit), so only the scratch
        // cap catches this shape.
        assert!(vertex <= u64::from(u32::MAX));
        assert_eq!(vertex, 4_294_963_200);
        // The scratch product fits u64 but not u32: the pre-cap code would
        // truncate `scratch as u32` in `SizeInBytes`.
        assert!(scratch > u64::from(u32::MAX));
        assert_eq!(scratch, 8_589_926_400);
        assert_ne!(u64::from(scratch as u32), scratch, "the truncation is lossy");
        // The guard's condition refuses this draw.
        assert!(scratch > u64::from(u32::MAX));
    }

    #[test]
    fn forgetting_a_heap_drops_only_that_heaps_picks() {
        let (gone, kept) = (usize::MAX - 1, usize::MAX - 2);
        {
            let mut guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
            let picks = guard.get_or_insert_with(Default::default);
            picks.insert(gone, Picks::default());
            picks.insert(kept, Picks::default());
        }

        forget_heap_at(gone);

        let guard = HEAP_PICKS.lock().unwrap_or_else(|e| e.into_inner());
        let picks = guard.as_ref().expect("the cache is made");
        assert!(!picks.contains_key(&gone), "the destroyed heap's picks must go");
        assert!(picks.contains_key(&kept), "another heap's picks must stay");
        drop(guard);
        forget_heap_at(kept);
    }
}

#[cfg(test)]
mod bind_bench_tests {
    use super::*;
    use std::hint::black_box;
    use std::sync::Arc;
    use std::time::Instant;
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_ROOT_PARAMETER_TYPE_CBV, D3D12_ROOT_PARAMETER_TYPE_SRV,
    };
    use windows_sys::Win32::System::Memory::*;

    #[test]
    #[ignore = "manual release benchmark (requires D3D12)"]
    fn benchmark_draw_bind_hotpaths() {
        let h = crate::host::host().expect("D3D12");
        let list = h.new_list().expect("HostList");

        // 1. PSO switch bookkeeping: 5,600 switches/f across 32 distinct pipelines.
        const DRAWS: usize = 5_600;
        const FRAMES: usize = 100;
        let roots: Vec<ID3D12RootSignature> = (0..32)
            .map(|_| {
                crate::host::root_signature_from_params(
                    &h.device,
                    &[
                        crate::host::root_param_constants(0, 4),
                        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 1),
                        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                    ],
                )
                .expect("root sig")
            })
            .collect();
        let names: Vec<&'static str> = (0..32)
            .map(|i| -> &'static str { Box::leak(format!("pso_{i}").into_boxed_str()) })
            .collect();

        let t0 = Instant::now();
        for _ in 0..FRAMES {
            for d in 0..DRAWS {
                let idx = d & 31;
                list.used_pipeline(names[idx]);
                list.keep(&roots[idx]);
                list.keep(&roots[idx]);
            }
        }
        let pso_bookkeeping_ms = t0.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "1. PSO switch bookkeeping (5600/f, 32 PSOs): {pso_bookkeeping_ms:.3} ms/f ({:.1} ns/draw)",
            pso_bookkeeping_ms * 1e6 / DRAWS as f64
        );

        // 2. Root CBV/SRV refresh + Memo::find (6 views/draw = 33,600/f) on both owned & non-owned shadows.
        const BUF_SIZE: usize = 4 << 20;
        let addr_owned =
            unsafe { VirtualAlloc(std::ptr::null(), BUF_SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        let addr_plain =
            unsafe { VirtualAlloc(std::ptr::null(), BUF_SIZE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert!(crate::regions::take(addr_owned, BUF_SIZE));
        crate::shadow::register(addr_owned, addr_owned as u64, BUF_SIZE as u64);
        crate::shadow::register(addr_plain, addr_plain as u64, BUF_SIZE as u64);
        let s_owned = crate::shadow::find(addr_owned as u64, BUF_SIZE as u64).expect("owned shadow");
        let s_plain = crate::shadow::find(addr_plain as u64, BUF_SIZE as u64).expect("plain shadow");
        assert!(s_owned.owned());
        assert!(!s_plain.owned());

        let mut memo = Memo::default();
        let mut touches = BufferTouchLog::default();
        let t1 = Instant::now();
        let mut acc = 0u64;
        for _ in 0..FRAMES {
            touches.clear();
            for d in 0..DRAWS {
                for v in 0..6u64 {
                    let a = addr_owned as u64 + ((d as u64 & 15) * 4096) + v * 256;
                    let s = memo.find_ref(a, 1, Asker::RootSrv).unwrap();
                    refresh_root_srv(&list, &mut touches, s, a, 256, s.left(a));
                    acc ^= s.gpu(a);
                }
            }
        }
        black_box(acc);
        let root_owned_ms = t1.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "2a. Root SRV owned (33600/f): {root_owned_ms:.3} ms/f ({:.1} ns/view)",
            root_owned_ms * 1e6 / (DRAWS * 6) as f64
        );

        let mut memo2 = Memo::default();
        let mut touches2 = BufferTouchLog::default();
        let t2 = Instant::now();
        let mut acc2 = 0u64;
        for _ in 0..FRAMES {
            touches2.clear();
            for d in 0..DRAWS {
                for v in 0..6u64 {
                    let a = addr_plain as u64 + ((d as u64 & 15) * 4096) + v * 256;
                    let s = memo2.find_ref(a, 1, Asker::RootSrv).unwrap();
                    refresh_root_srv(&list, &mut touches2, s, a, 256, s.left(a));
                    acc2 ^= s.gpu(a);
                }
            }
        }
        black_box(acc2);
        let root_plain_ms = t2.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "2b. Root SRV non-owned (33600/f): {root_plain_ms:.3} ms/f ({:.1} ns/view)",
            root_plain_ms * 1e6 / (DRAWS * 6) as f64
        );

        // 3. Descriptor record reads (16 entries/draw = 89,600/f) + scratch_view_aligned(64, 16) (5,600/f).
        let records = vec![0u32; 8 * 1024];
        let base_handle = records.as_ptr() as u64;
        let t3 = Instant::now();
        let mut rec_acc = 0u32;
        for _ in 0..FRAMES {
            for d in 0..DRAWS {
                for k in 0..16u64 {
                    let h = base_handle + (((d as u64 + k) & 511) * 32);
                    let w = crate::descriptor::read_record::<8>(h);
                    rec_acc ^= w[0];
                }
            }
        }
        black_box(rec_acc);
        let read_rec_ms = t3.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "3a. read_record::<8> (89600/f): {read_rec_ms:.3} ms/f ({:.1} ns/entry)",
            read_rec_ms * 1e6 / (DRAWS * 16) as f64
        );

        let words = [0x1234_5678u32; 16];
        let t4 = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..DRAWS {
                if let Some((_buf, _off, _gpu, to)) = list.scratch_view_aligned(64, 16) {
                    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to.cast::<u32>(), 16) };
                }
            }
        }
        let scratch_ms = t4.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "3b. scratch_view_aligned(64, 16) + copy (5600/f): {scratch_ms:.3} ms/f ({:.1} ns/table)",
            scratch_ms * 1e6 / DRAWS as f64
        );

        // 4. D3D12 COM root setter overhead: SetGraphicsRootSignature + SetGraphicsRoot32BitConstants + SetGraphicsRootShaderResourceView x4 (5,600/f).
        unsafe { list.list.SetGraphicsRootSignature(&roots[0]) };
        let gpu_va = s_owned.gpu(addr_owned as u64);
        let cdata = [1u32, 2, 3, 4];
        let t5 = Instant::now();
        for _ in 0..FRAMES {
            for d in 0..DRAWS {
                unsafe {
                    list.list.SetGraphicsRoot32BitConstants(0, 4, cdata.as_ptr().cast(), 0);
                    list.list.SetGraphicsRootConstantBufferView(1, gpu_va + ((d as u64 & 15) * 256));
                    list.list.SetGraphicsRootShaderResourceView(2, gpu_va + ((d as u64 & 15) * 256));
                }
            }
        }
        let d3d_setters_ms = t5.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "4. D3D12 root setters (3 calls/draw x 5600/f): {d3d_setters_ms:.3} ms/f ({:.1} ns/draw)",
            d3d_setters_ms * 1e6 / DRAWS as f64
        );

        // 5. 4-thread Arc::clone+drop contention on a single shared Shadow (like FED) vs borrow.
        let t6 = Instant::now();
        let mut clone_sum_ns = 0u64;
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for _ in 0..4 {
                let s = Arc::clone(&s_owned);
                hs.push(sc.spawn(move || {
                    let t = Instant::now();
                    let mut x = 0u64;
                    for _ in 0..FRAMES {
                        for d in 0..(DRAWS * 6 / 4) {
                            let c = Arc::clone(&s);
                            x ^= c.gpu(addr_owned as u64 + ((d as u64 & 15) * 256));
                            drop(c);
                        }
                    }
                    black_box(x);
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in hs {
                clone_sum_ns += h.join().unwrap();
            }
        });
        let clone_wall_ms = t6.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let clone_sum_ms = clone_sum_ns as f64 / 1e6 / FRAMES as f64;

        let t7 = Instant::now();
        let mut borrow_sum_ns = 0u64;
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for _ in 0..4 {
                let s = &s_owned;
                hs.push(sc.spawn(move || {
                    let t = Instant::now();
                    let mut x = 0u64;
                    for _ in 0..FRAMES {
                        for d in 0..(DRAWS * 6 / 4) {
                            x ^= s.gpu(addr_owned as u64 + ((d as u64 & 15) * 256));
                        }
                    }
                    black_box(x);
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in hs {
                borrow_sum_ns += h.join().unwrap();
            }
        });
        let borrow_wall_ms = t7.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let borrow_sum_ms = borrow_sum_ns as f64 / 1e6 / FRAMES as f64;
        println!(
            "5. 4T shared Shadow (33600/f): Arc::clone+drop wall={clone_wall_ms:.3} ms/f sum={clone_sum_ms:.3} ms/f vs borrow wall={borrow_wall_ms:.3} ms/f sum={borrow_sum_ms:.3} ms/f ({:.1}x)",
            clone_sum_ms / borrow_sum_ms.max(1e-6)
        );

        // 6. list_views lookup (32,000/f): FastMap vs 2-item linear-scan Vec.
        let mut lv_map: crate::host::FastMap<(usize, usize), u32> = Default::default();
        lv_map.insert((0x1000, 0), 1);
        lv_map.insert((0x1000, 0x2000), 2);
        let lv_vec: Vec<((usize, usize), u32)> = vec![((0x1000, 0), 1), ((0x1000, 0x2000), 2)];
        let t_lvm = Instant::now();
        let mut lv_acc = 0u32;
        for _ in 0..FRAMES {
            for i in 0..32_000usize {
                let k = (0x1000, if i & 1 == 0 { 0x2000 } else { 0 });
                lv_acc ^= lv_map.get(black_box(&k)).copied().unwrap_or(0);
            }
        }
        let lv_map_ms = t_lvm.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let t_lvv = Instant::now();
        for _ in 0..FRAMES {
            for i in 0..32_000usize {
                let k = (0x1000, if i & 1 == 0 { 0x2000 } else { 0 });
                lv_acc ^= lv_vec.iter().find(|&&(ek, _)| ek == black_box(k)).map_or(0, |&(_, v)| v);
            }
        }
        black_box(lv_acc);
        let lv_vec_ms = t_lvv.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "6. list_views lookup (32000/f): FastMap={lv_map_ms:.3} ms/f vs Vec={lv_vec_ms:.3} ms/f ({:.2}x)",
            lv_map_ms / lv_vec_ms.max(1e-6)
        );

        // 7. built.owe() (16,000 tables/f x 16 entries): always calling owe() vs skipping when !any_owed.
        let mut built = Built {
            entries: (0..16u32).collect(),
            words: vec![0; 16],
            ..Built::default()
        };
        let t_owe = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..16_000 {
                built.owe();
                black_box(built.owed);
            }
        }
        let owe_ms = t_owe.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let t_no_owe = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..16_000 {
                built.owed = 0;
                built.owing.clear();
                black_box(built.owed);
            }
        }
        let no_owe_ms = t_no_owe.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "7. built.owe() (16000 tables x 16 entries/f): always={owe_ms:.3} ms/f vs skip_when_none={no_owe_ms:.3} ms/f ({:.1}x)",
            owe_ms / no_owe_ms.max(1e-6)
        );

        // 8. 4-thread stage::SHARED read contention (64,000/f on 8 hot keys): Mutex vs RwLock.
        let mutex_shard = std::sync::Mutex::new({
            let mut m: crate::host::FastMap<u64, u32> = Default::default();
            for k in 0..64u64 { m.insert(k, k as u32); }
            m
        });
        let rw_shard = std::sync::RwLock::new({
            let mut m: crate::host::FastMap<u64, u32> = Default::default();
            for k in 0..64u64 { m.insert(k, k as u32); }
            m
        });
        let t_sm = Instant::now();
        let mut sm_sum_ns = 0u64;
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for tid in 0..4u64 {
                let shard = &mutex_shard;
                hs.push(sc.spawn(move || {
                    let t = Instant::now();
                    let mut x = 0u32;
                    for _ in 0..FRAMES {
                        for i in 0..16_000u64 {
                            let g = shard.lock().unwrap();
                            x ^= g.get(&((i + tid) & 63)).copied().unwrap_or(0);
                        }
                    }
                    black_box(x);
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in hs { sm_sum_ns += h.join().unwrap(); }
        });
        let sm_wall = t_sm.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let sm_sum = sm_sum_ns as f64 / 1e6 / FRAMES as f64;

        let t_sr = Instant::now();
        let mut sr_sum_ns = 0u64;
        std::thread::scope(|sc| {
            let mut hs = Vec::new();
            for tid in 0..4u64 {
                let shard = &rw_shard;
                hs.push(sc.spawn(move || {
                    let t = Instant::now();
                    let mut x = 0u32;
                    for _ in 0..FRAMES {
                        for i in 0..16_000u64 {
                            let g = shard.read().unwrap();
                            x ^= g.get(&((i + tid) & 63)).copied().unwrap_or(0);
                        }
                    }
                    black_box(x);
                    t.elapsed().as_nanos() as u64
                }));
            }
            for h in hs { sr_sum_ns += h.join().unwrap(); }
        });
        let sr_wall = t_sr.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let sr_sum = sr_sum_ns as f64 / 1e6 / FRAMES as f64;
        println!(
            "8. 4T stage::SHARED reads (64000/f, 1 hot shard): Mutex wall={sm_wall:.3} sum={sm_sum:.3} ms/f vs RwLock wall={sr_wall:.3} sum={sr_sum:.3} ms/f ({:.2}x)",
            sm_sum / sr_sum.max(1e-6)
        );

        // 9. CreateShaderResourceView (host.raw_at-equivalent) cost for 10,000 views/f.
        let desc_heap: ID3D12DescriptorHeap = unsafe {
            h.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: 64,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .expect("heap")
        };
        let cpu_base = unsafe { desc_heap.GetCPUDescriptorHandleForHeapStart() };
        let inc = unsafe { h.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        let srv_desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV {
                    FirstElement: 0,
                    NumElements: 64,
                    StructureByteStride: 0,
                    Flags: D3D12_BUFFER_SRV_FLAG_RAW,
                },
            },
        };
        let t_srv = Instant::now();
        for _ in 0..FRAMES {
            for i in 0..10_000usize {
                let dst = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu_base.ptr + (i & 63) * inc };
                unsafe {
                    h.device.CreateShaderResourceView(&s_owned.buffer, Some(&srv_desc), dst);
                }
            }
        }
        let srv_ms = t_srv.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "9. D3D12 CreateShaderResourceView (10000/f): {srv_ms:.3} ms/f ({:.1} ns/view)",
            srv_ms * 1e6 / 10_000.0
        );

        // 10. Standing table update_counts + owe() across 10,000 standing tables/f with 100 RT switches:
        // Lasts::Counts (old: re-owed on every texture_writes bump) vs Lasts::ReadOnly (new: survives).
        let mut old_tbl = Built {
            entries: (0..8u32).map(|k| k | (Lasts::Counts as u32) << LASTS_SHIFT).collect(),
            words: vec![0; 8],
            ..Built::default()
        };
        let mut new_tbl = Built {
            entries: (0..8u32).map(|k| k | (Lasts::ReadOnly as u32) << LASTS_SHIFT).collect(),
            words: vec![0; 8],
            ..Built::default()
        };
        let t_old_ro = Instant::now();
        let mut old_reowed = 0u64;
        for f in 0..FRAMES as u64 {
            for i in 0..10_000u64 {
                old_tbl.update_counts(Counts { textures: f * 100 + (i / 100), ..Counts::default() });
                old_reowed += u64::from(old_tbl.owed);
                // Clear owed bits as if read_entry completed them.
                for e in &mut old_tbl.entries { *e &= !OWED; }
                old_tbl.owed = 0;
            }
        }
        let old_ro_ms = t_old_ro.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let t_new_ro = Instant::now();
        let mut new_reowed = 0u64;
        for f in 0..FRAMES as u64 {
            for i in 0..10_000u64 {
                new_tbl.update_counts(Counts { textures: f * 100 + (i / 100), ..Counts::default() });
                new_reowed += u64::from(new_tbl.owed);
            }
        }
        let new_ro_ms = t_new_ro.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!(
            "10. Standing table RT-switch invalidation (10000/f, 8 tex/tbl): old={old_ro_ms:.3} ms/f (reowed={}/f) vs ReadOnly={new_ro_ms:.3} ms/f (reowed={}/f) ({:.1}x)",
            old_reowed / FRAMES as u64,
            new_reowed / FRAMES as u64,
            old_ro_ms / new_ro_ms.max(1e-6)
        );

        // 11. GPU copy_queue + direct.Wait(copy_fence) vs inline direct_queue (18 batches/f, 1.4 MB each = 25.2 MB/f).
        {
            use windows::Win32::Foundation::CloseHandle;
            use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
            use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};

            const BATCHES: usize = 18;
            const BATCH_BYTES: usize = 1400 * 1024;
            const TOTAL_BYTES: usize = BATCHES * BATCH_BYTES;
            const GPU_FRAMES: usize = 30;

            let make_buf = |ty: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
                let heap = D3D12_HEAP_PROPERTIES { Type: ty, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: TOTAL_BYTES as u64,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    Flags: D3D12_RESOURCE_FLAG_NONE,
                    ..Default::default()
                };
                let mut b: Option<ID3D12Resource> = None;
                unsafe {
                    h.device
                        .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut b)
                        .expect("buf");
                }
                b.unwrap()
            };
            let up = make_buf(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let dst = make_buf(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);

            unsafe {
                let direct_q: ID3D12CommandQueue = h.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
                }).unwrap();
                let copy_q: ID3D12CommandQueue = h.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
                }).unwrap();
                let d_allocs: Vec<ID3D12CommandAllocator> = (0..BATCHES)
                    .map(|_| h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap())
                    .collect();
                let c_allocs: Vec<ID3D12CommandAllocator> = (0..BATCHES)
                    .map(|_| h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY).unwrap())
                    .collect();
                let d_lists: Vec<ID3D12GraphicsCommandList> = d_allocs.iter()
                    .map(|a| {
                        let l: ID3D12GraphicsCommandList = h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a, None).unwrap();
                        l.Close().unwrap();
                        l
                    })
                    .collect();
                let c_lists: Vec<ID3D12GraphicsCommandList> = c_allocs.iter()
                    .map(|a| {
                        let l: ID3D12GraphicsCommandList = h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, a, None).unwrap();
                        l.Close().unwrap();
                        l
                    })
                    .collect();
                let d_fence: ID3D12Fence = h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let c_fence: ID3D12Fence = h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
                let ev = CreateEventW(None, false, false, None).unwrap();
                let mut df = 0u64;
                let mut cf = 0u64;

                // Path 1: copy_queue + direct_q.Wait(copy_fence) x 18/frame
                let t_cq = Instant::now();
                let mut cq_cpu_ns = 0u64;
                for _ in 0..GPU_FRAMES {
                    let t_sub = Instant::now();
                    for b in 0..BATCHES {
                        let off = (b * BATCH_BYTES) as u64;
                        c_allocs[b].Reset().unwrap();
                        c_lists[b].Reset(&c_allocs[b], None).unwrap();
                        c_lists[b].CopyBufferRegion(&dst, off, &up, off, BATCH_BYTES as u64);
                        c_lists[b].Close().unwrap();
                        let cl: ID3D12CommandList = c_lists[b].cast().unwrap();
                        copy_q.ExecuteCommandLists(&[Some(cl)]);
                        cf += 1;
                        copy_q.Signal(&c_fence, cf).unwrap();
                        direct_q.Wait(&c_fence, cf).unwrap();

                        d_allocs[b].Reset().unwrap();
                        d_lists[b].Reset(&d_allocs[b], None).unwrap();
                        d_lists[b].Close().unwrap();
                        let dl: ID3D12CommandList = d_lists[b].cast().unwrap();
                        direct_q.ExecuteCommandLists(&[Some(dl)]);
                    }
                    df += 1;
                    direct_q.Signal(&d_fence, df).unwrap();
                    cq_cpu_ns += t_sub.elapsed().as_nanos() as u64;
                    if d_fence.GetCompletedValue() < df {
                        d_fence.SetEventOnCompletion(df, ev).unwrap();
                        WaitForSingleObject(ev, INFINITE);
                    }
                }
                let cq_wall_ms = t_cq.elapsed().as_secs_f64() * 1000.0 / GPU_FRAMES as f64;
                let cq_cpu_ms = cq_cpu_ns as f64 / 1e6 / GPU_FRAMES as f64;

                // Path 2: inline direct_queue (no copy_queue, no Wait) x 18/frame
                let t_dq = Instant::now();
                let mut dq_cpu_ns = 0u64;
                for _ in 0..GPU_FRAMES {
                    let t_sub = Instant::now();
                    for b in 0..BATCHES {
                        let off = (b * BATCH_BYTES) as u64;
                        d_allocs[b].Reset().unwrap();
                        d_lists[b].Reset(&d_allocs[b], None).unwrap();
                        d_lists[b].CopyBufferRegion(&dst, off, &up, off, BATCH_BYTES as u64);
                        d_lists[b].Close().unwrap();
                        let dl: ID3D12CommandList = d_lists[b].cast().unwrap();
                        direct_q.ExecuteCommandLists(&[Some(dl)]);
                    }
                    df += 1;
                    direct_q.Signal(&d_fence, df).unwrap();
                    dq_cpu_ns += t_sub.elapsed().as_nanos() as u64;
                    if d_fence.GetCompletedValue() < df {
                        d_fence.SetEventOnCompletion(df, ev).unwrap();
                        WaitForSingleObject(ev, INFINITE);
                    }
                }
                let dq_wall_ms = t_dq.elapsed().as_secs_f64() * 1000.0 / GPU_FRAMES as f64;
                let dq_cpu_ms = dq_cpu_ns as f64 / 1e6 / GPU_FRAMES as f64;
                let _ = CloseHandle(ev);
                println!(
                    "11. 18x1.4MB uploads/f (GPU+CPU): copy_q+Wait wall={cq_wall_ms:.3} ms (cpu={cq_cpu_ms:.3} ms) vs inline direct_q wall={dq_wall_ms:.3} ms (cpu={dq_cpu_ms:.3} ms) ({:.2}x wall, {:.2}x cpu)",
                    cq_wall_ms / dq_wall_ms.max(1e-6),
                    cq_cpu_ms / dq_cpu_ms.max(1e-6)
                );
            }
        }

        crate::shadow::unregister(addr_owned, addr_owned as u64);
        crate::shadow::unregister(addr_plain, addr_plain as u64);
        let _ = crate::regions::untake(addr_owned);
        unsafe {
            let _ = VirtualFree(addr_owned as *mut _, 0, MEM_RELEASE);
            let _ = VirtualFree(addr_plain as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    #[ignore]
    fn benchmark_draw_bind_components() {
        use std::hint::black_box;
        use std::time::Instant;

        let Some(h) = crate::host::host() else {
            println!("no host");
            return;
        };
        let list = h.new_list().expect("new_list");

        const FRAMES: usize = 50;

        // A. HostList::scratch_view_aligned (8000 tables/f, 64 bytes each) vs 4KB local bump slab
        let t_lock = Instant::now();
        let mut sum_a = 0u64;
        for _ in 0..FRAMES {
            for _ in 0..8000 {
                if let Some((buf, off, _, ptr)) = list.scratch_view_aligned(64, 16) {
                    sum_a = sum_a.wrapping_add(buf.as_raw() as u64 ^ off ^ ptr as u64);
                }
            }
        }
        let lock_ms = t_lock.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let t_slab = Instant::now();
        let mut sum_b = 0u64;
        for _ in 0..FRAMES {
            let mut slab_chunk = 0usize;
            let mut slab_off = 0u64;
            let mut slab_ptr: *mut u8 = std::ptr::null_mut();
            let mut slab_left = 0u64;
            for _ in 0..8000 {
                let need = 64u64;
                if slab_left < need {
                    if let Some((buf, off, _, ptr)) = list.scratch_view_aligned(4096, 16) {
                        slab_chunk = buf.as_raw() as usize;
                        slab_off = off;
                        slab_ptr = ptr;
                        slab_left = 4096;
                    }
                }
                sum_b = sum_b.wrapping_add(slab_chunk as u64 ^ slab_off ^ slab_ptr as u64);
                slab_off += need;
                slab_ptr = unsafe { slab_ptr.add(need as usize) };
                slab_left -= need;
            }
        }
        let slab_ms = t_slab.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        black_box((sum_a, sum_b));
        println!("A. scratch_view_aligned (8000/f): mutex={lock_ms:.3} ms/f vs 4KB slab={slab_ms:.3} ms/f ({:.1}x)", lock_ms / slab_ms.max(1e-6));

        // B. HostList::keep (2x) + used_pipeline (1x) per PSO switch (3500/f, 40 distinct PSOs) vs State seen_pso cache
        let dummy_names: Vec<&'static str> = (0..40)
            .map(|i| -> &'static str { Box::leak(format!("pso_{i}").into_boxed_str()) })
            .collect();
        let t_pso_old = Instant::now();
        for _ in 0..FRAMES {
            for i in 0..3500 {
                let name = dummy_names[i % 40];
                list.used_pipeline(name);
                list.keep(&list.list);
                list.keep(&list.list);
            }
        }
        let pso_old_ms = t_pso_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

        let t_pso_new = Instant::now();
        for _ in 0..FRAMES {
            let mut seen_psos: Vec<usize> = Vec::with_capacity(64);
            for i in 0..3500 {
                let key = (i % 40) + 1;
                if !seen_psos.contains(&key) {
                    seen_psos.push(key);
                    let name = dummy_names[i % 40];
                    list.used_pipeline(name);
                    list.keep(&list.list);
                    list.keep(&list.list);
                }
            }
            black_box(&seen_psos);
        }
        let pso_new_ms = t_pso_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!("B. PSO keep+used_pipeline (3500/f, 40 unique): 3xMutex={pso_old_ms:.3} ms/f vs seen_pso={pso_new_ms:.3} ms/f ({:.1}x)", pso_old_ms / pso_new_ms.max(1e-6));

        // C. 4-thread descriptor::read_record::<8> (seqlock + Acquire fence + writer contention) vs plain 32B load (63,000/f)
        {
            use std::sync::Arc;
            use std::sync::atomic::{AtomicBool, Ordering};
            let buf: Arc<Vec<[u32; 8]>> = Arc::new((0..4096u32).map(|i| [i, i + 1, 0, 0, 0, 0, 0, 0]).collect());
            let base = buf.as_ptr() as u64;
            let stop = Arc::new(AtomicBool::new(false));
            // Simulate another recording thread calling descriptor::writing() while readers read transient tables
            let stop_w = stop.clone();
            let writer = std::thread::spawn(move || {
                let mut idx = 0u64;
                while !stop_w.load(Ordering::Relaxed) {
                    let h = base + (idx & 4095) * 32;
                    let _g = crate::descriptor::writing(h);
                    idx = idx.wrapping_add(1);
                }
            });

            let per_thread = 63_000 / 4;
            let t_seq = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4u64 {
                    s.spawn(move || {
                        let mut acc = 0u32;
                        for _ in 0..FRAMES {
                            for i in 0..per_thread as u64 {
                                let h = base + ((i + tid * 997) & 4095) * 32;
                                let w = crate::descriptor::read_record::<8>(h);
                                acc = acc.wrapping_add(w[0]);
                            }
                        }
                        black_box(acc);
                    });
                }
            });
            let seq_ms = t_seq.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

            let t_plain = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4u64 {
                    s.spawn(move || {
                        let mut acc = 0u32;
                        for _ in 0..FRAMES {
                            for i in 0..per_thread as u64 {
                                let h = base + ((i + tid * 997) & 4095) * 32;
                                let w = unsafe { (h as *const [u32; 8]).read_unaligned() };
                                acc = acc.wrapping_add(w[0]);
                            }
                        }
                        black_box(acc);
                    });
                }
            });
            let plain_ms = t_plain.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            stop.store(true, Ordering::Relaxed);
            let _ = writer.join();
            println!(
                "C. 4T read_record::<8> (63000/f, with writer): seqlock={seq_ms:.3} ms/f (4T sum={:.3} ms) vs plain={plain_ms:.3} ms/f (4T sum={:.3} ms) ({:.1}x)",
                seq_ms * 4.0,
                plain_ms * 4.0,
                seq_ms / plain_ms.max(1e-6)
            );
        }

        // D. Exact-key Memo (64 slots + SeqCst per lookup) vs flat 16-entry span MRU (25,000 root views/f across 16 buffers, varying offsets)
        {
            const LOOKUPS: usize = 25_000;
            let spans: Vec<(u64, u64, u64)> = (0..16u64).map(|i| (0x1_0000_0000 + i * 0x10_0000, 0x10_0000, 0x2_0000_0000 + i * 0x10_0000)).collect();
            let queries: Vec<u64> = (0..LOOKUPS)
                .map(|i| {
                    let (start, _, _) = spans[i & 15];
                    start + ((i as u64 * 256) & 0x3_FFFF)
                })
                .collect();

            // Simulate current exact-key Memo miss pattern (varying offsets miss exact key!)
            let t_old = Instant::now();
            let mut acc_old = 0u64;
            let mut slots = [(0u64, 0u64); 64];
            for _ in 0..FRAMES {
                for &addr in &queries {
                    let _seq = crate::descriptor::stage::seq();
                    let h = (addr.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize;
                    let gpu = if slots[h].0 == addr {
                        slots[h].1
                    } else {
                        // Miss -> fallback span search + overwrite slot
                        let s = spans.iter().find(|&&(st, len, _)| addr >= st && addr - st < len).unwrap();
                        let g = s.2 + (addr - s.0);
                        slots[h] = (addr, g);
                        g
                    };
                    acc_old = acc_old.wrapping_add(gpu);
                }
            }
            let old_ms = t_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

            // Flat 16-entry span cache (hoisted seq once per bind)
            let t_new = Instant::now();
            let mut acc_new = 0u64;
            let mut cache: [(u64, u64, u64); 16] = [(0, 0, 0); 16];
            for (i, &sp) in spans.iter().enumerate() {
                cache[i] = sp;
            }
            for _ in 0..FRAMES {
                for chunk in queries.chunks(5) {
                    let _seq = crate::descriptor::stage::seq();
                    for &addr in chunk {
                        let mut gpu = 0u64;
                        for &(st, len, gbase) in &cache {
                            if addr >= st && addr - st < len {
                                gpu = gbase + (addr - st);
                                break;
                            }
                        }
                        acc_new = acc_new.wrapping_add(gpu);
                    }
                }
            }
            let new_ms = t_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            black_box((acc_old, acc_new));
            println!(
                "D. Root Memo (25000/f, varying offsets in 16 bufs): exact_hash+SeqCst={old_ms:.3} ms/f vs flat_span_16={new_ms:.3} ms/f ({:.1}x)",
                old_ms / new_ms.max(1e-6)
            );
        }

        // E. Persistent table lookup: FastMap (2 lookups/bind) vs flat Vec (10,000/f)
        {
            let mut map: crate::host::FastMap<u32, u64> = crate::host::FastMap::default();
            let mut vec: Vec<Option<u64>> = vec![None; 64];
            for i in 0..48u32 {
                map.insert(i, u64::from(i) * 7);
                vec[i as usize] = Some(u64::from(i) * 7);
            }
            let t_map = Instant::now();
            let mut acc_m = 0u64;
            for _ in 0..FRAMES {
                for i in 0..10_000u32 {
                    let k = i % 48;
                    let v = map.get_mut(&k).unwrap();
                    *v = v.wrapping_add(1);
                    let v2 = map.get_mut(&k).unwrap();
                    acc_m = acc_m.wrapping_add(*v2);
                }
            }
            let map_ms = t_map.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

            let t_vec = Instant::now();
            let mut acc_v = 0u64;
            for _ in 0..FRAMES {
                for i in 0..10_000usize {
                    let k = i % 48;
                    let v = vec[k].as_mut().unwrap();
                    *v = v.wrapping_add(1);
                    acc_v = acc_v.wrapping_add(*v);
                }
            }
            let vec_ms = t_vec.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            black_box((acc_m, acc_v));
            println!(
                "E. Persistent table lookup (10000/f): FastMap_2x={map_ms:.3} ms/f vs flat_Vec={vec_ms:.3} ms/f ({:.1}x)",
                map_ms / vec_ms.max(1e-6)
            );
        }

        // F. 4T sampler mirror (30,000/f across 16 static sampler slots): made_locks Mutex vs lock-free ensure_sampler
        {
            use std::sync::atomic::{AtomicU64, Ordering};
            use std::sync::{Arc, Mutex};
            const SAMPLERS: usize = 30_000;
            let per_t = SAMPLERS / 4;
            let locks: Arc<Vec<Mutex<u64>>> = Arc::new((0..16).map(|i| Mutex::new(i as u64 + 1)).collect());
            let atomics: Arc<Vec<AtomicU64>> = Arc::new((0..16).map(|i| AtomicU64::new(i as u64 + 1)).collect());

            let t_mtx = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4usize {
                    let locks = locks.clone();
                    s.spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..FRAMES {
                            for i in 0..per_t {
                                let idx = (i + tid) & 15;
                                let g = locks[idx].lock().unwrap();
                                acc = acc.wrapping_add(*g);
                            }
                        }
                        black_box(acc);
                    });
                }
            });
            let mtx_ms = t_mtx.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;

            let t_lf = Instant::now();
            std::thread::scope(|s| {
                for tid in 0..4usize {
                    let atomics = atomics.clone();
                    s.spawn(move || {
                        let mut acc = 0u64;
                        for _ in 0..FRAMES {
                            for i in 0..per_t {
                                let idx = (i + tid) & 15;
                                let v = atomics[idx].load(Ordering::Acquire);
                                acc = acc.wrapping_add(v);
                            }
                        }
                        black_box(acc);
                    });
                }
            });
            let lf_ms = t_lf.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
            println!(
                "F. 4T sampler bind (30000/f, 16 slots): made_locks_Mutex={mtx_ms:.3} ms/f (4T sum={:.3} ms) vs lockfree_Acquire={lf_ms:.3} ms/f (4T sum={:.3} ms) ({:.1}x)",
                mtx_ms * 4.0,
                lf_ms * 4.0,
                mtx_ms / lf_ms.max(1e-6)
            );
        }

        // C. bytes_word_of / table_constants FED hold_copy (32000/f) vs State cached fed_held_list
        let Some(fed) = crate::heapfeed::copy_holding(0, 0).or_else(|| {
            // Test with a plain hold_copy on any shadow if FED isn't initialized in unit test
            None
        }) else {
            println!("C. (FED not initialized in unit test; testing hold_copy directly via D)");
            return;
        };
        let t_fed_old = Instant::now();
        for _ in 0..FRAMES {
            for _ in 0..32_000 {
                black_box(list.hold_copy(fed));
            }
        }
        let fed_old_ms = t_fed_old.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        let t_fed_new = Instant::now();
        let lid = list.id();
        for _ in 0..FRAMES {
            let mut fed_list = 0u64;
            for _ in 0..32_000 {
                if fed_list != lid {
                    black_box(list.hold_copy(fed));
                    fed_list = lid;
                }
            }
        }
        let fed_new_ms = t_fed_new.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
        println!("C. FED hold_copy (32000/f): old={fed_old_ms:.3} ms/f vs cached={fed_new_ms:.3} ms/f ({:.1}x)", fed_old_ms / fed_new_ms.max(1e-6));
    }
}

#[cfg(test)]
mod buffer_touch_tests {
    use super::BufferTouchLog;

    #[test]
    fn dedup_key_collapses_only_held_reads_and_preserves_uav_and_mirrored_ranges() {
        // GPU-owned / fed-heap (`only_held == true`) reads (`kind == 0` or `1`)
        // collapse to `(ptr, 0, 0, 0)` across all offsets so 3,600 draws in the
        // same buffer produce 1 touch.
        let ptr = 0x1234_5600usize;
        let k0 = BufferTouchLog::dedup_key(ptr, true, 0x1000, 64, 0);
        let k1 = BufferTouchLog::dedup_key(ptr, true, 0x2000, 128, 1);
        assert_eq!(k0, (ptr, 0, 0, 0));
        assert_eq!(k0, k1);

        // UAV writes (`kind == 2`) keep their exact `(address, len)` range even
        // on `only_held` buffers so every written range is declared.
        let u0 = BufferTouchLog::dedup_key(ptr, true, 0x1000, 64, 2);
        let u1 = BufferTouchLog::dedup_key(ptr, true, 0x2000, 64, 2);
        assert_ne!(u0, k0);
        assert_ne!(u0, u1);

        // CPU-mirrored (`only_held == false`) buffers keep distinct ranges and
        // distinct kinds (`refresh` vs `refresh_exact`).
        let m0 = BufferTouchLog::dedup_key(ptr, false, 0x1000, 64, 0);
        let m1 = BufferTouchLog::dedup_key(ptr, false, 0x1000, 64, 1);
        let m2 = BufferTouchLog::dedup_key(ptr, false, 0x2000, 64, 0);
        assert_ne!(m0, m1);
        assert_ne!(m0, m2);
        assert_eq!(m0, BufferTouchLog::dedup_key(ptr, false, 0x1000, 64, 0));

        // Direct-mapped slot index stays within the 16-entry inline table.
        for key in [k0, u0, u1, m0, m1, m2] {
            assert!(BufferTouchLog::slot(key) < 16);
        }
    }

    #[test]
    fn built_slot_to_entry_and_find_placed_match_linear_scans() {
        use super::{At, Built, Placed, Source, listed_word};

        let mut built = Built::default();
        let count = 96usize;
        built.words = vec![0; count];
        built.slot_to_entry = vec![u16::MAX; count];
        for (i, &(slot, class)) in [(0u32, 0u32), (3, 1), (17, 2), (42, 0), (63, 1), (95, 2)].iter().enumerate() {
            built.entries.push(slot | (class << crate::tablefill::CLASS_SHIFT));
            built.slot_to_entry[slot as usize] = i as u16;
        }
        for slot in 0..100u32 {
            assert_eq!(built.entry_index(slot), built.entries.iter().position(|&e| (e & crate::tablefill::INDEX) == slot));
        }
        built.slot_to_entry.clear();
        for slot in 0..100u32 {
            assert_eq!(built.entry_index(slot), built.entries.iter().position(|&e| (e & crate::tablefill::INDEX) == slot));
        }

        let starts = [
            Placed { slot: 1, source: Source::Own(2), len: 3, chunk: 0, offset: 8 },
            Placed { slot: 4, source: Source::Table(At::Slot(4)), len: 2, chunk: 0, offset: 16 },
            Placed { slot: 19, source: Source::Own(0), len: 2, chunk: 0, offset: 32 },
        ];
        let mut start_by_slot = [u8::MAX; 64];
        for (idx, p) in starts.iter().enumerate() { start_by_slot[usize::from(p.slot)] = idx as u8; }
        let (words, standing) = ([7, 8, 10, 11, 12, 9], [20, 21]);
        for slot in 0..64u8 {
            for k in 0..4usize {
                let got = listed_word(&starts, &start_by_slot, &words, |_| &standing[..], slot, k);
                let want = starts.iter().find(|p| p.slot == slot).and_then(|p| match p.source {
                    Source::Table(_) => standing.get(k).copied(),
                    Source::Own(s) => words.get(s + k).copied().filter(|_| k < p.len),
                });
                assert_eq!(got, want, "slot={slot} k={k}");
            }
        }
    }

    #[test]
    #[ignore = "benchmark: run in --release with -- --ignored --nocapture"]
    fn bench_bind_hot_lookups() {
        use std::hint::black_box;
        use std::time::Instant;
        use super::{At, Built, Placed, Source, find_placed};

        // 1. Built::entry_index (O(1) slot_to_entry) vs linear built.entries.iter().position()
        let mut built = Built::default();
        const SLOTS: usize = 128;
        built.words = vec![0; SLOTS];
        built.slot_to_entry = vec![u16::MAX; SLOTS];
        for i in 0..64u32 {
            let slot = i * 2;
            built.entries.push(slot);
            built.slot_to_entry[slot as usize] = i as u16;
        }
        const ITERS: usize = 100_000;
        let t0 = Instant::now();
        let mut acc_lin = 0usize;
        for _ in 0..ITERS {
            for k in (0..SLOTS as u32).step_by(2) {
                if let Some(i) = built.entries.iter().position(|&e| (e & crate::tablefill::INDEX) == k) {
                    acc_lin = acc_lin.wrapping_add(i);
                }
            }
        }
        let lin_d = t0.elapsed();

        let t1 = Instant::now();
        let mut acc_o1 = 0usize;
        for _ in 0..ITERS {
            for k in (0..SLOTS as u32).step_by(2) {
                if let Some(i) = built.entry_index(k) {
                    acc_o1 = acc_o1.wrapping_add(i);
                }
            }
        }
        let o1_d = t1.elapsed();
        assert_eq!(black_box(acc_lin), black_box(acc_o1));
        eprintln!(
            "Built owed entry lookup (64 entries x {ITERS}): linear={:.2}ms vs slot_to_entry={:.2}ms ({:.2}x)",
            lin_d.as_secs_f64() * 1e3,
            o1_d.as_secs_f64() * 1e3,
            lin_d.as_secs_f64() / o1_d.as_secs_f64(),
        );

        // 2. find_placed (start_by_slot O(1)) vs starts.iter().find() across 24 user_data dwords/draw.
        let starts = [
            Placed { slot: 2, source: Source::Table(At::Slot(2)), len: 16, chunk: 1, offset: 0 },
            Placed { slot: 5, source: Source::Table(At::Slot(5)), len: 32, chunk: 1, offset: 64 },
            Placed { slot: 9, source: Source::Own(0), len: 8, chunk: 1, offset: 192 },
            Placed { slot: 14, source: Source::Table(At::Slot(14)), len: 16, chunk: 1, offset: 224 },
            Placed { slot: 21, source: Source::Table(At::Slot(21)), len: 16, chunk: 1, offset: 288 },
            Placed { slot: 27, source: Source::Own(8), len: 16, chunk: 1, offset: 352 },
        ];
        let query_slots: [u8; 24] = [
            2, 5, 9, 14, 21, 27, 27, 21, 14, 9, 5, 2,
            27, 14, 21, 27, 9, 21, 14, 27, 5, 27, 21, 14,
        ];
        const DRAWS: usize = 500_000;
        let t2 = Instant::now();
        let mut s_lin = 0u64;
        for _ in 0..DRAWS {
            for &slot in &query_slots {
                if let Some(p) = starts.iter().find(|p| p.slot == slot) {
                    s_lin = s_lin.wrapping_add(p.offset);
                }
            }
        }
        let slin_d = t2.elapsed();

        let t3 = Instant::now();
        let mut s_o1 = 0u64;
        for _ in 0..DRAWS {
            let mut by_slot = [u8::MAX; 64];
            for (idx, p) in starts.iter().enumerate() {
                by_slot[usize::from(p.slot)] = idx as u8;
            }
            for &slot in &query_slots {
                if let Some(p) = find_placed(&starts, &by_slot, slot) {
                    s_o1 = s_o1.wrapping_add(p.offset);
                }
            }
        }
        let so1_d = t3.elapsed();
        assert_eq!(black_box(s_lin), black_box(s_o1));
        eprintln!(
            "user_data starts lookup (24 dwords x {DRAWS} draws): linear={:.2}ms vs start_by_slot={:.2}ms ({:.2}x)",
            slin_d.as_secs_f64() * 1e3,
            so1_d.as_secs_f64() * 1e3,
            slin_d.as_secs_f64() / so1_d.as_secs_f64(),
        );
    }
}

#[cfg(test)]
#[path = "table_binding_tests.rs"]
mod table_binding_tests;

/// The host address of a copy of the `size` bytes of constants at `address`, filled when the
/// list is submitted, followed by zeros up to byte `end`: what a root view of constants that
/// the shader reads past their view's room reads (`shaders::emit::SLOT_CONSTANT_VIEWS`).
fn padded_constants(list: &HostList, address: u64, size: u32, end: u32) -> Option<u64> {
    once!("constant view: a shader reads constants past their view's room; copied with zeros after them");
    let (_, _, gpu, to) = list.scratch_view(u64::from(end))?;
    // SAFETY: `end` bytes of the list's scratch memory, written by nothing else.
    unsafe { std::ptr::write_bytes(to.add(size as usize), 0, (end - size) as usize) };
    if size != 0 {
        list.defer_fill(to, address as *const u8, size as usize, crate::host::StepFrom::FillTable);
    }
    Some(gpu)
}
