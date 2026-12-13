//! Host copies of the title's textures beside the statements that fill
//! them (`crate::texevents`, `crate::mips`): what the host GPU writes into
//! them by a copy or resolve ([`host_written`]), the copy that brings a
//! view the title placed in another format up to date with the texture the
//! host writes in its memory ([`alias`]), and the detiling the statements
//! use ([`detile_into`]).
//!
//! A texture the title fills gets its bytes only at a statement of the
//! title's or a copy on the card; until the first, its host copy holds
//! zeros. Nothing reads title memory at a use. Diagnostics count a use of
//! such a texture that neither has reached ([`used`]).

use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{HostList, host};
use crate::object::This;

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

/// The buffer a texture the host writes is copied through into the texture
/// of a view the title placed in its memory in another format
/// ([`alias`]): every level of every layer as each of the two formats lays
/// it out for a copy (the same bytes: the texels are as wide), the written
/// texture's layout first.
pub(crate) struct Through {
    pub(crate) bytes: u64,
    // A view may be rebound to a different source at the same title address.
    source: std::sync::Weak<crate::resource::HostTexture>,
    buffer: ID3D12Resource,
    parts: Vec<(
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    )>,
}

/// The most levels times layers [`alias`] copies (a cube of nine levels).
const ALIAS_PARTS: u32 = 54;

fn footprints(
    host: &crate::host::Host, texture: &crate::resource::HostTexture,
) -> Option<(Vec<D3D12_PLACED_SUBRESOURCE_FOOTPRINT>, u64)> {
    let [mips, layers, _] = texture.shape();
    let count = mips.checked_mul(layers)?;
    if !(1..=ALIAS_PARTS).contains(&count) {
        return None;
    }
    let mut parts = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
    let mut bytes = 0;
    // SAFETY: live texture and space for every returned layout.
    unsafe {
        host.device.GetCopyableFootprints(&texture.texture.GetDesc(), 0, count, 0,
            Some(parts.as_mut_ptr()), None, None, Some(&mut bytes));
    }
    (bytes != 0 && bytes != u64::MAX).then_some((parts, bytes))
}

impl Through {
    fn for_view(src: &Arc<crate::resource::HostTexture>, dest: &crate::resource::HostTexture) -> Option<Arc<Self>> {
        let mut cache = dest.alias_copy.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(copy) = &*cache && copy.source.as_ptr() == Arc::as_ptr(src) {
            return Some(copy.clone());
        }
        let host = host()?;
        let (from, bytes) = footprints(host, src)?;
        let (to, target_bytes) = footprints(host, dest)?;
        let shape = |p: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| {
            let f = p.Footprint;
            (p.Offset, f.Width, f.Height, f.Depth, f.RowPitch)
        };
        if bytes != target_bytes || !from.iter().map(shape).eq(to.iter().map(shape)) {
            return None;
        }
        let buffer = host.uav_buffer(crate::hostmem::Pool::Textures, bytes)?;
        crate::host::name(&buffer, || format!("alias copy buffer ({bytes} bytes)"));
        tracing::debug!(bytes, parts = from.len(), written_as = from[0].Footprint.Format.0,
            read_as = to[0].Footprint.Format.0, "alias copies: created scratch for a placed format view");
        let copy = Arc::new(Self {
            source: Arc::downgrade(src), buffer, bytes, parts: from.into_iter().zip(to).collect(),
        });
        *cache = Some(copy.clone());
        Some(copy)
    }
}

/// Brings `placed`, the texture of a view the title placed in the memory
/// of `source` in another format (`crate::resource::alias_of`), up to date
/// with what the host wrote to `source`: the texels of every level and
/// layer are copied as they are, through a buffer (the host copies between
/// two formats of one texel width in no other way). Refresh at the first
/// read and after either texture changes. Adjacent lists sharing the same
/// unchanged view can suppress the repeated copy at submission.
/// False if the copy cannot be made: the view shows what `placed`'s own
/// host copy holds.
pub(crate) fn alias(list: &HostList, placed: This, source: This) -> bool {
    const COPY_DEST: u32 = 0x400;
    const COPY_SOURCE: u32 = 0x800;
    let (Some(dest), Some(src)) = (crate::resource::host_copy(placed), crate::resource::host_copy(source)) else {
        return false;
    };
    let (to, from) = (&dest.texture, &src.texture);
    let pair = [Arc::as_ptr(&src) as usize, Arc::as_ptr(&dest) as usize];
    let (before, current) = list.alias_state(pair);
    if current {
        list.uses(source, &src, COPY_SOURCE);
        return true;
    }
    let Some(through) = Through::for_view(&src, &dest) else { return false };
    list.uses(source, &src, COPY_SOURCE);
    list.uses(placed, &dest, COPY_DEST);
    // A fresh word per eligible recording. Only a detached submission may
    // suppress its copy. The default also covers synchronous and internal lists.
    let gate = if before == [0, 0] {
        list.scratch_view(8)
    } else {
        None
    };
    if let Some((_, _, _, ptr)) = &gate {
        // SAFETY: a new 256-byte aligned mapping owned by this recording.
        unsafe { ptr.cast::<u64>().write(1) };
    }
    list.alias_refreshed(pair, before, gate.as_ref().map(|g| g.3 as usize));
    crate::formatviews::add(crate::formatviews::N::Copies, 1);

    // SAFETY: an open list and live resources; the buffer is as big as
    // the footprints and rests in the common state between copies.
    unsafe {
        if let Some((buffer, offset, _, _)) = &gate {
            list.list.SetPredication(&**buffer, *offset, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
        copy_through(&list.list, &through.buffer, from, to, [0, 0],
            through.parts.iter().map(|(a, b)| (a, b)));
        if gate.is_some() {
            list.list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
    }
    list.keep(&through.buffer);
    true
}

pub(crate) fn subresource(texture: &ID3D12Resource, index: u32) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    }
}

pub(crate) fn placed(buffer: &ID3D12Resource, row: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: the caller holds the resource while using the location.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: row },
    }
}

/// Reinterpret texture bytes through a buffer. Used by placed views and stencil twins.
pub(crate) fn copy_through<'a>(
    list: &ID3D12GraphicsCommandList, through: &ID3D12Resource, from: &ID3D12Resource, to: &ID3D12Resource,
    [first_from, first_to]: [u32; 2],
    rows: impl Iterator<Item = (&'a D3D12_PLACED_SUBRESOURCE_FOOTPRINT, &'a D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + Clone,
) {
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        list.ResourceBarrier(&[crate::host::transition(through, common, dest)]);
        for (i, (row, _)) in rows.clone().enumerate() {
            let index = first_from + i as u32;
            list.CopyTextureRegion(&placed(through, *row), 0, 0, 0, &subresource(from, index), None);
        }
        list.ResourceBarrier(&[crate::host::transition(through, dest, source)]);
        for (i, (_, row)) in rows.enumerate() {
            let index = first_to + i as u32;
            list.CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(through, *row), None);
        }
        list.ResourceBarrier(&[crate::host::transition(through, source, common)]);
    }
}

/// A host copy or resolve writes `resource`: its contents are on the host,
/// not in title memory, which stays as it was (a flag on the resource,
/// `crate::resource::host_wrote`).
pub(crate) fn host_written(resource: This) {
    let new = crate::resource::note_host_written(resource);
    // Diagnostics: where its title memory is, for placed views
    // the title reads that memory through ([`placed_in_host_written`]).
    if new && let Some((at, desc)) = crate::resource::texture_memory(resource) {
        // SAFETY: 56 bytes in the description's layout.
        let words = unsafe { std::ptr::from_ref(&desc).cast::<[u32; 14]>().read_unaligned() };
        let bytes = crate::resource::placed_bytes(&words).unwrap_or(0);
        if !at.is_null() && bytes > 0 {
            HOST_WRITTEN_AT
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .insert(at as u64, (bytes, words[4], words[6], words[7], words[8], resource as usize));
        }
    }
}

/// The title memory of textures the host copied into, by address: bytes
/// and description words 4, 6, 7 and 8 (width, height, layers and levels,
/// format).
static HOST_WRITTEN_AT: Mutex<std::collections::BTreeMap<u64, (u64, u32, u32, u32, u32, usize)>> =
    Mutex::new(std::collections::BTreeMap::new());

/// A texture the title placed at `address` (description words `desc`) was
/// made: says so (the first 200) if it lies in the memory of a texture the host
/// copied into ([`host_written`]). Its own host copy is not where the copy
/// wrote: the copied texels are on the card in the other texture, and only
/// [`alias`] brings them to this view.
pub(crate) fn placed_in_host_written(address: u64, desc: &[u32; 14]) {
    let hit = {
        let map = HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner());
        map.range(..=address)
            .next_back()
            .filter(|(at, d)| address < **at + d.0)
            .map(|(at, d)| (*at, *d))
    };
    if let Some((at, (bytes, width, height, layers_levels, format, _))) = hit {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 200 {
            tracing::debug!(
                view_address = format_args!("{address:#x}"),
                view_offset = address - at,
                view_width = desc[4],
                view_height = desc[6],
                view_layers_levels = format_args!("{:#x}", desc[7]),
                view_format = desc[8],
                copied_address = format_args!("{at:#x}"),
                copied_bytes = bytes,
                copied_width = width,
                copied_height = height,
                copied_layers_levels = format_args!("{layers_levels:#x}"),
                copied_format = format,
                "placed textures: a view lies in the memory of a texture the host copied into: its own host copy holds none of what the copy wrote (the first 200)"
            );
        }
    }
}

/// Whether the host GPU wrote `resource` by a copy or resolve
/// ([`host_written`]): its host copy cannot be made again from title
/// memory. `resource` is a live resource.
pub(crate) fn host_wrote(resource: usize) -> bool {
    crate::resource::host_wrote(resource as This)
}

/// The title released a resource.
pub(crate) fn forget(resource: usize) {
    // Its memory may be given to other textures now (one run: most of the
    // lines of `placed_in_host_written` were views in memory a released
    // texture had held).
    HOST_WRITTEN_AT.lock().unwrap_or_else(|e| e.into_inner()).retain(|_, d| d.5 != resource);
}

/// Diagnostics, since the last line and since the start: uses of a texture
/// the title fills whose host copy no statement fed and no list wrote
/// ([`used`]).
#[cfg(feature = "diagnostics")]
static UNFED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Diagnostics: a use of title texture `resource`, one the title fills
/// ([`title_written`]): a table's read, a copy's source, the upscaler's
/// input (not the making of a slot). A host copy the title's events feed is
/// counted by them (`crate::texevents::serves`, with its check); one no
/// statement fed and no list wrote holds zeros, and is counted here and
/// named once per description (the first 64): what it is, how it came to
/// be and whether the title's events reach it
/// (`crate::resource::describe_at`). A kind named here in the world is a
/// kind of texture with no statement.
#[cfg(feature = "diagnostics")]
pub(crate) fn used(resource: This) {
    if crate::texevents::serves(resource) || crate::resource::host_wrote(resource) {
        return;
    }
    for n in &UNFED {
        n.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let Some((memory, desc)) = crate::resource::texture_memory(resource) else { return };
    let (width, height, slices, levels, format) = desc.brief();
    let shape = format!("{width}x{height}x{slices}, {levels} levels, format {format}");
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 64 || seen.contains(&shape) {
            return;
        }
        seen.push(shape.clone());
    }
    tracing::debug!(
        frame = crate::frame::current(),
        address = format_args!("{:#x}", memory as usize),
        texture = %crate::resource::describe_at(memory as u64, Some(resource)),
        "a texture used before any statement of the title's or copy on the card reached it, of a description not \
         named yet: {shape}"
    );
}

/// Diagnostics: the line of [`used`], per frame since the last.
#[cfg(feature = "diagnostics")]
pub(crate) fn unfed_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    tracing::debug!(
        "  textures used before any statement of the title's or copy on the card reached them (a table's read, a \
         copy's source, the upscaler's input; their host copies hold zeros) per frame: {:.2}, since the start {}",
        UNFED[0].swap(0, Relaxed) as f64 / frames,
        UNFED[1].load(Relaxed),
    );
}

/// Whether a host texture's contents are the title's to state (it fills
/// them itself): a texture the host GPU does not render to or write.
#[cfg(feature = "diagnostics")]
pub(crate) fn title_written(texture: &ID3D12Resource) -> bool {
    const TARGET_DEPTH_UNORDERED: i32 = 0x7;
    // SAFETY: a live resource.
    unsafe { texture.GetDesc() }.Flags.0 & TARGET_DEPTH_UNORDERED == 0
}

/// One subresource to detile into upload memory: the title's level and
/// array slice, and where its rows go (the footprint's offset is from
/// `data`) with their count.
pub(crate) struct Part {
    pub(crate) mip: u32,
    pub(crate) slice: u32,
    pub(crate) footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    pub(crate) rows: u32,
}

/// Detiles the subresources `parts` of a texture laid out as `layout` from
/// `tiled` (its memory from the start, at least as far as the levels named
/// reach) into upload memory at `data`. False if one could not be detiled
/// (said once).
pub(crate) fn detile_into(layout: &crate::texture_layout::Layout, tiled: &[u8], data: *mut u8, parts: &[Part]) -> bool {
    for p in parts {
        let f = p.footprint.Footprint;
        let pitch = f.RowPitch as usize;
        let len = pitch * p.rows as usize * f.Depth as usize;
        // SAFETY: the caller's upload memory holds every part's footprint.
        let linear = unsafe { std::slice::from_raw_parts_mut(data.add(p.footprint.Offset as usize), len) };
        if let Err(e) = layout.detile(tiled, p.mip, p.slice, linear, pitch, pitch * p.rows as usize) {
            once!(?e, mip = p.mip, slice = p.slice, desc = ?layout.desc, "texture of a title event not detiled");
            return false;
        }
    }
    true
}

/// Whether `[at, at + len)` is committed memory (streamed textures may be
/// unmapped until their pages arrive).
pub(crate) fn committed(at: *const u8, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    let (there, of) = readable(at as usize, len, true);
    there == of
}

// The two questions above and below are not put to `VirtualQuery`, which
// answers with the length of the run of pages in the same state, found by
// walking the page tables to the run's end: 8.8 ms for one question in the
// title's 1.1 GB block (round 6). Asked three or more times for each of
// 3,000 textures a frame, the walks took 208-264 ms a frame, and
// the submitting thread's write-watch askings waited behind them (one run:
// 8-22 askings a frame of 6-21 ms each, 46-172 ms).

/// Of the kernel's pages that hold `[at, at + len)` (`len > 0`): how many
/// can be read, and how many there are; with `all`, it stops at the first
/// that cannot. One question to the kernel for up to 256 pages at once
/// (`QueryWorkingSetEx`: the state of each page asked about, no walk); a
/// page not in the working set may still be there (never touched, or
/// trimmed), and a one-byte read through the kernel says.
/// A page that is committed and may not be read counts as not there, which
/// is what the callers ask for: they read or write the memory next.
fn readable(at: usize, len: usize, all: bool) -> (usize, usize) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    const KERNEL_PAGE: usize = 4096;
    let (first, last) = (at / KERNEL_PAGE, at.saturating_add(len - 1) / KERNEL_PAGE);
    let of = last - first + 1;
    let mut there = 0;
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut page = first;
    while page <= last {
        let n = (last - page + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            entry.VirtualAddress = ((page + i) * KERNEL_PAGE) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            // Bit 0 of the answer: the page is in the working set.
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(((page + i) * KERNEL_PAGE) as *const u8, &mut byte) {
                there += 1;
            } else if all {
                return (there, of);
            }
        }
        page += n;
    }
    (there, of)
}

/// How many bytes of `[at, at + len)` are committed memory: all of a
/// texture that is there, some of one streaming in (its smaller mips lie
/// at the start of its memory, and their pages are mapped first), none of
/// one not there. With neither the first nor the last page committed the
/// answer is none without a look at the pages between (two queries).
#[cfg(feature = "diagnostics")]
pub(crate) fn mapped_bytes(at: *const u8, len: usize) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if len == 0 {
        return 0;
    }
    let start = at as usize;
    let end = start.saturating_add(len);
    if !committed(at, 1) && !committed((end - 1) as *const u8, 1) {
        return 0;
    }
    // By 64 KiB block, one page asked of each: the title's memory is
    // mapped in blocks of that size (the console's page), and the
    // answer is a measure of how much of a texture has arrived, not a
    // promise that every byte can be read. By page, a texture half there
    // cost a failed kernel read for each of its missing pages at each
    // asking: 1,663 textures "uploaded in part", asked every frame, took
    // 90-160 ms a frame.
    const BLOCK: usize = 64 << 10;
    const KERNEL_PAGE: usize = 4096;
    let last_byte = start.saturating_add(len - 1);
    let (first, last) = (start / BLOCK, last_byte / BLOCK);
    // SAFETY: plain data.
    let mut info: [PSAPI_WORKING_SET_EX_INFORMATION; 256] = unsafe { std::mem::zeroed() };
    let mut there = 0u64;
    let mut block = first;
    while block <= last {
        let n = (last - block + 1).min(info.len());
        for (i, entry) in info[..n].iter_mut().enumerate() {
            let lo = ((block + i) * BLOCK).max(start);
            entry.VirtualAddress = (lo & !(KERNEL_PAGE - 1)) as *mut _;
        }
        // SAFETY: `n` entries of the size given; our own process.
        let asked = unsafe {
            K32QueryWorkingSetEx(
                GetCurrentProcess(),
                info.as_mut_ptr().cast(),
                (n * size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32,
            )
        } != 0;
        for (i, entry) in info[..n].iter().enumerate() {
            let base = (block + i) * BLOCK;
            let lo = base.max(start);
            let hi = base.saturating_add(BLOCK).min(end);
            let probe = (lo & !(KERNEL_PAGE - 1)) as *const u8;
            // SAFETY: plain data the query filled in.
            let valid = asked && unsafe { entry.VirtualAttributes.Flags } & 1 != 0;
            let mut byte = [0u8];
            if valid || crate::host::read_into(probe, &mut byte) {
                there += (hi - lo) as u64;
            }
        }
        block += n;
    }
    there
}
