//! Views of a texture in another format. The
//! title packs light as R9G9B9E5 into R32_UINT textures with compute
//! shaders and reads them through shader views it places at the textures'
//! addresses in R9G9B9E5. Such a texture's host copy is made castable to
//! the other format (`crate::resource` `host_texture`), and the placed view
//! is made a view of it (`crate::resource::cast_at`,
//! `crate::descriptor::host::placed_texture`): the view names the texture
//! the shaders write, whose state the title's own barriers set. Without
//! the host's answer the view has a texture of its own, copied into from
//! the written one (`crate::texture::alias`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Device10;

/// The pairs (format written, format read through a placed view): the
/// title states one (R32_UINT written, R9G9B9E5 read).
/// A pair is added only when a copy's first line ("read
/// from that texture by a copy on the host") names it.
const CASTS: [(u32, u32); 1] = [(42, 67)];

/// The host device to make castable textures with: if the host has
/// `ID3D12Device10` and reports relaxed format casting. Asked once
/// (`Host::format_casting`), and said.
pub(crate) fn casting() -> Option<&'static ID3D12Device10> {
    static SAID: std::sync::Once = std::sync::Once::new();
    let host = crate::host::host()?;
    let (device, relaxed, device10) = host.format_casting();
    SAID.call_once(|| {
        tracing::info!(
            relaxed_format_casting = relaxed,
            device10,
            "format views: a texture shaders write in a format the pair table casts is made castable to the format it \
             is read in, and the views placed at its memory in that format are views of it (without the host's \
             answer: copied into a texture of their own)"
        );
    });
    device
}

/// Whether the pair table casts textures written as `written` to `read`.
pub(crate) fn pair(written: u32, read: u32) -> bool {
    CASTS.contains(&(written, read))
}

/// The formats outside its family a host texture of `format` (the host's),
/// with resource `flags` and `samples`, is made castable to: those the pair
/// table pairs with its format, for a texture shaders write (unordered
/// access) that is no depth texture and has one sample; and the title's own
/// castable list `title` (`crate::resource::create_committed3`), in the
/// host's formats.
pub(crate) fn casts_for(format: u32, flags: u32, samples: u32, title: &[u32]) -> Vec<u32> {
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    let mut casts: Vec<u32> = if flags & UNORDERED != 0 && flags & DEPTH == 0 && samples <= 1 {
        CASTS.iter().filter(|c| c.0 == format).map(|c| c.1).collect()
    } else {
        Vec::new()
    };
    for f in title.iter().map(|&f| crate::resource::pc_format(f)) {
        if f != 0 && f != format && !casts.contains(&f) {
            casts.push(f);
        }
    }
    casts
}

/// Counts: since the start unless said.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Host textures made castable.
    Made,
    /// Of them alive, their bytes, and those alive with a cast view made.
    Alive,
    AliveBytes,
    AliveViewed,
    /// Host textures that would have been castable, made as before: the
    /// host has no answer; its creation failed.
    NoCap,
    Failed,
    /// Slots of cast views made: views of the written texture.
    Views,
    /// Slots of views of a pair at a texture the host writes left to the
    /// copy: shapes the rule does not take, the texture's host copy not
    /// castable.
    LeftShape,
    LeftNotCastable,
    /// Per frame: the copies `crate::texture::alias` recorded.
    Copies,
    /// Recorded refreshes suppressed at submission.
    Skipped,
    /// Views refused as of another family (`crate::descriptor::host` `fits`).
    OtherFamily,
    /// The title's committed resources (device 0x3f8) with a castable list.
    TitleLists,
}
const COUNTS: usize = N::TitleLists as usize + 1;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

pub(crate) fn add(n: N, by: u64) {
    COUNT[n as usize].fetch_add(by, Relaxed);
}

pub(crate) fn sub(n: N, by: u64) {
    COUNT[n as usize].fetch_sub(by, Relaxed);
}






#[cfg(test)]
pub(crate) fn alias_copies() -> u64 {
    COUNT[N::Copies as usize].load(Relaxed)
}

#[cfg(test)]
pub(crate) fn skipped_alias_copies() -> u64 {
    COUNT[N::Skipped as usize].load(Relaxed)
}
