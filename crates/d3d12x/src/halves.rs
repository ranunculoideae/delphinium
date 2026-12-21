//! Buffer views a translated program moves 16-bit halves through as
//! unsigned integers (`shaders::emit::HostShader::half_views`).
//! The translation reads and writes such a view
//! through an unsigned handle, which an unsigned 16-bit view (the title's
//! `R16G16B16A16_UINT` and `R16_UINT` buffers) carries as it is. A 16-bit
//! float or signed buffer view at such a place is shown to the program as
//! the unsigned format of the same layout ([`twin`], made in a single slot
//! of the stage's list by `crate::draw`, `table_lists`); the title's own
//! slot keeps the title's format for the programs that read it as floats.


use crate::descriptor::View;

/// D3D12's buffer dimension, in a view description's second word (shader
/// resource and unordered access alike) and in a resource description's
/// first.
const BUFFER: u32 = 1;

/// The format of `view` if it is a typed buffer view.
fn buffer_format(view: &View) -> Option<u32> {
    match view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) if desc[1] == BUFFER => {
            Some(desc[0])
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER && desc[1] == BUFFER => Some(desc[0]),
        _ => None,
    }
    .filter(|&f| f != 0)
}

/// The unsigned integer format with the layout of a 16-bit float or signed
/// integer format of one, two or four channels.
fn unsigned_twin(format: u32) -> Option<u32> {
    match format {
        // R16G16B16A16_FLOAT and _SINT: R16G16B16A16_UINT.
        10 | 14 => Some(12),
        // R16G16_FLOAT and _SINT: R16G16_UINT.
        34 | 38 => Some(36),
        // R16_FLOAT and _SINT: R16_UINT.
        54 | 59 => Some(57),
        _ => None,
    }
}

/// The 16-bit unsigned formats, which carry the integers as they are.
const UNSIGNED: [u32; 3] = [12, 36, 57];

/// `view` as a program that moves halves through it is shown it: a buffer
/// view in a 16-bit float or signed format, in the unsigned format of the
/// same layout (the same elements, every 16-bit pattern read and stored as
/// it is). `None` for every other view.
pub(crate) fn twin(view: &View) -> Option<View> {
    let unsigned = unsigned_twin(buffer_format(view)?)?;
    let mut view = view.clone();
    match &mut view {
        View::Shader(_, Some(desc)) | View::Unordered(_, _, Some(desc)) => desc[0] = unsigned,
        View::Placed(_, _, desc) => desc[0] = unsigned,
        _ => return None,
    }
    Some(view)
}

/// What a half place's view is, counted by [`looked`]: a 16-bit unsigned
/// view (used as it is), a view with an unsigned twin, or another view
/// (none at the place, or not a typed buffer view, or of another format:
/// the integers move unconverted, where the console would convert them).
pub(crate) fn looked(view: Option<&View>) -> Option<View> {
    add(N::Looked, 1);
    let format = view.and_then(buffer_format);
    match format {
        Some(f) if UNSIGNED.contains(&f) => None,
        Some(f) => {
            let twin = view.and_then(twin);
            if twin.is_none() {
                add(N::Unhandled, 1);
                once(f);
            }
            twin
        }
        None => {
            if view.is_some() {
                add(N::Unhandled, 1);
                once(0);
            }
            None
        }
    }
}

/// Said once: a program moves halves through a view the integers do not
/// serve as the console's conversion would (`format` 0: not a typed buffer
/// view).
fn once(format: u32) {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        tracing::warn!(
            format,
            "16-bit halves: a program moves them as unsigned integers through a view that is no 16-bit float, signed \
             or unsigned buffer view (format 0: not a typed buffer view): they are read and written unconverted, \
             where the console converts them by the view's format"
        );
    });
}

/// A translation that moves halves through table places: said once per
/// program, and counted.
pub(crate) fn translated(hash: &str, stage: &str, host: &shaders::emit::HostShader) {
    if host.half_views.is_empty() {
        return;
    }
    add(N::Programs, 1);
    add(N::Places, host.half_views.len() as u64);
    add(N::Accesses, u64::from(host.half_accesses));
    tracing::debug!(
        stage,
        hash,
        places = ?host.half_views,
        accesses = host.half_accesses,
        "16-bit halves: the shader moves them through table views as unsigned integers (places: root parameter, \
         dword)"
    );
}

/// Counts: since the start unless said.
#[derive(Clone, Copy)]
pub(crate) enum N {
    /// Programs translated that name half places, their places, their
    /// accesses lowered as unsigned integers.
    Programs,
    Places,
    Accesses,
    /// Per frame: stage binds of such programs, half places looked at,
    /// unsigned twins made, lists made afresh for them (not kept for other
    /// stages).
    Binds,
    Looked,
    Twins,
    Fresh,
    /// Half places whose view no integer handle serves exactly.
    Unhandled,
}

#[inline]
pub(crate) fn add(_n: N, _by: u64) {
}


