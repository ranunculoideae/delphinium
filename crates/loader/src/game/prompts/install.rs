//! Installs the title-specific prompt hook into a loaded image.

use super::{HookOffsets, Style, hook};
use crate::{LoadedImage, SlotError};

/// Why the hook was not placed.
#[derive(Debug, thiserror::Error)]
pub enum Refused {
    #[error("the pointer does not lead to code of the image")]
    NotATitlePointer,
    #[error("the hook is already placed")]
    AlreadyPlaced,
    #[error(transparent)]
    Slot(#[from] SlotError),
}

/// Replaces the title's movie address pointer with the prompt hook, which
/// answers with the icon movie redrawn in `style`. The pointer is read and
/// checked, and the title's functions kept, before it is written.
///
/// # Safety
///
/// `image` is the mapped and bound image of the build `offsets` belong to,
/// and no title thread runs yet.
pub unsafe fn install(
    image: &LoadedImage,
    offsets: HookOffsets,
    style: Style,
) -> Result<(), Refused> {
    let assign_string = image.code_address(offsets.string_assign.0)?;
    let slot = offsets.movie_address_builder.0;
    // SAFETY: no title thread runs, per the caller.
    let build_address = unsafe { image.read_pointer(slot) }?;
    let builder_offset = build_address
        .checked_sub(image.base())
        .and_then(|offset| u32::try_from(offset).ok())
        .ok_or(Refused::NotATitlePointer)?;
    if image.code_address(builder_offset).is_err() {
        return Err(Refused::NotATitlePointer);
    }
    // SAFETY: both addresses were checked against this build's code sections.
    let hook = unsafe { hook::prepare(build_address, assign_string, style) }
        .ok_or(Refused::AlreadyPlaced)?;
    // SAFETY: no title thread runs, per the caller.
    unsafe { image.write_pointer(slot, hook) }?;
    if let Some(live_offsets) = offsets.live {
        // SAFETY: `image` is mapped and bound with no title threads running yet.
        if let Err(why) = unsafe { super::live::install(image, live_offsets) } {
            tracing::warn!(%why, "prompts(live): verification failed, keeping boot-time movie redirect");
        }
    }
    Ok(())
}
