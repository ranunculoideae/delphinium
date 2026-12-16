//! Ultrawide virtual HUD stage sizing and scale.
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

static SCALE: AtomicU32 = AtomicU32::new(1.0f32.to_bits());
static LIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_STAGE: AtomicU64 = AtomicU64::new(0);

pub fn enable_live(stage: (u32, u32)) {
    set_active_virtual_size(stage);
    LIVE.store(true, Ordering::Release);
}

pub fn live() -> bool {
    LIVE.load(Ordering::Acquire)
}

pub fn set_active_virtual_size(stage: (u32, u32)) {
    ACTIVE_STAGE.store(u64::from(stage.0) | u64::from(stage.1) << 32, Ordering::Release);
}

pub fn active_virtual_size() -> Option<(u32, u32)> {
    let value = ACTIVE_STAGE.load(Ordering::Acquire);
    (value != 0).then_some((value as u32, (value >> 32) as u32))
}

pub fn ask_scale(value: f64) {
    let value = if value.is_finite() { value.clamp(0.5, 1.5) as f32 } else { 1.0 };
    SCALE.store(value.to_bits(), Ordering::Relaxed);
}

/// Virtual dimensions used for layout, spanning the output aspect ratio.
pub(crate) fn virtual_size(output: (u32, u32), scale: f32) -> Option<(u32, u32)> {
    let (width, height) = output;
    if width == 0 || height == 0 || !scale.is_finite() || !(0.5..=1.5).contains(&scale) {
        return None;
    }
    let base_height = 2160.0_f64 / f64::from(scale);
    let base_width = base_height * f64::from(width) / f64::from(height);
    if base_width > 16384.0 || base_height > 16384.0 {
        return None;
    }
    let w = (((base_width / 2.0).round() as u32) * 2).max(2);
    let h = (((base_height / 2.0).round() as u32) * 2).max(2);
    Some((w, h))
}

/// Read the virtual HUD stage size for this run.
pub fn selected_virtual_size(output: (u32, u32)) -> Option<(u32, u32)> {
    virtual_size(output, f32::from_bits(SCALE.load(Ordering::Relaxed)))
}

#[cfg(test)]
mod tests {
    use super::{selected_virtual_size, virtual_size};

    #[test]
    fn virtual_dimensions_preserve_layout_across_aspects_and_scales() {
        assert_eq!(selected_virtual_size((3440, 1440)), Some((5160, 2160)));
        assert_eq!(virtual_size((3440, 1440), 1.0), Some((5160, 2160)));
        assert_eq!(virtual_size((3440, 1440), 0.75), Some((6880, 2880)));
        assert_eq!(virtual_size((5120, 1440), 1.0), Some((7680, 2160)));
        assert_eq!(virtual_size((2560, 1440), 1.0), Some((3840, 2160)));
        assert_eq!(virtual_size((1920, 1200), 1.0), Some((3456, 2160)));
        assert_eq!(virtual_size((1280, 800), 1.0), Some((3456, 2160)));
        assert_eq!(virtual_size((0, 1440), 1.0), None);
        assert_eq!(virtual_size((3440, 1440), f32::NAN), None);
        assert_eq!(virtual_size((16384, 360), 0.5), None);
    }
}
