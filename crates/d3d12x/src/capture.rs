//! On-demand screenshots of the presented frame.
use std::path::PathBuf;
use std::sync::{
    OnceLock,
    atomic::{AtomicU64, Ordering},
};

static REQUEST: AtomicU64 = AtomicU64::new(u64::MAX);

pub(crate) fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER
        .get_or_init(|| {
            std::env::var_os("LOCALAPPDATA")
                .map(|p| PathBuf::from(p).join("Delphinium").join("captures"))
                .or_else(|| std::env::current_dir().ok().map(|p| p.join("captures")))
        })
        .as_ref()
}

/// Save the next presented frame when Ctrl+F7 is pressed.
pub fn key() {
    if let Some(dir) = folder() {
        if let Err(error) = std::fs::create_dir_all(dir) {
            tracing::warn!(%error, "Cannot create screenshot directory");
            return;
        }
        let frame = crate::queue::presented().saturating_add(1);
        REQUEST.store(frame, Ordering::Release);
        tracing::info!(frame, folder=%dir.display(), "screenshot requested");
    }
}
#[cfg(feature = "diagnostics")]
pub(crate) fn wanted(frame: u64) -> bool {
    REQUEST.load(Ordering::Acquire) == frame
}
