//! Win32 presenter window, shell visuals, DPI queries, Alt+Enter, and
//! borderless fullscreen management.

use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITOR_DEFAULTTOPRIMARY, MONITORINFO, MonitorFromPoint,
    MonitorFromWindow,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{PCWSTR, w};

/// Frontend [`d3d12x::WindowHost`] implementation backed by Win32 window chrome.
pub struct DelphiniumWindow;

/// Singleton [`d3d12x::WindowHost`] registered with `d3d12x::set_window_host`.
pub static WINDOW: DelphiniumWindow = DelphiniumWindow;

/// Whether the active swap chain exceeds its monitor's native dimensions.
static OVERSIZED_SWAPCHAIN: AtomicBool = AtomicBool::new(false);

/// The window the swap chain shows the picture in; 0 before there is one.
static SHOWN_IN: AtomicUsize = AtomicUsize::new(0);

impl d3d12x::WindowHost for DelphiniumWindow {
    fn acquire_window(&self, width: u32, height: u32) -> windows::core::Result<HWND> {
        match title_window() {
            Some(hwnd) => Ok(hwnd),
            None => window(width, height),
        }
    }

    fn is_alive(&self, hwnd: HWND) -> bool {
        window_alive(hwnd)
    }

    fn monitor_size(&self, hwnd: HWND) -> Option<(u32, u32)> {
        monitor_size(Some(hwnd))
    }

    fn on_swap_chain_attached(&self, hwnd: HWND, oversized: bool) {
        OVERSIZED_SWAPCHAIN.store(oversized, Ordering::Relaxed);
        SHOWN_IN.store(hwnd.0 as usize, Ordering::Release);
        // SAFETY: plain asynchronous posts to the presentation window's thread.
        unsafe {
            let _ = PostMessageW(Some(hwnd), WM_APP_SHELL_VISUALS, WPARAM(0), LPARAM(0));
            // Apply startup display mode (`DELPHINIUM_DISPLAY_MODE=borderless|fullscreen|windowed`)
            // asynchronously via PostMessageW to the window thread so we never deadlock the
            // Win32 message loop from the render thread (Issue #31 & Wine PR #23).
            let display_mode = std::env::var("DELPHINIUM_DISPLAY_MODE")
                .or_else(|_| std::env::var("DARNER_DISPLAY_MODE"))
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase();
            match display_mode.as_str() {
                "" | "borderless" | "borderless-fullscreen" | "borderless_fullscreen" | "fullscreen" | "exclusive" => {
                    let _ = PostMessageW(Some(hwnd), WM_APP_BORDERLESS, WPARAM(0), LPARAM(0));
                    tracing::info!(
                        mode = if display_mode.is_empty() { "borderless" } else { display_mode.as_str() },
                        "display mode: borderless fullscreen queued on window thread"
                    );
                }
                _ => {}
            }
        }
    }

    fn on_swap_chain_detached(&self) {
        SHOWN_IN.store(0, Ordering::Release);
    }

    fn client_size(&self) -> Option<[u32; 2]> {
        shown_client_size()
    }

    fn dpi(&self) -> Option<(u32, u32)> {
        shown_dpi()
    }
}

/// Whether we run under Wine (`ntdll` exports `wine_get_version`).
fn on_wine() -> bool {
    static WINE: OnceLock<bool> = OnceLock::new();
    *WINE.get_or_init(|| {
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        // SAFETY: plain lookups in ntdll, always loaded.
        unsafe {
            let ntdll = GetModuleHandleA(c"ntdll.dll".as_ptr().cast());
            !ntdll.is_null() && GetProcAddress(ntdll, c"wine_get_version".as_ptr().cast()).is_some()
        }
    })
}

/// The client area of window `hwnd` in its own pixels (as the swap chain's
/// are, whatever DPI awareness the process declared), if it can be read.
fn client_size(hwnd: isize) -> Option<(u32, u32)> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    let mut rect = RECT::default();
    // SAFETY: plain queries; the window may be gone, which only fails them.
    let read = unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let read = GetClientRect(HWND(hwnd as *mut std::ffi::c_void), &mut rect).is_ok();
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        read
    };
    read.then(|| {
        (
            (rect.right - rect.left).max(0) as u32,
            (rect.bottom - rect.top).max(0) as u32,
        )
    })
}

/// The size of the display the game's window is on, before there is one:
/// the window of this process the picture will be shown in if there is
/// one ([`title_window`]), else the primary, where ours is made.
pub fn display_size() -> Option<(u32, u32)> {
    monitor_size(title_window())
}

/// The monitor containing `hwnd` (the primary for none) in its own physical
/// pixels, whatever DPI awareness the process declared.
fn monitor_size(hwnd: Option<HWND>) -> Option<(u32, u32)> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    let mut mi = MONITORINFO {
        cbSize: size_of::<MONITORINFO>() as u32,
        ..Default::default()
    };
    // SAFETY: plain monitor query; the thread's DPI context is restored.
    let known = unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let monitor = match hwnd {
            Some(hwnd) => MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
            None => MonitorFromPoint(Default::default(), MONITOR_DEFAULTTOPRIMARY),
        };
        let known = GetMonitorInfoW(monitor, &mut mi).as_bool();
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        known
    };
    known.then(|| {
        (
            (mi.rcMonitor.right - mi.rcMonitor.left).max(0) as u32,
            (mi.rcMonitor.bottom - mi.rcMonitor.top).max(0) as u32,
        )
    })
}

/// Whether `hwnd` still names a window (`IsWindow`).
fn window_alive(hwnd: HWND) -> bool {
    // SAFETY: `IsWindow` takes any handle and only asks whether it is a window.
    unsafe { IsWindow(Some(hwnd)) }.as_bool()
}

/// A pseudoconsole can be a visible, top-level window owned by this process.
/// Prefer the largest drawable client, regardless of enumeration order.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
                && GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TOOLWINDOW.0 == 0
            {
                let best = &mut *(found.0 as *mut (u64, Option<HWND>));
                if let Some((w, h)) = client_size(hwnd.0 as isize) {
                    let area = u64::from(w) * u64::from(h);
                    if area > best.0 {
                        *best = (area, Some(hwnd));
                    }
                }
            }
        }
        true.into()
    }
    let mut found: (u64, Option<HWND>) = (0, None);
    // SAFETY: the callback only writes `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    found.1
}

/// Client-area dimensions (`[width, height]`) of the window the swap chain presents into.
fn shown_client_size() -> Option<[u32; 2]> {
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    let mut rc = RECT::default();
    // SAFETY: plain client-rect query on the presentation window.
    if unsafe { GetClientRect(hwnd, &mut rc) }.is_err() {
        return None;
    }
    let w = (rc.right - rc.left).max(0) as u32;
    let h = (rc.bottom - rc.top).max(0) as u32;
    (w > 0 && h > 0).then_some([w, h])
}

/// The DPI of the monitor the picture's window is on, and the height of the
/// window's client area in that monitor's pixels: for the size of what the
/// layer draws over the picture (`d3d12x::overlay`). Asked as a thread that
/// knows each monitor's DPI, whatever the process declared of itself (one
/// that declared nothing is told 96 and a client area scaled to match).
fn shown_dpi() -> Option<(u32, u32)> {
    #[link(name = "user32")]
    unsafe extern "system" {
        fn SetThreadDpiAwarenessContext(context: isize) -> isize;
    }
    #[link(name = "shcore")]
    unsafe extern "system" {
        fn GetDpiForMonitor(
            monitor: *mut std::ffi::c_void,
            kind: u32,
            x: *mut u32,
            y: *mut u32,
        ) -> i32;
    }
    /// `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`.
    const PER_MONITOR: isize = -4;
    /// `MDT_EFFECTIVE_DPI`.
    const EFFECTIVE: u32 = 0;
    let hwnd = HWND(SHOWN_IN.load(Ordering::Acquire) as *mut _);
    if hwnd.0.is_null() {
        return None;
    }
    // SAFETY: plain queries of a window of this process; the thread's
    // context is put back as it was.
    unsafe {
        let was = SetThreadDpiAwarenessContext(PER_MONITOR);
        let (mut x, mut y) = (0u32, 0u32);
        let asked = GetDpiForMonitor(
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST).0,
            EFFECTIVE,
            &mut x,
            &mut y,
        );
        let mut client = RECT::default();
        let sized = GetClientRect(hwnd, &mut client);
        if was != 0 {
            SetThreadDpiAwarenessContext(was);
        }
        (asked >= 0 && y > 0 && sized.is_ok() && client.bottom > client.top)
            .then(|| (y, (client.bottom - client.top) as u32))
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("delphinium-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

/// Callback installed by the runtime (`loader::hle`) to observe and optionally
/// consume Win32 messages delivered to the host presenter window.
pub type WindowMessageHandler = fn(*mut std::ffi::c_void, u32, usize, isize) -> bool;

static ON_PRESENTER_MESSAGE: AtomicPtr<()> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn decode_presenter_message_handler(raw: *mut ()) -> Option<WindowMessageHandler> {
    if raw.is_null() {
        None
    } else {
        // SAFETY: `ON_PRESENTER_MESSAGE` only stores null or a valid
        // `WindowMessageHandler` function pointer cast to `*mut ()`.
        Some(unsafe { std::mem::transmute::<*mut (), WindowMessageHandler>(raw) })
    }
}

/// Atomically installs (or clears) the presenter window message handler,
/// returning any previously installed handler.
pub fn on_presenter_message(
    handler: Option<WindowMessageHandler>,
) -> Option<WindowMessageHandler> {
    let next = handler.map_or(std::ptr::null_mut(), |f| f as *mut ());
    decode_presenter_message_handler(ON_PRESENTER_MESSAGE.swap(next, Ordering::AcqRel))
}

/// Dispatches a presenter window message to the registered [`WindowMessageHandler`],
/// returning `true` when the handler consumed the message.
pub fn dispatch_presenter_message(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    decode_presenter_message_handler(ON_PRESENTER_MESSAGE.load(Ordering::Acquire))
        .is_some_and(|handler| handler(hwnd, message, wparam, lparam))
}

fn handle_presenter_window_proc(
    hwnd: *mut std::ffi::c_void,
    message: u32,
    wparam: usize,
    lparam: isize,
) -> bool {
    // Suppress keyboard menu activation (Alt / F10) so Windows never stalls
    // the presenter window thread in a modal menu loop (mirroring `lifecycle.rs`).
    if message == WM_SYSCOMMAND && (wparam & 0xFFF0) == SC_KEYMENU as usize {
        return true;
    }
    if alt_enter(hwnd, message, wparam, lparam) {
        return true;
    }
    dispatch_presenter_message(hwnd, message, wparam, lparam)
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if handle_presenter_window_proc(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Private message posted from the render thread to switch `hwnd` to
/// borderless fullscreen safely on its own Win32 message-loop thread.
const WM_APP_BORDERLESS: u32 = 0x8000 + 0x4C;

/// The window back as it was, if it is borderless ([`set_borderless`]).
const WM_APP_WINDOWED: u32 = 0x8000 + 0x4D;

const WM_APP_SHELL_VISUALS: u32 = 0x8000 + 0x4E;

// One title per process. Keep the name and both icon handles valid for every
// window created during that run, including swap-chain recreation.
struct WindowVisuals {
    name: String,
    small: Option<isize>,
    large: Option<isize>,
}
static WINDOW_VISUALS: OnceLock<WindowVisuals> = OnceLock::new();

pub fn set_window_visuals(
    name: &str,
    small: Option<&std::path::Path>,
    large: Option<&std::path::Path>,
) {
    WINDOW_VISUALS.get_or_init(|| {
        let icon = |path: &std::path::Path, metric| {
            // Windows drops pixels when scaling an icon resource. Filter the package
            // artwork to the shell's size first, especially the 16-pixel title icon.
            let size = unsafe { GetSystemMetrics(metric) }.max(1);
            let logo = image::open(path).ok()?;
            let scaled =
                logo.resize_exact(size as u32, size as u32, image::imageops::FilterType::Lanczos3);
            let mut png = std::io::Cursor::new(Vec::new());
            scaled.write_to(&mut png, image::ImageFormat::Png).ok()?;
            // SAFETY: Windows decodes a complete PNG already at the requested size.
            unsafe {
                CreateIconFromResourceEx(png.get_ref(), true, 0x30000, size, size, LR_DEFAULTCOLOR)
                    .ok()
                    .map(|icon| icon.0 as isize)
            }
        };
        WindowVisuals {
            name: name.to_owned(),
            small: small
                .and_then(|p| icon(p, SM_CXSMICON))
                .or_else(|| large.and_then(|p| icon(p, SM_CXSMICON))),
            large: large
                .and_then(|p| icon(p, SM_CXICON))
                .or_else(|| small.and_then(|p| icon(p, SM_CXICON))),
        }
    });
}

/// What the layer does after Alt+Enter switched the shown window, given
/// whether it is now borderless (`loader::hle`'s settings keep the mode, so the
/// menu's row shows it and the next start opens in it). Only the key calls
/// it: the menu's own switch ([`set_borderless`]) and the start's do not.
static ON_ALT_ENTER: OnceLock<fn(bool)> = OnceLock::new();

/// Sets what Alt+Enter's switch is followed by.
pub fn on_alt_enter(switched: fn(bool)) {
    let _ = ON_ALT_ENTER.set(switched);
}

/// Makes the shown window borderless over its monitor (`on`) or puts it
/// back as it was, as Alt+Enter does, on the window's own thread. False if
/// no window is shown yet.
pub fn set_borderless(on: bool) -> bool {
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd == 0 {
        return false;
    }
    let message = if on { WM_APP_BORDERLESS } else { WM_APP_WINDOWED };
    // SAFETY: a plain post to the window the swap chain was made for.
    unsafe {
        PostMessageW(
            Some(HWND(hwnd as *mut std::ffi::c_void)),
            message,
            WPARAM(0),
            LPARAM(0),
        )
        .is_ok()
    }
}

/// For the procedure of a window (the title's, through `loader::hle`, or
/// ours), before anything else sees `message`: true if it is Alt+Enter in
/// the window the picture is shown in, which then goes no further. The key
/// switches that window between how it was and a borderless window over
/// its monitor ([`switch_borderless`]). The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    if message == WM_APP_SHELL_VISUALS {
        if let Some(visuals) = WINDOW_VISUALS.get() {
            // SAFETY: on the presentation window's own thread, with process-lifetime resources.
            unsafe {
                if !visuals.name.is_empty() {
                    let title: Vec<u16> = format!("{} ({})", visuals.name, d3d12x::console::current().name())
                        .encode_utf16()
                        .chain([0])
                        .collect();
                    let _ = SetWindowTextW(HWND(hwnd), PCWSTR(title.as_ptr()));
                }
                for (kind, icon) in [(ICON_SMALL, visuals.small), (ICON_BIG, visuals.large)] {
                    if let Some(icon) = icon {
                        SendMessageW(
                            HWND(hwnd),
                            WM_SETICON,
                            Some(WPARAM(kind as usize)),
                            Some(LPARAM(icon)),
                        );
                    }
                }
            }
        }
        return true;
    }
    if message == WM_APP_BORDERLESS {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_none() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_APP_WINDOWED {
        if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    if message == WM_ACTIVATE && hwnd as usize == SHOWN_IN.load(Ordering::Acquire) {
        let topmost = WINDOWED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|w| w.hwnd == hwnd as usize && w.topmost);
        if topmost {
            let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
            let z_after = if active { HWND_TOPMOST } else { HWND_NOTOPMOST };
            // SAFETY: the shown window on its own thread; Z-order update only.
            unsafe {
                let _ = SetWindowPos(
                    HWND(hwnd),
                    Some(z_after),
                    0,
                    0,
                    0,
                    0,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER,
                );
            }
        }
        return false;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != SHOWN_IN.load(Ordering::Acquire) {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        // On the window's own thread and synchronous: the style and place
        // are changed and `WINDOWED` updated before it returns (only the
        // menu's and the start's switches are posted, as `WM_APP_*`).
        switch_borderless(HWND(hwnd));
        report_key_switch(ON_ALT_ENTER.get());
    }
    true
}

/// Gives `switched` what the window is after the key's switch: borderless
/// while [`WINDOWED`] keeps how it was before. A switch that could not be
/// made leaves `WINDOWED` as it was, so the mode reported is the unchanged
/// one and nothing new is kept.
fn report_key_switch(switched: Option<&fn(bool)>) {
    let borderless = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some();
    if let Some(switched) = switched {
        switched(borderless);
    }
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
struct Windowed {
    hwnd: usize,
    style: isize,
    ex_style: isize,
    placement: WINDOWPLACEMENT,
    topmost: bool,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);

/// What decides whether a borderless window stays a pixel short of its
/// monitor ([`Borderless::stays_short`]).
#[derive(Clone, Copy)]
struct Borderless {
    /// A swap chain bigger than the monitor or a request to disable tearing.
    composed: bool,
    /// Running under Wine ([`on_wine`]).
    wine: bool,
}

impl Borderless {
    /// Whether the window stays a pixel short of its monitor (and topmost)
    /// so that DWM keeps it in Composed Flip. Never under Wine: there is no
    /// DWM, and winex11 marks a window full-screen
    /// (`_NET_WM_STATE_FULLSCREEN`) only if it covers its whole monitor; a
    /// window a pixel short of it is not, and without a frame it is also
    /// fixed in size, which window managers float.
    fn stays_short(self) -> bool {
        !self.wine && self.composed
    }
}

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
fn switch_borderless(hwnd: HWND) {
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn; also drop HWND_TOPMOST if composed borderless set it.
            let (after, flags) = if was.topmost {
                (
                    Some(HWND_NOTOPMOST),
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
                )
            } else {
                (
                    None,
                    SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
                )
            };
            let _ = SetWindowPos(hwnd, after, 0, 0, 0, 0, flags);
            tracing::debug!("Alt+Enter: the window is back as it was");
            return;
        }
        let mut placement = WINDOWPLACEMENT {
            length: size_of::<WINDOWPLACEMENT>() as u32,
            ..Default::default()
        };
        let mut monitor = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(
                MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
                &mut monitor,
            )
            .as_bool()
        {
            tracing::warn!(
                "Alt+Enter: the window's place or its monitor is not known; the window stays as it is"
            );
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges =
            (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0
                as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let m = monitor.rcMonitor;
        // Keep composed flip on Windows when the swap chain is oversized.
        let composed = OVERSIZED_SWAPCHAIN.load(Ordering::Relaxed);
        let short = Borderless {
            composed,
            wine: on_wine(),
        }
        .stays_short();
        let borderless_h = if short {
            (m.bottom - m.top).saturating_sub(1)
        } else {
            m.bottom - m.top
        };
        // When `borderless_h` is 1 px shorter than the monitor to stay in DWM Composed Flip,
        // Windows Shell does not treat the window as fullscreen and leaves the taskbar on top.
        // Promote to HWND_TOPMOST while active (cleared on WM_ACTIVATE WA_INACTIVE for Alt+Tab).
        let z_after = if short { HWND_TOPMOST } else { HWND_TOP };
        let _ = SetWindowPos(
            hwnd,
            Some(z_after),
            m.left,
            m.top,
            m.right - m.left,
            borderless_h,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED,
        );
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Windowed {
            hwnd: hwnd.0 as usize,
            style,
            ex_style,
            placement,
            topmost: short,
        });
        tracing::debug!(
            left = m.left,
            top = m.top,
            width = m.right - m.left,
            height = m.bottom - m.top,
            "Alt+Enter: the window covers its monitor, without a frame"
        );
    }
}

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("delphinium");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("Delphinium"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[test]
#[ignore = "creates top-level Win32 windows; run in an isolated test process"]
fn presenter_skips_visible_helpers_and_selects_the_game_client() {
    fn popup(width: i32, height: i32, style: WINDOW_EX_STYLE) -> HWND {
        unsafe {
            CreateWindowExW(
                WS_EX_NOACTIVATE | style,
                w!("STATIC"),
                w!("Delphinium presenter test"),
                WS_POPUP | WS_VISIBLE,
                -30000,
                -30000,
                width,
                height,
                None,
                None,
                None,
                None,
            )
            .unwrap()
        }
    }
    let console = popup(0, 0, WINDOW_EX_STYLE(0));
    assert_ne!(title_window(), Some(console));
    let game = popup(320, 180, WINDOW_EX_STYLE(0));
    let tool = popup(640, 360, WS_EX_TOOLWINDOW);
    let small = popup(24, 24, WINDOW_EX_STYLE(0));
    assert_eq!(title_window(), Some(game));
    unsafe {
        for hwnd in [small, tool, game, console] {
            DestroyWindow(hwnd).unwrap();
        }
    }
}

#[cfg(test)]
mod alt_enter_tests {
    use std::sync::atomic::{AtomicU8, Ordering};

    use super::{WINDOWED, WINDOWPLACEMENT, Windowed, report_key_switch};

    /// What the callback was last given: 0 nothing, 1 windowed, 2 borderless.
    static GIVEN: AtomicU8 = AtomicU8::new(0);

    fn record(borderless: bool) {
        GIVEN.store(if borderless { 2 } else { 1 }, Ordering::SeqCst);
    }

    fn set_windowed(was: Option<Windowed>) {
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = was;
    }

    fn a_window_before() -> Windowed {
        Windowed {
            hwnd: 1,
            style: 0,
            ex_style: 0,
            placement: WINDOWPLACEMENT::default(),
            topmost: false,
        }
    }

    /// The callback gets the mode the window ended in: borderless after a
    /// switch to it, windowed after the way back, the unchanged mode after a
    /// switch that could not be made, and nothing is called without one.
    #[test]
    fn the_key_switch_reports_the_resulting_mode() {
        let switched: fn(bool) = record;
        // Windowed -> borderless succeeded: `WINDOWED` keeps how it was.
        set_windowed(Some(a_window_before()));
        report_key_switch(Some(&switched));
        let to_borderless = GIVEN.load(Ordering::SeqCst);
        // Borderless -> windowed succeeded: `WINDOWED` is empty again.
        set_windowed(None);
        report_key_switch(Some(&switched));
        let to_windowed = GIVEN.load(Ordering::SeqCst);
        // Windowed -> borderless failed (place or monitor unknown): still empty.
        GIVEN.store(0, Ordering::SeqCst);
        report_key_switch(Some(&switched));
        let after_failure = GIVEN.load(Ordering::SeqCst);
        // No callback registered: nothing to call.
        GIVEN.store(0, Ordering::SeqCst);
        report_key_switch(None);
        let unregistered = GIVEN.load(Ordering::SeqCst);
        set_windowed(None);
        assert_eq!(to_borderless, 2);
        assert_eq!(to_windowed, 1);
        assert_eq!(
            after_failure, 1,
            "a failed switch reports the unchanged (windowed) mode"
        );
        assert_eq!(unregistered, 0);
    }
}

#[cfg(test)]
mod presenter_window_proc_tests {
    use std::ffi::c_void;
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    use super::{
        HWND, LPARAM, LRESULT, SC_KEYMENU, SC_RESTORE, SHOWN_IN, WM_LBUTTONDOWN, WM_MOUSEMOVE,
        WM_SYSCHAR, WM_SYSCOMMAND, WM_SYSKEYDOWN, WPARAM, WindowMessageHandler,
        dispatch_presenter_message, handle_presenter_window_proc, on_presenter_message,
        window_proc,
    };

    static PRESENTER_TEST_LOCK: Mutex<()> = Mutex::new(());
    static RECORDED: Mutex<Vec<(usize, u32, usize, isize)>> = Mutex::new(Vec::new());

    fn test_handler(hwnd: *mut c_void, message: u32, wparam: usize, lparam: isize) -> bool {
        RECORDED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push((hwnd as usize, message, wparam, lparam));
        message == WM_LBUTTONDOWN
    }

    struct RestoreGuard {
        prev_handler: Option<WindowMessageHandler>,
        prev_shown_in: usize,
    }

    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let _ = on_presenter_message(self.prev_handler);
            SHOWN_IN.store(self.prev_shown_in, Ordering::Release);
            RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    #[test]
    fn presenter_window_proc_routes_messages_to_registered_handler() {
        let _lock = PRESENTER_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev_shown_in = SHOWN_IN.load(Ordering::Acquire);
        let prev_handler = on_presenter_message(None);
        let _restore = RestoreGuard {
            prev_handler,
            prev_shown_in,
        };
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        let fake_hwnd = 0x5050usize as *mut c_void;

        // With no handler installed, messages pass through unconsumed.
        assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
        assert!(!handle_presenter_window_proc(fake_hwnd, WM_LBUTTONDOWN, 1, 2));

        // Install handler and verify previous was None.
        assert!(on_presenter_message(Some(test_handler)).is_none());

        // Consumed message returns true / LRESULT(0) without touching DefWindowProcW.
        assert!(dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 0x11, 0x22));
        assert_eq!(
            window_proc(HWND(fake_hwnd), WM_LBUTTONDOWN, WPARAM(0x33), LPARAM(0x44)),
            LRESULT(0)
        );

        // Unconsumed message passes through (returns false).
        assert!(!handle_presenter_window_proc(fake_hwnd, WM_MOUSEMOVE, 0x55, 0x66));

        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![
                (0x5050, WM_LBUTTONDOWN, 0x11, 0x22),
                (0x5050, WM_LBUTTONDOWN, 0x33, 0x44),
                (0x5050, WM_MOUSEMOVE, 0x55, 0x66),
            ]
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        // SC_KEYMENU (including low-nibble modifiers) is suppressed before reaching the handler,
        // while other WM_SYSCOMMAND codes still reach the handler.
        assert_eq!(
            window_proc(
                HWND(fake_hwnd),
                WM_SYSCOMMAND,
                WPARAM(SC_KEYMENU as usize | 0x0003),
                LPARAM(0),
            ),
            LRESULT(0)
        );
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
        assert!(!handle_presenter_window_proc(
            fake_hwnd,
            WM_SYSCOMMAND,
            SC_RESTORE as usize,
            0,
        ));
        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![(0x5050, WM_SYSCOMMAND, SC_RESTORE as usize, 0)]
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();

        // Alt+Enter on SHOWN_IN takes precedence over the presenter handler,
        // while F10 (WM_SYSKEYDOWN VK_F10) falls through to the presenter handler.
        SHOWN_IN.store(fake_hwnd as usize, Ordering::Release);
        assert_eq!(
            window_proc(
                HWND(fake_hwnd),
                WM_SYSCHAR,
                WPARAM(usize::from(b'\r')),
                LPARAM(1 << 29),
            ),
            LRESULT(0)
        );
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());

        assert!(!handle_presenter_window_proc(
            fake_hwnd,
            WM_SYSKEYDOWN,
            0x79,
            1 << 29,
        ));
        assert_eq!(
            *RECORDED.lock().unwrap_or_else(|e| e.into_inner()),
            vec![(0x5050, WM_SYSKEYDOWN, 0x79, 1 << 29)]
        );

        // Swapping back to None returns the installed handler and stops dispatch.
        let removed = on_presenter_message(None);
        assert!(
            removed.is_some_and(|f| std::ptr::fn_addr_eq(f, test_handler as WindowMessageHandler))
        );
        RECORDED.lock().unwrap_or_else(|e| e.into_inner()).clear();
        assert!(!dispatch_presenter_message(fake_hwnd, WM_LBUTTONDOWN, 1, 2));
        assert!(RECORDED.lock().unwrap_or_else(|e| e.into_inner()).is_empty());
    }
}

#[cfg(test)]
mod borderless_tests {
    use super::Borderless;

    fn short(composed: bool, wine: bool) -> bool {
        Borderless { composed, wine }.stays_short()
    }

    #[test]
    fn windows_keeps_a_pixel_off_only_for_composed_flip() {
        assert!(short(true, false));
        assert!(!short(false, false));
    }

    #[test]
    fn wine_covers_its_monitor_exactly() {
        // winex11 sets _NET_WM_STATE_FULLSCREEN only for a window that
        // covers its whole monitor.
        assert!(!short(true, true));
        assert!(!short(false, true));
    }
}
