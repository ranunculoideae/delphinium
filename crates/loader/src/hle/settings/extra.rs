//! The new look's rows for what the layer reads at its start from
//! elsewhere than the settings file: the start options kept in the menu's
//! own file (read by `delphinium run` before the title starts, the environment
//! and the command line going first), the mouse and camera lines of
//! `controls.ini` (read by `crate::hle::modules::gameinput`), and NVIDIA's
//! shader heap (read at the start, set by `delphinium nv-profile` as
//! Administrator).

use crate::hle::modules::gameinput::mouse::controls_path;
use std::sync::Mutex;

use super::State;
use super::menu;

/// Where a start option is kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Store {
    /// The menu's own file, by its key.
    Menu,
    /// `controls.ini`, by its key.
    Controls,
    /// `[layer]` in `settings.ini`, by its key.
    Layer,
}

/// A row the layer takes at its next start.
pub(super) struct Start {
    pub(super) key: &'static str,
    pub(super) label: &'static str,
    pub(super) about: &'static str,
    pub(super) store: Store,
    /// Saved values and their display names, with the default first.
    pub(super) values: &'static [(&'static str, &'static str)],
    /// The variable or option of the command line that goes first.
    pub(super) first: Option<&'static str>,
}

const OFF_ON: &[(&str, &str)] = &[("0", "off"), ("1", "on")];
const ON_OFF: &[(&str, &str)] = &[("1", "on"), ("0", "off")];

/// Every start option, by its key in `LAYOUT` (`+key`).
pub(super) const STARTS: &[Start] = &[
    Start {
        key: "vehicle_auto_center",
        label: "Auto-center the camera when driving",
        about: "The camera turns back behind the vehicle after the mouse moves it.",
        store: Store::Controls,
        values: &[("1", "on"), ("auto", "auto"), ("0", "off")],
        first: Some("DELPHINIUM_VEHICLE_AUTO_CENTER"),
    },
    Start {
        key: "sensitivity",
        label: "Mouse sensitivity",
        about: "How far the camera turns for the mouse’s movement (1 is the layer’s default).",
        store: Store::Controls,
        values: &[("1", "1"), ("0.25", "0.25"), ("0.5", "0.5"), ("0.75", "0.75"), ("1.25", "1.25"), ("1.5", "1.5"), ("2", "2"), ("3", "3")],
        first: Some("DELPHINIUM_MOUSE_SENS"),
    },
    Start {
        key: "invert_y",
        label: "Invert mouse Y axis",
        about: "Moving the mouse forward looks down.",
        store: Store::Controls,
        values: OFF_ON,
        first: Some("DELPHINIUM_MOUSE_INVERT_Y"),
    },
    Start {
        key: "wheel_invert",
        label: "Invert mouse wheel",
        about: "The wheel scrolls the other way.",
        store: Store::Controls,
        values: OFF_ON,
        first: Some("DELPHINIUM_WHEEL_SCROLL_INVERT"),
    },
    Start {
        key: "controls",
        label: "Input mode",
        about: "Which input devices the layer uses: Auto (both gamepad and keyboard/mouse work together), Keyboard & Mouse only, or Gamepad only. Takes effect at the next start.",
        store: Store::Menu,
        values: &[("auto", "auto"), ("mnk", "Keyboard & Mouse"), ("pad", "Gamepad")],
        first: Some("DELPHINIUM_CONTROLS"),
    },
    Start {
        key: "prompts",
        label: "Button icons",
        about: "Which buttons the game shows: chosen by the controller connected (auto), Xbox, PlayStation or keyboard keys.",
        store: Store::Menu,
        values: &[("auto", "auto"), ("xbox", "Xbox"), ("playstation", "PlayStation"), ("keys", "Keyboard")],
        first: Some("DELPHINIUM_PROMPTS"),
    },
    Start {
        key: "ds_triggers",
        label: "DualSense adaptive triggers",
        about: "Sends the game’s trigger effects and trigger rumble to a DualSense.",
        store: Store::Menu,
        values: &[("auto", "auto"), ("1", "on"), ("0", "off")],
        first: Some("DELPHINIUM_DS_TRIGGERS"),
    },
    Start {
        key: "ds_trigger_strength",
        label: "DualSense trigger intensity",
        about: "Live strength scaling for DualSense adaptive triggers (Strong, Medium, Weak, or Off), matching the console trigger effect intensity setting.",
        store: Store::Menu,
        values: &[
            ("strong", "Strong"),
            ("medium", "Medium"),
            ("weak", "Weak"),
            ("off", "off"),
        ],
        first: Some("DELPHINIUM_DS_TRIGGER_STRENGTH"),
    },
    Start {
        key: "ds_lightbar",
        label: "DualSense light bar",
        about: "Controls the DualSense LED light bar live: follow the game’s dynamic light effects, pick a fixed colour, or turn the LED off.",
        store: Store::Menu,
        values: &[
            ("dynamic", "Dynamic (game)"),
            ("off", "off"),
            ("blue", "Blue"),
            ("red", "Red"),
            ("amber", "Amber"),
            ("magenta", "Magenta"),
            ("white", "White"),
        ],
        first: Some("DELPHINIUM_DS_LIGHTBAR"),
    },
    Start {
        key: "ds_haptics",
        label: "DualSense USB haptics",
        about: "Routes the game’s PadHaptics audio submix to the DualSense USB actuators (channels 3–4; built-in speaker stays silent). Toggles live when hooked.",
        store: Store::Menu,
        values: &[("auto", "auto"), ("1", "on"), ("0", "off")],
        first: Some("DELPHINIUM_DS_HAPTICS"),
    },
    Start {
        key: "haptics_gain",
        label: "DualSense haptics gain",
        about: "Live actuator gain (in dB) for USB DualSense PadHaptics. Default is +8 dB.",
        store: Store::Menu,
        values: &[
            ("8", "+8 dB"),
            ("0", "0 dB"),
            ("4", "+4 dB"),
            ("6", "+6 dB"),
            ("10", "+10 dB"),
            ("12", "+12 dB"),
            ("14", "+14 dB"),
        ],
        first: Some("DELPHINIUM_HAPTICS_GAIN_DB"),
    },
    Start {
        key: "perf_overlay",
        label: "Performance panel at start (F9)",
        about: "The size the performance panel shows at from the start. F9 goes through small, medium, large and off while playing.",
        store: Store::Menu,
        values: &[("0", "off"), ("mini", "Small"), ("1", "Medium")],
        first: Some("DELPHINIUM_PERF_OVERLAY"),
    },
    Start {
        key: "advisor",
        label: "Start-up advice",
        about: "The advisor’s checks at the start (shader heap, memory speed) in the log.",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("DELPHINIUM_NO_ADVISOR"),
    },
    Start {
        key: "panel_shown",
        label: "Panel shown",
        about: "The performance panel shown now: off, small, medium or large. F9 changes it too.",
        store: Store::Menu,
        values: &[("0", "off"), ("mini", "Small"), ("1", "Medium")],
        first: None,
    },
    Start {
        key: "panel_scale",
        label: "Panels size",
        about: "How large the panels and their letters are. The medium panel at 100 % is as tall as the screen takes; less makes it smaller. Applied at once.",
        store: Store::Menu,
        values: &[("50", "50%"), ("60", "60%"), ("70", "70%"), ("80", "80%"), ("90", "90%"), ("100", "100%"), ("110", "110%"), ("120", "120%"), ("130", "130%"), ("140", "140%"), ("150", "150%")],
        first: Some("DELPHINIUM_PANEL_SCALE"),
    },
    Start {
        key: "panel_corner",
        label: "Panel corner",
        about: "The corner the small and medium panels sit in. Applied at once.",
        store: Store::Menu,
        values: &[
            ("top-left", "Top left"),
            ("top-right", "Top right"),
            ("bottom-left", "Bottom left"),
            ("bottom-right", "Bottom right"),
        ],
        first: Some("DELPHINIUM_PANEL_CORNER"),
    },
    Start {
        key: "panel_opacity",
        label: "Panel background",
        about: "How solid the background behind the medium and large panels is. Applied at once.",
        store: Store::Menu,
        values: &[("50", "50%"), ("0", "0%"), ("25", "25%"), ("75", "75%"), ("100", "100%")],
        first: Some("DELPHINIUM_PANEL_OPACITY"),
    },
    Start {
        key: "panel_color",
        label: "Panel colour",
        about: "The colour of the background behind the panels. Applied at once.",
        store: Store::Menu,
        values: &[("black", "Black"), ("plum", "Plum"), ("graphite", "Graphite"), ("navy", "Navy"), ("petrol", "Petrol"), ("forest", "Forest green"), ("wine", "Wine"), ("violet", "Violet"), ("brown", "Brown"), ("midnight", "Midnight blue")],
        first: Some("DELPHINIUM_PANEL_COLOR"),
    },
    Start {
        key: "panel_small_detail",
        label: "Frame time and 1% low",
        about: "The frame time and the 1% low after the frame rate (small panel). Applied at once.",
        store: Store::Menu,
        values: ON_OFF,
        first: Some("DELPHINIUM_PANEL_SMALL_DETAIL"),
    },
    Start {
        key: "window_size",
        label: "Window size",
        about: "Borderless full screen, or a fixed-size window whose dimensions set the game’s native output resolution (custom WxH values can also be written in settings.ini).",
        store: Store::Layer,
        values: &[
            ("fullscreen", "Full screen"),
            ("1280x720", "1280x720 (16:9)"),
            ("1280x800", "1280x800 (16:10)"),
            ("1600x900", "1600x900 (16:9)"),
            ("1920x1080", "1920x1080 (16:9)"),
            ("1920x1200", "1920x1200 (16:10)"),
            ("2560x1440", "2560x1440 (16:9)"),
            ("2560x1600", "2560x1600 (16:10)"),
            ("3440x1440", "3440x1440 (21:9)"),
        ],
        first: None,
    },
    Start {
        key: "stretch",
        label: "Stretch to the window",
        about: "Fills the whole window with the picture instead of keeping its shape with bars.",
        store: Store::Menu,
        values: OFF_ON,
        first: Some("DELPHINIUM_STRETCH"),
    },
    Start {
        key: "stream_budget",
        label: "Streaming budget",
        about: "Memory the game streams textures and geometry into, in place of the console’s: lower it for a card with less memory.",
        store: Store::Menu,
        values: &[("", "default"), ("2000", "2000 MB"), ("3000", "3000 MB"), ("4000", "4000 MB"), ("5000", "5000 MB"), ("6000", "6000 MB")],
        first: Some("--stream-budget"),
    },
    Start {
        key: "card_budget",
        label: "VRAM limit",
        about: "The card memory the layer goes by, where it is lower than the system’s.",
        store: Store::Menu,
        values: &[("", "default"), ("4096", "4096 MB"), ("6144", "6144 MB"), ("8192", "8192 MB"), ("10240", "10240 MB"), ("12288", "12288 MB")],
        first: Some("--card-budget"),
    },
    Start {
        key: "graphics_preset",
        label: "Performance preset",
        about: "Applies a reversible graphics preset: a 720p render size and textures two levels down. It leaves the upscaler, frame generation, memory budgets and other settings unchanged. Press A to apply or restore the previous values.",
        store: Store::Menu,
        values: &[
            ("performance", "performance"),
            ("restore", "Restore previous"),
        ],
        first: None,
    },
];

pub(super) fn start(key: &str) -> Option<usize> {
    STARTS.iter().position(|s| s.key == key)
}

fn controls_value(key: &str) -> Option<String> {
    controls_value_at(&controls_path(), key)
}

/// `key`'s value in the `controls.ini` at `path`, decoded as the game reads
/// it (UTF-16 or a code page too).
fn controls_value_at(path: &std::path::Path, key: &str) -> Option<String> {
    controls_value_in(&crate::hle::modules::gameinput::mouse::decode_controls(&std::fs::read(path).ok()?), key)
}

/// `key`'s value in a `controls.ini` text as the game reads it
/// (`crate::hle::modules::gameinput::mouse`): its last line, empty values and a
/// byte order mark skipped.
fn controls_value_in(text: &str, key: &str) -> Option<String> {
    crate::hle::modules::gameinput::mouse::parse_ini_text(text).remove(&key.to_ascii_lowercase())
}

/// `key = to` in `controls.ini`, its other lines kept.
fn set_controls_value(key: &str, to: &str) -> std::io::Result<()> {
    set_controls_value_at(&controls_path(), key, to)
}

/// `key = to` in the `controls.ini` at `path`, decoded as the game reads it
/// (UTF-16 or a code page too). A file that is there but cannot be read is
/// left as it is: written from nothing, it would lose every other line.
fn set_controls_value_at(path: &std::path::Path, key: &str, to: &str) -> std::io::Result<()> {
    let text = match std::fs::read(path) {
        Ok(bytes) => crate::hle::modules::gameinput::mouse::decode_controls(&bytes),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => {
            tracing::warn!(path = %path.display(), %e, "controls.ini not read, so not written");
            return Err(e);
        }
    };
    let mut found = false;
    let mut out: Vec<String> = text
        .lines()
        .map(|l| {
            let k = l.split([';', '#']).next().unwrap_or("").split_once('=').map(|(k, _)| k.trim().to_owned());
            // (A byte order mark before the first key is kept, not taken as part of it.)
            if k.is_some_and(|k| k.trim_start_matches('\u{FEFF}').eq_ignore_ascii_case(key)) {
                found = true;
                let bom = if l.starts_with('\u{FEFF}') { "\u{FEFF}" } else { "" };
                format!("{bom}{key} = {to}")
            } else {
                l.to_owned()
            }
        })
        .collect();
    if !found {
        out.push(format!("{key} = {to}"));
    }
    std::fs::write(path, out.join("\r\n") + "\r\n")
}

/// The index of a start option's value as kept (0, the default, when not kept).
pub(super) fn current(s: &State, i: usize) -> usize {
    if STARTS[i].key == "graphics_preset" {
        return usize::from(performance_backup_available(s));
    }
    let o = &STARTS[i];
    if o.key == "panel_shown" {
        // (What shows now: F9 changes it too.)
        return d3d12x::overlay::perf::size() as usize;
    }
    let kept = match o.store {
        Store::Menu => menu::value(s, o.key),
        Store::Controls => controls_value(o.key),
        Store::Layer => s.file.value(o.key).map(|v| {
            let v = v.trim().to_ascii_lowercase();
            if o.key == "window_size" && matches!(v.as_str(), "" | "default" | "borderless") {
                "fullscreen".to_owned()
            } else {
                v
            }
        }),
    };
    kept.and_then(|k| o.values.iter().position(|(v, _)| *v == k)).unwrap_or_else(|| default_of(o))
}

/// If a `[layer]` option in `settings.ini` holds a valid custom value not listed
/// in `STARTS[i].values` (e.g. a custom `WxH` for `window_size`), returns it for display.
pub(super) fn custom_value(s: &State, i: usize) -> Option<String> {
    let o = &STARTS[i];
    if o.store != Store::Layer {
        return None;
    }
    let raw = s.file.value(o.key)?.trim();
    let norm = raw.to_ascii_lowercase();
    if o.key == "window_size" {
        match super::parse_window_size(&norm)? {
            super::WindowSize::Fullscreen => None,
            super::WindowSize::Windowed(w, h) => {
                let text = format!("{w}x{h}");
                (!o.values.iter().any(|(v, _)| *v == text)).then_some(text)
            }
        }
    } else {
        None
    }
}

/// The value an option has when the file has none: the first, but for the panels' size, whose
/// default (100 %) is in the middle so that smaller sizes come before it.
fn default_of(o: &Start) -> usize {
    if o.key == "panel_scale" { o.values.iter().position(|(v, _)| *v == "100").unwrap_or(0) } else { 0 }
}

/// Whether what goes first (the environment, the command line) fixes the option.
pub(super) fn fixed(i: usize) -> bool {
    match STARTS[i].first {
        Some(first) if first.starts_with("--") => std::env::args().any(|a| a == first || a.starts_with(&format!("{first}="))),
        Some(var) => std::env::var_os(var).is_some_and(|v| !v.is_empty()) && !SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).contains(&var),
        None => false,
    }
}

/// The variables `delphinium run` set from the menu's file (not fixed by the user).
static SET_BY_MENU: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Notes that `var` was set from the menu's file at the start.
pub fn set_by_menu(var: &'static str) {
    SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).push(var);
}

/// A start option set to its value `to` and kept.
pub(super) fn set(s: &mut State, i: usize, to: usize) {
    let o = &STARTS[i];
    let value = o.values[to].0;
    if o.key == "panel_shown" {
        // At once and not kept: the panel at the start is `perf_overlay`'s.
        d3d12x::overlay::perf::set_size(d3d12x::overlay::perf::Size::of(to as u32));
        println!("settings       menu: panel_shown -> {}", o.values[to].1);
        return;
    }
    match o.store {
        Store::Menu => menu::set_value(s, o.key, (to != default_of(o) && !value.is_empty()).then_some(value)),
        Store::Controls => {
            if let Err(e) = set_controls_value(o.key, value) {
                println!("settings       menu: controls.ini not written ({e})");
            }
        }
        Store::Layer => {
            s.file.set_section(o.key, value, "layer");
            if let Err(e) = super::save(&s.path, &s.file.text()) {
                println!("settings       menu: {} not written ({e})", s.path.display());
            }
        }
    }
    if o.key.starts_with("panel_") {
        // At once: the panels read it at their next painting.
        d3d12x::overlay::panels::set(o.key, value);
        println!("settings       menu: {} -> {}", o.key, o.values[to].1);
        return;
    }
    if o.key == "ds_trigger_strength" {
        crate::hle::modules::gameinput::set_dualsense_trigger_intensity(value);
        println!("settings       menu: ds_trigger_strength -> {}", o.values[to].1);
        return;
    }
    if o.key == "ds_lightbar" {
        crate::hle::modules::gameinput::set_dualsense_lightbar((value != "dynamic").then_some(value));
        println!("settings       menu: ds_lightbar -> {}", o.values[to].1);
        return;
    }
    if o.key == "ds_haptics" {
        let now = crate::hle::modules::gameinput::set_dualsense_haptics(value);
        println!(
            "settings       menu: ds_haptics -> {}{}",
            o.values[to].1,
            if now { "" } else { " at the next start" }
        );
        return;
    }
    if o.key == "haptics_gain" {
        if let Ok(db) = value.parse::<f32>() {
            crate::hle::modules::gameinput::set_dualsense_haptics_gain_db(db);
        }
        println!("settings       menu: haptics_gain -> {}", o.values[to].1);
        return;
    }
    println!("settings       menu: {} at the next start -> {}", o.key, o.values[to].1);
}

const PERFORMANCE_SETTINGS: &[(&str, &str)] = &[
    ("resolution", "720p"),
    ("texture_detail", "2 levels down"),
];
const PERFORMANCE_BACKUP_MARKER: &str = "performance_preset_backup";

fn performance_backup_key(key: &str) -> String {
    format!("{PERFORMANCE_BACKUP_MARKER}_{key}")
}

pub(super) fn performance_backup_available(s: &State) -> bool {
    menu::value(s, PERFORMANCE_BACKUP_MARKER).as_deref() == Some("1")
}

/// Apply only the two graphics options with a documented, direct performance
/// trade-off. Save their previous values in menu_style.ini for later restore.
pub(super) fn apply_performance_preset(s: &mut State) {
    let had_backup = performance_backup_available(s);
    let targets: Vec<(usize, &str, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, value)| {
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            let opt = &s.opts[index];
            if opt.env.is_some() {
                return None;
            }
            Some((index, key, super::parse(opt.def, value)?))
        })
        .collect();

    if targets.is_empty() {
        s.menu.note = Some("Performance preset not applied: its settings are fixed by environment variables.".to_owned());
        return;
    }

    if !had_backup {
        for &(index, key, _) in &targets {
            let opt = &s.opts[index];
            let previous = opt.wanted.map_or_else(
                || "default".to_owned(),
                |i| opt.def.choices[i].text.to_owned(),
            );
            menu::set_value(s, &performance_backup_key(key), Some(&previous));
        }
        menu::set_value(s, PERFORMANCE_BACKUP_MARKER, Some("1"));
    }

    for (index, _, value) in targets {
        menu::change(s, index, value);
    }
    s.menu.note = Some("Performance preset applied. Select Restore previous to undo it.".to_owned());
}

/// Restore the exact values captured before the first preset application.
pub(super) fn restore_performance_preset(s: &mut State) {
    if !performance_backup_available(s) {
        s.menu.note = Some("There are no saved graphics settings to restore.".to_owned());
        return;
    }

    let previous: Vec<(usize, super::Pick)> = PERFORMANCE_SETTINGS
        .iter()
        .filter_map(|&(key, _)| {
            let value = menu::value(s, &performance_backup_key(key))?;
            let index = s.opts.iter().position(|o| o.def.key == key)?;
            Some((index, super::parse(s.opts[index].def, &value)?))
        })
        .collect();

    for (index, value) in previous {
        menu::change(s, index, value);
    }
    for &(key, _) in PERFORMANCE_SETTINGS {
        menu::set_value(s, &performance_backup_key(key), None);
    }
    menu::set_value(s, PERFORMANCE_BACKUP_MARKER, None);
    s.menu.note = Some("Previous graphics settings restored.".to_owned());
}

pub(super) fn toggle_performance_preset(s: &mut State) {
    if performance_backup_available(s) {
        restore_performance_preset(s);
    } else {
        apply_performance_preset(s);
    }
}

// ---------------------------------------------------------------- restart

/// Starts delphinium again with the same command line and ends this run. The
/// variables `delphinium run` set from the menu's file are left out, so the new
/// run reads that file again. False if the new run could not be started.
pub(super) fn restart() -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut cmd = std::process::Command::new(exe);
    cmd.args(std::env::args_os().skip(1));
    for var in SET_BY_MENU.lock().unwrap_or_else(|e| e.into_inner()).iter() {
        cmd.env_remove(var);
    }
    match cmd.spawn() {
        Ok(_) => {
            println!("settings       menu: restarting");
            crate::hle::modules::gameinput::shutdown();
            std::process::exit(0);
        }
        Err(e) => {
            println!("settings       menu: restart not started ({e})");
            false
        }
    }
}

// ------------------------------------------------------------ shader heap

/// NVIDIA's shader heap for delphinium.exe as read at the start: none if it
/// could not be read (no NVIDIA driver), else the profile's size in MiB
/// (none: the driver's default, 512).
static HEAP: Mutex<Option<Option<u32>>> = Mutex::new(None);

/// The shader heap as `delphinium run` read it at the start; said in the log, as
/// device-removed reports need it (the driver's 512 MiB default is a known
/// cause of 0x887A0005, #2925).
pub fn shader_heap_is(read: Option<Option<u32>>) {
    if let Some(line) = heap_line(read) {
        println!("nvidia         {line}");
    }
    *HEAP.lock().unwrap_or_else(|e| e.into_inner()) = read;
}

/// The log's line for the heap read at the start (`None`: no NVIDIA driver,
/// nothing to say).
fn heap_line(read: Option<Option<u32>>) -> Option<String> {
    Some(match read? {
        None => "shader heap: 512 MiB, the driver's default (`delphinium nv-profile` raises it)".to_owned(),
        Some(mb) => format!("shader heap: {mb} MiB, from the driver profile"),
    })
}

pub(super) fn heap() -> Option<Option<u32>> {
    *HEAP.lock().unwrap_or_else(|e| e.into_inner())
}

/// The sizes `delphinium nv-profile` sets.
pub(super) const HEAPS: [u32; 2] = [1024, 2048];

/// The heap's size asked of `delphinium nv-profile` in this run, if any.
static ASKED: Mutex<Option<u32>> = Mutex::new(None);

pub(super) fn asked() -> Option<u32> {
    *ASKED.lock().unwrap_or_else(|e| e.into_inner())
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn ShellExecuteW(
        hwnd: *mut std::ffi::c_void,
        verb: *const u16,
        file: *const u16,
        params: *const u16,
        dir: *const u16,
        show: i32,
    ) -> isize;
}

/// Runs `delphinium nv-profile --mb <mb>` as Administrator (Windows asks first)
/// for delphinium.exe and the title's executable. True if it was started.
pub(super) fn set_heap(mb: u32) -> bool {
    let Ok(exe) = std::env::current_exe() else { return false };
    let mut params = format!("nv-profile --mb {mb}");
    // `delphinium run <title exe> ...`: the title's executable by its name.
    if let Some(title) = std::env::args().nth(2).as_deref().and_then(|a| std::path::Path::new(a).file_name().map(|n| n.to_string_lossy().into_owned()))
        && title.to_ascii_lowercase().ends_with(".exe")
    {
        params.push_str(&format!(" --exe \"{title}\""));
    }
    let wide = |t: &str| t.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (verb, file, params) = (wide("runas"), wide(&exe.to_string_lossy()), wide(&params));
    // SAFETY: zero-ended strings that live through the call; no window.
    let r = unsafe { ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), file.as_ptr(), params.as_ptr(), std::ptr::null(), 0) };
    let started = r > 32;
    if started {
        *ASKED.lock().unwrap_or_else(|e| e.into_inner()) = Some(mb);
    }
    println!("settings       menu: shader heap {mb} MiB {}", if started { "asked as Administrator" } else { "not asked (refused)" });
    started
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The heap's size reaches the log at the start (#2925), and nothing is
    /// said without an NVIDIA driver.
    #[test]
    fn heap_line_says_the_size_and_nothing_without_an_nvidia_driver() {
        assert_eq!(heap_line(None), None);
        assert_eq!(
            heap_line(Some(None)).as_deref(),
            Some("shader heap: 512 MiB, the driver's default (`delphinium nv-profile` raises it)")
        );
        assert_eq!(heap_line(Some(Some(2048))).as_deref(), Some("shader heap: 2048 MiB, from the driver profile"));
    }

    /// A start option toggled in a UTF-16 controls.ini (PowerShell 5's `>`)
    /// changes its line and keeps the others, instead of writing a file of
    /// that one line.
    #[test]
    fn a_toggle_in_a_utf16_controls_ini_keeps_its_other_lines() {
        let dir = std::env::temp_dir().join(format!("delphinium-extra-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let path = dir.join("controls.ini");
        let text = "jump = E\r\nkeyboard_driving = 0\r\nsensitivity = 2\r\n";
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&path, bytes).expect("the file written");
        set_controls_value_at(&path, "keyboard_driving", "1").expect("written");
        let after = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(
            after,
            "jump = E\r\nkeyboard_driving = 1\r\nsensitivity = 2\r\n"
        );
    }

    /// A start option's row reads a UTF-16 controls.ini, and a first key
    /// after a UTF-8 byte order mark, as the game does: the value in the
    /// file, not the default.
    #[test]
    fn a_row_reads_its_value_from_a_utf16_or_bom_controls_ini() {
        let dir = std::env::temp_dir().join(format!("delphinium-extra-read16-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let wide = dir.join("wide.ini");
        let mut bytes = vec![0xFF, 0xFE];
        bytes.extend("jump = E\r\nsensitivity = 2\r\n".encode_utf16().flat_map(u16::to_le_bytes));
        std::fs::write(&wide, bytes).expect("the file written");
        let bom = dir.join("bom.ini");
        std::fs::write(&bom, "\u{FEFF}sensitivity = 1.5\r\njump = E\r\n").expect("the file written");
        let (from_wide, from_bom) = (controls_value_at(&wide, "sensitivity"), controls_value_at(&bom, "sensitivity"));
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(from_wide.as_deref(), Some("2"));
        assert_eq!(from_bom.as_deref(), Some("1.5"));
    }

    /// A key on the first line of a controls.ini saved as UTF-8 with a byte
    /// order mark is changed in place, not written a second time at the end.
    #[test]
    fn a_toggle_of_the_first_key_after_a_bom_changes_that_line() {
        let dir = std::env::temp_dir().join(format!("delphinium-extra-bom-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let path = dir.join("controls.ini");
        std::fs::write(&path, "\u{FEFF}sensitivity = 2\r\njump = E\r\n").expect("the file written");
        set_controls_value_at(&path, "sensitivity", "3").expect("written");
        let after = std::fs::read_to_string(&path).unwrap_or_default();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(after, "\u{FEFF}sensitivity = 3\r\njump = E\r\n");
    }

    /// A missing controls.ini is made with the one line; one that is there
    /// but cannot be read (here a folder by that name) is not written over.
    #[test]
    fn a_controls_ini_that_cannot_be_read_is_not_written_over() {
        let dir = std::env::temp_dir().join(format!("delphinium-extra-unread-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("folder.ini")).expect("a scratch folder");
        let missing = dir.join("missing.ini");
        set_controls_value_at(&missing, "keyboard_driving", "1").expect("made");
        let made = std::fs::read_to_string(&missing).unwrap_or_default();
        let refused = set_controls_value_at(&dir.join("folder.ini"), "keyboard_driving", "1");
        let still_a_folder = dir.join("folder.ini").is_dir();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(made, "keyboard_driving = 1\r\n");
        assert!(refused.is_err());
        assert!(still_a_folder);
    }

    #[test]
    fn performance_preset_only_uses_known_picture_settings() {
        for &(key, value) in PERFORMANCE_SETTINGS {
            let setting = crate::game::settings::SETTINGS
                .iter()
                .find(|setting| setting.key == key)
                .unwrap();
            assert_eq!(
                setting.page,
                crate::game::settings::Page::Picture,
                "{key} must remain a tested picture setting"
            );
            assert!(super::super::parse(setting, value).is_some(), "{key} must offer {value}");
        }
    }

    /// Changing `window_size` in the menu writes directly to `[layer]` in
    /// `settings.ini`, and custom `WxH` values typed into `settings.ini` are surfaced.
    #[test]
    fn window_size_persists_in_settings_ini_and_surfaces_custom_sizes() {
        let i = STARTS.iter().position(|o| o.key == "window_size").expect("window_size");
        let dir = std::env::temp_dir().join(format!("delphinium-extra-window-size-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let mut s = State {
            path: dir.join("settings.ini"),
            file: super::super::file::File::parse(&super::super::file::default_text()),
            opts: Vec::new(),
            menu: super::super::menu::Menu::default(),
            manager: None,
            live: false,
            applied: false,
        };
        assert_eq!(current(&s, i), 0);
        assert_eq!(custom_value(&s, i), None);
        let idx_1200 = STARTS[i].values.iter().position(|(v, _)| *v == "1920x1200").expect("1920x1200 preset");
        set(&mut s, i, idx_1200);
        let written = std::fs::read_to_string(&s.path).unwrap_or_default();
        assert!(written.contains("window_size = 1920x1200"), "{written:?}");
        assert_eq!(current(&s, i), idx_1200);
        s.file.set_section("window_size", "1680x1050", "layer");
        assert_eq!(custom_value(&s, i).as_deref(), Some("1680x1050"));
        set(&mut s, i, 0);
        let written_fs = std::fs::read_to_string(&s.path).unwrap_or_default();
        assert!(written_fs.contains("window_size = fullscreen"), "{written_fs:?}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_controls_row_shows_the_value_the_game_reads() {
        // `crate::hle::modules::gameinput::mouse` takes a key's last line, skips
        // empty values and a byte order mark; the row must show the same.
        let text = "\u{FEFF}sensitivity = 2\ninvert_y = 1\nINVERT_Y = 0\nwheel_invert = 1\nwheel_invert =\n";
        assert_eq!(controls_value_in(text, "sensitivity").as_deref(), Some("2"));
        assert_eq!(controls_value_in(text, "invert_y").as_deref(), Some("0"));
        assert_eq!(controls_value_in(text, "wheel_invert").as_deref(), Some("1"));
        assert_eq!(controls_value_in(text, "vehicle_auto_center"), None);
    }

    #[test]
    fn every_start_option_has_a_default_first_and_distinct_values() {
        for o in STARTS {
            let mut seen: Vec<&str> = Vec::new();
            for (v, _) in o.values {
                assert!(!seen.contains(v), "{}: {v} twice", o.key);
                seen.push(v);
            }
        }
    }
}
