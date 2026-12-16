//! The layer's settings for the title (`crate::game::settings`): the
//! settings file beside the saves, the values it gives put into the
//! title's settings blocks at the title's own points, and the menu over
//! the game that changes them (F10, [`input`]).
//!
//! How a value reaches the title: at the entry of every
//! `frame_settings_mgr_apply` ([`applying`]), the block the title is about
//! to make current gets every value of ours, so the boot apply has them
//! before anything reads them. What this run puts in is fixed at the start
//! for an option that takes effect at the next start. An option that takes
//! effect while the title runs is changed the way the title's menu pages
//! change a setting: at the entry of the condition of the settings
//! manager's update ([`asking`]), which the title asks every frame, a copy
//! of the current block with the new value goes to the manager's set. The set keeps it as
//! pending, which the update then commits through the apply, or, for a
//! field of the title's restart list, as restart-pending with a frame
//! reset asked for, which the render thread commits at its next frame
//! boundary before it makes the renderer's resources again
//! (`crate::game::settings::When::Reset`).

mod extra;
mod file;
mod look;
mod menu;
mod share;

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering};

use crate::game::hooks::SettingsManager;
use crate::game::settings::{BLOCK_SIZE, Kind, OUTPUT_AT, RATIOS, SCALING_MODE_AT, SETTINGS, Setting, Target, When};

pub use menu::{
    BACK, CONFIRM, DOWN, FIRST_PERSON, LEFT, NEXT_PAGE, PREV_PAGE, RESET, RESET_ALL, RIGHT, TOGGLE, UP, from_pad,
    input_with_state, is_open,
};
#[cfg(test)]
pub(crate) use menu::{SWALLOW_MAX, Swallow};

/// An option's value: one of its choices, or `None`, the title's own (the
/// layer's, for one of the layer's options).
type Pick = Option<usize>;

struct Opt {
    def: &'static Setting,
    /// The file's value.
    wanted: Pick,
    /// What this run puts into the title: the file's value at the start for
    /// an option that takes effect at the next start, the last one given to
    /// the title for one that takes effect at once.
    running: Pick,
    /// A change of an option that takes effect at once, waiting for the
    /// manager's next update.
    queued: Option<Pick>,
    /// The title's own value as its blocks carry it where ours is not in
    /// them (read at its first apply for every option).
    title: Option<f64>,
    /// The environment's value, when a variable fixes the option: its text
    /// and the number.
    env: Option<(String, f64)>,
}

impl Opt {
    /// The number this run writes, if any.
    fn written(&self) -> Option<f64> {
        self.env
            .as_ref()
            .map(|e| e.1)
            .or_else(|| self.running.map(|i| self.def.choices[i].value))
    }

    /// When a change takes effect in this run. One of the layer's own
    /// options does not go through the title's settings manager.
    fn when(&self, live: bool) -> When {
        match self.def.when {
            _ if matches!(self.def.target, Target::HudScale) => {
                if d3d12x::hud_layout::live() {
                    When::Reset
                } else {
                    When::Start("the experimental HUD frame reset is unavailable")
                }
            }
            When::Now | When::Reset if !live && self.def.target.in_block() => {
                When::Start("no hook of the condition of the settings manager's update")
            }
            When::Reset if matches!(self.def.target, Target::Upscaler | Target::RenderHeight) && !d3d12x::dlss::live() => {
                When::Start("neither DLSS nor FSR is there, or no hook of the title's frame reset")
            }
            w => w,
        }
    }

    fn text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => match self.title {
                Some(v) => format!("title ({})", self.number(v)),
                None => "title".to_owned(),
            },
        }
    }

    /// Display text for the F10 overlay menu.
    fn display_text(&self, pick: Pick) -> String {
        match pick {
            Some(i) => self.def.choices[i].text.to_owned(),
            None if let Some(ours) = self.def.target.layer_default() => format!("default ({ours})"),
            None => {
                let title_word = "title";
                match self.title {
                    Some(v) => format!("{title_word} ({})", self.number(v)),
                    None => title_word.to_owned(),
                }
            }
        }
    }

    /// A number as its choice's text if one has it.
    fn number(&self, v: f64) -> String {
        if let Some(c) = self.def.choices.iter().find(|c| (c.value - v).abs() < 1e-4) {
            return c.text.to_owned();
        }
        let t = format!("{v:.3}");
        t.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

struct State {
    path: PathBuf,
    file: file::File,
    opts: Vec<Opt>,
    menu: menu::Menu,
    /// The title's settings manager as the hooks found it, and whether its
    /// update is hooked (changes at once).
    manager: Option<&'static SettingsManager>,
    live: bool,
    /// The title's first apply was seen.
    applied: bool,
}

static STATE: Mutex<Option<State>> = Mutex::new(None);
/// A change waits for the manager's update: the one thing the update's
/// hook reads while none does.
static QUEUED: AtomicBool = AtomicBool::new(false);
/// The title's settings manager update's condition was hooked: a change
/// made while the title runs takes effect at once, and [`asking`] runs
/// every frame (the LOD scale's hold rides on it).
static LIVE: AtomicBool = AtomicBool::new(false);
/// The world LOD scale the `lod_scale` option asked for, as f32 bits (`0` =
/// nothing asked): the title's LOD start-up stores 1.0 over it and a
/// subsystem init 0.0, and its per-frame consumer divides by it, so
/// [`lod_scale_once`] puts the asked value back.
static LOD_WANT: AtomicU32 = AtomicU32::new(0);
/// Where the title keeps that scale in the image (the table's global; `0`
/// until `apps/delphinium` `hooks.rs` `lod_scale` installed it).
static LOD_SCALE_AT: AtomicUsize = AtomicUsize::new(0);
/// Corrections said so far, to the log's sixteen lines a run.
static LOD_SAID: AtomicU8 = AtomicU8::new(0);
/// The title's output this run, the display's ([`output`]).
static OUTPUT: OnceLock<(u32, u32)> = OnceLock::new();
/// The render height asked (`resolution`), 0 for the default.
static ASKED_HEIGHT: AtomicU32 = AtomicU32::new(0);
/// The title's own scaling mode, as its first apply has it ([`applying`]);
/// `u32::MAX` before.
static TITLE_MODE: AtomicU32 = AtomicU32::new(u32::MAX);
/// Whether the F10 settings menu overlay is currently open (lock-free read).
static MENU_OPEN: AtomicBool = AtomicBool::new(false);

pub(super) fn menu_open() -> bool {
    MENU_OPEN.load(Ordering::Relaxed)
}

pub(super) fn set_menu_open(open: bool) {
    MENU_OPEN.store(open, Ordering::Relaxed);
}

#[cfg(test)]
pub(crate) fn set_menu_open_for_test(open: bool) {
    set_menu_open(open);
}

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// A render height's text: `4k` and an output size of the files before
/// (`3440x1440`) as their height (`1440p`).
fn render_height_alias(text: &str) -> String {
    let t = text.trim();
    match t.to_ascii_lowercase().split_once('x') {
        _ if t.eq_ignore_ascii_case("4k") => "2160p".to_owned(),
        Some((_, h)) => format!("{h}p"),
        None => t.to_owned(),
    }
}

/// The choice of `s` whose text is `value` (any case) or whose number it
/// is; `Some(None)` for `default`, `None` if it is neither.
fn parse(s: &Setting, value: &str) -> Option<Pick> {
    if value.eq_ignore_ascii_case("default") {
        return Some(None);
    }
    let lookup = if s.target == Target::RenderHeight {
        render_height_alias(value)
    } else {
        value.to_owned()
    };
    if let Some(i) = s
        .choices
        .iter()
        .position(|c| c.text.eq_ignore_ascii_case(&lookup))
    {
        return Some(Some(i));
    }
    let n = value.parse::<f64>().ok()?;
    s.choices
        .iter()
        .position(|c| (c.value - n).abs() < 1e-4)
        .map(Some)
}

/// The environment's value for `s`, if a variable fixes it.
fn env(s: &Setting) -> Option<(String, f64)> {
    let var = s.env?;
    env_value(s, var, &std::env::var(var).ok()?)
}

/// The value of `s` that its variable `var` set to `text` fixes.
fn env_value(s: &Setting, var: &str, text: &str) -> Option<(String, f64)> {
    let value = match s.target {
        Target::Field { .. } => text
            .trim()
            .parse::<u32>()
            .ok()
            .filter(|r| (1..=1000).contains(r))
            .map(f64::from),
        // One of the option's own values, as `settings.ini` takes it.
        Target::Upscaler | Target::RenderHeight | Target::HudScale => parse(s, text).flatten().map(|i| s.choices[i].value),
        // The levels down, 0 to 2 (0 or 1 for a switch), or one of the
        // option's own values.
        Target::TextureDetail | Target::FirstPerson => match text.trim() {
            "0" => Some(0.0),
            "1" => Some(1.0),
            "2" if s.target == Target::TextureDetail => Some(2.0),
            t => s.choices.iter().find(|c| c.text.eq_ignore_ascii_case(t)).map(|c| c.value),
        },
        Target::NvapiCvv => match text.trim().to_ascii_lowercase().as_str() {
            "0" | "off" | "false" | "no" => Some(0.0),
            "1" | "on" | "true" | "yes" => Some(1.0),
            _ => None,
        },
    };
    match value {
        Some(v) => Some((text.trim().to_owned(), v)),
        None => {
            tracing::warn!("settings: {var}={text} is not a value this option takes, not used");
            None
        }
    }
}

/// Gives the layer the value of one of its own options that takes effect
/// while the title runs (`None`: its default); nothing for the others.
fn ours(target: Target, value: Option<f64>) {
    match target {
        Target::Upscaler => d3d12x::dlss::ask_upscaler(match value.map(|v| v as u32) {
            Some(1) => Some(d3d12x::dlss::DLSS),
            Some(2) => Some(d3d12x::dlss::FSR),
            Some(3) => Some(d3d12x::dlss::OWN),
            _ => None,
        }),
        Target::RenderHeight => {
            ASKED_HEIGHT.store(value.map_or(0, |v| v as u32), Ordering::Relaxed);
            ask_render();
        }
        Target::HudScale => d3d12x::hud_layout::ask_scale(value.unwrap_or(1.0)),
        Target::TextureDetail => d3d12x::cardmem::ask_texture_drop(value.unwrap_or(0.0) as u32),
        Target::NvapiCvv => d3d12x::nvapi::ask(value.is_some_and(|v| v >= 0.5)),
        Target::FirstPerson => crate::hle::firstperson::set(value == Some(1.0)),
        Target::Field { .. } => {}
    }
}

/// The console's output height: 2160 lines on Series X, 1080 on Series S.
fn console_height() -> u32 {
    if d3d12x::console::current() == d3d12x::console::Console::SeriesS { 1080 } else { 2160 }
}

/// Startup window mode configured via `window_size` in `[layer]` of `settings.ini`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowSize {
    /// Borderless fullscreen covering the monitor, using the monitor's resolution.
    Fullscreen,
    /// Fixed-size (non-resizable) window with this exact client area and native output resolution.
    Windowed(u32, u32),
}

impl WindowSize {
    pub const fn dimensions(self) -> Option<(u32, u32)> {
        match self {
            WindowSize::Fullscreen => None,
            WindowSize::Windowed(w, h) => Some((w, h)),
        }
    }
}

/// Parses a `window_size` value: `default`, `fullscreen`, `borderless`, or `WxH`
/// (even dimensions in `640..=7680` by `360..=4320`).
pub fn parse_window_size(raw: &str) -> Option<WindowSize> {
    let s = raw.trim().to_ascii_lowercase();
    if matches!(s.as_str(), "" | "default" | "fullscreen" | "borderless") {
        return Some(WindowSize::Fullscreen);
    }
    let (w, h) = s.split_once('x')?;
    let w: u32 = w.trim().parse().ok()?;
    let h: u32 = h.trim().parse().ok()?;
    if (640..=7680).contains(&w) && (360..=4320).contains(&h) && w % 2 == 0 && h % 2 == 0 {
        Some(WindowSize::Windowed(w, h))
    } else {
        None
    }
}

/// Reads `window_size` from `settings.ini` (`[layer]`), warning and falling back
/// to [`WindowSize::Fullscreen`] on an invalid value.
pub fn window_size(settings: &Path) -> WindowSize {
    let Some(raw) = layer_value(settings, "window_size") else {
        return WindowSize::Fullscreen;
    };
    match parse_window_size(&raw) {
        Some(size) => size,
        None => {
            tracing::warn!(
                value = %raw,
                "settings: {} `window_size` must be `default`, `fullscreen`, or even `WxH` (640x360..=7680x4320); using fullscreen",
                settings.display()
            );
            WindowSize::Fullscreen
        }
    }
}

/// The title's output for this run: `window_size` when configured as a fixed
/// window, else the `display` the game's window is on
/// (`crate::game::settings::output_for`; without one, the console's own).
/// Fixed for this run: said in the log, given to the present, and put in
/// the title's settings at every apply ([`applying`]).
pub fn output(display: Option<(u32, u32)>, window: WindowSize) -> (u32, u32) {
    let console = (console_height() * 16 / 9, console_height());
    let (out, how) = match window {
        WindowSize::Windowed(w, h) => ((w, h), "window_size in settings.ini".to_owned()),
        WindowSize::Fullscreen => {
            let out = display.map_or(console, crate::game::settings::output_for);
            let how = match display {
                None => "the display is not known: the console's own".to_owned(),
                Some(d) if d == out => format!("the display's, {}x{}", d.0, d.1),
                Some(d) => format!(
                    "the display is {}x{}, which the title's HUD does not take: the nearest of its shape, scaled to the display at present",
                    d.0, d.1
                ),
            };
            (out, how)
        }
    };
    println!("resolution     output {}x{} ({how})", out.0, out.1);
    let _ = OUTPUT.set(out);
    d3d12x::set_present_size(out.0, out.1);
    ask_render();
    out
}

/// The output of this run, else the console's (before [`output`]).
fn output_size() -> (u32, u32) {
    OUTPUT.get().copied().unwrap_or((console_height() * 16 / 9, console_height()))
}

/// The render height for one `asked` (none: the default), up to the
/// output's; none while the default is not known (before the title's first
/// apply).
fn render_height(asked: Option<u32>) -> Option<u32> {
    let mode = TITLE_MODE.load(Ordering::Relaxed);
    (asked.is_some() || mode != u32::MAX)
        .then(|| crate::game::settings::render_height(asked, mode, console_height(), output_size().1))
}

/// The render height asked this run.
fn asked_height() -> Option<u32> {
    Some(ASKED_HEIGHT.load(Ordering::Relaxed)).filter(|&h| h != 0)
}

/// The size the title renders at for a render height `asked` (none: the
/// default) as the upscaler answering takes it: DLSS and FSR on the title's
/// grid, the title's TAA at its nearest ratio.
fn render_size(asked: Option<u32>) -> Option<(u32, u32)> {
    let (width, height) = output_size();
    let render = render_height(asked)?;
    Some(if d3d12x::dlss::answers() {
        let (w, h) = d3d12x::dlss::grid_size(f64::from(render) / f64::from(height), width as i32, height as i32);
        (w as u32, h as u32)
    } else {
        let (a, b) = RATIOS[crate::game::settings::nearest_mode(render, height) as usize];
        (width * a / b, height * a / b)
    })
}

/// Asks DLSS and FSR for the render height of this run, as a part of the
/// output's, and the title's TAA for its nearest ratio ([`put_derived`] at
/// the manager's next ask): both taken at the title's frame reset.
fn ask_render() {
    let height = output_size().1;
    let scale = render_height(asked_height()).map_or(0.0, |h| f64::from(h) / f64::from(height));
    d3d12x::dlss::ask_scale(scale);
    QUEUED.store(true, Ordering::Release);
}

/// How one of the layer's own options stands, where it can say: a line
/// for the menu, empty with nothing to say.
fn ours_status(target: Target) -> String {
    match target {
        Target::Upscaler | Target::RenderHeight => d3d12x::dlss::status(),
        Target::HudScale => String::new(),
        Target::TextureDetail => d3d12x::cardmem::texture_drop_status(),
        Target::NvapiCvv => d3d12x::nvapi::status(),
        Target::FirstPerson | Target::Field { .. } => String::new(),
    }
}

pub use extra::{set_by_menu, shader_heap_is};

/// The menu's own file beside the settings file (`menu::menu_file`).
fn menu_path(settings: &Path) -> PathBuf {
    settings.with_file_name("menu_style.ini")
}

/// A settings file's text, decoded as `controls.ini` is
/// (`mouse::decode_controls`): UTF-16 by its byte order mark, else UTF-8
/// with any byte that is not (a code page's accented letter in a comment)
/// replaced, and without a leading byte order mark. Read as strict UTF-8,
/// such a file was refused whole: none of its values was used, and the
/// menu's next change wrote it anew from what it had, nothing.
fn read_text(path: &Path) -> std::io::Result<String> {
    let text = crate::hle::modules::gameinput::mouse::decode_controls(&std::fs::read(path)?);
    Ok(match text.strip_prefix('\u{FEFF}') {
        Some(rest) => rest.to_owned(),
        None => text,
    })
}

/// The menu's own file as key and value.
fn menu_values(settings: &Path) -> std::collections::BTreeMap<String, String> {
    let text = read_text(&menu_path(settings)).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let (k, v) = l.split_once('=')?;
            Some((k.trim().to_owned(), v.trim().to_owned()))
        })
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .collect()
}

/// A value of the menu's own file beside `settings`.
pub fn menu_value(settings: &Path, key: &str) -> Option<String> {
    menu_values(settings).remove(key)
}

/// The settings file's keys that belong to the layer itself (`[layer]`):
/// `delphinium run` reads them before the title starts ([`layer_value`]).
pub const LAYER_KEYS: &[&str] = &["pipeline_cache_dir", "window_size"];

/// The value of one of the layer's own keys ([`LAYER_KEYS`]) in the
/// settings file at `settings`, as written (its last line); none without
/// the file or the key.
pub fn layer_value(settings: &Path, key: &str) -> Option<String> {
    let text = read_text(settings).ok()?;
    // A value with a replaced byte (a folder named in a code page) names
    // no folder that is there: as if the key were not written.
    let value = layer_value_in(&text, key)?;
    if value.contains('\u{FFFD}') {
        tracing::warn!(
            "settings: {} `{key}` has a byte that is not text in UTF-8 or UTF-16, so it is not used",
            settings.display()
        );
        return None;
    }
    Some(value)
}

fn layer_value_in(text: &str, key: &str) -> Option<String> {
    let file = file::File::parse(text);
    let mut value = None;
    for e in file.entries() {
        if e.key == key {
            value = Some(e.value.to_owned());
        }
    }
    value
}

#[cfg(test)]
mod layer_tests {
    use super::{LAYER_KEYS, SETTINGS, file, layer_value, layer_value_in, menu_value};

    #[test]
    fn a_layer_key_is_read_as_written_whatever_its_section() {
        let text = "[picture]\nresolution = default\n\n[layer]\npipeline_cache_dir = D:\\delphinium cache\\pipelines ; mine\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some(r"D:\delphinium cache\pipelines"));
    }

    #[test]
    fn the_last_line_of_a_layer_key_counts_and_a_missing_key_is_none() {
        let text = "pipeline_cache_dir = D:\\a\npipeline_cache_dir = default\n";
        assert_eq!(layer_value_in(text, "pipeline_cache_dir").as_deref(), Some("default"));
        assert_eq!(layer_value_in("[picture]\n", "pipeline_cache_dir"), None);
    }

    /// A settings file saved as UTF-16 (PowerShell 5's `>` and `Out-File`,
    /// Notepad's "Unicode") or with one code-page byte (an accented comment
    /// saved as ANSI) is read, as `controls.ini` is; a value with a byte
    /// that is not UTF-8 is taken as not written.
    #[test]
    fn a_settings_file_that_is_not_utf8_is_read() {
        let dir = std::env::temp_dir().join(format!("delphinium-settings-text-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        let settings = dir.join("settings.ini");
        let utf16 = |text: &str| {
            let mut bytes = vec![0xFF, 0xFE];
            bytes.extend(text.encode_utf16().flat_map(u16::to_le_bytes));
            bytes
        };

        let text = "pipeline_cache_dir = D:\\cache\r\n";
        std::fs::write(&settings, utf16(text)).unwrap();
        let from_utf16 = layer_value(&settings, "pipeline_cache_dir");

        std::fs::write(&settings, b"; r\xE9glages\npipeline_cache_dir = D:\\cache\n").unwrap();
        let beside_a_code_page_comment = layer_value(&settings, "pipeline_cache_dir");

        std::fs::write(&settings, b"pipeline_cache_dir = D:\\cach\xE9\n").unwrap();
        let a_code_page_path = layer_value(&settings, "pipeline_cache_dir");

        std::fs::write(dir.join("menu_style.ini"), utf16("console = series-s\n")).unwrap();
        let menu = menu_value(&settings, "console");

        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(from_utf16.as_deref(), Some(r"D:\cache"));
        assert_eq!(beside_a_code_page_comment.as_deref(), Some(r"D:\cache"));
        assert_eq!(a_code_page_path, None);
        assert_eq!(menu.as_deref(), Some("series-s"));
    }

    #[test]
    fn layer_keys_are_no_menu_options_and_the_default_file_has_each() {
        let text = file::default_text();
        for key in LAYER_KEYS {
            assert!(SETTINGS.iter().all(|s| s.key != *key), "{key} is also an option");
            assert_eq!(layer_value_in(&text, key).as_deref(), Some("default"), "{key}");
        }
    }

    #[test]
    fn window_size_parses_fullscreen_and_even_dimensions() {
        use super::{WindowSize, parse_window_size};
        assert_eq!(parse_window_size("default"), Some(WindowSize::Fullscreen));
        assert_eq!(parse_window_size("fullscreen"), Some(WindowSize::Fullscreen));
        assert_eq!(parse_window_size("FULLSCREEN"), Some(WindowSize::Fullscreen));
        assert_eq!(parse_window_size("borderless"), Some(WindowSize::Fullscreen));
        assert_eq!(parse_window_size("1920x1200"), Some(WindowSize::Windowed(1920, 1200)));
        assert_eq!(parse_window_size(" 2560X1440 "), Some(WindowSize::Windowed(2560, 1440)));
        assert_eq!(parse_window_size("1921x1200"), None);
        assert_eq!(parse_window_size("320x240"), None);
        assert_eq!(parse_window_size("windowed"), None);
    }
}

/// The console chosen in the settings menu for the next start: true for
/// Series S, false for Series X, none if not chosen.
pub fn chosen_console(settings: &Path) -> Option<bool> {
    match menu_value(settings, "console")?.as_str() {
        "series-s" => Some(true),
        "series-x" => Some(false),
        _ => None,
    }
}

static CONSOLE_FROM_COMMAND_LINE: AtomicBool = AtomicBool::new(false);

/// Whether the command line chose the console (the menu's choice is then
/// not used).
pub fn console_from_command_line(given: bool) {
    CONSOLE_FROM_COMMAND_LINE.store(given, Ordering::Relaxed);
}

/// Writes the file's text, through a new file put in its place.
fn save(path: &Path, text: &str) -> std::io::Result<()> {
    let new = path.with_extension("ini.new");
    std::fs::write(&new, text)?;
    std::fs::rename(&new, path)
}

/// Keys removed in newer builds whose presence in older `settings.ini` files
/// should be silently ignored rather than logged as unknown.
fn is_retired_key(key: &str) -> bool {
    matches!(
        key,
        "language"
            | "upscaler_mode"
            | "scaling_mode"
            | "upscaler_sharpening"
            | "hud_placement"
            | "frame_generation"
            | "frame_generator"
            | "reflex"
            | "exposure"
            | "keep_graphics_pipelines"
    )
}

/// Reads the settings file at `path`, writing it with its defaults first
/// if there is none, and says in the log what it changes. Call before the
/// title runs.
pub fn load(path: PathBuf) {
    let text = match read_text(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let text = file::default_text();
            match save(&path, &text) {
                Ok(()) => println!(
                    "settings       {} written with its defaults",
                    path.display()
                ),
                Err(e) => tracing::warn!(
                    "settings: {} not written ({e}), the defaults are used",
                    path.display()
                ),
            }
            text
        }
        Err(e) => {
            tracing::warn!(
                "settings: {} not read ({e}), the defaults are used",
                path.display()
            );
            String::new()
        }
    };
    // Read lossily: a menu change saves the file as UTF-8, and such a byte
    // stays U+FFFD from then on, so say where it is while it can be fixed.
    for (i, line) in text.lines().enumerate() {
        if line.contains('\u{FFFD}') {
            tracing::warn!(
                "settings: {} line {}: a byte that is not text in UTF-8 or UTF-16, read as U+FFFD (a change in the menu saves it that way)",
                path.display(),
                i + 1
            );
        }
    }
    let file = file::File::parse(&text);
    let mut opts: Vec<Opt> = SETTINGS
        .iter()
        .map(|def| Opt {
            def,
            wanted: None,
            running: None,
            queued: None,
            title: None,
            env: env(def),
        })
        .collect();
    for line in file.strays() {
        tracing::warn!(
            "settings: {} line {line}: not a `key = value` line, ignored",
            path.display()
        );
    }
    for e in file.entries() {
        // Read by `delphinium run` before the title starts, or retired in newer builds.
        if LAYER_KEYS.contains(&e.key) || is_retired_key(e.key) {
            continue;
        }
        let Some(o) = opts.iter_mut().find(|o| o.def.key == e.key) else {
            tracing::warn!(
                "settings: {} line {}: unknown key `{}`, ignored",
                path.display(),
                e.line,
                e.key
            );
            continue;
        };
        match parse(o.def, e.value) {
            Some(pick) => o.wanted = pick,
            None => tracing::warn!(
                "settings: {} line {}: `{}` is not a value of {} ({}), ignored",
                path.display(),
                e.line,
                e.value,
                e.key,
                file::values(o.def)
            ),
        }
    }
    for o in &mut opts {
        o.running = o.wanted;
        ours(o.def.target, o.written());
    }
    let set: Vec<String> = opts
        .iter()
        .filter(|o| o.wanted.is_some())
        .map(|o| format!("{}={}", o.def.key, o.text(o.wanted)))
        .collect();
    let fixed: Vec<String> = opts
        .iter()
        .filter_map(|o| {
            o.env
                .as_ref()
                .map(|(t, _)| format!("{}={t} ({})", o.def.key, o.def.env.unwrap_or_default()))
        })
        .collect();
    println!(
        "settings       {}: {}{}",
        path.display(),
        if set.is_empty() {
            "every option at default (the title's own values)".to_owned()
        } else {
            format!(
                "{} of {} options set: {}",
                set.len(),
                opts.len(),
                set.join(", ")
            )
        },
        if fixed.is_empty() {
            String::new()
        } else {
            format!("; fixed by the environment: {}", fixed.join(", "))
        }
    );
    *state() = Some(State {
        path,
        file,
        opts,
        menu: menu::Menu::default(),
        manager: None,
        live: false,
        applied: false,
    });
}

/// The title's settings manager is hooked: its apply always, its update's
/// condition if `live` (else every change waits for the next start).
pub fn hooked(manager: &'static SettingsManager, live: bool) {
    LIVE.store(live, Ordering::Relaxed);
    if let Some(s) = state().as_mut() {
        s.manager = Some(manager);
        s.live = live;
    }
    #[cfg(feature = "diagnostics")]
    if live {
        let _ = count::TABLE.set(manager);
        d3d12x::on_report(count::report);
    }
}

/// Whether the title's update's condition is hooked: a change made while
/// the title runs takes effect at once, and [`asking`] (with the LOD
/// scale's hold in it) runs every frame.
pub fn live() -> bool {
    LIVE.load(Ordering::Relaxed)
}

/// Where the title keeps its world LOD scale, in the image
/// (`crate::game::hooks::LodScale`).
pub fn lod_scale_at(at: usize) {
    LOD_SCALE_AT.store(at, Ordering::Relaxed);
}

/// The value the `lod_scale` option asks this run for, `None` for the
/// title's own: as much of it as the hold needs (`0` = nothing asked).
fn lod_want(want: Option<f64>) {
    LOD_WANT.store(want.map_or(0, |v| (v as f32).to_bits()), Ordering::Relaxed);
}

/// One look at the title's world LOD scale and its correction: the value
/// found before the write, when it wrote. Nothing is touched while nothing
/// is asked for, and an equal value is not written again.
fn lod_hold(want: u32, at: usize) -> Option<u32> {
    if want == 0 || at == 0 {
        return None;
    }
    // SAFETY: the global the table names, in the image at `at` (the caller
    // stored the table's RVA plus the base, before the title ran): a f32,
    // read and written here as the u32 the title's own store makes it.
    let was = unsafe { (at as *const u32).read_volatile() };
    if was == want {
        return None;
    }
    // SAFETY: as above; the same width and alignment the title stores it
    // with.
    unsafe { (at as *mut u32).write_volatile(want) };
    Some(was)
}

/// Whether a correction may be said: sixteen lines a run, then silence.
fn lod_say(said: &AtomicU8) -> bool {
    let n = said.load(Ordering::Relaxed);
    if n >= 16 {
        return false;
    }
    said.store(n + 1, Ordering::Relaxed);
    true
}

/// One hold of the title's world LOD scale: what the `lod_scale` option
/// asked for is put back whenever the title has replaced it (its LOD
/// start-up stores 1.0 at +0x1df504d, a subsystem init 0.0 at +0x5c7c855,
/// and the per-frame consumer divides by it, so 0.0 is worse than 1.0).
///
/// Called at the entry of the settings manager update's condition, which
/// the title asks every frame in the world, so the correction lands before
/// the next frame; from a thread's loop when that condition is not watched
/// (no hook of it in this build).
pub fn lod_scale_once() {
    let want = LOD_WANT.load(Ordering::Relaxed);
    let Some(was) = lod_hold(want, LOD_SCALE_AT.load(Ordering::Relaxed)) else {
        return;
    };
    if lod_say(&LOD_SAID) {
        tracing::info!(
            "settings: object detail distance put back to {} (the title's LOD start-up stored {})",
            f32::from_bits(want),
            f32::from_bits(was)
        );
    }
}

/// Diagnostics: what the hooks of the manager's update and of its condition
/// saw since the last report, so a run's log says whether a change made in
/// the menu was given, held by a flag of the manager ([`asking`] gives
/// nothing while either is set), and committed by an update.
#[cfg(feature = "diagnostics")]
mod count {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::game::hooks::SettingsManager;

    /// The manager's offsets, read at every entry without the state's lock.
    pub(super) static TABLE: OnceLock<&'static SettingsManager> = OnceLock::new();
    /// Updates entered, and times the update's condition was asked.
    static CALLS: AtomicU64 = AtomicU64::new(0);
    static ASKED: AtomicU64 = AtomicU64::new(0);
    /// Of them, with the pending flag set and with the restart flag set at
    /// entry, whether or not a change of ours waited.
    static PENDING: AtomicU64 = AtomicU64::new(0);
    static RESTART: AtomicU64 = AtomicU64::new(0);
    /// Of them, with a change of ours waiting, and of those held by a flag.
    static WAITING: AtomicU64 = AtomicU64::new(0);
    static HELD: AtomicU64 = AtomicU64::new(0);
    /// Sets of ours given, and of those the title took as no change.
    static GIVEN: AtomicU64 = AtomicU64::new(0);
    static UNCHANGED: AtomicU64 = AtomicU64::new(0);

    /// At the update's entry.
    ///
    /// # Safety
    /// As [`super::updating`].
    pub(super) unsafe fn entered(manager: usize) {
        CALLS.fetch_add(1, Relaxed);
        let Some(m) = TABLE.get() else { return };
        // SAFETY: the manager's flag bytes (the caller; offsets of the table).
        let (pending, restart) = unsafe {
            (
                ((manager + m.pending_flag_at) as *const u8).read() != 0,
                ((manager + m.restart_flag_at) as *const u8).read() != 0,
            )
        };
        PENDING.fetch_add(u64::from(pending), Relaxed);
        RESTART.fetch_add(u64::from(restart), Relaxed);
    }

    pub(super) fn asked() {
        ASKED.fetch_add(1, Relaxed);
    }

    pub(super) fn waiting() {
        WAITING.fetch_add(1, Relaxed);
    }

    pub(super) fn held() {
        HELD.fetch_add(1, Relaxed);
    }

    pub(super) fn given(changed: bool) {
        GIVEN.fetch_add(1, Relaxed);
        UNCHANGED.fetch_add(u64::from(!changed), Relaxed);
    }

    /// The report's line: when the update ran or a change of ours waits.
    pub(super) fn report() {
        let take = |c: &AtomicU64| c.swap(0, Relaxed);
        let (calls, asked) = (take(&CALLS), take(&ASKED));
        let (pending, restart) = (take(&PENDING), take(&RESTART));
        let (waiting, held) = (take(&WAITING), take(&HELD));
        let (given, unchanged) = (take(&GIVEN), take(&UNCHANGED));
        let queued = super::QUEUED.load(Relaxed);
        if calls == 0 && given == 0 && !queued {
            return;
        }
        tracing::debug!(
            "settings manager's update since the last report: {calls} calls, at entry the pending flag set in \
             {pending} and the restart flag in {restart}; its condition asked {asked} times, {waiting} with a \
             change of ours waiting, {held} of them held by a flag; {given} sets given ({unchanged} taken as no \
             change); a change of ours waiting now: {}",
            if queued { "yes" } else { "no" }
        );
    }
}

/// Reads a field of a settings block.
///
/// # Safety
/// `block` must be a settings block of [`BLOCK_SIZE`] bytes.
unsafe fn read(block: *const u8, at: usize, kind: Kind) -> f64 {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => f64::from(p.read()),
            Kind::U32 => f64::from(p.cast::<u32>().read_unaligned()),
            Kind::I32 => f64::from(p.cast::<i32>().read_unaligned()),
            Kind::F32 => f64::from(p.cast::<f32>().read_unaligned()),
        }
    }
}

/// Writes a field of a settings block.
///
/// # Safety
/// As [`read`], and the block writable.
unsafe fn write(block: *mut u8, at: usize, kind: Kind, v: f64) {
    // SAFETY: inside the block, by the caller and the table.
    unsafe {
        let p = block.add(at);
        match kind {
            Kind::Bool => p.write(u8::from(v != 0.0)),
            Kind::U32 => p.cast::<u32>().write_unaligned(v as u32),
            Kind::I32 => p.cast::<i32>().write_unaligned(v as i32),
            Kind::F32 => p.cast::<f32>().write_unaligned(v as f32),
        }
    }
}

/// The value an option has in a settings block; `None` for one of the
/// layer's own options.
///
/// # Safety
/// As [`read`].
unsafe fn get(block: *const u8, target: Target) -> Option<f64> {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => Some(read(block, at, kind)),
            Target::Upscaler
            | Target::RenderHeight
            | Target::HudScale
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson => None,
        }
    }
}

/// Puts an option's value into a settings block; nothing for one of the
/// layer's own options.
///
/// # Safety
/// As [`write`].
unsafe fn put(block: *mut u8, target: Target, v: f64) {
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        match target {
            Target::Field { at, kind } => write(block, at, kind, v),
            Target::Upscaler
            | Target::RenderHeight
            | Target::HudScale
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson => {}
        }
    }
}

/// Puts into `block` what follows from the display and the render height:
/// the output size (below 4K with the title's legacy 4K UI layout flag,
/// +0x638, and its size, +0x63C/+0x640, so the HUD and menus scale and
/// match the patched UI memory pool) and the TAA's ratio nearest the render
/// height. Says what it changed.
///
/// # Safety
/// As [`write`].
unsafe fn put_derived(block: *mut u8) -> Vec<String> {
    let mut changed = Vec::new();
    // SAFETY: the caller's block; the offsets lie inside it (the table).
    unsafe {
        if let Some(&(w, h)) = OUTPUT.get() {
            let was = (read(block, OUTPUT_AT.0, Kind::U32), read(block, OUTPUT_AT.1, Kind::U32));
            if was != (f64::from(w), f64::from(h)) {
                changed.push(format!("output {w}x{h} (the title's {}x{})", was.0, was.1));
            }
            write(block, OUTPUT_AT.0, Kind::U32, f64::from(w));
            write(block, OUTPUT_AT.1, Kind::U32, f64::from(h));
            if (w, h) != (3840, 2160) {
                write(block, 0x638, Kind::Bool, 1.0);
                let legacy = legacy_ui_size(d3d12x::hud_layout::active_virtual_size());
                write(block, 0x63C, Kind::U32, f64::from(legacy.0));
                write(block, 0x640, Kind::U32, f64::from(legacy.1));
            }
        }
        if let Some(render) = render_height(asked_height()) {
            let mode = crate::game::settings::nearest_mode(render, output_size().1);
            let was = read(block, SCALING_MODE_AT, Kind::I32);
            if was != f64::from(mode) {
                let (a, b) = RATIOS[mode as usize];
                changed.push(format!("TAA render ratio {a}/{b} (scaling mode {mode}, the title's {was})"));
            }
            write(block, SCALING_MODE_AT, Kind::I32, f64::from(mode));
        }
    }
    changed
}

/// At the entry of `frame_settings_mgr_apply(manager, block, flag)`: our
/// values into `block`, which the title is about to make current; the
/// title's own values read from it first where ours are not in it.
///
/// # Safety
/// `block` must be the title's settings block, [`BLOCK_SIZE`] bytes,
/// writable, and not read by another thread meanwhile.
pub unsafe fn applying(block: *mut u8) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let first = !s.applied;
    s.applied = true;
    if first {
        // SAFETY: the caller's block.
        let mode = unsafe { read(block, SCALING_MODE_AT, Kind::I32) } as u32;
        TITLE_MODE.store(mode, Ordering::Relaxed);
        ask_render();
        let ratio = RATIOS.get(mode as usize).map_or("none known".to_owned(), |(a, b)| format!("{a}/{b}"));
        let (w, h) = output_size();
        let render = render_size(asked_height()).map_or("unknown".to_owned(), |(a, b)| format!("{a}x{b}"));
        println!(
            "resolution     the title's default render ratio {ratio} (its advancedGraphics.scalingMode {mode}): \
             default render height {} ({ratio} of the {}'s {} lines, up to the output's {h}); asked: {}; \
             renders {render} for the {w}x{h} output, upscaled by {}",
            render_height(None).unwrap_or(h),
            d3d12x::console::current().name(),
            console_height(),
            asked_height().map_or("default".to_owned(), |a| format!("{a}p")),
            if d3d12x::dlss::answers() { "DLSS or FSR" } else { "the title's TAA" },
        );
    }
    // SAFETY: the caller's block, writable.
    let derived = unsafe { put_derived(block) };
    let mut ours = if first { derived } else { Vec::new() };
    for o in &mut s.opts {
        if o.def.key == "lod_scale" {
            lod_want(o.written());
        }
        // SAFETY: the caller's block.
        let Some(was) = (unsafe { get(block, o.def.target) }) else {
            continue;
        };
        match o.written() {
            None => o.title = Some(was),
            Some(v) => {
                if first {
                    o.title = Some(was);
                }
                // SAFETY: as above, and writable (the caller).
                unsafe { put(block, o.def.target, v) };
                if first {
                    ours.push(format!(
                        "{} {} (the title's {})",
                        o.def.key,
                        o.number(v),
                        o.number(was)
                    ));
                }
                if o.def.env == Some("DELPHINIUM_FRAME_RATE") && o.env.is_some() && was != v {
                    println!(
                        "frame rate     the title's settings held a cap of {was} frames a second: made {v} (DELPHINIUM_FRAME_RATE)"
                    );
                }
            }
        }
    }
    // The presents wait for the effective sync interval. Its "off" (0) is
    // theirs only: the title paces its frames by the field, which keeps 1.
    if let Some(o) = s.opts.iter().find(|o| o.def.key == "sync_interval")
        // SAFETY: the caller's block, writable.
        && let Some(block_vsync) = unsafe { get(block, o.def.target) }
    {
        d3d12x::ask_sync_interval(effective_sync_interval(o.written()));
        if block_vsync == 0.0 {
            unsafe { put(block, o.def.target, 1.0) };
        }
    }
    if first {
        println!(
            "settings       the title's first settings apply: {}",
            if ours.is_empty() {
                "nothing of ours in it".to_owned()
            } else {
                format!("ours put in: {}", ours.join(", "))
            }
        );
    }
}

/// At the entry of `frame_settings_mgr_update(manager)`, in a diagnostics
/// build: counted.
///
/// # Safety
/// `manager` must be the title's settings manager.
#[cfg(feature = "diagnostics")]
pub unsafe fn updating(manager: usize) {
    // SAFETY: the caller's.
    unsafe { count::entered(manager) };
}

/// At the entry of `frame_settings_mgr_needs_update(manager)`: a change
/// waiting to take effect in this run goes to the manager's set in a copy
/// of its current block, unless the manager holds a pending or a
/// restart-pending block of its own (then at a later frame).
///
/// The place is the title's: the manager's update is a node of a job
/// graph the title begins every frame, and this function is the node's
/// condition. With the settings file idle and nothing pending it answers
/// no and the update is not entered, which is every frame of the world;
/// the update itself is no place to hand a change over. The condition is
/// asked every frame, after the frame before's run of the graph was waited
/// for and before this one's update can be queued, so the set races with
/// no update, and its answer then has the pending flag the set raised:
/// the update commits the change in the same frame. A change of the
/// restart list needs no update (`crate::game::settings::When::Reset`).
///
/// The frame's ask is also where the world LOD scale is held
/// ([`lod_scale_once`]): before any return, so a frame that hands nothing
/// over still corrects the scale the title's LOD start-up or its
/// subsystem init has replaced.
///
/// # Safety
/// `manager` must be the title's settings manager, at the entry of its
/// update's condition.
pub unsafe fn asking(manager: usize) {
    lod_scale_once();
    #[cfg(feature = "diagnostics")]
    count::asked();
    if !QUEUED.load(Ordering::Acquire) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    count::waiting();
    let mut guard = state();
    let Some(s) = guard.as_mut() else { return };
    let Some(m) = s.manager else { return };
    // SAFETY: the manager's flag bytes (the caller; offsets of the table).
    let busy = unsafe {
        ((manager + m.pending_flag_at) as *const u8).read() != 0
            || ((manager + m.restart_flag_at) as *const u8).read() != 0
    };
    if busy {
        #[cfg(feature = "diagnostics")]
        count::held();
        return;
    }
    // Aligned as the title's own blocks; a copy the title only reads.
    let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
    let block = copy.as_mut_ptr().cast::<u8>();
    // SAFETY: the manager's current block, BLOCK_SIZE bytes; written only
    // on this thread (by the apply).
    unsafe {
        std::ptr::copy_nonoverlapping((manager + m.current_at) as *const u8, block, BLOCK_SIZE)
    };
    let mut given = Vec::new();
    for o in &mut s.opts {
        let Some(pick) = o.queued.take() else {
            continue;
        };
        o.running = pick;
        if o.def.target.in_block()
            && let Some(v) = pick.map(|i| o.def.choices[i].value).or(o.title)
        {
            // SAFETY: our copy, BLOCK_SIZE bytes.
            unsafe { put(block, o.def.target, v) };
            given.push(format!("{}={}", o.def.key, o.number(v)));
        }
    }
    // SAFETY: our copy, BLOCK_SIZE bytes.
    given.extend(unsafe { put_derived(block) });
    QUEUED.store(false, Ordering::Release);
    drop(guard);
    if given.is_empty() {
        return;
    }
    // SAFETY: the manager's vtable and its set slot (the table); the set
    // reads the copy (frame_settings_copy into its pending block) and does
    // not keep it.
    let changed = unsafe {
        let vtable = *(manager as *const usize);
        let set: extern "system" fn(usize, usize) -> u8 =
            std::mem::transmute(*((vtable + m.set_slot) as *const usize));
        set(manager, block as usize)
    };
    #[cfg(feature = "diagnostics")]
    count::given(changed & 1 != 0);
    println!(
        "settings       given at once to the title's settings manager ({}): {}{}",
        thread(),
        given.join(", "),
        if changed & 1 != 0 {
            ""
        } else {
            "; it took no change"
        }
    );
    drop(copy);
}

/// Host swap-chain sync interval for `Present`: the user's choice (`off` =
/// 0, tearing; or `1..=4`), else 1. One refresh never tears and, with the
/// flip-model swap chain, holds frames to the screen's refresh rather than
/// to a fraction of it (the title's own `video.vSync`, 2 on Series X, paces
/// its frames, and its frame-rate cap the rest).
fn effective_sync_interval(explicit_sync: Option<f64>) -> u32 {
    explicit_sync.unwrap_or(1.0).clamp(0.0, 4.0) as u32
}

/// Resolves the legacy UI surface size (`+0x63C/+0x640`) for sub-4K outputs.
/// Only uses a virtual HUD layout when `ultrawide_output` actually installed one;
/// standard sub-4K Series X/S outputs (`2560x1440`, `1920x1080`, `1664x936`, `1280x720`)
/// use `(3840, 2160)` to match the patched UI memory pool.
fn legacy_ui_size(active_virtual: Option<(u32, u32)>) -> (u32, u32) {
    active_virtual.unwrap_or((3840, 2160))
}

/// The calling thread, for the log.
fn thread() -> String {
    // SAFETY: a plain query.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    format!("thread {id}")
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::Ordering;

    use crate::game::settings::{BLOCK_SIZE, SETTINGS, Target};

    use super::{
        Opt, Pick, State, applying, effective_sync_interval, env_value, file, get, legacy_ui_size,
        lod_hold, lod_say, menu, parse, put, state,
    };

    /// The `resolution` a file's text gives: its render height.
    fn render_height(text: &str) -> Option<Option<f64>> {
        let res = SETTINGS.iter().find(|s| s.target == Target::RenderHeight).expect("resolution setting exists");
        assert_eq!(res.key, "resolution");
        parse(res, text).map(|pick| pick.map(|i| res.choices[i].value))
    }

    #[test]
    fn the_resolution_is_a_render_height_also_as_an_output_size_of_old_files() {
        assert_eq!(render_height("1440p"), Some(Some(1440.0)));
        assert_eq!(render_height("900P"), Some(Some(900.0)));
        assert_eq!(render_height("720"), Some(Some(720.0)));
        assert_eq!(render_height(" 4k "), Some(Some(2160.0)));
        assert_eq!(render_height("3440x1440"), Some(Some(1440.0)));
        assert_eq!(render_height("1920X1080"), Some(Some(1080.0)));
        assert_eq!(render_height("default"), Some(None));
        assert_eq!(render_height("800x600"), None);
        assert_eq!(render_height("1664x936"), None);
    }

    #[test]
    fn legacy_ui_size_only_uses_active_virtual_hud() {
        assert_eq!(legacy_ui_size(None), (3840, 2160));
        assert_eq!(legacy_ui_size(Some((5160, 2160))), (5160, 2160));
    }

    /// The hold writes only when the title's value differs from what was
    /// asked for: a correction says its line once, an equal value and a run
    /// with nothing asked for are silent, and the log stops at sixteen.
    #[test]
    fn the_lod_hold_corrects_only_a_differing_value_and_says_it_sixteen_times() {
        let mut cell = 1.0f32.to_bits();
        let at = std::ptr::addr_of_mut!(cell) as usize;
        let read = || unsafe { (at as *const u32).read_volatile() };
        // The title's LOD start-up stored 1.0: the asked 2.0 goes back, once.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), Some(1.0f32.to_bits()));
        assert_eq!(f32::from_bits(read()), 2.0);
        // Already the asked value: nothing written, nothing said.
        assert_eq!(lod_hold(2.0f32.to_bits(), at), None);
        // Nothing asked for: the title's own value stays as it is.
        assert_eq!(lod_hold(0, at), None);
        assert_eq!(f32::from_bits(read()), 2.0);
        // No global installed yet: nothing.
        assert_eq!(lod_hold(2.0f32.to_bits(), 0), None);
        let said = std::sync::atomic::AtomicU8::new(0);
        for i in 0..16 {
            assert!(lod_say(&said), "line {i}");
        }
        assert_eq!(said.load(Ordering::Relaxed), 16);
        assert!(!lod_say(&said), "sixteen lines a run");
        assert_eq!(said.load(Ordering::Relaxed), 16);
    }

    /// The title's first [`applying`] of a block holding its own `taa`:
    /// with `taa` at default the block keeps the title's value (nothing of
    /// ours goes in); an explicit 0, 1 or 2 is written over it. Either way
    /// the title's value is read first. The only test of this module that
    /// sets [`super::STATE`].
    #[test]
    fn taa_at_default_leaves_the_titles_value_untouched() {
        let taa = SETTINGS
            .iter()
            .find(|s| s.key == "taa")
            .expect("setting exists");
        let values: Vec<f64> = taa.choices.iter().map(|c| c.value).collect();
        assert_eq!(values, [0.0, 1.0, 2.0]);
        // Non-zero title value (`1` or `2` depending on profile).
        const TITLE: f64 = 2.0;
        // With `taa` at `pick`: the block's `taa` after the apply, and the
        // title's value as read.
        let apply = |pick: Pick| {
            *state() = Some(State {
                path: PathBuf::new(),
                file: file::File::parse(""),
                opts: vec![Opt {
                    def: taa,
                    wanted: pick,
                    running: pick,
                    queued: None,
                    title: None,
                    env: None,
                }],
                menu: menu::Menu::default(),
                manager: None,
                live: false,
                applied: false,
            });
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            let block = copy.as_mut_ptr().cast::<u8>();
            // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
            let after = unsafe {
                put(block, taa.target, TITLE);
                applying(block);
                get(block, taa.target)
            };
            let title = state().take().and_then(|s| s.opts[0].title);
            (after, title)
        };
        assert_eq!(apply(None), (Some(TITLE), Some(TITLE)));
        for (i, c) in taa.choices.iter().enumerate() {
            assert_eq!(apply(Some(i)), (Some(c.value), Some(TITLE)), "taa {}", c.text);
        }

        // Verify `applying` restores `block + 0x664` to 1 when `sync_interval = off`
        // while leaving `block + 0x664` at the title's 2 when `sync_interval` is at default.
        let sync = SETTINGS
            .iter()
            .find(|s| s.key == "sync_interval")
            .expect("sync_interval setting exists");
        let fps = SETTINGS
            .iter()
            .find(|s| s.key == "frame_rate")
            .expect("frame_rate setting exists");
        let off_idx = sync
            .choices
            .iter()
            .position(|c| c.value == 0.0)
            .expect("sync_interval off choice exists");
        let fps60_idx = fps
            .choices
            .iter()
            .position(|c| c.value == 60.0)
            .expect("frame_rate 60 choice exists");

        let apply_sync = |sync_pick: Pick, fps_pick: Pick, title_vsync: f64, title_fps: f64| {
            *state() = Some(State {
                path: PathBuf::new(),
                file: file::File::parse(""),
                opts: vec![
                    Opt {
                        def: sync,
                        wanted: sync_pick,
                        running: sync_pick,
                        queued: None,
                        title: None,
                        env: None,
                    },
                    Opt {
                        def: fps,
                        wanted: fps_pick,
                        running: fps_pick,
                        queued: None,
                        title: None,
                        env: None,
                    },
                ],
                menu: menu::Menu::default(),
                manager: None,
                live: false,
                applied: false,
            });
            let mut copy = vec![0u128; BLOCK_SIZE.div_ceil(16)];
            let block = copy.as_mut_ptr().cast::<u8>();
            // SAFETY: our copy, BLOCK_SIZE bytes, on this thread only.
            let after = unsafe {
                put(block, sync.target, title_vsync);
                put(block, fps.target, title_fps);
                applying(block);
                (get(block, sync.target), get(block, fps.target))
            };
            state().take();
            after
        };

        assert_eq!(
            apply_sync(None, Some(fps60_idx), 2.0, 30.0),
            (Some(2.0), Some(60.0))
        );
        assert_eq!(
            apply_sync(Some(off_idx), Some(fps60_idx), 2.0, 30.0),
            (Some(1.0), Some(60.0))
        );
    }

    #[test]
    fn effective_sync_interval_is_one_unless_chosen() {
        assert_eq!(effective_sync_interval(None), 1);
        assert_eq!(effective_sync_interval(Some(0.0)), 0);
        assert_eq!(effective_sync_interval(Some(2.0)), 2);
        assert_eq!(effective_sync_interval(Some(9.0)), 4);
    }

    #[test]
    fn the_resolution_and_upscaler_variables_take_the_files_values() {
        let res = SETTINGS.iter().find(|s| s.target == Target::RenderHeight).unwrap();
        let up = SETTINGS.iter().find(|s| s.target == Target::Upscaler).unwrap();
        assert_eq!(env_value(res, "DELPHINIUM_RESOLUTION", " 1080p "), Some(("1080p".to_owned(), 1080.0)));
        assert_eq!(env_value(res, "DELPHINIUM_RESOLUTION", "2560x1440"), Some(("2560x1440".to_owned(), 1440.0)));
        assert_eq!(env_value(res, "DELPHINIUM_RESOLUTION", "0.5"), None);
        assert_eq!(env_value(up, "U", "DLSS"), Some(("DLSS".to_owned(), 1.0)));
        assert_eq!(env_value(up, "U", "junk"), None);
    }

    #[test]
    fn retired_settings_keys_are_ignored_while_typos_stay_unknown() {
        for key in [
            "language",
            "upscaler_mode",
            "scaling_mode",
            "upscaler_sharpening",
            "hud_placement",
            "frame_generation",
            "frame_generator",
            "reflex",
            "exposure",
        ] {
            assert!(super::is_retired_key(key), "{key} should be treated as retired");
        }
        assert!(!super::is_retired_key("not_a_real_setting"));
        assert!(!super::is_retired_key("frame_rate"));
    }
}
