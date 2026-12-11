//! Process-wide state the implementations need.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

static MAIN_IMAGE_BASE: AtomicUsize = AtomicUsize::new(0);

/// Records where the title's main image is mapped. The title expects
/// `GetModuleHandle(NULL)` and friends to return this, not our own exe.
pub fn set_main_image(base: usize) {
    MAIN_IMAGE_BASE.store(base, Ordering::Release);
}

pub fn main_image() -> Option<usize> {
    match MAIN_IMAGE_BASE.load(Ordering::Acquire) {
        0 => None,
        base => Some(base),
    }
}

/// The `SizeOfImage` of the image mapped at `base`.
pub(crate) fn image_size(base: usize) -> usize {
    // SAFETY: a mapped image keeps its headers: `e_lfanew` at 0x3c, and the
    // 64-bit optional header's `SizeOfImage` at NT headers + 0x50.
    unsafe {
        let nt = base + ((base + 0x3c) as *const u32).read_unaligned() as usize;
        ((nt + 0x50) as *const u32).read_unaligned() as usize
    }
}

/// Original file of each title image we mapped, by base address.
static IMAGE_PATHS: Mutex<Vec<(usize, PathBuf)>> = Mutex::new(Vec::new());

/// Records the file a title image was mapped from: the title asks for its
/// own path (`GetModuleFileName`) to find its data, and must not get our
/// cache copy.
pub fn set_image_path(base: usize, path: &Path) {
    let path = std::path::absolute(path).unwrap_or_else(|_| path.to_owned());
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
    paths.push((base, path));
}

/// Forgets a title image that was unmapped again.
pub fn forget_image(base: usize) {
    let mut paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths.retain(|(b, _)| *b != base);
}

pub fn image_path(base: usize) -> Option<PathBuf> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(b, _)| *b == base)
        .map(|(_, p)| p.clone())
}

/// The title image whose original file is called `file` (any case).
pub fn image_named(file: &str) -> Option<usize> {
    let paths = IMAGE_PATHS.lock().unwrap_or_else(|e| e.into_inner());
    paths
        .iter()
        .find(|(_, p)| p.file_name().is_some_and(|n| n.eq_ignore_ascii_case(file)))
        .map(|(b, _)| *b)
}

/// Maps a title DLL the title loads itself (`LoadLibrary`) and returns its
/// base; `Ok(None)` if `file` is not one of the title's DLLs.
pub type TitleDllLoader = Box<dyn Fn(&str) -> Result<Option<usize>, String> + Send + Sync>;

static TITLE_DLL_LOADER: std::sync::OnceLock<TitleDllLoader> = std::sync::OnceLock::new();

/// Set once, by whoever mapped the title (it knows the folders and the
/// resolver); later calls are ignored.
pub fn set_title_dll_loader(loader: TitleDllLoader) {
    let _ = TITLE_DLL_LOADER.set(loader);
}

pub fn load_title_dll(file: &str) -> Result<Option<usize>, String> {
    TITLE_DLL_LOADER.get().map_or(Ok(None), |load| load(file))
}

/// What the title's manifest (`MicrosoftGame.config` beside its executable)
/// says about it, and where its persistent local storage lives.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Title {
    pub id: u32,
    /// The store's product id (empty if the manifest has none).
    pub store_id: String,
    /// Persistent local storage: our folder for it and the title's quota.
    /// Game saves live beside it ([`Title::saves`]).
    pub storage: PathBuf,
    pub storage_bytes: u64,
}

impl Title {
    /// Id, store id and storage quota from the manifest (zero or empty
    /// where it has none); the storage folder is left for the caller.
    pub fn from_manifest(text: &str) -> Title {
        package_manifest(text, Path::new(""), Path::new("")).0
    }

    /// Where game saves live: next to persistent local storage, under the
    /// data directory, never the cache.
    pub fn saves(&self) -> PathBuf {
        self.storage.with_file_name("saves")
    }

    /// The layer's settings file for the title (`crate::hle::settings`): beside
    /// the saves.
    pub fn settings_file(&self) -> PathBuf {
        self.storage.with_file_name("settings.ini")
    }
}

/// Shell artwork is relative to the package root, and may differ per executable.
#[derive(Default)]
pub struct ShellVisuals {
    pub name: String,
    pub small_logo: Option<PathBuf>,
    pub large_logo: Option<PathBuf>,
}

pub fn read_package(exe: &Path) -> (Title, ShellVisuals) {
    let Ok(exe) = std::path::absolute(exe) else { return Default::default() };
    for root in exe.ancestors().skip(1) {
        if let Ok(xml) = std::fs::read_to_string(root.join("MicrosoftGame.config")) {
            return package_manifest(&xml, root, exe.strip_prefix(root).unwrap_or(&exe));
        }
    }
    Default::default()
}

fn package_manifest(xml: &str, root: &Path, exe: &Path) -> (Title, ShellVisuals) {
    let Ok(doc) = roxmltree::Document::parse(xml) else { return Default::default() };
    let game = doc.root_element();
    if !game.has_tag_name("Game") { return Default::default() }
    let child = |name: &str| game.children().find(|n| n.has_tag_name(name));
    let value = |name: &str| child(name).and_then(|n| n.text()).unwrap_or("").trim();
    let size = child("PersistentLocalStorage")
        .and_then(|n| n.children().find(|c| c.has_tag_name("SizeMB")))
        .and_then(|n| n.text()?.trim().parse::<u64>().ok());
    let title = Title {
        id: u32::from_str_radix(value("TitleId"), 16).unwrap_or(0),
        store_id: value("StoreId").to_owned(),
        storage_bytes: size.unwrap_or(0) << 20,
        ..Default::default()
    };
    let exe = exe.to_string_lossy().replace('/', "\\");
    let entry = child("ExecutableList").and_then(|list| list.children().find(|n| {
        n.has_tag_name("Executable") && n.attribute("Name").is_some_and(|name| {
            name.replace('/', "\\").eq_ignore_ascii_case(&exe)
        })
    }));
    let shell = child("ShellVisuals");
    let attr = |over, default| entry.and_then(|n| n.attribute(over)).filter(|s| !s.is_empty())
        .or_else(|| shell.and_then(|n| n.attribute(default))).unwrap_or("");
    let asset = |name: &str| {
        let path = Path::new(name);
        (!name.is_empty() && path.components().all(|c| matches!(c, std::path::Component::Normal(_) | std::path::Component::CurDir)))
            .then(|| root.join(path))
    };
    let name = attr("OverrideDisplayName", "DefaultDisplayName");
    let visuals = ShellVisuals {
        name: name.to_owned(),
        small_logo: asset(attr("OverrideSquare44x44Logo", "Square44x44Logo")),
        large_logo: asset(attr("OverrideLogo", "Square150x150Logo"))
            .or_else(|| asset(attr("OverrideSquare480x480Logo", "Square480x480Logo"))),
    };
    (title, visuals)
}

static TITLE: Mutex<Option<Title>> = Mutex::new(None);

#[cfg(test)]
mod manifest_tests {
    use super::*;

    #[test]
    fn shell_visuals_follow_the_launched_executable() {
        let xml = r#"<Game><TitleId>1A</TitleId><StoreId> example </StoreId>
            <PersistentLocalStorage><SizeMB>2</SizeMB></PersistentLocalStorage>
            <ShellVisuals DefaultDisplayName="Snow &amp; Ice" Square44x44Logo="icons/small.png"
                         Square150x150Logo="icons/large.png"/>
            <ExecutableList><Executable Name="bin/EDITOR.exe" OverrideDisplayName="Éditeur"
                         OverrideLogo="icons/editor.png"/></ExecutableList></Game>"#;
        let root = Path::new("package");
        let (title, game) = package_manifest(xml, root, Path::new("game.exe"));
        assert_eq!((title.id, title.store_id.as_str(), title.storage_bytes), (26, "example", 2 << 20));
        assert_eq!(game.name, "Snow & Ice");
        assert_eq!(game.large_logo, Some(root.join("icons/large.png")));
        let (_, editor) = package_manifest(xml, root, Path::new(r"bin\editor.exe"));
        assert_eq!(editor.name, "Éditeur");
        assert_eq!(editor.large_logo, Some(root.join("icons/editor.png")));
        assert_eq!(editor.small_logo, game.small_logo);
        assert_eq!(editor.small_logo, Some(root.join("icons/small.png")));
    }
}

pub fn set_title(title: Title) {
    *TITLE.lock().unwrap_or_else(|e| e.into_inner()) = Some(title);
}

/// The running title; the default (id 0, no storage) until set.
pub fn title() -> Title {
    TITLE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
        .unwrap_or_default()
}

/// Gives the process the console's millisecond timers. Titles pace
/// themselves with short waits (the title's audio mixer sleeps
/// about 4 ms per 5.3 ms block) and cannot tune the timer on the console;
/// a desktop process waits in 15.6 ms ticks unless it asks for finer ones,
/// and Windows 11 drops that request while the window is hidden unless the
/// process opts out. Process-wide, for the whole run.
pub fn use_console_timers() {
    use windows_sys::Win32::Media::timeBeginPeriod;
    use windows_sys::Win32::System::Threading::{
        GetCurrentProcess, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION, PROCESS_POWER_THROTTLING_STATE,
        ProcessPowerThrottling, SetProcessInformation,
    };
    let keep = PROCESS_POWER_THROTTLING_STATE {
        Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: PROCESS_POWER_THROTTLING_IGNORE_TIMER_RESOLUTION,
        StateMask: 0,
    };
    // SAFETY: plain process settings; `keep` outlives the call.
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            (&raw const keep).cast(),
            size_of_val(&keep) as u32,
        );
        timeBeginPeriod(1);
    }
}
