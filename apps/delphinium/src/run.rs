use std::path::Path;

use anyhow::{Context, Result};

use crate::Profile;

pub fn run(
    exe: &Path,
    strict: bool,
    execute: bool,
    console: Option<Profile>,
    stream_budget: Option<u64>,
    card_budget: Option<u64>,
    title_args: &[String],
) -> Result<()> {
    use std::sync::Arc;
    use loader::hle::{HleResolver, HostPolicy};
    use loader::{BindReport, WithTitleDlls};

    // A title that relaunched itself: the old process must be gone first.
    loader::hle::modules::lifecycle::wait_for_previous();
    let cfg = crate::config::Config::load()?;
    let original = std::fs::read(exe).with_context(|| format!("reading {}", exe.display()))?;
    let prepared = loader::prepare(&original)?;
    let original_hash = prepared.original_hash.clone();
    let hash = prepared.original_hash.to_hex();
    let build = loader::game::identify(&hash);
    match build {
        Some(build) => println!("build          {} ({hash})", build.label),
        None => println!("build          unknown ({hash})"),
    }

    let title_dir = exe.parent().unwrap_or(Path::new("."));
    let (title, visuals) = loader::hle::runtime::read_package(exe);
    d3d12x::set_window_host(&crate::window::WINDOW);
    loader::hle::modules::lifecycle::on_window_chrome_message(crate::window::alt_enter);
    crate::window::on_presenter_message(Some(loader::hle::modules::lifecycle::presenter_message));
    crate::window::set_window_visuals(
        &visuals.name,
        visuals.small_logo.as_deref(),
        visuals.large_logo.as_deref(),
    );
    let settings = cfg.data_dir.join(format!("{:08X}", title.id)).join("settings.ini");
    let images = cfg.cache_subdir("images")?;
    loader::hle::modules::d3d12x::use_shader_cache(cfg.cache_subdir("shaders")?, pipelines_dir(&cfg, &settings)?);
    // Our replacement shaders, before the title starts.
    d3d12x::shader_replace::open().map_err(anyhow::Error::msg)?;
    // DirectStorage's decoded results, beside the translations.
    loader::hle::modules::dstorage::use_cache(cfg.cache_subdir("dstorage")?);
    let image = Arc::new(loader::load(&prepared, &images)?);
    // The title's watchdog is fed while a draw or dispatch waits for its
    // pipeline (`d3d12x::pipeline`, "wait for every pipeline").
    if let Some(heartbeat) = loader::watchdog_heartbeat(image.base(), &original_hash) {
        d3d12x::pipeline::feed_watchdog_at(heartbeat);
    }

    // The program is mapped from the copy `load` wrote: the file's bytes
    // and their patched copy are not read again, and were held for the
    // whole run (two blocks of 114.7 MB each for the title, in
    // physical memory: one run's memory map).
    drop(prepared);
    loader::hle::runtime::set_main_image(image.base());
    loader::hle::runtime::set_image_path(image.base(), exe);
    loader::hle::modules::kernel::set_title_args(exe, title_args);
    println!(
        "mapped at      {:#x} (preferred {:#x})",
        image.base(),
        image.info().image_base
    );
    let resolver = HleResolver::new(if strict {
        HostPolicy::none()
    } else {
        HostPolicy::default()
    });
    let wanted = |dll: &str| title_dll(&resolver.host, dll);
    let storage = cfg.data_subdir(&format!("{:08X}/storage", title.id))?;
    println!(
        "title          {:08X}, storage {} ({} MB)",
        title.id,
        storage.display(),
        title.storage_bytes >> 20
    );
    // The console's fixed drives: the package as `G:`, temporary files `T:`.
    loader::hle::modules::files::mount_at('G', title_dir);
    let temp = cfg.data_subdir(&format!("{:08X}/temp", title.id))?;
    loader::hle::modules::files::mount_at('T', &temp);
    loader::hle::runtime::set_title(loader::hle::runtime::Title { storage, ..title });
    // The command line's console, else the one chosen in the settings menu
    // (kept beside the settings file), else Series X.
    let chosen = loader::hle::settings::chosen_console(&loader::hle::runtime::title().settings_file());
    loader::hle::settings::console_from_command_line(console.is_some());
    let console = console
        .map(|c| match c {
            Profile::SeriesX => d3d12x::console::Console::SeriesX,
            Profile::SeriesS => d3d12x::console::Console::SeriesS,
            Profile::Ps5 => d3d12x::console::Console::Ps5,
            Profile::Ps5Pro => d3d12x::console::Console::Ps5Pro,
            Profile::Max => d3d12x::console::Console::Max,
        })
        .or(chosen)
        .unwrap_or(d3d12x::console::Console::SeriesX);
    d3d12x::console::set(console);
    println!("profile        {}", d3d12x::console::current().name());
    d3d12x::cardmem::ask(card_budget.map(|mb| mb << 20));
    let dlls = loader::load_title_dlls(image.info(), title_dir, &images, &wanted)?;
    for (name, dll) in &dlls {
        println!("title dll      {name} at {:#x}", dll.base());
        loader::hle::runtime::set_image_path(dll.base(), &title_dir.join(name));
    }

    let with_dlls = WithTitleDlls {
        inner: &resolver,
        dlls: &dlls,
    };
    let show = |name: &str, report: BindReport| {
        println!(
            "bound          {name}: {} hle, {} host, {} title, {} missing",
            report.hle,
            report.host,
            report.title,
            report.missing.len()
        );
        for m in &report.missing {
            println!("  missing      {}!{}", m.dll, m.symbol);
        }
    };
    for (name, dll) in &dlls {
        show(name, dll.bind_imports(&with_dlls)?);
    }
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy();
    show(&exe_name, image.bind_imports(&with_dlls)?);
    if !execute {
        println!("not executing (pass --execute to start the title)");
        return Ok(());
    }

    // Native PlayStation button prompts (Cross / Circle / Square / Triangle / L1-R2 / Touchpad)
    // and PC Keyboard key-cap prompts:
    //   DELPHINIUM_PROMPTS=auto (default), chosen once at start:
    //     DELPHINIUM_CONTROLS=mnk                      -> keyboard key caps
    //     a DualSense/DS4 pad is connected       -> PlayStation prompts
    //     DELPHINIUM_CONTROLS=pad, or an XInput pad    -> stock Xbox prompts
    //     no controller at all                   -> keyboard key caps
    //   DELPHINIUM_PROMPTS=playstation|ps|dualsense: force PlayStation prompts
    //   DELPHINIUM_PROMPTS=keys|keycaps|keyboard|kb: force PC keyboard key-cap prompts
    //   DELPHINIUM_PROMPTS=xbox: keep stock Xbox prompts
    {
        use loader::game::prompts::{ActiveDevice, PromptPreference, Style};
        let asked = prompts_asked(std::env::var_os("DELPHINIUM_PROMPTS").as_deref());
        let initial_style = match asked {
            PromptsAsked::Auto => auto_prompt_style(),
            PromptsAsked::Xbox => None,
            PromptsAsked::Forced(style) => Some(style),
        };
        let pref = match asked {
            PromptsAsked::Auto => PromptPreference::Auto,
            PromptsAsked::Xbox => PromptPreference::Xbox,
            PromptsAsked::Forced(Style::KeyCaps) => PromptPreference::KeyCaps,
            PromptsAsked::Forced(Style::PlayStation) => PromptPreference::PlayStation,
        };
        let initial_device = match initial_style {
            Some(Style::PlayStation) => ActiveDevice::PlayStation,
            None => ActiveDevice::Xbox,
            Some(Style::KeyCaps) => ActiveDevice::Kbm,
        };
        loader::game::prompts::set_preference(pref);
        loader::game::prompts::set_active_device(initial_device);

        if loader::hle::modules::gameinput::mouse::mnk_enabled() {
            loader::game::prompts::use_bound_keys(
                loader::hle::modules::gameinput::mouse::bound_keys(),
            );
        }

        if asked != PromptsAsked::Xbox
            && let Some(b) = build
        {
            let fallback_style = initial_style.unwrap_or(Style::KeyCaps);
            let label = match asked {
                PromptsAsked::Auto => "Live auto (KB+M / Xbox / PlayStation)",
                PromptsAsked::Forced(Style::PlayStation) => "PlayStation symbols",
                PromptsAsked::Forced(Style::KeyCaps) => "Keyboard key caps",
                PromptsAsked::Xbox => unreachable!(),
            };
            match unsafe { loader::game::prompts::install(&image, b.key_prompts, fallback_style) } {
                Ok(()) => println!("prompts        {label}: hook placed"),
                Err(refused) => println!("prompts        {label}: {refused}"),
            }
        }
        loader::hle::modules::gameinput::install_dualsense_triggers();
    }
    // Reserve a virtual-only cushion below 4 GiB before the host D3D12 device
    // (e.g. AMD `amdxc64.dll`) is created, so the title's 32-bit descriptor
    // heap reservation always fits.
    loader::hle::modules::xmem::reserve_low4g_cushion();
    // Release DualSense adaptive triggers and stop pad rumble if `run` returns
    // normally or unwinds after startup.
    struct PadReleaseGuard;
    impl Drop for PadReleaseGuard {
        fn drop(&mut self) {
            loader::hle::modules::gameinput::shutdown();
        }
    }
    let _pad_release = PadReleaseGuard;
    // The settings file before the hooks that read it.
    let settings_file = loader::hle::runtime::title().settings_file();
    loader::hle::settings::load(settings_file.clone());
    let window_size = loader::hle::settings::window_size(&settings_file);
    crate::window::set_startup_window(window_size.dimensions());
    loader::hle::modules::lifecycle::set_window_size(window_size.dimensions());
    let res = loader::hle::settings::output(crate::window::display_size(), window_size);
    let series_s = matches!(console, d3d12x::console::Console::SeriesS);
    if u64::from(res.0) * 9 != u64::from(res.1) * 16 {
        let legacy = d3d12x::hud_layout::selected_virtual_size(res)
            .context("HUD dimensions exceed supported texture limits")?;
        crate::hud_virtual::install(image.base(), &hash, &original, res)?;
        // SAFETY: the mapped image is live and no title thread has started.
        unsafe { crate::hooks::ultrawide_output(&hash, image.base(), series_s, res, legacy)? };
        let _ = d3d12x::NATIVE_OUTPUT.set(res);
        println!("resolution     native SDR display mode {}x{}", res.0, res.1);
    } else {
        crate::hooks::ui_pool_for_resolution(&hash, image.base(), series_s, res);
    }
    drop(original);
    loader::report_crashes();
    loader::log_crashes_to(temp.with_file_name("crashes.log"));
    loader::hle::modules::kernel::report_host_aborts();
    loader::hle::runtime::use_console_timers();
    bvh_builder(&image, &hash)?;
    crate::hooks::constant_uploads(&hash, image.base());
    crate::hooks::audio_mix_unlock(&hash, image.base());
    crate::hooks::spatial_audio_init(&hash, image.base());
    crate::hooks::capacities(&hash, image.base());
    crate::hooks::range_allocator(&hash, image.base());
    crate::pieces::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::stream_pager(&hash, image.base(), stream_budget.map(|mb| mb << 20)).map_err(anyhow::Error::msg)?;
    crate::mips::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::streamed_final(&hash, image.base());
    crate::hooks::render_phases_create(&hash, image.base());
    crate::hooks::post_frame_token(&hash, image.base());
    crate::hooks::global_tables(&hash, image.base());
    // SAFETY: mapped image is live and no title thread has started yet.
    unsafe {
        loader::game::rt_local_shadows::apply(image.base(), image.info().size_of_image as usize, |ask| {
            let sec = ask.secondary.map(|s| (s.primary_map, s.secondary_map, s.secondary_atlas));
            match d3d12x::rt_shadow_unpack::record(ask.list, ask.packed, ask.target, sec) {
                1 => loader::game::rt_local_shadows::Recorded::Unpacked,
                2 => loader::game::rt_local_shadows::Recorded::Composited,
                _ => loader::game::rt_local_shadows::Recorded::Nothing,
            }
        });
        loader::game::rtultra::install(image.base(), image.info().size_of_image as usize);
    }
    crate::hooks::descriptor_tables(&hash, image.base());
    crate::hooks::wcheap_final(&hash, image.base());
    dlss(&hash, &image)?;
    if crate::hud_virtual::stage_address().is_some()
        && let Some(mode) = loader::game::hooks::hooks(&hash).and_then(|hooks| hooks.upscaler_mode)
        && let Some(&output) = d3d12x::NATIVE_OUTPUT.get()
        && crate::hooks::frame_reset_for_hud(image.base(), &mode)
    {
        crate::hud_virtual::configure_live(image.base(), image.base() + mode.reset_request, output);
    }
    crate::hooks::view_pool_free(&hash, image.base());
    crate::hooks::stream_band_choice(&hash, image.base());
    crate::hooks::settings(&hash, image.base());
    crate::hooks::lod_scale(&hash, image.base());
    crate::hooks::first_person(&hash, image.base());
    crate::hooks::rain_height_range(&hash, image.base());
    // The mouse on the world map (build 1.0.2.1 only), before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { loader::hle::mapmouse::install(image.base()) };
    crate::copyback::install(&hash, image.base()).map_err(anyhow::Error::msg)?;
    crate::hooks::video_planes(&hash, image.base());
    crate::heap_events::heap_events(&hash, image.base());
    // Direct 1:1 mouse camera, before the title runs.
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { loader::hle::mousehook::install(image.base()) };
    // Keyboard driving and the vehicle camera auto-center switch (both opt-in).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { loader::hle::vehicle::install(&hash, image.base()) };
    // The title's own PC controls (wheel weapon cycling, headlights, drive-by
    // aim) and its right-stick minigames (build 1.0.2.1 only).
    // SAFETY: the mapped title image; no title thread runs yet.
    unsafe { loader::hle::native_actions::install(&hash, image.base()) };
    let late = LateDlls {
        host: resolver.host.clone(),
        title_dir: title_dir.to_owned(),
        cache_dir: images,
        mapped: std::sync::Mutex::new(dlls.clone()),
        lock: LoaderLock::default(),
    };
    loader::hle::runtime::set_title_dll_loader(Box::new(move |file| {
        late.load(file, show).map_err(|e| format!("{e:#}"))
    }));
    // SAFETY: imports are bound; from here on we run title code.
    let main = unsafe { image.spawn_main(dlls)? };
    let code = main
        .join()
        .map_err(|_| anyhow::anyhow!("title main thread panicked"))??;
    println!("title exited with {code}");
    Ok(())
}

/// The folder compiled pipelines are kept in: `DELPHINIUM_PIPELINE_CACHE_DIR`,
/// else `pipeline_cache_dir` of the title's settings file (read here, before
/// the title starts), else the cache's `pipelines`. A folder asked for that
/// cannot be made is said once, and the
/// cache's is used.
fn pipelines_dir(cfg: &crate::config::Config, settings: &Path) -> Result<std::path::PathBuf> {
    use crate::config::{PipelinesFrom, cache_dir_at, pipelines_override};
    let setting = loader::hle::settings::layer_value(settings, "pipeline_cache_dir");
    let env = std::env::var_os("DELPHINIUM_PIPELINE_CACHE_DIR");
    if let Some((dir, from)) = pipelines_override(env.as_deref(), setting.as_deref()) {
        let by = match from {
            PipelinesFrom::Env => "DELPHINIUM_PIPELINE_CACHE_DIR".to_owned(),
            PipelinesFrom::Settings => format!("pipeline_cache_dir in {}", settings.display()),
        };
        match cache_dir_at(&dir) {
            Ok(dir) => {
                let fixed = from == PipelinesFrom::Env && pipelines_override(None, setting.as_deref()).is_some();
                println!(
                    "pipelines      kept in {} (from {by}){}",
                    dir.display(),
                    if fixed { "; fixed by the environment: pipeline_cache_dir (DELPHINIUM_PIPELINE_CACHE_DIR)" } else { "" }
                );
                return Ok(dir);
            }
            Err(e) => tracing::warn!(
                "pipeline cache: {} (from {by}) cannot be used ({e:#}); the cache's pipelines folder is used",
                dir.display()
            ),
        }
    }
    cfg.cache_subdir("pipelines")
}

/// The title's calls into the console's ray-tracing structure builder
/// (`XboxBvhBuilder.dll`) go to `d3d12x::bvh`, which answers the prebuild with the host's
/// sizes and the build, rehydrate and copy calls with host structures alone (the prebuild with
/// the DLL's own when the host has no ray tracing), and the title's structure memory is the
/// layer's buffers (`crate::hooks::bvh_memory`). Only if all four imports are there and both
/// memory functions are detoured; else no import is touched (a detour placed runs the function
/// as it was), and nothing builds the title's structures.
fn bvh_builder(image: &loader::LoadedImage, hash: &str) -> Result<()> {
    use d3d12x::bvh;
    const DLL: &str = "xboxbvhbuilder";
    const PREBUILD: &str = "?GetRaytracingAccelerationStructurePrebuildInfo@XboxBvhBuilder@@";
    let imports = [
        (PREBUILD, bvh::prebuild as *const () as usize),
        ("?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::build as *const () as usize),
        ("?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@", bvh::rehydrate as *const () as usize),
        ("?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@", bvh::copy as *const () as usize),
    ];
    // All four first: one missing, or bound to nothing (the prebuild's is called without host
    // ray tracing), leaves every slot as it was.
    let bound = |symbol: &str| image.bound_import(DLL, symbol).is_some_and(|(_, at)| at != 0);
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| !bound(symbol)) {
        tracing::warn!("hook: none for the ray-tracing structure builder: no bound import {missing}");
        return Ok(());
    }
    if !crate::hooks::bvh_memory(hash, image.base()) {
        tracing::warn!("hook: none for the ray-tracing structure builder: its structure memory's functions are not detoured");
        return Ok(());
    }
    let mut console_prebuild = 0;
    for (symbol, entry) in imports {
        let original = image.hook_import(DLL, symbol, entry)?;
        if symbol == PREBUILD {
            console_prebuild = original.unwrap_or(0);
        }
        tracing::debug!("hook: {symbol} (host ray tracing)");
    }
    bvh::now_hooked(console_prebuild);
    Ok(())
}

/// The title's FidelityFX upscaler is answered by DLSS, FSR or DittoSR
/// (`d3d12x::dlss`, `d3d12x::fsr`): the four FidelityFX imports go to the
/// layer and the title's upscaler pick is detoured to the FidelityFX path.
/// Everything is checked first (the build's hooks, the imports, NGX, AMD's
/// runtime and DittoSR's on the host device); each one missing is said, and
/// with none the title is left as it is.
fn dlss(hash: &str, image: &loader::LoadedImage) -> Result<()> {
    use d3d12x::dlss;
    const DLL: &str = "amd_fidelityfx_loader_xbox";
    let mode = loader::game::hooks::hooks(hash).and_then(|h| h.upscaler_mode);
    let not_used = |why: &str| {
        println!("dlss           not used: {why}");
        dlss::not_used(why);
        if let Some(mode) = mode {
            crate::hooks::upscaler_mode_pick_only(image.base(), &mode);
        }
    };
    let Some(mode) = mode else {
        println!("dlss           not used: no hooks for this build (the upscaler's pick)");
        dlss::not_used("no hooks for this build (the upscaler's pick)");
        return Ok(());
    };
    let imports = [
        ("ffxCreateContext", dlss::create_context as *const () as usize),
        ("ffxDestroyContext", dlss::destroy_context as *const () as usize),
        ("ffxDispatch", dlss::dispatch as *const () as usize),
        ("ffxQuery", dlss::query as *const () as usize),
    ];
    if let Some((missing, _)) = imports.iter().find(|(symbol, _)| image.bound_import(DLL, symbol).is_none()) {
        not_used(&format!("no import {missing}"));
        return Ok(());
    }
    // Each upscaler readied by itself: one missing leaves the other.
    let mut ready = false;
    let amd = d3d12x::ffx::Library::Amd;
    for (upscaler, name, prepared) in [
        (dlss::DLSS, "DLSS", dlss::prepare()),
        (dlss::FSR, "FSR", d3d12x::fsr::prepare(amd)),
    ] {
        match prepared {
            Ok(line) => {
                println!("dlss           {name}: {line}");
                ready = true;
            }
            Err(why) => {
                println!("dlss           {name} not there: {why}");
                dlss::missing(upscaler, &why);
            }
        }
    }
    if !ready {
        not_used("neither DLSS nor FSR is there");
        return Ok(());
    }
    // The imports first: only the FidelityFX path calls them, and it is not
    // taken until the pick is detoured. The console's FidelityFX code is
    // never called.
    for (symbol, entry) in imports {
        image.hook_import(DLL, symbol, entry)?;
        tracing::debug!("hook: {symbol} (upscaler)");
    }
    crate::hooks::upscaler_mode(image.base(), &mode);
    Ok(())
}

/// DLLs the host or our runtime provide are never taken from the title.
fn title_dll(host: &loader::hle::HostPolicy, dll: &str) -> bool {
    !host.allows(dll) && !loader::hle::registry().iter().any(|m| m.serves(dll))
}

/// Title DLLs the title loads itself (`LoadLibrary`) that nothing imports,
/// e.g. The title's upscaler behind its FidelityFX loader.
struct LateDlls {
    host: loader::hle::HostPolicy,
    title_dir: std::path::PathBuf,
    cache_dir: std::path::PathBuf,
    /// Every title DLL mapped so far, to bind new ones against.
    mapped: std::sync::Mutex<Vec<(String, loader::LoadedImage)>>,
    lock: LoaderLock,
}

impl LateDlls {
    /// Every `LoadLibrary` of the title comes here first. Returns a title
    /// image called `file`, mapping it and the title DLLs it needs first,
    /// binding them and running their `DllMain` on the calling thread, as
    /// the Windows loader would; `None` if `file` is no title image.
    fn load(
        &self,
        file: &str,
        show: impl Fn(&str, loader::BindReport),
    ) -> Result<Option<usize>> {
        use loader::hle::runtime::{forget_image, image_named, set_image_path};
        // Waits while another thread initialises a DLL; a `DllMain` that
        // loads another DLL re-enters.
        self.lock.hold(|| {
            if let Some(base) = image_named(file) {
                return Ok(Some(base));
            }
            let new = {
                let mut mapped = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
                let wanted = |dll: &str| title_dll(&self.host, dll) && image_named(dll).is_none();
                let new = loader::load_title_dll(
                    file,
                    &self.title_dir,
                    &self.cache_dir,
                    &wanted,
                )?;
                let hle = loader::hle::HleResolver::new(self.host.clone());
                let old = loader::WithTitleDlls {
                    inner: &hle,
                    dlls: &mapped,
                };
                let resolver = loader::WithTitleDlls {
                    inner: &old,
                    dlls: &new,
                };
                for (name, dll) in &new {
                    println!(
                        "title dll      {name} at {:#x} (loaded by the title)",
                        dll.base()
                    );
                    show(name, dll.bind_imports(&resolver)?);
                    set_image_path(dll.base(), &self.title_dir.join(name));
                }
                // Visible before their `DllMain`s run, which may load more.
                mapped.extend(new.iter().cloned());
                new
            };
            let failed = new.iter().enumerate().find_map(|(i, (name, dll))| {
                // SAFETY: bound above, dependencies attached first.
                let attached = unsafe { dll.attach() };
                attached
                    .err()
                    .map(|e| (i, e.context(format!("attaching {name}"))))
            });
            let Some((i, error)) = failed else {
                return Ok(new.last().map(|(_, dll)| dll.base()));
            };
            // As `LoadLibrary` does when a `DllMain` fails: detach what this
            // load attached (the failed one too) and unmap all of it.
            let bases: Vec<_> = new.iter().map(|(_, d)| d.base()).collect();
            self.mapped
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .retain(|(_, d)| !bases.contains(&d.base()));
            for (_, done) in new[..=i].iter().rev() {
                // SAFETY: attached (or failing to) on this thread just now.
                unsafe { done.detach() };
            }
            for (_, dll) in new {
                forget_image(dll.base());
                // SAFETY: detached, and no title code holds it yet.
                unsafe { dll.unload() };
            }
            Err(error)
        })
    }
}

/// The Windows loader lock's shape: one thread at a time, re-entered by
/// the thread that holds it.
#[derive(Default)]
struct LoaderLock {
    owner: std::sync::Mutex<(Option<std::thread::ThreadId>, usize)>,
    free: std::sync::Condvar,
}

impl LoaderLock {
    fn hold<T>(&self, f: impl FnOnce() -> T) -> T {
        let me = std::thread::current().id();
        let lock = || self.owner.lock().unwrap_or_else(|e| e.into_inner());
        {
            let mut owner = lock();
            while owner.0.is_some_and(|o| o != me) {
                owner = self.free.wait(owner).unwrap_or_else(|e| e.into_inner());
            }
            *owner = (Some(me), owner.1 + 1);
        }
        // Released on every path out of `hold`, including a panicking `f`:
        // otherwise a panic inside a DLL load leaves the count at 1 and the
        // owner at a dead thread, and every later `hold` waits forever.
        struct Release<'a>(&'a LoaderLock);
        impl Drop for Release<'_> {
            fn drop(&mut self) {
                let mut owner = self.0.owner.lock().unwrap_or_else(|e| e.into_inner());
                owner.1 -= 1;
                if owner.1 == 0 {
                    owner.0 = None;
                    self.0.free.notify_one();
                }
            }
        }
        let _release = Release(self);
        f()
    }
}

#[cfg(test)]
mod loader_lock_tests {
    use super::LoaderLock;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A panicking closure inside `hold` must not leak the lock: later
    /// `hold`s from other threads must still get in (pre-fix they hang,
    /// because the owner stays `Some(dead thread)` and the count at 1).
    #[test]
    fn hold_releases_the_lock_when_the_closure_panics() {
        let lock = Arc::new(LoaderLock::default());
        let panicked = {
            let lock = lock.clone();
            // Keep the panic message out of the test log.
            let hook = std::panic::take_hook();
            std::panic::set_hook(Box::new(|_| {}));
            let result = std::thread::spawn(move || {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| lock.hold(|| panic!("dll load failed"))))
            })
            .join()
            .expect("the worker thread itself must not panic");
            std::panic::set_hook(hook);
            result
        };
        assert!(panicked.is_err(), "the panic must propagate out of hold");

        let counter = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = mpsc::channel();
        let worker = {
            let lock = lock.clone();
            let counter = counter.clone();
            std::thread::spawn(move || {
                lock.hold(|| {
                    counter.fetch_add(1, Ordering::SeqCst);
                });
                let _ = tx.send(());
            })
        };
        // Fail rather than hang if the lock leaked.
        assert!(
            rx.recv_timeout(Duration::from_secs(2)).is_ok(),
            "hold() deadlocked after a panicking load"
        );
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        let _ = worker.join();
    }
}

/// What `DELPHINIUM_PROMPTS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PromptsAsked {
    /// `auto`, and unset, empty or unknown: chosen at start.
    Auto,
    /// `xbox`: the title's own prompts.
    Xbox,
    /// `playstation` (`ps`, `dualsense`) or `keys` (`keycaps`, `keyboard`, `kb`).
    Forced(loader::game::prompts::Style),
}

/// `DELPHINIUM_PROMPTS`, as [`d3d12x::switch::word`] reads it.
fn prompts_asked(value: Option<&std::ffi::OsStr>) -> PromptsAsked {
    use loader::game::prompts::Style;
    let words = [
        "auto",
        "playstation",
        "ps",
        "dualsense",
        "keys",
        "keycaps",
        "keyboard",
        "kb",
        "xbox",
    ];
    match d3d12x::switch::word_in("DELPHINIUM_PROMPTS", value, &words) {
        Some("xbox") => PromptsAsked::Xbox,
        Some("playstation" | "ps" | "dualsense") => PromptsAsked::Forced(Style::PlayStation),
        Some("keys" | "keycaps" | "keyboard" | "kb") => PromptsAsked::Forced(Style::KeyCaps),
        _ => PromptsAsked::Auto,
    }
}

/// The prompt style `DELPHINIUM_PROMPTS=auto` picks, once at start: key caps when
/// mouse & keyboard is asked for (`DELPHINIUM_CONTROLS=mnk`) or no controller is
/// connected, PlayStation symbols for a DualSense/DS4, else the stock Xbox
/// prompts (`None`).
fn auto_prompt_style() -> Option<loader::game::prompts::Style> {
    use loader::hle::modules::gameinput::{self, mouse::ControlsMode};
    let mode = gameinput::mouse::controls_mode();
    let style = pick_prompt_style(
        mode,
        gameinput::playstation_pad_present,
        gameinput::xinput_pad_present,
    );
    tracing::info!(
        controls = match mode {
            ControlsMode::Mnk => "mnk",
            ControlsMode::Pad => "pad",
            ControlsMode::Auto => "auto",
        },
        style = match style {
            Some(loader::game::prompts::Style::KeyCaps) => "key caps",
            Some(loader::game::prompts::Style::PlayStation) => "PlayStation",
            None => "Xbox",
        },
        "prompts: DELPHINIUM_PROMPTS=auto picked the button style"
    );
    style
}

/// [`auto_prompt_style`]'s choice; the pad checks are asked only when needed
/// (an empty XInput slot is slow to answer).
fn pick_prompt_style(
    mode: loader::hle::modules::gameinput::mouse::ControlsMode,
    playstation_pad: impl FnOnce() -> bool,
    xinput_pad: impl FnOnce() -> bool,
) -> Option<loader::game::prompts::Style> {
    use loader::game::prompts::Style;
    use loader::hle::modules::gameinput::mouse::ControlsMode;
    if mode == ControlsMode::Mnk {
        Some(Style::KeyCaps)
    } else if playstation_pad() {
        Some(Style::PlayStation)
    } else if mode == ControlsMode::Pad || xinput_pad() {
        None
    } else {
        Some(Style::KeyCaps)
    }
}

#[cfg(test)]
mod prompt_style_tests {
    use super::{PromptsAsked, pick_prompt_style, prompts_asked};
    use loader::game::prompts::Style;
    use loader::hle::modules::gameinput::mouse::ControlsMode;
    use std::ffi::OsStr;

    #[test]
    fn prompts_variable_maps_each_word_to_its_style() {
        let asked = |v: &str| prompts_asked(Some(OsStr::new(v)));
        assert_eq!(prompts_asked(None), PromptsAsked::Auto, "unset");
        assert_eq!(asked("auto"), PromptsAsked::Auto);
        assert_eq!(asked("xbox"), PromptsAsked::Xbox);
        for v in ["playstation", "ps", "dualsense", " PS "] {
            assert_eq!(asked(v), PromptsAsked::Forced(Style::PlayStation), "{v:?}");
        }
        for v in ["keys", "keycaps", "keyboard", "kb", "Keys\r"] {
            assert_eq!(asked(v), PromptsAsked::Forced(Style::KeyCaps), "{v:?}");
        }
    }

    #[test]
    fn prompts_variable_reads_empty_and_unknown_as_auto() {
        for v in ["", "key", "playstation5", "1"] {
            let asked = prompts_asked(Some(OsStr::new(v)));
            assert_eq!(asked, PromptsAsked::Auto, "{v:?}");
        }
    }

    #[test]
    fn mouse_and_keyboard_asked_for_shows_key_caps_even_with_pads() {
        assert_eq!(pick_prompt_style(ControlsMode::Mnk, || true, || true), Some(Style::KeyCaps));
    }

    #[test]
    fn playstation_pad_shows_playstation_symbols() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || true, || false), Some(Style::PlayStation));
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || true, || false), Some(Style::PlayStation));
    }

    #[test]
    fn xbox_pad_or_pad_mode_keeps_xbox_prompts() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || true), None);
        assert_eq!(pick_prompt_style(ControlsMode::Pad, || false, || false), None);
    }

    #[test]
    fn no_controller_shows_key_caps() {
        assert_eq!(pick_prompt_style(ControlsMode::Auto, || false, || false), Some(Style::KeyCaps));
    }

    #[test]
    fn mnk_never_asks_about_pads() {
        let style = pick_prompt_style(
            ControlsMode::Mnk,
            || panic!("PlayStation check asked"),
            || panic!("XInput check asked"),
        );
        assert_eq!(style, Some(Style::KeyCaps));
    }
}

/// The start options chosen in the settings menu (its own file beside the
/// title's settings file, `loader::hle::settings`): each variable the
/// environment does not set is set from it, each budget the command line
/// does not give is taken from it. Run before the advisor, mods and title.
pub fn menu_choices(exe: &Path, stream: Option<u64>, card: Option<u64>) -> (Option<u64>, Option<u64>) {
    let Ok(cfg) = crate::config::Config::load() else { return (stream, card) };
    let (title, _) = loader::hle::runtime::read_package(exe);
    let Ok(storage) = cfg.data_subdir(&format!("{:08X}/storage", title.id)) else { return (stream, card) };
    let settings = storage.with_file_name("settings.ini");
    let value = |key: &str| loader::hle::settings::menu_value(&settings, key);
    let vars: [(&str, &'static str, fn(&str) -> Option<&'static str>); 15] = [
        ("controls", "DELPHINIUM_CONTROLS", |v| match v {
            "mnk" => Some("mnk"),
            "pad" => Some("pad"),
            _ => None,
        }),
        ("prompts", "DELPHINIUM_PROMPTS", |v| match v {
            "xbox" => Some("xbox"),
            "playstation" => Some("playstation"),
            "keys" => Some("keys"),
            _ => None,
        }),
        ("ds_triggers", "DELPHINIUM_DS_TRIGGERS", |v| match v {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        }),
        ("ds_trigger_strength", "DELPHINIUM_DS_TRIGGER_STRENGTH", |v| match v {
            "medium" => Some("medium"),
            "weak" => Some("weak"),
            "off" => Some("off"),
            _ => None,
        }),
        ("ds_lightbar", "DELPHINIUM_DS_LIGHTBAR", |v| match v {
            "off" => Some("off"),
            "blue" => Some("blue"),
            "red" => Some("red"),
            "amber" => Some("amber"),
            "magenta" => Some("magenta"),
            "white" => Some("white"),
            _ => None,
        }),
        ("ds_haptics", "DELPHINIUM_DS_HAPTICS", |v| match v {
            "0" => Some("0"),
            "1" => Some("1"),
            _ => None,
        }),
        ("haptics_gain", "DELPHINIUM_HAPTICS_GAIN_DB", |v| match v {
            "0" => Some("0"),
            "4" => Some("4"),
            "6" => Some("6"),
            "8" => Some("8"),
            "10" => Some("10"),
            "12" => Some("12"),
            "14" => Some("14"),
            _ => None,
        }),
        ("perf_overlay", "DELPHINIUM_PERF_OVERLAY", |v| match v {
            "mini" => Some("mini"),
            "1" | "medium" => Some("medium"),
            _ => None,
        }),
        ("advisor", "DELPHINIUM_NO_ADVISOR", |v| (v == "0").then_some("1")),
        ("stretch", "DELPHINIUM_STRETCH", |v| (v == "1").then_some("1")),
        ("panel_corner", "DELPHINIUM_PANEL_CORNER", |v| match v {
            "top-right" => Some("top-right"),
            "bottom-left" => Some("bottom-left"),
            "bottom-right" => Some("bottom-right"),
            _ => None,
        }),
        ("panel_opacity", "DELPHINIUM_PANEL_OPACITY", |v| match v {
            "0" => Some("0"),
            "25" => Some("25"),
            "75" => Some("75"),
            "100" => Some("100"),
            _ => None,
        }),
        ("panel_small_detail", "DELPHINIUM_PANEL_SMALL_DETAIL", |v| (v == "0").then_some("0")),
        ("panel_scale", "DELPHINIUM_PANEL_SCALE", |v| match v {
            "50" => Some("50"),
            "60" => Some("60"),
            "70" => Some("70"),
            "80" => Some("80"),
            "90" => Some("90"),
            "110" => Some("110"),
            "120" => Some("120"),
            "130" => Some("130"),
            "140" => Some("140"),
            "150" => Some("150"),
            _ => None,
        }),
        ("panel_color", "DELPHINIUM_PANEL_COLOR", |v| match v {
            "plum" => Some("plum"),
            "graphite" => Some("graphite"),
            "navy" => Some("navy"),
            "petrol" => Some("petrol"),
            "forest" => Some("forest"),
            "wine" => Some("wine"),
            "violet" => Some("violet"),
            "brown" => Some("brown"),
            "midnight" => Some("midnight"),
            _ => None,
        }),
    ];
    for (key, var, to) in vars {
        if std::env::var_os(var).is_some() {
            continue;
        }
        if let Some(to) = value(key).as_deref().and_then(to) {
            // SAFETY: at the start, before any thread of ours reads the environment.
            unsafe { std::env::set_var(var, to) };
            loader::hle::settings::set_by_menu(var);
            println!("settings       menu: {var}={to}");
        }
    }
    let budget = |key: &str| value(key).and_then(|v| crate::parse_budget_mb(&v).ok());
    (stream.or_else(|| budget("stream_budget")), card.or_else(|| budget("card_budget")))
}
