//! The title's graphics settings the layer offers the player (the
//! settings file and the menu over the game, `loader::hle::settings`):
//! where each lies in the title's settings block, its type, the values
//! offered, and when a change reaches the picture.
//!
//! The block (0x6F8 bytes) is the one `frame_settings_mgr_apply` takes
//! and makes current: a profile part at +0x10 and the system part at
//! +0x450, whose graphics part is at +0x460, its advanced graphics part
//! at +0x4E0 and its video part at +0x628. Offsets here are of the
//! block, as read in the title's code.

/// The size of a settings block.
pub const BLOCK_SIZE: usize = 0x6F8;

/// How a field is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// One byte, 0 or 1.
    Bool,
    U32,
    I32,
    F32,
}

/// What an option sets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// A field of the title's settings block, at this offset.
    Field { at: usize, kind: Kind },
    /// What answers the title's upscaler (`d3d12x::dlss`): 1 DLSS, 2 FSR,
    /// 3 the title's own TAA; auto (0) the console's own.
    Upscaler,
    /// The render height (`loader::hle::settings` `ask_render`): the size
    /// the upscaler takes up to the output's.
    RenderHeight,
    HudScale,
    /// The levels below the title's choice every streamed texture is asked
    /// for (`d3d12x::cardmem` `ask_texture_drop`): 0 to 2.
    TextureDetail,
    /// Opt-in NVAPI CPU-Visible VRAM (CVV) for NVIDIA GPUs with Resizable BAR /
    /// expanded BAR1 (> 256 MiB) when D3D12 `GPU_UPLOAD` is unavailable: 0 off, 1 on.
    NvapiCvv,
    /// The title's first-person view (`loader::hle::firstperson`): 0 off,
    /// 1 on.
    FirstPerson,
}

impl Target {
    /// The text of what the layer does with one of its own options left
    /// at default; `None` for a field of the title's, whose default is the
    /// title's value.
    pub const fn layer_default(self) -> Option<&'static str> {
        match self {
            Target::Field { .. } => None,
            Target::Upscaler => Some("auto"),
            Target::RenderHeight => Some("the console's render height"),
            Target::HudScale => Some("100%"),
            Target::TextureDetail => Some("full"),
            Target::NvapiCvv => Some("off"),

            Target::FirstPerson => Some("off"),
        }
    }

    /// Whether it sets fields of the title's settings block (else it is one
    /// of the layer's own options).
    pub const fn in_block(self) -> bool {
        match self {
            Target::Field { .. } => true,
            Target::Upscaler
            | Target::RenderHeight
            | Target::HudScale
            | Target::TextureDetail
            | Target::NvapiCvv
            | Target::FirstPerson => false,
        }
    }
}

/// The title's output size, two u32 fields of the block
/// (video.resolutionFullscreen): frame_settings_fill_device_cfg copies it
/// into the device config, and rdev_init makes the window and the back
/// buffers at that size, once.
pub const OUTPUT_AT: (usize, usize) = (0x654, 0x658);
/// advancedGraphics.scalingMode, an i32 of the block: the title's render
/// ratio by [`RATIOS`] (frame_render_ratio_by_mode_q), on the restart list.
pub const SCALING_MODE_AT: usize = 0x594;
/// The render ratios of the title's scaling modes, by mode.
pub const RATIOS: [(u32, u32); 11] =
    [(1, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (7, 8), (9, 10), (11, 12), (14, 15), (29, 30)];
/// The output sizes the title's HUD and UI memory hooks support: the
/// ultrawide two by `ultrawide_output`, the others by
/// `ui_pool_for_resolution` (`apps/delphinium` `hooks.rs`).
pub const OUTPUTS: [(u32, u32); 7] =
    [(3840, 2160), (5120, 1440), (3440, 1440), (2560, 1440), (1920, 1080), (1664, 936), (1280, 720)];

/// The supported output for a display: of [`OUTPUTS`] whose shape is
/// nearest the display's, the one of the nearest height (the lower of two
/// as near).
pub fn output_for(display: (u32, u32)) -> (u32, u32) {
    let shape = |(w, h): (u32, u32)| (f64::from(w) / f64::from(h.max(1))).ln();
    let off = |o: &(u32, u32)| (shape(*o) - shape(display)).abs();
    let nearest = OUTPUTS.iter().map(off).fold(f64::INFINITY, f64::min);
    OUTPUTS
        .into_iter()
        .filter(|o| off(o) - nearest < 1e-3)
        .min_by_key(|o| (o.1.abs_diff(display.1), o.1))
        .expect("one output at least")
}

/// The render height: the one asked, else the title's ratio of its scaling
/// mode `title_mode` times the console's output height (with a mode of no
/// ratio, the output's); never above the output's.
pub fn render_height(asked: Option<u32>, title_mode: u32, console: u32, output: u32) -> u32 {
    let default = || RATIOS.get(title_mode as usize).map_or(output, |&(a, b)| console * a / b);
    asked.unwrap_or_else(default).min(output)
}

/// The render width for a render `height`: the output's shape.
pub fn render_width(height: u32, (width, output): (u32, u32)) -> u32 {
    (u64::from(width) * u64::from(height) / u64::from(output.max(1))) as u32
}

/// The scaling mode of the title's TAA whose ratio is nearest `height`
/// of the `output` height.
pub fn nearest_mode(height: u32, output: u32) -> u32 {
    let want = f64::from(height) / f64::from(output.max(1));
    let off = |&(a, b): &(u32, u32)| (f64::from(a) / f64::from(b) - want).abs();
    (0..RATIOS.len()).min_by(|&i, &j| off(&RATIOS[i]).total_cmp(&off(&RATIOS[j]))).unwrap_or(0) as u32
}

/// When a changed value reaches the game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// While it runs: the title does not list the field among those
    /// whose change needs a restart (`frame_settings_needs_restart_cmp`),
    /// and the change goes the way the title's own changes go (its
    /// settings manager's set, then its commit at the manager's update).
    Now,
    /// While it runs, by the title's frame reset: the title lists the
    /// field among those whose change it keeps apart
    /// (`frame_settings_needs_restart_cmp`). Its settings manager's set
    /// puts such a change into its restart-pending block and asks for a
    /// frame reset; at the next frame boundary the render thread commits
    /// the block, gives the alias pool back, runs the 48 callbacks that
    /// make the targets, pools and passes again from the current
    /// settings, and builds the pool anew (the frame reset).
    /// The change goes to the same set as one that takes
    /// effect at once.
    Reset,
    /// At the next start, for the reason given: the field's only reader
    /// runs once.
    Start(&'static str),
}

/// The page of the menu and the section of the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Page {
    /// Fields whose effect was read in the title's code, and the layer's
    /// own option.
    Picture,
    /// Fields the title reads whose effect on this host is not known.
    Untested,
}

/// One value offered: its text in the file and the menu, and the number
/// stored (as the field's kind; for one of the layer's own options, as its
/// [`Target`] says).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub text: &'static str,
    pub value: f64,
}

/// One option of the file and the menu.
#[derive(Debug, Clone, Copy)]
pub struct Setting {
    /// The file's key (ours, not the title's).
    pub key: &'static str,
    pub page: Page,
    pub label: &'static str,
    /// What it does, in one line.
    pub about: &'static str,
    pub target: Target,
    pub choices: &'static [Choice],
    pub when: When,
    /// An environment variable that sets the same thing and wins over
    /// the file.
    pub env: Option<&'static str>,
}

const fn c(text: &'static str, value: f64) -> Choice {
    Choice { text, value }
}

const SWITCH: &[Choice] = &[c("off", 0.0), c("on", 1.0)];
/// The title's quality levels (its enum table 0x146D70D18 also has
/// Custom 4 and Special 5, which are not offered).
const QUALITY: &[Choice] = &[c("low", 0.0), c("medium", 1.0), c("high", 2.0), c("ultra", 3.0)];

const fn field(at: usize, kind: Kind) -> Target {
    Target::Field { at, kind }
}

const fn untested(
    key: &'static str,
    label: &'static str,
    about: &'static str,
    at: usize,
    kind: Kind,
    choices: &'static [Choice],
    when: When,
) -> Setting {
    Setting { key, page: Page::Untested, label, about, target: field(at, kind), choices, when, env: None }
}

/// Graphics dial differences for the PS5 Pro (`0xCAFEBABE`) profile relative to
/// Xbox Series X (`0xBEEFBABE`). Base PS5 shares Series X's graphics dials
/// (1440p internal render, TAA upscaling, RTGI medium, RT reflections, shadow maps).
pub const PS5_PRO_BASE_DIALS: &[(&str, f64)] = &[
    ("bvh_quality", 3.0),                 // ultra
    ("global_illumination_quality", 2.0), // high
    ("shadow_alpha_shadow_quality", 2.0), // high / full
    ("rt_directional_shadows", 1.0),      // on
    ("rt_local_shadows", 1.0),            // on
    ("directional_shadow_quality", 1.0),  // 1280 fallback with RT sun shadows
    ("local_shadow_quality", 0.0),        // low fallback with RT local shadows
];

/// PS5 Pro default `motion_blur_scale`, applied only when neither `motion_blur`
/// nor `motion_blur_scale` is explicitly overridden by the user.
pub const PS5_PRO_MOTION_BLUR_SCALE: f64 = 1.5;

/// Graphics dial defaults for the `Max` profile: maxes out every detail,
/// quality, ray-tracing, shadow, water, volumetric, hair/fur, foliage, and
/// distance setting while leaving display/timing/preference dials alone.
pub const MAX_BASE_DIALS: &[(&str, f64)] = &[
    // Quality levels (3.0 = ultra)
    ("directional_shadow_quality", 3.0),
    ("global_illumination_quality", 3.0),
    ("lighting_quality", 3.0),
    ("local_shadow_quality", 3.0),
    ("mirror_quality", 3.0),
    ("particle_quality", 3.0),
    ("reflection_quality", 3.0),
    ("subsurface_scatter_quality", 3.0),
    ("tessellation", 3.0),
    ("texture_quality", 3.0),
    ("alpha_transmission", 3.0),
    ("bvh_quality", 3.0),
    ("decal_quality", 3.0),
    ("deepsurface_quality", 3.0),
    ("fur_display_quality", 3.0),
    ("hair_gpu_memory_budget", 3.0),
    ("hair_simulation_quality", 3.0),
    ("texture_streaming_quality", 3.0),
    ("people_texture_limit", 3.0),
    ("people_props_texture_limit", 3.0),
    ("pom_quality", 3.0),
    ("rt_directional_shadows", 3.0),
    ("rt_local_shadows", 3.0),
    ("shadow_alpha_shadow_quality", 3.0),
    ("shadow_grass_shadows", 3.0),
    ("shadow_soft_shadows", 3.0),
    ("tree_quality", 3.0),
    ("imposter_quality", 3.0),
    ("vehicle_texture_limit", 3.0),
    ("volumetrics_lighting_quality", 3.0),
    ("water_lighting_quality", 3.0),
    ("water_simulation_quality", 3.0),
    ("water_surface_wave_sim_quality", 3.0),
    ("water_tessellation_quality", 3.0),
    ("weapon_texture_limit", 3.0),
    ("timecycle_quality", 3.0),
    // Resolution, sample counts, and culling
    ("directional_screen_space_shadow_quality", 3.0),
    ("world_height_shadow_quality", 3.0),
    ("ssro_sample_count", 8.0),
    ("decoration_texture_shift", 0.0),
    ("lens_flares_screen_res_div_exponent", 0.0),
    ("water_reflection_res_x", 2048.0),
    ("water_reflection_res_y", 1024.0),
    ("vehicle_hd_count", 8.0),
    ("texture_upgrades_a_frame", 40.0),
    ("small_cull_threshold", 0.0),
    // Detail/feature switches
    ("damage_models_enabled", 1.0),
    ("rt_lod_light_shadows", 1.0),
    ("rt_dynamic_shadows", 1.0),
    ("shadow_alpha_tinted_shadows", 1.0),
    ("shadow_long_shadows", 1.0),
    ("shadow_particle_shadows", 1.0),
    ("tree_tessellation_enabled", 1.0),
    ("volumetrics_raymarch_resolution_unclamped", 1.0),
    ("water_reflection_ssr", 1.0),
    ("map_msaa", 1.0),
    ("vrs_enabled", 0.0),
    // Distance / LOD scales
    ("grass_lod", 4.0),
    ("object_detail_distance", 4.0),
    ("texture_distance_all", 4.0),
    ("texture_distance_high_mat", 1.0),
    ("texture_distance_medium_mat", 2.0),
    ("texture_distance_low_mat", 4.0),
    ("texture_distance_buildings", 4.0),
    ("texture_distance_objects", 4.0),
    ("texture_distance_hd_models", 4.0),
    ("texture_distance_lone_hd", 4.0),
    ("texture_distance_distant", 8.0),
    ("texture_distance_far_1", 16.0),
    ("texture_distance_far_2", 32.0),
    ("texture_distance_far_3", 64.0),
    ("texture_distance_far_4", 128.0),
];

/// Keys of options renamed so that the file's key spells the menu's label
/// (old key, current key). A settings file with an old key still loads: the
/// line is read, and saved again, under the current key.
pub const RENAMED_KEYS: &[(&str, &str)] = &[
    ("lod_scale", "object_detail_distance"),
    ("tex_lod_scale_global", "texture_distance_all"),
    ("tex_lod_scale_mat_high", "texture_distance_high_mat"),
    ("tex_lod_scale_mat_med", "texture_distance_medium_mat"),
    ("tex_lod_scale_mat_low", "texture_distance_low_mat"),
    ("tex_lod_scale_buildings", "texture_distance_buildings"),
    ("tex_lod_scale_objects", "texture_distance_objects"),
    ("tex_lod_scale_hd", "texture_distance_hd_models"),
    ("tex_lod_scale_orphan_hd", "texture_distance_lone_hd"),
    ("tex_lod_scale_lod", "texture_distance_distant"),
    ("tex_lod_scale_slod1", "texture_distance_far_1"),
    ("tex_lod_scale_slod2", "texture_distance_far_2"),
    ("tex_lod_scale_slod3", "texture_distance_far_3"),
    ("tex_lod_scale_slod4", "texture_distance_far_4"),
    ("max_tex_upgrades_per_frame", "texture_upgrades_a_frame"),
    ("decoration_resolution_shift", "decoration_texture_shift"),
    ("manual_mip_bias", "texture_level_bias"),
    ("ped_max_texture_quality", "people_texture_limit"),
    ("ped_prop_max_texture_quality", "people_props_texture_limit"),
    ("vehicle_max_texture_quality", "vehicle_texture_limit"),
    ("weapon_max_texture_quality", "weapon_texture_limit"),
];

/// The current key of a renamed option's old key; none for any other key.
pub fn renamed_key(key: &str) -> Option<&'static str> {
    RENAMED_KEYS.iter().find(|(old, _)| *old == key).map(|&(_, new)| new)
}

/// Every option, in the order of the file and the menu. Left out of the
/// title's graphics, advanced graphics and video parts: what the layer's
/// presentation decides on this host (adapter and output, the other
/// resolutions, refresh rate, the window, triple buffering) and the HDR
/// fields (the layer's swap chain is not an HDR one).
pub const SETTINGS: &[Setting] = &[
    Setting {
        key: "frame_rate",
        page: Page::Picture,
        label: "Frame-rate cap",
        about: "Frames a second the title aims for: the frame interval it asks for and the least step of its game clock.",
        // video.frameRateLimit: frame_settings_apply_display_q makes the
        // target interval and the game timer's least step from it at
        // every apply.
        target: field(0x660, Kind::U32),
        choices: &[c("30", 30.0), c("40", 40.0), c("60", 60.0), c("120", 120.0)],
        when: When::Now,
        env: Some("DELPHINIUM_FRAME_RATE"),
    },
    Setting {
        key: "upscaler",
        page: Page::Picture,
        label: "Upscaler",
        about: "What upscales the render size to the output, the display's own size. auto: as the console does, the title's own TAA on Series X and PS5, and on Series S / PS5 Pro DLSS where the card has it, else FSR. taa: the title's own TAA, at its render ratio nearest the resolution. dlss: NVIDIA DLSS. fsr: AMD FSR (FSR 4 on the AMD cards that have it, else FSR 3.1).",
        target: Target::Upscaler,
        choices: &[c("auto", 0.0), c("taa", 3.0), c("dlss", 1.0), c("fsr", 2.0)],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "resolution",
        page: Page::Picture,
        label: "Resolution",
        about: "Render size, as a height; the width follows the output's shape, and the output is the display's own size. Default: the title's own render ratio of the console's output (2160 lines on Series X, 1080 on Series S). At the output's height or above nothing is upscaled: the upscaler only anti-aliases. DLSS and FSR take any height, to 16 pixels; the title's TAA its nearest ratio.",
        target: Target::RenderHeight,
        choices: &[c("2160p", 2160.0), c("1440p", 1440.0), c("1080p", 1080.0), c("900p", 900.0), c("720p", 720.0)],
        when: When::Reset,
        env: Some("DELPHINIUM_RESOLUTION"),
    },
    Setting {
        key: "hud_scale",
        page: Page::Picture,
        label: "HUD scale",
        about: "Experimental radar size, anchored at the bottom left.",
        target: Target::HudScale,
        choices: &[c("50%", 0.5), c("75%", 0.75), c("100%", 1.0), c("125%", 1.25), c("150%", 1.5)],
        when: When::Now,
        env: Some("DELPHINIUM_HUD_SCALE"),
    },
    Setting {
        key: "texture_detail",
        page: Page::Picture,
        label: "Texture detail",
        about: "Streamed textures one or two levels coarser than the title asks for, at every distance: each level down takes about three quarters off the nearest textures' memory on the card. For a card whose memory fills (the VRAM row of the panel, F9).",
        target: Target::TextureDetail,
        choices: &[c("full", 0.0), c("1 level down", 1.0), c("2 levels down", 2.0)],
        when: When::Now,
        env: Some("DELPHINIUM_TEXTURE_DETAIL"),
    },
    Setting {
        key: "nvapi_cvv",
        page: Page::Picture,
        label: "NVAPI CPU-Visible VRAM (CVV)",
        about: "Opt-in NVIDIA NVAPI CPU-visible VRAM for NVIDIA GPUs with Resizable BAR / expanded BAR1 (> 256 MiB) when D3D12 GPU_UPLOAD is unavailable (e.g. RTX 20 Turing or Windows 10 / pre-24H2 RTX 30/40/50). Off by default; takes effect on next start.",
        target: Target::NvapiCvv,
        choices: &[c("off", 0.0), c("on", 1.0)],
        when: When::Start("host GPU upload buffers are chosen once at device startup"),
        env: Some("DELPHINIUM_CVV"),
    },
    Setting {
        key: "first_person",
        page: Page::Picture,
        label: "First-person view",
        about: "The view from the character's eyes, on foot and driving (the title has it, no control of its reaches it). F7 switches it too. Game build 1.0.2.1 only.",
        target: Target::FirstPerson,
        choices: SWITCH,
        when: When::Now,
        env: Some("DELPHINIUM_FIRST_PERSON"),
    },
    Setting {
        key: "taa",
        page: Page::Picture,
        label: "Temporal anti-aliasing",
        about: "The title's temporal anti-aliasing: 0 turns it off, above 0 on (1 is the title's default).",
        // graphics.taa: frame_settings_apply_sharpen_taa_fsr (> 0, == 1).
        target: field(0x4CC, Kind::I32),
        choices: &[c("0", 0.0), c("1", 1.0), c("2", 2.0)],
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur",
        page: Page::Picture,
        label: "Motion blur",
        about: "The title's motion blur.",
        // advancedGraphics.motionBlur: frame_settings_apply_motion_blur.
        target: field(0x56C, Kind::Bool),
        choices: SWITCH,
        when: When::Reset,
        env: None,
    },
    Setting {
        key: "motion_blur_limit",
        page: Page::Picture,
        label: "Motion blur limit",
        about: "Longest blur, the limit of the motion blur's length (the title's default is 16).",
        // advancedGraphics.motionBlurLimit: read every frame by
        // frame_settings_apply_motion_blur.
        target: field(0x570, Kind::F32),
        choices: &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "motion_blur_scale",
        page: Page::Picture,
        label: "Motion blur scale",
        about: "Strength of the motion blur, a factor on its length (the title's default is 1).",
        target: field(0x574, Kind::F32),
        choices: &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0)],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "gamma",
        page: Page::Picture,
        label: "Gamma",
        about: "The picture's gamma, 2.4 at the title's default of 15 (gamma x 0.0533 + 1.6).",
        // graphics.gamma: frame_render_settings_init_q at the renderer's
        // start, and frame_settings_listener_gamma_q, a listener of the
        // settings manager's, at every apply that changes it.
        target: field(0x490, Kind::U32),
        choices: &[
            c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("5", 5.0), c("6", 6.0), c("7", 7.0),
            c("8", 8.0), c("9", 9.0), c("10", 10.0), c("11", 11.0), c("12", 12.0), c("13", 13.0), c("14", 14.0),
            c("15", 15.0), c("16", 16.0), c("17", 17.0), c("18", 18.0), c("19", 19.0), c("20", 20.0), c("21", 21.0),
            c("22", 22.0), c("23", 23.0), c("24", 24.0), c("25", 25.0), c("26", 26.0), c("27", 27.0), c("28", 28.0),
            c("29", 29.0), c("30", 30.0),
        ],
        when: When::Now,
        env: None,
    },
    Setting {
        key: "sync_interval",
        page: Page::Picture,
        label: "Sync interval",
        about: "Display refreshes a frame (off: none, the picture may tear); at default 1.",
        // video.vSync: frame_settings_target_fps.
        target: field(0x664, Kind::U32),
        choices: &[c("off", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)],
        when: When::Reset,
        env: None,
    },
    untested("desired_fps", "Desired frame rate", "A frame rate the title keeps beside the cap; no reader of it was found.", 0x49c, Kind::U32, &[c("30", 30.0), c("40", 40.0), c("60", 60.0)], When::Now),
    untested("directional_shadow_quality", "Sun shadow quality", "Quality of the sun's shadows.", 0x4a0, Kind::I32, QUALITY, When::Reset),
    untested("global_illumination_quality", "Global illumination quality", "Quality of the global illumination.", 0x4a8, Kind::I32, QUALITY, When::Reset),
    untested("graphics_quality_preset", "Graphics quality preset", "The title's graphics preset number; no reader of it was found.", 0x4ac, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    untested("lighting_quality", "Lighting quality", "Quality of the lighting.", 0x4b4, Kind::I32, QUALITY, When::Now),
    untested("local_shadow_quality", "Local shadow quality", "Quality of the shadows of local lights.", 0x4b8, Kind::I32, QUALITY, When::Reset),
    untested("mirror_quality", "Mirror quality", "Quality of mirror reflections.", 0x4bc, Kind::I32, QUALITY, When::Reset),
    untested("particle_quality", "Particle quality", "Quality of particles.", 0x4c0, Kind::I32, QUALITY, When::Now),
    untested("reflection_quality", "Reflection quality", "Quality of reflections.", 0x4c4, Kind::I32, QUALITY, When::Reset),
    untested("subsurface_scatter_quality", "Subsurface scattering", "Quality of subsurface scattering (skin and the like).", 0x4c8, Kind::I32, QUALITY, When::Reset),
    untested("tessellation", "Tessellation", "Tessellation level.", 0x4d0, Kind::I32, QUALITY, When::Now),
    untested("texture_quality", "Texture quality", "Texture quality; no reader of it was found.", 0x4d4, Kind::I32, QUALITY, When::Now),
    untested("volumetrics_quality", "Volumetrics quality", "Quality of volumetric effects (fog, light shafts).", 0x4d8, Kind::I32, QUALITY, When::Now),
    untested("water_quality", "Water quality", "Quality of water.", 0x4dc, Kind::I32, QUALITY, When::Now),
    untested("async_compute_enabled", "Asynchronous compute", "Lets the title run work on its asynchronous compute queue.", 0x4f0, Kind::Bool, SWITCH, When::Now),
    untested("alpha_transmission", "Light through thin surfaces", "Quality of light through thin surfaces (leaves, cloth).", 0x4f4, Kind::I32, QUALITY, When::Now),
    untested("bvh_quality", "Ray-tracing structure quality", "Quality of the ray-tracing structures.", 0x4f8, Kind::I32, QUALITY, When::Now),
    untested("damage_models_enabled", "Damage models", "Damage models of vehicles and objects.", 0x4fc, Kind::Bool, SWITCH, When::Now),
    untested("decal_quality", "Decal quality", "Quality of decals.", 0x500, Kind::I32, QUALITY, When::Now),
    untested("decoration_texture_shift", "Decoration texture shift", "Resolution of decoration textures, as a power-of-two shift down.", 0x504, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Reset),
    untested("deepsurface_quality", "Deep surface quality", "Quality of deep surfaces (snow, mud, sand that deforms).", 0x508, Kind::I32, QUALITY, When::Reset),
    untested("directional_screen_space_shadow_quality", "Sun screen-space shadows", "Quality of the sun's screen-space shadows.", 0x50c, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    untested("fur_display_quality", "Fur display quality", "Quality of fur.", 0x514, Kind::I32, QUALITY, When::Now),
    untested("grass_lod", "Grass detail distance", "Distance scale of grass detail.", 0x518, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("hair_gpu_memory_budget", "Hair memory budget", "Memory budget of hair on the card.", 0x51c, Kind::I32, QUALITY, When::Now),
    untested("hair_simulation_quality", "Hair simulation quality", "Quality of the hair simulation.", 0x520, Kind::I32, QUALITY, When::Now),
    untested("object_detail_distance", "Object detail distance", "Distance scale of object detail.", 0x524, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_all", "Texture distance, all", "Texture detail distance scale, all textures.", 0x528, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_high_mat", "Texture distance, high mat.", "Texture detail distance scale, high-detail materials.", 0x52c, Kind::F32, &[c("0.0625", 0.0625), c("0.125", 0.125), c("0.1875", 0.1875), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("texture_distance_medium_mat", "Texture distance, medium mat.", "Texture detail distance scale, medium-detail materials.", 0x530, Kind::F32, &[c("0.125", 0.125), c("0.25", 0.25), c("0.375", 0.375), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("2", 2.0)], When::Now),
    untested("texture_distance_low_mat", "Texture distance, low mat.", "Texture detail distance scale, low-detail materials.", 0x534, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_buildings", "Texture distance, buildings", "Texture detail distance scale, buildings.", 0x538, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_objects", "Texture distance, objects", "Texture detail distance scale, objects.", 0x53c, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_hd_models", "Texture distance, HD models", "Texture detail distance scale, high-detail models.", 0x540, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_lone_hd", "Texture distance, lone HD", "Texture detail distance scale, high-detail models without a parent.", 0x544, Kind::F32, &[c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_distance_distant", "Texture distance, distant", "Texture detail distance scale, distant models.", 0x548, Kind::F32, &[c("0.5", 0.5), c("1", 1.0), c("1.5", 1.5), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("texture_distance_far_1", "Texture distance, far 1", "Texture detail distance scale, far models, level 1.", 0x54c, Kind::F32, &[c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("16", 16.0)], When::Now),
    untested("texture_distance_far_2", "Texture distance, far 2", "Texture detail distance scale, far models, level 2.", 0x550, Kind::F32, &[c("2", 2.0), c("4", 4.0), c("6", 6.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("32", 32.0)], When::Now),
    untested("texture_distance_far_3", "Texture distance, far 3", "Texture detail distance scale, far models, level 3.", 0x554, Kind::F32, &[c("4", 4.0), c("8", 8.0), c("12", 12.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("64", 64.0)], When::Now),
    untested("texture_distance_far_4", "Texture distance, far 4", "Texture detail distance scale, far models, level 4.", 0x558, Kind::F32, &[c("8", 8.0), c("16", 16.0), c("24", 24.0), c("32", 32.0), c("48", 48.0), c("64", 64.0), c("128", 128.0)], When::Now),
    untested("small_cull_threshold", "Small object cull size", "Size under which small objects are not drawn.", 0x55c, Kind::F32, &[c("0", 0.0), c("0.5", 0.5), c("1", 1.0), c("2", 2.0), c("4", 4.0)], When::Now),
    untested("texture_upgrades_a_frame", "Texture upgrades a frame", "Texture detail upgrades the streamer makes a frame at most.", 0x560, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("5", 5.0), c("10", 10.0), c("20", 20.0), c("40", 40.0)], When::Now),
    untested("texture_streaming_quality", "Texture streaming quality", "Quality of texture streaming.", 0x564, Kind::I32, QUALITY, When::Now),
    untested("lens_flares_screen_res_div_exponent", "Lens flare resolution shift", "Resolution of lens flares, as a power-of-two division of the screen.", 0x568, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0)], When::Now),
    untested("people_texture_limit", "People texture limit", "Highest texture quality of people.", 0x57c, Kind::I32, QUALITY, When::Now),
    untested("people_props_texture_limit", "People props texture limit", "Highest texture quality of people's props.", 0x580, Kind::I32, QUALITY, When::Now),
    untested("pom_quality", "Parallax occlusion quality", "Quality of parallax occlusion mapping.", 0x584, Kind::I32, QUALITY, When::Now),
    untested("rt_directional_shadows", "Ray-traced sun shadows", "Ray-traced shadows of the sun.", 0x588, Kind::I32, QUALITY, When::Now),
    untested("rt_local_shadows", "Ray-traced local shadows", "Ray-traced shadows of local lights.", 0x58c, Kind::I32, QUALITY, When::Now),
    untested("rt_lod_light_shadows", "Ray-traced distant lights", "Ray-traced shadows of distant lights.", 0x590, Kind::Bool, SWITCH, When::Now),
    untested("rt_dynamic_shadows", "Ray-traced moving shadows", "Ray-traced shadows of moving objects.", 0x591, Kind::Bool, SWITCH, When::Now),
    untested("shadow_alpha_shadow_quality", "See-through shadow quality", "Quality of shadows of see-through surfaces.", 0x59c, Kind::I32, QUALITY, When::Now),
    untested("shadow_alpha_tinted_shadows", "Tinted see-through shadows", "Tinted shadows of see-through surfaces.", 0x5a0, Kind::Bool, SWITCH, When::Now),
    untested("shadow_grass_shadows", "Grass shadows", "Quality of grass shadows.", 0x5a4, Kind::I32, QUALITY, When::Now),
    untested("shadow_long_shadows", "Long shadows", "Long shadows.", 0x5a8, Kind::Bool, SWITCH, When::Now),
    untested("shadow_particle_shadows", "Particle shadows", "Shadows of particles.", 0x5a9, Kind::Bool, SWITCH, When::Now),
    untested("shadow_soft_shadows", "Soft shadows", "Soft shadows.", 0x5ac, Kind::I32, QUALITY, When::Reset),
    untested("sharpen_intensity", "Sharpening strength (adv.)", "A second sharpening strength, of the advanced part; no reader of it was found.", 0x5b4, Kind::F32, &[c("0", 0.0), c("0.25", 0.25), c("0.5", 0.5), c("0.75", 0.75), c("1", 1.0), c("1.25", 1.25), c("1.5", 1.5), c("2", 2.0)], When::Now),
    untested("ssro_sample_count", "Screen-space samples", "Samples of the screen-space reflection and occlusion.", 0x5b8, Kind::I32, &[c("1", 1.0), c("2", 2.0), c("4", 4.0), c("8", 8.0)], When::Now),
    untested("transfer_queues_enabled", "Transfer queues", "Lets the title use its transfer queues.", 0x5c4, Kind::Bool, SWITCH, When::Now),
    untested("tree_quality", "Tree quality", "Quality of trees.", 0x5c8, Kind::I32, QUALITY, When::Now),
    untested("tree_tessellation_enabled", "Tree tessellation", "Tessellation of trees.", 0x5cc, Kind::Bool, SWITCH, When::Now),
    untested("imposter_quality", "Imposter quality", "Quality of imposters (flat stand-ins for distant objects).", 0x5d0, Kind::I32, QUALITY, When::Now),
    untested("vehicle_lod_bias", "Vehicle detail bias", "Detail bias of vehicles.", 0x5d4, Kind::F32, &[c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
    untested("vehicle_texture_limit", "Vehicle texture limit", "Highest texture quality of vehicles.", 0x5d8, Kind::I32, QUALITY, When::Now),
    untested("vehicle_hd_count", "High-detail vehicles", "Vehicles in high detail at once.", 0x5dc, Kind::I32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0), c("4", 4.0), c("6", 6.0), c("8", 8.0)], When::Now),
    untested("volumetrics_lighting_quality", "Volumetric lighting quality", "Quality of the lighting of volumetric effects.", 0x5e0, Kind::I32, QUALITY, When::Reset),
    untested("volumetrics_raymarch_resolution_unclamped", "Volumetric full resolution", "Ray marching of volumetric effects at an unclamped resolution.", 0x5e8, Kind::Bool, SWITCH, When::Reset),
    untested("water_lighting_quality", "Water lighting quality", "Quality of the lighting of water.", 0x5ec, Kind::I32, QUALITY, When::Reset),
    untested("water_reflection_res_x", "Water reflection width", "Width of the water reflection.", 0x5f0, Kind::I32, &[c("256", 256.0), c("512", 512.0), c("1024", 1024.0), c("2048", 2048.0)], When::Now),
    untested("water_reflection_res_y", "Water reflection height", "Height of the water reflection.", 0x5f4, Kind::I32, &[c("128", 128.0), c("256", 256.0), c("512", 512.0), c("1024", 1024.0)], When::Now),
    untested("water_reflection_ssr", "Water screen-space reflection", "Screen-space reflections on water.", 0x5f8, Kind::Bool, SWITCH, When::Now),
    untested("water_simulation_quality", "Water simulation quality", "Quality of the water simulation.", 0x604, Kind::I32, QUALITY, When::Reset),
    untested("water_surface_wave_sim_quality", "Water wave simulation", "Quality of the water surface wave simulation.", 0x608, Kind::I32, QUALITY, When::Now),
    untested("water_tessellation_quality", "Water tessellation", "Tessellation of water.", 0x60c, Kind::I32, QUALITY, When::Now),
    untested("weapon_texture_limit", "Weapon texture limit", "Highest texture quality of weapons.", 0x610, Kind::I32, QUALITY, When::Now),
    untested("world_height_shadow_quality", "Height-map shadow quality", "Quality of the world height-map shadows.", 0x614, Kind::F32, &[c("0", 0.0), c("1", 1.0), c("2", 2.0), c("3", 3.0)], When::Now),
    untested("map_msaa", "Map multisampling", "Multisampling of the map.", 0x618, Kind::Bool, SWITCH, When::Now),
    untested("vrs_enabled", "Variable-rate shading", "Variable-rate shading.", 0x619, Kind::Bool, SWITCH, When::Now),
    untested("timecycle_quality", "Time-of-day quality", "Quality of the time-of-day effects.", 0x61c, Kind::I32, QUALITY, When::Now),
    untested("texture_level_bias", "Texture level bias", "Texture level bias added by hand (below 0 sharper, above 0 blurrier).", 0x620, Kind::F32, &[c("-2", -2.0), c("-1", -1.0), c("-0.5", -0.5), c("0", 0.0), c("0.5", 0.5), c("1", 1.0)], When::Now),
];

#[cfg(test)]
mod renamed_tests {
    use super::{RENAMED_KEYS, SETTINGS, renamed_key};

    #[test]
    fn a_renamed_key_leads_to_an_option_and_its_old_key_is_no_option() {
        for &(old, new) in RENAMED_KEYS {
            assert!(SETTINGS.iter().any(|s| s.key == new), "{new} is no option");
            assert!(SETTINGS.iter().all(|s| s.key != old), "{old} is still an option");
            assert_eq!(renamed_key(old), Some(new));
        }
        assert_eq!(renamed_key("texture_distance_all"), None);
    }

    #[test]
    fn a_texture_distance_key_spells_its_label() {
        // "Texture distance, high mat." is texture_distance_high_mat.
        for s in SETTINGS.iter().filter(|s| s.label.starts_with("Texture distance, ")) {
            let tail: String = s.label["Texture distance, ".len()..]
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
                .collect();
            let tail = tail.trim_matches('_');
            assert_eq!(s.key, format!("texture_distance_{tail}"), "{}", s.label);
        }
    }
}

#[cfg(test)]
mod size_tests {
    use super::{nearest_mode, output_for, render_height, render_width};

    #[test]
    fn a_display_gets_the_nearest_output_of_its_shape() {
        // Supported sizes are their own.
        for o in super::OUTPUTS {
            assert_eq!(output_for(o), o);
        }
        assert_eq!(output_for((2560, 1600)), (2560, 1440));
        assert_eq!(output_for((1920, 1200)), (1920, 1080));
        assert_eq!(output_for((1366, 768)), (1280, 720));
        assert_eq!(output_for((3840, 1600)), (3440, 1440));
        assert_eq!(output_for((2560, 1080)), (3440, 1440));
        assert_eq!(output_for((7680, 2160)), (5120, 1440));
        assert_eq!(output_for((7680, 4320)), (3840, 2160));
        // As near to 1440 as to 2160: the lower.
        assert_eq!(output_for((3200, 1800)), (2560, 1440));
    }

    #[test]
    fn the_render_height_is_asked_or_the_titles_ratio_of_the_console_and_capped_at_the_output() {
        assert_eq!(render_height(Some(1080), 2, 2160, 1440), 1080);
        assert_eq!(render_height(Some(2160), 2, 2160, 1440), 1440);
        // Mode 2 is 2/3; mode 1 is 1/2.
        assert_eq!(render_height(None, 2, 2160, 2160), 1440);
        assert_eq!(render_height(None, 2, 2160, 1440), 1440);
        assert_eq!(render_height(None, 1, 2160, 1440), 1080);
        assert_eq!(render_height(None, 2, 1080, 1440), 720);
        assert_eq!(render_height(None, 1, 1080, 1440), 540);
        assert_eq!(render_height(None, 99, 2160, 1440), 1440);
    }

    #[test]
    fn the_render_width_keeps_the_outputs_shape() {
        assert_eq!(render_width(1080, (3440, 1440)), 2580);
        assert_eq!(render_width(720, (5120, 1440)), 2560);
        assert_eq!(render_width(1440, (3840, 2160)), 2560);
    }

    #[test]
    fn the_titles_taa_takes_the_nearest_of_its_ratios() {
        assert_eq!(nearest_mode(1440, 1440), 0);
        assert_eq!(nearest_mode(1080, 1440), 3);
        assert_eq!(nearest_mode(720, 1440), 1);
        assert_eq!(nearest_mode(900, 1440), 2);
        assert_eq!(nearest_mode(1440, 2160), 2);
        assert_eq!(nearest_mode(1400, 1440), 10);
        assert_eq!(nearest_mode(300, 1440), 1);
    }

    #[test]
    fn ps5_pro_base_dials_match_settings_table() {
        use super::{Kind, PS5_PRO_BASE_DIALS, PS5_PRO_MOTION_BLUR_SCALE, SETTINGS, Target};
        let expected = [
            ("bvh_quality", 0x4F8, 3.0),
            ("global_illumination_quality", 0x4A8, 2.0),
            ("shadow_alpha_shadow_quality", 0x59C, 2.0),
            ("rt_directional_shadows", 0x588, 1.0),
            ("rt_local_shadows", 0x58C, 1.0),
            ("directional_shadow_quality", 0x4A0, 1.0),
            ("local_shadow_quality", 0x4B8, 0.0),
        ];
        assert_eq!(PS5_PRO_BASE_DIALS.len(), expected.len());
        for (key, at, val) in expected {
            let s = SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
            assert_eq!(s.target, Target::Field { at, kind: Kind::I32 });
            assert!(s.choices.iter().any(|c| (c.value - val).abs() < 1e-4), "{key} missing {val}");
            assert!(PS5_PRO_BASE_DIALS.contains(&(key, val)), "{key}");
        }
        let mb = SETTINGS.iter().find(|s| s.key == "motion_blur_scale").unwrap();
        assert_eq!(mb.target, Target::Field { at: 0x574, kind: Kind::F32 });
        assert!(mb.choices.iter().any(|c| (c.value - PS5_PRO_MOTION_BLUR_SCALE).abs() < 1e-4));
    }

    #[test]
    fn max_base_dials_match_settings_table() {
        use super::{MAX_BASE_DIALS, SETTINGS};
        let mut seen = std::collections::HashSet::new();
        for &(key, val) in MAX_BASE_DIALS {
            assert!(seen.insert(key), "duplicate key {key} in MAX_BASE_DIALS");
            let s = SETTINGS.iter().find(|s| s.key == key).unwrap_or_else(|| panic!("missing {key}"));
            assert!(
                s.choices.iter().any(|c| (c.value - val).abs() < 1e-4),
                "{key} missing choice {val}"
            );
        }
    }
}
