//! `shader-diff`: differential runs of the compute, geometry, vertex, pixel
//! and mesh programs in the user's shader files ([`shader_diff::diff`]): each
//! program's world run on the console reference interpreter and its
//! translation on the host GPU, every buffer compared (a geometry
//! program's: the vertices it emits, as stream output writes them; a
//! vertex program's: what each vertex exports; a pixel program's: its
//! render targets; a mesh program's: its vertices and primitives, stored by
//! its translation rewritten, [`shader_diff::capture`]).
//!
//! The reference's samples with implicit derivatives (and at level 0, within
//! 2^-7 of its own) are the host's
//! ([`shader_diff::oracle`]): WARP's for the reference that WARP's run is
//! compared with, the card's, once WARP ran the translation, for the card's.
//!
//! Nothing that could hang the card runs on it. The reference runs first
//! and the host only gets the worlds it finished; then the translation runs
//! on WARP, in a child process of this program (`--warp-only`) that is
//! stopped after [`HOST_TIMEOUT`] (a timeout or a crash there is the verdict
//! "hangs on WARP"); only what finished on WARP runs on the hardware. A
//! translation that needs waves WARP does not run is skipped, or with
//! `--card-wide` run on the card alone, likewise in a child process
//! (`--card-only`) stopped after [`HOST_TIMEOUT`]: one that does not
//! finish there is "hangs on card", and the run goes on unless a hardware
//! device was removed ([`stops`]). A hardware device that is removed ends the
//! run. Each verdict is appended
//! to the results file as it is drawn (`--resume`), and a run with the same
//! file skips the programs already in it.
//!
//! `--draw-dump DIR` compares nothing: it draws each pixel or vertex
//! program's world ([`diff::pixel_draw`], [`diff::vertex_draw`]) with its
//! translation, on WARP and then on the card under the same rules, and
//! writes what the render targets, or the stream output, hold to `DIR`,
//! for the dumps of two builds to be compared. No reference runs.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use clap::Parser;
use loader::game::sgd5;
use shader_diff::diff::{self, Verdict};
use shader_diff::oracle;
use shaders::emit::host::{Host, adapter};

/// The process's allocator, as `delphinium`'s.
#[global_allocator]
static HEAP: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Files above this size are skipped.
const MAX_FILE: u64 = 2 << 30;

/// Keep archive pages file-backed while the reference and WARP child
/// allocate their worlds. The title's shader archive is about 393 MiB.
struct Archive {
    view: windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS,
    len: usize,
    // Keep the write-denying handle open until after unmapping.
    _file: std::fs::File,
}

impl Archive {
    fn open(path: &Path) -> Option<Self> {
        use std::os::windows::{fs::OpenOptionsExt, io::{AsRawHandle, FromRawHandle, OwnedHandle}};
        use windows_sys::Win32::Storage::FileSystem::FILE_SHARE_READ;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY};

        // FILE_SHARE_READ only. Fall back to an owned copy if a writer
        // already has the file open or the filesystem cannot map it.
        let file = std::fs::OpenOptions::new().read(true).share_mode(FILE_SHARE_READ).open(path).ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if len == 0 || len > isize::MAX as usize || len as u64 > MAX_FILE { return None; }
        // SAFETY: a live file handle, default security, no name, whole file.
        let mapping = unsafe {
            CreateFileMappingW(file.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null())
        };
        if mapping.is_null() { return None; }
        // SAFETY: the new handle belongs to us. The view holds its own
        // reference to the mapping once MapViewOfFile succeeds.
        let mapping = unsafe { OwnedHandle::from_raw_handle(mapping) };
        let view = unsafe { MapViewOfFile(mapping.as_raw_handle(), FILE_MAP_READ, 0, 0, len) };
        if view.Value.is_null() { return None; }
        Some(Self { view, len, _file: file })
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: the read-only view spans len bytes of the shader file.
        // The slice cannot outlive the view or the file's sharing lock.
        unsafe { std::slice::from_raw_parts(self.view.Value.cast(), self.len) }
    }
}

impl Drop for Archive {
    fn drop(&mut self) {
        // SAFETY: only a successful mapping is stored, and only unmapped here.
        unsafe { windows_sys::Win32::System::Memory::UnmapViewOfFile(self.view); }
    }
}

/// A shader container in a file: as is, or packed in an SGD5 record.
enum Source<'a> {
    Raw { offset: usize, data: &'a [u8] },
    Packed(sgd5::Record<'a>),
}

impl Source<'_> {
    /// The container bytes; `None` if a packed record is corrupt.
    fn bytes(&self) -> Option<Cow<'_, [u8]>> {
        match self {
            Source::Raw { data, .. } => Some(Cow::Borrowed(data)),
            Source::Packed(r) => r.unpack().map(Cow::Owned),
        }
    }

    fn label(&self) -> String {
        match self {
            Source::Raw { offset, .. } => format!("@{offset:#x}"),
            Source::Packed(r) => format!("@{:#x} {}", r.offset, r.name.unwrap_or("?")),
        }
    }
}

/// The packed records of SGD5 data, and every container stored as is (the
/// executable keeps some records uncompressed), found by its magic.
fn sources(data: &[u8]) -> Vec<Source<'_>> {
    let mut out: Vec<Source<'_>> = Vec::new();
    if sgd5::is_sgd5(data) {
        out.extend(sgd5::records(data).map(Source::Packed));
    }
    // Exactly the bytes the parser checked: what follows a container is not
    // part of it (nor of its hash).
    let raw = memchr::memmem::find_iter(data, b"DXBC").filter_map(|offset| {
        let size = shaders::Container::parse(&data[offset..]).ok()?.size;
        Some(Source::Raw {
            offset,
            data: &data[offset..offset + size],
        })
    });
    out.extend(raw);
    out
}

/// Paths given on the command line, or the game directory (`DELPHINIUM_GAME_DIR`).
fn default_paths(paths: Vec<PathBuf>) -> Result<Vec<PathBuf>> {
    let paths = if paths.is_empty() {
        let dir = std::env::var_os("DELPHINIUM_GAME_DIR").filter(|v| !v.is_empty());
        vec![dir.map(PathBuf::from).context("no paths given and DELPHINIUM_GAME_DIR is not set")?]
    } else {
        paths
    };
    for root in &paths {
        std::fs::metadata(root).with_context(|| format!("opening scan root {}", root.display()))?;
    }
    Ok(paths)
}

/// How long the translation may run on WARP, or with `--card-wide` on the
/// card alone (all seeds, after pipeline creation), before it counts as hung: in
/// [`HOST_WORLDS`] worlds, and as long again for each as many more ([`host_budget`]).
const HOST_TIMEOUT: Duration = Duration::from_secs(20);
const HOST_WORLDS: usize = 24;

/// [`HOST_TIMEOUT`] for a child that runs `worlds` worlds on the host (the fuzz's too),
/// two programs in each with `--versus`.
fn host_budget(worlds: usize) -> Duration {
    let runs = worlds * if HAND.get().is_some_and(|h| h.2) { 2 } else { 1 };
    HOST_TIMEOUT.mul_f64((runs as f64 / HOST_WORLDS as f64).max(1.0))
}

/// Separate budgets for the CPU reference and device and pipeline setup.
/// The driver can spend minutes compiling CS_ScreenProbes_ActivateRays.
const CPU_TIMEOUT: Duration = Duration::from_secs(600);

/// Slots of the host view heaps translations are made for here: the last
/// one null, and the title's slots end at a null slot below the room the
/// lists and root views' tables take (as `d3d12x`'s heaps, smaller).
const HOST_VIEWS: u32 = 1 << 14;
const HOST_ROOM: u32 = 256;

/// The child's line before it runs the translation on the host (then a tab and the worlds
/// it runs there).
const ON_HOST: &str = "@host";
const SETUP: &str = "@setup";
const REPLAY: &str = "@replay";
const RESUME: &str = "@resume";

fn replay_phase(start: bool) {
    phase(if start { REPLAY } else { RESUME });
}

fn phase(line: &str) {
    println!("{line}");
    let _ = std::io::stdout().flush();
}
/// The child's verdict line: this, a tab, the kind, a tab, the detail.
const VERDICT: &str = "@verdict";

/// Run the compute programs found (containers, SGD5 files) both ways
/// in random worlds of buffers: on the console reference interpreter
/// and translated on the host GPU, and compare every buffer they write;
/// geometry programs likewise, drawing triangles, the vertices they
/// emit compared, and vertex programs, what each vertex exports.
/// A translation runs on the card only after it finished on WARP in a
/// child process (in 20 s), and only in worlds the reference finished;
/// one that needs waves WARP does not run, only with --card-wide, on the
/// card alone in a child process.
#[derive(Parser)]
#[command(name = "shader-diff", version)]
struct Options {
    paths: Vec<PathBuf>,
    /// Only programs whose record name contains this, or whose key
    /// (container hash) starts with it (or one of the `|`-separated
    /// alternatives).
    #[arg(long)]
    filter: Option<String>,
    /// Run one plain seed in isolation. Use a separate resume file for each seed.
    #[arg(long, conflicts_with_all = ["seeds", "special", "levels", "fuzz"], value_parser = clap::value_parser!(u32).range(1..))]
    seed: Option<u32>,
    /// Worlds (seeds 1 to N) per program. With three or more seeds,
    /// packed resolve textures also get a tagged copy of seed 3
    /// (--seed 2147483651). Ray resolve lists get one queued hit
    /// with a matching material (--seed 1073741827).
    #[arg(long, default_value_t = 4)]
    seeds: u32,
    /// Worlds of special values besides (seeds 1 to N with
    /// [`diff::SPECIAL`]): infinities, NaNs, zeros, denormals, extreme
    /// magnitudes in a share of their floats.
    #[arg(long, default_value_t = 0)]
    special: u32,
    /// Worlds of images of one value a level besides (seeds 1 to N with
    /// [`diff::LEVELS`]): a sample's value hangs on the level it picks
    /// alone.
    #[arg(long, default_value_t = 0)]
    levels: u32,
    /// Run each program whose translation needs waves WARP does not run on
    /// the card alone, in a child process stopped after 20 s; a removed
    /// device stops the run, one that does not finish only if it removed the
    /// device. Without it they are skipped.
    #[arg(long)]
    card_wide: bool,
    /// Append each verdict to this file, and skip the programs it
    /// already holds.
    #[arg(long, value_name = "FILE")]
    resume: Option<PathBuf>,
    /// In place of the comparison: draw each pixel program's world (a
    /// triangle over each pixel of a small target) and each vertex
    /// program's with its translation and write what its render targets,
    /// or its stream output, hold to DIR, a file a seed and device
    /// (`<key>-<seed>-warp.bin`, `-card.bin`: the hash of the world, the
    /// dwords of a pixel or vertex, one nothing wrote, then every one). No
    /// reference runs and nothing is compared.
    #[arg(long, value_name = "DIR")]
    draw_dump: Option<PathBuf>,
    /// Only the shader container in this file (in place of the paths).
    #[arg(long, value_name = "FILE")]
    one: Option<PathBuf>,
    /// Run the translation on WARP alone, and print the verdict for the
    /// run that started this one.
    #[arg(long, hide = true)]
    warp_only: bool,
    /// Run the translation on the card alone (`--card-wide`), and print
    /// the verdict for the run that started this one.
    #[arg(long, hide = true)]
    card_only: bool,
    /// With `--warp-only` or `--card-only`: the widest wave of the card the
    /// run that started this one translates for.
    #[arg(long, hide = true)]
    host_wave: Option<u32>,
    /// Run this DXIL container in place of the translation's code, its
    /// interface the translation's, as the layer runs a replacement
    /// (`shaders/replace`): one compiled for a view heap of
    /// 1,000,000 slots (`view_heap_layout.hlsli`), as the translations are
    /// then made for.
    #[arg(long, value_name = "DXIL")]
    hand: Option<PathBuf>,
    /// With `--hand`: compare it with the translation run on the same host,
    /// bit for bit, in place of the reference.
    #[arg(long, requires = "hand")]
    versus: bool,
    /// Judge each program also in the worlds a fuzz guided by the
    /// reference's coverage and compares makes of the seeds'
    /// (`shader_diff::fuzz`), and say what of the program they took:
    /// instructions run, branches taken both ways, and stores that wrote
    /// within their buffer or image.
    #[arg(long)]
    fuzz: bool,
    /// Run nothing: for each vertex and pixel program pair this list of a
    /// pipeline cache (`created-pipelines.bin`) names, say whether each input
    /// the pixel translation reads gets from the vertex translation what the
    /// console's does (`shader_diff::pairs`).
    #[arg(long, value_name = "FILE")]
    pairs: Option<PathBuf>,
    /// Judge, in place of each pixel program, the program exporting a VGPR to target 0
    /// after the instruction at each of these byte offsets of its code (hex, `,`-separated)
    /// and ending there ([`probed`]): `OFFSET` the instruction's first VGPR result,
    /// `OFFSET:vN` VGPR N. Of another program, `OFFSET:vN` a store, which then stores VGPR N
    /// from there in place of its data. A verdict a probe, keyed `<key>@<offset>`: where the
    /// translation first parts from the reference, along the instructions that feed a
    /// result that differs.
    #[arg(long, value_name = "OFFSETS")]
    probe: Option<String>,
    /// With `--probe`: compare only this pixel (its index in the stream), bit for bit, and
    /// print its values, the reference's and the host's, in each world.
    #[arg(long, requires = "probe")]
    probe_pixel: Option<u32>,
}

/// `--probe`'s container of the pixel program in container `bytes`: after the instruction
/// at byte `at` of its code, an export of VGPR `reg` (the instruction's first VGPR result
/// if `None`) to each channel of target 0, the program's only target
/// ([`shaders::emit::container`]'s signature in place of its own), by the lanes on there.
/// Every instruction stays, so the program takes the same views, and its worlds are the
/// program's: what a lane holds in `reg` past `at` is what its pixel shows. Each of the
/// program's exports is then of no target. Of another program, the store at `at` storing
/// VGPR `reg` (and those after it, as many as it stores) in place of its data.
fn probed(bytes: &[u8], at: usize, reg: Option<u8>) -> Result<Vec<u8>, String> {
    use shaders::emit::container::{self, SigElement};
    let c = shaders::Container::parse(bytes).map_err(|e| e.to_string())?;
    let native = shaders::emit::translated_program(&c).map_err(|e| e.to_string())?;
    let pixel = native.stage == shaders::HwStage::Ps;
    let dxil = c.part(shaders::FourCC::DXIL).ok_or("no DXIL part")?;
    let code = if pixel { probe_code(&native, at, reg)? } else { store_probe(&native, at, reg.ok_or("a probe of a store names its VGPR")?)? };
    // The part with the native blob that holds the code in its place, packed anew (stored,
    // uncompressed) after the part's end, its XDAT entry (`shaders::native`) moved there.
    let word = |at: usize| u32::from_le_bytes(dxil.data[at..at + 4].try_into().expect("4")) as usize;
    let mut data = dxil.data.to_vec();
    let mut moved = false;
    for entry in (0..word(0x1C)).map(|i| 0x24 + 12 * i).filter(|&e| word(e) == 0x0D) {
        let blob = &dxil.data[word(entry + 4)..][..word(entry + 8)];
        let mut payload = shaders::native::unpack(blob).map_err(|e| e.to_string())?;
        let Some(start) = memchr::memmem::find(&payload, &native.code) else { continue };
        if pixel {
            shaders::native::clear_probe_exports(&mut payload, start).map_err(|e| e.to_string())?;
        }
        payload[start..start + code.len()].copy_from_slice(&code);
        let mut packed = vec![0x78, 0x01];
        for (n, block) in payload.chunks(0xFFFF).enumerate() {
            let len = block.len() as u16;
            packed.push(u8::from(n == payload.len().div_ceil(0xFFFF) - 1));
            packed.extend(len.to_le_bytes().into_iter().chain((!len).to_le_bytes()));
            packed.extend(block);
        }
        let (a, b) = payload.iter().fold((1u32, 0u32), |(a, b), &x| ((a + u32::from(x)) % 65521, (b + (a + u32::from(x)) % 65521) % 65521));
        packed.extend((b << 16 | a).to_be_bytes());
        let mut header = blob[..0x18].to_vec();
        header[8..16].copy_from_slice(&(packed.len() as u64).to_le_bytes());
        data.resize(data.len().next_multiple_of(16), 0);
        let place = data.len() as u32;
        data.extend(header.into_iter().chain(packed));
        data[entry + 4..entry + 8].copy_from_slice(&place.to_le_bytes());
        let size = data.len() as u32 - place;
        data[entry + 8..entry + 12].copy_from_slice(&size.to_le_bytes());
        moved = true;
        break;
    }
    if !moved {
        return Err("the code is in no native blob of the DXIL part".to_owned());
    }
    let target = SigElement { name: "SV_Target".into(), index: 0, kind: 16, comp: 9, interp: 0, row: Some(0), col: 0, cols: 4, usage: 0, half: false };
    let osg1 = container::signature(&[target], false);
    let parts: Vec<_> = c
        .parts
        .iter()
        .map(|p| match &p.fourcc.0 {
            b"DXIL" => (&p.fourcc.0, &data[..]),
            b"OSG1" if pixel => (&p.fourcc.0, &osg1[..]),
            _ => (&p.fourcc.0, p.data),
        })
        .collect();
    Ok(container::build(&parts))
}

/// [`probed`]'s code of `native`, not a pixel program's: the buffer or global store at `at`
/// storing from VGPR `reg` on (its data field, bits 8-15 of its second word).
fn store_probe(native: &shaders::NativeProgram, at: usize, reg: u8) -> Result<Vec<u8>, String> {
    let insts = shaders::gfx10::decode(&native.code).map_err(|e| format!("{e:?}"))?;
    let store = insts.iter().find(|i| i.offset == at).ok_or_else(|| format!("no instruction at {at:#x}"))?;
    use shaders::gfx10::Encoding;
    if !matches!(store.encoding, Encoding::Mubuf | Encoding::Mtbuf | Encoding::Global) || !store.name().is_some_and(|n| n.contains("_store_")) {
        return Err(format!("a probe of {}, not a store", store.text(native.wave64)));
    }
    let mut code = native.code.clone();
    code[at + 5] = reg;
    Ok(code)
}

/// [`probed`]'s pixel code of `native`.
fn probe_code(native: &shaders::NativeProgram, at: usize, reg: Option<u8>) -> Result<Vec<u8>, String> {
    let insts = shaders::gfx10::decode(&native.code).map_err(|e| format!("{e:?}"))?;
    let exports: Vec<_> = insts.iter().filter(|i| i.name().is_some_and(|n| n.starts_with("exp"))).collect();
    let last = exports.last().ok_or("a probe of a program of no export")?;
    let k = insts.iter().position(|i| i.offset == at).ok_or_else(|| format!("no instruction at {at:#x}"))?;
    let reg = match reg {
        Some(r) => r,
        // The first operand, where it is a VGPR (`v12`, `v[2:5]`).
        None => {
            let text = insts[k].text(native.wave64);
            let first = text.split_whitespace().nth(1).unwrap_or("");
            let digits: String = first.strip_prefix("v[").or_else(|| first.strip_prefix('v')).unwrap_or("").chars().take_while(char::is_ascii_digit).collect();
            digits.parse().map_err(|_| format!("no VGPR result at {at:#x}: {text}"))?
        }
    };
    let next = &insts[k + 1];
    if next.name().is_some_and(|n| n.contains("branch") || n.starts_with("s_getpc") || n.starts_with("s_setpc") || n.starts_with("s_swappc")) {
        return Err(format!("a probe before a jump at {:#x}", next.offset));
    }
    // Past the program's end, where the code has room: a wave with a lane on exports there
    // and ends, else runs `next` and goes back (the program as it was, so the worlds are
    // its own) to the program's export, now of no target: a lane off at the probe shows
    // nothing.
    let (n, room) = (next.words.len(), native.code.len());
    let t = insts.iter().find(|i| i.offset > last.offset && i.name() == Some("s_endpgm")).ok_or("no s_endpgm after the export")?.offset + 4;
    // A branch can target a block beyond the last export's s_endpgm.
    // MirrorReflection uses such a block to load its material. Only use
    // trailing s_nop or s_code_end padding for the probe.
    let padding = native.code[t..].rchunks_exact(4).take_while(|b| {
        matches!(u32::from_le_bytes((*b).try_into().unwrap()), 0xBF80_0000 | 0xBF9F_0000)
    }).count();
    let t = room - 4 * padding;
    if t + 4 * (n + 5) > room {
        return Err(format!("no room past the program's end ({} bytes)", room - t));
    }
    let sopp = |from: usize, to: usize, op: u32| 0xBF80_0000 | op << 16 | ((to as i64 - from as i64 - 4) / 4) as u32 & 0xFFFF;
    let (vm, back) = (last.words[0] & 1 << 12, t + 16);
    let mut code = native.code.clone();
    for e in &exports {
        code[e.offset..e.offset + 8].copy_from_slice(&[0xF800_0000 | 9 << 4 | e.words[0] & 3 << 11, 0].map(u32::to_le_bytes).concat());
    }
    code.copy_within(next.offset..next.offset + 4 * n, back);
    let mut put = |offset: usize, word: u32| code[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
    put(next.offset, sopp(next.offset, t, 2));
    for d in 1..n {
        put(next.offset + 4 * d, 0xBF80_0000);
    }
    put(t, sopp(t, back, 8)); // s_cbranch_execz
    // exp mrt0 vR, vR, vR, vR done, the valid mask bit as the program's; s_endpgm.
    put(t + 4, 0xF800_0000 | 0xF | 1 << 11 | vm);
    put(t + 8, u32::from_le_bytes([reg; 4]));
    put(t + 12, 0xBF81_0000);
    put(back + 4 * n, sopp(back + 4 * n, next.offset + 4 * n, 2));
    Ok(code)
}

/// `--fuzz`, for the runs of this process.
static FUZZ: std::sync::OnceLock<()> = std::sync::OnceLock::new();

/// Set when DXGI's WARP adapter is the card itself (as under Wine): the WARP pass is skipped.
static WARP_IS_CARD: std::sync::OnceLock<()> = std::sync::OnceLock::new();

/// [`diff::prepare`], or with `--fuzz` [`shader_diff::fuzz::prepare`], and what of the
/// program the worlds took, as a verdict's detail ends.
fn prepare(program: diff::Shaped, seeds: &[u64]) -> Result<(diff::Prepared, String), Verdict> {
    if FUZZ.get().is_none() {
        return diff::prepare_shaped(program, seeds).map(|p| (p, String::new()));
    }
    let (p, [ran, all, both, branches, wrote, stores], cut) = shader_diff::fuzz::prepare_shaped(program, seeds)?;
    let worlds = p.runs.len();
    let cut = if cut { "; the fuzz stopped by its safety limit of time, short of its budget, so another run may make other worlds" } else { "" };
    let took = format!(" [{worlds} worlds; took {ran}/{all} instructions, {both}/{branches} branches both ways, {wrote}/{stores} stores writing{cut}]");
    Ok((p, took))
}

/// `--hand`'s container and `--versus`, for the runs of this process.
static HAND: std::sync::OnceLock<(PathBuf, Vec<u8>, bool)> = std::sync::OnceLock::new();

/// The view heap a `--hand` container is compiled for (`view_heap_layout.hlsli`, as
/// `d3d12x` makes it): its slots, and where the title's slots end.
const HAND_VIEWS: u32 = 1_000_000;
const HAND_TITLE_END: u32 = HAND_VIEWS - 2 - (1 << 17) - (1 << 18);

/// The verdict of `p` on `hosts`: its translation's, or with `--hand` that container's in
/// the translation's place; with `--versus` against the translation's results on the
/// first host (each world the reference finished), bit for bit.
/// The interface the layer runs a replacement with ([`shaders::emit::as_replaced`]), the user
/// data line `user` its `.user` file beside it, as the build writes one.
fn as_the_layer_runs(native: &shaders::NativeProgram, original: &shaders::emit::HostShader, user: Option<&str>) -> shaders::emit::HostShader {
    let mut shader = original.clone();
    let first = if shaders::spill::is_spilled(native) { 16 } else { 0 };
    shaders::emit::as_replaced(&mut shader, &native.layout, first, user);
    shader
}

fn prefetch_only_prefix(code: &[u8]) -> Option<()> {
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    // Two VOP3 v_nops with literal operands precede the prefetch.
    // Reject a different entry path even if its tail is identical.
    for at in [0, 12] {
        if word(at)? >> 16 != 0xd580 || word(at + 4)? >> 17 != 0x1ff { return None; }
    }
    (word(24)? == 0xbfa0_0003).then_some(())
}

fn empty_compute_code(code: &[u8]) -> bool {
    prefetch_only_prefix(code).is_some() && code.get(28..32) == Some(&0xbf81_0000u32.to_le_bytes()[..])
}

// Called only after the reference and host have run every dispatch.
// The entire reachable console body ends at s_endpgm and the emitted
// function must consist of a single ret void, even for a resource-free CS.
fn checked_empty_compute(p: &diff::Prepared) -> bool {
    p.native.stage == shaders::HwStage::Cs && p.shape.entries.is_empty()
        && diff::PROBING.get().is_none() && FUZZ.get().is_none()
        && !p.runs.is_empty() && p.runs.iter().all(|(w, result)| {
            !w.groups.contains(&0) && w.buffers.is_empty() && result.as_ref().is_ok_and(|c| c.buffers.is_empty())
        })
        && empty_compute_code(&p.native.patched_code())
        && shaders::emit::census::returns_immediately(&p.shader.dxil)
}

// Three ImposterOnly compute programs read culling data but have no
// output. Check every reachable instruction, including both branch arms.
// The loops need only have completed for the dispatches being compared.
fn read_only_compute_code(code: &[u8]) -> bool {
    use shaders::gfx10::Encoding::*;
    let Ok(insts) = shaders::gfx10::decode(code) else { return false };
    let mut ended = false;
    for inst in insts {
        let Some(name) = inst.name() else { return false };
        match inst.encoding {
            Vop1 | Vop2 | Vop3 | Vopc | Sop2 | Sopc => {}
            Sop1 if matches!(name, "s_mov_b32" | "s_mov_b64" | "s_bitset1_b32" | "s_and_saveexec_b64") => {}
            Sopk if matches!(name, "s_movk_i32" | "s_mulk_i32") => {}
            Sopp if name == "s_endpgm" => ended = true,
            Sopp if matches!(name, "s_branch" | "s_cbranch_execz" | "s_cbranch_scc0" | "s_cbranch_scc1"
                | "s_cbranch_vccnz" | "s_cbranch_vccz" | "s_inst_prefetch" | "s_waitcnt" | "s_nop") => {}
            Smem if name.starts_with("s_buffer_load_dword") || name.starts_with("s_load_dword") => {}
            Mubuf if name.starts_with("buffer_load_dword") => {}
            Mimg if matches!(name, "image_get_resinfo" | "image_load_mip") => {}
            _ => return false,
        }
    }
    ended
}

fn read_only_dispatch(bytes: &[u8], p: &diff::Prepared) -> bool {
    if p.native.stage != shaders::HwStage::Cs || diff::PROBING.get().is_some() || FUZZ.get().is_some()
        || !matches!(key(bytes).as_str(), "2b4d837bac705f57" | "662066070a554a06" | "c82b690ff676472a")
        || !p.shape.root_views.is_empty() || p.shape.entries.iter().any(|e| e.uav)
        || !read_only_compute_code(&p.native.patched_code())
    {
        return false;
    }
    let Some(c) = shaders::emit::census::census(&p.shader.dxil) else { return false };
    c.buffer_stores == 0 && c.texture_stores == 0 && c.atomics == 0 && c.barriers == 0
        && c.lds_stores == 0 && c.lds_atomics == 0 && c.discards == 0
        && c.buffer_loads > 0 && c.loops == c.loop_counters
        && !p.runs.is_empty() && p.runs.iter().all(|(w, result)| {
            !w.groups.contains(&0) && !w.buffers.is_empty() && w.roots.is_empty()
                && w.views.iter().all(|v| !v.uav) && result.is_ok()
        })
}

/// Recognize the complete reachable path of the particle transmission
/// shaders. Save EXEC, optionally expand it to whole quads, then subtract
/// that superset from the saved mask. SCC is necessarily zero. The taken
/// edge restores the empty mask, exports null with VM and ends. Return
/// the last instruction before subtraction for a positive control.
fn discard_control(code: &[u8]) -> Option<usize> {
    let word = |at: usize| code.get(at..at + 4).map(|b| u32::from_le_bytes(b.try_into().unwrap()));
    prefetch_only_prefix(code)?;
    let pair = (word(28)? >> 16) & 127;
    if !(16..=100).contains(&pair) || pair & 1 != 0
        || word(28)? != 0xbe80_047e | (pair << 16)
    {
        return None;
    }
    let wqm = word(32)? == 0xbefe_0a7e;
    let mov = if wqm { 36 } else { 32 };
    if !matches!(word(mov)?, 0xbe86_030b | 0xbe8e_030b)
        || word(mov + 4)? != 0xbe80_0309 | ((pair + 2) << 16)
        || word(mov + 8)? != 0x8a80_7e00 | (pair << 16) | pair
    {
        return None;
    }
    let branch = word(mov + 12)?;
    if branch >> 16 != 0xbf84 { return None; }
    let mut target = mov + 16 + 4 * (branch & 0xffff) as usize;
    if wqm {
        if word(target)? != 0x87fe_007e | (pair << 8) { return None; }
        target += 4;
    }
    (word(target)? == 0xbefe_0400 | pair && word(target + 4)? == 0xf800_1890
        && word(target + 8)? == 0 && word(target + 12)? == 0xbf81_0000).then_some(mov + 4)
}

fn checked_discard(bytes: &[u8], p: &diff::Prepared, hosts: &[Host]) -> Option<usize> {
    if p.native.stage != shaders::HwStage::Ps || !p.native.wave64 || p.runs.is_empty()
        || diff::PROBING.get().is_some() || FUZZ.get().is_some()
    {
        return None;
    }
    let at = discard_control(&p.native.patched_code())?;
    let mut seeds = Vec::new();
    for (w, result) in &p.runs {
        let c = result.as_ref().ok()?;
        let stream = w.drawn?.stream;
        if !c.raced.is_empty() || !c.unstreamed.is_empty() || w.buffers[stream].bytes.is_empty()
            || c.buffers.len() != w.buffers.len()
            || c.buffers.iter().zip(&w.buffers).any(|(a,b)| a != &b.bytes)
        {
            return None;
        }
        seeds.push(w.seed);
    }
    // Use the same input seeds to verify that the draw can actually
    // write all four marker channels at every pixel.
    let marker = probed(bytes, at, Some(2)).ok()?;
    let control = diff::prepare(&marker, &seeds).ok()?;
    let expected = seeds.len() * (diff::SIDE * diff::SIDE * 4) as usize;
    match control.verdict(hosts) {
        Verdict::Equal { seeds: n, dropped: 0, approximate: 0, noisy: 0, raced: 0, written, console }
            if n == seeds.len() && written == expected && console == expected => Some(expected),
        _ => None,
    }
}

fn verdict(bytes: &[u8], mut p: diff::Prepared, hosts: &[Host], ready: impl FnOnce(), replay: impl Fn(bool), stats: &mut diff::AgreementStats) -> Verdict {
    let Some((path, code, versus)) = HAND.get() else {
        let result = p.verdict_with_stats(hosts, ready, replay, stats);
        if let Verdict::NoCoverage { seeds, dropped: 0 } = result
            && stats.unchanged
        {
            if checked_empty_compute(&p) {
                stats.empty_compute = true;
            } else if !hosts.is_empty() && read_only_dispatch(bytes, &p) {
                stats.read_only_compute = true;
            } else if let Some(words) = checked_discard(bytes, &p, hosts) {
                stats.discard_control = words;
            } else {
                return result;
            }
            return Verdict::Equal { seeds, dropped: 0, approximate: 0, noisy: 0, raced: 0, written: 0, console: 0 };
        }
        return result;
    };
    let user = std::fs::read_to_string(path.with_extension("user")).ok();
    // The original DXIL still needs its own root signature and constant
    // views in --versus. Only the replacement uses the layer's adapted bindings.
    let mut replacement = as_the_layer_runs(&p.native, &p.shader, user.as_deref());
    if let Some(word) = user.as_deref().and_then(|u| shaders::emit::unmet(u, &replacement.user_data)) {
        let available = p.shader.user_data.iter().map(|u| u.word()).collect::<Vec<_>>().join(" ");
        return Verdict::HostFailed(format!("the replacement reads user data {word}, which the translation does not place there (the layer refuses it). Translation user data: {available}"));
    }
    if *versus {
        let draw = p.shape.draw.as_ref();
        let translated = match diff::host::pipeline(&hosts[0], &p.shader, draw) {
            Ok(t) => t,
            Err(e) => return Verdict::HostFailed(format!("the translation: {e}")),
        };
        replacement.dxil.clone_from(code);
        let pipelines: Vec<_> = hosts.iter().map(|h| diff::host::pipeline(h, &replacement, draw)).collect();
        ready();
        for (w, r) in &mut p.runs {
            let Ok(c) = r else { continue };
            match diff::host::run_with(&hosts[0], &p.shader, &translated, w) {
                Ok(buffers) => {
                    c.buffers = buffers.into_iter().map(std::sync::Arc::new).collect();
                    // Only the translation supplies expected values in --versus.
                    // Keep race and append metadata, but no alternate interpreter results.
                    c.approximate = Some(Vec::new());
                    c.nudged.clear();
                    c.unfused = None;
                    c.plain = None;
                    c.narrowed.clear();
                    c.picked = None;
                    c.regrouped.clear();
                    c.reciprocal_words.clear();
                    c.fine_lod_words.clear();
                    c.sample_rtz_words.clear();
                    c.met = None;
                }
                Err(e) => return Verdict::HostFailed(format!("the translation, seed {:#x}: {e}", w.seed)),
            }
        }
        let run = |w: &diff::World| hosts.iter().zip(&pipelines).map(|(h, t)| diff::host::run_with(h, &replacement, t.as_ref().map_err(Clone::clone)?, w)).collect();
        return diff::judge_runs(&p.runs, run, |_| Default::default(), p.shape.tolerance());
    }
    replacement.dxil.clone_from(code);
    p.shader = replacement;
    p.verdict_with_stats(hosts, ready, replay, stats)
}

fn main() -> Result<()> {
    run(Options::parse())
}

/// A program's name for the report: the record's, else where it lies.
fn name(source: &Source<'_>) -> String {
    match source {
        Source::Packed(r) => r.name.map_or_else(|| source.label(), str::to_owned),
        Source::Raw { .. } => source.label(),
    }
}

/// The key a program is known by in results and logs: the first 16 hex
/// digits of the BLAKE3 hash of its container (the `hash=` of a run's log).
fn key(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex()[..16].to_owned()
}

/// What a program came to.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Outcome {
    /// `equal` (bit for bit), `equal-within-approximations` (but dwords
    /// that hang on how the console's approximate instructions round, within
    /// the tolerance), `equal-but-zero-signs`, `equal-but-append-order`, `equal-but-allocation-order`,
    /// `no-coverage`, `unfused`, `legacy-products`, `narrowed`, `regrouped`, `differs`,
    /// `host-nondeterministic`, `skipped`, `unsupported`, `failed`,
    /// `host-failed`, `hangs-on-warp` or `hangs-on-card`.
    kind: String,
    /// One line.
    detail: String,
}

impl Outcome {
    fn new(kind: &str, detail: impl Into<String>) -> Self {
        Outcome { kind: kind.to_owned(), detail: detail.into().replace(['\n', '\t', '\r'], " ") }
    }

    /// Whether the translation ran (on WARP or the hardware) and finished.
    fn ran(&self) -> bool {
        matches!(
            self.kind.as_str(),
            "equal"
                | "equal-within-approximations"
                | "equal-but-zero-signs"
                | "equal-but-append-order"
                | "equal-but-allocation-order"
                | "no-coverage"
                | "differs"
                | "loop-cut"
                | "unfused"
                | "legacy-products"
                | "narrowed"
                | "nan-pick"
                | "regrouped"
                | "fusion-sensitive"
                | "host-nondeterministic"
        )
    }
}

fn outcome(v: &Verdict) -> Outcome {
    let (kind, detail) = v.said();
    Outcome::new(kind, detail)
}

/// `f()`, or the verdict of its panic.
fn caught<T>(f: impl FnOnce() -> T) -> Result<T, Verdict> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|p| {
        let what = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()));
        Verdict::Failed(format!("panicked: {}", what.unwrap_or_default()))
    })
}

/// The results so far: this run's, and with `--resume` the file's.
struct Results {
    file: Option<std::fs::File>,
    done: HashSet<String>,
    /// (key, name, outcome) in order.
    all: Vec<(String, String, Outcome)>,
}

impl Results {
    fn open(path: Option<&Path>) -> Result<Self> {
        let mut r = Results { file: None, done: HashSet::new(), all: Vec::new() };
        let Some(path) = path else { return Ok(r) };
        if let Ok(text) = std::fs::read_to_string(path) {
            for line in text.lines() {
                let mut f = line.splitn(4, '\t');
                if let (Some(key), Some(kind), Some(name), Some(detail)) = (f.next(), f.next(), f.next(), f.next()) {
                    r.done.insert(key.to_owned());
                    r.all.push((key.to_owned(), name.to_owned(), Outcome::new(kind, detail)));
                }
            }
        }
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        r.file = Some(file);
        Ok(r)
    }

    fn record(&mut self, key: &str, name: &str, o: Outcome) -> Result<()> {
        if let Some(f) = &mut self.file {
            writeln!(f, "{key}\t{}\t{name}\t{}", o.kind, o.detail)?;
            f.flush()?;
        }
        self.done.insert(key.to_owned());
        self.all.push((key.to_owned(), name.to_owned(), o));
        Ok(())
    }
}

fn run(o: Options) -> Result<()> {
    // Translations clamp view indices as `d3d12x`'s do, to a heap the host
    // runs make as large (`diff::heap_layout`); with `--hand`, the heap that
    // container is compiled for.
    shaders::emit::set_view_heap_limit(HOST_VIEWS - 1);
    shaders::emit::set_view_title_limit(HOST_VIEWS - 2 - HOST_ROOM);
    if let Some(path) = &o.hand {
        let code = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        HAND.get_or_init(|| (path.clone(), code, o.versus));
        shaders::emit::set_view_heap_limit(HAND_VIEWS - 1);
        shaders::emit::set_view_title_limit(HAND_TITLE_END);
    }
    if o.fuzz {
        FUZZ.get_or_init(|| ());
    }
    if o.probe.is_some() {
        diff::PROBING.get_or_init(|| o.probe_pixel);
    }
    if let Some(list) = &o.pairs {
        return pairs(&default_paths(o.paths)?, list);
    }
    let seeds = seeds(o.seeds, o.special, o.levels, o.seed);
    if o.warp_only || o.card_only {
        // Translated for the card's waves, as the run that started this one.
        shaders::emit::set_host_max_wave(o.host_wave.unwrap_or(0));
        let path = o.one.context("--warp-only and --card-only take --one")?;
        let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
        return host_only(&bytes, &seeds, o.card_only, o.draw_dump.as_deref());
    }
    if let Some(dir) = &o.draw_dump {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    // The hardware adapter twice: runs that disagree mark dwords no
    // verdict is drawn on.
    let mut hosts = Vec::new();
    for _ in 0..2 {
        hosts.push(adapter(false).map_err(|e| anyhow::anyhow!("no SM 6.6 hardware device: {e}"))?);
    }
    // Translated for the card's waves, as `d3d12x` does.
    let host_wave = hosts[0].wave_lanes().map_or(0, |l| l.1);
    shaders::emit::set_host_max_wave(host_wave);
    shaders::emit::set_nvidia_wine(hosts[0].is_nvidia_wine());
    shaders::emit::set_transposed_gradients(shaders::emit::nvidia_wine() && hosts[0].transposes_gradients());
    let warp = adapter(true).ok();
    // SAFETY: plain calls on live devices.
    if warp.as_ref().is_some_and(|w| unsafe { w.device.GetAdapterLuid() == hosts[0].device.GetAdapterLuid() }) {
        WARP_IS_CARD.get_or_init(|| ());
    }
    let warp_lanes = warp.and_then(|w| w.wave_lanes());
    let mut results = Results::open(o.resume.as_deref())?;
    let resumed = results.all.len();
    let mut seen = HashSet::new();
    let mut each = |name: String, bytes: &[u8], results: &mut Results| -> Result<bool> {
        let key = key(bytes);
        if o.filter.as_ref().is_some_and(|f| !f.split('|').any(|f| name.contains(f) || key.starts_with(f))) {
            return Ok(true);
        }
        if !seen.insert(key.clone()) || results.done.contains(&key) || !is_judged(bytes, o.draw_dump.is_some()) {
            return Ok(true);
        }
        let (all, waves) = ((&seeds[..], (o.seeds, o.special, o.levels, o.seed)), (host_wave, warp_lanes, o.card_wide));
        // The program, or each of its probes.
        let probes: Vec<(String, Result<Vec<u8>, String>)> = match &o.probe {
            None => vec![(key.clone(), Ok(bytes.to_vec()))],
            Some(list) => list
                .split(',')
                .map(|p| {
                    let (at, reg) = p.split_once(':').map_or((p, None), |(a, r)| (a, Some(r)));
                    let at = usize::from_str_radix(at.trim_start_matches("0x"), 16).map_err(|e| format!("--probe {p}: {e}"));
                    let reg = reg.map(|r| r.trim_start_matches('v').parse::<u8>().map_err(|e| format!("--probe {p}: {e}"))).transpose();
                    (format!("{key}@{}", p.trim_start_matches("0x")), at.and_then(|at| probed(bytes, at, reg?)))
                })
                .collect(),
        };
        for (key, bytes) in probes {
            if results.done.contains(&key) {
                continue;
            }
            if o.probe_pixel.is_some() {
                eprintln!("probe {key}");
            }
            let outcome = match (&bytes, &o.draw_dump) {
                (Err(why), _) => Outcome::new("skipped", why.clone()),
                (Ok(bytes), Some(dir)) => drawn(bytes, all, &hosts[0], waves, &key, dir),
                (Ok(bytes), None) => one(bytes, all, &hosts, waves, &key),
            };
            println!("{:<13} {name} #{key}: {}", outcome.kind, outcome.detail);
            let (kind, detail) = (outcome.kind.clone(), outcome.detail.clone());
            results.record(&key, &name, outcome)?;
            if kind == "hangs-on-card" {
                // A card left hung resets (TDR, 2 s) before its removal shows here.
                std::thread::sleep(Duration::from_secs(5));
            }
            if let Some(why) = stops(&kind, &detail, hosts.iter().find_map(Host::removed)) {
                eprintln!("the hardware device was removed ({why}) after {name} #{key}: stopping; run again with --resume to go on");
                return Ok(false);
            }
        }
        Ok(true)
    };
    if let Some(path) = &o.one {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        each(path.display().to_string(), &bytes, &mut results)?;
    } else {
        walk(&default_paths(o.paths.clone())?, |name, bytes| each(name, bytes, &mut results))?;
    }
    summary(&results.all, resumed);
    if hosts.iter().any(|h| h.removed().is_some()) {
        bail!("the hardware device was removed");
    }
    Ok(())
}

/// Each container in the files under `paths`, by name, until `each` says to stop.
fn walk(paths: &[PathBuf], mut each: impl FnMut(String, &[u8]) -> Result<bool>) -> Result<()> {
    for root in paths {
        for entry in walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok) {
            if !entry.file_type().is_file() {
                continue;
            }
            let len = entry.metadata().map_or(0, |m| m.len());
            if len > MAX_FILE { continue; }
            let archive = if len >= 8 << 20 { Archive::open(entry.path()) } else { None };
            let data = if let Some(view) = &archive {
                Cow::Borrowed(view.bytes())
            } else {
                let Ok(bytes) = std::fs::read(entry.path()) else { continue };
                Cow::Owned(bytes)
            };
            for source in sources(&data) {
                let Some(bytes) = source.bytes() else {
                    continue;
                };
                if !each(name(&source), &bytes)? {
                    return Ok(());
                }
            }
        }
    }
    Ok(())
}

/// `--pairs`: a line for each pair of `list`, then the counts.
fn pairs(paths: &[PathBuf], list: &Path) -> Result<()> {
    let list = std::fs::read(list).with_context(|| format!("reading {}", list.display()))?;
    let pairs = shader_diff::pairs::pairs(&list).map_err(anyhow::Error::msg)?;
    let wanted: HashSet<&str> = pairs.iter().flat_map(|(v, p)| [v.as_str(), p.as_str()]).collect();
    let mut programs = std::collections::HashMap::new();
    walk(paths, |_, bytes| {
        let key = key(bytes);
        if wanted.contains(key.as_str()) {
            programs.entry(key).or_insert_with(|| diff::translated(bytes).map(|t| (bytes.to_vec(), t)));
        }
        Ok(true)
    })?;
    let (mut agree, mut differ, mut unchecked) = (0, 0, 0);
    for (v, p) in &pairs {
        let get = |k: &String| programs.get(k).ok_or_else(|| "not in the shader files".to_owned())?.as_ref().map_err(Clone::clone);
        let line = match (get(v), get(p)) {
            (Ok((vb, (vn, vs))), Ok((pb, (pn, ps)))) => shader_diff::pairs::mismatches((vb, vn, vs), (pb, pn, ps)),
            (Err(e), _) => Err(format!("vertex: {e}")),
            (_, Err(e)) => Err(format!("pixel: {e}")),
        };
        let line = match line {
            Ok((n, d)) if d.is_empty() => {
                agree += 1;
                format!("agree {n}")
            }
            Ok((n, d)) => {
                differ += 1;
                format!("differ {} of {n}: {}", d.len(), d.join("; "))
            }
            Err(e) => {
                unchecked += 1;
                format!("unchecked: {e}")
            }
        };
        println!("{v} {p} {line}");
    }
    println!("{} pairs: {agree} agree, {differ} differ, {unchecked} unchecked", pairs.len());
    Ok(())
}

/// Why the run stops after a verdict of `kind` with `detail`: the hardware device's
/// removal, `removed` here or as the child saw it. A program that does not finish on the
/// card is that verdict ("hangs-on-card"), and the run goes on.
fn stops(kind: &str, detail: &str, removed: Option<String>) -> Option<String> {
    removed.or_else(|| (kind == "hangs-on-card" && detail.contains("device removed")).then(|| detail.to_string()))
}

/// The worlds' seeds: 1 to `plain` (at least one), then 1 to `special`
/// with [`diff::SPECIAL`] and 1 to `levels` with [`diff::LEVELS`].
fn seeds(plain: u32, special: u32, levels: u32, single: Option<u32>) -> Vec<u64> {
    if let Some(seed) = single {
        return vec![u64::from(seed)];
    }
    let special = (1..=u64::from(special)).map(|s| s | diff::SPECIAL);
    let levels = (1..=u64::from(levels)).map(|s| s | diff::LEVELS);
    (1..=u64::from(plain.max(1))).chain(special).chain(levels).collect()
}

/// Whether container `bytes` holds a compute, a geometry, a vertex, a pixel
/// or a mesh program, or with `drawn` (`--draw-dump`) a pixel or a vertex program.
fn is_judged(bytes: &[u8], drawn: bool) -> bool {
    let Ok(container) = shaders::Container::parse(bytes) else {
        return false;
    };
    let Some(part) = container.part(shaders::FourCC::DXIL) else {
        return false;
    };
    shaders::native_programs(part.data)
        .is_ok_and(|ps| ps.iter().any(|p| if drawn { matches!(p.stage, shaders::HwStage::Ps | shaders::HwStage::Vs) } else { matches!(p.stage, shaders::HwStage::Cs | shaders::HwStage::Gs | shaders::HwStage::Vs | shaders::HwStage::Ps | shaders::HwStage::Ms) }))
}

/// `--draw-dump`: the worlds of the pixel or vertex program in container `bytes`
/// drawn by its translation and written to `dir`, on WARP in a child
/// process and then on the hardware `host` (or on the card alone, as
/// [`one`] runs a translation whose waves WARP does not run); the outcome
/// is `dumped`, `not-drawn` (no world can be made: why), or as [`one`]'s.
fn drawn(bytes: &[u8], seeds: (&[u64], (u32, u32, u32, Option<u32>)), host: &Host, waves: (u32, Option<(u32, u32)>, bool), key: &str, dir: &Path) -> Outcome {
    let shaped = match caught(|| diff::shaped(bytes)) {
        Ok(Ok(s)) => s,
        Ok(Err(why)) => return Outcome::new("not-drawn", why),
        Err(v) => return outcome(&v),
    };
    let (host_wave, warp_lanes, card_wide) = waves;
    if let Some(n) = diff::wave_size(&shaped.shader.dxil)
        && !warp_lanes.is_some_and(|(lo, hi)| lo <= n && n <= hi)
    {
        if !card_wide {
            return Outcome::new("skipped", format!("the translation needs waves of {n} lanes, which WARP does not run (so the card does only with --card-wide)"));
        }
        return match on_host(true, bytes, seeds.1, host_wave, key, CPU_TIMEOUT, Some(dir)) {
            Ok((o, _)) if o.detail.contains("device removed") => Outcome::new("hangs-on-card", o.detail),
            Ok((o, _)) => o,
            Err((true, why)) => Outcome::new("hangs-on-card", why),
            Err((false, why)) => Outcome::new("failed", why),
        };
    }
    match on_host(false, bytes, seeds.1, host_wave, key, CPU_TIMEOUT, Some(dir)) {
        Ok((w, true)) if w.kind == "dumped" => {}
        Ok((w, _)) => return Outcome::new(&w.kind, format!("on WARP: {}", w.detail)),
        Err((true, why)) => return Outcome::new("hangs-on-warp", why),
        Err((false, why)) => return Outcome::new("failed", why),
    }
    match caught(|| dump(&shaped, host, seeds.0, dir, key, "card", || {})) {
        Ok(Ok(detail)) => Outcome::new("dumped", detail),
        Ok(Err(why)) => Outcome::new("host-failed", why),
        Err(v) => outcome(&v),
    }
}

/// Draws `shaped`'s worlds of `seeds` on `host` and writes what each
/// leaves in the render targets (a vertex program's in the stream output)
/// to `<key>-<seed>-<device>.bin` in `dir`: the BLAKE3 hash of the world
/// (of its `Debug` text: two builds that draw the same world have the
/// same), the dwords of a pixel or vertex ([`diff::Draw::stream`]), one
/// nothing wrote, then every one. Returns how many were written, for the
/// outcome's line.
fn dump(shaped: &diff::Shaped, host: &Host, seeds: &[u64], dir: &Path, key: &str, device: &str, ready: impl FnOnce()) -> Result<String, String> {
    let draw = shaped.shape.draw.as_ref().ok_or("no draw")?;
    if draw.pixel.is_none() && draw.vertex.is_none() {
        return Err("no pixel or vertex program".to_owned());
    }
    let pipeline = diff::host::pipeline(host, &shaped.shader, Some(draw))?;
    ready();
    // A pixel as the clear leaves it: a target's channels, the depth 0;
    // a vertex of the stream output as it starts, zeros.
    let blank: Vec<u8> = draw.stream.iter().flat_map(|s| s.zip(draw.pixel.as_ref()).map_or(0, |(s, p)| p.cleared(s.0)).to_le_bytes()).collect();
    let (mut written, mut pixels) = (0, 0);
    for &seed in seeds {
        let w = diff::world(&shaped.native, &shaped.shape, seed);
        let out = diff::host::run_with(host, &shaped.shader, &pipeline, &w)?;
        let stream = &out[w.drawn.ok_or("a world that draws nothing")?.stream];
        written += stream.chunks(blank.len()).filter(|p| *p != blank).count();
        pixels += stream.len() / blank.len();
        let mut file = blake3::hash(format!("{w:?}").as_bytes()).as_bytes().to_vec();
        file.extend((draw.stream.len() as u32).to_le_bytes());
        file.extend_from_slice(&blank);
        file.extend_from_slice(stream);
        let path = dir.join(format!("{key}-{seed:x}-{device}.bin"));
        std::fs::write(&path, file).map_err(|e| format!("writing {}: {e}", path.display()))?;
    }
    Ok(format!("{} worlds, {written} of {pixels} {} written", seeds.len(), if draw.pixel.is_some() { "pixels" } else { "vertices" }))
}

/// The outcome of the program in container `bytes`: the reference
/// first (no host run if it finished no world), then WARP in a child
/// process, then the hardware `hosts` if WARP finished. `seeds`: all, and
/// how many plain and special. `waves`: the widest wave of the card, the
/// fewest and most lanes of WARP's, and whether a translation whose waves
/// WARP does not run goes to the card alone (in a child process).
fn one(bytes: &[u8], seeds: (&[u64], (u32, u32, u32, Option<u32>)), hosts: &[Host], waves: (u32, Option<(u32, u32)>, bool), key: &str) -> Outcome {
    // The child prepares and checks its own worlds. Keep just the shape
    // in the parent until WARP finishes, then sample on the actual card.
    // Some mesh programs allocate over 160 MiB per seed.
    oracle::set(None);
    let program = match caught(|| diff::shaped(bytes)) {
        Ok(Ok(p)) => p,
        Ok(Err(why)) => return outcome(&Verdict::Skipped(why)),
        Err(v) => return outcome(&v),
    };
    let (host_wave, warp_lanes, card_wide) = waves;
    let hand = HAND.get().map(|h| (&h.1[..], h.2));
    if let Some(n) = wave_warp_lacks(&program.shader.dxil, hand, warp_lanes) {
        if !card_wide {
            return Outcome::new("skipped", format!("the translation needs waves of {n} lanes, which WARP does not run (so the card does only with --card-wide)"));
        }
        drop(program);
        // A device the child saw removed (hung or faulted) is a hang too.
        return match on_host(true, bytes, seeds.1, host_wave, key, CPU_TIMEOUT, None) {
            Ok((o, _)) if o.detail.contains("device removed") => Outcome::new("hangs-on-card", o.detail),
            Ok((o, _)) => Outcome { detail: format!("{} (on the card alone: WARP does not run waves of {n} lanes)", o.detail), ..o },
            Err((true, why)) => Outcome::new("hangs-on-card", why),
            Err((false, why)) => Outcome::new("failed", why),
        };
    }
    let warp = if WARP_IS_CARD.get().is_some() {
        None
    } else {
        match on_host(false, bytes, seeds.1, host_wave, key, CPU_TIMEOUT, None) {
            // A loop cut can be reported before the host ran at all.
            Ok((w, false)) => return w,
            Ok((w, true)) if w.ran() => Some(w),
            Ok((w, true)) => return Outcome::new(&w.kind, format!("on WARP: {}", w.detail)),
            Err((true, why)) => return Outcome::new("hangs-on-warp", why),
            Err((false, why)) => return Outcome::new("failed", why),
        }
    };
    oracle::set(Some(oracle::on(warp.is_none())));
    let (prepared, took) = match caught(|| prepare(program, seeds.0)).and_then(|p| p) {
        Ok(p) => p,
        Err(v) => return outcome(&v),
    };
    let mut stats = diff::AgreementStats::default();
    let mut hardware = outcome(&caught(|| verdict(bytes, prepared, hosts, || {}, |_| {}, &mut stats)).unwrap_or_else(|v| v));
    hardware.detail.push_str(&stats.detail());
    hardware.detail.push_str(&took);
    if let Some(w) = warp.filter(|w| w.kind != hardware.kind) {
        hardware.detail.push_str(&format!(" (WARP: {}: {})", w.kind, w.detail));
    }
    hardware
}

/// The wave size, outside WARP's `warp` lanes, that one of a verdict's containers is
/// pinned to: the translation's, or `--hand`'s (`hand`) in its place, or with `--versus`
/// both. Such a verdict runs on the card alone.
fn wave_warp_lacks(translation: &[u8], hand: Option<(&[u8], bool)>, warp: Option<(u32, u32)>) -> Option<u32> {
    let runs = match hand {
        Some((code, true)) => vec![code, translation],
        Some((code, false)) => vec![code],
        None => vec![translation],
    };
    runs.into_iter().filter_map(diff::wave_size).find(|&n| !warp.is_some_and(|(lo, hi)| lo <= n && n <= hi))
}

/// The outcome of the translation of container `bytes` on WARP, or with
/// `card` on the card alone, run by a child process with `seeds` plain and
/// special worlds; `Err`: it did not finish (stopped after
/// [`HOST_TIMEOUT`], or it crashed), and whether to report a host hang.
/// A successful result also says whether the child reached the host.
/// With `dump` the child draws and writes there (`--draw-dump`).
fn on_host(card: bool, bytes: &[u8], seeds: (u32, u32, u32, Option<u32>), host_wave: u32, key: &str, cpu: Duration, dump: Option<&Path>) -> Result<(Outcome, bool), (bool, String)> {
    let file = std::env::temp_dir().join(format!("shader-diff-{}-{key}.dxbc", std::process::id()));
    std::fs::write(&file, bytes).map_err(|e| (false, format!("writing {}: {e}", file.display())))?;
    let exe = std::env::current_exe().map_err(|e| (false, e.to_string()))?;
    let mut command = Command::new(exe);
    if let Some(dir) = dump {
        command.arg("--draw-dump").arg(dir);
    }
    if let Some(seed) = seeds.3 {
        command.arg("--seed").arg(seed.to_string());
    } else {
        command.arg("--seeds").arg(seeds.0.to_string())
            .arg("--special").arg(seeds.1.to_string())
            .arg("--levels").arg(seeds.2.to_string());
    }
    let child = command
        .arg(if card { "--card-only" } else { "--warp-only" })
        .arg("--one")
        .arg(&file)
        .arg("--host-wave")
        .arg(host_wave.to_string())
        .args(o_hand())
        .args(FUZZ.get().map(|()| "--fuzz"))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn();
    let host = if card { "the card" } else { "WARP" };
    let result = match child {
        Ok(child) => watch(child, cpu, host),
        Err(e) => Err((false, format!("could not start the run on {host}: {e}"))),
    };
    let _ = std::fs::remove_file(&file);
    result
}

/// `--hand` and `--versus` for a child, as this run was given them.
fn o_hand() -> Vec<std::ffi::OsString> {
    let Some((path, _, versus)) = HAND.get() else {
        return Vec::new();
    };
    let mut args = vec!["--hand".into(), path.into()];
    args.extend(versus.then(|| "--versus".into()));
    args
}

// A child can exhaust its CPU memory while staging or reading back a
// dispatch. Rust aborts before printing a verdict even after @host.
fn host_hang(on_host: bool, errors: &str) -> bool {
    on_host && (errors.contains("device removed") || !errors.split(" | ").any(|line| {
        line.strip_prefix("memory allocation of ").and_then(|s| s.strip_suffix(" bytes failed")).is_some_and(|n| n.parse::<u64>().is_ok())
    }))
}

/// Allow `cpu` each for the reference, device setup and reference replays.
/// Only time outside those phases counts against [`host_budget`].
fn watch(mut child: std::process::Child, cpu: Duration, host: &str) -> Result<(Outcome, bool), (bool, String)> {
    let (tx, rx) = mpsc::channel();
    let stdout = child.stdout.take().expect("piped");
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    let stderr = child.stderr.take().expect("piped");
    let errors = std::thread::spawn(move || {
        let mut last: Vec<String> = Vec::new();
        for line in std::io::BufReader::new(stderr).lines().map_while(Result::ok) {
            last.push(line);
            if last.len() > 8 {
                last.remove(0);
            }
        }
        last.join(" | ")
    });
    let mut setup = false;
    let mut deadline = Instant::now() + cpu;
    let (mut on_host, mut budget) = (false, HOST_TIMEOUT);
    // Widening replays the reference after a mismatch. Charge all such
    // replays to one separate budget without renewing the host timeout.
    let mut replay_left = cpu;
    let mut host_left = None;
    let mut verdict = None;
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) if line == SETUP && !setup && !on_host => {
                setup = true;
                deadline = Instant::now() + cpu;
            }
            Ok(line) if line.starts_with(ON_HOST) && !on_host => {
                on_host = true;
                budget = host_budget(line[ON_HOST.len()..].trim().parse().unwrap_or(0));
                deadline = Instant::now() + budget;
            }
            Ok(line) if line == REPLAY && on_host && host_left.is_none() => {
                let now = Instant::now();
                host_left = Some(deadline.saturating_duration_since(now));
                deadline = now + replay_left;
            }
            Ok(line) if line == RESUME && host_left.is_some() => {
                let now = Instant::now();
                replay_left = deadline.saturating_duration_since(now);
                deadline = now + host_left.take().unwrap();
            }
            Ok(line) => {
                if let Some(rest) = line.strip_prefix(VERDICT).and_then(|r| r.strip_prefix('\t')) {
                    let (kind, detail) = rest.split_once('\t').unwrap_or((rest, ""));
                    verdict = Some(Outcome::new(kind, detail));
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(if host_left.is_some() {
                    (false, format!("the {host} reference replay did not finish in {} s", cpu.as_secs()))
                } else if on_host {
                    (true, format!("did not finish on {host} in {} s", budget.as_secs()))
                } else if setup {
                    (false, format!("the {host} device and pipeline setup did not finish in {} s", cpu.as_secs()))
                } else {
                    (false, format!("the {host} child's reference did not finish in {} s", cpu.as_secs()))
                });
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let running_host = on_host && host_left.is_none();
    let status = child.wait().map_err(|e| (running_host, e.to_string()))?;
    let errors = errors.join().unwrap_or_default();
    match verdict {
        Some(v) if status.success() => Ok((v, on_host)),
        _ => Err((host_hang(running_host, &errors), format!("the run on {host} ended ({status}) without a verdict: {errors}"))),
    }
}

/// The child's part: container `bytes` prepared, then run on WARP alone,
/// or with `card` on the card alone (twice, as the run that started this
/// one runs it); its verdict on stdout ([`VERDICT`]).
fn host_only(bytes: &[u8], seeds: &[u64], card: bool, dump_to: Option<&Path>) -> Result<()> {
    let device = if card { "hardware" } else { "WARP" };
    let first = adapter(!card);
    shaders::emit::set_nvidia_wine(first.as_ref().is_ok_and(|h| h.is_nvidia_wine()));
    shaders::emit::set_transposed_gradients(shaders::emit::nvidia_wine() && first.as_ref().is_ok_and(|h| h.transposes_gradients()));
    if let Some(dir) = dump_to {
        let o = caught(|| match diff::shaped(bytes) {
            Ok(shaped) => {
                phase(SETUP);
                match first.and_then(|host| dump(&shaped, &host, seeds, dir, &key(bytes), if card { "card" } else { "warp" }, || phase(ON_HOST))) {
                    Ok(detail) => Outcome::new("dumped", detail),
                    Err(why) => Outcome::new("host-failed", format!("on the {device} device: {why}")),
                }
            }
            Err(why) => Outcome::new("not-drawn", why),
        })
        .unwrap_or_else(|v| outcome(&v));
        println!("{VERDICT}\t{}\t{}", o.kind, o.detail);
        return Ok(());
    }
    oracle::set(Some(oracle::on(!card)));
    let v = caught(|| match diff::shaped(bytes).map_err(Verdict::Skipped).and_then(|p| prepare(p, seeds)) {
        Ok((p, took)) => {
            let worlds = p.runs.iter().filter(|r| r.1.is_ok()).count();
            phase(SETUP);
            let hosts: Result<Vec<Host>, _> = std::iter::once(first).chain(card.then(|| adapter(false))).collect();
            let mut stats = diff::AgreementStats::default();
            let v = match hosts {
                Ok(hosts) => verdict(bytes, p, &hosts, || phase(&format!("{ON_HOST}\t{worlds}")), replay_phase, &mut stats),
                Err(e) => Verdict::HostFailed(format!("no SM 6.6 {} device: {e}", if card { "hardware" } else { "WARP" })),
            };
            (v, stats.detail() + &took)
        }
        Err(v) => (v, String::new()),
    });
    let (v, took) = v.unwrap_or_else(|v| (v, String::new()));
    let o = outcome(&v);
    println!("{VERDICT}\t{}\t{}{took}", o.kind, o.detail);
    Ok(())
}

/// The table of outcomes, every one that is not equal, and the commonest
/// reasons programs were skipped or the reference refused them.
fn summary(all: &[(String, String, Outcome)], resumed: usize) {
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for (_, _, o) in all {
        *counts.entry(o.kind.as_str()).or_default() += 1;
    }
    println!("\n{} programs ({resumed} from the results file before this run):", all.len());
    for kind in
        ["equal", "equal-within-approximations", "equal-but-zero-signs", "equal-but-append-order", "equal-but-allocation-order", "no-coverage", "unfused", "legacy-products", "narrowed", "nan-pick", "regrouped", "fusion-sensitive", "differs", "loop-cut", "host-nondeterministic", "failed", "host-failed", "hangs-on-warp", "hangs-on-card", "unsupported", "skipped"]
    {
        println!("  {:>6} {kind}", counts.get(kind).copied().unwrap_or(0));
    }
    for kind in ["differs", "loop-cut", "fusion-sensitive", "host-nondeterministic", "failed", "host-failed", "hangs-on-warp", "hangs-on-card"] {
        for (key, name, o) in all.iter().filter(|a| a.2.kind == kind) {
            println!("  {kind}: {name} #{key}: {}", o.detail);
        }
    }
    for kind in ["skipped", "unsupported"] {
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        for (_, _, o) in all.iter().filter(|a| a.2.kind == kind) {
            // Seeds and offsets apart.
            let why = o.detail.split(" at 0x").next().unwrap_or(&o.detail);
            *by.entry(why).or_default() += 1;
        }
        let mut by: Vec<_> = by.into_iter().collect();
        by.sort_by(|a, b| b.1.cmp(&a.1));
        for (why, n) in by.iter().take(12) {
            println!("  {kind} {n:>5}: {why}");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_views_keep_the_file_stable_and_release_it() {
        let path = std::env::temp_dir().join(format!("shader-diff-view-{}.bin", std::process::id()));
        std::fs::write(&path, b"SGD5").unwrap();
        let view = Archive::open(&path).unwrap();
        assert_eq!(view.bytes(), b"SGD5");
        assert!(std::fs::OpenOptions::new().write(true).open(&path).is_err());
        drop(view);
        let writer = std::fs::File::create(&path).unwrap();
        writer.set_len(128).unwrap();
        assert!(Archive::open(&path).is_none());
        drop(writer);
        std::fs::write(&path, []).unwrap();
        assert!(Archive::open(&path).is_none());
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn read_only_compute_rejects_stores_barriers_and_missing_termination() {
        let proof = |words: &[u32]| read_only_compute_code(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        let end = 0xbf81_0000;
        assert!(proof(&[0xbf80_0000, end]));
        assert!(!proof(&[0xbf80_0000]));
        assert!(!proof(&[0xbf8a_0000, end]));
        // s_cbranch_scc0 can skip the buffer store. Check both paths.
        assert!(!proof(&[0xbf84_0002, 0xe070_0000, 0, end]));
    }

    #[test]
    fn empty_compute_requires_the_entire_entry_path() {
        let mut words = [0xd580_0000u32, 0x03fe_0000, 0].repeat(2);
        words.extend([0xbfa0_0003, 0xbf81_0000, 0xbf81_0000]);
        let proof = |words: &[u32]| empty_compute_code(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        assert!(proof(&words));
        assert!(!proof(&words[..7]));
        for i in [0, 1, 3, 4, 6, 7] {
            let mut changed = words.clone();
            changed[i] ^= 1 << 20;
            assert!(!proof(&changed));
        }
    }

    #[test]
    fn discard_proof_needs_the_mask_branch_and_empty_export() {
        let mut words = [0xd580_0000u32, 0x03fe_0000, 0].repeat(2);
        words.extend([
            0xbfa0_0003, 0xbecc_047e, 0xbefe_0a7e, 0xbe86_030b, 0xbece_0309,
            0x8acc_7e4c, 0xbf84_0001, 0xbf81_0000, 0x87fe_4c7e, 0xbefe_044c,
            0xf800_1890, 0, 0xbf81_0000,
        ]);
        let proof = |words: &[u32]| discard_control(&words.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>());
        assert_eq!(proof(&words), Some(40));
        assert_eq!(proof(&words[..18]), None);
        for k in [0, 1, 3, 4, 7, 8, 11, 12, 14, 15, 16, 17, 18] {
            let mut changed = words.clone();
            changed[k] ^= if k < 6 { 1 << 20 } else { 1 };
            assert_eq!(proof(&changed), None, "word {k}");
        }
        words.remove(14);
        words.remove(8);
        assert_eq!(proof(&words), Some(36));
    }

    #[test]
    fn equal_is_bit_for_bit_and_dwords_within_the_approximations_tolerance_are_named_apart() {
        let equal = |approximate| Verdict::Equal { seeds: 4, dropped: 0, approximate, noisy: 0, raced: 0, written: 8, console: 8 };
        assert_eq!(outcome(&equal(0)).kind, "equal");
        assert_eq!(outcome(&equal(1)).kind, "equal-within-approximations");
        assert!(outcome(&equal(1)).ran());
    }

    /// A probe of a program of two exports (mrt0, then mrt1 done) after its `v_mov_b32 v1, v0`:
    /// both its exports then of no target, keeping their done and valid mask bits, and the
    /// probe's export of v1 to target 0 past its end.
    #[test]
    fn a_probe_of_a_program_of_two_exports_exports_its_register_alone() {
        use shaders::native::{NativeProgram, StageIo};
        let exp = |target: u32, done: u32, srcs: u32| [0xF800_0000 | 0xF | target << 4 | done * (3 << 11), srcs];
        let mut words = vec![0x7E02_0300]; // v_mov_b32 v1, v0
        words.extend(exp(0, 0, 0x0302_0100));
        words.extend(exp(1, 1, 0x0101_0101));
        words.extend([0xBF81_0000; 1].into_iter().chain([0xBF80_0000; 8])); // s_endpgm, s_nop
        let io = StageIo::Ps { inputs: Vec::new(), input_addr: 0, db_shader_control: 0, patches: Vec::new() };
        let native = NativeProgram { stage: shaders::HwStage::Ps, wave64: false, vgprs: 8, layout: Vec::new(), used: Vec::new(), io, code: words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let code = probe_code(&native, 0, None).expect("a probe");
        let word = |at: usize| u32::from_le_bytes(code[at..at + 4].try_into().expect("4"));
        // The second export in its place; past the end (at 24) the probe's, then the first,
        // the instruction after the probe, moved there.
        let exports: Vec<_> = (0..code.len()).step_by(4).filter(|&at| word(at) >> 26 == 0x3E).map(|at| (at, word(at), word(at + 4))).collect();
        assert_eq!(exports, [(12, 0xF800_1890, 0), (28, 0xF800_180F, 0x0101_0101), (40, 0xF800_0090, 0)]);
    }

    #[test]
    fn a_pixel_probe_preserves_the_block_after_the_last_export() {
        use shaders::native::{NativeProgram, StageIo};
        let words = [
            0x7e02_0300u32, 0xbf84_0003, 0xf800_180f, 0x0101_0101, 0xbf81_0000,
            0x7e02_0280, 0xbf82_fffb, 0xbf81_0000,
        ];
        let io = StageIo::Ps { inputs: Vec::new(), input_addr: 0, db_shader_control: 0, patches: Vec::new() };
        let mut native = NativeProgram { stage: shaders::HwStage::Ps, wave64: false, vgprs: 8, layout: Vec::new(), used: Vec::new(), io, code: words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        assert!(probe_code(&native, 4, Some(1)).is_err());
        native.code.extend([0xbf9f_0000u32; 7].into_iter().flat_map(u32::to_le_bytes));
        let code = probe_code(&native, 4, Some(1)).unwrap();
        assert_eq!(code[20..32], native.code[20..32]);
        assert_eq!(code[36..40], 0xf800_180fu32.to_le_bytes());
    }

    /// A probe of a compute program's `buffer_store_dword v1` stores v5 in its place; of
    /// another instruction, or without a VGPR, none.
    #[test]
    fn a_probe_of_a_store_stores_its_register_in_place_of_the_data() {
        use shaders::emit::buffer_tests::gpu::{S_ENDPGM, buffer_store_dword};
        use shaders::native::{NativeProgram, StageIo};
        let words: Vec<u32> = [0x7E02_0300].into_iter().chain(buffer_store_dword(1, 8, 0)).chain([S_ENDPGM]).collect();
        let io = StageIo::Cs(shaders::native::ComputeIo { rsrc2: 0, threads: [1, 1, 1] });
        let native = NativeProgram { stage: shaders::HwStage::Cs, wave64: false, vgprs: 8, layout: Vec::new(), used: Vec::new(), io, code: words.iter().flat_map(|w| w.to_le_bytes()).collect() };
        let code = store_probe(&native, 4, 5).expect("a probe");
        let decoded = shaders::gfx10::decode(&code).expect("code");
        assert_eq!(decoded[1].text(false), shaders::gfx10::decode(&native.code).expect("code")[1].text(false).replacen("v1,", "v5,", 1));
        assert!(store_probe(&native, 0, 5).is_err());
    }

    /// A container with only a `PSV0` part, its waves pinned to `lanes` (0: not pinned).
    fn pinned(lanes: u32) -> Vec<u8> {
        let mut c = b"DXBC".to_vec();
        c.extend([0; 16]);
        c.extend(1u32.to_le_bytes());
        c.extend((0x24 + 8 + 24u32).to_le_bytes());
        c.extend(1u32.to_le_bytes());
        c.extend(0x24u32.to_le_bytes());
        c.extend(*b"PSV0");
        c.extend(24u32.to_le_bytes());
        c.extend([0; 20]);
        c.extend(lanes.to_le_bytes());
        c
    }

    #[test]
    fn a_replacement_gets_the_dword_of_a_table_the_translation_reads_from_slot_words_alone() {
        use shaders::emit::{HostShader, USER_VIEW_HOST_SLOT, USER_VIEW_SLOT, UserData};
        use shaders::{RootParam, RootType};
        // As c07823591d4c66c0: table 0 (dword 4) read only from slot words, table 1 (dword 5) also
        // from its list; the replacement reads both lists and names no slot word.
        let mut native =
            shaders::emit::buffer_tests::gpu::console_cs(&[], false, [1, 1, 1], false, None, 0);
        let table = |slot, user_data| {
            let root = RootType::Table;
            RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot }
        };
        native.layout = vec![table(0, 4), table(1, 5)];
        let word = |index, slot, root, dword| UserData { index, slot, root, dword };
        let shader = HostShader {
            stage: shaders::native::HwStage::Cs,
            dxil: Vec::new(),
            user_data: vec![
                word(5, 1, RootType::Table, 0),
                word(8, 1, RootType::Other(USER_VIEW_SLOT), 64),
                word(10, 0, RootType::Other(USER_VIEW_HOST_SLOT), 1424),
            ],
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            constant_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            slot_views: Vec::new(),
        };
        let replacement = as_the_layer_runs(&native, &shader, None);
        let original: Vec<String> = shader.user_data.iter().map(UserData::word).collect();
        assert_eq!(original, ["5:1/Table/0", "8:1/Other(266)/64", "10:0/Other(267)/1424"]);
        let words: Vec<String> = replacement.user_data.iter().map(UserData::word).collect();
        assert_eq!(words, ["4:0/Table/0", "5:1/Table/0"]);
    }

    #[test]
    fn a_versus_run_is_on_the_card_alone_where_either_program_has_waves_warp_lacks() {
        let (wide, free, warp) = (pinned(64), pinned(0), Some((4, 32)));
        assert_eq!(wave_warp_lacks(&wide, None, warp), Some(64));
        assert_eq!(wave_warp_lacks(&free, None, warp), None);
        assert_eq!(wave_warp_lacks(&wide, Some((&free, false)), warp), None);
        assert_eq!(wave_warp_lacks(&free, Some((&wide, false)), warp), Some(64));
        assert_eq!(wave_warp_lacks(&wide, Some((&free, true)), warp), Some(64));
    }

    #[test]
    fn child_allocation_failures_do_not_report_a_gpu_hang() {
        let oom = "memory allocation of 16777200 bytes failed | note: run with RUST_BACKTRACE=1";
        assert!(!host_hang(true, oom));
        assert!(!host_hang(false, oom));
        assert!(!host_hang(false, ""));
        assert!(host_hang(true, ""));
        assert!(host_hang(true, &format!("device removed | {oom}")));
    }

    #[test]
    fn a_program_that_does_not_finish_on_the_card_stops_the_run_only_with_the_device_removed() {
        assert_eq!(stops("hangs-on-card", "did not finish in 20 s", None), None);
        assert!(stops("hangs-on-card", "the card's device removed: DXGI_ERROR_DEVICE_HUNG", None).is_some());
        assert!(stops("hangs-on-card", "did not finish in 20 s", Some("hung".into())).is_some());
        assert!(stops("equal", "", Some("reset".into())).is_some());
        assert_eq!(stops("equal", "", None), None);
    }

    #[test]
    fn a_loop_cut_before_dispatch_is_distinct_from_one_after_dispatch() {
        const CHILD: &str = "SHADER_DIFF_TEST_HOST_PHASE";
        if let Ok(phase) = std::env::var(CHILD) {
            if phase != "reference" { println!("\n{SETUP}"); }
            if phase == "host" {
                println!("\n{ON_HOST}\t1");
            }
            println!("\n{VERDICT}\tloop-cut\ttest");
            return;
        }
        for phase in ["reference", "setup", "host"] {
            let child = Command::new(std::env::current_exe().unwrap())
                .args(["--nocapture", "a_loop_cut_before_dispatch_is_distinct_from_one_after_dispatch"])
                .env(CHILD, phase)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn().unwrap();
            let (result, dispatched) = watch(child, Duration::from_secs(10), "test").unwrap();
            assert_eq!(result.kind, "loop-cut");
            assert_eq!(dispatched, phase == "host");
        }
    }

    #[test]
    fn a_failed_reference_replay_is_not_a_host_hang() {
        const CHILD: &str = "SHADER_DIFF_TEST_REPLAY";
        if let Ok(mode) = std::env::var(CHILD) {
            println!("\n{ON_HOST}\t1");
            phase(REPLAY);
            if mode == "timeout" {
                std::thread::sleep(Duration::from_secs(5));
            } else if mode == "resume" {
                phase(RESUME);
            }
            return; // Exit without a verdict.
        }
        for mode in ["replay", "resume", "timeout"] {
            let child = Command::new(std::env::current_exe().unwrap())
                .args(["--nocapture", "a_failed_reference_replay_is_not_a_host_hang"])
                .env(CHILD, mode)
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn().unwrap();
            let Err((hang, detail)) = watch(child, Duration::from_secs(1), "test") else { panic!() };
            if mode == "timeout" {
                assert!(detail.contains("reference replay did not finish"), "{detail}");
            }
            assert_eq!(hang, mode == "resume");
        }
    }

    #[test]
    fn the_host_has_as_long_again_for_each_as_many_worlds_more() {
        assert_eq!([0, 24, 60].map(host_budget), [HOST_TIMEOUT, HOST_TIMEOUT, HOST_TIMEOUT.mul_f64(2.5)]);
    }

    #[test]
    fn the_card_runs_what_warp_cannot_only_when_asked_and_special_worlds_follow_the_plain_ones() {
        let one = Options::parse_from(["shader-diff", "--seed", "3"]);
        assert_eq!(seeds(one.seeds, one.special, one.levels, one.seed), [3]);
        assert!(Options::try_parse_from(["shader-diff", "--seed", "0"]).is_err());
        assert!(Options::try_parse_from(["shader-diff", "--seed", "2", "--seeds", "3"]).is_err());
        let plain = Options::parse_from(["shader-diff"]);
        assert!(!plain.card_wide);
        assert_eq!(seeds(plain.seeds, plain.special, plain.levels, plain.seed), [1, 2, 3, 4]);
        let asked = Options::parse_from(["shader-diff", "--card-wide", "--seeds", "2", "--special", "2", "--levels", "1"]);
        assert!(asked.card_wide);
        assert_eq!(seeds(asked.seeds, asked.special, asked.levels, asked.seed), [1, 2, 1 | diff::SPECIAL, 2 | diff::SPECIAL, 1 | diff::LEVELS]);
    }
}
