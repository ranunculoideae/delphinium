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

/// Files above this size are skipped (read whole into memory for now).
const MAX_FILE: u64 = 2 << 30;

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
/// card alone (all seeds, pipelines included), before it counts as hung: in
/// [`HOST_WORLDS`] worlds, and as long again for each as many more ([`host_budget`]).
const HOST_TIMEOUT: Duration = Duration::from_secs(20);
const HOST_WORLDS: usize = 24;

/// [`HOST_TIMEOUT`] for a child that runs `worlds` worlds on the host (the fuzz's too),
/// two programs in each with `--versus`.
fn host_budget(worlds: usize) -> Duration {
    let runs = worlds * if HAND.get().is_some_and(|h| h.2) { 2 } else { 1 };
    HOST_TIMEOUT.mul_f64((runs as f64 / HOST_WORLDS as f64).max(1.0))
}

/// How long the child may take before it reaches the host (the reference runs
/// again there), at least: twice what the reference took here, if more.
const CPU_TIMEOUT: Duration = Duration::from_secs(600);

/// Slots of the host view heaps translations are made for here: the last
/// one null, and the title's slots end at a null slot below the room the
/// lists and root views' tables take (as `d3d12x`'s heaps, smaller).
const HOST_VIEWS: u32 = 1 << 14;
const HOST_ROOM: u32 = 256;

/// The child's line before it runs the translation on the host (then a tab and the worlds
/// it runs there).
const ON_HOST: &str = "@host";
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
    /// Worlds (seeds 1 to N) per program.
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
fn prepare(bytes: &[u8], seeds: &[u64]) -> Result<(diff::Prepared, String), Verdict> {
    if FUZZ.get().is_none() {
        return diff::prepare(bytes, seeds).map(|p| (p, String::new()));
    }
    let (p, [ran, all, both, branches, wrote, stores], cut) = shader_diff::fuzz::prepare(bytes, seeds)?;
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
fn as_the_layer_runs(native: &shaders::NativeProgram, shader: &mut shaders::emit::HostShader, user: Option<&str>) {
    let first = if shaders::spill::is_spilled(native) { 16 } else { 0 };
    shaders::emit::as_replaced(shader, &native.layout, first, user);
}

fn verdict(mut p: diff::Prepared, hosts: &[Host]) -> Verdict {
    let Some((path, code, versus)) = HAND.get() else {
        return p.verdict(hosts);
    };
    let user = std::fs::read_to_string(path.with_extension("user")).ok();
    as_the_layer_runs(&p.native, &mut p.shader, user.as_deref());
    if let Some(word) = user.as_deref().and_then(|u| shaders::emit::unmet(u, &p.shader.user_data)) {
        return Verdict::HostFailed(format!("the replacement reads user data {word}, which the translation does not place there (the layer refuses it)"));
    }
    if *versus {
        let draw = p.shape.draw.as_ref();
        let translated = match diff::host::pipeline(&hosts[0], &p.shader, draw) {
            Ok(t) => t,
            Err(e) => return Verdict::HostFailed(format!("the translation: {e}")),
        };
        for (w, r) in &mut p.runs {
            let Ok(c) = r else { continue };
            match diff::host::run_with(&hosts[0], &p.shader, &translated, w) {
                Ok(buffers) => {
                    c.buffers = buffers.into_iter().map(std::sync::Arc::new).collect();
                    (c.approximate, c.unfused, c.plain, c.narrowed) = (Some(Vec::new()), None, None, Vec::new());
                }
                Err(e) => return Verdict::HostFailed(format!("the translation, seed {:#x}: {e}", w.seed)),
            }
        }
    }
    p.shader.dxil.clone_from(code);
    if !*versus {
        return p.verdict(hosts);
    }
    let pipelines: Vec<_> = hosts.iter().map(|h| diff::host::pipeline(h, &p.shader, p.shape.draw.as_ref())).collect();
    let run = |w: &diff::World| hosts.iter().zip(&pipelines).map(|(h, t)| diff::host::run_with(h, &p.shader, t.as_ref().map_err(Clone::clone)?, w)).collect();
    diff::judge_runs(&p.runs, run, |_| Default::default(), p.shape.tolerance())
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
    /// the tolerance), `equal-but-zero-signs`, `equal-but-append-order`,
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
    let seeds = seeds(o.seeds, o.special, o.levels);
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
        let (all, waves) = ((&seeds[..], (o.seeds, o.special, o.levels)), (host_wave, warp_lanes, o.card_wide));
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
            if !entry.file_type().is_file() || entry.metadata().map_or(0, |m| m.len()) > MAX_FILE {
                continue;
            }
            let Ok(data) = std::fs::read(entry.path()) else {
                continue;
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
fn seeds(plain: u32, special: u32, levels: u32) -> Vec<u64> {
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
fn drawn(bytes: &[u8], seeds: (&[u64], (u32, u32, u32)), host: &Host, waves: (u32, Option<(u32, u32)>, bool), key: &str, dir: &Path) -> Outcome {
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
            Ok(o) if o.detail.contains("device removed") => Outcome::new("hangs-on-card", o.detail),
            Ok(o) => o,
            Err((true, why)) => Outcome::new("hangs-on-card", why),
            Err((false, why)) => Outcome::new("failed", why),
        };
    }
    match on_host(false, bytes, seeds.1, host_wave, key, CPU_TIMEOUT, Some(dir)) {
        Ok(w) if w.kind == "dumped" => {}
        Ok(w) => return Outcome::new(&w.kind, format!("on WARP: {}", w.detail)),
        Err((true, why)) => return Outcome::new("hangs-on-warp", why),
        Err((false, why)) => return Outcome::new("failed", why),
    }
    match caught(|| dump(&shaped, host, seeds.0, dir, key, "card")) {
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
fn dump(shaped: &diff::Shaped, host: &Host, seeds: &[u64], dir: &Path, key: &str, device: &str) -> Result<String, String> {
    let draw = shaped.shape.draw.as_ref().ok_or("no draw")?;
    if draw.pixel.is_none() && draw.vertex.is_none() {
        return Err("no pixel or vertex program".to_owned());
    }
    let pipeline = diff::host::pipeline(host, &shaped.shader, Some(draw))?;
    // A pixel as the clear leaves it: a target's channels, the depth 0;
    // a vertex of the stream output as it starts, zeros.
    let blank: Vec<u8> = draw
        .stream
        .iter()
        .flat_map(|&(target, ..)| match draw.pixel.as_ref().and_then(|p| p.targets.iter().find(|t| t.0 == target)) {
            Some((_, true)) => diff::CLEARED.to_bits(),
            Some((_, false)) => diff::CLEARED as u32,
            None => 0,
        }
        .to_le_bytes())
        .collect();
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
fn one(bytes: &[u8], seeds: (&[u64], (u32, u32, u32)), hosts: &[Host], waves: (u32, Option<(u32, u32)>, bool), key: &str) -> Outcome {
    let started = Instant::now();
    let prepare = |warp: bool| {
        oracle::set(Some(oracle::on(warp)));
        caught(|| prepare(bytes, seeds.0)).and_then(|p| p)
    };
    let (prepared, took) = match prepare(true) {
        Ok(p) => p,
        Err(v) => return outcome(&v),
    };
    let sampled = oracle::asked() > 0;
    let (host_wave, warp_lanes, card_wide) = waves;
    let cpu = CPU_TIMEOUT.max(2 * started.elapsed());
    let hand = HAND.get().map(|h| (&h.1[..], h.2));
    if let Some(n) = wave_warp_lacks(&prepared.shader.dxil, hand, warp_lanes) {
        if !card_wide {
            return Outcome::new("skipped", format!("the translation needs waves of {n} lanes, which WARP does not run (so the card does only with --card-wide)"));
        }
        // A device the child saw removed (hung or faulted) is a hang too.
        return match on_host(true, bytes, seeds.1, host_wave, key, cpu, None) {
            Ok(o) if o.detail.contains("device removed") => Outcome::new("hangs-on-card", o.detail),
            Ok(o) => Outcome { detail: format!("{} (on the card alone: WARP does not run waves of {n} lanes)", o.detail), ..o },
            Err((true, why)) => Outcome::new("hangs-on-card", why),
            Err((false, why)) => Outcome::new("failed", why),
        };
    }
    let warp = match WARP_IS_CARD.get().map_or_else(|| on_host(false, bytes, seeds.1, host_wave, key, cpu, None).map(Some), |()| Ok(None)) {
        Ok(w) => w,
        Err((true, why)) => return Outcome::new("hangs-on-warp", why),
        Err((false, why)) => return Outcome::new("failed", why),
    };
    if let Some(w) = &warp
        && !w.ran()
    {
        return Outcome::new(&w.kind, format!("on WARP: {}", w.detail));
    }
    // Its samples again, the card's.
    let (prepared, took) = match if sampled && warp.is_some() { prepare(false) } else { Ok((prepared, took)) } {
        Ok(p) => p,
        Err(v) => return outcome(&v),
    };
    let mut hardware = outcome(&caught(|| verdict(prepared, hosts)).unwrap_or_else(|v| v));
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
/// [`HOST_TIMEOUT`], or it crashed), and whether it had reached the host.
/// With `dump` the child draws and writes there (`--draw-dump`).
fn on_host(card: bool, bytes: &[u8], seeds: (u32, u32, u32), host_wave: u32, key: &str, cpu: Duration, dump: Option<&Path>) -> Result<Outcome, (bool, String)> {
    let file = std::env::temp_dir().join(format!("shader-diff-{}-{key}.dxbc", std::process::id()));
    std::fs::write(&file, bytes).map_err(|e| (false, format!("writing {}: {e}", file.display())))?;
    let exe = std::env::current_exe().map_err(|e| (false, e.to_string()))?;
    let mut command = Command::new(exe);
    if let Some(dir) = dump {
        command.arg("--draw-dump").arg(dir);
    }
    let child = command
        .arg(if card { "--card-only" } else { "--warp-only" })
        .arg("--one")
        .arg(&file)
        .arg("--seeds")
        .arg(seeds.0.to_string())
        .arg("--special")
        .arg(seeds.1.to_string())
        .arg("--levels")
        .arg(seeds.2.to_string())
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

/// The child's verdict, waiting at most `cpu` for it to reach the `host`
/// and [`host_budget`] from then on.
fn watch(mut child: std::process::Child, cpu: Duration, host: &str) -> Result<Outcome, (bool, String)> {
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
    let mut deadline = Instant::now() + cpu;
    let (mut on_host, mut budget) = (false, HOST_TIMEOUT);
    let mut verdict = None;
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) if line.starts_with(ON_HOST) => {
                on_host = true;
                budget = host_budget(line[ON_HOST.len()..].trim().parse().unwrap_or(0));
                deadline = Instant::now() + budget;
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
                return Err(if on_host {
                    (true, format!("did not finish on {host} in {} s", budget.as_secs()))
                } else {
                    (false, format!("the {host} child's reference did not finish in {} s", cpu.as_secs()))
                });
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait().map_err(|e| (on_host, e.to_string()))?;
    let errors = errors.join().unwrap_or_default();
    match verdict {
        Some(v) if status.success() => Ok(v),
        _ => Err((on_host, format!("the run on {host} ended ({status}) without a verdict: {errors}"))),
    }
}

/// The child's part: container `bytes` prepared, then run on WARP alone,
/// or with `card` on the card alone (twice, as the run that started this
/// one runs it); its verdict on stdout ([`VERDICT`]).
fn host_only(bytes: &[u8], seeds: &[u64], card: bool, dump_to: Option<&Path>) -> Result<()> {
    let device = if card { "hardware" } else { "WARP" };
    if let Some(dir) = dump_to {
        let o = caught(|| match diff::shaped(bytes) {
            Ok(shaped) => {
                println!("{ON_HOST}");
                let _ = std::io::stdout().flush();
                match adapter(!card).and_then(|host| dump(&shaped, &host, seeds, dir, &key(bytes), if card { "card" } else { "warp" })) {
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
    let v = caught(|| match prepare(bytes, seeds) {
        Ok((p, took)) => {
            println!("{ON_HOST}\t{}", p.runs.iter().filter(|r| r.1.is_ok()).count());
            let _ = std::io::stdout().flush();
            let hosts: Result<Vec<Host>, _> = (0..1 + usize::from(card)).map(|_| adapter(!card)).collect();
            let v = match hosts {
                Ok(hosts) => verdict(p, &hosts),
                Err(e) => Verdict::HostFailed(format!("no SM 6.6 {} device: {e}", if card { "hardware" } else { "WARP" })),
            };
            (v, took)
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
        ["equal", "equal-within-approximations", "equal-but-zero-signs", "equal-but-append-order", "no-coverage", "unfused", "legacy-products", "narrowed", "nan-pick", "regrouped", "fusion-sensitive", "differs", "loop-cut", "host-nondeterministic", "failed", "host-failed", "hangs-on-warp", "hangs-on-card", "unsupported", "skipped"]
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
        let mut shader = HostShader {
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
        as_the_layer_runs(&native, &mut shader, None);
        let words: Vec<String> = shader.user_data.iter().map(UserData::word).collect();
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
    fn a_program_that_does_not_finish_on_the_card_stops_the_run_only_with_the_device_removed() {
        assert_eq!(stops("hangs-on-card", "did not finish in 20 s", None), None);
        assert!(stops("hangs-on-card", "the card's device removed: DXGI_ERROR_DEVICE_HUNG", None).is_some());
        assert!(stops("hangs-on-card", "did not finish in 20 s", Some("hung".into())).is_some());
        assert!(stops("equal", "", Some("reset".into())).is_some());
        assert_eq!(stops("equal", "", None), None);
    }

    #[test]
    fn the_host_has_as_long_again_for_each_as_many_worlds_more() {
        assert_eq!([0, 24, 60].map(host_budget), [HOST_TIMEOUT, HOST_TIMEOUT, HOST_TIMEOUT.mul_f64(2.5)]);
    }

    #[test]
    fn the_card_runs_what_warp_cannot_only_when_asked_and_special_worlds_follow_the_plain_ones() {
        let plain = Options::parse_from(["shader-diff"]);
        assert!(!plain.card_wide);
        assert_eq!(seeds(plain.seeds, plain.special, plain.levels), [1, 2, 3, 4]);
        let asked = Options::parse_from(["shader-diff", "--card-wide", "--seeds", "2", "--special", "2", "--levels", "1"]);
        assert!(asked.card_wide);
        assert_eq!(seeds(asked.seeds, asked.special, asked.levels), [1, 2, 1 | diff::SPECIAL, 2 | diff::SPECIAL, 1 | diff::LEVELS]);
    }
}
