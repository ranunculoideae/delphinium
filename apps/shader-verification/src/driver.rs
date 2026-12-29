//! The run of `shader-verification` (`main.rs`), on Windows.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::io::{BufRead, Write};
use std::path::Path;
use std::process::{Child, Command, ExitCode, Stdio};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use d3d12x::shader_replace;
use shader_diff::diff::{self, Referenced, Verdict, World};
use shader_diff::fuzz;
use shader_diff::interp::bvh::Ray;
use shader_verification::scene::{
    FORCE_NON_OPAQUE, FORCE_OPAQUE, FRONT_COUNTERCLOCKWISE, Hit, NEAR, Scene,
};
use shader_verification::{host, tree};
use shaders::RootType;
use shaders::emit::sites::{RTAS_VIEWS, USER_RTAS, is_rtas_slot};

/// The worlds of a program, as `shader-diff`'s.
const SEEDS: [u64; 4] = [1, 2, 3, 4];
/// Slots of the view heap the replacements are compiled for
/// (`shaders/replace/view_heap_layout.hlsli`).
const VIEWS: u32 = 1_000_000;
/// How long a child may take to reach the host (it runs the reference, and a fuzz of up to
/// 600 s), and to finish there.
const CPU_TIMEOUT: Duration = Duration::from_secs(1500);
const HOST_TIMEOUT: Duration = Duration::from_secs(60);
/// How the verdict of a host shader whose waves the device does not run starts.
const WAVES: &str = "the host shader needs waves of";
/// The first argument of a child (`on_host`).
const CHILD: &str = "@child";

pub fn main() -> ExitCode {
    // The limits `d3d12x` sets for a heap of `VIEWS`, which translations clamp to.
    shaders::emit::set_view_heap_limit(VIEWS - 1);
    shaders::emit::set_view_title_limit(VIEWS - 2 - (1 << 17) - (1 << 18));
    // Translated for the card's waves, as `d3d12x` does.
    let card = shaders::emit::host::adapter(false)
        .ok()
        .and_then(|h| {
            shaders::emit::set_nvidia_wine(h.is_nvidia_wine());
            shaders::emit::set_transposed_gradients(shaders::emit::nvidia_wine() && h.transposes_gradients());
            h.wave_lanes()
        });
    shaders::emit::set_host_max_wave(card.map_or(0, |l| l.1));
    if let Err(why) = shader_replace::open() {
        eprintln!("{why}");
        return ExitCode::from(2);
    }
    match &std::env::args().skip(1).collect::<Vec<_>>()[..] {
        [first, file, key, which, device] if first == CHILD => {
            let bytes = std::fs::read(file).unwrap_or_default();
            child(&bytes, key, which, device == "card");
            ExitCode::SUCCESS
        }
        [archive, keys @ ..] => all(Path::new(archive), keys),
        _ => {
            eprintln!("usage: shader-verification <shader archive> [program key...]");
            ExitCode::from(2)
        }
    }
}

/// A program to verify, and whether its host shader is its replacement (else its
/// translation).
struct Target {
    bytes: Vec<u8>,
    key: String,
    stage: &'static str,
    which: &'static str,
}

/// The programs of the archive `data` with a replacement, those that walk a structure
/// first, and after those the programs whose translation traces host ray queries.
fn targets(data: &[u8], keys: &[String]) -> Vec<Target> {
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for bytes in loader::game::sgd5::records(data).filter_map(|r| r.unpack()) {
        let Ok(container) = shaders::Container::parse(&bytes) else { continue };
        let bytes = container.raw;
        let key = blake3::hash(bytes).to_hex()[..16].to_owned();
        if (!keys.is_empty() && !keys.contains(&key)) || seen.contains(&key) {
            continue;
        }
        let Ok(native) = shaders::emit::translated_program(&container) else { continue };
        let Some(stage) = shader_replace::stage_name(native.stage) else { continue };
        seen.insert(key.clone());
        let walks = shaders::gfx10::decode(&native.patched_code()).is_ok_and(|insts| {
            insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        });
        let target = |which| Target { bytes: bytes.to_vec(), key: key.clone(), stage, which };
        if shader_replace::has(&key, stage) {
            out.push((if walks { 0 } else { 2 }, target("replacement")));
            if walks && shader_replace::declares_heap_structures(&key, stage) {
                out.push((0, target("heap")));
            }
        }
        let traces = |h: shaders::emit::HostShader| h.root_srvs.iter().any(|&s| is_rtas_slot(s));
        if walks && shaders::emit::translate(bytes).is_ok_and(traces) {
            out.push((1, target("translation")));
        }
    }
    out.sort_by(|a, b| (a.0, &a.1.key).cmp(&(b.0, &b.1.key)));
    out.into_iter().map(|t| t.1).collect()
}

/// What a child said: the verdict's kind and detail, for a program that traces the scene
/// the dwords of its results that depend on it and the rays, the replacement's file.
#[derive(Default)]
struct Said {
    kind: String,
    detail: String,
    scene: Option<usize>,
    dropped: usize,
    rays: String,
    file: String,
    /// What the reference took of the program in the worlds (`fuzz::coverage`).
    took: Option<[usize; 6]>,
    /// Killed on the host, or ended there with no verdict: the device may be lost.
    lost: bool,
}

impl Said {
    /// The kind as the table shows it: an equal one of a program that traces the scene
    /// with whether its results depend on it (if not, the walks are not tested), and one
    /// whose worlds took little of the program as weak.
    fn shown(&self) -> String {
        let scene = self
            .scene
            .map(|n| if n == 0 { "no scene" } else { "scene" });
        match self.kind.as_str() {
            "unsupported" => "reference cannot run".to_owned(),
            "skipped" if self.detail.starts_with(WAVES) => "card only (waves)".to_owned(),
            "" => "-".to_owned(),
            kind if kind.starts_with("equal") || kind == "narrowed" => {
                let weak = self.weak();
                let notes: Vec<String> = scene
                    .into_iter()
                    .map(str::to_owned)
                    .chain((self.dropped != 0).then(|| format!("{} dropped", self.dropped)))
                    .chain((!weak.is_empty()).then(|| format!("weak by {}", weak.join(", "))))
                    .collect();
                match notes.is_empty() {
                    true => kind.to_owned(),
                    false => format!("{kind} ({})", notes.join(", ")),
                }
            }
            kind => kind.to_owned(),
        }
    }

    /// The measures of `fuzz::coverage` of which the worlds took under half: the program's
    /// instructions, its branches taken both ways, its stores that wrote within their
    /// memory. A pass with any says little.
    fn weak(&self) -> Vec<&'static str> {
        let Some([ran, all, both, branches, wrote, stores]) = self.took else {
            return Vec::new();
        };
        let measures = [
            (ran, all, "instructions"),
            (both, branches, "branches"),
            (wrote, stores, "stores"),
        ];
        measures
            .into_iter()
            .filter(|m| 2 * m.0 < m.1)
            .map(|m| m.2)
            .collect()
    }

    /// `fuzz::coverage` as the table shows it.
    fn taken(&self) -> String {
        self.took.map_or(
            "-".to_owned(),
            |[ran, all, both, branches, wrote, stores]| {
                format!("{ran}/{all} {both}/{branches} {wrote}/{stores}")
            },
        )
    }

    fn new(kind: &str, detail: String) -> Said {
        Said {
            kind: kind.to_owned(),
            detail,
            ..Said::default()
        }
    }

    /// Whether the host ran the program and finished.
    fn ran(&self) -> bool {
        let not = ["", "skipped", "unsupported", "failed", "host-failed"];
        !not.contains(&self.kind.as_str()) && !self.kind.starts_with("hangs")
    }

    /// Count child failures even when the process died before announcing host execution.
    fn fails(&self) -> bool {
        // (the accepted classes, append order, narrowing and the rest, are no failure)
        matches!(self.kind.as_str(), "differs" | "host-nondeterministic" | "failed" | "host-failed") || self.kind.starts_with("hangs")
    }
}

// A successful multiset check is evidence for the scene, but cannot
// establish the order of appends.
#[derive(Debug, PartialEq, Eq)]
enum SceneMatch {
    Ordered(usize),
    Reordered(usize),
    Partial(usize),
}

/// Only count scene coverage from the card, with agreement from WARP
/// when it ran. The devices can take different worlds before the fuzz timeout.
fn verified_scene(warp: &Said, card: &Said) -> Option<SceneMatch> {
    let matched = |s: &Said| matches!(s.kind.as_str(), "equal" | "equal-within-approximations" | "equal-but-append-order" | "narrowed");
    if !matched(card) || !(warp.kind.is_empty() || warp.detail.starts_with(WAVES) || matched(warp)) {
        return None;
    }
    if warp.dropped != 0 || card.dropped != 0 {
        Some(SceneMatch::Partial(card.scene?))
    } else if [warp, card].iter().any(|s| s.kind == "equal-but-append-order") {
        Some(SceneMatch::Reordered(card.scene?))
    } else {
        Some(SceneMatch::Ordered(card.scene?))
    }
}

/// The programs of `archive`, or only those of `keys`.
fn all(archive: &Path, keys: &[String]) -> ExitCode {
    let data = match std::fs::read(archive) {
        Ok(data) => data,
        Err(e) => {
            eprintln!("{}: {e}", archive.display());
            return ExitCode::from(2);
        }
    };
    let targets = targets(&data, keys);
    if !keys.is_empty() {
        let found: HashSet<&str> = targets.iter().map(|t| t.key.as_str()).collect();
        if let Some(key) = keys.iter().find(|k| !found.contains(k.as_str())) {
            eprintln!("{key}: no program of the archive with a replacement or a derived query");
            return ExitCode::from(2);
        }
    }
    println!(
        "{} programs: each one's verdict on WARP and on the card, then why\n",
        targets.len()
    );
    let (mut table, mut failed, mut folder, mut stopped) = (Vec::new(), 0, String::new(), None);
    let mut vacuous = [0, 0];
    let mut reordered = [0, 0];
    let mut partial = [0, 0];
    let gpu = shaders::emit::host::adapter(false).ok();
    // Under Wine the WARP adapter may be the card itself. Always apply the
    // card's loop and device-loss checks when the two adapters coincide.
    let separate_warp = gpu.as_ref().is_some_and(|card| {
        shaders::emit::host::adapter(true).is_ok_and(|warp| {
            // SAFETY: both devices are live.
            unsafe { warp.device.GetAdapterLuid() != card.device.GetAdapterLuid() }
        })
    });
    for t in &targets {
        // WARP first, then the card; the card alone where WARP does not run the waves.
        let warp = if separate_warp { on_host(t, false) } else { Said::default() };
        let to_card = !separate_warp || warp.ran() || warp.detail.starts_with(WAVES);
        let card = if to_card {
            on_host(t, true)
        } else {
            Said::default()
        };
        let file = if warp.file.is_empty() { &card.file } else { &warp.file };
        if folder.is_empty() && !file.is_empty() {
            folder = file.rsplit_once('\\').map_or("", |f| f.0).to_owned();
            println!("(the replacements from {folder})");
        }
        let which = t.which;
        // (what the reference took and traced: the child's that got so far)
        let of = if card.took.is_some() { &card } else { &warp };
        let (w, c, rays) = (warp.shown(), card.shown(), &of.rays);
        let scene = of.scene.map_or("-".to_owned(), |n| n.to_string());
        let taken = of.taken();
        let row = format!(
            "{:<17}{:<9}{which:<13}{w:<48} {c:<48} {taken:<26}{scene:>6}  {rays}",
            t.key, t.stage
        );
        println!("{row}");
        for s in [&warp, &card].into_iter().filter(|s| !s.detail.is_empty()) {
            println!("    {}", s.detail);
        }
        table.push(row);
        failed += usize::from(warp.fails() || card.fails());
        match verified_scene(&warp, &card) {
            Some(SceneMatch::Partial(n)) => partial[usize::from(n != 0)] += 1,
            Some(SceneMatch::Ordered(n)) => vacuous[usize::from(n != 0)] += 1,
            Some(SceneMatch::Reordered(n)) => reordered[usize::from(n != 0)] += 1,
            None => {}
        }
        // A card that hung or faulted ends the run.
        let removed = gpu.as_ref().and_then(|h| h.removed());
        if card.lost || card.detail.contains("device removed") || removed.is_some() {
            stopped = Some(format!("at {}: the card hung or faulted", t.key));
            break;
        }
    }
    let rays =
        "rays: hit/miss/NaN or off scale, 2+ hits, non-opaque, back face, instances met, edge/tie, by hit order";
    println!(
        "\n{:<17}{:<9}{:<13}{:<48} {:<48} {:<26}{:>6}  {rays}",
        "program", "stage", "host shader", "WARP", "card", "taken", "scene"
    );
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "\n{failed} of {} programs differ from the reference or fail during verification",
        targets.len()
    );
    println!(
        "of those that trace the scene, {} equal with results that depend on it, {} equal with \
         none that do (their walks untested)",
        vacuous[1], vacuous[0]
    );
    if reordered != [0, 0] {
        println!(
            "among paths with reordered appends, {} had scene-dependent outputs and {} had none",
            reordered[1], reordered[0]
        );
    }
    if partial != [0, 0] {
        println!(
            "among matches with dropped reference inputs, {} had scene-dependent outputs and {} had none",
            partial[1], partial[0]
        );
    }
    if let Some(why) = &stopped {
        println!("stopped {why}");
    }
    ExitCode::from(u8::from(failed != 0 || stopped.is_some()))
}

/// Program `t` run by a child process on WARP, or with `card` on the card.
fn on_host(t: &Target, card: bool) -> Said {
    let file = std::env::temp_dir().join(format!(
        "shader-verification-{}-{}.dxbc",
        std::process::id(),
        t.key
    ));
    if let Err(e) = std::fs::write(&file, &t.bytes) {
        return Said::new("failed", format!("writing {}: {e}", file.display()));
    }
    let child = std::env::current_exe().and_then(|exe| {
        Command::new(exe)
            .arg(CHILD)
            .arg(&file)
            .arg(&t.key)
            .arg(t.which)
            .arg(if card { "card" } else { "warp" })
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
    });
    let device = if card { "card" } else { "warp" };
    let said = match child {
        Ok(child) => watch(child, device),
        Err(e) => Said::new(
            "failed",
            format!("the child for the {device} did not start: {e}"),
        ),
    };
    let _ = std::fs::remove_file(&file);
    said
}

/// What the child says, waiting [`CPU_TIMEOUT`] for it to reach the host and
/// [`HOST_TIMEOUT`] between host progress reports after that.
fn watch(mut child: Child, device: &str) -> Said {
    let (tx, rx) = mpsc::channel();
    let stdout = child.stdout.take().expect("piped");
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout)
            .lines()
            .map_while(Result::ok)
        {
            let _ = tx.send(line);
        }
    });
    let stderr = child.stderr.take().expect("piped");
    let errors = std::thread::spawn(move || {
        let lines: Vec<String> = std::io::BufReader::new(stderr)
            .lines()
            .map_while(Result::ok)
            .collect();
        lines[lines.len().saturating_sub(4)..].join(" | ")
    });
    let (mut said, mut deadline, mut on_host) =
        (Said::default(), Instant::now() + CPU_TIMEOUT, false);
    loop {
        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
            Ok(line) => match line.split_once('\t') {
                None if line == "@host" => {
                    (on_host, deadline) = (true, Instant::now() + HOST_TIMEOUT)
                }
                Some(("@verdict", rest)) => {
                    let (kind, detail) = rest.split_once('\t').unwrap_or((rest, ""));
                    (said.kind, said.detail) = (kind.to_owned(), detail.to_owned());
                }
                Some(("@scene", rest)) => {
                    let (n, rays) = rest.split_once('\t').unwrap_or((rest, ""));
                    (said.scene, said.rays) = (n.parse().ok(), rays.to_owned());
                }
                Some(("@dropped", count)) => said.dropped = count.parse().unwrap_or_default(),
                Some(("@file", file)) => said.file = file.to_owned(),
                Some(("@took", took)) => {
                    let n: Vec<usize> = took.split('\t').filter_map(|n| n.parse().ok()).collect();
                    said.took = n.try_into().ok();
                }
                _ => {}
            },
            Err(mpsc::RecvTimeoutError::Timeout) => {
                let _ = child.kill();
                let _ = child.wait();
                let (kind, limit) = if on_host {
                    (format!("hangs-on-{device}"), HOST_TIMEOUT)
                } else {
                    ("failed".to_owned(), CPU_TIMEOUT)
                };
                return Said {
                    kind,
                    detail: format!("did not finish in {} s", limit.as_secs()),
                    lost: on_host,
                    ..said
                };
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child.wait();
    if said.kind.is_empty() || !status.as_ref().is_ok_and(|s| s.success()) {
        let errors = errors.join().unwrap_or_default();
        let kind = if on_host { "host-failed" } else { "failed" };
        return Said {
            detail: format!("the child ended ({status:?}) without a verdict: {errors}"),
            lost: on_host,
            ..Said::new(kind, String::new())
        };
    }
    said
}

/// The child's part: the verdict on program `bytes` (key `key`) on WARP or the `card`,
/// with its replacement or its translation, said on stdout.
fn child(bytes: &[u8], key: &str, which: &str, card: bool) {
    let mut stats = diff::AgreementStats::default();
    let mut skipped = String::new();
    let (verdict, rays) = verify(bytes, key, which, card, &mut stats, &mut skipped);
    let (kind, mut detail) = verdict.said();
    detail.push_str(&skipped);
    // The five largest differences can all be from the coincident
    // geometry. Keep failures of the separated controls visible too.
    if key == "aeb93e0888250bd3" && let Verdict::Differs { worlds, .. } = &verdict {
        let shifted = worlds.iter().filter(|&&(seed, _)| (60_000..GATHER_TOGETHER).contains(&seed))
            .map(|(seed, _)| seed.to_string()).collect::<Vec<_>>();
        if !shifted.is_empty() {
            detail.push_str(&format!("; shifted gather seeds {}", shifted.join(", ")));
        }
        let together = worlds.iter().filter(|&&(seed, _)| seed >= GATHER_TOGETHER)
            .map(|(seed, _)| seed.to_string()).collect::<Vec<_>>();
        if !together.is_empty() {
            detail.push_str(&format!("; jointly moved gather seeds {}", together.join(", ")));
        }
    }
    println!(
        "@verdict\t{kind}\t{}{}",
        detail.replace(['\t', '\n', '\r'], " "), stats.detail()
    );
    if let Some((depend, rays)) = rays {
        println!("@scene\t{depend}\t{rays}");
    }
}

// Keep replay IDs in the verdict even when the comparison also found mismatches.
// Group identical errors so repeated failures don't bury the comparison results.
fn reference_failures(runs: &Referenced) -> String {
    let mut errors = BTreeMap::<&str, Vec<u64>>::new();
    for (w, result) in runs {
        if let Err(why) = result {
            errors.entry(why).or_default().push(w.seed);
        }
    }
    let mut detail = String::new();
    for (why, seeds) in errors {
        let ids = seeds.iter().map(u64::to_string).collect::<Vec<_>>().join(", ");
        detail.push_str(&format!("; reference failed for seeds {ids} ({why})"));
    }
    detail
}

/// The verdict, and for a program that traces the scene the dwords of its results that
/// depend on it and its rays ([`rays`]).
fn verify(
    bytes: &[u8],
    key: &str,
    which: &str,
    card: bool,
    stats: &mut diff::AgreementStats,
    skipped: &mut String,
) -> (Verdict, Option<(usize, String)>) {
    let replaced = which != "translation";
    let skip = |why| (Verdict::Skipped(why), None);
    let (native, mut shader) = match diff::translated(bytes) {
        Ok(pair) => pair,
        Err(why) if replaced => {
            // As in d3d12x::pipeline, a .interface file can supply the binding
            // layout when the original program cannot be translated.
            let Ok(native) = shaders::Container::parse(bytes)
                .and_then(|c| shaders::emit::translated_program(&c))
            else {
                return skip(why);
            };
            let Some(shader) = shader_replace::stage_name(native.stage)
                .and_then(|stage| shader_replace::without_translation(key, stage, &native))
            else {
                return skip(why);
            };
            (native, shader)
        }
        Err(why) => return skip(why),
    };
    // The console draw must see the original shader's inputs and targets,
    // even if the replacement optimizes some of them away.
    let pixel = match native.stage {
        shaders::HwStage::Ps => {
            let mut shape = match diff::shape(&native, &shader) {
                Ok(shape) => shape,
                Err(why) => return skip(why),
            };
            shape.draw = match diff::pixel_draw(bytes, &native, &shader) {
                Ok(draw) => Some(draw),
                Err(why) => return skip(why),
            };
            Some(shape)
        }
        shaders::HwStage::Cs => None,
        stage => return skip(format!("a {stage:?} program: compute and pixel programs only")),
    };
    if replaced {
        let stage = shader_replace::stage_name(native.stage).unwrap_or_default();
        let Some(file) = shader_replace::apply(key, stage, &mut shader, bytes) else {
            return skip("the layer refuses the replacement".to_owned());
        };
        println!("@file\t{}", file.display());
    }
    let host = match shaders::emit::host::adapter(!card) {
        Ok(host) => host,
        Err(e) => return (Verdict::HostFailed(e), None),
    };
    if let Some(n) = diff::wave_size(&shader.dxil)
        && !host.wave_lanes().is_some_and(|(lo, hi)| lo <= n && n <= hi)
    {
        let why = format!("{WAVES} {n} lanes, which this device does not run");
        return skip(why);
    }
    if let Some(shape) = pixel {
        shader_diff::oracle::set(Some(shader_diff::oracle::on(!card)));
        let program = diff::Shaped { native, shader, shape };
        let (prepared, took, _) = match fuzz::prepare_shaped(program, &SEEDS) {
            Ok(result) => result,
            Err(verdict) => return (verdict, None),
        };
        println!("@took\t{}", took.map(|n| n.to_string()).join("\t"));
        if card && let Some(why) = step_budget(&prepared.runs) {
            return skip(why);
        }
        host_progress();
        return (prepared.verdict(std::slice::from_ref(&host)), None);
    }
    let shape = match diff::shape(&native, &shader) {
        Ok(shape) => shape,
        Err(why) => return skip(why),
    };
    // Compile before retaining scene references. On Windows AMD the
    // far irradiance gather replacement exhausted a 1792 MiB job with
    // both live and peaked at 1240 MiB with this ordering. Dispatch
    // still waits for the reference and step-budget checks.
    let early = if matches!(key,
        "0e64f14fae060d04" | "8e5d070d8d4793ea" | "ca91c1392fd098a4" | "d5f6125b52723fc9" | "dbdbf36298727135" |
        "b58eb3ca6ee46427" | "36f04a4ed0ad1d9b" |
        "1250dc0656b3c091" | "221925bf9ed4e06e" | "22f3f0f74693bff9" | "534b3645dd344ab2" |
        "693d1d787d4a22eb" | "7ec122fc9eedf367" | "813783478ebb80e6" | "a41f0b553a07e79d" |
        "fb515ca95d694c18" | "ffd9788ba9fec033" |
        "17829ac71aab4e8d" | "a1b20bc47e3c9597" | "afeea48bbb9913ad" | "e8c962358d862e3f" |
        "d50c03da6d935d87" | "f656e96a62bb116b" | "9701445db7a7e2f9" |
        "9ad3577822ed8af2" | "e9c39e7efe3c508d" | "a96bb7e19625fc8d" |
        "b1e1f8b58b12a8bb" | "43ce3255529b200a" | "c2d3fdeffa839418" | "881646f629ed5b13"
    ) {
        match diff::host::pipeline(&host, &shader, None) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => return (Verdict::HostFailed(format!("pipeline: {e}")), None),
        }
    } else {
        None
    };
    // The buffers of the world's structure views.
    let views: Vec<(u8, u32)> = shader
        .user_data
        .iter()
        .filter(|u| matches!(u.root, RootType::Other(k) if (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&k)))
        .map(|u| (u.slot, u.dword))
        .collect();
    let buffers = |w: &World| -> Option<Vec<usize>> {
        let view = |&(slot, dword): &(u8, u32)| {
            let entries = &w.tables.iter().find(|t| t.slot == slot)?.entries;
            Some(w.views[(*entries.get(dword as usize / 8)?)?].buffer)
        };
        views.iter().map(view).collect()
    };
    if buffers(&diff::world(&native, &shape, SEEDS[0])).is_none() {
        return skip("a structure view the world has no view at".to_owned());
    }
    let planted = |scene: &Scene, ties, mut w: World| {
        for b in buffers(&w).unwrap_or_default() {
            w.buffers[b].bytes = tree::build(scene, w.buffers[b].address, ties).bytes.into();
        }
        w
    };
    let tops = |w: &World| -> Vec<u64> {
        buffers(w)
            .unwrap_or_default()
            .iter()
            .map(|&b| w.buffers[b].address)
            .collect()
    };
    let scene = Scene::standard();
    let seeded = |seed| planted(&scene, None, diff::world(&native, &shape, seed));
    // Worlds in which the walks trace: the first four of seeds 1 to 16 in which the
    // reference tests a top level's node with a ray of 1/16 or more, and as many of `SEEDS`
    // as make four; then those the fuzz makes of them.
    let mut seeds = Vec::new();
    if !views.is_empty() {
        let long = |r: &Ray| r.extent >= 1.0 / 16.0 && r.extent.is_finite();
        let top = tree::build(&scene, 0, None).top as u64;
        let walks = |seed| {
            // Reject unproductive seeds before running the expensive variants
            // for ordering, rounding, LDS and isolated workgroups.
            let w = seeded(seed);
            let bases = tops(&w);
            let hits_top = |(node, r): &(u64, Ray)| {
                long(r) && bases.iter().any(|&b| (b..b + top).contains(node))
            };
            diff::probe_rays(&native, &w).is_ok_and(|rays| rays.iter().any(hits_top))
                && diff::run_console(&native, &w).is_ok()
        };
        seeds.extend((1..=16).filter(|&seed| walks(seed)).take(SEEDS.len()));
    }
    for seed in SEEDS {
        if seeds.len() < SEEDS.len() && !seeds.contains(&seed) {
            seeds.push(seed);
        }
    }
    let start: Vec<_> = seeds.into_iter().map(seeded).collect();
    let sorting = key == "a1bf269d5b19f025";
    if sorting && !diff::ray_tile_sort(&native.code, &shape) {
        return skip("missing ray tile sort inputs".into());
    }
    // Its walks' caps stay as the title sets them: the host's walk does not stop at one.
    let mut worlds = fuzz::fuzzed(&native, &shape, start, &|w: &World| {
        let mut kept = buffers(w).unwrap_or_default();
        if sorting {
            // Keep the counts and stride consistent while mutating the list data.
            kept.extend([(1, 0), (0, 101)].map(|(t, i)| table_view(w, t, i).unwrap().buffer));
        }
        kept
    })
    .worlds;
    let binned_probes = matches!(key, "f22a76fcb967ee59" | "306e8053bb5c7b83" | "3adb6fc86da11a5b" | "9ac4b1d124bf5473");
    if binned_probes {
        if screen_probe_cases(seeded(1), &mut worlds).is_none() {
            return skip("missing binned screen probe inputs".into());
        }
        // Independent view and material data reached additional branch
        // outcomes with the same ray lists in the shared traversal.
        let extra: &[u64] = match key {
            "3adb6fc86da11a5b" => &[6, 15, 41],
            "306e8053bb5c7b83" => &[2, 3, 4, 5, 17, 27, 41],
            _ => &[],
        };
        for &seed in extra {
            let mut w = seeded(seed);
            if screen_probe_rays(&mut w, 0, None).is_none() {
                return skip("missing shared screen probe inputs".into());
            }
            w.seed = 49_100 + seed;
            worlds.push(w);
        }
    }


    // The one-in-eight far shadow pass rarely reaches geometry in the
    // standard scene. These seeds traced long rays in the console walk
    // and exercise the same scene before any automatic aiming.
    if key == "f656e96a62bb116b" {
        worlds.extend([17, 19, 21, 23, 24, 25, 26, 27].into_iter().map(seeded));
    }
    // Keep the original fuzz corpus. Add lit tiles to the six
    // TraceShadowRays programs on each applicable structure path.
    if let Some(list) = shadow_tile_list(key) {
        for &seed in shadow_tile_seeds(key, list) {
            let mut w = seeded(seed);
            w.seed = 20_000 + seed;
            // These directed tiles use the same two lights as the material
            // cases below. Avoid retaining several 16 MiB tables per seed.
            if (light_cases(key).is_some() && light_buffers(&mut w).is_none())
                || shadow_tiles(&mut w, list).is_none()
            {
                return skip("missing shadow tile inputs".into());
            }
            worlds.push(w);
        }
    }
    if key == "b8f3f7979d6bbc50" {
        // Cross a console wave boundary and a 1024-thread group boundary.
        for (seed, count) in [(1, 65), (2, 1101)] {
            let mut w = seeded(seed);
            if raster_lists(&mut w, count).is_none() {
                return skip("missing raster classification inputs".into());
            }
            w.seed = 22_000 + seed;
            worlds.push(w);
        }
    }
    if key == "4e816e1ef600ddcf" {
        // Table 1 entry 7 holds pairs of allocation index and packed tile.
        // Exercise both inline values and indices into the shadow atlas.
        for seed in 1..=16 {
            let mut w = seeded(seed);
            w.seed = 24_000 + seed;
            if shadow_atlas(&mut w, seed % 2 == 0).is_none() {
                return skip("missing full-resolution atlas inputs".into());
            }
            worlds.push(w);
        }
    }
    if matches!(key, "4e816e1ef600ddcf" | "559d9f0184e15fe3") {
        // A uniform material across a wave takes the corresponding exit
        // from the chain of material tests. The five-bit tag is in alpha.
        // Select inline tiles for full resolution and allocated ones for
        // checkerboard. These probe rays cross the standard geometry.
        let checkerboard = key == "559d9f0184e15fe3";
        let mut tile = seeded(if checkerboard { 35 } else { 39 });
        if shadow_atlas(&mut tile, checkerboard).is_none() {
            return skip("missing shadow atlas inputs".into());
        }
        for tag in (0..32).map(Some).chain([None]) {
            let mut w = tile.clone();
            if shadow_material(&mut w, tag).is_none() {
                return skip("missing shadow material inputs".into());
            }
            w.seed = 42_000 + u64::from(tag.unwrap_or(32));
            worlds.push(w);
        }
    }
    if key == "07c93bfb77fecebb" {
        // Select atlas slot zero in the light record (low 9 bits)
        // and put its two tiles at the start of the mask image.
        for seed in [3, 22, 26, 41] {
            let mut w = seeded(seed);
            w.seed = 23_000 + seed;
            if light_buffers(&mut w).is_none()
                || shadow_tiles(&mut w, ShadowList::Tiles(13)).is_none()
                || light_atlas(&mut w).is_none()
            {
                return skip("missing shadow atlas inputs".into());
            }
            worlds.push(w);
        }
    }
    if matches!(key, "0873f80dd84a3c5c" | "51ada146938b49a2") {
        // Only 32-bit channels can carry the packed normal and its flags.
        let mut added = 0;
        for seed in 1..=72 {
            let mut w = seeded(seed);
            if shadow_pixels(&mut w).is_some() {
                w.seed = 21_000 + seed;
                worlds.push(w);
                added += 1;
                if added == 12 {
                    break;
                }
            }
        }
    }
    // Start another search from independent probe lists. Replacing the
    // first pool would lose the short paths and early exits it covers.
    let probes = match key {
        "36f04a4ed0ad1d9b" => Some([17, 21, 26, 32]),
        "ca91c1392fd098a4" | "d5f6125b52723fc9" => Some([20, 185, 35, 54]),
        _ => None,
    };
    if let Some(seeds) = probes {
        let start = seeds.into_iter().map(seeded).collect();
        let extra = fuzz::fuzzed(&native, &shape, start, &|w| buffers(w).unwrap_or_default());
        for mut w in extra.worlds {
            w.seed += 30_000;
            worlds.push(w);
        }
    }
    // These inputs reach additional branch outcomes after the standard
    // scene is populated. Keep them separate from the initial fuzz pool.
    if key == "51ada146938b49a2" {
        for seed in [82, 123, 155] {
            let mut w = seeded(seed);
            if shadow_pixels(&mut w).is_none() {
                return skip("missing shared shadow pixel inputs".into());
            }
            w.seed = 21_000 + seed;
            worlds.push(w);
        }
    }
    if key == "be59cd593738e557" {
        worlds.extend([37, 94, 124].into_iter().map(seeded));
    }
    if key == "5f13c9550dc4ab39" {
        for (i, distance) in [10.0, 2.0, 1.0, 4.0].into_iter().enumerate() {
            let mut w = seeded(i as u64 + 1);
            w.seed = 23_001 + i as u64;
            if irradiance_probes(&mut w, i >= 2, distance).is_none() {
                return skip("missing irradiance probe inputs".into());
            }
            worlds.push(w);
        }
    }
    if matches!(key, "be1e7049f0bd75d0" | "c44697c4f620d86e") {
        let scales = [4.0, 0.25, 2.0, 1.0];
        let mut count = 0;
        for seed in 1..=32 {
            let mut w = seeded(seed);
            if gather_tile(&mut w, scales[count]).is_some() {
                w.seed = 24_000 + seed;
                worlds.push(w);
                count += 1;
                if count == scales.len() {
                    break;
                }
            }
        }
    }
    if key == "caf96a3229145fa6" {
        for seed in SEEDS {
            let mut w = seeded(seed);
            if particles(&mut w, seed as u32, DEFAULT_NORMAL, PARTICLE_LINE).is_none() {
                return skip("missing particle inputs".into());
            }
            w.seed = 25_000 + seed;
            worlds.push(w);
        }
        // Keep the ray mask and particle positions fixed while changing
        // how all three vertices of the hit triangle supply their normals.
        for (i, normal) in [
            (0, 0, 0x200f_fe00), (1, 0, 0), (2, 1, 0x200f_fe00),
            (2, 0, 0x200f_fe00),
        ].into_iter().enumerate() {
            let mut w = seeded(1);
            if particles(&mut w, 3, normal, PARTICLE_LINE).is_none() {
                return skip("missing particle normals".into());
            }
            w.seed = 25_101 + i as u64;
            worlds.push(w);
        }
        // Trace through the upper mirrored floor as well as the lower
        // floor, with misses in different lanes of the wave.
        for (seed, xz) in [
            (2, [(-1.3125, -2.46875), (-2.75, 3.0625), (-3.90625, 3.96875), (3.25, 2.75)]),
            (3, [(2.78125, 3.03125), (0.0, -2.46875), (3.5625, -3.46875), (2.3125, -3.875)]),
        ] {
            let mut w = seeded(seed);
            if particles(&mut w, seed as u32, DEFAULT_NORMAL, xz.map(|(x, z)| (x, 5.25, z))).is_none() {
                return skip("missing elevated particles".into());
            }
            w.seed = 25_200 + seed;
            worlds.push(w);
        }
    }
    let tile_seeds = match key {
        "a1b20bc47e3c9597" | "e8c962358d862e3f" | "17829ac71aab4e8d" => &[2, 3, 6, 7][..],
        // Temporal leak plugging also reaches the multi-hit cases.
        "afeea48bbb9913ad" => &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        _ => &[],
    };
    for &seed in tile_seeds {
        let mut w = seeded(seed);
        if distant_tiles(&mut w, seed, 6).is_none() {
            return skip("missing distant shadow tile inputs".into());
        }
        w.seed = 26_000 + seed;
        worlds.push(w);
    }
    if key == "b0f711280e298008" {
        // These viewports keep the light samples off rounding boundaries.
        for (seed, count, width, height) in [(1, 1, 16., 8.), (4, 1, 16., 8.), (8, 2, 19., 23.)] {
            let mut w = seeded(seed);
            if distant_lights(&mut w, count, width, height, seed % 2 == 0).is_none() {
                return skip("missing distant LOD light inputs".into());
            }
            w.seed = 27_000 + seed;
            worlds.push(w);
        }
    }
    if key == "02737aba304c298a" {
        // A wave of disabled light records exits before tracing any rays.
        let mut w = seeded(1);
        w.groups = [1; 3];
        for lane in 0..32 {
            if patch_word(&mut w, 0, 27, lane * 512 + 24, 0, 1 << 31).is_none() {
                return skip("missing light record flags".into());
            }
        }
        w.seed = 28_001;
        worlds.push(w);
    }
    if key == "aeb93e0888250bd3" {
        worlds.push(seeded(38));
    }
    let primary = worlds.len();
    let (mut scenes, mut selections) = scene_inputs(key, scene, &mut worlds);
    let tiled_far = matches!(
        key, "221925bf9ed4e06e" | "22f3f0f74693bff9" | "a41f0b553a07e79d"
            | "813783478ebb80e6" | "534b3645dd344ab2"
    );
    let tiled = tiled_far || matches!(
        key, "7ec122fc9eedf367" | "693d1d787d4a22eb" | "ffd9788ba9fec033"
            | "1250dc0656b3c091" | "fb515ca95d694c18"
    );
    let high_rate = matches!(
        key,
        "a96bb7e19625fc8d" | "b1e1f8b58b12a8bb" | "881646f629ed5b13"
        | "43ce3255529b200a" | "c2d3fdeffa839418" | "e9c39e7efe3c508d"
    );
    let quarter_rate = matches!(key, "9701445db7a7e2f9" | "9ad3577822ed8af2");
    let distant_history = matches!(key, "a1b20bc47e3c9597" | "afeea48bbb9913ad");
    if high_rate || tiled || quarter_rate || distant_history || matches!(key, "0e64f14fae060d04" | "be59cd593738e557") {
        // Use the device sampler for implicit derivatives and history filtering.
        // On RTX PRO 6000 the software filter alone changes packed shadow bytes
        // in both quarter-rate and distant passes. The interpreter still checks
        // the explicit sample taps and runs the console traversal. PPR also
        // needs the sampler for coordinates on gather and sample rounding edges.
        shader_diff::oracle::set(Some(shader_diff::oracle::on(!card)));
    }
    let far_shadows = matches!(key, "f656e96a62bb116b" | "9701445db7a7e2f9"
        | "a96bb7e19625fc8d" | "b1e1f8b58b12a8bb" | "881646f629ed5b13");
    if high_rate || quarter_rate || far_shadows || key == "d50c03da6d935d87" {
        let tile = diff::world(&native, &shape, if far_shadows { 27 } else { 19 });
        // The far pass starts beyond the nearby floor. Scale the scene
        // to put its planes inside the ray interval.
        if far_shadows {
            scenes.push(moved(Scene::standard(), [0.; 3], 8.));
        }
        for tag in (0..32).map(Some).chain([None]) {
            let mut w = tile.clone();
            if temporal_samples(&mut w, tag, quarter_rate, DepthPattern::Columns).is_none() {
                return skip("missing temporal sample inputs".into());
            }
            w.seed = 43_000 + u64::from(tag.unwrap_or(32));
            worlds.push(w);
            selections.push(scenes.len() - 1);
        }
        if high_rate {
            let sparse_seed = if key == "881646f629ed5b13" { 3 } else { 12 };
            let sparse = diff::world(&native, &shape, sparse_seed);
            for tag in 0..32 {
                let mut w = sparse.clone();
                if temporal_samples(&mut w, Some(tag), false, DepthPattern::Sparse).is_none() {
                    return skip("missing sparse sample inputs".into());
                }
                w.seed = 43_200 + u64::from(tag);
                worlds.push(w);
                selections.push(scenes.len() - 1);
            }
        }
        // Exercise both depth recovery paths under different history and
        // material inputs. Keep the scene selection with each extra tile.
        use DepthPattern::*;
        let extra: &[(u64, DepthPattern, u8)] = match key {
            "43ce3255529b200a" => &[
                (27, Rows, 0), (27, Rows, 2), (27, Rows, 29), (19, Rows, 0),
                (16, Sparse, 0), (16, Sparse, 29), (27, Sparse, 0), (20, Sparse, 19),
                (22, Sparse, 0), (30, Sparse, 0), (36, Sparse, 0), (36, Sparse, 29),
                (36, Rows, 0), (2, Columns, 0), (4, Sparse, 0), (4, Sparse, 19),
                (8, Rows, 0), (15, Sparse, 0), (17, Sparse, 0),
                (18, Columns, 19), (18, Columns, 29),
            ],
            "c2d3fdeffa839418" => &[
                (27, Sparse, 0), (27, Sparse, 29), (28, Sparse, 0),
                (16, Sparse, 0), (16, Sparse, 2), (6, Sparse, 0),
                (7, Sparse, 0), (20, Sparse, 19),
            ],
            "e9c39e7efe3c508d" => &[
                (27, Columns, 0), (27, Columns, 19), (27, Columns, 29),
                (3, Rows, 29), (19, Rows, 0), (3, Sparse, 19), (11, Sparse, 19),
            ],
            _ => &[],
        };
        for (index, &(seed, pattern, tag)) in extra.iter().enumerate() {
            let mut w = diff::world(&native, &shape, seed);
            if temporal_samples(&mut w, Some(tag), false, pattern).is_none() {
                return skip("missing history sample inputs".into());
            }
            w.seed = 43_300 + index as u64;
            worlds.push(w);
            selections.push(scenes.len() - 1);
        }
        // Also force vertical depth recovery in the near quarter-rate pass.
        if key == "9ad3577822ed8af2" {
            let mut w = diff::world(&native, &shape, 12);
            if temporal_samples(&mut w, None, true, DepthPattern::Rows).is_none() {
                return skip("missing temporal sample inputs".into());
            }
            w.seed = 43_112;
            worlds.push(w);
            selections.push(scenes.len() - 1);
        }
    }
    let casters = shadow_caster_tiles(key);
    if tiled {
        if tiled_far {
            scenes.push(moved(Scene::standard(), [0.; 3], 8.));
        }
        // A tile list can be 16 MiB. Select the origin tile once per seed
        // before cloning the world for material, depth and caster variants.
        let mut tiles = std::collections::BTreeMap::new();
        let mut tile = |seed| -> Option<World> {
            let input = tiles.entry(seed).or_insert_with(|| {
                let mut w = diff::world(&native, &shape, seed);
                select_shadow_tile(&mut w)?;
                Some(w)
            });
            input.clone()
        };
        let cases = (0..32).map(|tag| (3, 128, tag)).chain([
            (8, 128, 19), (12, 8, 0), (19, 0, 29), (27, 136, 9),
            (28, 128, 19), (18, 136, 29), (6, 128, 0), (22, 128, 2),
        ]);
        for (index, (seed, flags, tag)) in cases.enumerate() {
            let Some(mut w) = tile(seed) else { return skip("missing shadow tile list".into()); };
            if temporal_samples(&mut w, Some(tag), false, DepthPattern::Tile(flags)).is_none() {
                return skip("missing tiled shadow inputs".into());
            }
            w.seed = 43_400 + index as u64;
            worlds.push(w);
            selections.push(scenes.len() - 1);
        }
        if !casters.is_empty() {
            scenes.push(shadow_casters(tiled_far));
        }
        for &(seed, variants) in casters {
            let Some(base) = tile(seed) else { return skip("missing shadow tile list".into()); };
            for &variant in variants {
                let mut w = base.clone();
                if shadow_caster_tile(&mut w, variant).is_none() {
                    return skip("missing shadow caster tile inputs".into());
                }
                if !tiled_far && matches!((seed, variant), (2, 14) | (3, 3) | (14, 10) | (21, 10)) {
                    // The two lower sampling rates disagree at the reflected
                    // floor edge. Keep the original and bracket it by one ULP.
                    let bracket = matches!(key, "693d1d787d4a22eb" | "7ec122fc9eedf367");
                    for (offset, x) in shadow_light_samples(bracket) {
                        let mut lit = w.clone();
                        if shadow_direction(&mut lit, x).is_none() {
                            return skip("missing shadow direction inputs".into());
                        }
                        lit.seed = 46_000 + offset + seed * 16 + u64::from(variant);
                        worlds.push(lit);
                        selections.push(scenes.len() - 1);
                    }
                }
                w.seed = 44_000 + seed * 16 + u64::from(variant);
                worlds.push(w);
                selections.push(scenes.len() - 1);
            }
        }
        if key == "534b3645dd344ab2" {
            // With geometry flags 3 a hit can suppress the follow-up
            // trace for the whole wave. Also test zero flags with both
            // the original depth and a missing current depth surface.
            for (index, (seed, variant, depth)) in FAR_RETRACE.into_iter().enumerate() {
                let Some(mut w) = tile(seed) else { return skip("missing shadow tile list".into()); };
                if far_retrace(&mut w, variant, depth).is_none() {
                    return skip("missing far shadow geometry records".into());
                }
                w.seed = 61_000 + index as u64;
                worlds.push(w);
                selections.push(scenes.len() - 1);
            }
        }
        let mut index = 0;
        for &(seed, variant, pattern, tags) in shadow_material_cases(key) {
            let Some(mut base) = tile(seed) else { return skip("missing shadow tile list".into()); };
            if shadow_material_depth(&mut base, variant, pattern).is_none() {
                return skip("missing shadow material depth".into());
            }
            for &tag in tags {
                let mut w = base.clone();
                if shadow_tag(&mut w, tag).is_none() {
                    return skip("missing shadow material tag".into());
                }
                w.seed = 60_000 + index;
                index += 1;
                worlds.push(w);
                selections.push(scenes.len() - 1);
            }
        }
        let mut index = 0;
        for &(layout, reverse, inputs) in near_cases(key) {
            scenes.push(near_casters(layout, reverse));
            for &input in inputs {
                let seed = 62_000 + index;
                index += 1;
                let control = continuation_control(key, seed, input);
                for (id, case) in std::iter::once((seed, input)).chain(control) {
                    let Some(mut w) = tile(case.0) else { return skip("missing near shadow tile list".into()); };
                    if near_tile(&mut w, case).is_none() {
                        return skip("missing near shadow geometry records".into());
                    }
                    w.seed = id;
                    worlds.push(w);
                    selections.push(scenes.len() - 1);
                }
            }
        }
    }
    // Retained probe lists for both windings. Reuse the same rays for
    // different candidate material flags without changing the fuzz pool.
    let alpha = key == "3d121c93c7f9a057";
    if alpha {
        for (index, reversed, flags) in [(7, false, &[0, 512, 2048, 65536][..]), (18, true, &[0][..])] {
            if index < primary {
                for &bits in flags {
                    let mut w = worlds[index].clone();
                    if alpha_materials(&mut w, bits).is_none() {
                        return skip("missing alpha gather geometry records".into());
                    }
                    w.seed = 41_000 + worlds.len() as u64;
                    worlds.push(w);
                    selections.push(scenes.len());
                }
            }
            scenes.push(alpha_scene(reversed));
        }
    }
    // The light pass has separate primary and fallback structures at
    // table 1 dwords 16 and 8. Reuse identical inputs for the masked
    // primary and non-opaque scenes without changing the initial aim.
    let lod_lights = key == "b0f711280e298008";
    let mut light_replays = Vec::new();
    if lod_lights {
        let mut single = diff::world(&native, &shape, 4);
        let mut pair = diff::world(&native, &shape, 8);
        // Patch the shared viewport, light list and parameters once.
        if distant_lights(&mut single, 1, 16., 8., true).is_none()
            || distant_lights(&mut pair, 2, 19., 23., true).is_none()
        {
            return skip("missing distant LOD light buffers".into());
        }
        // Only six signed axis directions occur across the sixteen cone/material pairs.
        let mut directions = Default::default();
        for i in 0..52 {
            let Some(mut w) = light_case(&single, &pair, &mut directions, i) else {
                return skip("missing distant LOD light inputs".into());
            };
            w.seed = 27_100 + u64::from(i);
            if matches!(i, 0 | 13 | 17 | 23 | 33 | 34 | 48 | 51) {
                light_replays.push(w.clone());
            }
            worlds.push(w);
            selections.push(scenes.len());
        }
        // The first light record feeds the second ray direction. Aim
        // it through the casters at short and long distances, including
        // the fallback segment when the primary structure is masked.
        for (i, position) in [
            [0.1, -0.5, 0.2],
            [-0.2, -12., 2.],
            [3., -16., 0.25],
            [1.2, -2., 1.5],
        ].into_iter().enumerate() {
            let Some(mut w) = second_light_ray(&pair, position) else {
                return skip("missing second shadow ray inputs".into());
            };
            w.seed = 27_160 + i as u64;
            light_replays.push(w.clone());
            worlds.push(w);
            selections.push(scenes.len());
        }
        scenes.push(Variant::Visible.scene());
    }
    // Keep these inputs independent of the automatic aiming of the
    // primary scene. The 0xa0 ray mask normally skips both cube
    // instances and the non-opaque mesh.
    let visible_tiles = unmasked_tiles(key);
    if !visible_tiles.is_empty() {
        for (case, &(seed, flags)) in visible_tiles.iter().enumerate() {
            let mut w = diff::world(&native, &shape, seed);
            if distant_tiles(&mut w, seed, flags).is_none() {
                return skip("missing unmasked distant shadow tiles".into());
            }
            if matches!(key, "a1b20bc47e3c9597" | "e8c962358d862e3f") {
                // The non-temporal passes split a tile across two groups.
                w.groups[0] = 2;
                w.seed = 26_300 + case as u64;
            } else {
                w.seed = 26_100 + seed;
            }
            worlds.push(w);
            selections.push(scenes.len());
        }
        scenes.push(Variant::Visible.scene());
    }
    // The fallback query runs only when the primary structure missed.
    // Bind a masked primary independently of the visible fallback.
    let far_probes = key == "f607780aa8e502d0";
    let gather = key == "aeb93e0888250bd3";
    let primary_entry = if gather { 6 } else if far_probes { 4 } else if lod_lights { 2 } else { 3 };
    let mut split = BTreeMap::new();
    let split_slot = || shader.user_data.iter().find_map(|u| match u.root {
        RootType::Other(k) if (USER_RTAS..USER_RTAS + u32::from(RTAS_VIEWS)).contains(&k)
            && u.slot == 1 && u.dword == (primary_entry * 8) as u32 => Some(shaders::emit::sites::SLOT_RTAS + (k - USER_RTAS) as u8),
        _ => None,
    });
    if let Some(cases) = fallback_tiles(key) {
        let Some(slot) = split_slot() else { return skip("missing primary shadow structure".into()) };
        let index = scenes.len();
        for (i, &(seed, flags, tag, alpha)) in cases.iter().enumerate() {
            let mut w = diff::world(&native, &shape, seed);
            if fallback_tile(&mut w, seed, flags, tag, alpha).is_none() {
                return skip("missing fallback shadow tile inputs".into());
            }
            w.seed = 26_400 + i as u64;
            worlds.push(w);
            selections.push(index);
        }
        for mut w in light_replays.iter().cloned() {
            w.seed += 100;
            worlds.push(w);
            selections.push(index);
        }
        if far_probes {
            // Mask the near structure at dword 32 independently of the far
            // structure at dword 24. Also test the original near floor.
            let first = worlds.len();
            let ranges = [(10., 0.), (1., 0.), (10., 32.), (10., 5.), (4., 5.)];
            let cases = ranges.into_iter().flat_map(|range| [(false, range), (true, range)]);
            for (i, (linear, (distance, scale))) in cases.enumerate() {
                let mut w = diff::world(&native, &shape, 1 + i as u64);
                if far_irradiance_probes(&mut w, linear, distance, scale).is_none() {
                    return skip("missing far irradiance probe inputs".into());
                }
                w.seed = 23_100 + i as u64;
                worlds.push(w);
                selections.push(index);
            }
            // Place the far floor five units below the near floor so that
            // rays can leave the sphere before encountering geometry.
            scenes.push(moved(fallback_scene(), [0., -5., 0.], 1.));
            for k in first..worlds.len() {
                let mut w = worlds[k].clone();
                w.seed += 100;
                worlds.push(w);
                selections.push(index + 1);
            }
        }
        scenes.push(fallback_scene());
        if lod_lights {
            for mut w in light_replays {
                w.seed += 200;
                worlds.push(w);
                selections.push(scenes.len());
            }
            scenes.push(alpha_scene(true));
        }
        if key == "a1b20bc47e3c9597" {
            let mut w = diff::world(&native, &shape, 12);
            if fallback_tile(&mut w, 12, 6, 3, false).is_none() {
                return skip("missing non-opaque primary tile".into());
            }
            w.seed = 26_500;
            worlds.push(w);
            selections.push(scenes.len());
            scenes.push(alpha_scene(true));
        }
        split.insert(index, SplitView { slot, scene: Variant::Hidden.scene(), distant: Variant::Hidden.scene() });
    }
    if key == "02737aba304c298a" {
        // Keep the grid independent of the automatic aiming of the first scene.
        let Some(visible) = variations(key).iter().position(|(v, _)| matches!(v, Variant::Visible)) else {
            return skip("missing unmasked depth scene".into());
        };
        for row in 0..64 {
            let mut w = worlds[0].clone();
            if depth_grid(&mut w, row).is_none() {
                return skip("missing closest depth samples".into());
            }
            w.seed = 29_000 + row as u64;
            worlds.push(w);
            selections.push(1 + visible);
        }
    }
    worlds.iter_mut().for_each(|w| diff::pin_caps(&shape, w));
    let mut heap_scene = None;
    if which == "heap" {
        let &[(table, dword)] = views.as_slice() else {
            return skip("heap check needs one fixed structure".into());
        };
        if !shader_replace::heap_structures(key) {
            return skip("the replacement does not declare a heap structure".into());
        }
        for w in &mut worlds {
            let slot = match diff::select_heap_scene(&shape, w, table, dword) {
                Ok(slot) => slot,
                Err(why) => return skip(why),
            };
            if heap_scene.replace(slot).is_some_and(|s| s != slot) {
                return skip("inconsistent scene slot across worlds".into());
            }
        }
    }
    let mut mixed_slots = std::collections::BTreeMap::new();
    if let Some((tag_seed, entry, cases)) = light_cases(key) {
        let pitch = light_pitch(key);
        let &[(table, dword)] = views.as_slice() else {
            return skip("expected one fixed light structure".into());
        };
        // Share the light buffer across all uniform and mixed tag tiles.
        let mut tile = diff::world(&native, &shape, tag_seed);
        let list = ShadowList::Tiles(entry);
        if light_buffers(&mut tile).is_none()
            || shadow_tiles(&mut tile, list).is_none()
            || light_atlas(&mut tile).is_none()
            || light_grid(&mut tile, entry, pitch).is_none()
        {
            return skip("missing full shadow tile".into());
        }
        diff::pin_caps(&shape, &mut tile);
        if let Some(expected) = heap_scene
            && diff::select_heap_scene(&shape, &mut tile, table, dword) != Ok(expected)
        {
            return skip("missing light structure slot".into());
        }
        for tag in (0..32).map(Some).chain([None]) {
            let mut w = tile.clone();
            if material_tile(&mut w, 73, 32, 16, tag).is_none() {
                return skip("missing light material".into());
            }
            w.seed = 64_000 + u64::from(tag.unwrap_or(32));
            worlds.push(w);
            selections.push(0);
        }
        scenes.push(shadow_casters(false));
        // The second light addresses the same geometry via the other selector.
        // Reserve its TLAS after the material descriptors, whose count varies.
        let mut base: Option<World> = None;
        for (i, &(seed, mat)) in cases.iter().enumerate() {
            if base.as_ref().is_none_or(|w| w.seed != seed) {
                let mut w = diff::world(&native, &shape, seed);
                if light_buffers(&mut w).is_none() || shadow_tiles(&mut w, list).is_none() {
                    return skip("missing mixed shadow list".into());
                }
                base = Some(w);
            }
            let mut w = base.as_ref().unwrap().clone();
            if light_material(&mut w, mat, seed % 2 == 1).is_none() {
                return skip("missing light records".into());
            }
            diff::pin_caps(&shape, &mut w);
            let slot = match diff::select_heap_scene(&shape, &mut w, table, dword) {
                Ok(slot) => slot,
                Err(why) => return skip(why),
            };
            if mixed_lights(&mut w, entry, pitch, slot, heap_scene.is_some()).is_none() {
                return skip("missing mixed light tiles".into());
            }
            w.seed = 64_100 + i as u64;
            mixed_slots.insert(w.seed, slot);
            worlds.push(w);
            selections.push(scenes.len() - 1);
        }
    }
    if key == "381ef16494cc782d" {
        for (i, (mode, mask)) in far_depth_cases().enumerate() {
            let mut w = diff::world(&native, &shape, 1);
            if far_depth_tile(&mut w, mode, mask).is_none() {
                return skip("missing far depth tile inputs".into());
            }
            w.seed = 64_000 + i as u64;
            worlds.push(w);
            selections.push(0);
        }
    }
    let vbuffer = vbuffer_cases(key);
    if !vbuffer.is_empty() {
        let mut bases = std::collections::BTreeMap::new();
        let mut index = 0;
        for &(layout, cases) in &vbuffer {
            scenes.push(layout.scene());
            for &case in cases {
                let mut w = bases.entry(case.0).or_insert_with(|| diff::world(&native, &shape, case.0)).clone();
                if vbuffer_tile(&mut w, vbuffer_binned(key), case).is_none() {
                    return skip("missing V-buffer tile inputs".into());
                }
                if key == "381ef16494cc782d" {
                    // Preserve the randomized layout too. Overlapping rows
                    // exercise a different set of paths from disjoint hits.
                    let mut tile = w.clone();
                    if far_hit_layout(&mut tile, case.1).is_none() {
                        return skip("missing far hit record layout".into());
                    }
                    tile.seed = 63_500 + index;
                    worlds.push(tile);
                    selections.push(scenes.len() - 1);
                }
                w.seed = 63_000 + index;
                index += 1;
                worlds.push(w);
                selections.push(scenes.len() - 1);
            }
        }
    }
    if key == "306e8053bb5c7b83" {
        for (index, &(layout, reverse, seed, tag, material)) in SHARED_PROBE_SCENES.iter().enumerate() {
            let mut w = diff::world(&native, &shape, seed);
            if screen_probe_rays(&mut w, tag, material).is_none() {
                return skip("missing near screen probe inputs".into());
            }
            diff::pin_caps(&shape, &mut w);
            w.seed = 49_200 + index as u64;
            worlds.push(w);
            selections.push(scenes.len());
            scenes.push(near_casters(layout, reverse));
        }
    }
    if key == "306e8053bb5c7b83" {
        // Keep the mixed waves and replay the same rays one per group.
        // This isolates interactions between lanes in shared traversal.
        for i in 0..worlds.len() {
            if !matches!(worlds[i].seed, 49105 | 49141 | 49206 | 49207) { continue; }
            let mut w = worlds[i].clone();
            if separate_probe_rays(&mut w).is_none() {
                return skip("missing probe group list".into());
            }
            w.seed += 1000;
            worlds.push(w);
            selections.push(selections[i]);
        }
    }
    let gather_start = scenes.len();
    if gather {
        let Some(slot) = split_slot() else { return skip("missing third gather structure".into()) };
        gather_controls(slot, &mut scenes, &mut split, &mut worlds, &mut selections);
    }
    let n = worlds.len();
    let plant_case = |scene: &Scene, ties, k: usize, away: bool| {
        let mut w = planted(scene, ties, worlds[k].clone());
        if let Some(view) = split.get(&selections[k]) {
            let other = if away { &view.distant } else { &view.scene };
            let binding = table_view(&w, 1, primary_entry).expect("independent structure");
            let b = &mut w.buffers[binding.buffer];
            b.bytes = tree::build(other, b.address, ties).bytes.into();
        }
        w
    };
    let run = |scene: &Scene, ties, k: usize| {
        let w = plant_case(scene, ties, k, false);
        let r = diff::run_console(&native, &w);
        (w, r)
    };
    // Of each buffer of a world's results but the structures, a hash if the run left it
    // other than the world's.
    let sums = |w: &World, output: &[std::sync::Arc<Vec<u8>>]| -> Vec<Option<blake3::Hash>> {
        let skip = buffers(w).unwrap_or_default();
        let bytes = output.iter().zip(&w.buffers).enumerate();
        bytes
            .map(|(k, (b, was))| (!skip.contains(&k) && *b != was.bytes).then(|| blake3::hash(b)))
            .collect()
    };
    // The results (but the structures') with the scene out of reach, as `sums`: those that
    // differ from them are the coverage, and what hangs on how the host's ray meets a
    // triangle, which is not the console's arithmetic bit for bit (within the tolerance, as
    // the approximations).
    // Move each scene independently so only distance changes in its control.
    let mut distant = vec![moved(Scene::standard(), [0.0, 1000.0, 0.0], 1.0)];
    for &(variant, _) in variations(key) {
        distant.push(moved(variant.scene(), [0.0, 1000.0, 0.0], 1.0));
    }
    if far_shadows || tiled_far {
        distant.push(moved(Scene::standard(), [0., 1000., 0.], 8.));
    }
    if !casters.is_empty() {
        distant.push(moved(shadow_casters(tiled_far), [0., 1000., 0.], 1.));
    }
    for &(layout, reverse, _) in near_cases(key) {
        distant.push(moved(near_casters(layout, reverse), [0., 1000., 0.], 1.));
    }
    if alpha {
        for reversed in [false, true] {
            distant.push(moved(alpha_scene(reversed), [0.0, 1000.0, 0.0], 1.0));
        }
    }
    if lod_lights || !visible_tiles.is_empty() {
        distant.push(moved(Variant::Visible.scene(), [0.0, 1000.0, 0.0], 1.0));
    }
    if far_probes {
        distant.push(moved(fallback_scene(), [0., 1000. - 5., 0.], 1.));
    }
    if !gather && !split.is_empty() {
        distant.push(moved(fallback_scene(), [0.0, 1000.0, 0.0], 1.0));
        if lod_lights || key == "a1b20bc47e3c9597" {
            distant.push(moved(alpha_scene(true), [0.0, 1000.0, 0.0], 1.0));
        }
    }
    if !mixed_slots.is_empty() {
        distant.push(moved(shadow_casters(false), [0., 1000., 0.], 1.));
    }
    for &(layout, _) in &vbuffer {
        distant.push(moved(layout.scene(), [0., 1000., 0.], 1.));
    }
    if key == "306e8053bb5c7b83" {
        for &(layout, reverse, ..) in SHARED_PROBE_SCENES {
            distant.push(moved(near_casters(layout, reverse), [0., 1000., 0.], 1.));
        }
    }
    for scene in &scenes[gather_start..] {
        distant.push(moved(scene.clone(), [0., 1000., 0.], 1.));
    }
    // Compare each full reference with its distant control while both
    // are live. Only the initial inputs participate in aiming. Defer the
    // directed cases until the first scene has its final placement.
    type Control = Option<Vec<Option<blake3::Hash>>>;
    let compare = |scenes: &[Scene], k: usize, previous: Option<&Control>| {
        let index = selections[k];
        let base = run(&scenes[index], None, k);
        let mut changes = Vec::new();
        let mut hash = None;
        if !views.is_empty() {
            if let Some(old) = previous {
                // The distant scene stays fixed when aiming. Only rebuild
                // it for an input whose newly aimed result actually differs.
                let changed = match (old, &base.1) {
                    (Some(a), Ok(c)) => *a != sums(&base.0, &c.buffers),
                    _ => false,
                };
                if !changed {
                    return (base, changes, None);
                }
            }
            let w = plant_case(&distant[index], None, k, true);
            let result = diff::run_console(&native, &w);
            if let Ok(away) = result {
                if let Ok(c) = &base.1 {
                    changes = differing(c, &away, &buffers(&w).unwrap_or_default());
                }
                if previous.is_none() && k < primary && changes.is_empty() {
                    hash = Some(sums(&w, &away.buffers));
                }
            }
        }
        (base, changes, hash)
    };
    let mut runs = Referenced::with_capacity(n);
    let mut words = Vec::with_capacity(n);
    let mut away = Vec::with_capacity(primary);
    for (base, changes, hash) in diff::parallel(primary, |k| compare(&scenes, k, None)) {
        runs.push(base);
        words.push(changes);
        away.push(hash);
    }
    if !views.is_empty() && words.iter().all(Vec::is_empty) {
        let rays = traced(&scenes[0], &runs, tops);
        if let Some(target) = aimed(&rays, |s| {
            diff::parallel(primary, |k| {
                let Some(a) = &away[k] else { return false };
                let w = planted(s, None, worlds[k].clone());
                diff::probe_buffers(&native, &w).is_ok_and(|out| *a != sums(&w, &out))
                    && diff::run_console(&native, &w).is_ok_and(|c| *a != sums(&w, &c.buffers))
            }).contains(&true)
        }) {
            scenes[0] = target;
            runs.clear();
            words.clear();
        }
    }
    let start = runs.len();
    for (base, changes, _) in diff::parallel(n - start, |i| compare(&scenes, start + i, away.get(start + i))) {
        runs.push(base);
        words.push(changes);
    }
    let mut took = diff::Took::default();
    *skipped = reference_failures(&runs);
    if !skipped.is_empty() {
        println!("@dropped\t{}", runs.iter().filter(|(_, result)| result.is_err()).count());
    }
    // A shorter trace can succeed even if the full reference failed.
    // Dropped inputs have no GPU comparison and contribute no coverage.
    for (_, run) in &runs {
        if let Ok(c) = run {
            took.add(&c.took);
        }
    }
    let took = fuzz::coverage(&native, &took).map(|n| n.to_string());
    println!("@took\t{}", took.join("\t"));
    for ((_, run), words) in runs.iter_mut().zip(&words) {
        let Ok(c) = run else { continue };
        // (of a world with a ray off the node test's scale, any value: [`off_scale`])
        let excused = if c.rays.iter().any(|r| off_scale(&r.1)) {
            Some(&mut c.raced)
        } else {
            c.approximate.as_mut()
        };
        if let Some(a) = excused {
            a.extend_from_slice(words);
            a.sort_unstable();
            a.dedup();
        }
    }
    // The dwords that differ as the walks meet the triangles in the leaves' order or the
    // reverse: which of two hits on a ray an accept-first walk takes, which the console's own
    // structure (its builder's) decides; excused, as raced dwords are.
    let mut hit_order = 0;
    if !views.is_empty() {
        let words = diff::parallel(n, |k| {
            let scene = &scenes[selections[k]];
            let probe = |order| {
                let w = plant_case(scene, Some(order), k, false);
                diff::probe_buffers(&native, &w).ok().map(|out| sums(&w, &out))
            };
            let (Some(a), Some(b)) = (probe(false), probe(true)) else { return Vec::new() };
            if a == b {
                return Vec::new();
            }
            match (run(scene, Some(false), k), run(scene, Some(true), k)) {
                ((w, Ok(a)), (_, Ok(b))) => differing(&a, &b, &buffers(&w).unwrap_or_default()),
                _ => Vec::new(),
            }
        });
        for ((_, run), words) in runs.iter_mut().zip(words) {
            if let Ok(c) = run {
                let new: Vec<_> = words
                    .into_iter()
                    .filter(|d| c.raced.binary_search(d).is_err())
                    .collect();
                hit_order += new.len();
                c.raced.extend(new);
                c.raced.sort_unstable();
            }
        }
    }
    drop(worlds);
    drop(away);
    drop(distant);
    if matches!(key, "0e64f14fae060d04" | "dbdbf36298727135") {
        share_shadow_buffers(&mut runs);
    }
    // Count only scene-dependent words that actually reach the comparison.
    // Off-scale rays and ambiguous hit order can exclude all of them.
    let depends = runs.iter().zip(words).filter_map(|((w, run), words)| {
        // Mixed tiles exercise both paths but cannot prove either selector in isolation.
        if mixed_slots.contains_key(&w.seed) { return None; }
        let c = run.as_ref().ok()?;
        // A world taking only the fixed branch cannot cover a heap query.
        if let Some(slot) = heap_scene {
            let address = diff::HEAP_ADDRESS + u64::from(slot) * 32;
            if c.took.read.range(address..address + 32).next().is_none() {
                return None;
            }
        }
        Some(checked_words(&words, &c.raced, &c.unstreamed))
    }).sum();
    let rays = (!views.is_empty()).then(|| {
        (
            depends,
            format!("{} {hit_order}", scene_rays(scenes.iter().enumerate().map(|(index, scene)| {
                let start = selections.partition_point(|&i| i < index);
                let end = selections.partition_point(|&i| i <= index);
                (scene, traced(scene, &runs[start..end], |w| {
                    let mut addresses = tops(w);
                    if split.contains_key(&index) {
                        let primary = table_view(w, 1, primary_entry).unwrap();
                        addresses.retain(|&a| a != w.buffers[primary.buffer].address);
                    }
                    addresses
                }))
            }).chain(split.range(gather_start..).map(|(&index, view)| {
                let start = selections.partition_point(|&i| i < index);
                let end = selections.partition_point(|&i| i <= index);
                (&view.scene, traced(&view.scene, &runs[start..end], |w| {
                    vec![w.buffers[table_view(w, 1, primary_entry).unwrap().buffer].address]
                }))
            })))),
        )
    });
    if !diff::any_clean(&runs) {
        return (
            diff::judge_runs(
                &runs,
                |_| Err("not run".to_owned()),
                |_| Default::default(),
                shape.tolerance(),
            ),
            rays,
        );
    }
    if card && let Some(why) = step_budget(&runs) {
        return (Verdict::Skipped(why), rays);
    }
    host_progress();
    let traces = if views.is_empty() { &[][..] } else { &scenes[..] };
    let packed_scene = binned_probes || key == "381ef16494cc782d";
    if packed_scene {
        stats.describe_mismatches = Some(if binned_probes { hit_differences } else { far_hit_differences });
        let entry = if binned_probes { 11 } else { 15 };
        for (w, result) in &mut runs {
            let Ok(c) = result else { continue };
            let Some(b) = packed_hits(w, c, entry) else {
                return skip("missing or unexpected packed hit record format".into());
            };
            if !binned_probes && far_packed_outputs(w, c).is_none() {
                return skip("missing far V-buffer packed outputs".into());
            }
            if !replaced && binned_probes && !c.narrowed.is_empty()
                && let Ok(out) = diff::rounding_step(&native, w, true)
                && distance_rounding(&c.buffers[b], &out[b])
            {
                c.packed_rtz = Some(std::sync::Arc::clone(&out[b]));
            }
        }
    }
    if tiled {
        // These tiled passes store flags and quantized shadow values
        // through float UAVs. For example, 0x100 and 0x1ff are distinct
        // shadow levels even though both are subnormal as floats.
        for (w, result) in &mut runs {
            let Ok(c) = result else { continue };
            if packed_shadow_words(w, c).is_none() {
                return skip("missing packed temporal shadow output".into());
            }
            if replaced && matches!(key, "693d1d787d4a22eb" | "7ec122fc9eedf367")
                && (46_000..49_000).contains(&w.seed)
            {
                if let Err(e) = diff::replay_triangle_edges(&native, w, c) {
                    return skip(format!("triangle edge replay: {e}"));
                }
                if !c.edge_words.is_empty() {
                    println!("@triangle_edge\t{}\t{}", w.seed, c.edge_words.len());
                }
            }
        }
    }
    if matches!(key, "aeb93e0888250bd3" | "3592426e3e9142d8" | "a74a0746279f960d" | "b58eb3ca6ee46427") {
        stats.describe_mismatches = Some(gather_differences);
        for (w, result) in &mut runs {
            let Ok(c) = result else { continue };
            if gather_counters(w, c).is_none() {
                return skip("missing GatherVBuffer counters".into());
            }
        }
    }
    if replaced && packed_scene {
        stats.lane_replay = Some(native);
    }
    let slot = |seed| mixed_slots.get(&seed).copied().or(heap_scene);
    let verdict = on_device(&host, &shader, early, traces, &selections, &split, slot, &runs, shape.tolerance(), stats);
    (verdict.unwrap_or_else(Verdict::HostFailed), rays)
}

// Directed shadow cases frequently share table contents. Keep a single
// copy of identical bytes for upload and comparison. The world still owns
// its view metadata and Arc::make_mut isolates any later edits.
fn share_shadow_buffers(runs: &mut Referenced) {
    use std::sync::Arc;
    let mut unique = std::collections::HashMap::<blake3::Hash, Arc<Vec<u8>>>::new();
    let mut share = |bytes: &mut Arc<Vec<u8>>| {
        if bytes.len() < 4096 { return; }
        let stored = unique.entry(blake3::hash(bytes)).or_insert_with(|| bytes.clone());
        if !Arc::ptr_eq(stored, bytes) && **stored == **bytes {
            *bytes = stored.clone();
        }
    };
    for (w, result) in runs {
        for b in &mut w.buffers { share(&mut b.bytes); }
        if let Ok(c) = result {
            for b in &mut c.buffers { share(b); }
            for alt in c.nudged.iter_mut().chain(&mut c.narrowed).chain(&mut c.unfused)
                .chain(&mut c.plain).chain(&mut c.picked)
            {
                for b in alt { share(b); }
            }
        }
    }
}

/// Aim each record's eight rays up through the floor of the standard
/// scene from a different depth. The two low sample bytes control the
/// cone angle and azimuth. Each ray uses a separate 16K-element page.
fn depth_grid(w: &mut World, case: usize) -> Option<()> {
    let row = case % 32;
    // Rotate one to four misses through the eight positions. Seven
    // back faces must still yield a depth, six must yield zero.
    let misses = if case < 32 { 0 } else { 1 + row / 8 };
    let view = table_view(w, 0, 41)?;
    if view.kind != diff::Kind::Typed(22) { return None; }
    w.groups = [1; 3];
    std::sync::Arc::make_mut(&mut w.buffers[view.buffer].bytes).resize((8 << 14) * 4, 0);
    for ray in 0..8 {
        let angle = 52 + (row * 13 + ray * 4) % 52;
        let azimuth = 44 + (row * 17 + ray * 2) % 40;
        let sample = if (ray + 8 - row % 8) % 8 < misses {
            0xc054 // downward, away from the floor
        } else {
            (azimuth << 8 | angle) as u32
        };
        patch_word(w, 0, 41, (ray << 14) * 4, !0, sample)?;
    }
    for lane in 0..32 {
        // Stay in the interior of one floor triangle, away from shared edges.
        let x = -1.79f32 + 0.005 * lane as f32;
        let y = -2.03f32 - 0.017 * lane as f32;
        let z = -2.77f32 + 0.004 * row as f32;
        // High half of word 3 sets tmax to one. Clear the record mode,
        // minimum distance and sample offset.
        let words = [(0, x.to_bits()), (4, y.to_bits()), (8, z.to_bits()),
                     (12, 0x3c000000), (24, 0), (104, 0), (108, 0)];
        for (offset, bits) in words {
            patch_word(w, 0, 27, 512 * lane + offset, !0, bits)?;
        }
    }
    Some(())
}

/// One independently bound acceleration structure and its distant control.
struct SplitView {
    slot: u8,
    scene: Scene,
    distant: Scene,
}

// Keep joint translations above the largest separate-view replay (123442).
const GATHER_TOGETHER: u64 = 140_000;

// Primary_GatherVBuffer compares a segmented hit distance against a
// direct one. With identical geometry in both views, a few ULPs can
// flip the integer counter. Keep those inputs and also put the third
// query's geometry on either side. Move all axes so no face of an
// axis-aligned box remains coplanar with its original.
fn gather_controls(
    slot: u8,
    scenes: &mut Vec<Scene>,
    split: &mut BTreeMap<usize, SplitView>,
    worlds: &mut Vec<World>,
    selections: &mut Vec<usize>,
) {
    let original = worlds.len();
    // Include the opaque, reversed and raised replays. The raised surface
    // can reverse the direction of the counter error seen on the base scene.
    for source in 0..scenes.len() {
        // At 0x4828 the f32 walk rounds one distinct pair to a tie on
        // seed 84064. All six front hits are closer in the f64 geometry
        // trace. Keep the wider 1/256 control on both sides.
        let offsets = [
            (60_000, -1.), (61_000, 1.),
            (80_000, -1. / 256.), (81_000, 1. / 256.),
            (82_000, -1. / 4096.), (83_000, 1. / 4096.),
            // Move both views by the same amount. This preserves coincident
            // triangles while changing the rounding of both ray distances.
            (GATHER_TOGETHER, -1.), (GATHER_TOGETHER + 1000, 1.),
        ];
        for (base, scale) in offsets {
            let index = scenes.len();
            for i in 0..original {
                if selections[i] != source { continue; }
                if source == 0 && !matches!(worlds[i].seed, 1017 | 1018 | 1042 | 1053 | 1056 | 1060 | 1064 | 1067) {
                    continue;
                }
                let mut w = worlds[i].clone();
                w.seed += base;
                worlds.push(w);
                selections.push(index);
            }
            if selections.last() != Some(&index) { continue; }
            let by = [0.002, 0.003, 0.005].map(|x| x * scale);
            let scene = moved(scenes[source].clone(), by, 1.);
            if base >= GATHER_TOGETHER {
                scenes.push(scene);
                continue;
            }
            let distant = moved(scene.clone(), [0., 1000., 0.], 1.);
            scenes.push(scenes[source].clone());
            split.insert(index, SplitView { slot, scene, distant });
        }
    }
}

/// Additional scene inputs reuse the same records as the main comparison.
/// The indices refer to the retained fuzz corpus. A timeout can truncate it.
#[derive(Clone, Copy)]
enum Variant { Hidden, Visible, Opaque, Reversed, Raised }

impl Variant {
    fn scene(self) -> Scene {
        let mut scene = Scene::standard();
        for instance in &mut scene.instances {
            match self {
                Self::Hidden => instance.mask = 0,
                Self::Visible => instance.mask = 255,
                Self::Opaque => instance.flags = FORCE_OPAQUE,
                Self::Reversed => instance.flags ^= FRONT_COUNTERCLOCKWISE,
                Self::Raised => {
                    instance.mask = 255;
                    instance.flags = FORCE_OPAQUE;
                    instance.transform[1][3] += 0.7;
                }
            }
        }
        scene
    }
}

fn variations(key: &str) -> &'static [(Variant, &'static [usize])] {
    use Variant::*;
    match key {
        "02737aba304c298a" => &[(Hidden, &[0]), (Visible, &[0])],
        "3592426e3e9142d8" => &[
            (Hidden, &[70]), (Visible, &[33, 67, 85]), (Opaque, &[33]),
            (Reversed, &[24, 70]), (Raised, &[69]),
        ],
        "aeb93e0888250bd3" => &[(Opaque, &[19]), (Reversed, &[64, 67]), (Raised, &[18, 23, 42])],
        _ => &[],
    }
}

// Append only after the main corpus is complete. Keep its original order
// for aiming, and give each replay a distinct seed for failure reports.
fn scene_inputs(key: &str, scene: Scene, worlds: &mut Vec<World>) -> (Vec<Scene>, Vec<usize>) {
    let primary = worlds.len();
    let mut scenes = vec![scene];
    let mut selections = vec![0; primary];
    for &(variant, indices) in variations(key) {
        let index = scenes.len();
        for &k in indices.iter().filter(|&&k| k < primary) {
            let mut w = worlds[k].clone();
            // A fuzz timeout can shorten the corpus and omit earlier
            // variants. Keep the same replay ID across those runs.
            let base = match variant {
                Variant::Hidden => 40_000,
                Variant::Visible => 40_100,
                Variant::Opaque => 40_200,
                Variant::Reversed => 40_300,
                Variant::Raised => 40_400,
            };
            assert!(k < 100, "scene replay index exceeds its seed range");
            w.seed = base + k as u64;
            worlds.push(w);
            selections.push(index);
        }
        scenes.push(variant.scene());
    }
    (scenes, selections)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowList {
    Tiles(usize),
    Checkerboard,
}

// Add lit tiles whose rays reach both isolated and overlapping
// triangles in the standard scene. Use the same seeds for both
// structure selectors so their scene-dependent words are comparable.
fn shadow_tile_seeds(key: &str, list: ShadowList) -> &'static [u64] {
    match key {
        "0e64f14fae060d04" | "002e93a6cc2aa355" | "96ccb14ef981fd85" | "dbdbf36298727135" =>
            &[1, 2, 3, 4, 8, 12, 15, 18, 20, 26, 29, 32],
        _ if list == ShadowList::Checkerboard => &[1, 2, 3, 4, 5, 6, 7, 8],
        _ => &SEEDS,
    }
}

fn shadow_tile_list(key: &str) -> Option<ShadowList> {
    match key {
        "002e93a6cc2aa355" | "96ccb14ef981fd85" => Some(ShadowList::Tiles(14)),
        "07c93bfb77fecebb" | "0e64f14fae060d04" | "dbdbf36298727135" => Some(ShadowList::Tiles(13)),
        "559d9f0184e15fe3" => Some(ShadowList::Checkerboard),
        _ => None,
    }
}

/// Two 2x2x2 grids above the floor. List 16 uses linear indices,
/// the other lists pack the grid number in the high three bits.
fn irradiance_probes(w: &mut World, linear: bool, distance: f32) -> Option<()> {
    let list = if linear { 16 } else { 0 };
    let entry = if linear { 5 } else { 0 };
    if [entry, 2].into_iter().any(|i| table_view(w, 1, i).map(|v| v.kind) != Some(diff::Kind::Typed(22))) {
        return None;
    }
    let (_, constants) = w.constants.iter_mut().find(|c| c.0 == 2)?;
    *constants.first_mut()? = list;
    patch_word(w, 1, 2, list as usize * 4, !0, 16)?;
    for i in 0..16u32 {
        let index = if linear { i } else { ((i / 8) << 29) | (i % 8) };
        patch_word(w, 1, entry, i as usize * 4, !0, index)?;
    }
    for byte in [1420, 1424] {
        patch_word(w, 0, 20, byte, !0, 2)?;
    }
    for (level, x) in [0.375f32, 3.125].into_iter().enumerate() {
        for (i, value) in [x, 2.0, 0.25, 1.0].into_iter().enumerate() {
            patch_word(w, 0, 20, 1428 + level * 16 + i * 4, !0, value.to_bits())?;
        }
        patch_word(w, 0, 20, 1520 + level * 16, !0, 1f32.to_bits())?;
    }
    for (i, value) in [0f32, 1.0, 0.0].into_iter().enumerate() {
        patch_word(w, 1, 1, 272 + 4 * i, !0, value.to_bits())?;
    }
    patch_word(w, 1, 7, 20, !0, 8)?;
    patch_word(w, 1, 7, 68, !0, distance.to_bits())
}

// The near sphere has radius 0.7 times the scale at byte 1992.
// Outside the near sphere the fallback ray starts at the probe.
// A sphere containing the whole ray suppresses the fallback query.
fn far_irradiance_probes(w: &mut World, linear: bool, distance: f32, scale: f32) -> Option<()> {
    if table_view(w, 1, 3)?.buffer == table_view(w, 1, 4)?.buffer {
        return None;
    }
    irradiance_probes(w, linear, distance)?;
    patch_word(w, 0, 20, 1992, !0, scale.to_bits())
}

/// Reconstruct one tile above the floor with distinct x and z offsets
/// so the downward rays cross the interiors of its triangles.
fn gather_tile(w: &mut World, scale: f32) -> Option<()> {
    let image = w.buffers.get(table_view(w, 1, 3)?.buffer)?.image?;
    let texel = match image.format {
        22 | 20 => 4,
        64 | 62 => 8,
        77 | 75 => 16,
        _ => return None,
    };
    if image.width < 8 || image.height < 8 {
        return None;
    }
    w.groups = [1, 1, 1];
    // Zero both depth sources and the distance along each ray.
    for (slot, entry) in [(0, 86), (0, 94), (1, 4)] {
        let buffer = table_view(w, slot, entry)?.buffer;
        std::sync::Arc::make_mut(&mut w.buffers.get_mut(buffer)?.bytes).fill(0);
    }
    // Two half floats (0.5, 0.0) encode the negative y axis.
    for i in 0..8 {
        for j in 0..8 {
            patch_word(w, 1, 3, (i + j * image.width as usize) * texel, !0, 0x0000_3800)?;
        }
    }
    let mut set = |table, entry, byte, f: f32| patch_word(w, table, entry, byte, !0, f.to_bits());
    for (i, value) in [8.0, 8.0, 0.125, 0.125].into_iter().enumerate() {
        set(1, 8, i * 4, value)?;
        set(1, 2, 68 + i * 4, value)?;
    }
    // Unit depth, then three rows mapping screen coordinates to x, y, z.
    let camera = [1.0, 0.0, 3.0, 0.0, 0.1875, 0.0, 0.0, 2.0, 0.0, 2.0, 0.28125];
    for (i, value) in camera.into_iter().enumerate() {
        set(1, 2, 8 + i * 4, value)?;
    }
    // Use cascade zero throughout the tile. Its scale controls ray length.
    for byte in [1200, 1204, 1208, 1212, 1292] {
        set(0, 28, byte, 0.0)?;
    }
    set(0, 28, 1052, 1.0)?;
    set(1, 8, 160, scale)?;
    patch_word(w, 0, 28, 1032, !0, 1)
}

const DEFAULT_NORMAL: (u32, u32, u32) = (2, 0, 0x800f_fe00);
const PARTICLE_LINE: [(f32, f32, f32); 4] = [
    (-1.25, 2.5, 0.25), (0.375, 2.5, 0.25), (2.125, 2.5, 0.25), (5.5, 2.5, 0.25),
];

/// Sweep four particles downwards across the standard scene. The low
/// four collision bits select the instance masks 0x40 and 0x80.
fn particles(
    w: &mut World,
    flags: u32,
    (format, direct, packed): (u32, u32, u32),
    starts: [(f32, f32, f32); 4],
) -> Option<()> {
    w.groups = [1, 1, 1];
    *w.constants.iter_mut().find(|c| c.0 == 2)?.1.first_mut()? = 0;
    // Emitter zero starts at particle zero. Clear only its settings,
    // four records and the camera origin used for relative positions.
    for (entry, range) in [(5, 8..12), (6, 0..1420), (10, 0..4 * 96), (12, 208..224)] {
        let buffer = table_view(w, 1, entry)?.buffer;
        std::sync::Arc::make_mut(&mut w.buffers.get_mut(buffer)?.bytes)
            .get_mut(range)?
            .fill(0);
    }
    // Use the same normal record for each geometry.
    // All local vertex indices are zero and the packed normal is at 128.
    let raw = w
        .heap
        .iter()
        .position(|v| v.is_some_and(|i| w.views[i].kind == diff::Kind::Raw && !w.views[i].uav))?;
    let b = w.views[w.heap[raw]?].buffer;
    let bytes = std::sync::Arc::make_mut(&mut w.buffers.get_mut(b)?.bytes);
    bytes.get_mut(..256)?.fill(0);
    bytes[128..132].copy_from_slice(&packed.to_le_bytes());
    // The geometry generation must match the global one for the
    // collision response to consume the committed triangle.
    patch_word(w, 0, 55, 1808, !0, 42)?;
    // The mirrored floor contributes geometry 9. Its upward
    // normal is unchanged by the reflection in X.
    for entry in [1, 5, 6, 9] {
        for (j, value) in [0, 0, 42, raw as u32, raw as u32, 0, 0, 0, 0, 128, 4, format, direct]
            .into_iter()
            .enumerate()
        {
            patch_word(w, 0, 36, entry * 116 + 4 * j, !0, value)?;
        }
    }
    for j in 0..12 {
        patch_word(w, 1, 4, 4 * j, !0, if j % 5 == 0 { 1f32.to_bits() } else { 0 })?;
    }
    patch_word(w, 1, 2, 0, !0, 4)?;
    patch_word(w, 1, 6, 896, !0, 1f32.to_bits())?;
    patch_word(w, 1, 6, 900, !0, flags)?;
    for (i, (x, start_y, z)) in starts.into_iter().enumerate() {
        for (entry, stride, y) in [(1, 12, start_y), (10, 96, -3.5)] {
            for (j, f) in [x, y, z].into_iter().enumerate() {
                patch_word(w, 1, entry, stride * i + 4 * j, !0, f.to_bits())?;
            }
        }
        patch_word(w, 1, 10, 96 * i + 48, !0, 1f32.to_bits())?;
        patch_word(w, 1, 10, 96 * i + 40, !0, (-6f32).to_bits())?;
    }
    Some(())
}

// Seed, tile flags, geometry tag and bit 5 of the next geometry word.
fn fallback_tiles(key: &str) -> Option<&'static [(u64, u16, u32, bool)]> {
    match key {
        "b0f711280e298008" | "f607780aa8e502d0" => Some(&[]), // replay light or probe records instead
        "a1b20bc47e3c9597" => Some(&[(1, 6, 0, false), (15, 6, 0, false), (15, 0x2004, 0, false), (15, 0x2004, 3, true)]),
        "e8c962358d862e3f" => Some(&[(10, 6, 3, false), (14, 6, 3, false), (10, 0x2004, 3, false), (10, 6, 3, true)]),
        _ => None,
    }
}

fn fallback_scene() -> Scene {
    let mut scene = alpha_scene(false);
    for instance in &mut scene.instances {
        instance.flags |= shader_verification::scene::CULL_DISABLE;
        for row in &mut instance.transform {
            for x in &mut row[..3] { *x *= 3.0; }
        }
    }
    scene
}

fn fallback_tile(w: &mut World, seed: u64, flags: u16, tag: u32, alpha: bool) -> Option<()> {
    // Table 1, dwords 24 and 8 must hold independent structures.
    if table_view(w, 1, 3)?.buffer == table_view(w, 1, 1)?.buffer {
        return None;
    }
    distant_tiles(w, seed, flags)?;
    w.groups[0] = 2;
    for g in 0..10 {
        patch_word(w, 0, 8, 116 * g, u32::MAX, tag)?;
        patch_word(w, 0, 8, 116 * g + 4, u32::MAX, u32::from(alpha) << 5)?;
    }
    Some(())
}

// (Seed, upper half of the tile word). Exercise both trace bits
// together and the leak-plug path with bit 13 alone.
fn unmasked_tiles(key: &str) -> &'static [(u64, u16)] {
    match key {
        "a1b20bc47e3c9597" => &[
            (1, 6), (2, 6), (4, 6), (5, 6), (8, 6), (9, 6), (11, 6), (14, 6), (15, 6),
            (2, 4), (12, 0x2004), (15, 0x2004),
        ],
        "e8c962358d862e3f" => &[
            (1, 6), (2, 6), (3, 6), (5, 6), (6, 6), (8, 6), (10, 6), (11, 6), (14, 6), (19, 6),
            (1, 4), (1, 0x2000), (5, 0x2000), (10, 0x2000), (13, 0x2000),
            (14, 0x2004),
        ],
        "17829ac71aab4e8d" => &[(1, 6), (2, 6), (5, 6), (8, 6), (10, 6)],
        "afeea48bbb9913ad" => &[(2, 6), (3, 6), (10, 6), (13, 6), (1, 0x2000)],
        _ => &[],
    }
}

// Select one tile at the origin and set its trace flags. Odd viewport dimensions
// keep the temporal gathers away from the reference's rounding boundaries.
fn distant_tiles(w: &mut World, seed: u64, flags: u16) -> Option<()> {
    w.groups = [1, 1, 1];
    patch_word(w, 1, 11, 0, 31, 0)?;
    patch_word(w, 1, 2, 0, u32::MAX, 0)?;
    patch_word(w, 1, 2, 4, u32::MAX, 1)?;
    patch_word(w, 0, 60, 0, u32::MAX, u32::from(flags) << 16)?;
    // Pair the combined leak and trace flags with a partial edge tile.
    let (width, height) = if flags == 0x2004 { (9f32, 11.) } else { (19., 23.) };
    for (i, f) in [width, height, 1. / width, 1. / height].into_iter().enumerate() {
        patch_word(w, 1, 4, 68 + i * 4, u32::MAX, f.to_bits())?;
    }
    // The third column gives the unit light direction along the 4096-unit ray.
    let y = if seed > 4 { 0.8 } else { -0.8 };
    for (i, f) in [0.6f32, y, 0.].into_iter().enumerate() {
        patch_word(w, 1, 12, 8 + i * 16, u32::MAX, f.to_bits())?;
    }
    Some(())
}

// The single-light tile covers all five-bit material tags. The two-light
// viewport keeps the depth lookups off point-sampling boundaries.
fn light_case(
    single: &World, pair: &World, directions: &mut [Option<World>; 6], i: u8,
) -> Option<World> {
    let tag = if i < 32 { i } else { [0, 13, 17, 23][i as usize % 4] };
    let mut w = match i {
        0..32 => single.clone(),
        32..48 => {
            let direction = i as usize % directions.len();
            if directions[direction].is_none() {
                let mut input = pair.clone();
                // Give one light a cone and the other a nonzero segment vector.
                let axis = direction % 3;
                let sign = if direction % 2 == 0 { 1f32 } else { -1. };
                for (offset, f) in [(16 + 4 * axis, sign), (44, 0.25), (52, 2.), (92 + 64 + 4 * axis, sign), (92 + 76, 1.)] {
                    patch_word(&mut input, 1, 0, offset, !0, f.to_bits())?;
                }
                directions[direction] = Some(input);
            }
            directions[direction].clone()?
        }
        _ => pair.clone(),
    };
    if table_view(&w, 1, 2)?.buffer == table_view(&w, 1, 1)?.buffer { return None; }
    material_tile(&mut w, 30, 32, 16, Some(tag))?;
    if i >= 48 {
        // Test the second bounds scan with the first wave empty or partially occupied.
        let n = if i < 50 { 33 } else { 64 };
        patch_word(&mut w, 0, 70, 60, !0, n as u32)?;
        for (entry, stride) in [(0, 92), (3, 32)] {
            let v = table_view(&w, 1, entry)?;
            let bytes = std::sync::Arc::make_mut(&mut w.buffers[v.buffer].bytes);
            let bytes = bytes.get_mut(..n * stride)?;
            bytes.copy_within(stride..2 * stride, (n - 1) * stride);
            bytes[stride..(n - 1) * stride].fill(0);
            if i % 2 == 0 { bytes[..stride].fill(0); }
        }
    }
    Some(w)
}

fn second_light_ray(pair: &World, position: [f32; 3]) -> Option<World> {
    let mut w = pair.clone();
    material_tile(&mut w, 30, 32, 16, Some(23))?;
    for (k, coord) in position.into_iter().enumerate() {
        patch_word(&mut w, 1, 0, k * 4, u32::MAX, coord.to_bits())?;
    }
    Some(w)
}

// Each 92-byte light record has a pair of float4 bounds. Include the tile
// and its full depth interval so the wave can select lights for both traces.
fn distant_lights(w: &mut World, count: u32, width: f32, height: f32, positive: bool) -> Option<()> {
    // Directed cases scan at most 64 light records. Keep the usual
    // 256 records without copying 16 MiB per direction.
    let lights = table_view(w, 1, 0)?.buffer;
    let bytes = &mut w.buffers[lights].bytes;
    if bytes.len() > 92 * 256 {
        *bytes = bytes[..92 * 256].to_vec().into();
    }
    w.groups = [1, 1, 1];
    let mut set = |t, e, i, x| patch_word(w, t, e, i, u32::MAX, x);
    set(0, 70, 60, count)?;
    set(0, 70, 128, 0)?;
    set(0, 70, 132, 10000f32.to_bits())?;
    for (i, f) in [0.01f32, 1., 0., 0.].into_iter().enumerate() {
        set(0, 70, 144 + i * 4, f.to_bits())?;
    }
    for (i, f) in [width, height, 1. / width, 1. / height].into_iter().enumerate() {
        set(1, 4, 68 + i * 4, f.to_bits())?;
    }
    let y = if positive { 4. } else { -4. };
    for (j, sign) in [1f32, -1.].into_iter().enumerate() {
        let base = 92 * j;
        for i in (16..92).step_by(4) {
            set(1, 0, base + i, 0)?;
        }
        for (i, f) in [sign * 3., sign * y, 1., 25.].into_iter().enumerate() {
            set(1, 0, base + i * 4, f.to_bits())?;
        }
        set(1, 0, base + 56, 100f32.to_bits())?;
        set(1, 0, base + 80, 0xffffff)?;
        let bounds = [-1f32, -1., -1., 0., 16., 8., 10000., 0.];
        for (i, f) in bounds.into_iter().enumerate() {
            set(1, 3, 32 * j + i * 4, f.to_bits())?;
        }
    }
    Some(())
}

#[derive(Clone, Copy)]
enum DepthPattern {
    Columns,
    Rows,
    Sparse,
    Tile(u16),
}

fn select_shadow_tile(w: &mut World) -> Option<()> {
    patch_word(w, 1, 14, 0, 31, 0)?;
    patch_word(w, 1, 2, 0, !0, 0)?;
    patch_word(w, 1, 2, 4, !0, 1)
}

// Mix tags in 2×2 or 2×4 blocks. The odd viewport keeps temporal gathers
// off half-texel boundaries. Sparse depth shifts one column each row,
// exercising neighboring samples in both halves of the workgroup.
fn temporal_samples(w: &mut World, tag: Option<u8>, quarter_rate: bool, pattern: DepthPattern) -> Option<()> {
    let shift = if let DepthPattern::Tile(flags) = pattern {
        // select_shadow_tile sets the list. Its extra binding shifts the view and depth.
        patch_word(w, 0, 60, 0, !0, u32::from(flags) << 16)?;
        1
    } else { 0 };
    let block_height = if quarter_rate { 2 } else { 4 };
    w.groups = [1; 3];
    for (offset, value) in [(68, 19f32), (72, 23.), (76, 1. / 19.), (80, 1. / 23.)] {
        patch_word(w, 1, 3 + shift, offset, !0, value.to_bits())?;
    }
    for (table, slot) in [(0, 30), (1, 6 + shift)] {
        let view = table_view(w, table, slot)?;
        let buffer = w.buffers.get_mut(view.buffer)?;
        let image = buffer.image.as_mut()?;
        image.format = 77;
        image.dst_sel = [4, 5, 6, 7];
        image.width = 16;
        image.height = 16;
        image.last_level = 0;
        image.max_mip = 0;
        let mut bytes = vec![0; 16 * 16 * 16];
        for (i, pixel) in bytes.chunks_exact_mut(16).enumerate() {
            if table == 0 {
                let material = tag.unwrap_or(((i % 16 / 2 + 8 * (i / 16 / block_height)) % 32) as u8);
                pixel[12..].copy_from_slice(&(f32::from(material) / 255.0).to_le_bytes());
            } else {
                let depth = match pattern {
                    DepthPattern::Columns if i % 2 == 0 => 0.5f32,
                    DepthPattern::Rows if i / 16 % 2 == 0 => 0.25,
                    DepthPattern::Sparse if i % 3 == 0 => 0.5,
                    // Empty, half-covered and full 2×2 blocks.
                    DepthPattern::Tile(_) if i % 16 % 6 >= 3 => 0.5,
                    _ => continue,
                };
                pixel[..4].copy_from_slice(&depth.to_le_bytes());
            }
        }
        buffer.bytes = bytes.into();
    }
    Some(())
}

// The translated probe shader rounds the hit distance toward zero.
// Accept only a complete pure RTZ replay, with no changed ID, flag or
// other packed field. Never infer a rounding mode from a float tolerance.
fn distance_rounding(reference: &[u8], rtz: &[u8]) -> bool {
    if reference.len() != rtz.len() || reference.len() % 16 != 0 || reference == rtz { return false; }
    reference.chunks_exact(4).zip(rtz.chunks_exact(4)).enumerate().all(|(i, (x, y))| {
        if x == y { return true; }
        let value = u32::from_le_bytes(x.try_into().unwrap());
        i % 12 < 4 && (1..0x7c00).contains(&(value & 0x7fff))
            && u32::from_le_bytes(y.try_into().unwrap()) == value - 1
    })
}

// Far V-buffer and binned probe hits each use three float4s. The
// first packs an ID with a half distance, the middle includes a color
// index and the third carries flags. Compare every copy as bits.
fn packed_hits(w: &World, c: &mut diff::Console, entry: usize) -> Option<usize> {
    let output = table_view(w, 1, entry)?;
    if !output.uav || output.kind != diff::Kind::Typed(77) {
        return None;
    }
    let b = output.buffer;
    c.buffers.get(b)?;
    if c.packed_output.is_some_and(|k| k != b) { return None; }
    c.packed_output = Some(b);
    Some(b)
}

// Entries 16 and 18 store a packed three-component value and the bin
// index through float images. Entry 17 holds an actual float distance.
// Bit 15 of the bin selects one of the two integer counter arrays.
fn far_packed_outputs(w: &World, c: &mut diff::Console) -> Option<()> {
    for entry in [10, 14, 16, 18] {
        let view = table_view(w, 1, entry)?;
        if !view.uav { return None; }
        c.buffers.get(view.buffer)?;
        c.bitwise_buffers.push(view.buffer);
    }
    Some(())
}

fn far_hit_differences(w: &World, c: &diff::Console, changes: &[diff::Mismatch]) -> String {
    let mut detail = hit_differences(w, c, changes);
    let mut outputs = BTreeMap::new();
    for m in changes.iter().filter(|m| Some(m.buffer) != c.packed_output) {
        let (count, mask) = outputs.entry(m.buffer).or_insert((0, 0u32));
        *count += 1;
        *mask |= m.host ^ m.console;
    }
    for (b, (count, mask)) in outputs {
        detail += &format!(" {} words={count} xor={mask:08x}", w.buffers[b].label);
    }
    detail
}

// A hit record repeats each of its three packed words four times.
// OR the changed bits so repeated copies cannot cancel one another.
fn hit_differences(w: &World, c: &diff::Console, changes: &[diff::Mismatch]) -> String {
    let mut masks = [0u32; 3];
    let mut other = 0;
    for m in changes {
        if Some(m.buffer) == c.packed_output {
            masks[m.dword % 12 / 4] |= m.console ^ m.host;
        } else {
            other += 1;
        }
    }
    format!("; hits[{}] xor={:08x},{:08x},{:08x} other={other}", w.seed, masks[0], masks[1], masks[2])
}

// Atomic adds wrap at 32 bits. The initial contents can be arbitrary,
// so subtract modulo 2^32 before interpreting a small hit count delta.
fn gather_differences(w: &World, _: &diff::Console, changes: &[diff::Mismatch]) -> String {
    let mut detail = format!("; gather[{}]", w.seed);
    let mut other = changes.len();
    let mut seen = BTreeSet::new();
    for entry in [9, 11, 12] {
        let Some(view) = table_view(w, 1, entry) else { continue };
        if !seen.insert(view.buffer) { continue; }
        let (mut extra, mut missing) = (0i64, 0i64);
        for m in changes.iter().filter(|m| m.buffer == view.buffer) {
            let delta = i64::from(m.host.wrapping_sub(m.console) as i32);
            extra += delta.max(0);
            missing += (-delta).max(0);
            other -= 1;
        }
        if extra != 0 || missing != 0 {
            detail += &format!(" entry{entry}=+{extra}/-{missing}");
        }
    }
    format!("{detail} other={other}")
}

// The four GatherVBuffer passes use integer atomic adds at byte offsets
// 288, 352 and 384 in table 1. A single missed hit can look like a one-ULP
// float difference when a scene-dependent word starts with random bits.
fn gather_counters(w: &World, c: &mut diff::Console) -> Option<()> {
    for entry in [9, 11, 12] {
        let output = table_view(w, 1, entry)?;
        if !output.uav || output.kind != diff::Kind::Structured(4) {
            return None;
        }
        let b = output.buffer;
        c.buffers.get(b)?;
        c.bitwise_buffers.push(b);
    }
    Some(())
}

fn packed_shadow_words(w: &World, c: &mut diff::Console) -> Option<()> {
    for entry in [11, 12] {
        let output = table_view(w, 1, entry)?;
        if !output.uav || !matches!(output.kind, diff::Kind::Image(_)) {
            return None;
        }
        let b = output.buffer;
        c.buffers.get(b)?;
        c.bitwise_buffers.push(b);
    }
    Some(())
}

fn shadow_caster_tiles(key: &str) -> &'static [(u64, &'static [u8])] {
    match key {
        // Near temporal passes trace both sides of the depth split.
        // Include sparse history and both direct and alpha-tested casters.
        "1250dc0656b3c091" | "ffd9788ba9fec033" | "693d1d787d4a22eb" | "7ec122fc9eedf367" => &[
            (2, &[0, 1, 3, 5, 8, 10, 11, 12, 13, 14]), (3, &[0, 1, 2, 3, 5, 8, 10, 11, 12, 13, 14]),
            (5, &[0, 1, 3, 10, 12]), (12, &[0, 1, 2, 3, 10, 12]), (14, &[0, 1, 2, 10, 14]),
            (19, &[0, 1, 3, 10, 12]), (21, &[0, 1, 3, 8, 10]), (27, &[0, 3, 10, 14]),
        ],
        "a41f0b553a07e79d" => &[
            (2, &[0, 1, 5, 10, 11, 12, 13]), (3, &[0, 1, 3, 8]), (5, &[1]),
            (12, &[0, 1, 2, 3]), (14, &[0, 1, 3, 10, 11]), (19, &[2]), (21, &[0, 2, 10, 12]), (27, &[14]),
        ],
        "534b3645dd344ab2" => &[
            (2, &[0, 1, 5, 7, 9, 10, 11, 12, 13, 14]), (3, &[0, 1, 2, 3, 8]), (5, &[1]),
            (12, &[0, 1, 2, 10, 11, 12]), (14, &[0, 14]), (19, &[0, 10, 12]), (27, &[0, 3, 10]),
        ],
        "813783478ebb80e6" => &[
            (2, &[0, 1, 2, 3, 5, 7, 8]), (3, &[0, 1, 5, 10, 11, 14]), (5, &[0, 1, 3]),
            (14, &[0, 10, 12, 13, 14]), (19, &[3, 10, 11, 14]), (21, &[1, 3, 8, 10]),
        ],
        "221925bf9ed4e06e" => &[
            (2, &[0, 1, 3, 5, 8]), (3, &[0]), (5, &[0, 1]),
            (12, &[0, 1, 2, 3]), (14, &[0, 2]), (19, &[0]),
        ],
        "22f3f0f74693bff9" => &[
            (2, &[0, 1, 3, 5, 8]), (3, &[0, 1, 3, 5, 8]), (5, &[1]),
            (14, &[0]), (19, &[0]), (21, &[1, 3]), (27, &[0]),
        ],
        _ => &[],
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ShadowDepth { Empty, Original, Diagonal, MissingAtRow(u8) }

// (World, caster variant, depth pattern, five-bit tags). Keep the
// original cases intact and vary only the tag within each row.
fn shadow_material_cases(key: &str) -> &'static [(u64, u8, ShadowDepth, &'static [u8])] {
    use ShadowDepth::*;
    match key {
        "813783478ebb80e6" => &[
            (2, 5, Empty, &[29]), (2, 10, Original, &[1, 8, 9, 10, 14, 16, 17, 23, 24]),
            (3, 14, Original, &[3, 7, 11, 12, 20]), (4, 10, Empty, &[26]),
            (11, 4, Empty, &[11]), (11, 4, Original, &[20]), (11, 8, Diagonal, &[25]),
            (11, 9, Diagonal, &[0]), (11, 10, Empty, &[21]), (14, 10, Empty, &[28]),
            (19, 10, Original, &[19]), (21, 12, Original, &[13]), (22, 3, Diagonal, &[5]),
            (22, 9, Diagonal, &[15]), (22, 10, Empty, &[4]), (27, 10, Original, &[22]),
            (47, 7, Diagonal, &[6]), (47, 10, Original, &[18]),
        ],
        "a41f0b553a07e79d" => &[
            (1, 0, Original, &[22]),
            (2, 12, Original, &[3, 4, 8, 9, 10, 11, 12, 13, 14, 16, 17, 24, 28]),
            (7, 8, Diagonal, &[5]), (7, 8, Empty, &[19]), (13, 2, Original, &[0]),
            (13, 8, Diagonal, &[19]), (13, 10, Empty, &[15]), (32, 6, Original, &[19]),
            (32, 11, Original, &[22]), (40, 1, Diagonal, &[1]), (40, 10, Original, &[23]),
            (40, 12, Original, &[5]), (56, 5, Empty, &[27]), (56, 10, Original, &[7]),
            (73, 3, Original, &[19]), (73, 13, Original, &[25]), (74, 6, Original, &[21]),
            (93, 1, Diagonal, &[18]), (93, 11, Empty, &[6]), (105, 10, Empty, &[27]),
            (105, 11, Diagonal, &[20]), (110, 6, Original, &[9]), (111, 1, Original, &[19]),
            (132, 10, Empty, &[26]), (160, 6, Original, &[19]), (181, 10, Empty, &[23]),
        ],
        "1250dc0656b3c091" | "ffd9788ba9fec033" | "534b3645dd344ab2" => &[
            (2, 5, Empty, &[29]),
            (2, 12, Original, &[1, 3, 4, 9, 11, 12, 13, 14, 15, 18, 23, 24, 28]),
            (12, 10, Original, &[19]), (19, 10, Original, &[19]), (27, 10, Original, &[22]),
            (31, 0, Diagonal, &[5]), (31, 0, Empty, &[19]), (37, 10, Empty, &[7]),
            (38, 8, Diagonal, &[24]), (67, 8, Diagonal, &[17]), (68, 0, Diagonal, &[6]),
            (68, 14, Original, &[31]), (150, 0, Original, &[7, 19]), (150, 9, Empty, &[29]),
            (161, 0, Original, &[22]), (215, 0, Empty, &[11]), (215, 0, Original, &[20]),
            (215, 12, Original, &[8]), (238, 12, Empty, &[10]), (283, 0, Original, &[8]),
            (283, 4, Empty, &[27]), (355, 10, Original, &[22]), (454, 2, Original, &[5]),
            (454, 3, Diagonal, &[21]), (454, 4, Original, &[19]), (454, 10, Empty, &[20]),
            (454, 14, Empty, &[16]),
            // Controls for input 60034. Remove one depth sample from
            // the four lanes that run the first traversal together.
            (355, 10, MissingAtRow(0), &[22]), (355, 10, MissingAtRow(1), &[22]),
            (355, 10, MissingAtRow(2), &[22]), (355, 10, MissingAtRow(3), &[22]),
        ],
        _ => &[],
    }
}

#[derive(Clone, Copy)]
enum NearLayout {
    Scaled(f64),
    Layers(f32),
}

fn near_casters(layout: NearLayout, reverse: bool) -> Scene {
    let mut scene = shadow_casters(false);
    if reverse {
        for instance in &mut scene.instances {
            instance.flags ^= FRONT_COUNTERCLOCKWISE;
        }
    }
    match layout {
        NearLayout::Scaled(scale) => moved(scene, [0.; 3], scale),
        NearLayout::Layers(spacing) => {
            // Put parallel surfaces on both sides of the origin so that
            // a short first hit can be followed by another candidate.
            for (i, instance) in scene.instances.iter_mut().enumerate() {
                instance.mesh = 0;
                let y = (i as f32 - 1.75) * spacing;
                instance.transform = [[4., 0., 0., 0.], [0., 1., 0., y], [0., 0., 4., 0.]];
            }
            scene
        }
    }
}

// Seed, tile variant, depth, material tag and geometry flags. Bit 13
// selects the near-hit continuation path (byte 11976 in fb515ca95d694c18).
type NearTile = (u64, u8, ShadowDepth, u8, u32);

// Pair Windows near-hit discrepancies with the same geometry and material
// minus the continuation bit. Each setting has its own console reference.
fn continuation_control(key: &str, seed: u64, mut input: NearTile) -> Option<(u64, NearTile)> {
    match (key, seed) {
        ("ffd9788ba9fec033", 62_024 | 62_025 | 62_046)
        | ("693d1d787d4a22eb", 62_013)
        | ("7ec122fc9eedf367", 62_009) => {}
        _ => return None,
    }
    input.4 &= !(1 << 13);
    Some((seed + 500, input))
}

fn near_tile(w: &mut World, (_, variant, depth, tag, flags): NearTile) -> Option<()> {
    shadow_material_depth(w, variant, depth)?;
    shadow_tag(w, tag)?;
    for geometry in 0..10 {
        patch_word(w, 0, 8, 116 * geometry, !0, flags)?;
    }
    Some(())
}

fn near_cases(key: &str) -> &'static [(NearLayout, bool, &'static [NearTile])] {
    use NearLayout::*;
    use ShadowDepth::*;
    if key == "693d1d787d4a22eb" {
        return &[
            (Scaled(1.0), false, &[
                (2, 9, Diagonal, 6, 0x2000),
                (38, 10, Empty, 15, 0x2000),
                (67, 1, Empty, 14, 0x2003),
                (238, 5, Empty, 20, 0x2000),
            ]),
            (Layers(0.025), false, &[
                (3, 5, Diagonal, 28, 0x2003),
                (21, 14, Empty, 14, 0x2000),
                (31, 1, Original, 30, 0x2000),
                (38, 0, Empty, 14, 0x2003),
                (181, 1, Empty, 19, 0x2000),
            ]),
            (Layers(0.5), true, &[
                (5, 13, Original, 0, 0x2000),
                (27, 10, Diagonal, 18, 0x2000),
                (31, 5, Empty, 22, 0x2003),
                (73, 5, Empty, 19, 0x2000),
                (110, 12, Empty, 10, 0x2003),
                (110, 5, Original, 29, 0x2000),
            ]),
        ];
    }
    if key == "7ec122fc9eedf367" {
        return &[
            (Scaled(1.0), false, &[
                (2, 15, Diagonal, 21, 0x2003),
                (38, 10, Empty, 15, 0x2000),
                (67, 1, Empty, 14, 0x2003),
                (110, 9, Empty, 16, 0x2000),
            ]),
            (Layers(0.025), false, &[
                (3, 5, Diagonal, 28, 0x2003),
                (14, 11, Diagonal, 16, 0x2000),
                (21, 14, Empty, 14, 0x2000),
                (31, 1, Original, 30, 0x2000),
                (38, 0, Empty, 14, 0x2003),
                (38, 13, Empty, 4, 0x2000),
                (181, 1, Empty, 19, 0x2000),
            ]),
            (Layers(0.5), true, &[
                (19, 0, Original, 0, 0x2003),
                (31, 5, Empty, 22, 0x2003),
                (31, 0, Original, 28, 0x2003),
                (110, 5, Original, 29, 0x2000),
                (454, 10, Original, 24, 0x2000),
            ]),
        ];
    }
    if key == "ffd9788ba9fec033" {
        return &[
            (Scaled(1.0), false, &[
                (2, 15, Diagonal, 21, 0x2003),
                (2, 6, Diagonal, 17, 0x2000),
                (2, 9, Diagonal, 6, 0x2000),
                (2, 13, Diagonal, 2, 0x2000),
                (3, 5, Diagonal, 23, 0x2000),
                (3, 7, Diagonal, 5, 0x2000),
                (3, 8, Diagonal, 12, 0x2000),
                (3, 9, Diagonal, 19, 0x2000),
                (3, 11, Diagonal, 1, 0x2000),
                (12, 10, Original, 11, 0x2003),
                (37, 7, Empty, 13, 0x2000),
                (37, 11, Original, 18, 0x2000),
                (38, 10, Empty, 15, 0x2000),
                (67, 1, Empty, 14, 0x2003),
                (67, 15, Empty, 11, 0x2000),
                (74, 6, Original, 21, 0x2003),
                (110, 9, Empty, 16, 0x2000),
                (110, 15, Original, 3, 0x2000),
                (238, 1, Empty, 24, 0x2000),
                (238, 5, Empty, 20, 0x2000),
                (283, 11, Empty, 7, 0x2000),
                (283, 5, Original, 6, 0x2000),
                (283, 9, Original, 2, 0x2000),
                (355, 14, Diagonal, 22, 0x2000),
                (454, 0, Diagonal, 0, 0x2003),
                (454, 5, Original, 21, 0x2000),
            ]),
            (Layers(0.025), false, &[
                (3, 5, Diagonal, 28, 0x2003),
                (14, 11, Diagonal, 16, 0x2000),
                (21, 14, Empty, 14, 0x2000),
                (31, 1, Original, 30, 0x2000),
                (38, 0, Empty, 14, 0x2003),
                (38, 13, Empty, 4, 0x2000),
                (38, 9, Original, 17, 0x2000),
                (181, 1, Empty, 19, 0x2000),
            ]),
            (Layers(0.5), true, &[
                (5, 13, Original, 0, 0x2000),
                (19, 0, Original, 0, 0x2003),
                (19, 13, Original, 22, 0x2000),
                (27, 10, Diagonal, 18, 0x2000),
                (31, 5, Empty, 22, 0x2003),
                (31, 0, Original, 28, 0x2003),
                (31, 11, Diagonal, 13, 0x2000),
                (38, 2, Diagonal, 9, 0x2000),
                (73, 5, Empty, 19, 0x2000),
                (110, 12, Empty, 10, 0x2003),
                (110, 5, Original, 29, 0x2000),
                (454, 10, Original, 24, 0x2000),
            ]),
            (Scaled(0.125), false, &[
                (454, 9, Empty, 8, 0x2000),
                (454, 5, Original, 21, 0x2000),
            ]),
        ];
    }
    if key == "1250dc0656b3c091" {
        return &[
            (Scaled(1.0), false, &[
                (2, 12, Original, 18, 0x2000),
                (3, 1, Diagonal, 27, 0x2000),
                (3, 15, Diagonal, 29, 0x2000),
                (5, 0, Empty, 28, 0x2000),
                (5, 9, Original, 4, 0x2000),
                (12, 0, Empty, 28, 0x3),
                (12, 14, Empty, 30, 0x2003),
                (12, 0, Original, 5, 0x2003),
                (12, 1, Diagonal, 21, 0x2003),
                (19, 8, Diagonal, 1, 0x2003),
                (19, 11, Diagonal, 17, 0x2000),
                (30, 2, Original, 29, 0x2003),
                (30, 12, Original, 30, 0x2000),
                (38, 2, Empty, 28, 0x2003),
                (38, 10, Diagonal, 6, 0x2003),
                (73, 15, Diagonal, 16, 0x2003),
                (74, 1, Empty, 4, 0x2000),
                (78, 1, Original, 1, 0x2000),
                (161, 1, Original, 29, 0x2003),
            ]),
            (Scaled(0.125), false, &[
                (14, 1, Empty, 24, 0x2000),
                (38, 11, Empty, 27, 0x2003),
            ]),
            (Scaled(0.5), false, &[
                (67, 7, Empty, 19, 0x0),
            ]),
            (Layers(0.025), false, &[
                (19, 1, Original, 2, 0x2000),
                (19, 9, Original, 26, 0x2000),
                (21, 0, Empty, 17, 0x2003),
                (27, 1, Diagonal, 19, 0x2000),
                (30, 1, Empty, 13, 0x2003),
                (30, 0, Original, 15, 0x2003),
                (57, 1, Empty, 7, 0x2000),
                (67, 13, Empty, 29, 0x2000),
            ]),
            (Layers(0.12), true, &[
                (38, 0, Empty, 14, 0x2003),
                (38, 0, Original, 23, 0x2003),
                (38, 12, Diagonal, 20, 0x2003),
                (454, 0, Empty, 14, 0x2003),
                (454, 13, Empty, 4, 0x2000),
            ]),
            (Layers(0.5), true, &[
                (2, 1, Original, 10, 0x2003),
                (2, 1, Diagonal, 14, 0x2000),
                (14, 0, Original, 31, 0x2003),
                (19, 1, Empty, 25, 0x2000),
                (19, 9, Empty, 17, 0x2000),
                (19, 12, Empty, 6, 0x2000),
                (19, 0, Original, 27, 0x2000),
                (21, 15, Empty, 21, 0x2000),
                (30, 12, Original, 30, 0x2000),
                (78, 5, Original, 29, 0x2000),
                (161, 10, Diagonal, 5, 0x2003),
                (355, 11, Diagonal, 1, 0x2000),
                (454, 13, Empty, 4, 0x2000),
                (454, 13, Diagonal, 22, 0x2000),
            ]),
            (Layers(2.0), false, &[
                (2, 1, Diagonal, 14, 0x2000),
                (19, 5, Empty, 21, 0x2000),
                (68, 10, Empty, 21, 0x2000),
                (355, 12, Original, 31, 0x2000),
                (454, 12, Original, 6, 0x2000),
            ]),
        ];
    }
    if key != "fb515ca95d694c18" {
        return &[];
    }
    &[
        (Scaled(1.0), false, &[
            (2, 3, Diagonal, 1, 0x3),
            (2, 4, Diagonal, 8, 0x3),
            (2, 1, Empty, 28, 0x0),
            (2, 5, Empty, 24, 0x0),
            (2, 9, Empty, 20, 0x0),
            (2, 14, Empty, 23, 0x0),
            (2, 4, Diagonal, 3, 0x0),
            (2, 5, Diagonal, 10, 0x0),
            (2, 7, Diagonal, 24, 0x0),
            (3, 6, Empty, 12, 0x0),
            (3, 10, Original, 17, 0x0),
            (8, 14, Original, 19, 0x3),
            (19, 11, Original, 13, 0x3),
            (19, 14, Original, 29, 0x0),
            (21, 5, Original, 29, 0x3),
            (27, 2, Original, 22, 0x3),
            (31, 0, Empty, 19, 0x3),
            (31, 1, Original, 30, 0x0),
            (47, 2, Empty, 17, 0x2003),
            (47, 15, Empty, 7, 0x0),
            (47, 13, Original, 2, 0x2000),
            (47, 15, Original, 16, 0x2000),
            (47, 11, Diagonal, 29, 0x0),
            (68, 13, Diagonal, 28, 0x0),
            (74, 0, Empty, 2, 0x3),
            (74, 12, Original, 26, 0x0),
            (110, 12, Original, 14, 0x0),
            (283, 10, Empty, 5, 0x2003),
            (355, 10, Original, 22, 0x3),
            (454, 6, Empty, 19, 0x0),
        ]),
        (Scaled(0.125), false, &[
            (283, 5, Diagonal, 15, 0x2000),
        ]),
        (Scaled(0.125), true, &[
            (12, 9, Original, 31, 0x2000),
            (73, 1, Empty, 28, 0x2003),
        ]),
        (Scaled(0.5), false, &[
            (3, 9, Empty, 1, 0x2000),
            (68, 13, Original, 19, 0x2000),
        ]),
        (Scaled(2.0), false, &[
            (12, 6, Original, 10, 0x2000),
            (161, 0, Original, 22, 0x2003),
        ]),
        (Scaled(2.0), true, &[
            (161, 13, Original, 12, 0x2000),
        ]),
        (Layers(0.025), false, &[
            (38, 5, Original, 26, 0x2003),
            (38, 15, Diagonal, 4, 0x2000),
            (68, 10, Empty, 21, 0x2000),
        ]),
        (Layers(0.025), true, &[
            (2, 0, Original, 3, 0x2003),
            (2, 10, Original, 9, 0x2003),
            (2, 12, Diagonal, 0, 0x2003),
            (2, 3, Diagonal, 28, 0x2000),
            (73, 9, Diagonal, 6, 0x2003),
            (283, 1, Empty, 6, 0x2003),
        ]),
        (Layers(0.12), false, &[
            (12, 10, Original, 11, 0x2003),
            (12, 10, Diagonal, 20, 0x2003),
        ]),
        (Layers(0.5), true, &[
            (283, 1, Empty, 6, 0x2003),
            (283, 0, Original, 8, 0x2003),
            (283, 13, Original, 30, 0x2000),
        ]),
        (Layers(2.0), false, &[
            (68, 5, Original, 27, 0x2000),
            (161, 2, Empty, 22, 0x2000),
            (161, 0, Diagonal, 26, 0x2000),
            (161, 8, Diagonal, 18, 0x2000),
        ]),
    ]
}

const FAR_RETRACE: [(u64, u8, ShadowDepth); 7] = [
    (283, 9, ShadowDepth::Original), (283, 5, ShadowDepth::Empty),
    (67, 1, ShadowDepth::Original), (37, 1, ShadowDepth::Empty),
    (283, 5, ShadowDepth::Original), (5, 1, ShadowDepth::Original),
    (161, 1, ShadowDepth::Empty),
];

fn far_retrace(w: &mut World, variant: u8, depth: ShadowDepth) -> Option<()> {
    shadow_material_depth(w, variant, depth)?;
    for geometry in 0..10 {
        patch_word(w, 0, 8, 116 * geometry, !0, 0)?;
    }
    Some(())
}

fn shadow_material_depth(w: &mut World, variant: u8, pattern: ShadowDepth) -> Option<()> {
    shadow_caster_tile(w, variant)?;
    match pattern {
        ShadowDepth::Empty => {
            let depth = table_view(w, 0, 45)?.buffer;
            std::sync::Arc::make_mut(&mut w.buffers[depth].bytes).fill(0);
        }
        ShadowDepth::Diagonal => {
            let history = table_view(w, 1, 7)?.buffer;
            let data = std::sync::Arc::make_mut(&mut w.buffers[history].bytes);
            for (i, p) in data.chunks_exact_mut(16).enumerate() {
                let depth = if (i / 16 + i % 16 * 2) % 5 < 2 { 0f32 } else { 0.5 };
                p[..4].copy_from_slice(&depth.to_le_bytes());
            }
            // Enable depth recovery and the neighbor check on both trace paths.
            let flags = 128 | 512 | (u32::from(variant & 1) << 3);
            patch_word(w, 0, 60, 0, !0, flags << 16)?;
        }
        ShadowDepth::MissingAtRow(row) => {
            patch_word(w, 0, 45, 16 * (4 + 16 * usize::from(row)), !0, 0)?;
        }
        ShadowDepth::Original => {}
    }
    Some(())
}

fn shadow_tag(w: &mut World, tag: u8) -> Option<()> {
    let material = table_view(w, 0, 30)?.buffer;
    let data = std::sync::Arc::make_mut(&mut w.buffers[material].bytes);
    for p in data.chunks_exact_mut(16) {
        p[12..].copy_from_slice(&(f32::from(tag) / 255.).to_le_bytes());
    }
    Some(())
}

fn shadow_casters(tiled_far: bool) -> Scene {
    let mut scene = alpha_scene(false);
    if tiled_far {
        scene = moved(scene, [0.; 3], 8.);
    }
    for instance in &mut scene.instances {
        instance.flags |= shader_verification::scene::CULL_DISABLE;
    }
    scene
}

fn shadow_light_samples(bracket: bool) -> impl Iterator<Item = (u64, f32)> {
    let x = 0.6f32;
    [(0, x), (1_000, x.next_down()), (2_000, x.next_up())]
        .into_iter()
        .take(if bracket { 3 } else { 1 })
}

// A point source at infinity removes cone jitter. Keep the third
// direction component zero to test rays parallel to the XY plane.
fn shadow_direction(w: &mut World, x: f32) -> Option<()> {
    for byte in [184, 188, 200, 204] {
        patch_word(w, 0, 70, byte, !0, 1f32.to_bits())?;
    }
    for (axis, value) in [x, -0.8, 0.].into_iter().enumerate() {
        patch_word(w, 1, 15, 8 + axis * 16, !0, value.to_bits())?;
    }
    Some(())
}

fn shadow_caster_tile(w: &mut World, variant: u8) -> Option<()> {
    // Cross material and trace flags with stencil and depth agreement.
    let (tag, flags) = [(0, 128), (19, 128), (29, 136), (2, 8)][usize::from(variant & 3)];
    let stencil = [0u32, 1, 64, 1].get(usize::from(variant >> 2))?;
    // Bit 9 enables additional neighbor checks. Sparse history reaches
    // those checks with both missing and matching depth in a quad.
    let flags = if variant >= 10 { flags | 512 } else { flags };
    temporal_samples(w, Some(tag), false, DepthPattern::Tile(flags))?;
    if variant >= 12 {
        let history = table_view(w, 1, 7)?;
        let data = std::sync::Arc::make_mut(&mut w.buffers.get_mut(history.buffer)?.bytes);
        for (i, pixel) in data.chunks_exact_mut(16).enumerate() {
            let depth = if i % 3 == 0 { 0.5f32 } else { 0. };
            pixel[..4].copy_from_slice(&depth.to_le_bytes());
        }
    }
    for entry in [25, 45] {
        let view = table_view(w, 0, entry)?;
        let buffer = w.buffers.get_mut(view.buffer)?;
        let image = buffer.image.as_mut()?;
        image.width = 16;
        image.height = 16;
        image.last_level = 0;
        image.max_mip = 0;
        image.format = if entry == 25 { 75 } else { 77 };
        image.dst_sel = [4, 5, 6, 7];
        let mut bytes = vec![0; 16 * 16 * 16];
        for (i, pixel) in bytes.chunks_exact_mut(16).enumerate() {
            if entry == 25 {
                pixel[4..8].copy_from_slice(&stencil.to_le_bytes());
            } else if variant < 8 || i % 2 == 0 {
                pixel[..4].copy_from_slice(&0.5f32.to_le_bytes());
            }
        }
        buffer.bytes = bytes.into();
    }
    // All ten scene records either accept directly or test the alpha texture.
    for g in 0..10 {
        patch_word(w, 0, 8, 116 * g, !0, 3)?;
        patch_word(w, 0, 8, 116 * g + 4, !0, u32::from(variant & 1) << 5)?;
    }
    Some(())
}

fn shadow_atlas(w: &mut World, allocated: bool) -> Option<()> {
    shadow_tiles(w, ShadowList::Checkerboard)?;
    let base = if allocated { 256 } else { 0 };
    patch_word(w, 1, 7, 0, u32::MAX, base)?;
    patch_word(w, 1, 7, 8, u32::MAX, base + 1)?;
    patch_word(w, 0, 27, 84, 511, 0)?;
    patch_word(w, 1, 2, 0, u32::MAX, 0)?;
    patch_word(w, 1, 2, 4, u32::MAX, 0)
}

// Uniform tag seed, tile list and material inputs for two-light dispatches.
fn light_cases(key: &str) -> Option<(u64, usize, &'static [(u64, GeometryMaterial)])> {
    use GeometryMaterial::*;
    match key {
        "07c93bfb77fecebb" => Some((1, 13, &[
            (12, Snorm), (12, Float), (15, Snorm), (15, Float), (18, Snorm),
            (41, Original), (41, Snorm), (41, Indexed), (41, Float),
        ])),
        "dbdbf36298727135" => Some((3, 13, &[
            (3, Original), (3, Snorm), (3, Indexed), (3, Float), (4, Snorm), (4, Float),
            (8, Snorm), (12, Float), (18, Snorm), (18, Float), (20, Snorm), (20, Indexed),
            (29, Original), (41, Snorm), (41, Float),
        ])),
        "002e93a6cc2aa355" => Some((1, 14, &[
            (2, Snorm), (2, Float), (3, Original), (8, Snorm), (8, Float), (13, Original),
            (20, Original), (21, Float), (26, Original), (41, Snorm), (41, Indexed),
        ])),
        "0e64f14fae060d04" => Some((1, 13, &[
            (1, Original), (1, Snorm), (1, Indexed), (1, Float), (20, Original),
            (22, Snorm), (22, Float), (23, Snorm), (23, Indexed), (24, Float),
            (25, Indexed), (32, Float),
        ])),
        "96ccb14ef981fd85" => Some((1, 14, &[
            (1, Snorm), (1, Indexed), (1, Float), (2, Original), (2, Snorm), (2, Float),
            (3, Original), (8, Snorm), (8, Indexed), (12, Original), (16, Float),
            (20, Original), (26, Original), (27, Indexed), (29, Float), (41, Float),
        ])),
        _ => None,
    }
}

// The directed lists address lights 0 and 1 and at most ten geometry
// records. The companion lookup tables only need the first page for these
// tiles. Bound the fixtures before cloning them for each material.
fn light_buffers(w: &mut World) -> Option<()> {
    for (table, entry) in [(0, 10), (0, 20), (0, 27), (1, 4), (1, 5)] {
        let b = table_view(w, table, entry)?.buffer;
        let bytes = &mut w.buffers.get_mut(b)?.bytes;
        if bytes.len() > 4096 {
            *bytes = bytes[..4096].to_vec().into();
        }
    }
    Some(())
}

fn light_atlas(w: &mut World) -> Option<()> {
    patch_word(w, 0, 27, 84, 511, 0)?;
    patch_word(w, 1, 2, 0, !0, 0)?;
    patch_word(w, 1, 2, 4, !0, 0)
}

fn light_material(w: &mut World, mat: GeometryMaterial, palette: bool) -> Option<()> {
    geometry_material(w, 20, mat, if palette { 1 << 18 } else { 0 })?;
    let threshold = if mat == GeometryMaterial::Original { 0 } else { 0.1f32.to_bits() };
    for i in 1..=10 {
        patch_word(w, 0, 20, 116 * i + 84, !0, threshold)?;
    }
    Some(())
}

// In units of 8x8 tiles a quarter-rate group covers 2x1 and an
// eighth-rate group covers 2x2. Separate adjacent groups and lights.
fn light_pitch(key: &str) -> [u32; 2] {
    match key {
        "0e64f14fae060d04" => [2, 1],
        "96ccb14ef981fd85" => [2, 2],
        _ => [1, 1],
    }
}

fn light_grid(w: &mut World, entry: usize, [x, y]: [u32; 2]) -> Option<()> {
    patch_word(w, 1, entry, 4, !0, x)?;
    patch_word(w, 1, 6, 68, !0, ((16 * x) as f32).to_bits())?;
    patch_word(w, 1, 6, 72, !0, ((8 * y) as f32).to_bits())
}

fn mixed_lights(w: &mut World, entry: usize, pitch: [u32; 2], slot: u32, heap_first: bool) -> Option<()> {
    light_atlas(w)?;
    light_grid(w, entry, pitch)?;
    let b = table_view(w, 0, 27)?.buffer;
    let bytes = std::sync::Arc::make_mut(&mut w.buffers.get_mut(b)?.bytes);
    bytes.get_mut(..1024)?.copy_within(..512, 512);
    patch_word(w, 0, 27, 96, 0xffffff, if heap_first { slot } else { 0 })?;
    patch_word(w, 0, 27, 512 + 96, 0xffffff, if heap_first { 0 } else { slot })?;
    // Each light traces the same two tiles into its own atlas row.
    patch_word(w, 0, 27, 512 + 84, 511, 1)?;
    patch_word(w, 1, 2, 8, !0, 0)?;
    patch_word(w, 1, 2, 12, !0, 8 * pitch[1])?;
    patch_word(w, 1, entry, 8, !0, 1 << 22)?;
    patch_word(w, 1, entry, 12, !0, (1 << 22) | pitch[0])?;
    w.groups = [4, 1, 1];
    Some(())
}

fn shadow_material(w: &mut World, tag: Option<u8>) -> Option<()> {
    material_tile(w, 73, 16, 8, tag)
}

fn material_tile(w: &mut World, entry: usize, width: u32, height: u32, tag: Option<u8>) -> Option<()> {
    let view = table_view(w, 0, entry)?;
    let buffer = w.buffers.get_mut(view.buffer)?;
    let image = buffer.image.as_mut()?;
    image.format = 77;
    image.dst_sel = [4, 5, 6, 7];
    image.width = width;
    image.height = height;
    image.last_level = 0;
    image.max_mip = 0;
    let mut bytes = vec![0; (width * height) as usize * 16];
    for (i, pixel) in bytes.chunks_exact_mut(16).enumerate() {
        // The mixed tile spans all 32 tags in each 8x8 group.
        let material = tag.unwrap_or(((i % 8) + 8 * (i / width as usize % 4)) as u8);
        pixel[12..].copy_from_slice(&(f32::from(material) / 255.0).to_le_bytes());
    }
    buffer.bytes = bytes.into();
    Some(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GeometryMaterial {
    Original,
    Alpha,
    Snorm,
    Indexed,
    Float,
}

#[derive(Clone, Copy)]
enum VBufferScene { Standard, TwoSided, AlphaId, Reversed, AlphaLayers }

impl VBufferScene {
    fn scene(self) -> Scene {
        match self {
            Self::Standard => Scene::standard(),
            Self::TwoSided => shadow_casters(false),
            Self::Reversed => alpha_scene(true),
            Self::AlphaId | Self::AlphaLayers => {
                let mut scene = if matches!(self, Self::AlphaLayers) {
                    near_casters(NearLayout::Layers(0.025), true)
                } else {
                    shadow_casters(false)
                };
                // Site 1 checks bit 23 of the instance ID before sampling alpha.
                for instance in &mut scene.instances {
                    instance.id |= 1 << 23;
                }
                scene
            }
        }
    }
}

// Seed, trace mode, high bits of the packed normal, material and geometry flags.
type VBufferTile = (u64, u32, u32, GeometryMaterial, u32);

// The two shader-binning variants without ray binning read the same
// tile directly. The ray-binned variants add a coordinate list.
fn vbuffer_binned(key: &str) -> bool {
    !matches!(key, "0fa0a1fcb90a8d21" | "381ef16494cc782d")
}

fn vbuffer_cases(key: &str) -> Vec<(VBufferScene, &'static [VBufferTile])> {
    use GeometryMaterial::*;
    use VBufferScene::*;
    if !matches!(key, "381ef16494cc782d" | "0fa0a1fcb90a8d21" | "08e50a381bf0a55d" | "41d9434155880e8a"
        | "6d7fe7745ab9c6d8" | "8e5d070d8d4793ea") {
        return Vec::new();
    }
    let mut cases: Vec<(VBufferScene, &'static [VBufferTile])> = vec![
        (Standard, &[
            (1, 0, 0x80000000, Original, 0x0),
            (1, 2, 0x80000000, Original, 0x200),
            (1, 2, 0x80000000, Original, 0x800),
            (1, 2, 0x80000000, Original, 0x1000),
            (1, 2, 0x80000000, Original, 0x4000),
            (1, 2, 0x80000000, Original, 0x20000),
            (2, 0, 0x80000000, Original, 0x0),
            (3, 0, 0x80000000, Original, 0x200),
            (3, 0, 0x80000000, Original, 0x800),
            (3, 2, 0x80000000, Original, 0x200),
            (3, 2, 0x80000000, Original, 0x800),
            (3, 2, 0x80000000, Original, 0x1000),
            (3, 2, 0x80000000, Original, 0x4000),
            (27, 0, 0x80000000, Original, 0x4000),
            (1, 0, 0x88000000, Alpha, 0x4000),
            (1, 2, 0x88000000, Alpha, 0x0),
            (1, 0, 0x88000000, Snorm, 0x0),
            (2, 0, 0x88000000, Snorm, 0x0),
            (2, 2, 0x88000000, Snorm, 0x0),
            (1, 0, 0x90000000, Indexed, 0x0),
            (1, 0, 0x90000000, Indexed, 0x1000),
            (1, 0, 0x90000000, Indexed, 0x20000),
            (2, 0, 0x90000000, Indexed, 0x4000),
        ]),
        (TwoSided, &[
            (1, 0, 0x80000000, Original, 0x200),
            (1, 0, 0x80000000, Original, 0x800),
            (1, 0, 0x80000000, Original, 0x4000),
            (1, 0, 0x80000000, Original, 0x20000),
            (1, 2, 0x80000000, Original, 0x800),
            (1, 2, 0x80000000, Original, 0x4000),
            (1, 2, 0x80000000, Original, 0x20000),
            (3, 0, 0x80000000, Original, 0x200),
            (3, 2, 0x80000000, Original, 0x4000),
            (1, 0, 0x88000000, Float, 0x0),
            (1, 0, 0x98000000, Float, 0x0),
            (2, 0, 0x88000000, Float, 0x0),
        ]),
        (AlphaId, &[
            (1, 2, 0x88000000, Snorm, 0x0),
            (2, 2, 0x88000000, Snorm, 0x0),
            (1, 2, 0x88000000, Float, 0x0),
            (2, 2, 0x88000000, Float, 0x0),
            (2, 2, 0x98000000, Float, 0x0),
            (5, 2, 0x88000000, Float, 0x0),
        ]),
        (Reversed, &[
            (1, 0, 0x80000000, Original, 0x0),
        ]),
    ];
    if key == "381ef16494cc782d" {
        cases.push((AlphaId, &[
            (4, 2, 0x88000000, Indexed, 0x4000),
            (7, 0, 0x98000000, Indexed, 0x0),
        ]));
        cases.push((AlphaLayers, &[
            (1, 0, 0x98000000, Indexed, 0x200),
            (1, 2, 0x98000000, Indexed, 0x200),
            (2, 0, 0x98000000, Indexed, 0x200),
            (2, 0, 0x98000000, Indexed, 0x800),
            (2, 2, 0x98000000, Indexed, 0x200),
            (2, 2, 0x98000000, Indexed, 0x800),
            (2, 2, 0x98000000, Indexed, 0x1000),
            (2, 2, 0x98000000, Indexed, 0x20000),
        ]));
    }
    cases
}

fn geometry_material(w: &mut World, entry: usize, material: GeometryMaterial, flags: u32) -> Option<()> {
    use GeometryMaterial::*;
    // Instance contributions start at one. Reserve two 116-byte records
    // for each of the five instances, including single-geometry meshes.
    for i in 1..=10 {
        patch_word(w, 0, entry, 116 * i, !0, flags)?;
    }
    if matches!(material, Original | Alpha) {
        return Some(());
    }
    let find = |kind: fn(diff::Kind) -> bool| {
        w.heap.iter().position(|v| v.is_some_and(|i| !w.views[i].uav && kind(w.views[i].kind)))
    };
    let raw = find(|k| matches!(k, diff::Kind::Raw))?;
    let texture = find(|k| matches!(k, diff::Kind::Image(_)))?;
    let indexed = material == Indexed;
    let (indices, vertices) = if indexed {
        let mut typed = w.heap.iter().enumerate().filter_map(|(i, v)| {
            v.is_some_and(|j| matches!(w.views[j].kind, diff::Kind::Typed(_))).then_some(i)
        });
        (typed.next()?, typed.next()?)
    } else {
        (raw, 0)
    };
    let stream = w.views[w.heap[indices]?].buffer;
    let mut bytes = vec![0; 4096];
    // UV format 2 selects float2 instead of normalized shorts.
    if material == Float {
        bytes[12] = 2;
    }
    w.buffers[stream].bytes = bytes.into();
    for i in 1..=10 {
        let (mut index, mut uv, mut image) = (indices, raw, texture);
        if material == Float && i > 1 {
            // Give each geometry separate descriptors for the same data.
            // Reusing a view index would leave only the last host slot bound.
            let mut alias = |slot: usize| -> Option<usize> {
                let view = w.views[w.heap[slot]?];
                w.heap.push(Some(w.views.len()));
                w.views.push(view);
                Some(w.heap.len() - 1)
            };
            index = alias(raw)?;
            uv = index;
            image = alias(texture)?;
        }
        let mut set = |offset: usize, value: u32| patch_word(w, 0, entry, 116 * i + offset, !0, value);
        set(4, if indexed { 0 } else { 8 })?;
        set(12, index as u32)?;
        set(16, uv as u32)?;
        set(20, vertices as u32)?;
        set(52, image as u32)?;
        if indexed {
            // Packed 16-bit indices, base vertex zero and two words per vertex.
            set(24, 1 << 31)?;
            set(28, 0)?;
            set(32, 2)?;
        }
    }
    Some(())
}

// One bit per pixel in row order. Compare both halves with uniform
// controls, then change just pixel 8 or 9 of the high-depth tile.
// Those two rays change different sets of neighboring hit flags.
fn far_depth_cases() -> impl Iterator<Item = (u32, u32)> {
    [0, 2].into_iter()
        .flat_map(|mode| [0, 0x0f0f0f0f, 0xf0f0f0f0, u32::MAX].map(|mask| (mode, mask)))
        .chain([(0, !(1 << 8)), (0, !(1 << 9))])
}

// A row stride of eight gives each lane a separate three-float4 hit
// record. The original ray basis has length 0.568, so depths 0.25 and
// 0.75 straddle the distance threshold even after the origin offset.
fn far_depth_tile(w: &mut World, mode: u32, mask: u32) -> Option<()> {
    vbuffer_tile(w, false, (1, mode, 0x80000000, GeometryMaterial::Original, 0))?;
    far_hit_layout(w, mode)?;
    // Bit 15 in the per-pixel bin selects table 1 entry 10. The
    // mixed-depth trace can emit 0xbfff, which counts at index 0x3fff.
    // Start both sets of counters at zero to track the entire tile.
    for entry in [10, 14] {
        let b = table_view(w, 1, entry)?.buffer;
        w.buffers.get_mut(b)?.bytes = vec![0; 0x8000 * 4].into();
    }
    patch_word(w, 0, 25, 1992, !0, 0.28f32.to_bits())?;
    for i in 0..32 {
        if mask & (1 << i) != 0 {
            patch_word(w, 1, 9, 16 * i, !0, 0.75f32.to_bits())?;
        }
    }
    Some(())
}

fn far_hit_layout(w: &mut World, mode: u32) -> Option<()> {
    for (i, x) in [8f32, 4., 0.125, 0.25].into_iter().enumerate() {
        patch_word(w, 0, 129, 16 * mode as usize + 4 * i, !0, x.to_bits())?;
    }
    let b = table_view(w, 1, 15)?.buffer;
    let bytes = std::sync::Arc::make_mut(&mut w.buffers.get_mut(b)?.bytes);
    if bytes.len() < 32 * 48 { bytes.resize(32 * 48, 0); }
    Some(())
}

fn vbuffer_tile(w: &mut World, binned: bool, (_, mode, high, material, flags): VBufferTile) -> Option<()> {
    w.groups = [1; 3];
    *w.constants.iter_mut().find(|t| t.0 == 2)?.1.first_mut()? = mode;
    if binned {
        // The count occupies five bits. Leave the last lane inactive.
        patch_word(w, 1, 2, 0, !0, 31 << 27)?;
        for i in 0..31 {
            patch_word(w, 1, 3, 4 * i, !0, (i as u32 % 8) | ((i as u32 / 8) << 16))?;
        }
    } else {
        patch_word(w, 1, 1, 0, !0, 0)?;
    }
    let shift = usize::from(binned);
    let [x, y, z] = if material == GeometryMaterial::Original {
        [0.23, 0.41, 0.32]
    } else {
        [0.54, 0.26, 3.83]
    };
    for (i, value) in [0f32, 0., x, 0., 0., y, 0., 0., z].into_iter().enumerate() {
        patch_word(w, 1, 5 + shift, 16 + i * 4, !0, value.to_bits())?;
    }
    geometry_material(w, 18, material, flags)?;
    if material != GeometryMaterial::Original {
        patch_word(w, 0, 129, 616, !0, 7)?;
    }
    for i in 1..=3 {
        patch_word(w, 0, 129, 704 + 4 * i, !0, 0x3c000404)?;
    }
    for (entry, depth) in [(9, true), (19, false)] {
        let index = table_view(w, 1, entry + shift)?.buffer;
        let buffer = w.buffers.get_mut(index)?;
        let image = buffer.image.as_mut()?;
        image.width = 8;
        image.height = 4;
        image.last_level = 0;
        image.max_mip = 0;
        image.format = if depth { 77 } else { 75 };
        image.dst_sel = [4, 5, 6, 7];
        let mut bytes = vec![0; 32 * 16];
        // A grid of octahedral normals with two 12-bit components.
        for (i, pixel) in bytes.chunks_exact_mut(16).enumerate() {
            let x = 256 + 512 * (i as u32 % 8);
            let y = 512 + 1024 * (i as u32 / 8);
            let word = if depth { 0.25f32.to_bits() } else { high | x | (y << 12) };
            pixel[..4].copy_from_slice(&word.to_le_bytes());
        }
        buffer.bytes = bytes.into();
    }
    Some(())
}

fn alpha_scene(reversed: bool) -> Scene {
    let mut scene = Variant::Visible.scene();
    for instance in &mut scene.instances {
        instance.flags = FORCE_NON_OPAQUE | if reversed { FRONT_COUNTERCLOCKWISE } else { 0 };
    }
    scene
}

fn alpha_materials(w: &mut World, flags: u32) -> Option<()> {
    // Two raw mesh streams, alternating per 116-byte geometry record.
    let mut raw = w.heap.iter().enumerate().filter_map(|(i, view)| {
        let v = w.views.get((*view)?)?;
        (!v.uav && matches!(v.kind, diff::Kind::Raw)).then_some(i as u32)
    });
    let slots = [raw.next()?, raw.next()?];
    // The standard scene uses contribution + geometry indices through 9.
    for g in 0..10 {
        patch_word(w, 0, 13, 116 * g, u32::MAX, flags)?;
        if flags == 1 << 16 {
            for offset in [12, 16] {
                patch_word(w, 0, 13, 116 * g + offset, u32::MAX, slots[g % 2])?;
            }
        }
    }
    Some(())
}

fn table_view(w: &World, table: u8, entry: usize) -> Option<diff::View> {
    let view = (*w.tables.iter().find(|t| t.slot == table)?.entries.get(entry)?)?;
    w.views.get(view).copied()
}

// Scene layout, reverse winding, input seed, probe tag and optional
// alpha material. Close surfaces exercise the shared near/far split.
const SHARED_PROBE_SCENES: &[(NearLayout, bool, u64, u32, Option<u32>)] = &[
    (NearLayout::Layers(0.025), true, 1, 2, None),
    (NearLayout::Layers(0.025), false, 1, 0, Some(65536)),
    (NearLayout::Layers(0.025), true, 3, 2, None),
    (NearLayout::Layers(0.025), false, 3, 0, None),
    (NearLayout::Scaled(0.125), true, 3, 2, None),
    (NearLayout::Scaled(0.125), false, 3, 0, None),
    (NearLayout::Scaled(0.125), true, 5, 2, None),
    (NearLayout::Scaled(1.), true, 5, 2, None),
];

// The two lists use separate probes. Low 16 bits select the probe,
// high 16 bits select one of its 128 rays. Sample the last eight rays
// as well, since those take a different origin bias for odd tags.
fn screen_probe_rays(w: &mut World, tag: u32, material: Option<u32>) -> Option<()> {
    // Each probe has 128 rays. Entry 11 stores three float4s per ray,
    // including rays 112..127 in the alpha cases of the second probe.
    let hits = table_view(w, 1, 11)?.buffer;
    let bytes = &mut w.buffers.get_mut(hits)?.bytes;
    let required = 2 * 128 * 3 * 16;
    // A zero field must be distinguishable from a missing store.
    if bytes.len() < required { std::sync::Arc::make_mut(bytes).resize(required, 0xa5); }
    let alpha = material.is_some();
    w.groups = [2, 1, 1];
    let mut set = |t, e, offset, bits| patch_word(w, t, e, offset, u32::MAX, bits);
    for group in 0..2usize {
        set(1, 2, 4 * group, (16 << 27) | (group as u32 * 16))?;
        set(1, 7, group * 12, tag << 26)?;
        set(1, 7, group * 12 + 4, (1.0f32 + group as f32 * 0.0625).to_bits())?;
        set(1, 7, group * 12 + 8, 3 << 24)?;
        for lane in 0..16usize {
            let ray = lane + if alpha { 112 } else { 0 };
            let index = group * 128 + ray;
            set(1, 0, 4 * (group * 16 + lane), ((ray as u32) << 16) | group as u32)?;
            // A broad 4x4 direction grid or a narrow cone aimed at
            // the standard scene's non-opaque triangles in instance 3.
            let (x0, dx, y0, dy) = if alpha { (3383, 413, 3431, 512) } else { (613, 1843, 927, 2011) };
            let x = x0 + lane as u32 % 4 * dx;
            let y = y0 + lane as u32 / 4 * dy;
            set(0, 7, index * 4, x | (y << 13))?;
            set(1, 4, index * 4, 0.125f32.to_bits())?;
        }
    }
    let [x, y, z] = if alpha { [0.54, 0.26, 3.83] } else { [0.23, 0.41, 0.32] };
    for (j, value) in [0f32, 0., x, 0., 0., y, 0., 0., z].into_iter().enumerate() {
        set(1, 5, 16 + j * 4, value.to_bits())?;
    }
    for (offset, f) in [(100, 0f32), (160, 8.), (164, 12.), (272, 0.03), (276, 0.05)] {
        set(1, 14, offset, f.to_bits())?;
    }
    if let Some(bits) = material {
        for index in 1..=10 { set(0, 19, index * 116, bits)?; }
    }
    Some(())
}

// screen_probe_rays fills two consecutive lists of 16 rays. Only
// change the group descriptors, leaving the ray indices in place.
fn separate_probe_rays(w: &mut World) -> Option<()> {
    w.groups = [32, 1, 1];
    for ray in 0..32 {
        patch_word(w, 1, 2, 4 * ray, !0, (1 << 27) | ray as u32)?;
    }
    Some(())
}

fn screen_probe_cases(mut base: World, worlds: &mut Vec<World>) -> Option<()> {
    // Share the 16 MiB view buffer across all lists at each distance.
    // Trace both sides of the near/far split for each candidate flag.
    for (start, threshold) in [(0, 0.1f32), (16, 8.)] {
        patch_word(&mut base, 0, 28, 1992, u32::MAX, threshold.to_bits())?;
        if start == 0 {
            for tag in 0..16 {
                let mut w = base.clone();
                screen_probe_rays(&mut w, tag, None)?;
                w.seed = 48_000 + u64::from(tag);
                worlds.push(w);
            }
        }
        for (i, bits) in [0, 512, 2048, 4096, 16384, 32768, 65536, 131072].into_iter().enumerate() {
            for tag in [0, 2] {
                let mut w = base.clone();
                screen_probe_rays(&mut w, tag, Some(bits))?;
                w.seed = 48_016 + start + 2 * i as u64 + u64::from(tag / 2);
                worlds.push(w);
            }
        }
    }
    // Both a single 6³ grid and two 4³ levels fit the 256 records per
    // output. Trace one ray at a time to avoid racing neighborhood writes.
    for (levels, side) in [(1, 6), (2, 4)] {
        let mut set = |offset, bits| patch_word(&mut base, 0, 28, offset, u32::MAX, bits);
        for offset in [1032, 1036, 1420, 1424] { set(offset, side)?; }
        for offset in [1836, 1840] { set(offset, levels)?; }
        set(1992, 0.18f32.to_bits())?;
        for level in 0..levels as usize {
            let scale = if level + 1 == levels as usize { 0.18f32 } else { 1.1 };
            for offset in [1200, 1588] {
                let start = offset + level * 16;
                for axis in 0..3 { set(start + axis * 4, 0)?; }
                set(start + 12, scale.to_bits())?;
                set(start + 92, scale.to_bits())?;
            }
        }
        for lane in 0..16 {
            let mut w = base.clone();
            screen_probe_rays(&mut w, 2 * (lane & 1), None)?;
            w.groups = [1; 3];
            patch_word(&mut w, 1, 2, 0, u32::MAX, (1 << 27) | lane)?;
            patch_word(&mut w, 1, 14, 116, u32::MAX, 0.25f32.to_bits())?;
            w.seed = 49_000 + u64::from((levels - 1) * 16 + lane);
            worlds.push(w);
        }
    }
    Some(())
}


fn patch_word(w: &mut World, table: u8, entry: usize, byte: usize, clear: u32, bits: u32) -> Option<()> {
    let buffer = table_view(w, table, entry)?.buffer;
    let bytes = std::sync::Arc::make_mut(&mut w.buffers.get_mut(buffer)?.bytes);
    let dst = bytes.get_mut(byte..byte + 4)?;
    let old = u32::from_le_bytes(dst[..].try_into().ok()?);
    dst.copy_from_slice(&((old & !clear) | bits).to_le_bytes());
    Some(())
}

/// Exercise both halves of each console wave and the last partial group in
/// CS_WriteRasterClassificationResults. The input starts at element 2 * count.
/// Give each class a separate range and each group a separate slice, so
/// incorrect offsets cannot hide behind stores that race for the same word.
fn raster_lists(w: &mut World, count: u32) -> Option<()> {
    let words = table_view(w, 0, 60)?;
    if words.kind != diff::Kind::Typed(77) || !(1..=2048).contains(&count) {
        return None;
    }
    let width = 64;
    w.groups = [count.div_ceil(1024), 1, 1];
    patch_word(w, 1, 0, 68, !0, (16.0 * width as f32).to_bits())?;
    patch_word(w, 1, 0, 72, !0, (16.0 * count.div_ceil(width) as f32).to_bits())?;
    for (i, value) in [0, count, width].into_iter().enumerate() {
        patch_word(w, 1, 3, i * 4, !0, value)?;
    }
    for c in 0..25 {
        patch_word(w, 1, 1, c * 8, !0, (3 + c as u32) * count)?;
        for group in 0..w.groups[0] as usize {
            patch_word(w, 1, 2, group * 100 + c * 4, !0, group as u32 * 1024)?;
        }
    }
    let bytes = std::sync::Arc::make_mut(&mut w.buffers.get_mut(words.buffer)?.bytes);
    bytes.resize(28 * count as usize * 16, 0);
    for tile in 0..count {
        // The flags choose the primary and optional secondary class.
        let flags = 0x4001 | (tile.wrapping_mul(0x9e37_79b9) >> 18);
        let at = (2 * count + tile) as usize * 16;
        bytes[at..at + 4].copy_from_slice(&flags.to_le_bytes());
    }
    Some(())
}

/// Mixed and Shared take a count and a starting pixel index per group.
/// Select disjoint pixels along row zero, with the normal tag both passes
/// test. Keep each pixel's two 12-bit normal components and the ray inputs.
fn shadow_pixels(w: &mut World) -> Option<()> {
    let stride = |entry| match table_view(w, 1, entry)?.kind {
        diff::Kind::Typed(f) => Some(diff::format_bytes(f) as usize),
        _ => None,
    };
    let (groups, pixels) = (stride(2)?, stride(3)?);
    let image = w.buffers.get(table_view(w, 1, 6)?.buffer)?.image?;
    if image.width < 4 {
        return None;
    }
    let texel = match image.format {
        22 | 20 => 4,
        64 | 62 => 8,
        77 | 75 => 16,
        _ => return None,
    };
    patch_word(w, 1, 2, 0, u32::MAX, 2 << 27)?;
    patch_word(w, 1, 2, groups, u32::MAX, (2 << 27) | 2)?;
    for x in 0..4 {
        patch_word(w, 1, 3, x * pixels, u32::MAX, x as u32)?;
        patch_word(w, 1, 6, x * texel, 0xff00_0000, 0x8800_0000)?;
    }
    Some(())
}

/// Two adjacent tiles of light zero (x in bits 0..10, y 11..21, light 22..30).
/// Leave the light's geometry, material, textures and ray parameters random.
fn shadow_tiles(w: &mut World, list: ShadowList) -> Option<()> {
    let mut set = |table, entry, byte, clear, bits| patch_word(w, table, entry, byte, clear, bits);
    let dimensions = match list {
        ShadowList::Tiles(entry) => {
            set(0, 178, 136, 1, 0)?; // enable the pass
            set(1, entry, 0, u32::MAX, 0)?;
            set(1, entry, 4, u32::MAX, 1)?;
            set(0, 27, 108, 0, 1 << 21)?;
            6
        }
        ShadowList::Checkerboard => {
            // Table 1 at +224 has pairs of allocation index and tile.
            // Indices from 256 take the allocated path.
            for (i, value) in [256, 0, 257, 1].into_iter().enumerate() {
                set(1, 7, i * 4, u32::MAX, value)?;
            }
            4
        }
    };
    set(1, dimensions, 68, u32::MAX, 16f32.to_bits())?;
    set(1, dimensions, 72, u32::MAX, 8f32.to_bits())?;
    set(0, 27, 24, 0, 1 << 28)
}

/// A loop that exhausted the reference budget may never finish on the card.
fn step_budget(runs: &Referenced) -> Option<String> {
    let (w, _) = runs.iter().find(|(_, r)| r.as_ref().is_err_and(|e| e.contains("step budget")))?;
    Some(format!(
        "seed {}: the reference ran a loop to its step budget, so the card does not run it",
        w.seed
    ))
}

// The parent starts the host timer on the first report and renews it
// only after a dispatch has completed, including readback. A stalled
// dispatch still gets the same timeout even on a long scene replay.
fn host_progress() {
    println!("@host");
    let _ = std::io::stdout().flush();
}

/// The verdict of `shader` on device `host` in the worlds of `runs`, with the host
/// structures selected for each input. A dropped reference never reaches the device.
fn on_device(
    host: &shaders::emit::host::Host,
    shader: &shaders::emit::HostShader,
    early: Option<diff::host::Pipeline>,
    scenes: &[Scene],
    selections: &[usize],
    split: &BTreeMap<usize, SplitView>,
    scene_slot: impl Fn(u64) -> Option<u32>,
    runs: &Referenced,
    tolerance: diff::Tolerance,
    stats: &mut diff::AgreementStats,
) -> Result<Verdict, String> {
    let structures = scenes.iter().map(|s| host::build(&host.device, s)).collect::<Result<Vec<_>, _>>()?;
    let mut extra = BTreeMap::new();
    for (&index, view) in split {
        extra.insert((index, view.slot), host::build(&host.device, &view.scene)?);
    }
    let pipeline = match early {
        Some(pipeline) => pipeline,
        None => diff::host::pipeline(host, shader, None)?,
    };
    // judge_runs skips failed references, so a dispatch counter would
    // select the wrong structure after a drop.
    let mut selected = std::collections::BTreeMap::new();
    for ((w, _), &index) in runs.iter().zip(selections) {
        if selected.insert(w.seed, index).is_some_and(|old| old != index) {
            return Err(format!("ambiguous scene for seed {}", w.seed));
        }
    }
    let run = |w: &World| {
        let bind = |slot, kind, at| {
            let index = selected[&w.seed];
            let structure = extra.get(&(index, slot)).or_else(|| structures.get(index));
            structure.is_some_and(|s| s.bind(&host.device, slot, kind, at))
        };
        let dispatch = || {
            let output = diff::host::run_shared(host, shader, &pipeline, w, scene_slot(w.seed), &bind)?;
            host_progress();
            Ok::<_, String>(output)
        };
        let first = dispatch()?;

        if scenes.is_empty() {
            return Ok(vec![first]);
        }
        let second = dispatch()?;
        Ok(vec![first, second])
    };
    Ok(diff::judge_shared(runs, run, |_| Default::default(), tolerance, None, stats))
}

/// The distinct rays the reference tested against the nodes of a top level (the
/// structures at `tops` of each world of `runs`).
fn traced(
    scene: &Scene,
    runs: &[(World, Result<diff::Console, String>)],
    tops: impl Fn(&World) -> Vec<u64>,
) -> Vec<Ray> {
    let top = tree::build(scene, 0, None).top as u64;
    let mut out = Vec::new();
    for (w, c) in runs.iter().filter_map(|(w, r)| Some((w, r.as_ref().ok()?))) {
        let tops = tops(w);
        let of_tops = c
            .rays
            .iter()
            .filter(|(node, _)| tops.iter().any(|t| (*t..t + top).contains(node)));
        out.extend(of_tops.map(|r| r.1));
    }
    distinct(out)
}

/// `rays` but those that repeat one before them.
fn distinct(rays: Vec<Ray>) -> Vec<Ray> {
    let mut seen = BTreeSet::new();
    let key = |r: &Ray| [[r.extent; 3], r.origin, r.direction].map(|f| f.map(f32::to_bits));
    rays.into_iter().filter(|r| seen.insert(key(r))).collect()
}

fn checked_words(words: &[(usize, usize)], raced: &[(usize, usize)], unstreamed: &[(usize, usize)]) -> usize {
    words.iter().filter(|d| raced.binary_search(d).is_err() && !unstreamed.contains(d)).count()
}

/// The dwords (buffer, dword) of `a`'s results that differ from `b`'s, but in buffers `skip`.
fn differing(a: &diff::Console, b: &diff::Console, skip: &[usize]) -> Vec<(usize, usize)> {
    let mut words = Vec::new();
    for (k, (a, b)) in a.buffers.iter().zip(&b.buffers).enumerate() {
        if skip.contains(&k) || a == b {
            continue;
        }
        let pairs = a.chunks(4).zip(b.chunks(4));
        words.extend(pairs.enumerate().filter_map(|(i, (x, y))| (x != y).then_some((k, i))));
    }
    words
}

/// `scene` scaled by `scale` and moved by `by`.
fn moved(mut scene: Scene, by: [f64; 3], scale: f64) -> Scene {
    for i in &mut scene.instances {
        for (k, row) in i.transform.iter_mut().enumerate() {
            *row = row.map(|x| (f64::from(x) * scale) as f32);
            row[3] += by[k] as f32;
        }
    }
    scene
}

/// When results do not depend on the standard scene, try that scene
/// scaled (by 1, and to the ray's length) and moved so that one of 32 of `rays` that
/// reach 1/16 or more starts at a point inside an instance, or passes there or through
/// the middle of the instance's first triangle halfway along it (or 4 along); of those,
/// the twelve that most of `rays` meet are tried.
fn aimed(rays: &[Ray], depend: impl Fn(&Scene) -> bool) -> Option<Scene> {
    let standard = Scene::standard();
    let finite = |r: &&Ray| {
        let floats = [[r.extent; 3], r.origin, r.direction];
        floats.as_flattened().iter().all(|f| f.is_finite())
    };
    let rays: Vec<&Ray> = rays.iter().filter(finite).collect();
    let met = |scene: &Scene| rays.iter().filter(|r| !hits(scene, r).is_empty()).count();
    let mut aims = Vec::new();
    for r in rays.iter().filter(|r| r.extent >= 1.0 / 16.0).take(32) {
        let size = r
            .direction
            .map(f64::from)
            .iter()
            .map(|d| d * d)
            .sum::<f64>()
            .sqrt();
        let length = f64::from(r.extent.min(1e4)) * size;
        let at = |part: f32| -> [f64; 3] {
            std::array::from_fn(|k| {
                f64::from(r.origin[k]) + f64::from(r.direction[k] * r.extent.min(8.0) * part)
            })
        };
        for scale in [1.0, (length / 8.0).clamp(1.0 / 64.0, 64.0)] {
            for i in &standard.instances {
                let [a, b, c] = standard.meshes[i.mesh][0].triangles[0].map(|v| v.map(f64::from));
                let middle = i.to_world(std::array::from_fn(|k| (a[k] + b[k] + c[k]) / 3.0));
                let inside = i.to_world([0.25, 0.125, 0.375]);
                for (m, part) in [(inside, 0.0), (inside, 0.5), (middle, 0.5)] {
                    let by = std::array::from_fn(|k| at(part)[k] - m[k] * scale);
                    let scene = moved(Scene::standard(), by, scale);
                    aims.push((met(&scene), scene));
                }
            }
        }
    }
    aims.sort_by_key(|a| std::cmp::Reverse(a.0));
    aims.into_iter()
        .take(12)
        .map(|a| a.1)
        .find(|s| depend(s))
}

/// What of `scene` `ray` meets within its extent.
fn hits(scene: &Scene, ray: &Ray) -> Vec<Hit> {
    let [o, d] = [ray.origin, ray.direction].map(|v| v.map(f64::from));
    let mut hits = scene.trace(o, d);
    hits.retain(|h| h.t <= f64::from(ray.extent));
    hits
}

/// Whether the console's node test takes `ray` off its scale: a direction past 2^126 on an
/// axis, whose reciprocal (the program's own) is flushed to 0, so that the test meets every
/// triangle the origin lies over along that axis, at a distance of 0. No host does, and no
/// play makes such a ray: either answer is right.
fn off_scale(ray: &Ray) -> bool {
    (0..3).any(|a| ray.direction[a].is_finite() && ray.direction[a] != 0.0 && ray.inverse[a] == 0.0)
}

/// Of `rays` (by brute force: no mask, flag or culling), how many meet the scene, miss it,
/// or are NaN or off scale ([`off_scale`]); of those that meet it, how many meet two
/// triangles or more, a non-opaque one, a back face; the instances met; and how many pass
/// near an edge or meet two triangles at about one distance, where either answer is right.
fn scene_rays<'a>(cases: impl IntoIterator<Item = (&'a Scene, Vec<Ray>)>) -> String {
    let (mut n, mut met) = ([0; 8], 0);
    let mut count = 0;
    for (scene, rays) in cases {
        count = count.max(scene.instances.len());
        for ray in &rays {
            let floats = [[ray.extent; 3], ray.origin, ray.direction];
            if floats.as_flattened().iter().any(|f| f.is_nan()) || off_scale(ray) {
                n[2] += 1;
                continue;
            }
            let hits = hits(scene, ray);
            let flags = |h: &Hit| scene.instances[h.instance].flags;
            let opaque = |h: &Hit| {
                let i = &scene.instances[h.instance];
                flags(h) & FORCE_OPAQUE != 0
                    || scene.meshes[i.mesh][h.geometry].opaque && flags(h) & FORCE_NON_OPAQUE == 0
            };
            let back = |h: &Hit| h.clockwise == (flags(h) & FRONT_COUNTERCLOCKWISE != 0);
            n[usize::from(hits.is_empty())] += 1;
            n[3] += usize::from(hits.len() > 1);
            n[4] += usize::from(hits.iter().any(|h| !opaque(h)));
            n[5] += usize::from(hits.iter().any(back));
            n[6] += usize::from(hits.iter().any(|h| h.inside < NEAR));
            let mut t: Vec<f64> = hits.iter().map(|h| h.t).collect();
            t.sort_by(f64::total_cmp);
            n[7] += usize::from(t.windows(2).any(|p| p[1] - p[0] <= NEAR * p[1].max(1.0)));
            hits.iter().for_each(|h| met |= 1 << h.instance);
        }
    }
    let instances: String = (0..count)
        .map(|i| {
            if met >> i & 1 == 1 {
                char::from(b'0' + i as u8)
            } else {
                '-'
            }
        })
        .collect();
    let [hit, miss, nan, two, alpha, back, edge, tie] = n;
    format!("{hit}/{miss}/{nan} {two} {alpha} {back} {instances} {edge}/{tie}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::SceneMatch::{Ordered, Reordered};

    #[test]
    fn reference_failures_keep_the_replay_ids() {
        assert_eq!(reference_failures(&vec![]), "");
        let mut runs = Referenced::new();
        for (seed, why) in [(43002, "edge"), (1025, "budget"), (43003, "edge")] {
            let mut w = temporal_world();
            w.seed = seed;
            runs.push((w, Err(why.to_owned())));
        }
        assert_eq!(reference_failures(&runs),
            "; reference failed for seeds 1025 (budget); reference failed for seeds 43002, 43003 (edge)");
    }

    #[test]
    fn shadow_tables_share_only_identical_bytes() {
        use std::sync::Arc;
        let mut w = temporal_world();
        for (i, b) in w.buffers.iter_mut().take(3).enumerate() {
            b.bytes = vec![u8::from(i == 2); 4096].into();
        }
        let mut runs = vec![(w.clone(), Err("dropped".into()))];
        share_shadow_buffers(&mut runs);
        assert_eq!(runs[0].0, w);
        let buffers = &mut runs[0].0.buffers;
        assert!(Arc::ptr_eq(&buffers[0].bytes, &buffers[1].bytes));
        assert!(!Arc::ptr_eq(&buffers[0].bytes, &buffers[2].bytes));
        Arc::make_mut(&mut buffers[0].bytes)[0] = 3;
        assert_eq!(buffers[1].bytes[0], 0);
    }

    #[test]
    fn fallback_tiles_need_distinct_structures_and_patch_each_record() {
        let mut w = World {
            seed: 1, groups: [2; 3], tables: vec![], views: vec![], buffers: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        for (slot, entries) in [(0, &[8, 60][..]), (1, &[1, 2, 3, 4, 11, 12][..])] {
            let mut table = diff::Table { slot, address: 0, entries: vec![None; 61] };
            for &entry in entries {
                table.entries[entry] = Some(w.views.len());
                w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: false });
                w.buffers.push(diff::Buffer {
                    address: 0, bytes: vec![0; 1160].into(), label: String::new(),
                    image: None,
                });
            }
            w.tables.push(table);
        }
        for key in ["a1b20bc47e3c9597", "e8c962358d862e3f"] {
            for &(seed, flags, tag, alpha) in fallback_tiles(key).unwrap() {
                fallback_tile(&mut w, seed, flags, tag, alpha).unwrap();
                assert_eq!(w.groups, [2, 1, 1]);
                let material = table_view(&w, 0, 8).unwrap();
                for record in w.buffers[material.buffer].bytes.chunks_exact(116) {
                    assert_eq!(record[..4], tag.to_le_bytes());
                    assert_eq!(record[4..8], (u32::from(alpha) << 5).to_le_bytes());
                }
            }
        }
        w.tables[1].entries[3] = w.tables[1].entries[1];
        assert!(fallback_tile(&mut w, 1, 6, 0, false).is_none());
    }

    fn temporal_world() -> World {
        let mut w = World {
            seed: 1, groups: [2; 3], tables: vec![], views: vec![], buffers: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        for (slot, entries) in [(0, &[8, 25, 30, 45, 60, 70][..]), (1, &[3, 6, 2, 4, 7, 14, 15][..])] {
            let mut table = diff::Table { slot, address: 0, entries: vec![None; 71] };
            for &entry in entries {
                table.entries[entry] = Some(w.views.len());
                w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: false });
                w.buffers.push(diff::Buffer {
                    address: 0, bytes: vec![0; 1160].into(), label: String::new(),
                    image: matches!(entry, 25 | 30 | 45 | 6 | 7).then(Default::default),
                });
            }
            w.tables.push(table);
        }
        w
    }

    #[test]
    fn binned_probes_keep_lists_disjoint_and_share_each_grid() {
        let mut base = temporal_world();
        for (slot, entry) in [(0, 7), (0, 19), (0, 28), (1, 0), (1, 5), (1, 11)] {
            base.tables[slot].entries[entry] = Some(base.views.len());
            base.views.push(diff::View { buffer: base.buffers.len(), kind: diff::Kind::Raw, uav: false });
            base.buffers.push(diff::Buffer {
                address: 0, bytes: vec![0; 2044].into(), label: String::new(), image: None,
            });
        }
        for &(_, _, _, tag, material) in SHARED_PROBE_SCENES {
            let mut w = base.clone();
            screen_probe_rays(&mut w, tag, material).unwrap();
            let read = |t, e, at: usize| {
                let data = &w.buffers[table_view(&w, t, e).unwrap().buffer].bytes;
                u32::from_le_bytes(data[at..at + 4].try_into().unwrap())
            };
            for group in 0..2 {
                assert_eq!(read(1, 7, 12 * group), tag << 26);
                assert_eq!(read(1, 0, 64 * group) >> 16, if material.is_some() { 112 } else { 0 });
            }
            if let Some(flags) = material {
                for g in 1..=10 { assert_eq!(read(0, 19, g * 116), flags); }
            }
        }
        let mut worlds = Vec::new();
        screen_probe_cases(base, &mut worlds).unwrap();
        let mut single = worlds[0].clone();
        separate_probe_rays(&mut single).unwrap();
        assert_eq!(single.groups, [32, 1, 1]);
        let list = table_view(&single, 1, 0).unwrap().buffer;
        assert_eq!(single.buffers[list].bytes, worlds[0].buffers[list].bytes);
        let groups = table_view(&single, 1, 2).unwrap().buffer;
        for ray in 0..32 {
            let word = &single.buffers[groups].bytes[4 * ray..4 * ray + 4];
            assert_eq!(u32::from_le_bytes(word.try_into().unwrap()), (1 << 27) | ray as u32);
        }
        assert_eq!(worlds.len(), 80);
        let bytes = |i: usize, t, e| &worlds[i].buffers[table_view(&worlds[i], t, e).unwrap().buffer].bytes;
        let word = |i, t, e, b: usize| u32::from_le_bytes(bytes(i, t, e)[b..b + 4].try_into().unwrap());
        for (i, w) in worlds.iter().enumerate() {
            let first = if i < 32 { 0 } else if i < 48 { 32 } else if i < 64 { 48 } else { 64 };
            assert!(std::sync::Arc::ptr_eq(bytes(i, 0, 28), bytes(first, 0, 28)));
            assert_eq!(word(i, 0, 28, 1992), (if i < 32 { 0.1f32 } else if i < 48 { 8. } else { 0.18 }).to_bits());
            if i < 48 {
                assert_eq!(w.seed, 48_000 + i as u64);
                assert_eq!(w.groups, [2, 1, 1]);
                assert_eq!(word(i, 1, 2, 0), 16 << 27);
                assert_eq!(word(i, 1, 2, 4), (16 << 27) | 16);
                let last = if i < 16 { 15 } else { 127 };
                assert_eq!(word(i, 1, 0, 31 * 4), (last << 16) | 1);
                assert_ne!(word(i, 0, 7, (128 + last as usize) * 4), 0);
                let end = (128 + last as usize + 1) * 3 * 16;
                assert!(bytes(i, 1, 11).len() >= end);
            } else {
                assert_eq!(w.seed, 49_000 + (i - 48) as u64);
                assert_eq!(w.groups, [1; 3]);
                assert_eq!(word(i, 1, 2, 0), (1 << 27) | (i % 16) as u32);
                assert_eq!(word(i, 0, 28, 1420), if i < 64 { 6 } else { 4 });
            }
        }
    }


    #[test]
    fn distant_light_tags_and_bounds_cross_wave_boundaries() {
        let mut w = temporal_world();
        for (slot, entry) in [(0, 70), (1, 0), (1, 1)] {
            let table = &mut w.tables[slot];
            if table.entries.len() <= entry { table.entries.resize(entry + 1, None); }
            table.entries[entry] = Some(w.views.len());
            w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: false });
            w.buffers.push(diff::Buffer {
                address: 0, bytes: vec![0; 92 * 64].into(), label: String::new(), image: None,
            });
        }
        let bounds = table_view(&w, 1, 3).unwrap().buffer;
        w.buffers[bounds].bytes = vec![0; 32 * 64].into();
        let mut single = w.clone();
        let mut pair = w;
        let lights = table_view(&pair, 1, 0).unwrap().buffer;
        pair.buffers[lights].bytes = vec![0; 92 * 512].into();
        distant_lights(&mut single, 1, 16., 8., true).unwrap();
        distant_lights(&mut pair, 2, 19., 23., true).unwrap();
        assert_eq!(single.buffers[lights].bytes.len(), 92 * 64);
        assert_eq!(pair.buffers[lights].bytes.len(), 92 * 256);
        let mut directions = Default::default();
        for i in 0..52 {
            let w = light_case(&single, &pair, &mut directions, i).unwrap();
            assert_eq!(w.groups, [1; 3]);
            if i < 48 {
                let base = if i < 32 { &single } else { directions[i as usize % 6].as_ref().unwrap() };
                let lights = table_view(&w, 1, 0).unwrap().buffer;
                assert!(std::sync::Arc::ptr_eq(&w.buffers[lights].bytes, &base.buffers[lights].bytes));
            }
            let word = |slot, entry, offset: usize| {
                let b = &w.buffers[table_view(&w, slot, entry).unwrap().buffer];
                u32::from_le_bytes(b.bytes[offset..offset+4].try_into().unwrap())
            };
            let count = word(0, 70, 60) as usize;
            assert_eq!(count, match i { 0..32 => 1, 32..48 => 2, 48..50 => 33, _ => 64 });
            if i < 32 {
                assert_eq!((255. * f32::from_bits(word(0, 30, 32 * 16 * 16 - 4))) as u8, i);
            }
            if count > 2 {
                assert_eq!(word(1, 3, 0) == 0, i % 2 == 0);
                assert_eq!(word(1, 3, (count - 1) * 32), (-1f32).to_bits());
                assert_eq!(word(1, 0, (count - 1) * 92), (-3f32).to_bits());
                assert!(w.buffers[bounds].bytes[32..(count-1)*32].iter().all(|&v| v == 0));
            }
        }
        assert!(directions.iter().all(Option::is_some));
        let pos = [-0.2f32, -12., 2.];
        let aimed = second_light_ray(&pair, pos).unwrap();
        let lights = table_view(&pair, 1, 0).unwrap().buffer;
        let original = &pair.buffers[lights].bytes;
        let changed = &aimed.buffers[lights].bytes;
        assert_eq!(&changed[..12], pos.map(f32::to_le_bytes).as_flattened());
        assert_eq!(&changed[12..], &original[12..]);
        assert_eq!(&original[..4], &3f32.to_le_bytes());
        assert!(std::sync::Arc::ptr_eq(&aimed.buffers[bounds].bytes, &pair.buffers[bounds].bytes));
        single.tables[1].entries[2] = single.tables[1].entries[1];
        assert!(light_case(&single, &pair, &mut directions, 0).is_none());
    }

    #[test]
    fn far_vbuffer_preserves_packed_nan_payloads_and_small_fields() {
        check_packed_hits(15);
    }

    #[test]
    fn only_the_low_distance_field_may_change_in_a_probe_rounding_replay() {
        let words = |a: u32, b: u32, c: u32| [a, b, c].into_iter()
            .flat_map(|word| word.to_le_bytes().repeat(4)).collect::<Vec<_>>();
        let reference = words(0xf87e4198, 1, 2);
        assert!(distance_rounding(&reference, &words(0xf87e4197, 1, 2)));
        for other in [
            words(0xf87e4196, 1, 2), words(0xf87ec197, 1, 2),
            words(0xf07e4197, 1, 2), words(0xf87e4197, 0, 2), words(0xf87e4197, 1, 1),
        ] {
            assert!(!distance_rounding(&reference, &other));
        }
        assert!(!distance_rounding(&words(0x7c00, 1, 2), &words(0x7bff, 1, 2)));
    }

    #[test]
    fn probe_hits_preserve_packed_nan_payloads_and_small_fields() {
        check_packed_hits(11);
    }

    fn check_packed_hits(entry: usize) {
        let mut w = temporal_world();
        let mut c = diff::Console::from(w.buffers.iter().map(|b| b.bytes.as_ref().clone()).collect::<Vec<_>>());
        let view = w.tables[1].entries[15].take().unwrap();
        w.tables[1].entries[entry] = Some(view);
        assert!(packed_hits(&w, &mut c, entry).is_none());
        w.views[view].uav = true;
        w.views[view].kind = diff::Kind::Typed(77);
        let b = w.views[view].buffer;
        let mut gpu = c.buffers.iter().map(|b| b.as_ref().clone()).collect::<Vec<_>>();
        for (word, bits) in [(168, 0x7fc00001u32), (173, 1), (179, 256)] {
            let at = word * 4;
            std::sync::Arc::make_mut(&mut c.buffers[b])[at..at + 4].copy_from_slice(&bits.to_le_bytes());
            gpu[b][at..at + 4].copy_from_slice(&(bits + 1).to_le_bytes());
        }
        let judge = |w, c| diff::judge_runs(&vec![(w, Ok(c))], |_| Ok(vec![gpu.clone()]), |_| Default::default(), Default::default());
        // Ordinary comparison loses the NaN payload difference.
        let loose = judge(w.clone(), c.clone());
        assert!(matches!(loose, Verdict::Differs { total: 2, .. }), "{loose:?}");
        packed_hits(&w, &mut c, entry).unwrap();
        let mut stats = diff::AgreementStats::default();
        stats.describe_mismatches = Some(hit_differences);
        let verdict = diff::judge_runs_with_stats(&vec![(w, Ok(c))], |_| Ok(vec![gpu.clone()]),
            |_| Default::default(), Default::default(), &mut stats);
        assert!(matches!(verdict, Verdict::Differs { total: 3, .. }), "{verdict:?}");
        assert!(stats.detail().contains("xor=00000003,00000003,00000001 other=0"), "{}", stats.detail());
    }

    #[test]
    fn far_bins_count_single_bit_counter_and_image_changes() {
        let mut w = temporal_world();
        let mut gpu = w.buffers.iter().map(|b| b.bytes.as_ref().clone()).collect::<Vec<_>>();
        for (entry, from) in [(10, 2), (14, 14), (16, 7), (18, 6)] {
            let view = w.tables[1].entries[from].take().unwrap();
            w.tables[1].entries[entry] = Some(view);
            w.views[view].uav = true;
            let b = w.views[view].buffer;
            w.buffers[b].label = format!("entry {entry}");
            gpu[b][..4].copy_from_slice(&1u32.to_le_bytes());
        }
        let mut c = diff::Console::from(w.buffers.iter().map(|b| b.bytes.as_ref().clone()).collect::<Vec<_>>());
        far_packed_outputs(&w, &mut c).unwrap();
        assert_eq!(c.bitwise_buffers.len(), 4);
        assert!(c.sums.is_empty());
        let mut stats = diff::AgreementStats::default();
        stats.describe_mismatches = Some(far_hit_differences);
        let verdict = diff::judge_runs_with_stats(&vec![(w, Ok(c))], |_| Ok(vec![gpu.clone()]),
            |_| Default::default(), Default::default(), &mut stats);
        assert!(matches!(verdict, Verdict::Differs { total: 4, .. }), "{verdict:?}");
        for entry in [10, 14, 16, 18] {
            assert!(stats.detail().contains(&format!("entry {entry} words=1 xor=00000001")));
        }
    }

    #[test]
    fn gather_counters_reject_one_missed_hit_even_in_approximate_words() {
        let mut w = temporal_world();
        let mut c = diff::Console::from(w.buffers.iter().map(|b| b.bytes.as_ref().clone()).collect::<Vec<_>>());
        let mut gpu = c.buffers.iter().map(|b| b.as_ref().clone()).collect::<Vec<_>>();
        for (entry, from) in [(9, 2), (11, 3), (12, 4)] {
            let view = w.tables[1].entries[from].take().unwrap();
            w.tables[1].entries[entry] = Some(view);
            w.views[view].uav = true;
            w.views[view].kind = diff::Kind::Structured(4);
            let b = w.views[view].buffer;
            let at = 224 * 4..225 * 4;
            std::sync::Arc::make_mut(&mut c.buffers[b])[at.clone()].copy_from_slice(&0x3e38cbf1u32.to_le_bytes());
            gpu[b][at].copy_from_slice(&0x3e38cbf2u32.to_le_bytes());
        }
        let judge = |w, c| diff::judge_runs(&vec![(w, Ok(c))], |_| Ok(vec![gpu.clone()]), |_| Default::default(), Default::default());
        assert!(matches!(judge(w.clone(), c.clone()), Verdict::Equal { approximate: 3, .. }));
        gather_counters(&w, &mut c).unwrap();
        let b = table_view(&w, 1, 11).unwrap().buffer;
        let changes = [
            diff::Mismatch { buffer: b, dword: 0, console: u32::MAX, host: 1 },
            diff::Mismatch { buffer: b, dword: 1, console: 0, host: u32::MAX },
            diff::Mismatch { buffer: usize::MAX, dword: 0, console: 0, host: 3 },
        ];
        assert!(gather_differences(&w, &c, &changes).ends_with(" entry11=+2/-1 other=1"));
        let verdict = judge(w, c);
        assert!(matches!(verdict, Verdict::Differs { total: 3, .. }), "{verdict:?}");
    }

    #[test]
    fn shadow_masks_reject_subnormal_differences_but_keep_race_exclusions() {
        let mut w = temporal_world();
        let mut c = diff::Console::from(w.buffers.iter().map(|b| b.bytes.as_ref().clone()).collect::<Vec<_>>());
        let mut gpu = c.buffers.iter().map(|b| b.as_ref().clone()).collect::<Vec<_>>();
        for (entry, bits) in [(10, 0x3f000001u32), (11, 32), (12, 511)] {
            let view = w.tables[1].entries[entry - 8].take().unwrap();
            w.tables[1].entries[entry] = Some(view);
            w.views[view].uav = true;
            w.views[view].kind = diff::Kind::Image(diff::ImageUse {
                dim: 1, floats: true, integers: false, filtered: false, compare: false,
                atomic: 0, channels: 1, other: None,
            });
            let b = w.views[view].buffer;
            w.buffers[b].image = Some(Default::default());
            gpu[b][..4].copy_from_slice(&bits.to_le_bytes());
            if entry == 10 {
                std::sync::Arc::make_mut(&mut c.buffers[b])[..4].copy_from_slice(&0.5f32.to_le_bytes());
            }
            if entry == 12 {
                std::sync::Arc::make_mut(&mut c.buffers[b])[..4].copy_from_slice(&256u32.to_le_bytes());
                gpu[b][4..8].copy_from_slice(&bits.to_le_bytes());
                c.raced.push((b, 1));
            }
        }
        // A reference replay with slightly perturbed arithmetic can choose
        // the other side of a triangle edge. It cannot validate a mask.
        c.nudged.push(gpu.iter().cloned().map(std::sync::Arc::new).collect());
        let judge = |w, c| diff::judge_runs(&vec![(w, Ok(c))], |_| Ok(vec![gpu.clone()]), |_| Default::default(), Default::default());
        assert!(matches!(judge(w.clone(), c.clone()), Verdict::Equal { approximate: 3, .. }));
        packed_shadow_words(&w, &mut c).unwrap();
        let verdict = judge(w, c);
        assert!(matches!(verdict, Verdict::Differs { total: 2, .. }), "{verdict:?}");
    }

    #[test]
    fn fixed_shadow_controls_straddle_the_reflected_floor_edge() {
        let mut w = temporal_world();
        let samples = shadow_light_samples(true).collect::<Vec<_>>();
        assert_eq!(shadow_light_samples(false).collect::<Vec<_>>(), [(0, 0.6)]);
        assert_eq!(samples.len(), 3);
        for ((offset, x), expected) in samples.into_iter().zip([0, 1_000, 2_000]) {
            assert_eq!(offset, expected);
            shadow_direction(&mut w, x).unwrap();
            let light = table_view(&w, 1, 15).unwrap().buffer;
            let bytes = &w.buffers[light].bytes;
            let component = |i: usize| f32::from_le_bytes(bytes[i..i + 4].try_into().unwrap());
            assert_eq!(component(8), x);
            let hit_x = 4.0 * component(8) / component(24);
            match offset {
                0 => assert_eq!(hit_x, -3.0),
                1_000 => assert!(hit_x > -3.0),
                _ => assert!(hit_x < -3.0),
            }
        }
    }

    #[test]
    fn fixed_shadow_light_disables_jitter_and_keeps_a_parallel_axis() {
        let mut w = temporal_world();
        let original = w.clone();
        shadow_direction(&mut w, 0.6).unwrap();
        let read = |slot, entry, byte: usize| {
            let b = table_view(&w, slot, entry).unwrap().buffer;
            let data = &w.buffers[b].bytes;
            f32::from_le_bytes(data[byte..byte + 4].try_into().unwrap())
        };
        assert_eq!([8, 24, 40].map(|i| read(1, 15, i)), [0.6, -0.8, 0.]);
        assert_eq!([184, 188, 200, 204].map(|i| read(0, 70, i)), [1.; 4]);
        assert_eq!(read(0, 70, 192), 0.);
        let light = table_view(&w, 1, 15).unwrap().buffer;
        assert_eq!(original.buffers[light].bytes[8..12], [0; 4]);
    }

    #[test]
    fn shadow_material_tiles_preserve_depth_when_changing_tags() {
        for key in ["534b3645dd344ab2", "1250dc0656b3c091", "ffd9788ba9fec033"] {
            check_shadow_material_cases(key, 44);
        }
        check_shadow_material_cases("813783478ebb80e6", 30);
        check_shadow_material_cases("a41f0b553a07e79d", 38);
    }

    fn check_shadow_material_cases(key: &str, count: usize) {
        let mut base = temporal_world();
        select_shadow_tile(&mut base).unwrap();
        let mut cases = BTreeSet::new();
        for &(seed, variant, pattern, tags) in shadow_material_cases(key) {
            let mut w = base.clone();
            shadow_material_depth(&mut w, variant, pattern).unwrap();
            let history = table_view(&w, 1, 7).unwrap().buffer;
            let depth = table_view(&w, 0, 45).unwrap().buffer;
            let material = table_view(&w, 0, 30).unwrap().buffer;
            match pattern {
                ShadowDepth::Empty => assert!(w.buffers[depth].bytes.iter().all(|&b| b == 0)),
                ShadowDepth::Original => assert_eq!(w.buffers[depth].bytes[..4], 0.5f32.to_le_bytes()),
                ShadowDepth::MissingAtRow(row) => {
                    assert!(row < 4);
                    let mut original = base.clone();
                    shadow_caster_tile(&mut original, variant).unwrap();
                    let mut expected = original.buffers[depth].bytes.to_vec();
                    let start = 16 * (4 + 16 * usize::from(row));
                    assert_eq!(expected[start..start+4], 0.5f32.to_le_bytes());
                    expected[start..start+4].fill(0);
                    assert_eq!(w.buffers[depth].bytes[..], expected);
                }
                ShadowDepth::Diagonal => {
                    let at = |i: usize| &w.buffers[history].bytes[i*16..i*16+4];
                    assert_eq!(at(0), 0f32.to_le_bytes());
                    assert_eq!(at(1), 0.5f32.to_le_bytes());
                    assert_eq!(at(16), 0f32.to_le_bytes());
                    assert_eq!(at(32), 0.5f32.to_le_bytes());
                }
            }
            for &tag in tags {
                assert!(tag < 32 && cases.insert((seed, variant, pattern, tag)));
                let mut tagged = w.clone();
                shadow_tag(&mut tagged, tag).unwrap();
                assert!(std::sync::Arc::ptr_eq(&w.buffers[history].bytes, &tagged.buffers[history].bytes));
                for p in tagged.buffers[material].bytes.chunks_exact(16) {
                    assert_eq!(p[12..], (f32::from(tag) / 255.).to_le_bytes());
                }
            }
        }
        assert_eq!(cases.len(), count);
    }

    #[test]
    fn controls_clear_only_the_continuation_bit() {
        check_controls("ffd9788ba9fec033", &[62_524, 62_525, 62_546]);
        check_controls("693d1d787d4a22eb", &[62_513]);
        check_controls("7ec122fc9eedf367", &[62_509]);
    }

    fn check_controls(key: &str, expected: &[u64]) {
        let mut base = temporal_world();
        select_shadow_tile(&mut base).unwrap();
        let mut seeds = Vec::new();
        for (i, &input) in near_cases(key).iter().flat_map(|case| case.2).enumerate() {
            let seed = 62_000 + i as u64;
            assert!(continuation_control("1250dc0656b3c091", seed, input).is_none());
            let Some((id, control)) = continuation_control(key, seed, input) else { continue };
            seeds.push(id);
            let mut original = base.clone();
            near_tile(&mut original, input).unwrap();
            let mut paired = base.clone();
            near_tile(&mut paired, control).unwrap();
            let records = table_view(&original, 0, 8).unwrap().buffer;
            for i in 0..10 {
                let byte = 116 * i + 1;
                std::sync::Arc::make_mut(&mut original.buffers[records].bytes)[byte] ^= 0x20;
            }
            for (a, b) in original.buffers.iter().zip(&paired.buffers) {
                assert!(a.bytes == b.bytes);
            }
        }
        assert_eq!(seeds, expected);
    }

    #[test]
    fn near_hits_exercise_both_windings_and_continuation_flags() {
        check_near_hits("693d1d787d4a22eb", 15);
        check_near_hits("7ec122fc9eedf367", 16);
        check_near_hits("fb515ca95d694c18", 56);
        check_near_hits("1250dc0656b3c091", 54);
        check_near_hits("ffd9788ba9fec033", 48);
        // Keep the half-rate mixed-wave regression at input 62023.
        let case = near_cases("ffd9788ba9fec033")[0].2[23];
        assert!(case == (355, 14, ShadowDepth::Diagonal, 22, 0x2000));
    }

    fn check_near_hits(key: &str, expected: usize) {
        let mut base = temporal_world();
        select_shadow_tile(&mut base).unwrap();
        let mut flags = BTreeSet::new();
        let mut count = 0;
        for &(layout, reverse, inputs) in near_cases(key) {
            let scene = near_casters(layout, reverse);
            let original = shadow_casters(false);
            assert_eq!(scene.instances.len(), original.instances.len());
            for (a, b) in scene.instances.iter().zip(&original.instances) {
                assert_eq!(a.flags ^ b.flags, if reverse { FRONT_COUNTERCLOCKWISE } else { 0 });
            }
            if let NearLayout::Layers(_) = layout {
                assert!(scene.instances.iter().all(|i| i.mesh == 0));
                assert!(scene.instances.windows(2).all(|p| p[0].transform[1][3] < p[1].transform[1][3]));
            }
            let mut seen = BTreeSet::new();
            for &input in inputs {
                assert!(seen.insert(input));
                let mut w = base.clone();
                near_tile(&mut w, input).unwrap();
                let records = &w.buffers[table_view(&w, 0, 8).unwrap().buffer].bytes;
                for i in 0..10 {
                    assert_eq!(&records[116*i..116*i+4], &input.4.to_le_bytes());
                }
                flags.insert((reverse, input.4));
                count += 1;
            }
        }
        assert_eq!(count, expected);
        if key == "fb515ca95d694c18" {
            assert!(flags.contains(&(false, 0)));
        }
        for reverse in [false, true] {
            assert!(flags.contains(&(reverse, 0x2000)));
            assert!(flags.contains(&(reverse, 0x2003)));
        }
    }

    #[test]
    fn far_retrace_preserves_alpha_testing_and_selects_both_depth_cases() {
        let mut base = temporal_world();
        select_shadow_tile(&mut base).unwrap();
        let mut seen = BTreeSet::new();
        for (seed, variant, depth) in FAR_RETRACE {
            assert!(seen.insert((seed, variant, depth)));
            let mut w = base.clone();
            far_retrace(&mut w, variant, depth).unwrap();
            let records = &w.buffers[table_view(&w, 0, 8).unwrap().buffer].bytes;
            for i in 0..10 {
                assert_eq!(&records[116*i..116*i+4], &0u32.to_le_bytes());
                assert_eq!(&records[116*i+4..116*i+8], &32u32.to_le_bytes());
            }
            let current = &w.buffers[table_view(&w, 0, 45).unwrap().buffer].bytes;
            assert_eq!(current.iter().all(|&x| x == 0), depth == ShadowDepth::Empty);
        }
    }

    #[test]
    fn tiled_shadow_casters_cover_both_material_tests_and_depth_patterns() {
        let mut base = temporal_world();
        select_shadow_tile(&mut base).unwrap();
        let list = table_view(&base, 1, 2).unwrap().buffer;
        for key in [
            "221925bf9ed4e06e", "22f3f0f74693bff9", "a41f0b553a07e79d", "534b3645dd344ab2",
            "813783478ebb80e6", "693d1d787d4a22eb", "7ec122fc9eedf367", "1250dc0656b3c091", "ffd9788ba9fec033",
        ] {
            let mut cases = BTreeSet::new();
            let mut choices = BTreeSet::new();
            for &(seed, variants) in shadow_caster_tiles(key) {
                for &variant in variants {
                    assert!(cases.insert(seed * 16 + u64::from(variant)));
                    let mut w = base.clone();
                    shadow_caster_tile(&mut w, variant).unwrap();
                    assert!(std::sync::Arc::ptr_eq(&w.buffers[list].bytes, &base.buffers[list].bytes));
                    let read = |entry, byte: usize| {
                        let b = &w.buffers[table_view(&w, 0, entry).unwrap().buffer].bytes;
                        u32::from_le_bytes(b[byte..byte+4].try_into().unwrap())
                    };
                    assert_eq!(read(8, 116 * 9), 3);
                    assert_eq!(read(45, 0), 0.5f32.to_bits());
                    assert_eq!(read(60, 0) >> 25 & 1, u32::from(variant >= 10));
                    if variant >= 12 {
                        let history = table_view(&w, 1, 7).unwrap();
                        let data = &w.buffers[history.buffer].bytes;
                        for i in 0..256 {
                            let depth = if i % 3 == 0 { 0.5f32 } else { 0. };
                            assert_eq!(data[16 * i..16 * i + 4], depth.to_le_bytes());
                        }
                    }
                    choices.insert((read(8, 4), read(25, 4), read(45, 16)));
                }
            }
            if matches!(key, "693d1d787d4a22eb" | "7ec122fc9eedf367" | "1250dc0656b3c091" | "ffd9788ba9fec033") {
                assert_eq!(cases.len(), 51);
            }
            assert!(choices.contains(&(0, 0, 0.5f32.to_bits())));
            assert!(choices.contains(&(32, 1, 0.5f32.to_bits())));
            assert!(choices.contains(&(0, 64, 0)));
        }
    }

    #[test]
    fn temporal_tiles_pair_valid_depth_with_a_missing_neighbor() {
        let mut w = temporal_world();
        use DepthPattern::*;
        for (tag, quarter, pattern) in [
            (Some(29), false, Columns), (None, false, Columns),
            (None, true, Rows), (Some(31), false, Sparse),
            (Some(19), false, Tile(136)),
        ] {
            if let Tile(_) = pattern {
                patch_word(&mut w, 1, 14, 0, !0, !0).unwrap();
                patch_word(&mut w, 1, 2, 0, !0, !0).unwrap();
                select_shadow_tile(&mut w).unwrap();
            }
            temporal_samples(&mut w, tag, quarter, pattern).unwrap();
            assert_eq!(w.groups, [1; 3]);
            let read = |slot, entry, byte: usize| {
                let buffer = table_view(&w, slot, entry).unwrap().buffer;
                f32::from_le_bytes(w.buffers[buffer].bytes[byte..byte + 4].try_into().unwrap())
            };
            let shift = if let Tile(flags) = pattern {
                assert_eq!(read(1, 14, 0).to_bits(), !31);
                assert_eq!(read(1, 2, 0).to_bits(), 0);
                assert_eq!(read(1, 2, 4).to_bits(), 1);
                assert_eq!(read(0, 60, 0).to_bits(), u32::from(flags) << 16);
                1
            } else { 0 };
            assert_eq!([read(1, 3 + shift, 68), read(1, 3 + shift, 72)], [19., 23.]);
            for y in 0..16 {
                for x in 0..16 {
                    let byte = 16 * (y * 16 + x);
                    let block = if quarter { y / 2 } else { y / 4 };
                    let material = tag.unwrap_or(((block * 8 + x / 2) % 32) as u8);
                    assert_eq!((read(0, 30, byte + 12) * 255.) as u8, material);
                    let (valid, depth) = match pattern {
                        Columns => (x % 2 == 0, 0.5),
                        Rows => (y % 2 == 0, 0.25),
                        Sparse => ((x + y) % 3 == 0, 0.5),
                        Tile(_) => (x % 6 >= 3, 0.5),
                    };
                    assert_eq!(read(1, 6 + shift, byte), if valid { depth } else { 0.0 });
                }
            }
        }
    }

    #[test]
    fn shadow_tags_round_trip_in_each_tile() {
        let mut table = diff::Table { slot: 0, address: 0, entries: vec![None; 74] };
        table.entries[73] = Some(0);
        let mut w = World {
            seed: 1, groups: [2, 1, 1], tables: vec![table],
            views: vec![diff::View { buffer: 0, kind: diff::Kind::Raw, uav: false }],
            buffers: vec![diff::Buffer {
                address: 0, bytes: vec![].into(), label: String::new(), image: Some(Default::default()),
            }],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        for tag in (0..32).map(Some).chain([None]) {
            shadow_material(&mut w, tag).unwrap();
            for x in [0, 8] {
                let mut count = [0; 32];
                for y in 0..8 {
                    for col in x..x + 8 {
                        let offset = 16 * (16 * y + col) + 12;
                        let bytes = &w.buffers[0].bytes[offset..offset + 4];
                        count[(f32::from_le_bytes(bytes.try_into().unwrap()) * 255.) as usize] += 1;
                    }
                }
                if let Some(t) = tag {
                    assert_eq!(count[t as usize], 64);
                } else {
                    assert_eq!(count, [2; 32]);
                }
            }
        }
    }

    #[test]
    fn vbuffer_tiles_bind_each_geometry_and_reset_mip_limits() {
        let mut base = temporal_world();
        base.constants.push((2, vec![0; 4]));
        base.tables[0].entries.resize(130, None);
        for (slot, entries) in [(0, &[18, 129][..]), (1, &[1, 2, 3, 5, 6, 9, 10, 19, 20][..])] {
            for &entry in entries {
                base.tables[slot].entries[entry] = Some(base.views.len());
                base.views.push(diff::View { buffer: base.buffers.len(), kind: diff::Kind::Raw, uav: false });
                let mut b = base.buffers[0].clone();
                b.bytes = vec![0; 1280].into();
                if slot == 1 && entry >= 9 {
                    b.image = Some(Default::default());
                    b.image.as_mut().unwrap().max_mip = 4;
                }
                base.buffers.push(b);
            }
        }
        let image = diff::Kind::Image(diff::ImageUse {
            dim: 1, floats: true, integers: false, filtered: true, compare: false,
            atomic: 0, channels: 1, other: None,
        });
        base.heap.push(None);
        for (buffer, kind) in [diff::Kind::Typed(22), diff::Kind::Raw, diff::Kind::Typed(22), image].into_iter().enumerate() {
            base.heap.push(Some(base.views.len()));
            base.views.push(diff::View { buffer, kind, uav: false });
        }
        let params = table_view(&base, 0, 25).unwrap().buffer;
        base.buffers[params].bytes = vec![0; 2048].into();
        for (mode, mask) in far_depth_cases() {
            let mut w = base.clone();
            far_depth_tile(&mut w, mode, mask).unwrap();
            let data = |t, e| &w.buffers[table_view(&w, t, e).unwrap().buffer].bytes;
            let value = |t, e, i: usize| f32::from_le_bytes(data(t, e)[i..i + 4].try_into().unwrap());
            assert_eq!(value(0, 129, 16 * mode as usize), 8.);
            assert_eq!(value(0, 25, 1992), 0.28);
            assert!(data(1, 15).len() >= 32 * 48);
            for entry in [10, 14] {
                assert_eq!(data(1, entry).len(), 0x8000 * 4);
                assert!(data(1, entry).iter().all(|&x| x == 0));
            }
            for pixel in 0..32 {
                let far = mask & (1 << pixel);
                assert_eq!(value(1, 9, 16 * pixel), if far != 0 { 0.75 } else { 0.25 });
            }
        }
        for key in ["0fa0a1fcb90a8d21", "381ef16494cc782d", "41d9434155880e8a"] {
            let binned = vbuffer_binned(key);
            assert_eq!(binned, key == "41d9434155880e8a");
            let mut count = 0;
            for (layout, tiles) in vbuffer_cases(key) {
                let scene = layout.scene();
                if matches!(layout, VBufferScene::AlphaId | VBufferScene::AlphaLayers) {
                    assert!(scene.instances.iter().all(|i| i.id & (1 << 23) != 0));
                }
                for &tile in tiles {
                    let mut w = base.clone();
                    vbuffer_tile(&mut w, binned, tile).unwrap();
                    let data = |t, e| &w.buffers[table_view(&w, t, e).unwrap().buffer];
                    let word = |t, e, i: usize| u32::from_le_bytes(data(t, e).bytes[i..i + 4].try_into().unwrap());
                    assert_eq!(w.constants[0].1[0], tile.1);
                    if binned {
                        assert_eq!(word(1, 2, 0), 31 << 27);
                        assert_eq!(word(1, 3, 120), 6 | (3 << 16));
                    }
                    let entry = 19 + usize::from(binned);
                    let img = data(1, entry).image.unwrap();
                    assert_eq!((img.width, img.height, img.max_mip, img.last_level), (8, 4, 0, 0));
                    assert_eq!(word(1, entry, 0), tile.2 | 256 | (512 << 12));
                    if tile.3 == GeometryMaterial::Float {
                        let mut seen = BTreeSet::new();
                        for i in 1..=10 {
                            for (offset, original) in [(12, 2), (52, 4)] {
                                let slot = word(0, 18, 116 * i + offset) as usize;
                                let view = w.heap[slot].unwrap();
                                assert!(seen.insert(view));
                                assert_eq!(w.views[view], w.views[w.heap[original].unwrap()]);
                            }
                        }
                    }
                    count += 1;
                }
            }
            assert_eq!(count, if key == "381ef16494cc782d" { 52 } else { 42 });
        }
    }

    #[test]
    fn alpha_gather_uses_two_raw_streams_and_nonopaque_geometry() {
        let mut w = World {
            seed: 1, groups: [1; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![None, Some(1), Some(2), Some(3)], roots: vec![], constants: vec![],
            drawn: None, samplers: vec![],
        };
        let mut table = diff::Table { slot: 0, address: 0, entries: vec![None; 14] };
        table.entries[13] = Some(0);
        w.tables.push(table);
        for i in 0..4 {
            w.views.push(diff::View { buffer: i, kind: diff::Kind::Raw, uav: i == 2 });
            w.buffers.push(diff::Buffer { address: 0, bytes: vec![0; 1160].into(), label: String::new(), image: None });
        }
        alpha_materials(&mut w, 1 << 16).unwrap();
        for reversed in [true, false] {
            let scene = alpha_scene(reversed);
            for instance in &scene.instances {
                assert_eq!(instance.mask, 255);
                assert_ne!(instance.flags & FORCE_NON_OPAQUE, 0);
                assert_eq!(instance.flags & FRONT_COUNTERCLOCKWISE != 0, reversed);
                for g in 0..scene.meshes[instance.mesh].len() {
                    let index = instance.contribution as usize + g;
                    let base = 116 * index;
                    let record = &w.buffers[0].bytes[base..base + 116];
                    let word = |i| u32::from_le_bytes(record[i..i + 4].try_into().unwrap());
                    assert_eq!(word(0), 1 << 16);
                    assert_eq!(word(12), [1, 3][index % 2]);
                    assert_eq!(word(16), word(12));
                }
            }
        }
    }

    #[test]
    fn depth_records_use_distinct_sample_pages_and_one_wave() {
        let mut w = World {
            seed: 1, groups: [2; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut inputs = diff::Table { slot: 0, address: 0, entries: vec![None; 42] };
        for (entry, kind, size) in [(27, diff::Kind::Structured(512), 32 * 512), (41, diff::Kind::Typed(22), 1024)] {
            inputs.entries[entry] = Some(w.views.len());
            w.views.push(diff::View { buffer: w.buffers.len(), kind, uav: false });
            w.buffers.push(diff::Buffer { address: 0, bytes: vec![0xff; size].into(), label: String::new(), image: None });
        }
        w.tables.push(inputs);
        depth_grid(&mut w, 31).unwrap();
        let word = |i: usize, at: usize| u32::from_le_bytes(w.buffers[i].bytes[at..at + 4].try_into().unwrap());
        assert_eq!(w.groups, [1; 3]);
        assert_eq!(word(0, 31 * 512 + 12), 0x3c000000);
        assert_eq!(word(0, 31 * 512 + 104), 0);
        let samples: BTreeSet<_> = (0..8).map(|r| word(1, r << 16)).collect();
        assert_eq!(samples.len(), 8);
        assert!(samples.iter().all(|s| (1..65536).contains(s)));
        for (case, expected) in [(32, vec![0]), (39, vec![7]), (47, vec![0, 7]), (48, vec![0, 1, 2])] {
            depth_grid(&mut w, case).unwrap();
            let slots = (0..8).filter(|r| {
                let at = r << 16;
                w.buffers[1].bytes[at..at + 4] == 0xc054u32.to_le_bytes()
            });
            assert_eq!(slots.collect::<Vec<_>>(), expected);
        }
    }

    #[test]
    fn gather_controls_keep_original_views_and_straddle_their_surfaces() {
        let input = World {
            seed: 1042, groups: [1; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut worlds = vec![input.clone(), World { seed: 40423, ..input }];
        let mut selections = vec![0, 1];
        let mut scenes = vec![Scene::standard(), Variant::Raised.scene()];
        let mut split = BTreeMap::new();
        gather_controls(7, &mut scenes, &mut split, &mut worlds, &mut selections);
        assert_eq!(selections, (0..18).collect::<Vec<_>>());
        assert_eq!(worlds.iter().map(|w| w.seed).collect::<Vec<_>>(), [
            1042, 40423,
            61042, 62042, 81042, 82042, 83042, 84042, 141042, 142042,
            100423, 101423, 120423, 121423, 122423, 123423, 180423, 181423,
        ]);
        assert_eq!(split.len(), 12);
        for index in 2..18 {
            let source = (index - 2) / 8;
            if (index - 2) % 8 >= 6 {
                // A joint translation binds the same structure at both slots.
                assert!(!split.contains_key(&index));
                let moved = &split[&(index - 6)].scene;
                for (a, b) in scenes[index].instances.iter().zip(&moved.instances) {
                    assert_eq!(a.transform, b.transform);
                }
                continue;
            }
            let sign = if index % 2 == 0 { -1. } else { 1. };
            let view = &split[&index];
            assert_eq!(view.slot, 7);
            for (i, instance) in scenes[source].instances.iter().enumerate() {
                let base = instance.transform;
                assert_eq!(view.scene.instances[i].flags, instance.flags);
                assert_eq!(view.scene.instances[i].mask, instance.mask);
                assert_eq!(scenes[index].instances[i].transform, base);
                for axis in 0..3 {
                    let offset = view.scene.instances[i].transform[axis][3] - base[axis][3];
                    assert!(offset * sign > 0.);
                }
                assert_eq!(view.distant.instances[i].transform[1][3], view.scene.instances[i].transform[1][3] + 1000.);
            }
        }
    }

    #[test]
    fn gather_preserves_close_hits_on_both_sides_of_the_distance_test() {
        let input = World {
            seed: 1064, groups: [1; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut worlds = vec![input];
        let mut selections = vec![0];
        let mut scenes = vec![Scene::standard()];
        let mut split = BTreeMap::new();
        gather_controls(7, &mut scenes, &mut split, &mut worlds, &mut selections);
        assert_eq!(worlds.iter().map(|w| w.seed).collect::<Vec<_>>(),
                   [1064, 61064, 62064, 81064, 82064, 83064, 84064, 141064, 142064]);
        assert_eq!(selections, [0, 1, 2, 3, 4, 5, 6, 7, 8]);
        for (index, divisor) in [(1, 1.), (3, 256.), (5, 4096.)] {
            for (side, sign) in [(index, -1.), (index + 1, 1.)] {
                let shifted = &split[&side].scene.instances[0];
                let base = scenes[0].instances[0].transform;
                for (axis, step) in [0.002, 0.003, 0.005].into_iter().enumerate() {
                    assert_eq!(shifted.transform[axis][3], base[axis][3] + sign * step / divisor);
                }
            }
        }

        // Seed 1064, group 1, lanes 0, 1, 8, 9, 10 and 17. The first
        // query hits the cube without a continuation. Trace its front
        // face independently of the interpreter's f32 node tests.
        let widen = |bits: u32| f64::from(f32::from_bits(bits));
        let origin = [0xbf0d83f1, 0xbf0d0a6b, 0x3e2487cd].map(widen);
        for (bits, gap) in [
            ([0xbf7b14be, 0x3e47c5c0, 0], 4),
            ([0xbf5e5b26, 0x3e6e520c, 0x3ee00000], 2),
            ([0xbf5e5b26, 0x3e6e520c, 0xbee00000], 2),
            ([0xbf54db31, 0x3f0e39d9, 0], 2),
            ([0xbf22c6a3, 0x3f22c6a4, 0x3ee00000], 4),
            ([0xbf22c6a3, 0x3f22c6a4, 0xbee00000], 4),
        ] {
            let front = |scene: &Scene| {
                let hit = scene.trace(origin, bits.map(widen)).into_iter()
                    .filter(|h| h.instance == 2 && h.geometry == 0 && h.clockwise)
                    .min_by(|a, b| a.t.total_cmp(&b.t)).unwrap();
                assert!(hit.inside > NEAR && hit.t > 0.);
                (hit.t as f32).to_bits()
            };
            let base = front(&scenes[0]);
            assert!(front(&split[&5].scene) > base);
            assert_eq!(base - front(&split[&6].scene), gap);
        }
    }

    #[test]
    fn scene_replays_keep_the_main_inputs_and_do_not_replay_a_copy() {
        let input = World {
            seed: 1, groups: [1; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut worlds = vec![input.clone()];
        let (scenes, indices) = scene_inputs("02737aba304c298a", Scene::standard(), &mut worlds);
        assert_eq!(indices, [0, 1, 2]);
        assert_eq!(worlds[0].seed, 1);
        assert_ne!(worlds[1].seed, worlds[2].seed);
        assert!(scenes[1].instances.iter().all(|i| i.mask == 0));
        assert!(scenes[2].instances.iter().all(|i| i.mask == 255));
        // Input 70 was truncated. The replay of 33 at 70 must not take its place.
        let mut worlds = vec![input.clone(); 70];
        let (_, indices) = scene_inputs("3592426e3e9142d8", Scene::standard(), &mut worlds);
        assert_eq!(&indices[70..], &[2, 2, 3, 4, 5]);
        let mut full = vec![input; 71];
        scene_inputs("3592426e3e9142d8", Scene::standard(), &mut full);
        let ids = |runs: &[World]| runs.iter().map(|w| w.seed).collect::<Vec<_>>();
        assert_eq!(ids(&full[71..]), [40070, 40133, 40167, 40233, 40324, 40370, 40469]);
        assert_eq!(ids(&worlds[70..]), [40133, 40167, 40233, 40324, 40469]);
    }

    #[test]
    fn irradiance_lists_address_the_same_two_grids() {
        use diff::Kind::{Constants, Structured, Typed};
        let mut w = World {
            seed: 1, groups: [1, 1, 1], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![(2, vec![33, 42])], drawn: None, samplers: vec![],
        };
        let mut global = diff::Table { slot: 0, address: 0, entries: vec![None; 21] };
        global.entries[20] = Some(0);
        w.tables.push(global);
        w.tables.push(diff::Table {
            slot: 1, address: 0, entries: vec![Some(1), Some(2), Some(3), None, None, Some(4), None, Some(5)],
        });
        for (kind, len) in [(Constants, 1540), (Typed(22), 64), (Structured(340), 340), (Typed(22), 68), (Typed(22), 64), (Constants, 72)] {
            w.views.push(diff::View { buffer: w.buffers.len(), kind, uav: false });
            w.buffers.push(diff::Buffer { address: 0, bytes: vec![0; len].into(), label: String::new(), image: None });
        }
        // A near-only layout cannot cover the independent far query.
        assert!(far_irradiance_probes(&mut w, false, 10., 5.).is_none());
        w.tables[1].entries[3] = Some(6);
        w.tables[1].entries[4] = Some(6);
        for buffer in 6..=7 {
            w.views.push(diff::View { buffer, kind: diff::Kind::Raw, uav: false });
            w.buffers.push(diff::Buffer { address: 0, bytes: vec![0; 32].into(), label: String::new(), image: None });
        }
        std::sync::Arc::make_mut(&mut w.buffers[0].bytes).resize(1996, 0);
        assert!(far_irradiance_probes(&mut w, false, 10., 5.).is_none());
        w.tables[1].entries[4] = Some(7);
        far_irradiance_probes(&mut w, false, 10., 5.).unwrap();
        assert_eq!(&w.buffers[0].bytes[1992..1996], &5f32.to_le_bytes());
        irradiance_probes(&mut w, false, 2.0).unwrap();
        assert_eq!(w.constants[0].1, [0, 42]);
        irradiance_probes(&mut w, true, 10.0).unwrap();
        assert_eq!(w.constants[0].1, [16, 42]);
        let word = |i: usize, at: usize| u32::from_le_bytes(w.buffers[i].bytes[at..at + 4].try_into().unwrap());
        assert_eq!((word(3, 0), word(3, 64)), (16, 16));
        assert_eq!(word(5, 68), 10f32.to_bits());
        for i in 0..16 {
            let packed = word(1, i * 4);
            let linear = word(4, i * 4);
            assert_eq!(linear, i as u32);
            assert_eq!((packed >> 29) * word(5, 20) + (packed & 0x0fff_ffff), linear);
        }
    }

    #[test]
    fn raster_class_lists_cover_a_partial_second_group_without_overlap() {
        use diff::Kind::{Constants, Structured, Typed};
        let mut w = World {
            seed: 2, groups: [1, 1, 1], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut tiles = diff::Table { slot: 0, address: 0, entries: vec![None; 61] };
        tiles.entries[60] = Some(0);
        w.tables.push(tiles);
        w.tables.push(diff::Table { slot: 1, address: 0, entries: vec![Some(1), Some(2), Some(3), Some(4)] });
        for (kind, len) in [(Typed(77), 4096), (Structured(288), 288), (Structured(8), 200), (Structured(100), 200), (Constants, 12)] {
            w.views.push(diff::View { buffer: w.buffers.len(), kind, uav: matches!(w.buffers.len(), 0 | 2 | 3) });
            w.buffers.push(diff::Buffer { address: 0, bytes: vec![0; len].into(), label: String::new(), image: None });
        }
        assert!(raster_lists(&mut w, 0).is_none());
        let count = 1101;
        raster_lists(&mut w, count).unwrap();
        assert_eq!(w.groups, [2, 1, 1]);
        let word = |i: usize, at: usize| u32::from_le_bytes(w.buffers[i].bytes[at..at + 4].try_into().unwrap());
        assert_eq!(word(4, 4), count);
        assert_eq!(word(4, 8), 64);
        assert_eq!(word(0, (3 * count as usize - 1) * 16) & 1, 1);
        for c in 0..25 {
            assert_eq!(word(2, c * 8), (3 + c as u32) * count);
            assert_eq!(word(3, c * 4), 0);
            assert_eq!(word(3, 100 + c * 4), 1024);
        }
        assert_eq!(w.buffers[0].bytes.len(), 28 * count as usize * 16);
    }

    #[test]
    fn elevated_particles_bind_the_mirrored_floor_and_cross_it() {
        let mut w = World {
            seed: 1, groups: [2; 3], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![Some(0)], roots: vec![], constants: vec![(2, vec![7])], drawn: None, samplers: vec![],
        };
        for (slot, entries) in [(0, &[36, 55][..]), (1, &[1, 2, 4, 5, 6, 10, 12][..])] {
            let mut table = diff::Table { slot, address: 0, entries: vec![None; 56] };
            for &entry in entries {
                table.entries[entry] = Some(w.views.len());
                w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: false });
                w.buffers.push(diff::Buffer { address: 0, bytes: vec![0xff; 2048].into(), label: String::new(), image: None });
            }
            w.tables.push(table);
        }
        // Keep the bindless vertex data separate from the geometry table.
        w.heap[0] = Some(w.views.len());
        w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: false });
        w.buffers.push(diff::Buffer { address: 0, bytes: vec![0xff; 256].into(), label: String::new(), image: None });
        particles(&mut w, 3, (2, 1, 0x200f_fe00), [(0.5, 5.25, 0.25); 4]).unwrap();
        let word = |slot, entry, offset: usize| {
            let buffer = table_view(&w, slot, entry).unwrap().buffer;
            u32::from_le_bytes(w.buffers[buffer].bytes[offset..offset + 4].try_into().unwrap())
        };
        assert_eq!(word(0, 36, 9 * 116 + 8), word(0, 55, 1808));
        assert_eq!(word(0, 36, 9 * 116 + 48), 1);
        assert_eq!(word(1, 1, 3 * 12 + 4), 5.25f32.to_bits());
        assert_eq!(word(1, 10, 3 * 96 + 4), (-3.5f32).to_bits());
        assert_eq!(word(1, 6, 900), 3);
    }

    #[test]
    fn shadow_pixel_lists_use_element_strides_and_keep_the_normal() {
        let mut w = World {
            seed: 1, groups: [2, 1, 1], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        let mut table = diff::Table { slot: 1, address: 0, entries: vec![None; 7] };
        for (entry, format) in [(2, 22), (3, 64), (6, 77)] {
            table.entries[entry] = Some(w.views.len());
            w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Typed(format), uav: false });
            w.buffers.push(diff::Buffer {
                address: 0, bytes: vec![1; 64].into(), label: String::new(),
                image: (entry == 6).then_some(shader_diff::interp::ImageDescriptor { width: 4, format: 77, ..Default::default() }),
            });
        }
        w.tables.push(table);
        shadow_pixels(&mut w).unwrap();
        let word = |buffer: usize, byte: usize| {
            u32::from_le_bytes(w.buffers[buffer].bytes[byte..byte + 4].try_into().unwrap())
        };
        assert_eq!((word(0, 0), word(0, 4)), (2 << 27, (2 << 27) | 2));
        assert_eq!([0, 8, 16, 24].map(|byte| word(1, byte)), [0, 1, 2, 3]);
        assert_eq!((word(2, 48), word(2, 52)), (0x88010101, 0x01010101));
        w.buffers[2].image.as_mut().unwrap().format = 13;
        assert!(shadow_pixels(&mut w).is_none());
    }

    #[test]
    fn lit_tile_inputs_extend_the_existing_seeds_without_duplicates() {
        for key in ["0e64f14fae060d04", "002e93a6cc2aa355", "96ccb14ef981fd85", "dbdbf36298727135"] {
            let list = shadow_tile_list(key).unwrap();
            let seeds = shadow_tile_seeds(key, list);
            assert!(seeds.starts_with(&SEEDS));
            assert!(seeds.windows(2).all(|pair| pair[0] < pair[1]));
            assert_eq!(seeds.len(), 12);
        }
        for (key, count) in [("07c93bfb77fecebb", 4), ("559d9f0184e15fe3", 8)] {
            let seeds = shadow_tile_seeds(key, shadow_tile_list(key).unwrap());
            assert!(seeds.iter().copied().eq(1..=count));
        }
    }

    #[test]
    fn unmasked_shadow_tiles_keep_unique_seeds_and_cover_the_leak_flag() {
        for key in ["17829ac71aab4e8d", "afeea48bbb9913ad"] {
            let cases = unmasked_tiles(key);
            let seeds: BTreeSet<_> = cases.iter().map(|&(seed, _)| seed).collect();
            assert_eq!(seeds.len(), cases.len());
            assert!(seeds.iter().any(|&s| s <= 4) && seeds.iter().any(|&s| s > 4));
            assert_eq!(cases.iter().any(|&(_, flags)| flags == 0x2000), key == "afeea48bbb9913ad");
        }
    }

    #[test]
    fn split_shadow_tiles_cover_both_light_directions_and_partial_tiles() {
        for key in ["a1b20bc47e3c9597", "e8c962358d862e3f"] {
            let cases = unmasked_tiles(key);
            assert_eq!(cases.iter().collect::<BTreeSet<_>>().len(), cases.len());
            assert!(cases.iter().any(|&(s, _)| s <= 4));
            assert!(cases.iter().any(|&(s, _)| s > 4));
            for flag in [4, 6, 0x2004] {
                assert!(cases.iter().any(|&(_, f)| f == flag));
            }
        }
    }

    #[test]
    fn shadow_inputs_select_adjacent_tiles_without_changing_the_structure() {
        let mut w = World {
            seed: 1, groups: [2, 1, 1], buffers: vec![], views: vec![], tables: vec![],
            heap: vec![], roots: vec![], constants: vec![], drawn: None, samplers: vec![],
        };
        for (slot, entries) in [(0, &[10, 20, 27, 178][..]), (1, &[2, 4, 5, 6, 7, 13, 14][..])] {
            let mut table = diff::Table { slot, address: 0, entries: vec![None; 179] };
            for &entry in entries {
                table.entries[entry] = Some(w.views.len());
                w.views.push(diff::View { buffer: w.buffers.len(), kind: diff::Kind::Raw, uav: slot == 1 && entry >= 13 });
                w.buffers.push(diff::Buffer {
                    address: 0, bytes: vec![1; 512].into(), label: String::new(), image: None,
                });
            }
            w.tables.push(table);
        }
        for key in ["07c93bfb77fecebb", "dbdbf36298727135", "002e93a6cc2aa355", "0e64f14fae060d04", "96ccb14ef981fd85"] {
            let (_, list, cases) = light_cases(key).unwrap();
            assert_eq!(shadow_tile_list(key), Some(ShadowList::Tiles(list)));
            assert!(!cases.is_empty());
        }
        for (key, heap_first, pitch) in [
            ("07c93bfb77fecebb", false, [1, 1]), ("002e93a6cc2aa355", true, [1, 1]),
            ("0e64f14fae060d04", true, [2, 1]), ("96ccb14ef981fd85", false, [2, 2]),
        ] {
            let (_, list, _) = light_cases(key).unwrap();
            assert_eq!(light_pitch(key), pitch);
            let mut tiles = w.clone();
            let inputs = [(0, 10), (0, 20), (0, 27), (1, 4), (1, 5)];
            for (table, entry) in inputs {
                let b = table_view(&tiles, table, entry).unwrap().buffer;
                tiles.buffers[b].bytes = vec![1; 8192].into();
            }
            light_buffers(&mut tiles).unwrap();
            for (table, entry) in inputs {
                let b = table_view(&tiles, table, entry).unwrap().buffer;
                assert_eq!(tiles.buffers[b].bytes.as_slice(), &[1; 4096]);
            }
            shadow_tiles(&mut tiles, ShadowList::Tiles(list)).unwrap();
            light_material(&mut tiles, GeometryMaterial::Original, true).unwrap();
            mixed_lights(&mut tiles, list, pitch, 42, heap_first).unwrap();
            let word = |slot, entry, byte: usize| {
                let buffer = table_view(&tiles, slot, entry).unwrap().buffer;
                u32::from_le_bytes(tiles.buffers[buffer].bytes[byte..byte + 4].try_into().unwrap())
            };
            assert_eq!(tiles.groups, [4, 1, 1]);
            assert_eq!(word(0, 20, 1160), 1 << 18);
            assert_eq!(word(0, 20, 1160 + 84), 0);
            assert_eq!(word(0, 27, 96), 0x01000000 | if heap_first { 42 } else { 0 });
            assert_eq!(word(0, 27, 608), 0x01000000 | if heap_first { 0 } else { 42 });
            assert_eq!(word(0, 27, 620), word(0, 27, 108));
            assert_eq!([84, 596].map(|b| word(0, 27, b) & 511), [0, 1]);
            assert_eq!([0, 4, 8, 12].map(|b| word(1, 2, b)), [0, 0, 0, 8 * pitch[1]]);
            assert_eq!([0, 4, 8, 12].map(|b| word(1, list, b)), [0, pitch[0], 1 << 22, (1 << 22) | pitch[0]]);
            assert_eq!(f32::from_bits(word(1, 6, 68)), (16 * pitch[0]) as f32);
            assert_eq!(f32::from_bits(word(1, 6, 72)), (8 * pitch[1]) as f32);
            let mut occupied = BTreeSet::new();
            for group in 0..4 {
                let id = word(1, list, group * 4);
                let row = word(1, 2, (id >> 22) as usize * 8 + 4) / 8;
                for y in row..row + pitch[1] {
                    for x in 0..pitch[0] {
                        assert!(occupied.insert(((id & 2047) + x, y)));
                    }
                }
            }
        }
        for (key, list, other) in [("07c93bfb77fecebb", 13, 14), ("002e93a6cc2aa355", 14, 13)] {
            let mut tiles = w.clone();
            assert_eq!(shadow_tile_list(key), Some(ShadowList::Tiles(list)));
            shadow_tiles(&mut tiles, ShadowList::Tiles(list)).unwrap();
            let word = |slot: usize, entry: usize, byte: usize| {
                let view = tiles.tables[slot].entries[entry].unwrap();
                u32::from_le_bytes(tiles.buffers[tiles.views[view].buffer].bytes[byte..byte + 4].try_into().unwrap())
            };
            assert_eq!((word(1, list, 0), word(1, list, 4)), (0, 1));
            assert_eq!(word(1, other, 0), 0x01010101);
            assert_eq!((word(1, 6, 68), word(1, 6, 72)), (16f32.to_bits(), 8f32.to_bits()));
            assert_eq!(word(0, 178, 136), 0x01010100);
            assert_eq!((word(0, 27, 108), word(0, 27, 24)), (0x01210101, 0x11010101));
            assert_eq!(word(0, 27, 96), 0x01010101);
        }
        let checker = shadow_tile_list("559d9f0184e15fe3").unwrap();
        shadow_tiles(&mut w, checker).unwrap();
        let words = |entry: usize, byte: usize| {
            let view = w.tables[1].entries[entry].unwrap();
            u32::from_le_bytes(w.buffers[w.views[view].buffer].bytes[byte..byte + 4].try_into().unwrap())
        };
        assert_eq!([0, 4, 8, 12].map(|byte| words(7, byte)), [256, 0, 257, 1]);
        assert_eq!((words(4, 68), words(4, 72)), (16f32.to_bits(), 8f32.to_bits()));
        assert_eq!(words(6, 68), 0x01010101);
    }

    #[test]
    fn a_child_without_a_verdict_counts_as_a_failure() {
        let failed = Said::new("failed", "the child ended without a verdict".into());
        assert!(failed.fails());
        assert!(!failed.ran());
        assert!(!Said::default().fails());
        assert!(!Said::new("skipped", String::new()).fails());
    }

    #[test]
    fn scene_table_distinguishes_partial_reference_coverage() {
        let mut said = Said { kind: "equal".into(), scene: Some(752), ..Said::default() };
        assert_eq!(said.shown(), "equal (scene)");
        said.dropped = 5;
        assert_eq!(said.shown(), "equal (scene, 5 dropped)");
        assert!(!said.fails());
        let full = Said { kind: "equal".into(), scene: Some(1), ..Said::default() };
        assert_eq!(verified_scene(&full, &said), Some(SceneMatch::Partial(752)));
        assert_eq!(verified_scene(&said, &full), Some(SceneMatch::Partial(1)));
        said.kind = "differs".into();
        assert!(said.fails());
        assert_eq!(verified_scene(&full, &said), None);
        assert_eq!(said.shown(), "differs");
    }

    #[test]
    fn scene_requires_a_card_match_and_no_warp_difference() {
        let matched = Said { kind: "equal".into(), scene: Some(5), ..Said::default() };
        let differs = Said::new("differs", String::new());
        assert_eq!(verified_scene(&matched, &differs), None);
        assert_eq!(verified_scene(&differs, &matched), None);
        assert_eq!(verified_scene(&matched, &Said::default()), None);
        assert_eq!(verified_scene(&Said::default(), &matched), Some(Ordered(5)));
        assert_eq!(verified_scene(&Said::new("skipped", WAVES.into()), &matched), Some(Ordered(5)));
        let rounded = Said { kind: "narrowed".into(), scene: Some(5), ..Said::default() };
        assert_eq!(verified_scene(&matched, &rounded), Some(Ordered(5)));
        assert_eq!(verified_scene(&rounded, &differs), None);
        let empty = Said { kind: "equal".into(), scene: Some(0), ..Said::default() };
        assert_eq!(verified_scene(&matched, &empty), Some(Ordered(0)));
    }

    #[test]
    fn scene_counts_separate_matching_multisets_from_ordered_matches() {
        let append = Said { kind: "equal-but-append-order".into(), scene: Some(45), ..Said::default() };
        let equal = Said { kind: "equal".into(), scene: Some(0), ..Said::default() };
        let differs = Said::new("differs", String::new());
        assert_eq!(verified_scene(&equal, &append), Some(Reordered(45)));
        assert_eq!(verified_scene(&append, &equal), Some(Reordered(0)));
        assert_eq!(verified_scene(&Said::default(), &append), Some(Reordered(45)));
        assert_eq!(verified_scene(&append, &Said::default()), None);
        assert_eq!(verified_scene(&differs, &append), None);
        assert_eq!(verified_scene(&append, &differs), None);
        assert_eq!(verified_scene(&equal, &equal), Some(Ordered(0)));
    }

    #[test]
    fn excluded_words_do_not_establish_scene_coverage() {
        let words = [(0, 0), (1, 3)];
        assert_eq!(checked_words(&words, &words, &[]), 0);
        assert_eq!(checked_words(&words, &words[..1], &words[1..]), 0);
        assert_eq!(checked_words(&words, &words[1..], &[]), 1);
    }

    /// A direction past 2^126 on an axis, whose reciprocal the console flushes to 0, is off
    /// the node test's scale, and counted with the NaNs; one of 2^126 or of 0 is not.
    #[test]
    fn a_ray_whose_reciprocal_direction_flushes_to_0_is_off_scale() {
        let ray = |direction: [f32; 3]| Ray {
            extent: 1.0,
            origin: [0.0; 3],
            direction,
            inverse: direction.map(|d| Some(1.0 / d).filter(|r| !r.is_subnormal()).unwrap_or(0.0)),
        };
        let off = ray([1.701_414_7e38, 0.0, 0.041_935_92]);
        assert!(off_scale(&off));
        assert!(!off_scale(&ray([2f32.powi(126), 0.0, -2.0])));
        assert!(scene_rays([(&Scene::standard(), vec![off])]).starts_with("0/0/1 "));
    }
}
