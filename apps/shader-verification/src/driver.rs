//! The run of `shader-verification` (`main.rs`), on Windows.

use std::collections::{BTreeSet, HashSet};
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
        .and_then(|h| h.wave_lanes());
    shaders::emit::set_host_max_wave(card.map_or(0, |l| l.1));
    if let Err(why) = shader_replace::open() {
        eprintln!("{why}");
        return ExitCode::from(2);
    }
    match &std::env::args().skip(1).collect::<Vec<_>>()[..] {
        [first, file, key, which, device] if first == CHILD => {
            let bytes = std::fs::read(file).unwrap_or_default();
            child(&bytes, key, which == "replacement", device == "card");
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
    replaced: bool,
}

/// The programs of the archive `data` with a replacement, those that walk a structure
/// first, and after those the programs whose translation traces host ray queries.
fn targets(data: &[u8]) -> Vec<Target> {
    let (mut seen, mut out) = (HashSet::new(), Vec::new());
    for record in loader::game::sgd5::records(data) {
        let Some(bytes) = record.unpack() else {
            continue;
        };
        let Ok(container) = shaders::Container::parse(&bytes) else {
            continue;
        };
        let key = blake3::hash(container.raw).to_hex()[..16].to_owned();
        let Ok(native) = shaders::emit::translated_program(&container) else {
            continue;
        };
        let Some(stage) = shader_replace::stage_name(native.stage) else {
            continue;
        };
        if !seen.insert(key.clone()) {
            continue;
        }
        let walks = shaders::gfx10::decode(&native.patched_code()).is_ok_and(|i| {
            i.iter()
                .any(|i| i.name().is_some_and(|n| n.starts_with("image_bvh")))
        });
        let bytes = container.raw.to_vec();
        if shader_replace::has(&key, stage) {
            let (bytes, key) = (bytes.clone(), key.clone());
            out.push((
                if walks { 0 } else { 2 },
                Target {
                    bytes,
                    key,
                    stage,
                    replaced: true,
                },
            ));
        }
        let traces = |h: shaders::emit::HostShader| h.root_srvs.iter().any(|&s| is_rtas_slot(s));
        if walks && shaders::emit::translate(&bytes).is_ok_and(traces) {
            out.push((
                1,
                Target {
                    bytes,
                    key,
                    stage,
                    replaced: false,
                },
            ));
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
            kind if kind.starts_with("equal") => {
                let weak = self.weak();
                let notes: Vec<String> = scene
                    .into_iter()
                    .map(str::to_owned)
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

    /// Whether it is a difference from the reference, or a host run that failed.
    fn fails(&self) -> bool {
        let fine = ["equal", "equal-within-approximations", "no-coverage"];
        self.ran() && !fine.contains(&self.kind.as_str())
            || self.kind.starts_with("hangs")
            || self.kind == "host-failed"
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
    let mut targets = targets(&data);
    if !keys.is_empty() {
        targets.retain(|t| keys.contains(&t.key));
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
    let gpu = shaders::emit::host::adapter(false).ok();
    for t in &targets {
        // WARP first, then the card; the card alone where WARP does not run the waves.
        let warp = on_host(t, false);
        let to_card = warp.ran() || warp.detail.starts_with(WAVES);
        let card = if to_card {
            on_host(t, true)
        } else {
            Said::default()
        };
        if folder.is_empty() && !warp.file.is_empty() {
            folder = warp.file.rsplit_once('\\').map_or("", |f| f.0).to_owned();
            println!("(the replacements from {folder})");
        }
        let which = if t.replaced {
            "replacement"
        } else {
            "translation"
        };
        // (what the reference took and traced: the child's that got so far)
        let of = if warp.took.is_some() { &warp } else { &card };
        let (w, c, rays) = (warp.shown(), card.shown(), &of.rays);
        let scene = of.scene.map_or("-".to_owned(), |n| n.to_string());
        let taken = of.taken();
        let row = format!(
            "{:<17}{:<9}{which:<13}{w:<48}{c:<48}{taken:<26}{scene:>6}  {rays}",
            t.key, t.stage
        );
        println!("{row}");
        for s in [&warp, &card].into_iter().filter(|s| !s.detail.is_empty()) {
            println!("    {}", s.detail);
        }
        table.push(row);
        failed += usize::from(warp.fails() || card.fails());
        let equal = [&warp, &card]
            .iter()
            .any(|s| s.kind == "equal" || s.kind == "equal-within-approximations");
        if equal && let Some(n) = of.scene {
            vacuous[usize::from(n != 0)] += 1;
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
        "\n{:<17}{:<9}{:<13}{:<48}{:<48}{:<26}{:>6}  {rays}",
        "program", "stage", "host shader", "WARP", "card", "taken", "scene"
    );
    table.iter().for_each(|row| println!("{row}"));
    println!(
        "\n{failed} of {} programs differ from the reference or fail on a host",
        targets.len()
    );
    println!(
        "of those that trace the scene, {} equal with results that depend on it, {} equal with \
         none that do (their walks untested)",
        vacuous[1], vacuous[0]
    );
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
            .arg(if t.replaced {
                "replacement"
            } else {
                "translation"
            })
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
/// [`HOST_TIMEOUT`] from then on.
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
fn child(bytes: &[u8], key: &str, replaced: bool, card: bool) {
    let (verdict, rays) = verify(bytes, key, replaced, card);
    let (kind, detail) = verdict.said();
    println!(
        "@verdict\t{kind}\t{}",
        detail.replace(['\t', '\n', '\r'], " ")
    );
    if let Some((depend, rays)) = rays {
        println!("@scene\t{depend}\t{rays}");
    }
}

/// The verdict, and for a program that traces the scene the dwords of its results that
/// depend on it and its rays ([`rays`]).
fn verify(
    bytes: &[u8],
    key: &str,
    replaced: bool,
    card: bool,
) -> (Verdict, Option<(usize, String)>) {
    let none = None;
    let native =
        shaders::Container::parse(bytes).and_then(|c| shaders::emit::translated_program(&c));
    let Ok(native) = native else {
        return (Verdict::Skipped("no program".to_owned()), none);
    };
    let mut shader = match shaders::emit::translate(bytes) {
        Ok(shader) => shader,
        Err(e) => return (Verdict::Skipped(format!("does not translate: {e}")), none),
    };
    if native.stage != shaders::HwStage::Cs {
        return (
            Verdict::Skipped(format!(
                "a {:?} program: compute programs only",
                native.stage
            )),
            none,
        );
    }
    if replaced {
        let stage = shader_replace::stage_name(native.stage).unwrap_or_default();
        match shader_replace::apply(key, stage, &mut shader, bytes) {
            Some(file) => println!("@file\t{}", file.display()),
            None => {
                return (
                    Verdict::Skipped("the layer refuses the replacement".to_owned()),
                    none,
                );
            }
        }
    }
    let shape = match diff::shape(&native, &shader) {
        Ok(shape) => shape,
        Err(why) => return (Verdict::Skipped(why), none),
    };
    let host = match shaders::emit::host::adapter(!card) {
        Ok(host) => host,
        Err(e) => return (Verdict::HostFailed(e), none),
    };
    if let Some(n) = diff::wave_size(&shader.dxil)
        && !host.wave_lanes().is_some_and(|(lo, hi)| lo <= n && n <= hi)
    {
        let why = format!("{WAVES} {n} lanes, which this device does not run");
        return (Verdict::Skipped(why), none);
    }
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
        return (
            Verdict::Skipped("a structure view the world has no view at".to_owned()),
            none,
        );
    }
    let planted = |scene: &Scene, ties, mut w: World| {
        for b in buffers(&w).unwrap_or_default() {
            w.buffers[b].bytes = tree::build(scene, w.buffers[b].address, ties).bytes.into();
        }
        w
    };
    let tops = |w: &World| {
        buffers(w)
            .unwrap_or_default()
            .iter()
            .map(|&b| w.buffers[b].address)
            .collect()
    };
    let seeded = |scene: &Scene, seed| planted(scene, None, diff::world(&native, &shape, seed));
    // Worlds in which the walks trace: the first four of seeds 1 to 16 in which the
    // reference tests a top level's node with a ray of 1/16 or more, and as many of `SEEDS`
    // as make four; then those the fuzz makes of them.
    let mut seeds = Vec::new();
    if !views.is_empty() {
        let standard = Scene::standard();
        let long = |r: &Ray| r.extent >= 1.0 / 16.0 && r.extent.is_finite();
        let walks = |seed| {
            let runs = diff::reference_runs(
                &[seed],
                |seed| seeded(&standard, seed),
                |w| diff::run_console(&native, w),
            );
            traced(&standard, &runs, tops).iter().any(long)
        };
        seeds.extend((1..=16).filter(|&seed| walks(seed)).take(SEEDS.len()));
    }
    for seed in SEEDS {
        if seeds.len() < SEEDS.len() && !seeds.contains(&seed) {
            seeds.push(seed);
        }
    }
    let start = seeds
        .iter()
        .map(|&seed| seeded(&Scene::standard(), seed))
        .collect();
    // Its walks' caps stay as the title sets them: the host's walk does not stop at one.
    let mut worlds = fuzz::fuzzed(&native, &shape, start, &|w: &World| {
        buffers(w).unwrap_or_default()
    })
    .worlds;
    worlds.iter_mut().for_each(|w| diff::pin_caps(&shape, w));
    let n = worlds.len();
    let run = |scene: &Scene, ties, k: usize| {
        let w = planted(scene, ties, worlds[k].clone());
        let r = diff::run_console(&native, &w);
        (w, r)
    };
    // Of each buffer of a world's results but the structures, a hash if the run left it
    // other than the world's.
    let sums = |w: &World, c: &diff::Console| -> Vec<Option<blake3::Hash>> {
        let skip = buffers(w).unwrap_or_default();
        let bytes = c.buffers.iter().zip(&w.buffers).enumerate();
        bytes
            .map(|(k, (b, was))| (!skip.contains(&k) && *b != was.bytes).then(|| blake3::hash(b)))
            .collect()
    };
    // The results (but the structures') with the scene out of reach, as `sums`: those that
    // differ from them are the coverage, and what hangs on how the host's ray meets a
    // triangle, which is not the console's arithmetic bit for bit (within the tolerance, as
    // the approximations).
    let away_scene = moved(Scene::standard(), [0.0, 1000.0, 0.0], 1.0);
    let away = (!views.is_empty()).then(|| {
        diff::parallel(n, |k| {
            let (w, r) = run(&away_scene, None, k);
            r.ok().map(|c| sums(&w, &c))
        })
    });
    let on_scene =
        |away: &[Option<Vec<Option<blake3::Hash>>>], k: usize, w: &World, c: &diff::Console| {
            away[k].as_ref().is_some_and(|a| *a != sums(w, c))
        };
    let scene = match &away {
        None => Scene::standard(),
        Some(away) => {
            let standard = Scene::standard();
            let first = diff::parallel(n, |k| traced(&standard, &[run(&standard, None, k)], tops));
            let depend = |scene: &Scene| {
                let depends = diff::parallel(n, |k| match run(scene, None, k) {
                    (w, Ok(c)) => on_scene(away, k, &w, &c),
                    _ => false,
                });
                depends.contains(&true)
            };
            aimed(&distinct(first.concat()), depend)
        }
    };
    let mut runs: Referenced = diff::parallel(n, |k| run(&scene, None, k));
    let mut took = diff::Took::default();
    for (w, _) in &runs {
        took.add(&diff::took(&native, &shape, w).unwrap_or_default());
    }
    let took = fuzz::coverage(&native, &took).map(|n| n.to_string());
    println!("@took\t{}", took.join("\t"));
    // The dwords that differ, of the worlds whose results do.
    let words = diff::parallel(n, |k| match (&away, &runs[k]) {
        (Some(away), (w, Ok(c))) if on_scene(away, k, w, c) => match run(&away_scene, None, k) {
            (_, Ok(a)) => differing(c, &a, &buffers(w).unwrap_or_default()),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    });
    let depends = words.iter().map(Vec::len).sum();
    for ((_, run), words) in runs.iter_mut().zip(words) {
        let Ok(c) = run else { continue };
        // (of a world with a ray off the node test's scale, any value: [`off_scale`])
        let excused = if c.rays.iter().any(|r| off_scale(&r.1)) {
            Some(&mut c.raced)
        } else {
            c.approximate.as_mut()
        };
        if let Some(a) = excused {
            a.extend(words);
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
            match (run(&scene, Some(false), k), run(&scene, Some(true), k)) {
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
    let rays = (!views.is_empty()).then(|| {
        (
            depends,
            format!("{} {hit_order}", rays(&scene, &traced(&scene, &runs, tops))),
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
    // Nothing shows that a loop the reference ran to its step budget ends on the card.
    let budget =
        |r: &(World, Result<_, String>)| r.1.as_ref().is_err_and(|e| e.contains("step budget"));
    if card && let Some((w, _)) = runs.iter().find(|r| budget(r)) {
        let why = format!(
            "seed {}: the reference ran a loop to its step budget, so the card does not run it",
            w.seed
        );
        return (Verdict::Skipped(why), rays);
    }
    println!("@host");
    let _ = std::io::stdout().flush();
    let traces = (!views.is_empty()).then_some(&scene);
    let verdict = on_device(&host, &shader, traces, &runs, shape.tolerance());
    (verdict.unwrap_or_else(Verdict::HostFailed), rays)
}

/// The verdict of `shader` on device `host` in the worlds of `runs`, with the host
/// structures of `scene` bound if it traces them.
fn on_device(
    host: &shaders::emit::host::Host,
    shader: &shaders::emit::HostShader,
    scene: Option<&Scene>,
    runs: &Referenced,
    tolerance: diff::Tolerance,
) -> Result<Verdict, String> {
    let structures = scene
        .map(|scene| host::build(&host.device, scene))
        .transpose()?;
    let pipeline = diff::host::pipeline(host, shader, None)?;
    let bind = |slot, kind, at| {
        structures
            .as_ref()
            .is_some_and(|s| s.bind(&host.device, slot, kind, at))
    };
    let run = |w: &World| {
        Ok(vec![diff::host::run_bound(
            host, shader, &pipeline, w, &bind,
        )?])
    };
    Ok(diff::judge_runs(runs, run, |_| Default::default(), tolerance))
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

/// The dwords (buffer, dword) of `a`'s results that differ from `b`'s, but in buffers `skip`.
fn differing(a: &diff::Console, b: &diff::Console, skip: &[usize]) -> Vec<(usize, usize)> {
    let mut words = Vec::new();
    for (k, (a, b)) in a.buffers.iter().zip(&b.buffers).enumerate() {
        let differ = a.chunks(4).zip(b.chunks(4)).map(|(x, y)| x != y);
        words.extend(
            differ
                .enumerate()
                .filter(|d| d.1 && !skip.contains(&k))
                .map(|d| (k, d.0)),
        );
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

/// The scene a program's results `depend` on, if one does: the standard one, or that
/// scaled (by 1, and to the ray's length) and moved so that one of 32 of `rays` that
/// reach 1/16 or more starts at a point inside an instance, or passes there or through
/// the middle of the instance's first triangle halfway along it (or 4 along); of those,
/// the twelve that most of `rays` meet are tried.
fn aimed(rays: &[Ray], depend: impl Fn(&Scene) -> bool) -> Scene {
    let standard = Scene::standard();
    if depend(&standard) {
        return standard;
    }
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
        .unwrap_or(standard)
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
fn rays(scene: &Scene, rays: &[Ray]) -> String {
    let (mut n, mut met) = ([0; 8], 0);
    for ray in rays {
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
    let instances: String = (0..scene.instances.len())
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
        assert!(rays(&Scene::standard(), &[off]).starts_with("0/0/1 "));
    }
}
