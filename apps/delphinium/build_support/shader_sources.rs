use std::path::{Path, PathBuf};

/// Lists replacement sources, returning an error instead of silently treating
/// a missing or unreadable source directory as an empty replacement set.
pub(crate) fn source_files(sources: &Path) -> Result<Vec<PathBuf>, String> {
    let entries = std::fs::read_dir(sources).map_err(|e| {
        format!(
            "{}: cannot read replacement shader sources: {e}",
            sources.display()
        )
    })?;
    collect_paths(sources, entries.map(|entry| entry.map(|e| e.path())))
}

/// Collects the listed paths, failing on the first entry the directory
/// could not be read past, so a listing cut short is not taken for a
/// smaller replacement set.
pub(crate) fn collect_paths(
    sources: &Path,
    entries: impl Iterator<Item = std::io::Result<PathBuf>>,
) -> Result<Vec<PathBuf>, String> {
    entries.collect::<std::io::Result<Vec<_>>>().map_err(|e| {
        format!(
            "{}: cannot enumerate replacement shader sources: {e}",
            sources.display()
        )
    })
}

/// Removes from `dir` and the folders in it each file not named `<name>.<extension>` for one
/// of `names`: an output whose source has gone.
pub(crate) fn prune(dir: &Path, names: &[&str]) {
    for path in std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()) {
        if path.is_dir() {
            prune(&path, names);
        } else if path.file_stem().and_then(|s| s.to_str()).is_none_or(|stem| !names.contains(&stem)) {
            drop(std::fs::remove_file(&path));
        }
    }
}

/// Whether a shader source in `dir` includes the view heap layout (a file
/// whose name ends in `view_heap_layout.hlsli`), itself or inside a file it
/// includes (8 deep; `read` gives a file's text): such a source gets a
/// container for each view heap size.
pub(crate) fn includes_heap_layout(
    source: &str,
    dir: &Path,
    read: &dyn Fn(&Path) -> Option<String>,
) -> bool {
    within(source, dir, read, 8)
}

fn within(source: &str, dir: &Path, read: &dyn Fn(&Path) -> Option<String>, depth: u32) -> bool {
    let mut names = source.lines().filter_map(|line| {
        let name = line.trim().strip_prefix("#include")?.trim();
        name.strip_prefix('"')?.strip_suffix('"')
    });
    names.any(|name| {
        let path = dir.join(name);
        let dir = path.parent().unwrap_or(dir);
        name.ends_with("view_heap_layout.hlsli")
            || depth > 0 && read(&path).is_some_and(|text| within(&text, dir, read, depth - 1))
    })
}

/// The output name, `<key>.<stage>`, of a source whose file stem is that or
/// `<name>.<key>.<stage>`: its last two dot-separated parts (the name, for
/// people, may hold dots itself); the whole stem when it has fewer.
pub(crate) fn output_name(stem: &str) -> &str {
    let mut dots = stem.rmatch_indices('.').map(|(at, _)| at);
    match (dots.next(), dots.next()) {
        (Some(_), Some(key)) => &stem[key + 1..],
        _ => stem,
    }
}
