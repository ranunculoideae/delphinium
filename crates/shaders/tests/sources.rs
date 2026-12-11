//! `shaders::sources` (part of what identifies the translator, and so
//! of every kept translation's key) holds every source of the crate but the
//! data entries of the rules by hash, each exactly once.
//!
//! Here, not in `src/`: `lib.rs` is among the sources, and a test added to
//! it would change the key of every kept translation.

use std::path::{Path, PathBuf};

/// What a file of data entries begins with (`emit/by_hash/`): each
/// program's key takes its own entries, not the translator's.
const DATA_ENTRIES: &str = "// The entries of ";

/// Files of the tests alone under `src/` (`#[cfg(test)]`, or the `testing`
/// feature for the tests of `shader-diff`): not compiled into the translator, so editing them must not invalidate the disk shader cache.
const TEST_ONLY: &[&str] = &[
    "emit/buffer_tests.rs",
    "emit/render_tests.rs",
    "emit/sites/derive_tests.rs",
    "emit/test_gpu.rs",
];

/// Files under `src/` that check translations and that no translation runs: the host's
/// pipelines (`emit::host`) and the DXIL validator (`emit::validator`), for the offline
/// batch and the tests. Editing them must not invalidate the disk shader cache either.
const CHECKS: &[&str] = &["emit/host.rs", "emit/validator.rs"];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

#[test]
fn sources_holds_every_source_but_the_data_entries_once() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    rust_files(&src, &mut files);
    files.sort();
    let sources = shaders::sources();
    let mut code = 0;
    let mut missing = Vec::new();
    for path in &files {
        let text = std::fs::read_to_string(path).unwrap();
        let name = path
            .strip_prefix(&src)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        let listed = sources.iter().any(|s| *s == text);
        if text.starts_with(DATA_ENTRIES) {
            assert!(
                name.starts_with("emit/by_hash/"),
                "{name}: data entries outside `emit/by_hash/`"
            );
            assert!(
                !listed,
                "{name}: data entries are not the translator's sources"
            );
        } else if TEST_ONLY.contains(&name.as_str()) {
            assert!(
                !listed,
                "{name}: test-only source is not part of the translator's sources"
            );
        } else if CHECKS.contains(&name.as_str()) {
            assert!(
                !listed,
                "{name}: a check of translations is not part of the translator's sources"
            );
        } else {
            code += 1;
            if !listed {
                missing.push(name);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "sources not in `shaders::sources`: {missing:?}"
    );
    assert_eq!(
        code,
        sources.len(),
        "`shaders::sources` holds an entry twice"
    );
}
