//! Discovery of the controls file shared by the input runtime and diagnostic bundles.
use std::path::{Path, PathBuf};

/// Reads the first usable controls file. On failure, returns all paths searched in order.
pub fn read_controls_file(title_data: Option<&Path>) -> Result<(PathBuf, Vec<u8>), Vec<PathBuf>> {
    let explicit = std::env::var("DELPHINIUM_CONTROLS_INI").ok();
    let exe = std::env::current_exe().ok();
    let cwd = std::env::current_dir().ok();
    let paths = candidates(
        explicit.as_deref(),
        exe.as_deref().and_then(Path::parent),
        cwd.as_deref(),
        title_data,
    );
    first_readable(&paths)
}

fn candidates(
    explicit: Option<&str>,
    bin: Option<&Path>,
    cwd: Option<&Path>,
    title_data: Option<&Path>,
) -> Vec<PathBuf> {
    let explicit = explicit
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(PathBuf::from);
    let mut paths: Vec<PathBuf> = explicit.into_iter().collect();
    if let Some(root) = bin.and_then(Path::parent) {
        paths.push(root.join("controls.ini"));
        paths.push(root.join("data/7952987A/controls.ini"));
    }
    for dir in [bin, cwd, title_data]
        .into_iter()
        .flatten()
        .filter(|p| !p.as_os_str().is_empty())
    {
        paths.push(dir.join("controls.ini"));
    }
    let mut seen = std::collections::HashSet::new();
    paths.retain(|p| seen.insert(p.to_string_lossy().replace('/', "\\").to_lowercase()));
    paths
}

fn first_readable(paths: &[PathBuf]) -> Result<(PathBuf, Vec<u8>), Vec<PathBuf>> {
    for path in paths {
        if let Ok(bytes) = std::fs::read(path) {
            return Ok((path.clone(), bytes));
        }
    }
    Err(paths.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("loader-controls-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch folder");
        dir
    }

    /// The controls file delphinium loads, in delphinium's order: `DELPHINIUM_CONTROLS_INI`,
    /// beside the folder of `bin`, the title's data folder there, then `bin`.
    #[test]
    fn finds_the_first_readable_controls_file_in_runtime_order() {
        let root = scratch("controls");
        let bin = root.join("bin");
        let title = root.join("data").join("7952987A");
        std::fs::create_dir_all(&bin).unwrap();
        std::fs::create_dir_all(&title).unwrap();
        let custom = root.join("custom-data").join("ABCD1234");
        let locate = |explicit: Option<&str>, cwd: Option<&Path>| {
            let paths = candidates(explicit, Some(&bin), cwd, Some(&custom));
            first_readable(&paths).ok().map(|(path, _)| path)
        };
        assert_eq!(locate(None, None), None);
        std::fs::create_dir_all(&custom).unwrap();
        std::fs::write(custom.join("controls.ini"), "").unwrap();
        assert_eq!(locate(None, None), Some(custom.join("controls.ini")));
        // The working folder takes precedence over the configured data directory.
        let cwd = root.join("cwd");
        std::fs::create_dir_all(&cwd).unwrap();
        std::fs::write(cwd.join("controls.ini"), "w").unwrap();
        assert_eq!(locate(None, Some(&cwd)), Some(cwd.join("controls.ini")));
        std::fs::write(bin.join("controls.ini"), "a").unwrap();
        assert_eq!(locate(None, None), Some(bin.join("controls.ini")));
        assert_eq!(locate(None, Some(&cwd)), Some(bin.join("controls.ini")));
        std::fs::write(title.join("controls.ini"), "b").unwrap();
        assert_eq!(locate(None, None), Some(title.join("controls.ini")));
        std::fs::write(root.join("controls.ini"), "c").unwrap();
        assert_eq!(locate(None, None), Some(root.join("controls.ini")));
        let elsewhere = root.join("mine.ini");
        std::fs::write(&elsewhere, "d").unwrap();
        let given = format!(" {} ", elsewhere.display());
        assert_eq!(locate(Some(&given), None), Some(elsewhere.clone()));
        // A path given that is not there: delphinium goes on to its own places.
        let missing = root.join("missing.ini").display().to_string();
        assert_eq!(
            locate(Some(&missing), None),
            Some(root.join("controls.ini"))
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn first_controls_takes_the_first_readable_file_even_when_empty() {
        let root = std::env::temp_dir().join(format!("delphinium-controls-first-{}", std::process::id()));
        let (high, data) = (root.join("delphinium"), root.join("data").join("7952987A"));
        std::fs::create_dir_all(&high).unwrap();
        std::fs::create_dir_all(&data).unwrap();
        let missing = root.join("bin").join("controls.ini");
        std::fs::write(data.join("controls.ini"), "sensitivity=2.5\n").unwrap();

        // Only the title's data folder has one: it is loaded, its keys read.
        let order = [
            missing.clone(),
            high.join("controls.ini"),
            data.join("controls.ini"),
        ];
        let (path, bytes) = first_readable(&order).unwrap();
        assert_eq!(path, data.join("controls.ini"));
        assert_eq!(bytes, b"sensitivity=2.5\n");

        // An empty file earlier in the order wins: loaded (no warning), no keys.
        std::fs::write(high.join("controls.ini"), "").unwrap();
        let (path, bytes) = first_readable(&order).unwrap();
        assert_eq!(path, high.join("controls.ini"));
        assert!(bytes.is_empty());

        // None anywhere: nothing loaded, every place tried.
        let none = [missing.clone(), root.join("nowhere").join("controls.ini")];
        assert_eq!(first_readable(&none).unwrap_err(), none.to_vec());
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn windows_path_aliases_are_tried_once() {
        let paths = candidates(
            Some(r"C:\Games\Delphinium\controls.ini"),
            None,
            Some(Path::new("c:/games/delphinium")),
            Some(Path::new("")),
        );
        assert_eq!(paths, [PathBuf::from(r"C:\Games\Delphinium\controls.ini")]);
    }
}
