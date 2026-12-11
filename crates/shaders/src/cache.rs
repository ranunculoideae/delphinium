//! A disk cache of deterministic conversions (translated shaders, `d3d12x`'s
//! `shader_cache`). It runs on the user's machine and writes into the user's
//! cache: nothing it produces is ever committed.
//!
//! A cache is two files: a pack, the entries' bytes one after another, and an
//! index of 48-byte records (an entry's key, and where its bytes are in the
//! pack). One file an entry cost an open each, 5.6 ms where a virus scanner
//! looks at every file opened, for 19,000 entries at each start.
//!
//! - An entry is appended to the pack and then to the index, each in one
//!   write: an index record is always whole, and one the pack does not hold
//!   (a write lost with the machine) is taken as absent, as is a torn last
//!   record. Of two records of one key the later wins.
//! - Each thread reads through a handle of its own, at the place the index
//!   gives: reads through one handle would wait for each other.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, RwLock};

use anyhow::{Context, Result};

/// Identifies one conversion result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CacheKey(blake3::Hash);

impl CacheKey {
    /// Of a conversion's name, its version (to raise whenever the output for
    /// an input changes) and its input's `parts`, in order.
    pub fn new(id: &str, version: u32, parts: &[&[u8]]) -> Self {
        let mut h = blake3::Hasher::new();
        h.update(id.as_bytes());
        h.update(&[0]);
        h.update(&version.to_le_bytes());
        for part in parts {
            h.update(part);
        }
        CacheKey(h.finalize())
    }

    pub fn to_hex(&self) -> String {
        self.0.to_hex().to_string()
    }
}

/// An index record: the key, then the entry's place and length in the pack.
const RECORD: usize = 32 + 8 + 8;

pub struct Cache {
    pack: PathBuf,
    index: RwLock<HashMap<[u8; 32], (u64, u64)>>,
    /// The pack and the index, opened to append: held over an entry's two writes.
    writer: Mutex<(File, File)>,
}

thread_local! {
    /// This thread's handle on the pack it last read.
    static READER: RefCell<Option<(PathBuf, File)>> = const { RefCell::new(None) };
}

impl Cache {
    /// Opens (creating) the cache `name` under `root`.
    pub fn open(root: impl AsRef<Path>, name: &str) -> Result<Self> {
        let root = root.as_ref();
        std::fs::create_dir_all(root).with_context(|| format!("creating {}", root.display()))?;
        let (pack, idx) = (root.join(format!("{name}.pack")), root.join(format!("{name}.idx")));
        let append = |path: &Path| {
            OpenOptions::new().append(true).create(true).open(path).with_context(|| format!("opening {}", path.display()))
        };
        let writer = (append(&pack)?, append(&idx)?);
        let records = std::fs::read(&idx)?;
        let whole = records.len() - records.len() % RECORD;
        if whole != records.len() {
            // (an append handle cannot shorten the file)
            OpenOptions::new().write(true).open(&idx)?.set_len(whole as u64)?;
        }
        let end = writer.0.metadata()?.len();
        let u64_at = |r: &[u8], i: usize| u64::from_le_bytes(r[i..i + 8].try_into().expect("eight bytes"));
        let index = records[..whole]
            .chunks_exact(RECORD)
            .map(|r| (r[..32].try_into().expect("a key"), (u64_at(r, 32), u64_at(r, 40))))
            .filter(|&(_, (at, len))| at.checked_add(len).is_some_and(|to| to <= end))
            .collect();
        Ok(Cache { pack, index: RwLock::new(index), writer: Mutex::new(writer) })
    }

    /// The entry of `key`, if the cache holds one that reads back.
    pub fn get(&self, key: &CacheKey) -> Option<Vec<u8>> {
        let (at, len) = *self.index.read().unwrap_or_else(|e| e.into_inner()).get(key.0.as_bytes())?;
        let mut bytes = vec![0; usize::try_from(len).ok()?];
        READER.with_borrow_mut(|reader| {
            if reader.as_ref().is_none_or(|(path, _)| *path != self.pack) {
                *reader = Some((self.pack.clone(), File::open(&self.pack).ok()?));
            }
            read_at(&reader.as_ref()?.1, &mut bytes, at).ok()
        })?;
        Some(bytes)
    }

    /// Keeps `bytes` as the entry of `key`, in place of any it has.
    pub fn put(&self, key: &CacheKey, bytes: &[u8]) -> Result<()> {
        let mut writer = self.writer.lock().unwrap_or_else(|e| e.into_inner());
        let (pack, idx) = &mut *writer;
        pack.write_all(bytes)?;
        // (not the length before: another process may append to the same pack)
        let (len, to) = (bytes.len() as u64, pack.stream_position()?);
        let at = to.checked_sub(len).context("the pack's end is before the entry written")?;
        let mut record = [0; RECORD];
        record[..32].copy_from_slice(key.0.as_bytes());
        record[32..40].copy_from_slice(&at.to_le_bytes());
        record[40..].copy_from_slice(&len.to_le_bytes());
        idx.write_all(&record)?;
        self.index.write().unwrap_or_else(|e| e.into_inner()).insert(*key.0.as_bytes(), (at, len));
        Ok(())
    }
}

/// Fills `bytes` from `file` at `at`, wherever the handle's own position is.
fn read_at(file: &File, bytes: &mut [u8], at: u64) -> std::io::Result<()> {
    #[cfg(unix)]
    return std::os::unix::fs::FileExt::read_exact_at(file, bytes, at);
    #[cfg(windows)]
    {
        let mut done = 0;
        while done < bytes.len() {
            match std::os::windows::fs::FileExt::seek_read(file, &mut bytes[done..], at + done as u64)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                n => done += n,
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A folder of its own under the system's, removed at the end.
    struct Dir(PathBuf);

    impl Dir {
        fn new(test: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("shaders-cache-{test}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            Self(dir)
        }
        fn open(&self) -> Cache {
            Cache::open(&self.0, "test").expect("opens")
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn key(n: u32) -> CacheKey {
        CacheKey::new("test", 1, &[&n.to_le_bytes()])
    }

    #[test]
    fn an_entry_reads_back_in_its_run_and_the_next_and_the_later_of_two_wins() {
        let dir = Dir::new("reads-back");
        let cache = dir.open();
        assert_eq!(cache.get(&key(0)), None);
        cache.put(&key(0), b"first").unwrap();
        cache.put(&key(1), b"").unwrap();
        cache.put(&key(2), &[7; 100_000]).unwrap();
        cache.put(&key(0), b"again").unwrap();
        for cache in [cache, dir.open()] {
            assert_eq!(cache.get(&key(0)).as_deref(), Some(&b"again"[..]));
            assert_eq!(cache.get(&key(1)).as_deref(), Some(&b""[..]));
            assert_eq!(cache.get(&key(2)), Some(vec![7; 100_000]));
            assert_eq!(cache.get(&key(3)), None);
        }
    }

    #[test]
    fn a_torn_record_and_one_the_pack_does_not_hold_are_absent_and_spoil_no_later_entry() {
        let dir = Dir::new("torn");
        let cache = dir.open();
        cache.put(&key(0), b"kept").unwrap();
        drop(cache);
        let mut idx = OpenOptions::new().append(true).open(dir.0.join("test.idx")).unwrap();
        // A record of bytes the pack never got, then half a record.
        let mut lost = [0; RECORD];
        lost[..32].copy_from_slice(key(1).0.as_bytes());
        lost[32..40].copy_from_slice(&4u64.to_le_bytes());
        lost[40..].copy_from_slice(&1u64.to_le_bytes());
        idx.write_all(&lost).unwrap();
        idx.write_all(&[0xFF; RECORD / 2]).unwrap();
        drop(idx);
        let cache = dir.open();
        assert_eq!(cache.get(&key(0)).as_deref(), Some(&b"kept"[..]));
        assert_eq!(cache.get(&key(1)), None);
        cache.put(&key(2), b"after").unwrap();
        let cache = dir.open();
        assert_eq!(cache.get(&key(0)).as_deref(), Some(&b"kept"[..]));
        assert_eq!(cache.get(&key(2)).as_deref(), Some(&b"after"[..]));
    }

    #[test]
    fn threads_read_and_write_one_cache_at_once() {
        let dir = Dir::new("threads");
        let cache = dir.open();
        std::thread::scope(|scope| {
            for t in 0..8u32 {
                let cache = &cache;
                scope.spawn(move || {
                    for n in 0..200 {
                        let (k, bytes) = (key(t * 1000 + n), vec![t as u8; 1000 + n as usize]);
                        cache.put(&k, &bytes).unwrap();
                        assert_eq!(cache.get(&k), Some(bytes));
                    }
                });
            }
        });
        let cache = dir.open();
        for t in 0..8u32 {
            for n in 0..200 {
                assert_eq!(cache.get(&key(t * 1000 + n)), Some(vec![t as u8; 1000 + n as usize]));
            }
        }
    }
}
