//! Compare full uploads of CPU-written buffer objects against the last queued
//! bytes. Never read back the write-combined staging allocation. One piece maps
//! to one send, so keep unchanged pages between the first and last changes.

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

static USED: AtomicUsize = AtomicUsize::new(0);
const BUDGET: usize = 192 << 20;

pub(super) struct Snapshot(Box<[u8]>, bool);

impl Drop for Snapshot {
    fn drop(&mut self) {
        USED.fetch_sub(self.0.len(), Ordering::Relaxed);
    }
}

impl Snapshot {
    /// The caller serializes comparisons and publication in queue order.
    /// A partial write or loss of exclusive CPU ownership drops the baseline.
    pub(super) fn prepare(slot: &mut Option<Self>, size: usize, full: bool) -> bool {
        if !full {
            *slot = None;
            return false;
        }
        if slot.is_some() {
            return true;
        }
        if USED
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(size).filter(|&n| n <= BUDGET)
            })
            .is_err()
        {
            return false;
        }
        *slot = Some(Self(vec![0; size].into_boxed_slice(), false));
        true
    }

    /// An unchanged prefix needs no storage. Once a chunk differs, keep
    /// it and read the remaining suffix in one pass. A failed read leaves
    /// the baseline untouched so the caller can retry the full range.
    pub(super) fn read_suffix(&self, scratch: &mut [u8], mut read: impl FnMut(usize, &mut [u8]) -> bool) -> Option<usize> {
        const CHUNK: usize = 16 * 1024;
        debug_assert_eq!(scratch.len(), self.0.len());
        if !self.1 {
            return read(0, scratch).then_some(0);
        }
        let len = scratch.len();
        for (i, old) in self.0.chunks(CHUNK).enumerate() {
            let at = i * CHUNK;
            let (chunk, rest) = scratch[..len - at].split_at_mut(old.len());
            if !read(at, chunk) {
                return None;
            }
            if !changed_span(old, chunk).is_empty() {
                return (rest.is_empty() || read(at + chunk.len(), rest)).then_some(at);
            }
        }
        Some(scratch.len())
    }

    #[cfg(test)]
    fn update(&mut self, bytes: &[u8]) -> Range<usize> {
        self.update_suffix(0, bytes)
    }

    pub(super) fn update_suffix(&mut self, at: usize, bytes: &[u8]) -> Range<usize> {
        let old = &mut self.0[at..];
        debug_assert_eq!(old.len(), bytes.len());
        let range = if !self.1 {
            self.1 = true;
            0..bytes.len()
        } else {
            changed_span(old, bytes)
        };
        old[range.clone()].copy_from_slice(&bytes[range.clone()]);
        range
    }
}

/// Full pages dominate unchanged uploads. Wine's scalar memcmp checks one
/// word at a time, and this comparison only needs equality, not ordering.
#[inline]
fn page_equal(a: &[u8], b: &[u8]) -> bool {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    if let (Ok(a), Ok(b)) = (<&[u8; 4096]>::try_from(a), <&[u8; 4096]>::try_from(b)) {
        use std::arch::x86_64::*;
        for i in (0..4096).step_by(128) {
            // SAFETY: AVX2 is enabled, and the final unaligned load ends
            // at i + 128, within both complete pages.
            unsafe {
                let diff = |j: usize| {
                    let x = _mm256_loadu_si256(a.as_ptr().add(i + j).cast());
                    let y = _mm256_loadu_si256(b.as_ptr().add(i + j).cast());
                    _mm256_xor_si256(x, y)
                };
                let xy = _mm256_or_si256(diff(0), diff(32));
                let zw = _mm256_or_si256(diff(64), diff(96));
                let any = _mm256_or_si256(xy, zw);
                if _mm256_testz_si256(any, any) == 0 {
                    return false;
                }
            }
        }
        return true;
    }
    a == b
}

fn changed_span(old: &[u8], new: &[u8]) -> std::ops::Range<usize> {
    if old.len() != new.len() {
        return 0..new.len();
    }
    let mut lo = 0;
    let mut hi = new.len();
    while lo < hi {
        let end = (lo + 4096).min(hi);
        if !page_equal(&old[lo..end], &new[lo..end]) {
            break;
        }
        lo = end;
    }
    while hi > lo {
        let start = ((hi - 1) / 4096) * 4096;
        if start == lo || !page_equal(&old[start..hi], &new[start..hi]) {
            break;
        }
        hi = start;
    }
    lo..hi
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_reads_match_whole_uploads_and_read_each_byte_once() {
        for len in [16383, 16384, 16385, 32768, 65537, 524288] {
            let mut slot = None;
            assert!(Snapshot::prepare(&mut slot, len, true));
            let snapshot = slot.as_mut().unwrap();
            let mut source = vec![7; len];
            let mut scratch = vec![0xcc; len];
            for change in [None, None, Some(len - 1), Some(len / 2), Some(0), Some(16384), None] {
                if let Some(i) = change {
                    source[i.min(len - 1)] ^= 1;
                    source[len - 1] ^= 2;
                }
                let expected = if snapshot.1 { changed_span(&snapshot.0, &source) } else { 0..len };
                let mut cursor = 0;
                let skip = snapshot.read_suffix(&mut scratch, |at, dst| {
                    assert_eq!(at, cursor);
                    cursor += dst.len();
                    dst.copy_from_slice(&source[at..cursor]);
                    true
                }).unwrap();
                assert_eq!(cursor, len);
                let r = snapshot.update_suffix(skip, &scratch[..len - skip]);
                assert_eq!(skip + r.start..skip + r.end, expected);
                assert_eq!(&scratch[r], &source[expected]);
                assert_eq!(&*snapshot.0, source.as_slice());
            }
        }
    }

    #[test]
    fn failed_suffix_read_keeps_the_baseline_for_retry() {
        let mut slot = None;
        let n = 65536;
        assert!(Snapshot::prepare(&mut slot, n, true));
        let snapshot = slot.as_mut().unwrap();
        let original = vec![7; n];
        snapshot.update(&original);
        let mut bytes = vec![0; n];
        for fail in [0, 16384, 32768] {
            let result = snapshot.read_suffix(&mut bytes, |at, dst| {
                dst.fill(if at == 0 { 7 } else { 9 });
                at != fail
            });
            assert_eq!(result, None);
            assert_eq!(&*snapshot.0, original.as_slice());
        }
        bytes.fill(0);
        assert_eq!(snapshot.update(&bytes), 0..n);
    }

    #[test]
    fn page_equality_checks_every_byte_of_unaligned_pages() {
        let a = vec![0x5a; 4097];
        let mut b = vec![0x5a; 4099];
        assert!(page_equal(&a[1..], &b[3..]));
        for i in 3..b.len() {
            b[i] ^= 1 << (i % 8);
            assert!(!page_equal(&a[1..], &b[3..]), "missed byte {}", i - 3);
            b[i] = 0x5a;
        }
    }

    #[test]
    fn spans_match_first_and_last_different_pages() {
        for len in [0, 1, 31, 128, 4095, 4096, 4097, 8192, 12287, 16384] {
            let old = vec![0; len];
            let mut new = old.clone();
            assert_eq!(changed_span(&old, &new), len..len);
            assert_eq!(changed_span(&[0; 2], &new), 0..len);
            for first in (0..len).step_by(4096) {
                for last in (first..len).step_by(4096) {
                    let end = (last + 4096).min(len);
                    new[first] = 1;
                    new[end - 1] = 2;
                    assert_eq!(changed_span(&old, &new), first..end);
                    new.fill(0);
                }
            }
        }
    }

    #[test]
    fn partial_write_forces_full_replacement() {
        let mut slot = None;
        let n = 524288;
        let zero = vec![0; n];
        for _ in 0..2 {
            assert!(Snapshot::prepare(&mut slot, n, true));
            assert_eq!(slot.as_mut().unwrap().update(&zero), 0..n);
            assert!(slot.as_mut().unwrap().update(&zero).is_empty());
            assert!(!Snapshot::prepare(&mut slot, n, false));
            assert!(slot.is_none());
        }
        assert!(!Snapshot::prepare(&mut slot, BUDGET + 1, true));
        assert!(slot.is_none());
    }

    #[test]
    fn trim_interior_and_tail() {
        let mut slot = None;
        let mut bytes = vec![0; 16385];
        assert!(Snapshot::prepare(&mut slot, bytes.len(), true));
        let saved = slot.as_mut().unwrap();
        saved.update(&bytes);
        bytes[4096] = 1;
        bytes[12288] = 1;
        assert_eq!(saved.update(&bytes), 4096..16384);
        bytes[16384] = 1;
        assert_eq!(saved.update(&bytes), 16384..16385);
        assert!(saved.update(&bytes).is_empty());
    }
}
