//! Byte-exact reconciliation when the guest CPU and GPU can update the same page.
/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn scalar(now: &[u8], was: &[u8], mut emit: impl FnMut(usize, usize)) {
    let n = now.len().min(was.len());
    let mut i = 0;
    while i < n {
        // Equal bytes, eight at a time while they last.
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        emit(first, i - first);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(now: &[u8], was: &[u8], mut emit: impl FnMut(usize, usize)) {
    use std::arch::x86_64::{__m256i, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8};

    let n = now.len().min(was.len());
    let now_ptr = now.as_ptr();
    let was_ptr = was.as_ptr();
    let mut i = 0;
    while i < n {
        // Skip equal bytes 32 at a time using AVX2 unaligned loads.
        while i + 32 <= n {
            // SAFETY: i + 32 <= n <= now.len(), was.len(), and _mm256_loadu_si256
            // permits arbitrary byte alignment.
            let eq = unsafe {
                let a = _mm256_loadu_si256(now_ptr.add(i) as *const __m256i);
                let b = _mm256_loadu_si256(was_ptr.add(i) as *const __m256i);
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
            };
            if eq == u32::MAX {
                i += 32;
            } else {
                i += (!eq).trailing_zeros() as usize;
                break;
            }
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        // Skip differing bytes 32 at a time using AVX2 unaligned loads.
        while i + 32 <= n {
            // SAFETY: i + 32 <= n <= now.len(), was.len().
            let eq = unsafe {
                let a = _mm256_loadu_si256(now_ptr.add(i) as *const __m256i);
                let b = _mm256_loadu_si256(was_ptr.add(i) as *const __m256i);
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b)) as u32
            };
            if eq == 0 {
                i += 32;
            } else {
                i += eq.trailing_zeros() as usize;
                break;
            }
        }
        while i < n && now[i] != was[i] {
            i += 1;
        }
        emit(first, i - first);
    }
}

fn for_each_change(now: &[u8], was: &[u8], emit: impl FnMut(usize, usize)) {
    #[cfg(target_arch = "x86_64")]
    {
        if now.len().min(was.len()) >= 32 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime AVX2 feature check succeeded above.
            return unsafe { avx2(now, was, emit) };
        }
    }
    scalar(now, was, emit)
}

/// Return (offset, length) for each maximal run of changed bytes.
pub fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    for_each_change(now, was, |at, len| runs.push((at, len)));
    runs
}

/// Apply GPU changes since the snapshot to a fresh copy of guest RAM. The
/// caller publishes only the returned runs, preserving concurrent CPU writes
/// between those runs. Offsets in the output include `at`.
pub fn merge_piece(
    now: &[u8],
    was: &[u8],
    title: &mut [u8],
    at: usize,
    runs: &mut Vec<(usize, usize)>,
) {
    for_each_change(now, was, |start, len| {
        let gpu = &now[start..start + len];
        let cpu = &mut title[start..start + len];
        if cpu != gpu {
            cpu.copy_from_slice(gpu);
            runs.push((at + start, len));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn changed_runs_scalar(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
        let mut runs = Vec::new();
        scalar(now, was, |at, len| runs.push((at, len)));
        runs
    }

    #[test]
    fn changed_runs_matches_scalar_across_edge_cases_and_fuzz() {
        // Empty, short, and exact-boundary lengths.
        for len in [
            0usize, 1, 7, 8, 15, 31, 32, 33, 63, 64, 65, 95, 96, 128, 257,
        ] {
            let a = vec![0x5Au8; len];
            let b = vec![0x5Au8; len];
            assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));

            let c = vec![0xA5u8; len];
            assert_eq!(changed_runs(&a, &c), changed_runs_scalar(&a, &c));
        }

        // Single-byte diff at every offset 0..72 and unaligned sub-slice offsets 0..32.
        let base = vec![0x11u8; 104];
        for start in 0..32 {
            let a = &base[start..start + 72];
            for pos in 0..72 {
                let mut b = a.to_vec();
                b[pos] ^= 0xFF;
                assert_eq!(changed_runs(a, &b), changed_runs_scalar(a, &b));
                assert_eq!(changed_runs(a, &b), vec![(pos, 1)]);
            }
        }

        // Unequal slice lengths: must stop at min(now.len(), was.len()).
        let short = vec![1u8; 40];
        let long = vec![2u8; 96];
        assert_eq!(
            changed_runs(&short, &long),
            changed_runs_scalar(&short, &long)
        );
        assert_eq!(
            changed_runs(&long, &short),
            changed_runs_scalar(&long, &short)
        );

        // Deterministic fuzz across 4 KiB buffers with sparse, dense, and alternating runs.
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for case in 0..64 {
            let len = 4096 - (case % 33);
            let mut a = vec![0u8; len];
            for byte in &mut a {
                *byte = (next() & 0xFF) as u8;
            }
            let mut b = a.clone();
            match case % 4 {
                0 => {
                    // Sparse 1..64 byte runs.
                    for _ in 0..12 {
                        let off = (next() as usize) % len;
                        let run = 1 + ((next() as usize) % 64).min(len - off);
                        for j in off..off + run {
                            b[j] ^= 1;
                        }
                    }
                }
                1 => {
                    // Alternating equal/diff every few bytes (float-like pattern).
                    for j in (0..len).step_by(4) {
                        b[j] ^= 0x0F;
                        if j + 1 < len {
                            b[j + 1] ^= 0xF0;
                        }
                    }
                }
                2 => {
                    // Long contiguous diff crossing multiple 32-byte boundaries.
                    let off = 17 + (case % 31);
                    let end = (len - 19).max(off);
                    for j in off..end {
                        b[j] = b[j].wrapping_add(1);
                    }
                }
                _ => {
                    // Identical buffer (hot unchanged-page fast path).
                }
            }
            assert_eq!(changed_runs(&a, &b), changed_runs_scalar(&a, &b));
        }
    }
}
