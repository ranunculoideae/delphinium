pub const PAGE_BYTES: u32 = 65_536;
pub const PAGES: u32 = 1024;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub lo: u32,
    pub hi: u32,
}

/// Generate disjoint byte ranges from the shader bitmap. Consecutive pages
/// share a copy command, including runs that cross a bitmap word boundary.
pub fn dirty_ranges(mask: &[u32], bit_bytes: u32, copy_bytes: u32, out: &mut Vec<Span>) {
    debug_assert!(copy_bytes.is_power_of_two() && copy_bytes >= bit_bytes);
    out.clear();
    for (word, &value) in mask.iter().enumerate() {
        let mut bits = value;
        while bits != 0 {
            let page = word as u32 * 32 + bits.trailing_zeros();
            bits &= bits - 1;
            let lo = (page * bit_bytes) & !(copy_bytes - 1);
            let hi = lo + copy_bytes;
            if let Some(last) = out.last_mut() {
                if last.hi >= lo {
                    last.hi = last.hi.max(hi);
                    continue;
                }
            }
            out.push(Span { lo, hi });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesces_across_words_and_discards_previous_frame() {
        let mut out = Vec::new();
        dirty_ranges(&[1 << 31, 0b1011], PAGE_BYTES, PAGE_BYTES, &mut out);
        assert_eq!(
            out,
            [
                Span {
                    lo: 31 * PAGE_BYTES,
                    hi: 34 * PAGE_BYTES
                },
                Span {
                    lo: 35 * PAGE_BYTES,
                    hi: 36 * PAGE_BYTES
                },
            ]
        );
        dirty_ranges(&[0, 0], PAGE_BYTES, PAGE_BYTES, &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn coarse_copies_cover_each_touched_region_once() {
        let mut out = Vec::new();
        dirty_ranges(&[5, 1, 0, 8], PAGE_BYTES, 32 * PAGE_BYTES, &mut out);
        assert_eq!(
            out,
            [
                Span {
                    lo: 0,
                    hi: 64 * PAGE_BYTES
                },
                Span {
                    lo: 96 * PAGE_BYTES,
                    hi: 128 * PAGE_BYTES
                },
            ]
        );
    }
}
