//! Byte ranges published by writers to a RAM mirror. Gaps can be owned by the
//! GPU, including gaps smaller than a page. Only a CPU-authoritative refresh
//! may widen the reported ranges.

/// Disjoint stale runs in a single refreshable guest interval, in address order.
#[derive(Default)]
pub struct Refresh {
    runs: Vec<(usize, usize)>,
    bytes: usize,
}

impl Refresh {
    pub fn add(&mut self, start: usize, end: usize) {
        debug_assert!(start < end && self.runs.last().is_none_or(|&(_, last)| last <= start));
        self.runs.push((start, end));
        self.bytes += end - start;
    }

    pub fn copy(
        self,
        start: usize,
        end: usize,
        cpu_authoritative: bool,
        mut emit: impl FnMut(usize, usize),
    ) -> usize {
        let span = end - start;
        // On the RX 7900 XTX the extra host reads and PCIe traffic dominated
        // until almost every byte was dirty. Allow at most 1/64 clean bytes.
        if cpu_authoritative && self.runs.len() > 1 && self.bytes >= span - span / 64 {
            emit(start, end);
            return span;
        }
        for (a, b) in self.runs {
            emit(a, b);
        }
        self.bytes
    }
}
#[derive(Default)]
pub struct ReportedWrites {
    ranges: Vec<(usize, usize)>,
    needs_merge: bool,
}

impl ReportedWrites {
    pub fn record(&mut self, start: usize, end: usize, allocation_bytes: usize) {
        debug_assert!(start <= end && end <= allocation_bytes);
        if start == end {
            return;
        }
        if start == 0 && end == allocation_bytes {
            self.ranges.clear();
            self.needs_merge = false;
        }
        if let Some(last) = self.ranges.last_mut() {
            if start < last.0 {
                self.needs_merge = true;
            }
            if start <= last.1 && end >= last.0 {
                *last = (start.min(last.0), end.max(last.1));
                return;
            }
        }
        self.ranges.push((start, end));
    }

    /// Pending writes must also be visible to the concurrent readback merger.
    pub fn pending(&self) -> &[(usize, usize)] {
        &self.ranges
    }

    pub fn take(&mut self) -> Vec<(usize, usize)> {
        let mut ranges = std::mem::take(&mut self.ranges);
        if std::mem::take(&mut self.needs_merge) && ranges.len() > 1 {
            ranges.sort_unstable();
            let mut last = 0;
            for i in 1..ranges.len() {
                let (start, end) = ranges[i];
                if start <= ranges[last].1 {
                    ranges[last].1 = ranges[last].1.max(end);
                } else {
                    last += 1;
                    ranges[last] = (start, end);
                }
            }
            ranges.truncate(last + 1);
        }
        ranges
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn density_uses_distinct_bytes_in_this_interval() {
        let plan = |dirty: usize, safe| {
            let mut r = Refresh::default();
            r.add(100, 132);
            r.add(136, 136 + dirty - 32);
            let mut copies = Vec::new();
            let bytes = r.copy(100, 356, safe, |a, b| copies.push((a, b)));
            (bytes, copies)
        };
        assert_eq!(plan(251, true).0, 251);
        assert_eq!(plan(252, true), (256, vec![(100, 356)]));
        assert_eq!(plan(252, false), (252, vec![(100, 132), (136, 356)]));
        let mut contiguous = Refresh::default();
        contiguous.add(100, 352);
        assert_eq!(
            contiguous.copy(100, 356, true, |a, b| assert_eq!((a, b), (100, 352))),
            252
        );
    }

    #[test]
    fn sparse_dense_sparse_preserves_unreported_bytes() {
        let mut writes = ReportedWrites::default();
        for (a, b) in [(40, 48), (1, 4), (6, 9), (2, 6)] {
            writes.record(a, b, 64);
        }
        assert_eq!(writes.take(), [(1, 9), (40, 48)]);
        for page in [3, 0, 2, 1] {
            writes.record(page * 16, (page + 1) * 16, 64);
        }
        assert_eq!(writes.take(), [(0, 64)]);
        writes.record(1, 2, 64);
        writes.record(0, 64, 64);
        assert_eq!(writes.pending(), [(0, 64)]);
        assert_eq!(writes.take(), [(0, 64)]);
        writes.record(17, 18, 64);
        assert_eq!(writes.take(), [(17, 18)]);
        assert!(writes.take().is_empty());
    }
}
