//! Schedule retained upload snapshots. Later bytes replace fully covered earlier
//! writes; partial overlap introduces a barrier interval. Sorted disjoint input
//! streams directly, without allocating an index array.

/// Destination and source identity, byte offsets, length and accounting class.
pub(super) type Info<C = usize> = (usize, usize, u64, u64, u64, C);

pub(super) enum Runs {
    Direct(usize),
    SingleSorted(Vec<usize>),
    Indexed(Vec<Vec<usize>>),
}

// If already in emission order and disjoint, the input itself is the sole run.
// The destination offset must still increase across source changes.
fn linear<C>(n: usize, info: &impl Fn(usize) -> Info<C>) -> bool {
    let mut prev = None;
    for i in 0..n {
        let (dst, src, at, _, len, _) = info(i);
        let Some(end) = at.checked_add(len) else {
            return false;
        };
        if len == 0 || prev.is_some_and(|(d, s, e)| dst < d || (dst == d && (src < s || at < e))) {
            return false;
        }
        prev = Some((dst, src, end));
    }
    n != 0
}

pub(super) fn prepare<C>(n: usize, info: impl Fn(usize) -> Info<C>) -> Runs {
    if linear(n, &info) {
        Runs::Direct(n)
    } else {
        plan_runs(
            n,
            |i| {
                let (dst, _, at, _, bytes, _) = info(i);
                (dst, at, bytes)
            },
            true,
        )
    }
}

impl Runs {
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Direct(_) | Self::SingleSorted(_) => 1,
            Self::Indexed(r) => r.len(),
        }
    }
    pub(super) fn emit<C: PartialEq>(
        &mut self,
        k: usize,
        info: impl Fn(usize) -> Info<C>,
        copy: impl FnMut(usize, u64),
    ) {
        match self {
            Self::Direct(n) => send(0..*n, info, copy),
            Self::SingleSorted(r) => send(r.iter().copied(), info, copy),
            Self::Indexed(r) => emit(&mut r[k], info, copy),
        }
    }
}

fn emit<C: PartialEq>(
    run: &mut [usize],
    info: impl Fn(usize) -> Info<C>,
    copy: impl FnMut(usize, u64),
) {
    if run.len() > 1 {
        run.sort_unstable_by_key(|&i| {
            let c = info(i);
            (c.0, c.1, c.2)
        });
    }
    send(run.iter().copied(), info, copy);
}

// Fold adjacent source and destination spans only within the same barrier
// interval and accounting class. Never read the next descriptor twice.
pub(super) fn send<T: Copy, C: PartialEq>(
    indices: impl Iterator<Item = T>,
    info: impl Fn(T) -> Info<C>,
    mut copy: impl FnMut(T, u64),
) {
    let mut it = indices;
    let Some(mut first) = it.next() else { return };
    let mut current = info(first);
    for i in it {
        let next = info(i);
        let (dst, src, at, off, len, ref class) = current;
        if dst == next.0
            && src == next.1
            && class == &next.5
            && at.checked_add(len) == Some(next.2)
            && off.checked_add(len) == Some(next.3)
        {
            if let Some(total) = len.checked_add(next.4) {
                // For a copy within one resource, individually valid commands
                // can form overlapping source/destination ranges when joined.
                if dst != src || at == off || at.abs_diff(off) >= total {
                    current.4 = total;
                    continue;
                }
            }
        }
        copy(first, len);
        first = i;
        current = next;
    }
    copy(first, current.4);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn joining_must_not_introduce_an_overlapping_self_copy() {
        let writes = [(1, 1, 4, 0, 4, 0), (1, 1, 8, 4, 4, 0)];
        assert_eq!(sequence(&writes, true), [vec![(0, 4), (1, 4)]]);
    }
    fn sequence(v: &[Info], fast: bool) -> Vec<Vec<(usize, u64)>> {
        let fallback = || super::copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4));
        let mut p = if fast {
            prepare(v.len(), |i| v[i])
        } else {
            Runs::Indexed(fallback())
        };
        (0..p.len())
            .map(|k| {
                let mut ops = vec![];
                p.emit(k, |i| v[i], |i, n| ops.push((i, n)));
                ops
            })
            .collect()
    }

    #[test]
    fn direct_only_for_disjoint_writes_in_emission_order() {
        let mut v = vec![
            (1, 1, 0, 0, 4, 0),
            (1, 1, 4, 4, 4, 0),
            (1, 1, 8, 8, 4, 1),
            (2, 1, 0, 0, 4, 0),
        ];
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true), [vec![(0, 8), (2, 4), (3, 4)]]);
        for bad in [
            (1, 1, 3, 4, 4, 0),
            (1, 0, 4, 4, 4, 0),
            (0, 1, 4, 4, 4, 0),
            (1, 1, 4, 4, 0, 0),
            (1, 1, u64::MAX, 4, 4, 0),
        ] {
            v[1] = bad;
            assert!(!linear(v.len(), &|i| v[i]));
        }
        assert_eq!(prepare::<usize>(0, |_| unreachable!()).len(), 0);
    }

    #[test]
    fn direct_and_indexed_emission_agree() {
        let mut seed = 391u64;
        for trial in 0..1200 {
            let mut v = vec![];
            for i in 0..trial % 97 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let d = (seed >> 60) as usize % 3;
                let pos = match trial % 4 {
                    0 => i * 8,
                    1 => ((seed >> 30) % 4) * 7,
                    2 => 0,
                    _ => (seed >> 31) % 48,
                };
                let len = if trial % 4 == 3 { 1 + seed % 20 } else { 7 };
                v.push((d, 2, pos, i * 32, len, i as usize % 2));
            }
            assert_eq!(sequence(&v, true), sequence(&v, false));
        }
    }

    #[test]
    fn direct_emission_preserves_order_and_source_gaps() {
        let mut v = Vec::new();
        for i in 0..512u64 {
            v.push((
                (i / 128) as usize,
                (i / 32) as usize,
                i * 4,
                i * 4 + i / 7,
                4,
                (i / 9) as usize % 2,
            ));
        }
        assert!(linear(v.len(), &|i| v[i]));
        assert_eq!(sequence(&v, true), sequence(&v, false));
        // A source change does not allow overlap in the same destination.
        v[32].2 = v[31].2;
        assert!(!linear(v.len(), &|i| v[i]));
    }
}

#[derive(Default)]
struct Spans(std::collections::BTreeMap<u64, u64>);

impl Spans {
    /// Whether one range holds all of `[from, to)`.
    fn covers(&self, from: u64, to: u64) -> bool {
        self.0
            .range(..=from)
            .next_back()
            .is_some_and(|(_, &end)| end >= to)
    }

    /// Whether a range shares a byte with `[from, to)`.
    fn meets(&self, from: u64, to: u64) -> bool {
        self.0
            .range(..to)
            .next_back()
            .is_some_and(|(_, &end)| end > from)
    }

    fn add(&mut self, mut from: u64, mut to: u64, scratch: &mut Vec<u64>) {
        if let Some((&a, &b)) = self
            .0
            .range(..=from)
            .next_back()
            .filter(|(_, &b)| b >= from)
        {
            from = a;
            to = to.max(b);
        }
        scratch.clear();
        scratch.extend(self.0.range(from..=to).map(|(&a, _)| a));
        for &a in scratch.iter() {
            if let Some(b) = self.0.remove(&a) {
                to = to.max(b);
            }
        }
        self.0.insert(from, to);
    }
}

#[derive(Default)]
struct GenSpans {
    gen_id: u32,
    spans: Spans,
}

// Adapted from CNF-Larp (72dadfb). Prove that each destination is written
// in ascending, disjoint spans. Different buffers may be interleaved.
// Bound the scan's per-item work and keep the existing planner for all
// other cases, including empty and overflowing spans. When `bucket_out` is
// `Some`, records each item's bucket index in `state` and returns the
// `(dst, count)` table + bucket count so the caller can O(n) scatter into
// `(dst, at)` order without sorting.
fn ordered_copies_buckets(
    items: &[(usize, u64, u64, u32)],
    state: Option<&mut Vec<u8>>,
) -> Option<([(usize, usize); 16], usize)> {
    let mut ends = [(0usize, 0u64, 0usize); 16];
    let mut used = 0;
    let mut state = state;
    if let Some(s) = state.as_deref_mut() {
        s.clear();
        s.reserve(items.len());
    }
    for &(id, at, end, _) in items {
        if end <= at || end == u64::MAX {
            return None;
        }
        let b = if let Some(pos) = ends[..used].iter().position(|(key, _, _)| *key == id) {
            if at < ends[pos].1 {
                return None;
            }
            ends[pos].1 = end;
            ends[pos].2 += 1;
            pos
        } else {
            if used == ends.len() {
                return None;
            }
            let pos = used;
            ends[pos] = (id, end, 1);
            used += 1;
            pos
        };
        if let Some(s) = state.as_deref_mut() {
            s.push(b as u8);
        }
    }
    let mut summary = [(0usize, 0usize); 16];
    for i in 0..used {
        summary[i] = (ends[i].0, ends[i].2);
    }
    Some((summary, used))
}

#[cfg(test)]
fn ordered_copies(items: &[(usize, u64, u64, u32)]) -> bool {
    ordered_copies_buckets(items, None).is_some()
}

#[cfg(test)]
fn copy_runs_core(n: usize, get: impl Fn(usize) -> (usize, u64, u64)) -> Vec<Vec<usize>> {
    match plan_runs(n, get, false) {
        Runs::Indexed(r) => r,
        Runs::Direct(m) => vec![(0..m).collect()],
        Runs::SingleSorted(r) => vec![r],
    }
}

fn plan_runs(
    n: usize,
    get: impl Fn(usize) -> (usize, u64, u64),
    sorted_single: bool,
) -> Runs {
    if n == 0 {
        return Runs::Indexed(Vec::new());
    }
    if n == 1 {
        return if sorted_single {
            Runs::Direct(1)
        } else {
            Runs::Indexed(vec![vec![0]])
        };
    }
    thread_local! {
        static COPY_RUNS_SCRATCH: std::cell::RefCell<(
            Vec<(usize, u64, u64, u32)>,
            Vec<u8>,
            Spans,
            std::collections::HashMap<usize, GenSpans>,
            Vec<u64>,
            u32,
        )> = std::cell::RefCell::new((
            Vec::new(),
            Vec::new(),
            Spans::default(),
            std::collections::HashMap::new(),
            Vec::new(),
            0,
        ));
    }
    COPY_RUNS_SCRATCH.with(|cell| {
        let (items, state, cluster_spans, run_map, scratch, gen_ctr) = &mut *cell.borrow_mut();
        items.clear();
        if items.capacity() < n {
            items.reserve(n - items.capacity());
        }
        let mut any_zero = false;
        for i in 0..n {
            let (to, at, len) = get(i);
            if len == 0 {
                any_zero = true;
            }
            items.push((to, at, at.saturating_add(len), i as u32));
        }
        if n >= 4 {
            if let Some((buckets, used)) =
                ordered_copies_buckets(items, sorted_single.then_some(state))
            {
                if !sorted_single {
                    return Runs::Indexed(vec![(0..n).collect()]);
                }
                if used == 1 {
                    return Runs::Direct(n);
                }
                // Sort the <=16 destination buckets by `dst` ascending, compute prefix
                // sums, and scatter `0..n` into `(dst, at)` order in O(n) with no sort.
                let mut order = [0usize; 16];
                for i in 0..used {
                    order[i] = i;
                }
                order[..used].sort_unstable_by_key(|&b| buckets[b].0);
                let mut offsets = [0usize; 16];
                let mut cursor = 0usize;
                for &b in &order[..used] {
                    offsets[b] = cursor;
                    cursor += buckets[b].1;
                }
                let mut only = vec![0usize; n];
                for (i, &b) in state.iter().enumerate() {
                    let slot = &mut offsets[b as usize];
                    only[*slot] = i;
                    *slot += 1;
                }
                return Runs::SingleSorted(only);
            }
        }
        // Sort by (buffer, start offset) so overlapping intervals on the same
        // buffer are contiguous connected components.
        items.sort_unstable_by_key(|&(to, at, _, _)| (to, at));

        // 0 = dropped (covered by later copies), 1 = kept & disjoint, 2 = kept & clustered.
        state.clear();
        state.resize(n, 1);
        let mut any_clustered = false;
        let mut kept_count = n;

        let mut start = 0usize;
        while start < n {
            let to = items[start].0;
            let mut max_end = items[start].2;
            let mut end = start + 1;
            while end < n && items[end].0 == to {
                let cur_at = items[end].1;
                if cur_at < max_end || (any_zero && cur_at <= max_end) {
                    if items[end].2 > max_end {
                        max_end = items[end].2;
                    }
                    end += 1;
                } else {
                    break;
                }
            }
            let clen = end - start;
            if clen == 1 {
                // Singleton: cannot be covered by or conflict with any other copy.
            } else if clen == 2 && !any_zero {
                let mut a = items[start];
                let mut b = items[start + 1];
                if a.3 > b.3 {
                    std::mem::swap(&mut a, &mut b);
                }
                // `a` is earlier than `b`.
                if b.1 <= a.1 && b.2 >= a.2 {
                    state[a.3 as usize] = 0;
                    kept_count -= 1;
                    // `b` is now alone in this component; stays `1` (disjoint).
                } else {
                    state[a.3 as usize] = 2;
                    state[b.3 as usize] = 2;
                    any_clustered = true;
                }
            } else if !any_zero
                && items[start].1 == items[end - 1].1
                && max_end != u64::MAX
                && items[start..end].iter().all(|item| item.2 == max_end)
            {
                // Sorted starts agree at both ends, and every write ends at
                // max_end. Only the last input write survives. The sort is
                // unstable, so take the greatest original index explicitly.
                let mut last = 0;
                for &(_, _, _, idx) in &items[start..end] {
                    state[idx as usize] = 0;
                    last = last.max(idx as usize);
                }
                state[last] = 1;
                kept_count -= clen - 1;
            } else {
                let cluster = &mut items[start..end];
                cluster.sort_unstable_by(|a, b| b.3.cmp(&a.3));
                cluster_spans.0.clear();
                let mut survivors = 0usize;
                let mut last_survivor = 0usize;
                for &(_, at, end_at, idx) in cluster.iter() {
                    if !cluster_spans.covers(at, end_at) {
                        cluster_spans.add(at, end_at, scratch);
                        survivors += 1;
                        last_survivor = idx as usize;
                    } else {
                        state[idx as usize] = 0;
                        kept_count -= 1;
                    }
                }
                if survivors >= 2 {
                    for &(_, _, _, idx) in cluster.iter() {
                        if state[idx as usize] != 0 {
                            state[idx as usize] = 2;
                        }
                    }
                    any_clustered = true;
                } else if survivors == 1 {
                    // Only one copy survived in this component: disjoint in pass 2.
                    state[last_survivor] = 1;
                }
            }
            start = end;
        }

        if kept_count == 0 {
            return Runs::Indexed(Vec::new());
        }
        if !any_clustered {
            let mut only = Vec::with_capacity(kept_count);
            if sorted_single && !any_zero {
                // `items` is sorted by `(to, at)` and every component has at most
                // one survivor, so emitting survivors in `items` order is already
                // strictly ascending in `(to, at)` and needs no second sort.
                for &(_, _, _, idx) in items.iter() {
                    if state[idx as usize] != 0 {
                        only.push(idx as usize);
                    }
                }
                return Runs::SingleSorted(only);
            }
            for (i, &st) in state.iter().enumerate() {
                if st != 0 {
                    only.push(i);
                }
            }
            return Runs::Indexed(vec![only]);
        }

        // General pass 2: only clustered copies (`state == 2`) touch `run_map`.
        // Generation tagging avoids freeing `BTreeMap`s on every run split.
        *gen_ctr = gen_ctr.wrapping_add(1);
        if *gen_ctr == 0 {
            run_map.clear();
            *gen_ctr = 1;
        }
        let mut cur_gen = *gen_ctr;
        let mut runs: Vec<Vec<usize>> = Vec::new();
        for i in 0..n {
            let st = state[i];
            if st == 0 {
                continue;
            }
            if st == 1 {
                if runs.is_empty() {
                    runs.push(Vec::new());
                }
                runs.last_mut().unwrap().push(i);
                continue;
            }
            let (to, at, len) = get(i);
            let end_at = at + len;
            let conflict = runs.is_empty()
                || run_map
                    .get(&to)
                    .is_some_and(|g| g.gen_id == cur_gen && g.spans.meets(at, end_at));
            if conflict {
                runs.push(Vec::new());
                *gen_ctr = gen_ctr.wrapping_add(1);
                if *gen_ctr == 0 {
                    run_map.clear();
                    *gen_ctr = 1;
                }
                cur_gen = *gen_ctr;
            }
            let entry = run_map.entry(to).or_default();
            if entry.gen_id != cur_gen {
                entry.spans.0.clear();
                entry.gen_id = cur_gen;
            }
            entry.spans.add(at, end_at, scratch);
            runs.last_mut().unwrap().push(i);
        }
        if run_map
            .capacity()
            .saturating_mul(std::mem::size_of::<(usize, GenSpans)>())
            > 256 * 1024
        {
            run_map.clear();
            run_map.shrink_to_fit();
        }
        Runs::Indexed(runs)
    })
}

#[cfg(test)]
mod copy_runs_tests {
    use super::*;

    #[test]
    fn repeated_copy_spans_keep_the_last_input_index() {
        let mut batch = Vec::new();
        for _ in 0..32 {
            batch.extend([(1, 12, 7), (2, 12, 7), (1, 19, 7)]);
        }
        let runs = copy_runs_core(batch.len(), |i| batch[i]);
        assert_eq!(runs, vec![vec![93, 94, 95]]);
        assert_eq!(runs, copy_runs_ref(&batch));

        // A shorter write at the same start, a partial overlap, and
        // an empty span must retain the general planner's semantics.
        for tail in [(1, 12, 5), (1, 18, 3), (1, 19, 0)] {
            batch.push(tail);
            assert_eq!(
                copy_runs_core(batch.len(), |i| batch[i]),
                copy_runs_ref(&batch)
            );
            batch.pop();
        }
    }

    fn copy_runs_ref(copies: &[(usize, u64, u64)]) -> Vec<Vec<usize>> {
        if copies.is_empty() {
            return Vec::new();
        }
        if copies.len() == 1 {
            return vec![vec![0]];
        }
        let mut later: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        let mut kept = vec![false; copies.len()];
        let mut scratch = Vec::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().rev() {
            let later = later.entry(to).or_default();
            if !later.covers(at, at + len) {
                kept[i] = true;
                later.add(at, at + len, &mut scratch);
            }
        }
        let mut runs: Vec<Vec<usize>> = Vec::new();
        let mut run: std::collections::HashMap<usize, Spans> = std::collections::HashMap::new();
        for (i, &(to, at, len)) in copies.iter().enumerate().filter(|(i, _)| kept[*i]) {
            if runs.is_empty() || run.get(&to).is_some_and(|s| s.meets(at, at + len)) {
                runs.push(Vec::new());
                run.clear();
            }
            run.entry(to).or_default().add(at, at + len, &mut scratch);
            if let Some(last) = runs.last_mut() {
                last.push(i);
            }
        }
        runs
    }

    #[test]
    fn ordered_copies_preserve_interleaved_destinations_and_reject_ambiguity() {
        let mut batch: Vec<_> = (0..256u64)
            .map(|i| ((i % 16) as usize, i / 16 * 4, 4))
            .collect();
        let check = |batch: &[(usize, u64, u64)], ordered| {
            let items: Vec<_> = batch
                .iter()
                .enumerate()
                .map(|(i, &(id, at, len))| (id, at, at.saturating_add(len), i as u32))
                .collect();
            assert_eq!(ordered_copies(&items), ordered);
            assert_eq!(
                copy_runs_core(batch.len(), |i| batch[i]),
                copy_runs_ref(batch)
            );
        };
        check(&batch, true);
        for tail in [(0, 63, 4), (0, 0, 4), (16, 64, 4), (0, 64, 0)] {
            batch.push(tail);
            check(&batch, false);
            batch.pop();
        }
        assert!(!ordered_copies(&[(0, u64::MAX - 1, u64::MAX, 0)]));
    }

    #[test]
    fn copy_runs_matches_reference_fuzz() {
        let mut seed: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let fixed: Vec<Vec<(usize, u64, u64)>> = vec![
            vec![],
            vec![(1, 0, 16)],
            vec![(1, 0, 20), (1, 0, 10), (1, 10, 10)],
            vec![(1, 5, 10), (1, 0, 10), (1, 10, 10)],
            vec![(1, 0, 10), (1, 10, 10), (1, 5, 10)],
            vec![(1, 5, 0), (1, 0, 5), (1, 5, 10)],
            vec![(1, 0, 5), (1, 5, 0), (1, 5, 10)],
            vec![(1, 0, 10), (2, 0, 10), (1, 0, 10), (3, 0, 10)],
        ];
        for case in &fixed {
            let expected = copy_runs_ref(case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fixed case failed: {case:?}");
        }
        for _ in 0..2000 {
            let n = (next() % 40) as usize;
            let bufs = 1 + (next() % 5) as usize;
            let max_off = 1 + (next() % 64);
            let mut case = Vec::with_capacity(n);
            for _ in 0..n {
                let to = 1 + (next() as usize % bufs);
                let at = next() % max_off;
                let len = if next() % 20 == 0 {
                    0
                } else {
                    1 + (next() % 16)
                };
                case.push((to, at, len));
            }
            let expected = copy_runs_ref(&case);
            let actual = copy_runs_core(case.len(), |i| case[i]);
            assert_eq!(actual, expected, "fuzz case failed: {case:?}");
        }
    }

    #[test]
    fn single_sort_matches_double_sort_fuzz() {
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut next = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for trial in 0..2000 {
            let n = (next() % 64) as usize;
            let dsts = 1 + (next() % 10) as usize;
            let srcs = 1 + (next() % 3) as usize;
            let mut v: Vec<Info<u8>> = Vec::with_capacity(n);
            for i in 0..n {
                let dst = 1 + (next() as usize % dsts);
                let src = 10 + (next() as usize % srcs);
                let at = match trial % 3 {
                    0 => (i as u64 / dsts as u64) * 8,
                    1 => (next() % 12) * 4,
                    _ => next() % 64,
                };
                let len = if next() % 20 == 0 { 0 } else { 1 + (next() % 12) };
                let off = if next() % 2 == 0 { at } else { next() % 128 };
                let class = (next() % 2) as u8;
                v.push((dst, src, at, off, len, class));
            }
            let mut fast = prepare(v.len(), |i| v[i]);
            let mut slow = Runs::Indexed(copy_runs_core(v.len(), |i| (v[i].0, v[i].2, v[i].4)));
            assert_eq!(fast.len(), slow.len(), "run count mismatch on trial {trial}");
            for k in 0..fast.len() {
                let mut f_ops = Vec::new();
                let mut s_ops = Vec::new();
                fast.emit(k, |i| v[i], |i, bytes| f_ops.push((i, bytes)));
                slow.emit(k, |i| v[i], |i, bytes| s_ops.push((i, bytes)));
                f_ops.sort_unstable();
                s_ops.sort_unstable();
                assert_eq!(f_ops, s_ops, "coalesced ops mismatch on trial {trial} run {k}");
            }
        }
    }
}
