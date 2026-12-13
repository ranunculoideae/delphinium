use super::{Kind, One, PAGE, Rule, cap};
use std::collections::{HashMap, HashSet};

// Each full buffer page names one tile. Never merge padding, holes, or repeated pages
// within one resource. Count the latter as private until their intent is established.
fn tiled_buffers(rs: &[One]) -> (usize, Vec<Vec<usize>>) {
    let mut slots = HashMap::new();
    let mut maps = vec![vec![]; rs.len()];
    let mut private = 0;
    for (r, map) in rs
        .iter()
        .zip(&mut maps)
        .filter(|(r, _)| r.kind == Kind::Buffer)
    {
        if r.start != 0
            || r.bytes != r.size
            || r.pages.iter().collect::<HashSet<_>>().len() != r.pages.len()
        {
            private += r.size;
            continue;
        }
        for &id in &r.pages {
            let next = slots.len();
            map.push(*slots.entry(id).or_insert(next));
        }
    }
    (private + slots.len() * PAGE, maps)
}

// A candidate start cannot move right through an excessive overlap until the
// previous allocation has at most 'limit' bytes left. Process constraints in
// ascending order of the first forbidden start so a move never invalidates an earlier decision.
fn place(rs: &[One], order: &[usize], limit: impl Fn(usize, usize) -> usize) -> Vec<usize> {
    let mut placed = Vec::<(usize, usize, usize)>::new();
    let mut offsets = vec![0; rs.len()];
    for &i in order {
        let mut forbidden = vec![];
        for &(lo, hi, j) in &placed {
            let allowed = limit(i, j);
            if allowed < rs[i].size.min(hi - lo) {
                forbidden.push((lo + allowed, hi - allowed));
            }
        }
        forbidden.sort_unstable();
        let mut at = 0;
        for (until, after) in forbidden {
            if at + rs[i].size <= until {
                break;
            }
            at = at.max(after.next_multiple_of(PAGE));
        }
        offsets[i] = at;
        placed.push((at, at + rs[i].size, i));
    }
    offsets
}

// Half-open intervals on a common timeline, including all queues. Only supply
// an interval if the resource is fully initialized and any previous use has
// completed before its first write. A static snapshot cannot establish this.
pub type Life = Option<(u64, u64)>;
pub fn compare(rs: &[One], common: &[Vec<usize>], life: &[Life]) -> (usize, usize, usize) {
    assert_eq!(rs.len(), life.len());
    let (buffers, maps) = tiled_buffers(rs);
    let mut inverse = HashMap::new();
    for (r, map) in rs.iter().zip(maps) {
        if !map.is_empty() {
            assert_eq!(map.len(), r.pages.len())
        }
        for (slot, &id) in map.into_iter().zip(&r.pages) {
            assert_eq!(*inverse.entry(slot).or_insert(id), id);
        }
    }
    let textures: Vec<_> = (0..rs.len())
        .filter(|&i| rs[i].kind != Kind::Buffer)
        .collect();
    let limit = |i: usize, j: usize| cap(&rs[i], &rs[j], common[i][j], Rule::Vodka);
    let disjoint = |i: usize, j: usize| matches!((life[i],life[j]),(Some((a,b)),Some((c,d))) if a<b && c<d && (b<=c || d<=a));
    let extent = |p: &[usize]| {
        buffers
            + textures
                .iter()
                .map(|&i| p[i] + rs[i].size)
                .max()
                .unwrap_or(0)
    };
    // Try address, descending size and first backing page. None of these orders
    // proves resource lifetime. They only affect fragmentation.
    let mut order = textures.clone();
    let mut capped = place(rs, &order, limit);
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(rs[i].size), i));
    let timed = place(
        rs,
        &order,
        |i, j| if disjoint(i, j) { usize::MAX } else { 0 },
    );
    for by_page in [false, true] {
        if by_page {
            order.sort_by_key(|&i| rs[i].pages[0]);
        }
        let trial = place(rs, &order, limit);
        if extent(&trial) < extent(&capped) {
            capped = trial
        }
    }
    for (k, &i) in textures.iter().enumerate() {
        for &j in &textures[..k] {
            let overlap = |p: &[usize]| {
                (p[i] + rs[i].size)
                    .min(p[j] + rs[j].size)
                    .saturating_sub(p[i].max(p[j]))
            };
            assert!(overlap(&capped) <= limit(i, j));
            assert!(overlap(&timed) == 0 || disjoint(i, j));
        }
    }

    (
        buffers + textures.iter().map(|&i| rs[i].size).sum::<usize>(),
        extent(&capped),
        extent(&timed),
    )
}

#[test]
fn lifetime_requires_full_order() {
    let mut a = One::full(vec![1, 2, 3, 4]);
    a.kind = Kind::Other;
    let mut b = One::full(vec![4, 5, 6, 7]);
    b.kind = Kind::Other;
    let rs = [a, b];
    let c = super::common(&rs);
    let trial = |x, y| compare(&rs, &c, &[x, y]);
    assert_eq!(trial(None, None), (8 * PAGE, 7 * PAGE, 8 * PAGE));
    assert_eq!(trial(Some((0, 4)), Some((4, 6))).2, 4 * PAGE);
    for x in [None, Some((1, 5)), Some((1, 1)), Some((5, 1))] {
        assert_eq!(trial(x, Some((4, 6))).2, 8 * PAGE);
    }
}
#[test]
fn offsets_and_partial_pages() {
    let mut rs = [
        One::full(vec![1, 2, 3]),
        One::full(vec![3, 1]),
        One::full(vec![4, 4]),
    ];
    let (n, m) = tiled_buffers(&rs);
    assert_eq!(n, 5 * PAGE);
    assert_eq!(m[1], [2, 0]);
    assert!(m[2].is_empty());
    rs[1].bytes -= 1;
    assert_eq!(tiled_buffers(&rs).0, 7 * PAGE);
}
