// CPU model of one mixed heap. Offsets in bytes. No D3D device or game data required.
mod plan;
mod replay;
use std::{collections::HashMap, time::Instant};
const PAGE: usize = 65536;
#[derive(Clone)]
struct One {
    // Page IDs in virtual order, first byte in first page, length and host footprint.
    pages: Vec<usize>,
    start: usize,
    bytes: usize,
    size: usize,
    kind: Kind,
}
#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Buffer,
    Other,
    FloatUav,
    PackedTarget,
}
impl One {
    fn span(&self, n: usize) -> (usize, usize) {
        (
            self.start.saturating_sub(n * PAGE),
            (self.start + self.bytes - n * PAGE).min(PAGE),
        )
    }
    fn full(pages: Vec<usize>) -> Self {
        let bytes = pages.len() * PAGE;
        Self {
            pages,
            start: 0,
            bytes,
            size: bytes,
            kind: Kind::Buffer,
        }
    }
}
fn common(rs: &[One]) -> Vec<Vec<usize>> {
    let mut spans = HashMap::<usize, Vec<(usize, usize, usize)>>::new();
    let mut c = vec![vec![0; rs.len()]; rs.len()];
    for (i, r) in rs.iter().enumerate() {
        for (n, &id) in r.pages.iter().enumerate() {
            let (lo, hi) = r.span(n);
            let group = spans.entry(id).or_default();
            for &(j, l, h) in group.iter() {
                if j != i {
                    let overlap = hi.min(h).saturating_sub(lo.max(l));
                    c[i][j] += overlap;
                    c[j][i] += overlap;
                }
            }
            group.push((i, lo, hi));
        }
    }
    c
}
#[derive(Clone, Copy, Debug, PartialEq)]
enum Rule {
    Old,
    Capped,
    Vodka,
    Aligned,
}
fn cap(a: &One, b: &One, c: usize, rule: Rule) -> usize {
    if c == 0 {
        return 0;
    }
    if rule == Rule::Old {
        return usize::MAX;
    }
    use Kind::*;
    if rule != Rule::Capped
        && matches!(
            (a.kind, b.kind),
            (FloatUav, PackedTarget) | (PackedTarget, FloatUav)
        )
        && c < a.bytes.max(b.bytes)
    {
        return 0;
    }
    let scale = |r: &One| (r.size as u128 * c.min(r.bytes) as u128 / r.bytes as u128) as usize;
    scale(a).min(scale(b))
}
// Only linear buffers have known byte layout. A host page overlap needs the same guest page
// at that relative offset. Reject opaque textures and padding in this conservative variant.
fn aligned(a: &One, b: &One, da: usize, db: usize, n: usize) -> bool {
    [a, b]
        .iter()
        .all(|r| r.kind == Kind::Buffer && r.start == 0 && r.size == r.bytes)
        && a.pages[da / PAGE..(da + n) / PAGE] == b.pages[db / PAGE..(db + n) / PAGE]
}
fn pack(rs: &[One], c: &[Vec<usize>], rule: Rule) -> Vec<usize> {
    let mut order: Vec<_> = (0..rs.len()).collect();
    order.sort_unstable_by_key(|&i| (std::cmp::Reverse(rs[i].size), i));
    if rule == Rule::Aligned {
        // The heap grows from the left. A new range that aliases anything must begin
        // at a copy of its first physical page. Keep opaque resources separate.
        order.sort_by_key(|&i| {
            rs[i].kind != Kind::Buffer || rs[i].start != 0 || rs[i].size != rs[i].bytes
        });
        let mut slots = Vec::<usize>::new();
        let mut offsets = vec![0; rs.len()];
        let mut by_page = HashMap::<usize, Vec<usize>>::new();
        let mut top = 0;
        for i in order {
            let r = &rs[i];
            if r.kind != Kind::Buffer || r.start != 0 || r.size != r.bytes {
                offsets[i] = top;
                top += r.size;
                continue;
            }
            let index = by_page
                .get(&r.pages[0])
                .and_then(|xs| {
                    xs.iter()
                        .copied()
                        .find(|&at| slots[at..].iter().zip(&r.pages).all(|(a, b)| a == b))
                })
                .unwrap_or(slots.len());
            offsets[i] = index * PAGE;
            for &id in r.pages.iter().skip(slots.len() - index) {
                by_page.entry(id).or_default().push(slots.len());
                slots.push(id);
            }
            top = slots.len() * PAGE;
        }
        return offsets;
    }
    let mut starts = vec![0; rs.len()];
    let mut ends = vec![0];
    let mut placed: Vec<(usize, usize, usize)> = vec![];
    for i in order {
        let a = &rs[i];
        let at = *ends
            .iter()
            .find(|&&at| {
                placed.iter().all(|&(l, h, j)| {
                    let first = l.max(at);
                    let n = h.min(at + a.size).saturating_sub(first);
                    n == 0 || n <= cap(a, &rs[j], c[i][j], rule)
                })
            })
            .unwrap();
        starts[i] = at;
        let end = at + a.size;
        placed.push((at, end, i));
        if let Err(k) = ends.binary_search(&end) {
            ends.insert(k, end)
        }
    }
    starts
}
fn extent(rs: &[One], p: &[usize]) -> usize {
    rs.iter().zip(p).map(|(r, x)| r.size + x).max().unwrap()
}
// Independent oracle: for each first buffer, mark the physical pages whose bytes a write to
// the second is permitted to change. Check which pages a host overwrite would actually touch.
fn audit(rs: &[One], p: &[usize], c: &[Vec<usize>]) -> [usize; 3] {
    let (mut pairs, mut excess, mut clobber) = (0, 0, 0);
    for (i, a) in rs.iter().enumerate() {
        for (j, b) in rs[..i].iter().enumerate() {
            let l = p[i].max(p[j]);
            let h = (p[i] + a.size).min(p[j] + b.size);
            if l >= h {
                continue;
            }
            pairs += 1;
            excess += usize::from(h - l > cap(a, b, c[i][j], Rule::Capped));
            if a.kind == Kind::Buffer
                && b.kind == Kind::Buffer
                && a.start == 0
                && b.start == 0
                && a.bytes == a.size
                && b.bytes == b.size
            {
                clobber += usize::from((l..h).step_by(PAGE).any(|o| {
                    !a.pages.contains(&b.pages[(o - p[j]) / PAGE])
                        || !b.pages.contains(&a.pages[(o - p[i]) / PAGE])
                }));
            }
        }
    }
    [pairs, excess, clobber]
}
fn cases() {
    let run = |rs: Vec<One>, expected: [usize; 4]| {
        let c = common(&rs);
        for (rule, n) in RULES.into_iter().zip(expected) {
            let p = pack(&rs, &c, rule);
            assert_eq!(extent(&rs, &p) / PAGE, n, "{rule:?}");
        }
    };
    let f = One::full;
    run(vec![f(vec![1, 2, 3, 4]), f(vec![4, 5, 6, 7])], [4, 8, 8, 7]);
    run(vec![f(vec![1, 2, 3, 4]), f(vec![1, 2])], [4, 4, 4, 4]);
    let rs = vec![f(vec![1, 2, 3, 4]), f(vec![3, 4])];
    let c = common(&rs);
    assert_eq!(audit(&rs, &pack(&rs, &c, Rule::Vodka), &c), [1, 0, 1]);
    for rule in RULES {
        let p = pack(&rs, &c, rule);
        let mut mem = [1, 2, 3, 4, 0, 0];
        mem[p[1] / PAGE..p[1] / PAGE + 2].fill(9);
        assert_eq!(mem[..4] == [1, 2, 9, 9], rule == Rule::Aligned);
    }
    run(rs, [4; 4]);
    run(vec![f(vec![1, 2]), f(vec![2, 1])], [2, 2, 2, 3]);
    let mut a = f(vec![1]);
    a.bytes = PAGE / 2;
    let mut b = a.clone();
    b.start = PAGE / 2;
    run(vec![a, b], [2; 4]);
    let mut x = f(vec![1, 2, 3, 4]);
    x.kind = Kind::FloatUav;
    let mut y = f(vec![1, 2]);
    y.kind = Kind::PackedTarget;
    run(vec![x, y], [4, 4, 6, 6]);
    let mut z = f(vec![1, 2]);
    z.size = 3 * PAGE;
    assert_eq!(cap(&z, &z, PAGE, Rule::Vodka), PAGE * 3 / 2);
}
const RULES: [Rule; 4] = [Rule::Old, Rule::Capped, Rule::Vodka, Rule::Aligned];
// Match the live counts and footprints in task-9083 at 17:30:39. Page order, individual
// sizes and format assignment are synthetic. Cycle through a permuted guest arena, changing
// the permutation at each wrap. Use distinct pages within each resource.
fn layout(seed: u64, chunk: usize) -> Vec<One> {
    let mut state = seed;
    let mut rand = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state as usize
    };
    let mut out = vec![];
    for (count, total, host) in [(128usize, 9975usize, 9975usize), (361, 32833, 34259)] {
        let weights: Vec<usize> = (0..count).map(|_| 1 << (rand() % 8)).collect();
        let sum = weights.iter().sum::<usize>();
        let (mut prev, mut acc) = (0, 0);
        for (k, w) in weights.into_iter().enumerate() {
            acc += w;
            let end = k + 1 + (total - count) * acc / sum;
            let extra = end * (host - total) / total - prev * (host - total) / total;
            let mut r = One::full(vec![0; end - prev]);
            r.size += extra * PAGE;
            if host != total {
                r.kind = Kind::Other;
            }
            out.push(r);
            prev = end;
        }
    }
    for i in (1..out.len()).rev() {
        out.swap(i, rand() % (i + 1));
    }
    for (buffers, range) in [(true, 0..7111), (false, 173..13510)] {
        let mut arena: Vec<_> = range.collect();
        let mut pos = arena.len();
        for r in out
            .iter_mut()
            .filter(|r| (r.kind == Kind::Buffer) == buffers)
        {
            if pos == arena.len() {
                let mut blocks: Vec<_> = arena.chunks(chunk).map(|s| s.to_vec()).collect();
                for i in (1..blocks.len()).rev() {
                    blocks.swap(i, rand() % (i + 1));
                }
                arena = blocks.concat();
                pos = 0;
            }
            let n = r.pages.len();
            let start = pos.min(arena.len() - n);
            r.pages.copy_from_slice(&arena[start..start + n]);
            pos = start + n;
        }
    }
    // Give the planner the same opaque first-encounter IDs as capture.
    let mut names = HashMap::new();
    for id in out.iter_mut().flat_map(|r| &mut r.pages) {
        let next = names.len() + 1;
        *id = *names.entry(*id).or_insert(next);
    }
    assert_eq!(names.len(), 13510);
    assert_eq!(out.iter().map(|r| r.size).sum::<usize>(), 44234 * PAGE);
    out
}
fn main() {
    cases();
    if std::env::args().len() > 1 {
        for path in std::env::args().skip(1) {
            replay::run(&path).unwrap();
        }
        return;
    }
    println!(
        "chunk seed rule heap_MiB pairs excess clobber map_us pack_us tiles_MiB capped_MiB timed_MiB"
    );
    for chunk in [13510, 128, 16] {
        for seed in 1..=12 {
            let rs = layout(seed, chunk);
            let t = Instant::now();
            let c = common(&rs);
            let map = t.elapsed().as_micros();
            // Sensitivity test only. Give every other texture a full overwrite.
            // Start a new synchronized pass at each backing conflict. Leave
            // the remaining textures private and count no reuse for them.
            let mut phase = 0;
            let mut live = std::collections::HashSet::new();
            let life: Vec<_> = rs
                .iter()
                .enumerate()
                .map(|(i, r)| {
                    if r.kind == Kind::Buffer || i % 2 == 0 {
                        return None;
                    }
                    if r.pages.iter().any(|p| live.contains(p)) {
                        phase += 1;
                        live.clear();
                    }
                    live.extend(r.pages.iter().copied());
                    Some((phase, phase + 1))
                })
                .collect();
            let (tiles, capped, timed) = plan::compare(&rs, &c, &life);
            let mib = |n: usize| n as f64 / 1048576.;
            for rule in [Rule::Old, Rule::Vodka, Rule::Aligned] {
                let t = Instant::now();
                let p = pack(&rs, &c, rule);
                let us = t.elapsed().as_micros();
                let [pairs, excess, clobber] = audit(&rs, &p, &c);
                if rule != Rule::Old {
                    assert_eq!(excess, 0)
                }
                if rule == Rule::Aligned {
                    assert_eq!(clobber, 0);
                    for (i, a) in rs.iter().enumerate() {
                        for (j, b) in rs[..i].iter().enumerate() {
                            let l = p[i].max(p[j]);
                            let h = (p[i] + a.size).min(p[j] + b.size);
                            assert!(h <= l || aligned(a, b, l - p[i], l - p[j], h - l));
                        }
                    }
                }
                println!(
                    "{chunk} {seed} {rule:?} {} {pairs} {excess} {clobber} {map} {us} {} {} {}",
                    mib(extent(&rs, &p)),
                    mib(tiles),
                    mib(capped),
                    mib(timed)
                );
            }
        }
    }
}
