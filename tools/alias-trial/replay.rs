use super::{Kind, One, PAGE, Rule, common, extent, pack, plan};
use std::io::{Error, ErrorKind, Result};
fn invalid() -> Error {
    Error::new(ErrorKind::InvalidData, "invalid alias snapshot")
}
fn number(s: Option<&str>) -> Result<usize> {
    s.ok_or_else(invalid)?.parse().map_err(|_| invalid())
}
fn read(input: &str) -> Result<(Vec<One>, usize, Vec<plan::Life>)> {
    let mut lines = input.lines();
    let count = number(lines.next().and_then(|l| l.strip_prefix("alias-v1 ")))?;
    if count > 4096 || count == 0 {
        return Err(invalid());
    }
    let mut private = 0;
    let mut rs = vec![];
    let mut life = vec![];
    for _ in 0..count {
        let mut fields = lines.next().ok_or_else(invalid)?.split_whitespace();
        let kind = fields.next().ok_or_else(invalid)?;
        let start = number(fields.next())?;
        let bytes = number(fields.next())?;
        let size = number(fields.next())?;
        if start >= PAGE
            || (bytes == 0 && kind != "X")
            || bytes > 1 << 34
            || size == 0
            || size > 1 << 34
        {
            return Err(invalid());
        }
        let count = if bytes == 0 {
            0
        } else {
            (start + bytes).div_ceil(PAGE)
        };
        let pages = (0..count)
            .map(|_| number(fields.next()))
            .collect::<Result<Vec<_>>>()?;
        let interval = if let Some(s) = fields.next() {
            let a = number(Some(s))?;
            let b = number(fields.next())?;
            if a >= b || fields.next().is_some() {
                return Err(invalid());
            }
            Some((a as u64, b as u64))
        } else {
            None
        };
        if !matches!(kind, "B" | "T" | "F" | "P" | "X") {
            return Err(invalid());
        }
        if kind == "X" || pages.contains(&0) || !size.is_multiple_of(PAGE) {
            private += size;
            continue;
        }
        rs.push(One {
            start,
            bytes,
            size,
            pages,
            kind: match kind {
                "B" => Kind::Buffer,
                "F" => Kind::FloatUav,
                "P" => Kind::PackedTarget,
                _ => Kind::Other,
            },
        });
        life.push(interval);
    }
    if lines.next().is_some() {
        return Err(invalid());
    }
    Ok((rs, private, life))
}

// Adjacent in both textures' virtual order. Physical IDs are opaque.
fn adjacency(rs: &[One], common: &[Vec<usize>]) -> (usize, usize) {
    use std::collections::{HashMap, HashSet};
    let mut owners: HashMap<(usize, usize), HashSet<usize>> = HashMap::new();
    let mut shared = 0;
    let mut adjacent = HashSet::new();
    for (i, r) in rs
        .iter()
        .enumerate()
        .filter(|(_, r)| r.kind != Kind::Buffer)
    {
        shared += (0..i)
            .filter(|&j| rs[j].kind != Kind::Buffer && common[i][j] > 0)
            .count();
        for (k, pair) in r.pages.windows(2).enumerate() {
            if r.span(k) != (0, PAGE) || r.span(k + 1) != (0, PAGE) {
                continue;
            }
            let previous = owners.entry((pair[0], pair[1])).or_default();
            if previous.insert(i) {
                adjacent.extend(previous.iter().filter(|&&j| j != i).map(|&j| (i, j)));
            }
        }
    }
    (shared, adjacent.len())
}

#[test]
fn same_order_only() {
    let (rs, ..) = read("alias-v1 5\nT 0 196608 196608 1 9 3\nT 0 196608 196608 1 9 3\nT 0 131072 131072 9 1\nT 1 131071 131072 1 9\nB 0 131072 131072 1 9").unwrap();
    assert_eq!(adjacency(&rs, &common(&rs)), (6, 1));
}

pub fn run(path: &str) -> Result<()> {
    let (rs, private, life) = read(&std::fs::read_to_string(path)?)?;
    let c = common(&rs);
    let (shared, adjacent) = adjacency(&rs, &c);
    println!(
        "Texture pairs sharing bytes: {shared}, including {adjacent} sharing consecutive full pages in the same order"
    );
    let baseline = rs.iter().map(|r| r.size).sum::<usize>();
    let (tiles, cap, timed) = plan::compare(&rs, &c, &life);
    println!(
        "{path}: {} modeled, {:.2} MiB excluded and kept private, {} lifetime annotations",
        rs.len(),
        private as f64 / 1048576.,
        life.iter().flatten().count()
    );
    for (label, n) in [
        ("Private", baseline),
        (
            "Vodka placed fallback",
            extent(&rs, &pack(&rs, &c, Rule::Vodka)),
        ),
        ("Tiles", tiles),
        ("Tiles + capped textures (unsafe estimate)", cap),
        ("Tiles + lifetime reuse", timed),
    ] {
        println!(
            "{label}: {:.2} MiB, {:.2} MiB saved",
            (n + private) as f64 / 1048576.,
            (baseline - n) as f64 / 1048576.
        );
    }
    Ok(())
}

#[test]
fn reject_short_or_unknown() {
    for row in [
        "B 0 65537 131072 1",
        "B 0 65536 65536 1 3 3",
        "Z 0 1 65536 1",
        "B 65536 1 65536 1",
    ] {
        assert!(read(&format!("alias-v1 1\n{row}")).is_err())
    }
    let (rs, n, l) =
        read("alias-v1 3\nX 0 8 65536 2\nB 0 65536 65536 0\nT 0 8 65536 2 0 5").unwrap();
    assert_eq!(n, 2 * PAGE);
    assert_eq!(rs.len(), 1);
    assert_eq!(l, [Some((0, 5))]);
}
