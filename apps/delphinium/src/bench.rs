//! `translate --bench`: one CSV row per program translated (time, DXIL size,
//! pipeline creation time, and what the shader asks of the GPU by kind,
//! [`shaders::emit::census`]), a summary, and `bench-diff` of two such files.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::{Context, Result, bail};
use shaders::emit::census::Census;

/// The columns before the census's.
const HEAD: [&str; 8] = [
    "key",
    "stage",
    "status",
    "translate_us",
    "pipeline_us",
    "dxil_bytes",
    "guards",
    "ir_instructions",
];
/// Columns whose values are times: noisy, compared apart from the counts
/// (`gpu_us`: the GPU timing benchmark's, `emit::buffer_tests`).
const TIMES: [&str; 3] = ["translate_us", "pipeline_us", "gpu_us"];

/// One program of a run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Row {
    /// The hash of the container's code and the program's index in it.
    pub key: String,
    pub stage: String,
    /// `emitted`, `replaced` (the counts are the translation's, the
    /// pipeline the replacement's), `ir-only` (export stage) or `failed`.
    pub status: &'static str,
    pub translate_us: u64,
    /// With `--pipelines`.
    pub pipeline_us: Option<u64>,
    pub dxil_bytes: usize,
    /// Per-lane guards of the structured program (`structure::Structured::guards`).
    pub guards: usize,
    /// Console IR instructions of the translated program.
    pub ir_instructions: usize,
    pub census: Option<Census>,
}

impl Row {
    fn line(&self) -> String {
        let mut s = format!(
            "{},{},{},{},{},{},{},{}",
            self.key,
            self.stage,
            self.status,
            self.translate_us,
            self.pipeline_us.map_or(String::new(), |n| n.to_string()),
            self.dxil_bytes,
            self.guards,
            self.ir_instructions
        );
        for v in self
            .census
            .map(|c| c.values().map(Some))
            .unwrap_or([None; Census::NAMES.len()])
        {
            s.push(',');
            if let Some(v) = v {
                write!(s, "{v}").expect("a string");
            }
        }
        s
    }
}

pub fn header() -> String {
    HEAD.iter()
        .chain(&Census::NAMES)
        .copied()
        .collect::<Vec<_>>()
        .join(",")
}

/// Writes `rows` (sorted by key) to `path`.
pub fn write(path: &Path, rows: &mut [Row]) -> Result<()> {
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    let mut out = header();
    out.push('\n');
    for r in rows.iter() {
        out.push_str(&r.line());
        out.push('\n');
    }
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

/// The summary of a run: totals by column, per-program translation times.
pub fn summary(rows: &[Row]) -> String {
    let mut s = String::new();
    let emitted: Vec<&Row> = rows.iter().filter(|r| r.census.is_some()).collect();
    let mut times: Vec<u64> = rows.iter().map(|r| r.translate_us).collect();
    times.sort_unstable();
    let at = |q: f64| {
        times
            .get(((times.len() as f64 - 1.0) * q).round() as usize)
            .copied()
            .unwrap_or(0)
    };
    let total: u64 = times.iter().sum();
    let _ = writeln!(
        s,
        "bench        {} programs ({} counted): translation {:.3} s in all, per program p50 {} us, p99 {} us, max {} us",
        rows.len(),
        emitted.len(),
        total as f64 / 1e6,
        at(0.5),
        at(0.99),
        at(1.0)
    );
    let pipelines: Vec<u64> = rows.iter().filter_map(|r| r.pipeline_us).collect();
    if !pipelines.is_empty() {
        let _ = writeln!(
            s,
            "             pipelines {} created in {:.3} s",
            pipelines.len(),
            pipelines.iter().sum::<u64>() as f64 / 1e6
        );
    }
    let bytes: usize = emitted.iter().map(|r| r.dxil_bytes).sum();
    let guards: usize = emitted.iter().map(|r| r.guards).sum();
    let ir_total: usize = emitted.iter().map(|r| r.ir_instructions).sum();
    let mut sums = [0u64; Census::NAMES.len()];
    for c in emitted.iter().filter_map(|r| r.census) {
        for (s, v) in sums.iter_mut().zip(c.values()) {
            *s += u64::from(v);
        }
    }
    let _ = write!(s, "             dxil_bytes {bytes}, guards {guards}, ir_instructions {ir_total}");
    if ir_total > 0 {
        let _ = write!(s, " (dxil/ir {:.3}x)", sums[0] as f64 / ir_total as f64);
    }
    for (name, n) in Census::NAMES.iter().zip(sums) {
        let _ = write!(s, ", {name} {n}");
    }
    s.push('\n');
    let mut worst_ratio: Vec<(f64, &Row, u32)> = emitted
        .iter()
        .filter_map(|r| {
            let insts = r.census?.instructions;
            (r.ir_instructions >= 50).then(|| (insts as f64 / r.ir_instructions as f64, *r, insts))
        })
        .collect();
    worst_ratio.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (ratio, r, insts) in worst_ratio.iter().take(5) {
        let _ = writeln!(
            s,
            "  worst ratio {:>6.2}x  {} {} ({insts} dxil / {} ir)",
            ratio, r.key, r.stage, r.ir_instructions
        );
    }
    let mut slow: Vec<&Row> = rows.iter().collect();
    slow.sort_by_key(|r| std::cmp::Reverse(r.translate_us));
    for r in slow.iter().take(5) {
        let _ = writeln!(
            s,
            "  slowest  {:>9} us  {} {}",
            r.translate_us, r.key, r.stage
        );
    }
    s
}

/// A results file: its columns, and per key the values (empty: none).
struct Table {
    columns: Vec<String>,
    rows: BTreeMap<String, Vec<String>>,
}

fn parse(text: &str) -> Result<Table> {
    let mut lines = text.lines();
    let columns: Vec<String> = lines
        .next()
        .context("an empty file")?
        .split(',')
        .map(str::to_owned)
        .collect();
    if columns.first().map(String::as_str) != Some("key") {
        bail!("not a translate --bench file (its first column is not `key`)");
    }
    let mut rows = BTreeMap::new();
    for line in lines.filter(|l| !l.is_empty()) {
        let fields: Vec<String> = line.split(',').map(str::to_owned).collect();
        rows.insert(fields[0].clone(), fields);
    }
    Ok(Table { columns, rows })
}

/// `bench-diff`: `after` against `before`, by column over the programs
/// both have, and per program the counts that changed; then the largest
/// changes of translation and pipeline time.
pub fn diff(before: &str, after: &str) -> Result<String> {
    let (a, b) = (parse(before)?, parse(after)?);
    // the numeric columns both have, in the order of `after`
    let numeric: Vec<(String, usize, usize)> = b
        .columns
        .iter()
        .enumerate()
        .filter(|(_, c)| !matches!(c.as_str(), "key" | "stage" | "status"))
        .filter_map(|(j, c)| {
            a.columns
                .iter()
                .position(|x| x == c)
                .map(|i| (c.clone(), i, j))
        })
        .collect();
    let num = |fields: &[String], i: usize| fields.get(i).and_then(|f| f.parse::<f64>().ok());
    let mut s = String::new();
    let only = |x: &Table, y: &Table| x.rows.keys().filter(|k| !y.rows.contains_key(*k)).count();
    let both: Vec<(&String, &Vec<String>, &Vec<String>)> = a
        .rows
        .iter()
        .filter_map(|(k, ra)| b.rows.get(k).map(|rb| (k, ra, rb)))
        .collect();
    let _ = writeln!(
        s,
        "programs     {} in both, {} only before, {} only after",
        both.len(),
        only(&a, &b),
        only(&b, &a)
    );
    let status = |r: &Vec<String>, t: &Table| {
        t.columns
            .iter()
            .position(|c| c == "status")
            .and_then(|i| r.get(i).cloned())
    };
    for (k, ra, rb) in &both {
        let (sa, sb) = (status(ra, &a), status(rb, &b));
        if sa != sb {
            let _ = writeln!(
                s,
                "  {k}  status {} -> {}",
                sa.unwrap_or_default(),
                sb.unwrap_or_default()
            );
        }
    }
    let _ = writeln!(
        s,
        "{:<16} {:>14} {:>14} {:>14} {:>8}",
        "column", "before", "after", "change", "%"
    );
    for (name, i, j) in &numeric {
        // over the programs with a value in both runs
        let (mut x, mut y) = (0.0, 0.0);
        for (_, ra, rb) in &both {
            if let (Some(p), Some(q)) = (num(ra, *i), num(rb, *j)) {
                x += p;
                y += q;
            }
        }
        let pct = if x == 0.0 {
            String::from("-")
        } else {
            format!("{:+.1}", (y - x) / x * 100.0)
        };
        let _ = writeln!(s, "{name:<16} {x:>14} {y:>14} {:>+14} {pct:>8}", y - x);
    }
    // per program: the counts that changed
    let mut changed = 0;
    for (k, ra, rb) in &both {
        let mut parts = Vec::new();
        for (name, i, j) in numeric
            .iter()
            .filter(|(n, ..)| !TIMES.contains(&n.as_str()))
        {
            if let (Some(p), Some(q)) = (num(ra, *i), num(rb, *j))
                && p != q
            {
                parts.push(format!("{name} {p} -> {q}"));
            }
        }
        if !parts.is_empty() {
            changed += 1;
            let _ = writeln!(s, "  {k}  {}", parts.join(", "));
        }
    }
    let _ = writeln!(s, "{changed} programs with changed counts");
    // the largest time changes
    for (name, i, j) in numeric.iter().filter(|(n, ..)| TIMES.contains(&n.as_str())) {
        let mut d: Vec<(f64, &String, f64, f64)> = both
            .iter()
            .filter_map(|(k, ra, rb)| {
                Some((num(rb, *j)? - num(ra, *i)?, *k, num(ra, *i)?, num(rb, *j)?))
            })
            .filter(|d| d.0 != 0.0)
            .collect();
        if d.is_empty() {
            continue;
        }
        d.sort_by(|p, q| q.0.abs().total_cmp(&p.0.abs()));
        let _ = writeln!(s, "largest {name} changes:");
        for (delta, k, p, q) in d.iter().take(10) {
            let _ = writeln!(s, "  {delta:>+12}  {k}  {p} -> {q}");
        }
    }
    Ok(s)
}

pub fn run_diff(before: &Path, after: &Path) -> Result<()> {
    let read =
        |p: &Path| std::fs::read_to_string(p).with_context(|| format!("reading {}", p.display()));
    print!("{}", diff(&read(before)?, &read(after)?)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(key: &str, translate_us: u64, census: Option<Census>) -> Row {
        Row {
            key: key.into(),
            stage: "Cs".into(),
            status: if census.is_some() {
                "emitted"
            } else {
                "failed"
            },
            translate_us,
            pipeline_us: None,
            dxil_bytes: census.map_or(0, |_| 1000),
            guards: 2,
            ir_instructions: 100,
            census,
        }
    }

    fn csv(rows: &[Row]) -> String {
        let mut s = header() + "\n";
        for r in rows {
            s += &r.line();
            s.push('\n');
        }
        s
    }

    #[test]
    fn rows_have_a_field_per_column() {
        let n = header().split(',').count();
        assert_eq!(n, HEAD.len() + Census::NAMES.len());
        let c = Census {
            barriers: 3,
            discards: 1,
            ..Census::default()
        };
        for r in [row("a/0", 5, Some(c)), row("b/0", 7, None)] {
            assert_eq!(r.line().split(',').count(), n, "{}", r.line());
        }
        let t = parse(&csv(&[row("a/0", 5, Some(c))])).expect("parse");
        let fields = &t.rows["a/0"];
        let at = |name: &str| &fields[t.columns.iter().position(|c| c == name).expect(name)];
        assert_eq!(
            (
                at("barriers").as_str(),
                at("discards").as_str(),
                at("pipeline_us").as_str()
            ),
            ("3", "1", "")
        );
    }

    #[test]
    fn summary_totals_the_counted_programs() {
        let c = Census {
            barriers: 2,
            loops: 1,
            ..Census::default()
        };
        let s = summary(&[
            row("a/0", 100, Some(c)),
            row("b/0", 300, Some(c)),
            row("c/0", 200, None),
        ]);
        assert!(s.contains("3 programs (2 counted)"), "{s}");
        assert!(s.contains("p50 200 us, p99 300 us, max 300 us"), "{s}");
        assert!(
            s.contains(", barriers 4,") && s.contains(", loops 2,"),
            "{s}"
        );
        assert!(s.contains("guards 4"), "{s}");
    }

    #[test]
    fn diff_totals_over_programs_in_both_and_lists_changed_counts() {
        let before = Census {
            barriers: 2,
            ballots: 1,
            ..Census::default()
        };
        let after = Census {
            barriers: 1,
            ballots: 1,
            ..Census::default()
        };
        let a = csv(&[
            row("a/0", 100, Some(before)),
            row("b/0", 50, Some(before)),
            row("gone/0", 9, Some(before)),
        ]);
        let b = csv(&[
            row("a/0", 80, Some(after)),
            row("b/0", 50, Some(before)),
            row("new/0", 9, None),
        ]);
        let d = diff(&a, &b).expect("diff");
        assert!(d.contains("2 in both, 1 only before, 1 only after"), "{d}");
        let line = |name: &str| {
            d.lines()
                .find(|l| l.starts_with(&format!("{name} ")))
                .unwrap_or_else(|| panic!("{name}: {d}"))
                .split_whitespace()
                .collect::<Vec<_>>()
        };
        assert_eq!(line("barriers")[1..], ["4", "3", "-1", "-25.0"]);
        assert_eq!(line("ballots")[1..], ["2", "2", "+0", "+0.0"]);
        assert_eq!(line("translate_us")[1..], ["150", "130", "-20", "-13.3"]);
        // `a/0`'s barriers changed; `b/0` changed nothing; times are not counts
        assert!(d.contains("  a/0  barriers 2 -> 1\n"), "{d}");
        assert!(!d.contains("  b/0  "), "{d}");
        assert!(d.contains("1 programs with changed counts"), "{d}");
        assert!(d.contains("-20  a/0  100 -> 80"), "{d}");
    }

    #[test]
    fn diff_reports_status_changes_and_refuses_other_files() {
        let a = csv(&[row("a/0", 1, None)]);
        let b = csv(&[row("a/0", 1, Some(Census::default()))]);
        assert!(
            diff(&a, &b)
                .expect("diff")
                .contains("  a/0  status failed -> emitted")
        );
        assert!(diff("x,y\n", &b).is_err());
        assert!(diff("", &b).is_err());
    }
}
