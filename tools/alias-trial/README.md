# CPU alias placement trial

Run from the repository root with a recent Rust compiler.

```sh
rustc --edition 2024 -O tools/alias-trial/main.rs -o /tmp/alias-trial
/tmp/alias-trial
```

The first checks cover partial overlap, containment at different offsets, reversed order,
disjoint sub-page ranges, an incompatible float texture pair and unequal footprint scaling.
For example, writing a two-page buffer backed by C and D should leave the first two pages
of an A–D buffer intact. A cap of two pages still permits placement at offset zero.

The sweeps use the 17:30:39 sample in task-9083 for counts and sizes. The trace recorded
128 buffers covering 9,975 virtual and 7,111 distinct physical pages, plus 361 textures
covering 32,833 virtual and 13,337 distinct physical pages. Their union used 13,510
physical pages. Approximate host storage with 44,234 pages of 64 KiB each. Per-resource
sizes, page order and address order are synthetic. Each of 12 seeds runs with contiguous
backing and with runs shuffled in chunks of 128 and 16 pages. Sweep textures have opaque
formats. The float exception is exercised separately.

* Old models the placed path before c27cc0a, a single mixed heap and 64 KiB alignment.
* Vodka models the [placed path](https://github.com/skuza-oss/vodka/blob/main/crates/larp-gpu/src/poolheap.rs#L698-L737)
  with its scaled common-byte limit. No tiled mapping.
* Aligned gives textures and padded buffers private space. Whole linear buffers can
  overlap only where all corresponding physical page IDs match. It considers starts
  inside earlier buffers and can extend a matching suffix.

Each row reports heap extent, overlapping pairs, pairs exceeding the scaled cap,
and linear buffer pairs where a full write in at least one direction would overwrite
a page outside the guest intersection. That last check assumes retained data, so it
identifies a risk. The trace has no per-pass liveness, clears, barriers, or native
texture layouts. The trial cannot establish visual correctness or predict live savings.
Times are microseconds for constructing the shared overlap matrix and for packing
separately. Aligned skips the matrix internally.

## Results

Nodes 006 and 008 agreed on every non-timing column. Over 36 layouts, relative to
2,764.625 MiB without sharing, mean reductions were 1,606.7 MiB for Old, 318.1 MiB for
Vodka and 45.6 MiB for Aligned. The respective counts of buffer pairs at risk across
the 36 layouts were 704, 570 and zero. The two reference placement loops were also
checked separately against the models with identical inputs and offsets.

## Replay a game snapshot

The detailed F9 panel samples duplicate buffer tiles every 30 seconds in a normal
build. The number counts repeated physical 64 KiB pages across eligible buffers
even when no two buffers have identical page sequences. Partial, padded, incompletely
mapped and internally repeated ranges stay private.

For a replay, set an existing writable output directory before launching the game.
For example, from the repository root in PowerShell, run

```powershell
$env:DELPHINIUM_ALIAS_TRACE = (New-Item -ItemType Directory -Force target/alias-traces).FullName
```

Launch from that shell with the usual settings. Keep the detailed F9 panel open
during gameplay and scene transitions. Look for the F9 alias snapshot message.
Each successful pool scan writes a new file. The scan skips busy tables and page
maps that change between reads. It can miss short-lived objects. File output is
synchronous, so use a local drive and separate these captures from frame timing.
Remove the variable before starting another game process to disable file output.

On Linux, run the binary built above with one or more filenames.

```sh
/tmp/alias-trial target/alias-traces/pool-*.txt
```

The header is `alias-v1` followed by the resource count. Each line contains
kind, page offset, guest byte count, host allocation size, then one anonymous ID
per guest page. IDs are local to each snapshot. No game data bytes, addresses or
section pointers are stored. B denotes a buffer, T a texture, F and P the two
reference format exceptions. X entries, incomplete mappings (ID zero) and
non-page-sized allocations stay private.

## Candidate planners

Tiles assigns one slot to each distinct backing page across eligible buffers.
It preserves page order in each mapping. Textures stay private. This models
storage only. A real implementation still needs mapping fences and GPU barriers.

Capped also packs textures. It tries address order, largest first and first
backing page order. For each placed texture it excludes precisely the candidate
starts exceeding the scaled pairwise overlap limit. This allows starting inside
an earlier allocation. The resulting overlap can still hit the wrong bytes.
Never use this estimate as proof of safety.

Timed leaves textures private unless a row has two extra integers giving a
half-open lifetime on one synchronized timeline covering all queues. Only supply
these when every use is captured, any old use has retired and the next owner
fully initializes the resource before reading it. F9 does not supply this evidence.
In the synthetic sweep only, half the rows by index are considered for fully
initialized passes separated by queue joins. This is a sensitivity analysis.

The three final columns repeat the candidate heap totals in MiB for each input.
The earlier timing columns cover the reference routines only. Both nodes agreed
on every size. The table shows mean savings in MiB across 12 seeds per group.

| Guest page order | Vodka placed | Tiles | Capped | Timed, hypothetical |
|---|---:|---:|---:|---:|
| Contiguous | 690.62 | 179 | 1080.03 | 776.15 |
| 128-page runs | 226.36 | 179 | 478.95 | 793.26 |
| 16-page runs | 37.35 | 179 | 236.30 | 782.22 |
| Overall | 318.11 | 179 | 598.42 | 783.88 |

These results compare synthetic placement choices. They exclude heap granularity,
device-specific metadata, scheduling costs and any allocations outside the pool.

Replay counts pairs of modeled textures sharing any guest bytes and the subset
sharing at least two consecutive full pages in the same virtual order. IDs may
be scattered. A matching run alone says nothing about native texture layouts.
The Vodka row models only its placed fallback. Its [default tiled path on supported
GPUs](https://github.com/skuza-oss/vodka/blob/b41937665944205050d39aca516887a53b2796c9/crates/larp-gpu/src/poolheap.rs#L840-L939)
can share isolated pages.

## Streamed textures outside the alias pool

Leave detailed F9 open in a normal build. Every five seconds the log reports
live allocation bytes observed via SRVs since opening the panel, total live
streamed allocation bytes and the existing cache size. For each idle threshold
it reports mean cold bytes after each present, rebind count, estimated reload
MiB/s and the largest single-frame reload. The model counts first observation
as warm and omits never-observed textures. It changes no mappings or residency.
Cache bytes may overlap cold bytes. Missing shader-selected accesses, in-flight
work, allocation padding and heap fragmentation can all skew the estimates.

## Texture lifetimes in detailed F9

Leave detailed F9 open for at least 300 title frames plus one five-second
refresh. A normal build samples live texture objects on the overlay worker.
Busy tables are retried. The log entry `F9 texture objects` includes the
eight largest host copies and their dimensions, format and flags.

* `RT / depth` and `UAV only / other` classify primary textures by bind flags.
  Depth takes precedence over colour, then UAV. `Twins / scratch` counts
  extra plane textures and cached copy buffers. A busy copy cache is skipped.
* `In alias pool` and `Largest 3` are subsets of the primary textures.
  The live object table
  omits resources held only by outstanding commands or descriptors.
* `Idle 1/30/300f` counts bytes without a submitted list mention for at
  least that many complete frames. Windows overlap. A dash means the
  observation period is too short.
* `Reset / est. reuse` samples the previous frame. The first figure counts
  eligible graphics textures first named with a whole-resource discard or
  transition from undefined. The second subtracts the peak sum of overlapping
  first-to-last list intervals from that total. A resource stays live through
  its last list. Compute, placed and twinned resources are excluded.

This estimates ideal packing for one frame. It ignores alignment, contents
needed in later frames and reads invisible to the shim. Deferred views can
also hide an earlier use within a list. Never add idle and reuse figures
together or treat either as permission to reclaim an allocation.
