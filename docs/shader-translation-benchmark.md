# Shader translation benchmark

Measures the translated shaders, for before/after numbers on translator
changes. It reads your own game's shader files; keep the results files out
of the repository (they are named by your shaders' hashes).

```text
cargo build --release -p delphinium
target\release\delphinium.exe translate --jobs 1 --pipelines --bench before.csv <game folder>
(change the translator, build again)
target\release\delphinium.exe translate --jobs 1 --pipelines --bench after.csv <game folder>
target\release\delphinium.exe bench-diff before.csv after.csv
```

Leave out the folder to use `DELPHINIUM_GAME_DIR`; pass the same one both times.
Each row is one program, by the hash of its code (`<hash>/<index>`):
translation time through emission (`translate_us`; `--jobs 1` keeps the
other workers out of it), DXIL bytes, per-lane guards of the structured
program, root signature and pipeline creation time (`pipeline_us`, with
`--pipelines`), and the emitted DXIL's operations by kind
(`shaders::emit::census`): group barriers, wave ballots, lane reads and
reductions, conditional branches, loops and their iteration bounds, buffer,
texture, constant and group shared memory accesses, atomics and discards.
Programs replaced by `shader_replace` keep the translation's counts. The
run also prints totals and the slowest programs.

Pipeline times are first compiles only while the driver's shader caches are
off: with `--bench`, `translate` turns them off for the run where Windows
allows it (Developer Mode) and says whether it could. Otherwise a pipeline
compiled before is timed as a cache hit.

`bench-diff` prints the column totals over the programs both runs have, the
programs whose counts changed, status changes, and the largest translation
and pipeline time changes. Counts are exact; times are noise below a few
percent, so repeat a run before trusting a small time change.

GPU execution time of synthetic console programs (a loop of ALU work, the
same under per-lane guards, wave64 forms and a wave64 ballot on a 32-lane
host), on the hardware adapter:

```text
cargo test --release -p shaders gpu_time_patterns -- --ignored --nocapture
```

It prints each pattern's time a dispatch and census, and writes
`%TEMP%\shaders-gpu-bench.csv`, which `bench-diff` compares as well. Real
game compute shaders are not timed: they need the game's bindings and data.
