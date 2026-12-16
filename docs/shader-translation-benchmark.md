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
Programs replaced by `shader_replace` keep the translation's counts. Export
stages (`Es`) that reach structured IR have status `ir-only`. The benchmark
does not request separate DXIL for them. The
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

### Sine and cosine

The dependent loops measure sine, cosine and their sum with a shared
argument. Each loop begins at half a turn and feeds its result back as
the next argument. The time includes loop overhead.

A Linux AMD comparison on RADV through vkd3d-proton used these bodies
with 256 iterations, 512 groups of 64 lanes and eight dispatches per
batch. Times in microseconds are medians of eight samples per variant
in A B B A process order. Each sample took the fastest of three batches.

| Body | Existing translation | Quarter-turn polynomial |
| --- | ---: | ---: |
| Sine | 323.42 | 417.44 |
| Cosine | 324.23 | 328.33 |
| Sine plus cosine | 486.74 | 653.25 |

The experimental polynomial reduced turns to a signed quarter-turn
interval and used fused multiply-adds for the residual. In a separate
accuracy check with 16,000 inputs per operation, the existing translation
exceeded an absolute error of 2^-23 on 249 sine and 224 cosine inputs.
The polynomial had zero such cases, but cost 29% more time for sine
and 34% more for the pair. It also left the seed 3 mismatch in
`6e750a37b1da6949` unchanged. The general sine translation remains in use.
These timings measure dependent chains on one device. They do not
predict frame time.

### Star vertex shader on AMD

For `6e750a37b1da6949`, commit `716a4a15` fixes a twinkle phase
error. Each GPU timestamp pair compared one stream output draw of
48 vertices across 512 instances. For each of seeds 3, 7, 12 and
20, discard two warmup pairs and alternate draw order for 25
measured pairs. The percentage is the median of 100 paired changes.

| Device | Original median µs | Corrected median µs | Paired change |
| --- | ---: | ---: | ---: |
| Windows AMD | 35.52 | 60.04 | +69.1% |
| Linux AMD via Wine | 124.24 | 119.24 | −4.2% |

On Windows, widening each multiply-add in the compensated polynomial
cost 80.46 µs. Evaluating the polynomial and inverse corrections
directly in double reduced that cost. A 47.24 µs variant preserved
the colors but changed projected positions. See the
[full comparison](shader-difference-audit.md#star-projection-and-twinkle).

Commit `6188ec33` replaces the separate double multiply and add with
one double Fma in the native Windows star shader. Each pair of finite
float32 factors has an exactly representable float64 product. The
result still rounds back to float32 at the same point. The Windows
cache key changed. Wine emitted byte-identical DXIL.

On the RX 7900 XTX, the old and new shaders produced identical output
buffers for all 128 ordinary inputs. The original differences from the
console remain conditional. For timing, each draw used 48 vertices
and 512 instances. On inputs 3, 7, 12 and 20 each run alternated the
draw order for 28 pairs per input and discarded the first two pairs.

| Run | Separate operations, median µs | Fma, median µs | Median paired change |
| --- | ---: | ---: | ---: |
| 1 | 60.00 | 53.48 | −10.89% |
| 2 | 59.96 | 53.48 | −10.91% |
| 3 | 60.04 | 53.56 | −10.89% |

Fma was faster in all 312 measured pairs. The pooled medians were
60.00 and 53.48 µs. The measurements cover this isolated draw only.
