# Shader archive verification

See the [difference audit](shader-difference-audit.md) for conditional verdicts, bias measurements and open feedback checks.

The December 13 audit used the local SGD5 shader archive, the default one-million-entry heap, a maximum wave size of 64 and a single translation worker. To repeat the checks with the packaged replacements beside the executable, run each pass separately.

```text
delphinium.exe translate --jobs 1 --validate --bench archive.csv shaders.rpf
delphinium.exe translate --jobs 1 --pipelines shaders.rpf
shader-verification.exe shaders.rpf 381ef16494cc782d
```

## Program coverage

Of 26,503 containers, 614 were duplicates. Each of the remaining 25,889 has host DXIL. The 195 additional export programs contribute to geometry programs and have no separate host pipeline.

| Stage | Validated translations used | Packaged replacements |
| --- | ---: | ---: |
| Vertex | 2,191 | 0 |
| Pixel | 12,052 | 4 |
| Geometry | 195 | 0 |
| Mesh | 8,765 | 0 |
| Compute | 2,587 | 95 |
| Total | 25,790 | 99 |

Five shadow compute programs failed ordinary emission because a descriptor was read only as data. All five used standalone replacement interfaces. Both Windows D3D12 on the RX 7900 XTX and Linux Wine with VKD3D-Proton on RADV Raphael created all 99 replacement pipelines. This checks driver acceptance. Output comparisons require a dispatch or draw.

The full Windows and Linux passes each created 14,442 vertex, pixel and geometry pipelines, 2,682 compute pipelines and 8,765 mesh pipelines. All 25,889 unique programs reached pipeline creation successfully on each device. The full passes used an earlier snapshot. The sparse pixel changes below and the subsequent ray-tracing fixes have separate checks.

### Checking the implementation selected by default

Use one archive inventory (one hex key per line, optional tab-separated metadata)
and separate `shader-diff --resume` results for translations and hand replacements.
Use `--hand` against the console interpreter for the latter. Leave a pending
batch file empty. The ray tracing table supplies scene and heap comparisons.

```sh
python3 tools/shader_paths.py inventory.tsv windows.tsv linux.tsv docs/shader-replacements-windows.tsv docs/shader-replacements-linux.tsv docs/shader-ray-tracing-amd.tsv shaders/replace > target/shader-paths.tsv
```

Each device gets one row per key. The translation column stays visible when
a replacement is selected. A missing replacement comparison stays pending.
Weak or empty scene coverage leaves the shader unresolved, including when
only the required heap run is weak. Exit status 0 requires exact agreement
on compared words everywhere. This checks recorded comparisons only.
Confirm the archive, sources and build options before reusing results.
The ray tracing table includes the December 14 Linux replay. Windows includes the December 15 full-resolution, checkerboard and one-in-eight temporal shadow replays.

The Windows replacement table starts with the two Poisson-disc shadow
filters. Both devices ran the same DXIL. The SHA-256 hashes are
`d947efa9a7cf381b218a475effd51746ab3f9adde32ec961c253530322f6968c`
for `b1eb5db361c10621` and
`f714bd5ef70067432c16cd4fbcd5ba718116f08de5554238bbae855fb359a1f8`
for `c07823591d4c66c0`. Windows ran seeds 1–4 and 33554433–33554436
individually under a 256 MiB process budget. Only the directed inputs
changed output. Each filter matched 256 written words on both devices.

Windows also matched 5,440 words in the handwritten ray-traced shadow
classifier and 8,596 in the raster classifier. Each ran the same eight
seeds as the Poisson-disc filters. The four directed inputs accounted
for all written words. Windows also passed the separate
[full option sweep](shader-difference-audit.md#ray-traced-shadow-classification)
for the ray-traced classifier. Ray-query scene tests are tracked separately.

Four more Windows replacements matched on seeds 1–4. The underwater mask
matched 89 words, cloud density 1,600 and low-mask upscale 768. Water
transmission tile generation matched 227 words with 15 exclusions.
WARP and Linux AMD produced the same records in a different append order
from their references. Keep the Linux result conditional.

When replaying with `--hand`, copy any accompanying `.user` binding file
alongside the DXIL. Omitting it caused 767 of 768 words to differ in
the low-mask upscale test. The table uses the corrected replays for
both upscale and cloud density.

The two luminance histogram replacements matched on Windows AMD
on eight inputs each. The ordinary variant `647d1f745d5a8a3a` wrote
74 words and depth-weighted `e622b718b6d9b057` wrote 68. Neither
needed approximations or exclusions. The Linux runs covered 260
inputs per shader. Both devices used identical DXIL for each key.

The replacement for water histogram `6d3ba582b26aca9e` matched
515 written words on Windows AMD on seeds 1–4 without drops,
approximations or host variation. The Linux row covers 64 inputs.

Eleven further replacements matched 19,740 words per device across
seeds 1–4 with no drops, exclusions or variation between Windows runs.
These include both shallow water filters, the simulation update and
dynamic foam. Hair tile classification `bfad8c6743ac5977` initially
covered six words on Windows and five on Linux. Replaying seeds 1–4
with identical DXIL and binding files on December 15 matched six words
on both AMD devices without exclusions or host variation. The same
paired test matched 515 words for the water histogram on each device.
The ray tile sorter also stays open on Windows because 63 words varied
between runs.

On December 14 the default sources included 40 replacements
outside the 64 ray tracing scene tests. The Linux table records RADV Raphael
through Wine and VKD3D-Proton, using DXC shader model 6.6, HLSL 2021, O3,
one million views and the build's fused multiply-add processing. Runs used
`--card-wide` and four starting seeds, with additional inputs recorded per row.
Archive names replace the standalone filenames in the table.

All 40 have comparable writes on Linux. Of these, 29 matched exactly on
compared words, six needed float tolerance, three differed in append order
and two needed unfused arithmetic. The two projected decal resolves were rebuilt
after the color preservation change and replayed with the inputs from
`aaf8ed15`. Each wrote 2,048 words in eight inputs. Of these, 256 needed
float tolerance and 128 matched the unfused replay. Neither dropped an
input or excluded a word. See the [feedback test](shader-difference-audit.md#projected-decal-color-feedback).
The RT classification translation and replacement each matched 5,440
words. The replacement passed a separate check of every 16-bit tile
word and all 16 combinations of class options. See the [timings and
test conditions](shader-difference-audit.md#ray-traced-shadow-classification).
The raster classification translation and replacement each matched
8,596 words over eight inputs. The directed cases place 1, 64, 65 and
1,101 tiles into class lists with disjoint ranges for each group. The
sprite light atlas replacement matched all packed colors and needed
float tolerance on 39 of the 1,024 words across both formats. See the
[packed output checks](shader-difference-audit.md#packed-atlas-and-tile-outputs).
The table includes a later Linux replay of the optimized ray tile sorter
described below.
Both Poisson denoisers matched all 256 words each with the directed atlas
inputs in `2f00c0bc`. The four cases cover direct copies and radii 1, 7 and 12
for an 8×8 tile or two adjacent 4×8 tiles. The water histogram replacement
`6d3ba582b26aca9e` matched 6,551 words across 64 seeds even though its
translation differed. Windows replacement comparisons for this batch are pending.

The subsurface scattering cases in `f80380d0` exercise four mip levels.
The full and half prefilters matched exactly on 5,478 and 1,383 words.
The translated dilation passes rounded 1,300 of 2,112 and 344 of 572 words
downward respectively. The maximum absolute difference was 1.19e-7.
This was a reciprocal approximation. The masks prevent newly filled pixels
from contributing on a repeat with the same mask. Both replacements keep
the console addition order and use a table of reciprocals. All 2,684 words
matched exactly. An additional 12 masks per variant across four tiles each
produced no mismatches or reported races.

For dilation the following Linux AMD timings are medians in microseconds
per 64-tile dispatch. Each mask had 64 measured pairs across four runs,
alternating order, with 40 dispatches and UAV barriers per measurement.
Fully occupied tiles return without filling any pixels and cost about
1.3 µs more per dispatch. The in-game mix of masks is unknown.

| Occupied pixels | Full translation | Full replacement | Half translation | Half replacement |
|---|---:|---:|---:|---:|
| Left half | 23.10 | 19.40 | 7.99 | 6.57 |
| Alternate columns | 63.05 | 43.64 | 15.91 | 13.03 |
| Random 1/8 | 61.23 | 41.06 | 14.89 | 12.38 |
| Random 7/8 | 57.35 | 34.28 | 13.71 | 9.43 |
| Random 1/2 | 68.02 | 42.48 | 16.10 | 12.59 |
| All | 6.54 | 7.82 | 2.55 | 3.89 |

The projected decal cases use an empty tile, an out-of-range decal, a
back-facing decal and a front-facing one. The scalar shader keeps both
nearby cases with bits 0 and 65 set. The vector shader rejects the
back-facing case and retains the front-facing one. Both translations
and both replacements matched the console on every directed input
(18 scalar and 19 vector words). The vector runs dropped two of the
four ordinary inputs. These cases exercise typed indices and float3
positions. Packed indices and quantized positions remain untested here.

### Rebuilt replacement package

After adding the water histogram, the archive split became 25,789 translations and 100 default replacements. A single-worker rebuild produced 100 default binaries, 100 for the wider heap, two wave32 binaries and 14 profiling or vendor variants. The water histogram binary matched the measured build byte for byte.

Replaying the 100 affected archive records with the rebuilt default package created 96 compute and four pixel pipelines on each AMD system. Both loaders selected all 100 replacements, including the five standalone interfaces, with none refused or missing. The Windows run peaked at 2,022 MB. Two further runs on each system created the same 100 pipelines per run. The wide-heap run selected all 100 binaries for 2,097,152 descriptors. For the wave32 run, the harness forced the wave limit after device setup and checked the effective setting. The loader selected the wave32 shadow binaries for `4e816e1ef600ddcf` and `07c93bfb77fecebb` and the 98 default binaries for the other programs. These checks cover selection and pipeline creation. They exclude the separate DXIL validator, output comparisons and the 14 profiling or vendor variants.

### Visible meshlet counts

The default replacement for `f953c90d606f02be` brings the split to 25,788 translations and 101 replacements. Both AMD loaders selected the packaged shader and created a pipeline with each heap size. The default binary matched the timed binary byte for byte.

The console adds zero for unmarked records. The replacement skips those atomics. At 1,024 records and above it sums marked contributions within each wave before updating the batch counter. All eight standard inputs agreed on both systems. A separate check used 31, 64, 127, 256, 512, 1,024, 2,048 and 4,096 records, including a 13-byte stride at 127. The ordinary comparison excluded six words. An independent CPU sum checked the entire counter buffer after every dispatch, including those words. All 24 readbacks per system matched across the translation and two replacement runs.

For each timing round, GPU timestamps covered 64 dispatches after four warmups at each size. Summing the eight per-size times and averaging the two replacement runs within each round gave a median paired reduction of 16% on Windows (five of six rounds faster) and 26% on Linux (seven of ten). The translation ran first. Timings were noisy under concurrent verification and some small batches regressed. These synthetic results do not measure frame time.

## First complete Linux comparison inventory

On December 14, every unique program had a recorded shader-diff outcome on Linux. At the same checkpoint Windows had 11,334 outcomes. These counts combine batches from multiple revisions and targeted reruns. The baseline used four seeds with `--card-wide`. Some reruns used additional seeds or directed inputs. The inventory counts one outcome per archive key. The [separate ray-tracing checks](#ray-tracing) overlap this inventory and should not be added to the totals.

| Linux outcome | Programs |
| --- | ---: |
| Exact on compared words | 12,058 |
| Conditional agreement | 12,898 |
| No output coverage | 694 |
| Skipped | 135 |
| Output mismatch | 58 |
| Loop cut short | 21 |
| Failed | 18 |
| Host results varied | 7 |
| Total | 25,889 |

Conditional agreement includes float approximations, signed zeros, append ordering and alternate arithmetic evaluations. Even an exact result can exclude race-dependent words or drop invalid inputs. For example, the final pixel program `916db01abc2dc409` wrote 6,144 words over four seeds with none dropped. Of those words, 543 needed float tolerance, so it counts as conditional. A complete inventory still leaves 933 programs outside both agreement categories.

### December 14 follow-up

At 01:30 Eastern, Linux had 12,173 exact results and 13,001 conditional agreements. This left 715 programs outside those categories, including 534 without output coverage, 94 skipped, 48 mismatches, 21 loop cuts, 12 failures and six with varying host results. The counts include directed reruns on multiple revisions. Windows had recorded 14,412 outcomes, including 6,277 exact and 7,332 conditional agreements. Twenty mismatches appeared on both systems in the preceding 14,403-program Windows snapshot.

### Readback memory

Shader-diff now shares read-only inputs between the interpreter and GPU results. It uploads writable resources first, allowing the readback buffer to reuse their offsets. Root UAVs, UAV views, stream output, mesh capture and pixel targets still get read back. A 15-program control set covering compute, vertex, mesh and pixel stages produced unchanged reports on both AMD systems.

Seven memory-heavy pedestrian decal programs ran twice per build under Wine on Linux with four seeds and `--card-wide`. Both orders produced identical result files. The table gives peak resident memory of the Wine process and elapsed time for the whole batch. These timings include the reference interpreter and driver overhead. Concurrent verification made the timings variable.

| Run order | Previous peak (MiB) | Shared inputs (MiB) | Previous time (s) | Shared inputs (s) |
| --- | ---: | ---: | ---: | ---: |
| Previous first | 1,843 | 1,505 | 262.13 | 216.22 |
| Shared inputs first | 1,845 | 1,491 | 209.50 | 201.79 |

The seven keys were `18a3279fac7da265`, `194d45c8b20206cd`, `2c8d93581b68421b`, `50db13ed40b2c635`, `5c844ce2c99fbab6`, `9e901d763c784717` and `ddea93c449ad66e8`. Under the Windows 3 GiB job limit, two completed, two timed out on WARP and three still failed to allocate memory.

## Explicit mip levels in blits

Seven blit programs used the same 4× anisotropic immediate sampler with a 2D `image_sample_l`. The instruction supplies a level without directional gradients. The translation now uses trilinear filtering for this combination. Gradient-based uses of that sampler keep anisotropy. The verifier also requests isotropic filtering when it constructs synthetic gradients for explicit levels. Its independent tap model and acceptance thresholds are unchanged.

For `7d4cb33cb7bd4d6b`, the initial seed differed in 94 words. Changing the translation alone left one difference. With the sampler probe corrected too, Windows and Linux AMD each compared 21,504 words over 12 seeds per shader, with no dropped inputs or excluded words. The three exact results were `7d4cb33cb7bd4d6b`, `d1bea54c3885055c` and `618a9eb51df0501d`. The four conditional results were `c982aeadab257444`, `267781e250904316`, `7af3b6ceb47e7780` and `057cf0cca3aa7fbc`, with 951 words in total requiring float tolerance on each card.

## SLOD batch culling

The inputs for `1c4b3c0547e3e6fa`, `651c3e09492461e5`, `a80875c42562d595` and `67988243e32ad516` used descriptor index 2 throughout a raw batch record. The shader uses the field at byte 36 as an offset into the indirect arguments buffer. This misaligned its compare-exchange. Index 4 aligns the record and gives four instances, requiring one group of 64 lanes. The verifier clears the corresponding group count before dispatch.

A two-group diagnostic with a cleared buffer returned an underflowed count on both GPUs. Each group can attempt the initialization before either decrements the count. With a single group, all four programs agreed exactly on both GPUs across 12 seeds each, 380 written words per device and no exclusions or dropped seeds. These checks cover the generated argument records. They leave larger batches and multi-group scheduling unverified.

## Terrain meshlet coverage

The terrain and cascade compute passes stage vertices in group memory before reading a triangle. In `91816a7291f9f729` seed 6, the group initialized 49 of the 128 possible vertices. Uniform fills gave identical coordinates to unwritten vertices. Varying them independently changed which lanes reached the bin counters. The verifier retains the original tests and adds deterministic nonuniform fills for these passes.

The additional inputs use a single triangle, 128 initialized vertices, neutral clipping planes and a cleared counter. On Linux, replaying seeds 33554433 through 33554436 individually for each of 23 variants gave 61 exact results, 29 without coverage and two unsupported LOD rounding cases. Each variant had at least one exact result. The wider runs included the original 12 seeds and the four additional ones. With one nonuniform fill and then three, only 13 variants matched on compared words across both runs on both systems. The other ten showed a mismatch or unstable output in at least one run. The fill tests can exclude words whose values or write locations depend on uninitialized memory.

The December 14 follow-up found 9 of 17 triangles in
`1a00e7214715d63f` seed 3 referenced vertices outside the 33 initialized
slots. In `8d4d7e1a9864297a` seed 1 the selected meshlet was 224 of 64
and 20 of 33 triangles referenced unwritten vertices. Remapping only the
invalid local indices removed the spurious appends in diagnostic runs
but left the output list untouched.

Ordinary inputs now pack two independent meshlets with in-range vertex
references. The four original directed inputs remain. Four more use
vertices 31, 64 and 127 in both winding orders. The nonuniform memory
checks still run. Across 23 shaders the extra inputs raised written
words from 317 to 632. Two Linux AMD sweeps gave identical reports.
All 23 matched on compared words, including six previous mismatches and
four unstable shaders. Four words were excluded in `492949150c83ef8c`.
Of 460 inputs, 456 ran. Both `1a00e7214715d63f` and `d6c72a00e3608824`
dropped two inputs each. The reference reports an ambiguous point mip
choice at LOD 2.5 for seeds 4 and 33554436. The Windows rerun is pending.

The December 15 sweep expanded the bounded meshlet generator to all
46 `MSTS_VS_` variants. In the original random input for seed 11,
`0cab2df5263700b8` and `291093bafc8737b0` selected meshlets 240 and
241 from a list of 208. Even the selected bytes described 22 of 81
triangles with indices outside the initialized vertex range. For
`4a61ecb2d9d2b19e` seed 15 both meshlets were in range, but four
of 33 triangles in each referenced unwritten vertices.

The added layouts include constants in root slot 3, a deferred pass
with a constant buffer at entry 191 and a padded scene stride at
entry 36. All use the same packed header and seven-bit indices.
With 16 ordinary and eight directed inputs per variant on Linux AMD,
44 matched exactly on compared words. Cable variants `124a1580cd80cde1`
and `e0578d214017e511` required append-order checks. The same four
ambiguous mip inputs dropped, leaving 1,100 comparisons. Native
Windows replay is pending.

## Water transmission

On the RX 7900 XTX, the single-wave translations of `6871d6e4b3ac9a10` and `5dc3b25986622949` produced nonzero volume texels where the reference wrote zeros. Seed 1 differed in 32 and six words respectively. With two waves of 32 lanes, both passes matched the reference on compared values across eight seeds per pass on each AMD system. Each system recorded 6,169 and 2,013 written words respectively, with 54 and two requiring float tolerance. Neither pass dropped a seed. The comparison excludes race-dependent words.

The portal-only pass `a10179ab7eda0dc3` differed on 64 words in seed 1 on Windows with one wave. Its automatic two-wave selection matched on both systems across eight seeds with none dropped. Each recorded 1,787 written words and 77 requiring tolerance. Four words varied between Linux runs in excluded data.

The local-light variant `6f225b641c5b0708` remains separate. A two-wave experiment passed the initial four-seed comparison with one dropped seed, but Windows returned different values between runs for four words in seed 8. The experiment is excluded from the default change.

## Water histogram reduction

After the archive audit, `6d3ba582b26aca9e` moved from translation to a default replacement. The console collapses 64 rows down to one, leaving partial sums in rows 1 through 31. The translation reloads intermediate results from a UAV. On Linux the first random input differed in 32 words. The replacement uses five lane reads to combine the 32 pairs of rows and writes each destination once.

Both AMD devices matched all 6,551 written words across 64 ordinary inputs. A separate run with eight groups and an 8×64 texture covered all rows. Both devices matched all 14,833 written words across 16 inputs with no drops. The original translation matched those full-height inputs on Windows and differed by 508 words on the first Linux input.

For timing only, each sample ran four warmups and 64 timed dispatches with UAV barriers, reusing the histogram. Each device ran the replacement, translation, translation and replacement in that order. Median GPU time across 64 samples per version fell from 2.85 to 1.62 µs on the RX 7900 XTX and from 3.43 to 1.66 µs on RADV Raphael. The single-dispatch checks above used fresh data.

## Sparse pixel outputs

In 221 pixel programs the console export patches are numbered consecutively while the declared render targets have gaps. For example, `0d1575a396dfe513` declares rows 0 and 2 and exports colors 0 and 1. Mapping by number dropped the second color. The old translation left 256 words at the clear value on Windows AMD for seed 1. Mapping the dense patch slots to the declared rows in order matched all 2,048 words over four seeds on both AMD systems. A program with explicit nonconsecutive patch slots continues to use the row numbers directly.

After the fix, all 221 programs passed DXIL validation and pipeline creation on both AMD systems. In a four-seed Linux draw pass 115 matched exactly, 85 needed float tolerance and 21 `PS_BakeDecorations_0110` variants differed. On both systems, seed 2 of `214696739343ad89` differed at eight words, starting at stream word 649 (reference `0x3e226b0d`, host `0x3e226b0e`).

### Reciprocal rounding in decoration blends

On pixel 54 of the same seed, both AMD devices reached `v_rcp_f32` at `0xa68` with input `0x3f4d2c7a` on loop index 28. The interpreter rounded to `0x3f9fb564`. Both devices returned `0x3f9fb563`. Replaying that single input change affected exactly the eight disputed words. Perturbing every invocation of the instruction together had hidden the effect.

The wider comparison now replays loops with reciprocal results near a rounding midpoint. It keeps two extra fraction bits to select midpoints and tries both directions. It accepts an alternative only when the output moves one normal float step and matches the replay bits. The ordinary reference and tolerance remain unchanged. On both systems `214696739343ad89` now passes conditionally across four inputs with no drops, 3,072 words written and ten requiring approximation.

On Linux all 21 affected variants passed the replay conditionally. The 84 inputs had zero drops and wrote 64,512 words, of which 210 needed approximation. Across the 221 sparse programs this brings the Linux draw results to 115 exact and 106 conditional.

### Fire depth and surviving quads

In 23 `PS_LinearDepth_Fire` programs the reference cycled through random list nodes at `0x810`. The verifier now seeds a record followed by a terminator at the end of the shared raw view. The texture index loaded at `0x344` retains its original binding.

On `cd3fa9aa2bd38ddc`, seed 3, pixel 3, both implementations reached `0xae0` with depth `0x3f3fbde7`. The swizzle at `0xafc` read an inactive neighbor. The console read zero, but the GPU read the pixel's original depth. A previous discard had removed entire quads from the wave. Tracking the surviving quads at the subsequent branch restores the zero for the missing lane. This fixed 11 incorrect depth words on that input.

Both AMD devices matched exactly across the 23 programs with four seeds each, 5,543 words written per device and no drops.

## Decal edges

On Windows AMD, the four inputs for `682102558ac13298` differed at 28, 14, 36 and 15 words. At pixel 2 on the first input, two neighboring lanes returned zero during a quad read. The reference and WARP both read `0x406b001f` from those neighbors. Changing just the shader model left all 28 differences on that input.

The translator now includes helper lanes in wave operations for pixel shaders containing a quad read, a first-lane read and a helper-lane test. These programs require shader model 6.7. Other programs retain 6.6. On both AMD systems, all 12 affected deferred pedestrian decal variants matched over four inputs each, with 46,728 words written per device, 828 requiring float tolerance and no dropped inputs.

The selective helper-lane pass scanned all 12,056 pixel programs on both devices. DXIL validation and pipeline creation succeeded for the same 2,619 changed IDs on both. The 12 output comparisons above cover one family in that set.

## Ray tracing

The archive has 64 replacement programs containing console BVH instructions. Seven also have a translated ray-query path to compare. Check the replacement and translation rows separately. For shadow shaders with per-light structure selectors, check the heap row as well. Count scene coverage only where moving the scene changes a compared output. Preserve weak coverage, approximation, ordering and skipped verdicts separately.

After the December 14 traversal and coverage checks, the Linux AMD results for the
64 selected ray tracing replacements break down as follows. These
counts include the required heap runs. Windows has earlier results.

| Linux AMD status | Programs |
| --- | ---: |
| Exact on compared words with sufficient coverage | 35 |
| Conditional with sufficient coverage | 27 |
| Weak coverage without a known mismatch | 0 |
| Known mismatch, regardless of coverage | 2 |

The remaining mismatches are the [shared far screen probe](#binned-screen-probe-rays)
and the [far V-buffer](#far-v-buffer-discrepancy). The two near temporal
shadows require a [triangle edge replay](#rechecking-rounded-triangle-edges).

### Linux AMD replay on December 15

A second complete Linux AMD replay with the verifier at `77ee7f5b`
covered all 76 paths in one run. The two discrepancies remain the
[shared far probes](#separating-traversal-scratch-from-per-ray-values)
and far V-buffer. All 76 scene word counts matched the previous
replay and focused reruns. Every path had at least 12 scene-dependent
words. The [path inventory](shader-ray-tracing-amd.tsv) records the
latest results.

The only change in verdict was the replacement for `96ccb14ef981fd85`.
It matched exactly in the earlier replay at `23e249a9`. This time both
the replacement and heap selector needed append-order comparison.
Both had 1,091 scene-dependent words and reached all 20 stores. Keep
the conditional verdict even when a later dispatch happens to match
in order. The heap path for `0e64f14fae060d04` also needed append-order
comparison, and both paths for `f607780aa8e502d0` retained the increase
from eight to 760 scene-dependent words.

| Implementation | Exact | Float tolerance | Half rounding | Append order | Different |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replacement | 35 | 18 | 0 | 9 | 2 |
| Heap selector | 1 | 0 | 0 | 4 | 0 |
| Translation | 2 | 4 | 1 | 0 | 0 |

The verifier now compares each distant scene control while its
reference result is available and defers directed inputs until
after aiming. In two instrumented runs per build the complete
reference output hashes matched before and after this change.
The timings cover reference execution and scene comparison after
fuzzing and before GPU checks. They measure verification time only.

| Program | Reference calls before → after | Seconds before | Seconds after |
| --- | ---: | ---: | ---: |
| `0fa0a1fcb90a8d21` | 277 → 194 | 2.897, 3.002 | 1.939, 2.034 |
| `17829ac71aab4e8d` | 203 → 192 | 1.500, 1.378 | 1.294, 1.333 |
| `f607780aa8e502d0` | 90 → 74 | 0.146, 0.130 | 0.098, 0.097 |

### Integer bin counters

Earlier comparisons excluded some deterministic counters. The reference tracked atomic writes separately from ordinary stores, so the isolated-group check could compare the final count with the initial value and classify the difference as a race. For 32-bit integer adds the verifier now checks that the per-group deltas sum to the combined result modulo 2³². It keeps the checks for order dependence, tainted lanes and ordinary stores to the same address. These sums are compared bit for bit even when moving the scene changes them.

A negative control for `0f9382de73901605` replaced the final bin increment with zero, leaving all ray outputs intact. Previously all 63 changed counters were excluded and the shader passed. With the isolated-group fix alone, 35 of 45 inputs failed. The scene comparison still allowed floating-point tolerance on the other ten. Requiring exact sums caught the missing increments on all 45 inputs on both AMD systems. This control was a test build only.

### Screen-probe hit bins

The shared and mixed versions produce identical release DXIL within each pair. Each 32-lane wave now uses `WaveMatch` to add the number of hits for each distinct ID, skipping 65535. No lane uses the previous counter value. This removes the cross-wave loop and its 13 group barriers. All four replacements matched exactly on both AMD devices with no dropped inputs or excluded words.

| Keys | Inputs each | Written words each | Scene words each |
| --- | ---: | ---: | ---: |
| `0f9382de73901605`, `f76abe011ea678b3` | 45 | 80,109 | 413 |
| `ca91c1392fd098a4`, `d5f6125b52723fc9` | 54 | 92,339 | 112 |

Separate timings varied with load. The paired test used the same command list and resources, rotating four pipelines and reversing their order in the second half. Each block had four warmups and 32 timed dispatches with UAV barriers. Only the timing runs reused counters. The table gives the median of the per-sample time reductions against the previous replacement, using the first key of each pair.

| Probe path | Pairs per device | Windows RX 7900 XTX | Linux RADV Raphael |
| --- | ---: | ---: | ---: |
| Standard | 90 | 6.69% | 5.98% |
| With far segment | 108 | 7.43% | 5.33% |

### Indirect diffuse final gather

All 16 final-gather variants previously reported no coverage. Their first two dispatch groups read a packed tile origin from the first or second list. The verifier adds a 16×8 viewport and puts a tile at the origin in both lists, alternating the checkerboard flag. It preserves the original four inputs and adds four directed ones. The default batch on both AMD devices covered 18,295 written words without dropping inputs. Eight programs matched exactly and eight needed float tolerance, for 57 words on Windows and 60 on Linux.

### V-buffer resolve, voxel gather and ray-bin offsets

Four additional inputs set an 8×8 viewport for V-buffer resolve and deferred voxel gather, or a 4×2 grid for ray-bin offsets. Voxel resolve also needs the high byte set in the second word of a hit record. With the original four inputs included, both AMD systems matched all 4,505 written words exactly, with zero drops. The totals were 136 for `d1dd30f425ea54d4`, 384 for `a893b565f10994b2`, 2,037 for `12f7da9158b1ce24` and 1,948 for `2809db6c31de483d`.

### Shadow and screen-probe inputs

For the two distant-shadow temporal upsamplers, the viewport comes from byte 68 of a 288-byte scene record. Random width and height values could reject every thread. With explicit dimensions and reciprocals both AMD systems matched exactly over four seeds, with 176 written words per shader.

For five screen-probe temporal resolves, the viewport comes from byte 16 of a constant buffer. With 8×8 and 16×8 viewports, the two devices agreed on the verdicts for all four seeds per shader. One shader matched exactly (1,824 words), two needed float tolerance (98 of 7,924 words), and two matched with unfused arithmetic (one word each out of 3,294 total). No inputs were dropped.

For `75aa1158d1443760` (screen-probe GBuffer resolve), the branch at `0x144` requires the top bit of the third hit word. Four hits with packed screen coordinates and valid record indices yielded 63 written words over four inputs, all exact on both devices. The related voxel resolve `342bb35d9dcadea5` executes only no-ops, an instruction prefetch and the program end. The subsequent empty compute check verifies this case structurally.

Partial groups remain an open issue. A separate 7×5 viewport left LDS slots 11, 16 and 21 unwritten in the first group of `2bed88a03a2f5558` on seed 3. The bounds check runs before the first 30 threads stage the neighborhood. Linux returned `0xb1` instead of `0x81` at table 1 entry 17 word 12, and repeated dispatches sometimes disagreed. Setting the initial LDS bytes to `0xff` in the interpreter did not reproduce this difference. On Windows, `5053352ac4370ca1` had one unstable word on seed 1 with that viewport. The complete-group results do not establish correctness at partial edges.

### Voxel VBuffer and shadow masks

The voxel variants use a tile origin or a packed bin header and pixel list. With these populated, `526c84818961beb6` and `697f2629f7dc5be0` matched exactly on both devices (102 and 21 words respectively over five inputs each, no drops). They are separate from the BVH case below.

A shadow mask tile needs a light range and bit mask in successive volume slices and a destination origin in the atlas. Seeding light zero and the origin gave exact results on both devices for four inputs each on `12b0005a30bc18a9` (10 written words) and `b53dd5baea7ac7da` (13). Coverage is small. An extended 16-input Linux comparison matched 30 and 44 words respectively, dropping four inputs on the first shader because the sampled 2D versus array view did not match the executed path.

The verifier now retries a rejected 2D versus array comparison input with the alternate view, using seed bit 28. It preserves the random stream and first slice of each mip. The reference must accept the new input before it reaches the GPU. For `12b0005a30bc18a9` the alternate inputs replace rejected seeds 8, 9, 11 and 12. Both masks now match exactly on both devices over 16 inputs each, with 44 written words per shader and no drops. This still exercises only one light.

### Decal raycasts

`ffa3a7645374474b` and `98fef92f7a6d825e` read triangle indices through typed and untyped loads. A shared R32_UINT view supplies both. Random free-list entries trapped the interpreter in compare-exchange loops at `0x1694` and `0xb6c`. The verifier supplies bounded triangle indices and marks stack records available with the two high bits set to binary 10.

On both AMD devices the four inputs per program matched on compared outputs, with 16 and 108 written words respectively, two and eight excluded, and no drops. With two groups on every input the nodes variant had six unstable words on Windows and 55 on Linux. One group on odd seeds and two on even seeds kept ordering checks and yielded no unstable words in these runs.

Later two-group runs of `ffa3a7645374474b` exposed a scheduling
difference. A serial interpreter can return record 255 before the
second group pops a record. Two overlapping groups can use both
255 and 254. Their final stack heights agree even when the second
record retains different data. Sorting stack entries alone misses
this effect.

The verifier runs both serial orders and 16 overlapping schedules
for this program. The groups can change order independently at the
stack pop, ID increment (0x16e8), secondary allocation (0x18b8) and
return (0x1bb8). Each group keeps its own registers and LDS. The
verifier compares each device run against one complete execution
across all buffers, including the free list and 200-byte records.
It checks these bytes before excluding races or applying float
tolerances. Mixing results from different schedules fails.

The conditional verdict `equal-but-allocation-order` records a match
that needed another schedule. On Linux AMD, ten dispatches per seed
across seeds 1–16 matched. Six inputs required alternate schedules,
four matched the serial result with changed outputs and six left the
buffers unchanged. Windows AMD also required alternate schedules on
six of 16 inputs. The Windows run used 13 batches under the 1 GiB cap.
Windows changed 423 words and Linux changed 425 in the archive replay.
The schedules do not cover every possible execution.
Whether subsequent passes depend on record order remains open.

### Screen-space ray tiles

Nine compute programs produced no comparable writes on the four original inputs. The verifier keeps those inputs and adds four one-tile variants, replayable individually with `--seed 134217729` through `--seed 134217732`. These select the first viewport, an 8×8 area and the tile at the origin. Budget fill and bin generation also receive one flagged ray in an otherwise empty image.

On both AMD systems the five ray prepasses matched within float tolerance. Both budget cull variants, budget fill and bin generation matched exactly. The nine programs together wrote 15,893 words per device, with 428 requiring tolerance. No input was dropped and no word was excluded for races or differences between host runs. These are separate from the BVH comparisons below.

### AMD scene comparisons on December 13–14

The original 76 comparisons by program and path included the rebuilt replacement binaries and require exact integer counter totals when comparing unordered appends. Moving the scene changed 26,403 words across the 64 replacement runs on each device. The same scene-dependent word counts were observed on Windows D3D12 and Linux VKD3D-Proton. Counts below refer to compared outputs. The weak coverage column overlaps the verdict columns and flags limited instruction, branch or store coverage. A path is weak if any of those three measures falls below half.

| Device and path | Exact | Float tolerance | Append order | Different | Weak coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replacements on each | 39 | 18 | 6 | 1 | 51 |
| Translations on each | 3 | 4 | 0 | 0 | 3 |
| Windows heap selectors | 4 | 1 | 0 | 0 | 5 |
| Linux heap selectors | 3 | 1 | 1 | 0 | 5 |

Only `381ef16494cc782d` differed on compared values on both cards. See [the far V-buffer investigation](#far-v-buffer-discrepancy). The only verdict that varied between devices was the heap path for `07c93bfb77fecebb`. Windows matched exactly and Linux needed append-order comparison. Only nine replacements matched exactly on both systems without a weak coverage flag.

Two Linux runs exceeded the old 60-second limit for a whole batch. Replaying with the deadline renewed after each completed readback recovered both. The 224 readbacks for `a41f0b553a07e79d` spanned 95 seconds and the 191 for `fb515ca95d694c18` spanned 99 seconds. Neither run had a gap of one second between consecutive readbacks.

### Windows AMD closest-depth and PPR replays on December 15

Both replacement shaders reached the Linux scene word counts. The
Windows card ran the scene verifier directly. Neither replay had
excluded words or variation between host runs. The five dropped PPR
inputs contributed no coverage. Both comparisons require float tolerance.

| Replacement | Completed / dropped | Instructions | Branches taken both ways | Stores | Scene words before → after | Float checks / written words | Peak job memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Closest depth `02737aba304c298a` | 82 / 0 | 714/786 | 18/33 | 1/1 | 569 → 1,849 | 1,435 / 3,167 | 222 MiB |
| PPR `be59cd593738e557` | 32 / 5 | 1,694/2,274 | 50/100 | 4/4 | 16 → 32 | 44 / 7,517 | 241 MiB |

### Windows AMD indirect light probe replays on December 15

Both replacement shaders matched every written word and reached
the Linux scene word counts. Neither had excluded words or variation
between Windows runs. The far variant initially reached 2,329 scene
words on the reference and ran out of memory before GPU comparison
completed. Building the pipeline before retaining the scene inputs
in `3a39459c` let it complete under the same 512 MiB cap. Primary
gather `3592426e3e9142d8` still ran out of memory allocating a
16,777,152-byte buffer before reporting coverage.

Commit `cc8d70a4` shares read-only buffers across the two hardware
readbacks and the reference. The two rows below give the earlier
memory peaks. Repeating both runs after the change gave 222 and
379 MiB respectively. All 123 inputs retained the same comparison
and scene coverage totals. Each peak comes from a single run.

| Replacement | Completed / dropped | Instructions | Branches taken both ways | Stores | Scene words before → after | Approximation checks / written words | Peak job memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Alpha gather `3d121c93c7f9a057` | 39 / 0 | 1,851/2,123 | 69/109 | 13/13 | 1,086 → 1,215 | 0 / 3,141 | 224 MiB |
| Alpha gather with far geometry `36f04a4ed0ad1d9b` | 84 / 0 | 2,920/3,437 | 89/175 | 12/13 | 1,854 → 2,329 | 0 / 21,074 | 381 MiB |

### Shared shadow traversal timing on December 15

For `51ada146938b49a2` the candidate replaced three query loops
with a single `Proceed()` call each. The queries force opaque hits
and skip procedural primitives. Both versions, compiled from HLSL
with the same settings, matched on both devices across 41 scene
inputs with 84 scene-dependent words, 54 of 104 branches taken
both ways and both stores reached. Each comparison excluded 32
words and used no float tolerance.

The timing run alternated execution order on 15 inputs and checked
that both versions returned identical buffers. Each GPU timestamp
interval covered 40 dispatches with UAV barriers. Discarding the
first two pairs on each input left 360 pairs per device. The change
column uses the median of the individual candidate-to-baseline
ratios. The timing run adds no verification coverage.

| AMD host | Baseline median µs per dispatch | Candidate median µs per dispatch | Paired time change | Faster pairs | Inputs with faster median ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Windows | 9.781 | 10.074 | +0.48% | 59/360 | 0/15 |
| Linux | 15.786 | 15.724 | −0.21% | 208/360 | 11/15 |

Keep the current loops. Every Windows input median regressed and
one Linux input took 18.44% longer. These are isolated dispatch
measurements. They do not establish a frame-time difference.

Two additional Linux runs used the same 15 inputs and 360 measured
pairs each. The candidate won 203 and 218 pairs respectively. Median
paired time fell by 0.17% and 0.38%. In each run 10 of 15 inputs
had a lower median ratio. The largest regression was 5.13% on input
21001 in the first repeat. These small Linux gains leave the Windows
regression unresolved.

### Primary gather query storage

For `3592426e3e9142d8`, reusing one local ray query across eight
traversals reduced the compiled DXIL from 50,856 to 50,772 bytes.
On Linux AMD both builds completed 95 inputs without drops and
reported 14,483 written words, 37 float checks and 1,045 scene words.
Their reports matched apart from file paths. This comparison does
not measure GPU time.

Both native Windows builds exhausted the 512 MiB allowance during
pipeline creation. No inputs ran in that test. Changing input uploads
cannot reduce pipeline memory used before the first dispatch. Keep
the existing replacement and leave the Windows result open.

### Additional Linux ray tracing coverage on December 14

The initial December 14 replay covered all
76 Linux paths using the scene driver at `b223bf1f` and DXC builds of
the replacement sources at `675c8c07` with the build's fused multiply-add
processing. Windows retains its earlier results pending replay. The
summary above describes the original comparison on both systems.

| Linux path | Exact | Float tolerance | Append order | Different | Weak coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Replacements | 42 | 16 | 5 | 1 | 46 |
| Translations | 3 | 4 | 0 | 0 | 2 |
| Heap selectors | 4 | 0 | 1 | 0 | 5 |

Weak coverage overlaps the match columns. Of the 64 replacements, 14
matched exactly and three matched within float tolerance without a weak
flag. The far V-buffer discrepancy persists. Every path produced at least
three scene-dependent words. The following six paths illustrate the
coverage changes.

| Program | Linux path | Branches taken both ways | Scene words before → after | Result |
| --- | --- | ---: | ---: | --- |
| `51ada146938b49a2` | Shared shadows | 54/104 | 40 → 84 | Exact |
| `be59cd593738e557` | PPR ray tracing | 50/100 | 16 → 32 | Float tolerance |
| `36f04a4ed0ad1d9b` | Alpha gather with far geometry | 89/175 | 1,854 → 2,329 | Exact replacement, translated path within tolerance |
| `ca91c1392fd098a4` | Shared screen probes | 98/193 | 112 → 1,782 | Exact |
| `d5f6125b52723fc9` | Mixed screen probes | 98/193 | 112 → 1,782 | Exact |

The probe tests keep the original inputs and run a second coverage-guided
search from independent lists. The shadow and PPR tests add three inputs
each. Coverage now excludes inputs dropped by the full reference. The
short trace had counted one additional PPR branch from dropped inputs.
All five PPR drops were texture coordinates near sample rounding edges.
The tested paths clear the half-coverage threshold. Untaken branches,
unobserved stores and excluded output words remain outside the comparison.

### Binned screen probe rays

The verifier keeps the original inputs and adds two packed lists, 16
probe tags, eight material flags on both sides of the near/far split,
and single-ray writes into one or two grid levels. Each group uses
its own probe. Sharing the 16 MiB view buffer between cases with the
same grid avoids a separate copy per ray list. Each hit repeats three
packed words across three float4s. The first includes the distance and
ID, the middle contains fields of 10, 7 and 15 bits and the third
includes flags. The verifier checks all copies as bits, including NaN
payloads. Ordinary race and hit-order exclusions remain.

The original 4,096-byte hit buffer at table 1 entry 11 held only 85
complete records. The second probe starts at record 128. Both probes
in the alpha cases use rays 112–127, so even the first probe could
write beyond the buffer. The directed cases now reserve 12,288 bytes
for 256 hits and fill the extension with nonzero bytes to detect stores
of zero.

| Linux AMD replacement | Branches taken both ways | Scene-dependent words | Result |
| --- | ---: | ---: | --- |
| `3adb6fc86da11a5b` shared | 34 → 90 of 166 | 32 → 14,086 | Exact |
| `9ac4b1d124bf5473` mixed | 29 → 72 of 130 | 376 → 12,890 | Exact |
| `f22a76fcb967ee59` mixed with far | 45 → 97 of 194 | 8 → 12,100 | Exact |
| `306e8053bb5c7b83` shared with far | 33 → 137 of 253 | 96 → 17,472 | Different |

All four reached 11 of 11 stores and all five scene instances. The
first three matched on 35,122, 33,627 and 33,201 written words over
117, 123 and 121 inputs respectively. The mixed far translation
matched a pure RTZ replay on 544 differing words. The complete hit
buffer must match one rounding mode. Only the 15 distance bits may
change, by one step toward zero from a finite half value. For example,
seed 48000 at word 12 changed from `f87e4198` to `f87e4197`.
These runs do not test feedback. The mixed far corpus includes 12 invalid
or off-scale rays from the original inputs.

Windows AMD also matched the [three screen-probe replacements](#windows-probe-scene-replays-on-december-15)
and reproduced all 544 RTZ differences for the separate mixed far
translation. The translation covered 33,201 words over 121 inputs
with no drops, exclusions or changes between repeats. Peak memory
was 272 MiB. The translation and replacement both had 12,100
scene-dependent words. This run does not test accumulation.

#### Probe material counters

The two variants without far traversal now add one per hit to the
counter at table 1 entry 8. ID 65535 still skips the add. The shader
uses only the total, so it can drop the loop over distinct IDs in
each wave. Both replacements passed the expanded Linux AMD checks
above with no drops, exclusions or changes across GPU repeats.

GPU timestamps on RADV Raphael measured the median paired time
change from the loop. Each interval ran 40 dispatches with UAV
barriers. Four inputs used the standard scene and two 16-ray lists
from seeds 1, 5 and 41 plus seed 1 with tag 2 and material flag 65536.
The larger tests replicated those lists across separate probes.
Two runs reversed the starting order and alternated builds, discarding
two warmup pairs per input and retaining 96 pairs per cell. All timed
output buffers matched the original after the repeated dispatches.

| Variant | Counter update | 32 rays | 1,024 rays | 4,096 rays |
| --- | --- | ---: | ---: | ---: |
| Shared | Direct add | −0.91% | −2.27% | −2.93% |
| Shared | WaveMatch | −0.73% | −1.93% | −2.38% |
| Mixed | Direct add | −1.92% | −1.93% | −1.93% |
| Mixed | WaveMatch | −1.22% | −1.34% | −1.64% |

The shared material case alone cost 2.92% more at 1,024 rays and
0.44% more at 4,096. The two far variants retain the loop. At 32
rays the direct add cost 2.51% more for shared far and 0.28% more
for mixed far, while both improved at 1,024 rays. Both heap sizes
compiled. GPU measurements used the one-million-entry heap.

On Windows AMD, the same 32-ray protocol compared the loop with the
shipped direct add. Each shader ran 14 pairs per input in each of
two passes with opposite starting orders. After discarding the first
two pairs per input per pass, all four input medians favored the
direct add for each shader. Every readback after 40 dispatches matched
the original, including warmups. Peak process memory was 611 MB.

| Windows variant | Loop µs per dispatch | Direct µs per dispatch | Median paired change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Shared `3adb6fc86da11a5b` | 0.8549 | 0.8383 | −1.87% | 95/96 |
| Mixed `9ac4b1d124bf5473` | 0.8368 | 0.8187 | −1.80% | 96/96 |

The time columns are separate medians. The paired change uses the
ratio within each pair. Larger Windows workloads and frame-level
effects remain unmeasured.

#### Shared far packed hit IDs

For `306e8053bb5c7b83`, varying view and material inputs across 96
seeds in the standard scene left coverage at 120 branches taken both
ways. Eight additional inputs (49200–49207) use stacked planes and
scaled non-opaque casters in both windings. On Linux AMD this raised
coverage to 137 of 253 branches, 4,654 of 5,049 instructions and all
11 stores. Before increasing the hit buffer, moving the scene changed
6,427 compared words and only seed 49141 differed. The larger buffer
revealed three more failures. For example, seed 49105 at word 1596
changed from `f829c4c2` to `f82944c2`. Bit 15 is outside the distance.

The verifier also dispatches the same 32 rays one per group instead
of 16 per group. Only the group descriptors and dispatch count change.
The GPU results for table 1 entries 10–12 matched byte for byte across
groupings and run repeats. A diagnostic found the following counts
at entry 11. All isolated groups matched the interpreter.

| Original seed | Isolated seed | Raw differences | After exclusions |
| --- | --- | ---: | ---: |
| 49105 | 50105 | 16 | 12 |
| 49141 | 50141 | 24 | 20 |
| 49206 | 50206 | 4 | 4 |
| 49207 | 50207 | 12 | 8 |

The Windows AMD replacement reproduced the same four failing inputs
and the same 44 differences after exclusions, including the change
at word 1596 on seed 49105. The replay completed 133 pairs of GPU
dispatches, reached 17,472 scene-dependent words and peaked at
343 MiB. The original and smaller reference layouts gave identical
reports on all 133 inputs. This changes the Windows classification
from weak coverage to a confirmed mismatch.

A second diagnostic rotated the 16 rays of each list through all 16
lane positions for seeds 49105 and 49141. The interpreter changed
396 and 292 words respectively against the single-ray controls,
counting all copies before exclusions. The GPU changed zero. Keep
the four mixed-wave cases open. The controls identify a dependence
on neighboring lanes and cannot establish equivalence in play.
The [scratch register diagnostic](#separating-traversal-scratch-from-per-ray-values)
isolates both the color field and bit 15.

Seed 49141 exposes 24 raw differences at table 1 entry 11. Reversing
the order of tied hits changes words 88–91 from `fffe0bff` to the GPU
value `fffe03ff`. The verifier excludes those four order-sensitive
copies of one field, leaving 20 differing words. The former
float comparison caught 12 and treated two sets of four distinct NaN
payloads as equivalent. The differences land in bits 10–16. At site 2
the console uses v27 as traversal scratch. Instructions at 0x211c and
0x2130 write s23 and s22 into lanes 4 and 2. At 0x6268 the shader shifts
v27 left by ten and at 0x62d0 masks it with `0x1fc00`.

A diagnostic shifted the five instance records by zero to three 64-byte
blocks within the top level's alignment padding and advanced the five
child pointers. Geometry, bounds, order and bottom-level addresses stayed
fixed. The two observed reference fields track the low seven bits of
the pointers. The host fields stayed zero.

| Extra blocks | Reference word 28 | Host word 28 | Reference word 52 | Host word 52 |
| ---: | --- | --- | --- | --- |
| 0 | `00017800` | `00000000` | `00053800` | `00040000` |
| 1 | `00019800` | `00000000` | `00055800` | `00040000` |
| 2 | `0001b800` | `00000000` | `00057800` | `00040000` |
| 3 | `0001d800` | `00000000` | `00059800` | `00040000` |

A separate sweep changed only the distance threshold at table 0 entry 28,
byte 1992. Thresholds 0.536565 (original), 0.54 and 0.56 produced 20, 28
and 4 differing words. At 0.1, 0.50, 0.52, 0.58, 0.60, 0.62, 0.64,
0.66 and 8 the packed words matched. Keep this discrepancy open alongside
[the far V-buffer case](#far-v-buffer-discrepancy). A hardware ray query
does not expose the console's node locations. Whether the next pass
consumes these bits on the affected paths remains unknown.

An archive scan found 15 interior material `CS_RaytracingResolve` programs
with a direct unsigned extraction of seven bits starting at bit ten.
For example, `92646708c3651a59` computes three times the record index
at 0x450, loads the middle element at 0x560 and extracts bits 10–16
at 0x5e4. Zero skips a color lookup. For a nonzero field, instructions
at 0x27d0–0x2834 load element `field - 1` and scale its first three
bytes as RGB. For word 28 in the original layout, the reference field
would select entry 93 and the host would skip the lookup.

#### Interior resolve color index

Run `cargo run --release -p shader-diff --example probe_color -- CONTAINER`
with the `92646708c3651a59` container. This checks a compatible reader
in isolation. The test copies the two observed middle words from the
word 28 comparison into the first hit at table 1 entry 6, byte 4.
It uses seed 53, one queued pixel, mode 2, and a unit lookup scale.
The interpreter reaches the hit load at 0x560 in every case and the
color load at 0x27f0 only for the nonzero field. Bit 20 at table 0
entry 52, byte 0x70c controls the color select at 0x4b0c.

On Linux AMD both GPU dispatches per case matched every interpreter
buffer byte for byte with no exclusions. The interpreter uses the
device sampler. Values below are the first f32 of table 1 entry 22.

| Material bit 20 | Table 0 entry 15, element 93 | Packed 0x00000000 | Packed 0x00017800 |
| --- | --- | ---: | ---: |
| Clear | Black | 1.2509682 | 1.2509682 |
| Clear | 0xff4080 | 1.2509682 | 1.2509682 |
| Set | Black | 1.2509682 | 1.2509682 |
| Set | 0xff4080 | 1.2509682 | 0.40482625 |

The example also replays the three packed words together for each of
the six shared probe pairs and the far V-buffer pair from seed 1040.
Each producer repeats each word across four channels. The test puts
one copy of each into the reader's three consecutive dwords. It sets
material bit 20 and clears the instance contribution for indices 0
and 2 in the alternate instance table at table 1 entry 4.

| Shared probe first differing word | Color table element | Reference record, RGB 0xff4080 | Replacement record, RGB 0xff4080 |
| ---: | ---: | ---: | ---: |
| 28 | 93 | 0.41811845 | 1.292043 |
| 52 | 77 | 0.41811845 | 1.292043 |
| 64 | 1 | 0.45866808 | 1.4173468 |
| 1596 (seed 49105) | 30 | 0.45866808 | 1.4173468 |

Black returned the replacement value for both records in each row.
For words 4, 76 and 88 and far V-buffer word 168, bit 31 of the third
word is clear. Both versions read the entire record and skipped the
color load and output store at 0x17f24. Both Linux AMD dispatches
matched all interpreter buffers exactly for each input.

This establishes that the packed difference can affect a resolve
output. It does not establish that the game binds the shared far
probe UAV to this resolve's descriptor at offset 0xc0 or that the
affected records reach this material. Keep the producer discrepancy
open.

The Windows AMD replay compared every buffer against the interpreter
on two dispatches per input. All 96 dispatches matched. This includes
eight controls, two versions of each of ten misses, four combinations
of record and color for each of four valid hits, and four first-word
swaps. Only the four valid hits changed color, and only with a nonblack
lookup. Swapping the first word alone at 1596 did not change the color.
The standalone reader result does not clear either producer.

#### Probe queue addressing

Pass the containers for `ffdb43445541c981` and `92646708c3651a59` in that
order to `probe_color`. The example reconstructs the bin IDs from table 1
entry 10 of the shared far trace on seeds 49141 and 49105. For each seed,
the console model and Linux AMD agreed on the producer's counts and IDs.
Bins 1, 5 and 9 received 8, 4 and 6 rays. The remaining 14 went to bin 0
or 32 respectively. With unused rays marked 65535 and synthetic prefix
offsets, the archive's probe bin generator reproduced both 32-coordinate
queues on both paths, allowing different append order within each bin.

The test selects each disputed hit at its GPU queue offset and forces
the interior resolve to process just that coordinate. Only the disputed
valid hits for that scene populate the hit buffer. The queue encodes
`ray << 16 | probe`. The producer writes record `128 * probe + ray`,
while this resolve reads `ray * width + probe`.

| Seed | Probe | Ray | Bin | Written record | Read at width 2 | Read at width 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 49141 | 0 | 2 | 1 | 2 | 4 | 12 |
| 49141 | 0 | 4 | 5 | 4 | 8 | 24 |
| 49141 | 0 | 5 | 1 | 5 | 10 | 30 |
| 49105 | 1 | 5 | 1 | 133 | 11 | 31 |

Only ray 2 at width 2 read a populated record. It picked up ray 4's
color difference. All 16 resolve inputs matched every interpreter buffer
on two Linux AMD dispatches each. Native Windows AMD reproduced
all eight record pairs, including the one color change. Both widths
and the mapping of bins to this resolve are synthetic. Actual frame
bindings remain unknown.

The first Windows queue test exhausted its memory allowance copying
a 16,777,096-byte buffer. The example now shares the read-only input
buffers across the reference and GPU results. It still compares all
buffers and reads back each writable resource on both dispatches.
This recovered the queue test. The separate color controls initially
exhausted the same allowance. Keeping large read-only compute buffers
in upload memory removed a second allocation for their contents.
The first successful run peaked at 418 MiB. Reusing the existing upload
helper reproduced the same outputs at 412 MiB. These changes
affect the verifier. They do not measure game rendering performance.
Keep the producer discrepancy open.

#### Interior material variants

Pass the 15 interior containers listed in `interior_records` together to
`probe_color`. The example fixes one seed per program and uses the device
sampler. It checks all three input addresses, the selected color table
address on hits, store activity and every returned buffer. It repeats
each GPU dispatch and reports raw differences even if the effect of
changing the record agrees between devices.

On Linux AMD the 15 programs each read 14 pairs, for 420 inputs
and 840 GPU dispatches. The repeats were stable. All ten miss pairs
skipped stores in every program. For all four valid pairs, all 15
programs read the selected color entry for the reference record and
skipped that entry for the replacement. Only `92646708c3651a59` changed
its output on these inputs. Other material inputs could expose the
lookup in other programs. Actual queue membership remains unknown.

The seven additional pairs come from the second probe on seeds
49105, 49206 and 49207, including the hit-order exclusions. For
seed 49105, ray 5, the first word differs at bit 15 and the middle
word changes from `00007c00` to zero. The reference selects entry
30. With that entry set to `ff4080`, the first output channel was
0.45866808 for the reference record and 1.4173468 for the replacement.
Black gave 1.4173468 for both. Swapping just the first word left
the output buffer unchanged for both colors and both records.

Three variants returned a distance one float step too low alongside
the packed radiance. The four copies of the distance differed for both
records in each pair. Refining just the final length square root on
Wine removed all 24 differences. All 15 DXIL containers validated.
The ordinary four-seed replay reports were byte-identical before and
after the fix across the 15 resolves and four pedestrian pixel shaders
that share the square root correction. Each of the three affected
resolves dropped one ordinary input.

| Program | Seed | Record | Square root byte offset | Reference | Previous GPU |
| --- | ---: | ---: | ---: | --- | --- |
| `631d7f5bc2692fd2` | 6 | 52 | 104768 | `403b4001` | `403b4000` |
| `e82463dae16a79ee` | 6 | 52 | 104864 | `403b4001` | `403b4000` |
| `d46dfa0a902264ca` | 53 | 28 | 101164 | `4023a000` | `40239fff` |

Two programs also had ten directional color differences, the same
for both versions of the record. For `5dc7c4abc75d1545` on seed 7 the
blue component was lower by three float steps on record 28 and one on
52. For `9aa61fc93f91d095` on seed 12 the red component was lower by
five steps on 28, 52 and 64. Marking the float FMads precise on Wine
fixed blue and reduced the red differences to one step on 28 and two
on 64. Refining only the reciprocal at byte offset 94812 in the second
shader removed the remaining differences. Both updated containers
passed DXIL validation. The full replay matched every buffer for all
15 programs on Linux AMD.

Native Windows AMD reproduced all 24 distance differences in the
table above on the same records. Applying the same final square root
correction at those three sites on Windows removed all 24. Every
returned buffer matched across 14 pairs per program, 84 inputs and
168 GPU dispatches including repeats. Peak process memory ranged
from 441 to 486 MB. Runtime cost is unmeasured.

Windows AMD completed all 15 programs in this record replay.
Eleven matched initially. The three distance corrections and one
color correction below cleared the 30 differing words in the other
four programs. Together the passing runs cover 420 inputs and 840
dispatches with repeats. A fresh Linux AMD replay matched all 15
programs as well. This checks synthetic records, leaving the
producer discrepancies and actual queue membership open.

On native Windows, `5dc7c4abc75d1545` already matched. For
`9aa61fc93f91d095`, both versions of record 28 differed by one
float step in red and both versions of record 64 differed by two.
Both versions of the record at word 1596 on producer seed 49105
also differed by one. Refining the reciprocal at byte 94812 alone
removed all six differences. All returned buffers matched across 14
pairs and 56 Windows dispatches, with peak process memory of 460 MB.
The FMad ordering change remains specific to Wine. DXIL for all 15
interior programs stayed byte-identical on Wine across the Windows
distance and color corrections. Runtime cost is unmeasured.

An ordinary Windows batch for `9aa61fc93f91d095` failed a 16 MiB
allocation under the 512 MiB job limit. Processing inputs individually
gave identical verdicts before and after the correction at peaks of
493 and 491 MB respectively. Inputs 1–4 wrote no comparable words.
Three directed inputs matched nine written words in total. The
interpreter skipped two NaN sampling cases and one coordinate near a
rounding boundary. These skips do not establish agreement.

The same Windows check on the three distance corrections gave
byte-identical before and after reports for all ten inputs per
program. Each of `631d7f5bc2692fd2` and `e82463dae16a79ee` matched
16 words across two inputs. Program `d46dfa0a902264ca` matched 40
words across four. Of the other 22 inputs, 16 hit interpreter
limitations and six gave no coverage. Peak memory ranged from
479 to 504 MB. The separate record replay above exercises the
corrected calculations directly.

The two color programs also kept byte-identical archive reports with
16 ordinary seeds requested. Including directed inputs, the curved
variant compared 18 inputs and dropped two. The other compared 17
and dropped one. These runs wrote only four words and one word
respectively, which is why the full record replay matters.

Linux AMD timestamps measured eight dispatches per interval with a UAV
barrier after each dispatch, one queued hit and a fixed reference record.
Two runs reversed the initial order and alternated the builds, each
discarding two warmup pairs. Every timed batch checked the affected
word against the expected bits for that build and repeated outputs
were stable. The median paired changes below cover 24 pairs per shader.
Three changed direction between runs. These measurements cannot predict
the cost on a full queue.

| Program | Record | Time change |
| --- | ---: | ---: |
| `5dc7c4abc75d1545` | 28 | +0.75% |
| `631d7f5bc2692fd2` | 52 | −0.72% |
| `9aa61fc93f91d095` | 28 | +0.61% |
| `d46dfa0a902264ca` | 28 | +1.67% |
| `e82463dae16a79ee` | 52 | +0.92% |

#### Diffuse lighting readers and level-zero cube filtering

Run the same `probe_color` example separately with `d1dd30f425ea54d4`
and `b48d48f8304e5bd3`. Each reader receives two batches of seven
records, each tested with the reference and replacement values. These tests
use synthetic bindings and do not establish the game's routing.

* `CS_ResolveVBuffer` reads the third word at 0x390 and the first at
  0x3bc only for the four valid hits. It skips the far V-buffer miss
  before the ID extraction at 0x470.
* `CS_ScreenProbe_RayMiss` reads the first and third words at 0x5a4
  and 0x5ac. It tests bits 15 and 28 respectively. It does not read
  the middle word with the disputed color index.

On seeds 1 through 4 both versions gave identical outputs per reader
on the interpreter and on Linux AMD. Each GPU dispatch ran twice,
for 64 dispatches across the two readers and both batches.
Native Windows AMD also completed all 64 dispatches. On both readers
the selected outputs matched the interpreter and stayed identical
between record sets. Peak Windows job memory was 249 MiB for
`CS_ResolveVBuffer` and 370 MiB for `CS_ScreenProbe_RayMiss`.
Neither reader clears the discrepancies in the producers.
The interior resolve and `CS_RayMiss` remain sensitive to them.

The ordinary four-seed Linux replay of `b48d48f8304e5bd3` compared
only eight written words. Directed seed 33558020 adds a single bin
with seven rays from seed 4. The store at 0x8290 replicates an
RGB9E5 word four times at table 1 entry 14. Compare these bits
directly. Two blue channels differed before packing, with the same
difference for both versions of the records.

| Ray | Software filtering | Linux AMD | Blue before packing, software → AMD |
| ---: | --- | --- | --- |
| 4 | `77fc0000` | `77f40000` | 0.49873152 → 0.49750948 |
| 5 | `7d581200` | `7d541200` | 0.6672719 → 0.66542554 |

A pure RTZ replay did not reproduce the result. The interpreter
previously skipped the device sampler for explicit level-zero cube
reads. It now reconstructs the direction from the face and local
coordinates, with zero gradients. The independent texel model must
still agree within the existing filter bound before the interpreter
uses the hardware sample. Final packed comparisons remain exact.
The first expanded Linux AMD replay matched all 64 written words
but dropped seed 3. Its synthetic cascade count at table 0 entry 28,
byte 0x72c, was zero. The shader subtracts one before the unsigned
comparison at 0x1858. With a last index of 0xffffffff, the loop at
0x17c0 exhausted the interpreter step budget. Counts 1 through 5
finished on all 16 ordinary inputs. The generator now replaces only
zero with one for this shader. The step limit is unchanged.

With this correction the four ordinary inputs plus the directed queue
matched all 80 written words. With 16 ordinary inputs plus the queue
the total was 168, again exact without drops, exclusions or noise.
A separate Linux AMD check streamed ordinary inputs 1–64 individually
and compared all buffers twice. All 64 completed without differences
or exclusions. Of these, 33 changed a total of 703 reference words.
The earlier Windows result differed at word 64 on ordinary seed 4.
That seed no longer produces a comparable write. In the new Windows
replay, ordinary seeds 1 through 4 contributed 0, 8, 16 and 0 words,
and the directed queue contributed 56. All 80 matched across two GPU
runs per input. This leaves the old seed 4 discrepancy unexplained.

The fixed inputs keep 256 records in table 0 entries 28, 31 and 34.
The combined buffer data fell from 192.07 MB to 11.68 MB across the
five inputs. On Linux, the original and reduced inputs had identical
instruction counts, read addresses, sampled bytes and output hashes at
table 1 entry 14. Windows reproduced all five reduced input traces.

In a paired Linux AMD check of 23 sky, voxel and ray programs,
only the screen-probe miss verdict changed. Fourteen were exact on
compared words and eight required float tolerance. The remaining
voxel gather `64673ea7805c27be` had no writes to compare on four
inputs. With 12 inputs it matched all 2,539 written words.

### Depth and primary gather scene variations

The [rolling scene table](shader-ray-tracing-amd.tsv) includes later
Linux AMD replays with `fe3ee8e3` and the depth cutoff cases in `9bfa19bf`. The verifier keeps the original scenes
and adds cases with masked or visible instances, forced opacity, reversed
winding or raised geometry. Each additional scene has its own distant
control and hardware acceleration structure. The branch count measures
conditional branches exercised both ways. All four paths below cleared
the coverage threshold with float tolerance and no dropped inputs.

| Program | Path | Branches before → after | Scene words before → after | Within tolerance only |
|---|---|---:|---:|---:|
| `02737aba304c298a` closest depth | Replacement | 14 → 18 of 33 | 569 → 1,849 | 1,435 of 3,167 |
| `aeb93e0888250bd3` primary gather | Replacement | 99 → 111 of 216 | 160 → 178 | 5 of 5,587 host words |
| `3592426e3e9142d8` primary gather with far geometry | Replacement | 179 → 196 of 386 | 728 → 1,045 | 37 of 14,483 |
| `3592426e3e9142d8` primary gather with far geometry | Translation | 179 → 196 of 386 | 728 → 1,045 | 133 of 14,483 |

The Linux replacement count with weak coverage fell to 43 of 64.
Fourteen matched exactly on compared words and six required float
tolerance without a weak flag. The far V-buffer mismatch remains.
One of seven translations and all five heap paths still had weak
coverage. Windows results predate these variations.

The original closest-depth inputs repeated three distinct pairs of
different values across 569 words, all lower on AMD. An additional
grid aimed eight rays per record at the inside of one floor triangle.
The 1,024 depth words included 333 exact matches, 224 lower and 467
higher values. The largest absolute error was 2.38e-7 at full precision
and the largest spacing was five float32 ULPs. Mean host minus reference
over the grid was +1.35e-8. The grid had no edge hits or ties.
The two primary gather replacements also had uneven signs. Five words
were higher for the near pass. With far geometry, 31 were lower and six
higher. The sign counts depend on the scene and repeated values. Keep
these as conditional comparisons pending evidence on bias and reuse.

### Closest depth early exit

The depth pass stores the farthest back-face hit if at least seven of eight
rays hit back faces. After two misses or front faces the output must be
zero. The replacement exits at that point. The console traversal cap
remains untested. The additional 32 inputs rotate one to four misses
through the eight ray positions. Seven hits produced 256 nonzero depth
words and six or fewer produced 768 zeros. The old and new replacements
matched bit for bit across all 82 inputs. Against the console reference
the new shader still needed the float tolerance shown above.

Median Linux AMD GPU times in microseconds per dispatch follow. Each
case had 36 measured pairs over three runs with alternating order and
two warmup pairs per run. Each interval used 40 dispatches with UAV
barriers. The synthetic batches use 32 records per group. The original
and optimized output buffers matched in every timing pair.

| Groups | Records with eight back-face hits | Previous | Early exit |
|---:|---|---:|---:|
| 1 | All | 26.77 | 26.21 |
| 1 | None | 17.20 | 10.38 |
| 1 | Alternating lanes | 29.74 | 28.92 |
| 1 | One per group | 27.17 | 27.30 |
| 64 | All | 76.95 | 74.46 |
| 64 | None | 53.28 | 43.05 |
| 64 | Alternating lanes | 68.10 | 66.66 |
| 64 | Alternating groups | 67.92 | 63.98 |
| 64 | One per group | 68.31 | 67.17 |

With no back-face hits the early exit won 35 of 36 pairs at both sizes.
With 64 fully occupied groups it won only 19 of 36. A single surviving
lane keeps a wave tracing. The in-game distribution is unknown.

### Alpha gather without far geometry

For `3d121c93c7f9a057`, five additional inputs expose all instances as
non-opaque candidates with both triangle windings. The case with bit
16 set alternates two raw mesh streams across geometry records. On
Linux AMD, the packaged replacement matched all 3,141 written words
across 39 inputs with no drops, exclusions or unstable words. Branches
taken both ways increased from 45 to 69 of 109, store sites reached
from 12 to 13 of 13, and scene-dependent words from 1,086 to 1,215.
Windows replay is pending.

### Irradiance cache shadow trace

For `5f13c9550dc4ab39`, the verifier supplements the original inputs with two grids of eight probes each. The directed cases use both packed and linear lists, with downward rays of different lengths. Both AMD systems matched the console reference exactly over 15 inputs and 440 output words. Moving the scene changed 72 words. The run recorded 33 hits, 44 misses and two invalid rays across the combined corpus.

For `f607780aa8e502d0`, the far variant, seeds 23100–23109 mask the
near structure at table 1 dword 32. The far structure at dword 24
has its floor five units lower. Seeds 23200–23209 restore the near
floor. Each pair uses packed and linear lists. The rays cover short
misses, hits on each floor, a shifted fallback origin after leaving
the near sphere and a sphere large enough to suppress the fallback.

On Linux AMD the replacement and translation each matched all 1,555
written words across 37 inputs. Neither needed tolerance, exclusions
or drops. Moving the scene changed 760 words per path, up from eight.
Both paths reached 760 of 956 instructions, took 25 of 38 branches
both ways and reached the sole store. Native Windows retains the
earlier eight-word scene result pending replay.

In isolated negative controls, setting the far query mask to zero
caused 64 differences at seed 23100. Forcing the fallback offset to
zero caused 64 differences at seed 23104. Disabling the near query
failed on four words of the original seed 1015.

### Indirect diffuse gather

For `be1e7049f0bd75d0` and `c44697c4f620d86e`, an 8×8 tile sends downward rays through the interiors of the scene triangles. The tile uses the first cascade and varies the ray length. Each shader matched on Windows and Linux AMD over 48 inputs with 3,095 words written and 32 words flagged by the verifier as order-dependent or undefined. Moving the scene changed 1,536 words. The combined inputs recorded 156 hits, 119 misses, no invalid rays, no edge hits and no distance ties.

### Distant tiled shadows

The verifier adds a single occupied tile, two light directions and a 19×23 viewport to the ordinary inputs. A 16×16 viewport placed temporal gathers on rounding boundaries and lost the directed inputs. On both AMD systems every compared word matched exactly and no input was dropped. The last column counts words that changed when the scene moved.

| Program | Inputs | Written words | Scene-dependent words |
| --- | ---: | ---: | ---: |
| `17829ac71aab4e8d` | 60 | 504 | 100 |
| `e8c962358d862e3f` | 31 | 475 | 256 |
| `a1b20bc47e3c9597` | 29 | 146 | 64 |

A later replay of temporal leak plugging (`afeea48bbb9913ad`) adds 16 occupied tile inputs. On both systems all 78 inputs matched exactly with no drops. Written words increased from 224 to 2,416 and covered branches from 47 to 56 of 133. Moving the scene changed five words. With only four extra inputs, the verifier aimed the scene differently and 364 words changed, but that run covered just 43 branches. The 76-path matrix includes the 16 extra inputs.

The next Linux AMD replays add five tiles per shader with instance masks
set to 255, including a leak-plug tile with bit 13 alone. Each unmasked
scene has a matching distant control. Both packaged shaders matched
exactly with no drops, exclusions or unstable words and reached all
four store sites. Windows replay is pending.

| Program | Inputs | Words written | Branches taken both ways | Scene-dependent words |
| --- | ---: | ---: | ---: | ---: |
| `17829ac71aab4e8d` temporal | 65 | 1,096 | 42 → 52 of 101 | 100 → 192 |
| `afeea48bbb9913ad` temporal leak plugging | 83 | 3,184 | 56 → 70 of 133 | 5 → 174 |

The two non-temporal passes split each tile across two workgroups.
The new unmasked cases dispatch both groups, including a partial tile
with a 9×11 viewport. On Linux AMD both packaged replacements matched
exactly with no drops, exclusions or unstable words. Each exercised both
store sites. Branch coverage remains below half for each. Windows
replay is pending.

| Program | Inputs | Words written | Branches taken both ways | Scene-dependent words |
| --- | ---: | ---: | ---: | ---: |
| `a1b20bc47e3c9597` | 41 | 1,806 | 34 → 68 of 156 | 64 → 209 |
| `e8c962358d862e3f` leak plugging | 47 | 3,291 | 24 → 78 of 185 | 256 → 1,104 |

On Linux AMD, masking the primary structure at table 1, dword 24
while leaving the fallback at dword 8 visible exercised the second
query after a primary miss. Each shader gained four such inputs.
The first also gained a non-opaque primary case. Both packaged
replacements reached the existing coverage threshold with exact
agreement, both stores covered and no drops, exclusions or unstable
words. Windows replay is pending.

| Program | Inputs | Words written | Branches taken both ways | Scene-dependent words |
| --- | ---: | ---: | ---: | ---: |
| `a1b20bc47e3c9597` | 46 | 2,742 | 68 → 78 of 156 | 209 → 333 |
| `e8c962358d862e3f` leak plugging | 51 | 4,143 | 78 → 93 of 185 | 1,104 → 1,104 |

On December 15 Windows AMD reproduced the two final rows above and
the two temporal rows with 65 and 83 inputs. Across the four tiled
distant shadow replacements, 245 inputs matched on 11,165 written
words. No inputs dropped or varied between host runs. Scene changes
affected 192, 333, 174 and 1,104 words for the temporal, ordinary,
temporal leak-plug and ordinary leak-plug shaders respectively.

The verifier creates these pipelines before retaining scene references
and limits the tile list and read-only tables. All 41 initial reference
traces per shader retained their signatures against the original
layouts. Windows jobs peaked at 197, 302, 261 and 320 MiB respectively.
The matching scene totals support the tested branches only.

Ten further tiled shadow replacements retained all 410 initial
reference signatures after shortening the read-only arrays. Linux
AMD reproduced the existing scene counts and verdicts on all ten.
Windows AMD reached the same coverage on four far-only variants.

| Replacement | Inputs | Scene-dependent words | Windows and Linux |
| --- | ---: | ---: | --- |
| `221925bf9ed4e06e` | 124 | 3,352 | Exact on compared words |
| `22f3f0f74693bff9` | 96 | 2,849 | Exact on compared words |
| `534b3645dd344ab2` | 209 | 2,762 | Exact on compared words |
| `813783478ebb80e6` | 161 | 1,456 | Exact on compared words |

Windows pipeline creation ran out of memory under the 768 MiB job
limit for `1250dc0656b3c091`, `693d1d787d4a22eb`, `7ec122fc9eedf367`,
`a41f0b553a07e79d`, `fb515ca95d694c18` and `ffd9788ba9fec033`.
Their earlier Windows scenes still have weak coverage.

Of 64 Linux AMD replacements, 25 now match exactly with adequate
coverage, 12 require float tolerance and one requires append ordering
with adequate coverage. Another 25 have weak coverage and the far
V-buffer mismatch remains.

A timing experiment replaced the empty contact-ray loop with one call to
`Proceed` on the original 78 leak-plug inputs. All buffers matched
across 146 pairs on Linux AMD. For seeds 26001, 26003, 26008 and 26010
the median paired time changes after two warmups were −0.24%, +0.27%,
+0.05% and −0.09% respectively over 16 pairs each. The original loop
remains in the replacement.

### Distant LOD light shadows

For `b0f711280e298008`, the ordinary inputs produced no rays. The verifier adds two single-light tiles and one two-light tile with matching screen and depth bounds. On each AMD system 57 inputs wrote 2,456 words with zero drops. Five words needed float tolerance. Moving the scene changed 15 words. The reference observed 48 hits and 47 misses. Branch coverage remains weak at 47 of 188.

A later Linux AMD baseline ran 56 inputs with 43 of 188 branches
covered both ways. Adding 32 uniform material tags to the single-light
viewport raised this to 67. The two-light cases use a 19×23 viewport
to keep depth samples off rounding boundaries. They vary the cone and
segment fields and include 33- and 64-record lists with a light in the
last slot. Eight inputs run again with a masked primary structure at
table 1 dword 16 and a visible fallback at dword 8, and again with a
non-opaque scene.

The packaged replacement and interpreter each wrote 8,034 words on
124 inputs with no drops, exclusions or repeat variation. Of these,
141 matched only within float tolerance. Moving the scene changed
1,219 compared words. Both store sites ran. Coverage remains weak
at 2,847 of 4,130 instructions and 76 of 188 branches taken both ways.
Windows replay is pending.

Sharing the two viewports and six signed light directions reduced
distinct input buffer storage across the 68 added cases from 842.7 to
182.7 MiB. This counts each shared byte vector once before binding the
scenes. The BLAKE3 digest of the ordered seed and buffer bytes was
unchanged, as were the Linux AMD results above.

Four more positions for the first light in the pair steer the second
ray direction through the scene. Each runs with the visible, masked
primary and non-opaque configurations. The masked primary exercises
the fallback query. The fourth position adds four scene-dependent
words that the first three positions missed.

The 136-input Linux AMD replay of the packaged replacement covered
3,524 of 4,130 instructions, 108 of 188 branches both ways and both
stores. Of 8,418 words written, 142 required float tolerance. Moving
the scene changed 1,223 compared words. There were no drops, exclusions
or changes on repeated runs. This clears the coverage threshold on
Linux.

Windows AMD subsequently covered the same 3,524 instructions,
108 branches both ways and both stores. On 136 inputs the replacement
and reference each wrote 8,418 words. Windows needed 147 float checks.
Moving the scene changed 1,223 words. No input dropped and no words
were excluded or changed between host runs. The two Windows jobs peaked at
434 and 438 MiB. This clears the Windows coverage threshold as well.

Keeping at most 256 light records for the directed cases reduced
distinct input storage across the 136 cases from 468,795,804 to
167,229,924 bytes. These cases scan at most 64 records. All 136
Linux reference signatures matched before and after, including the
read bytes, instruction counts, changed outputs and scene changes.
The Linux GPU verdict and coverage were unchanged.


### Particle collision

For `caf96a3229145fa6`, the verifier sends four particles through the scene with different instance masks. The geometry records have matching generation IDs and a packed normal so the shader can apply its collision response. On both AMD systems 37 inputs wrote 627 words, including 18 that matched only within floating-point tolerance. Moving the scene changed 84 words. These checks leave other material and normal formats untested.

The later Linux AMD replay varies the vertex normal format, packed sign
and direct normal selection in seeds 25101–25104. Seeds 25202–25203
start above the mirrored floor with its geometry generation set and
change which lanes miss. Of 3,750 instructions, 3,002 ran. Both paths
ran at 99 of 181 branches, up from 77. All 14 store sites wrote.
Across 43 inputs the packaged shader and reference each wrote 703
words. Moving the scene changed 160 compared words. There were 24
float-only matches, no drops, no unstable words and no exclusions.
A Windows AMD replay with the same input and replacement binaries
reproduced the Linux report, including the branch and store counts,
all 160 scene-dependent words and all 24 float checks. The Windows
job peaked at 490 MiB. Both devices now clear the coverage threshold.
The comparison remains conditional.

### Material resolve

The archive contains 1,000 distinct `CS_RaytracingResolve` programs. A Linux AMD run with four ordinary seeds and the packed texture input where applicable had 422 exact matches, 575 programs without a comparable write and three skipped. Resolves consume queued hits. Random buffer contents can leave the queue empty or send the hit to a different material.

The verifier now adds one queued hit when it recognizes the list, material and dispatch inputs. It identifies the R32 inputs between the packed hit and coordinate fields, including layouts with extra structured views. The hit and dispatch select the same material. Some screen variants also read a two-bit tag at pixel zero. Character materials can use the same field for different texture dimensions, so this path selects the sampled 2D descriptor. To replay that input alone, run

```text
shader-diff.exe shaders.rpf --card-wide --filter RaytracingResolve --seed 1073741827
```

For a normal batch with seed 3, the verifier keeps the initial runs and tries up to five more inputs when the reference has no comparable write. It stops at the first comparable reference write, before running the host shader. The extra inputs include a four-pixel row to exercise implicit derivatives. Single-seed runs stay reproducible. A batch can still report dropped seeds and words excluded from comparison.

Linux and Windows AMD runs reached all 1,000 programs using four ordinary seeds and the automatic inputs. Linux used `--card-wide --filter RaytracingResolve` with a fresh resume file. Windows used `--card-only --host-wave 64` in batches and included the earlier result for `41819a1d0f885f45` from the same build.

Every program received the same verdict on both systems. On each system, 986 matched exactly on compared words and 14 needed float tolerance. The host wrote 19,016 words across 5,140 inputs. Nineteen words needed tolerance and one was excluded for head material `a1266cc7391ae0d6`. The reference dropped 53 additional inputs across 44 programs before GPU execution. These checks leave other modes and branches untested and do not establish end-to-end ray tracing.

### Windows probe scene replays on December 15

The four replacements below now clear the existing half-coverage
threshold on both AMD systems. Each Windows run used the Linux
replacement binary and scene inputs. Every run completed without
drops, excluded words or changes between repeated dispatches.

| Replacement | Inputs | Instructions | Branches taken both ways | Stores | Scene-dependent words | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aeb93e0888250bd3` | 76 | 3,673/4,279 | 111/216 | 22/33 | 178 | 279 |
| `3adb6fc86da11a5b` | 117 | 3,051/3,320 | 90/166 | 11/11 | 14,086 | 228 |
| `9ac4b1d124bf5473` | 123 | 2,358/2,650 | 72/130 | 11/11 | 12,890 | 214 |
| `f22a76fcb967ee59` | 121 | 3,206/3,934 | 97/194 | 11/11 | 12,100 | 334 |

The primary gather reported 5,582 console writes and 5,587 host
writes, with five float checks. Keep this result conditional. The
three screen-probe replacements matched exactly on 35,122, 33,627
and 33,201 written words respectively. The mixed far case reached
exactly half of the conditional branches.

To fit the memory budget, the test harness used two reference
workers, shared identical buffer contents, released trace data after
coverage accounting and limited one read-only structured buffer to
256 records of 2,044 bytes. This was table 0 entry 20 for the primary
gather and entry 28 for the screen probes. Across all 437 inputs the
original and reduced reference reports matched byte for byte,
including hashes of read addresses and values, changed outputs,
exclusions and packed RTZ references where present. The scene counts
and coverage also matched. These runs exercise synthetic scenes.

#### Windows primary gather with far geometry

The extended Windows run for `3592426e3e9142d8` failed on input
40087 with device removal and `DXGI_ERROR_DEVICE_HUNG` (0x887A0006).
The shipped replacement completed 87 dispatch pairs before this
input. The process returned success because the verifier reported
the failure in its verdict. Check the verdict even on a clean exit.

This was the first additional scene. It reused primary input index
70 with all instance masks cleared. The reference reached 6,347
of 7,710 instructions, 196 of 386 branches and 22 of 33 stores.
Its 1,045 scene-dependent words describe the reference corpus.
The table records zero verified scene words for this failed run.
The earlier weak comparison covered 728 scene-dependent words.

Pipeline creation had failed under a 768 MiB limit for both the
original shader and an experimental version with one query object.
Only the original ran under a 1 GiB limit, peaking at 882 MiB.
This test does not isolate the cause. Hold the failing case out
of routine Windows runs pending investigation.

### Directed shadow comparisons

On December 15, Windows AMD replayed the extended shared-shadow inputs
for `51ada146938b49a2`. Both devices now have 84 scene-dependent words
and 54 of 104 branches taken both ways. Windows executed 1,815 of
2,120 instructions and both stores, clearing all three coverage thresholds.
The 41 inputs had no drops. The reference wrote 116 words and Windows
wrote 112. The comparison excluded 32 words. The remaining words
matched exactly with no repeat variation. The Windows job peaked at
177 MiB. The table below records the earlier 40-word test.

The lit-tile and material inputs produced scene-dependent results on both AMD systems for all 14 paths below. They run alongside the ordinary inputs. Counts are 32-bit output words that change when the scene moves. A weak result still leaves instructions, branches or stores under-tested.

| Program | Paths | Scene words per path | Comparison | Coverage |
| --- | --- | ---: | --- | --- |
| `0873f80dd84a3c5c` | replacement and translation | 40 | exact | no weak flag |
| `51ada146938b49a2` | replacement | 40 | exact | weak |
| `559d9f0184e15fe3` | replacement | 8 | exact | weak |
| `002e93a6cc2aa355` | replacement and heap | 8 | exact | weak |
| `07c93bfb77fecebb` | replacement and heap | 2 | exact | weak |
| `0e64f14fae060d04` | replacement and heap | 4 | exact | weak |
| `96ccb14ef981fd85` | replacement and heap | 8 | within float tolerance | weak |
| `dbdbf36298727135` | replacement and heap | 8 | exact | weak |

### Full shadow atlas regression

Four additional inputs for `07c93bfb77fecebb` select atlas slot zero and place the tiles at the image origin. Seed 23022 exposed two 32-lane waves reducing the same 8×8 tile independently and racing to write its result. Windows wrote zero where the console wrote `0x40`. Linux showed unstable writes. The replacement now reduces all 64 lanes and uses a single writer. On wave32 devices it merges the two partial results in group memory.

Both wave sizes passed 52 inputs without drops on both AMD systems, using both the fixed and heap acceleration structures. The 639 written words matched allowing for atomic append order. Moving the scene changed 66 words, up from two in the earlier comparison above. The run reached all 14 tracked resources but only 52 of 391 branches and 2,597 of 7,290 instructions. Coverage remains weak.

### Additional lit shadow tiles

Eight more lit inputs per shader exercise isolated and overlapping triangles.
On Linux AMD both fixed and heap selectors passed with zero dropped inputs.
The counts below are per selector. Moving the scene measures how many
output words actually depend on the acceleration structure.

| Program | Inputs | Scene words before → after | Branches reached | Stores reached |
| --- | ---: | ---: | ---: | ---: |
| `002e93a6cc2aa355` | 55 | 8 → 32 | 66/422 | 13/16 |
| `0e64f14fae060d04` | 59 | 4 → 39 | 66/439 | 12/20 |
| `96ccb14ef981fd85` | 48 | 8 → 536 | 74/468 | 17/20 |
| `dbdbf36298727135` | 54 | 8 → 22 | 93/769 | 13/16 |

All eight comparisons still have weak instruction and branch coverage.
Four words on each eighth-resolution path needed float tolerance. The
existing exclusions matter here. For example, on the last program the
reference wrote 668 words and the host 667 with 419 excluded. The first
two programs also had unstable host writes. The earlier two-platform
snapshot does not include these extra inputs.

### Two lights and material tags on Linux AMD

The fixed and heap suites retain their single-selector inputs and add
32 uniform material tags plus a mixed tag tile. Additional four-group
dispatches trace the same two tiles for two lights into different atlas
rows. One light uses the fixed structure and one uses the heap. Their
order reverses between suites. Each dispatch binds the heap structure
after its material descriptors. The mixed inputs contribute to program
coverage and output comparison. Only single-selector inputs contribute
to the scene word counts, so neither light can stand in for the other.

| Program | Inputs per suite | Mixed lights | Instructions | Branches both ways | Stores | Scene words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `07c93bfb77fecebb` full | 88 | 9 | 6141/7290 | 217/391 | 10/14 | 45 |
| `dbdbf36298727135` adaptive | 104 | 15 | 12640/14515 | 385/769 | 9/16 | 327 |
| `002e93a6cc2aa355` half | 87 | 11 | 7312/8306 | 233/422 | 13/16 | 20 |

No inputs dropped. Adaptive matched exactly on compared words in each
suite, with 529 exclusions out of 1,689 written. Full and half matched
as per-buffer multisets. Full reordered 35 of 1,543 words in each wave64
suite. The wave32 build reordered 20 and 40 respectively. Half
reordered 48 and 50 of 1,325. Append order can vary between runs.
The Windows snapshot still uses the earlier inputs.

The directed inputs bound large structured buffers to one page before
cloning the tile. In the full and adaptive tests a replay with full-size
lookup tables read at most 16 bytes from table 0 entry 10 and none from
table 1 entries 4 and 5. The original fuzz corpus keeps its buffer sizes.

### Full shadow mask wave size

Use wave32 by default for `07c93bfb77fecebb`. The two waves still
combine results for the entire 64-pixel tile. The source no longer
requests a second wave32 build. With the package compiler flags and
DXIL fixups the output matched the previous wave32 variant byte for
byte at both heap sizes (1,000,000 and 2,097,152). The portable heap
binary is the one verified above.

On RADV Raphael, timestamp one dispatch at a time with fresh buffers.
For each of seeds 1–16, time an 8×8 list of tiles on the standard scene,
first with one light and then with a second light using the heap. Each
starting order includes four warmup pairs and 16 measured pairs per
input, alternating wave size order. The table gives the change in the
sum of the 16 per-seed median times, relative to wave64.

| Groups | Lights | Wave64 first | Wave32 first |
| ---: | ---: | ---: | ---: |
| 64 | 1 | −2.60% | −4.34% |
| 128 | 2 | −3.25% | −3.96% |

Wave32 won on 9 of 16 seeds in each list size with wave64 first,
10 with wave32 first. Some light workloads slowed down. In a separate
test of uniform and mixed tags on seed 1, the 256-group single-light
list took about 3% longer. These are synthetic GPU timings. Windows AMD
performance and a frame-level comparison remain unmeasured.

### Quarter and eighth resolution shadow appends

The quarter-rate pass covers two adjacent 8×8 tiles per group. The
eighth-rate pass covers a 2×2 block. Spacing the groups one tile apart
in a pilot made neighboring writes overlap. The directed inputs now give
each group and each light disjoint atlas coordinates. A test enumerates
the occupied tiles. The quarter-rate reference uses the host sampler for
implicit derivatives, including the sample at 0x92e4 that previously
dropped an input.

On Linux AMD, `96ccb14ef981fd85` seed 64109 then exposed missing
three-word records in table 1 entry 13 on both selectors. The counter
advanced from 208 to 213 but some slots retained their initial contents.
Running just the first group reserved two records and wrote only one.
The light allocation count was six against a limit of 58 in the original
dispatch. Varying the limit did not resolve the problem.

The shader now reserves once per wave and uses `WavePrefixCountBits`
over the writers for each record index. Changing just the rank expression
also fixed the focused comparison. The test ran the four-group input,
each group alone and three counter or capacity variants six times each.
Comparing complete three-word records in the reserved range, the counters
and the untouched tail found 36 failures in 48 original replays. The new
block passed all 48 with each selector order. A separate check sorted
all 12-byte records in the entire output list, including unused slots.
Across both suites it matched 520 of 520 buffers, six only after sorting.
This covered two runs per ordinary input and six per mixed-light input.

| Program | Inputs per suite | Mixed lights | Instructions | Branches both ways | Stores | Scene words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0e64f14fae060d04` quarter | 107 | 12 | 7728/9126 | 230/439 | 12/20 | 145 |
| `96ccb14ef981fd85` eighth | 98 | 16 | 8007/10739 | 249/468 | 20/20 | 1091 |

Both selectors completed without drops. Quarter reordered six of 4,166
words in each suite. Eighth matched on compared words with the fixed
selector first, excluding 1,023 of 9,513 words. The other order reordered
56 words. Keep both keys conditional. Windows results in the table are
historical and predate the eighth-rate correction.

### Full-resolution shadow tiles

For `4e816e1ef600ddcf` the console sets the shared-memory address to zero at 0x1ee0 before the load at 0x1ef0. The replacement now reads that slot directly. Previously inactive lanes could index past the array using float bits, although only lane zero consumed the load. The wave32 fallback also combines both halves of the tile before testing visibility, distance and variance.

Sixteen additional inputs exercise inline and allocated tiles. Instruction coverage rose from 1,266 to 1,765 of 1,829 and branch coverage from 25 to 40 of 100. Both wave sizes on both AMD systems matched 3,025 words over 45 inputs allowing for atomic append order, with zero drops. The old wave64 build also passed those comparisons. Moving the scene still changed just six words.

### Shadow material tags

The full-resolution and checkerboard shaders now share a 32-entry
table of flags indexed by the five-bit material tag. Full resolution
also uses a second result of the original tests. It keeps the loaded
byte except for tags 26, 27, 30 and 31.

The verifier adds a uniform pair of 8×8 tiles for each tag and a
mixed pair containing every tag twice per tile. It uses inline tiles
for full resolution and allocated tiles for checkerboard. The packaged
Linux AMD results below count branches taken both ways in the console
reference. Moving the scene measures the number of compared words
that depend on the ray query.

| Program | Inputs | Host words | Branches before → after | Scene words before → after |
| --- | ---: | ---: | ---: | ---: |
| `4e816e1ef600ddcf` full resolution | 78 | 3,322 | 40 → 75 of 100 | 6 → 70 |
| `559d9f0184e15fe3` checkerboard | 73 | 3,894 | 44 → 83 of 113 | 3 → 1,084 |

All inputs ran without drops. In the full-resolution wave64 replay,
four words differed in atomic append order with equal per-buffer
multisets. Wave32 matched on compared words with 42 excluded. The
checkerboard shader matched on compared words with 19 excluded.
On December 15 Windows AMD reproduced both rows with zero drops.
Full resolution (wave64) had the same four append differences and
42 excluded words. Checkerboard (wave32) matched with 19 excluded.
Five smaller batches reproduced the full-resolution result.

The verifier now keeps 512 light and shadow records and one view
constant record for these two programs. For each program, 41 seeds
with ordinary, inline and allocated tiles gave identical instruction
counts, read addresses, data at those addresses and changed buffer
contents before and after. The scene verifier uses the system allocator.
The full-resolution replay previously exhausted a 256 MiB Windows job
even with the smaller tables. The complete Windows runs peaked at 241
and 232 MiB respectively. These are verifier memory measurements.

The comparison below uses Linux AMD GPU timestamps on two groups.
Each interval contains 40 dispatches with UAV barriers. Each column
reports the median paired change in time over 32 pairs after two
warmup pairs, alternating which version runs first. Both versions
saw the same inputs. Full resolution used allocated tiles from seed
2 for timing, separate from the inline seed 39 verification cases.
Checkerboard used seed 35. Every output buffer matched across all
594 pairs, including the other uniform tags checked once each.

| Pass | Tag 2 | Tag 9 | Tag 19 | Tag 29 | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full resolution wave64 | −1.07% | −1.96% | −4.32% | −3.55% | −4.59% |
| Full resolution wave32 | −0.86% | −0.87% | −4.07% | −4.07% | −3.51% |
| Checkerboard wave32 | −0.39% | −2.58% | −6.06% | −4.79% | −4.92% |

### Inactive lanes in temporal shadows

The console's quad permutations with FI set read the source register even when its lane is inactive. HLSL `WaveReadLaneAt` needs an active source. For `a96bb7e19625fc8d`, the inactive register trace includes pixel centers, depth and a prior shadow output. The replacement saves those values before divergence and reads from a live lane when the neighbor is inactive.

The five corrected temporal replacements below ran on both AMD systems with no dropped inputs. The two tolerance columns count words that matched only within the existing float tolerance. The verifier also excludes ambiguous writes under its normal rules. Every row still has weak branch coverage. The Linux repeat run compared two dispatches of each input.

| Program | Inputs | Words written | Scene words | Windows tolerance | Linux tolerance |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a96bb7e19625fc8d` | 66 | 3,876 | 1,190 | 81 | 75 |
| `c2d3fdeffa839418` | 93 | 1,029 | 437 | 22 | 15 |
| `d50c03da6d935d87` | 94 | 2,937 | 1,194 | 0 | 0 |
| `f656e96a62bb116b` | 63 | 11,101 | 483 | 0 | 0 |
| `ffd9788ba9fec033` | 112 | 1,341 | 133 | 0 | 0 |

For `f656e96a62bb116b`, eight additional inputs selected for long rays raised the number of compared scene-dependent words from 3 to 483 on each AMD device. Both reported 63 inputs with zero drops, 663 excluded words and no variation between repeated host runs. Branch coverage rose from 133 to 143 of 370, still below half. All 21 store sites ran.

A diagnostic that supplied zero for all inactive sources also passed the `a96bb7e19625fc8d` inputs. Retain the register trace as a separate check on the implementation.

### Temporal shadows at one ray per eight pixels

The two one-in-eight replacements use the shared shadow flags on both
the direct and neighboring depth paths. The verifier adds 32 uniform
tags and a mixed tile. Every 2×4 block has one column with depth and
one without it. A 19×23 viewport keeps gathers off half-texel boundaries.
For far-only rays the scene and its distant control are eight times
larger to put geometry beyond the start of the ray.

Both packaged shaders matched exactly on compared words on Linux and
Windows AMD. Each device reproduced the counts below with all 21 store
sites executed, zero dropped inputs and no unstable outputs.

On Windows the standalone pipeline builds peaked at 438 and 298 MiB.
The verifier now builds these two pipelines before retaining the
reference results. It still checks the reference and instruction budget
before dispatch. The Windows runs fit a 512 MiB job. Across 41 seeds
per shader, shortening the four read-only tables preserved instruction
counts, read addresses, the values read and changed buffer contents.
These reference checks supplement the full scene runs below.

| Program | Inputs | Written | Excluded | Branches taken both ways | Scene words |
| --- | ---: | ---: | ---: | ---: | ---: |
| `d50c03da6d935d87` | 127 | 29,337 | 302 | 219 → 264 of 510 | 1,194 → 14,026 |
| `f656e96a62bb116b` far only | 96 | 43,441 | 663 | 143 → 224 of 370 | 483 → 24,875 |

Linux AMD timing used the same 33 added tiles per shader with 40
dispatches per interval and a UAV barrier after each dispatch. All
556 paired outputs matched bit for bit. The table gives median paired
changes in time over 48 pairs per column after two warmups, alternating
order. The remaining tags ran once per implementation.

| Pass | Tag 2 | Tag 9 | Tag 19 | Tag 29 | Mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Temporal | +0.42% | +0.15% | −1.14% | −0.71% | −0.84% |
| Far only | −2.09% | −1.95% | −3.60% | −2.67% | −3.07% |

### Temporal shadows at one ray per four pixels

The quarter-rate passes now share the same five-bit material lookup
for direct and neighboring samples. The mixed tile assigns tags to
2×2 blocks. The near pass also tests alternating rows of missing
depth. The far pass uses the enlarged scene and control above.

On Linux AMD both replacements matched exactly on compared words,
with no dropped inputs or differences between repeated dispatches.
Windows AMD reproduced the near pass row with no dropped or unstable
inputs. The far pass exceeded the 512 MiB process budget during pipeline
creation. With a 768 MiB job limit it peaked at 730 MiB on Windows AMD
and reproduced the 78 inputs, 17,279 written words, 315 exclusions
and 8,811 scene words below. No inputs dropped or varied between runs.

| Program | Inputs | Written | Excluded | Branches taken both ways | Scene words |
| --- | ---: | ---: | ---: | ---: | ---: |
| `9ad3577822ed8af2` | 107 | 17,317 | 100 | 149 → 224 of 446 | 1,007 → 16,397 |
| `9701445db7a7e2f9` far only | 78 | 17,279 | 315 | 71 → 161 of 306 | 1,089 → 8,811 |

All 557 old/new output pairs matched bit for bit. With the same
40-dispatch timing procedure as above, median paired time fell 0.31%
for the near pass and 1.18% for the far pass across 240 pairs each.
Total timed GPU duration fell 0.57% and 0.09% respectively. These
small differences describe single-group tests on Linux AMD.

### Half-rate and full-rate directional shadows

Six compute passes now use the host sampler for implicit derivatives
during reference execution, as pixel shaders do. The reference computes
gradients. Texture and sampler decoding and hardware filtering remain
shared assumptions. Without this sampler the interpreter dropped all
33 extra material tiles on each pass. A second pattern with depth at
every third texel shifts the valid columns between rows.

Linux AMD reported no dropped inputs and no variation on repeat runs.
All six passes cleared the coverage threshold. The full-rate far pass
uses a different history for sparse depth. The three near passes add
material and depth combinations that exercise both depth recovery paths.
Windows AMD replayed `a96bb7e19625fc8d` with all 131 inputs and
the same 11,899 scene words. Of 16,137 written words, 81 required float
checks on Windows versus 75 on Linux. Both excluded 865 words.
Windows AMD reproduced the `b1e1f8b58b12a8bb` row below, with 5,082
written words. The far-only pass `881646f629ed5b13` also matched
the Linux scene, float check and exclusion counts.

Three Windows pipelines exhausted the 512 MiB job during creation.
With a 768 MiB limit and one job at a time, all three reached the
Linux input, scene word and exclusion counts below. Windows float
checks numbered 35 for `43ce3255529b200a`, 22 for `c2d3fdeffa839418`
and zero for `e9c39e7efe3c508d`. Peak job memory was 616, 670 and
590 MiB respectively. None of the five Windows replays dropped
inputs or showed variation between host runs.

The four shadow shaders `b1e1f8b58b12a8bb`,
`43ce3255529b200a`, `c2d3fdeffa839418` and `881646f629ed5b13`
use the same shortened buffers. With the host sampler enabled,
all 164 reference traces retained their instruction counts, reads
and changed buffers. Peak Windows job memory for the reference
checks fell from 272 to 240, 284 to 244, 286 to 251 and 243 to
203 MiB respectively. These measurements exclude the scene dispatch.

The quarter-rate pair and these two half-rate and full-rate passes
share the four large read-only tables used by the one-in-eight pair.
Shortening them preserved the recorded reads, instruction counts and
changed buffers for 41 inputs each. For the full-rate near pass, 15
of the initial 41 inputs dropped with both sizes. Enabling the same
host sampler used for material tiles recovered all 15 with both sizes.
These reference checks do not establish a match on the GPU.

| Program | Inputs | Branches taken both ways | Scene words | Within tolerance only | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: |
| `a96bb7e19625fc8d` | 131 | 289/506 | 11,899 | 75 | 865 |
| `b1e1f8b58b12a8bb` | 129 | 270/488 | 1,134 | 5 | 53 |
| `43ce3255529b200a` | 186 | 404/768 | 1,024 | 36 | 195 |
| `c2d3fdeffa839418` | 166 | 396/786 | 10,199 | 15 | 206 |
| `e9c39e7efe3c508d` | 155 | 390/762 | 1,297 | 0 | 315 |
| `881646f629ed5b13` | 141 | 262/482 | 385 | 39 | 107 |

### Tiled directional shadows

Inputs 43400–43439 select the first tile at the origin with a mix of
empty, half-covered and full depth blocks. The first 32 vary the material
tag. Eight more vary the world and tile flags. Far passes use a scene
scaled by eight. The Linux AMD run reached every store site in all ten
passes, with less than half of the branches covered in each. Windows
results in the matrix predate these inputs.

Five replacements differed on the expanded Linux run.

| Program | Inputs with differences | Example |
| --- | ---: | --- |
| `693d1d787d4a22eb` | 35 | 180 words on 43400, including zero versus `0xffffffff` |
| `22f3f0f74693bff9` | 1 | Three words on 43438 |
| `7ec122fc9eedf367` | 2 | Five words on 43432 and 28 on 43439 |
| `221925bf9ed4e06e` | 1 | Seven words on 43439 |
| `a41f0b553a07e79d` | 32 | Eight words on 43400 |

For the first four programs, hiding all geometry cleared the differences
on 43400, 43432, 43438 and 43439. Forcing opaque geometry reproduced
them. Strict floating-point compilation and saving the accepted candidate
directly both left failures in all five programs. Keep these packed
outputs outside the rounding exceptions.

The far quarter-rate pass `22f3f0f74693bff9` now saves quad sources
before each depth split. The console can read the prior register contents
of an inactive lane. The replacement reads only live lanes and uses the
saved value otherwise. Setting every inactive source to zero changed the
reference on input 43438. The corrected Linux run matched 80 inputs with
no drops, no repeat changes, and 1,387 excluded words among 18,177 written.
A separate comparison without exclusions matched every word of outputs
10–12 on all 40 new inputs. Coverage is still weak at 259 of 659 branches.

The far half-rate pass `a41f0b553a07e79d` has different registers at
the same depth splits. Preserving its sources cleared all 32 failing
inputs. Linux AMD matched all 152 inputs, with 27 float differences
within tolerance, 493 exclusions and no repeat changes among 8,925
written words. Comparing outputs 10–12 without exclusions on the 40 new
inputs found seven float differences in output 10 and none in 11 or 12.
Branch coverage remains weak at 379 of 1,159.

In the near quarter-rate pass, saving inactive quad sources left a
12-word discrepancy on input 43435. Lane 6 took the wrong ray path.
The console computes a scalar AND with 128 and tests it twice, at
0x3ec and 0x498. The second test in the replacement used bit 7 as a
lane mask, so only lane 7 compared depths. The enclosing branch already
guarantees the flag is set. Running that comparison for all active lanes
also cleared the two eighth-rate failures.

| Program | Linux inputs | Words written by reference | Excluded | Changed on repeat |
| --- | ---: | ---: | ---: | ---: |
| `693d1d787d4a22eb` | 127 | 18,028 | 4,776 | 0 |
| `7ec122fc9eedf367` | 127 | 36,080 | 898 | 3 |
| `221925bf9ed4e06e` | 109 | 36,796 | 707 | 1 |

All three matched on compared words, without drops or float tolerance.
Outputs 10–12 also matched without exclusions on the 40 added cases
per program. The repeat differences and weak branch coverage remain open.

Five repeats of each of the 87 near and 69 far original inputs found
variation on five near inputs and one far input with two groups.
Restricting each dispatch to one group eliminated variation in this
sample. These repeats start from identical inputs. They show sensitivity
to group count and do not establish rounding drift across frames.

With both fixes in place, replacing three material branches with the
shared flag table in `693d1d787d4a22eb` reduced median paired GPU time
by 3.59% and total interval time by 3.94% on Linux AMD. The timing used
five inputs with 48 alternating pairs each after two warmups per input,
40 dispatches with UAV barriers per interval. Both versions produced
identical buffers on all 40 added inputs. The far quarter-rate pass kept
its branches after a separate test measured a 2.05% slowdown.

A later experiment removed redundant offset checks from the alpha
loads in `693d1d787d4a22eb`. The Windows DXIL shrank from 229,240 to
222,168 bytes but pipeline creation still ran out of memory under the
768 MiB limit. On Linux AMD, both builds gave identical results over
205 inputs, including 40,850 words written, 15,722 excluded and 21,493
changed by moving the scene. Both reached 550 of 1,075 branches in
both directions and all 19 stores.

The smaller shader took 1.18% longer by median paired GPU time and
1.09% longer in total. It won 35 of 240 pairs and had a higher median
time on each input (43402, 43409, 43419, 43429 and 43432). As above,
each input had two warmups and 48 measured pairs. Keep the original
offset checks.

The far quarter-rate and both half-rate variants also had the scalar
flag treated as a lane mask. Replaying them after correcting the branch
left the Linux verdicts and scene-dependent word counts unchanged. The
near half-rate pass `ffd9788ba9fec033` matched on compared words over
149 inputs, with three drops, 816 exclusions, no repeat changes and
135 scene-dependent words. Only 335 of 1,990 branches were covered.

Two far temporal variants now meet the existing Linux AMD coverage
thresholds. The new inputs vary material tags, alpha tests, stencil and
depth agreement with two-sided non-opaque casters. A second scene moves
the casters away to isolate outputs that depend on geometry.

| Program | Inputs | Instructions | Branches taken both ways | Store sites | Scene-dependent words |
| --- | ---: | ---: | ---: | ---: | ---: |
| `221925bf9ed4e06e` | 124 | 16,561/21,065 | 380/755 | 31/31 | 3,352 |
| `22f3f0f74693bff9` | 96 | 12,570/16,632 | 330/659 | 19/19 | 2,849 |

Neither run dropped inputs or needed float tolerance. The eighth-rate
pass had 970 excluded words and two words that varied on identical
dispatches. The quarter-rate pass had 2,059 exclusions and no repeat
changes. The exact verdict applies to compared words only. Both branch
counts barely clear half. Windows still needs these inputs replayed.

### Packed outputs in tiled directional shadows

All ten tiled shaders write packed fields to table 1 entries 11 and 12.
The verifier now requires bitwise agreement on compared words in both
outputs. Entry 10 retains float comparison. The Linux AMD replays of
the eight passes outside the boundary investigation covered 1,076
inputs with 12 drops in addition to those inputs. No new packed
differences appeared. The 27 tolerance words in `a41f0b553a07e79d`
and nine in `fb515ca95d694c18` survived the stricter check. The usual
exclusions still apply, including four words of difference between
the reference and host write counts on `221925bf9ed4e06e`.

### Near temporal shadows at a triangle boundary

The near quarter-rate and eighth-rate passes now use 51 additional
caster tiles at the original scene scale. The tiles mix stencil values,
depth history and direct or alpha-tested acceptance. Linux AMD matched
the compared words on all 178 inputs per shader before the fixed-light
cases. A direct comparison of all words in outputs 10–12 on the 51 new
tiles also matched. The eighth-rate pass still had three words that
varied between repeated dispatches in the larger run.

Four more tiles disable angular jitter and give the light direction
components (0.6, −0.8, 0). Table 1 entries 11 and 12 contain packed
fields. A perturbed reference run can change a hit into a miss, so the
verifier now checks those fields bit for bit before applying numerical
exceptions. The usual race and repeat exclusions still apply.

| Linux AMD replacement | Branches taken both ways | Stores | Scene-dependent words | Differing words by input |
| --- | ---: | ---: | ---: | --- |
| `693d1d787d4a22eb` | 449/1,075 | 19/19 | 19,101 | 46046 (228), 46051 (28), 46346 (90) |
| `7ec122fc9eedf367` | 471/1,171 | 31/31 | 10,385 | 46046 (508), 46234 (15), 46346 (180) |

At input 46046, entry 12 word 8 in the quarter-rate shader was zero
on the reference and `0xb4` on AMD. In the eighth-rate shader word 16
was `0x100` versus `0x1ff`. All 1,049 differing words matched a perturbed
reference value under the previous comparison. Ordinary float proximity
alone cannot explain these matches.

A traced ray from (0, 0, −0.0010019531) along (−0.6, 0.8, 0) reaches
the mirrored floor at y = 4 and x = −3 in f32, on its outer edge.
To reproduce the control, translate instance 4 of the near caster scene
by −0.02 and then +0.02 along x from the original position. On all four
fixed-light inputs for both shaders, both offsets cleared every raw
difference in outputs 10–12. Changing only the sign of zero in the
direction left discrepancies. Keep these cases classified as unresolved
geometry-boundary differences. They do not establish feedback drift
or justify a change to half rounding. Windows retains earlier results.

#### Reflected floor edge controls on Linux AMD

For 46046, 46051, 46234 and 46346 the verifier now also tests the two
f32 neighbors of the light's x component. Add 1,000 to the seed for
the smaller value and 2,000 for the larger one. The original seeds and
packed comparisons are unchanged. Both programs matched every raw word
of entry 12 on all eight additional inputs each.

Evaluating the plane intersection in f64 using the actual f32 ray
components gives x = −3.0000000745 at y = 4 for the original ray.
The adjacent directions give −2.9999997765 and −3.0000003725.
In a separate inline query with the same origin, mask 0x80, opaque
hits and distance range [0, 4000], the smaller magnitude hit instance
4, primitive 11. The original and larger magnitudes missed. This
reproduces the switch without evaluating the shadow material.

A second sweep used (−0.75, 1, 0), exactly on the edge, and its f32
neighbors in x. The same hit, miss, miss sequence occurred as the
magnitude increased. Both full shaders reproduced their original
entry 12 mismatch counts at the center and matched on either side.
Removing the mirror, reversing the winding and flipping the diagonal
also preserved the original counts in every combination.

Even at an exact ratio of 3/4 the hardware result depends on scale.
The isolated query hit primitive 11 with (−0.5625, 0.75, 0) and
(−0.65625, 0.875, 0). A blanket rule to reject edge hits would
therefore be incorrect. Keep both mismatches open. No ray bias or
rounding change was applied.

The expanded Linux AMD runs increased scene-dependent words from
19,101 to 19,834 at quarter rate and from 10,385 to 11,642 at eighth
rate. Branch counts stayed at 449 and 471 respectively. Windows
results predate these controls.

#### Rechecking rounded triangle edges

The fixed-light inputs above now get a second reference traversal for
the two hardware-query replacements. If the f32 projection reports a
hit with a zero edge function, the replay checks the signs of the three
scalar triple products of the original ray direction and consecutive
origin-relative vertices in f64. Opposite signs establish a miss for
that calculation. Otherwise the original node result stands. In
particular, a ray exactly on a shared edge still hits both triangles.
The ordinary interpreter and the shaders retain their original arithmetic.

The `triangle_edge` count records strict packed differences explained
by that replay. Every changed word must match bit for bit on both GPU
dispatches, including words excluded from coverage. Every compared
change must be a packed mismatch. A mixture of the two references fails.
The count is included in the historical `float` approximation total.
No float tolerance applies to these packed values.

On Linux AMD the four fixed-light tiles and their eight adjacent controls
per shader changed only the six original failing cases. The replay
changed 400 words at quarter rate and 719 at eighth rate. Both dispatches
matched all 1,119. Of these, 54 and 16 respectively were already excluded
and remain outside the comparison count. The original mismatch counts
above remain reproducible with the ordinary reference.

The 190-input Linux AMD runs dropped no inputs. The eighth-rate host
wrote two fewer words than the reference. The three unstable words
were outside the replay changes.

| Rate | Reference writes | Host writes | Excluded | Unstable | Compared edge words | Scene-dependent words |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quarter | 36,558 | 36,558 | 13,883 | 0 | 346 | 19,834 |
| Eighth | 72,658 | 72,656 | 1,690 | 3 | 703 | 11,642 |

This explains a boundary in the synthetic scene. It does not establish
the console hardware's tie rule, or measure temporal feedback. Both
190-input runs fell below half of branches taken both ways. Windows AMD
has yet to run this check.

#### Near shadow continuation coverage

Fifteen more tiles for `693d1d787d4a22eb` combine sparse or empty
history and geometry flags 0x2000 and 0x2003 with the original casters
and two stacks of parallel surfaces. Spacing is 0.025 with the
original winding and 0.5 with the winding reversed. This exercises the
path after a short hit. The 205-input Linux AMD run covered 21,773
of 26,438 instructions, both directions of 550 of 1,075 branches
and all 19 stores. Scene-dependent words increased to 21,493.
Both sides wrote 40,850 words. There were 15,722 exclusions, no
unstable words and no dropped inputs. Only the original 346 packed
words required the edge replay. Keep the result conditional.

Sixteen additional tiles for `7ec122fc9eedf367` use the same three
layouts. Across 206 inputs, Linux AMD covered 26,061 of 31,057
instructions, both directions of 597 of 1,171 branches and all 31
stores. Moving the scene changed 16,393 compared words. The reference
wrote 82,616 words and the host 82,614. The run excluded 3,792 words,
one word varied between dispatches and no inputs dropped. The same
703 words required the edge replay. This result is also conditional.
Neither expanded corpus has run on Windows AMD.

### Additional far caster checks

Eighteen additional tiles per shader tested direct acceptance and alpha
tests on two-sided non-opaque casters. All three Linux AMD runs reached
every store. No inputs were dropped and no outputs changed on repeat
dispatch. Coverage remains weak on all three. Windows results still
refer to earlier inputs.

| Program | Inputs | Instructions | Branches taken both ways | Stores | Scene-dependent words | Excluded | Float tolerance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `a41f0b553a07e79d` | 170 | 16,060/26,742 | 450/1,159 | 13/13 | 6,798 | 736 | 27 |
| `534b3645dd344ab2` | 146 | 12,103/24,496 | 376/1,123 | 10/10 | 2,444 | 372 | 0 |
| `813783478ebb80e6` | 120 | 13,075/25,442 | 417/1,132 | 10/10 | 1,063 | 375 | 0 |

Sharing the original tile buffers between the two sets of tests saved
111, 148 and 74 MiB respectively in distinct input allocations, rounded
to the nearest MiB. The concatenated input buffer hashes matched before
and after sharing for each shader. These measurements cover verification
memory only.

Setting bit 9 of the tile flags and populating every third history
texel exercised additional neighbor checks. The extended Linux AMD runs
below include the earlier inputs. All store sites ran, no inputs were
dropped and repeat results were stable. All three shaders now exceed
half of the instructions, but branch coverage remains below half.

| Program | Inputs | Instructions | Branches taken both ways | Scene-dependent words | Excluded | Float tolerance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `a41f0b553a07e79d` | 179 | 17,145/26,742 | 480/1,159 | 6,920 | 838 | 27 |
| `534b3645dd344ab2` | 158 | 13,890/24,496 | 427/1,123 | 2,447 | 389 | 0 |
| `813783478ebb80e6` | 131 | 15,708/25,442 | 471/1,132 | 1,135 | 542 | 0 |

Preparing the list at table 1 entry 2 before cloning each seed avoids
copying a 16 MiB buffer for each material or depth variant. For the
158-input run of `534b3645dd344ab2`, distinct input allocations fell from
1,982,221,914 bytes to 1,008,668,250 bytes, saving 928 MiB. Hashing all
input buffer contents in dispatch order gave the same BLAKE3 digest
before and after sharing. This reduces verifier memory usage.

### Full-rate far shadow materials

For `813783478ebb80e6`, 30 more inputs vary the five-bit material tag
with empty current depth, the previous caster patterns or diagonal
gaps in history. Linux AMD compared 161 inputs with no drops. Coverage
rose to 18,857 of 25,442 instructions, 574 of 1,132 branches and all ten
stores. Moving the scene changed 1,456 compared words. Of 5,746 words
written, 695 were excluded. All compared words matched exactly and
repeat dispatches were stable. The non-temporal pass `534b3645dd344ab2`
still has weak branch coverage at 427 of 1,123.

Both default replacements now use the shared 32-entry material flag
table in six places each. On Linux AMD, all output buffers matched the
previous implementations byte for byte on 161 temporal and 158
non-temporal inputs. The Windows results predate this change.

| Program | Median paired GPU time change | Reversed order | DXIL bytes before → after |
| --- | ---: | ---: | ---: |
| `534b3645dd344ab2` | −3.31% | −3.15% | 196,948 → 193,844 |
| `813783478ebb80e6` | −1.88% | −2.01% | 219,084 → 216,028 |

Each run measured 48 alternating pairs after two warmups on each of
43402, 43409, 43419, 43429 and 43432. Each interval contained 40 dispatches
with UAV barriers. The repeat reversed the starting order and shared
unchanged tile lists to reduce memory use. These are isolated timings
on RADV Raphael. The half-rate pass `a41f0b553a07e79d` kept its branches
after the lookup measured 0.87% slower.
The three lookup substitutions in `221925bf9ed4e06e` also increased
median GPU time by 1.55% and 1.40% with opposite starting orders
(240 measured pairs each). All five inputs slowed down in both runs,
so this shader retains its branches too.

### Half-rate far shadow materials

For `a41f0b553a07e79d`, adding 38 material and depth combinations
raised Linux AMD coverage to 20,287 of 26,742 instructions and 581 of
1,159 branches. All 13 stores ran. Across 217 inputs, none dropped,
the shader wrote 15,474 words and the verifier excluded 1,356. Moving
the scene changed 7,432 words. Repeat dispatches were stable. The same
count of 27 words needed float tolerance, so the result remains
conditional. The Windows result still uses earlier inputs.

### Near temporal shadow materials

The full-rate and half-rate near passes each use the same flag table
at six sites. Both starting orders used the five inputs and timing
procedure above, with shared tile lists in both runs.

| Linux AMD replacement | Median paired change | Reversed order | DXIL bytes before → after |
| --- | ---: | ---: | ---: |
| `1250dc0656b3c091` | −2.91% | −4.24% | 276,708 → 273,412 |
| `ffd9788ba9fec033` | −4.72% | −3.56% | 311,320 → 307,836 |

All returned buffers matched the previous implementations byte for
byte across the usable inputs. Separate console comparisons matched
exactly on the included words with stable repeat dispatches. Branch
coverage remains weak on both. Windows results predate this change.

| Program | Usable | Dropped | Branches taken both ways | Stores | Written words | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1250dc0656b3c091` | 109 | 4 | 294/1,963 | 10/10 | 2,960 | 171 |
| `ffd9788ba9fec033` | 149 | 3 | 335/1,990 | 13/13 | 8,693 | 816 |

### Near temporal shadow failures on additional tiles

The driver adds 51 caster tiles, four fixed-light controls and 44
material and depth cases per program to the earlier near temporal
runs above. The original inputs and comparison rules are unchanged.
Both replacements differed on Linux AMD before the traversal fix below.
Windows results predate this expansion.

| Program | Instructions | Branches taken both ways | Stores | Scene-dependent words | Inputs differing |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1250dc0656b3c091` | 21,170/45,323 | 605/1,963 | 10/10 | 234 → 1,282 | 2 |
| `ffd9788ba9fec033` | 21,413/46,666 | 571/1,990 | 13/13 | 135 → 3,228 | 18 |

For the full-rate pass, input 44446 differed on four compared words
and 60020 on one. On 44446 the first word of table 1 entry 11 was zero
on the reference and 0x10 on the GPU. Moving the caster scene by
100,000 units along each axis or applying `shadow_direction` removed
that flag difference. These controls did not establish its cause.

For the half-rate pass, input 44044 uses base seed 2 and caster
variant 12. Entry 10 words 0, 2 and 3 were 0.041666668 on the reference
and 1.092916 on the GPU. Input 60023 uses base seed 68, variant 14,
original depth and material tag 31. Entry 11 words 0–3 were zero on
the reference and 0x10 on the GPU. Neither discrepancy matched the
perturbed reference. Moving the scene or applying `shadow_direction`
independently cleared both in isolated replays. The original cases
remain in the suite.

#### Half-rate caster controls on Linux AMD

On `ffd9788ba9fec033`, masking each of the five instances in turn and
then enabling each alone identified different instances for the two examples.

| Input | Instance required and sufficient for the mismatch | Smallest barycentric weight on the indicated hit |
| --- | --- | ---: |
| 44044 | 0, floor at y = −2 | 0.1272 on triangle 7 |
| 60023 | 4, reflected floor at y = 4 | 0.00733 on triangle 11 |

The geometric check intersects distinct traced rays with the scene
without material or mask rejection. Input 44044 also hit triangle 13
with a minimum weight of 0.09593. Removing triangle 13 left all three
mismatches. Degenerating triangle 7 produced no logged comparison for that
input, so the test cannot establish that removal fixes it.

Translating both floors by ±0.0001 and ±0.02 along each axis preserved
the failures in all 12 positions. The reference value for 44044 stayed
at 1/24 while the GPU value varied with vertical displacement. The
four flag differences on 60023 remained exactly 0x10. Forcing opaque
instances or capturing the accepted triangle candidate directly in
all 36 queries also left both discrepancies unchanged. The candidate
experiment used a diagnostic build only.

A separate control inserted zero through four 64-byte blocks before
the console top-level instance records and adjusted the pointers to
match. The same seven words differed with identical values in all
five layouts. This rules out sensitivity to those particular pointer
changes.

#### Near temporal shadow traversal fix

On half-rate input 44044 the third ray path leaves a distance of −1000
in lanes 0, 6 and 12. While these lanes are inactive, traversal in
other lanes uses v16 as scratch. The console's `v_writelane_b32` at
bytes 184352, 183708 and 183328 leaves the bit patterns 0x6e, 0x3e
and zero respectively. On reconvergence the ballot at byte 234868
is 0x00801041. The previous replacement counted only lane 23
(0x00800000). The three extra lanes contribute infinite reciprocals,
so the reciprocal of the sum becomes zero and the result reaches the
1/24 floor. On 60023 the corresponding bit patterns are zero, 0x7e
and zero. This is a wave operation difference, independent of half
conversion rounding.

Both wave32 replacements now track whether any lane issued the query.
On the bypass path they approximate the residual bits as zero distance
in lanes 0–7 and 12–14, the destinations of the scratch writes to
v16 at half rate and v13 at full rate. Hardware traversal does not
expose the console's exact scratch contents or sequence of writes.
Other scene layouts could invalidate this approximation.

Linux AMD replay compared the original and revised GPU buffers against
the same reference, including a separate check of every changed word
before exclusions. Every changed word went from a mismatch to a bitwise
match. Both revised shaders matched on all compared words with no
variation between repeated dispatches.

| Rate | Usable | Dropped | Written | Excluded | Inputs changed | Compared words changed | Excluded words changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 207 | 5 | 7,718 | 480 | 7 | 5 | 9 |
| Half | 247 | 4 | 22,107 | 3,463 | 25 | 53 | 39 |

Separate half-rate replays passed 22 instance-mask inputs, 41 usable
triangle controls (one dropped) and 26 floor-position inputs.
Both programs retain weak coverage. Windows replay is pending.

Using the five timing inputs and 40-dispatch intervals above, median
paired GPU time fell 0.62% at full rate and 0.57% at half rate on
RADV Raphael. Reversing the starting order gave 0.99% reductions for
both. Each order used 240 measured pairs per program. The timings
cover isolated tiles and do not establish a frame-time improvement.

#### Near temporal continuation and the second wave vote

The expanded Linux AMD suite adds 54 full-rate and 48 half-rate tiles.
It combines short hits on parallel surfaces with the normal caster
scene, both windings and several depth and geometry flags. Input numbers
below are local to each shader. Windows results predate this expansion.

For `1250dc0656b3c091`, the 54 new inputs wrote 2,498 words. All 99
words in table 1 entry 11 matched. Of 2,282 written words in entry 12,
two differed on 62011, eight on 62013 and 24 on 62014. In all 34 cases,
the reference gave `0xff` in forward leaf order and zero in reverse
order. AMD returned zero. The comparison already excludes words that
depend on which candidate an accept-first walk sees first.

Of 117 written words in entry 10, ten differed before exclusions.
On 62013, the GPU matched the reverse probe. On 62026 and 62027,
three words each were two and one float steps above the ordinary result
respectively. On 62011, neither order reproduced the GPU value
`0x3e6bc338` in three words. The ordinary result was `0x3fd27d10` and
the reverse result was `0x3e8773de`. Those differences remain open.

For `ffd9788ba9fec033`, input 62023 uses seed 355, variant 14,
diagonal depth, material tag 22 and geometry flags `0x2000`. Entry 12
words 15, 49 and 107 contained `0x100` on the console and `0x1ff` on
AMD. All three differences persisted with the instances masked, the
scene moved 100,000 units away and in all 30 single-instance translation
controls. A fixed light direction cleared them.

At byte 133124 the console uses v53 as traversal scratch, overwriting
lane 12 even though the active mask is `0x80080020`. This changes its
normal component from about −0.932747 to zero. When lanes 0, 12 and
26 vote at byte 139588, lane 12's dot product is −0.293624 instead
of +0.509859. No lane votes yes. The three lanes write the affected
words at byte 159720.

The replacement now records whether any lane entered site 20. On the
bypass path it approximates the residual bits in lanes 0–7 and 12–14
as a zero normal component. The exact hardware scratch contents are
unavailable. No interpreter or tolerance change was needed.

| Rate | Instructions | Branches both ways | Stores | Usable | Dropped | Written | Excluded | Scene-dependent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 35,892/45,323 | 997/1,963 | 10/10 | 261 | 5 | 10,216 | 665 | 1,965 |
| Half | 39,384/46,666 | 1,018/1,990 | 13/13 | 293 | 6 | 28,766 | 4,041 | 5,367 |

Both shaders matched exactly on compared words across repeat dispatches.
The only raw changes in the half-rate comparison were the three corrected
words on 62023. In the separate replay of the first 46 new half-rate
inputs, entry 10 word zero on 62039 remained four float steps high and
excluded. The reference faulted on 62042 at `0x38a4c` and on 62044 at
`0x11f04`. Both inputs remain in the suite and neither contributes coverage.

On RADV Raphael, median paired GPU time for the revised half-rate shader
fell 2.29% and 2.18% with opposite starting orders. Each run used the
five timing inputs above with 240 measured pairs and 40 dispatches per
interval. Returned buffers matched on the timing inputs. These figures
measure isolated tiles. Windows AMD still needs a replay.

### Non-temporal far shadow discrepancy

Forty more material and depth inputs for `534b3645dd344ab2` increased
Linux AMD coverage to 16,970 of 24,496 instructions and 543 of 1,123
branches. All ten stores ran and moving the scene changed 2,623 words.
The original and optimized shaders returned byte-identical buffers on
all 40 additional inputs.

Input 60034 uses base seed 355, caster variant 10, original depth
and material tag 22. Table 1 entry 12 differed on 24 words. For
example, at words 20–23 the console interpreter returned zero and
Linux AMD returned `0xff`. None matched the perturbed reference. Translating each
of the five instances individually by ±0.02 on each axis preserved the
24 differences in all 30 controls. The cause is separate from
the near triangle boundary cases. Windows replay is pending.

Moving the entire caster scene by (100000, 100000, 100000) also
preserved the discrepancy. Sweeping the material tag produced the
same 24 differences for 18 of 32 tags in both scene positions.
With tag 22, changing only the tile flags from 648 to 128 or 136
retained the discrepancy. Applying the fixed light direction and
removing angular jitter with `shadow_direction` cleared it in both
positions. The register trace below isolates the difference.

### Far shadow vote after divergent traversal

The discrepancy on input 60034 comes from a register write during
console traversal. These byte offsets refer to the archived program
for `534b3645dd344ab2`.

* At 85468, lane 3 stores a normal component near −0.987771 in v27.
* At 92788, the active mask is `0x10101010`. The instruction
  `v_writelane_b32 v27, s3, 3` writes zero into lane 3 even though
  that lane is inactive.
* At 97592 the active mask is `0x28282828`. The interpreter's lane 3
  dot product reaches −0.16301744 at 97612. The count at 97640 is zero.
  The replacement retains the normal and gets +0.78618723. Lane 3
  supplies the only positive vote, so the entire wave takes the branch.

Restoring only lane 3 of v27 at 97592 in a diagnostic interpreter build
cleared the raw differences in entry 12 and matched all compared words.
Changing the shader to branch per lane also cleared this input but
introduced six differences on input 1006. The console branches on
the wave count. The per-lane change was discarded. Whether the mixed paths
occur in game remains unknown.

Inputs 60040–60043 each clear one current depth sample in column 4,
rows 0 through 3 respectively. All four controls matched on Linux AMD.
A separate sweep of all 15 nonempty subsets of those four samples
cleared the entry 12 differences in every case. The original tile and
four single-sample controls also matched on all nine other tiled
directional shadow shaders, with no dropped inputs. Those controls
do not resolve discrepancies on other inputs.

#### Far shadow traversal fix

The default replacement now keeps the wave vote and models writes to
v27 on the bypass path when any lane issued the preceding query.
As in the near temporal fix, the destination mask covers lanes 0–7 and
12–14. Approximating their residual scratch values as zero changes
one normal component before the dot product. The interpreter is unchanged.

The Linux AMD comparison passed all 202 inputs with 6,158 written words,
505 exclusions and no variation on repeat dispatches. The only raw
changes were on 60023 and 60034. All 44 changed words matched the
reference bit for bit, including 20 excluded from normal scoring.
The other 24 were the entry 12 differences on 60034. Separate replays
passed all 16 depth subsets, 104 combinations of material, tile flags,
light and scene position, and 128 combinations of light components
and jitter settings. Coverage remains weak at 543 of 1,123 branches
with all ten stores reached. Windows replay is pending.

On the same five timing inputs used for the near temporal fix,
median paired GPU time on RADV Raphael fell 2.17% and 2.54% with
opposite starting orders (240 measured pairs per order). Both
versions returned identical buffers on those timing inputs.

#### Far-only follow-up rays on Linux AMD

Seven additional tiles for `534b3645dd344ab2` clear the first geometry
flags word while preserving the alpha-test bit in the next word. The
earlier value of 3 could suppress a follow-up trace across the wave.
Four inputs keep the original depth and three clear the current depth.
The original 202 inputs are unchanged.

The expanded comparison reached 20,167 of 24,496 instructions, 595 of
1,123 branches both ways and all ten stores. The earlier branch count
was 543. Moving the scene changed 2,762 compared words, up from 2,623.
Both verifier builds agreed over 209 inputs with no drops or repeat
variation. Of 6,593 written words, 536 were excluded. All compared
words matched exactly. The Windows result still has weak coverage.

A separate raw comparison of the seven new tiles found no differences
in entries 11 and 12 across 416 written words. Five of 19 written words
in entry 10 differed, all excluded by the reference before scene scoring.
On input 61002 one result was ten float steps low. On 61003 one was
one step high and on 61005 three were two steps high. The coverage
result leaves these discrepancies open.

### Non-temporal tiled shadows

For `fb515ca95d694c18`, preserving inactive quad sources left the Windows differences unchanged on inputs 1044, 1052, 1055 and 1059. On 1044, removing triangle 3 of instance 1, geometry 0 left the output unchanged. Removing triangle 5 cleared the output on both GPUs and the reference. Forcing the instance opaque changed the Windows result from 0.42363435 to 0.21606368, consistent with the reference 0.21606395.

The replacement now saves the non-opaque candidate directly when the alpha test accepts it. All 36 queries end on the first accepted hit. Opaque hits still use the committed fields. Both AMD systems passed 95 inputs with 397 words written, 117 scene-dependent words, one ambiguous word and no changes between repeat dispatches. Six Windows words and nine Linux words needed float tolerance. Coverage remains weak at 152 of 1,954 branches.

#### Short hits and layered casters on Linux AMD

For `fb515ca95d694c18`, 56 additional inputs vary winding, scale,
spacing between parallel planes, depth, material tags and geometry flags.
Bit 13 of the geometry flags exercises a continuation after a short hit.
The expanded run reached 36,069 of 44,360 instructions, 982 of 1,954
branches both ways (previously 327) and all ten stores. Moving the
scene changed 752 compared words, up from 165.

Of 191 inputs, 186 reached the GPU. The reference faulted on reads at
`0x365d4` for inputs 43433, 43434 and 43438 and at `0x11d04` for
43436 and 43439. All five were in the earlier suite. Of 3,750 written
words, 197 were excluded and nine required float tolerance. Repeat GPU
runs agreed. Windows coverage remains weak.

The 56 additions also ran separately with no drops. All 2,511 written
words in entries 11 and 12 matched bit for bit. Of 104 written words
in entry 10, three differed before exclusions. Inputs 62027, 62041 and
62044 were respectively 15, four and one float steps below the reference.
These three differences all have the same sign. They remain open and
this single-dispatch test cannot establish whether feedback amplifies them.

### Water simulation

For `bdf438d5731d36cc`, input 1006 required 37,351 iterations after the 32-bit square of the dimension wrapped. The replacement now uses the translator's 65,536 iteration limit. Both AMD devices matched exactly across seven inputs with 282 words written. WARP needed float tolerance on two words.

### Ray tile sorting

For `a1bf269d5b19f025`, treating arbitrary words as list lengths exhausted the interpreter budget before hardware testing. The verifier now sizes the lists to fit both typed buffers. Distinct radix bytes make ordering observable without depending on which lane wins an atomic add. One input keeps the original keys to exercise ties. Windows and Linux both matched exactly on the checked outputs across four seeds, with 445 words written and 8 of 12 branches covered.

The updated default replacement skips groups with no list accesses and
sums eight-bin blocks in unused group memory for group zero. The first
four directed Linux AMD inputs matched on compared words, with 706
excluded words. Across 32 inputs the interpreter reported 7,585 changed
words, the GPU 7,648. There were 63 differences between repeated GPU
runs and 6,472 excluded words. This comparison alone cannot establish
that tied entries remain intact.

For a separate check, run the following with the original container
and the one-million-view replacement. Omit the DXIL to test the translation.

```sh
cargo run --release -p shader-diff --example ray_tile_sort -- CONTAINER DXIL
```

On Linux AMD the translation, prior replacement and new replacement
each passed 42 dispatches of 32 groups. Each list length from the set
of 21 lengths between zero and 1,024 ran with permuted keys and with
every key in the same bin. Both scatter outputs preserved the input
multiset, sorted by the expected byte and left other channels and
unused elements intact. This permits different ordering within ties.

Median Linux AMD GPU times in microseconds per dispatch follow. Each
sample used 40 dispatches with UAV barriers. The two versions alternated
order over 16 pairs, discarding the first two pairs. These timings include
re-sorting the same buffer. They do not measure frame time.

| Groups | Entries | Prior | Updated |
| ---: | ---: | ---: | ---: |
| 32 | 0 | 33.37 | 4.44 |
| 32 | 63 | 35.92 | 9.83 |
| 32 | 254 | 36.00 | 16.03 |
| 32 | 1,024 | 22.93 | 10.55 |
| 1 | 254 | 22.38 | 15.99 |

### V-buffer material and ray bins on Linux AMD

Each replacement received the same 42 extra inputs, seeds 63000–63041.
An 8×4 grid varies the two 12-bit components of octahedral normals. The
binned cases pack 31 coordinates, leaving one lane inactive. Two trace
modes and four scenes exercise geometry flags, instance ID bit 23,
alpha sampling and different index and UV formats. Separate descriptors
can point to the same data. Reusing a single view index across heap slots
left only the last host slot bound and caused false alpha misses in the
first diagnostic. The regression test checks the view indices and mip limits.

| Key | Inputs | Branches both ways before → after | Instructions | Stores | Scene words |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0fa0a1fcb90a8d21` | 97 | 98 → 157/288 | 5130/5770 | 10/16 | 2915 |
| `08e50a381bf0a55d` | 92 | 78 → 148/286 | 5084/5723 | 10/16 | 3471 |
| `41d9434155880e8a` | 89 | 91 → 151/250 | 4370/5013 | 12/16 | 3486 |
| `6d7fe7745ab9c6d8` | 95 | 122 → 259/473 | 7522/9416 | 10/16 | 2714 |
| `8e5d070d8d4793ea` | 112 | 139 → 280/553 | 9222/11052 | 10/16 | 3035 |

No inputs dropped. The first row needed float tolerance on 430 of 11,484
written words and excluded 3,480 words. A second verifier build counted
11,485 written words with the same tolerance, exclusion and scene counts.
The other four matched as
per-buffer multisets with 21, 16, 18 and 28 reordered words respectively.
All five remain conditional. These independent inputs do not measure
feedback drift. The two far variants retain earlier Windows coverage.

On December 15, Windows AMD reached the same scene and branch
counts as Linux AMD for the first three replacements above. All 278
inputs completed without drops or variation in compared values.
The two binned variants matched as multisets within each buffer.
The rows remain conditional. No far traversal was included.

| Replacement | Words written | Float checks Windows / Linux | Excluded | Append slots reordered on Windows | Windows peak MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `0fa0a1fcb90a8d21` | 11,485 | 413 / 430 | 3,480 | 0 | 487 |
| `08e50a381bf0a55d` | 12,646 | 375 / 393 | 3,344 | 21 | 533 |
| `41d9434155880e8a` | 12,517 | 375 / 393 | 3,344 | 16 | 471 |

#### Near V-buffer bin counters

`0fa0a1fcb90a8d21` now increments each selected bin at table 1
entries 10 and 14 directly. ID 65535 still skips that counter. Neither
atomic returns an offset used elsewhere. Removing the two wave loops
keeps the descriptor lookup, byte shift and overflow handling intact.

Linux AMD replayed all 97 inputs twice per version. The original and
new GPU outputs matched byte for byte across every returned buffer,
including words excluded from the console comparison. Both versions
retained 11,485 written words, 430 float checks, 3,480 exclusions,
2,915 scene-dependent words and zero drops.

RADV GPU timestamps used the standard scene, mode 0 on seeds 1 and 5,
mode 2 on seed 1 and the alpha ray basis on seed 1 in mode 0. Each
interval contained 40 dispatches with UAV barriers. Two runs reversed
the starting order and alternated versions, discarding two warmup
pairs per input each time. This left 96 pairs per size. The median
paired percentage uses the ratio within each pair.

| Pixels | Original median | Direct add median | Median paired change |
| --- | ---: | ---: | ---: |
| 8×4 | 26.358 µs | 24.886 µs | −6.07% |
| 64×64 | 91.388 µs | 89.085 µs | −2.49% |

Every timed buffer matched. Across both counters the totals were
1,280 and 163,840 increments per interval respectively. These are
shader timings on synthetic tiles.

Native Windows timestamps on the RX 7900 XTX used the same interval
length, alternating order and warmup procedure. The direct version
matched the shipped shader binary. All timed buffers matched and the
two sizes reproduced the same counter totals.

| Pixels | Original median | Direct add median | Median paired change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| 8×4 | 0.7764 µs | 0.7529 µs | −2.75% | 95/96 |
| 64×64 | 0.6632 µs | 0.6425 µs | −2.59% | 96/96 |


At the time of the Linux benchmark both heap sizes passed standalone DXIL
validation before the FMad metadata rename. The validator rejected
unused metadata after the rename. The GPU comparisons and timings
used those final binaries. The [replacement validation](#replacement-validation)
below covers the subsequent build change.

### Ray-binned V-buffer counters

Keep wave aggregation in the two near-field ray-binned shaders. The
direct counter change that helped `0fa0a1fcb90a8d21` slowed both of
these shaders on small tiles on Linux AMD. The dense 64-bit case
split evenly across pairs.

| Shader | Pixels | Wave median | Direct median | Paired change | Direct faster |
| --- | ---: | ---: | ---: | ---: | ---: |
| `08e50a381bf0a55d` | 8×4 | 25.882 µs | 27.367 µs | +7.06% | 17/96 |
| `08e50a381bf0a55d` | 64×64 | 77.524 µs | 79.150 µs | +2.08% | 1/96 |
| `41d9434155880e8a` | 8×4 | 25.050 µs | 25.377 µs | +2.06% | 24/96 |
| `41d9434155880e8a` | 64×64 | 74.261 µs | 74.232 µs | +0.01% | 48/96 |

Both versions were compiled from HLSL with the same DXC options.
The RADV timing procedure above used 31 active rays per group,
one group on the small tile and 128 groups on the dense tile.
Every returned buffer matched across versions and repetitions.
The two counters together recorded 1,240 and 158,720 increments
per 40-dispatch interval. These measurements cover synthetic tiles
on Linux only.

### Replacement validation

The build now removes `dx.precise` attachments after DXC optimization
and preserves other metadata on the same instruction. The previous
rename left unused metadata that failed validation. The archive
checker now includes the selected replacements in `translate --validate`
and counts each host program once.

A single-worker Linux rebuild from the replacement sources at
`df2f40bc` produced 104 default binaries, 104 wide-heap binaries,
two wave32 variants, 12 profiling variants and two NVIDIA variants.
All 224 passed standalone `dxv`. Comparing DXC disassembly before
and after processing found 110,995 removed precision annotations
and no instruction changes after normalizing metadata references.
The comparison excluded metadata definitions and comments.
The combined binary size fell from 15,331,332 to 14,628,616 bytes.

On Linux AMD, the archive checker selected all 104 replacements,
including five standalone interfaces, on both heap sizes. All 104
passed `dxil.dll`
validation and pipeline creation on each heap. The 97-input near V-buffer
comparison preserved every output byte against the previous build,
including excluded words. Replaying the two open ray queries still
showed differences on seed 49105 for `306e8053bb5c7b83` and seed
1040 for `381ef16494cc782d`. Native Windows replay of this package
remains pending.

### Far V-buffer discrepancy

For `381ef16494cc782d`, seed 1045, table 1 entry 15, words 168–171, both AMD devices returned `0xf8003c00`. The interpreter returned `0xf0003c00`. The difference is bit 27 of the replicated packed value.

The current verifier compares all three float4s of the hit record as
bits, including NaN payloads. The shader replicates packed values into
each component at table offset `0x1e0`. A Linux AMD replay with the
rebuilt replacement reproduced the same four differing words in one
world, now numbered 1040. Fuzzed world numbers depend on the order
of generated inputs.

The first 51 inputs exercised both outcomes of 117 of 557 branches.
The 42 direct tile inputs from the near variant raised this to 264.
Two more indexed material cases and eight cases with reversed layered
casters and instance bit 23 set raised it to 282. Across all 103 inputs,
9,389 of 11,103 instructions ran and 12 of 16 stores wrote in bounds.
Moving the scene changed 2,709 words. The host ran twice per input.
The additional cases met the coverage threshold and left the original
four differences unresolved. Windows has the earlier input set.

Lane 70 (wave lane 6) leaves site 2 with ID 31 in v21 at offset `0x6b64`. While only wave lane 8 is active, site 5 executes `v_writelane_b32` at `0x7844`, writing s21 into lane 6 of v21. The last write leaves 62. The shift at `0xd4d4` retains the low five bits, giving 30. The replacement keeps the site 2 value. In a diagnostic replay, preserving lane 6 across those writes reproduced the GPU word but changed 21 output bytes overall. The writes also serve the console traversal. Keep the original reference and report this case as differing until the effect on the other outputs and the reachability of mixed paths in real inputs are understood.

Windows and Linux AMD sweeps changed only the f32 threshold at table 0 entry 25, byte 1992. At the original 0.9628494, 1.0 and 1.25 the packed word differed. At 0, 0.5, 1.5, 2, 4 and 10000 the word matched. Both GPUs returned the same word at all nine settings.

A second diagnostic left the traversal intact. At the branch join (0xac60), after the wave restored its execution mask, it restored lane 6's earlier ID 31 only where v21 held 62 in the second group. This changed exactly words 168–171 at each of the three affected thresholds and no words at the other six. All nine diagnostic replays matched on compared outputs (387 words written, 18 excluded). The diagnostic changes the reference and does not count toward verification. Reproducing the console's intermediate traversal state with a hardware ray query remains unresolved.

A third diagnostic kept the console instructions unchanged. It inserted zero to four 64-byte blocks after the top-level boxes and before the instance records in `tree::structure`, advancing the starting leaf pointer by the same number of nodes. This preserves the scene, instance order and box contents. The first child pointer loaded at `0x7800` supplies s21 through `0x780c`. For a kind-6 instance at node 7, the pointer is `(7 << 3) | 6`, or 62.

| Extra blocks | Low five pointer bits | Reference word 168 | Host word 168 |
| ---: | ---: | --- | --- |
| 0 | 30 | `0xf0003c00` | `0xf8003c00` |
| 1 | 6 | `0x30003c00` | `0xf8003c00` |
| 2 | 14 | `0x70003c00` | `0xf8003c00` |
| 3 | 22 | `0xb0003c00` | `0xf8003c00` |
| 4 | 30 | `0xf0003c00` | `0xf8003c00` |

Both systems produced the same table. All runs recorded 23 node tests. Outside the structure buffers only words 168–171 changed across layouts. The reference packs bits from a node pointer into an ID for this input. A hardware query over the same geometry cannot infer the console builder's allocation offsets. The verifier still reports the four differences.

#### Far V-buffer depth edges

The original direct tiles left the output row stride randomized. On
some inputs 32 pixels produced only eight distinct hit records. Keep
those inputs for coverage and replay each with a separate record per
pixel. Seeds 63500–63551 set the selected dimensions at table 0 entry
129 to 8×4 and reserve at least 32 records of three float4s each.
On Linux AMD these 52 inputs wrote 31,365 words with no exclusions
or drops. All packed hits matched. Another 422 words needed tolerance.

Seeds 64000–64007 use the same 8×4 layout, standard scene, original
material, seed 1 and threshold 0.28. The first four use trace mode 0
and the next four use mode 2. Each set tests depths 0.25 throughout,
0.75 on the left half, 0.75 on the right half and 0.75 throughout.
All four uniform controls passed. All four mixed tiles differed.

For each mixed tile a diagnostic compared each pixel with that same
pixel in the uniform tile of matching depth and mode. Only other
pixels changed depth. The two GPU dispatches per input agreed byte
for byte. Counts below include every channel of the 32 pixels per
tile, before tolerance or exclusions.

| Table 1 entry | Words checked | Interpreter changes | Linux AMD changes |
| --- | ---: | ---: | ---: |
| 15 | 1,536 | 156 | 0 |
| 16 | 128 | 7 | 0 |
| 17 | 512 | 6 | 0 |
| 18 | 128 | 7 | 0 |

All 176 changes were at depth 0.75. Eight packed words were subject
to the usual exclusions. On seed 64002 the first word of pixel (6, 0)
changed from `fcbb34ab` to `f4bb34ab` on the interpreter, again changing
ID 31 to 30. On seed 64001 pixel (1, 0) also changed at entry 17 from
`40862c9d` to `bf800000` and entry 18 from `00008001` to `000000f0`.
The discrepancy extends beyond the ID. Keep it open. A controlled
synthetic depth edge does not establish how often this happens in play.

The eight half-tile and uniform cases now clear both bin counter buffers and reserve
32,768 counters each. Entry 18's bit 15 selects the counter buffer
(set for entry 10, clear for entry 14). On seed 64001 the interpreter
emits `0xbfff` for pixel 0, which increments index 16,383 at entry 10.
The old buffer dropped that increment. With full buffers, the histogram
of all 32 pixel codes matches the counters independently on each path
for every tile. Linux AMD and the interpreter disagree on seven codes.
Each difference also flips bit 31 of the third packed hit word.

| Seed | Pixel indices | Interpreter code | Linux AMD code |
| --- | --- | --- | --- |
| 64001 | 0 | `bfff` | `00f0` |
| 64001 | 1 | `00f0` | `8001` |
| 64001 | 3 | `00f0` | `8004` |
| 64002 | 7, 12, 13, 14 | `00f0` | `8004` |

A separate mode 0 sweep changed one pixel at a time in both uniform
tiles. Each pixel was compared with the same pixel in the uniform
control at its own depth. All 64 GPU tiles matched the controls at
entries 15–18, including all channels, and repeated exactly. Counter
totals and pixel codes agreed within each path in all 66 inputs.

Raising a single pixel to 0.75 changed the interpreter's bin relative
to its matching control in seven trials, always at the raised pixel.
Lowering a single pixel to 0.25 changed 46 bins across seven trials,
always at other pixels. All 46 changed the hit validity bit too.
This isolates cross-lane effects with fixed geometry, materials and
per-pixel directions. It does not identify which traversal writes caused
each change.

The regular suite retains two low-pixel cases with distinct affected
neighbors. Numbers below are row-major indices in the 8×4 tile.

| Seed | Pixel at 0.25 | Other pixels with changed validity and bin |
| --- | ---: | --- |
| 64008 | 8 | 0, 1, 3, 5, 7, 14 |
| 64009 | 9 | 0, 1, 3, 7, 12, 13, 14 |

The combined Linux AMD replay ran 165 inputs twice on the GPU.
It reached 9,389 of 11,103 instructions, both outcomes of 283 of 557
branches and 12 of 16 stores. Moving the scene changed 16,709 words.
Seven inputs differed after comparison rules. The five largest counts
were 96, 89, 54, 52 and 40 words on seeds 64009, 64008, 64002, 64006
and 64001 respectively. The original 163-input replay with expanded
counters also identified seeds 1040 and 64005 with 4 and 28 differences.
Windows still has the earlier input set.

#### Separating traversal scratch from per-ray values

A diagnostic replay isolates register reuse in the two remaining
Linux AMD discrepancies. This changes the interpreted program. The
original archive remains the reference for every reported verdict.

After generating the ordinary test worlds in `shader-verification`,
clone the native program before running them. The following byte
offsets are relative to its code, inclusive. In each range redirect
only the vector operand of `v_writelane_b32` and `v_readlane_b32`.
Leave `v_readfirstlane_b32`, ordinary vector instructions and the GPU
shader alone. Each range has 17 writes and 11 reads. Both originals
use fewer than 230 VGPRs. The diagnostic declares 240.

| Program | Site | Offset range | Original | Separate register |
| --- | ---: | --- | --- | --- |
| Shared far probes | 2 | `1ae8–2194` | v27 | v232 |
| Shared far probes | 3 | `2b74–31d4` | v36 | v233 |
| Far V-buffer | 3 | `3dfc–44b4` | v21 | v233 |
| Far V-buffer | 4 | `55cc–5c4c` | v42 | v234 |
| Far V-buffer | 5 | `73e4–7a94` | v21 | v235 |
| Far V-buffer | 6 | `8a84–9104` | v41 | v236 |

For probes, separating site 2 alone left just four words at seed
49105, offsets 1596–1599. Site 3 writes lane 5 of v36 at `0x3164`.
At `0x625c` the shader tests v36 against zero and at `0x6278` selects
bit 15. Separating both sites cleared those four words as well.

For the V-buffer, separating site 5 alone left all 53 bin changes
in the single-pixel sweep. Separating sites 5 and 6 removed all
of them. At `0xd480` and `0xd4a4`, v41 controls the validity bit.
All 66 sweep inputs then agreed within float tolerance, with 40,095
written words, 1,518 float checks and no exclusions. In the regular
suite the same two changes left only the mode 2 depth edges at
seeds 64005 and 64006.

Separating site 3 in addition reduced those two cases from 28 and
52 differing words to 12 and 28 respectively. Site 4 removed the
remaining differences. At `0xd488` the shader scales v42 by 2047
before converting to an integer and packing the third word.

A final run compared the original interpreter, the diagnostic interpreter
with all listed changes, and two dispatches of each unmodified replacement
on Linux AMD. The following counts include every changed dword before
exclusions or tolerance. No changed word matched the GPU in the original
and then diverged in the diagnostic.

| Program | Inputs | Changed words | Of which packed hits | Changed words matching GPU exactly | Changed words within float tolerance only |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shared far probes | 133 | 56 | 56 | 56 | 0 |
| Far V-buffer | 165 | 371 | 300 | 354 | 17 |

All 17 float cases were at entry 17, where the original produced −1
and the diagnostic and GPU produced positive distances. The two GPU
runs agreed byte for byte per input. The diagnostic probe comparison
was exact across 45,312 written words. The diagnostic V-buffer run
wrote 49,825 words with 1,085 float checks and 3,676 exclusions. Neither
run dropped an input.

The probe interpreter's sequence of node addresses and ray operands
was bit-identical across versions. The V-buffer sequence changed on
seeds 64001, 64008 and 64009. The node counts fell from 389 to 386,
274 to 271 and 269 to 266 respectively. A separate multiset
check found the same three missing node tests in each case and no new
ones. Two tested the ray from (0.17241375, 0.30734625, 0.23988) and
one tested a transformed ray. All three inputs also lost bin `bfff`.

Keep both original verdicts open. The diagnostic explains the observed
differences through cross-lane register reuse, including changes to
subsequent traversal. It does not reproduce the archived instructions
on the GPU or establish that the differences are harmless in play.

#### Far V-buffer miss in material resolves

The complete record is `[f0003c00, fffe03ff, 0ffff800]` on the reference
and `[f8003c00, fffe03ff, 0ffff800]` on the replacement. The third
word marks a miss. See [the interior resolve replay](#interior-resolve-color-index)
for the check on Linux AMD.

A console interpreter screen covered the 1,000 distinct
`CS_RaytracingResolve` programs. It used one queued pixel and tried
resource layouts from other resolves, requiring a successful read of all
three dwords. For 998 programs the two records gave identical sets of
executed instructions, control-flow edges and read addresses, equal step
counts and no stores. Two programs needed separate checks with their
own resources. Hair `bff3758517ad9142` took 250 steps and vehicle signs
`51340b4703f0e042` took 258, with the same result for both records.
The signs program needed seed 19 because seed 3 skipped the record.

Run `cargo run --release -p shader-diff --example resolve_miss -- CONTAINERS...`
to check each supplied resolve with its own resources. It tries queued
seed 3 and falls back to queued seed 19 for incomplete reads.

The follow-up ran all 1,000 programs with their own resources in 40
batches of 25. The logged container hashes matched the inventory
exactly, with no duplicates. All programs read the complete record
for both IDs. None made stores or changed its set of executed
instructions, control-flow edges, read addresses or instruction count.
The runs took 161–265 interpreter steps. Only vehicle signs needed
seed 19.

| Hit entry in table 1 | Programs |
| ---: | ---: |
| 5 | 85 |
| 6 | 892 |
| 7 | 23 |

This is an interpreter comparison of IDs 30 and 31 for a synthetic
miss. It does not establish frame bindings or cover other consumers.
The separate `CS_RayMiss` replay below shows why the producer
comparison remains open.

#### Far V-buffer ID in CS_RayMiss

The material resolves leave out a separate consumer. In the same
`sr_tracing` archive group, `06bb6e728c7c99bf` loads just the first
word of a three-word record at 0x3f8. For screen tags 2 and 3 the
shift at 0x50c extracts bits 27–31. ID 31 takes the path at 0x51c.
ID 30 loads element 30 of table 0 entry 20 at 0x670 and converts the
low half to float. This decision does not test the third word.

Run `cargo run --release -p shader-diff --example ray_miss -- CONTAINER`
with that shader. The example queues pixel (14, 0) on seed 35, copies
the two versions of record 14 into table 1 entry 3 and uses the screen
tag `c05c77b6` from the first channel of the producer's table 1 entry
19 at that pixel on seed 1040. The first row uses the producer's
element 30. The other rows vary only this element. Values are the
first channel of the store at 0x5948, table 1 entry 13.

| Element 30 | Reference ID 30 | Replacement ID 31 |
| --- | ---: | ---: |
| `bec3f860` | 0.5192515 | 0.5192515 |
| `0000e3d0` (−1000) | 0.5192515 | 0.5192515 |
| `00003c00` (+1) | 0.5192396 | 0.5192515 |

The four distinct layouts in the [pointer sweep](#far-v-buffer-discrepancy)
select four different elements. The example copies all four entries
from the producer's table 0 entry 20 on seed 1040. It then varies only
the selected entry and restores it before the next layout. The results
below use the original entries. ID 31 bypasses the lookup in every case.

| Extra blocks | Reference ID | Original entry | Reference red | Replacement red |
| ---: | ---: | --- | ---: | ---: |
| 0 | 30 | `bec3f860` | 0.5192515 | 0.5192515 |
| 1 | 6 | `3e937640` | 0.5192396 | 0.5192515 |
| 2 | 14 | `bf841e70` | 0.5192396 | 0.5192515 |
| 3 | 22 | `3f7f27b6` | 0.5192396 | 0.5192515 |

Thus changing the synthetic layout alone can change the consumer's
color even with the producer's original table values. Forcing −1000
removed the difference for all four IDs. Forcing +1 exposed it for
all four. Both Linux AMD dispatches per case matched all interpreter
buffers byte for byte across the 24 inputs. The interpreter used the
device sampler. Other inputs
can need tolerance. With the original element and seed 100 the first
channel changed from 0.01916434 to 0.019164301 on the interpreter and
from 0.019098215 to 0.019098176 on Linux AMD. The baseline disagreement
between devices exceeds the effect of the ID in that case.

The queue and the remaining consumer resources are synthetic. Actual
frame bindings and queue membership remain unknown. A clear validity
bit in the third word cannot justify ignoring differences in the
first word. Keep the producer discrepancy open.

Native Windows AMD also matched every interpreter buffer in both
dispatches for each of the 24 inputs on seed 35. The 48 dispatches
reproduced the table above, including the change in red for IDs 6,
14 and 22 with the original entries. Peak process memory was 204 MB.
This confirms that the consumer can distinguish the records on both
devices. The separate seed 100 diagnostic covers Linux only.

### Water compaction and uninitialized LDS

For `66da3d568c619708` the four ordinary inputs exhausted the interpreter
budget. The four directed inputs provide five band counts, including
empty bands, with at most two move records in total. Linux AMD reported
1,417 written words per side across the four inputs. Each input excluded
four variable words. Nine runs per input confirmed the only variation
and the only differences from the reference were words 63, 67, 71 and 75
in table 0 entry 6. These are the fourth fields of records 15 through 18.
The console reads LDS slots 15 through 18 without initializing them.
The result is exact on compared words. Whether a consumer uses those
four fields remains open.

### Ambient cube lightning

`c4a77dc58abae413` reads RGB records 7 and 19, then adds a lighting
contribution to record 19. Its address is independent of group ID.
Two groups raced on every output, leaving no comparable words. The
single-group Linux AMD replay matched all 192 written words across
64 inputs with no drops or exclusions.

### Weather volume boundaries and sparse pixels

For `30be1c5169fd2b15`, seed 67110148 puts pixel (4, 0) at depth 9/16.
The reconstructed Y coordinate should equal the upper bound of 1.
The original Linux AMD result landed inside the volume and wrote four
extra words. The verifier now checks whether an entire pixel stayed
at its clear color before accepting alternate arithmetic. It treats
depth separately because valid depths can equal the clear value.

One reciprocal refinement at offset `0xe4` restored the strict boundary.
The corrected DXIL validated. On Linux AMD, 28 inputs produced 868
changed words on each side with nine requiring float tolerance. Across
ten depth patterns, two volume shapes and both signs, all four extra
pixels per sign disappeared. Peak absolute weight error fell from
3.58e-7 to 1.79e-7. On positive inputs, 53 box and 55 sphere weights
remained high and none low. Zero rotation eliminated all box differences.
Refining every reciprocal gave the same counts and errors as refining
only depth. Keep this magnitude bias open. These are independent draws
and do not establish accumulation.

The tagged depth resolve `c599b17a8137cf75` matched on 64 changed words.
Particle pass `401bc3c7bfc2682e` first reached color on targeted seeds
51 and 62, matching on 16 words. Expanding other Linux draws to 24,
48 or 64 inputs yielded five more exact and eight conditional results.
Two of the five exact results are discard controls only. Transmission
passes `fc272c7174127797` and `bc6538e9b50cb335` kept all 6,144 words
clear in each case. Particle pass `723a2b4274ad4306` dropped four
inputs and required float tolerance on four of 56 changed words.

### Entity mask regions

The quad and ellipsoid passes reconstruct a 16-bit entity ID from
blue and alpha. Four directed draws use IDs 1, 256, 0x5aa5 and 0xffff.
The first covers matching IDs throughout the tile. The others flip
the high byte on alternating pixels to exercise rejection independently
of the geometric test. The ellipsoid inputs swap axes and move the
center to the edge. Across 20 inputs on Linux AMD, the quad pass
`0c1eca6cd3b0350e` matched all 870 changed words and the ellipsoid
pass `61fbb2e27e67bddd` matched all 360. Neither had drops, tolerance,
exclusions or repeat differences.

### Hair simulation guide poses

The fourth root constant selects the 336-byte instance record. This is
s8 for `d3d595d35a4ee7bb` and `9b885ee6fdda77f5`, and s9 for
`38faf850f130d4dc`. The record selects the guide arrays and joint
remap from the heap. Four inputs per program use 1, 32, 64 and 65
guides with 1, 2, 4 and 8 nonzero weights, separate joint poses and
half-precision guide positions. Linux AMD matched every directed
word exactly, 3, 96, 192 and 195 words respectively per program.

With 16 random inputs included, each program wrote 649 dwords with
no exclusions, repeat variation or drops. Keep all three conditional.
Seed 14 writes floats starting at byte 111 of table 0 entry 36.
Reading aligned dwords as floats here gives misleading magnitudes.
A separate comparison at the actual store addresses found nine
differences of one to four f32 steps per program. This sample does
not establish the effect of repeated simulation updates.

### Histogram and vectorscope peaks

The scopes increment bins and then read their counts to compute a
maximum. The old DXIL incremented through a raw handle and read back
through a float handle on the same descriptor. With a single red pixel,
the reference produces a peak of one. On Linux AMD
both programs returned zero, even when the harness supplied R32_UINT
views. The corrected DXIL uses the same R32_UINT handle and element
index for both operations. Summary counters stay raw. Both containers
passed DXIL validation. On Windows AMD, 16 inputs per shader matched
on compared words. Histogram had 188 written words and 111 exclusions.
Vectorscope had 71 written words and 44 exclusions.

The four directed groups cover 1×1, 7×5, 32×17 and 32×32 pixels.
Every channel's bins sum to the active pixel count. The reported
maxima agree with the largest bins. All directed words matched without
exclusions. Including the 16 original seeds, neither shader dropped
inputs, needed float tolerance or varied on repeat.

| Program | Written | Excluded | Peak on full tile |
| --- | ---: | ---: | --- |
| Histogram `9db68c456da0163f` | 209 | 132 | 439, 439, 586, 147 |
| Vectorscope `d1cdaec01e134e40` | 97 | 72 | 292 |

### Waveform counters and saturated samples

Waveform `e4a6014f583d79c2` had the same counter view problem. On Linux
AMD, all four peaks were zero even when the pixel count was correct.
Using R32_UINT for both increments and reads restored the peaks. Four
single-column inputs with 1, 35, 544 and 1,024 pixels matched in full.
Each channel's bins summed to the pixel count. The tallest column
produced peaks of 439, 439, 586 and 147.

A second error moved saturated samples down a bin. With seed 10 and
32 bins, nine green samples landed in bin 30 instead of 31. Refining
the range reciprocal at offset `0x184` removed 44 differing words across
seven of 48 single-column inputs with cleared counters. This changes
no half conversions. The corrected DXIL passed validation.

The archive replay covered 48 ordinary inputs and four directed inputs.
Both sides wrote 1,220 words. No input dropped, no word needed float
tolerance and the two device runs agreed. The verifier compares counters
as integers and combines per-group maxima for independent columns.
Seed 23 has zero bin stride, so four shared maxima remain excluded.
A separate raw comparison of all 48 ordinary inputs also matched,
including those four words. Native Windows replay of the fix is pending.

With unsigned views in both builds, the median paired time change for
the reciprocal refinement was −0.22%, −1.48% and +0.54% at widths of
1, 32 and 128 columns, each 1,024 pixels tall. Each width used 40 pairs
of eight-dispatch batches on Linux AMD. Reversing the starting order
changed the direction at both larger widths. There was no consistent
performance gain or penalty.

### Blendshape mapping, flare bins and trail removal

Four targeted inputs per program extend 16 original seeds. All three
matched on compared words on Linux AMD without float tolerance or
repeat variation.

| Program | Changed words | Excluded | Dropped inputs |
| --- | ---: | ---: | ---: |
| Blendshape mappings `61e54e90adccaf6a` | 8 | 0 | 0 |
| Lens flare bins `baa527de08d002bf` | 28 | 4 | 0 |
| Trail removal `0ccf83dd3605c41e` | 24 | 0 | 13 |

The blendshape records carry the B6 tag and write separate mapping
slots. The final input crosses the 256-thread boundary. For a 32-bit
atomic swap the verifier counts writes, including writes of the initial
value. Across groups it requires a single writer in both the full and
isolated runs and compares the isolated result with the full result.

Flare counts start at 0, 1, 63 and 64. The four directed runs changed
six words apiece without exclusions. Trail removal targets records
1, 63, 64 and 1023 beside a live record with a different owner. One
target has no mesh and three have allocated mesh blocks. All four
directed inputs ran. The 13 drops were among the original seeds.

#### Memory during atomic retries

A Windows verification job for trail removal exhausted its 1 GiB
process-tree limit on WARP. The original reference stored a lane ID
for every atomic write, including repeated compare-exchange attempts.
It now counts writes per dword and keeps one set of participating lanes
per run. Race propagation still includes lanes that participated before
the first tainted atomic. The instruction budget is unchanged.

On Linux under Wine, a single worker ran the 16 original seeds followed
by 33554433–33554436 through `run_console` at the default 33,554,432
instruction limit. Maximum resident memory from GNU time fell from
111,960 to 17,956 KiB. Elapsed times were 52.33 and 53.70 seconds in
one run each. The seven completed inputs retained the same output
hashes, instruction counts and race counts. All 13 loop errors retained
their instruction offsets. The separate Linux AMD comparison still
matched 24 written words exactly. Native Windows replay is pending.

### Atomic image masks and trail indices

The interpreter now records the lane updating an image atomic. For a
single kind of 32-bit integer reduction (add, OR, unsigned min or max),
the verifier checks the result bit for bit. Across groups it first
checks that combining isolated contributions reproduces the reference.
A regression test removes one group's bit and requires a mismatch.

| Linux program | Inputs | Changed words |
| --- | ---: | ---: |
| Weather tile classification `5d113aa6830760b6` | 20 | 40 |
| Trail index remap `f38f83439083b9ef` | 20 | 146 |
| Water distance texture `1129812278f68d5f` | 16 | 16 |

All matched without exclusions, tolerance, repeat variation or drops.
The four extra weather inputs move a positive sample between four tiles
and preserve an existing mask bit. The four extra trail inputs remap
indices 0, 31, 32 and 63 in one live record among 1,024. They leave
the free path untested. Water uses the original seeds.

### Above-water masks and foam decal arguments

Four directed inputs supplement the original 16 seeds. The mask inputs
put two disjoint tiles on the diagonal in both orders and exercise equal,
unequal, alternating and coordinate-dependent facing counts. The regular
variant uses a 32×32 image. The bounds check clips the second tile to
13×7 pixels in a 29×23 image. Both mask targets start at all ones.

The foam pass reads a counter and writes arguments at fixed offsets.
The directed inputs dispatch one group with counts 0, 1,024, 2,048 and
2,049. The original multi-group cases still have ambiguous writes.

| Program | Linux AMD written words | Excluded | Compared |
| --- | ---: | ---: | ---: |
| `dbdac6f3b0af3811` above water | 384 | 0 | 384 |
| `cc61eb0a41308ed5` bounds check | 360 | 0 | 360 |
| `d6082bcca1f67063` foam arguments | 145 | 128 | 17 |

All three matched exactly on compared words with no dropped inputs or
changes between repeat runs. Windows AMD replay is pending.

### Compute programs with no observable output

Five of the 121 Linux translation cases without output coverage on
December 14 have an empty body. After the 24-byte header each contains
only `s_inst_prefetch 3`, `s_endpgm` and padding. DXC disassembly of the
corresponding translations showed only `ret void` in each entry point.
Both hosts reported no changed words and no dropped seeds. The later
12-dispatch replay on each host verifies console termination and a single
DXIL return. The rolling difference audit counts these as exact with an
explicit empty compute label. They contribute no measured output words.

| Program | Archive entry |
|---|---|
| `342bb35d9dcadea5` | Screen probe voxel resolve |
| `45ac54548df32b6a` | Cloth skinning |
| `60105ff94c592b4f` | Water cutscene dummy flush |
| `d9299a7337704de7` | Water tessellation transition flush |
| `f52fcd721d2f9dc3` | VFX Perlin noise |
