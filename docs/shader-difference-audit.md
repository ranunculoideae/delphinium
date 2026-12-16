# Reviewing shader differences

Generally accept numerical variation only when the evidence supports both negligible
systematic error and stability under repeated use. Keep conditional results
open while either question is unanswered. A tolerance limits individual
errors. It cannot establish either property.

### Half-precision rounding exception

Prefer round toward zero (RTZ) for performance where the translation
already uses it in place of round to nearest even (RNE). Accept this
difference unless repeated use causes error to accumulate. A one-pass
shift toward zero alone does not justify changing the shader. Keep the
conditional label so the difference remains visible. Review secondary
rules separately, including when an older result lacks counts.

To justify a targeted RNE change, identify an output that a later dispatch
or frame actually reads. Run both paths from the same initial state, each
consuming its own output. Also run RTZ on the reference state at every
step to measure the single-step error. Compare the error over time across
multiple inputs and isolate rounding from other causes. Apply RNE to the
affected conversions if the inherited error grows, then repeat the sequence
on both AMD hosts. Preserve explicit console RTZ operations.

#### Where repeated updates justify RNE

Each control below applies RTZ once to the latest reference state.
The feedback run instead carries the previous result into the next
update. The tests reproduce drift under repeated use. The number of
updates per frame in the game remains unknown.

| Affected conversion | RTZ with feedback | Fresh control | RNE replay on AMD |
| --- | --- | --- | --- |
| [Projected decal trail](#projected-decal-trail-history), byte 100 | 5 half steps low at update 5 | 1 step low | Windows and Linux matched 20,480 pairs each |
| [Irradiance spatial filter](#irradiance-cache-spatial-filtering), pattern 5 | 59 coefficients differ at update 32 | 23 differ | Windows and Linux matched 384 dispatches each |
| [Alpha blur](#alpha-transmission-gaussian-blur), X and Y on pattern 15 | Peak errors 0.07052 and 0.02644 at update 32 | 0.00098 and 0.00294 | Windows and Linux matched 262,144 words each |
| [Shadow masks](#shadow-mask-rounding-under-repeated-filtering), 8-bit and packed LDS filters | Total errors 648 and 63 quantization levels at update 32 | 32 and 13 levels | Both devices matched 640 dispatches each |

Keep RTZ for the unrelated trail pair at byte 172 and the separate
irradiance integration pass. Neither showed growing error in its test.
The blur and irradiance filters use native conversion on Wine and
explicit RNE on Windows, where native conversion failed the replay.

## Archive snapshot on December 15, 2026

This rolling inventory spans builds. For the implementation selected by
the source tree, including handwritten replacements and ray tracing
scene checks, 11,040 keys were exact on compared words on both devices.

| Selected implementation | Windows AMD | Linux AMD | Combined |
| --- | ---: | ---: | ---: |
| Exact on compared words | 11,262 | 12,395 | 11,040 |
| Conditional | 13,260 | 13,490 | 13,482 |
| Unresolved | 423 | 4 | 423 |
| Pending | 944 | 0 | 944 |

Commit `4b9e69ab` tightened split multiply-add comparisons, including
permuted appends. A matching split result alone can no longer excuse
a finite result changing to NaN or infinity. The rolling counts include
older runs. Windows replay is in progress. The Linux replay of all
286 primary split matches kept 282 in that category and reopened one.
Three deferred texture programs moved to float tolerance on 3,456
words each, with one input dropped in each run. The replay did not
cover every secondary split check in other categories.

The first 132 Windows vertex replays kept the same primary split
verdict, input and drop counts, and host write counts. All six
weather replays kept the split verdict, though `79ee054eed4ef0f2`
reported 1,754 host words compared with 1,751 previously. Its new
report lists five exclusions and no variation between card repeats.
Keep these results conditional.

The stricter replay reopened dust decal skin `bc4241ef52a0fcea`
on Linux. Windows reproduced the same failure. Both reported one
different word each on inputs 2 and 4. On input 2, table 1 entry 15
word 0 was NaN in the reference and 1 on both cards. This moves the
combined result from pending to unresolved.

The extended dust skin check found the same eight NaN location
errors on both AMD cards in table 1 entry 15. Inputs 2, 4 and 6
accounted for one each, input 11 for five. Splitting only the
multiply-add at `0x2ab0` reproduced the change at word 76 of input
11. Splitting only `0x2b64` reproduced word 408. Splitting every
multiply-add still missed input 4.

At pixel (5, 5) of input 4, the Linux probe found a reciprocal of
`3f32ebdc` at `0x109c` where the reference returned `3f32ebdd`.
The weight at `0x128c` changed from `3ecdcc32` to `3ecdcc2f`. At
`0x2f24` the blend fell from `3f800002` to `3f7ffffc`, crossing 1.
The subsequent square root of one minus the blend produced NaN in
the reference and `3a000000` on the card.

Commit `1ede277c` refines six reciprocals and three inverse lengths
for this dust decal. Both AMD devices reproduced all 1,060 reference
NaN locations among 12,676 changed words in table 1 entry 15 across
64 inputs. The original missed eight locations on each device in
inputs 1–32 and another 12 on Linux in inputs 33–64. Across all
buffers, excluding contested words, Linux differences outside the
direct float tolerance fell from 439 to 80. Windows had the same 80
after correction. Every one was also present on Linux before the fix.

The four-input verifier runs agreed on both cards with 4,851 written
words, 239 float checks and no exclusions or drops. WARP reported
nine different words. The 32-input Linux run had one word between
the fused and split references among 36,467 host writes. Keep the
shader unresolved. Removing the inverse length correction at `0x128`
still matched NaN locations but raised the direct difference count
from 80 to 120. The committed version cost 4.15% in 96 paired Linux
draw timings. The individual medians were 46.56 and 48.56 microseconds.

Commit `53b93d60` limits read-only input buffers for 31 pedestrian
decals on ordinary inputs 1–4 and the visible copy of input 3.
Across 155 draws, cumulative input bytes fell from 20,508,986,426
to 430,098,366. The largest draw fell from 190,963,948 to 3,230,416
bytes. All read signatures, race sets and 11,296 changed words matched.
All 31 Linux AMD reports matched byte for byte. On Windows, the
visible draw alone for `03d91919bb1f5bed` previously peaked at 418 MB.
The reduced five-input job peaked at 258 MB. The visible draw wrote
304 words and input 4 wrote 192. Both cards matched all 496 exactly,
with no drops or exclusions. WARP needed five float checks.

Eight more pedestrian decals with reduced input buffers matched their
five-input Linux reports in verdict and word count on Windows. Six
matched exactly and two needed float checks. The previous single
visible input for `096f54b494adfb60` exhausted memory on WARP.
The reduced five-input Windows job peaked at 431 MB and both cards
matched the 136 written words exactly.

Seven more five-input pedestrian decal runs recovered coverage on
Windows with the same counts as on Linux. Two matched exactly and
five required float checks. All 3,408 written words were stable.
Together with the first nine, these cover 16 of the 31 programs.

Thirteen Windows mesh skin transforms had the same 460 differing
words on input 2. In `a3d5eb13537449a9` this affected parameter 15,
starting at capture word 72. A reference replay splitting just the
first three multiply-adds and operations after byte 3349 reproduced
the four values. Widening only the unpack at bytes 532, 544 and 552
on Windows shifted the discrepancy to clip position. On three tested
variants 345, 460 and 345 words still differed. Reject this version.

Four more pedestrian decals covered 904 written words on each card.
Three matched exactly and one required float checks. The first five
voxel visibility programs matched exactly on all 258 words each across
seven inputs including three axis probes. Fourteen additional pixel
programs completed on Windows, including one regrouped result.

Two wider skin transform variants passed input 2 on the tested Windows
representatives. On the RX 7900 XTX, widening with separate multiply
and add cost 28% and 30% on `a3d5eb13537449a9` and
`e9eab82bf5f14e7e`, respectively. Double FMA cost 24% and 19%.
These are median changes across 48 alternating pairs per program,
eight dispatches per interval. The latter still differed on 630
words on input 14 of `a3d5eb13537449a9`. WARP also differed on
input 2. Leave the thirteen discrepancies open.

The last four voxel visibility programs matched exactly across
1,056 words per card. Four more pedestrian decals covered 1,352 words
per card. Three matched exactly and one needed float checks. Both
screen-space visibility resolves now have four directed tile results
per card. Twelve more pixel programs had conditional Windows matches.
The four-input particle run for `7f71ab5377fbb05d` had no comparable
writes and stays pending a replay of the twelve Linux inputs.

Commit `cd84284b` also disallows nonfinite discrepancies in mixed
multiply-add replays. With `6063c715`, five of the thirteen skin
transforms above are now conditional, spanning all four capture
layouts. Each ran 16 inputs on both AMD systems without drops. The
cards agreed on write and exclusion counts. On Windows, splitting
only the three unpack operations at bytes 532, 544 and 552 accounted
for 1,522 words per program that other rules missed. This requires
bitwise agreement with the replay on every live component of
parameter 11 or 15 across all vertices and host repeats. The game
shaders are unchanged. Check projection bias separately.

The twelve-input replay of `7f71ab5377fbb05d` covered 72 words.
Windows was exact. Linux retained three float checks, two above the
reference and one below. Thirteen other pixel results completed.
Five more pedestrian decals recovered 1,936 words per device.
The screen-space water G-buffer resolve covered 64 words across
four tiles with three float checks on Windows and four on Linux.

Three more skin transforms passed the same conditional check.
Commit `6c20b843` reports errors for all checked export components
when the full mixed replay matches. For both `a3d5eb13537449a9`
and `c9af1b75a21fcc86`, the 469 upward X and 469 downward Y
changes across 16 Windows inputs came from just three inputs.
Inputs 2, 10 and 16 repeated the same values 115, 219 and 135
times respectively. Z moved down on 334 vertices. W moved up on
219 and down on 250. The totals include changes explained by
other rules in the same export.

To separate repeated vertices from independent draws, compare the
fused reference and the fixed XYZ split once per input on
`a3d5eb13537449a9`. For inputs 1 through 4,096 the upward and
downward counts were 242/225, 234/257, 268/249 and 256/247 for
X, Y, Z and W respectively. Summed magnitude decreased on all
four components. This is a reference model experiment. It cannot
establish absence of bias on hardware or stability under feedback.

All 31 reduced pedestrian decal replays now have Windows results.
Nineteen were exact and twelve required float checks across 11,296
words per card. The four volumetric resolve tiles matched exactly
on 58 words on both cards in the current builds. Eleven more
pixel comparisons completed, including the lens shader
`81722ca132de4693` with five inputs and 790 words per device.

The first 450 Windows replays in the vertex batch kept their
primary split verdict, input, drop and write counts. One trail map
shader, `ac0950ae908d4e0d`, went from 480 to 574 split checks out
of 2,454 words. The first 16 older mixed mesh reports reproduced
byte for byte after the nonfinite guard.

All thirteen MSNC skin transforms now agree conditionally over
16 inputs per program on each AMD card. Both sides recorded
650,660 written words, 2,467,163 exclusions and zero dropped
inputs. Windows used 82,039 split checks, including 19,786 from
the three-site replay, plus 46,501 float checks. Linux used
23,764 float checks. All 33 earlier mixed mesh results retained
their verdict and numerical details under the stricter guard.
The subset record reader included a length byte in two display
names. Both original archive names and container hashes were
checked separately.

Two repeated Windows dispatches per input on `a3d5eb13537449a9`
matched the fixed split replay across all 24,640 live parameter 15
words on inputs 1 through 64. Only inputs 2, 10, 16, 23, 27, 31
and 53 distinguished the fused and split outputs.

For the same skin transform, reference inputs 4,097 through
16,384 gave upward/downward counts of 678/779, 752/765,
782/749 and 784/758 when each distinct input counted once.
Summed magnitude fell on X, Y and W and rose on Z. The X
direction changed from the first set. Keep bias review open.
This experiment changes FMA contraction only, with no half
rounding change or frame feedback.

Sixteen additional pixel shaders matched conditionally. The opaque
screen-space G-buffer resolve also passed all four directed tiles.
Each card needed two float checks on 64 words.

Fourteen additional pixel programs completed with float checks
across 44,910 words per card. The four directed tiles also covered
the alpha G-buffer resolve and the alpha sky fallback. Both devices
needed three float checks on 64 words and four on 80 respectively.
Nine of the ten screen-space programs now have paired results.
Temporal water remains open. These checks do not exercise hardware
ray traversal.

The temporal water resolve now matches exactly across 1,024 written
words on each device. All four directed tiles completed. Both
reports retain one drop from the ordinary controls. All ten
screen-space programs now have paired results. Hardware traversal
remains a separate check.

The 12-input Windows run for particle shader `295756e11593d3cc`
hit the WARP memory cap, as did six inputs. Combining the original
four empty controls with individual inputs 5 through 12 recovered
296 words with 19 float checks on each device. Input 6 needed
the alternate shadow view. The Linux individual checks reproduced
the totals from its full run.

Thirteen more pixel shaders completed on Windows. Three exact
trail and decal draws covered 729 words. One pedestrian decal
needed a split check and the other nine programs used float checks.

Commit `a93bbf2a` bounds five read-only tables in nine particle
draws on inputs 1–12 and their alternate shadow views. Of the 216
individual cases, 213 kept identical read signatures, changed words,
output hashes and race exclusions. Three incompatible views kept
their original errors. Across those 213 cases, total generated
buffer bytes fell from 5,935,090,197 to 322,383,405 (94.6%).
These totals sum separate tests. The largest individual input
went from 71,924,340 to 1,838,892 bytes.

All nine Linux AMD reports matched byte for byte before and after.
The full twelve-input Windows run for `295756e11593d3cc` now fits
under the 512 MiB job cap at a reported 477 MB peak and reproduces
the split totals. Five additional particle shaders recovered
304 words, all exact on both cards. Two had only eight words each.
Twenty-seven further pixel results were conditional, including
three with split multiply-adds.

The last two twelve-input particles in this group now have Windows
results. For `cfdcb015db5dd7a4` Windows matched 112 words exactly
while Linux used one float check. For `e44bde946a4c4a61` both
cards used six checks on 80 words. Eleven other pixel shaders
matched conditionally across 30,918 words.

After WARP ran out of memory on the sixth vertex shader in a batch,
`be6991243d260649` completed alone at a reported peak of 350 MB.
Its 480 split checks among 3,264 writes retain the original
conditional verdict. The single-program vehicle livery allocation
failure for `9488eaf1bb8391ff` remains pending.

Commit `66b8d72f` extends the particle table limits to eleven
additional programs. A reference comparison including two unaffected
foam controls reproduced all 694 read and output signatures and
22 input rejections. Across those 694 cases generated buffer bytes
fell from 13,637,577,530 to 731,543,306. The new Linux reports
retained the previous verdicts, write, drop and float counts.

Nine of these programs recovered Windows coverage on 924 written
words per device. Five matched exactly on both cards. Four needed
float checks on at least one device. The reports retain eleven
drops per card across four programs. The two extra color draws for
`401bc3c7bfc2682e` account for all 16 of its written words.
Twenty-one additional pixel programs matched conditionally.

The two particle transmission shaders `bc6538e9b50cb335` and
`fc272c7174127797` passed the unconditional discard control on
both cards. Each verified 6,144 marker words over 24 inputs with
zero color writes. Two foam controls covered 13 and 26 words over
64 inputs each. Only the first needed float checks. Nine further
pixel comparisons were conditional.

For 42 vehicle livery programs, commit `8eddeb59` limits the
read-only tables of the four traced inputs. All 168 reference
draws preserved read signatures, output hashes and exclusions.
Generated buffer bytes summed over these draws decreased from
5,706,073,780 to 302,683,348. Linux AMD retained the previous
verdicts, write, drop and float counts on all 235,520 words.
The first two Windows programs passed conditionally, including
`9488eaf1bb8391ff`, which now fits at a reported peak of 225 MB.
It used 157 float checks on 6,144 written words.

Sixteen further pixel shaders passed conditionally on Windows.
Nine used float checks, six split multiply-adds and one regrouped
products as the primary rule. Five of the nine float results came
from the reduced vehicle livery runs and covered 27,136 words.

Twenty more Windows pixel programs matched the Linux classifications. Seven livery cases, six clip cases and seven other pixel checks covered 70,696 words. Nineteen used the float comparison and one reproduced split multiply-adds. The outstanding fusion cases remain separate during replay.

Another 26 pixel shaders matched conditionally across 91,564 words.
Keep `9b75e0fbdd13c3aa` pending until the four Windows inputs and
six Linux inputs are aligned.

Sixteen VFX skinning programs in the 0fb3cebd family cleared the
fusion replay on four inputs. Each device covered 238,944 words
in total without drops, exclusions or host variation. Windows needed
24,960 split results and 46,080 float checks. Linux needed 1,536
and 4,608 respectively. The counts do not establish unbiased rounding.

Disabling the float input guard from `1754268d` in a control build
restored the original 235,872 Windows writes, 192 fewer per program.
All sixteen controls matched conditionally without fusion intervals.
This accounts for the changed write counts. It does not isolate the
cause of the older fusion verdicts.

Keep `86e6d703ee192f8c` and `d194505ad1a5b5ea` open. Both passed
the current inputs, but the Windows controls each differed on 48
words on input 2. The first mismatch in the former was −0.01613
in the reference and +0.24254 on the GPU.

Thirty more Windows pixel translations matched conditionally, including
`9b75e0fbdd13c3aa` on all six inputs. Eight glare blur variants cleared
the fusion replay. Both AMD paths reported the same 102 float checks
per variant in 4,096 words on 16 inputs. Treat the variants as repeated
observations. The three channels all had negative signed sums.

Extending Linux AMD glare shader `09232bae5a0a5570` to 256 inputs
retained 246 and dropped ten. Among 62,976 words, 999 needed float
checks. Channel one had 135 increases and 130 decreases, yet a signed
sum of −0.0702 against 0.2155 total absolute error. Keep bias open.
Independent draws do not measure feedback over time.

Eight MSNC skinned mirrors moved from fusion uncertainty to different
output words. All eight differed on 374 words on Windows input 2.
The first differences began at word 54, 58 or 70.

**NVIDIA cross-check on Linux**

The RTX 5090 D (10de:2b87, driver 595.112.07) ran the same verifier
and Wine 11.23 build as Linux AMD. These results are separate from
the paired AMD totals. All 34 translations matched conditionally with
the same primary classifications, input counts, written counts and
exclusion counts as Linux AMD. Neither run dropped inputs.

| Group | Inputs per shader | Written words | AMD float checks | NVIDIA float checks | AMD split | NVIDIA split |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 VFX skin shaders | 4 | 266,568 | 6,048 | 14,976 | 1,536 | 1,536 |
| 8 skinned mirrors and 8 glare variants | 16 | 459,099 | 51,568 | 56,384 | 296 | 880 |

The second group excluded 1,592,266 words per device. Equal primary
classifications do not establish identical output or unbiased error.

**Native mirror projection timing**

The two mirror frame shaders in `d0221f48` retained identical complete
outputs on 96 inputs each. Wine DXIL was byte identical. On the RX
7900 XTX, three series each used 104 alternating pairs after warmup,
with eight mesh dispatches and UAV barriers on inputs 1, 4, 5 and 8.
Median paired time fell 2.92%, 3.28% and 3.11% for `c471b8f4967d296a`
and 2.48%, 3.38% and 2.96% for `e87d225c40a2134f`. These isolated
measurements do not predict whole frame time.

Twenty more pixel programs matched conditionally across 88,158 words.
The eight MSNC mirror projections corrected in `9b7e3ccb` now match
conditionally on all 16 inputs. Each needed 140 float checks. Windows
and Linux covered 426,331 written words with 1,592,266 exclusions.
There were no drops or unstable host results. The widened Windows
replay used hardware alone after WARP hit the 512 MiB cap on the
first shader. Refining only roots on that shader still required
8,376 split results and 9,096 float checks. The additional arithmetic
has a cost. The earlier timings on other mirror variants do not
measure the cost for these eight.

Eight more pixel translations matched conditionally. Both VFX
direction fixes in `312eef6e` matched exactly on four inputs with
both the current and older generators on Windows hardware. With
only the root refinement, both older controls still differed on 48
words each on input 2. For example, word 2,674 of `86e6d703ee192f8c`
changed from +0.99068 to −0.98183.

Across 16 inputs per shader, both AMD paths covered 108,912 words
with current inputs and 104,352 in the controls. Windows needed
384 and 480 float checks respectively. No drops, exclusions or host
variation occurred on the corrected Windows hardware runs. WARP
hit the memory cap on the first widened control. Its failure remains
separate from the hardware result.

Another 22 pixel programs matched conditionally. Two additional Windows
fusion cases cleared hardware replay. `7f47975cabc40a47` needed 386
split results and 560 float checks on 3,840 words. WARP still differed
on inputs 3 and 4. Running hair resolve `d240837d597ce9d1` separately
per input avoided the 512 MiB limit. Only input 3 had coverage. Windows
and Linux each reported 186 written words, one float check and three
exclusions.

Eight additional Linux NVIDIA checks matched four vertex shaders
exactly and four shaders conditionally. Both vendors reported 392,342
written words and 165,744 exclusions. The composite shader needed 35
float checks on NVIDIA. AMD classified it by one split result.
A broader NVIDIA vertex sweep is finding differences in half outputs.
The initial 42 results are not representative of that sweep.

For `09232bae5a0a5570`, the RTX 5090 D retained the same 246 inputs
as Linux AMD in the extended glare run. It needed 2,753 float checks
in 62,976 words, including one nudge interval. The three channels had
signed sums of −0.0322, +0.0165 and +0.00247. Keep bias open.

The eight-pass synthetic glare feedback test reproduced all 16
no-jitter controls per pass on both Linux devices. With jitter, each
independent pass differed in three RGB words. The NVIDIA peak fell
each pass from 0.001770 to 0.000000830. The difference attributable
to history fell from 0.000382 at pass two to 0.000000664 at pass
eight. On AMD the corresponding final peaks were 0.000003952 and
0.000001515. Neither run showed accumulation on this sequence.

Another 51 pixel translations matched conditionally. Windows classified
43 by float tolerance, five by split multiply-adds and three by
regrouping.

**Linux NVIDIA vertex conversions**

The RTX 5090 D differed on 371 of 421 vertex programs selected for
four-input split replay. In `00752e3accbe0c99` the GPU retained a
value of 0.37911272 where the console exported a half of 0.3791504.
Changing only the final widening failed. Clearing 13 mantissa bits
alone still returned large finite values on overflow.

Commit `dc61f055` explicitly truncates normal halves in vertex shaders
under Wine on wave32 hosts. This cleared 369 differences. The other
50 programs retained all prior classifications. The corrected replay
had 24 exact matches, 369 primary RTZ results, 23 float matches and
three split matches. All 419 had four inputs and no drops, exclusions
or host variation. `5688b9f5564497f0` and `9c1c4d2e5a85fb46` still
differed on 96 words each on input 3, starting at word 34. The first
difference was one float step. Refining the roots did not clear it.

The scoped build with the Octa candidate reproduced the tested wave32
DXIL for all 428 vertex keys checked and changed none of the wave64
binaries. The seven additional programs each differed on the original build
and matched conditionally with RTZ on all eight inputs after the fix.
The original and updated wave32 builds without the conversion change
also produced identical binaries across the set.

On the RTX 5090 D, median paired draw time changed by −0.40% for
`00752e3accbe0c99` and −0.48% for `0084fd8f64a060c8` over 48
alternating pairs each after warmup, with 512 instances per draw.
Treat these small changes as inconclusive.

**Small VFX texture rotations**

The two outstanding vertex programs share a rotation. On input 3
the NVIDIA sine product and cosine at the last rotation differed from
the reference by −2.14e−7 and +1.19e−7. Applying the two remaining
multiply-adds to those measured operands reproduced word 34 exactly.
The 96 copies per draw represent one independent input.

Across inputs 1 through 128 per variant, Linux AMD returned a low
cosine 79 times and a high cosine zero times. Word 34 was high 33
times and low seven times. On the RTX 5090 D it was high 40 times
and low 22 times. Commit `181eb15c` evaluates a small-angle series within
1/64 turn of zero. It cleared all word 34 differences in those draws on
both devices. Instrumented and original exports agreed on that word.
This is a direct vertex calculation with no feedback in this test.

The complete 16-input replays on Linux AMD and NVIDIA each covered
47,760 words per shader, including 2,016 RTZ checks. Both are
conditional. The other 426 vertex programs retained their DXIL hashes
at wave32 and wave64, bringing the selected NVIDIA set to 428 of 428
with exact or conditional results across builds.

On native Windows, the RX 7900 XTX median paired draw times moved
+0.31% and +0.72% over 48 alternating pairs per shader after warmup
at 512 instances. The results do not establish a speed improvement.

On Windows AMD and WARP, each device repeated its own outputs exactly
on the 16 inputs per shader. WARP previously failed inputs 3 and 5
for both programs. After the change each device had 30 split and two
float verdicts across the two shaders. They still disagree at word 26
on input 8 by one float step, as before. The two devices were judged
separately against the reference. The Windows GPU still had six high
and ten low results at word 34 across 32 draws, at most 1.20e−7 away.

**Octa projection precision on Windows**

In the seven-draw replay of `2c4d89e197c8d862`, 576 nonzero
reference words became zero and 576 comparisons reversed sign.
Refining roots, reciprocals and all multiply-adds together restored
all 22,368 words exactly. The four vertex variants matched exactly
over 27 inputs each. The mesh variant required four float checks in
65,020 words on 24 inputs with 165,741 exclusions.

This candidate remains outside the counts. Across 48 alternating pairs
after warmup with 512 instances, median RX 7900 XTX draw time rose
from 41.76 to 268.38 µs on `2c4d89e197c8d862` and from 42.02 to
207.70 µs on `3e7798eea89d629b`. Narrower precision changes are
under investigation.

Four more pixels matched conditionally across 18,952 words. Glass
shader `af154250784c57c0` also cleared the paired replay. Requesting
12 seeds now exercised 13 inputs on both devices. Each reported
1,252 written words and seven RTZ allowances without drops or
exclusions.

Two cheaper Octa candidates kept the changed-word counts intact for
`2c4d89e197c8d862` but still reversed 192 signs each across seven
draws. One widened multiply-adds from byte 2,800 onward. The other
omitted widening between bytes 1,248 and 2,649. Neither qualifies.

Seventeen more Windows pixel shaders paired conditionally with Linux AMD.
Fourteen used approximation bounds on Windows, two matched after
regrouping and one matched with separate multiply and add operations.

On Windows AMD, allowing the driver to fuse ordinary multiply-adds
while widening the Octa reciprocal and root calculations still lost
sign information for `2c4d89e197c8d862`. Across the seven inputs the
GPU zeroed 864 nonzero words and reversed 384 signs. Keep the five
Octa variants open.

Another 40 pixel shaders paired on AMD. Eight matched exactly on 3,680
written words. Windows used float approximations on 30, RTZ on one and
split multiply-adds on one. The underwater dust skin decal
`675df4a4ce931e8e` used the earlier Linux replay with the same 4,327
console writes and 4,373 host writes as Windows. The older Linux run had 4,308
console writes and does not establish equivalent coverage.

Fourteen further pixel shaders paired. The four original inputs for
spotlight `c94c4c7b5775cc2b` had no coverage. At 12 inputs each AMD
device reported four written words and two exclusions with exact
agreement on compared words. This is sparse coverage. Windows used
float checks for ten other programs, split multiply-adds for two and
regrouped products for one.

Of 45 new AMD pixel pairs, one matched exactly on 16 written words.
The other 44 required conditional checks. Windows used float checks
on 36, split multiply-adds on six, RTZ on one and regrouping on one.

Three VFX skin vertex programs faulted on every one of the four
default inputs. Commit `021cdbfb` retains those controls and now adds the
following draws. Windows matched with split multiply-adds. Linux used
RTZ on the first and last programs and float checks on the middle one.

| Vertex program | Additional inputs | Host words per device |
| --- | --- | ---: |
| `6930a4d18dd7b41a` | 6, 12 | 9,498 |
| `6c547221795c2a81` | 10, 12, 14, 16 | 11,988 |
| `8d977ecd40314c81` | 6, 10, 15 | 15,831 |

The nine extra inputs required 280,595,624 bytes in total before
limiting the read-only tables to 256 records, and 48,291,472 after.
Addresses and values read, changed outputs and exclusions retained
their signatures in all nine reference replays. All three Linux AMD
verdicts and rule counts stayed identical. Windows process peaks
were 387, 400 and 452 MB respectively. Earlier single-input runs
on both AMD devices independently covered the same nine draws.

Nine mesh programs also faulted on all four controls. On the directed
triangle (536870913), eight matched conditionally on Windows AMD with
1,000 written words and 71,444 exclusions. The Linux AMD replay
confirmed the same coverage with the controls retained. The ninth,
`3f102cae1c241ae5`, went from execution failure to a difference at mesh
word 138, 0x4a2ff0bd on the reference and 0x4a2ff0be on Windows AMD.
WARP matched with split operations. Keep that shader unresolved.

A separate RTX 5090 D replay covered 437 further vertex programs on
four inputs each. Of these, 322 matched exactly, 80 needed float checks
and 35 needed RTZ. All 1,217,422 written words matched Linux AMD's
per-program counts, with no drops, exclusions or repeat variation.
Older Windows records had different write counts on 25 of the 437.
These NVIDIA checks do not increase the paired AMD counts.

The combined counts from `tools/shader_paths.py` classify each key once.
An unresolved result on either device takes precedence over a pending
run. Otherwise a missing result takes precedence over a conditional
match. Exact requires exact results on both devices.

**Windows coverage breakdown on December 15**

At the 944 pending checkpoint, 944 pixel translations and 0
mesh translations lacked comparable results. All selected handwritten paths had
a recorded outcome, including failures and weak scenes.
Count the selected path's status in `shader_paths.py` output. A pending
translation may already have a verified replacement.

A smaller verifier buffer layout reproduced all 322 original Linux
reports byte for byte. The first 19 Windows comparisons under a
256 MiB process cap matched Linux write counts over four inputs
each. Both two-layer entity masks matched exactly on 948 words
each. Thirteen foliage variants wrote 2,304 words each and four
vehicle variants wrote 6,144 each. These 17 needed float checks.
No inputs were dropped and no words varied across card repeats.
Reported process peaks ranged from 105 to 244 MB.

For fire alpha prepass `556b180cdec642c6`, matched five-input runs
covered 594 words each with one half conversion toward zero, no
drops, no exclusions and no repeat variation. Windows needed eight
float checks and one split multiply-add. Linux needed nine float
checks. Keep the result conditional.

Two additional fire shaders, `2679e87524c81123` and `498fc05e67024bee`,
matched the Linux reports on the Windows card. With one drop each,
the reports covered 704 and 714 words and required 23 and 24 half
conversions toward zero. Windows peaks were 343 and 346 MB.

Four more fire shaders matched their Linux reports on the Windows
card. The 704-word and 714-word cases above repeated for
`5708acd193e11436` and `835a2ca016c4b632`. For `6d396155cc78dc52`
and `f02a614d42acda00`, each device reported four inputs, two drops,
629 written words and 18 half conversions toward zero. All four
remain conditional. Windows peaks ranged from 338 to 347 MB.

WARP failed a memory allocation for vehicle shader `196b7fe13817f784`
as the second program in a pair. Running it alone under the same
256 MiB cap peaked at 194 MB. The Windows card matched the Linux
write count of 4,608 words, with 114 float checks and no drops,
exclusions or repeat variation.

Vehicle shader `5705e184a1da6999` also passed in isolation after a
batch access violation. Windows and Linux covered 4,608 words each.
Windows required 118 float checks across four inputs with no drops,
exclusions or repeat variation. The batch failure remains unexplained.

For pedestrian decals `194d45c8b20206cd` and `50db13ed40b2c635`,
commit `abf5a4a3` reduced input buffers from 107.84–107.90 MB to
2.52–2.57 MB per draw on inputs 1–4. All eight interpreter runs
preserved the read signatures, output hashes and changed words.
The Linux AMD reports with full and reduced buffers matched byte
for byte on the same build. Both layouts required 64 float checks
per shader across 5,632 words. The older reports counted 55 each.
The first shader still failed to allocate memory on WARP in the
four-input Windows run under a 256 MiB process cap. Running input 1
alone under that cap also failed during WARP allocation.

Commit `d6c2b3e5` extended the same check to `2c8d93581b68421b`
and `5c844ce2c99fbab6`. The eight draws used 2.43–2.47 MB each,
down from 74.29–74.33 MB. Reference read signatures, changed words
and output hashes matched again. The Linux AMD reports matched byte
for byte with 5,632 words and 121 float checks per shader.

Three mesh-based water rasterization variants without depth offset
covered 196 words apiece on both cards. The depth-offset variant
`ea8689d4263d085e` covered 272 words on Linux. Windows WARP reported
a suspended device on input 1 before the card ran. Count it as an
execution failure. The Windows AMD result remains unknown.

For foliage shader `354de41b27a7e794`, WARP completed all four
inputs but the hardware run failed to allocate memory in the same
job. Separate Windows processes covered 0, 244, 256 and 256 words
with peaks of 167–187 MB. The total matched Linux. Windows used
five float checks on input 3 and one regrouped product on input 4.
Linux used three float checks. Keep this result conditional.

Two textured draws needed different rules across devices. For
`769ba9fabad0ed7a`, Windows used one split multiply-add in addition
to ten float checks over 2,948 words. For `648b3cc46829b712` it used
two regrouped products and nine float checks over 3,212 words.
Linux needed only the float checks. Neither establishes stability
under repeated use.

Two new skinned mirror variants differed on Windows input 1.
For `d906df088c16b334`, 248 words differed, starting at words 54
and 55 of a 64-word record. For `c774e4edbd8e2f5e`, 124 words
differed, starting at word 57 of a 68-word record. Keep both open.

Three related shaders, `d3c3b87a3c1d5702`, `e5face8b7b81929a` and
`e90fe05c7ae36da0`, differed at 98 words each on input 4. The first
eight differences repeated at word 56 of 64-word records. Each went
from `bfac9418` to `bfac9417`. This is the second position export,
also used as parameter 12. For the first shader, splitting the three
input coordinate multiply-adds in any combination left 1,968 of
3,377 live words different across 32 Windows captures. A separate
32-pattern test varying the transform and final dot product still
missed at least 1,372 words. Testing the eight transform operations
and three dot product operations independently eliminated all 2,048
fixed patterns by input 5. Of those, 160 survived inputs 1–4. Keep
all three shaders unresolved. The three Windows captures were byte-identical
on each of 32 inputs, including channels outside this export.
Two further searches grouped operations from earlier transforms,
each testing 2,048 patterns. Neither retained a match through input 7.

The Windows run for `106309d6e6137dea` exceeded the 60-second limit
both in a batch and on its own. Running each of the four inputs
separately covered 180, 450, 630 and 738 words. The 1,998 total
matched Linux. Windows needed 92 float checks and Linux needed 95.
The Windows card had no dropped inputs, exclusions or repeat variation.

The same split recovered two mirror shaders after timeouts.
`69fa35fdbd7cd1ef` and `3fb755b53b7fa26b` each covered 6,144
words over four draws, with 214 and 70 Windows float checks
respectively. Seven related mesh variants differed initially. On Windows
`e88c2d331b2376e1` differed at word 19 of each affected 24-word
record on input 4. Both `a3f4ebd9b4493142` and `edba2c5eef751fb0`
were 33 float steps low at word 30 of affected 36-word records
on input 2. Another variant, `fe14a1f16ccff2d8`, was 62 steps low
at word 58 in 66 records on input 2. Both `d0515370a5eb2123` and
`f0f24c3237d3e89e` showed the same 62-step error at word 74
in 66 records of 80 words each on that input. For
`f4e1111b105e3a6a` the same error occurred at word 78 of 66 records
of 84 words each. Repetition across vertices does not test feedback.

Splitting the four inputs for `22b85000fb806baf` after a Windows
timeout covered 1,408 words per draw. The 5,632 total matched Linux.
Windows used 234 float checks. Individual draws also recovered
`149e9a1203ecddb3` and `402c7ef8b5ef309a` with 256 and 5,632
written words and 8 and 254 float checks respectively. Fire prepass
`f25a2e5ccf1ee4ec` initially showed 17,293 changed words on
Windows and 17,402 on Linux. The nonzero clear test below explains
the difference. Two further split runs recovered
`22ab45c14da04149` and `3de37aa55653be79` with 256 and 2,134 words
and 5 and 104 float checks.

For alpha transmission `425935223ba80186`, both devices compared
824 words over five inputs. Linux matched exactly. On Windows the
card needed 12 float checks with no exclusions or repeat variation.
Components 1 and 3 each rose four times and never fell. Component
0 rose twice and fell twice. Keep this conditional for bias review.

Skinned trail `d4c225f83af3a2b8` differed at 94 words on Windows
input 1, starting at words 10 and 11 of the mesh capture. Linux
needed float tolerance and compared 6,967 words over four inputs.

Across 64 Windows captures, splitting just the two input coordinate
multiply-adds at 0x1fc and 0x20c reproduced all 29,372 live words of
export 33. The fused reference missed 3,610 words in the first 32
captures and 3,014 in the next 32. Splitting the third coordinate
as well produced the same results. The verifier uses the smaller set
and requires all four components to match at unchanged offsets.
The complete draws gave four exact and 60 conditional results.
Inputs 1–4 on Windows matched the Linux written count, with 94
words needing this replay, 6,909 exclusions and no dropped inputs
or repeat variation. This changes the classification to conditional
and leaves the emitted shader unchanged.

On Windows inputs 1–64, splitting the three coordinate multiply-adds
at `0x218`, `0x220` and `0x230` reproduced the last two components
of the projected vector in `e88c2d331b2376e1`. Of 26,240 live words,
462 in the first component and 552 in the second still differed.
For `a3f4ebd9b4493142` the corresponding sites were `0x21c`,
`0x238` and `0x248`. Of 31,744 words, 778 and 1,266 still differed
in those same components. Neither replay qualifies as a match.
Widening the three sites in the first shader moved the input 4
difference to position word 4. Leave those three sites alone.

On native Windows, refining only the two reciprocal scales allowed
one fixed split of the three input multiply-adds to reproduce the
entire projected vector on all 64 inputs per shader. The verifier
requires the original export mapping, unchanged write offsets and
an exact match for every live component on every host repeat when
using this rule. A separate diagnostic also checked the vector when
the ordinary rules had already accepted the draw.

| Shader | Reciprocal offsets | Projected words checked | Words needing the replay on inputs 1–4 |
| --- | --- | ---: | ---: |
| `e88c2d331b2376e1` | 0x558, 0x56c | 26,240 | 130 |
| `a3f4ebd9b4493142` | 0x608, 0x61c | 31,744 | 194 |
| `edba2c5eef751fb0` | 0x608, 0x61c | 31,744 | 194 |
| `fe14a1f16ccff2d8` | 0x7b4, 0x7d0 | 28,288 | 260 |

These four are now conditional. Across inputs 1–4 the Windows card
matched the Linux written counts for all 64,218 words, with no drops
or repeat variation. Linux emitted byte-identical DXIL before and
after the change. Feedback bias remains unmeasured.

A first Windows timing for `e88c2d331b2376e1` used inputs 1, 4, 5
and 8. GPU timestamps covered eight mesh dispatches with UAV barriers.
The test alternated order, discarding the first two pairs per input.
The correction was faster in 29 of 48 pairs. The median paired time
change was −1.93%, but separate medians were 10.895 and 10.903 µs
per dispatch before and after. This run does not establish a speedup.

The same Windows timing protocol showed a cost for the other three
mirror corrections. Each median below uses 48 paired measurements.
All four input-specific medians were slower for each shader.

| Shader | Median paired increase | Faster pairs |
| --- | ---: | ---: |
| `a3f4ebd9b4493142` | 5.44% | 8 |
| `edba2c5eef751fb0` | 6.16% | 3 |
| `fe14a1f16ccff2d8` | 2.74% | 5 |

A direct Windows comparison replaced the double precision step with
two float multiply-adds at the same reciprocal sites. On inputs 1–64,
all 118,016 live projection words still matched the fixed replay.
Every whole-draw verdict stayed unchanged. The four standard reports,
including WARP, stayed byte-identical.

The timing used the same alternating protocol, adding inputs 12, 16,
21 and 29 for 96 measured pairs per shader. Median paired time rose
5.60% for `e88c2d331b2376e1`, 0.35% for `a3f4ebd9b4493142` and
0.86% for `edba2c5eef751fb0`. These keep double precision.

For `fe14a1f16ccff2d8`, median paired time fell 1.89%, 2.33% and
2.11% in three runs. Float won 223 of 288 pairs. Relative to the
original uncorrected shader, a separate 48-pair run still measured
a 0.54% increase. These timings cover mesh dispatches only.

Only this shader now uses the float correction by default on native
Windows. Its DXIL matched the timed build. The other three Windows
binaries and all four Wine binaries matched the previous version.

The three wider layouts remain unresolved. Both 80-word variants
failed on the same 23 of 64 inputs before correction. In a separate
trial for `d0515370a5eb2123`, the projected vector matched all 28,288
words, but other channels still differed on 15 inputs. Testing only
the first four inputs would have missed this. Leave this trial out.

Two alpha-clip draws remain pending despite passing local comparisons.
Windows covered 1,848 words against 1,826 on Linux for `15b9dc542b29e9ac`.
For `1ed5df52f4427ef8`, four individual Windows runs after a timeout
covered 1,936 against 1,958 on Linux. The opposite gaps of 22 words
belong to different shaders and cannot offset one another.

A third case, `093182866a16d2e5`, covered 1,890 words on Windows
and 1,872 on Linux. For each shader and input 1–4, BLAKE3 of the
concatenated initial buffer contents matched between the Windows
trace and the Linux input generator. The Windows interpreter used
the card sampler and reproduced all three Windows totals. The
interpreter without that sampler stopped at image sampling.
Repeating with the Linux card sampler reproduced the Linux totals.
The 12 input hashes matched the Windows hashes. Only three draws
had different changed-word counts. On Linux these were 720 words
on input 3 of `093182866a16d2e5`, 484 on input 4 of
`15b9dc542b29e9ac` and 572 on input 3 of `1ed5df52f4427ef8`.
Matching initial bytes alone does not establish equivalent coverage.

| Alpha-clip program | Windows words changed on inputs 1, 2, 3, 4 |
| --- | --- |
| `093182866a16d2e5` | 0, 1,152, 738, 0 |
| `15b9dc542b29e9ac` | 0, 814, 528, 506 |
| `1ed5df52f4427ef8` | 946, 264, 550, 176 |

**Point sampling near a texel boundary**

Replaying each card's captured sampler responses offline reproduced
its written words on all 12 draws. For each gap, replacing just one
component of one response with the other card's value reproduced the
other card's set of written words. The reverse substitution restored
the original set. Word indices and lanes below start at zero.

| Program and input | Lane and channel | Coordinate in texels | Windows bits | Linux bits | Words added or removed |
| --- | --- | ---: | --- | --- | --- |
| `093182866a16d2e5` 3 | 43 A | y 8.999526024 | `3f4fe000` | `3e86c000` | 234–251 |
| `15b9dc542b29e9ac` 4 | 36 A | y 5.998420715 | `3f7de000` | `3e4ac000` | 1100–1121 |
| `1ed5df52f4427ef8` 3 | 29 B | x 3.998707771 | `3f3080b1` | `3ebba2bc` | 352–373 |

With zero gradients, both cards returned the Windows value at offsets
of −1 through −4 steps and the Linux value at +1 through +4 steps.
Each step was 1/512 of a texel along the indicated axis. Only the
unshifted coordinate differed in each sweep. The extra queries left
all 12 original draws unchanged on each device.

Keep these three pending. The local reference uses the same sampler
as the shader. This explains the local passes but leaves the console's
texel selection unknown. A float tolerance cannot resolve whether a
record should exist.

A fourth alpha clip, `666a8488d747ce1c`, also remains pending.
The four initial buffer hashes matched across devices. Both covered
144, 624 and 888 words on inputs 1–3. On input 4 Windows kept
pixel 57, writing 960 words against 936 on Linux. The 24-word
record spans words 1368–1391. In sampler replay, swapping just
lane 63 alpha in response 15 reversed the coverage decision in
both directions. The X coordinate was 23.9988086224 texels, with
zero gradients. Windows returned `3f370000` and Linux `3d128000`.
The cards agreed at all eight nonzero X offsets from −4 to +4
steps of 1/512 texel. Both returned the Windows value at negative
offsets and the Linux value at positive offsets.

Two additional pixel comparisons had matching drop counts on both
devices. Fire `33babb577a893ce0` matched all 200 compared words
with five inputs retained and three dropped. Deferred material
`3c5684fffb101edf` needed float checks over 3,456 words with three
inputs retained and one dropped. Neither result covers dropped inputs.

Fifteen more weathering shaders matched the Linux replay's input,
write and exclusion counts after earlier runs had different totals.

| Reason the selected Windows path remained unresolved | Keys |
| --- | ---: |
| No comparable output from the translation | 175 |
| Ray tracing scene coverage below threshold | 15 |
| Fusion choice still needs an exact replay | 6 |
| Different output words, including two ray tracing paths | 118 |
| WARP timeout or abnormal termination | 45 |
| Skipped or interpreter loop limit | 29 |
| Other execution failures or unstable host results | 35 |

Windows AMD reported device removal (`0x887A0006`) on input 2 of
diffraction and wetness shader `ecdb5b426197607e`. WARP completed
four inputs with 1,280 words and one half conversion toward zero.
The hardware queue stopped. Keep the shader unresolved.

Running one input per Windows process recovered coverage for tiled
hair shadow `b4b0427232707598`. Only input 12 of 12 wrote comparable
output on either device. All 1,280 words matched exactly. The largest
reported Windows process peak was 356 MB. With the same approach,
top-down normals `b335d5633b1ed53f` matched on 512 words across
four inputs. Windows needed 24 float checks and Linux needed 27.
Both totals matched the corresponding Linux batch runs.

Water surface resolve `87e1b24c2ba5f304` also matched exactly
in separate runs. Inputs 1–4 covered 192, 384, 288 and 384 words
respectively on each platform, reproducing the Linux batch total
of 1,248. Windows process peaks ranged from 190 to 214 MB.

Tiled cascade shadow `ce79e9eba7ae0348` produced comparable output
on two of 12 inputs. Input 8 matched all 864 words exactly. Input 12
wrote 1,280 words and required 108 float checks on both cards. The
separate runs reproduced the Linux batch counts with a Windows peak
of 370 MB. Deferred material `6a95a0ddf9ce7d21` also matched with
float checks on 3,456 words over three retained inputs and one drop.

Five inputs for mirror reflection `0947aeb3f5919463` covered 288
words on each platform. The larger run moved the Linux verdict from
exact to conditional. Both devices required two float checks. Two
fire variants, `d3218e1fab9a8401` and `8d01f757c456b5fe`, covered
440 words each with one float check each. Both retained two inputs
and dropped five, leaving limited coverage.

Screen-space shadow `eb9a057a81d18c42` matched seven words
exactly on input 5. The other 11 inputs had no comparable writes
on either device. This is limited coverage of the translation.
Windows peaked at 257 MB. Mirror `12543275030e924f` moved from
exact to conditional on Linux in an expanded five-input run.
Both cards covered 424 words with no drops.

Tiled hair resolve `54bcc8478432ba15` produced matching individual
AMD reports on all 12 inputs. Inputs 5 and 6 accounted for all 267
written words and 12 float checks. Input 6 had 11 exclusions on both
devices. Windows peaked at 231 MB. WARP lacks the required wave size.
Point light `55e52a40b5d79b20` covered 20 words over 16 inputs on
both devices, with six float checks and no drops or exclusions.

Breakable glass transmission `5b70f0702d0810d4` covered 5,512 words
over 17 inputs on each device. Each needed 28 float checks, with no
exclusions, drops or repeat variation. Component 1 increased in all four
of its differing samples on each card (total +0.00195). Keep this
conditional pending a larger sample and review of downstream use.

Alpha transmission `cf6b45f244a943ba` had 1,240 written words across
17 inputs per card. The single Windows job hit the WARP memory limit.
Running the first five together and the remaining twelve individually
completed under the same cap. Nine of the individual inputs had no
writes to check. Windows needed 18 float checks and Linux six. In the
first five, all four differences on each of components 1 and 3 were
positive on Windows. Keep this conditional. Extending particle shadow
`6209ff2b1ea89ef7` from four to twelve Windows inputs recovered 70
words and five float checks, matching the Linux counts.

On Windows, breakable glass transmission `033ad459d9f03fa7`
returned `3f3dad71` at stream words 260–263 on input 2. The
reference returned `3f3dad72`. WARP and Linux matched the reference
exactly on 728 words over five inputs. The one-step difference
remains unresolved.

The four words are the second color target. A replay tested all
32 splits of the multiply-adds at byte offsets 844, 904, 908, 912
and 1,504 with the standard reciprocal and both near-midpoint
directions. All 96 returned `3f3dad72` for word 260. Moving only
the reciprocal at byte 3,076 by one float step in either direction
also left that word unchanged.

On 12 inputs per translation, both shallow water sweeps matched
1,024 words each. Hair LOD blending matched 35 and the cull mask
matched 27. Hair node shader `b2b782b5d732607d` matched 172 words
with 19 half conversions toward zero and one float check.
The two underwater masks matched multisets on 518 and 1,030
changed words. Windows reordered 256 and 640 append slots.
The second shader varied on 60 words between Windows dispatches,
all accounted for by append order. Keep both conditional.

Hair pre-skinning `65732e201b1230d2` initially differed on ten
words across inputs 6, 9 and 11. The full-size Windows replays
reproduced all three counts. Entry 36 in table 0 contains six
quantized coordinates and two halves per record. Treating the
words as floats can hide a coordinate change. For example,
`28763972` and `288a3972` pass the float tolerance.

The verifier now requires a complete match with the reference
or the pure RTZ buffer. Linux matched the RTZ replay on all 12
inputs, with 99 changed words among 536 writes. Windows differed
from the original reference on 52, 21 and 35 words on those three
inputs. Against pure RTZ, four, three and eight words still differed.
The two Windows captures of each buffer agreed. On input 6, word
58 changed from `ff000033` to `ff020033`. Keep this unresolved.

Static sphere and cylinder particle emitters matched with 234 and
313 Windows float checks on 754 and 1,523 words. The model and box
emitters remain unresolved. The box differed on 502 words on input
8. The model differed on 1,920 words on input 11. On a separate
capture of that input the two Windows runs agreed. The ordinary
group order missed 580 words and the reverse order missed 1,920.
The 580 differences fell in the first 13 words of 24-word records.
At offset 5, Windows exceeded the reference 39 times and fell below
it twice. The allocation counter matched. This single input cannot
establish whether the imbalance persists across runs.

Tree culling `7c9a6a83826cdfac` failed to allocate memory in a
batch. Alone it used 407 MiB peak and matched 18 writes across eight
inputs. For shallow water `25328ea424d08c00`, both systems reported
13 changed words across 12 inputs, two exclusions and three append
slots in a different order. The multisets matched.

For 16 compute shaders, limiting read-only tables on ordinary
inputs 1–12 reduced cumulative input buffer sizes from 6,891,848,755
to 161,693,539 bytes. This sums 192 inputs. Instruction counts,
read addresses and values, changed outputs and race sets matched.
On Linux AMD, 14 GPU reports matched byte for byte. The two
underwater masks retained equal multisets on the initial runs and
eight more alternating comparisons. Append order varied even with
the original sizes. Keep both conditional.

The Windows queue now includes five-input pixel runs for 174
programs whose full and reduced Linux buffer layouts produced
identical reports. Breakable glass `81d2cca0e8c7e02c` matched on
888 words with 48 Windows float checks, no exclusions and no drops.
The Windows job peaked at 181 MiB.

Two SLOD instance culling shaders, `038bdace6570bb21` and
`508bd37c5156bbe2`, each matched 11 written words on five inputs
on both devices. Each dropped three inputs and excluded one word.

Sixteen more writable instance culling variants covered 18 words
apiece on eight inputs each with no drops or exclusions. Three
[V-buffer replacements](shader-archive-verification.md#v-buffer-material-and-ray-bins-on-linux-amd)
also cleared the Windows scene threshold. Their 278 inputs needed
float checks, exclusions and, on two shaders, append ordering.

For `add70fd93084e5f0`, Windows reported 98 differences on input 2.
Splitting multiply-adds in the final transform alone still missed at
least 708 of 5,559 live words across 256 patterns on inputs 1–16.
Splitting 27 earlier skinning operations in nine XYZ groups from
`0x95c` through `0xa64` explained all 2,259 original differences
across inputs 1–64. The fixed replay matched all 21,297 live words
of export 36 at offsets 28–30 in 68-word records. Repeat Windows
captures matched byte for byte. The verifier requires agreement
across the entire live vector.

On the four standard inputs both platforms covered 21,956 writes
with 36,136 exclusions, no drops and stable host results. Windows
needed 1,557 unfused checks including 98 from the mixed replay,
2,234 RTZ checks and 1,294 float checks. Linux needed 2,038 RTZ
and 1,188 float checks. This is conditional agreement. The captures
do not test error accumulation across frames.

Mesh alpha prepass `cb73bf9ff58ca438` differed at 98 words on
Windows input 3. The first eight reported words were at offset 53
of successive 60-word records. Each changed from `ca67c7fb` to
`ca67c7fc`. Linux reported 3,626 half conversions toward zero
across 24,998 writes. The Windows replay is now conditional.

Splitting the three input coordinate multiply-adds at `0x2a0`,
`0x2a8` and `0x2b0` reproduced every live component of export 40.
Of 20 patterns, this was the only one to match all 30,592 values
across inputs 1–64. The next closest missed 196. Windows hardware
readbacks repeated exactly. On inputs 1–16 the original reference
differed on 2,150 of 9,088 values. Inputs 17–64 independently added
3,314 differences across 21,504 values. The fixed pattern explained
all of them. Commit `19f7418c` checks the entire vector and requires
unchanged export offsets. On four standard inputs the comparison
used this rule for 98 words and excluded 28,472. The test isolates
rounding choice and leaves feedback bias unmeasured.

Both Windows subsurface dilations matched the 572 and 2,112 written
words in eight inputs each. Scalar decal reduction `1f1fbd86759b3da2`
exhausted the WARP job budget in one batch. Separate draws had no
comparable writes on inputs 1–4 and matched 5, 5, 4 and 4 words on
inputs 33554433–33554436. All three matched the Linux written counts.

Both Windows decal resolves, `c4183d3cbee28e8e` and `e4a9f58e3acfcf7b`,
completed under a 512 MiB job limit. Each wrote 2,048 words across
eight inputs and needed 128 split multiply-add results and 256 float
checks. Neither excluded words, dropped inputs or varied across host
runs. The tiled shadow replacement `191ecaed66eea3b1` terminated on
WARP with `0xc0000005` before hardware comparison. The translation
matched 1,120 words over 12 inputs on both systems. The replacement also
matched in 12 isolated Windows AMD dispatch tests using the same
DXIL and inputs as Linux. Input 8 accounted for all 1,120 words.
The remaining inputs changed none. The largest Windows job used
389 MiB. The earlier WARP failure remains specific to that run.

The optimized underwater masks matched the Windows reference multisets
on 12 inputs per shader. Both still vary in append order. The ordinary
and bounds-check variants had 711 and 478 changed words and 368 and
124 differing append slots respectively. Neither dropped inputs,
excluded words or reported noisy words.

Of 35 additional Windows mesh translations, 21 matched with separate
multiply and add among the comparison rules. Written counts agreed
with Linux across 234,473 words. Windows recorded 31,067 split results,
30,581 RTZ results, 4,551 float checks and 637,824 exclusions, with
no drops or host variation. Fourteen more had differing output words.

A further 31 Windows mesh translations matched conditionally across
390,558 written words. The replays needed 52,820 split results,
64,469 RTZ results and 8,317 float checks, with 914,591 exclusions,
no drops and no host variation. Two others differed. The first
mismatches were at word 47 on input 3 for `f93d9cdd3e41f202` and
word 38 on input 1 for `a6f71be5fde79621`.

Eight glint material draws on Windows matched the Linux written count
of 1,280 words per shader across four inputs. Six needed float checks
and two needed RTZ. None dropped inputs or excluded words.

Mirror materials `3f415ad9cce40c25` and `c6863ec1c49b24cd` wrote no comparable
words on Windows. Both AMD systems matched 128 words per shader in
two completed draws with three drops. Linux remains conditional
because an earlier comparison covered more inputs.

Five Windows compute shaders with no previous comparable writes
matched Linux across 12 inputs each. Two underwater mask combines
wrote 110 words each, the entity mask blur wrote 16 with 12 exclusions
and two patch error passes wrote 35 each. Three more mesh shaders
matched conditionally across 28,150 words. Another three glint shaders
wrote 1,280 words each, two requiring RTZ and one float checks.

Skin transmission `a7c30bf7f488224c` and `aaf9579b9127795a` each
differed on six words on input 2. Splitting XYZ at the same nine
groups of four multiply-adds, keeping W fused, reproduced all 17,838
live XYZ values per shader on 64 Windows captures. The original
reference differed on 3,687 of these per shader. The four standard
inputs wrote 8,558 words and excluded 43,832 per shader. Keep
`c05168dbecd7a037` open. A similar replay missed 457 values across
12 fresh draws, and its input 45 faulted in the reference.

Seven more Windows mirrors recovered coverage. Two matched 128 words
each exactly. Five needed two float checks apiece in 464 words each
where Linux matched exactly. Five compute shaders recovered another
397 exact words. WaterSim particle generator `1ca2cb0b96ae8daf`
initially differed on eight integer seeds on input 33554433. The
[Windows correction](#watersim-coordinate-correction-on-windows-amd)
recovered the missing coverage.
The larger replay of `26815466213f68f9` hung on WARP and provided
no new coverage.

Six more Windows mesh translations required split arithmetic across
43,706 written words. Skin spatter `de4b86f1b8c1ad17` differed starting
at word 45 on input 2. Three glint shaders required float checks across
3,840 words. Glint `88e20064789770e2` reported device removal on
input 2 and remains unresolved.

Two further Linux verifier experiments limited the sizes of selected
read-only structured buffers. The byte totals sum all generated input
buffers across the draws. They measure neither peak RAM nor shader time.

| Programs | Draws | Original bytes | Reduced bytes | Matching interpreter signatures | Unchanged drops |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 264 | 1,152 | 62,589,169,666 | 3,165,993,126 | 1,053 | 99 |
| 132 | 676 | 52,659,091,930 | 3,366,332,126 | 558 | 118 |

The signatures include read addresses and bytes, changed buffers and
race sets. Reduced-buffer GPU runs covered all 396 programs. One decal,
`9c4c292ae0e257c9`, had no comparable output on four inputs. Its earlier
12-input run compared 216 words. Keep the existing archive results while
the full-buffer GPU comparisons on the same inputs are pending.

A reduced-buffer verifier trial for 74 material programs reached
`DXGI_ERROR_DEVICE_HUNG` (0x887A0006) on Windows input 2 of glint
`187f053719d2206e`. WARP finished this input. The Windows batch
stopped and none of its six results enter the totals. Do not count
this shader as verified. The Linux trial reproduced the original
interpreter read sets, sampled bytes, output signatures and drops
across all 296 draws. The full-buffer Linux GPU rerun produced
a byte-identical results file for the same inputs, with one exact,
51 float-tolerance and 22 RTZ verdicts. Its GPU verdicts matched the older Linux
classes, with three different rounding counts. Those checks cannot
isolate the cause of the Windows hang.

Windows WARP also failed on input 2 of `8660e9822ebe4b62` and
`b4c469a7a0aa1117`. These two puddle shaders share an input buffer
hash on that draw. The second failure was an individual input
diagnostic. Only the first failure is in the inventory.

Another ten Windows mirrors compared 4,976 words in total. Two matched
exactly and eight required float checks, including three that previously
had no comparable output. Three vehicle materials needed float checks
across 16,896 words. Nine meshes needed split arithmetic across 132,838
words. Spatter prepass `de2568a8e34c2389` differed on 130 words on
input 1, starting at mesh word 54.

Three more mirror materials required float checks across 2,048 words
and a deferred textured shader across 1,494 words. Two meshes needed
split arithmetic across 39,856 words. An earlier mirror mesh result
for `a314184b83c6debc` covered 328 words on one input with four drops
and 16,804 excluded words. Both devices required 60 RTZ results and
Windows needed 48 split results. Skin spatter `fa9ebfbde3a01664`
differed on 122 words starting at word 37 on input 3.

Six further mirrors recovered Windows coverage across 1,648 written
words. Two ran out of memory on WARP in a batch. Separate jobs under
the same 512 MiB limit compared 16 words for `109fe1c46d634912` and
512 for `1b04634e8aad6fcd`. On `99be2244e39d20c1`, both fresh tests
covered only 24 words. Retain the earlier 384-word Linux result.

Ten more pixel shaders matched across 2,256 words. Twenty meshes
needed split arithmetic across 159,095 words. Eight other meshes differed.
Five TrailmapDeformData variants first differed by four words on input
2. One of these, `a958ba780efc914b`, differed by 196 words on input 3.

Four Windows replacements matched the Linux written counts exactly.
Density readback and ray tile sorting wrote 255 and 445 words. Visible
meshlet counting wrote four words across 12 inputs. The vectorized
decal reduction wrote 19 words, with ten completed inputs and two drops.
These last two runs each added four inputs to the Linux count.

Eighteen Windows meshes required split multiply-adds across 191,304
written words. One more needed float checks on 24,084 words. Five
had different outputs. Another 18 pixel shaders matched across 3,976
words, seven exactly. On input 2 of `c78c6b13a2948d6a`, WARP reported
a suspended device. This path remains unresolved.

Eight TrailmapDeformData shaders reproduced all four components of
export 33 by splitting the multiply-adds at bytes 0x234 and 0x23c.
Across 32 Windows captures per shader, the fused reference differed
on 4,138 of 12,672 live values per shader. The split replay matched
all of them. The ordinary four inputs per shader wrote 1,692 words
and excluded 11,688. Each needed 672 split results, including 200
from the targeted replay, and 294 float checks.

Another 34 meshes needed split results across 330,892 written words.
Ten more differed. Three mirror materials needed twelve float checks
in 384 words on each device, distributed differently by material.

Six more Windows replacements matched the Linux written counts.
Final gather matched 1,328 words exactly. Five required float checks.
Among those, the regular water volume and portal variants varied on
24 and four words respectively. All variable words were in reference
race sets. The verifier counted another 15 and two exclusions outside
those words. The submerged variant had no variation or exclusions.
Sprite atlas `2561af9577c47289` failed on the first input under the
512 MiB memory cap and remains unresolved.

Of the next 42 Windows meshes, 36 needed separate multiply and
add across 393,350 written words, two needed RTZ across 13,513
words and three needed float checks across 31,273 words. One mesh
still differed. Four textured pixel shaders matched across 2,216
words, one exactly and three with float checks.

Directional visibility replacement `413a52a2e694f25c` matched 16 words
exactly on four Windows inputs. Linux needed float checks across 64
inputs, so the combined result remains conditional. Six more Windows
pixel shaders needed float checks across 6,320 words. Another 42 meshes
included 32 split results, two float results, one RTZ result and seven
differences. For `a80cceb79dc38da2` and `c881e543ae1cb529`, both GPUs
wrote 1,264 words per shader. Linux reported 1,262 reference changes.
Each device excluded 32,291 words and dropped two of four inputs.
Windows needed 99 split results per shader alongside 132 float checks.

In the next 39 Windows mesh results, 29 needed split arithmetic
across 241,501 words. Eight needed RTZ across 197,009 words. Two
differed. Six pixel shaders needed float checks across 3,584 words.

A further 25 meshes matched conditionally on Windows. Twenty needed
split arithmetic across 94,857 words and five needed RTZ across 38,914.
Seven pixel shaders matched across 7,424 words. One was exact on
Windows but needed float checks on Linux. The other six needed float
checks or split arithmetic on Windows.

Five skinned Trailmap shaders reproduced export 33 by splitting
multiply-adds at bytes 0x238 and 0x240. The original reference differed
on 21,886 of 71,040 live values across 160 Windows captures. The split
replay matched all four components throughout. The ordinary four
inputs wrote 38,754 words in total, matching a fresh Linux replay.
Four Linux shaders previously covered only 4,444 words each. Retain
the earlier conditional assessments. Keep `d7bd2e8f77aa6b16` and
`eddd15e99916cd38` open. The same replay missed 4,838 of 14,208
values per shader on their 32 captures.

Another 24 Windows pixel translations needed float checks across
90,976 words. Twenty meshes needed split arithmetic across 95,194
words and four needed RTZ across 350 words.

Six previously skipped Windows translations now have coverage. The
cascade mesh matched 3,067 words exactly on two completed draws with
two drops. The wind and fire mesh needed split arithmetic across 9,057
words. Four dynamic model emitters needed float checks across 488
words each on 12 inputs. Linux matched those inputs exactly.

Of another 23 Windows meshes, 12 needed split arithmetic, nine needed
RTZ and two differed. Another 24 pixel shaders matched conditionally,
23 with float checks and one with separate multiply and add.

Five further Windows skips now have comparison results. Sun tan
update and triangle emission counts matched exactly on 832 and
eight words. Two corona vertex shaders needed split results across
5,256 words. Dynamic model edge emission needed float checks in
486 words. Another 13 mesh and 22 pixel translations matched,
one exactly and 34 conditionally.

Another 20 mesh and 14 pixel translations matched conditionally on
Windows. Five more previously skipped translations produced output,
two exact across 2,307 words and three conditional across 819 words.

Five additional Windows mesh captures need investigation on seed 4.
Mirror transform `d2d264d5dbb88938` returned `4a8ba225` in place of
`4a8ba224` at words 54 and 7,734. Four transforms (`bad29c92addfa881`,
`f38ea7b5f7a4146d`, `fd0f25c12e8e6af5` and `c1afa2e93b81bb1b`) differed
on 116 words apiece. Word 53 changed from `c6556c71` to `c6556c74` in
all four. Keep these open even though the float distances are small.

Another transform, `e93af2a1cb24976d`, differed on 51 words on seed 1.
Word 52 changed from `4a53faac` to `4a53faaa`. An additional 11 mesh and
12 pixel shaders matched conditionally. The previously skipped corona
vertex shader `d52c2286c6b43156` needed 704 split multiply-add results
across 2,516 written words.

The mirror transform `a2f4c380998f6582` differed on 162 words on
seed 2, including `48979863` in place of `48979862` at word 76.
Another 20 new Windows results matched. Two were exact on Windows
and conditional on Linux. The other 18 were conditional on both.

Of 27 more Windows mesh tests, five differed. Two transforms,
`ba7904b0503f7c06` and `bf06a0c480212c47`, both changed word 58
from `4a41c8a2` to `4a41c8a1` in the first input. The other three
first differed at word 41 (`aa017fca6b1feb21`), 46
(`ddb540d68d5213bf`) and 43 (`f25e1f463aaa8d25`). Three breakable
glass tests needed split multiply-adds on Windows and signed zero
on Linux. Replaying the reference separately confirmed their written
counts of 10,953, 11,092 and 11,203 words, with 29,540 excluded each.
Of 19 more pixel tests, three were exact and 16 conditional on Windows.

Another 20 mesh and 14 pixel translations matched conditionally
across devices. Four pixel translations were exact on Windows.
Glass crack edge `dd88d15642d97e23` differed in zero signs at 32
words on Windows and 64 on Linux. The four inputs wrote 10,494
words and excluded 29,540. This remains conditional.

Of 43 more Windows pixel translations and 24 mesh translations,
two matched exactly and 64 conditionally. On composite shader
`00df3177d86d2f14`, one of 1,024 words lay strictly between the
fused and split references. Linux matched the split replay. Windows
also needed 19 float checks and one split result. All four inputs
ran with no drops, exclusions or repeat variation. Keep the Windows
result unresolved until an exact replay explains that word.

Another 82 Windows pixel results matched, 46 exactly and 36
conditionally. Of 28 mesh tests, 22 matched conditionally. The
directed triangle on input 536870913 exposed one differing word
apiece on `a9dd1f73ef4babbe`, `a449e8c47a442875`, `b9bb40b4bea988e6`
and `bc7fd4d29d5de09a`. On input 2, `ff66bde327f61b79` differed
on 154 words and `fcf68b45460eb391` on 162. All six remain open.

A further 53 pixel and 16 mesh translations yielded 27 exact and
38 conditional Windows matches. Four skin transforms differed.
On input 1, `c8805524481c27a1` and `be1df1a15748df8f` differed on
98 words apiece, starting at words 37 and 75. On input 2,
`af0f703a90a1278b` and `c858c22e9b9ef267` changed word 53 from
`c741cfc1` to `c741cfc2` and differed on 115 words apiece.

Of the next 42 pixel and 17 mesh comparisons, 16 matched exactly
on both devices and 42 needed at least one conditional rule. Windows
skin transform `b96ce7d1e01afdc3` differed on 108 words on input 1.
The first mismatch was word 52, with `4c42991e` on the console
and `4c42991d` on the host.

Another 59 pixel and 36 mesh comparisons yielded 21 exact matches
on both devices and 68 conditional matches. Two cascade shadow draws
exhausted a shared 256 MiB Windows budget. Replaying each program
alone matched all 1,280 written words per program on both devices.
Windows peak job memory was 196 MiB and 176 MiB.

Six mesh programs differed on Windows. In particular, words 40–42
in `d7b729bd3b94ac74` changed sign on input 1, including a change
from 0.991 to −0.992. Keep this separate from small rounding errors.
Two other mirror programs differed on 108 words each, a skin
transform on 130, a fire prepass on two and terrain on 768.

The next 32 pixel and 21 mesh comparisons added 12 exact and 35
conditional matches. On Windows, five terrain programs differed
on 256 to 768 words apiece. Trail deformation `fad1623ab872d243`
differed on 162 words on input 4, starting at word 9.

Of 49 more pixel and 42 mesh comparisons, 28 matched exactly on
both devices and 60 needed conditional rules. Windows transforms
`b73a97b7dd6f6723`, `f06192f9a191b78f` and `efc42f899249f886`
differed on 34, 34 and 330 words respectively.

The exact matches include both EarlyComposite heat haze downsample
programs. On input 1 each had 42 mismatches on Windows. The first
output was one quarter of the reference, `bdd03eb8` versus `bed03eb8`.
Both programs exchange pixel pairs horizontally, then vertically,
before the top-left pixel writes the average. Using the regular
downsample's explicit quad reads on native D3D restored all 1,696
words in `1965252b040ab7a1` and 2,208 in `6866a329e6c04b06` on
inputs 1–4. Neither dropped inputs or excluded words. Both matched
the prior Linux counts and verdicts. Extending each to 16 inputs
on both AMD devices produced exact matches on 6,880 and 8,928 words.

Another 11 pixel and 14 mesh programs yielded four exact matches
and 21 conditional matches. The first two Windows mirror decal draws
in this group needed float tolerance across 12,288 written words.
On Linux AMD, bounding read-only tables for 157 mirror decal programs
reduced aggregate inputs from 40.35 GB to 11.71 GB. All 628 reference
signatures matched. All 157 retained their prior verdicts and written
counts, with 146 using float tolerance and 11 using split multiply-adds.
Table 56 retained its full size for reads reaching byte 14,901,344.

The next 33 pixel and 25 mesh comparisons added 12 exact and 44
conditional matches. Windows programs `edfc1f1a0e22819e` and
`b3df887001d925d3` differed. Four earlier mirror discrepancies
now match conditionally across both platforms.

Of 28 further pixel and nine mesh programs, ten matched exactly on
both devices and 22 needed conditional rules. Replaying the fifth
input of `c3ce24a549af7373` on Linux brought both counts to 896 words.
Two Windows skin transforms differed on 460 words each, and three
more mirror skin transforms on 374 words each. The next 21 pixel
and 11 mesh comparisons yielded four exact and 24 conditional
matches. The same two discrepancies recurred on four programs.
On input 2, `d4f89b80c2844c17` and `e905e18c23b5adab` differed on
460 words apiece, `eaf415e139719207` and `fb744e6bf8eca8bf` on 374.

A further 32 pixel and five mesh comparisons yielded 25 exact and
11 conditional matches. Of these, 23 mirror materials matched all
20,608 words on five inputs apiece on both devices after repeating
the earlier four-input Linux checks. The remaining skin transform,
`e9f7b32981aea1d0`, differed on 460 words on input 2.

Another 14 pixel and 11 mesh comparisons added three exact and
20 conditional matches. Two skin transforms, `ef47f0cca2113003`
and `f5ca467e5a9d4451`, differed on 460 words on input 2.
Repeating `c4c920f5e1b3aed6` on Linux matched the Windows counts
of 888 changed words and 32 exclusions, replacing an earlier
908-word comparison.

Alpha clip `093182866a16d2e5` remains pending. The references
changed 1,890 words on Windows and 1,872 on Linux. Replaying the
Windows sampler answers on Linux reproduced the Windows input and
output hashes on all four draws, with 0, 64, 41 and 0 pixels kept.
This controls for the interpreter but does not identify the console's
sampler result.

Another 19 pixel and 12 mesh translations added five exact and
23 conditional matches. Skin transforms `a8facb6b725ef5f8` and
`f201a8f609bbb4f2` differed on 460 words on input 2 starting at
word 56. Variant `a60a97cbefaf5c68` differed on 116 words on
input 3 starting at word 52.

Another 25 pixel and 21 mesh comparisons added six exact and
31 conditional matches. Seven mesh shaders differed. On input 3
of wet underwater skin `635fb84587970774`, word 17 in table 1
entry 14 was 1 on Windows AMD and 143/255 in the reference.
WARP suspended on `adec182c2064b624` when a two-program batch
reached its 512 MiB limit. Keep this separate from output differences.

Another 20 pixel and nine mesh translations added seven exact and
19 conditional matches. Three meshes differed, `a3d5eb13537449a9`,
`e9eab82bf5f14e7e` and `adc5c689b0552cc2`.

Six more mirror skin shaders differed on 374 words each on Windows
input 2. The first mismatches were at words 54, 58 or 74. Correcting
the final reciprocals alone failed. Refining all roots and leaving
the multiply-adds at native precision still needed 4,011 split results
per layout on two representative shaders. Widening the multiply-adds
as well matched 110,121 changed words across all six on four inputs.
There were 279,043 exclusions, no drops, no float checks and no host
variation. Linux retains its conditional 16-input results.

The product of two finite float32 values is exact in float64. On
native D3D the widened skin operations now use one double Fma before
converting the sum to float32. The validator accepted all 11 affected
shaders. Replaying the four previous mirrors and the tree velocity
shader preserved their results, including 260 float checks on
`d7b729bd3b94ac74`. The WARP process hit 512 MiB when batching
four mirrors. The individual comparisons used complete buffers.

Median Windows GPU times in microseconds for eight mesh dispatches
with UAV barriers follow. Each corrected version ran against the
original in a separate series of 48 alternating pairs after warmup
on inputs 1, 4, 5 and 8. These are isolated batches.

| Mirror shader | Original in first series | Double multiply and add | Original in second series | Double Fma |
| --- | ---: | ---: | ---: | ---: |
| `b3df887001d925d3` | 159.74 | 513.36 | 157.02 | 454.22 |
| `d6fd58f70eb75962` | 154.78 | 518.80 | 154.68 | 443.46 |

The fused version reduced the cost of the correction by about 12%
and 15% respectively. Both still took about 2.9 times as long as the
original with its projection errors.

The expanded Windows hardware replay of those six mirrors covered
317,700 written words and excluded 1,185,067, matching the Linux
counts on all 16 inputs per shader. The first 12 inputs were exact.
Only input 14 needed float checks. Each shader repeated four differences
35 times. Three components grew in magnitude by two, one and one
float32 steps respectively. A fourth shrank by two steps. Peak absolute
error was 2⁻²³. These repeats do not establish an unbiased distribution.
Keep all six conditional. No host variation or drops occurred.
The separate WARP retry for the tree velocity shader reached its
512 MiB limit. Native hardware matched 2,806 words on four inputs.

Another 97 pixel and nine mesh comparisons added 89 exact and
17 conditional matches. Fresh Linux draws reproduced all 82 available
Windows pedestrian alpha transmission rows, each covering 896 words
on five inputs. The older Linux runs covered 384 words on four.
Retrying `adec182c2064b624` alone recovered 3,278 written words and
38,842 exclusions on both devices. Windows required 1,176 split
results and 730 RTZ conversions.

A further 21 pixel and six mesh comparisons added 11 exact and
16 conditional matches. All 63 cascade shadow programs kept their
Linux verdicts. Eight now covered 166 words on three inputs instead
of 64 on one. Before and after bounding the tables, all 163 reference
signatures and 89 drops agreed.

Two fire meshes are now conditional. The original inputs and full
reference output hashes agreed between systems on all five usable
draws. Every difference in changed-word counts came from a zero
result in a buffer cleared to zero.

| Mesh | Input | Buffer and words | Linux and fused reference | Windows and unfused replay |
| --- | ---: | --- | --- | --- |
| `f25a2e5ccf1ee4ec` | 3 | Buffer 22, offset 40 in 109 records of 56 words | `3207bc33` | `00000000` |
| `c2eba533ffc882ca` | 536870913 | Buffer 24, words 72 and 10,312 | `3329311e` | `00000000` |

A diagnostic initialized just those 111 words to 0.75 on both
systems. The full reference outputs stayed identical. Windows
overwrote all 111 with zero and Linux wrote the fused values.
None was excluded or unstable. The counts then agreed at 17,402
and 264 respectively. The standard runs retain their original
counts. The prepass covered four inputs. Four inputs dropped on
the other mesh, so only its retry contributed.

For weathering shader `cd494288f1a8e1c0`, a fresh Linux run
matched the Windows card report including all 1,586 writes,
196 float checks, four unfused checks and zero exclusions.
WARP differed on two words on input 3.

A further 53 pixel and 11 mesh comparisons added 16 exact and
46 conditional matches. On input 2, mirror `e082d8e8634d92cf`
differed on 194 words and fire prepass `ffef6fc85b3c948e` on 22.
Thirteen weathering shaders matched fresh Linux counts for both
reference and host writes. Splitting the Windows alpha clip run
`b73b99867445babe` by input recovered all 1,804 words and 64 float
checks seen on Linux.

For pending alpha clip `093182866a16d2e5`, the first sample of input
3 at normalized Y 0.39128375 is just below row 9 in a 16 × 23 texture.
The gradients and offsets are zero. The Windows result matches texel
(5, 8) and Linux matches (5, 9). Switching just alpha between the
recordings for lanes 40–43 switched pixel 13 between kept and discarded
in both directions. Swapping each RGB channel separately left coverage
unchanged. This explains the 18-word difference without establishing
which texel the console selects.

Another 64 pixel and 12 mesh comparisons on Windows added 23 exact
and 49 conditional matches. Four differed. The distant light replacement
`b0f711280e298008` also cleared the Windows scene threshold with 1,223
changed words across 136 inputs.

Fresh Linux runs reopened two weathering cases on input 3. In table 1
entry 15, `32b625e06f106d8c` returned NaN where the reference wrote
1 at words 284–286. For `33076f25f1436137` the reverse occurred at word
45. Both were unresolved on Linux before their full Windows runs below.

The next 31 pixel and four mesh comparisons added eight exact and
27 conditional matches. The standalone Windows retry of puddle
detection `e02264d6ea2ff36d` matched all 256 words across four inputs
at 168 MiB peak after WARP ran out of memory in a batch.

A separate Windows diagnostic repeated input 3 of each reopened
weathering shader four times. The output buffer hash stayed constant
within each group. Both reproduced the Linux discrepancies. Splitting
multiply-adds left the reference pixels unchanged. Applying the negative nudge to approximate
results reproduced the skin shader's three NaNs. The positive nudge
reproduced all three decal RGB values of 1, with
alpha one float step above the host. This sensitivity does not justify
accepting a finite value in place of NaN. The diagnostic covers only
one input and does not count as a complete Windows run.

The next 24 pixel and two mesh runs added three exact and 20 conditional
matches. Foliage mesh `a3da9c2bf9e561b4` timed out in WARP both in the
four-input run and on input 1 alone. The two full Windows weathering
runs reproduced the same four differing words as Linux. WARP matched
both with split multiply-adds and float tolerance.

Commit `92fb3c0e` refines the reciprocal at byte 0x49bc only for
`32b625e06f106d8c`. The Windows path uses wider arithmetic because
the f32 correction still produced three NaNs on WARP at words
264–266. On Linux the f32 correction sufficed. The final Linux
bytecode matched the tested f32 build byte for byte.

Across inputs 1–4 both cards wrote 2,935 words and needed one
split multiply-add. Windows used 254 float checks and Linux used
247. Extending through input 12 gave 8,022 host writes per card,
one split multiply-add and 21 exclusions each. Windows used 855
float checks and Linux used 849. Neither dropped inputs or varied
on repeat. Windows ran inputs 5–12 individually. The decal variant
`33076f25f1436137` still differs on both cards.

For the skin shader, perturbing only the reciprocal at `0x49bc` by
one step toward zero reproduced the three NaNs. At (5, 6) that
instruction took `be8d6f48` and the reference returned `c067aed3`.
This establishes sensitivity. It does not identify the value used
by the GPU. For the decal shader, the positive perturbation through
`0x4a30` reproduced the RGB change, but perturbing only that reciprocal
did not. Neither direction of the existing near-midpoint reciprocal
replay changed either reference pixel. Both remain unresolved.

A subsequent direct check of the wet decal on Linux AMD compared
NaN locations across 32 inputs in table 1 entry 15. The original
shader disagreed at 14 words. On input 3 both devices returned NaN
at word 168 where the reference wrote 1. Splitting just the operation
at `0x4a3c` in the interpreter reproduced that result, but widening
that operation on the GPU did not correct it. At (0, 7) the Linux
probe instead found a difference at reciprocal `0x488c`. For input
`3f7e4b06` the reference gave `3f80dbf4` and the card gave `3f80dbf5`.

A candidate refining five reciprocals and three inverse lengths
matched all NaN locations on both AMD cards for inputs 1–12.
Extending through input 32 on Linux found one new mismatch at
input 14, word 204. Windows WARP also differed on 17 words across
inputs 1–4. Keep this shader unresolved.

Commit `975e9874` fixes the input 14 case. At `0x4bf4` the inverse
square root of `3f7ffffe` rounds to `3f800001`. Starting from 1, the
first Newton step lands on a midpoint and rounds down. Across 32 inputs
the two AMD cards now agree with the reference on all 656 NaN locations
among 5,967 changed words in table 1 entry 15. The cheaper refinement
still missed seven locations on Linux. In 96 paired Linux draw timings
the median paired cost increased 4.81% (48.90 to 50.92 microseconds
for the two individual medians). This measures one synthetic draw.

The 32-input verifier runs reported 33,494 host words, 87 exclusions,
16 matches after perturbing operations in the interpreter, one split
multiply-add match, no dropped inputs and no variation between repeats
on each card. Windows needed 1,775 float checks and Linux 1,780.
Windows ran inputs 1–4 together and the rest individually. WARP
reported differences in 15 of those 29 jobs.

Across all buffers, excluding contested words, Linux went from 225
differences outside the direct float tolerance to 26. All 26 were
present before the change. Windows AMD had 25 of the same differences.
Of the 17 packed differences reproduced by splitting multiply-adds,
16 increased. Input 3 at (0, 6) produced code 4 instead of 3 in one
12-bit component. Splitting `0x529c` alone reproduced it. The real
device already differed at `0x524c`, before the packing step.
Widening just the final four packing operations introduced two new
mismatches on input 17 and raised the paired cost to 7.97%. Windows
WARP differed on 14 words in the first four inputs with the committed
change. Keep this shader unresolved while investigating packed values
and the software result. Retain the earlier failure in the inventory.

The next 16 pixel and two mesh tests added four exact and 14
conditional matches. In three pixel programs, reassociation accounts
for four words among 10,560 written. Temporal resolve
`068786c4b7e04851` also recovered from zero comparable writes. With four
directed inputs in addition to the four ordinary ones, Windows matched
all 1,024 words with four float checks and no exclusions.

Windows probes exported XY and the working register before and after
the two suspect reciprocals. In all four runs the other 40 buffers
matched the original inputs byte for byte. At (5, 6) in wet skin, both
read `be8d6f48`. The device produced `c067aed2` where the reference
produced `c067aed3`. Among 56 pixels with matching coordinates, 12
reciprocals were one step toward zero and 44 were exact. At (5, 1)
in the decal, both read `3f852b89` and produced `3f760fb2`. All 49
reciprocals with matching coordinates agreed for that shader.
The probes change the program's export and only localize differences.

Two indirect light probe binning passes recovered coverage on Windows.
Primary `0b66319d2ec8ee68` and alpha `2781ba7ca7d68e34` each matched
400 words across eight inputs with no drops. Nine more pixel and one
mesh run added two exact and eight conditional matches.

A diagnostic Newton step for the skin reciprocal cleared the three
NaNs on Windows AMD across inputs 1–4. The device required one split
multiply-add and 254 float checks. WARP then wrote NaN at words 264–266
on input 3, where the reference wrote 1. Keep the original unresolved
status pending a correction that passes both tests.

Eleven more pixel and one mesh test added one exact and 11 conditional
matches. Subdivision hints `5461abcaacb2f7e8` recovered 112 exact
words in five inputs. Both platforms dropped three inputs.

Widening the reciprocal correction at `0x49bc` on Windows gave the same
conditional verdict on AMD and WARP for inputs 1–4. On AMD, 2,935 words
were written with 21 exclusions and no repeat changes. This is a
candidate result pending further inputs and Linux verification.

At decal pixel (5, 1), the comparison at `0x4c78` tests whether v18
is at most v32. The reference compared `32c8e71c` to zero. Windows
AMD compared zero to zero. At `0x4cf4`, v11 was zero in the reference
and 1 on AMD. The diagnostic preserved the other 40 input buffers.
A later probe at `0x4d78` could not export a reference color and
provided no evidence.

The next eight pixel and one mesh comparison added one exact and
eight conditional matches. Shadow tile classification `2620618869072a85`
recovered 32 exact words on 12 inputs. Hold `49d848b3cdcea5b8` pending
a comparable Linux replay. Windows had 11 more reference writes and
11 more device writes than the previous Linux run.

For decal input 3, the squared length at `0x14c` was `3ffc9317`
on both paths. At `0x150` the reference reciprocal square root
was `3f363e22` and Windows AMD returned `3f363e21`. Replaying the
measured operands of the fused multiply-add at `0x4c68` yielded
`32c8e71c` and `b23075ef` respectively. Clamping the negative value
to zero reproduces the comparison above. Refining only the reciprocal
square root cleared input 3 but introduced a difference at word 38
on input 1, where the device returned 1 instead of NaN. The candidate
does not pass.

The next 13 pixel and three mesh draws added four exact matches,
ten conditional matches and two differences. Water subdivision scan
output `94d6166050773465` also recovered 179 exact words on 16 inputs.

Two `PS_StudioPedTextured_Eight` variants, `bfe09e415a71e0de` and
`3bcbd3f50bacadc2`, each differed at words 188–190 on input 67108867.
The Windows card returned `3f7c7b7d` for all three against `3f7c618b`.
Across five inputs Linux accounted for 201 of 640 words per shader
with RTZ, and WARP accounted for 36 with split multiply-add. Neither
explains the three Windows card differences. Both failures repeated
on the build with the interpreter cycle change in `5371ad32`.

For both variants a Windows diagnostic using nearest-even conversion
only at bytes 428 and 432 matched all 640 words across five draws.
These instructions convert the two coordinates packed at byte 460
for the sample at byte 612. Changing just those conversions to RTZ
in the interpreter gave `3f7c7b7b` on all three affected channels,
two f32 steps below the Windows result.

A Windows probe of the first variant found identical inputs to the
logarithm at byte 928 across 64 samples. Thirteen results were one
f32 step more negative on the card. Replaying that shift uniformly
with RTZ on both shaders matched words 188–190 but introduced a new
difference at 340–342 in each, `3f7c5acd` versus `3f7c5acb`.
The repeated card outputs were stable.

Replaying the 13 measured input and logarithm pairs at that instruction
with RTZ at bytes 428 and 432 reproduced all 640 written words per
variant across five draws. Three draws wrote nothing, one wrote 128
words and the visible draw wrote 512. Both host runs agreed. This
isolates the discrepancy for these inputs. The replay used card data
and cannot serve as an independent reference. Both verdicts remain
unresolved.
The production conversions remain RTZ.

Twelve further pixel shaders and one mesh shader added two exact
matches and eleven conditional matches. Three compute retries recovered
output. Distant window emissive culling matched 44 words over eight
inputs with four drops. The finest water subdivision secondary jobs
matched 1,037 words on 16 inputs. Scattering volume processing wrote
13 words on 12 inputs. Six words needed float tolerance.

Another 11 pixel and two mesh translations added four exact and nine
conditional matches. The previous-frame paraboloid shadow meshlet
culling pass `e8dae012dd07a9ba` also recovered 161 exact words on ten
inputs with two drops. The Windows mirror draw `007bb29b393d08c5`
matched 4,608 words with split multiply-add among the rules. The
next 12 pixel and one mesh draws added two exact and eleven conditional
matches, including the extended [dissolve checks](#dissolve-coverage).
Previous-frame meshlet culling `fc5e66f8f873d3bb` recovered only
one comparable word over seven inputs with five drops. It matched
on both devices but provides little coverage.

Another 40 pixel and four mesh draws added ten exact and 34 conditional
matches. Six alpha draws in this batch matched 2,551 words exactly
across four programs and 1,006 with RTZ among the rules across two.
The alpha input change in `6d5fe194` reduced the cumulative size of
test buffers for 295 programs from 70.49 GB to 7.08 GB. The maximum
per program fell from 1,057 MB to 254 MB across its inputs.
These are buffer totals, independent of peak process memory. The
1,341 reference signatures and 213 drop diagnostics all matched.
The signature includes instruction and read counts, read addresses
and data, changed buffers and race information.

A further 21 pixel and three mesh translations added five exact and
19 conditional matches. Seven compute retries recovered coverage.
Five matched exactly on 291 compared words. Water gradients needed
float checks on 15 of 208 words on Windows AMD. WARP differed on
8 words on input 33554435 and 16 on 33554436. Weather particle decal arguments
`e81fd01512ba1002` changed 203 words on four inputs. Windows AMD
varied in 200 append slots across runs with identical multisets in
each buffer. Linux matched all 203 words in order. Check whether the
consumer depends on ordering before accepting this difference.

The interpreter now skips complete cycles after proving that the
registers and program counter repeat across a read-only sequence.
For `00c0ccb29fe9f9d9` input 2, `04c2295797427662` input 1 and
`061f693d6e152125` input 2, Windows AMD diagnostic time fell from
41.037 to 1.884 seconds combined. The budget failures remained at
`0xb14`, `0x1a1c` and `0x2e48`. All three inputs still count as drops.

Another 23 pixel and two mesh tests added ten exact and 15 conditional
matches. Four compute retries recovered coverage. Probe shading change,
water subdivision hints and secondary jobs matched 4, 112 and 4 words
respectively. The water fallback sky probe matched 80 with float
tolerance. WARP terminated with `0xc0000005` on the longer run of
`26815466213f68f9`, previously recorded with no coverage. This stays
unresolved.

The Linux AMD replay of fire mesh `c2eba533ffc882ca` returned
`3329311e` at words 72 and 10,312 of buffer 24 on input 536870913.
Those are the two reference values that Windows returned as zero.
Neither word was excluded or changed on repeat.

Of the earlier 376 translations without comparable output, Linux tried more
inputs for 369 and finished more inputs for 367. Both conditions held
for 362 keys, including 247 with no Linux drops. These are candidates
for Windows replay. Input counts alone cannot establish that both
devices used the same draws. Of the other 13 translation records
with no coverage, two had exact replacement results on compared
words and eleven awaited replacement tests.

Fresh Windows replays resolved 36 of those records. Both devices
matched the reference with identical written counts across 252 inputs
and 64,698 words, with 30 exclusions. Two more VFX relocations,
`39998898c90889b2` and `c042a10ed3428758`, stay in the uncovered
bucket pending review. Both runs excluded 16,384 words per shader.
Windows reported 716 host writes and Linux 712 against 716 reference
writes. Two decal trail cases also remain open. Both devices reported
712 host writes against 716 reference writes for `d89ff746914b8cf7`.
For `e5d3e62bd4dfc1fb`, Windows varied on one word. The cutscene water decoder now matches after the feedback fix.

The screen-probe ray miss now matches 80 written words on both devices.
The 56 words in the directed queue are separate from the former Windows
seed 4 discrepancy. That seed no longer has a comparable write.
Keep the historical difference open even though the current comparison
is exact on the words it covers.

Two histogram translations timed out on WARP. Their default replacements
now match on Windows across eight inputs each. The directional visibility replacement also
awaits Windows replay. Its previous translation was conditional.

Windows AMD recovered coverage for the ellipsoid mask `61fbb2e27e67bddd`
(360 exact words in eight inputs), weather volume `30be1c5169fd2b15`
(nine float checks in 868 words over eight inputs) and grid
`c63616a2f8c5a974` (156 float checks in 560 words over eight inputs).
The grid now adds seeds 6, 8, 9 and 64 to the four ordinary inputs.

Only seeds 23 and 27 reached color in a 96-input Linux sweep of the
two contact marker shaders. The verifier keeps the ordinary draws that
discard and adds these two inputs once. This let both Windows replays
finish within the 160 MiB job budget. Both AMD devices compared eight
words for `54b711435950d9cb` and twelve for `d20cd7c8c8e31420` over six
inputs each. On Windows the isolated seed 23 replay used four float
checks per shader and seed 27 matched exactly. Both remain conditional.

Windows recovered 29 previously uncovered pixel shaders. Eleven alpha
prepasses and two character alpha clips matched exactly. The character
clips added seeds 6 and 7 and each wrote 384 words. Of 16 foliage fire
variants, twelve depth exports matched exactly. The four color variants
remain conditional on both devices. Two needed four float checks in 180
words each and two needed nine in 387. All six draws ran per variant.
Another 125 alpha transmission and seventeen puddle detection keys moved
from pending to exact on Windows.

The fixed fire draws now allocate shorter read-only buffers. Across the
16 foliage shaders, two character controls and prepass `2f4afea3224e42e7`,
all 113 reference inputs retained their read addresses, sampled buffer
bytes and output streams. Linux AMD returned identical reports before
and after. The five prepass inputs together used 9.6 MiB of buffer data,
down from 343 MiB. Windows compared all 570 prepass words exactly in a
192 MiB job.

In a screen of 311 VFX pixel shaders, 66 variants allocated one or
two 16 MiB views. Keeping 256 records for those views on draws 1–4
reduced total input buffer data across 264 draws from 6.61 GB to
1.12 GB. The Linux AMD runs had identical reference read sets, data at
those addresses and output streams. All 22,896 written words matched
exactly before and after, with no dropped inputs or excluded words.

Windows AMD replayed all 311 VFX shaders and matched all
79,788 compared words. The devices covered the same number of words
on 298 shaders. Windows covered four fewer on the other 13. Three
alpha clips (`0e1df0f7696bbd52`, `1f5be2993be35f14`, `2dabcb8fcd421901`)
covered 136 words each on Windows and 140 on Linux. Replaying the first
with the original buffers reproduced the difference. Seeds 1–4 wrote
52, 76, 0 and 8 words on Windows versus 52, 80, 0 and 8 on Linux.
Each device matched its local reference. The cause of the extra four
words on seed 2 remains open.

Windows AMD replayed all 322 BakeDecorations variants. Of these,
175 matched exactly and 147 required float checks. Both devices covered
the same number of words per variant, totaling 982,016 words each.

The verifier now keeps 256 records of 304 bytes for the two decoration
table layouts on fixed draws 1–4. Across 1,288 inputs, total buffer data
fell from 21.68 GB to 174 MB. The reference read addresses, bytes at those
addresses, instruction counts and output streams stayed identical.
Linux AMD retained all 175 exact and 147 conditional verdicts with the
same written counts. Eight paired Windows replays had identical reports.

Sixteen mesh translations moved from mismatch to conditional on Windows.
Nine mirrored transforms, five skinned transmission variants and two
skinned alpha variants ran all four inputs with no drops or host variation.
The alpha variants ran one seed per process to fit the memory budget.
Across 153,308 written words, Windows recorded 21,890 separate multiply/add
checks and 31,201 half narrowing checks. Rules can overlap. The verifier
also excluded 387,084 words. Each shader had the same written count as on
Linux, where half narrowing was the primary difference. The original
Windows mismatch on seed 2 of `0b8b437bbcf3c0d1` now requires both
rules even when replayed alone.

The verifier keeps 512 records for six read-only mesh table layouts
on fixed draws 1–4. A 256-record limit would truncate reads through
byte 25,983 in the 96-byte layout. Across 3,507 shaders, the cumulative
buffer data for 12,250 successful inputs fell from 318.77 to 99.08 GB.
Each reference retained its instruction count, read addresses, data at
those addresses and mesh output. The same 1,953 inputs dropped before
and after. They provide no comparison coverage. These totals measure
test inputs across replays. Game performance was outside this test.

Extending the read-only table limits to more mesh layouts reduced
cumulative input data from 406.13 GB to 106.91 GB across 6,398
shaders. Both versions produced the same instruction counts, read
addresses, bytes at those addresses and mesh output on all 21,332
successful inputs. Of these, 20,220 inputs across 5,821 shaders used
less memory. The same 4,606 draws dropped. Two additional cascade
shaders, `b4deb3e5b50e8a20` and `c5dac985cb433861`, had no usable
reference in either four-input batch because of a mip rounding edge
at LOD 2.5. These totals exclude both shaders. Expanding the comparison to
seeds 1–16 on those two shaders reproduced the same 16 successes and
16 drops, with identical read traces, outputs and buffer sizes.

A further 572 mesh shaders exercised additional read-only layouts in
tables 0 and 1, including the extra triangle draw. With smaller arrays
225 shaders used less memory. Total buffer data across all 572 fell
from 24.43 GB to 6.03 GB. Reference signatures agreed on 1,364 inputs
with software sampling and 56 inputs for the 21 shaders requiring
device sampling. The same 911 and 29 inputs dropped respectively.
Linux AMD matched 12 shaders exactly, 126 with float checks and 434
with RTZ. Retain the earlier coverage where the input counts differ.

On fixed draws 1–4, the verifier also limits read-only tables for
specific deferred material layouts. Across 676 mirror pixel shaders
on Linux AMD, all 2,704 reference signatures remained identical with
device sampling. No draws dropped. The smaller layouts affected 99
shaders and reduced cumulative test buffers from 16.68 GB to 5.13 GB.
These checks compare reference data before and after the allocation
change. Each translation still needs a separate device comparison.

A separate replay targeted 31 translations previously skipped by the
Windows verifier during descriptor setup. Smaller read-only arrays
reduced cumulative buffer data from 8.74 GB to 239 MB, changing 23
programs. All 186 completed reference traces matched on Linux AMD
and both versions dropped the same two draws. The four ordinary
inputs plus any directed cases matched exactly on 16 translations
and needed float checks on 15. Retain the earlier Linux tests where
they used more inputs. Windows needs its own comparison for each.

Eight compute programs now use smaller read-only structured arrays
on traced inputs. The first comparison retained 66 completed inputs
and the same two drops across ten shaders, including two controls.
Total buffer data fell from 1,096,408,617 to 35,189,065 bytes. The
separate 12-input runs of the tiled cascade shadow and two underwater
mask shaders retained all 36 draws, reducing 661,524,813 bytes to
18,166,029. Both checks preserved read addresses and values, instruction
counts, output bytes and race reports. The 12-input runs overlap the
first comparison. Both underwater masks exhibited variable append order
on Linux AMD, even though one rerun happened to match exactly.

For 1,065 pixel shaders with indexed tables at entries 14 and 89,
the verifier now retains 512 records in the small-stride arrays and
256 in the larger ones on fixed draws. Reads of the 1,580-byte
records reached byte 380,780 of the 404,480 retained. The verifier
leaves layouts with additional large read-only arrays unchanged.
All 4,260 baseline draws and replays completed with identical read
addresses, input values at those addresses, instruction counts,
outputs and race reports. Cumulative input data fell from 126,550,337,369
to 6,477,007,257 bytes. Each replay used less than 2 MB. These are
reference checks, separate from device verdicts.

A second layout spans two root slots and five large read-only arrays.
The 166 glint material shaders with that layout retained 631 completed
inputs and 33 drops before and after bounding those arrays on inputs
1–4. Reference reads and their values, instruction counts, outputs
and race reports matched. Cumulative input storage for completed
draws fell from 36,452,376,935 to 1,112,982,071 bytes. No read in
the completed draws went past byte 2,012 of the five arrays. The
drops included 25 cube samples through a 2D view and eight samples
at NaN coordinates.

A subsequent retry binds the two cube environments only after the
reference rejects a 2D view. Seven of the 25 rejected inputs then
completed. Their reads, outputs, instruction counts and race reports
matched the unbounded reference. The other 18 reached samples at NaN
coordinates and remain dropped. All 631 original completed inputs
retained their signatures. The seven affected shaders each matched
1,280 words across four inputs on Linux AMD with float checks, no
exclusions and no host variation.

The sampling shader reads only descriptors 0–2. Its cached pipelines
now reserve space for their own resources, independent of the title
and replacement limits. The shaders being verified retain the original
heap layout. The fixed sprite light atlas and three water transmission
passes also keep shorter read-only tables. Across 36 inputs their
cumulative buffer size fell from 2,514,436,836 to 68,357,764 bytes.
With device sampling on Linux AMD, all 102 completed reference results
and two drops agreed across 11 programs. Windows water transmission
`6871d6e4b3ac9a10` failed at 512 MiB with only the shorter tables.
With both changes it peaked at 383 MiB and matched 3,432 written words
using 24 float checks.

The expanded Linux mirror run matched 103 of the 418 programs exactly
and 315 with float checks. The input sets differ from earlier archive
runs. Retain the historical comparisons in the inventory.

For 55 mirror materials with the same eight large read-only tables,
the verifier keeps 256 records at entries 48 and 53 and 512 records
at the six other entries. The largest read ended at byte 100,236
of entry 1 and byte 116,864 of entry 60. Fixed draws, including the
visible and lighting retries, retained all 232 completed draws and
117 drops. Instruction counts, read addresses and values, changed
outputs and race reports agreed. Cumulative input storage across
completed draws fell from 24,540,677,561 to 493,411,193 bytes.
These totals sum buffer lengths across draws. A separate input 6
check reproduced all 47 completed results and eight failures.

On Linux AMD all 55 matched on compared words, 21 exactly and 34
with float checks. Retain the earlier conditional results for four
shaders that had more completed inputs in the previous inventory.

Across 418 further mirror variants the verifier recognized two more
layouts. Six shared large read-only tables accompany either entry 15
or entry 63. Only the latter may include entry 1. The same reference
checks retained all 1,962 completed results and 405 drops. Cumulative
input storage for completed draws fell from 174,774,235,271 bytes to
3,909,835,487 bytes. The lighting retry on input 5 still uses the full
layout, including the 89,138,662-byte input for `9a966e858e06de59`.

Five additional Windows mirrors matched across 1,280 words. Three
matched exactly on Windows but remain conditional on Linux. Two other
pixel shaders needed float checks across 3,096 words. Eleven meshes
required split multiply-add results across 98,610 words.

For three pixel shader layouts with paired 2,044-byte and 2,048-byte
records, fixed draws now keep 256 records per read-only array. A
reference comparison across 1,787 shaders retained the same reads,
instruction counts, outputs and race results in 7,498 completed draws.
One draw dropped in both runs. Cumulative input storage fell from
50.13 GB to 13.11 GB across the comparison, with smaller allocations
on 5,916 draws across 1,410 shaders. These totals measure verifier
buffer data across runs. They do not measure peak RAM or frame time.

For 28 TurbulentDisplace pixel shaders, the verifier now keeps
4 KiB of the read-only gradient table on seeds 1–4. The highest
observed read ended at byte 2,060. Cumulative buffer data fell from
1.88 GB to 3.07 MB. All 112 reference runs retained the same reads,
outputs and instruction counts. Linux AMD retained three exact and
25 conditional results with 28,672 written words, 615 approximation
checks, 426 exclusions and no drops or variation between host runs.
The 27 previously pending Windows variants produced four exact and
23 conditional results across 27,648 written words. They required
537 approximation checks and excluded 426 words.

Another 45 mirrored mesh transforms previously pending on Windows
matched conditionally across 606,224 written words. Each ran four
inputs with no drops or host variation. The devices wrote the same
number of words per shader. Windows recorded 126,973 unfused results,
100,914 conversions toward zero and 1,048 float checks, with 976,009
excluded words. Linux reported half conversion as the primary rule.
A further variant, `ae03e090bf9fc482`, exhausted memory on WARP and
remains pending.

Another 279 mesh transforms required separate multiply and add on
Windows and half conversion toward zero on Linux as their primary
rules. Both devices covered 2,147,359 written words over four inputs
per shader. Windows reported 283,717 unfused results, 326,743 half
conversions and 12,344 float checks. No inputs dropped or varied across
host runs. The verifier excluded 5,523,068 words.

Another 41 mesh variants matched conditionally on 254,406 written
words with 38,922 unfused, 29,070 narrowing and 1,100 float checks.
Windows excluded 1,158,370 words. Ten other mesh variants differed.
Seven first differed at word 28 on input 4, two at word 40 on input
2 and one at word 43 on input 1. Another ten mesh tests produced nine
conditional results across 84,124 written words and one discrepancy.
For `d44cd91ba20eb16c`, input 4 differed on 132 words, starting at
word 32.

For `c342df970b2f98b2`, seed 4 differed by one float step at mesh
word 28 on 226 vertices. Splitting the multiply and add at offsets
`0x2a4` and `0x2ac` reproduced all 3,936 live values in export 36.x
over 32 Windows inputs. The 28 held back inputs covered 3,256 values,
712 of which differed from the original interpreter. The verifier
requires the same layout and exact bits across the entire live channel
on every host run when invoking this rule. The four standard inputs
covered 28,784 words with 4,372 unfused results (226 under this rule)
and 5,244 half conversions. This conditional match establishes neither
the driver's instruction choices nor the absence of bias.

On `d7b729bd3b94ac74`, `b96ce7d1e01afdc3`, `c0d2ab7d937f4004`
and `ad3ebf5a32697b31`, the original Windows translations differed
on 36 of 128 single-input checks across inputs 1–32. Widening the
multiply-adds and refining reciprocals and reciprocal square roots
matched on 372,680 written words with 6,434 float checks. On the
first program this cost 162.85% more GPU time across 48 alternating
pairs of eight dispatches. Refining only the reciprocals and reciprocal
square roots cost 16.01% more, but lost an entire direction.

In that cheaper build, input 1 on the first program produced zeros
at words 40–42 instead of `3e037ea2 3f7d98d4 bd3fedc5` on 108 vertices.
The split multiply-add replay explained all 324 words. The verifier
now keeps these as discrepancies when three consecutive compared
components of an aligned mesh export change from a unit vector to
zero. It checks squared length within 0.001 of one and requires all
three components to differ. This check cannot detect every lost
direction. Earlier conditional results need replay for this case.

The four native Windows programs now retain the wider operations.
Limiting them to the opening instructions through `0x604` left 21
of 128 cases differing. Limiting them to offsets from `0xa00` left 49.
The final binaries matched the fully widened benchmark binaries
byte for byte. On the original four inputs the first program needed
260 float checks on 10,912 written words. The other three were exact
on 11,434, 11,434 and 11,720 words respectively. All four retained
conditional Linux results. The 162.85% cost above is for the first
program alone. No frame-time effect was measured.

For `c471b8f4967d296a` and `e87d225c40a2134f`, seed 1 first differed
at mesh word 56 by three float steps. A split pattern that explained
the first four inputs missed 1,862 of 9,024 values per shader across
32 inputs. Both are now conditional after the projection fix below.

On the same 32 Windows inputs, splitting the two multiply-adds at
`0x280` and `0x288` and the matrix operations at `0x754`, `0x758`,
`0x764`, `0x768`, `0x7a8`, `0x7ac` and every four bytes from `0x7d0`
through `0x7ec` reproduced all 9,024 live values at words 54 and 56
per shader. Expanding the check to words 52–56 exposed 872 remaining
differences out of 22,560 values per shader. Both captures had the
same four distinct cases. Each value repeats across a draw.

| Seed | Word | Vertices | Split replay | Windows AMD | Reciprocal offset |
| ---: | ---: | ---: | --- | --- | --- |
| 4 | 52 | 226 | `c9cc6873` | `c9cc6872` | `0x8e4` |
| 6 | 52 | 194 | `c867109b` | `c8671099` | `0x8e4` |
| 13 | 53 | 226 | `c958abba` | `c958abb9` | `0x8cc` |
| 19 | 52 | 226 | `c9406381` | `c9406380` | `0x8e4` |

In the first shader, reducing each affected positive reciprocal by
one float step and rounding both subsequent products separately
reproduced all four Windows words. Direct division reproduced only
seeds 4 and 6. All four outputs moved toward zero. This is evidence
of a possible directional error in f32 arithmetic, separate from half
conversion. The inputs helped select the split sites and provide no
independent check of the pattern or of feedback over frames.

The Windows projection now preserves the product through the addition
at the matrix sites listed above, refines both reciprocals, and keeps
all three initial coordinates fused. With only the latter two coordinates
fused, the first 32 inputs matched on words 52–56. Input 44 then missed
324 values on each shader. Widening more matrix operations still missed
that input. Including the first coordinate at `0x274` resolved it.

For each shader, words 52–56 matched exactly on 22,560 live values
on inputs 1–32, 18,880 on inputs 33–64 and 20,000 on the independent
inputs 65–96. Each Windows draw repeated exactly. Across all channels
on the first four inputs, each shader still needed 904 float checks
on 32,152 written words. The verifier excluded 25,360 words per
shader. Median paired GPU time increased 17.80% on `c471b8f4967d296a`
and 21.84% on `e87d225c40a2134f`. Each test used 48 alternating pairs
of eight mesh dispatches with UAV barriers on inputs 1, 4, 5 and 8.

Alpha prepass `c30aca676f0726db` is now conditional on Windows.
On seed 1, 130 vertices differed by one float step at word 35
of each 40-word record. Splitting the multiply-add at `0x280`
reproduced export 36 on that input but missed 452 component
values on seed 7. Linux reported half narrowing on the four
standard inputs. Splitting both `0x280` and `0x288` reproduced all
8,064 live components of export 36 across the first 16 Windows inputs,
including 2,658 differences from the original interpreter. The single-site
replay missed another 212 components on inputs 22, 27 and 29.
The two-site replay matched 16,512 live components across inputs
1–32. A separate run on inputs 33–64 matched all 13,568 live
components, including 2,470 differences from the original reference.
The verifier requires the original export layout and the same split
sites to reproduce every live component of export 36 together.
On four standard inputs, 130 words needed this rule out of 14,266
written words. Both AMD devices covered the same number of words.
The Windows run excluded 22,792 words. This check identifies the
arithmetic choice without establishing absence of bias.

A second alpha prepass, `ffe003eb4e755b01`, differed on 194 vertices
on seed 1. Word 31 of the first 36-word record was `4c05a670` in
the reference and `4c05a66f` on Windows AMD. Splitting the two FMAs
at `0x268` and `0x270` matched all 16,512 live components of export 36
on inputs 1–32. The same replay matched all 16,384 on inputs 33–64,
including 2,942 changes from the original interpreter. This shader
now passes conditionally. The four standard inputs wrote 18,814 words
on each device. Windows needed the split replay for 420 words and
excluded 11,960 words. Linux kept the half narrowing verdict.

Eight more Windows transforms matched fixed split replays. For
`b68e4528db22a164`, splitting at `0x260` and `0x268` reproduced all
32,896 live components of export 39 on inputs 1–64. Moving both
sites eight bytes later left 2,070 differences in the first 32 draws.
For seven other transforms the pair at `0x284` and `0x28c` reproduced
30,080 components of export 36 per program across the same 64 inputs.
The four ordinary comparisons wrote 118,896 words across these eight
programs on each device. Windows needed the fixed replay for 1,344
words and excluded 160,840 words. Linux used RTZ. The replays verify
all four channels together and leave the runtime shaders unchanged.

A further 48 mesh translations added 47 conditional Windows results
with 457,316 written words and no drops or host variation. Skin
transform `c05168dbecd7a037` differed on five words on input 2.

Five terrain and cascade translations moved from mismatch to exact on
compared words with bounded meshlet inputs. Three terrain passthroughs
wrote 40 words each across four ordinary and eight directed inputs.
The two cascade variants ran in smaller batches on Windows. They wrote
20 and 15 words, matching Linux for the same inputs. On both devices
`d6c72a00e3608824` dropped seeds 4 and 33554436 because the reference
could not choose a unique mip at LOD 2.5. Some individual draws had no
changed words. These results cover 58 of 60 inputs with 155 written
words and do not reproduce the original invalid meshlets.

Six tiled weathering keys moved from mismatch
to conditional on Windows. Probe scheduler `321cc098721d9ca3` also
moved to conditional. All four draws preserved the multiset in each
buffer, with 236 append slots varying in at least one run. Check
consumer order dependence before accepting this result.

All 66 VFX variants with shorter buffers now match on Windows as well
as Linux. The Windows replay of `a8f00f046df5c79d` initially stopped on
WARP. Separate draws wrote 80, 0, 0 and 68 words. With a 256 MiB job
limit the four draws together matched all 148 words on Windows AMD.

The [interior material replay](shader-archive-verification.md#interior-material-variants)
exposed directional color differences for `5dc7c4abc75d1545` and
`9aa61fc93f91d095` that the ordinary archive inputs missed. Both now
match on Linux AMD, including all seven pairs of packed records.
This checks the resolves in isolation. The two upstream ray tracing
discrepancies remain unresolved.

The following table covers translations alone. Each shader has one primary
verdict per device. Secondary rules may apply to other words in the same
shader. Counts below use only the primary verdict.

| Verdict | Windows AMD | Linux AMD | Review |
| --- | ---: | ---: | --- |
| Equal on compared words | 11,221 | 12,362 | Check dropped inputs, excluded words and host variation |
| Float tolerance or alternate rounding | 5,991 | 7,266 | Measure signed error and magnitude change |
| Conversion to half toward zero | 3,851 | 5,694 | Accepted unless repeated use accumulates error |
| Separate multiply and add | 3,074 | 282 | Check cancellation and repeated updates |
| Reassociated products | 212 | 1 | Check numerical sensitivity and repeated updates |
| Fusion-sensitive | 6 | 0 | Exact choice of fused operations remains uncertain |
| Signed zero | 80 | 180 | Check sign tests, bit use and reciprocals |
| NaN selection | 4 | 0 | Check payload use and propagation |
| Legacy products | 0 | 0 | Check zero multiplied by infinity or NaN |
| Append order | 28 | 34 | Verify consumers are invariant to permutation |
| Allocation order | 1 | 3 | Check downstream use of decal and particle records |
| Unresolved | 476 | 67 | Includes missing coverage, skips and execution failures |
| Pending | 945 | 0 | No device result yet |

Of 25,889 translation keys, 11,000 were equal on compared words on both devices.
The 13,241 Windows and 13,460 Linux conditional results are separate from
that total and overlap each other. This table lists fusion-sensitive
cases separately from other unresolved results. The Linux translation
mismatches include two weathering decals and the histogram, which
has a verified replacement. A scene check can verify a replacement
while its translation remains untested.

### Expanded Linux checks on December 15

The faster loop check completed a separate replay of 295 alpha
programs in 330 seconds. All 1,341 reference signatures, 213 dropped
input records and 295 completion records matched the earlier replay.
This measures verifier time, independent of game rendering speed.

Eight pedestrian VFX alpha clip programs had 492 words each in
an older Linux run. Rerunning all eight gave identical results to
Windows on four inputs each, with 548 words per program and no
drops, exclusions or host variation.

The Linux AMD alpha replay completed all 295 programs. Of those,
189 matched exactly on compared words, 64 needed half conversion
toward zero and 42 needed approximation checks. Across the replay,
127 programs went from four to five completed draws without drops.
Seven previously exact programs now require approximation checks.
The following counts are from Linux.

| Program | Differing words | Written words | Observation |
| --- | ---: | ---: | --- |
| `1253722eb1910893`, `816603f9afe82213` | 6 each | 480 each | Five words match a replay with approximate operations shifted. Each channel of target 1 has one downward change of about 0.4574. |
| `5aed3f2e481ef0a4`, `65ec9023b53ce651`, `87a06e279a507994`, `9ff3db5ab8609686` | 3 each | 824 each | Target 0 changes have the same signs and magnitudes across the four variants. |
| `606606d63519ae30` | 4 | 656 | Two channels each have two changes. |

A Windows diagnostic for the first two variants on input 67108867
confirmed the same change at words 252–255, from `3f800000` to
`3f0ae7d3`. Each shader copies one scalar to all four components.
The four differences per shader therefore represent one change.
The first target also changed at words 248 and 251. A probe of the
first variant at byte 18436 showed that the Windows card executed
the block for pixel 31 while the reference left its probe output
untouched. All 56 non-output buffers matched the original inputs.

For pixel 31 the reciprocal at byte 12036 received `3f7dca11` on
both sides. The reference returned `3f811d6e` and the card returned
`3f811d6f`. At byte 12308 the product clamped to `3f7fffff` and
`3f800000` respectively. The value of v24 at byte 13468 was `33800000` on the
reference and zero on Windows. At byte 13496, multiplying that value
by positive infinity and subtracting one gave infinity on the
reference and NaN on Windows. At byte 13528, v22 was negative
infinity versus NaN. The minimum at byte 14996 then returned
negative infinity versus the finite `3fad3b3a`. This is a control
flow discrepancy even though a small perturbation can reproduce it.

One f32 Newton step on this reciprocal eliminated all six differences
on input 67108867 for both Windows variants. Over inputs 1–4 and
67108867 the diagnostic still found two differences per shader on
input 2. Words 288 and 291 were two f32 steps low.

The default translator now applies the step at byte 12036 for just
these two keys. The Windows AMD rerun covered all five inputs and
480 words per shader with the same two small float differences.
Neither shader dropped inputs, excluded words or varied between runs.
Peak job memory was 285 and 279 MiB. The corrected Linux AMD runs
were exact on all 480 words per shader and remained exact on 648
words each with 13 inputs. The totals use the five shared inputs,
so both programs remain conditional across devices.

Keep the correlated channel changes under review. A matching replay
alone does not establish that the change is harmless. Retain the earlier
conditional result for `1bf085998fad178e`, where the new exact run
completed five inputs and the earlier run completed ten.

The first sweep used 16 seeds on the union of 54 Windows and 40 Linux
translations previously exact on compared words with repeat variation
on the GPU. The 73 keys included seven terrain cases with invalid
meshlet inputs. The [terrain replay](shader-archive-verification.md#terrain-meshlet-coverage)
covers these. A second sweep covered all 109 pedestrian skinning and
trail map variants. It found the following six mismatches, including
two seen in the first sweep. The two ray tracing discrepancies
remain open after these fixes. Earlier conditional results stay visible when
an exact replay alone cannot rule them out.

| Program | First differing seed | Output |
| --- | ---: | --- |
| `4123439386c806cb` trail map readback | 7 | Stream word 38 differed by one float step |
| `512416d975ace48b` skinning variant 8 | 11 | Raw buffer at table 0 entry 24 |
| `98115da29485406c` deep surface circle | 15 | Image at table 0 entry 4 |
| `a31407f77c16d796` skinning variant 12 | 16 | Raw buffer at table 0 entry 24 |
| `af2fa61072fabb44` skinning variant 10 | 1 | Raw buffer at table 0 entry 24 |
| `c944fd71f0274559` grass bitmap | 6 | Image at table 0 entry 3 |

### Skinning orientation

On Linux AMD, variant 10 (`af2fa61072fabb44`) at seed 1 first
differed at word 414 of table 0 entry 24. The generic float
diagnostic renders `0x7fffffff` as NaN. This store actually packs
two 24-bit coordinates and a 16-bit coordinate into two words.

In a diagnostic build with refined roots and reciprocals, two
directions entering the cross product at offsets 0x9c20–0x9c3c
were nearly parallel. The reference X components were
`0x3f217617` and `0x3f217618`, in reverse order on the GPU.
The normalized result in v7 was +0.99999994 versus −1.0.
The subsequent deformation angle in v42 was −2583.7615 versus
+2585.2678. Before packing, the biased X position was 3.0 versus
3.0005002. The packed words still differed on this build.
A float tolerance on the original direction
components would miss the reversal.

Run `cargo run -p shader-diff --example skinning_positions -- CONTAINER`
for any of the 13 standard pedestrian skinning programs. Each of the 64 inputs
selects table 0 entry 24 and the eight-byte primary position format.
X occupies the upper 24 bits of the first word. Y straddles both words
and Z occupies the top 16 bits of the second. The shader adds three
before scaling and clamping. One X or Y unit is approximately 3.58×10⁻⁷
in the original coordinates. One Z unit is approximately 9.16×10⁻⁵.
The diagnostic reports signed GPU minus reference differences separately
for each coordinate. It checks all primary positions before applying
any float rules. Secondary stores with zero stride can overlap and are
outside this diagnostic.

Before frame refinement on Linux AMD, the following differences
occurred across seeds 1–64. A single difference in either packed word
can affect multiple coordinates. A count of changed positions uses the
initial buffer and the console output.

| Variant | Changed positions | Different positions | Peak absolute X | Peak absolute Y | Peak absolute Z |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 3,488 | 104 | 4,305 | 4,441 | 0 |
| 10 | 3,408 | 81 | 119,834 | 39,172 | 567 |
| 12 | 3,584 | 144 | 420,954 | 809,519 | 476 |

On Wine, these three translations now preserve the order of fused
operations and refine roots and reciprocals. They evaluate the tangent
sine and cosine and two deformation cosines with the existing compensated
polynomial. Refining only the tangent left a signed Y error of −38
units across variant 8. Refining the deformation cosines removed it.
That still left five primary Y errors of one unit each. Four were
hidden by NaN comparison and one by float tolerance. The archive
verifier now checks both words of each eight-byte primary position
bit for bit. Refining the exponential in the damping term
`1 - exp2(x)` cleared those five errors in variants 10 and 12.

The diagnostic also sets bit 30 of the flags at byte 52 of table 1
entry 8. This gives secondary stores a 12-byte stride. It compares
the entire output buffer in this pass. Variant 12 at seed 15, word 882,
gave 0x3e on the GPU and 0x3d on the reference. Refining the second
exponential left this difference unchanged. Refining the logarithm
at 0x112f4 in the cosine power calculation cleared it.

All 10,480 changed primary positions matched on Linux AMD after these
changes. The strided pass also matched bit for bit across the three
buffers for all 64 inputs per program, including 31,055 changed words
outside the primary positions. The ordinary archive replay used two
batches of 32 seeds per program. It reported 23,016 written words, no
dropped inputs and no float checks. It still reported 157 words varying
between GPU runs and 377 words subject to order or undefined values.
The strided diagnostic checks a different layout and cannot settle those
overlapping writes. The native Windows path is unchanged.

In two Linux AMD timing runs the median paired dispatch time rose
5.8% and 9.0% for variant 8 and 20.4% and 20.8% for variant 12.
Variant 10 took 3.2% and 0.2% less time. Each run used 60 pairs per
program after warmup, alternating the order, with 40 dispatches per
measurement. These measure isolated shader cost. A cheaper float32
damping polynomial reintroduced the variant 10 error at seed 49.
Removing the reciprocal and square root refinements also restored
large position errors. Half rounding is unchanged.

#### All standard pedestrian variants

The archive verifier now compares the four-byte and eight-byte primary
position layouts as integers across variants 0–12. The first 32 seeds
exposed errors in variants 0, 1, 5, 6, 7 and 9 after the initial three
fixes. The strided diagnostic used 64 seeds per variant. Across the
other ten variants it found 38 differing primary positions out of
34,143 changed and 200 differing words across entire strided buffers.
At seed 8, word 700 of variant 5, the GPU minus reference difference
was (−349,525, +1,398,101, +43) in packed coordinate units.

| Variant | Primary positions differing before | Strided words differing before |
| --- | ---: | ---: |
| 0 | 1 | 6 |
| 1 | 8 | 12 |
| 2 | 0 | 2 |
| 3 | 1 | 5 |
| 4 | 0 | 0 |
| 5 | 2 | 43 |
| 6 | 3 | 3 |
| 7 | 12 | 29 |
| 9 | 11 | 66 |
| 11 | 0 | 34 |

Preserving fused operations and refining reciprocals and roots on Wine
cleared all differences in variants 0–3, 5, 6 and 11. Variant 4 already
matched. Variant 7 still had seven differing primary positions and
variant 9 had one. Evaluating the tangent sine and cosine and two
deformation cosines with the compensated polynomial cleared both.

Across the 13 programs all 44,623 changed primary positions matched.
The strided pass matched every word in the output buffers, including
135,323 changed words outside the primary positions. The nine newly
corrected variants also passed the ordinary archive checks in two
batches of 32 seeds each. They wrote 67,469 words with zero drops
and zero float checks. The checker reported 277 words varying between
GPU dispatches and 1,269 subject to order or undefined values.

In a paired Linux AMD timing run the seven root fixes ranged from
8.5% faster to 8.6% slower than the original translations. Across two
timing runs variant 7 took 4.2–6.9% longer and variant 9 took 10.7–12.0%
longer. Extending the high-precision functions to every trigonometric,
logarithmic and exponential instruction had cost 29.7% and 38.7%
respectively in a separate run. The targeted version is the default.

A separate 64-seed diagnostic set flags 0x50000000 and 0x60000000 in
turn for variants 8, 10 and 12, retaining the original low 24 bits.
The ten-bit packed layout matched across each entire output buffer.
The float layout needs further review. The table counts individual
differing float words before tolerance. Two-sided errors alone do
not establish that bias is negligible. These dispatches are independent
and cannot establish stability with feedback.

| Variant | GPU above | GPU below | Peak absolute error | Sum of GPU minus reference |
| --- | ---: | ---: | ---: | ---: |
| 8 | 234 | 207 | 1.19e−7 | −5.50e−7 |
| 10 | 241 | 170 | 4.47e−8 | +6.88e−10 |
| 12 | 2 | 16 | 1.18e−11 | −3.02e−11 |

#### Position-only level of detail

The two position-only programs load the same position flags and count
from table 1 entry 2. The archive verifier compares their packed
coordinates as integers. The `skinning_positions` example runs 128
inputs for these programs and skips the secondary stream.

| Program | Changed positions | Different before | First differing seed | Different after |
| --- | ---: | ---: | ---: | ---: |
| `53af89c0e1dccd2a` | 6,848 | 5 | 34 | 0 |
| `c0105b973dae7e43` | 7,184 | 33 | 1 | 0 |

On Linux AMD, the largest errors were two X units and one Y unit.
Both translations now use the same root, reciprocal and fused operation
rules as the seven standard variants above. The entire output buffer
matched on every input. Two runs of 60 paired timings per program
gave changes of −2.2% and −0.2% for the first and +0.1% and +0.9% for
the second. The runs do not establish a material speed change.
Windows still has its earlier results.

### Ray tracing geometry inputs

The Linux AMD replay of 43 `bvh_skinning` and `bvh_skinning_smh`
programs covered 32 seeds per program without drops. Fifteen programs
used two batches of 16 to limit memory. Initially 36 matched on compared
words, five required float tolerance and two needed a separate multiply
and add. The latter rule described an alternate match. It did not
identify the source of the errors.

The two rope programs, `207bf7d2f14a87e6` and `2cb480030989538a`,
produced the same 249 differing float3 components each over 64 seeds
after exclusions. In each program, 188 moved toward zero and 61 moved
away. The largest absolute error was 2.38e−7. Preserving fused
operations alone left all 249 differences. Adding root and reciprocal
refinement under Wine cleared them on 41 writing inputs per program.
Three runs of 60 paired timings each gave median changes of +0.5% to
+1.0%. The measurements used seeds 4, 6, 12, 23 and 39.

The rope and cable programs share a 176-byte record at table 0 entry 14.
They add the low 24 bits of word 19 to the global vertex index.
They multiply this sum by the upper byte of word 15 for the packed
output. Different bases per record allowed unrelated vertices to collide.
Giving ordinary programs a one-word stride and velocity programs two
words still left 3,332 disputed words across 64 seeds per program.
Using a shared zero base as well left none. The new inputs preserve the
descriptor index and upper flags.

The 32-seed replay with disjoint outputs matched all 26,040 written
rope words. The cable programs wrote 18,626 words and needed 872 float
checks. None of the four programs had exclusions or repeat variation.
Three other programs newly required float tolerance on the expanded
inputs, vertex unpacking (`64fe9fa3cb71d57f`), hair vertex generation
(`72f552f4553fb5f9`) and pedestrian blend shape velocity
(`90a0692af4320129`). These tests cover independent dispatches.
The two discrepancies in ray traversal remain separate.

#### Cable, hair and pedestrian geometry

The pedestrian blend shape velocity program had 29 differing position
components across 64 seeds, 26 of them smaller in magnitude. Root and
reciprocal refinement with preserved fused operations cleared all 29.
That change alone left 106 differences in the hair vertices. The cable
and hair programs now also use the compensated sine polynomial on Wine.

| Program | Differing float3 components before | After | Paired time change in two runs |
| --- | ---: | ---: | ---: |
| `81dc252c4d183e30` cable | 1,043 | 0 | +1.5%, +1.5% |
| `6b39336022e5e663` cable velocity | 971 | 0 | +1.1%, +2.0% |
| `72f552f4553fb5f9` hair | 107 | 0 | +2.6%, +2.3% |
| `90a0692af4320129` blend shape velocity | 29 | 0 | −2.5%, −0.6% |

Counts use the 64-seed comparison after exclusions, with disjoint cable
outputs. Each timing used 60 pairs and the original input generator.
The 32-seed archive replay matched all 29,187 written words on compared
outputs. Only blend shape velocity still had exclusions, with ten words
varying on repeat and 113 affected by order or undefined values.

#### Vertex unpacking

On Linux AMD, `64fe9fa3cb71d57f` differed on 97 position components
over 256 seeds. Of those, 92 shrank in magnitude. This shader normalizes
the decoded normal twice. At the second reciprocal square root, the
Newton update for `0x3f7ffffe` lands on a midpoint and rounds down.
Using the next float above one there and retaining the native estimate
elsewhere on the second pass left one difference at seed 77.
Keeping the refinement for the other inputs cleared all 97 differences.
Of the 256 seeds, 179 changed the output buffer and none were dropped.
The 32-seed archive check matched all 4,075 written words without
exclusions. Three runs of 60 timing pairs gave median changes of
−0.2%, +0.6% and +1.0% with verifier tests running concurrently.
These independent dispatches test float32 displacement accuracy.
They provide no evidence of accumulated half-precision rounding error.

#### Packed geometry attributes

The 176-byte record layout also occurs in 34 other programs. Three
write positions only and leave the stride byte untouched. Across the
38 programs sharing this layout, the verifier now clears the low 24
base bits, sets the stride for the 35 packed writers and compares
their typed attribute outputs bit for bit. The other five geometry
programs use different layouts.

With the new addresses, the old comparison accepted 992 words under
float tolerance or alternate rounding and eight under the unfused
rule. All 28 programs needing these rules failed the strict check.
For example, the wind shader wrote `0xaff90782` in place of
`0x90090782`. Interpreting the words as tiny floats hides a change
from 256 to 767 in the ten-bit tangent angle, nearly half a turn.

On Linux AMD, preserving fused operations alone still failed on all
five controls. Adding reciprocal refinement alone still missed packed
angles, including seed 9 of `3cf39f4495b908d0`. With both reciprocal
and root refinement, all 43 programs matched across 406,102 written
words. Each program ran seeds 1–16 and 17–32 in separate batches.
There were no dropped inputs, exclusions or repeat differences.
The snapshot's Windows results for these 43 programs predate this
test, including 37 previously equal results.

Two runs on Linux AMD measured the cost of the correction with the
disjoint records. Each row uses 60 alternating timing pairs per run
across five seeds, with 40 dispatches per interval and UAV barriers.
All seven revised DXIL containers validated. These are median paired
changes in GPU time for isolated dispatches.

| Program | Run 1 | Run 2 |
| --- | ---: | ---: |
| `023439f44041b689` wind | −0.11% | −0.01% |
| `3cf39f4495b908d0` default velocity | +0.39% | +0.42% |
| `60b09004fef7f2f1` pedestrian | +0.47% | +0.60% |
| `71ab19b0a4669299` rigid | +0.19% | +0.07% |
| `82a2ad6d07417d36` pedestrian blend shapes with secondary motion and velocity | +0.59% | +0.39% |
| `aff8936db59182b7` tree animation velocity | +0.25% | +0.63% |
| `f16876929fa64f9f` skinned tree animation velocity | +0.97% | +1.09% |

### Mean luminance from histograms

The ordinary and depth-weighted reductions read a lower and upper
luminance from the green and blue channels of the first texel. Four
directed inputs give both endpoints, populate every bin, and allocate
one eighth of the population to each tail. The output at table 1
entry 2 is a float4. The image at entry 4 holds the three means.

In a separate 64-pattern test per shader on Linux AMD all 421
differences at entry 2 were downward. The image also differed in
208 components. Refining reciprocal estimates alone left 309 and 102
differences respectively. Refining log2 and exp2 as well left two
values one ULP low on pattern 57, with endpoints 0.01 and 3.5.
Evaluating two additional polynomial terms in double cleared both.
Zero and infinite arguments need their native behavior. In particular,
subtracting a rounded negative infinity from itself turned zeros into
NaNs in an earlier build. These are independent float32 calculations.
No half conversion changed.

| Translation on Wine | Words matched on 32 ordinary and 4 directed inputs | Median paired time change in two runs |
| --- | ---: | ---: |
| `647d1f745d5a8a3a` ordinary | 326 | +1.82%, +1.86% |
| `e622b718b6d9b057` depth-weighted | 284 | +1.96%, +1.97% |

Both DXIL containers validated. Neither replay dropped inputs, excluded
words or varied across dispatches. Each timing used 60 alternating
pairs over five histograms with 40 dispatches per interval. Windows
has only the earlier WARP timeouts for these two programs.

#### Handwritten histogram reductions

Both programs now use `shaders/replace/histogram_mean.hlsli`. Each
group computes the integer prefix in 16 rows. Six lanes independently
sum the numerators and denominators for the three regions. Unrolling
all 256 additions retains their order while allowing overlapping
shared memory reads. The three-lane version that combined the two sums
in each lane took 14.8 and 15.4 µs with a loop unrolled by 16.

| Linux AMD dispatch | Original translation | Handwritten | Median paired change |
| --- | ---: | ---: | ---: |
| Ordinary | 47.60 µs | 9.22 µs | −80.64% |
| Depth-weighted | 46.89 µs | 9.74 µs | −79.24% |

Values are medians of three runs with the same timing protocol as above.
The baseline predates the translation correction. The measurements
include a UAV barrier per dispatch and do not measure frame time.

The Windows and Linux DXC builds gave identical containers after
the build's precision pass for both heap sizes. All four validated.
On Linux AMD the one-million-entry versions matched 2,335 and 2,280
written words across 256 ordinary and four directed inputs each, with
no exclusions, drops or repeat differences. Another 256 controlled
histograms per variant matched on both output resources. VKD3D-Proton
rejected the 2,097,152-entry shader-visible heap before either dispatch.
The runtime falls back to the smaller heap on allocation failure.
Native Windows execution remains pending.

### Local light gathering

For the scattering passes, run `--seeds 4 --card-wide` on
`CS_Gather_77d4e34b`, `CS_GatherRaymarchedLocalLights_30eb49d2` and
the classified variants 0, 2, 6, 10, 14, 16, 17, 18, 20, 21, 24, 25,
26, 28 and 29. Each originally dropped at least one input because the
interpreter reached an array or cube sample through a 2D descriptor.

The verifier preserves successful runs. After a rejected input it can
try a directed point light layout with the same base seed. Replay it
with bit 23 set, for example `--seed 8388609` for seed 1. This changes
the input. It uses one group to avoid duplicating the same classified
tile along X. Table 0 entry 0 supplies array shadow records. Entry 10
supplies perpendicular light axes, a fixed position, cube indices at
bytes 48 and 76 and a finite half at byte 44. The second cube sample
multiplies that half by 40 to get a mip level. At 0x4c68 in
`308ea2eba12a6cdb` a random NaN there prevented a comparison.

The cube generator had also mixed the buffer address into the seed
before testing bit 32, enabling exceptional float inputs on ordinary
seeds. It now mixes the address into the random state separately.
Voxel resolve `3257f01e42c55983` stayed exact on 64 written words
across nine inputs before and after this fix.

| Linux AMD, 17 shaders | Compared inputs | Dropped | Reference words | GPU words | Approximate | Excluded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous | 50 | 18 | 9,399 | 9,461 | 580 | 0 |
| With directed retries | 68 | 0 | 13,643 | 13,705 | 952 | 34 |

No repeated GPU output changed. Eleven previously exact verdicts now
need float tolerance. Only classified variants 0, 2, 10, 16 and 24
remain exact on compared words. For `308ea2eba12a6cdb`, the new input
wrote 349 words with 14 exclusions. Of 92 remaining differences,
39 were higher and 53 lower. Peak absolute error was 1.171e−6.
Keep these differences conditional pending broader bias checks.
The Windows counts still reflect the earlier inputs.

The verifier previously allocated almost 32 MiB per input for shadow
and light records. The nine-bit shadow index addresses at most 512
records. Sixteen variants walk twelve 32-bit masks, so 512 light
records cover all 384 lights plus space for a generated plane count
of 255 on the last light. Both buffers together now occupy 324 KiB.
The general gather (`b2711644ca5566cc`) has a variable mask range
and keeps its full light buffer, saving just under 16 MiB per input.

Compared four ordinary and four directed inputs per shader. All 136
matched the original buffer prefixes, addresses, descriptor indices,
constants and dispatch sizes. The Linux AMD four-seed report for all
17 shaders was byte-identical, including approximation and exclusion
counts. The memory figures cover generated buffers, not peak process RAM.

### Directional visibility

Run `cargo run -p shader-diff --release --example visibility_bias -- CONTAINER DXIL`
with the archive container for `413a52a2e694f25c` and the built replacement
beside its matching `.user`. Count the replicated luminance once per input.
The second set varies the sampling parameter, lighting scale and RGB bias.

| Linux AMD inputs | Path | Lower | Higher | Mean signed error |
| --- | --- | ---: | ---: | ---: |
| 3,072 ordinary | Translation | 1,320 | 41 | −1.3464e−8 |
| 3,072 ordinary | Replacement | 156 | 155 | +9.8908e−11 |
| 1,024 varied | Translation | 281 | 10 | −9.0045e−9 |
| 1,024 varied | Replacement | 34 | 32 | +9.6406e−11 |

Both paths were repeatable and all other bytes matched with no exclusions.
Peak absolute error was 1.1921e−7 on each path. The wave-parallel FP32
tone curve reduces the downward bias but remains conditional. The shader
does not read its previous output. This change leaves half rounding alone.

On Windows AMD the same replay used separate processes for batches of
128 or 384 inputs. Each translation and replacement ran twice per input.
All repeats and other bytes matched, with no exclusions. Peak absolute
error was 1.1921e−7 for both implementations on both input sets.

| Windows AMD inputs | Path | Lower | Higher | Mean signed error |
| --- | --- | ---: | ---: | ---: |
| 3,072 ordinary | Translation | 1,316 | 41 | −1.3507e−8 |
| 3,072 ordinary | Replacement | 154 | 150 | +1.1770e−10 |
| 1,024 varied | Translation | 279 | 11 | −8.8153e−9 |
| 1,024 varied | Replacement | 35 | 34 | +1.8372e−10 |

Across three alternating benchmarks of 60 pairs each, median dispatch
time increased from about 3.45 to 4.02 µs on Linux AMD, including UAV
barriers. The extra 0.57 µs buys a smaller directional error. A mixed
FP64 version took 5.91 µs. These are isolated dispatch measurements.

### Reflection ray prepasses

Table 1 entry 17 stores two 12-bit octahedral coordinates and flags.
A one-bit change can look like a small float difference. Compare it
as a packed output in all five prepasses. Across the first 64 directed lighting
tiles per shader on Linux AMD, the correction removed all 501 differing
packed words, counting replicated channels. The routine inventory keeps
tiles 1–4 plus 6 and 21 for opaque SSR, 13 for alpha SSR, 34 for water
and 114 for water SSR.

At tile 13, word 96 of `edb8e66237fc38e6` changed from `40facc24` to
`40facc25`. Instrumented runs showed both sides passed `3f7ffffe`
to the reciprocal square root at byte 0x9b8. The Newton update rounded
down to 1. The reference rounds up to the next float. Reuse the BVH
midpoint correction here. Guard the separate square-root update at
zero to avoid changing hits to misses.

| Linux AMD prepass | Inventory words | Float differences | Median paired time change |
| --- | ---: | ---: | ---: |
| Opaque SSR | 5,860 | 0 | +1.8% |
| Alpha | 2,564 | 0 | +7.0% |
| Alpha SSR | 3,104 | 0 | +3.3% |
| Water | 3,340 | 0 | +3.7% |
| Water SSR | 5,245 | 0 | +6.9% |

Timing is the median of three runs of 48 alternating pairs across
four directed inputs against the original translation. Each interval
included 40 dispatches with UAV barriers. These are synthetic tile
measurements. The inventory replay compared 20,113 words.

The separate square root of 1 − 2⁻²⁴ lies just below the midpoint
between its input and 1. The Newton update rounded up to 1. At tile
13, byte 0xb5c in alpha SSR, this raised the denominator of the ray
weight. Returning the correctly rounded input removed all 94 downward
alpha and alpha SSR changes on tiles 5 through 64.

The same square-root edge just below 4 affected opaque SSR. On tile
21, rounding up changed a projected depth by two float steps. The
reciprocal of a small depth difference amplified that change into a
distance error of 0.00226. Correcting this edge cleared both remaining
opaque differences. On water tiles 34 and 114, refining exp2 at offsets
0x848 and 0x974 respectively cleared six downward weight changes.
The separate exponential in the SSR search loop is unchanged.

A separate Linux AMD sweep compared 128 directed tiles per shader,
including the regression inputs, in batches of four. All 640 cases
matched across the reference and two GPU runs. No inputs were dropped.
The native Windows results predate the stricter comparison.

### Screen-probe coordinates and distances

On Linux AMD, float tolerance hid 56 changes to packed 6:5:5 values
and 17 to integer coordinates in `93c42f4f7bda58eb` across 16 seeds.
For example, seed 2 moved (17, 61) to (16, 60). The verifier now
compares all three integer outputs bitwise, including RGB9E5.
Refining roots and reciprocals and preserving fused operations also
eliminated 464 changed distance words in `aff1236477734c5c` and 140 in
`cb6adcc6da2613ff`. All three matched on compared words across 64 seeds.
The eight-seed inventory replay covered 6,417 words without exclusions.
Two paired timing runs put the cost at 4% for upscaling on this GPU.
The distance kernels showed smaller, less consistent timing changes.

Keep RTZ for ray activation (`39f0e9aeb156a61c`). It reproduced the
entire packed request buffer, including all 3,784 changed words in
the eight-seed replay. This check covers a single dispatch per input.

### Trail map wrap periods

The circle and grass bitmap mismatches came from multiple pixels
reading and updating the same texel without synchronization. Changing
only the wrap period to four texels left 207 differing words across
32 seeds per shader on Linux AMD. Periods of 8, 16 and 32 gave zero
differences and zero disputed words across all 192 comparisons.
A separate test used integer offsets, mask scales of 64 divided by
the period and periods of 8 and 16. Each side fed its own images
back for five draws on 64 seeds per shader and period. All 46,557
changed words matched with no disputed words.

The verifier now varies the period across 8, 16 and 32 for the
8×8 draw and keeps randomized offsets. Across the nine related
programs, 144 inputs produced 76,935 written words with no drops.
Seven programs matched exactly. The grass path segment
(`8a19c1635d1d81d2`) now needs float tolerance on 76 words and
the explosion circle (`ed8a0c64e31f5305`) on 31. Both remain
conditional. Native Windows replay is pending.

### Unfiltered trail map readback

`4123439386c806cb` clamps each gathered sample to 128/255 and
sums them with a weight of 1/4. The exact power-of-two scale
leaves the addition order significant. Preserving the three FP32
multiply-adds with DXIL `dx.precise` removed all 2,719 raw
differences in 8,192 outputs on Linux AMD. The gathered values
were identical in both tests. Before the fix 1,372 results were
higher and 1,347 lower, with peak absolute error 1.19×10⁻⁷.
The archive verifier had caught only six words outside its
comparison rules on the first 16 inputs. The new build matched
exactly across 128 seeds with no drops. Windows replay is queued.

### Append order across repeated dispatches

The quarter-resolution shadow heap path (`0e64f14fae060d04`) illustrated
a reporting gap. On Linux AMD, the first dispatch matched the reference
order while the repeats differed on six words across 107 inputs.
The old report said equal because it counted permutations only on the
first dispatch. The comparison already checked each dispatch against
the reference multiset. The report now counts each slot changed in
any dispatch once per input, regardless of dispatch order. Counter
totals still have to match. Keep this path conditional. Older exact
rows with repeat variation need replay to distinguish permutations
from excluded words.

### Windows pixel and compute replays

The latest 16 pixel programs added 14 exact results and two conditional
ones. Both `PS_LinearDepthOpaque` variants had nine downward differences
in 222 words each, with a signed sum of −5.36e-7 per variant. Keep
the directional error open.

Another 20 compute programs previously lacking coverage added 13
exact results, two requiring float tolerance and three requiring
append-order comparison. The waveform pass `e4a6014f583d79c2` reported
284 excluded words and three tolerance checks on Windows. The
[waveform fixes](shader-archive-verification.md#waveform-counters-and-saturated-samples)
reduced Linux exclusions to four shared maxima and eliminated tolerance
checks. Windows still carries the earlier result. Wind boundaries and decal removal exceeded the memory limit
and retain their earlier unresolved verdicts.

The snapshot includes another 216 pixel shaders on the RX 7900 XTX.
The first 104 used the earlier pixel sweep build and the next 112 used
the verifier from `1eaabb34`. With four seeds and `--card-wide`, 167
matched exactly and 49 used the float rule. There were 61,622 written
words, no dropped inputs, no unstable words and no exclusions. Of the
845 float differences, 731 went down and 114 went up. These counts
exclude WARP. Keep the directional differences under review.

A separate pass used `1eaabb34` with 12 starting seeds on 44 programs
that had no comparable writes. Thirty-eight matched exactly. Autofocus
`2bfdc19dc1f25b3a` needed float tolerance on 24 of 297 written words
across 16 inputs. The 39 successful runs covered 552 inputs and
208,081 written words with no drops. Four allocation failures and one
stack overflow under the Windows job limit left the other five
programs unresolved. The table retains their previous verdicts.

### Terrain indirection table

For `15830160012e9dc8`, the verifier had no upper bound on the scalar
offset and allocated 16 MiB per input for table 1 entry 0. The two
dispatched groups read offsets `group_x * 8` and `group_x * 8 + 4`
at 0x34 and 0x6c. The verifier now keeps the usual 256 records (2 KiB)
and advances the random generator past the unused tail. Across 12
original inputs this saves just under 192 MiB of input storage. Hashes
of the retained prefix and the other input buffers matched the old
worlds for all 12 seeds.

The low byte selects one of six entries, but the ordinary generator
gives multiples of 16. Seeds 33558017–33558019 pair selectors 0–1,
2–3 and 4–5, with separate output pixels in each pair. All six
selector loads and the store at 0xb0 ran. On Linux AMD the 15 inputs
matched exactly on 16 written words with no drops or exclusions.
The original inputs alone matched four written words. The smaller
allocation and extra inputs still need native Windows replay.

### Displacement and color dodge sensitivity

Two shaders account for over 99% of the sum of absolute differences
in those 216 pixel programs. The verifier now splits out two subsets
of the float count. Both exceed the tolerance relative to the original
result. `nudge_match` counts words within tolerance of at least one
reference replay with perturbed intermediate values. `nudge_interval`
counts words that only fall inside the range of those results and
the original. The counters describe individual words. Different words
can require different replays. A perturbation alone can only excuse
differences between two finite results. This also applies to wide
replays and append-order matching. Explicit alternative arithmetic
models are checked separately.

For example, on volumetric miss seed 180, the unperturbed interpreter
returned infinity at table 1 entry 10, word 130. Linux AMD returned
`0x3e9cbed8` (0.30614352). A perturbation matched the finite result,
so the older verifier counted it as a float approximation. With the
same shader and inputs the revised verifier reports that word as a
mismatch. Earlier archive results have not all been rechecked under
this rule.

On Linux AMD with 32 seeds, `c032ff2db7a39c17` (ICtCpA displacement)
needed the float rule on 64 of 4,584 words, all on seed 3. Eight were
within direct tolerance and 56 required a replay match. In a separate
bitwise check each of the 64 GPU words occurred in a replay, but no
single replay matched more than 40 of them. At dword 220 the first
channel changed from 0.6776919 to 0.55490196 (−18.1%). The shader
samples at computed coordinates at 0x450 and 0x458. Keep this
conditional result open for investigation of coordinate sensitivity.

A diagnostic exported intermediate registers from seed 3. The four
source samples were all 1. After applying the seeded constants, the
three inputs to the first logarithms were 2.3001053, 2.2142475 and
1.1072155, above the nominal 0–1 range of the inverse PQ transfer
function. At 0x25c the first exponential result was 26861.46 on the
interpreter and 26861.426 on Linux AMD. By 0x3d4 the displacement was
20,539,596 versus 20,539,598. Before the sample at 0x3ec the second
coordinate was 284887.94 versus 284888.0. Its first returned channel
changed from 0.75465685 to 0.55490196. This is a stress case with
large coordinates. It does not establish the range of game inputs.

The verifier keeps seed 3 and adds 16 draws with single-texel input
planes, centered chroma and the same displacement texture. Replay
with seeds 67112192–67112207. Ten draws cover neutral intensity from
0 to 1 and six vary chroma. The chroma draws matched exactly. The
neutral draws had 280 differences, all within direct tolerance. The
largest was 0.00196726 rounded up at intensity 0.99. The combined
Linux AMD run with 32 starting seeds covered 48 draws and 8,424
written words. Of the 344 differences, the original 56 still required
perturbed references. No words were unstable or excluded. Windows
replay of the extra draws is pending.

For `ce54d176dbb51187` (YUVA color dodge), all 383 differences over
5,452 words were within direct tolerance. The largest absolute change
was 0.125 on seed 4, two f32 steps at that magnitude. The largest
relative error was 0.00233% rounded up. Of the 383 differences,
299 were downward. These independent draws leave feedback and
systematic error under review. Neither 32-seed run dropped an input
or excluded a word. The snapshot uses the four-seed results.

### Floating vegetation meshlet inputs

For `a5571b3ecf987bee` and `ec347263f55870e2`, the words at indices
96–99 in the counter buffer are integer atomic sums. On seed 8 each
group initialized 17 vertices and 55 of its 81 triangles referenced
unwritten vertex slots. Seed 10 had 47 invalid triangles per group.
Reducing just the invalid local indices modulo the vertex count gave
exact results without exclusions on both seeds in six Linux AMD runs
per shader. The original malformed inputs remain outside that result.

The verifier now recognizes both 2,048-byte scene layouts and uses the
bounded meshlet generator. Twelve randomized draws and eight single
triangle controls per shader wrote 79 words each in total. All compared
words matched exactly, with 16 exclusions per shader and no dropped
inputs. Windows replay of these inputs is pending.

### Alpha transmission mip edges

For `2da4beb386509b77` the bounds check at 0xe8 skips lanes that
later supply quad permutations with fetch-inactive enabled at 0x550
and lane 32 reads at 0x8d0. Varying the initial values of v12 through
v20 between zero, 1 and −0.5 identifies outputs that depend on unwritten
registers. The verifier preserves the original inputs and adds complete
32×16 controls for seeds 2, 3, 6 and 11. All four controls matched bit
for bit with no exclusions across six Linux AMD repetitions each.

The 52-input run wrote 43,779 words per side without drops. Of 223
excluded words, 43 varied between GPU runs. Across six repetitions no
compared word varied. The 582 float differences included 498 higher
and 84 lower on AMD. Seeds 30 and 44 accounted for 54 and 420 higher
values respectively. Peak absolute error was 0.00048828125 on seed 30.
Keep the directional imbalance under review. These are single dispatches
and do not establish feedback drift. Windows replay is pending.

### HDR material coverage

All 12 ordinary draws discarded every pixel in `78c36346b0aabc8d` and
`bf445eb3943fccf8`. The verifier retains them and adds two draws from
seed 2 with material zero, two different packed colors and intensity 4.
These inputs push a linear color channel above one while preserving
the texture samples and visibility mask. On Linux AMD all 264 and 48
written words respectively matched exactly across 14 draws per shader.
Neither run dropped inputs or excluded words. Windows replay is pending.

### Open Linux AMD emitter tests

The emitter suite passed 204 tests, failed two and ignored four. Both
failures reproduced in the build preceding the pre-skin correction.
These are instruction tests outside the archive key counts.

* In `the_cards_sine_takes_the_consoles_turns`, 51 of 4,000 sine inputs
  exceeded absolute error 2⁻²³. The assertion stops the test before
  the cosine cases.
* In `typed_heap_loads_take_the_views_selects_and_integers`, a
  `R32G32B32A32_UINT` buffer with ZYXW channel mapping returned XYZW
  on both adapter paths under Wine. The test does not isolate whether
  the runtime or the generated shader is responsible.

### Projected decal hit positions before skinning

In `a00c43b1ea2a7955`, the hit texture holds two heap indices in the
low 20 bits of channels 1 and 2. The verifier fills both descriptors,
a triangle, a translated bone and per-pixel barycentric coordinates.
Requests have disjoint output positions. Even seeds read prior positions
from a separate range. The initial random geometry produced only zero
and invalid-hit markers, so it provided no evidence about interpolation.

With the triangle, all eight initial Linux AMD inputs differed. On Wine
the translator now marks only the two multiply-adds with factor −1/4095
as precise. This preserves the order forming the third weight.
All 18,369 written words matched exactly on 32 inputs with no drops,
exclusions or repeat variation. A separate calculation using the packed
weights, translated vertices and fused operations reproduced all 9,216
current-position components. The test uses unpacked triangle indices
and one bone. Native Windows replay remains pending.

Each timing interval included 64 dispatches with UAV barriers. After
six warmups, 60 rounds per input balanced all six orders of the original,
the targeted fix and a version marking every float multiply-add precise.
The targeted fix changed median paired GPU time by −0.97% and −0.31%
against the original. Timing varied with order, so these results do
not establish a speedup. The timed and final targeted DXIL matched.

### Tree animation velocity

In `aff8936db59182b7`, byte 72 of a tree record supplies a raw vertex
buffer index that the verifier also needs to set to zero. It can bind
one read-only raw view at zero under the same restrictions as a
structured view. With random ranges, 11 words out of 1,488 written
were excluded on Linux AMD. One contiguous range for 64 lanes gives
each lane its own output position. Alternating packed and float3
inputs across 16 seeds matched all 3,066 written words exactly with
no exclusions, drops or repeat variation. Windows wrote 2,806 words
on the newer four-input test. Four packed words differed on seed 1 and
16 on seed 2. At word 456 on seed 1 the reference gave `e002a8aa` and
Windows returned `e002acab`. Linux matched all 2,806 words.

The Windows translation now preserves guest multiply-adds in this
kernel and refines reciprocals and roots. Limiting the correction to
the final packing stage left 39 words matching only the split replay.
The full correction matched all 11,224 words on seeds 1–16 on both
AMD hosts. Windows ran the first four seeds together, then one per
process to stay under the 512 MiB job limit. There were no exclusions,
dropped inputs or repeat differences.

The Windows median paired time increased 49.72% across 48 pairs on
seeds 1, 4, 5 and 8. Each interval used eight dispatches with UAV
barriers. Timing used shortened read-only inputs after checking the
reference read addresses. This measures isolated dispatch cost.
A separate check with the same input reduction matched 22,440
words across 32 inputs on each AMD host, with no drops, exclusions
or repeat differences. Both sides used the same read-only prefixes.

### Projected decal attachment

The two attachment passes fetch mesh descriptors from record bytes
56 and 60 through paired LDS reads. The verifier now follows only the
descriptor component of each pair. After resolving those indices, 32
random inputs per shader still produced no checkable writes. A single
active trail with one mesh, both triangle windings and seven hit
distances exercised the attachment path.

Linux AMD ran 16 inputs per program with no drops, exclusions or changes
between repeated dispatches. The nodes variant `a09f0c1fae2b5ca3` needed
float tolerance on 5 of 296 written words. The other variant
`aeac9d880daff3ba` needed it on 50 of 975. Both remain conditional
pending signed error and feedback checks. Windows replay is outstanding.

### Pedestrian texture indices

Four pixel shaders select the same texture through several descriptor
tables. Assigning different indices to those reads caused the verifier
to skip the draw. The verifier now follows the shared sources and merges
identical read-only image views at slot zero. Different image types,
relative offsets and writable views still fail the merge.

Before the correction, Linux AMD ran 16 inputs per program with 22,528 written words each,
no drops, no excluded words and no variation between repeated draws.
The deferred pair `92de40dda7e00876` and `bb0b52ae3e1a1780` each
needed float tolerance on 648 words. The mirror pair
`c12ca3ba812789a5` and `f19d891fc6c59c34` each needed it on 659.
All four showed 157 downward differences and none upward in target 5
channel 2.

For `92de40dda7e00876`, exporting the input to the square root at byte
33816 showed identical input bits at every pixel. Each differing result
was one ULP low. On Wine the translator now refines that root in the
deferred pair and the corresponding root at byte 33764 in the mirrors.
Replaying all 16 inputs removed all 157 differences per shader in that
channel. The other channels kept their counts and error sums. The deferred
pair still needed tolerance on 491 words each and the mirrors on 502 each.
These comparisons remain conditional. Native Windows keeps the original
root pending replay.

On Linux AMD the median paired GPU time rose by 0.70%, 0.53%, 1.30%
and 0.93% respectively in the order above. Each shader had 36 measured
pairs of 32 small draws across two inputs, alternating order after warmup.
This measures isolated draw cost. No half conversions changed.

For `7296c2ae01dce03a` (`CS_SunTanUpdate`), the loop loads a texture
index from an R32 list at byte 224, broadcasts the first active lane
at 236 and shifts the index at 240. The verifier now fills every
element of that list. In a 32-input Linux AMD replay, 21 inputs reached
the texture sample at byte 260 and took the loop back edge. All
10,384 written words matched exactly with no drops, exclusions or
repeat changes. Windows replay of all five programs is pending.

### Early composite downsample

On native Windows AMD, `648649ea01675fc3` produced a quarter of the
expected value at the first failing output. All four initial draws
had discrepancies in the downsample image. WARP and Linux AMD agreed
with the reference. The shader exchanges values horizontally and then
vertically before one pixel in each 2×2 quad writes the mean.

The Windows translation now reads explicit quad lanes for this shader.
Wine keeps the original exchanges. Both AMD hosts matched all 3,600
written words across 12 draws with no dropped inputs. These draws
include individual triangles covering only one pixel of a quad.
The `composite_downsample` example separately covers the full target
with one triangle and varies the source across both axes. All 16
four-channel averages matched on each AMD host.

On the Windows RX 7900 XTX, a 256×256 version of the same input
produced 128×128 outputs per interval. Each interval timed 64 draws
with a UAV barrier after each draw, then checked every output texel.
The original shader failed all 1,441,792 checks across both runs,
including warmups. Explicit reads passed all of them. Each run used
four warmup pairs and 40 measured pairs with alternating order. Reversing
the starting order gave similar median GPU times per draw, 4.71 → 4.81 µs
and 4.72 → 4.82 µs. The median paired increases were 2.16% and 2.10%.

The final Windows path reads lanes 1 and 3 for the horizontal
neighbors. Only lanes 0 and 2 supply row sums to the top-left pixel.
Keep the vertical exchange dynamic. A fixed read from lane 2 produced
half the expected value on the first partial quad and failed every
full-screen check.

Against the first corrected version, the horizontal change reduced
median paired draw time by 0.18–0.22% in four runs of 40 measured
pairs. Both versions passed all 2,883,584 texel checks each. The final
version also matched 18,944 words on 64 Windows draws with no drops.

### Depth-based particle collision

For `8dbbdc8470b9ab03`, ordinary inputs left the particle records
unchanged. Four directed inputs move one through four particles across
unit depth, from Z = 0.9375 to Z = 1.25, with collisions enabled on
surface class zero. Linux AMD changed 5, 10, 15 and 20 words respectively.
Of 50 words, 48 matched exactly and two required float tolerance. No
inputs were dropped across the 12 ordinary and four directed cases.

Run `cargo run -p shader-diff --example particle_collision -- CONTAINER`
to check the active records and their unchanged neighbors. The Windows
and Linux AMD feedback runs agreed across all 48 dispatches.
In the two-particle case both Z values were 0.52439576 on both hosts
and 0.52439564 in the reference. Feeding each path its own particle
records for 12 dispatches preserved the difference of two float32 ULPs.
Resetting the GPU input to the reference records matched exactly from
dispatch two onward. No particle changed again after the first collision.
This establishes persistence only. Repeated impacts during motion and
the cause of the difference remain open.

### Hair G-buffer

Ordinary inputs discarded all pixels for `0ce887704e52e51d` and
`4454eab1bf64eca9`. Four directed draws set the quad mask on strand
zero to 1, 2, 4 and 15. They also give each 12-byte point bounded
half-precision UVs. Linux AMD ran 12 ordinary inputs and the four
directed draws per program. Windows AMD ran the four directed draws
individually. Both hosts wrote 1,166 and 1,210 words respectively.
The initial builds needed float tolerance for 98 and 27 words with
no drops or exclusions.

The first program returned higher RGB on target 2 at 18 pixels.
All used the same strand byte, 63. Running the first directed draw
with every value of this byte on both GPUs gave 33 higher and 33
lower results compared with the float32 reference. The maximum
positive error was 1.18e-6 at byte 7. The largest negative error was
−1.49e-8. The mean error with equal weight per byte was +4.47e-8.
The three channels share one calculation, so they count once here.

The translation now refines both square roots in `sqrt(1 - sqrt(x))`
with one Newton step apiece. Refining only the inner root left 39
results below the reference and none above. Refining both matched
target 2 RGB exactly at every byte value on Windows and Linux AMD
for both shaders, covering 1,792 and 2,048 active pixels respectively.
Run `cargo run -p shader-diff --example hair_material -- CONTAINER`
to reproduce the sweep. This tests the interpreter's float32 model.
The physical console's square root rounding remains unverified.

The updated Linux suite still needed tolerance on 44 and 27 words
respectively in other channels. Both shaders remain conditional.
All four DXIL builds validated. On Linux AMD, 24 measured pairs
after four warmups alternated which version ran first. Each interval
contained 128 draws of the fourth case. Median paired GPU time rose
2.13% and 1.45% respectively. Reversing the starting order gave
1.24% and 1.49% increases.

### Hair visibility

Both `b6df66af105d8b2d` and `edc43d3e658a4b9d` matched exactly on
Linux AMD across 16 inputs each. The four directed inputs project a
horizontal or diagonal segment through either vertex stream into a
four-pixel-wide viewport. The width texture supplies one in its red
channel. Each pass changed 8, 14, 4 and 14 words respectively through
64-bit image atomics. No inputs were dropped and no words were excluded.
Windows replay of this 16-input suite remains pending.

The `hair_visibility` example overlaps 2, 8 or 32 strands at the
same depth on each directed input. All 24 cases matched on both AMD
hosts across four GPU repeats each. The check compares every packed
pixel and requires the highest strand ID to win at least one pixel.
The 32-strand cases produced winning low words of 497 and 499 for
the first and second streams respectively.

### CPU occlusion depth pyramids

The original four inputs dropped 18 of 48 runs across twelve shaders.
A zero output extent could produce an infinite scale and an inclusive
loop bound of `0xffffffff`. Keep output dimensions valid and add four
cases using the CPU texture dimensions. With these inputs, eleven
previously exact verdicts and one conditional verdict needed a closer look.

On Linux AMD the eight inputs per shader exposed 577 differing depth
words, 441 lower and 136 higher. Of these, 77 missed by more than 0.001.
For `b7ce97cc1bcf6e5b` on seed 2 the reference wrote 1 and the
translation wrote about 0.2135. Refining the reciprocal and preserving
the fused operations fixed all 29,768 compared words. This is a depth
and texel selection correction independent of half rounding.

The extended replay matched all 270,705 words over 816 inputs with no
drops or exclusions. All twelve DXIL modules validated. Across 1,152
paired timings on four directed inputs, median dispatch cost rose 4.6%.
Omitting the precision protection cost 4.4% over baseline in a separate
run. Keep the protection given the small timing difference. Windows
counts still reflect the earlier build pending replay.

### Meshlet depth pyramid

The current and previous transforms in `4fb416369fc50b6e` and
`104640cfaf62c06c` both exposed a missing mip clamp. A directed
64-pixel viewport with two depth levels retained two meshlets in
the reference but only one on Linux AMD. At 2,048 pixels the same
test retained four and one respectively.

The translator now clamps the mip to the last level of the view before
querying dimensions and loading the gather quad. The interpreter reads
the four texels at the specified integral level and applies offsets in
that level's texels. It refuses fractional levels. The verifier also
bounds the packed list key against both the key table and counter buffer.

Both Linux AMD programs matched exactly on 41 written words each over
12 ordinary and four directed inputs, with no drops or exclusions.
Counts also agreed for nine viewport sizes from 8 through 2,048 pixels.
Windows AMD also matched all 41 words on `104640cfaf62c06c`.
Replay of `4fb416369fc50b6e` remains pending.

On Linux AMD the extra dimensions query had no consistent timing cost
on the one-group test. For the 16- and 32-pixel viewports, old and new
lists and counters were identical. Each timed interval contained 48
dispatches with UAV barriers. Each starting order included 32 measured
pairs per viewport after four warmup pairs, alternating dispatch order.

| Program | Median paired GPU time change | Reversed starting order |
| --- | ---: | ---: |
| `104640cfaf62c06c` | −0.23% | +0.24% |
| `4fb416369fc50b6e` | −0.15% | +0.19% |

### Radial wind feedback

Both AMD hosts ran `cc7b23cc0b6a8eba` on 16 inputs without drops. Four
directed boxes admitted 1, 8, 27 and 64 cells. Of 400 written words,
33 matched only within tolerance. None were excluded.

The `aero_wake_feedback` example repeats each input 64 times. Each
path reads its own field. Another host run starts each step from the
reference field. The first two boxes matched throughout. For the larger
boxes, the largest total error was 9.54e-7 and the largest inherited
component was 4.77e-7. At step 32 the reset control matched exactly,
while 3 and 9 components respectively remained lower on the feedback
path. Both matched from step 36 through step 64 as the field saturated.
This is transient accumulation. It remains conditional.

For the 64-cell case a scalar replay reproduced all 378 differing
component pairs in the first 32 steps. It used the next smaller float32
than the interpreter's reciprocal square root at squared distances
12.75 and 26.75, leaving all other inputs alone. The active path uses
`v_rsq_f32` at byte 636 and writes a float32 volume. Half rounding
cannot correct this difference. The Windows and Linux feedback logs
matched across all 256 steps. Console hardware rounding remains unverified.

### WaterSim particle generation

The four directed inputs for `1ca2cb0b96ae8daf` each enable all four
classes for 32 candidates. They produced 13, 8, 5 and 6 records on
Linux AMD. All four inputs originally failed. The ranges, counters
and unused tails agreed. Before the fix, with device sampling, 17 of 32
records had different integer seeds at byte 32. With software sampling all 32
seeds differed. Comparisons here use the original record order.

The console computes the seed using fractional parts, products and
fused operations on X and Y followed by conversion to integer at byte
5692. Run `cargo run -p shader-diff --example water_particle_seed -- CONTAINER`
to expose X and Y before displacement. This checks that changing the
position export leaves all seeds and other particle attributes intact.

On Linux AMD, replaying the console hash from each side's own coordinates
reproduced all 32 reference seeds and 24 GPU seeds. The compiled GPU
instructions factored a shared multiplier out of the fused operations
at bytes 5648 and 5660. Replaying that factored expression reproduced
all 32 GPU seeds. Two records had identical X and Y in both paths but
different seeds.

The first fix marked float32 multiply-adds precise under Wine and restored the
console hash for all 32 GPU inputs. With device sampling, six particles
still had different input positions and seeds. The first three directed
inputs then failed on 2, 1 and 3 words respectively. The fourth matches
within tolerance on all 75 written words. With software sampling
all 32 positions and seeds differed. For example,
in the third directed input the first particle reached byte 3744 with
the same squared length (`0x3f9669c7`) on both paths. The reciprocal
square root was `0x3f6c285b` in the interpreter and `0x3f6c285a` on
Linux AMD. The Y coordinate entering the hash differed by one float32
ULP. Console hardware rounding remains unverified.

On native Windows AMD the original build reproduced the hash on all
32 GPU inputs. Forcing precise multiply-adds introduced nine hash
errors. A scalar replay rounding each multiply and add separately
reproduced all nine. The Windows path keeps the original instructions.
With device sampling, 22 records had different input coordinates and
17 had different seeds. These discrepancies remain unresolved.

Both DXIL builds validated. Linux AMD timings included eight dispatches
with UAV barriers per interval. The first and third cases appended 104
and 40 records per interval respectively. After four warmup pairs,
32 pairs alternated execution order. The median paired timing changes
were −0.22% and 0.00% respectively. Reversing the starting order gave
−0.18% and +0.04%. These measurements show no consistent speedup.

#### WaterSim coordinate correction on Linux AMD

At bytes 2304 and 2348 the shader computes log2 before raising two
values to the power 1.5. In the first directed case, particles 11
and 12 both had identical input values on the two paths. The GPU
logarithm at byte 2304 was one float lower for each. Subtraction and
hashing turned small coordinate differences into different integers.

The Wine rule for this shader now refines the reciprocals used for
coordinates and interpolation and two inverse lengths. It reduces the
logarithm and exponential arguments before polynomial evaluation,
rounding separately at the original instructions. Only the last three
multiply-adds of each polynomial use double precision. WaterSim seeds
at byte 32 are compared as integers. A trial that passed the loose
comparison returned 29631 where the reference returned 28543.

With the device sampler, all 32 input coordinate pairs and seeds matched.
The extended `water_particle_seed` example checked the seed fields
of 543 more records in 64 additional worlds using the original stores.
The previous shader missed 122 of these seeds. The corrected shader
matched all 543. The four original software-sampler controls still
differed on all 32 seeds. The GPU hash matched its own inputs on both
sampler settings. The archive run covered 16 inputs and 396 written
words with nine float checks, two exclusions and no drops or unstable
words. Keep the Linux result conditional. This is a test of independent
particle emissions. It does not measure drift over a particle's lifetime.

DXIL validation passed. Across 384 alternating pairs of eight dispatches
with UAV barriers on cases 1 and 3, the median paired time increased
8.75% over the previous precise hash. Evaluating the entire polynomial in
double precision cost 20.25% on the same test. Float-only evaluation
still produced incorrect seeds. The extra cost addresses integer errors
in this shader. The initial native Windows path is evaluated below.

#### WaterSim coordinate correction on Windows AMD

The Windows device sampler exposed 22 differing input coordinate pairs
in 32 records. These changed 17 integer seeds, including eight on the
first directed input. Another 311 of 543 seeds differed on 64 further
worlds. The GPU hash agreed with a scalar replay of its own inputs.
Reusing the Wine binary on Windows produced 13 hash errors even on
its own inputs. Preserving only the hash with wide multiply-adds while
marking earlier operations precise missed 31 of 32 and 425 of 543 seeds.

The first Windows correction used the coordinate refinements with wide reciprocal
and inverse length corrections. It kept guest multiply-adds wide
through byte 5696 and rounded at each guest instruction. All 32 input
pairs and seeds and the 543 further seeds matched with device sampling.
The software-sampler control still differed on all 32 seeds. The archive
run compared 396 words across 16 inputs, with 22 float checks, two
exclusions and no drops or host variation. Wine emitted identical
binaries before and after for both the shader and the coordinate probe.

Across 32 alternating pairs after four warmups, median paired GPU
time rose 160.83% and 182.72% on directed inputs 1 and 3 respectively.
Each interval issued eight dispatches with UAV barriers, appending
104 and 40 records respectively. These costs apply to this kernel
alone.

The first optimized Windows shader left native multiply-adds available
outside the position calculations at bytes 2588–2808 and 3860–4088.
Widening just these 19 operations matched all 32 coordinate pairs and
all 575 device-sampled seeds. The 16-input archive run needed ten
float checks across 396 written words with two exclusions. Wine emitted
the same original and probe binaries as before. With the same paired
timing procedure, costs over the uncorrected shader fell to 32.14%
and 33.57%. Median times for eight dispatches were 133.08 and 138.44
microseconds, down from 263.98 and 294.36 in the first correction.

The current Windows shader widens only the multiply-adds at bytes
2612 and 3940. It matched the same 575 seeds and 832 more from 128
additional inputs. The archive run retained ten float checks across
396 words. Against the 19-operation version, median paired GPU time
fell 6.57% and 8.79% on inputs 1 and 3. The new medians were 137.80
and 126.42 microseconds for eight dispatches. These independent
inputs do not measure error accumulation across frames.

### WaterSim particle emission

Linux AMD completed 16 inputs apiece for `c6a4ca484a40cc64` and
`fd6e1cbec58e93a9` with no drops. The four directed cases produced
2, 98, 108 and 3 particles on each. The primary append-order verdict
covers 2,533 written words per program. A multiset of words can hide
differences within a particle, so the `water_emit` example also pairs
whole 48-byte records by unique horizontal position. Both programs have
the same instruction sequence, so these are correlated measurements.

The counters, unused tail and all fields except height matched exactly.
With the verifier's usual device sampler, four of 211 heights were lower,
by at most 0.009482. With software filtering in the reference, 64 heights
changed and one exceeded tolerance by producing a difference of 0.248634.
This comparison depends on the sampler. Actual console filtering remains
unverified.

Varying the frame seed of the third case 64 more times with the device
sampler produced 6,718 records per program. Of these, 185 heights were
higher and 158 lower. Mean signed error was −0.00000161 and maximum
absolute error was 0.015605, all within the relative or absolute tolerance.
Keep both results conditional for ordering and sampling. Independent
frame seeds do not test downstream accumulation. On Windows AMD,
both programs matched under the append-order rule on 16 inputs each
with zero drops. Windows whole-record checks found the same counts
for both programs, including 185 higher and 158 lower over 6,718
records apiece. The maximum absolute error with the device sampler
was 0.015607 and no heights exceeded tolerance. The software control
had one outlier per program in 211 records, with error 0.262965.

### Vegetation spawn lists

Both Linux AMD passes completed twelve ordinary and four directed inputs
without drops. The directed cases cover one hit, four hits after an
existing prefix, alternating hits and misses, and a full list at 2,048.
They wrote 15, 51, 51 and 3 words respectively in each pass. All three
counter words matched even when the list was full. Windows AMD reproduced both
16-input results in the table. The extended replay below used Linux AMD.

| Program | Written words | Excluded | Within tolerance only |
| --- | ---: | ---: | ---: |
| `6d5e8adf383092f1` line | 123 | 3 | 0 |
| `e75ab410050ae3e0` oriented box | 120 | 0 | 10 |

The three exclusions came from ordinary line inputs. For the oriented
box, run the `vegetation_append` example with its container. Across
eight consecutive dispatches each side preserved the existing records
and appended the same four records each time. The counters agreed.
This tests append behavior only. Downstream use of the directions
could still propagate the difference.

Across 1,024 additional random seeds and 4,096 records, only the three
direction fields differed. The largest absolute error was 1.49e-7.
Mean host minus console errors were +2.07e-11, +9.71e-11 and −2.31e-9.
Mean changes in absolute value were −7.10e-9, −6.77e-9 and −2.31e-9.
Keep the box pass conditional for this small downward shift. The
direction calculation uses sine, cosine and square root in float32.
The half conversion exception does not apply.

### Hair tile classification

When both nonempty halves of a tile choose the same class,
`bfad8c6743ac5977` uses one atomic add of two and writes the left
and right tags to consecutive slots. Different classes and single
halves keep the original calls. Both builds matched all 20 written
words across 16 Linux AMD inputs. The two heap sizes produced identical
binaries. Windows AMD also matched the 20 words exactly, with no
drops or exclusions. WARP reordered two slots and preserved the records.

Synthetic Linux AMD runs checked the sorted class and tag of every
half tile over eight dispatches per interval. At 1920 by 1080, two
runs with 60 and 40 alternating timed pairs after warmup gave these
median paired reductions in GPU time.

| Input | First run | Second run |
| --- | ---: | ---: |
| Empty | −0.16% | 0.08% |
| All tiles, one class | 7.37% | 7.36% |
| Every tenth tile occupied | 2.44% | 2.38% |
| Different classes within each tile | 0.12% | 0.17% |
| Three quarters occupied, two classes | 7.23% | 7.18% |

The three cases using paired reservations won every timed pair at
1920 by 1080. A 1920 by 1079 edge check gave 7.34%, 2.36% and 7.20%
for those cases. Smaller grids varied more. At 768 by 432 the sparse
case ranged from 15.87% slower to 1.77% faster across three runs.
At 257 by 143 it was 4.46% faster and split classes were 0.63% slower.

### Underwater mask tile classification

For `d3c330847c597f3c` and `ecbdc68c0c21db6f`, waves whose active
lanes select the same class reserve consecutive slots with one atomic
add on grids larger than 32 tiles. Each lane adds its active prefix.
Mixed waves and smaller grids keep individual adds. On Linux AMD
12 inputs per shader retained the reference multisets with no drops
or exclusions. The 224 and 248 differing append slots keep the results
conditional. The bounds-check shader also varied on 248 words across
runs. Windows reproduced both multisets on all 12 inputs per shader.
The timings below cover Linux AMD only.

At 120 by 68 tiles, three Linux AMD runs each used 40 alternating
pairs after two warm-up pairs. Each timestamp interval covered eight
dispatches with UAV barriers. These are median paired reductions in
GPU time over the previous replacements. The eight-record case won
only 64 and 71 of 120 pairs respectively.

| Synthetic input | Ordinary | Bounds check |
| --- | ---: | ---: |
| Empty volume list | 38.65% | 37.27% |
| One volume, mode 1 | 27.57% | 27.86% |
| One volume, mode 0 | 18.23% | 17.94% |
| Eight volumes, mode 1 | 4.22% | 3.44% |

The 3 by 3 control cost up to 1.05% more and the 17 by 481 stress
grid up to 1.30% more. All five grids, including 127 by 63 and 128
by 64, preserved the sorted tile records within each class. Each
eight-dispatch batch contained eight copies of every tile and all
four channels agreed. The benchmark uses 16 bytes per tile record
and room for every tile in each class on every dispatch. Discard
earlier runs that allocated four bytes per record.

### Underwater mask triangles

Four directed inputs submit one or two triangles with an identity
transform, visible bounds and room for four output records. Each size
runs with direct vertices and with indices. The meshlet variant reads
packed seven-bit triangle indices and a 16-bit vertex map.

Both passes matched on compared words on Linux AMD with 16 inputs
and zero drops apiece. Separate replay of the four directed inputs
confirmed zero exclusions, zero tolerance matches and stable repeats
on each. All exclusions came from the twelve ordinary inputs. Windows
AMD matched both 16-input results with the same exclusion counts.

| Program | Index source | Written words | Excluded | Words in directed replay |
| --- | --- | ---: | ---: | ---: |
| `3d828e61f0b6bddd` | Meshlet | 88 | 7 | 81 |
| `9ba86fa7dcb9f314` | Index buffer | 86 | 4 | 83 |

### Water tessellation jobs

Five Linux AMD passes previously produced no comparable output. Random
region links could form cycles and floating-point bit patterns in the
76-word headers could request over a billion jobs. The verifier now
uses a finite chain of region records and caps glue jobs at 256 and
secondary jobs at four, preserving smaller counts. Directed inputs
exercise one glue job or one to four subdivision jobs.

Each pass matched exactly on the compared words across twelve ordinary
and four directed inputs, with zero drops. Windows replay remains pending.
The caps limit coverage of large workloads and leave runtime code unchanged.

| Program | Pass | Compared words |
| --- | --- | ---: |
| `26815466213f68f9` | Glue without diagonal cracking | 675 |
| `94d6166050773465` | Primary scan | 179 |
| `99c2faa90e9ef19e` | Glue | 675 |
| `c309eb1b2234e63c` | Finest secondary jobs | 1,037 |
| `de0d2103f217616e` | Finest scan | 1,098 |

### Hair resolve and cascade shadow tiles

All four programs previously wrote no comparable words in the Linux
AMD sweep. Each replay below retained the twelve ordinary seeds and
added four directed inputs. The hair resolve inputs select a single
8×8 tile in the fourth list, with empty pixels interspersed among
visible records. The cascade inputs select the origin tile from the
first list and clip it to a 4×4 viewport. The verifier uses seeds with
defined sample coordinates for the directed cascade inputs.

| Program | Usable inputs | Dropped | Written words | Float tolerance only |
| --- | ---: | ---: | ---: | ---: |
| `738350c1a01b713a` hair resolve | 16 | 0 | 1,904 | 104 |
| `1d44a723bdebbf27` hair alpha shadow | 15 | 1 | 288 | 0 |
| `be6ce5d849d51127` cascade CB | 16 | 0 | 272 | 0 |
| `d7db57731ada919b` cascade alpha | 16 | 0 | 376 | 4 |

There were no excluded words or changes across repeat dispatches.
The dropped hair alpha input also dropped in the ordinary sweep.
Windows replay is pending.

Run `cargo run -p shader-diff --example tile_feedback -- HAIR ALPHA`
with the unpacked hair resolve and cascade alpha containers. Each
directed input runs eight times. The interpreter and GPU each retain
their own output textures. A second GPU dispatch starts from the
current interpreter state to measure inherited differences. The
reference uses the device sampler, as in the archive comparison.

| Linux AMD output | Higher | Lower | Peak absolute error |
| --- | ---: | ---: | ---: |
| Hair table 1 entry 10 | 25 | 16 | 1.79e-7 |
| Hair table 1 entry 11 | 0 | 21 | 6.56e-7 |
| Hair table 1 entry 12 | 0 | 42 | 5.96e-8 |
| Cascade table 0 entry 63 | 0 | 4 | 1.19e-7 |

These counts cover the first dispatch of each input. Every subsequent
step reproduced the counts, signed sums and peaks. All 352 output
texture comparisons against the reset GPU runs were byte-identical.
Keep both results conditional. Each row with exclusively downward
changes comes from one tile, with repeated values across pixels or
channels. Other passes consuming these textures remain untested.

### Entity fire resolve

The scalar kernel `da903250b26c2b55` and vector kernel `e9067a02d77c7de4`
previously left the entire output unchanged on both hosts. Random list
links could cycle, and some mask textures lacked the blue channel sampled
by the kernel. The verifier now terminates the per-instance list and
adds two lit tiles based on layouts 13 and 22. Each tile has a single
emitter, a constant mask and a single lighting cascade.

On Linux AMD, four ordinary seeds and both directed tiles ran for each
kernel with zero drops. All 119 changed scalar output words and 320
changed vector output words matched exactly across host runs and against
the interpreter. These inputs exercise a single dispatch. They provide
no evidence about feedback across frames. Windows retains the previous
no-coverage verdict pending replay.

### Star projection and twinkle

In `6e750a37b1da6949`, the reciprocal at 0x250 in seed 3 differed by
one ULP. The shader multiplies a sine by about 43,758 and takes the
fractional part at 0x2f8. The resulting phase changed the color at
word 31 from 0.72557 to 0.38369 on Linux. Changing the sine alone
left the reciprocal error in place. On Windows a multiply-add at
0x218 could also round differently.

Commit `716a4a15` refines the inverse lengths and reciprocal and
evaluates the hash sine on a quarter turn. Wine uses compensated
float operations. Native Windows AMD uses double intermediates
through projection because marking FMad precise still allowed a
split product and sum. Leaving the projection at its original
precision changed positions on 65 of 128 Windows inputs.

Both hosts wrote 135,168 words across 128 inputs with no drops,
exclusions or differences between host repeats. Float tolerance
covered 12,118 words on Windows and 9,434 on Linux. The largest
absolute RGB error fell from 1.619 to 0.000000954 on Windows and
from 1.541 to 0.00431 on Linux. Of 36,864 channels, 4,922 increased
and 7,196 decreased on Windows. On Linux 3,316 increased and 6,118
decreased. Keep this conditional. The draws were independent and
the signs were uneven. No half rounding rule changed.

Commit `6188ec33` preserves the complete Windows output buffers
on the same 128 inputs while using double Fma for projection.
The [paired draw timings](shader-translation-benchmark.md#star-vertex-shader-on-amd)
improved by 10.89% on the RX 7900 XTX. Wine emitted identical
DXIL. This leaves the original conditional comparison in place.

### Windows mesh shader sweep

Of 1,233 additional mesh programs, 981 matched on compared words,
207 needed RTZ and 45 needed float tolerance as their primary rule.
376 programs dropped at least one input. This count uses the leading
seed summary. The secondary rule counts can include a zero dropped
field even when some inputs faulted before comparison.

Four more WARP allocation failures under the 1 GiB limit produced
results when each seed ran separately. Keep them conditional given
the dropped inputs and exclusions. The table counts changed words
written by the host. Excluded words are reported separately.

| Program | Compared inputs | Dropped inputs | Written | Excluded | Float tolerance | RTZ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `9087520fdbab22ca` | 3 | 1 | 3,820 | 28,670 | 91 | 0 |
| `946fae0d463a32e4` | 2 | 2 | 14,342 | 22,336 | 132 | 2,656 |
| `986f6327f37170a9` | 1 | 4 | 7,110 | 4,849 | 627 | 1,045 |
| `988d6ba3639fd7d2` | 3 | 1 | 8,399 | 30,879 | 204 | 620 |

Seed 5 supplied the comparison for `986f6327f37170a9` after seeds
1–4 faulted at 0x4f0. The remaining WARP retry, `9034cbb5569347cd`,
is outside these totals.

The first 912 additional mesh programs included 908 exact results on
compared words and four position-only transforms that needed float
tolerance on 918 words in total. 279 programs dropped at least one
input, including 62 that dropped four and compared one. These independent draws do not test feedback.
Five WARP allocation failures under the 1 GiB job limit matched on
compared words after retrying in smaller batches. The counts include
only the successful retries. The first two retries also reproduced
their results using the full read-only mapped archive. For
`d189e0115f5061cc`, each input ran in a separate process. The first
three inputs faulted in the reference at 0x410. Seed 4 matched on
compared words and still excluded 7,815 words.

### Additional alpha prepass inputs

The first 373 Linux results in the atomic regression sweep expanded
coverage on 217 programs without increasing the dropped input count.
Sixteen pedestrian alpha prepasses previously exact on four inputs
became conditional on five. Fourteen needed RTZ and two needed float
tolerance. Together they used the RTZ rule on 54 words and float
tolerance on 14. No words varied on repeat or were excluded in these
16 programs. The pre-change verifier produced identical reports on
the same five inputs. Their Windows results still cover four inputs.

Thirty other programs moved from float tolerance to RTZ as the primary
rule. These observations do not measure accumulation over frames.

Through result 648, another 81 programs gained inputs without increasing
drops. Five more alpha prepasses needed RTZ on a total of 47 words.
The stricter pixel comparison reproduced these counts. Three of the
five programs dropped one input each in the sweep. Keep RTZ here.
These draws do not feed their outputs into subsequent draws.

Through result 808, another 72 programs gained inputs. Four more
alpha prepasses needed the RTZ rule on 56 words, including two
breakable glass variants. All four reproduced with the strict pixel
check, without dropped inputs or excluded words.

The completed 996-program sweep added 58 more results with more
inputs and no increase in drops. Ten previously exact alpha prepasses
showed differences across the sweep and follow-up runs. Nine needed
RTZ and one needed float tolerance. The retained comparisons used RTZ
on 121 words and float tolerance on 20, with 22 dropped inputs and
no exclusions or unstable words.

Two fire spatter variants (`d86208f30f173916` and `c89065c65f0d4aef`)
each needed RTZ on 24 words in the three usable sweep inputs. Each
dropped seven inputs. The 12-seed replay matched on eight inputs and
dropped five. At 16 seeds both again needed RTZ, each on four words out
of 297 written across 12 usable inputs with five drops. These runs provide no evidence of accumulation.

### Heat haze gradients

Run `cargo run -p shader-diff --example heat_haze -- CONTAINER`
for either apply pass below. At column 3, row 6 (direct) and row 4
(indirect), the first three lanes of a quad can skip all six dependent
texture samples. Reading an inactive lane on the host then gives an
undefined coordinate. The translation now uses the active ballot to
select zero for missing coordinates, matching the interpreter in these
cases. This is a choice for otherwise undefined inputs. The console's
initial register contents have not been measured.

On Linux AMD, all eight neighbor masks matched for each selected
word. The direct case with three missing neighbors changed from
2.0639403 to 0.09631322. The indirect case changed from zero to
0.29611784. Both were outside tolerance before the fix. Both shaders
remain conditional over 16 archive inputs each. None were dropped
and no compared results varied between repeats.

| Program | Words written | Float tolerance | Excluded | Median GPU time change |
| --- | ---: | ---: | ---: | ---: |
| `2c2075d881142585` direct | 6,217 | 439 | 853 | +0.62% |
| `731a39171b568298` indirect | 5,366 | 637 | 386 | +0.33% |

Each timing used 200 alternating pairs on four inputs. Redirecting
reads to a live lane before selecting zero cost about 28% on each
shader. Keeping fixed source indices and selecting the result gave
the same verdicts with the smaller cost above. Both builds validated
as DXIL. Windows AMD replay of the fix is pending.

### Diffusion downscale with a zero dimension

In the original Linux AMD run of `4edee813f2d43b22`,
seeds 3 and 10 supplied zero height in root constant 3. Seed 8 supplied
zero width in constant 2. Taking the reciprocal introduced infinities
and NaNs into the sample coordinates. In a diagnostic, replacing just
the zero dimension on each of these three inputs with 1, 2, 3, 4, 7,
8, 16, 32, 54, 100 or 1024 gave exact agreement. At 4096 three words
needed float tolerance. Each size covered 1,088 written words without
drops or exclusions.

The verifier now raises only zero extents to one after generating the
root constants. The two offsets can still be zero. Seeds 3, 8 and 10
matched exactly. Across 96 Linux AMD seeds, 27,009 words were written
with no dropped inputs, exclusions or unstable GPU results. Of 1,639
words within float tolerance, 1,189 were lower on the GPU and 450
higher. Magnitude decreased on 1,200. Keep this conditional and review
the directional imbalance. These independent dispatches do not test
feedback. The original zero-extent mismatch remains reproducible with
the old generator. Windows AMD matched conditionally over four draws,
with 31 float checks in 760 words and no drops or exclusions.

### Temporal static alpha

On Windows AMD the original `efbcf9dafcf131b4` differed in 38 words on
seeds 2 through 4. In pixel 10 on seed 2, alpha was 0.06722781 instead
of 0.11107476 in both targets. The calculation uses the maximum of
nine loads at offsets 0x424 through 0x49c. Returning zero explicitly
for negative coordinates on those loads cleared the discrepancies.
Checking both upper and lower bounds produced the same 16-input Windows
report. The selected version avoids the texture size query.

With the edge fix alone, 16 inputs on Windows AMD needed 1,086 float
checks and Linux AMD needed 1,090. Both had nine higher and 71 lower
alpha results on the first target, with signed sum −1.42e−6. The two
targets carrying alpha duplicate the same calculation.

The shader now refines all 11 reciprocals, including nine sample
weights, their normalization and the final alpha calculation. Half
rounding is unchanged. Windows AMD matched all 9,216 words on 16 inputs.
Linux AMD matched all 55,296 on 96 inputs. Neither replay had dropped
inputs, unstable words or exclusions. These are independent inputs.

The 96-input Linux comparison used the same seeds in each run.
The alpha-only correction removed all 535 alpha differences per
target but left a signed red error sum of +0.0674 on the first target.

| Reciprocal refinement | Words needing float checks | First target alpha low / high | Paired median draw time change |
| --- | ---: | ---: | ---: |
| None | 7,166 | 390 / 145 | Baseline |
| Alpha only at 0x4c8 | 6,096 | 0 / 0 | +0.16 µs (+0.64%) |
| All 11 sites | 0 | 0 / 0 | +1.28 µs (+5.07%) |

Each timing comparison used two sets of 80 alternating pairs after
six warmups per set, with eight instances per draw on seeds 1–4.
All three DXIL variants validated. Keep the full correction for color
accuracy. The timings describe this synthetic draw on Linux AMD.

### Bloom weights

Both AMD devices previously disagreed with the interpreter in word
159 on seed 3 for `c50fa56473d9f0cc`. The 13-tap filter computes a
reciprocal weight for each sample at offset `0x14c`. A single
refinement there fixed the cancellation error in the fourth channel.
Over 96 Linux AMD draws the original produced 353 low and 200 high
words, with a signed sum of -1.94e-5 and a magnitude change of -2.28e-5.
After refinement all 24,576 color words matched bit for bit. The
24-input archive check also matched all 6,144 changed words with no
drops or exclusions. The new DXIL validated. Windows AMD matched all
12,288 words over 48 inputs, with no drops, exclusions or unstable words.

Using the synthetic draw setup below, the median paired draw time rose
3.55% across 160 pairs. The corrected draw was slower in 97 pairs.
The Karis variants use their original arithmetic.

### Dissolve coverage

On December 15 both Windows AMD dissolve draws matched the Linux
written counts across 32 inputs each without drops or exclusions.
The YUVA draw had matched exactly on four inputs. Comparing the
individual finite differences on all 32 shows a shift toward zero.

| Variant | Written words | Float differences | Smaller magnitude by RGB channel | Largest absolute error |
| --- | ---: | ---: | --- | ---: |
| ICtCpA `007e40d70587a1b1` | 884 | 107 | 42/47, 46/46, 12/14 | 0.875 |
| YUVA `01fa5b1074b01cb5` | 1,468 | 105 | 37/54, 22/28, 17/23 | 4.77e-7 |

The ICtCpA outlier was 1,631,666.375 versus 1,631,665.5 at word 196
on input 4, seven f32 steps. YUVA word 49 on input 9 differed by
254 steps near −0.00153, an absolute error of 2.96e-8. The samples
within each draw share inputs. Keep both cases conditional while
investigating the bias. These draws did not feed outputs back.

Three further Windows baselines matched the Linux written counts
across 32 inputs each without drops. Single RGBA differed on 118 of
1,264 words, array RGBA on 343 of 1,860 and YYYA on 222 of 1,436.

In a Windows diagnostic, one f32 Newton step on the reciprocal
reduced the ICtCpA discrepancies to the single outlier above and
made YUVA, single RGBA, array RGBA and YYYA exact. Across all five
variants, 895 differing words fell to one of 6,912. Each draw covered
32 inputs without drops. The wider reciprocal diagnostic
also left that same ICtCpA outlier on the first pair. On input 4
the intermediate values agreed at byte 0x280 and diverged by
byte 0x318. These diagnostic runs are excluded from the totals.

The default translator now refines the reciprocal in these five
programs. Each AMD device compared 6,912 written words on the same
32 inputs per shader. The Windows float differences fell from 895
to one, and Linux from 872 to one. The four exact results and the
conditional ICtCpA result are included above. The ICtCpA outlier
does not test accumulation.

For pixel 49 of input 4 on Windows, the three reciprocals matched
at byte 0x2d0. The two base-2 logarithms at 0x2dc and 0x2f4
rounded one f32 step below the reference. Their inputs were
`3fe07a83` and `40eddf72`. The reference returned `3f4f7898`
and `40393810` while Windows returned `3f4f7897` and `4039380f`.
The subsequent multiplication and exponentiation widened the gap.

The timing comparison used 80 alternating pairs per shader after
four warmup pairs. Each interval covered an eight-instance draw.
Changes below are median paired GPU time changes for the correction.

| Variant | Windows | Linux |
| --- | ---: | ---: |
| ICtCpA | +2.52% | +1.98% |
| YUVA | +0.21% | +0.02% |
| Single RGBA | 0.00% | −0.04% |
| Array RGBA | +0.21% | +0.04% |
| YYYA | +0.49% | +0.89% |

Replaying 60 Linux pixel programs whose changed-word counts disagreed
identified three dissolve failures on the first four inputs. Extending
all five footage dissolve variants to 12 inputs exposed two more.
Each compares the fractional part of 127507 times a cosine against
a threshold. On all five first failures the input angle and threshold
matched bit for bit. Cosines differed by one to seven f32 steps. On
`5214cf552d1db684`, seed 1, pixel 47, the fraction went from
0.001953125 to 0.99609375. For a probe of the original translation
use `--seed 1 --probe f8,100,104,114,118 --probe-pixel 47` with
`--card-wide` and the key as the filter.

RADV generated two multiplies to convert turns to radians and back
before the cosine. The five translations now evaluate a compensated
polynomial in turns. The table gives the original coverage failures
against the interpreter on Linux AMD for seeds 1 through 96. Extra and
missing count individual pixels across all draws. Corrected coverage
matched on all 30,720 pixels, with no inputs dropped. All five DXIL
containers validated.

| Key | First failing seed | First pixel (zero-based) | Extra | Missing | Median draw time change |
| --- | ---: | ---: | ---: | ---: | ---: |
| `1136c06c01ccc8d2` | 10 | 53 | 11 | 14 | +28.3% |
| `5214cf552d1db684` | 1 | 47 | 14 | 18 | +24.2% |
| `01fa5b1074b01cb5` | 1 | 48 | 17 | 27 | +17.6% |
| `91a682a820e3c128` | 2 | 31 | 10 | 16 | +22.3% |
| `007e40d70587a1b1` | 4 | 46 | 12 | 5 | +21.0% |

GPU timestamps bracketed eight instances of the verifier triangles
on 512×512 targets, alternating order across 80 measured pairs per key
and cycling inputs 1–4. Compensating two leading terms saved 3.6–7.8%
against compensating four in a separate paired run. The table compares
the two-term correction with the original. These synthetic timings
do not measure frame time.

The full color comparison on 32 inputs per shader used float tolerance
on 872 of 6,912 changed words. All five remain conditional. The
interpreter computes cosine in f64 and rounds to f32. A console capture
would be needed to establish the native cosine at these thresholds.

This targeted replay does not rule out equal-count substitutions in
other pixel programs. The Windows table still uses earlier results.

## How to inspect the evidence

Run the same archive, build and flags on both devices for a controlled
comparison. Use the inventory and two shader-diff resume files.

```sh
python3 tools/shader_report.py inventory.tsv windows.tsv linux.tsv --audit audit.tsv
```

The report still exits with status 1 unless every key is equal on both.
Each audit row identifies a shader, device, primary verdict and review
question. Blank counters mean unknown. Older results lack secondary rule
counts. The name-based feedback hint can miss consumers in other passes.
Trace the actual resource bindings before clearing a feedback risk.

New hardware comparisons record rule counts and sums for changed, finite
whole float pixel components by zero-based target and channel. They omit
packed halves, integer outputs and untyped buffer writes. For host value
`h` and interpreter reference `r`, signed sums use `h - r`, absolute sums
use `abs(h - r)` and magnitude sums use `abs(h) - abs(r)`. Up and down count
changed samples. A few large errors can outweigh many small ones. Keep
channels, seeds and devices separate before aggregating. Neither counts
nor sums alone prove unbiasedness.

## Follow-up on feedback candidates

Run each seed from 5 through 16 separately with a fresh resume file for
each seed and device, using `--card-wide --seed N --filter "54931885cd9c4a97|a4dc30a46faa0931"`.
All 48 runs were within float tolerance or alternate rounding with zero
dropped inputs. These are sums over the twelve inputs per device.

| Shader and target.component | AMD host | Up | Down | Signed | Absolute | Magnitude |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| PS_JustExposure 0.3 | Windows | 6 | 196 | -4.305e-6 | 4.543e-6 | -4.305e-6 |
| PS_JustExposure 0.3 | Linux | 6 | 195 | -4.245e-6 | 4.483e-6 | -4.245e-6 |
| PS_Temporal 0.2 | Windows | 49 | 47 | +1.137e-4 | 1.166e-4 | -1.027e-4 |
| PS_Temporal 0.2 | Linux | 49 | 47 | +1.136e-4 | 1.166e-4 | -1.028e-4 |

Exposure component 0.3 had negative signed error summed within every seed
on both devices. Temporal component 0.2 shows why balanced counts can hide
an effect. Keep both under review. To check accumulation, replay a sequence
with each path consuming its own previous output and compare against a
control that resets both histories to the same reference each frame.
Independent synthetic draws cannot establish in-game drift.

### First divergence in PS_JustExposure

On Linux AMD, repeat the twelve separate seeds above for this shader alone
with the following probe list. The offsets are hexadecimal instruction
addresses. Each probe exports one register into all four channels, so count
channel 0 only.

```sh
--probe 80:v5,80:v6,80:v7,94:v0,9c:v1,a0:v2,a4:v0,ac:v1,b0:v2,b4:v0,c0:v1,c4:v2,c8:v0,cc:v1,d0:v3,d4:v0,d8:v1,e8:v2,100:v3,108:v10
```

The first 13 probes were equal in all 12 runs, through the sample,
interpolated multiplier, products and clamp. The first discrepancies
appear at the three `v_log_f32` operations. Relative to the interpreter,
the host gave 123 lower and one higher value at 0xcc, 200 lower and four
higher at 0xd0, and 61 lower and none higher at 0xd4. These operations
precede the half conversions. The interpreter uses a high-precision
logarithm rounded to float. These measurements do not establish how the
original console hardware approximates the logarithm or whether the
difference carries into another frame.

Four constant-texture controls (0.0123, 0.375, 0.5 and 1.0 in the synthetic
float textures) retained the downward shift in component 0.3 on both AMD hosts.
The respective lower/higher counts were 213/2, 156/1, 136/0 and 147/1,
over 768 samples per control.

## Octa projection and register selection

The vertex variants use byte 52 of the constants at table 1 entry 11
(entry 13 for Forward) to select a basis vector. Three relative moves
read consecutive registers at four times that index. An unconstrained
draw could read uninitialized registers or go past v255. The generator
now selects among the three float3s with the original word modulo three.
It also repeats seed 3 with every selection. This changes only test inputs.

At offset 3880 of `6298b7be286f8d88`, seed 3, the inverse square root of
1,979,938 was one float step low on Linux AMD. The normalized component
became −0.99999994 instead of −1. The shader subtracts a ratio of two
projections from the vector length. The change reversed the signs of
the first two residuals in parameter 6. RADV combined the high and low
terms in the correction before computing its residual. Marking the
multiply-adds precise kept them separate. Refining reciprocal, square
root and inverse square root together under Wine gave exact results
for all 144 combinations of four vertex programs, 12 seeds and three
basis selections. Omitting reciprocal refinement left five draws with
unexplained differences. Native Windows results remain open.

With `--seeds 24 --card-wide`, each vertex program matched all 27
draws without drops, exclusions or tolerance. GPU timestamps timed
64 draws per interval with enough stream capacity for all draws.
The versions alternated order over 18 pairs on each of four inputs.
These medians omit four warmup pairs per input.

| Program | Exact words | Original µs/draw | Corrected µs/draw | Median paired change |
| --- | ---: | ---: | ---: | ---: |
| `2c4d89e197c8d862` | 74,688 | 2.441 | 2.502 | +2.34% |
| `6177c7e549659db2` | 81,312 | 2.905 | 2.946 | +1.86% |
| `6298b7be286f8d88` | 88,560 | 1.179 | 1.177 | −0.13% |
| `3e7798eea89d629b` | 77,712 | 1.234 | 1.231 | −1.07% |

Mesh capture now renumbers the instruction ordinals and metadata nodes
of precision attachments. The mesh variant `45f081396c2c59ba` needed
float tolerance on four of 65,020 written words across 24 inputs,
with 165,741 exclusions and no drops. Keep it conditional. All five
production containers passed DXIL validation.

### Mesh capture validation

The original capture for `45f081396c2c59ba` ran on RADV but failed DXIL
validation for unused output declarations and missing position writes.
Capture now keeps the original counts and output writes. It sends
degenerate triangles to the rasterizer and stores the real indices in
the comparison buffer. The 24-input report above was unchanged.

```sh
cargo run --release -p shader-diff --example validate_mesh -- shaders.rpf
```

On Linux under Wine, all 8,765 distinct mesh keys matched the archive
inventory and passed DXIL validation in both production and captured
form with the verifier's heap layout. This checks container validity.
GPU output coverage remains a separate measure. In a 12-input comparison
before and after the change, `509f06ca85abed02` retained all 12 inputs
and `fd75e36654c6dbc9` retained seven. Both reports were unchanged.

## Octa texture sample rounding

On Linux AMD, `59b1ba494f18c894` seed 5 had two unexplained words.
At pixels 15 and 43 the denominator at 0x418 already differed by one
half step before the reciprocal. At 0xf88 and 0xf8c the respective
colors already differed before the explicit RTZ export packing.
Applying RTZ to the mip-biased samples alone alongside the ordinary
narrowings left both words unexplained. Including the implicit samples
reproduced both GPU words exactly.

The wider replay truncates the returned float from each of these 2D
samples to half, leaving the filtering and the normal reference unchanged.
All remaining discrepancies in a draw must match the same replay bit for
bit. Only finite floating-point color outputs qualify. Clear markers,
depth, integer targets and resource stores are ineligible.

| Key | Narrowed words | Of those, sample replay |
| --- | ---: | ---: |
| `7115e46a79c78f98` | 84 | 36 |
| `afbd83c8d3eb99c3` | 131 | 68 |
| `659fe9cae59dbd88` | 79 | 29 |
| `3dd324679c102356` | 122 | 51 |
| `e2e647a589af221e` | 61 | 28 |
| `59b1ba494f18c894` | 61 | 28 |
| `ea98bc1ec4cdf863` | 33 | 8 |
| `b8ca32a6899b87fb` | 33 | 8 |

Across 12 seeds per key there were no dropped inputs, unstable words or
exclusions. The 256 words counted by `sample_rtz` are included in the
604 narrowed words. Other float differences still require separate
review. These independent draws provide no evidence of feedback drift.
Keep RTZ and the conditional verdict for these Linux results.

The first four variants in the table still differ on Windows after four
inputs. On seed 1 they had 2, 35, 4 and 39 unexplained words respectively.
A diagnostic tried all 16 combinations of ordinary half narrowing toward
zero, sample truncation, separate multiply/add and stepped narrowing.
Only four of 80 words matched any combination exactly. No variant had
all its differences explained, so none moved to conditional.

## Empty compute programs

Five results included in both AMD exact totals have no output words.
For `342bb35d9dcadea5`, `45ac54548df32b6a`, `60105ff94c592b4f`,
`d9299a7337704de7` and `f52fcd721d2f9dc3`, the complete reachable console
path is two literal NOPs, instruction prefetch and termination. The DXIL
reader verified one function body, one block and only a void return.
Each resource-free program completed all 12 dispatches on each host.
The audit labels these separately. An ordinary shader with no observed
writes still requires coverage.

## Weather particle and dummy vertex exports

The initial stream was zero, so writing zero could leave it unchanged.
With a nonzero marker both AMD hosts matched 2,880 words for the
dummy texture reference shader `abaf834ca1bc6bb8`. For weather particle
transmission `97cdf70ac9cf5525` the same check matched 1,920 words
but missed the live particle calculation.

The four supplemental weather draws select two live particles and vary
bit 1 at type offset 228 and bit 2 at constant offset 92. Each instance
draws six vertices. The embedded position and UV tables describe only
two triangles. Longer active draws read beyond the tables. The capture
starts with a nonzero marker so the zero exports remain testable.

Use `--seeds 12 --card-wide` for the ordinary and supplemental draws
or `--seed 67110913` through `--seed 67110916` to isolate each case.
Both AMD hosts matched 960 words across the 16 draws without drops,
exclusions or tolerance. Individual Linux replays matched 240 words
per supplemental draw.

## Entity edge fade and HDR luminance

For `d55b760b0ebddc24` the four directed masks exercise an interior hole,
a corner, a half plane and a diagonal pattern spanning four groups. The
center is omitted from the 5 by 5 neighborhood. Both output images matched
on Linux AMD, with 144, 54, 288 and 1,536 changed words respectively and
no exclusions on the directed inputs. Across all 16 inputs the shader
wrote 2,126 words. The original inputs had 80 words varying across host
runs and 24 exclusions. Keep these outside the equality claim.

For `53c21e950d143cc7` three single-group HDR inputs matched on 11 changed
words. The 16-input run wrote 42 words and excluded 31, including the four
shared counters in the two-group test. Run
`cargo run -p shader-diff --example hdr_reduction -- CONTAINER` to check
these counters independently. The example compares the full output buffer
on eight GPU runs each for both halves separately and together. On Linux AMD
the combined sum, maximum, minimum and count were 9,569, 34, 2 and 2.
These matched the merged single-group results and the reference. Windows
AMD replay of both shaders is pending.

## Cutscene water patch feedback

Run `cargo run -p shader-diff --example patch_feedback -- CONTAINER`
with `13bb8f0b03f87385`. Each lane decodes 15 words and adds an 8 by 8
block to a previous image. The four directed inputs cover a single block,
a clipped corner with negative weight, four blocks clipped along two edges,
and a full group crossing packed input rows. The Linux AMD archive check
matched 2,314 changed words over 16 inputs with no drops, exclusions or
host variation.

The interpreter and GPU each fed their own image into the next pass.
All 128 full images matched byte for byte on Linux AMD. The four cases
changed exactly 64, 20, 182 and 2,048 pixels per pass for 32 passes.
All values stayed finite. This synthetic sequence repeats the same packed
data and does not establish the dispatch sequence in a cutscene.
Windows AMD initially disagreed on 877 words across the four directed inputs.
At update 32 of the full group, 901 pixels differed and peak error
was 0.00003052. A fresh GPU pass on the latest interpreter input
differed on 155 pixels with peak error 0.000003815. On the single
block all 37 differences at update 32 were negative. The decoder
uses f32 multiply-adds and has no half narrowing at these sites.

On native Windows, keep the product and sum wide for the 32
`v_fma_f32` instructions and round each result back to f32. The
118 `v_fmac_f32` operations retain the native path. DXIL precision
metadata alone still left 1,026 different pixels at update 32 on
the full group. The selected version matched all 128 full images
and all 128 fresh controls, including untouched pixels. The Windows
archive replay matched 2,314 written words over eight inputs with
no drops, exclusions or host variation.

| Windows AMD, full group | Median µs per dispatch | Change from original |
| --- | ---: | ---: |
| Original | 29.05 | — |
| Widen 32 explicit FMAs | 34.97 | +20.6% |
| Widen all 150 multiply-adds | 76.69 | +163.9% |

GPU timestamps included eight consecutive updates and UAV barriers
per interval. Five variants rotated order across 50 rounds. Paired
ratios omit the first ten rounds. The selected DXIL matched the timed
binary byte for byte. Frame impact is unknown.

## River patch encoding and far scatter

The 32- and 64-lane river encoders (`01d0c7a8cab915bd` and
`6a5aa8dcd8f459e5`) use a patch mask, distance cutoff and append
prefix. The four directed cases select the first lane, last lane,
central half or alternating lanes. Two cases cross a 32-slot row
boundary. Run the `river_patches` example on the directory of original
containers to check the packed bits and every untouched slot. Linux AMD
matched all 34 and 66 patches respectively across both output images.

The two far scatter programs (`4d4d59cdf9392889` and `585ecfc8622dffca`)
skip particles within 500 units and particles with a nonzero byte at
offset 66. Four directions each changed only the words at byte offsets
64 and 68 in the records at distances 525, 550 and 625. The resulting
fade bytes were 64, 127 and 255. The second word was zero in these
inputs, leaving nonzero packed lighting untested.

Each of the four shaders matched exactly across 16 inputs on Linux AMD.
The encoders wrote 500 words in total and far scatter wrote 48, with no
drops, exclusions or host variation. Windows runs are pending.

## Wind boundary flags

`433cc979eb566e2f` projects voxels into cells and uses atomic compare
and swap. `5b7af3b2c2cfe892` visits cells and reads a list of boundary
indices. An identity transform on a 4×4×4 grid gives both passes the
same expected result. The first two cases fill every cell with `0x80`
and `0xcc08` respectively. The last two write `0xc008` to even cells
or `0xcc08` to odd cells, leaving the other cells zero.

Both the interpreter and Linux AMD matched all 512 cell values across
these four cases and both passes. Each shader changed 192 words in the
directed inputs. Two additional writes from ordinary voxel inputs were
excluded as order dependent. All 16 inputs per pass ran without drops or
host variation. This leaves contended voxel updates open for review.
Windows reruns are pending.

## Autofocus history

`2bfdc19dc1f25b3a` updates one fixed focus record and two lens outputs.
Two groups raced on that record in the original test. With one writer,
Linux AMD compared 297 written words across 12 ordinary and four directed
inputs. All inputs ran with no exclusions or repeat variation. The 24
float tolerance matches keep this shader conditional.

Run the `autofocus_feedback` example with the original container. Start
below or above the target, with invalid history, or with focus held.
Change the target from 8 to 3 after 120 frames. Across all four 240-frame
sequences the Linux GPU matched the reference distance and velocity
numerically at every step, including a control dispatch using reference
history. Both lens records agreed on their written fields within each
run. The history uses float32, so this replay checks drift independently
of half rounding. The Windows rerun is pending.

## Deferred vehicle and textured normals

For `20f0567b27a1fa9d`, `3806161a83c0091a`, `5dea147e455d1197` and
`f437f35f8cab13b2`, Linux AMD probes on seed 1, pixel 43 agreed on
`38e2ddd5` at 0x406c. At 0x4070 the reciprocal square root was
`42c04a96` in the interpreter and `42c04a95` on the host. The exact
root lies 0.488 ULP below the interpreter result. Changing just this
instruction near the midpoint reproduced `3ef39815` at 0x49b4 and
stream word 1049, one step above `3ef39814` in target 4 channel 1.

Each four-seed run reported 239 float differences including one
`pixel_reciprocal` word and one additional word explained by separate
multiply and add. Seeds 5 through 12 ran individually to limit memory.
All eight additional inputs per key stayed within the ordinary float
rules. No input or word was dropped or excluded and no repeat varied.
Across all twelve seeds the affected channel had 15 higher and 22 lower
values per shader. Keep these results conditional. The four shaders
share the same probe values and provide no independent evidence about
feedback. Windows verification remains pending.

## Mirror G-buffer follow-up

On Linux AMD the original archive verifier reproduced the four wrong
words of `5de35bd277745e1f` seed 4 both alone and after the preceding
three archive shaders. The current build passed both tests. Reverting
only the post-discard presence check from `4bba0d18` to require the
whole wave reproduced the original failure report byte for byte.
The current check tracks intact quads even if other quads in the wave
have retired. It prevents inactive neighbors from supplying values
to divergent swizzles.

At pixel 33, table 1 entry 10 words 212–214 previously returned
`bfa47b52 bf7346db bf80839b`, and entry 15 word 308 returned `3ec1e488`.
The corrected draw matched three words exactly. Word 214 was five
floats away (`bf5b9c01` versus `bf5b9bfc`) across the original triangle
order, its reverse and 34 shuffled orders.

Across 32 seeds the current Linux build wrote 27,735 words. Of these,
1,318 required float checks and four matched the separate multiply
and add replay. There were no drops, unstable words or exclusions.
Keep the shader conditional for these arithmetic differences.

## Deferred mirror normals

On Linux AMD, three shaders each had one unexplained word across 16 seeds.
Register probes must preserve the material load after the main program exit.
For `4db029e9f7c74d29` and `77da32b8bb8a63d6`, probe seed 1, pixel 60
with `--probe 500,538,544,568,86c,10ac`. For `17d42e0e41cca2cf`, probe
seed 2, pixel 5 with `--probe 73c,77c,10ec,40b0`.

| Instruction | Shared input | Interpreter | RADV |
| --- | --- | --- | --- |
| 0x538 | 2e344a11 | 481886c1 | 481886c0 |
| 0x568 | 3e5dd463 | 4009816b | 4009816a |
| 0x77c | 3d021d66 | 40b38ace | 40b38acd |

The diagnostic replays these reciprocal square roots at the other adjacent
float only within 1/16 ULP of the midpoint. It requires an exact match to
the host word one float away in target 4 channel 1 for the first two shaders
and target 1 channel 0 for the third. It leaves the depth and coverage
checks unchanged. Each result records `pixel_reciprocal=1` within the
float count. The original draws had no dropped seeds, unstable words or
exclusions.

On Windows AMD each of the three shaders needed one reciprocal check
on the same input as Linux. Four inputs per shader ran in separate
processes. Each of the first two shaders required 117 float checks
in 2,976 written words on Windows versus 116 on Linux. The alpha variant
required 67 in 2,442 on both. No input dropped and no words varied
between host runs.

Keep all three conditional. Over 16 seeds, counting only probe channel 0
on compared lanes, the first two shaders each had 61 lower and 7 higher
results at 0x538 and 53 lower and 4 higher at 0x568. The alpha variant had
32 lower and 4 higher at 0x77c. The corresponding final channels had 40
lower and 42 higher for each regular variant and 2 lower and 4 higher for
alpha. Seeds 17 through 32 reproduced the direction on the first variant
(47 lower and 4 higher, then 54 lower and 3 higher) and on alpha (24 lower
and 2 higher, with no coverage on seed 22). The input probes matched on
all compared lanes. The intermediate bias warrants review. These draws establish neither
temporal drift nor the rounding behavior of physical console hardware.
The replay changes no runtime rounding.

## Deep surface explosion trail map

In `ed8a0c64e31f5305` the first constant at table 0 entry 8 sets
the reciprocal wrap period. The original seed 1 gave a period of four
for an 8×8 draw. Multiple pixels could update the same texel through
a non-atomic load and store. Both AMD hosts disagreed with the reference.
The original result remains unexplained for overlapping updates.

On Linux AMD, changing only the reciprocal period over 64 seeds gave
the following results for table 0 entry 6. The diagnostic threshold
of 0.0001 absolute error does not affect archive comparisons.

| Period | Excluded words | Remaining words above threshold | Peak absolute error |
| ---: | ---: | ---: | ---: |
| 4 | 977 | 206 | 1.214 |
| 8 | 0 | 0 | 4.58e-6 |
| 16 | 0 | 0 | 5.40e-6 |
| 32 | 0 | 0 | 6.80e-6 |

The verifier now cycles through periods 8, 16 and 32 for this program.
With `--seeds 128 --card-wide` on Linux AMD both sides wrote 56,836
words. There were no drops, exclusions or unstable words. The 260 words
requiring float tolerance keep the result conditional. Windows AMD
compared 1,505 words over four inputs. Three required float checks.
There were no drops, exclusions or unstable words.

## Masked trail depth prepass

For `d5cb9b9e4bae6429`, RADV passed signed remainders directly to the
depth image loads. The console converts through float to unsigned first,
which clamps negative coordinates to zero. For seed 3, the second word
was 0.10328385 on Linux AMD and 0.3685816 in the interpreter. The
discrepancy persisted with one workgroup. The translation now takes
the maximum with zero at 0x310, 0x314, 0x418 and 0x51c before conversion.

Run `cargo run --release -p shader-diff --example trail_depth_edges -- CONTAINER`
to vary both offsets from −10 through −6 with a fixed period of eight.
The original translation exceeded 0.0001 absolute error on 737 words
across 21 of the 25 inputs, peaking at 4.293707. After the clamp, peak
absolute error was 0.0000009536743. There were 171 lower and 311 higher
values. The direction imbalance remains open. This edge regression
does not change the archive comparison rules.

With `--seeds 128 --card-wide`, the original translation differed on 12
inputs. The corrected Linux run compared 31,188 written words with
1,077 needing float tolerance, zero repeat changes, zero exclusions and
no dropped inputs. RADV reported 611 instructions, up from 599, with
32 vector registers and zero spills both times. The Windows verdict
still covers four inputs on the earlier translation.

## Distant vehicle lights

The 12 ordinary inputs produced no comparable writes for either program.
Four directed inputs exercise both directions of a segment, an empty
segment, distance rejection and a depth tile. The second and fourth
inputs use the same two samples per direction with full and empty depth.
The third raises the near cutoff and uses a depth step at column 12.

| Program | Emitted counts in input order | Compared words |
| --- | --- | ---: |
| Horizon culling `2cfa4a6ad9ef005a` | 5, 10, 4, 10 | 33 |
| With occlusion `cf0742ec8079a6eb` | 5, 0, 3, 10 | 21 |

On Linux AMD, `shader-diff --seeds 12 --card-wide` matched the interpreter
on both programs across 16 inputs each with no drops, exclusions, float
tolerance or repeat changes. A separate check compared both the complete
argument buffer and the packed light list on each directed input, including
the fully occluded case with no writes. Windows still needs these inputs.

Run `cargo run --release -p shader-diff --example vehicle_lights -- CULL OCCLUSION`
with the same two archive containers. For each program, 42 cases predict
the packed IDs independently for active lane counts of 1, 31, 32, 33, 63
and 64 with seven visibility masks. These checks preserve a two-entry
prefix. The largest fills all 256 slots. A further projection case for
culling and eight view, plane and depth cases for occlusion compare
against the interpreter. All 93 additional GPU checks passed on Linux AMD.

| Program | Console instructions reached | Branches both ways | Store sites | RADV instructions | Spilled scalar registers |
| --- | ---: | ---: | ---: | ---: | ---: |
| Culling | 315/316 | 10/16 | 2/2 | 496 | 0 |
| Occlusion | 722/874 | 19/34 | 2/2 | 1,463 | 32 |

Coverage includes the four directed inputs. RADV Raphael reported zero
scratch bytes for both translations with `RADV_DEBUG=shaders,shaderstats`.
The instruction counts are static.

On the same GPU, median GPU timestamps for one dispatch over 256
segments were 14.50 µs for culling and 25.56 µs with occlusion. At
8,192 segments they were 102.60 µs and 164.36 µs. Each run repeated
the fourth input's six segments, used an empty depth tile and a fresh
counter, and checked the final append count. Each median uses 48
intervals after four warmups. These kernels perform different work.
The timings give a baseline for future comparisons with each kernel.

## Pose position updates

Run `cargo run --release -p shader-diff --example pose_feedback -- DIRECTORY`
with the original containers for `da1656ad2910e4c7`, `d3e44e754b3eb6aa`
and `0102eac428002832` named by key with a `.dxbc` extension. The test
uses one group per dispatch. Of 60 synthetic inputs, 16 changed the
reference buffer. Each active input ran 32 times with its original
destination offset and again with that offset rounded down to a
multiple of 16. The console model, RTZ model and GPU each keep their
own state. Each step also runs RTZ and the GPU from the reference input.

| Linux AMD comparison | Original offsets | Aligned offsets |
| --- | ---: | ---: |
| Updates | 512 | 512 |
| RTZ differs from reference | 512 | 512 |
| RTZ differs from fresh RTZ | 185 | 0 |
| GPU differs from fresh GPU | 185 | 0 |
| GPU differs from RTZ | 130 | 130 |
| RTZ changes a position relative to reference | 0 | 0 |

The position load reads the first eight bytes of a 16-byte record.
With different source and destination alignment it can read packed
halves as position bits. Six original inputs showed carryover. For
example, `d3e44e754b3eb6aa` seed 20 wrote at byte 138. The byte count
differing from fresh RTZ grew from zero to 97, 156, 160 and 167 over
five updates, then stayed at 167 through update 32. At byte 128 it
remained zero. The offset experiment does not establish whether the
game uses overlapping fields. Keep RTZ for aligned records and leave
the overlap cases and the GPU differences open. This test does not
exercise downstream pose consumers.

## Replaying spline constraints

Run the following for each of the original containers with archive keys
`1ea7e2dbf731c8dc` (wave per spline) and `7353bdc4c2c79fd1` (solve per
spline). The example checks their hashes and the single writable buffer's
36-byte record layout.

```sh
cargo run --release -p shader-diff --example spline_feedback -- CONTAINER
```

Each seed starts from a fresh synthetic world. Each dispatch updates its
own path's buffer. The control applies RTZ to the current reference inputs,
discarding its output before the next step. All deltas count changed
32-bit words. Compare `inherited_delta` (RTZ versus control) with
`rtz_delta` and `control_delta` (each versus reference). A nonzero
inherited delta warrants inspection of the actual values over time.
`gpu_delta` and `gpu_vs_rtz` compare GPU feedback with reference and
modeled RTZ respectively. The extended replay also runs the GPU on the
current reference inputs. `gpu_control_delta` compares that reset draw
with reference and `gpu_inherited_delta` compares it with GPU feedback.
These include other arithmetic differences. Check repeatability before
attributing a difference to feedback.

On both AMD hosts, modeled RTZ changed at least one word on 320 of 512 wave dispatches
and 416 of 512 solve dispatches (10 and 13 of 16 seeds). Across all 1,024
dispatches per host, zero words differed between the repeated RTZ path and the reset
control. Keep RTZ for both. The Linux GPU differed from modeled RTZ on 242 and
209 dispatches respectively. Windows counts were 242 and 268. The per-step
GPU difference counts between platforms diverged on nine solve seeds,
including seed 12. These results isolate rounding only.
Some synthetic states yielded nonfinite half values and nine sequences
showed no RTZ difference. This test does not cover other passes reading
the buffer or real frame sequences with changing inputs.

## Depth remap mask

For `a1f3dbdb0b0bfaff`, seven of the original twelve synthetic draws
issued atomic AND and OR operations on overlapping bits. The random
dimensions and UVs mapped 64 pixels to only one to four bits per draw.
The 8×8 input introduced in `79e14c00` maps 48 single pixels and four
whole quads to 52 distinct bits. An interpreter trace found no conflicting
updates in any of the twelve draws. With `--seeds 12 --card-wide`, both
AMD hosts matched every mask bit. Of 1,242 written words, 80 float color
components remained within tolerance only. There were no drops, excluded
words or repeat differences. Keep the float result conditional.

## Empty draws and unconditional discard

Eight particle transmission programs discard every pixel. The verifier
checks the exact entry path in the patched console code. It saves the
execution mask, optionally expands it to whole quads and subtracts that
superset from the saved mask. The empty result forces a branch to an
empty export and termination. No sampled material can change this path.

The verifier also requires unchanged buffers with no drops, exclusions or
host variation. A second draw exports the pixel position before the mask
subtraction. All four marker channels must match the reference at every
pixel. With four seeds both AMD devices matched 1,024 marker words per
program. The audit identifies these equal results in the review column.
The marker words are separate from the original draw's zero writes.
A negative control, `0cc18df19a79be07`, remained at no coverage.

## Snow tile dimensions

For `345c549c70c8bb8a` (PS_fallenSnowCoverage), seeds 1–3 generated
a zero tile size in the upper half of table 1 entry 1 byte 28. In seed
1 pixel 0, probes `74:v3,8c:v8,c8:v1` showed both paths starting with
zero and its infinite reciprocal. The interpreter then converted the
infinite tile index via a saturated integer, while Linux AMD returned
infinity at 0xc8. By 0x244 the UVs were infinite versus NaN. All 64
compared words differed on Linux, even though Windows matched the
reference on this invalid input.

The verifier now fills zero tile sizes with the draw side (8), preserving
the lower 16 bits and nonzero sizes. Both AMD hosts matched all 1,024 words
with `--seeds 16 --card-wide`, with no drops. No shader arithmetic changed.

## Can a position estimate affect a later constraint?

Both spline examples accept all four smh_sim variants listed in
`apps/shader-diff/examples/spline/mod.rs`. Run the cross-pass check on
a directory containing those twelve original `<key>.dxbc` files.

```sh
cargo run --release -p shader-diff --example spline_chain -- DIRECTORY
```

The interpreter generates two position estimates from the same seed,
one with the console rounding model and one with RTZ. Each feeds the
same variant's wave and solve shaders independently via the sole
36-byte-stride writable buffer. Both consumers use reference arithmetic
for up to eight dispatches, stopping at identical state. This isolates
inherited differences. The bindings are synthetic and the other inputs
stay fixed. The experiment cannot establish the game's dispatch order.

The first six words per record hold positions. The next two contain
packed values. The final word is counted separately. `changed_pairs`
counts still-different words whose pair of bit patterns changed since
the estimate. A surviving difference alone does not imply growth.

Of 128 sequences, 126 completed. The check exited with incomplete
coverage because solve variants 1 and 3 had excluded words at seed 11.
Of the 126, 74 started with differing packed words and 68 still had
differences at step eight. No difference reached a position or the last
word. Only solve variant 2 changed any differing pairs. In a trace of
the first solve, the low half's absolute gap stayed at 0.25 for seed 6
(words 1437 and 1869) and 0.015625 for seed 13 (1869 and 2301).
Differences in the upper halves cleared. Seed 13 word 2301 agreed by
step two. Keep RTZ here. For the two-word position discrepancy in
estimate variant 1, see [the correction](#spline-position-estimates).

The Linux AMD self-feedback sweep with `spline_feedback` covered all
twelve kernels. Each of the two excluded solve seeds above had nine
raced words. All 190 remaining sequences completed 32 steps (6,080
dispatches). The RTZ model differed from reference in 4,128 dispatches
and from the reset control in zero. The GPU differed from the RTZ model
in 1,547 dispatches. The four estimate kernels overwrite their output
in this setup. The cross-pass experiment above tests downstream use.

Windows AMD completed the same 190 sequences with the same two exclusions.
The RTZ counts also matched (4,128 and zero). The Windows GPU differed
from the RTZ model in 1,906 dispatches. These counts predate the added
GPU reset comparison. Neither platform showed inherited error from the
modeled conversion, so keep RTZ for these kernels.

### GPU reset comparison

Repeating all 6,080 comparable dispatches on Linux AMD with the GPU reset
control reproduced the 4,128 modeled differences and zero inherited RTZ
differences. The GPU paths differed on 1,018 dispatches (28,865 word
differences). These counts measure carryover, not growth or its cause.

| Kernel | Dispatches differing from GPU reset | Differing words |
| --- | ---: | ---: |
| `1ea7e2dbf731c8dc` | 231 | 5,905 |
| `4e0a71f8c27a9b74` | 184 | 670 |
| `5da83868971acee9` | 203 | 4,766 |
| `7353bdc4c2c79fd1` | 198 | 3,963 |
| `889d32cc4e668148` | 171 | 13,167 |
| `e35b7de6a9d2bfd4` | 31 | 394 |

The other six matched their GPU reset controls. To isolate the packed
values, `spline_feedback` also feeds a third GPU run its own output with
bytes 24 through 29 of each record restored from the console result.
`restored_halves` counts changed 16-bit values. `gpu_vs_restored` counts
32-bit differences between this run and the ordinary GPU path **before**
each restoration. This detects even a copied difference from a previous
step. Check repeatability and growth before attributing it to rounding.

The restoration replay on the six listed Linux AMD kernels completed
95 sequences of 32 dispatches. Seed 11 of `889d32cc4e668148` was again
excluded for nine raced words. The first ten columns matched the reset
run on every row. Restoration changed 222,481 halves over 2,208 dispatches.
Before restoration, **all 3,040 GPU outputs matched the ordinary GPU
path byte for byte**. The packed values therefore did not cause the
1,018 inherited discrepancies in these sequences. Keep RTZ. The source
of the remaining carryover and its behavior over longer runs stay open.

### Spline position estimates

For `deec5fb86d9cc5f3`, seed 2, the reference wrote 0.05606476
to words 2178 and 2181 of the 36-byte records. Both AMD hosts
wrote 0.056053568. Changing only the half conversions in the
interpreter did not change the reference position. Replacing just
those two words with the GPU values and feeding the result to each
of the wave and solve consumers for 32 reference dispatches left
the same two differences at every step. That run showed persistence
without growth. The synthetic consumers may leave the record untouched.

On Linux AMD, refining the reciprocal square root at 0xa4c and
the reciprocal at 0x10d4 fixed those two words. Checking other
positions exposed a larger absolute error in word 2297, which
had passed relative tolerance. Its reference value was 15630.659.
The original returned 15628.871 and the two corrections gave
15628.787. Adding the square-root correction at 0x10c4 brought
it to 15630.661. Refining the reciprocal at 0xbfc as well restored
the reference value.

Over 16 Linux inputs, 786 of 7,296 changed position words differed
before the four corrections. All matched afterwards. The full check
covered 10,936 written words and needed only RTZ for 1,102 of them.
There were no drops, excluded words or unstable GPU outputs.

Linux GPU timestamps included 40 dispatches with barriers per sample
on each of four inputs. After two warmups per input, 100 alternating
pairs showed a median 7.7% increase. The per-input increases were
1.0%, 7.3%, 7.7% and 10.2%. Using a reciprocal square root to scale
the residual instead of dividing by the root also cost 7.7% and
produced the same buffers.

For the same change (`6d4401cc`), native Windows AMD produced
repeatable outputs on all 16 inputs. The verifier replayed the saved
36-byte-stride UAV buffers on the Linux machine with the same
interpreter build. It checked the BLAKE3 hashes of the initial buffers
and captured outputs for each seed. The primary verdict was separate
multiply and add on 88 of 10,936 written words, with zero drops.
This replay lacks secondary rule counts. In particular, Windows
word 2178 was 0.056064755, one float step below the reference.
Windows timing remains unmeasured.

### Full-precision spline feedback

On Linux AMD, `1ea7e2dbf731c8dc` differed from the GPU reset control on
231 of 512 dispatches. All 5,905 inherited word differences were in the
first float3 of the 36-byte record. Repeating the same GPU inputs gave
identical results. A separate run restored bytes 24 through 29 from the
reference after each dispatch, replacing the three packed half results.
This changed records in 320 dispatches but left every other byte identical
to the original GPU path on all 512 dispatches.

Reproduce the longer seed 6 check with the original wave container.

```sh
cargo run --release -p shader-diff --example spline_drift -- CONTAINER
```

The example measures peak absolute differences in the first float3.
The GPU diverged from reset at step 4 and stayed different through step
256. Error against reference peaked at 8.94e-6 on step 45, compared with
4.77e-6 for reset. Restoring the three halves changed records on every
step but never changed this vector. Keep the full-precision discrepancy
open. Changing the half conversion to RNE has no demonstrated benefit here.

## Wetness history

Run the original container `3a006d62d81ca297` (PS_WaterUpdateWet) with

```sh
cargo run --release -p shader-diff --example wet_feedback -- CONTAINER
```

The synthetic draw uses a single 8×8 RGBA32_FLOAT history, fixed update
coefficients and zero UV translation. The shader still offsets the four
filter taps by 1/256. Each of eight seeds runs for 128 draws. The first
three data columns compare GPU and reference with independent histories.
The reset columns compare a GPU draw from reference history with that
step's reference. The inherited columns compare the two GPU draws.
Each triple gives changed component count, peak absolute error and
summed signed error. The GPU also supplies implicit texture samples to
the interpreter, so this measures arithmetic around shared sampling.

In a separate Linux AMD trace of seed 1 pixel 0 with the original
random textures, probes at `a8:v0,b0:v2,bc:v4,c8:v6,e0:v14,10c:v19`
matched. The four-tap sum at `16c:v11` gave 0x3f0d7aa9 in the
interpreter and 0x3f0d7aa8 on the GPU. A diagnostic replay reversing
the tap order from (v4, v2, v14, v6) to (v6, v14, v2, v4) and doing
the same for the adjacent channel reproduced all 32 seeds bit for bit.
The discrepancy precedes the output conversion. The original
association remains the reference.

Before the wetness lowering change, Linux AMD gave the following ranges
over the eight seeds. Counts include duplicated output channels.

| Draw | GPU vs reference words | Peak absolute error across seeds | Reset vs reference words |
| ---: | ---: | ---: | ---: |
| 1 | 0–4 | 5.96e-8 | 0–4 |
| 32 | 56–74 | 1.79e-7 | 0–6 |
| 128 | 98–142 | 2.38e-7 | 0–6 |

The reset control never exceeded 5.96e-8 across all 1,024 draws.
This demonstrates propagation and some growth for this synthetic
history. It does not establish a visible artifact or unbounded drift.

For just this shader, the translator now emits the six quarter-weight
multiply-adds with the running sum first in the addition. Multiplication
by 1/4 is exact for these samples. On Linux AMD, all 8,192 words matched
across 32 archive seeds, with zero drops. In the separate 128-step test
the number of draws with different finite components fell from 1,022
to zero out of 1,024. The reset and inherited counts also stayed zero.
The change leaves half conversions and verifier tolerances alone.

Windows AMD also matched all 8,192 words in the 32-seed archive check
after this change. The archive check starts each seed independently.

### Mesh capture reliability on Linux AMD

On RADV through vkd3d-proton, repeated captures of `509f06ca85abed02`
(seed 3) and `fd75e36654c6dbc9` (seed 4) sometimes returned initial
buffer data in 2 KiB regions. Prefilling with a nonzero marker exposed
the missing position exports. Changing the vertex stride changed the
spacing in vertices while preserving the spacing in bytes.

Each variant below used five batches of 16 repetitions per shader.
A capture counted once if any checked position was missing.

| Command sequence | Affected captures out of 160 |
| --- | ---: |
| Draw and readback together | 116 |
| UAV barrier before draw | 108 |
| UAV barrier after draw | 112 |
| Fence and wait before draw | 25 |
| Fence and wait after draw | 0 |
| Separate submissions after draw, no extra CPU wait | 0 |

The verifier uses the last sequence for mesh captures. Both shaders
returned `equal-within-approximations` in four subsequent runs each.
These tests establish a capture problem on this setup. They do not
locate its cause within the driver or translation stack. This change
only affects verification and leaves the game submission path untouched.

### Mesh normalization followed by RTZ

On Linux AMD, seed 4 of `f186652ca89d233f` and `f30e5b920b9cc754`
differed at vertex word 22 for all 129 emitted vertices. To locate
the difference, diagnostic copies exported operands and results as
full floats through the first position component. Both programs gave
the following bits for vertex 0. Offsets are bytes in the native code.

| Instruction or value | Reference | GPU |
| --- | --- | --- |
| Input of v_rsq_f32 at 3320 | 3d0903a2 | 3d0903a2 |
| Result | 40aef6a1 | 40aef6a0 |
| v34 at 6216 | 3eb508f5 | 3eb508f4 |
| s10 | bfc37a86 | bfc37a86 |
| v39 | 3ee4f8ed | 3ee4f8ee |
| Full f32 multiply-add in place of the half export | bdbe0009 | bdbdffff |
| Original half export read back as f32 | bdbe0000 | bdbde000 |

The exact reciprocal square root lies 0.53336 float steps above the
lower result. A diagnostic reference replay substituting only the
measured reciprocal square root for this input eliminated all 129
mismatches per shader. The normalized vectors straddled an RTZ boundary.
There is no repeated update in this draw. Downstream feedback remains
untested.

The verifier's extra mesh replay rounds reciprocal square roots to three
extra fraction bits and then to nearest even at f32, followed by the
usual RTZ replay. This models a possible near-midpoint rounding without
assuming a particular implementation in hardware. The primary reference
stays unchanged. A match requires the original word to agree with the
ordinary RTZ run, the alternative to be an adjacent normal half at a
half vertex channel, and its full exported bits to equal the host's.
The audit reports these as `rsq_half`, a subset of `float`. For each
program across four seeds the count is 129, alongside 156 signed-zero
and 3,760 ordinary narrowing differences. Both remain conditional.

### Mesh coverage and input failures

* `4843399195739888` reads two floats at bytes 0 and 4 before loading
  texture indices at byte 8 plus a lane offset. The synthetic descriptor
  array previously started at zero, colliding with both header words.
  Preserving the load displacement and checking the array's lower bound
  gave 3,067 equal written words on Linux AMD across two seeds. Two
  seeds were dropped.
* `d189e0115f5061cc` matched 128 written words with the explicit
  triangle seed 536870913 on Linux AMD. The original four-seed run
  failed. Seeds 1–3 addressed outside the synthetic vertex
  buffer at 0x410. Seed 4 revisited a loop state at 0x480c. The single
  triangle check is separate from the archive verdict.

#### Foliage fire list

The generated raw buffer for `d189e0115f5061cc` repeated a descriptor
index where the shader also expected packed list nodes. The high half
selected node zero again. The verifier now gives those nodes separate
storage and seeds one record followed by a terminator. The original
four seeds run alongside four explicit triangle inputs. The triangles
alternate between a head per instance and a second lookup through a
heap descriptor. The reference trace reached the record calculation at
0x480c on all five usable inputs, the second lookup at 0x4518 on two,
and the link load at 0x4994 followed by the exit at 0x49ac on three.

| Linux AMD program | Usable | Dropped | Written words | Within float tolerance only |
| --- | ---: | ---: | ---: | ---: |
| `d189e0115f5061cc` | 5 | 3 | 3,318 | 0 |
| `05c16dbf5c47e349` | 6 | 2 | 9,669 | 30 |
| `6a24d8f39e0e3e97` | 6 | 2 | 7,466 | 6 |
| `08af929a0b50ab01` | 5 | 3 | 4,643 | 494 |

The first three random vertex reads still fail on the first program.
The two middle programs previously matched exactly on fewer inputs.
All four comparisons keep the existing reference, exclusion rules and
tolerances. The list exercises only one record per walk.

### Foliage magnitude bias under investigation

Using the same single triangle and direct fire heads on seeds 5 through
36 gave 96 usable Linux AMD draws. Count each changed pair of reference
and host values once per shader, seed and vertex word offset to avoid
counting repeated vertices as independent evidence. Exclude raced words.

| Program | Seeds with changes | Smaller magnitude | Larger magnitude | Peak absolute difference |
| --- | ---: | ---: | ---: | ---: |
| `05c16dbf5c47e349` | 12 | 25 | 4 | 4.77e-7 |
| `08af929a0b50ab01` | 11 | 26 | 12 | 1.19e-7 |
| `6a24d8f39e0e3e97` | 10 | 13 | 6 | 2.38e-7 |

Signed differences split 47 up and 39 down, but 64 of 86 values moved
toward zero. These are single-pass f32 outputs. Keep the bias question
open separately from the RTZ exception.

An isolated Linux AMD reciprocal square root probe also showed a downward
shift. Across 1,048,576 positive normal f32 inputs with exponents from
−8 to 8, 102,828 results were below and 13,331 above the f64 reference
rounded to f32. None differed by more than one f32 step. Mean error
against the unrounded f64 value was −0.0854 ULP. This probe does not
establish how much of the vertex difference comes from that instruction.

### Visible mirror and studio draws

The verifier keeps the original inputs. If they and the visibility retries
produce no comparable output, it tries an array shadow view and two cube
environment views together, with an opaque material and all four mask
values set to one. It checks the selector instructions and both environment
indices in the same 512-byte record. The alpha-tested variant can load
the mask before all three selector comparisons. Only reference writes
determine when the verifier stops adding these inputs.

Eleven previously uncovered `PS_StudioPedTextured_Eight` programs on Linux
AMD each wrote 512 words. Across them the primary RTZ label includes
1,030 words explained by narrowing and 896 other words that required the
float rule. There were 37 dropped inputs, zero excluded words and no
unstable host words. Eight variants share identical error counts.
These are single draws and do not establish absence of bias or feedback.

The seventh lit input (seed 67109127) reached 512 written words each for
`29b0d4e3a8e8d82e` and `c8f8ce881fc1f05e`. Each had four float-only
differences, five usable inputs and ten drops. Earlier lit inputs reached
incompatible resource views or sampled with a NaN. They remain in the
drop counts.

### Static particle emission

Use `--seeds 12 --card-wide` on the four static emitters below. Eight
inputs previously dropped. Sphere and box each changed only eight words
in the remaining runs. Bounding the lists within their 1,420-byte record
and supplying valid packed mesh indices exposed previously untested paths.
Linux AMD compared 10,142 words across 48 inputs without drops or exclusions.
Windows replay is pending.

| Emitter | Words written | Original float checks | Corrected float checks | Other findings |
| --- | ---: | ---: | ---: | --- |
| Sphere `06cf47dbd76827cd` | 754 | 250 | 9 | Seed 8 peaked at 2.38e−7 absolute |
| Model `9662515112a3f961` | 4,619 | 1,060 | 0 | One extra unfused result resolved. Allocation order remains open |
| Box `cd5aaf9ca7c2d8ee` | 3,246 | 244 | 0 | Allocation order remains open |
| Cylinder `df3cf10a274e26ca` | 1,523 | 347 | 0 | Exact on these inputs |

Model seed 11 reserves two blocks of 64 particles. Box seed 8 has space
for only 87, so the order also decides which particles survive. The old
comparison excluded 2,088 box words. The verifier now requires every buffer
to match a single complete execution, including the counter. In 40 extra
dispatches per case, each matched the ordinary execution 29 times and
the reverse order 11 times. The two schedules differ in 1,920 model and
1,344 box words. Count both as conditional even when a short replay
observes just the ordinary order. Consumer behavior remains unverified.

Run `cargo run --release -p shader-diff --example particle_allocation -- CONTAINERS...`
with the model and box containers. Each replay compares 40 dispatches
per emitter, one at a time. The order counts can change between runs.

The four Wine translations use the same corrections as the dynamic
emitters below. Keeping only the root and reciprocal changes left 207
sphere float checks. All four corrected DXIL modules validated. In 96
alternating timing pairs on seeds 8 and 11 the full correction cost
a median 0.64 µs per dispatch (3.63%), including a UAV barrier.

For a separate test, take seeds 13 through 28, use one group, zero the
counter and start offset, and set capacity, end and requested count to 16.
Across 64 inputs (1,024 particles) the correction reduced raw differences
from 5,716 to 84 words. At byte 48 the original lengths were lower 462
times and higher 67 times. The corrected lengths were lower three times
and higher once, at most three float steps away. Across all fields the
largest gap fell from 3,520 to 51 float steps. Peak absolute error after
correction was 9.54e−7. Keep these extra differences open. Independent
emissions do not test feedback across frames.

Model seed 18 and box seed 25 initially faulted only in the verifier's
upward approximation probe. For divisors 112 and 48, raising the
reciprocal one float step before scaling by 2³² − 512 overshoots the
fixed point bound by 192 and 128 respectively. The unsigned remainder
calculation wraps. The probe now keeps the original reciprocal when
the in-place multiply and integer conversion would exceed that bound.
Both ordinary references matched every particle word on the GPU.

### Dynamic particle emission

Run the six dynamic model emitters and the two dynamic triangle and
edge count kernels with `--seeds 16 --card-wide`. Their ordinary inputs
alone produced no comparable writes. Three runs originally dropped when
the shader interpreted random words as meshlet offsets. The generator
now follows the mesh index at slot 2, word 1, including record 16, and
sets up a packed index stream for the selected mesh. It retains the
generated count and vertex buffer. Faces in that stream reuse a triangle.

Seeds 33554433 through 33554436 supply one uncompressed triangle, one
region crossing its edges and space for four particles. Seeds 33554437
through 33554440 pair the same data with packed indices. Both weighted
sampling limits at 0x1bc and 0x1c0 use the one-triangle mesh size. Random
limits had let a second lookup leave the mesh. The hash grid uses one
cell, one record and a bounded iteration count at 0x4e4.

Linux AMD completed all 192 inputs without drops, exclusions or unstable
words. All 2,942 words from the eight kernels matched exactly. The
emitter float checks fell from 430 to 302 with the root correction and
then to zero with the angle correction. In all 32 pairs the two encodings
gave identical outputs on each path. This covers small draws, leaving
multi-group allocation and longer grid lists open. The six dynamic
emitters now match all 2,926 written words on Windows and Linux AMD
on 12 inputs apiece. Linux also repeated the 24-input check.

Run `cargo run --release -p shader-diff --example particle_length -- CONTAINERS...`
with the six dynamic model emitters. It fixes capacity and geometry, keeps
random properties from seeds 5 through 36 and checks both the count and
the untouched tail of the output. Each GPU dispatch must repeat exactly.
The check compares all 24 words per record. It runs the full reference
first and checks the read addresses before shortening three GPU inputs.
The baseline mean signed length error over all 768 particles was −8.54e−8.

The original translation gave lower lengths in 23 of 25 differences
at byte 48 on the paired inputs, counting each pair once. The following
measurements use only the 768 fresh emissions.

| Wine on Linux AMD | Lower | Higher | Maximum absolute length error |
| --- | ---: | ---: | ---: |
| Original | 265 | 19 | 1.91e−6 |
| Refine the final length roots only | 178 | 24 | 1.91e−6 |
| Refine roots and reciprocals | 50 | 20 | 9.54e−7 |
| Also correct the inverse root midpoint | 34 | 45 | 9.54e−7 |
| Also preserve rotation angles in turns | 0 | 0 | 0 |

The six emitters refine roots and reciprocals on both platforms. For the
squared length 1 − 2⁻²³, a Newton step can round the reciprocal square
root down to 1 instead of the next float up. Correcting that midpoint
brought the mean signed error at byte 48 to −3.15e−11. No half rounding
changed. These are independent emissions with no lifetime feedback.

At bytes 24–35 the root correction alone left 340 differences in
squared vector norm, including 227 increases. Evaluating the sine and
cosine of the rotation directly in turns with the existing compensated
polynomial reduced this to two decreases. Across all fields in the
fresh sample the differing word count fell from 2,332 to 1,506 with
the root correction and then to five. Four were on `18d957e62926ed3e`
seed 5 at words 50, 53, 56 and 59. One was on `407eca669212d400` seed 22
at word 7. All were within two float steps, at most 5.97e−8 absolute.
The wider angle calculation below resolved all five.

All six DXIL modules validated. The full correction cost a median
0.40 µs extra per dispatch (2.55%) compared with the original translation.
The root correction alone cost 0.24 µs (1.74%) in a separate run. Each
measurement used 288 alternating pairs with a UAV barrier on the one-
and four-particle cases in both encodings. The timed binaries matched
that Linux build byte for byte.

On Windows AMD the original translation shortened 265 lengths and
increased 19. It differed on 2,334 of 18,432 particle words. Refining
roots and angles alone still left 840 differences on the first
emitter, up from 705. Preserving the guest multiply-adds through one
final rounding also matters. Both devices now evaluate the reduced
angle in double precision, including the quarter-turn subtraction for
cosine. Windows widens the guest multiply-adds and reciprocal
refinement for these six programs. No half conversions changed.

The fresh replay matched every word on both devices, including all
768 lengths. The isolated timing used 48 alternating pairs per
shader, each interval covering eight dispatches with UAV barriers.
On Windows the median paired change relative to the original ranged
from +115.51% to +150.82%. On Linux it ranged from −1.46% to +3.82%
against the earlier compensated polynomial for the five changed
binaries. The sixth binary was unchanged on Linux. The Windows cost
remains a performance issue. These measurements do not establish a
frame-time impact.

The added visibility and texture-view inputs produced comparable output
for all 86 previously uncovered mirror and studio variants on Linux AMD.
Of these, 33 matched on compared words, 42 needed the float rule and
11 needed RTZ. There were 505 dropped inputs across these programs.
Four mirror variants first wrote comparable words on lit input 13
(seed 67109133). Another, `ed73367110e63422`, reads its mask from table
entry one. All five matched 512 words apiece. This extends the rolling
inventory without establishing coverage for every material state.

A separate material, `e57c072d3369fb39`, has the same shadow and environment
view choices without a quad mask. The first 24 ordinary reference draws
failed on resource dimensions (20), invalid sample coordinates (2) or
the interpreter step limit (2). With the
array and cube views together, the added input based on seed 6 matched
320 words on Linux AMD with no exclusions. The standard four original
inputs still drop, leaving a single usable input.

### Particle vertex accumulation

In `44a6539ff8525b85` and `980d5878e50db14d`, param5.y ends with two
multiply-adds using the same v36. The original Linux AMD translation
failed on eight of 128 seeds per program. The final multiply-add at
byte 4152 now emits the running sum plus the product. Changing all three
multiply-adds instead still failed on seed 53.

Across seeds 1 through 64 of `44a6539ff8525b85`, the number of unequal
param5.y words fell from 381 to 32 and peak absolute error from 0.125
to 0.0009765625. Each updated program completed 256 seeds on Linux AMD,
with 256,551 host words written, zero dropped inputs and zero excluded
words. Per program, 50,740 words used float tolerance, 15,859 used the
RTZ rule and five matched the unfused replay. Keep both conditional.
These are independent draws. The test does not measure temporal drift.

### River sparse textures

The eight RiverSimPacket sparse texture programs had no comparable writes
on the original four inputs. With `--seeds 4 --card-wide`, the verifier
also runs seeds 33554433 through 33554436. The clear kernels use tile
sizes 8 through 32. Decode reads a count followed by up to four records
with distinct coordinates. Encode uses zero output offsets and a small
radius around a moving center to limit concurrent appends.

On Linux AMD the 32 added dispatches produced 7,037 changed reference
words with no exclusions. All eight shaders matched on compared words,
with zero drops or unstable host words. The two Float4 decoders each
excluded one word on original seed 3. The small inputs leave long lists
and ordering across multiple waves untested.

### Alpha prepass visibility

The material mask can be loaded before or during a sequence comparing
one selector register with 1, 2 and 3. The verifier also requires the
discard below 1.0 and checks the descriptor source. If the first four
visible draws have no comparable writes, try the masks on seeds 8, 7
and 9, stopping at the first comparable write.

The first 20 newly covered Linux AMD programs included seven glass
variants and two alpha prepasses that matched exactly. Ten needed RTZ
and one character material needed float tolerance. Ten inputs dropped
across three programs. No comparison threshold changed.

### Voxel visibility

On 115 voxel visibility programs, draws 1–4 used 13.21 GB of
input buffers in aggregate. Restricting the large read-only tables
in 84 programs to measured prefixes reduced that to 202 MB. All
460 reference runs retained the same read addresses, bytes read,
changed outputs and exclusions. These figures sum the input sizes
across draws. They do not measure peak RAM or game performance.

Two programs, `9746c00ac007338d` and `d8669e132473edaf`, changed
nothing on those four draws. Only draw 9 produced comparable words
on inputs 1–12. The verifier adds it to multi-input tests of both
programs and leaves single draws unchanged. Both matched all 64
words apiece on Windows and Linux AMD. The resulting Linux run
covered 27,977 words in 462 draws across all 115 programs, with no
drops, exclusions or repeat differences.

For the earlier nine `PS_VoxelizeVisiblity` variants on Linux AMD, seed 9
accounted for all 64 changed words across the first 16 inputs. In
`280fdcf459a37854` these were render target values. Neither atomic
instruction at 2848 or 2856 ran.

The directed draws retain that material and set the first grid,
a full rectangle and three axis selectors (0, 2 and 4). They clear
the initial buffer and volume. On the first axis, each variant changed
16 buffer words and 6 to 12 volume words in addition to the 64 render
target words. With the original four inputs and all three axes,
the nine programs matched exactly over 2,346 changed words on Linux
AMD. No inputs dropped, no words were excluded and repeated runs agreed.
Other grid configurations and draw ordering remain untested.

### Water surface primitives

The optimized variant `f4f7181d6c0206d6` stages four heap indices in
group-shared memory. The verifier traces those indices back to bytes
4, 8, 12 and 52 of the same 84-byte patch record used by the standard
variant `3c5dd31989876547`. The triangle comparison now checks complete
44-byte records for reordered slots. A swap of fields across records
can preserve the multiset of words while changing the geometry.

For both shaders on both hosts, single seeds 33554433 through 33554436
project a flat patch clipped to 1, 2, 4 or 8 cells per side. The first
three emitted 2, 8 and 32 triangles and matched in order. The last
emitted 128 triangles and matched after sorting records. The four cases
changed 20, 66, 254 and 1,014 words. The Windows inventory uses the
largest case. Linux runs with `--seeds 4 --card-wide` also retain the
ordinary inputs. Original seed 3 exceeded the interpreter step budget
for the optimized shader. The others completed. Keep both shaders
conditional until the consumers of the list are verified.

The `surface_patch` example takes either or both containers. It binds
four 16×16 heap textures, checks all 128 records twice for each input
and verifies the counter buffer and unused slots. On both AMD hosts, each variant
produced identical records after sorting for the constant texture. With a ramp, two records
differed. Both matched when the interpreter changed only its half
conversions to RTZ. The initial Linux comparison isolated two high
halves at byte 8, `3646 → 3645` and `36b2 → 36b1` in hexadecimal.
Each dispatch regenerates the geometry. These results do not measure
accumulation in any downstream consumer.

On the Windows RX 7900 XTX the optimized variant took 39.79% and 39.74%
less GPU time in two runs. Median time per dispatch fell from 71.34 to
42.96 µs and from 71.29 to 42.95 µs. Linux AMD median paired reductions
ranged from 17.35% to 32.42% over four runs. Two Linux runs reversed
direction when considering only pairs that started with the standard
shader. Each run alternated order for four warmup and 20 measured pairs.
Each interval used eight dispatches of 64 identical patches with UAV
barriers and capacity for 65,536 triangles. Each check compared counters,
the reserved first slot and all records against 512 copies of the
single-patch reference. This workload stresses shared counters. It does
not establish interchangeability of the two archive shaders.

### Irradiance cache verification queue

For `5a51983c7d66607b`, the original inputs did not reach a store. A
probe can select any of 64 rays. Its six words per ray require 384
words, beyond the ordinary 256-word test view. The directed inputs
provide all 64 records, start the append counter at three and compare
a dark probe with a white cache at a threshold of 0.5. The final
control uses black on both sides.

| Seed | Candidate lanes | Appended | Changed words |
| --- | ---: | ---: | ---: |
| 33554433 | 1 | 1 | 9 |
| 33554434 | 17 | 17 | 137 |
| 33554435 | 32 with lanes 1, 4, …, 31 invalid | 21 | 169 |
| 33554436 | 32 with matching radiance | 0 | 0 |

Linux AMD matched 315 changed words over four ordinary and four
directed inputs with `--seeds 4 --card-wide`. Windows AMD ran the
directed seeds individually to limit memory. Each positive case
matched without exclusions or tolerance. The inventory uses the
mixed wave for Windows. WARP could not run this shader.

Run `cargo run -p shader-diff --example shade_verify -- CONTAINER`
to check the full buffers independently. On both hosts the reference
and GPU matched the expected invalidation bits, packed records in
lane order and counter, including unused slots and the three earlier
records. The zero-write control also matched. These inputs exercise
one wave and a simplified lighting setup. They do not establish
ordering across waves or cover arbitrary scene lighting.

### Unmasked glare blur

Each pass computes a direction with cosine and sine at offsets 316
and 320, then a jitter value from a second sine at 432. Multiplying
by about 43,758 before taking the fractional part can turn a rounding
difference into a jump across the texture. The eight unmasked passes
now evaluate those three instructions in turns with compensated
float32 arithmetic on both AMD hosts. The masked shaders are unchanged.

Run `cargo run -p shader-diff --example glare_jitter -- CONTAINERS...`
with the following keys in order to reproduce the synthetic sequence.

```text
691ab0d539b9f51e 1fce7acf22f4114c 09232bae5a0a5570 33752667e35cad09
357225cb9dbd788c 839fde69821ee364 736a6cca2e05cb59 5760126ef26add10
```

The test samples two ramps and a checkerboard at 16 angles with four
taps. All 16 controls without jitter matched per pass. Each jittered
pass started from the same image for the comparison below. Times are
Linux AMD GPU timestamps for pass zero. Each interval repeated the 8×8
draw 64 times. Four versions rotated order over 16 rounds for each
of four angles. The paired medians omit the first four rounds per angle.

| Calculation | Changed RGB words of 3,072 | Peak absolute error | Median µs/draw | Paired change |
| --- | ---: | ---: | ---: | ---: |
| Original | 2,544 | 0.226310 | 0.400 | — |
| Corrected direction alone | 2,465 | 0.226310 | 0.449 | +12.6% |
| Corrected direction and shorter sine polynomial | 2,219 | 0.033439 | 0.468 | +17.6% |
| Both compensated | 3 | 0.000864 | 0.538 | +34.7% |

The three residual differences sum to +0.000611 per pass. The corrected
version costs more but removes the large sample jumps on these inputs.
Frame cost is unknown. With `--seeds 16 --card-wide`, each corrected pass
needed float tolerance on 102 of 4,096 written words with no exclusions
or drops. Keep the conditional verdict.

In a separate sequence each side consumed its own preceding output.
The GPU also ran on the interpreter's preceding output as a control.
Peak absolute error decreased at every step, reaching 0.002878 on the
original and 0.000003952 on the corrected path at pass eight. The peak
difference from the GPU control fell from 0.000187 at pass two to
0.00000152 at pass eight on the corrected path. This filter attenuates
the test image. These results do not establish the game's pass order,
longer-term behavior or absence of bias.

On Windows AMD the original path changed 2,387 of 3,072 RGB words
per pass with a peak error of 0.226310. Compensated float32 produced
the same three residual differences as Linux. The peak error at pass
eight fell from 0.002840 to 0.000003951. A double-precision sine
matched all samples and feedback controls but cost substantially more.

| Windows calculation | Median µs/draw, pass zero | Paired change |
| --- | ---: | ---: |
| Original | 0.306 | — |
| Compensated float32 | 0.346 | +13.0% |
| Double-precision sine | 1.507 | +391.2% |

Each alternative ran against the original in alternating order at
angles 0, 4, 8 and 12. GPU timestamps covered 64 draws per interval
with 48 pairs after warmup per comparison. Both corrections gave
identical AMD archive reports on 16 inputs per shader, including
102 float checks per 4,096 words. WARP's unfused counts differed.
Keep the AMD results conditional. The measurements cover a single
8×8 tile and do not establish frame cost.

### Geometry image rasterization

For `2d6bfdace895de59` the ordinary inputs never changed the output.
Four additional inputs project an 8×8 patch of a 32×32 position image
onto a 16×16 pixel region. Each triangle updates three adjacent planes
using unsigned atomic maximum. The first two pack depth with a coordinate.
The third stores depth. The position image has a border so neighboring
LOD reads stay in bounds.

Run `--seeds 12 --card-wide` for all 16 inputs. Windows and Linux AMD
matched all 2,688 changed words without tolerance, exclusions, unstable
words or dropped inputs. Separate Linux AMD replays gave these counts.

| Single seed | Patch | Changed words |
| --- | --- | ---: |
| 33554433 | Constant depth 0.25 | 768 |
| 33554434 | Mirrored horizontally at depth 0.5 | 768 |
| 33554435 | Increasing depth along x | 768 |
| 33554436 | Negative depth on the left half | 384 |

These cases exercise one group and a uniform LOD. They leave transitions
between different LODs and contention across groups untested.

### Geometry image resolve

Run `cargo run -p shader-diff --example geometry_resolve -- RASTERIZER RESOLVE`
with `2d6bfdace895de59` and `57632f2eb0635dde`. After checking the packed
image against the interpreter, the test reads it back and supplies a crop
and the position texture to the resolve draw. This tests compatible
bindings. It does not establish the game's resource pairing or barriers.

Linux AMD wrote 8,512 words across the four patches with two projections.
All 248 differences were in the two channels of the fifth target.
With identity projection, 147 were higher on the GPU and none lower.
With X and Y reversed, 101 were lower and none higher. Peak absolute
error was 3.815e-6 in both directions. The other four targets and depth
matched exactly. No inputs were dropped or words excluded. Keep this
conditional because the direction depends on projection. Independent
draws cannot measure feedback drift.

Windows AMD reproduced those 248 differences with the same signs and
peak magnitudes. The last pixel of the fourth target also moved from
0.49995604 to 0.49995607 in its first channel on every draw. The
verifier attributes those eight one-step increases to possible product
reassociation. The primary verdict counts only those eight. Keep both
effects visible when reviewing the Windows result.

### Dynamic decals

For `fd72236761f3cfd9` and `5011c961c696f7e4`, run `--seeds 12 --card-wide`.
The twelve ordinary inputs discard every pixel. Four additional draws
set a wide projection box, turn off the early mask and vary the flat
vertex opacity and a constant RGBA texture selected through the heap.
The entity mask samples alpha, which the original single-channel
texture supplied as one. In these draws its red output takes the values
0.0625, 0.25, 0.5625 and 1. This checks opacity and texture selection.
It leaves spatial variation and the edges of the projection box open.

Linux AMD matched all 1,024 entity mask words exactly. The forward
shader wrote 1,896 words across two targets. Only the first target
needed float tolerance, with ten higher values and eleven lower.
Neither replay dropped inputs or excluded words. Keep the forward
result conditional. Windows AMD replays are pending.

### Instance culling

The batch generator uses one group with one to four inline instances,
separate counter and output regions, and a validation mask appropriate
to the variant. The SLOD count at byte 120 of the distance record shares
its location with the start of a half-open range on the tree imposter
path. The two inputs need different values.

Linux AMD matched all 23 writable variants on compared words. With
`--seeds 4 --card-wide`, 21 variants wrote 18 words each without drops
or exclusions. SLOD reflection and no-cull each wrote 11 words including
one excluded word and dropped three original inputs. The four added
inputs alone produced 1, 2, 3 and 4 comparable words on each SLOD shader
without exclusions. The test does not establish ordering across groups.

Commit `60d08bc7` limits read-only tables for the fixed instance
inputs. Across all 26 programs the largest input fell from 84,071,856
to 456,192 bytes. All 226 successful reference traces matched the
original read and output signatures. The same six SLOD inputs
dropped. Linux AMD reports matched byte for byte.

The first four writable programs `07139fa076867d69`, `0b3e34ae77f616b4`,
`17af15c4015cb4b6` and `21f7ad7863620328` now match on Windows AMD.
All four covered 18 words each across eight inputs with no drops,
exclusions or changes on repeat.

### Read-only imposter culling

Three imposter programs read buffers and images but have no observable
writes. The verifier restricts this check to the three keys below.
It decodes both sides of reachable console branches, rejects unknown
operations and checks for writable bindings. The DXIL census must
find buffer reads, matching loop and iteration-counter counts, and no
stores, atomics, barriers or discards. Each program passed separate
DXIL validation. Linux AMD cold shader dumps with `RADV_DEBUG=shaders`
showed only `s_endpgm` in each final compute pipeline.

All 48 dispatches with `--seeds 16 --card-wide` completed on Linux AMD
with unchanged buffers, no excluded words and no drops. The audit
labels them read-only in the exact totals. No output words contributed
to the comparison. Completion applies to these inputs only. The console
loops have counter comparisons but may take many iterations on other
data. Windows AMD also completed all 48 dispatches unchanged, with the
same read-only checks, no exclusions and no drops.

| Program | Decoded instructions through termination | Final offset |
| --- | ---: | ---: |
| `2b4d837bac705f57` | 850 | 4404 |
| `662066070a554a06` | 934 | 4732 |
| `c82b690ff676472a` | 830 | 4316 |

### Alpha prepass fire lists

A random list head could lead back to the same node until the reference
exhausted its step budget. Six variants take that head from flat
`attr1.z` and use table 0 entries 32, 42 and 84. The added input keeps
the visible material of seed 3 and supplies a single record followed by
a terminator. Reproduce it with `--seed 67109635 --card-wide`.

On Linux AMD the added input wrote 4,086 words across six programs.
122 needed the RTZ rule, with no exclusions, unstable words or drops.
The full four-seed run with supplemental draws dropped six other inputs.
Two programs previously without comparable writes, `6d396155cc78dc52`
and `f02a614d42acda00`, now compare 629 words each.

### Textured fire normal

In `ef3c26559cad6bc2`, only lane zero survived at the normal swizzles
starting at 0x3d34. Reads of lanes 2 and 1 returned 0.49253404 and
0.76541054 on Linux AMD. The reference returned zero for both. The
resulting normal changed a texture coordinate at 0xab7c. On the original
seed 67109126, pixel zero's first channel of target 1 was 0.98960906
against 0.96863186 in the reference.

A later discard left both paths in the branch region. The translator now
tracks which lanes entered each single-entry arm up to its join for this
shader. Both swizzles returned zero in the diagnostic. With the original
inputs all 416 written words matched exactly without exclusions or drops.
DXIL validated at both host wave limits.

Random fire lists also cycled in both scalar and per-lane walks. The
verifier sets flat attr9.x to head zero and supplies one record followed
by a terminator. With that list the old translation still failed on seed
67109126 (0.8598292 versus 0.8398031). The fixed translation matched
exactly there. The four-seed batch includes three lit inputs and a
visibility control. Eight inputs wrote 456 words with zero drops,
exclusions or host variation. Of 17 words inside float tolerance, 14
were lower and three higher on AMD. To bound memory, seeds 5 through
12 ran separately. Seeds 6 and 8 matched exactly on 8 and 48 written
words respectively. The other six had no comparable writes. Keep this
result conditional and the direction under review. Windows AMD replay
is pending.

On Linux AMD, 40 alternating timed pairs per lit seed after two warm-up
pairs gave median paired draw time changes of −0.69%, −0.79% and −0.01%
for seeds 67109126, 67109123 and 67109133. Each timestamp interval covered
64 draws. These sub-percent changes show no clear performance cost on
this workload.

### Half-precision graph operations

On Linux AMD all eight previously silent matrix and broadcast programs
matched for `--seeds 4 --card-wide` with 3,800 changed words, zero drops
and zero exclusions. The supplemental seeds 33554433 through 33554436
use sides 8, 16, 24 and 32 with finite signed halves.

For each supplemental seed, a separate check fed each implementation
its own buffers after each dispatch for 32 dispatches. All 1,024 full
buffer comparisons matched byte for byte. Only the three matrix products
`0709e8356abd9082`, `6831220e1ed5878f` and `f8425d3c03df62a0` actually
accumulated on these inputs. Together they changed 184,320 half values
across 384 dispatches. The vector products start at block zero, so this
does not cover accumulation from subsequent vector blocks.

### Water tessellation textures

On Linux AMD the four supplemental tile inputs per shader (33554433
through 33554436) exercised all ten gradient, patch error, subdivision
and histogram shaders. They changed 1,801 words with no races or drops.
The three subdivision shaders each dropped three of the original random
inputs, which are still part of the four-seed suite.

Only the gradient shader `dce3e0218da95d42` needed float tolerance.
On seed 33554434, 15 words differed, eight higher and seven lower.
The largest gap was 17 float32 steps at word 201, from -0.13304558 to
-0.13304533. The shader writes to a separate target. This small sample
does not establish unbiased error or cover reuse by downstream passes.

The default suite now also supplies block one for all four vector
kernels, seeds 33554437 through 33554440. The tail contains 4, 8, 12
or 16 rows after the first 256. The extra inputs added 160 matching
words on Linux AMD, bringing the graph total to 3,960. Feeding each
side its own previous output for 32 runs per tail changed 10,240 halves.
All 512 full-buffer comparisons were identical. These finite inputs
do not test NaN payload preservation.

In a separate Linux RADV disassembly check on seed 33554434, the aligned
transpose vector kernel `b22a16a178976e1b` expanded from 217 console
instructions through the first end instruction to 831 host instructions.
The host emitted 72 lane permutations (`ds_bpermute_b32`) and 72 DPP
moves. A faster reduction must preserve the half-add order and handle
inactive lanes, especially for the partial blocks above. These are
static counts, not GPU timings.

### Long pixel loops

Fourteen terminating loops exceeded 128 passes on Linux AMD. These
comprised four masked Gaussian filters, three vehicle materials, six
tiled upscale programs and one voxel visibility program. The longest
ran 240 passes. Only those backward branches now get a 256-pass limit,
identified by code length, code hash and destination. Some branches
restore the execution mask before jumping back to the loop header.
The compiler recognizes that extra block when placing the counter.

All 14 DXIL containers validated. Each ran the original four inputs
without drops, excluded words or variation across host repeats. Five
programs matched exactly. Nine used float tolerance on 1,211 of the
32,538 host words written across the batch. No Linux inventory rows
remain classified as cut short. Thirteen Windows results still record
the old cap and one is pending.

Run `cargo run -p shader-diff --example gaussian_loop_check -- HORIZONTAL VERTICAL`
with `a8c15d25bd5372b5` and `467e87cc8691a377`. Only the last tap
has nonzero weight. Both programs kept every pixel at 1, 127, 128,
129, 240, 255 and 256 taps. At 257 both discarded all 64 pixels.
The limit still truncates longer inputs. It can also increase the
work done on invalid counts in these specific loops.

### Fixed-count BRDF integration

The interpreter had flagged three BRDF shaders as cut at 128 iterations.
The translator already proves their literal loop counts. The emitted DXIL
has six loops across these three shaders and zero stage-limit counters.
The interpreter now uses the same proof when a wave hits the limit.
The other 18 Linux loop-cut programs initially had counters on their
long-running loops.

On Linux AMD all four inputs ran for each BRDF variant. Beckmann
(`8992ac65c3b6b5eb`) and thin film (`f9b6e2728e0628b0`) needed float
tolerance for 215 of 768 and 210 of 1,024 words respectively.
Keep `a467d848ace5810d` under review. On seed 2, words 168 and 169
differed by about 0.039 from the reference. The shader divides the
input coordinates by W, giving Y above 6 on that pixel.

A separate replay with attribute zero set to (x, y, 0, 1) in [0, 1]
gave a maximum absolute difference of 4.18e-7 or less. The host was
higher on 166 words and lower on 422. The signed sum was about -9.88e-6
across 1,024 words. The inputs repeat across pixels, so these counts
are correlated. The direction warrants further review before accepting
the mixed-fusion result.

### Indirect lighting probes

Six compute shaders matched exactly on Linux AMD over 2,075 changed
words with no excluded or unstable writes. Seeds 33554433 through
33554436 supply a single probe tile, a row of independent shader bins,
or up to four disjoint cache bricks. Both geometry streams feed the
bins. Ray counts range from 8 to 32.

The depth integration shader `88427a63493a5fe2` squares a dimension from
byte 0x588 of the probe settings before walking the tile in steps of 32.
All four original inputs exhausted the instruction budget. They remain
recorded as drops. Tiles of side 2, 4, 6 and 8 exercised 744 changed
words, including the border. The shading-change test reaches one atomic
per tile. Concurrent updates at the same texel remain untested.

### Irradiance cache spatial filtering

Run `cargo run -p shader-diff --example probe_feedback -- CONTAINER`
for `09b5889f51b2bf19`. Repeating the original dispatch with its input
unchanged gave the same result each time. For the feedback test, each
path copies its own 56-byte records from table 1 entry 5 to entry 2
before the next dispatch. Seed 15 supplies the layout. Twelve patterns
vary the first 18 half coefficients per record. This tests repeated
filtering without assuming a particular number of passes per frame.

On Linux AMD the original shader matched the RTZ model on all 384
dispatches. For pattern 5 each affected coefficient was one half step
low. The count grew and then stabilized. The fresh control applies RTZ
once to the latest reference state.

| Pass | 1 | 2 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Coefficients differing with feedback | 34 | 40 | 56 | 59 | 59 | 59 |
| Fresh control | 34 | 25 | 43 | 22 | 23 | 23 |

Native RNE in the spatial filter matched the full output buffer on
all 384 dispatches. Both DXIL versions validated. Median paired GPU
time rose 0.62% over 200 alternating pairs on four two-group inputs.
Total interval time fell 2.13%. These small timings do not establish
a frame cost. The separate 16-seed archive replay still needed float
tolerance on two of 252 words with no drops or exclusions.

Windows AMD failed the first feedback update with native DXIL FpTrunc.
In the 16-seed test, 93 words needed RTZ. Explicit RNE matched all 384
feedback dispatches on Windows and reproduced the Linux archive result
of two float-tolerance words. The Wine build retained native conversion
and passed the same feedback test again.

The integration pass `0a5d4f9047b3dce4` retained RTZ. Repeating its
four original inputs for 32 dispatches showed no inherited error.
The 16-seed replay required RTZ on 195 words and float tolerance on
124, with 14 excluded.

### Decal hit detection

For `b33d65393cc79e79`, the four original random lists still run past the
reference budget. Seeds 33554433 through 33554436 bind a single indexed
triangle with the actual heap indices of the two generated views.
The query heights are 0.25, 0.5, 0.75 and 8 at radius 2. On Linux AMD
the first three squared distances were exactly 0.0625, 0.25 and 0.5625.
The miss returned four zero words and the largest finite float32 value.
Each full buffer matched the reference byte for byte. Multi-triangle
selection and compressed geometry still need separate coverage.

### Bounding the fusion check

The old fusion check stopped comparing a word whenever the fused and
unfused references differed beyond tolerance. Even a host value outside
both references could disappear from the mismatch list. The verifier
now reserves `fusion-sensitive` for finite floats strictly between the
two references and keeps zero-sign checks. Outside this interval the
ordinary wider replay runs before a discrepancy is reported. A mixed
sequence could also produce a value outside that interval. The interval
alone proves no such sequence, so the audit counts both the old and
new fusion-sensitive verdicts as unresolved.

The Linux AMD rerun covered all 56 previously fusion-sensitive programs
with four seeds and `--card-wide`. Of those, 26 matched within the
existing approximation rules after wider replay, including the two
disputed BRDF words above. The BRDF skew still needs investigation.
Ten programs remained inside the interval without an explanation.
Twenty had discrepancies, including 15 mirror skinning variants, three
octahedral variants and two tiled weathering variants.

For `5a7715ebba7ac820`, seed 1, capture words 40–42 are a normalized
cross product. The input vectors in parameters 6 and 7 are almost
parallel. The reference Z components were -0.9504866 with fusion and
zero without. Linux AMD produced +0.99813586. All 15 variants produced
this same result at the first vertex, across two different parameter
layouts. Check real mesh inputs for degenerate tangent frames before
attributing this to a translation defect. No rounding policy changed.

### Skinning inputs and register reuse

The seed 1 case above used a 48-byte bone transform whose first column
contained only subnormal floats. For example, at byte 1892 of
`5a7715ebba7ac820` the middle row loads into v50–v53. At 1944 the
shader multiplies v50 as a float. At 1988 it puts the low 12 bits of
v46 in v50. The verifier followed the previous destination through that
mask into a buffer index, so it generated small aligned integers for
the transform. Those bits flush to zero as floats. Substituting identity
transforms in slot 0, entry 5 alone reduced the largest observed error
from 1.95 to about 1.5e-7.

When classifying a whole record word with an explicit float use, the
generator now ignores the old destination preserved for inactive lanes
by ordinary full-width vector masks and adds. Explicit operands still
count. This changes test inputs only. The original degenerate frame
remains a stress case with different results.

With the corrected inputs, all 15 variants matched within float tolerance
on Linux AMD over four seeds. Across 16 seeds each, all 15 needed the
unfused reference for 37 words apiece, with no dropped seeds. The mesh
comparisons still exclude undefined outputs. These results remain
conditional. This draw provides no evidence of rounding drift over time.

### Half-wave broadcasts in the transpose kernels

For a wave of 64, the last step of the balanced half sum can broadcast
one result per half. The first five additions in each lane and the final
half-precision rounding are unchanged. When lanes have left, the ballot
selects an active source and an empty half contributes zero. The reference
interpreter and Linux AMD passed 13 mask cases including single lanes
31 and 63 and the pair straddling the boundary.

On Linux AMD through VKD3D-Proton and RADV, all eight graph shaders
matched. All four vector kernels matched for 32 feedback dispatches
each on tails of 4, 8, 12 and 16 elements. Both transpose kernels also
matched on tails of 28, 32, 60, 64, 124, 128, 132, 252 and 256 with
pseudorandom finite signed half inputs. Each side consumed its own output.
All 1,088 dispatches matched across all buffers.

| Transpose kernel | RADV instructions before → after | Median µs before → after | Median paired time reduction |
| --- | ---: | ---: | ---: |
| Aligned `b22a16a178976e1b` | 831 → 784 | 27.251 → 24.606 | 9.86% |
| `a26a38d61f256901` | 1,188 → 1,137 | 29.483 → 25.352 | 13.43% |

The local timing harness used block zero, 256 rows, 1,024 columns and
64 groups. Each timestamp interval covered 40 dispatches with a UAV
barrier after each. The old and new binaries alternated order. Six runs
each discarded two warmup pairs and kept 16, giving 96 pairs per kernel.
Outputs matched across versions. Other verification jobs were active,
so these timings describe that workload on this host. Windows AMD timing
remains open.

### Luminance histogram counters

The random viewports of `bf7d40e70aecfd3f` and `214cae4f6e1ef745` did
not produce a comparable write. The default suite adds 16-column images
of heights 8, 16, 24 and 32 (seeds 33554433–33554436). The inputs place
every pixel in one of seven known log bins, alternating the RGB and
separate luminance inputs. The weighted variant reads a depth ramp.
On Linux AMD the count bins summed to 128, 256, 384 and 512 respectively
in both kernels, and all 28 counts per kernel matched exactly.

For the 24-row input, seven depth-weighted totals differed. The previous
verifier accepted those integers through the float approximation replay.
The isolated-group sum check already protects independent integer atomic
additions across multiple groups. The same exact comparison now applies
to single-group counters without ordinary stores. A negative control
removes one increment and supplies the wrong value as an alternate float
replay. The verifier must report the lost increment.

On seed 33554435 the first affected bin (31) held 311587 in the reference
and 313332 on Linux AMD. Both totals across bins were 2189226. The shader
multiplies the depth height by the reciprocal of the viewport height
before truncating the scaled row coordinate. Reducing only the depth
height at byte 164 by one float32 step reproduced the GPU bins on the
reference. Increasing it one step reproduced the original reference bins
on the GPU. The translated depth coordinate
truncated to the preceding row. This is independent of half-precision
rounding.

The correction refines the viewport reciprocals at `0x140` and `0x154`
in the depth-weighted kernel using the fused residual. The other
reciprocals and the unweighted kernel keep their usual lowering.
The four extra default inputs cover partial groups and unequal depth
and luminance dimensions. All 112 written counter words matched exactly
on Linux AMD with no dropped inputs.

In a separate sweep, width or height varied from 8 through 96 with
the other dimension fixed at 16. Before the correction 39 of 178 inputs
differed on 247 weighted counters in total. Afterward all counters matched.
Another 242 inputs varied each dimension through 128 with the corresponding
depth dimension doubled plus one. Every bin matched across those inputs
as well. Together these sweeps counted 411,392 pixels.

For timing, four Linux AMD runs used alternating order with 12 measured
pairs per run after two warmup pairs. GPU timestamps covered 40 dispatches
with UAV barriers per measurement. At 480×240 the median fell from 126.00
to 113.75 µs and at 960×480 from 498.29 to 467.45 µs. The corrected path
won 45 and 48 of 48 pairs respectively. The 24×16 and 96×16 strips took
about 0.5% longer. Only the timing runs reused counters.

### Water histogram replacement replay

On Linux AMD, recompiling the default `6d3ba582b26aca9e` replacement
with DXC (`cs_6_6`, entry `main`, `-O3`) and running `shader-diff` with
`--hand`, its matching user-data declaration, `--seeds 64 --card-wide`
matched all 6551 written words with no exclusions or dropped inputs.
The separate translation failure remains reproducible in the earlier
[water histogram investigation](shader-archive-verification.md#water-histogram-reduction).

### Deferred material export on target 4

The Linux AMD four-seed replay with the revised inputs exposed the same
one-step float32 difference on seed 1 in `3806161a83c0091a`,
`f437f35f8cab13b2`, `5dea147e455d1197` and `20f0567b27a1fa9d`.
Stream word 1049 is pixel 43, target 4, component 1 (24 words per pixel).
The interpreter produced `0x3ef39814` and the GPU produced `0x3ef39815`.
The verifier found no applicable approximation rule for this word.
Keep all four unresolved.

For `3806161a83c0091a`, `--seeds 16 --card-wide` reproduced just that
mismatch. A separate trace compared target 4 component 1 on seeds 1–64
one draw at a time, skipping excluded words. Of 217 changed values, 139
increased and 78 decreased. GPU minus reference summed to +1.818e-6,
the sum of absolute errors was 1.404e-5 and the largest change was
4.768e-7. The initial approximation probe marked 215 changes. The wider
verifier accepted the additional seed 56 case within tolerance when
replayed with `--seed 56 --card-wide`.

The verifier patches pixel exports to capture full float32 values.
Converting each pair separately to binary16 gave matching halves for
all 217 pairs with RTZ and also with RNE. Keep the directional imbalance
under review. Independent draws do not establish accumulation, and the
half conversion cannot explain the full-precision mismatch.

## Projected decal color feedback

Run `cargo run -p shader-diff --example decal_feedback -- CONTAINER DXIL`
for `c4183d3cbee28e8e` and `e4a9f58e3acfcf7b`. Each of four synthetic
8×8 inputs feeds all six float G-buffer outputs back for 32 steps.
The example reports the count, maximum absolute difference and signed
sum for each table entry. History compares the independent GPU and
interpreter runs. Control compares a GPU dispatch on interpreter inputs
with the interpreter. Inherited compares the two GPU runs.

On Linux RADV Raphael, cases 1 and 2 left linear RGB unchanged.
The old replacements repeatedly decoded and encoded the same pixels.
The peak error on entry 11 grew from 8.94e-8 to 4.47e-7 by step five
and stayed there. The control stayed at 8.94e-8. Preserving the original
encoded color removed that drift on both shaders. For one and two
front-facing decals the largest remaining difference across all targets
was 1.20e-7 or less. This conversion uses float32. Changing the half
rounding mode would leave it untouched.

A separate sweep of 256 grayscale levels still showed float differences
up to 1.20e-7. All results matched after 8-bit quantization. The test
does not establish the game's storage format or number of passes.
Median GPU times on 64 tiles ranged from 4.1% slower to 4.8% faster
across the eight cases, with 16 measured pairs per case. There was no
consistent speedup.

## Particle pre-render feedback

Run `cargo run --release -p shader-diff --example particle_feedback -- SPRITE TRAIL`
with the two original containers. Each path keeps its own 164-byte particle
records between dispatches. The control runs the GPU on the latest
reference records. Other bindings reset to the original input at each step.

| Linux AMD shader | Differing byte offsets in a record | Differing packed words at each update across 16 seeds |
| --- | --- | ---: |
| Sprite `c9da71da40af2e28` | 72, 76, 88, 92 | 515 |
| Trail `77095215a4b360e5` | 88 | 46 |

Across 32 updates per input, the GPU matched the fresh GPU control
byte for byte on all 1,024 comparisons. No particle word was excluded.
The interpreter flagged potential races in separate buffers, which
also compared equal. Each differing half was one step toward zero.
Both programs load bytes 0–55 and 100–163 from the records, skipping
all the differing fields. Keep RTZ here. The test covers repeated
pre-render dispatches in isolation. It does not exercise other passes
that may consume these records.

## Packed atlas and tile outputs

The sprite light atlas (`2561af9577c47289`) uses table 1 entry 12 for
float colors and entry 13 for four copies of an RGB9E5 word. Raster
classification (`b8f3f7979d6bbc50`) writes packed tile coordinates and
flags at table 0 entry 60. Both packed outputs use float views. The
verifier checks these bits without float tolerance or NaN equivalence.
A light atlas can also match one complete RTZ replay bit for bit. This
replay uses no perturbations, extra rounding steps or unfused operations.
A mixture of the two results across pixels remains a discrepancy.

On Linux AMD, directed atlas seed 33554434 produced `0x4adfcce0` in
the interpreter and `0x4adfcae0` in the translation for all 64 pixels.
The latter is one green mantissa step lower. It matches an RTZ replay
and lies one bit step from a perturbed result (`0x4adfcadf`). The old
comparison counted all 256 copies under float tolerance. Those copies
now count as RTZ differences. No repeated accumulation was tested for
this output.

The default replacement matched all 512 packed words in the two cases.
On the paired float outputs it differed in 39 of 512 words, 23 higher
and 16 lower, with peak absolute error below 1.4e-9. Both formats use
one 8×8 sprite and four 4×4 sprites. The latter packed case includes
clamping negative colors to black. Neither shader dropped any inputs.

### Connected trails and nonlocal lighting

The trail cases connect four records with positive alpha, nonzero normals
and unit width. In `c06aa62112ffba4c` the initial unconnected records
had produced only black. On lit segments, six packed pixels differed
from the console in seed 33554436. All 24 words matched the isolated
RTZ replay, including one pixel where the shared exponent changed.
Of 384 words, 191 also required float tolerance on the float target.
The maximum absolute float difference was 0.000234 or less. Keep this
case conditional. The nonlocal variants `cabb87599722e59a` (sprite) and
`e8f6ae0597846841` (trail) matched packed words exactly and required
float tolerance for 48 of 1,024 and four of 384 words respectively.
All four translations ran on Linux AMD with no dropped inputs.

## Shadow mask generation

Four raster shadow kernels had no comparable writes on the original
12 seeds. Four supplemental inputs select an 8×8 tile, set bit 6 for
hair-only passes and clear it for checkerboard passes. The first slice
of the light grid selects word zero and the next slice enables a single
light. The light indexes a tile at the origin. A two-by-two atlas and
zeroed counters allow nonuniform masks to allocate a cell.

On Linux AMD all 16 inputs per shader ran without drops, exclusions
or unstable words. All 407 written words matched exactly. Windows AMD
still has the original no-coverage results.

| Program | Mask | Written words |
| --- | --- | ---: |
| `0a5ecfee6b79e13b` | Hair only | 71 |
| `888af37a584acf98` | Hair only, screen-space sampling | 133 |
| `47608b6c13152cd1` | Checkerboard, screen-space sampling | 134 |
| `5cf00dc39042edaf` | Checkerboard without hair | 69 |

## Shadow mask rounding under repeated filtering

Run `cargo run -p shader-diff --example shadow_feedback -- CONTAINER`
for `a7ea75e2653e54d1` and `0ea6fac38d096770`. This stress test feeds
only the written 8×8 tile back into the input atlas. It leaves neighboring
tiles alone. The two paths have independent histories. A control runs
RTZ on each new interpreter input. The test covers ten patterns per
shader. It does not establish how many passes use the tile in a frame.

Linux AMD through RADV and VKD3D-Proton matched the RTZ model on all
640 dispatches before the change. Each nonzero error at step 32 was
downward. The table sums absolute differences in quantization levels
over 640 samples per shader and step.

| Format | Step 1 | Step 32 | Step 32 control | Largest step 32 error | Step 32 after fix |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8-bit | 35 | 648 | 32 | 6 | 0 |
| Two 4-bit samples per byte | 23 | 63 | 13 | 2 | 0 |

Both LDS denoisers now round their nine normalized samples to nearest
even. For all possible inputs, the scaled value is zero or a normal half
magnitude away from halfway ties. Adding 0x1000 to the float bits before
truncation gives the nearest half. All 640 GPU dispatches matched the
reference after the change. The direct and packed non-LDS variants keep
their previous rounding. All four variants matched exactly across 608
written words with four ordinary and four directed inputs each.

On 256 tiles the median paired time increase was 1.6% for 8-bit and
2.4% for packed masks. Each kernel had 192 measured pairs across four
runs, alternating order with 40 dispatches per timing interval.

Native Windows AMD matched all 640 dispatches with the same RTZ drift
and control totals as Linux. The four standard translations also matched
all 608 written words over eight inputs each. Both Poisson-disc translations
matched 256 words each across the same eight inputs in smaller batches.
The selected handwritten Poisson-disc shaders separately matched 256
words each. Each directed input wrote 64 words and the four ordinary
inputs changed none. Windows timing remains pending.

## Vertex programs that export only zeros

Nine `VS_NoStripImmutableTable` programs export zeros on every channel
in the host stream signature. Their ordinary draws left the zero-filled
stream unchanged. For vertex batches with no comparable writes and a
successful seed 1, the verifier repeats that input with the stream
prefilled with 0x42 bytes. Replay with `--seed 536870917`. Undefined
channels and unavailable clip distances retain the usual exclusions.

All nine matched exactly on Linux AMD with four ordinary draws and the
additional marker draw. Each program changed 2,880 words, 30 per vertex
across 96 vertices. These are stream comparisons only.

## In-place weathering and helper pixels

In `487e8257a4b63d38`, seed 2, the normal at (4, 7) agreed before
the height derivatives. Its upper neighbor contributed zero on the
interpreter and 0.16172552 to the first position component on Linux
AMD. Suppressing the earlier image stores made the derivatives agree.
The reference used to run triangles sharing that footprint in separate
waves. The later triangle's helper could see an earlier update.

For pixel shaders with a writable image, image loads, stores and
`ds_swizzle_b32`, the reference now keeps all triangles covering the
same 2×2 block in one wave. This models reading the original texels
before updating them. It does not guarantee a particular GPU schedule.
The draw, inputs and tolerances are unchanged.

With four seeds on Linux AMD, `487e8257a4b63d38`, `17b5286d402a7c0c`,
`45d9a44b8aaa1a1e` and `faf3572725cb7766` now agree conditionally.
All four use float tolerance. The second also excludes 27 words.
Windows AMD now agrees conditionally on the last three. For
`45d9a44b8aaa1a1e` seed 4, WARP still differed in four words.

Four packed normals still differ. In diagnostic runs, filling one
filtered texture with its first texel reduced each pre-pack normal
difference to at most 2.5e-7 per component. The original inputs still
fail. Table 1 entry 7 affects `19b016f8eefc8642` and `979be1a39ef9a780`.
Table 0 entry 58 affects `37849edc52ccf0e0` and `7c7b0727a2a9363b`.
This control cannot distinguish sampler rounding from differences in
coordinates or derivatives.

### Divergent mip queries

Grouping the footprints in a replay of all 128 weathering pixel programs
on Linux AMD gave two exact results, 113 within approximations, nine
unfused and the four failures above. Two of those four now have a
separate conditional explanation.

In `37849edc52ccf0e0` seed 4 and `7c7b0727a2a9363b` seed 3, the
level query for table 0 entry 58 reads neighbors that missed coordinate
updates. The bottom-right pixel alone can take this branch. The usual
derivatives use the top row and left column, so neither includes that
pixel. Replaying with that pixel's own row and column selected level
4 instead of 2 and level 2 instead of 0 respectively. Both packed
normals then matched bit for bit.

The verifier repeats only pixel draws that encounter stale coordinates
at a 2D level query. Only affected queries use fine derivatives. Every
word changed by this replay must match exactly as a set, and every
remaining mismatch must belong to it. The `fine_lod` count is a subset
of the reported float count. Each program required this rule for one
word. Across four inputs each, 27 and six words respectively were
excluded by existing rules, with no dropped inputs or unstable host
words. This is evidence of sensitivity to divergent derivatives. It
does not establish a console mip choice for undefined neighbors.
Windows reproduced both fine derivative matches, with the same exclusion counts.

### Wet underwater decal normal

On Linux AMD, seed 3 of `979be1a39ef9a780` reaches the reciprocal
square root at `0x2938` with squared length 1 − 2⁻²³ on both paths.
The exact reciprocal root lies just above halfway between 1 and the
next larger float. The hardware estimate and a float Newton step both
gave 1. The reference rounded up. Subsequent cancellation and another
normalization amplified the difference before packing two 12-bit
coordinates into three bytes at table 1 entry 14. The Wine translation
selects the correctly rounded root for this operand at this instruction.

Across 32 seeds the change affected four output words. All three bytes
at pixel (6, 6) on seed 3 now match. On seed 18 at (6, 4), the reference
and hardware already differed before the root. The second packed
coordinate's error fell from +13 to +12 units. The first stayed at −44.
The remaining out-of-tolerance word matched the unfused replay.
There were 2,487 float checks, 79 exclusions, no dropped inputs and
no host variation. Keep the result conditional.

Feeding table 1 entries 11, 14, 15 and 16 back separately on each path
for eight draws left both pixels' packed values constant. Running the
corrected shader on the reference state each time gave the same values
as feeding back its own results. This checks two pixels on synthetic
inputs. It does not establish stability for moving decals.

With a UAV barrier between draws, 480 alternating pairs of 64-draw
batches on seeds 1, 3, 4 and 18 gave a median paired cost increase of
0.55% and a total time decrease of 0.66%. There is no clear speedup.
Unsynchronized draws gave unstable outputs on both builds and were
discarded. DXIL validation passed.

Native Windows now uses the same correction. At entry 14 the old
translation wrote 5/255 instead of 213/255 at word 553 on input 3
and the reverse at word 425 on input 18. Both individual draws now
pass with 95 and 93 float checks, respectively. The reference and
host write counts differ (965 versus 978 and 1,048 versus 1,072).
Neither draw varied on repeat.

Across 32 individual Windows inputs only those two reports changed.
The corrected runs matched Linux totals of 30,724 host words, 2,487
float checks, one unfused word and 79 exclusions. No draws were
dropped and no results varied on repeat. Windows reported 24 matches
under the sampler nudge rule and no interval matches. Peak process
memory ranged from 153 to 168 MB. Record a conditional result.
Equal totals alone cannot establish identical pixel coverage.

### Dust decal reciprocal

For `19b016f8eefc8642`, refining the reciprocal at 0x125c alone under
Wine cleared the remaining seed 2 mismatch. Across 32 Linux AMD inputs
this removed two raw differences at table 1 entry 14, words 400 and 401.
The other 2,234 raw differences were unchanged, including the direction
of each error. There were no drops, exclusions or unstable GPU words.
The production container passed DXIL validation.

Keep this conditional and under bias review. Of the differing words,
802 were unchanged from initial on the reference side and 170 on the
GPU side. In buffer 15, 1,407 of 1,470 differing values were lower
on the GPU. Among the 1,461 with
absolute error below 0.00001 the mean signed error was −5.54e-8.
The verifier's float category includes alternate reference runs.
The largest raw component difference in buffer 20 was 1.0. These
single-draw measurements do not establish stability across frames.

GPU timestamps on Linux AMD gave median paired changes of −0.35% and
−0.77% in opposite starting orders. Each run timed one 8×8 draw per
interval, alternating order for 40 pairs per input after two warmup
pairs on each of four inputs. Treat this as timing noise.
Native Windows now refines the same reciprocal. This removed the
original seed 2 mismatch. Seeds 1 through 8 ran separately on Windows
AMD with 584 float checks, no dropped inputs, exclusions or unstable
words. The reference wrote 7,904 words and the host wrote 8,071.

### Dust normal feedback

Run `cargo run -p shader-diff --example dust_feedback -- CONTAINER 8`
with the original dust decal container. The example feeds table 1
entries 11 through 16 back to each path for 16 draws and repeats the
GPU draw from reference history as a control. It decodes two 12-bit
coordinates from the first three components of entry 14 and the last
three of entry 16. Unrepresentable triples are counted separately.
This measures a synthetic history. It does not establish that a frame
in the game reuses all six textures this way.

After the correction at `0x125c`, both AMD systems still showed drift
in entry 16, pixel index 9. Draw 2 gave (1268, 648) on both paths.
The reference second coordinate fell by one each draw until reaching
641 on draw 9. The GPU stayed at 648. The GPU control differed by one
on draw 3 and then matched the reference. The 112-unit change in the
middle byte represents seven units of the second coordinate. This
packing uses a float reciprocal and integer conversion. There is no
evidence here for changing the half rounding policy.

A second reciprocal refinement at `0x2410` removed the drift on
seed 8 but introduced regressions. Both devices gave the same counts
across 16 draws on each of eight inputs. Among 13,862 representable
packed comparisons per build, the number of differing pairs at entry
16 fell from 464 to 173. At entry 14 it fell from 236 to 186. However,
on seed 1, entry 16, pixel 196 the first coordinate error grew from
−10 to −17 by draw 16. On seed 3, pixel 11 the second coordinate was
one unit high throughout. Keep this change out of the default shader.

Two Linux AMD timing runs alternated the two builds, with 160 pairs
per run after warmup and one draw per interval. The median paired
changes were −0.06% and 0.00%. This shows no clear speed difference.

### Low-quality probe compression

The verifier now requires exact packed words or a complete RTZ replay
for table 1 entry 0. On Linux AMD the four standard inputs still matched
all 1,024 words. Across 16 inputs the old comparison accepted 33 packed
differences as small floats among 4,616 written words. A complete RTZ
replay explained eight on input 12. Inputs 6 and 16 had five and 20
differences respectively. Eleven of those words individually matched
RTZ and 14 matched neither mode before the NaN correction below.

Across 32 Linux AMD inputs the original and RTZ references both
missed the complete buffer on inputs 6, 16 and 20. Keeping mixed
multiply-adds at the original precision during the RTZ replay left
the same failures. Keeping just the six explicit conversions at their
original precision added failures on inputs 12, 19 and 27.

For a second diagnostic, vary the six conversion sites at byte offsets
2596, 2676, 2932, 3160, 3164 and 3288 independently in the RTZ replay.
For each input, compare all 64 fixed choices to the GPU. The last
column identifies the only site whose choice changed the mismatch
count. The third column counts words missed by both the original and
the best alternate result.

| Input | Original differences | Unexplained words | Best alternate differences | Sensitive site |
| ---: | ---: | ---: | ---: | ---: |
| 6 | 5 | 4 | 178 | 3164 |
| 12 | 8 | 0 | 0 | 3160 |
| 16 | 20 | 10 | 40 | 3288 |
| 20 | 7 | 0 | 362 | 2596 |

Input 20 illustrates why a per-word choice is unsafe. Every word
matched at least one reference, yet no fixed replay matched all words.
Keep the mismatch open. These independent inputs do not test feedback.

The original Windows AMD translation differed on `5f371dd102a2f5da`. On seed 3 the first
reported mismatch is table 1 entry 0, word 1. The reference produced
`18822083` and the GPU produced `1986618b`. This word packs integers.
Comparing its floating-point magnitude would hide the error.

For a diagnostic, end the original program immediately before each
listed instruction by copying the wait, store and end at bytes
3580–3595 there. Change the image store's data register to v50 and
inspect the first texel. The other instructions, bindings and seed
stay fixed. At byte 1940, v50 and v52 held `ffc00000` and `7fc00000`
on both paths. After the add at 2004 the reference retained the
positive NaN and Windows the negative one. The half conversion at
3288 produced `7e00` and `fe00`. A similar difference reached the
half conversion at 3160 from the add at 2040. Changing NaN selection
for the entire program gave a different packed result again.

In a separate diagnostic, swap only the vector sources of the three
lower endpoint additions at 2004, 2040 and 2080 on the reference side.
Keep the original shader on the GPU. Across seeds 1–16 the number
of raw word differences fell from 246 to 33. The two GPU runs agreed
on every seed. All 31 differences on seed 3 disappeared. After also
checking the existing narrowing replays of the original and swapped
programs, 14 words still differed on seeds 6 and 16.

A second input set cleared the sign bit on each floating-point or
signed normalized component of the source image, preserving the
unsigned formats. Here the swap changed no words. All 30 raw differences
on seeds 3, 8, 13 and 16 matched a narrowing replay. This control does
not establish which inputs the game supplies. Keep the original verdict.

Preserving the first NaN at those three additions in the Windows
translation passed the four standard inputs with 20 RTZ differences
out of 1,024 written words. Over all 16 inputs, raw differences grew
from 246 to 268. The same 14 words remained unexplained by either
reference and its narrowing variants. The change was withheld.

On Linux AMD, a separate diagnostic compared every word of the output
image across 32 inputs. The original shader matched exactly on inputs
1–4. With or without the NaN change, 14 words remained different after
the narrowing replays. On seed 6, four packed words changed from
`01bf618a` to `01bf418a`. At the conversion at 3164, v54 held
`3fa4de68` versus `3fa4de66` and the half result was `3d27` versus
`3d26`. On seed 16, ten words changed from `fb862f0b` to `fb862efb`.
These differences warrant further testing beyond the four archive
inputs. Clearing the input signs left no unexplained words in 32 draws.

#### Packed half NaNs in the RTZ replay

The narrowed reference forced converted NaNs to `7e00`. That choice
also changed packed integers. On Linux AMD, input 6, texel 96, the
half at offset 3164 was `3d26` as RTZ predicted. At 3288 the GPU
converted a negative NaN to `fe00`. The old replay gave `7e00`,
moving a later index from `831` to `410`. Input 16 also required
the negative NaN at 3164. Preserve the sign and high payload bits
for this shader while rounding finite conversions toward zero.

Two earlier differences were real but did not explain the packed
errors. On input 6 the log at 1912 gave `3fa44f35` versus `3fa44f34`
from the same `401bd000`. On input 16 the log at 1888 gave
`3f607c8f` versus `3f607c8e` from `3feb1000`. Replaying independently
measured AMD log, exponential and reciprocal results on inputs 1–32
still left all 14 unexplained words before the NaN correction.

With the correction, 32 Linux AMD inputs matched all 9,168 written
words, including 169 RTZ results with no exclusions, drops or repeat
variation. Across inputs 1–512, 94 differed on the primary replay
(4,528 packed words). One complete RTZ replay per input reduced this
to three words on input 336. Both GPU runs agreed on every input.
This intermediate build remained unresolved. No per-word choice of rounding is allowed.

#### Directional log error on input 336

A separate compute shader evaluated `log2` on the AMD Raphael iGPU
under RADV. The inputs came from the reference, independently of
the translated output. The shader used one raw f32 per invocation
and returned its result as bits. The replay used the same lookup
for all 512 inputs and left exponentials and reciprocals unchanged.

| Result versus software log rounded to f32 | Distinct positive normal inputs |
| --- | ---: |
| Same bits | 12,691 |
| One float step lower | 4,321 |
| One float step higher | 309 |

All 512 complete RTZ buffers then matched the GPU. Without the log
lookup, words 12, 16 and 20 on input 336 ended in `43` on the reference
and `23` on the GPU. The log approximation explains these words, but
its directional error against the software model is distinct from
RTZ. The table weights distinct arguments equally. It does not
establish their in-game frequency, an error relative to console
hardware or drift over repeated compression. The ordinary verifier
reported the failure. Windows input 3 also differed on 31 words
after the RTZ fix alone.

#### Packed probe correction on both AMD devices

Windows now preserves the first operand's NaN sign at subtractions
1936, 1972 and 2044 and additions 2004, 2040 and 2080. This left
the same three differences on input 336 as Linux. Both paths refine
the logarithm at byte 1948 for positive normal arguments. The other
eleven log sites retain the native operation. On Linux AMD the refined
polynomial matched the rounded software log on all 17,321 distinct
arguments above.

On each device, 94 of 512 inputs differed from the primary reference
by 4,525 words in total. A single RTZ replay per input matched every
output byte on both runs. In the 32-input archive check each device
wrote 9,168 words with 169 RTZ results and no exclusions, drops or
host variation. Windows WARP still differed. Keep the AMD results
conditional. Independent inputs do not test feedback.

Across four inputs the correction increased median paired GPU time
by 14.77–15.24% on Windows and 19.68–22.27% on Linux. The cost
applies only to this compression kernel. RTZ stays enabled.

### Counting changed words

Even zero float tolerance allowed packed half NaN equivalence when
counting changes from the initial state. For example, 0x3f7dfc8c and
0x3f7dfc8b are distinct finite floats. Their low halves both encode
NaNs. The verifier now compares bits for change counts and coverage.
The comparison between the GPU and reference still uses the same rules.

The original dust run reported 30,640 reference changes and 31,259 GPU
changes. The old counter missed 82 changes on both sides, ten more on
the reference and 23 more on the GPU. The 32-input replay counted
30,732 and 31,364 respectively, with the same 2,234 differences.
Earlier archive counts have not
been recomputed.

## Fire and projected decal classification compaction

Four compute programs compact a list in place. Each workgroup reads
the same list, so the verifier dispatches one 1,024-thread group.
Each iteration reads a full block. The scalar pass starts at zero and
the vector pass starts at width times height minus one. The counter
is at byte 0 or 32 respectively. Arbitrary counter values could exhaust
the reference budget. The verifier bounds the random prefix, fills
unused lanes with the rejection value 0xffffffff and adds four directed
cases, including a second iteration.

Linux AMD compared all eight inputs per program without drops or
exclusions. Atomic allocation changes the order of some surviving
values between runs. The table counts changed words in the replay,
including those accepted by the multiset check.

| Program | Pass | Written | Reordered | Varied between GPU runs |
| --- | --- | ---: | ---: | ---: |
| `2365ac7d30dd6f0c` | Fire vector | 1,317 | 1,156 | 629 |
| `4869d261ac95b961` | Fire scalar | 1,260 | 1,050 | 689 |
| `dbf247e6efc048df` | Projected decal scalar | 1,260 | 1,063 | 456 |
| `ea5d5c9a44e9cd1f` | Projected decal vector | 1,203 | 893 | 333 |

Run `cargo run -p shader-diff --example classification_check -- CONTAINER ...`
for an independent check. At 13 lengths from 0 to 2,048, the test
filters the original list and checks the survivor count, sorted values
including duplicates, and every unchanged slot outside the compacted
range. It covers all rejected, all retained, sparse and duplicate items.
All 208 reference runs and 832 Linux AMD dispatches passed. Keep these
results conditional because a downstream consumer could depend on order.
Windows replay is pending.

## Triangle clip and projected decal heap maintenance

Both free request shaders (`8bb272e763f76148`, `91caf91cfd11d512`)
merged adjacent blocks within and across pages, including all eight
pages into one 126-unit payload. The four move shaders
(`39998898c90889b2`, `c042a10ed3428758`, `d89ff746914b8cf7`,
`e5d3e62bd4dfc1fb`) copied 64, 256, 1,024 and 1,344 bytes. The free
list holds footer addresses and the live list holds header addresses.
The last size exercises the second iteration of the copy loop.

All six Linux AMD comparisons ran eight seeds without drops. Treat
rejected moves as **conditional**. The original program reads LDS
offset 8 after skipping the store of the destination. The interpreter
uses zero and writes 16 to the first page bucket. Linux AMD left the
bucket untouched. This is an uninitialized read with a potential
downstream effect, outside the RTZ exception. The general comparison
excludes the entire affected buffer, so its equal verdict alone does
not validate rejection.

Run `cargo run -p shader-diff --example heap_check -- CONTAINER ...`
to check the expected merges, payloads, boundary tags, page buckets
and owner references independently. On rejection it checks every GPU
buffer for changes and exempts only the interpreter's first bucket.
All 48 reference checks and 384 Linux AMD dispatches passed with
64-byte-aligned payloads. Windows replay is pending.

## Entity fire tile reduction

The scalar `ff8fe948b132510f` walks forwards and the vector
`e5ac0f572b96838e` walks backwards. Both passed eight Linux AMD inputs,
with 26 changed words apiece, no exclusions, no tolerance and no drops.
The cases include an empty image, an entity with no fire, a distant
volume and a second linked volume containing the origin. The last case
retains tiles with only their final in-bounds pixel visible. The geometry
uses coincident vertices, so this check does not establish interpolation
accuracy for moving or deformed triangles.

Run `cargo run -p shader-diff --example fire_reduce_check -- CONTAINER ...`
to move a single hit through all 247 pixels of a 19 by 13 viewport.
The expected list retains just the containing tile if present. It also
checks the sentinel and all bytes after the list. All 494 reference
runs and 494 Linux AMD dispatches passed. Windows replay is pending.

The scalar test previously reserved three nearly 16 MiB tables. With
indices bounded to zero and one, total input buffer storage fell from
50,475,852 to 174,960 bytes. Median construction time for the linked
case fell from 279 ms to 0.72 ms across eight warm runs on the Linux
host. These timings measure verification setup only.

## Ray-traced shadow classification

`4e9b58cc637d9272` writes one ordered list per class. The handwritten
shader counts members per wave, scans the 25 classes in parallel and
keeps just the two ranks each eligible tile can use. Every wave publishes
counts for every class, including zeros. This avoids the serial clear.
Both 32- and 64-lane builds preserve order by numbering tiles in the
same order as the wave scan. As in the raster case, the inputs assume
consistent viewport dimensions, a nonzero tile stride and disjoint lists.

Run `cargo run -p shader-diff --example shadow_lists_check -- CONTAINER DXIL`.
A separate class lookup and CPU scatter check all 65,536 tile words
with each of 16 option combinations, including disabled tiles, empty
classes and a partially occupied second group. Each build ran 960
input buffers against the translation and the replacement. The Windows
SDK and Linux DXC binaries at both widths passed on Linux AMD with the
one-million-view heap. Wide-heap variants compiled.

Windows AMD matched the CPU scatter for all 960 inputs on both the
translation and the default replacement. The replacement DXIL had SHA-256
`cc620536bc3eb96415ece46659073d8b4912d65bf863c441e3f8427c9195178d`.
Run each option in its own process by appending its number (0–15) to
the command above. The split runs peaked at 168 MiB. A second run with
all options in one process peaked at 175 MiB and also passed. The separate
eight-input comparison against the interpreter matched all 5,440 written
words on both devices, including packed NaN payloads.

Linux AMD GPU timestamps below are median microseconds per dispatch,
including a UAV barrier, with 40 dispatches per sample. Each pair
alternated the running order. Omit the first two pairs. The larger
inputs use 120 by 68 and 240 by 135 tiles with mixed flags and disjoint
group output slices. The entire output matched at both sizes.

| Input | Measured pairs | Translation | Replacement, wave64 | Reduction |
| --- | ---: | ---: | ---: | ---: |
| 1 tile | 20 | 48.67 | 13.14 | 73.0% |
| 64 tiles | 20 | 51.14 | 13.65 | 73.3% |
| 65 tiles | 20 | 57.46 | 11.76 | 79.5% |
| 1,101 tiles | 20 | 57.89 | 11.90 | 79.4% |
| 1080p | 12 | 170.14 | 13.74 | 91.9% |
| 4K | 12 | 646.23 | 39.13 | 93.9% |

The wave32 build reduced median times by 67.8–73.8% on the first four
inputs against the wave64 translation. These synthetic tests measure
classification only. They do not measure frame time or ray traversal.

## Depth-of-field neighborhood boundary

`f8a6133bfedc5759` appends nine packed coordinates for each cold tile
next to a hot tile. The scan fills all lanes before the instruction at
byte 780 reads the previous row's final prefix with fetch-inactive set.
The verifier's diagnostic substitution of the reading lane's own value
excluded 1,188 words. Requiring the actual prefix for this shader gave
an exact comparison of all 1,554 changed words on Linux AMD. The eight
inputs had no drops or exclusions.

Run `cargo run -p shader-diff --example dof_boundary_check -- CONTAINER`.
Both the interpreter and GPU matched a CPU neighborhood search for
each single hot pixel on an 8 by 8 grid, an empty grid, a hot corner,
a hot interior pixel and a checkerboard. All 68 cases checked the two
counter buffers, packed coordinates and untouched list storage.

## Polygon distance loops

The four AreaPolySdf and AreaDecalPolySdf variants clamp the vertex
count to 1,024, skip zero and compare the incremented counter against
that same clamped value. The previous 128-pass pixel limit truncated
the reference cases at 144 and 192 vertices. The compiler now proves
the upper bound for both the direct loop and the branch back to a
separate register copy. Loops without that proof keep their limit.
Scanning all 25,889 archive keys found 1,719 programs containing
`s_min_u32`. Only these four gained a loop exemption.

| Program | Backward branch destination | Changed words |
| --- | ---: | ---: |
| `9ed15d16f0051f28` | 176 | 332 |
| `8ba6dc001a563515` | 176 | 332 |
| `31a0cfaee03ab8e3` | 520 | 44 |
| `c1ea1e2128c1df16` | 520 | 44 |

Linux AMD matched all 752 changed words with no drops or exclusions.
Run `cargo run -p shader-diff --example polygon_loop_check -- CONTAINER ...`
for a separate boundary check. The last vertex turns a line into a
triangle. At both 129 and 1,024 vertices this changed 12 of 16 draws.
All 80 GPU captures matched the interpreter bit for bit. A count of
1,025 gave the same result as 1,024 on all 16 draws. Native Windows
replay is pending.

## Entity fire list termination and volume stores

The final two Linux interpreter failures followed random links back to
node zero. Both programs use a 12-byte index record, a 60-byte header
and raw nodes with the next index in the high half. A low half of
0xffff ends the walk. The replay uses a real volume followed by that
terminator. The GPU loop limits and the translation are unchanged.

* `7c63a716fbb19508` reads the list head per instance. The replay places
  the heads after the existing texture indices and uses the direct path.
  Four Linux AMD draws matched all 1,912 changed words.
* `e99d19aac5b0bcb4` subtracts one from its job's output byte offset.
  The replay compensates for that subtraction and dispatches eight
  groups of 64 threads. Each store packs three bytes. Initializing the
  high byte to 0xa5 makes a missing store visible even for zero output.
  The four directed runs sample a unit cube and extend each axis in
  turn. They produced 74, 90, 83 and 82 distinct packed values. Across
  four ordinary and four directed runs all 4,096 words matched exactly.
  The prefix and suffix of every output remained intact.

The compute replay selects record zero for the job, entity, header,
volume and material. Limiting those tables to the usual 256 records
kept the total test buffer payload below 0.8 MB per world. Native
Windows results are pending.

## Disturbance overlap lists

For `25328ea424d08c00`, the two groups read boxes at 0x6c by group
index and at 0x84 by loop index. Generated counts reach 64 boxes.
The scalar byte reach of 1,024 requires 1,024 records in the test
descriptor. This brings the box buffer down from 16 MiB to 16 KiB
for fixed inputs. Mutable worlds retain the full buffer because
fuzzing can change the count. For the wind voxel pass
`433cc979eb566e2f`, group X selects a single 100-byte record.
The two groups fit the ordinary 256 records (25 KiB).

Hashes of the retained bytes and all other buffers matched across
12 overlap, 16 wind and 15 terrain inputs after advancing the random
stream for each skipped field. Linux AMD dropped no inputs. Wind
retained two order-dependent exclusions. In the overlap replay,
three of 13 written words needed the append-order rule and two
were excluded. Keep the conditional verdict.

Run `cargo run -p shader-diff --example disturb_pairs -- CONTAINER`.
For disjoint, touching, mixed and fully overlapping boxes, the test
computes the expected neighbors independently. It checks each flag,
offset range, count and ordered list, the final counter and the
untouched tail. Swapping neighbors between two lists preserves the
global multiset and fails this check. All 64 Linux AMD runs passed.
The offsets differed from the interpreter in all 48 nonempty runs.
These directed cases leave the original excluded words open.
Native Windows replay is pending.

## Shallow-water height feedback

For `a7c5e60ad381023f`, the old Windows comparison had no coverage.
At 0x64 the shader loads the tile coordinates at group X × 16.
Use the same four disjoint tiles as the velocity passes below. This
reduces the job list from 16 MiB to 64 bytes per input and keeps
the stores inside the field. Linux AMD matched all 65,536 written
words on 12 randomized and four directed inputs without drops or
exclusions.

Run `cargo run -p shader-diff --example water_feedback -- HEIGHT`
with this container alone. Each of four directed fields feeds its
own output back into the height pass for 128 updates on both the
interpreter and GPU. Linux AMD matched all 2,097,152 words exactly.
This isolates height integration.

To couple the passes, supply `ADVECTION VELOCITY HEIGHT FINAL` in
that order. On Linux AMD all 8,388,608 words matched across 2,048
dispatches. Each pass consumes the previous pass's full RGBA output
and the final pass feeds the next cycle. This synthetic order tests
feedback without establishing the game's actual dispatch sequence.
Both height tests still need a native Windows replay.

## Shallow-water velocity feedback

Random tile coordinates sent the advection and both velocity kernels
outside the output texture. The verifier now dispatches four distinct
16×16 tiles across a 32×32 field, with room for each group's 18×18 LDS
stencil. Four randomized inputs and four directed inputs exercise a
level field, a dry edge, a central disturbance and a depth gradient.
The tile list needs only four 16-byte records. Linux AMD matched all
98,304 written words with no exclusions, drops or tolerance-only matches.

Single dispatches missed a directional error. Run
`cargo run -p shader-diff --example water_feedback -- ADVECTION VELOCITY FINAL`
with the three containers in this order.

| Pass | Archive key | Median paired time change |
| --- | --- | ---: |
| Advection | `9500f3f3d562eaed` | unchanged code |
| Integrate velocity | `4548cef90aedb117` | +0.28% |
| Final velocity | `a90923c87088d4db` | +0.44% |

The stress test carries two independent histories through 128 cycles
of the three passes per directed input. It does not model game frame
scheduling. For the central disturbance the first two differences
appeared at cycle 32 in the final pass. With a timestep of 3/128, the
velocity limit was 0x41aaaaaa on the GPU and 0x41aaaaab in the interpreter.
At cycle 128 the final pass differed on 186 words with a peak absolute
error of 3.815e-6 and a signed sum of -1.560e-4. Running that dispatch
on the reference input left only 34 differences.

Both velocity programs now refine the f32 reciprocal at byte offset
0x2e8 using the fused residual. No half conversion is involved. Before
the correction 289 of 1,536 dispatches differed. Afterwards all
6,291,456 words matched bit for bit. The comparison is against the
interpreter's rounded reciprocal, without a console hardware capture.

Timings used RADV and VKD3D-Proton on Linux AMD with 256×256 fields,
40 dispatches per interval, alternating order and 192 measured pairs
per velocity kernel. Native Windows verification is pending.

## Screen-space ray resolves and temporal denoising

Ten compute programs previously made no comparable writes. Replaying
with `shader-diff --seeds 4 --card-wide` adds four directed tiles per
program. The list is at table 1 entry 0 for temporal passes, 1 for sky
and 2 for the remaining resolves. Geometry and voxel resolves dispatch
eight 8×4 groups for one 16×16 tile. The other cases cover 8×8.
These tests start from synthetic screen-space data and do not verify
hardware ray traversal.

Linux AMD results through RADV and VKD3D-Proton follow. Up and down
count GPU components above and below the unperturbed interpreter
result. Each of those differences used the existing approximation rule.

| Program | Archive key | Changed words | Up | Down |
| --- | --- | ---: | ---: | ---: |
| Sky fallback, alpha | `b7953a05b189dfc1` | 80 | 17 | 23 |
| Sky fallback, water | `8673201660135e58` | 80 | 1 | 0 |
| Visibility buffer | `381b0f5373ee35d4` | 64 | 0 | 0 |
| Visibility buffer, voxels | `3257f01e42c55983` | 64 | 2 | 3 |
| G-buffer, opaque | `a6478bc7f3711c07` | 64 | 2 | 0 |
| G-buffer, alpha | `bb85ae39b74872a7` | 64 | 1 | 2 |
| G-buffer, water | `3b91b8b7fbd36f87` | 64 | 2 | 2 |
| Volumetrics | `89ed0b981f99573c` | 58 | 10 | 8 |
| Temporal water | `cdaa46da629ca631` | 1,024 | 0 | 0 |
| Temporal alpha | `068786c4b7e04851` | 1,024 | 3 | 1 |

The GPU and interpreter changed the same pixels in all 40 directed
runs. Sky and resolve passes moved a 2×2 quad between corners and
left inactive pixels untouched. Temporal runs updated one full target
each. Two alpha G-buffer components were identical NaNs on seed 3.
The largest absolute difference was 0.001209 in volumetrics. The
38 upward and 39 downward differences do not establish absence of
bias within individual passes or across frames. Ordinary temporal
water seed 2 was dropped at a gather rounding boundary at 0x4dc.
All four directed water runs completed.

Previously the alternate shadow view could discard the directed
tile flag, turning a rejected dispatch into a successful empty one.
The retry now preserves the tile and its random inputs. Voxel
lighting supplies perpendicular light axes and cube environments.
The third voxel corner needs the array shadow view. A separate replay
of 31 related programs retained all 18 exact and 13 conditional
verdicts.

Windows matched the water sky fallback and temporal alpha within
tolerance, with one and four float checks respectively. A combined
voxel resolve run hit the 512 MiB memory limit. Running the four
tiles separately retained all 64 words on each device, using the
array shadow view for tile three. Windows needed two float checks
and the current Linux run matched exactly. Both cards matched all
64 visibility buffer words without voxels. These runs check the
resolve stage only.

### Projected decal trail history

Run `cargo run -p shader-diff --example trail_feedback -- CONTAINER`
for `42b9793b4aab6445`. One group avoids competing writes from other
groups. The reference, RTZ model and GPU each retain their own buffers.
A control applies RTZ to each new reference state. This exercises
repeated updates without assuming how often a game frame runs the pass.

For seed 1, lane 34, the high half at byte 100 of the 200-byte record
fell one, two, three, four and five half steps below the reference on
successive updates in the RTZ model on both AMD hosts. The control
stayed one step low. The example checks both errors at each of the five
steps.
Both halves now round to nearest even at instruction offsets 9592 and
9600. The GPU matched the reference on all 20,480 packed pairs per
host across ten seeds and 32 updates per seed. The test compares just
this pair. The four-seed archive replay
still needs the RTZ rule for three of 954 written words. Differences at
byte 172 did not grow in these histories.

Median paired GPU time rose 0.98% on Linux AMD over 160 alternating
pairs after two warmups per seed. Total interval time rose 5.47%.
Each interval ran 40 updates of one group with a UAV barrier after
each update. Windows AMD timing remains unmeasured.

A Linux AMD follow-up compared explicit RNE to native half conversion
at those two trail offsets. Both DXIL containers validated. Native
conversion also matched all 20,480 pairs. Four runs on ten seeds used
eight updates per timed interval with UAV barriers, alternating order
and dropping two warmup pairs per seed. The full returned buffers
matched across variants. Across 960 measured pairs the median time
change was −0.41%. With the initial order reversed, the two runs gave
+0.13% and +0.11%. Keep explicit RNE as the timing benefit did not
survive reversing the order.

### Ray misses and voxel visibility

On Linux AMD, replaying 48 ordinary seeds per shader plus the directed
inputs found 29 differing words. The corrected build left three.
The raw replay used batches of eight ordinary seeds to limit peak RAM
and counted each directed input once. It compared all output bytes to
the interpreter and repeated each GPU dispatch. All three DXIL containers
validated, repeats were stable and no inputs dropped. The interpreter
used the device sampler. The inventory uses the 48-seed archive run
for ray miss, the expanded volumetric run below and a 16-seed run
for the voxel resolve.

| Program | Inputs | Inputs with changes | Words written | Differences before → after |
| --- | ---: | ---: | ---: | ---: |
| Ray miss `06bb6e728c7c99bf` | 49 | 36 | 385 | 24 → 3 |
| Volumetric miss `47ab71a31354a7c6` | 48 | 32 | 249 | 3 → 0 |
| Voxel resolve `3257f01e42c55983` | 53 | 4 | 64 | 2 → 0 |

The voxel writes all came from the four directed tiles. Increasing
the ordinary seed count did not add coverage. The earlier tile
comparison above used a different build.

The volumetric miss subtracts a length before clamping a weight.
Refining just its square root at byte offset 2720 removed the errors
on seeds 11 and 24. The voxel resolve needed the reciprocal square
root at 1004 and the reciprocal at 18304. The ray miss needed precise
float FMads, the reciprocal square root at 1168, the square root at
2264 and reciprocals at 14348 and 14492. No half rounding mode changed.

The remaining ray miss differences are at seeds 22, 29 and 31.
GPU minus reference was +5.96e−8, −5.82e−11 and +3.35e−8 respectively.
Refining every reciprocal, reciprocal square root and square root
left the same three differences. Keep them conditional. These are
independent dispatches without a feedback test. The separate
[packed ID replay](shader-archive-verification.md#far-v-buffer-id-in-cs_raymiss)
matched in full again. Windows retains its prior results.

GPU timestamps on Linux AMD measured eight dispatches with a UAV
barrier after each. Six runs alternated builds, reversing the initial
order between runs. After two warmup pairs per run, the 96 pairs
per shader gave median time changes of −1.32% for ray miss on seed 15,
−0.09% for volumetric miss on seed 11 and +3.48% for voxel resolve
on seed 134217729. Each interval checked the affected word and output
stability. Both miss timings changed direction between runs.

A second timing pass covered all four voxel tiles with 32 measured
pairs per tile. The changes were −2.92%, +0.47%, −5.64% and +0.13%
on seeds 134217729, 134217730, 402653187 and 134217732. Each wrote
16 words. The first tile reversed direction from the initial timing,
so the cost of the correction remains uncertain.

### Volumetric miss under wider sampling

Seed 180 exposed a finite GPU result (0.30614352) where the interpreter
wrote positive infinity to blue at pixel (1, 1). At byte offset 8208
the reference evaluates exp2 of float bits `b359dbd4` to `3f7fffff`.
Rounding that result to one instead makes the weight zero. The legacy
multiply at 8264 then suppresses an infinite factor. Perturbing the
reference reproduced the finite result, which the verifier now rejects.

On Wine the shader evaluates exp2 near zero with a quadratic at offsets
8156, 8180 and 8208. This alone fixed seeds 58 and 180 and reduced
121 differing words to 95. Preserving float FMad order and refining
the reciprocal at 8488 also fixed the 1,110-unit error on seed 186
at a reference value of 8,827,976. Half rounding is unchanged.

Linux AMD replayed seeds 1 through 256 in batches of eight. DXIL
validated, repeated outputs were stable and no inputs dropped. Of
1,911 words written across 199 active inputs, 39 differed on 22 seeds.
Every residual needed only float tolerance. There were 15 lower and
24 higher results, including one new one-step increase on seed 178.
Peak absolute error was 0.003418 at −7,719 and peak relative error
was about 1.06 ppm. Keep these conditional. Independent inputs cannot
establish absence of bias or feedback drift. The inventory run now
includes 58, 180 and 186 alongside seeds 1 through 48. One of 297
written words needed tolerance.

Six alternating timing runs used the same eight-dispatch intervals
as above. Median paired changes over 96 pairs per seed were +0.02%
(11), −0.37% (58), −0.56% (180) and −0.46% (186). Each changed
direction between runs, so there is no clear performance gain.

### Alpha transmission Gaussian blur

The horizontal and vertical passes (`3d002bca51069e01` and
`f753697c1c03772b`) both had a mismatch on seed 8. On Linux AMD the
compiled code added symmetric samples before applying their common
weight. The console accumulates the two products in sequence, rounding
after each one. In the horizontal pass, the accumulated half weight
was 0x3cf1 on the host and 0x3cee in the reference. Both rounding
models agreed on 0x3cee. Marking the half FMads with DXIL `dx.precise`
preserved the order and cleared 3,793 differences across 8,192 words
in a single-pass test. The original 16-seed archive comparison still
needed the RTZ exception for two words per shader at that point.

Run `cargo run -p shader-diff --example alpha_blur -- X_CONTAINER Y_CONTAINER`
with the two containers in the order above. The stress test runs
each axis separately for 32 updates on 16 synthetic 8×8 tiles. Each
history consumes its own output. A fresh control applies RTZ only to
the latest reference input. This test measures sensitivity to repeated
filtering. It does not establish the number of passes in a game frame.

| Axis | Pattern 15 peak RTZ error at update 32 | Fresh control | Native half conversion | Software RNE |
| --- | ---: | ---: | ---: | ---: |
| X | 0.07051849 | 0.00097942 | +1.70% | +13.52% |
| Y | 0.02644444 | 0.00293827 | +0.18% | +9.29% |

Both fixes kept FMad order and matched all 262,144 words on Linux AMD.
Times are median changes against the original over 200 alternating
pairs per axis, with 40 dispatches and UAV barriers per interval on
one tile. The two shaders now use native half conversion. The 16-seed
archive replay matched exactly on the ten written words per shader
with no drops. Both DXIL containers validated.

On Windows AMD, native DXIL FpTrunc left 34,770 differing words in
the feedback test. Explicit RNE brought that count to zero. Both axes
also matched the ten written words per shader on 16 archive inputs
with no drops. Wine retains native conversion and again passed all
262,144 comparisons. The timings above are Linux measurements.

### Windows AMD cost of explicit filter rounding

GPU timestamps on the RX 7900 XTX compared native DXIL FpTrunc with
explicit RNE. Both blur builds preserved FMad order. All six DXIL
containers validated. Each pair alternated which build ran first.
After two warmup pairs per input, 200 pairs remained per shader.
The time columns give medians per dispatch including the UAV barrier.
The last column uses the median of the paired ratios.

| Filter | Native (µs) | Explicit RNE (µs) | Paired change |
| --- | ---: | ---: | ---: |
| Irradiance spatial | 23.340 | 25.811 | +10.54% |
| Alpha blur X | 4.050 | 4.838 | +19.51% |
| Alpha blur Y | 3.963 | 4.812 | +21.43% |

Each interval ran 40 dispatches on fixed input. The irradiance filter
used two groups on seeds 2, 5, 13 and 15. Each blur used a single
8×8 tile on patterns 0, 9, 11 and 15. These small workloads measure
the cost of the fix in isolation. Frame impact remains unmeasured.
