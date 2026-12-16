# Cloud density field

The build compiles `CS_CloudDensityField` from `shaders/replace/` for
both heap sizes. The loader selects it automatically for compute shader
`0908c3a85098c08c`. Each blur tap computes only the layer being blurred.
User words 4 and 5 locate the descriptor tables in t252.

To check a build, run these commands from PowerShell at the repository
root. Set `DELPHINIUM_GAME_DIR` to the directory containing the archive.
Use the built binary so the comparison includes the build's treatment
of fused multiply-adds.

```powershell
$key = '0908c3a85098c08c'
$dxil = "target/shader-replace/$key.compute.dxil"
$archive = Join-Path $env:DELPHINIUM_GAME_DIR 'shaders.rpf'
$run = @($archive, '--filter', $key, '--seeds', '8', '--special', '4', '--card-wide', '--hand', $dxil)
target/release/shader-diff.exe @run
target/release/shader-diff.exe @run --versus
```

AMD RGA targeting gfx1100 counts 438 instructions for the translation
and 333 for the replacement, excluding delay and code padding instructions.
Relative to 310 console instructions, the ratios are 1.41 and 1.07.
VGPR use rises from 29 to 30. Neither build uses scratch memory.

The default-heap build matched both the reference and the translation
on a Windows RX 7900 XTX and a Linux RADV integrated Radeon. Ten inputs
produced 3,038 output words in each comparison. Two inputs were dropped.

On the RX 7900 XTX, a timestamp probe dispatched two groups, warmed up
four times and measured 64 repetitions with a UAV barrier between them.
With the first replacement the median dispatch time fell from 8.91 to 4.41 µs.
A repeat measured 8.90 and 4.41 µs. Both runs measured the translation
first. The small synthetic grid and fixed order limit how well these
results predict frame time in play.

The current replacement skips four blur taps on the inactive layer.
All taps have the same height as the center, where that layer is zero.
The instruction count fell from 341 to 333 with the same register use.
Four runs of each version in alternating order on the RX 7900 XTX
reduced the pooled median from 4.89 to 4.60 µs (80 samples per version).
On Linux the first comparison went from 3.88 to 4.11 µs and the repeat
from 4.22 to 4.11 µs. These runs show no consistent Linux speedup.
