# VRAM timeline

Set this in the PowerShell window you launch the normal Windows build from.

```powershell
$env:DELPHINIUM_VRAM_TRACE = "$PWD\target\vram"
```

The shim writes one CSV per process from device startup. Remove the variable to disable tracing. The worker samples every 50 ms and records changes of at least 16 MiB since the last row, plus a heartbeat every second. Explicit events include swap chain, view heap, upscaler and DXR setup.

Memory columns use bytes. `gap` is DXGI local usage minus the shim's local allocations including unused heap space. `delta` is the signed change in that gap. `streamed_free` is part of `free`. Pipeline creation, load, retention and release counts are cumulative. Lists and allocators count live shim objects. The counters and DXGI are sampled separately, so check that jumps persist. A correlated jump alone cannot establish ownership.

## Isolated experiments

Run from the repository root with the game closed. Each test gets a fresh device and process. The recipe tests read the two created-*.bin files and recreate up to 256 evenly spaced pipelines of each kind using the current translator and shader replacements. They do not issue game draws or write to the game cache. The FSR test creates and releases a context without upscaling a frame.

```powershell
$env:DELPHINIUM_FSR_PATH = "$PWD\target\release\fsr"
$env:DELPHINIUM_VRAM_RECIPES = "$env:LOCALAPPDATA\Flo\cache\pipelines"
foreach ($part in 'descriptors','lists','dxr','upscaler','pipelines','graphics_recipes','compute_recipes') {
    cargo test -p d3d12x --lib -- "hostmem::bench::$part" --exact --ignored --nocapture
    if ($LASTEXITCODE) { break }
}
```

Compare the printed KiB figures against the submit baseline within each process. Raw D3D12 objects in these tests bypass some shim counters. Timings and memory vary with driver, device and cache state.
