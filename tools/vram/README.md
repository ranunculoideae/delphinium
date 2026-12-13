# Isolated VRAM experiments

Run from the repository root with the game closed. Each test gets a fresh device and process. The recipe tests read the two created-*.bin files and recreate up to 256 evenly spaced pipelines of each kind using the current translator and shader replacements. They do not issue game draws or write to the game cache. The FSR test creates and releases a context without upscaling a frame.

```powershell
$env:DELPHINIUM_FSR_PATH = "$PWD\target\release\fsr"
$env:DELPHINIUM_VRAM_RECIPES = "$env:LOCALAPPDATA\Flo\cache\pipelines"
foreach ($part in 'copy_slabs','buffer_granularity','descriptors','lists','dxr','upscaler','pipelines','graphics_recipes','compute_recipes') {
    cargo test -p d3d12x --lib -- "hostmem::bench::$part" --exact --ignored --nocapture
    if ($LASTEXITCODE) { break }
}
```

Compare the printed KiB figures against the submit baseline within each process. Raw D3D12 objects in these tests bypass some shim counters. Timings and memory vary with driver, device and cache state.
