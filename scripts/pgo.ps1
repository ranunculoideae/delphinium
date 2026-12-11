# Profile-guided build of delphinium.exe, in two steps:
#   scripts\pgo.ps1 gen   an instrumented release build, target\pgo\release\delphinium.exe
#                         (slower to play); run it as usual, play the prologue and the
#                         city a few minutes each, and quit from the game (its profile
#                         is written at the end)
#   scripts\pgo.ps1 use   merges the profiles and builds the release with them
# Needs llvm-profdata: rustup component add llvm-tools
param([Parameter(Mandatory)][ValidateSet('gen', 'use')][string]$Step)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$data = Join-Path $root 'target\pgo-data'
# RUSTFLAGS replaces .cargo/config.toml's target flags, so they are repeated here.
$cpu = '-C target-cpu=x86-64-v3'
Push-Location $root
try {
    if ($Step -eq 'gen') {
        Remove-Item -Recurse -Force $data -ErrorAction SilentlyContinue
        $env:RUSTFLAGS = "$cpu -C profile-generate=$data --cfg pgo_gen"
        cargo build --release -p delphinium --target-dir target\pgo
    } else {
        $profdata = Get-ChildItem "$(rustc --print sysroot)\lib\rustlib\*\bin\llvm-profdata.exe" | Select-Object -First 1
        if (-not $profdata) { throw 'llvm-profdata not found: rustup component add llvm-tools' }
        & $profdata.FullName merge -o "$data\merged.profdata" $data
        if ($LASTEXITCODE) { throw 'llvm-profdata merge failed (no profile? quit the instrumented build from the game)' }
        $env:RUSTFLAGS = "$cpu -C profile-use=$data\merged.profdata"
        cargo build --release -p delphinium
    }
    if ($LASTEXITCODE) { throw "cargo build failed" }
} finally {
    Remove-Item Env:RUSTFLAGS -ErrorAction SilentlyContinue
    Pop-Location
}
