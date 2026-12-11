param([Parameter(Mandatory)][string]$OutputDir, [switch]$Shared)
$ErrorActionPreference = 'Stop'
$source = Join-Path $PSScriptRoot 'backend.cpp'
$out = (New-Item -ItemType Directory -Path $OutputDir -Force).FullName
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$install = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$install) { throw 'Visual Studio x64 C++ build tools are required' }
& (Join-Path $install 'Common7\Tools\Launch-VsDevShell.ps1') -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
Push-Location $out
try {
    & cl /nologo /std:c++17 /EHsc /MD /O2 /c $source
    if ($LASTEXITCODE) { throw 'Compiling the D3D11 backend failed' }
    & lib /nologo /out:memmap_native.lib backend.obj
    if ($LASTEXITCODE) { throw 'Archiving the D3D11 backend failed' }
    if ($Shared) {
        & link /nologo /dll /out:memmap_gpu.dll backend.obj d3d11.lib d3d12.lib d3dcompiler.lib dxgi.lib avrt.lib
        if ($LASTEXITCODE) { throw 'Linking the shared backend failed' }
    }
} finally { Pop-Location }
