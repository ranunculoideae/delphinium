#!/usr/bin/env bash
# Generated launchers expand these variables when the runner invokes them.
# shellcheck disable=SC2016
# Offline smoke tests. Run as root in a disposable container for headless coverage.
set -euo pipefail
root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
cp "$(dirname "$0")/../delphinium-linux.sh" "$root/runner"
cd "$root"
export HOME=$root XDG_DATA_HOME="$root/data" PATH="$root/bin:$PATH"
unset WINEPREFIX GAMEID DELPHINIUM_CPUS PROTONPATH XDG_RUNTIME_DIR VKD3D_DISABLE_EXTENSIONS
mkdir bin
stub() {
    printf '#!/bin/bash\n%s\n' "$2" >"bin/$1"
    chmod +x "bin/$1"
}
stub dpkg-query 'echo installed'
stub apt-get 'exit 81'
stub curl 'exit 82'
stub umu-run 'printf "%s\n" "$WINEPREFIX" "$GAMEID" "$@"'
touch delphinium.exe 'test game.exe'
bash runner --help >/dev/null
if bash runner --setup missing.exe 2>/dev/null; then exit 1; fi
if bash runner --unknown 2>/dev/null; then exit 1; fi
bash runner --setup >/dev/null
bash runner 'test game.exe' >got
printf '%s\n' "$root/prefix" umu-default "$root/delphinium.exe" run --execute "Z:${root//\//\\}\\test game.exe" >want
diff -u want got
WINEPREFIX=/custom GAMEID=custom bash runner --setup 'test game.exe' | tail -6 >got
sed '1c/custom
2ccustom' want | diff -u - got

if ((EUID == 0)); then
    # Provide an existing display and an extracted Proton tree.
    export PROTONPATH="$root/proton"
    files="$PROTONPATH/files"
    stub nvidia-smi 'echo 595.99'
    stub xdpyinfo 'echo DRI3'
    stub vulkaninfo 'echo deviceName = llvmpipe'
    mkdir -p "$XDG_DATA_HOME/delphinium-runner/nvidia-595.99"
    if bash runner --headless --setup 2>/dev/null; then exit 1; fi
    stub vulkaninfo 'echo deviceName = NVIDIA'
    mkdir -p "$files"/{bin,lib/wine/{dxvk,vkd3d-proton}/x86_64-windows,share/default_pfx/drive_c/windows/system32}
    touch "$files"/lib/wine/vkd3d-proton/x86_64-windows/d3d12{,core}.dll
    touch "$files/lib/wine/dxvk/x86_64-windows/dxgi.dll"
    stub wine 'echo "$WINEFSYNC $WINEESYNC $DISPLAY $*"
        echo "${VKD3D_DISABLE_EXTENSIONS-unset}" >"$HOME/extensions"'
    cp bin/wine "$files/bin/"
    export WINEPREFIX="$root/isolated prefix" DELPHINIUM_DISPLAY=:97
    bash runner --setup --headless >/dev/null
    for dll in dxgi d3d12 d3d12core; do
        test -f "$WINEPREFIX/drive_c/windows/system32/$dll.dll"
    done
    touch "$WINEPREFIX/preserved"
    bash runner --setup --headless >/dev/null
    test -f "$WINEPREFIX/preserved"
    bash runner --headless 'test game.exe' | grep -F "1 1 :97 $root/delphinium.exe run --execute"
    [[ $(cat extensions) == unset ]]
    VKD3D_DISABLE_EXTENSIONS=VK_OTHER bash runner --headless 'test game.exe' >/dev/null
    [[ $(cat extensions) == VK_OTHER ]]
    VKD3D_DISABLE_EXTENSIONS=VK_EXT_descriptor_heap,VK_OTHER bash runner --headless 'test game.exe' >/dev/null
    [[ $(cat extensions) == VK_EXT_descriptor_heap,VK_OTHER ]]
fi
echo "Linux runner tests passed."
