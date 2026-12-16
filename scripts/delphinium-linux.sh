#!/usr/bin/env bash
# Desktop: use umu-run. Headless NVIDIA containers: run GE-Proton's Wine
# directly, since Steam's nested runtime may not be available.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
state="${XDG_DATA_HOME:-$HOME/.local/share}/delphinium-runner"

usage() {
    cat <<'EOF'
Usage: bash delphinium-linux.sh [--setup] [--headless] [path/to/game.exe]
  --setup     Install missing dependencies on Ubuntu/Debian x86-64.
              Omit the game path to configure the machine without launching.
  --headless  Use NVIDIA Xorg and GE-Proton in a GPU container (run as root).
              Defaults to display :92. Override with DELPHINIUM_DISPLAY.
  --help      Show this help.
EOF
}
die() { echo "delphinium: $*" >&2; exit 1; }

setup=false
headless=false
while (($#)); do
    case "$1" in
        --setup) setup=true ;;
        --headless) headless=true ;;
        -h|--help) usage; exit 0 ;;
        --) shift; break ;;
        -*) usage >&2; exit 2 ;;
        *) break ;;
    esac
    shift
done
if (($# > 1)) || { (($# == 0)) && ! $setup; }; then usage >&2; exit 2; fi
if $headless && ((EUID != 0)); then die "Use --headless inside a root GPU container."; fi
if (($#)); then
    [[ -f "$1" && -r "$1" ]] || die "Cannot read game executable: $1"
    [[ -f "$here/delphinium.exe" ]] || die "Put this script next to delphinium.exe."
    game="$(realpath "$1")"
fi

install_packages() {
    command -v apt-get >/dev/null && [[ $(uname -m) == x86_64 ]] ||
        die "Automatic setup requires Ubuntu/Debian x86-64. On other desktops install umu-run manually."
    local -a apt=(apt-get) packages=(ca-certificates curl python3 tar xz-utils libvulkan1 vulkan-tools libgl1)
    if $headless; then
        packages+=(xserver-xorg-core x11-utils x11-xserver-utils xauth util-linux libegl1 libglx0
                   libxcomposite1 libxcursor1 libxi6 libxinerama1 libxrandr2 libxrender1
                   libxfixes3 libxxf86vm1 libfreetype6 libfontconfig1 fonts-dejavu-core
                   libpulse0 libdbus-1-3 libudev1 libgbm1 libxkbcommon0)
    else
        packages+=(bubblewrap libgl1-mesa-dri mesa-vulkan-drivers)
    fi
    local pkg
    local -a missing=()
    for pkg in "${packages[@]}"; do
        [[ $(dpkg-query -W -f='${db:Status-Status}' "$pkg" 2>/dev/null) == installed ]] || missing+=("$pkg")
    done
    if ((${#missing[@]})); then
        if ((EUID)); then
            command -v sudo >/dev/null || die "Need sudo to install: ${missing[*]}"
            apt=(sudo apt-get)
        fi
        "${apt[@]}" update
        "${apt[@]}" install --no-install-recommends --no-remove -y "${missing[@]}"
    fi
}

# Stage downloads on the same filesystem. A failed download must not leave
# a directory that looks installed on the next run.
download() {
    local url=$1 sha=$2
    [[ $sha =~ ^[0-9a-f]{64}$ ]] || die "No valid checksum for $url"
    echo "Downloading ${url##*/}..."
    curl -fL --progress-bar --retry 3 --proto '=https' -o "$tmp/archive" "$url"
    (cd "$tmp" && echo "$sha  archive" | sha256sum -c -)
}
if $setup; then
    install_packages
    mkdir -p "$state"
    tmp=$(mktemp -d "$state/setup.XXXXXXXX")
    trap 'rm -rf -- "$tmp"' EXIT
fi

if ! $headless; then
    umu=$(command -v umu-run || echo "$state/umu/umu-run")
    if [[ ! -x $umu ]]; then
        $setup || die "umu-run missing. Run bash delphinium-linux.sh --setup first."
        download https://github.com/Open-Wine-Components/umu-launcher/releases/download/1.4.4/umu-launcher-1.4.4-zipapp.tar \
            eb590691841f7fad3fc3ad8fd5db4ccb87849fe7948e62b28ece7a4ee48cc851
        tar -xf "$tmp/archive" -C "$tmp" umu/umu-run
        install -D -m755 "$tmp/umu/umu-run" "$umu"
    fi
    if $setup; then "$umu" --version; echo "UMU downloads Proton on first launch."; fi
    export WINEPREFIX="${WINEPREFIX:-$here/prefix}" GAMEID="${GAMEID:-umu-default}"
    launcher=("$umu")
fi

# NVIDIA compute containers sometimes lack GLX, the Vulkan ICD and Xorg
# modules. Extract just userspace support, never install a kernel driver.
nvidia_graphics() {
    local version dir url sum lib
    command -v nvidia-smi >/dev/null || die "Expose the host NVIDIA GPU and driver to the container."
    version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sed -n '1p')
    [[ $version =~ ^[0-9]+(\.[0-9]+)+$ ]] || die "Cannot identify the NVIDIA driver."
    dir="$state/nvidia-$version"
    local system=/usr/lib/x86_64-linux-gnu
    modules=/usr/lib/xorg/modules
    if [[ -e $system/nvidia/xorg/nvidia_drv.so ]]; then modules="$system/nvidia/xorg"; fi
    if [[ -e $system/libGLX_nvidia.so.0 && -e $system/libEGL_nvidia.so.0 &&
          ( -e $modules/nvidia_drv.so || -e $modules/drivers/nvidia_drv.so ) &&
          ( -e $modules/libglxserver_nvidia.so || -e $modules/extensions/libglxserver_nvidia.so ) &&
          ( -e /etc/vulkan/icd.d/nvidia_icd.json || -e /usr/share/vulkan/icd.d/nvidia_icd.json ) ]]; then
        return
    fi
    if [[ ! -d $dir ]]; then
        $setup || die "Missing NVIDIA graphics libraries. Run --setup --headless."
        url="https://download.nvidia.com/XFree86/Linux-x86_64/$version/NVIDIA-Linux-x86_64-$version.run"
        sum=$(curl -fsSL --proto '=https' --retry 3 "$url.sha256sum") ||
            die "Use a container with NVIDIA graphics and display capabilities for driver $version."
        download "$url" "${sum%% *}"
        sh "$tmp/archive" --extract-only --target "$tmp/driver"
        (
            cd "$tmp/driver"
            mkdir libs drivers extensions
            ln -s ../nvidia_drv.so drivers/
            ln -s "../libglxserver_nvidia.so.$version" extensions/libglxserver_nvidia.so
            for lib in libnvidia-*.so.* libGLX_nvidia.so.* libEGL_nvidia.so.*; do
                ln -s "../$lib" libs/
            done
            ln -sfn "libGLX_nvidia.so.$version" libs/libGLX_nvidia.so.0
            ln -sfn "libEGL_nvidia.so.$version" libs/libEGL_nvidia.so.0
        )
        mv -T "$tmp/driver" "$dir"
    fi
    modules=$dir
    export LD_LIBRARY_PATH="$dir/libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export VK_DRIVER_FILES="$dir/nvidia_icd.json" __EGL_VENDOR_LIBRARY_FILENAMES="$dir/10_nvidia.json"
}

start_display() {
    export DISPLAY="${DELPHINIUM_DISPLAY:-:92}"
    [[ $DISPLAY =~ ^:[0-9]+$ ]] || die "Expected a local display number such as :92."
    export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-$state/runtime}"
    (umask 077; mkdir -p "$XDG_RUNTIME_DIR")
    local info bus config="$state/xorg.conf" log="$state/Xorg.log"
    if ! xdpyinfo >/dev/null 2>&1; then
        [[ ! -S /tmp/.X11-unix/X${DISPLAY#:} ]] || die "Cannot access existing X server on $DISPLAY."
        bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | sed -n '1p')
        [[ $bus =~ ^([[:xdigit:]]+):([[:xdigit:]]+):([[:xdigit:]]+)\.([0-7])$ ]] || die "Invalid PCI address: $bus"
        printf -v bus 'PCI:%d@%d:%d:%d' "0x${BASH_REMATCH[2]}" "0x${BASH_REMATCH[1]}" "0x${BASH_REMATCH[3]}" "${BASH_REMATCH[4]}"
        cat >"$config" <<EOF
Section "ServerFlags"
 Option "AutoAddDevices" "False"
 Option "AutoAddGPU" "False"
 Option "AllowMouseOpenFail" "True"
EndSection
Section "Files"
 ModulePath "$modules"
 ModulePath "/usr/lib/xorg/modules"
EndSection
Section "Device"
 Identifier "GPU"
 Driver "nvidia"
 BusID "$bus"
 Option "AllowEmptyInitialConfiguration" "True"
 Option "UseDisplayDevice" "None"
 Option "ProbeAllGpus" "False"
EndSection
Section "Screen"
 Identifier "Headless"
 Device "GPU"
 DefaultDepth 24
 SubSection "Display"
  Depth 24
  Virtual 1920 1080
 EndSubSection
EndSection
EOF
        local auth=${XAUTHORITY:-$HOME/.Xauthority}
        (umask 077; touch "$auth")
        xauth -f "$auth" add "$DISPLAY" . "$(mcookie)"
        nohup /usr/lib/xorg/Xorg "$DISPLAY" -auth "$auth" -config "$config" -novtswitch -sharevts \
            -noreset -nolisten tcp -logfile "$log" >"$state/Xorg.out" 2>&1 </dev/null &
        local pid=$!
        for _ in {1..50}; do
            xdpyinfo >/dev/null 2>&1 && break
            kill -0 "$pid" 2>/dev/null || break
            sleep .2
        done
        xdpyinfo >/dev/null 2>&1 || die "Xorg failed. Check $log and $state/Xorg.out."
        xrandr --setmonitor Headless 1920/508x1080/286+0+0 none
    fi
    info=$(xdpyinfo)
    [[ $info == *DRI3* ]] || die "No DRI3 on $DISPLAY. Check NVIDIA Xorg."
    info=$(vulkaninfo --summary) || die "Vulkan initialization failed."
    grep -i 'deviceName.*NVIDIA' <<<"$info" || die "Vulkan cannot see an NVIDIA GPU."
}

headless_proton() {
    local release=GE-Proton11-17
    local proton="${PROTONPATH:-$state/$release-x86_64}"
    local files="$proton/files"
    if [[ ! -x $files/bin/wine ]]; then
        [[ -z ${PROTONPATH:-} ]] || die "Missing Wine in PROTONPATH=$proton"
        $setup || die "GE-Proton missing. Run --setup --headless."
        download "https://github.com/GloriousEggroll/proton-ge-custom/releases/download/$release/$release-x86_64.tar.gz" \
            2ea856b78585da26858095001c2f41daae4b418c024d26aa752e7b260fe94c78
        tar -xzf "$tmp/archive" -C "$tmp"
        mv -T "$tmp/$release-x86_64" "$proton"
    fi
    export WINEPREFIX="${WINEPREFIX:-$state/prefix-$release}"
    if [[ ! -e $WINEPREFIX ]]; then
        mkdir -p "$(dirname "$WINEPREFIX")"
        local prefix
        prefix=$(mktemp -d "$WINEPREFIX.XXXXXXXX")
        # Proton's default prefix has relative links back into its own tree.
        python3 - "$files/share/default_pfx" "$prefix" <<'PY'
from pathlib import Path
import shutil, sys
src, dst = map(Path, sys.argv[1:])
shutil.copytree(src, dst, dirs_exist_ok=True, symlinks=True)
for f in (dst / "drive_c").rglob("*"):
    if f.is_symlink() and not f.exists():
        target = (src / f.relative_to(dst)).resolve()
        if target.exists():
            f.unlink()
            f.symlink_to(target)
PY
        mkdir -p "$prefix/dosdevices"
        ln -sfn / "$prefix/dosdevices/z:"
        ln -sfn ../drive_c "$prefix/dosdevices/c:"
        cp --remove-destination "$files"/lib/wine/vkd3d-proton/x86_64-windows/d3d12{,core}.dll \
            "$files/lib/wine/dxvk/x86_64-windows/dxgi.dll" "$prefix/drive_c/windows/system32/"
        mv -T "$prefix" "$WINEPREFIX"
    fi
    [[ -d $WINEPREFIX/drive_c/windows/system32 && -d $WINEPREFIX/dosdevices/z: ]] ||
        die "Invalid WINEPREFIX: $WINEPREFIX. Choose a new prefix directory."
    export LD_LIBRARY_PATH="$files/lib64:$files/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    # Run Wine's 32-bit helpers without a second set of host libraries.
    export WINEARCH="${WINEARCH:-wow64}"
    export DXVK_CONFIG="${DXVK_CONFIG:-dxgi.hideNvidiaGpu = False}"
    export WINEDLLOVERRIDES="dxgi,d3d12,d3d12core=n,b;winemenubuilder.exe=d${WINEDLLOVERRIDES:+;$WINEDLLOVERRIDES}"
    export WINEFSYNC="${WINEFSYNC:-1}" WINEESYNC="${WINEESYNC:-1}" WINEDEBUG="${WINEDEBUG:--all}"
    export __GL_SHADER_DISK_CACHE_SIZE="${__GL_SHADER_DISK_CACHE_SIZE:-8589934592}"
    launcher=("$files/bin/wine")
    if $setup; then "${launcher[@]}" --version; echo "Ready on $DISPLAY with prefix $WINEPREFIX"; fi
}

if $headless; then
    if ! command -v xdpyinfo >/dev/null || ! command -v vulkaninfo >/dev/null; then
        die "Missing graphics tools. Run --setup --headless."
    fi
    nvidia_graphics
    start_display
    headless_proton
fi
if $setup; then rm -rf -- "$tmp"; trap - EXIT; fi
(($#)) || exit 0
if $headless; then cd "$here"; fi
if [[ -n ${DELPHINIUM_CPUS:-} ]]; then launcher=(taskset -c "$DELPHINIUM_CPUS" "${launcher[@]}"); fi
# Wine's Z: drive is the Linux root.
exec "${launcher[@]}" "$here/delphinium.exe" run --execute "Z:${game//\//\\}"
