#!/usr/bin/env bash
# Runs delphinium.exe under Proton through umu-launcher, which downloads
# UMU-Proton (Proton with vkd3d-proton) on its first run.
# Usage: bash delphinium-linux.sh /path/to/game.exe
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ $# -eq 1 ] || { echo "usage: $0 /path/to/game.exe" >&2; exit 2; }
command -v umu-run >/dev/null || { echo "umu-run not found: install umu-launcher" >&2; exit 1; }
game="$(realpath "$1")"
export WINEPREFIX="${WINEPREFIX:-$here/prefix}"
export GAMEID="${GAMEID:-umu-default}"
# Wine's Z: drive is the Linux root.
exec umu-run "$here/delphinium.exe" run --execute "Z:${game//\//\\}"
