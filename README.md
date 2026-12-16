# delphinium

If you pronounce this account and repo correctly, you're totally a bot.

I run Windows + AMD, good luck everyone else. Might work, might not.

## Running

1. Download `delphinium-x64.zip` from [Releases](../../releases) and unzip it.
2. Run it on your own copy of the game:

   ```
   delphinium.exe run --execute "C:\path\to\the\game\<game>.exe"
   ```

   On an Ubuntu or Debian x86-64 desktop, run these commands from the extracted release as your normal user:

   ```bash
   bash delphinium-linux.sh --setup
   bash delphinium-linux.sh /path/to/the/game/game.exe
   ```

   Setup uses apt for missing packages and installs a local [umu-launcher](https://github.com/Open-Wine-Components/umu-launcher) if needed. UMU downloads Proton on first launch. On other Linux desktops, install UMU with your package manager and skip `--setup`.

### Headless NVIDIA containers

Start with a Linux x86-64 GPU container where `nvidia-smi` works. Run as root inside the container. You can run setup before copying the game.

```bash
bash delphinium-linux.sh --setup --headless
bash delphinium-linux.sh --headless /path/to/the/game/game.exe
```

The runner reuses or starts a local NVIDIA Xorg display (default `:92`, 1920×1080 on a new display), checks DRI3 and Vulkan, and prepares a dedicated Wine prefix with GE-Proton, DXVK and VKD3D-Proton. If NVIDIA graphics libraries are missing, setup extracts the matching userspace driver into its own directory. The host kernel driver stays unchanged.

Setup can be repeated or combined with a game path. Downloads and the headless prefix live under `${XDG_DATA_HOME:-$HOME/.local/share}/delphinium-runner`. Use the same account for setup and launch. To override the defaults, set `DELPHINIUM_DISPLAY` to a local X display, `PROTONPATH` to an extracted GE-Proton directory, or `WINEPREFIX` to a dedicated prefix path. CPU affinity is optional, for example `DELPHINIUM_CPUS=0-7` if those CPUs are available.

Streaming and remote access are separate. Point your viewer's capture process at the same X display. Setup does not open a network listener or change the game's settings.

### Experimental recording workers

On the supported game build, set `DELPHINIUM_WORKERS=auto` to keep async compute enabled and size the recording pool from the CPU count visible to Delphinium. The count is limited to 5–15 because a task stores the worker number plus one in four bits. You can also request a count explicitly, for example `DELPHINIUM_WORKERS=8`. The render thread runs separately.

Use `DELPHINIUM_WORKERS=5` for the game's original recording pool with async compute. Counts above five use an experimental context and queue layout that supports up to 254 subresources per tracked texture. Larger records stop the process to prevent length overflow. Unset the variable to return to the default eight workers with async compute disabled.

### Optional upload optimizations

`DELPHINIUM_DMA_UPLOADS=1` sends large buffer copies to a dedicated D3D12 copy queue. The original upload queue waits for those transfers before signaling completion. If the dedicated queue cannot be created, uploads continue on the original queue.

`DELPHINIUM_DELTA=1` compares eligible full buffer uploads against a CPU snapshot and sends only the range covering changed pages. Snapshots share a 192 MiB budget. Both options are off by default and can be used together.
