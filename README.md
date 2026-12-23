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

### Profiles

Pass `--profile <PROFILE>` (or choose **Profile** in the F10 settings menu; `--console` is also accepted as an alias):

```
delphinium.exe run --execute --profile ps5-pro "C:\path\to\the\game\<game>.exe"
```

- `series-x` *(default)* — Xbox Series X identity, memory layout, and graphics defaults (1440p internal render, TAA).
- `series-s` — Xbox Series S identity and lower memory/resolution targets (for 8 GB GPUs; auto DLSS/FSR).
- `ps5` — PlayStation 5 profile (Series X graphics defaults).
- `ps5-pro` — PlayStation 5 Pro profile (ray-traced directional & local shadows, upgraded RTGI/BVH, auto DLSS/FSR).
- `max` — Maxes out all detail, quality, ray-tracing, shadow, water, volumetric, hair/fur, foliage, and distance settings (auto DLSS/FSR).
