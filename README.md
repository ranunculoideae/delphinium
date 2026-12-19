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
