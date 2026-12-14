# Building SafeSpace on a Mac

The same code builds a macOS app. Only the commands and a few macOS details differ from the Windows steps in [README.md](README.md), which explains how the app works.

You must build on a Mac: neither PyInstaller nor Tauri cross-compiles. A build runs only on the kind of Mac it was built on, so build on an Apple Silicon Mac (M1 or later) for Apple Silicon users and on an Intel Mac for Intel users.

All commands are for Terminal (zsh), run from the `Safe-Space` folder unless a step says `cd desktop`.

## One-time setup

1. Apple's command line tools (compiler, git):

   ```bash
   xcode-select --install
   ```

2. Rust, then open a new Terminal window so `cargo` is on the PATH:

   ```bash
   curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
   cargo --version
   ```

3. Node.js 18 or later (from https://nodejs.org, or `brew install node`).

4. Python 3.11 (from https://www.python.org/downloads/macos/, or `brew install python@3.11`), and a venv for the engine, separate from the developer `.venv`:

   ```bash
   python3.11 -m venv .venv-desktop
   source .venv-desktop/bin/activate
   python -m pip install -r desktop/engine/requirements-desktop.txt
   cd desktop && npm install && cd ..
   ```

Every later step assumes the venv is active: your prompt starts with `(.venv-desktop)`. In a new Terminal window, run `source .venv-desktop/bin/activate` again.

## The signed models

The signed model bundle (`desktop/models/`: `models.manifest.json`, `models.manifest.sig` and the `.safetensors` file) is the same on every platform.

- **Easiest:** copy the `desktop/models` folder from the Windows machine that already built it. The Mac then never needs the private signing key.
- **Or build it here:** get the key from Bitwarden into a file such as `~/safespace-signing.key`, then:

  ```bash
  python desktop/tools/prepare_models.py build --spec desktop/tools/models.spec.json --key ~/safespace-signing.key --out desktop/models
  ```

  Delete the key file afterwards, or keep it outside the Safe-Space folder.

Either way, check the bundle against the public key in `desktop/engine/trusted_key.py`:

```bash
python desktop/tools/prepare_models.py verify --models-dir desktop/models
```

If it says the signature is invalid, the models were signed with a different key than the one in `trusted_key.py`. Pull the latest `trusted_key.py` from git.

## Run in development

```bash
cd desktop
export SAFESPACE_ENGINE_PY="$(cd .. && pwd)/.venv-desktop/bin/python"
npm run dev
```

The path must be absolute (the `$(cd .. && pwd)` part does that), because the engine starts inside the data folder. The first run compiles Tauri, which takes about 3 to 8 minutes.

In development, macOS asks for camera and Local Network access on behalf of the app that started it (Terminal, VS Code or Cursor). If the webcam stays black, allow that app under System Settings > Privacy & Security > Camera, then restart it.

## Build the app

```bash
python desktop/engine/build_engine.py
cd desktop
npm run build
```

The first command freezes the engine into `desktop/engine/dist/safespace-engine/`. The second compiles the app and packs it with the engine and models. The output is in `desktop/src-tauri/target/release/bundle/`:

- `macos/SafeSpace.app`, the app itself
- `dmg/SafeSpace_0.1.0_aarch64.dmg` (`x64` on an Intel Mac), the file to share

## Installing on a Mac (unsigned)

The app is not signed with an Apple Developer ID, so macOS blocks it the first time:

1. Open the `.dmg` and drag SafeSpace into Applications.
2. Open it once. macOS says it "cannot be opened" or "cannot verify the developer".
3. Go to System Settings > Privacy & Security, scroll down, and click **Open Anyway** next to SafeSpace. Confirm with your password.

If macOS instead says the app "is damaged and can't be opened" (common with apps downloaded on Apple Silicon), it is the quarantine flag, not real damage. Remove it with:

```bash
xattr -dr com.apple.quarantine /Applications/SafeSpace.app
```

To remove these warnings for everyone, the team needs an Apple Developer account (USD 99 a year) to sign and notarize the app. Signing covers the app and every binary inside `Contents/Resources/engine`.

## Things that work differently on macOS

- **Camera and Local Network permission:** the installed app asks the first time it opens a webcam or a phone camera. If it was denied, turn it back on under System Settings > Privacy & Security > Camera (and Local Network for phone cameras).
- **Menu bar instead of tray:** closing the window keeps SafeSpace monitoring, and the shield icon sits in the menu bar. Quit from that icon's menu, or with Cmd+Q while the window is focused.
- **Data folder:** clips, alerts, settings and logs are in `~/Library/Application Support/SafeSpace`. Logs are in its `logs` folder (`engine-console.log` and `safespace.log`).
- **No GPU yet:** the model runs on the CPU. The backend picks `cuda` or `cpu`, and Macs have no CUDA. Apple's GPU (`mps`) can be added in `main.py` once the team confirms it gives the same scores as the CPU.
- **Checking nothing is left running after Quit:**

  ```bash
  pgrep -l safespace
  ```

  It should print nothing.
