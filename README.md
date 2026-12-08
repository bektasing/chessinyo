# Chessinyo

Desktop chess analysis overlay powered by visual board recognition (Visual FEN) and Stockfish. Chessinyo detects on-screen chessboards on Chess.com and Lichess, tracks moves live, and renders transparent move arrows directly over the board.

## Features

- **Capture-invisible overlay:** Uses macOS `NSWindowSharingNone` (and Windows `WDA_EXCLUDEFROMCAPTURE`) so live screen capture does not see the rendered arrows.
- **64-square visual piece recognition & multi-theme cache:** Self-calibrates from the starting position and caches per-theme profiles (Chess.com Green, Lichess Brown/Blue/Green, etc.), switching automatically when you change platforms or themes.
- **Smart board visibility & click-dot guard:** Verifies an active 8x8 board on every poll tick, hiding arrows immediately when the browser is closed, covered, or switched to another tab, and ignores legal-move dots and capture rings.
- **Normal & Aggressive modes:**
  - *Normal:* Top 3 ranked moves (green, yellow, red). Forced mate (M1–M5) always renders a solo purple/gold arrow.
  - *Aggressive:* Prioritizes sound tactical sacrifices (turquoise) and sharp opening gambits (orange) without hanging forced mate.
- **Compact Mini Bar UI:** Single-row draggable bar (`42px` collapsed) with an expandable settings drawer, speed profiles (`Fast` / `Balanced` / `Deep`), and instant `EN` / `TR` language switching.
- **Resilient Stockfish integration:** Prompts to browse or download Stockfish if missing on startup, validates positions before analysis, drops stale queued requests, and auto-restarts the engine on unexpected termination.

## Installation (macOS `.dmg`)

1. Download `Chessinyo-macOS.dmg` from the [Releases](https://github.com/bektasing/chessinyo/releases) page and drag `Chessinyo.app` into your `Applications` folder.
2. Because this open-source build is not notarized with an Apple Developer certificate, clear the quarantine attribute before first launch:
   ```bash
   xattr -cr /Applications/Chessinyo.app
   ```
3. Install Stockfish (if not already installed):
   ```bash
   brew install stockfish
   ```
   Alternatively, download Stockfish from [stockfishchess.org](https://stockfishchess.org/download/) and select the binary in the first-run setup dialog.
4. Grant macOS permissions in **System Settings > Privacy & Security**:
   - **Screen Recording** (required for automatic board detection and live move watching)
   - **Accessibility** (optional, required for global keyboard shortcuts)

User settings (`config.json`) and cached piece templates (`templates.npz`) are stored in `~/Library/Application Support/Chessinyo/` on macOS (`%APPDATA%\Chessinyo\` on Windows).

## Running from Source

Requires Python 3.11+ and Stockfish.

```bash
git clone https://github.com/bektasing/chessinyo.git
cd chessinyo
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

To build `dist/Chessinyo.app` and `dist/Chessinyo-macOS.dmg` locally:

```bash
.venv/bin/pip install pyinstaller
./scripts/build_macos.sh
```

## Keyboard Shortcuts

| Shortcut (macOS) | Shortcut (Windows/Linux) | Action |
| --- | --- | --- |
| `⌘⇧H` | `Ctrl+Shift+H` | Show / hide arrows |
| `⌘⇧R` | `Ctrl+Shift+R` | Auto-detect board on screen |
| `⌘⇧N` | `Ctrl+Shift+N` | New game / resync board |
| `⌘⇧P` | `Ctrl+Shift+P` | Pause / resume live watching |

## Fair Play Disclaimer

Chessinyo is intended solely for study, post-game review, analysis, and offline/bot practice. Do not use it during rated or competitive online games.

## License

Released under the [MIT License](LICENSE).
