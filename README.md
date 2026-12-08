# Chessinyo

macOS chess analysis overlay for Chess.com and Lichess with bundled Stockfish.

<p align="center"><img src="docs/panel.png" width="380" alt="Chessinyo Panel" /></p>

## Features

- **Chess.com & Lichess visual FEN:** 64-square piece recognition with automatic multi-theme caching.
- **Capture-excluded arrows:** Renders transparent arrows invisible to screen capture via `NSWindowSharingNone`.
- **Normal & Aggressive modes:** Top 3 moves, solo forced-mate arrow (M1–M5), brilliant sacrifice detection, and opening gambits.
- **Ghost-arrow & click-dot guard:** Hides arrows immediately when the board disappears and ignores legal-move dots.
- **Compact Mini Bar:** Draggable single-row bar with an expandable settings drawer and speed profiles (`Fast`, `Balanced`, `Deep`).
- **Instant EN / TR switching:** Switch interface language live without restarting.

## Install (macOS `.dmg`)

1. Download `Chessinyo-macOS.dmg` from [Releases](https://github.com/bektasing/chessinyo/releases) and drag `Chessinyo.app` to `Applications` (Stockfish is bundled inside — no extra install required).
2. If macOS blocks the unsigned open-source app on first launch, run:
   ```bash
   xattr -cr /Applications/Chessinyo.app
   ```
3. **Required macOS Permissions:** Open `System Settings → Privacy & Security`, enable both **Screen Recording** (board reading) and **Accessibility** (global shortcuts) for Chessinyo, then restart the app.

## Run from Source

```bash
brew install stockfish
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

## Shortcuts

| Shortcut | Action |
| --- | --- |
| `⌘⇧H` | Show / hide arrows |
| `⌘⇧R` | Auto-detect board |
| `⌘⇧N` | New game / resync |
| `⌘⇧P` | Pause / resume live watching |

## License & Disclaimer

Licensed under the [GNU General Public License v3.0](LICENSE). Bundled [Stockfish](https://github.com/official-stockfish/Stockfish) is licensed under GPL-3.0.

For study, post-game analysis, and bot practice only — do not use in rated or competitive online games.
