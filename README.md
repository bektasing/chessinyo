# Chessinyo

macOS and Windows chess analysis overlay for Chess.com and Lichess with bundled Stockfish.

<p align="center"><img src="docs/panel.png" width="380" alt="Chessinyo Panel" /></p>

## Features

- **Chess.com & Lichess visual FEN:** 64-square piece recognition with automatic multi-theme caching.
- **Capture-excluded arrows:** Renders transparent arrows invisible to screen capture (`NSWindowSharingNone` on macOS, `WDA_EXCLUDEFROMCAPTURE` on Windows).
- **Offline Gambit Book (4,631 moves):** 10 White & Black trap repertoires with dynamic lit/dimmed selection, golden amber (`#F59E0B`) book arrows, and automatic Aggressive Engine fallback when play leaves theory.
- **Normal & Aggressive modes:** Top 3 moves, solo forced-mate arrow (M1–M5), brilliant sacrifice detection, and opening gambits.
- **Human Mode (`Doğal Mod`):** Optional one-click natural move selection (`MultiPV=4`, `≤ 9%` Win% loss tolerance with blunder/mate guards) and complexity-based arrow delay.
- **Board-reading & arrow guards:** Motion-gated 3-frame stability debounce during drag/animation, 1–2 ply legal transition validation, and strict turn/piece-ownership arrow locks (hides arrows immediately when the board disappears or turn passes to the opponent).
- **Compact Mini Bar:** Draggable single-row bar with an expandable `Settings | Gambits` drawer and speed profiles (`Fast`, `Balanced`, `Deep`).
- **Instant EN / TR switching:** Switch interface language live without restarting.

## Human Mode (`Doğal Mod`)

Toggle **Human Mode** (`Doğal Mod`) with one click inside the **Settings** tab (default: **OFF**):

- **Natural move selection:** Runs Stockfish with `MultiPV=4` and keeps candidates within `≤ 9%` `Win%` loss of the best move, allowing light human-like inaccuracies while strictly rejecting blunders and missed forced mates. Natural patterns (castling, development, captures/recaptures, centralization, checks) are favored over robotic prophylaxis (`a3`/`h3`/`Kh1`), while forced single-best moves are always played directly.
- **Dynamic arrow delay:** Delays arrow rendering on the GUI thread according to position complexity (obvious recaptures / forced moves appear quickly; tense middlegames take longer) with strict generation-ID guards so stale arrows are never drawn if the board changes.
- **Instant full-strength toggle:** Turning Human Mode **OFF** immediately restores full-strength Stockfish analysis with zero delay. Locked Gambit Book arrows continue to follow book lines in both modes.

## Gambit Book

Chessinyo ships with a compiled offline database (`assets/gambits/gambits.json`, **4,631 book moves**) requiring no internet connection at runtime:

- **White (5):** Alien Gambit (`B15`), Danish Gambit (`C21`), Vienna Gambit (`C29`), Fried Liver Attack (`C57`), Smith-Morra Gambit (`B21`).
- **Black (5):** Stafford Gambit (`C42`), Rousseau Gambit (`C50`), Blackburne Shilling Gambit (`C50`), Englund Gambit (`A40`), Icelandic Gambit (`B01`).

**How it works:**
- Open the **Gambits** (`Gambitler`) tab inside the drawer. Reachable gambits for the current board position and side stay **lit** and clickable; unreachable lines **dim** automatically.
- Click a lit gambit to lock it (click again or use **Clear** to unlock; starting a new game resets the lock).
- In-book moves render immediately as a **Golden Amber (`#F59E0B`)** arrow without waiting for Stockfish. When either player deviates from theory, Chessinyo switches to **Out of Book (Aggressive Engine)** and hands over to Stockfish in Aggressive mode with standard engine arrow colors.

### Rebuilding the Gambit Database (Developers)

`scripts/build_gambits.py` merges multi-chapter Lichess Study PGNs (`assets/gambits/studies/`), expands missing human replies up to +18 plies via the Lichess Opening Explorer API (`0–1400` Elo, bullet/blitz/rapid), and filters hope-chess blunders (`< -2.5` eval or forced mate) with local Stockfish (`depth=10`):

```bash
LICHESS_TOKEN=lip_... .venv/bin/python scripts/build_gambits.py
```

## Install

### macOS (`.dmg`)

1. Download `Chessinyo-macOS.dmg` from [Releases](https://github.com/bektasing/chessinyo/releases) and drag `Chessinyo.app` to `Applications` (Stockfish is bundled inside — no extra install required).
2. If macOS blocks the unsigned open-source app on first launch, run:
   ```bash
   xattr -cr /Applications/Chessinyo.app
   ```
3. **Required macOS Permissions:** Open `System Settings → Privacy & Security`, enable both **Screen Recording** (board reading) and **Accessibility** (global shortcuts) for Chessinyo, then restart the app.

### Windows (`.exe`)

1. Download `Chessinyo-Windows.exe` from [Releases](https://github.com/bektasing/chessinyo/releases) and run it (Stockfish is bundled inside — no extra install required).
2. If Windows SmartScreen warns about an unsigned app, click **More info → Run anyway**.

## Run from Source

```bash
brew install stockfish
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python main.py
```

## Shortcuts

| macOS | Windows | Action |
| --- | --- | --- |
| `⌘⇧H` | `Ctrl+Shift+H` | Show / hide arrows |
| `⌘⇧R` | `Ctrl+Shift+R` | Auto-detect board |
| `⌘⇧N` | `Ctrl+Shift+N` | New game / resync |
| `⌘⇧P` | `Ctrl+Shift+P` | Pause / resume live watching |

## License & Disclaimer

Licensed under the [GNU General Public License v3.0](LICENSE). Bundled [Stockfish](https://github.com/official-stockfish/Stockfish) is licensed under GPL-3.0.

For study, post-game analysis, and bot practice only — do not use in rated or competitive online games.
