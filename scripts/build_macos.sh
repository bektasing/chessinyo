#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

APP_NAME="Chessinyo"
APP_BUNDLE="$REPO_ROOT/dist/${APP_NAME}.app"
DMG_PATH="$REPO_ROOT/dist/${APP_NAME}-macOS.dmg"

# 1. Locate PyInstaller (prefer .venv, fall back to PATH for CI)
if [ -x "$REPO_ROOT/.venv/bin/pyinstaller" ]; then
    PYINSTALLER_BIN="$REPO_ROOT/.venv/bin/pyinstaller"
elif command -v pyinstaller >/dev/null 2>&1; then
    PYINSTALLER_BIN="$(command -v pyinstaller)"
else
    echo "[Error] PyInstaller not found." >&2
    echo "Install it with: .venv/bin/pip install pyinstaller" >&2
    exit 1
fi

# 2. Locate Stockfish binary to embed inside Chessinyo.app
if [ -n "${STOCKFISH_BINARY:-}" ] && [ -x "$STOCKFISH_BINARY" ]; then
    FOUND_STOCKFISH="$STOCKFISH_BINARY"
elif command -v stockfish >/dev/null 2>&1; then
    FOUND_STOCKFISH="$(command -v stockfish)"
else
    echo "[Error] Stockfish binary not found." >&2
    echo "Install it with 'brew install stockfish' or set STOCKFISH_BINARY=/path/to/stockfish" >&2
    exit 1
fi

export STOCKFISH_BINARY="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$FOUND_STOCKFISH")"
if [ ! -x "$STOCKFISH_BINARY" ]; then
    echo "[Error] Resolved Stockfish binary is not executable: $STOCKFISH_BINARY" >&2
    exit 1
fi

echo "[1/4] Bundling Stockfish: $STOCKFISH_BINARY"
echo "[2/4] Building ${APP_NAME}.app with $PYINSTALLER_BIN..."
rm -rf "$REPO_ROOT/build" "$APP_BUNDLE" "$DMG_PATH"
"$PYINSTALLER_BIN" --clean --noconfirm "$REPO_ROOT/chessinyo.spec"

if [ ! -d "$APP_BUNDLE" ]; then
    echo "[Error] Expected app bundle was not created: $APP_BUNDLE" >&2
    exit 1
fi

# 3. Verify bundled Stockfish exists and is executable inside Chessinyo.app
BUNDLED_SF=""
for cand in \
    "$APP_BUNDLE/Contents/Resources/bin/stockfish" \
    "$APP_BUNDLE/Contents/Frameworks/bin/stockfish" \
    "$APP_BUNDLE/Contents/MacOS/bin/stockfish"; do
    if [ -f "$cand" ]; then
        chmod +x "$cand"
        BUNDLED_SF="$cand"
        break
    fi
done

if [ -z "$BUNDLED_SF" ] || [ ! -x "$BUNDLED_SF" ]; then
    echo "[Error] Bundled Stockfish binary missing or not executable inside $APP_BUNDLE" >&2
    exit 1
fi

# Ensure Contents/Resources/bin/stockfish is also reachable if PyInstaller placed it in Frameworks
if [ ! -e "$APP_BUNDLE/Contents/Resources/bin/stockfish" ] && [ -x "$APP_BUNDLE/Contents/Frameworks/bin/stockfish" ]; then
    mkdir -p "$APP_BUNDLE/Contents/Resources/bin"
    ln -sf "../../Frameworks/bin/stockfish" "$APP_BUNDLE/Contents/Resources/bin/stockfish"
fi

echo "[3/4] Verified bundled Stockfish: $BUNDLED_SF"

# Verify bundled gambits.json exists inside Chessinyo.app (and raw .pgn files are excluded)
BUNDLED_GAMBITS=""
for cand in \
    "$APP_BUNDLE/Contents/Resources/assets/gambits/gambits.json" \
    "$APP_BUNDLE/Contents/Frameworks/assets/gambits/gambits.json" \
    "$APP_BUNDLE/Contents/MacOS/assets/gambits/gambits.json"; do
    if [ -f "$cand" ]; then
        BUNDLED_GAMBITS="$cand"
        break
    fi
done

if [ -z "$BUNDLED_GAMBITS" ]; then
    echo "[Error] Bundled gambits.json missing inside $APP_BUNDLE" >&2
    exit 1
fi
echo "      Verified bundled gambits.json: $BUNDLED_GAMBITS"

# 4. Create drag-and-drop DMG via hdiutil
STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/chessinyo-dmg.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

cp -R "$APP_BUNDLE" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"

echo "[4/4] Creating ${DMG_PATH} via hdiutil..."
hdiutil create \
    -volname "$APP_NAME" \
    -srcfolder "$STAGING_DIR" \
    -ov \
    -format UDZO \
    "$DMG_PATH"

if [ ! -f "$DMG_PATH" ]; then
    echo "[Error] Failed to create DMG: $DMG_PATH" >&2
    exit 1
fi

echo "Done:"
echo "  App:       $APP_BUNDLE"
echo "  Stockfish: $BUNDLED_SF"
echo "  DMG:       $DMG_PATH ($(du -sh "$DMG_PATH" | awk '{print $1}'))"
