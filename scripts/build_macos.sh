#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

APP_NAME="Chessinyo"
APP_BUNDLE="$REPO_ROOT/dist/${APP_NAME}.app"
DMG_PATH="$REPO_ROOT/dist/${APP_NAME}-macOS.dmg"

# Prefer project .venv PyInstaller; fall back to PATH (e.g., GitHub Actions)
if [ -x "$REPO_ROOT/.venv/bin/pyinstaller" ]; then
    PYINSTALLER_BIN="$REPO_ROOT/.venv/bin/pyinstaller"
elif command -v pyinstaller >/dev/null 2>&1; then
    PYINSTALLER_BIN="$(command -v pyinstaller)"
else
    echo "[Error] PyInstaller not found." >&2
    echo "Install it in your virtual environment with:" >&2
    echo "  .venv/bin/pip install pyinstaller" >&2
    exit 1
fi

echo "[1/3] Building ${APP_NAME}.app with $PYINSTALLER_BIN..."
rm -rf "$REPO_ROOT/build" "$APP_BUNDLE" "$DMG_PATH"
"$PYINSTALLER_BIN" --clean --noconfirm "$REPO_ROOT/chessinyo.spec"

if [ ! -d "$APP_BUNDLE" ]; then
    echo "[Error] Expected app bundle was not created: $APP_BUNDLE" >&2
    exit 1
fi

echo "[2/3] Staging drag-and-drop DMG layout..."
STAGING_DIR="$(mktemp -d "${TMPDIR:-/tmp}/chessinyo-dmg.XXXXXX")"
trap 'rm -rf "$STAGING_DIR"' EXIT

cp -R "$APP_BUNDLE" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"

echo "[3/3] Creating ${DMG_PATH} via hdiutil..."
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
echo "  App: $APP_BUNDLE"
echo "  DMG: $DMG_PATH ($(du -sh "$DMG_PATH" | awk '{print $1}'))"
