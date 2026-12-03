#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

PYTHON_BIN="$SCRIPT_DIR/.venv/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
    echo "[Hata] .venv bulunamadı: $PYTHON_BIN"
    echo "Kurulum için: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt"
    read -n 1 -s -r -p "Çıkmak için bir tuşa basın..."
    exit 1
fi

echo "Chessinyo başlatılıyor..."
exec "$PYTHON_BIN" "$SCRIPT_DIR/main.py"
