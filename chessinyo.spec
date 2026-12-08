# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller specification for building Chessinyo.app on macOS with bundled Stockfish."""

import os
import shutil

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

block_cipher = None


def _resolve_stockfish_binary() -> str:
    raw = os.environ.get("STOCKFISH_BINARY") or shutil.which("stockfish")
    if not raw:
        for cand in (
            "/opt/homebrew/bin/stockfish",
            "/usr/local/bin/stockfish",
            os.path.expanduser("~/.local/bin/stockfish"),
        ):
            if os.path.isfile(cand) and os.access(cand, os.X_OK):
                raw = cand
                break
    if not raw:
        raise SystemExit(
            "[Error] Stockfish binary not found for bundling. "
            "Install via 'brew install stockfish' or set STOCKFISH_BINARY."
        )
    resolved = os.path.realpath(raw)
    if not os.path.isfile(resolved):
        raise SystemExit(f"[Error] STOCKFISH_BINARY does not exist: {resolved}")
    return resolved


stockfish_binary = _resolve_stockfish_binary()

hiddenimports = (
    collect_submodules("chessinyo")
    + collect_submodules("chess")
    + collect_submodules("mss")
    + [
        "cv2",
        "numpy",
        "PyQt6.QtCore",
        "PyQt6.QtGui",
        "PyQt6.QtWidgets",
    ]
)

binaries = collect_dynamic_libs("cv2") + [(stockfish_binary, "bin")]

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "matplotlib",
        "scipy",
        "pytest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="Chessinyo",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="Chessinyo",
)

app = BUNDLE(
    coll,
    name="Chessinyo.app",
    icon=None,
    bundle_identifier="com.bektasing.chessinyo",
    info_plist={
        "CFBundleName": "Chessinyo",
        "CFBundleDisplayName": "Chessinyo",
        "CFBundleIdentifier": "com.bektasing.chessinyo",
        "CFBundleVersion": "1.0.0",
        "CFBundleShortVersionString": "1.0.0",
        "NSHighResolutionCapable": True,
        "LSMinimumSystemVersion": "12.0",
        "NSScreenCaptureUsageDescription": (
            "Chessinyo captures the chessboard region on screen to recognize "
            "pieces, track moves, and render Stockfish analysis arrows."
        ),
        "NSAppleEventsUsageDescription": (
            "Chessinyo uses macOS system services to listen for global keyboard shortcuts."
        ),
    },
)
