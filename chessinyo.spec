# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller specification for Chessinyo (macOS .app and Windows onefile .exe)."""

import os
import shutil
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules

block_cipher = None

IS_MACOS = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"


def _resolve_stockfish_binary() -> str:
    """Locate the Stockfish binary and stage it with its canonical filename (stockfish / stockfish.exe)."""
    raw = os.environ.get("STOCKFISH_BINARY")
    if not raw:
        raw = shutil.which("stockfish") or (shutil.which("stockfish.exe") if IS_WINDOWS else None)
    if not raw and not IS_WINDOWS:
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
            "Set STOCKFISH_BINARY=/path/to/stockfish or install Stockfish on PATH."
        )

    resolved = os.path.realpath(raw)
    if not os.path.isfile(resolved):
        raise SystemExit(f"[Error] STOCKFISH_BINARY does not exist: {resolved}")

    expected_name = "stockfish.exe" if IS_WINDOWS else "stockfish"
    if os.path.basename(resolved).lower() != expected_name:
        stage_dir = Path("build") / "_bundled_bin"
        stage_dir.mkdir(parents=True, exist_ok=True)
        staged = stage_dir / expected_name
        shutil.copy2(resolved, staged)
        return str(staged.resolve())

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
datas = []
if os.path.isfile("assets/icon.png"):
    datas.append(("assets/icon.png", "assets"))
if os.path.isfile("assets/gambits/gambits.json"):
    datas.append(("assets/gambits/gambits.json", "assets/gambits"))
icon_icns = "assets/icon.icns" if os.path.isfile("assets/icon.icns") else None
icon_ico = "assets/icon.ico" if os.path.isfile("assets/icon.ico") else None

a = Analysis(
    ["main.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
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

if IS_WINDOWS:
    exe = EXE(
        pyz,
        a.scripts,
        a.binaries,
        a.zipfiles,
        a.datas,
        [],
        name="Chessinyo-Windows",
        icon=icon_ico,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
    )
else:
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

    if IS_MACOS:
        app = BUNDLE(
            coll,
            name="Chessinyo.app",
            icon=icon_icns,
            bundle_identifier="com.bektasing.chessinyo",
            info_plist={
                "CFBundleName": "Chessinyo",
                "CFBundleDisplayName": "Chessinyo",
                "CFBundleIdentifier": "com.bektasing.chessinyo",
                "CFBundleVersion": "1.1.0",
                "CFBundleShortVersionString": "1.1.0",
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
