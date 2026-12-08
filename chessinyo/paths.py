"""OS-standard user data directory helpers for Chessinyo."""

from __future__ import annotations

import os
import sys
from pathlib import Path

APP_DIR_NAME = "Chessinyo"


def get_app_data_dir(create: bool = False) -> Path:
    """Return the OS-standard persistent data directory for Chessinyo.

    - Override via ``CHESSINYO_DATA_DIR`` environment variable (useful for tests).
    - macOS: ``~/Library/Application Support/Chessinyo``
    - Windows: ``%APPDATA%/Chessinyo``
    - Linux / other: ``$XDG_DATA_HOME/Chessinyo`` or ``~/.local/share/Chessinyo``
    """
    override = os.environ.get("CHESSINYO_DATA_DIR")
    if override:
        base = Path(override).expanduser()
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_DIR_NAME
    elif sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            base = Path(appdata) / APP_DIR_NAME
        else:
            base = Path.home() / "AppData" / "Roaming" / APP_DIR_NAME
    else:
        xdg = os.environ.get("XDG_DATA_HOME")
        if xdg:
            base = Path(xdg).expanduser() / APP_DIR_NAME
        else:
            base = Path.home() / ".local" / "share" / APP_DIR_NAME

    if create:
        base.mkdir(parents=True, exist_ok=True)
    return base


def get_config_path(create_dir: bool = False) -> Path:
    """Return the standard path to ``config.json``."""
    return get_app_data_dir(create=create_dir) / "config.json"


def get_templates_path(create_dir: bool = False) -> Path:
    """Return the standard path to ``templates.npz``."""
    return get_app_data_dir(create=create_dir) / "templates.npz"
