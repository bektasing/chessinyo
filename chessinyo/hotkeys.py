"""Lightweight, permission-safe global hotkey listener with thread-safe PyQt6 signals."""

from __future__ import annotations

import ctypes
import sys
import threading
import time
from typing import Dict, Optional

from PyQt6.QtCore import QObject, pyqtSignal


# macOS virtual keycodes (ANSI / Turkish-Q identical for H, R, N, P)
VK_H: int = 0x04  # 4
VK_R: int = 0x0F  # 15
VK_P: int = 0x23  # 35
VK_N: int = 0x2D  # 45

# Quartz CGEventFlags bitmasks
FLAG_SHIFT: int = 1 << 17      # kCGEventFlagMaskShift
FLAG_CONTROL: int = 1 << 18    # kCGEventFlagMaskControl
FLAG_ALTERNATE: int = 1 << 19  # kCGEventFlagMaskAlternate (Option)
FLAG_COMMAND: int = 1 << 20    # kCGEventFlagMaskCommand

# Quartz CGEventType & tap constants
CG_EVENT_KEY_DOWN: int = 10
CG_EVENT_TAP_DISABLED_BY_TIMEOUT: int = 0xFFFFFFFE
CG_EVENT_TAP_DISABLED_BY_USER_INPUT: int = 0xFFFFFFFF
CG_HID_EVENT_TAP: int = 0
CG_HEAD_INSERT_EVENT_TAP: int = 0
CG_EVENT_TAP_OPTION_LISTEN_ONLY: int = 1
CG_KEYBOARD_EVENT_KEYCODE_FIELD: int = 9
CG_KEYBOARD_EVENT_AUTOREPEAT_FIELD: int = 23

MACOS_KEYCODE_ACTIONS: Dict[int, str] = {
    VK_H: "toggle_arrows",
    VK_R: "redetect",
    VK_N: "new_game",
    VK_P: "toggle_live",
}

# Windows RegisterHotKey constants (Ctrl+Shift+H/R/N/P)
WIN_MOD_CONTROL: int = 0x0002
WIN_MOD_SHIFT: int = 0x0004
WIN_MOD_NOREPEAT: int = 0x4000
WIN_WM_HOTKEY: int = 0x0312
WIN_WM_QUIT: int = 0x0012

WIN_HOTKEY_SPECS: Dict[int, tuple[int, str]] = {
    1: (ord("H"), "toggle_arrows"),
    2: (ord("R"), "redetect"),
    3: (ord("N"), "new_game"),
    4: (ord("P"), "toggle_live"),
}


def has_accessibility_permission() -> bool:
    """Return True if macOS Accessibility permission is granted (non-intrusive, never prompts)."""
    if sys.platform != "darwin":
        return True
    try:
        app_svc = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
        )
        app_svc.AXIsProcessTrusted.restype = ctypes.c_bool
        return bool(app_svc.AXIsProcessTrusted())
    except Exception:
        return False


def match_macos_hotkey(keycode: int, flags: int, is_autorepeat: bool = False) -> Optional[str]:
    """Match a macOS CGEvent keycode + modifier flags to a Chessinyo action name.

    Matches Cmd+Shift+<key> or Ctrl+Shift+<key> (without Option/Alt).
    """
    if is_autorepeat:
        return None
    action = MACOS_KEYCODE_ACTIONS.get(keycode)
    if action is None:
        return None

    has_shift = bool(flags & FLAG_SHIFT)
    has_cmd = bool(flags & FLAG_COMMAND)
    has_ctrl = bool(flags & FLAG_CONTROL)
    has_alt = bool(flags & FLAG_ALTERNATE)

    if has_shift and not has_alt and (has_cmd or has_ctrl):
        return action
    return None


class GlobalHotkeyManager(QObject):
    """Thread-safe global hotkey manager emitting PyQt6 signals to AppController.

    Shortcuts:
      - Cmd+Shift+H / Ctrl+Shift+H : Toggle arrow visibility
      - Cmd+Shift+R / Ctrl+Shift+R : Auto re-detect board on screen
      - Cmd+Shift+N / Ctrl+Shift+N : Manual New Game / Instant Resync
      - Cmd+Shift+P / Ctrl+Shift+P : Toggle Live Watching Play/Pause
    """

    toggle_arrows_requested = pyqtSignal()
    redetect_requested = pyqtSignal()
    new_game_requested = pyqtSignal()
    toggle_live_requested = pyqtSignal()

    def __init__(self, debounce_sec: float = 0.25) -> None:
        super().__init__()
        self._debounce_sec = debounce_sec
        self._last_fire: Dict[str, float] = {}
        self._lock = threading.Lock()

        self._active: bool = False
        self._permission_granted: bool = True
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._run_loop_ref: Optional[int] = None
        self._tap_ref: Optional[int] = None
        self._c_callback = None
        self._win_thread_id: Optional[int] = None
        self._pynput_listener = None

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def permission_granted(self) -> bool:
        return self._permission_granted

    def start(self) -> bool:
        """Start listening for global shortcuts. Never raises or crashes if permission is denied."""
        with self._lock:
            if self._active:
                return True
            self._stop_event.clear()

        if sys.platform == "darwin":
            return self._start_macos_quartz()
        if sys.platform == "win32":
            if self._start_windows_hotkeys():
                return True
        return self._start_pynput_fallback()

    def stop(self) -> None:
        """Cleanly stop the background hotkey listener."""
        self._stop_event.set()
        self._active = False

        if sys.platform == "darwin":
            self._stop_macos_quartz()
        elif sys.platform == "win32":
            self._stop_windows_hotkeys()

        if self._pynput_listener is not None:
            try:
                self._pynput_listener.stop()
            except Exception:
                pass
            self._pynput_listener = None

        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None

    def dispatch_action(self, action: str, now: Optional[float] = None) -> bool:
        """Thread-safely emit the corresponding PyQt signal with per-action debounce."""
        ts = now if now is not None else time.monotonic()
        with self._lock:
            last = self._last_fire.get(action, -1e9)
            if (ts - last) < self._debounce_sec:
                return False
            self._last_fire[action] = ts

        if action == "toggle_arrows":
            self.toggle_arrows_requested.emit()
            return True
        if action == "redetect":
            self.redetect_requested.emit()
            return True
        if action == "new_game":
            self.new_game_requested.emit()
            return True
        if action == "toggle_live":
            self.toggle_live_requested.emit()
            return True
        return False

    def _start_macos_quartz(self) -> bool:
        self._permission_granted = has_accessibility_permission()
        if not self._permission_granted:
            self._active = False
            print(
                "[Hotkeys] macOS Accessibility permission missing — global shortcuts disabled (panel buttons active).",
                flush=True,
            )
            return False

        ready = threading.Event()
        started_ok = [False]

        def _worker() -> None:
            try:
                cg = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
                cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")

                callback_type = ctypes.CFUNCTYPE(
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_uint32,
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                )

                cg.CGEventTapCreate.argtypes = [
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint64,
                    callback_type,
                    ctypes.c_void_p,
                ]
                cg.CGEventTapCreate.restype = ctypes.c_void_p

                cg.CGEventTapEnable.argtypes = [ctypes.c_void_p, ctypes.c_bool]
                cg.CGEventTapEnable.restype = None

                cg.CGEventGetFlags.argtypes = [ctypes.c_void_p]
                cg.CGEventGetFlags.restype = ctypes.c_uint64

                cg.CGEventGetIntegerValueField.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
                cg.CGEventGetIntegerValueField.restype = ctypes.c_int64

                cf.CFMachPortCreateRunLoopSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long]
                cf.CFMachPortCreateRunLoopSource.restype = ctypes.c_void_p

                cf.CFRunLoopGetCurrent.argtypes = []
                cf.CFRunLoopGetCurrent.restype = ctypes.c_void_p

                cf.CFRunLoopAddSource.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
                cf.CFRunLoopAddSource.restype = None

                cf.CFRunLoopRun.argtypes = []
                cf.CFRunLoopRun.restype = None

                cf.CFRelease.argtypes = [ctypes.c_void_p]
                cf.CFRelease.restype = None

                common_modes = ctypes.c_void_p.in_dll(cf, "kCFRunLoopCommonModes")

                def _on_event(_proxy, ev_type, event_ref, _user_info):
                    if ev_type in (CG_EVENT_TAP_DISABLED_BY_TIMEOUT, CG_EVENT_TAP_DISABLED_BY_USER_INPUT):
                        if self._tap_ref:
                            cg.CGEventTapEnable(self._tap_ref, True)
                        return event_ref

                    if ev_type == CG_EVENT_KEY_DOWN and event_ref:
                        keycode = int(cg.CGEventGetIntegerValueField(event_ref, CG_KEYBOARD_EVENT_KEYCODE_FIELD))
                        autorepeat = bool(
                            cg.CGEventGetIntegerValueField(event_ref, CG_KEYBOARD_EVENT_AUTOREPEAT_FIELD)
                        )
                        flags = int(cg.CGEventGetFlags(event_ref))
                        action = match_macos_hotkey(keycode, flags, is_autorepeat=autorepeat)
                        if action is not None:
                            self.dispatch_action(action)
                    return event_ref

                self._c_callback = callback_type(_on_event)
                mask = 1 << CG_EVENT_KEY_DOWN
                tap = cg.CGEventTapCreate(
                    CG_HID_EVENT_TAP,
                    CG_HEAD_INSERT_EVENT_TAP,
                    CG_EVENT_TAP_OPTION_LISTEN_ONLY,
                    mask,
                    self._c_callback,
                    None,
                )
                if not tap:
                    self._permission_granted = False
                    self._active = False
                    ready.set()
                    return

                source = cf.CFMachPortCreateRunLoopSource(None, tap, 0)
                if not source:
                    cf.CFRelease(tap)
                    self._active = False
                    ready.set()
                    return

                run_loop = cf.CFRunLoopGetCurrent()
                self._tap_ref = tap
                self._run_loop_ref = run_loop

                cf.CFRunLoopAddSource(run_loop, source, common_modes)
                cg.CGEventTapEnable(tap, True)
                started_ok[0] = True
                self._active = True
                ready.set()

                if not self._stop_event.is_set():
                    cf.CFRunLoopRun()

                cf.CFRelease(source)
                cf.CFRelease(tap)
            except Exception:
                self._active = False
                ready.set()
            finally:
                self._run_loop_ref = None
                self._tap_ref = None
                self._active = False

        self._thread = threading.Thread(target=_worker, name="global-hotkeys", daemon=True)
        self._thread.start()
        ready.wait(timeout=1.5)
        return started_ok[0]

    def _stop_macos_quartz(self) -> None:
        run_loop = self._run_loop_ref
        if not run_loop:
            return
        try:
            cf = ctypes.cdll.LoadLibrary("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
            cf.CFRunLoopStop.argtypes = [ctypes.c_void_p]
            cf.CFRunLoopStop.restype = None
            cf.CFRunLoopStop(run_loop)
        except Exception:
            pass

    def _start_windows_hotkeys(self) -> bool:
        """Zero-dependency native Win32 RegisterHotKey listener for Ctrl+Shift+H/R/N/P."""
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            return False

        ready = threading.Event()
        started_ok = [False]

        def _worker() -> None:
            registered: list[int] = []
            try:
                from ctypes import wintypes

                user32 = windll.user32
                kernel32 = windll.kernel32
                self._win_thread_id = int(kernel32.GetCurrentThreadId())

                mods = WIN_MOD_CONTROL | WIN_MOD_SHIFT | WIN_MOD_NOREPEAT
                for hk_id, (vk, _action) in WIN_HOTKEY_SPECS.items():
                    if user32.RegisterHotKey(None, hk_id, mods, vk):
                        registered.append(hk_id)

                if not registered:
                    self._active = False
                    ready.set()
                    return

                started_ok[0] = True
                self._active = True
                ready.set()

                msg = wintypes.MSG()
                while not self._stop_event.is_set():
                    ret = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                    if ret <= 0:
                        break
                    if msg.message == WIN_WM_HOTKEY:
                        spec = WIN_HOTKEY_SPECS.get(int(msg.wParam))
                        if spec is not None:
                            self.dispatch_action(spec[1])
            except Exception:
                self._active = False
                ready.set()
            finally:
                try:
                    user32 = windll.user32
                    for hk_id in registered:
                        user32.UnregisterHotKey(None, hk_id)
                except Exception:
                    pass
                self._win_thread_id = None
                self._active = False

        self._thread = threading.Thread(target=_worker, name="global-hotkeys-win", daemon=True)
        self._thread.start()
        ready.wait(timeout=1.5)
        return started_ok[0]

    def _stop_windows_hotkeys(self) -> None:
        tid = self._win_thread_id
        if not tid:
            return
        try:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                windll.user32.PostThreadMessageW(tid, WIN_WM_QUIT, 0, 0)
        except Exception:
            pass

    def _start_pynput_fallback(self) -> bool:
        try:
            from pynput import keyboard  # type: ignore
        except Exception:
            self._active = False
            return False

        try:
            hotkeys = {
                "<ctrl>+<shift>+h": lambda: self.dispatch_action("toggle_arrows"),
                "<ctrl>+<shift>+r": lambda: self.dispatch_action("redetect"),
                "<ctrl>+<shift>+n": lambda: self.dispatch_action("new_game"),
                "<ctrl>+<shift>+p": lambda: self.dispatch_action("toggle_live"),
            }
            listener = keyboard.GlobalHotKeys(hotkeys)
            listener.daemon = True
            listener.start()
            self._pynput_listener = listener
            self._active = True
            return True
        except Exception:
            self._active = False
            return False
