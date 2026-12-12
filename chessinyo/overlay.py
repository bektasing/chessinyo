"""Transparent, click-through PyQt6 arrow overlay with macOS & Windows capture exclusion."""

from __future__ import annotations

import ctypes
import math
import sys
import threading
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from PyQt6.QtCore import QPointF, QRect, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QApplication, QWidget

from .board_detector import BoardRegion, PerspectiveType, square_to_screen
from .engine import MoveSuggestion


NS_WINDOW_SHARING_NONE = 0
NS_STATUS_WINDOW_LEVEL = 25          # Floats reliably above Chrome & full-screen browser windows
NS_CONTROL_PANEL_LEVEL = 26          # Always above ArrowOverlay
# CanJoinAllSpaces (1<<0) | Stationary (1<<4) | FullScreenAuxiliary (1<<8)
NS_COLLECTION_BEHAVIOR_OVERLAY = (1 << 0) | (1 << 4) | (1 << 8)

# Windows SetWindowDisplayAffinity constant (Windows 10 2004+): exclude window from screen capture
WDA_EXCLUDEFROMCAPTURE = 0x00000011


def _get_macos_ns_window(widget: QWidget) -> Optional[Tuple[ctypes.CDLL, int]]:
    """Return (libobjc, NSWindow*) for a macOS Cocoa QWidget, or None on other platforms/offscreen."""
    if sys.platform != "darwin":
        return None
    app = QApplication.instance()
    if app is None or app.platformName().lower() != "cocoa":
        return None
    try:
        ns_view_ptr = int(widget.winId())
        if ns_view_ptr == 0:
            return None
        objc = ctypes.cdll.LoadLibrary("/usr/lib/libobjc.A.dylib")
        objc.sel_registerName.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p
        msg_ptr = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        ns_window = msg_ptr(ns_view_ptr, objc.sel_registerName(b"window"))
        if not ns_window:
            return None
        return (objc, int(ns_window))
    except Exception:
        return None


def configure_macos_floating_window(
    widget: QWidget,
    level: int = NS_STATUS_WINDOW_LEVEL,
    exclude_capture: bool = False,
    click_through: bool = False,
    order_front: bool = True,
) -> bool:
    """Configure a macOS Cocoa NSWindow to float reliably over browsers (including full-screen Spaces)."""
    handle = _get_macos_ns_window(widget)
    if handle is None:
        return False
    objc, ns_window = handle

    try:
        msg_set_long = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_long)(("objc_msgSend", objc))
        msg_set_ulong = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong)(("objc_msgSend", objc))
        msg_get_ulong = ctypes.CFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        msg_set_bool = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_bool)(("objc_msgSend", objc))
        msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))

        msg_set_long(ns_window, objc.sel_registerName(b"setLevel:"), int(level))
        msg_set_ulong(
            ns_window,
            objc.sel_registerName(b"setCollectionBehavior:"),
            NS_COLLECTION_BEHAVIOR_OVERLAY,
        )
        msg_set_bool(ns_window, objc.sel_registerName(b"setHidesOnDeactivate:"), False)

        if click_through:
            msg_set_bool(ns_window, objc.sel_registerName(b"setIgnoresMouseEvents:"), True)
            msg_set_bool(ns_window, objc.sel_registerName(b"setOpaque:"), False)

        excluded = False
        if exclude_capture:
            msg_set_ulong(ns_window, objc.sel_registerName(b"setSharingType:"), NS_WINDOW_SHARING_NONE)
            sharing_type = msg_get_ulong(ns_window, objc.sel_registerName(b"sharingType"))
            excluded = int(sharing_type) == NS_WINDOW_SHARING_NONE

        if order_front:
            msg_void(ns_window, objc.sel_registerName(b"orderFrontRegardless"))

        return excluded
    except Exception:
        return False


def exclude_window_from_screen_capture_windows(
    widget: QWidget,
    user32: Optional[object] = None,
) -> bool:
    """Hide a Windows QWidget from screen capture via SetWindowDisplayAffinity(WDA_EXCLUDEFROMCAPTURE)."""
    if user32 is None and sys.platform != "win32":
        return False
    try:
        hwnd = int(widget.winId())
        if hwnd == 0:
            return False
        if user32 is not None:
            api = user32
        else:
            windll = getattr(ctypes, "windll", None)
            if windll is None:
                return False
            api = windll.user32
            api.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
            api.SetWindowDisplayAffinity.restype = ctypes.c_int
        return bool(api.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE))
    except Exception:
        return False


def exclude_window_from_screen_capture(widget: QWidget) -> bool:
    """Hide an overlay QWidget from OS screen capture (macOS NSWindowSharingNone / Windows WDA_EXCLUDEFROMCAPTURE)."""
    if sys.platform == "darwin":
        return configure_macos_floating_window(
            widget,
            level=NS_STATUS_WINDOW_LEVEL,
            exclude_capture=True,
            click_through=True,
            order_front=True,
        )
    if sys.platform == "win32":
        return exclude_window_from_screen_capture_windows(widget)
    return False


@dataclass(frozen=True)
class ArrowSpec:
    """Single arrow to render in global logical screen coordinates."""

    rank: int  # 1 = best, 2 = 2nd, 3 = 3rd
    start_x: float
    start_y: float
    end_x: float
    end_y: float
    square_size: float
    uci: str = ""
    kind: str = "normal"  # "normal" | "mate" | "brilliant" | "gambit" | "gambit_book"
    is_gambit_book: bool = False


# Semi-transparent fill and subtle outline colors (NO text / eval elements on overlay).
RANK_FILL_COLORS: Dict[int, QColor] = {
    1: QColor(34, 197, 94, 195),   # 1st best: Green
    2: QColor(250, 204, 21, 182),  # 2nd best: Yellow
    3: QColor(239, 68, 68, 172),   # 3rd best: Red
}

RANK_OUTLINE_COLORS: Dict[int, QColor] = {
    1: QColor(15, 90, 42, 170),
    2: QColor(130, 96, 8, 170),
    3: QColor(127, 29, 29, 165),
}

SPECIAL_KIND_STYLES: Dict[str, Tuple[QColor, QColor, float, float]] = {
    "mate": (
        QColor(168, 85, 247, 218),   # #a855f7 Vibrant Purple (solo thicker arrow)
        QColor(250, 204, 21, 230),   # Gold accent rim
        0.225,
        0.50,
    ),
    "brilliant": (
        QColor(27, 172, 166, 215),   # #1baca6 Bright Turquoise
        QColor(13, 95, 92, 205),
        0.205,
        0.47,
    ),
    "gambit": (
        QColor(249, 115, 22, 212),   # #f97316 Vibrant Orange
        QColor(154, 52, 18, 195),
        0.195,
        0.45,
    ),
    "gambit_book": (
        QColor(245, 158, 11, 224),   # #F59E0B Golden Amber (locked gambit book)
        QColor(146, 64, 14, 215),
        0.205,
        0.47,
    ),
}

RANK_SHAFT_FACTORS: Dict[int, float] = {
    1: 0.185,
    2: 0.155,
    3: 0.130,
}

RANK_HEAD_WIDTH_FACTORS: Dict[int, float] = {
    1: 0.44,
    2: 0.40,
    3: 0.36,
}


def suggestions_to_arrows(
    suggestions: Sequence[MoveSuggestion],
    board_region: BoardRegion,
    perspective: PerspectiveType = "w",
) -> List[ArrowSpec]:
    """Project ranked Stockfish move suggestions onto global logical screen coordinates."""
    arrows: List[ArrowSpec] = []
    sq_size = board_region.square_size
    for suggestion in suggestions[:3]:
        sx, sy = square_to_screen(suggestion.from_square, board_region, perspective=perspective)
        ex, ey = square_to_screen(suggestion.to_square, board_region, perspective=perspective)
        arrow_kind = "gambit_book" if suggestion.is_gambit_book else suggestion.kind
        arrows.append(
            ArrowSpec(
                rank=suggestion.rank,
                start_x=sx,
                start_y=sy,
                end_x=ex,
                end_y=ey,
                square_size=sq_size,
                uci=suggestion.uci,
                kind=arrow_kind,
                is_gambit_book=bool(suggestion.is_gambit_book or arrow_kind == "gambit_book"),
            )
        )
    return arrows


class ArrowOverlay(QWidget):
    """Frameless, always-on-top, click-through transparent window that draws only chess arrows."""

    arrows_updated = pyqtSignal(object)    # list[ArrowSpec]
    clear_requested = pyqtSignal()
    visibility_updated = pyqtSignal(bool)
    screen_rect_updated = pyqtSignal(int, int, int, int)
    quit_requested = pyqtSignal()

    def __init__(self, initial_geometry: Optional[Tuple[int, int, int, int]] = None) -> None:
        super().__init__(None)
        self._arrows: List[ArrowSpec] = []
        self._arrows_visible: bool = True
        self._arrows_lock = threading.Lock()
        self._excluded_from_capture: bool = False
        self._last_logged_signature: Tuple[str, ...] = ()

        self._configure_window()
        if initial_geometry is not None:
            self.setGeometry(*initial_geometry)
        else:
            self._cover_primary_screen()

        self.arrows_updated.connect(self._on_arrows_updated)
        self.clear_requested.connect(self._on_clear_requested)
        self.visibility_updated.connect(self._on_visibility_updated)
        self.screen_rect_updated.connect(self._on_screen_rect_updated)
        self.quit_requested.connect(self._on_quit_requested)

    @property
    def is_excluded_from_capture(self) -> bool:
        """True when OS capture exclusion (NSWindowSharingNone / WDA_EXCLUDEFROMCAPTURE) is active."""
        return self._excluded_from_capture

    def ensure_capture_exclusion(self) -> bool:
        """Apply platform capture exclusion so mss does not see overlay arrows."""
        self._excluded_from_capture = exclude_window_from_screen_capture(self)
        return self._excluded_from_capture

    def get_visible_arrows(self) -> List[ArrowSpec]:
        """Thread-safe snapshot of currently visible arrows."""
        with self._arrows_lock:
            return list(self._arrows) if self._arrows_visible else []

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.ensure_capture_exclusion()

    def _configure_window(self) -> None:
        """Apply click-through, frameless, always-on-top transparent flags."""
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    def _cover_primary_screen(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def cover_board_monitor(self, region: BoardRegion) -> None:
        """Thread-safely resize and position the overlay to cover the monitor hosting `region`."""
        self.screen_rect_updated.emit(
            region.monitor_left,
            region.monitor_top,
            region.monitor_width,
            region.monitor_height,
        )

    def set_arrows(self, arrows: Sequence[ArrowSpec]) -> None:
        """Thread-safe method to update the displayed arrows."""
        self.arrows_updated.emit(list(arrows))

    def clear_arrows(self) -> None:
        """Thread-safe method to remove all arrows from the overlay."""
        self.clear_requested.emit()

    def set_arrows_visible(self, visible: bool) -> None:
        """Thread-safe method to show or hide arrows without clearing cached analysis."""
        self.visibility_updated.emit(bool(visible))

    def request_quit(self) -> None:
        """Thread-safe method to terminate the Qt event loop cleanly."""
        self.quit_requested.emit()

    def _order_front_macos(self) -> None:
        """Keep the transparent overlay ordered above browsers without stealing focus."""
        handle = _get_macos_ns_window(self)
        if handle is None:
            return
        objc, ns_window = handle
        try:
            msg_void = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
            msg_void(ns_window, objc.sel_registerName(b"orderFrontRegardless"))
        except Exception:
            pass

    @pyqtSlot(object)
    def _on_arrows_updated(self, arrows: List[ArrowSpec]) -> None:
        with self._arrows_lock:
            self._arrows = list(arrows)
            visible = self._arrows_visible

        kind_badges = {
            "mate": "[MATE]",
            "brilliant": "[!!]",
            "gambit": "[GAMBIT]",
            "gambit_book": "[BOOK]",
        }
        sig = tuple(f"{a.uci or f'r{a.rank}'}{kind_badges.get(a.kind, '')}" for a in self._arrows)
        if visible and self._arrows:
            if not self.isVisible():
                self.show()
            self._order_front_macos()
            self.repaint()
            if sig != self._last_logged_signature:
                self._last_logged_signature = sig
                print(f"[Overlay] Drawn {len(self._arrows)} arrow(s): {', '.join(sig)}", flush=True)
        else:
            self.update()

    @pyqtSlot()
    def _on_clear_requested(self) -> None:
        with self._arrows_lock:
            had_arrows = bool(self._arrows)
            self._arrows = []
        if had_arrows:
            self._last_logged_signature = ()
            self.repaint()

    @pyqtSlot(bool)
    def _on_visibility_updated(self, visible: bool) -> None:
        with self._arrows_lock:
            changed = self._arrows_visible != visible
            self._arrows_visible = visible
            has_arrows = bool(self._arrows)
        if changed:
            if visible and has_arrows:
                self._order_front_macos()
            self.repaint()

    @pyqtSlot(int, int, int, int)
    def _on_screen_rect_updated(self, x: int, y: int, width: int, height: int) -> None:
        target = QRect(x, y, width, height)
        if self.geometry() != target:
            self.setGeometry(target)
        if not self.isVisible():
            self.show()
        self.ensure_capture_exclusion()
        self.repaint()

    @pyqtSlot()
    def _on_quit_requested(self) -> None:
        self.hide()
        app = QApplication.instance()
        if app is not None:
            app.quit()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
        painter.fillRect(self.rect(), Qt.GlobalColor.transparent)

        with self._arrows_lock:
            visible = self._arrows_visible
            arrows = list(self._arrows)

        if not visible or not arrows:
            painter.end()
            return

        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        origin_x = float(self.geometry().x())
        origin_y = float(self.geometry().y())

        ordered = sorted(arrows, key=lambda a: a.rank, reverse=True)
        for arrow in ordered:
            self._draw_arrow(painter, arrow, origin_x, origin_y)

        painter.end()

    @staticmethod
    def _draw_arrow(
        painter: QPainter,
        arrow: ArrowSpec,
        origin_x: float,
        origin_y: float,
    ) -> None:
        sx = arrow.start_x - origin_x
        sy = arrow.start_y - origin_y
        ex = arrow.end_x - origin_x
        ey = arrow.end_y - origin_y

        dx = ex - sx
        dy = ey - sy
        length = math.hypot(dx, dy)
        if length < 4.0:
            return

        sq = max(20.0, arrow.square_size)
        special = SPECIAL_KIND_STYLES.get(arrow.kind)
        if special is not None:
            fill_color, outline_color, shaft_factor, head_w_factor = special
        else:
            fill_color = RANK_FILL_COLORS.get(arrow.rank, RANK_FILL_COLORS[3])
            outline_color = RANK_OUTLINE_COLORS.get(arrow.rank, RANK_OUTLINE_COLORS[3])
            shaft_factor = RANK_SHAFT_FACTORS.get(arrow.rank, 0.14)
            head_w_factor = RANK_HEAD_WIDTH_FACTORS.get(arrow.rank, 0.38)

        shaft_w = max(5.0, sq * shaft_factor)
        half_s = shaft_w * 0.5
        head_w = max(shaft_w * 2.1, sq * head_w_factor)
        half_h = head_w * 0.5
        head_len = min(sq * (0.46 if arrow.kind == "mate" else 0.42), length * 0.48)
        neck_x = max(0.0, length - head_len)

        path = QPainterPath()
        path.moveTo(QPointF(0.0, -half_s))
        path.lineTo(QPointF(neck_x, -half_s))
        path.lineTo(QPointF(neck_x, -half_h))
        path.lineTo(QPointF(length, 0.0))
        path.lineTo(QPointF(neck_x, half_h))
        path.lineTo(QPointF(neck_x, half_s))
        path.lineTo(QPointF(0.0, half_s))
        path.arcTo(-half_s, -half_s, shaft_w, shaft_w, 270.0, -180.0)
        path.closeSubpath()

        painter.save()
        painter.translate(sx, sy)
        painter.rotate(math.degrees(math.atan2(dy, dx)))

        outline_width = max(1.8, sq * 0.03) if arrow.kind == "mate" else max(1.2, sq * 0.02)
        pen = QPen(outline_color, outline_width)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(fill_color)
        painter.drawPath(path)

        painter.restore()
