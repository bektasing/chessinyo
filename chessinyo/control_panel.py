"""Ultra-compact matte-dark Mini Bar + expandable Settings Drawer and calibration overlay."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from .gambit_book import get_gambit_statuses, list_gambits
from .i18n import DEFAULT_LANGUAGE, normalize_language, shortcut_prefix, tr
from .overlay import NS_CONTROL_PANEL_LEVEL, configure_macos_floating_window


PANEL_STYLE = """
QFrame#panelCard {
    background-color: rgba(18, 19, 22, 246);
    border: 1px solid rgba(255, 255, 255, 24);
    border-radius: 12px;
}
QFrame#drawerDivider {
    background-color: rgba(255, 255, 255, 16);
    border: none;
    max-height: 1px;
    min-height: 1px;
}
QLabel#statusLabel {
    color: #d4d4d8;
    font-size: 11px;
    font-weight: 500;
}
QLabel#permNote {
    color: #71717a;
    font-size: 10px;
    padding: 2px 2px 0px 2px;
}
QFrame#segmentTrack {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 15);
    border-radius: 8px;
}
QFrame#humanModeRowOn {
    background-color: rgba(34, 197, 94, 14);
    border: 1px solid rgba(34, 197, 94, 72);
    border-radius: 8px;
}
QLabel#settingTitle {
    color: #e4e4e7;
    font-size: 11px;
    font-weight: 600;
}
QLabel#settingDesc {
    color: #71717a;
    font-size: 9px;
    font-weight: 400;
}
QPushButton#humanPillOn {
    background-color: rgba(34, 197, 94, 30);
    border: 1px solid rgba(34, 197, 94, 90);
    color: #86efac;
    border-radius: 7px;
    padding: 3px 6px;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#humanPillOn:hover {
    background-color: rgba(34, 197, 94, 46);
}
QPushButton#humanPillOff {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 14);
    color: #71717a;
    border-radius: 7px;
    padding: 3px 6px;
    font-size: 10px;
    font-weight: 500;
}
QPushButton#humanPillOff:hover {
    background-color: #20232a;
    color: #a1a1aa;
}
QPushButton#pillOn {
    background-color: rgba(34, 197, 94, 30);
    border: 1px solid rgba(34, 197, 94, 90);
    color: #86efac;
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#pillOn:hover {
    background-color: rgba(34, 197, 94, 46);
}
QPushButton#pillNeutralOn {
    background-color: #252830;
    border: 1px solid rgba(255, 255, 255, 28);
    color: #f4f4f5;
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#pillNeutralOn:hover {
    background-color: #2d313b;
}
QPushButton#pillOff {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 14);
    color: #71717a;
    border-radius: 7px;
    padding: 4px 9px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#pillOff:hover {
    background-color: #20232a;
    color: #a1a1aa;
}
QPushButton#iconBtn {
    background-color: transparent;
    border: 1px solid transparent;
    color: #a1a1aa;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 500;
    padding: 0px;
}
QPushButton#iconBtn:hover {
    background-color: rgba(255, 255, 255, 12);
    color: #f4f4f5;
}
QPushButton#iconBtnActive {
    background-color: #252830;
    border: 1px solid rgba(255, 255, 255, 26);
    color: #f4f4f5;
    border-radius: 7px;
    font-size: 13px;
    font-weight: 600;
    padding: 0px;
}
QPushButton#closeBtn {
    background-color: transparent;
    border: none;
    color: #71717a;
    font-size: 15px;
    font-weight: 600;
    padding: 0px;
    border-radius: 6px;
}
QPushButton#closeBtn:hover {
    background-color: rgba(239, 68, 68, 42);
    color: #fca5a5;
}
QPushButton#segBtn {
    background-color: transparent;
    border: none;
    color: #8b8f99;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#segBtn:hover {
    color: #d4d4d8;
    background-color: rgba(255, 255, 255, 10);
}
QPushButton#segActive {
    background-color: #2a2e37;
    border: 1px solid rgba(255, 255, 255, 22);
    color: #f4f4f5;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#segAggressiveActive {
    background-color: rgba(249, 115, 22, 42);
    border: 1px solid rgba(249, 115, 22, 110);
    color: #fdba74;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#secondaryBtn {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 16);
    color: #d4d4d8;
    border-radius: 7px;
    padding: 6px 6px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#secondaryBtn:hover {
    background-color: #23262e;
    border-color: rgba(255, 255, 255, 28);
    color: #f4f4f5;
}
QPushButton#secondaryBtn:pressed {
    background-color: #15171c;
}
QPushButton#secondaryBtn:disabled {
    color: #52525b;
    background-color: #14161a;
}
QFrame#miniGambitBarBook {
    background-color: rgba(245, 158, 11, 22);
    border-top: 1px solid rgba(245, 158, 11, 70);
    border-bottom-left-radius: 12px;
    border-bottom-right-radius: 12px;
}
QFrame#miniGambitBarOut {
    background-color: rgba(249, 115, 22, 22);
    border-top: 1px solid rgba(249, 115, 22, 75);
    border-bottom-left-radius: 12px;
    border-bottom-right-radius: 12px;
}
QFrame#gambitStatusNone {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 14);
    border-radius: 8px;
}
QFrame#gambitStatusBook {
    background-color: rgba(245, 158, 11, 24);
    border: 1px solid rgba(245, 158, 11, 105);
    border-radius: 8px;
}
QFrame#gambitStatusOut {
    background-color: rgba(249, 115, 22, 24);
    border: 1px solid rgba(249, 115, 22, 105);
    border-radius: 8px;
}
QLabel#gambitGroupHeader {
    color: #71717a;
    font-size: 10px;
    font-weight: 700;
    padding: 3px 2px 1px 2px;
}
QPushButton#gambitClearBtn {
    background-color: rgba(255, 255, 255, 12);
    border: 1px solid rgba(255, 255, 255, 24);
    color: #e4e4e7;
    border-radius: 5px;
    padding: 2px 7px;
    font-size: 10px;
    font-weight: 600;
}
QPushButton#gambitClearBtn:hover {
    background-color: rgba(255, 255, 255, 24);
    color: #ffffff;
}
QPushButton#gambitBtnLit {
    background-color: #1d2027;
    border: 1px solid rgba(255, 255, 255, 24);
    color: #f4f4f5;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 500;
    text-align: left;
}
QPushButton#gambitBtnLit:hover {
    background-color: #262a34;
    border-color: rgba(245, 158, 11, 130);
    color: #ffffff;
}
QPushButton#gambitBtnDimmed {
    background-color: #14151a;
    border: 1px solid rgba(255, 255, 255, 8);
    color: #52525b;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 400;
    text-align: left;
}
QPushButton#gambitBtnLocked {
    background-color: rgba(245, 158, 11, 36);
    border: 1px solid rgba(245, 158, 11, 185);
    color: #fde68a;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    text-align: left;
}
QPushButton#gambitBtnLocked:hover {
    background-color: rgba(245, 158, 11, 52);
}
QPushButton#gambitBtnLockedOut {
    background-color: rgba(249, 115, 22, 30);
    border: 1px solid rgba(249, 115, 22, 155);
    color: #fdba74;
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 11px;
    font-weight: 600;
    text-align: left;
}
QPushButton#gambitBtnLockedOut:hover {
    background-color: rgba(249, 115, 22, 46);
}
"""


_WIN_NOTE_RE = re.compile(
    r"^Win\s+(\d+)%(?:\s*\(([^)]+?)\s+games?\))?$",
    re.IGNORECASE,
)


def _format_localized_gambit_note(note: str, lang: str) -> Tuple[str, str]:
    """Return ``(short_note, full_note)`` localized for EN/TR without hardcoded English."""
    text = (note or "").strip()
    if not text:
        return ("", "")

    lower = text.lower()
    if lower == "main line":
        return ("", tr("gambit_note_main_line", lang))
    if lower == "gambit sideline":
        return ("", tr("gambit_note_sideline", lang))

    match = _WIN_NOTE_RE.match(text)
    if match:
        pct = match.group(1)
        games = match.group(2)
        short = tr("gambit_note_win_short", lang, pct=pct)
        full = tr("gambit_note_win_full", lang, pct=pct, games=games) if games else short
        return (short, full)

    return (text, text)


def _elide_single_line(label: QLabel, text: str, max_width: int) -> str:
    """Elide single-line label text cleanly with an ellipsis so it never overflows."""
    if max_width <= 20:
        return text
    fm = QFontMetrics(label.font())
    return fm.elidedText(text, Qt.TextElideMode.ElideRight, max_width)


class BoardCalibrationOverlay(QWidget):
    """Temporary dimmed full-desktop overlay for drag-to-select or two-corner click calibration."""

    region_selected = pyqtSignal(float, float, float, float)  # logical global x, y, width, height
    cancelled = pyqtSignal()

    MIN_BOARD_SIZE = 64.0
    DRAG_THRESHOLD = 14.0

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(None)
        self._lang: str = normalize_language(language)
        self._anchor_global: Optional[QPointF] = None
        self._current_global: Optional[QPointF] = None
        self._dragging: bool = False
        self._click_mode: bool = False

        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._cover_virtual_desktop()

    def set_language(self, language: str) -> None:
        self._lang = normalize_language(language)
        if self.isVisible():
            self.update()

    def _cover_virtual_desktop(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        primary = app.primaryScreen()
        if primary is not None:
            self.setGeometry(primary.virtualGeometry())

    def start_calibration(self) -> None:
        """Reset state, cover the desktop, and take focus for mouse/ESC events."""
        self._anchor_global = None
        self._current_global = None
        self._dragging = False
        self._click_mode = False
        self._cover_virtual_desktop()
        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.FocusReason.ActiveWindowFocusReason)
        self.update()

    def _cancel(self) -> None:
        self._anchor_global = None
        self._current_global = None
        self._dragging = False
        self._click_mode = False
        self.hide()
        self.cancelled.emit()

    def _finalize(self, p1: QPointF, p2: QPointF) -> None:
        x = min(p1.x(), p2.x())
        y = min(p1.y(), p2.y())
        w = abs(p2.x() - p1.x())
        h = abs(p2.y() - p1.y())
        if w < self.MIN_BOARD_SIZE or h < self.MIN_BOARD_SIZE:
            self._anchor_global = None
            self._current_global = None
            self._dragging = False
            self._click_mode = False
            self.update()
            return

        self._dragging = False
        self._click_mode = False
        self.hide()
        self.region_selected.emit(float(x), float(y), float(w), float(h))

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.RightButton:
            self._cancel()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return

        gpos = event.globalPosition()
        if self._click_mode and self._anchor_global is not None:
            self._finalize(self._anchor_global, gpos)
            return

        self._anchor_global = gpos
        self._current_global = gpos
        self._dragging = True
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._dragging or self._click_mode:
            self._current_global = event.globalPosition()
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._dragging:
            return
        self._dragging = False
        gpos = event.globalPosition()
        self._current_global = gpos

        if self._anchor_global is None:
            return

        dist = math.hypot(gpos.x() - self._anchor_global.x(), gpos.y() - self._anchor_global.y())
        if dist >= self.DRAG_THRESHOLD:
            self._finalize(self._anchor_global, gpos)
        else:
            self._click_mode = True
            self.update()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self._cancel()
            return
        super().keyPressEvent(event)

    def _current_local_rect(self) -> Optional[QRectF]:
        if self._anchor_global is None or self._current_global is None:
            return None
        origin = QPointF(float(self.geometry().x()), float(self.geometry().y()))
        p1 = self._anchor_global - origin
        p2 = self._current_global - origin
        return QRectF(p1, p2).normalized()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        full_rect = QRectF(self.rect())
        sel_rect = self._current_local_rect()

        dim_path = QPainterPath()
        dim_path.addRect(full_rect)
        if sel_rect is not None and sel_rect.width() >= 4.0 and sel_rect.height() >= 4.0:
            hole = QPainterPath()
            hole.addRect(sel_rect)
            dim_path = dim_path.subtracted(hole)
        painter.fillPath(dim_path, QColor(10, 12, 16, 135))

        if sel_rect is not None and sel_rect.width() >= 4.0 and sel_rect.height() >= 4.0:
            grid_pen = QPen(QColor(34, 197, 94, 130), 1.0)
            painter.setPen(grid_pen)
            cw = sel_rect.width() / 8.0
            ch = sel_rect.height() / 8.0
            for k in range(1, 8):
                vx = sel_rect.left() + k * cw
                hy = sel_rect.top() + k * ch
                painter.drawLine(QPointF(vx, sel_rect.top()), QPointF(vx, sel_rect.bottom()))
                painter.drawLine(QPointF(sel_rect.left(), hy), QPointF(sel_rect.right(), hy))

            border_pen = QPen(QColor(34, 197, 94, 240), 2.0)
            painter.setPen(border_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(sel_rect)

            size_text = f"{int(round(sel_rect.width()))} × {int(round(sel_rect.height()))}"
            font = QFont()
            font.setPointSize(11)
            font.setBold(True)
            painter.setFont(font)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(size_text) + 14
            th = fm.height() + 8
            bx = sel_rect.left()
            by = sel_rect.top() - th - 6 if sel_rect.top() > th + 12 else sel_rect.bottom() + 6
            badge = QRectF(bx, by, tw, th)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(20, 22, 27, 225))
            painter.drawRoundedRect(badge, 6.0, 6.0)
            painter.setPen(QColor(134, 239, 172))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, size_text)

        elif self._anchor_global is not None:
            origin = QPointF(float(self.geometry().x()), float(self.geometry().y()))
            pt = self._anchor_global - origin
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2.0))
            painter.setBrush(QColor(34, 197, 94, 240))
            painter.drawEllipse(pt, 5.5, 5.5)

        app = QApplication.instance()
        primary_rect = app.primaryScreen().geometry() if app and app.primaryScreen() else self.geometry()
        local_center_x = (primary_rect.x() - self.geometry().x()) + primary_rect.width() * 0.5
        local_top_y = (primary_rect.y() - self.geometry().y()) + 34.0

        hint = tr("cal_hint_second" if self._click_mode else "cal_hint_initial", self._lang)
        hint_font = QFont()
        hint_font.setPointSize(12)
        hint_font.setWeight(QFont.Weight.DemiBold)
        painter.setFont(hint_font)
        fm = painter.fontMetrics()
        pw = fm.horizontalAdvance(hint) + 32
        ph = fm.height() + 18
        pill = QRectF(local_center_x - pw * 0.5, local_top_y, pw, ph)

        painter.setPen(QPen(QColor(55, 65, 81, 220), 1.0))
        painter.setBrush(QColor(17, 20, 26, 235))
        painter.drawRoundedRect(pill, 10.0, 10.0)
        painter.setPen(QColor(243, 244, 246))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, hint)

        painter.end()


class ControlPanel(QWidget):
    """Ultra-compact single-row Mini Bar (~42px) with an expandable Settings Drawer and instant EN/TR."""

    auto_detect_requested = pyqtSignal()
    manual_select_requested = pyqtSignal()
    perspective_changed = pyqtSignal(str)        # 'w' or 'b'
    arrows_visibility_toggled = pyqtSignal(bool)
    live_watching_toggled = pyqtSignal(bool)     # True = Active, False = Paused
    play_style_changed = pyqtSignal(str)         # 'normal' | 'aggressive'
    speed_profile_changed = pyqtSignal(str)      # 'fast' | 'balanced' | 'deep'
    human_mode_toggled = pyqtSignal(bool)        # True = Natural/Human Mode ON
    language_changed = pyqtSignal(str)           # 'en' | 'tr'
    new_game_requested = pyqtSignal()
    gambit_lock_changed = pyqtSignal(object)     # Optional[str] (gambit_id or None)
    panel_closed = pyqtSignal()

    # Thread-safe UI update signals
    _sig_board_status = pyqtSignal(bool, str)
    _sig_game_info = pyqtSignal(bool, int, str, bool)
    _sig_status_key = pyqtSignal(str, object, bool)
    _sig_detecting = pyqtSignal(bool)
    _sig_permission = pyqtSignal(bool)
    _sig_accessibility = pyqtSignal(bool)
    _sig_perspective = pyqtSignal(str)
    _sig_arrows_visible = pyqtSignal(bool)
    _sig_live_watching = pyqtSignal(bool)
    _sig_play_style = pyqtSignal(str)
    _sig_speed_profile = pyqtSignal(str)
    _sig_human_mode = pyqtSignal(bool)
    _sig_language = pyqtSignal(str)
    _sig_gambit_statuses = pyqtSignal(object)
    _sig_locked_gambit = pyqtSignal(object, bool, str)

    PANEL_WIDTH = 342
    MINI_BAR_HEIGHT = 42
    MINI_GAMBIT_BAR_HEIGHT = 24

    def __init__(self, language: str = DEFAULT_LANGUAGE) -> None:
        super().__init__(None)
        self._lang: str = normalize_language(language)
        self._board_ready: bool = False
        self._perspective: str = "w"
        self._arrows_visible: bool = True
        self._live_watching: bool = True
        self._play_style: str = "normal"
        self._speed_profile: str = "balanced"
        self._human_mode: bool = False
        self._screen_perm_ok: bool = True
        self._ax_perm_ok: bool = True
        self._drawer_open: bool = False
        self._active_tab: str = "settings"  # "settings" | "gambits"
        self._detecting: bool = False

        # Gambit repertoire state
        self._gambits_catalog: List[Dict[str, Any]] = list_gambits()
        self._gambit_statuses: Dict[str, Dict[str, Any]] = {
            g["id"]: {**g, "available": True, "in_book": True}
            for g in self._gambits_catalog
        }
        self._locked_gambit_id: Optional[str] = None
        self._locked_in_book: bool = True
        self._locked_note: str = ""
        self._gambit_status_full_text: str = ""

        # Structured status state so instant EN/TR switching re-translates status seamlessly
        self._status_key: Optional[str] = "status_no_board"
        self._status_kwargs: Dict[str, object] = {}
        self._status_custom_msg: str = ""
        self._status_is_error: bool = False

        self._tab_buttons: Dict[str, QPushButton] = {}
        self._gambit_buttons: Dict[str, QPushButton] = {}
        self._style_buttons: Dict[str, QPushButton] = {}
        self._speed_buttons: Dict[str, QPushButton] = {}
        self._lang_buttons: Dict[str, QPushButton] = {}
        self._drag_offset: Optional[QPoint] = None
        self._closed_emitted: bool = False

        self._configure_window()
        self._build_ui()
        self._connect_internal_signals()
        self._apply_translations()
        self._refresh_gambit_widgets()
        self._sync_window_size()
        self._dock_top_right()

    @property
    def is_drawer_open(self) -> bool:
        return self._drawer_open

    @property
    def active_drawer_tab(self) -> str:
        return self._active_tab

    @property
    def locked_gambit_id(self) -> Optional[str]:
        return self._locked_gambit_id

    @property
    def gambit_status_text(self) -> str:
        return self._gambit_status_full_text or self._gambit_status_label.text()

    @property
    def language(self) -> str:
        return self._lang

    @property
    def human_mode(self) -> bool:
        return self._human_mode

    def is_gambit_available(self, gambit_id: str) -> bool:
        item = self._gambit_statuses.get(gambit_id)
        return bool(item.get("available", False)) if item is not None else False

    def _configure_window(self) -> None:
        flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
        )
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setFixedWidth(self.PANEL_WIDTH)
        self.setWindowTitle("Chessinyo")

    def _build_ui(self) -> None:
        self.setStyleSheet(PANEL_STYLE)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._card = QFrame(self)
        self._card.setObjectName("panelCard")
        outer.addWidget(self._card)

        card_layout = QVBoxLayout(self._card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # --- 1. Single-row Mini Bar (~42px total height incl. 2px card border) ---
        self._mini_bar = QWidget(self._card)
        self._mini_bar.setFixedHeight(self.MINI_BAR_HEIGHT - 2)
        bar_row = QHBoxLayout(self._mini_bar)
        bar_row.setContentsMargins(10, 5, 8, 5)
        bar_row.setSpacing(6)

        self._accent_dot = QLabel("●")
        self._accent_dot.setStyleSheet("color: #71717a; font-size: 9px;")
        self._accent_dot.setFixedWidth(10)
        bar_row.addWidget(self._accent_dot)

        self._status_label = QLabel("")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self._status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        bar_row.addWidget(self._status_label, stretch=1)

        self._live_btn = QPushButton()
        self._live_btn.setObjectName("pillOn")
        self._live_btn.setFixedHeight(26)
        self._live_btn.clicked.connect(self._on_toggle_live_watching)
        bar_row.addWidget(self._live_btn)

        self._vis_btn = QPushButton()
        self._vis_btn.setObjectName("pillNeutralOn")
        self._vis_btn.setFixedHeight(26)
        self._vis_btn.clicked.connect(self._on_toggle_visibility)
        bar_row.addWidget(self._vis_btn)

        self._settings_btn = QPushButton("⚙")
        self._settings_btn.setObjectName("iconBtn")
        self._settings_btn.setFixedSize(26, 26)
        self._settings_btn.clicked.connect(self.toggle_drawer)
        bar_row.addWidget(self._settings_btn)

        self._close_btn = QPushButton("×")
        self._close_btn.setObjectName("closeBtn")
        self._close_btn.setFixedSize(24, 24)
        self._close_btn.clicked.connect(self.close)
        bar_row.addWidget(self._close_btn)

        card_layout.addWidget(self._mini_bar)

        # --- 1b. Ultra-slim Mini Bar gambit status strip (visible ONLY when locked & drawer closed) ---
        self._mini_gambit_bar = QFrame(self._card)
        self._mini_gambit_bar.setObjectName("miniGambitBarBook")
        self._mini_gambit_bar.setFixedHeight(self.MINI_GAMBIT_BAR_HEIGHT)
        self._mini_gambit_bar.setVisible(False)
        mini_gambit_row = QHBoxLayout(self._mini_gambit_bar)
        mini_gambit_row.setContentsMargins(10, 0, 8, 0)
        mini_gambit_row.setSpacing(6)

        self._mini_gambit_label = QLabel("")
        self._mini_gambit_label.setMinimumWidth(0)
        self._mini_gambit_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._mini_gambit_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        mini_gambit_row.addWidget(self._mini_gambit_label, stretch=1)

        self._mini_gambit_clear = QPushButton("×")
        self._mini_gambit_clear.setObjectName("gambitClearBtn")
        self._mini_gambit_clear.setFixedHeight(17)
        self._mini_gambit_clear.clicked.connect(self._on_clear_gambit_clicked)
        mini_gambit_row.addWidget(self._mini_gambit_clear)

        card_layout.addWidget(self._mini_gambit_bar)

        # --- Subtle divider between Mini Bar and Drawer ---
        self._divider = QFrame(self._card)
        self._divider.setObjectName("drawerDivider")
        self._divider.setVisible(False)
        card_layout.addWidget(self._divider)

        # --- 2. Expandable Drawer with [Settings | Gambits] tabs (hidden by default) ---
        self._drawer = QWidget(self._card)
        self._drawer.setVisible(False)
        drawer_layout = QVBoxLayout(self._drawer)
        drawer_layout.setContentsMargins(10, 9, 10, 10)
        drawer_layout.setSpacing(7)

        # Drawer Tab Bar: Settings | Gambits
        tab_track = QFrame()
        tab_track.setObjectName("segmentTrack")
        tab_row = QHBoxLayout(tab_track)
        tab_row.setContentsMargins(3, 3, 3, 3)
        tab_row.setSpacing(3)
        for tab_key in ("settings", "gambits"):
            tbtn = QPushButton()
            tbtn.setObjectName("segActive" if tab_key == self._active_tab else "segBtn")
            tbtn.clicked.connect(lambda _checked=False, tk=tab_key: self.set_drawer_tab(tk))
            tab_row.addWidget(tbtn)
            self._tab_buttons[tab_key] = tbtn
        drawer_layout.addWidget(tab_track)

        # --- Tab Page A: Settings ---
        self._settings_page = QWidget(self._drawer)
        settings_layout = QVBoxLayout(self._settings_page)
        settings_layout.setContentsMargins(0, 0, 0, 0)
        settings_layout.setSpacing(7)

        # Row A: Play Style (Normal | Aggressive)
        style_track = QFrame()
        style_track.setObjectName("segmentTrack")
        style_row = QHBoxLayout(style_track)
        style_row.setContentsMargins(3, 3, 3, 3)
        style_row.setSpacing(3)
        for key in ("normal", "aggressive"):
            btn = QPushButton()
            btn.setObjectName("segActive" if key == self._play_style else "segBtn")
            btn.clicked.connect(lambda _checked=False, k=key: self._on_style_clicked(k))
            style_row.addWidget(btn)
            self._style_buttons[key] = btn
        settings_layout.addWidget(style_track)

        # Row B: Analysis Speed (Fast | Balanced | Deep)
        speed_track = QFrame()
        speed_track.setObjectName("segmentTrack")
        speed_row = QHBoxLayout(speed_track)
        speed_row.setContentsMargins(3, 3, 3, 3)
        speed_row.setSpacing(3)
        for key in ("fast", "balanced", "deep"):
            btn = QPushButton()
            btn.setObjectName("segActive" if key == self._speed_profile else "segBtn")
            btn.clicked.connect(lambda _checked=False, k=key: self._on_speed_clicked(k))
            speed_row.addWidget(btn)
            self._speed_buttons[key] = btn
        settings_layout.addWidget(speed_track)

        # Row C: Human Mode single toggle (default: OFF)
        self._human_mode_row = QFrame()
        self._human_mode_row.setObjectName("segmentTrack")
        human_row = QHBoxLayout(self._human_mode_row)
        human_row.setContentsMargins(8, 5, 6, 5)
        human_row.setSpacing(6)

        human_text_col = QVBoxLayout()
        human_text_col.setContentsMargins(0, 0, 0, 0)
        human_text_col.setSpacing(1)

        self._human_mode_label = QLabel("")
        self._human_mode_label.setObjectName("settingTitle")
        human_text_col.addWidget(self._human_mode_label)

        self._human_mode_desc = QLabel("")
        self._human_mode_desc.setObjectName("settingDesc")
        self._human_mode_desc.setWordWrap(True)
        self._human_mode_desc.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        human_text_col.addWidget(self._human_mode_desc)

        human_row.addLayout(human_text_col, stretch=1)

        self._human_mode_btn = QPushButton()
        self._human_mode_btn.setObjectName("humanPillOff")
        self._human_mode_btn.setCheckable(True)
        self._human_mode_btn.setChecked(self._human_mode)
        self._human_mode_btn.setFixedSize(56, 24)
        self._human_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._human_mode_btn.clicked.connect(self._on_toggle_human_mode)
        human_row.addWidget(self._human_mode_btn, alignment=Qt.AlignmentFlag.AlignVCenter)

        settings_layout.addWidget(self._human_mode_row)

        # Row D: Language Switcher (EN | TR)
        lang_track = QFrame()
        lang_track.setObjectName("segmentTrack")
        lang_row = QHBoxLayout(lang_track)
        lang_row.setContentsMargins(3, 3, 3, 3)
        lang_row.setSpacing(3)
        for code, label_text in (("en", "EN"), ("tr", "TR")):
            btn = QPushButton(label_text)
            btn.setObjectName("segActive" if code == self._lang else "segBtn")
            btn.clicked.connect(lambda _checked=False, c=code: self._on_lang_clicked(c))
            lang_row.addWidget(btn)
            self._lang_buttons[code] = btn
        settings_layout.addWidget(lang_track)

        # Row D: 2x2 Compact Action Buttons (Auto Detect, Manual Select, Flip Side, New Game)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        self._auto_btn = QPushButton()
        self._auto_btn.setObjectName("secondaryBtn")
        self._auto_btn.clicked.connect(self.auto_detect_requested.emit)
        grid.addWidget(self._auto_btn, 0, 0)

        self._manual_btn = QPushButton()
        self._manual_btn.setObjectName("secondaryBtn")
        self._manual_btn.clicked.connect(self.manual_select_requested.emit)
        grid.addWidget(self._manual_btn, 0, 1)

        self._side_btn = QPushButton()
        self._side_btn.setObjectName("secondaryBtn")
        self._side_btn.clicked.connect(self._on_toggle_perspective)
        grid.addWidget(self._side_btn, 1, 0)

        self._new_btn = QPushButton()
        self._new_btn.setObjectName("secondaryBtn")
        self._new_btn.clicked.connect(self.new_game_requested.emit)
        grid.addWidget(self._new_btn, 1, 1)

        settings_layout.addLayout(grid)

        # Slim single-line muted permission info note (shown ONLY at bottom of settings when missing)
        self._perm_note = QLabel("")
        self._perm_note.setObjectName("permNote")
        self._perm_note.setWordWrap(False)
        self._perm_note.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._perm_note.setVisible(False)
        settings_layout.addWidget(self._perm_note)

        drawer_layout.addWidget(self._settings_page)

        # --- Tab Page B: Gambits (White 5 + Black 5, Lit/Dimmed + Live Lock Status) ---
        self._gambits_page = QWidget(self._drawer)
        self._gambits_page.setVisible(False)
        gambits_layout = QVBoxLayout(self._gambits_page)
        gambits_layout.setContentsMargins(0, 0, 0, 0)
        gambits_layout.setSpacing(5)

        # Top single-line locked gambit status banner + Clear button
        self._gambit_status_frame = QFrame(self._gambits_page)
        self._gambit_status_frame.setObjectName("gambitStatusNone")
        gstatus_row = QHBoxLayout(self._gambit_status_frame)
        gstatus_row.setContentsMargins(8, 5, 6, 5)
        gstatus_row.setSpacing(6)

        self._gambit_status_label = QLabel("")
        self._gambit_status_label.setMinimumWidth(0)
        self._gambit_status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._gambit_status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        gstatus_row.addWidget(self._gambit_status_label, stretch=1)

        self._gambit_clear_btn = QPushButton()
        self._gambit_clear_btn.setObjectName("gambitClearBtn")
        self._gambit_clear_btn.setFixedHeight(20)
        self._gambit_clear_btn.setVisible(False)
        self._gambit_clear_btn.clicked.connect(self._on_clear_gambit_clicked)
        gstatus_row.addWidget(self._gambit_clear_btn)

        gambits_layout.addWidget(self._gambit_status_frame)

        # Empty-book fallback label (shown only if gambits.json is missing or empty)
        self._gambit_empty_label = QLabel("")
        self._gambit_empty_label.setObjectName("permNote")
        self._gambit_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._gambit_empty_label.setVisible(not bool(self._gambits_catalog))
        gambits_layout.addWidget(self._gambit_empty_label)

        # White Gambits group (5)
        self._white_group_header = QLabel("")
        self._white_group_header.setObjectName("gambitGroupHeader")
        self._white_group_header.setVisible(bool(self._gambits_catalog))
        gambits_layout.addWidget(self._white_group_header)

        for item in self._gambits_catalog:
            if item.get("side") != "white":
                continue
            gid = item["id"]
            gbtn = QPushButton()
            gbtn.setObjectName("gambitBtnLit")
            gbtn.setFixedHeight(24)
            gbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            gbtn.clicked.connect(lambda _checked=False, g=gid: self._on_gambit_clicked(g))
            gambits_layout.addWidget(gbtn)
            self._gambit_buttons[gid] = gbtn

        # Black Gambits group (5)
        self._black_group_header = QLabel("")
        self._black_group_header.setObjectName("gambitGroupHeader")
        self._black_group_header.setVisible(bool(self._gambits_catalog))
        gambits_layout.addWidget(self._black_group_header)

        for item in self._gambits_catalog:
            if item.get("side") != "black":
                continue
            gid = item["id"]
            gbtn = QPushButton()
            gbtn.setObjectName("gambitBtnLit")
            gbtn.setFixedHeight(24)
            gbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            gbtn.clicked.connect(lambda _checked=False, g=gid: self._on_gambit_clicked(g))
            gambits_layout.addWidget(gbtn)
            self._gambit_buttons[gid] = gbtn

        drawer_layout.addWidget(self._gambits_page)

        card_layout.addWidget(self._drawer)

    def _connect_internal_signals(self) -> None:
        self._sig_board_status.connect(self._apply_board_status)
        self._sig_game_info.connect(self._apply_game_info)
        self._sig_status_key.connect(self._apply_status_key)
        self._sig_detecting.connect(self._apply_detecting)
        self._sig_permission.connect(self._apply_permission)
        self._sig_accessibility.connect(self._apply_accessibility)
        self._sig_perspective.connect(self._apply_perspective)
        self._sig_arrows_visible.connect(self._apply_arrows_visible)
        self._sig_live_watching.connect(self._apply_live_watching)
        self._sig_play_style.connect(self._apply_play_style)
        self._sig_speed_profile.connect(self._apply_speed_profile)
        self._sig_human_mode.connect(self._apply_human_mode)
        self._sig_language.connect(self._apply_language)
        self._sig_gambit_statuses.connect(self._apply_gambit_statuses)
        self._sig_locked_gambit.connect(self._apply_locked_gambit)

    def _dock_top_right(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is None:
            return
        avail: QRect = screen.availableGeometry()
        x = avail.right() - self.PANEL_WIDTH - 16
        y = avail.top() + 16
        self.move(x, y)

    def _sync_window_size(self) -> None:
        has_valid_lock = bool(
            self._locked_gambit_id and self._locked_gambit_id in self._gambit_statuses
        )
        show_mini_gambit = (not self._drawer_open) and has_valid_lock
        self._mini_gambit_bar.setVisible(show_mini_gambit)

        # Invalidate nested layouts bottom-up so switching Gambits -> Settings never retains stale height.
        for widget in (self._settings_page, self._gambits_page, self._drawer, self._card):
            lay = widget.layout()
            if lay is not None:
                lay.invalidate()
                lay.activate()
            widget.updateGeometry()

        if self._drawer_open:
            drawer_h = self._drawer.sizeHint().height()
            divider_h = 1 if self._divider.isVisible() else 0
            target_h = self.MINI_BAR_HEIGHT + divider_h + drawer_h
        else:
            target_h = self.MINI_BAR_HEIGHT + (self.MINI_GAMBIT_BAR_HEIGHT if show_mini_gambit else 0)
        self.setFixedSize(self.PANEL_WIDTH, max(self.MINI_BAR_HEIGHT, target_h))

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _refresh_accent_dot(self) -> None:
        if self._board_ready and self._live_watching:
            color = "#22c55e"  # active live green
        elif self._board_ready:
            color = "#a1a1aa"  # board visible, watcher paused
        else:
            color = "#f59e0b"  # waiting for board
        self._accent_dot.setStyleSheet(f"color: {color}; font-size: 9px;")

    def _refresh_permission_note(self) -> None:
        if not self._screen_perm_ok:
            self._perm_note.setText(tr("perm_screen_note", self._lang))
            self._perm_note.setToolTip(tr("perm_screen_note", self._lang))
            self._perm_note.setVisible(True)
        elif not self._ax_perm_ok:
            self._perm_note.setText(tr("perm_ax_note", self._lang))
            self._perm_note.setToolTip(tr("perm_ax_note", self._lang))
            self._perm_note.setVisible(True)
        else:
            self._perm_note.setVisible(False)
        if self._drawer_open:
            self._sync_window_size()

    def _render_status_text(self) -> None:
        if self._status_key is not None:
            fmt_kwargs: Dict[str, object] = {}
            for k, v in self._status_kwargs.items():
                if k == "side_white":
                    fmt_kwargs["side"] = tr("side_white" if v else "side_black", self._lang)
                else:
                    fmt_kwargs[k] = v
            text = tr(self._status_key, self._lang, **fmt_kwargs)
        else:
            text = self._status_custom_msg

        self._status_label.setText(text)
        self._status_label.setToolTip(text)
        if self._status_is_error:
            color = "#f87171"
        elif self._status_key in ("status_waiting_board", "status_no_board"):
            color = "#a1a1aa"
        else:
            color = "#e4e4e7"
        self._status_label.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: 500;")

    def _apply_translations(self) -> None:
        mod = shortcut_prefix()

        # Mini Bar buttons & tooltips
        self._live_btn.setText(tr("live", self._lang))
        self._live_btn.setToolTip(tr("live_tip", self._lang, mod=mod))

        self._vis_btn.setText(tr("arrows", self._lang))
        self._vis_btn.setToolTip(tr("arrows_tip", self._lang, mod=mod))

        self._settings_btn.setToolTip(tr("settings_tip", self._lang))
        self._close_btn.setToolTip(tr("close_tip", self._lang))

        # Play style segments
        self._style_buttons["normal"].setText(tr("style_normal", self._lang))
        self._style_buttons["normal"].setToolTip(tr("style_normal_tip", self._lang))
        self._style_buttons["aggressive"].setText(tr("style_aggressive", self._lang))
        self._style_buttons["aggressive"].setToolTip(tr("style_aggressive_tip", self._lang))

        # Speed segments
        for key in ("fast", "balanced", "deep"):
            self._speed_buttons[key].setText(tr(f"speed_{key}", self._lang))
            self._speed_buttons[key].setToolTip(tr(f"speed_{key}_tip", self._lang))

        # Human Mode toggle
        human_title = tr("human_mode", self._lang)
        human_desc = tr("human_mode_desc", self._lang)
        self._human_mode_label.setText(human_title)
        self._human_mode_desc.setText(human_desc)
        self._human_mode_row.setToolTip(human_desc)
        self._human_mode_label.setToolTip(human_desc)
        self._human_mode_desc.setToolTip(human_desc)
        self._human_mode_btn.setToolTip(human_desc)
        self._human_mode_btn.setText(
            tr("human_mode_on" if self._human_mode else "human_mode_off", self._lang)
        )

        # Language segments
        self._lang_buttons["en"].setToolTip(tr("lang_en_tip", self._lang))
        self._lang_buttons["tr"].setToolTip(tr("lang_tr_tip", self._lang))
        for code, btn in self._lang_buttons.items():
            btn.setObjectName("segActive" if code == self._lang else "segBtn")
            self._repolish(btn)

        # 2x2 action grid
        self._auto_btn.setText(tr("btn_detecting" if self._detecting else "btn_auto_detect", self._lang))
        self._auto_btn.setToolTip(tr("tip_auto_detect", self._lang, mod=mod))

        self._manual_btn.setText(tr("btn_manual_select", self._lang))
        self._manual_btn.setToolTip(tr("tip_manual_select", self._lang))

        side_str = tr("side_white" if self._perspective == "w" else "side_black", self._lang)
        self._side_btn.setText(tr("btn_flip_side", self._lang))
        self._side_btn.setToolTip(tr("tip_flip_side", self._lang, side=side_str))

        self._new_btn.setText(tr("btn_new_game", self._lang))
        self._new_btn.setToolTip(tr("tip_new_game", self._lang, mod=mod))

        # Drawer tabs & Gambits panel translations
        self._tab_buttons["settings"].setText(tr("tab_settings", self._lang))
        self._tab_buttons["gambits"].setText(tr("tab_gambits", self._lang))
        self._white_group_header.setText(tr("gambit_group_white", self._lang))
        self._black_group_header.setText(tr("gambit_group_black", self._lang))
        self._gambit_empty_label.setText(tr("gambit_empty_book", self._lang))
        self._gambit_clear_btn.setText(tr("gambit_clear", self._lang))
        self._gambit_clear_btn.setToolTip(tr("gambit_clear_tip", self._lang))
        self._mini_gambit_clear.setToolTip(tr("gambit_clear_tip", self._lang))

        self._render_status_text()
        self._refresh_permission_note()
        self._refresh_gambit_widgets()

    # --- Drawer & tab controls ---

    @pyqtSlot()
    def toggle_drawer(self) -> None:
        self.set_drawer_open(not self._drawer_open)

    def set_drawer_open(self, open_drawer: bool) -> None:
        self._drawer_open = bool(open_drawer)
        self._divider.setVisible(self._drawer_open)
        self._drawer.setVisible(self._drawer_open)
        self._settings_btn.setObjectName("iconBtnActive" if self._drawer_open else "iconBtn")
        self._repolish(self._settings_btn)
        self._sync_window_size()

    def set_drawer_tab(self, tab: str) -> None:
        key = "gambits" if tab == "gambits" else "settings"
        self._active_tab = key
        self._settings_page.setVisible(key == "settings")
        self._gambits_page.setVisible(key == "gambits")
        for tab_key, btn in self._tab_buttons.items():
            btn.setObjectName("segActive" if tab_key == key else "segBtn")
            self._repolish(btn)
        if self._drawer_open:
            self._sync_window_size()

    def _gambit_display_name(self, item: Dict[str, Any]) -> str:
        if self._lang == "tr":
            return str(item.get("name_tr") or item.get("name_en") or item.get("id", ""))
        return str(item.get("name_en") or item.get("id", ""))

    def _gambit_display_desc(self, item: Dict[str, Any]) -> str:
        if self._lang == "tr":
            return str(item.get("desc_tr") or item.get("desc_en") or "")
        return str(item.get("desc_en") or "")

    def _refresh_gambit_widgets(self) -> None:
        """Apply lit/dimmed/locked styling and localized status strings to the Gambits tab & Mini Bar."""
        for gid, btn in self._gambit_buttons.items():
            info = self._gambit_statuses.get(gid)
            if info is None:
                continue
            name = self._gambit_display_name(info)
            desc = self._gambit_display_desc(info)
            eco = str(info.get("eco", ""))
            available = bool(info.get("available", False))
            is_locked = gid == self._locked_gambit_id

            if is_locked:
                btn.setText(f"● {name}")
                btn.setObjectName("gambitBtnLocked" if self._locked_in_book else "gambitBtnLockedOut")
                btn.setEnabled(True)
                btn.setToolTip(tr("gambit_tip_locked", self._lang, desc=desc, eco=eco))
            elif available:
                btn.setText(name)
                btn.setObjectName("gambitBtnLit")
                btn.setEnabled(True)
                btn.setToolTip(tr("gambit_tip_available", self._lang, desc=desc, eco=eco))
            else:
                btn.setText(name)
                btn.setObjectName("gambitBtnDimmed")
                btn.setEnabled(False)
                btn.setToolTip(tr("gambit_tip_unavailable", self._lang, desc=desc, eco=eco))
            self._repolish(btn)

        # Update top Gambits status banner & Mini Bar locked strip (localized + cleanly elided)
        if self._locked_gambit_id is None or self._locked_gambit_id not in self._gambit_statuses:
            status_text = tr("gambit_status_none", self._lang)
            self._gambit_status_full_text = status_text
            self._gambit_status_frame.setObjectName("gambitStatusNone")
            self._gambit_status_label.setStyleSheet("color: #71717a; font-size: 10px; font-weight: 500;")
            self._gambit_status_label.setText(_elide_single_line(self._gambit_status_label, status_text, 296))
            self._gambit_status_label.setToolTip(status_text)
            self._gambit_clear_btn.setVisible(False)
        else:
            locked_info = self._gambit_statuses[self._locked_gambit_id]
            locked_name = self._gambit_display_name(locked_info)
            if self._locked_in_book:
                short_note, full_note = _format_localized_gambit_note(self._locked_note, self._lang)
                if short_note:
                    status_text = tr(
                        "gambit_status_in_book_note",
                        self._lang,
                        name=locked_name,
                        note=short_note,
                    )
                else:
                    status_text = tr("gambit_status_in_book", self._lang, name=locked_name)
                full_tip = (
                    tr("gambit_status_in_book_note", self._lang, name=locked_name, note=full_note)
                    if full_note
                    else status_text
                )
                self._gambit_status_frame.setObjectName("gambitStatusBook")
                self._mini_gambit_bar.setObjectName("miniGambitBarBook")
                text_color = "#fcd34d"
            else:
                status_text = tr("gambit_status_out_of_book", self._lang, name=locked_name)
                full_tip = status_text
                self._gambit_status_frame.setObjectName("gambitStatusOut")
                self._mini_gambit_bar.setObjectName("miniGambitBarOut")
                text_color = "#fdba74"

            self._gambit_status_full_text = status_text
            self._gambit_status_label.setStyleSheet(
                f"color: {text_color}; font-size: 10px; font-weight: 600;"
            )
            clear_w = max(46, self._gambit_clear_btn.sizeHint().width())
            drawer_label_max_w = self.PANEL_WIDTH - 46 - clear_w
            self._gambit_status_label.setText(
                _elide_single_line(self._gambit_status_label, status_text, drawer_label_max_w)
            )
            self._gambit_status_label.setToolTip(full_tip)
            self._gambit_clear_btn.setVisible(True)

            self._mini_gambit_label.setStyleSheet(
                f"color: {text_color}; font-size: 10px; font-weight: 600;"
            )
            mini_label_max_w = self.PANEL_WIDTH - 52
            self._mini_gambit_label.setText(
                _elide_single_line(self._mini_gambit_label, status_text, mini_label_max_w)
            )
            self._mini_gambit_label.setToolTip(full_tip)
            self._repolish(self._mini_gambit_bar)

        self._repolish(self._gambit_status_frame)
        self._sync_window_size()

    # --- Button callbacks ---

    def _on_toggle_perspective(self) -> None:
        next_side = "b" if self._perspective == "w" else "w"
        self.set_perspective(next_side)
        self.perspective_changed.emit(next_side)

    def _on_toggle_visibility(self) -> None:
        next_vis = not self._arrows_visible
        self.set_arrows_visible(next_vis)
        self.arrows_visibility_toggled.emit(next_vis)

    def _on_toggle_live_watching(self) -> None:
        next_live = not self._live_watching
        self.set_live_watching(next_live)
        self.live_watching_toggled.emit(next_live)

    def _on_style_clicked(self, style_key: str) -> None:
        self.set_play_style(style_key)
        self.play_style_changed.emit(style_key)

    def _on_speed_clicked(self, profile_key: str) -> None:
        self.set_speed_profile(profile_key)
        self.speed_profile_changed.emit(profile_key)

    def _on_toggle_human_mode(self) -> None:
        next_enabled = not self._human_mode
        self.set_human_mode(next_enabled)
        self.human_mode_toggled.emit(next_enabled)

    def _on_lang_clicked(self, lang_code: str) -> None:
        norm = normalize_language(lang_code)
        if norm == self._lang:
            return
        self.set_language(norm)
        self.language_changed.emit(norm)

    def _on_gambit_clicked(self, gambit_id: str) -> None:
        if gambit_id == self._locked_gambit_id:
            self._locked_gambit_id = None
            self._locked_in_book = True
            self._locked_note = ""
            self._refresh_gambit_widgets()
            self.gambit_lock_changed.emit(None)
            return

        if not self.is_gambit_available(gambit_id):
            return

        info = self._gambit_statuses.get(gambit_id, {})
        self._locked_gambit_id = gambit_id
        self._locked_in_book = bool(info.get("in_book", True))
        self._locked_note = ""
        self._refresh_gambit_widgets()
        self.gambit_lock_changed.emit(gambit_id)

    def _on_clear_gambit_clicked(self) -> None:
        if self._locked_gambit_id is None:
            return
        self._locked_gambit_id = None
        self._locked_in_book = True
        self._locked_note = ""
        self._refresh_gambit_widgets()
        self.gambit_lock_changed.emit(None)

    # --- Thread-safe public setters ---

    def set_board_status(self, ready: bool, detail: str = "") -> None:
        self._sig_board_status.emit(ready, detail)

    def set_status_key(self, key: str, is_error: bool = False, **kwargs: object) -> None:
        """Thread-safely set a localized status key that re-translates immediately on EN/TR change."""
        self._sig_status_key.emit(key, dict(kwargs), bool(is_error))

    def set_game_info(self, turn_white: bool, ply: int, message: str = "", is_error: bool = False) -> None:
        self._sig_game_info.emit(turn_white, ply, message, is_error)

    def set_detecting(self, busy: bool) -> None:
        self._sig_detecting.emit(busy)

    def set_screen_permission_ok(self, ok: bool) -> None:
        self._sig_permission.emit(ok)

    def set_accessibility_permission_ok(self, ok: bool) -> None:
        self._sig_accessibility.emit(ok)

    def set_perspective(self, perspective: str) -> None:
        self._sig_perspective.emit(perspective)

    def set_arrows_visible(self, visible: bool) -> None:
        self._sig_arrows_visible.emit(bool(visible))

    def set_live_watching(self, active: bool) -> None:
        self._sig_live_watching.emit(bool(active))

    def set_play_style(self, style: str) -> None:
        self._sig_play_style.emit(style)

    def set_speed_profile(self, profile: str) -> None:
        self._sig_speed_profile.emit(profile)

    def set_human_mode(self, enabled: bool) -> None:
        self._sig_human_mode.emit(bool(enabled))

    def set_language(self, language: str) -> None:
        self._sig_language.emit(normalize_language(language))

    def set_gambit_statuses(self, statuses: Sequence[Dict[str, Any]]) -> None:
        """Thread-safely update lit/dimmed gambit statuses from get_gambit_statuses()."""
        self._sig_gambit_statuses.emit([dict(item) for item in statuses])

    def update_gambits_for_board(
        self,
        board: Optional[chess.Board],
        player_side: Optional[str] = None,
    ) -> None:
        """Compute and apply gambit reachability statuses for ``board`` and ``player_side``."""
        effective_board = board if board is not None else chess.Board()
        statuses = get_gambit_statuses(effective_board, player_side=player_side)
        self.set_gambit_statuses(statuses)

    def set_locked_gambit_state(
        self,
        gambit_id: Optional[str],
        in_book: bool = True,
        note: str = "",
    ) -> None:
        """Thread-safely update the locked gambit badge and live book/engine status."""
        self._sig_locked_gambit.emit(gambit_id, bool(in_book), str(note or ""))

    # --- UI slots ---

    @pyqtSlot(object)
    def _apply_gambit_statuses(self, statuses: object) -> None:
        if not isinstance(statuses, list):
            return
        for item in statuses:
            gid = item.get("id")
            if gid:
                self._gambit_statuses[gid] = dict(item)
        self._refresh_gambit_widgets()

    @pyqtSlot(object, bool, str)
    def _apply_locked_gambit(self, gambit_id: object, in_book: bool, note: str) -> None:
        new_id = str(gambit_id) if gambit_id else None
        new_in_book = bool(in_book)
        new_note = str(note or "")
        if (
            new_id == self._locked_gambit_id
            and new_in_book == self._locked_in_book
            and new_note == self._locked_note
        ):
            return
        self._locked_gambit_id = new_id
        self._locked_in_book = new_in_book
        self._locked_note = new_note
        self._refresh_gambit_widgets()

    @pyqtSlot(str)
    def _apply_language(self, language: str) -> None:
        self._lang = normalize_language(language)
        self._apply_translations()

    @pyqtSlot(str)
    def _apply_perspective(self, perspective: str) -> None:
        self._perspective = "b" if perspective.lower().startswith("b") else "w"
        side_str = tr("side_white" if self._perspective == "w" else "side_black", self._lang)
        self._side_btn.setToolTip(tr("tip_flip_side", self._lang, side=side_str))

    @pyqtSlot(bool)
    def _apply_arrows_visible(self, visible: bool) -> None:
        self._arrows_visible = bool(visible)
        self._vis_btn.setObjectName("pillNeutralOn" if self._arrows_visible else "pillOff")
        self._repolish(self._vis_btn)

    @pyqtSlot(bool)
    def _apply_live_watching(self, active: bool) -> None:
        self._live_watching = bool(active)
        self._live_btn.setObjectName("pillOn" if self._live_watching else "pillOff")
        self._repolish(self._live_btn)
        self._refresh_accent_dot()

    @pyqtSlot(str)
    def _apply_play_style(self, style: str) -> None:
        key = style if style in self._style_buttons else "normal"
        self._play_style = key
        for btn_key, btn in self._style_buttons.items():
            if btn_key == key:
                btn.setObjectName("segAggressiveActive" if key == "aggressive" else "segActive")
            else:
                btn.setObjectName("segBtn")
            self._repolish(btn)

    @pyqtSlot(str)
    def _apply_speed_profile(self, profile: str) -> None:
        key = profile if profile in self._speed_buttons else "balanced"
        self._speed_profile = key
        for btn_key, btn in self._speed_buttons.items():
            btn.setObjectName("segActive" if btn_key == key else "segBtn")
            self._repolish(btn)

    @pyqtSlot(bool)
    def _apply_human_mode(self, enabled: bool) -> None:
        self._human_mode = bool(enabled)
        self._human_mode_btn.setChecked(self._human_mode)
        self._human_mode_btn.setObjectName("humanPillOn" if self._human_mode else "humanPillOff")
        self._human_mode_btn.setText(
            tr("human_mode_on" if self._human_mode else "human_mode_off", self._lang)
        )
        self._human_mode_row.setObjectName("humanModeRowOn" if self._human_mode else "segmentTrack")
        self._repolish(self._human_mode_btn)
        self._repolish(self._human_mode_row)

    @pyqtSlot(bool, str)
    def _apply_board_status(self, ready: bool, detail: str) -> None:
        self._board_ready = bool(ready)
        self._refresh_accent_dot()
        if detail:
            self._status_key = None
            self._status_custom_msg = detail
            self._status_is_error = False
            self._render_status_text()
        elif not ready:
            self._status_key = "status_waiting_board"
            self._status_kwargs = {}
            self._status_is_error = False
            self._render_status_text()

    @pyqtSlot(str, object, bool)
    def _apply_status_key(self, key: str, kwargs: object, is_error: bool) -> None:
        self._status_key = key
        self._status_kwargs = dict(kwargs) if isinstance(kwargs, dict) else {}
        self._status_custom_msg = ""
        self._status_is_error = bool(is_error)
        self._render_status_text()

    @pyqtSlot(bool, int, str, bool)
    def _apply_game_info(self, turn_white: bool, ply: int, message: str, is_error: bool) -> None:
        if message:
            self._status_key = None
            self._status_custom_msg = message
            self._status_is_error = bool(is_error)
        else:
            self._status_key = "status_turn_only"
            self._status_kwargs = {"side_white": turn_white}
            self._status_is_error = False
        self._render_status_text()

    @pyqtSlot(bool)
    def _apply_detecting(self, busy: bool) -> None:
        self._detecting = bool(busy)
        self._auto_btn.setEnabled(not self._detecting)
        self._manual_btn.setEnabled(not self._detecting)
        self._auto_btn.setText(tr("btn_detecting" if self._detecting else "btn_auto_detect", self._lang))
        if self._detecting:
            self._status_key = "status_detecting"
            self._status_kwargs = {}
            self._status_is_error = False
            self._render_status_text()

    @pyqtSlot(bool)
    def _apply_permission(self, ok: bool) -> None:
        self._screen_perm_ok = bool(ok)
        self._refresh_permission_note()

    @pyqtSlot(bool)
    def _apply_accessibility(self, ok: bool) -> None:
        self._ax_perm_ok = bool(ok)
        self._refresh_permission_note()

    # --- Frameless window dragging, macOS floating level & clean close ---

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
        super().mouseReleaseEvent(event)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        configure_macos_floating_window(
            self,
            level=NS_CONTROL_PANEL_LEVEL,
            exclude_capture=False,
            click_through=False,
            order_front=True,
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        if not self._closed_emitted:
            self._closed_emitted = True
            self.panel_closed.emit()
        super().closeEvent(event)
