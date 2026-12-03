"""Always-on-top compact PyQt6 side control panel and drag-to-select board calibration overlay."""

from __future__ import annotations

import math
from typing import Optional

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from overlay import NS_CONTROL_PANEL_LEVEL, configure_macos_floating_window


PANEL_STYLE = """
QFrame#panelCard {
    background-color: rgba(20, 22, 27, 242);
    border: 1px solid #2d323e;
    border-radius: 12px;
}
QLabel#titleLabel {
    color: #f3f4f6;
    font-size: 13px;
    font-weight: 700;
}
QLabel#sectionLabel {
    color: #8b93a7;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.4px;
}
QFrame#statusBox {
    background-color: #191c23;
    border: 1px solid #292e39;
    border-radius: 8px;
}
QLabel#statusLabel {
    font-size: 12px;
    font-weight: 600;
}
QLabel#subStatusLabel {
    color: #9ca3af;
    font-size: 11px;
}
QLabel#permWarningLabel {
    background-color: rgba(245, 158, 11, 32);
    border: 1px solid rgba(245, 158, 11, 120);
    border-radius: 7px;
    color: #fbbf24;
    font-size: 10px;
    padding: 6px 7px;
}
QLabel#axInfoLabel {
    background-color: rgba(59, 130, 246, 26);
    border: 1px solid rgba(59, 130, 246, 105);
    border-radius: 7px;
    color: #93c5fd;
    font-size: 10px;
    padding: 5px 7px;
}
QPushButton {
    background-color: #252a35;
    color: #e5e7eb;
    border: 1px solid #343b4a;
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #2f3644;
    border-color: #465066;
}
QPushButton:pressed {
    background-color: #1e232d;
}
QPushButton:disabled {
    color: #6b7280;
    background-color: #1c2028;
    border-color: #272c37;
}
QPushButton#primaryBtn {
    background-color: #1d4ed8;
    border-color: #2563eb;
    color: #ffffff;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: #2563eb;
}
QPushButton#primaryBtn:pressed {
    background-color: #1e40af;
}
QPushButton#liveOnBtn {
    background-color: rgba(22, 163, 74, 52);
    border-color: #22c55e;
    color: #dcfce7;
    font-weight: 600;
}
QPushButton#liveOnBtn:hover {
    background-color: rgba(22, 163, 74, 80);
}
QPushButton#liveOffBtn {
    background-color: #252a35;
    border-color: #4b5563;
    color: #d1d5db;
    font-weight: 500;
}
QPushButton#speedBtn {
    background-color: #1f242e;
    border: 1px solid #303746;
    color: #9ca3af;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#speedBtn:hover {
    background-color: #2a303d;
    color: #e5e7eb;
}
QPushButton#speedActiveBtn {
    background-color: rgba(37, 99, 235, 70);
    border: 1px solid #3b82f6;
    color: #ffffff;
    border-radius: 6px;
    padding: 5px 4px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#closeBtn {
    background-color: transparent;
    border: none;
    color: #9ca3af;
    font-size: 15px;
    font-weight: 600;
    padding: 0px;
    border-radius: 5px;
}
QPushButton#closeBtn:hover {
    background-color: rgba(239, 68, 68, 45);
    color: #fca5a5;
}
QLineEdit#moveInput {
    background-color: #14171d;
    color: #f9fafb;
    border: 1px solid #343b4a;
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 12px;
}
QLineEdit#moveInput:focus {
    border-color: #3b82f6;
}
QFrame#divider {
    background-color: #282d38;
    max-height: 1px;
    min-height: 1px;
}
"""


class BoardCalibrationOverlay(QWidget):
    """Temporary dimmed full-desktop overlay for drag-to-select or two-corner click calibration."""

    region_selected = pyqtSignal(float, float, float, float)  # logical global x, y, width, height
    cancelled = pyqtSignal()

    MIN_BOARD_SIZE = 64.0
    DRAG_THRESHOLD = 14.0

    def __init__(self) -> None:
        super().__init__(None)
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
            # Too small to be a board; keep waiting cleanly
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
            # Single click -> switch to two-corner click mode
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

        # Dim outside area while leaving the selected chessboard region bright and clear
        dim_path = QPainterPath()
        dim_path.addRect(full_rect)
        if sel_rect is not None and sel_rect.width() >= 4.0 and sel_rect.height() >= 4.0:
            hole = QPainterPath()
            hole.addRect(sel_rect)
            dim_path = dim_path.subtracted(hole)
        painter.fillPath(dim_path, QColor(10, 12, 16, 135))

        if sel_rect is not None and sel_rect.width() >= 4.0 and sel_rect.height() >= 4.0:
            # Draw faint 8x8 alignment grid inside the selection box
            grid_pen = QPen(QColor(34, 197, 94, 130), 1.0)
            painter.setPen(grid_pen)
            cw = sel_rect.width() / 8.0
            ch = sel_rect.height() / 8.0
            for k in range(1, 8):
                vx = sel_rect.left() + k * cw
                hy = sel_rect.top() + k * ch
                painter.drawLine(QPointF(vx, sel_rect.top()), QPointF(vx, sel_rect.bottom()))
                painter.drawLine(QPointF(sel_rect.left(), hy), QPointF(sel_rect.right(), hy))

            # Crisp selection border
            border_pen = QPen(QColor(34, 197, 94, 240), 2.0)
            painter.setPen(border_pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(sel_rect)

            # Small size badge above/below selection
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
            # Corner 1 anchor dot in two-click mode
            origin = QPointF(float(self.geometry().x()), float(self.geometry().y()))
            pt = self._anchor_global - origin
            painter.setPen(QPen(QColor(255, 255, 255, 220), 2.0))
            painter.setBrush(QColor(34, 197, 94, 240))
            painter.drawEllipse(pt, 5.5, 5.5)

        # Top instruction pill on primary screen
        app = QApplication.instance()
        primary_rect = app.primaryScreen().geometry() if app and app.primaryScreen() else self.geometry()
        local_center_x = (primary_rect.x() - self.geometry().x()) + primary_rect.width() * 0.5
        local_top_y = (primary_rect.y() - self.geometry().y()) + 34.0

        hint = (
            "İlk köşe işaretlendi — karşı köşeye tıklayın  ·  ESC: İptal"
            if self._click_mode
            else "Satranç tahtasının sol-üstünden sağ-altına sürükleyin veya 2 köşeye tıklayın  ·  ESC: İptal"
        )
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
    """Compact (~220px) dark-themed, draggable, always-on-top side control panel."""

    auto_detect_requested = pyqtSignal()
    manual_select_requested = pyqtSignal()
    perspective_changed = pyqtSignal(str)       # 'w' or 'b'
    arrows_visibility_toggled = pyqtSignal(bool)
    live_watching_toggled = pyqtSignal(bool)    # True = Active, False = Paused
    speed_profile_changed = pyqtSignal(str)     # 'fast' | 'balanced' | 'deep'
    new_game_requested = pyqtSignal()
    undo_requested = pyqtSignal()
    move_submitted = pyqtSignal(str)
    panel_closed = pyqtSignal()

    # Thread-safe UI update signals
    _sig_board_status = pyqtSignal(bool, str)
    _sig_game_info = pyqtSignal(bool, int, str, bool)
    _sig_detecting = pyqtSignal(bool)
    _sig_permission = pyqtSignal(bool)
    _sig_accessibility = pyqtSignal(bool)
    _sig_perspective = pyqtSignal(str)
    _sig_arrows_visible = pyqtSignal(bool)
    _sig_live_watching = pyqtSignal(bool)
    _sig_speed_profile = pyqtSignal(str)

    PANEL_WIDTH = 224

    def __init__(self) -> None:
        super().__init__(None)
        self._perspective: str = "w"
        self._arrows_visible: bool = True
        self._live_watching: bool = True
        self._speed_profile: str = "balanced"
        self._speed_buttons: dict[str, QPushButton] = {}
        self._drag_offset: Optional[QPoint] = None
        self._closed_emitted: bool = False

        self._configure_window()
        self._build_ui()
        self._connect_internal_signals()
        self._dock_right_edge()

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

        self._card = QFrame(self)
        self._card.setObjectName("panelCard")
        outer.addWidget(self._card)

        layout = QVBoxLayout(self._card)
        layout.setContentsMargins(12, 10, 12, 12)
        layout.setSpacing(8)

        # Header bar (draggable)
        header = QHBoxLayout()
        header.setSpacing(6)

        self._accent_dot = QLabel("●")
        self._accent_dot.setStyleSheet("color: #22c55e; font-size: 10px;")
        header.addWidget(self._accent_dot)

        title = QLabel("Chessinyo")
        title.setObjectName("titleLabel")
        header.addWidget(title)
        header.addStretch(1)

        close_btn = QPushButton("×")
        close_btn.setObjectName("closeBtn")
        close_btn.setFixedSize(22, 22)
        close_btn.setToolTip("Kapat")
        close_btn.clicked.connect(self.close)
        header.addWidget(close_btn)
        layout.addLayout(header)

        # Status card (board lock status + turn/ply or error — NEVER Stockfish eval)
        status_box = QFrame()
        status_box.setObjectName("statusBox")
        status_layout = QVBoxLayout(status_box)
        status_layout.setContentsMargins(9, 8, 9, 8)
        status_layout.setSpacing(4)

        self._status_label = QLabel("● Tahta Seçilmedi")
        self._status_label.setObjectName("statusLabel")
        self._status_label.setStyleSheet("color: #f59e0b;")
        self._status_label.setMinimumHeight(18)
        status_layout.addWidget(self._status_label)

        self._sub_status_label = QLabel("Sıra: Beyaz · Hamle: 0")
        self._sub_status_label.setObjectName("subStatusLabel")
        self._sub_status_label.setWordWrap(True)
        self._sub_status_label.setMinimumHeight(32)
        self._sub_status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self._sub_status_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.MinimumExpanding,
        )
        status_layout.addWidget(self._sub_status_label)
        layout.addWidget(status_box)

        # macOS Screen Recording permission warning (shown only if missing)
        self._perm_warning = QLabel(
            "Ekran Kaydı izni kapalı. Otomatik bulma için Sistem Ayarları › Ekran Kaydı iznini açın."
        )
        self._perm_warning.setObjectName("permWarningLabel")
        self._perm_warning.setWordWrap(True)
        self._perm_warning.setVisible(False)
        layout.addWidget(self._perm_warning)

        # macOS Accessibility info notice for global hotkeys (shown only if missing)
        self._ax_info = QLabel(
            "Global kısayollar kapalı — Sistem Ayarları › Erişilebilirlik izni gerekli."
        )
        self._ax_info.setObjectName("axInfoLabel")
        self._ax_info.setWordWrap(True)
        self._ax_info.setVisible(False)
        layout.addWidget(self._ax_info)

        # Board detection / manual calibration buttons
        sec_board = QLabel("TAHTA")
        sec_board.setObjectName("sectionLabel")
        layout.addWidget(sec_board)

        self._auto_btn = QPushButton("Otomatik Bul (⌘⇧R)")
        self._auto_btn.setObjectName("primaryBtn")
        self._auto_btn.setToolTip("Tahtayı Otomatik Bul (⌘⇧R / Ctrl+Shift+R)")
        self._auto_btn.clicked.connect(self.auto_detect_requested.emit)
        layout.addWidget(self._auto_btn)

        self._manual_btn = QPushButton("Tahtayı Elle Seç")
        self._manual_btn.clicked.connect(self.manual_select_requested.emit)
        layout.addWidget(self._manual_btn)

        layout.addWidget(self._make_divider())

        # Orientation, overlay visibility & live watching
        sec_view = QLabel("GÖRÜNÜM & İZLEME")
        sec_view.setObjectName("sectionLabel")
        layout.addWidget(sec_view)

        self._side_btn = QPushButton("Taraf: Beyaz")
        self._side_btn.clicked.connect(self._on_toggle_perspective)
        layout.addWidget(self._side_btn)

        self._vis_btn = QPushButton("Okları Gizle (⌘⇧H)")
        self._vis_btn.setToolTip("Okları Gizle / Göster (⌘⇧H / Ctrl+Shift+H)")
        self._vis_btn.clicked.connect(self._on_toggle_visibility)
        layout.addWidget(self._vis_btn)

        self._live_btn = QPushButton("Canlı: Açık (⌘⇧P)")
        self._live_btn.setObjectName("liveOnBtn")
        self._live_btn.setToolTip("Canlı İzleme Aç / Duraklat (⌘⇧P / Ctrl+Shift+P)")
        self._live_btn.clicked.connect(self._on_toggle_live_watching)
        layout.addWidget(self._live_btn)

        # Blitz Analysis Speed selector (3-mode single row)
        sec_speed = QLabel("ANALİZ HIZI")
        sec_speed.setObjectName("sectionLabel")
        layout.addWidget(sec_speed)

        speed_row = QHBoxLayout()
        speed_row.setSpacing(4)
        speed_specs = (
            ("fast", "Hızlı", "Hızlı (3 dk Blitz) — 0.15s"),
            ("balanced", "Dengeli", "Dengeli (5 dk Blitz) — 0.25s"),
            ("deep", "Derin", "Derin Analiz — 0.50s"),
        )
        for key, label_text, tip in speed_specs:
            btn = QPushButton(label_text)
            btn.setObjectName("speedActiveBtn" if key == self._speed_profile else "speedBtn")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_speed_clicked(k))
            speed_row.addWidget(btn)
            self._speed_buttons[key] = btn
        layout.addLayout(speed_row)

        layout.addWidget(self._make_divider())

        # Game controls (Undo / New Game)
        sec_game = QLabel("OYUN")
        sec_game.setObjectName("sectionLabel")
        layout.addWidget(sec_game)

        game_row = QHBoxLayout()
        game_row.setSpacing(6)

        self._undo_btn = QPushButton("Geri Al")
        self._undo_btn.clicked.connect(self.undo_requested.emit)
        game_row.addWidget(self._undo_btn)

        self._new_btn = QPushButton("Yeni Oyun")
        self._new_btn.setToolTip("Yeni Oyun / Anında Yeniden Senkronize Et (⌘⇧N / Ctrl+Shift+N)")
        self._new_btn.clicked.connect(self.new_game_requested.emit)
        game_row.addWidget(self._new_btn)
        layout.addLayout(game_row)

        # Test move input (SAN or UCI)
        sec_move = QLabel("TEST HAMLE (SAN / UCI)")
        sec_move.setObjectName("sectionLabel")
        layout.addWidget(sec_move)

        self._move_input = QLineEdit()
        self._move_input.setObjectName("moveInput")
        self._move_input.setPlaceholderText("e4, Nf3, e2e4...")
        self._move_input.returnPressed.connect(self._on_move_return)
        layout.addWidget(self._move_input)

        self.adjustSize()

    @staticmethod
    def _make_divider() -> QFrame:
        line = QFrame()
        line.setObjectName("divider")
        return line

    def _connect_internal_signals(self) -> None:
        self._sig_board_status.connect(self._apply_board_status)
        self._sig_game_info.connect(self._apply_game_info)
        self._sig_detecting.connect(self._apply_detecting)
        self._sig_permission.connect(self._apply_permission)
        self._sig_accessibility.connect(self._apply_accessibility)
        self._sig_perspective.connect(self._apply_perspective)
        self._sig_arrows_visible.connect(self._apply_arrows_visible)
        self._sig_live_watching.connect(self._apply_live_watching)
        self._sig_speed_profile.connect(self._apply_speed_profile)

    def _dock_right_edge(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is None:
            return
        avail: QRect = screen.availableGeometry()
        self.adjustSize()
        x = avail.right() - self.width() - 14
        y = avail.top() + max(36, (avail.height() - self.height()) // 4)
        self.move(x, y)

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

    def _on_speed_clicked(self, profile_key: str) -> None:
        self.set_speed_profile(profile_key)
        self.speed_profile_changed.emit(profile_key)

    def _on_move_return(self) -> None:
        text = self._move_input.text().strip()
        self._move_input.clear()
        if text:
            self.move_submitted.emit(text)

    # --- Thread-safe public setters ---

    def set_board_status(self, ready: bool, detail: str = "") -> None:
        self._sig_board_status.emit(ready, detail)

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

    def set_speed_profile(self, profile: str) -> None:
        self._sig_speed_profile.emit(profile)

    # --- UI slots ---

    @pyqtSlot(str)
    def _apply_perspective(self, perspective: str) -> None:
        self._perspective = "b" if perspective.lower().startswith("b") else "w"
        label = "Taraf: Beyaz" if self._perspective == "w" else "Taraf: Siyah"
        self._side_btn.setText(label)

    @pyqtSlot(bool)
    def _apply_arrows_visible(self, visible: bool) -> None:
        self._arrows_visible = bool(visible)
        self._vis_btn.setText("Okları Gizle (⌘⇧H)" if self._arrows_visible else "Okları Göster (⌘⇧H)")

    @pyqtSlot(bool)
    def _apply_live_watching(self, active: bool) -> None:
        self._live_watching = bool(active)
        if self._live_watching:
            self._live_btn.setText("Canlı: Açık (⌘⇧P)")
            self._live_btn.setObjectName("liveOnBtn")
        else:
            self._live_btn.setText("Canlı: Duraklat (⌘⇧P)")
            self._live_btn.setObjectName("liveOffBtn")
        self._live_btn.style().unpolish(self._live_btn)
        self._live_btn.style().polish(self._live_btn)

    @pyqtSlot(str)
    def _apply_speed_profile(self, profile: str) -> None:
        key = profile if profile in self._speed_buttons else "balanced"
        self._speed_profile = key
        for btn_key, btn in self._speed_buttons.items():
            btn.setObjectName("speedActiveBtn" if btn_key == key else "speedBtn")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

    @pyqtSlot(bool, str)
    def _apply_board_status(self, ready: bool, detail: str) -> None:
        if ready:
            self._status_label.setText("● Tahta Hazır")
            self._status_label.setStyleSheet("color: #22c55e;")
            self._accent_dot.setStyleSheet("color: #22c55e; font-size: 10px;")
        else:
            self._status_label.setText("● Tahta Seçilmedi")
            self._status_label.setStyleSheet("color: #f59e0b;")
            self._accent_dot.setStyleSheet("color: #f59e0b; font-size: 10px;")
        if detail:
            self._sub_status_label.setText(detail)
            self._sub_status_label.setStyleSheet("color: #9ca3af; font-size: 11px;")
            self.adjustSize()

    @pyqtSlot(bool, int, str, bool)
    def _apply_game_info(self, turn_white: bool, ply: int, message: str, is_error: bool) -> None:
        if message:
            self._sub_status_label.setText(message)
            color = "#f87171" if is_error else "#9ca3af"
            self._sub_status_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        else:
            turn_tr = "Beyaz" if turn_white else "Siyah"
            self._sub_status_label.setText(f"Sıra: {turn_tr} · Hamle: {ply}")
            self._sub_status_label.setStyleSheet("color: #9ca3af; font-size: 11px;")
        self.adjustSize()

    @pyqtSlot(bool)
    def _apply_detecting(self, busy: bool) -> None:
        self._auto_btn.setEnabled(not busy)
        self._manual_btn.setEnabled(not busy)
        self._auto_btn.setText("Aranıyor..." if busy else "Otomatik Bul (⌘⇧R)")

    @pyqtSlot(bool)
    def _apply_permission(self, ok: bool) -> None:
        self._perm_warning.setVisible(not ok)
        self.adjustSize()

    @pyqtSlot(bool)
    def _apply_accessibility(self, ok: bool) -> None:
        self._ax_info.setVisible(not ok)
        self.adjustSize()

    # --- Frameless window dragging & clean close ---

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
