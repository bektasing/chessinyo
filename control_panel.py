"""Minimal, matte dark macOS-style PyQt6 side control panel and drag-to-select calibration overlay."""

from __future__ import annotations

import math
from typing import Dict, Optional

from PyQt6.QtCore import QPoint, QPointF, QRect, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen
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

from overlay import NS_CONTROL_PANEL_LEVEL, configure_macos_floating_window


PANEL_STYLE = """
QFrame#panelCard {
    background-color: rgba(18, 19, 22, 246);
    border: 1px solid rgba(255, 255, 255, 22);
    border-radius: 12px;
}
QLabel#titleLabel {
    color: #f4f4f5;
    font-size: 13px;
    font-weight: 600;
}
QLabel#subStatusLabel {
    color: #a1a1aa;
    font-size: 11px;
}
QLabel#permStrip {
    background-color: rgba(245, 158, 11, 24);
    border: 1px solid rgba(245, 158, 11, 85);
    border-radius: 6px;
    color: #fcd34d;
    font-size: 10px;
    padding: 4px 7px;
}
QFrame#segmentTrack {
    background-color: #181a1f;
    border: 1px solid rgba(255, 255, 255, 16);
    border-radius: 8px;
}
QPushButton#pillOn {
    background-color: rgba(34, 197, 94, 30);
    border: 1px solid rgba(34, 197, 94, 85);
    color: #86efac;
    border-radius: 8px;
    padding: 6px 6px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#pillOn:hover {
    background-color: rgba(34, 197, 94, 44);
}
QPushButton#pillNeutralOn {
    background-color: #252830;
    border: 1px solid rgba(255, 255, 255, 28);
    color: #f4f4f5;
    border-radius: 8px;
    padding: 6px 6px;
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
    border-radius: 8px;
    padding: 6px 6px;
    font-size: 11px;
    font-weight: 500;
}
QPushButton#pillOff:hover {
    background-color: #20232a;
    color: #a1a1aa;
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
QPushButton#closeBtn {
    background-color: transparent;
    border: none;
    color: #71717a;
    font-size: 14px;
    font-weight: 600;
    padding: 0px;
    border-radius: 5px;
}
QPushButton#closeBtn:hover {
    background-color: rgba(239, 68, 68, 40);
    color: #fca5a5;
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
    """Minimal, matte dark macOS-style floating side panel (216px wide)."""

    auto_detect_requested = pyqtSignal()
    manual_select_requested = pyqtSignal()
    perspective_changed = pyqtSignal(str)        # 'w' or 'b'
    arrows_visibility_toggled = pyqtSignal(bool)
    live_watching_toggled = pyqtSignal(bool)     # True = Active, False = Paused
    play_style_changed = pyqtSignal(str)         # 'normal' | 'aggressive'
    speed_profile_changed = pyqtSignal(str)      # 'fast' | 'balanced' | 'deep'
    new_game_requested = pyqtSignal()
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
    _sig_play_style = pyqtSignal(str)
    _sig_speed_profile = pyqtSignal(str)

    PANEL_WIDTH = 216

    def __init__(self) -> None:
        super().__init__(None)
        self._board_ready: bool = False
        self._perspective: str = "w"
        self._arrows_visible: bool = True
        self._live_watching: bool = True
        self._play_style: str = "normal"
        self._speed_profile: str = "balanced"
        self._screen_perm_ok: bool = True
        self._ax_perm_ok: bool = True

        self._style_buttons: Dict[str, QPushButton] = {}
        self._speed_buttons: Dict[str, QPushButton] = {}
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

        # 1. Single-row header: live dot + title + close button
        header = QHBoxLayout()
        header.setSpacing(6)

        self._accent_dot = QLabel("●")
        self._accent_dot.setStyleSheet("color: #71717a; font-size: 9px;")
        header.addWidget(self._accent_dot)

        title = QLabel("Chessinyo")
        title.setObjectName("titleLabel")
        header.addWidget(title)
        header.addStretch(1)

        close_btn = QPushButton("×")
        close_btn.setObjectName("closeBtn")
        close_btn.setFixedSize(20, 20)
        close_btn.setToolTip("Kapat")
        close_btn.clicked.connect(self.close)
        header.addWidget(close_btn)
        layout.addLayout(header)

        # Clean single-line status subtitle directly below header (never Stockfish eval!)
        self._sub_status_label = QLabel("Tahta seçilmedi")
        self._sub_status_label.setObjectName("subStatusLabel")
        self._sub_status_label.setWordWrap(True)
        self._sub_status_label.setMinimumHeight(28)
        self._sub_status_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._sub_status_label.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.MinimumExpanding,
        )
        layout.addWidget(self._sub_status_label)

        # Slim permission strip (shown ONLY if Screen Recording or Accessibility is missing)
        self._perm_strip = QLabel("")
        self._perm_strip.setObjectName("permStrip")
        self._perm_strip.setWordWrap(True)
        self._perm_strip.setVisible(False)
        layout.addWidget(self._perm_strip)

        # 2. Primary action pills side-by-side: Canlı İzleme | Oklar
        primary_row = QHBoxLayout()
        primary_row.setSpacing(6)

        self._live_btn = QPushButton("Canlı İzleme")
        self._live_btn.setObjectName("pillOn")
        self._live_btn.setToolTip("Canlı İzleme: Açık / Duraklat (⌘⇧P)")
        self._live_btn.clicked.connect(self._on_toggle_live_watching)
        primary_row.addWidget(self._live_btn)

        self._vis_btn = QPushButton("Oklar")
        self._vis_btn.setObjectName("pillNeutralOn")
        self._vis_btn.setToolTip("Okları Göster / Gizle (⌘⇧H)")
        self._vis_btn.clicked.connect(self._on_toggle_visibility)
        primary_row.addWidget(self._vis_btn)
        layout.addLayout(primary_row)

        # 3. Play Style Segmented Control: Normal | Agresif
        style_track = QFrame()
        style_track.setObjectName("segmentTrack")
        style_row = QHBoxLayout(style_track)
        style_row.setContentsMargins(3, 3, 3, 3)
        style_row.setSpacing(3)

        style_specs = (
            ("normal", "Normal", "Normal Mod: En iyi 3 dengeli hamle (Matta tek mor ok)"),
            ("aggressive", "Agresif", "Agresif / Şov Modu: Parlak feda (Turkuaz) ve Gambit (Turuncu)"),
        )
        for key, label_text, tip in style_specs:
            btn = QPushButton(label_text)
            btn.setObjectName("segActive" if key == self._play_style else "segBtn")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_style_clicked(k))
            style_row.addWidget(btn)
            self._style_buttons[key] = btn
        layout.addWidget(style_track)

        # 4. Analysis Speed Segmented Control: Hızlı | Dengeli | Derin
        speed_track = QFrame()
        speed_track.setObjectName("segmentTrack")
        speed_row = QHBoxLayout(speed_track)
        speed_row.setContentsMargins(3, 3, 3, 3)
        speed_row.setSpacing(3)

        speed_specs = (
            ("fast", "Hızlı", "Hızlı (3 dk Blitz) — 0.15s"),
            ("balanced", "Dengeli", "Dengeli (5 dk Blitz) — 0.25s"),
            ("deep", "Derin", "Derin Analiz — 0.50s"),
        )
        for key, label_text, tip in speed_specs:
            btn = QPushButton(label_text)
            btn.setObjectName("segActive" if key == self._speed_profile else "segBtn")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_speed_clicked(k))
            speed_row.addWidget(btn)
            self._speed_buttons[key] = btn
        layout.addWidget(speed_track)

        # 5. Board & Game secondary actions (clean 2x2 grid; shortcuts in tooltips)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)

        self._auto_btn = QPushButton("Otomatik Bul")
        self._auto_btn.setObjectName("secondaryBtn")
        self._auto_btn.setToolTip("Tahtayı Otomatik Bul (⌘⇧R)")
        self._auto_btn.clicked.connect(self.auto_detect_requested.emit)
        grid.addWidget(self._auto_btn, 0, 0)

        self._manual_btn = QPushButton("Elle Seç")
        self._manual_btn.setObjectName("secondaryBtn")
        self._manual_btn.setToolTip("Tahtayı Sürükleyerek Seç")
        self._manual_btn.clicked.connect(self.manual_select_requested.emit)
        grid.addWidget(self._manual_btn, 0, 1)

        self._side_btn = QPushButton("Taraf Değiştir")
        self._side_btn.setObjectName("secondaryBtn")
        self._side_btn.setToolTip("Beyaz / Siyah Tahta Yönünü Çevir")
        self._side_btn.clicked.connect(self._on_toggle_perspective)
        grid.addWidget(self._side_btn, 1, 0)

        self._new_btn = QPushButton("Yeni Oyun")
        self._new_btn.setObjectName("secondaryBtn")
        self._new_btn.setToolTip("Yeni Oyun / Yeniden Senkronize Et (⌘⇧N)")
        self._new_btn.clicked.connect(self.new_game_requested.emit)
        grid.addWidget(self._new_btn, 1, 1)

        layout.addLayout(grid)
        if self._card.layout() is not None:
            self._card.layout().activate()
        self.adjustSize()

    def _connect_internal_signals(self) -> None:
        self._sig_board_status.connect(self._apply_board_status)
        self._sig_game_info.connect(self._apply_game_info)
        self._sig_detecting.connect(self._apply_detecting)
        self._sig_permission.connect(self._apply_permission)
        self._sig_accessibility.connect(self._apply_accessibility)
        self._sig_perspective.connect(self._apply_perspective)
        self._sig_arrows_visible.connect(self._apply_arrows_visible)
        self._sig_live_watching.connect(self._apply_live_watching)
        self._sig_play_style.connect(self._apply_play_style)
        self._sig_speed_profile.connect(self._apply_speed_profile)

    def _dock_right_edge(self) -> None:
        app = QApplication.instance()
        if app is None:
            return
        screen = app.primaryScreen()
        if screen is None:
            return
        avail: QRect = screen.availableGeometry()
        if self._card.layout() is not None:
            self._card.layout().activate()
        self.adjustSize()
        x = avail.right() - self.width() - 14
        y = avail.top() + max(36, (avail.height() - self.height()) // 4)
        self.move(x, y)

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        widget.style().unpolish(widget)
        widget.style().polish(widget)

    def _refresh_accent_dot(self) -> None:
        if self._board_ready and self._live_watching:
            color = "#22c55e"  # active live green
        elif self._board_ready:
            color = "#a1a1aa"  # board ready, watcher paused
        else:
            color = "#71717a"  # waiting for board
        self._accent_dot.setStyleSheet(f"color: {color}; font-size: 9px;")

    def _refresh_permission_strip(self) -> None:
        if not self._screen_perm_ok:
            self._perm_strip.setText("Ekran Kaydı izni kapalı (Sistem Ayarları › Gizlilik).")
            self._perm_strip.setVisible(True)
        elif not self._ax_perm_ok:
            self._perm_strip.setText("Global kısayollar için Erişilebilirlik izni gerekli.")
            self._perm_strip.setVisible(True)
        else:
            self._perm_strip.setVisible(False)
        if self._card.layout() is not None:
            self._card.layout().activate()
        self.adjustSize()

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

    def set_play_style(self, style: str) -> None:
        self._sig_play_style.emit(style)

    def set_speed_profile(self, profile: str) -> None:
        self._sig_speed_profile.emit(profile)

    # --- UI slots ---

    @pyqtSlot(str)
    def _apply_perspective(self, perspective: str) -> None:
        self._perspective = "b" if perspective.lower().startswith("b") else "w"
        side_tr = "Beyaz" if self._perspective == "w" else "Siyah"
        self._side_btn.setToolTip(f"Taraf Değiştir (Şu an: {side_tr})")

    @pyqtSlot(bool)
    def _apply_arrows_visible(self, visible: bool) -> None:
        self._arrows_visible = bool(visible)
        self._vis_btn.setText("Oklar: Açık" if self._arrows_visible else "Oklar: Gizli")
        self._vis_btn.setObjectName("pillNeutralOn" if self._arrows_visible else "pillOff")
        self._repolish(self._vis_btn)

    @pyqtSlot(bool)
    def _apply_live_watching(self, active: bool) -> None:
        self._live_watching = bool(active)
        self._live_btn.setText("Canlı: Açık" if self._live_watching else "Canlı: Duraklat")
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

    @pyqtSlot(bool, str)
    def _apply_board_status(self, ready: bool, detail: str) -> None:
        self._board_ready = bool(ready)
        self._refresh_accent_dot()
        if detail:
            self._sub_status_label.setText(detail)
            self._sub_status_label.setStyleSheet("color: #a1a1aa; font-size: 11px;")
            if self._card.layout() is not None:
                self._card.layout().activate()
            self.adjustSize()
        elif not ready:
            self._sub_status_label.setText("Tahta seçilmedi")
            self._sub_status_label.setStyleSheet("color: #fbbf24; font-size: 11px;")
            if self._card.layout() is not None:
                self._card.layout().activate()
            self.adjustSize()

    @pyqtSlot(bool, int, str, bool)
    def _apply_game_info(self, turn_white: bool, ply: int, message: str, is_error: bool) -> None:
        if message:
            self._sub_status_label.setText(message)
            color = "#f87171" if is_error else "#a1a1aa"
            self._sub_status_label.setStyleSheet(f"color: {color}; font-size: 11px;")
        else:
            turn_tr = "Beyaz" if turn_white else "Siyah"
            self._sub_status_label.setText(f"Sıra: {turn_tr}")
            self._sub_status_label.setStyleSheet("color: #a1a1aa; font-size: 11px;")
        if self._card.layout() is not None:
            self._card.layout().activate()
        self.adjustSize()

    @pyqtSlot(bool)
    def _apply_detecting(self, busy: bool) -> None:
        self._auto_btn.setEnabled(not busy)
        self._manual_btn.setEnabled(not busy)
        self._auto_btn.setText("Aranıyor..." if busy else "Otomatik Bul")

    @pyqtSlot(bool)
    def _apply_permission(self, ok: bool) -> None:
        self._screen_perm_ok = bool(ok)
        self._refresh_permission_strip()

    @pyqtSlot(bool)
    def _apply_accessibility(self, ok: bool) -> None:
        self._ax_perm_ok = bool(ok)
        self._refresh_permission_strip()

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
