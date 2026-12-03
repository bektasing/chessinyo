"""Phase 1.5 GUI runner: always-on-top side control panel, manual calibration, and arrow overlay."""

from __future__ import annotations

import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Sequence

import chess
from PyQt6.QtCore import QObject, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication, QMessageBox

from board_detector import (
    DEFAULT_CONFIG_PATH,
    BoardDetector,
    BoardRegion,
    ScreenInfo,
    has_screen_recording_permission,
    load_board_config,
    save_board_config,
)
from control_panel import BoardCalibrationOverlay, ControlPanel
from engine import DEFAULT_MULTIPV, DEFAULT_TIME_LIMIT, MoveSuggestion, StockfishEngine
from overlay import ArrowOverlay, suggestions_to_arrows


def parse_user_move(board: chess.Board, raw_text: str) -> chess.Move:
    """Parse either SAN (e.g. 'e4', 'Nf3', 'O-O') or UCI (e.g. 'e2e4', 'g1f3') move."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Boş hamle girişi.")

    san_candidate = text.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    try:
        return board.parse_san(san_candidate)
    except ValueError:
        pass

    try:
        uci_move = chess.Move.from_uci(text.lower())
    except ValueError as exc:
        raise ValueError(f"Geçersiz hamle: '{text}'") from exc

    if uci_move not in board.legal_moves:
        raise ValueError(f"Yasal değil: '{text}'")
    return uci_move


def _match_screen(x: float, y: float, width: float, height: float, screens: Sequence[ScreenInfo]) -> Optional[ScreenInfo]:
    """Find the Qt screen containing the center of the selected logical rectangle."""
    if not screens:
        return None
    cx = x + width * 0.5
    cy = y + height * 0.5
    for scr in screens:
        if scr.left <= cx <= scr.left + scr.width and scr.top <= cy <= scr.top + scr.height:
            return scr
    return screens[0]


class AppController(QObject):
    """Coordinates Stockfish analysis, board detection/calibration, config.json, overlay, and side panel."""

    _auto_detect_finished = pyqtSignal(object, bool)  # Optional[BoardRegion], user_triggered

    def __init__(
        self,
        overlay: ArrowOverlay,
        panel: ControlPanel,
        calibration: BoardCalibrationOverlay,
        detector: BoardDetector,
        engine: StockfishEngine,
        qt_screens: Sequence[ScreenInfo],
        config_path: Path = DEFAULT_CONFIG_PATH,
    ) -> None:
        super().__init__()
        self.overlay = overlay
        self.panel = panel
        self.calibration = calibration
        self.detector = detector
        self.engine = engine
        self.qt_screens: List[ScreenInfo] = list(qt_screens)
        self.config_path = config_path

        self.board = chess.Board()
        self.perspective: str = "w"
        self.arrows_visible: bool = True
        self.region: Optional[BoardRegion] = None
        self.last_suggestions: List[MoveSuggestion] = []

        self._state_lock = threading.Lock()
        self._analysis_seq: int = 0
        self._detecting: bool = False
        self._shutting_down: bool = False
        self._stop_event = threading.Event()

        self._analysis_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stockfish-worker")
        self._detect_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-detect")

        self._connect_signals()

    def _connect_signals(self) -> None:
        self.panel.auto_detect_requested.connect(lambda: self.trigger_auto_detect(user_triggered=True))
        self.panel.manual_select_requested.connect(self.start_manual_calibration)
        self.panel.perspective_changed.connect(self.on_perspective_changed)
        self.panel.arrows_visibility_toggled.connect(self.on_visibility_toggled)
        self.panel.new_game_requested.connect(self.on_new_game)
        self.panel.undo_requested.connect(self.on_undo)
        self.panel.move_submitted.connect(self.on_move_submitted)
        self.panel.panel_closed.connect(self.shutdown)

        self.calibration.region_selected.connect(self.on_calibration_selected)
        self.calibration.cancelled.connect(self.on_calibration_cancelled)

        self._auto_detect_finished.connect(self._on_auto_detect_finished)

    def start(self) -> None:
        """Initialize permission indicator, load saved config.json, and start initial analysis."""
        perm_ok = has_screen_recording_permission()
        self.panel.set_screen_permission_ok(perm_ok)

        saved_region, saved_perspective = load_board_config(
            config_path=self.config_path,
            qt_screens=self.qt_screens,
        )
        with self._state_lock:
            self.perspective = saved_perspective
            self.region = saved_region

        self.panel.set_perspective(saved_perspective)
        self.panel.set_arrows_visible(self.arrows_visible)
        self.overlay.set_arrows_visible(self.arrows_visible)

        if saved_region is not None:
            self.overlay.cover_board_monitor(saved_region)
            self.panel.set_board_status(True)
            self._update_game_info()
            self.schedule_analysis()
        else:
            self.panel.set_board_status(False)
            self._update_game_info()
            if perm_ok:
                # Non-blocking initial auto-detect attempt on first launch
                self.trigger_auto_detect(user_triggered=False)

    # --- Board detection & calibration ---

    @pyqtSlot()
    def trigger_auto_detect(self, user_triggered: bool = True) -> None:
        if self._detecting or self._shutting_down:
            return

        perm_ok = has_screen_recording_permission()
        self.panel.set_screen_permission_ok(perm_ok)
        if not perm_ok:
            if user_triggered:
                self.panel.set_game_info(
                    self.board.turn == chess.WHITE,
                    self.board.ply(),
                    message="Ekran Kaydı izni yok — Elle Seç'i kullanın.",
                    is_error=True,
                )
            return

        self._detecting = True
        self.panel.set_detecting(True)
        # Briefly hide arrows so existing arrows don't affect screen detection
        self.overlay.set_arrows_visible(False)

        # Give Qt one tick to repaint hidden overlay before capturing
        QTimer.singleShot(60, lambda: self._detect_executor.submit(self._run_detect_worker, user_triggered))

    def _run_detect_worker(self, user_triggered: bool) -> None:
        region: Optional[BoardRegion] = None
        if not self._stop_event.is_set():
            try:
                region = self.detector.detect()
            except Exception:
                region = None
        if not self._stop_event.is_set():
            self._auto_detect_finished.emit(region, user_triggered)

    @pyqtSlot(object, bool)
    def _on_auto_detect_finished(self, region: Optional[BoardRegion], user_triggered: bool) -> None:
        self._detecting = False
        self.panel.set_detecting(False)
        self.overlay.set_arrows_visible(self.arrows_visible)

        if region is not None:
            self._apply_board_region(region, save=True)
            return

        with self._state_lock:
            has_existing = self.region is not None

        if not has_existing:
            self.panel.set_board_status(False)
        if user_triggered:
            self.panel.set_game_info(
                self.board.turn == chess.WHITE,
                self.board.ply(),
                message="Tahta bulunamadı — Elle Seç'i deneyin.",
                is_error=True,
            )

    @pyqtSlot()
    def start_manual_calibration(self) -> None:
        if self._shutting_down:
            return
        self.overlay.set_arrows_visible(False)
        self.panel.hide()
        self.calibration.start_calibration()

    @pyqtSlot(float, float, float, float)
    def on_calibration_selected(self, x: float, y: float, width: float, height: float) -> None:
        screen = _match_screen(x, y, width, height, self.qt_screens)
        region = BoardRegion.from_logical_rect(x=x, y=y, width=width, height=height, screen=screen)
        self.panel.show()
        self.panel.raise_()
        self.overlay.set_arrows_visible(self.arrows_visible)
        self._apply_board_region(region, save=True)

    @pyqtSlot()
    def on_calibration_cancelled(self) -> None:
        self.panel.show()
        self.panel.raise_()
        self.overlay.set_arrows_visible(self.arrows_visible)

    def _apply_board_region(self, region: BoardRegion, save: bool = True) -> None:
        with self._state_lock:
            self.region = region
            perspective = self.perspective
            has_suggestions = bool(self.last_suggestions)

        if save:
            try:
                save_board_config(region, perspective=perspective, config_path=self.config_path)
            except OSError:
                pass

        self.overlay.cover_board_monitor(region)
        self.panel.set_board_status(True)
        self._update_game_info()

        if has_suggestions:
            self._refresh_overlay_from_cache()
        else:
            self.schedule_analysis()

    # --- Perspective, visibility & game actions ---

    @pyqtSlot(str)
    def on_perspective_changed(self, perspective: str) -> None:
        with self._state_lock:
            self.perspective = perspective
            region = self.region

        if region is not None:
            try:
                save_board_config(region, perspective=perspective, config_path=self.config_path)
            except OSError:
                pass

        self._refresh_overlay_from_cache()

    @pyqtSlot(bool)
    def on_visibility_toggled(self, visible: bool) -> None:
        self.arrows_visible = bool(visible)
        self.overlay.set_arrows_visible(self.arrows_visible)

    @pyqtSlot()
    def on_new_game(self) -> None:
        with self._state_lock:
            self.board.reset()
            self.last_suggestions = []
        self._update_game_info()
        self.schedule_analysis()

    @pyqtSlot()
    def on_undo(self) -> None:
        with self._state_lock:
            if not self.board.move_stack:
                turn_white = self.board.turn == chess.WHITE
                ply = self.board.ply()
                self.panel.set_game_info(turn_white, ply, message="Geri alınacak hamle yok.", is_error=False)
                return
            self.board.pop()
            self.last_suggestions = []
        self._update_game_info()
        self.schedule_analysis()

    @pyqtSlot(str)
    def on_move_submitted(self, raw_move: str) -> None:
        with self._state_lock:
            try:
                move = parse_user_move(self.board, raw_move)
                self.board.push(move)
            except ValueError as exc:
                self.panel.set_game_info(
                    self.board.turn == chess.WHITE,
                    self.board.ply(),
                    message=str(exc),
                    is_error=True,
                )
                return

        self._update_game_info()
        self.schedule_analysis()

    # --- Background Stockfish analysis ---

    def schedule_analysis(self) -> None:
        if self._shutting_down:
            return

        with self._state_lock:
            self._analysis_seq += 1
            seq = self._analysis_seq
            board_snapshot = self.board.copy(stack=False)
            has_region = self.region is not None

        if board_snapshot.is_game_over():
            with self._state_lock:
                self.last_suggestions = []
            self.overlay.clear_arrows()
            self.panel.set_game_info(
                board_snapshot.turn == chess.WHITE,
                board_snapshot.ply(),
                message=f"Oyun bitti ({board_snapshot.result()})",
                is_error=False,
            )
            return

        if not has_region:
            self.overlay.clear_arrows()
            return

        self._analysis_executor.submit(self._run_analysis_job, seq, board_snapshot)

    def _run_analysis_job(self, seq: int, board_snapshot: chess.Board) -> None:
        if self._stop_event.is_set():
            return
        try:
            suggestions = self.engine.analyze(
                board_snapshot,
                time_limit=DEFAULT_TIME_LIMIT,
                multipv=DEFAULT_MULTIPV,
            )
        except Exception as exc:
            if not self._stop_event.is_set():
                self.panel.set_game_info(
                    board_snapshot.turn == chess.WHITE,
                    board_snapshot.ply(),
                    message=f"Motor hatası: {exc}",
                    is_error=True,
                )
            return

        with self._state_lock:
            if seq != self._analysis_seq or self._stop_event.is_set():
                return
            self.last_suggestions = suggestions
            region = self.region
            perspective = self.perspective

        if region is not None and suggestions:
            arrows = suggestions_to_arrows(suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

    def _refresh_overlay_from_cache(self) -> None:
        with self._state_lock:
            region = self.region
            perspective = self.perspective
            suggestions = list(self.last_suggestions)

        if region is not None and suggestions:
            arrows = suggestions_to_arrows(suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        elif region is None:
            self.overlay.clear_arrows()

    def _update_game_info(self) -> None:
        with self._state_lock:
            turn_white = self.board.turn == chess.WHITE
            ply = self.board.ply()
        self.panel.set_game_info(turn_white, ply)

    # --- Clean shutdown ---

    @pyqtSlot()
    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._stop_event.set()

        self.calibration.hide()
        self.overlay.clear_arrows()
        self._analysis_executor.shutdown(wait=False, cancel_futures=True)
        self._detect_executor.shutdown(wait=False, cancel_futures=True)
        self.engine.close()
        self.overlay.request_quit()


def _collect_qt_screens(app: QApplication) -> List[ScreenInfo]:
    return [
        ScreenInfo(
            left=scr.geometry().x(),
            top=scr.geometry().y(),
            width=scr.geometry().width(),
            height=scr.geometry().height(),
            device_pixel_ratio=float(scr.devicePixelRatio()),
        )
        for scr in app.screens()
    ]


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Chessinyo")

    qt_screens = _collect_qt_screens(app)
    primary = app.primaryScreen()
    dpr = float(primary.devicePixelRatio()) if primary is not None else 1.0

    try:
        engine = StockfishEngine(time_limit=DEFAULT_TIME_LIMIT, multipv=DEFAULT_MULTIPV)
        engine.start()
    except Exception as exc:
        print(f"[Hata] Stockfish başlatılamadı: {exc}", file=sys.stderr)
        QMessageBox.critical(None, "Chessinyo — Motor Hatası", str(exc))
        return 1

    detector = BoardDetector(device_pixel_ratio=dpr, qt_screens=qt_screens)
    overlay = ArrowOverlay()
    panel = ControlPanel()
    calibration = BoardCalibrationOverlay()

    controller = AppController(
        overlay=overlay,
        panel=panel,
        calibration=calibration,
        detector=detector,
        engine=engine,
        qt_screens=qt_screens,
    )

    overlay.show()
    panel.show()
    panel.raise_()
    controller.start()

    # Handle Ctrl+C gracefully if launched from terminal
    def _handle_sigint(_signum, _frame) -> None:
        controller.shutdown()

    signal.signal(signal.SIGINT, _handle_sigint)
    sig_timer = QTimer()
    sig_timer.setInterval(200)
    sig_timer.timeout.connect(lambda: None)
    sig_timer.start()

    exit_code = app.exec()
    controller.shutdown()
    return int(exit_code)


if __name__ == "__main__":
    raise SystemExit(main())
