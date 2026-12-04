"""Phase 4 GUI runner: aggressive/show mode, clean modern panel, live Visual-FEN watcher, and global hotkeys."""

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
    load_full_config,
    save_app_config,
)
from control_panel import BoardCalibrationOverlay, ControlPanel
from engine import (
    DEFAULT_MULTIPV,
    DEFAULT_PLAY_STYLE,
    DEFAULT_SPEED_PROFILE,
    DEFAULT_TIME_LIMIT,
    MoveSuggestion,
    StockfishEngine,
    normalize_play_style,
    normalize_speed_profile,
)
from hotkeys import GlobalHotkeyManager, has_accessibility_permission
from move_watcher import DEFAULT_POLL_INTERVAL, MoveWatcher, WatcherEvent
from overlay import ArrowOverlay, suggestions_to_arrows
from piece_recognizer import DEFAULT_TEMPLATES_PATH, PieceRecognizer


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
    """Coordinates live move watching, Stockfish analysis, calibration, config.json, overlay, and panel."""

    _auto_detect_finished = pyqtSignal(object, bool)  # Optional[BoardRegion], user_triggered
    _watcher_event_received = pyqtSignal(object)      # WatcherEvent

    def __init__(
        self,
        overlay: ArrowOverlay,
        panel: ControlPanel,
        calibration: BoardCalibrationOverlay,
        detector: BoardDetector,
        engine: StockfishEngine,
        qt_screens: Sequence[ScreenInfo],
        config_path: Path = DEFAULT_CONFIG_PATH,
        templates_path: Path = DEFAULT_TEMPLATES_PATH,
        start_watcher: bool = True,
        start_hotkeys: bool = True,
    ) -> None:
        super().__init__()
        self.overlay = overlay
        self.panel = panel
        self.calibration = calibration
        self.detector = detector
        self.engine = engine
        self.qt_screens: List[ScreenInfo] = list(qt_screens)
        self.config_path = config_path
        self._auto_start_watcher = start_watcher
        self._auto_start_hotkeys = start_hotkeys

        self.board = chess.Board()
        self.perspective: str = "w"
        self.speed_profile: str = DEFAULT_SPEED_PROFILE
        self.play_style: str = DEFAULT_PLAY_STYLE
        self.arrows_visible: bool = True
        self.live_watching: bool = True
        self.region: Optional[BoardRegion] = None
        self.last_suggestions: List[MoveSuggestion] = []
        self._last_suggestions_fen: Optional[str] = None

        self._state_lock = threading.Lock()
        self._analysis_seq: int = 0
        self._detecting: bool = False
        self._shutting_down: bool = False
        self._stop_event = threading.Event()

        self._analysis_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stockfish-worker")
        self._detect_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-detect")

        self.recognizer = PieceRecognizer(templates_path=templates_path)
        self.watcher = MoveWatcher(
            detector=self.detector,
            on_event=self._emit_watcher_event,
            recognizer=self.recognizer,
            poll_interval=DEFAULT_POLL_INTERVAL,
            get_fallback_arrows=self._get_fallback_arrows,
        )
        self.hotkeys = GlobalHotkeyManager()

        self._connect_signals()

    def _get_fallback_arrows(self):
        """Return visible arrows ONLY when OS capture exclusion (NSWindowSharingNone) is inactive."""
        if self.overlay.is_excluded_from_capture:
            return []
        return self.overlay.get_visible_arrows()

    def _emit_watcher_event(self, event: WatcherEvent) -> None:
        if not self._stop_event.is_set():
            self._watcher_event_received.emit(event)

    def _emit_watcher_moves(self, moves: Sequence[chess.Move]) -> None:
        """Convenience helper for tests and direct move injection."""
        if not self._stop_event.is_set() and moves:
            self._watcher_event_received.emit(WatcherEvent(kind="moves", moves=tuple(moves)))

    @staticmethod
    def _color_for_perspective(perspective: str) -> chess.Color:
        return chess.WHITE if perspective == "w" else chess.BLACK

    def _connect_signals(self) -> None:
        self.panel.auto_detect_requested.connect(lambda: self.trigger_auto_detect(user_triggered=True))
        self.panel.manual_select_requested.connect(self.start_manual_calibration)
        self.panel.perspective_changed.connect(self.on_perspective_changed)
        self.panel.arrows_visibility_toggled.connect(self.on_visibility_toggled)
        self.panel.live_watching_toggled.connect(self.on_live_watching_toggled)
        self.panel.play_style_changed.connect(self.on_play_style_changed)
        self.panel.speed_profile_changed.connect(self.on_speed_profile_changed)
        self.panel.new_game_requested.connect(self.on_new_game)
        self.panel.panel_closed.connect(self.shutdown)

        self.calibration.region_selected.connect(self.on_calibration_selected)
        self.calibration.cancelled.connect(self.on_calibration_cancelled)

        self.hotkeys.toggle_arrows_requested.connect(self._on_hotkey_toggle_arrows)
        self.hotkeys.redetect_requested.connect(lambda: self.trigger_auto_detect(user_triggered=True))
        self.hotkeys.new_game_requested.connect(self.on_new_game)
        self.hotkeys.toggle_live_requested.connect(self._on_hotkey_toggle_live)

        self._auto_detect_finished.connect(self._on_auto_detect_finished)
        self._watcher_event_received.connect(self._on_watcher_event)

    def _persist_config(self) -> None:
        with self._state_lock:
            region = self.region
            perspective = self.perspective
            speed_profile = self.speed_profile
            play_style = self.play_style
        try:
            save_app_config(
                region=region,
                perspective=perspective,
                speed_profile=speed_profile,
                play_style=play_style,
                config_path=self.config_path,
            )
        except OSError:
            pass

    def start(self) -> None:
        """Initialize permissions, load config.json, start global hotkeys & watcher, and analyze."""
        perm_ok = has_screen_recording_permission()
        self.panel.set_screen_permission_ok(perm_ok)

        if self._auto_start_hotkeys:
            hotkeys_ok = self.hotkeys.start()
            self.panel.set_accessibility_permission_ok(hotkeys_ok or has_accessibility_permission())
        else:
            self.panel.set_accessibility_permission_ok(has_accessibility_permission())

        cfg = load_full_config(
            config_path=self.config_path,
            qt_screens=self.qt_screens,
        )
        saved_region = cfg.region
        saved_perspective = cfg.perspective
        saved_speed = normalize_speed_profile(cfg.speed_profile)
        saved_style = normalize_play_style(cfg.play_style)

        self.engine.set_speed_profile(saved_speed)
        self.engine.set_play_style(saved_style)

        with self._state_lock:
            self.perspective = saved_perspective
            self.speed_profile = saved_speed
            self.play_style = saved_style
            self.region = saved_region

        self.panel.set_perspective(saved_perspective)
        self.panel.set_play_style(saved_style)
        self.panel.set_speed_profile(saved_speed)
        self.panel.set_arrows_visible(self.arrows_visible)
        self.panel.set_live_watching(self.live_watching)
        self.overlay.set_arrows_visible(self.arrows_visible)

        self.watcher.set_perspective(saved_perspective, reset_reference=True)
        self.watcher.sync_board(self.board, reset_reference=True)
        self.watcher.set_paused(not self.live_watching)

        if saved_region is not None:
            self.overlay.cover_board_monitor(saved_region)
            self.panel.set_board_status(True)
            self.watcher.set_region(saved_region, reset_reference=True)
            if self._auto_start_watcher:
                self.watcher.start()
            self._update_game_info()
            self.schedule_analysis()
        else:
            self.panel.set_board_status(False)
            if self._auto_start_watcher:
                self.watcher.start()
            self._update_game_info()
            if perm_ok:
                self.trigger_auto_detect(user_triggered=False)

    # --- Live watcher move callback ---

    @pyqtSlot(object)
    def _on_watcher_event(self, event: WatcherEvent) -> None:
        if self._shutting_down or event is None:
            return

        if event.kind == "moves":
            if not event.moves:
                return
            applied = 0
            with self._state_lock:
                for move in event.moves:
                    if move not in self.board.legal_moves:
                        break
                    self.board.push(move)
                    applied += 1
                if applied == 0:
                    return
                self.last_suggestions = []
                self._last_suggestions_fen = None
            self._update_game_info()
            self.schedule_analysis()
            return

        if event.kind == "new_game":
            new_persp = event.perspective if event.perspective in ("w", "b") else self.perspective
            with self._state_lock:
                # Idempotency guard: never re-trigger new_game / cancel Stockfish if already at ply 0 & same side
                if self.board.ply() == 0 and self.perspective == new_persp:
                    return
                self.board = chess.Board()
                self.perspective = new_persp
                self.last_suggestions = []
                self._last_suggestions_fen = None
                region = self.region

            self.panel.set_perspective(new_persp)
            if region is not None:
                self._persist_config()
            self._update_game_info()
            self.schedule_analysis()
            return

        if event.kind == "resync_fen" and event.board is not None:
            with self._state_lock:
                if (
                    event.board.board_fen() == self.board.board_fen()
                    and event.board.turn == self.board.turn
                ):
                    return
                self.board = event.board.copy(stack=False)
                self.last_suggestions = []
                self._last_suggestions_fen = None
            self._update_game_info()
            self.schedule_analysis()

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
        self.watcher.set_paused(True)
        self.overlay.set_arrows_visible(False)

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
        self.watcher.set_paused(not self.live_watching)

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
        self.watcher.set_paused(True)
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
        self.watcher.set_paused(not self.live_watching)

    @pyqtSlot()
    def on_calibration_cancelled(self) -> None:
        self.panel.show()
        self.panel.raise_()
        self.overlay.set_arrows_visible(self.arrows_visible)
        self.watcher.set_paused(not self.live_watching)

    def _apply_board_region(self, region: BoardRegion, save: bool = True) -> None:
        with self._state_lock:
            self.region = region
            perspective = self.perspective
            board_snap = self.board.copy(stack=False)
            same_pos_cached = (
                bool(self.last_suggestions)
                and self._last_suggestions_fen == board_snap.board_fen()
            )
            users_turn = board_snap.turn == self._color_for_perspective(perspective)

        if save:
            self._persist_config()

        self.overlay.cover_board_monitor(region)
        self.watcher.set_region(region, reset_reference=True)
        self.watcher.sync_board(board_snap, reset_reference=True)
        if self._auto_start_watcher:
            self.watcher.start()

        self.panel.set_board_status(True)
        self._update_game_info()

        if not users_turn:
            self.overlay.clear_arrows()
        elif same_pos_cached:
            self._refresh_overlay_from_cache()
        else:
            self.schedule_analysis()

    # --- Perspective, visibility, live-watching & game actions ---

    @pyqtSlot(str)
    def on_perspective_changed(self, perspective: str) -> None:
        with self._state_lock:
            self.perspective = perspective
            region = self.region
            board_snap = self.board.copy(stack=False)
            same_pos_cached = (
                bool(self.last_suggestions)
                and self._last_suggestions_fen == board_snap.board_fen()
            )
            users_turn = board_snap.turn == self._color_for_perspective(perspective)

        if region is not None:
            self._persist_config()

        self.watcher.set_perspective(perspective, reset_reference=True)
        self._update_game_info()

        if not users_turn:
            # Invalidate any in-flight engine job and hide arrows while waiting for opponent
            with self._state_lock:
                self._analysis_seq += 1
            self.overlay.clear_arrows()
        elif same_pos_cached:
            self._refresh_overlay_from_cache()
        else:
            self.schedule_analysis()

    @pyqtSlot(bool)
    def on_visibility_toggled(self, visible: bool) -> None:
        self.arrows_visible = bool(visible)
        self.overlay.set_arrows_visible(self.arrows_visible)

    @pyqtSlot(bool)
    def on_live_watching_toggled(self, active: bool) -> None:
        self.live_watching = bool(active)
        self.watcher.set_paused(not self.live_watching)

    @pyqtSlot(str)
    def on_play_style_changed(self, style: str) -> None:
        norm = normalize_play_style(style)
        with self._state_lock:
            self.play_style = norm
            self.last_suggestions = []
            self._last_suggestions_fen = None
            has_region = self.region is not None
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
        self.engine.set_play_style(norm)
        self._persist_config()
        if has_region and users_turn:
            self.schedule_analysis()

    @pyqtSlot(str)
    def on_speed_profile_changed(self, profile: str) -> None:
        norm = normalize_speed_profile(profile)
        with self._state_lock:
            self.speed_profile = norm
            has_region = self.region is not None
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
        self.engine.set_speed_profile(norm)
        self._persist_config()
        if has_region and users_turn:
            self.schedule_analysis()

    @pyqtSlot()
    def _on_hotkey_toggle_arrows(self) -> None:
        next_vis = not self.arrows_visible
        self.panel.set_arrows_visible(next_vis)
        self.on_visibility_toggled(next_vis)

    @pyqtSlot()
    def _on_hotkey_toggle_live(self) -> None:
        next_live = not self.live_watching
        self.panel.set_live_watching(next_live)
        self.on_live_watching_toggled(next_live)

    @pyqtSlot()
    def on_new_game(self) -> None:
        with self._state_lock:
            self.board.reset()
            self.last_suggestions = []
            self._last_suggestions_fen = None
            board_snap = self.board.copy(stack=False)

        # Immediately take a fresh screen reference frame for the new game
        self.watcher.sync_board(board_snap, reset_reference=True)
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
            self._last_suggestions_fen = None
            board_snap = self.board.copy(stack=False)

        self.watcher.sync_board(board_snap, reset_reference=True)
        self._update_game_info()
        self.schedule_analysis()

    @pyqtSlot(str)
    def on_move_submitted(self, raw_move: str) -> None:
        with self._state_lock:
            try:
                move = parse_user_move(self.board, raw_move)
                self.board.push(move)
                self.last_suggestions = []
                self._last_suggestions_fen = None
                board_snap = self.board.copy(stack=False)
            except ValueError as exc:
                self.panel.set_game_info(
                    self.board.turn == chess.WHITE,
                    self.board.ply(),
                    message=str(exc),
                    is_error=True,
                )
                return

        self.watcher.sync_board(board_snap, reset_reference=True)
        self._update_game_info()
        self.schedule_analysis()

    # --- Background Stockfish analysis (Smart Turn-Based Blitz Flow) ---

    def schedule_analysis(self) -> None:
        if self._shutting_down:
            return

        with self._state_lock:
            self._analysis_seq += 1
            seq = self._analysis_seq
            board_snapshot = self.board.copy(stack=False)
            has_region = self.region is not None
            user_color = self._color_for_perspective(self.perspective)

        if board_snapshot.is_game_over():
            with self._state_lock:
                self.last_suggestions = []
                self._last_suggestions_fen = None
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

        # Blitz rule: show arrows ONLY on the user's turn; hide immediately on opponent's turn
        if board_snapshot.turn != user_color:
            self.overlay.clear_arrows()
            return

        self._analysis_executor.submit(self._run_analysis_job, seq, board_snapshot)

    def _run_analysis_job(self, seq: int, board_snapshot: chess.Board) -> None:
        if self._stop_event.is_set():
            return
        try:
            suggestions = self.engine.analyze(
                board_snapshot,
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
            user_color = self._color_for_perspective(self.perspective)
            if self.board.turn != user_color:
                self.overlay.clear_arrows()
                return
            self.last_suggestions = suggestions
            self._last_suggestions_fen = board_snapshot.board_fen()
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
            users_turn = self.board.turn == self._color_for_perspective(perspective)

        if region is not None and users_turn and suggestions:
            arrows = suggestions_to_arrows(suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

    def _update_game_info(self) -> None:
        with self._state_lock:
            turn_white = self.board.turn == chess.WHITE
            ply = self.board.ply()
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
            has_region = self.region is not None

        turn_tr = "Beyaz" if turn_white else "Siyah"
        if not has_region:
            msg = "Tahta seçilmedi"
        elif users_turn:
            msg = f"Sıra sizde · {turn_tr}"
        else:
            msg = f"Rakip bekleniyor · {turn_tr}"
        self.panel.set_game_info(turn_white, ply, message=msg, is_error=False)

    # --- Clean shutdown ---

    @pyqtSlot()
    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._stop_event.set()

        self.hotkeys.stop()
        self.watcher.stop()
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
