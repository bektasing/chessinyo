"""Main Chessinyo GUI application controller, Stockfish setup protection, and entrypoint."""

from __future__ import annotations

import random
import signal
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import chess
from PyQt6.QtCore import QObject, QTimer, QUrl, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QDesktopServices, QIcon
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .board_detector import (
    BoardDetector,
    BoardRegion,
    ScreenInfo,
    has_screen_recording_permission,
    is_valid_chessboard_frame,
    load_full_config,
    save_app_config,
)
from .control_panel import BoardCalibrationOverlay, ControlPanel
from .engine import (
    DEFAULT_HUMAN_MODE,
    DEFAULT_MULTIPV,
    DEFAULT_PLAY_STYLE,
    DEFAULT_SPEED_PROFILE,
    DEFAULT_TIME_LIMIT,
    PIECE_VALUES,
    STOCKFISH_DOWNLOAD_URL,
    MoveSuggestion,
    StockfishEngine,
    gambit_book_suggestion,
    is_sane_chess_position,
    normalize_play_style,
    normalize_speed_profile,
    try_find_stockfish_path,
    validate_stockfish_binary,
)
from .gambit_book import get_gambit_move, get_gambit_side, get_gambit_statuses, normalize_fen
from .hotkeys import GlobalHotkeyManager, has_accessibility_permission
from .i18n import DEFAULT_LANGUAGE, normalize_language, tr
from .move_watcher import DEFAULT_POLL_INTERVAL, MoveWatcher, WatcherEvent
from .overlay import ArrowOverlay, suggestions_to_arrows
from .paths import get_config_path, get_templates_path
from .piece_recognizer import PieceRecognizer


SETUP_DIALOG_STYLE = """
QDialog {
    background-color: #121316;
    color: #f4f4f5;
}
QLabel#sfHeading {
    color: #f4f4f5;
    font-size: 15px;
    font-weight: 600;
}
QLabel#sfBody {
    color: #a1a1aa;
    font-size: 12px;
}
QLabel#sfError {
    color: #f87171;
    font-size: 11px;
    padding: 4px 0px;
}
QPushButton#primaryBtn {
    background-color: rgba(34, 197, 94, 34);
    border: 1px solid rgba(34, 197, 94, 110);
    color: #86efac;
    border-radius: 8px;
    padding: 7px 14px;
    font-size: 12px;
    font-weight: 600;
}
QPushButton#primaryBtn:hover {
    background-color: rgba(34, 197, 94, 52);
}
QPushButton#secondaryBtn {
    background-color: #1b1e24;
    border: 1px solid rgba(255, 255, 255, 20);
    color: #e4e4e7;
    border-radius: 8px;
    padding: 7px 12px;
    font-size: 12px;
    font-weight: 500;
}
QPushButton#secondaryBtn:hover {
    background-color: #252932;
}
"""


class StockfishSetupDialog(QDialog):
    """Graceful setup dialog shown when Stockfish cannot be auto-detected on startup."""

    def __init__(self, language: str = DEFAULT_LANGUAGE, parent=None) -> None:
        super().__init__(parent)
        self._lang: str = normalize_language(language)
        self.selected_path: Optional[str] = None
        self._build_ui()

    def _build_ui(self) -> None:
        self.setWindowTitle(tr("sf_title", self._lang))
        self.setStyleSheet(SETUP_DIALOG_STYLE)
        self.setMinimumWidth(440)
        self.setModal(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 18, 20, 18)
        layout.setSpacing(12)

        heading = QLabel(tr("sf_heading", self._lang))
        heading.setObjectName("sfHeading")
        layout.addWidget(heading)

        body_key = "sf_body_macos" if sys.platform == "darwin" else "sf_body_other"
        body = QLabel(tr(body_key, self._lang))
        body.setObjectName("sfBody")
        body.setWordWrap(True)
        layout.addWidget(body)

        self._error_label = QLabel("")
        self._error_label.setObjectName("sfError")
        self._error_label.setWordWrap(True)
        self._error_label.setVisible(False)
        layout.addWidget(self._error_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)

        self._browse_btn = QPushButton(tr("sf_btn_browse", self._lang))
        self._browse_btn.setObjectName("primaryBtn")
        self._browse_btn.clicked.connect(self._on_browse)
        btn_row.addWidget(self._browse_btn)

        self._download_btn = QPushButton(tr("sf_btn_download", self._lang))
        self._download_btn.setObjectName("secondaryBtn")
        self._download_btn.clicked.connect(self._on_download)
        btn_row.addWidget(self._download_btn)

        self._retry_btn = QPushButton(tr("sf_btn_retry", self._lang))
        self._retry_btn.setObjectName("secondaryBtn")
        self._retry_btn.clicked.connect(self._on_retry)
        btn_row.addWidget(self._retry_btn)

        btn_row.addStretch(1)

        self._quit_btn = QPushButton(tr("sf_btn_quit", self._lang))
        self._quit_btn.setObjectName("secondaryBtn")
        self._quit_btn.clicked.connect(self.reject)
        btn_row.addWidget(self._quit_btn)

        layout.addLayout(btn_row)

    def try_select_binary(self, candidate_path: str) -> bool:
        """Validate a user-chosen Stockfish binary path and accept the dialog if valid."""
        ok, detail = validate_stockfish_binary(candidate_path)
        if ok:
            self.selected_path = detail
            self._error_label.setVisible(False)
            self.accept()
            return True
        self._error_label.setText(tr("sf_invalid_binary", self._lang, error=detail))
        self._error_label.setVisible(True)
        self.adjustSize()
        return False

    def _on_browse(self) -> None:
        file_filter = "Executables (*.exe);;All Files (*)" if sys.platform == "win32" else "All Files (*)"
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            tr("sf_browse_title", self._lang),
            str(Path.home()),
            file_filter,
        )
        if chosen:
            self.try_select_binary(chosen)

    @staticmethod
    def _on_download() -> None:
        QDesktopServices.openUrl(QUrl(STOCKFISH_DOWNLOAD_URL))

    def _on_retry(self) -> None:
        found = try_find_stockfish_path(search_system=True)
        if found is not None:
            if self.try_select_binary(found):
                return
        self._error_label.setText(tr("sf_not_found_retry", self._lang))
        self._error_label.setVisible(True)
        self.adjustSize()


def resolve_stockfish_engine(
    config_path: Optional[Path] = None,
    prompt_if_missing: bool = True,
    search_system: bool = True,
    dialog_factory: Optional[Callable[[str], StockfishSetupDialog]] = None,
) -> Optional[StockfishEngine]:
    """Find and start Stockfish safely; if missing, prompt with StockfishSetupDialog and persist chosen path."""
    cfg_path = Path(config_path) if config_path is not None else get_config_path()
    cfg = load_full_config(config_path=cfg_path)

    candidate = try_find_stockfish_path(custom_path=cfg.stockfish_path, search_system=search_system)
    if candidate is not None:
        try:
            engine = StockfishEngine(
                stockfish_path=candidate,
                time_limit=DEFAULT_TIME_LIMIT,
                multipv=DEFAULT_MULTIPV,
            )
            engine.start()
            return engine
        except Exception:
            pass

    if not prompt_if_missing:
        return None

    dlg = dialog_factory(cfg.language) if dialog_factory is not None else StockfishSetupDialog(language=cfg.language)
    if dlg.exec() != int(QDialog.DialogCode.Accepted) or not dlg.selected_path:
        return None

    chosen_path = dlg.selected_path
    try:
        engine = StockfishEngine(
            stockfish_path=chosen_path,
            time_limit=DEFAULT_TIME_LIMIT,
            multipv=DEFAULT_MULTIPV,
        )
        engine.start()
    except Exception:
        return None

    try:
        save_app_config(
            region=cfg.region,
            perspective=cfg.perspective,
            speed_profile=cfg.speed_profile,
            play_style=cfg.play_style,
            language=cfg.language,
            stockfish_path=chosen_path,
            human_mode=cfg.human_mode,
            config_path=cfg_path,
            preserve_unspecified=False,
        )
    except OSError:
        pass

    return engine


def parse_user_move(board: chess.Board, raw_text: str) -> chess.Move:
    """Parse either SAN (e.g. 'e4', 'Nf3', 'O-O') or UCI (e.g. 'e2e4', 'g1f3') move."""
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty move input.")

    san_candidate = text.replace("0-0-0", "O-O-O").replace("0-0", "O-O")
    try:
        return board.parse_san(san_candidate)
    except ValueError:
        pass

    try:
        uci_move = chess.Move.from_uci(text.lower())
    except ValueError as exc:
        raise ValueError(f"Invalid move: '{text}'") from exc

    if uci_move not in board.legal_moves:
        raise ValueError(f"Illegal move: '{text}'")
    return uci_move


def filter_valid_user_suggestions(
    board: chess.Board,
    user_color: chess.Color,
    suggestions: Sequence[MoveSuggestion],
) -> List[MoveSuggestion]:
    """Enforce hard turn, piece-ownership, and legality guards before rendering any arrow.

    Every returned suggestion is guaranteed to satisfy:
    1. ``board.turn == user_color``
    2. ``board.piece_at(move.from_square)`` exists and belongs to ``user_color``
    3. ``move in board.legal_moves``
    """
    if board.turn != user_color or not is_sane_chess_position(board) or board.is_game_over():
        return []
    valid: List[MoveSuggestion] = []
    for sugg in suggestions:
        move = sugg.move
        piece = board.piece_at(move.from_square)
        if piece is None or piece.color != user_color:
            continue
        if move not in board.legal_moves:
            continue
        valid.append(sugg)
    return valid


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


# Complexity-based human arrow delay ranges in seconds
HUMAN_DELAY_BOOK: Tuple[float, float] = (0.3, 0.8)
HUMAN_DELAY_SIMPLE: Tuple[float, float] = (0.4, 0.9)
HUMAN_DELAY_NORMAL: Tuple[float, float] = (1.0, 2.2)
HUMAN_DELAY_COMPLEX: Tuple[float, float] = (2.0, 4.2)


def classify_position_complexity(
    board: chess.Board,
    suggestions: Sequence[MoveSuggestion],
    last_move_to: Optional[int] = None,
) -> str:
    """Classify a position into 'book', 'simple', 'normal', or 'complex' for natural delay timing."""
    primary = suggestions[0] if suggestions else None
    if primary is not None and primary.is_gambit_book:
        return "book"

    legal_count = board.legal_moves.count()
    if legal_count <= 1:
        return "simple"

    eff_last_to = last_move_to
    if eff_last_to is None and board.move_stack:
        eff_last_to = board.peek().to_square

    top_win_gap = primary.top_win_gap if primary is not None else None
    close_count = primary.close_candidate_count if primary is not None else 1

    # Obvious / simple: forced M1-M2, large Win% gap between 1st and 2nd move, or clear recapture
    if primary is not None and primary.kind == "mate" and primary.mate is not None and abs(primary.mate) <= 2:
        return "simple"
    if top_win_gap is not None and top_win_gap >= 12.0:
        return "simple"
    if primary is not None and primary.move in board.legal_moves and board.is_capture(primary.move):
        if eff_last_to is not None and primary.move.to_square == eff_last_to and close_count <= 2:
            return "simple"
        moved_piece = board.piece_at(primary.move.from_square)
        cap_piece = None if board.is_en_passant(primary.move) else board.piece_at(primary.move.to_square)
        moved_val = PIECE_VALUES.get(moved_piece.piece_type, 1) if moved_piece is not None else 1
        cap_val = 1 if board.is_en_passant(primary.move) else (
            PIECE_VALUES.get(cap_piece.piece_type, 1) if cap_piece is not None else 1
        )
        if cap_val >= 3 and cap_val >= moved_val and top_win_gap is not None and top_win_gap >= 6.0:
            return "simple"

    # Complex: many legal moves + multiple close candidates + middlegame piece tension
    non_pawn_pieces = sum(
        len(board.pieces(pt, c))
        for c in (chess.WHITE, chess.BLACK)
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    capture_count = sum(1 for m in board.legal_moves if board.is_capture(m))
    if close_count >= 3 and legal_count >= 25:
        return "complex"
    if close_count >= 2 and legal_count >= 30 and non_pawn_pieces >= 10:
        return "complex"
    if close_count >= 2 and legal_count >= 22 and capture_count >= 4 and non_pawn_pieces >= 10:
        return "complex"

    return "normal"


def compute_human_arrow_delay(
    board: chess.Board,
    suggestions: Sequence[MoveSuggestion],
    last_move_to: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> float:
    """Return a randomized human-like delay in seconds based on position complexity."""
    tier = classify_position_complexity(board, suggestions, last_move_to=last_move_to)
    bounds = {
        "book": HUMAN_DELAY_BOOK,
        "simple": HUMAN_DELAY_SIMPLE,
        "normal": HUMAN_DELAY_NORMAL,
        "complex": HUMAN_DELAY_COMPLEX,
    }[tier]
    chooser = rng if rng is not None else random
    return chooser.uniform(bounds[0], bounds[1])


class AppController(QObject):
    """Coordinates live move watching, smart board visibility, Stockfish analysis, config, overlay, and Mini Bar."""

    _auto_detect_finished = pyqtSignal(object, bool)  # Optional[BoardRegion], user_triggered
    _watcher_event_received = pyqtSignal(object)      # WatcherEvent
    _analysis_finished = pyqtSignal(int, object, object)  # request_id, cache_key, list[MoveSuggestion]
    _analysis_failed = pyqtSignal(int, str)               # request_id, error_text

    def __init__(
        self,
        overlay: ArrowOverlay,
        panel: ControlPanel,
        calibration: BoardCalibrationOverlay,
        detector: BoardDetector,
        engine: StockfishEngine,
        qt_screens: Sequence[ScreenInfo],
        config_path: Optional[Path] = None,
        templates_path: Optional[Path] = None,
        start_watcher: bool = True,
        start_hotkeys: bool = True,
        verify_region_on_start: bool = True,
    ) -> None:
        super().__init__()
        self.overlay = overlay
        self.panel = panel
        self.calibration = calibration
        self.detector = detector
        self.engine = engine
        self.qt_screens: List[ScreenInfo] = list(qt_screens)
        self.config_path: Path = Path(config_path) if config_path is not None else get_config_path()
        self.templates_path: Path = Path(templates_path) if templates_path is not None else get_templates_path()
        self._auto_start_watcher = start_watcher
        self._auto_start_hotkeys = start_hotkeys
        self._verify_region_on_start = verify_region_on_start

        self.board = chess.Board()
        self.perspective: str = "w"
        self.speed_profile: str = DEFAULT_SPEED_PROFILE
        self.play_style: str = DEFAULT_PLAY_STYLE
        self.human_mode: bool = DEFAULT_HUMAN_MODE
        self.language: str = DEFAULT_LANGUAGE
        self.stockfish_path: Optional[str] = getattr(engine, "path", None)
        self.arrows_visible: bool = True
        self.live_watching: bool = True
        self.region: Optional[BoardRegion] = None
        self.board_visible: bool = False
        self.last_suggestions: List[MoveSuggestion] = []
        self._last_suggestions_key: Optional[tuple] = None
        self._human_position_cache: dict[tuple, List[MoveSuggestion]] = {}
        self.locked_gambit_id: Optional[str] = None
        self._locked_gambit_in_book: bool = True
        self._locked_gambit_note: str = ""

        self._state_lock = threading.Lock()
        self._analysis_cond = threading.Condition(self._state_lock)
        self._analysis_seq: int = 0
        self._pending_analysis: Optional[tuple[int, chess.Board, Optional[str], tuple, bool]] = None
        self._detecting: bool = False
        self._shutting_down: bool = False
        self._stop_event = threading.Event()

        self._analysis_thread = threading.Thread(
            target=self._analysis_worker_loop,
            name="stockfish-worker",
            daemon=True,
        )
        self._analysis_thread.start()
        self._detect_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="board-detect")

        self.recognizer = PieceRecognizer(templates_path=self.templates_path)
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
        """Return visible arrows ONLY when OS capture exclusion is inactive."""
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

    @staticmethod
    def _side_name_for_perspective(perspective: str) -> str:
        return "white" if perspective == "w" else "black"

    def _current_analysis_cache_key_unlocked(self, board: Optional[chess.Board] = None) -> tuple:
        target = board if board is not None else self.board
        return (
            normalize_fen(target),
            self.play_style,
            self.speed_profile,
            self.locked_gambit_id,
            self.human_mode,
        )

    def _store_human_cache_unlocked(self, cache_key: tuple, suggestions: Sequence[MoveSuggestion]) -> None:
        """Persist a committed Human Mode move choice for the current game (bounded LRU-style)."""
        if not suggestions:
            return
        if cache_key in self._human_position_cache:
            del self._human_position_cache[cache_key]
        elif len(self._human_position_cache) >= 64:
            oldest = next(iter(self._human_position_cache))
            del self._human_position_cache[oldest]
        self._human_position_cache[cache_key] = list(suggestions)

    def _lookup_human_cache_unlocked(self, cache_key: tuple) -> Optional[List[MoveSuggestion]]:
        if not self.human_mode:
            return None
        if self.last_suggestions and self._last_suggestions_key == cache_key:
            return list(self.last_suggestions)
        cached = self._human_position_cache.get(cache_key)
        return list(cached) if cached else None

    def _clear_locked_gambit_if_side_mismatch_unlocked(self) -> bool:
        """Clear locked_gambit_id if its color does not match current perspective. Caller holds _state_lock."""
        if self.locked_gambit_id is None:
            return False
        gambit_side = get_gambit_side(self.locked_gambit_id)
        player_side = self._side_name_for_perspective(self.perspective)
        if gambit_side is None or gambit_side != player_side:
            self.locked_gambit_id = None
            self._locked_gambit_in_book = True
            self._locked_gambit_note = ""
            self.last_suggestions = []
            self._last_suggestions_key = None
            return True
        return False

    def _connect_signals(self) -> None:
        self.panel.auto_detect_requested.connect(lambda: self.trigger_auto_detect(user_triggered=True))
        self.panel.manual_select_requested.connect(self.start_manual_calibration)
        self.panel.perspective_changed.connect(self.on_perspective_changed)
        self.panel.arrows_visibility_toggled.connect(self.on_visibility_toggled)
        self.panel.live_watching_toggled.connect(self.on_live_watching_toggled)
        self.panel.play_style_changed.connect(self.on_play_style_changed)
        self.panel.speed_profile_changed.connect(self.on_speed_profile_changed)
        self.panel.human_mode_toggled.connect(self.on_human_mode_changed)
        self.panel.language_changed.connect(self.on_language_changed)
        self.panel.new_game_requested.connect(self.on_new_game)
        self.panel.gambit_lock_changed.connect(self.on_gambit_lock_changed)
        self.panel.panel_closed.connect(self.shutdown)

        self.calibration.region_selected.connect(self.on_calibration_selected)
        self.calibration.cancelled.connect(self.on_calibration_cancelled)

        self.hotkeys.toggle_arrows_requested.connect(self._on_hotkey_toggle_arrows)
        self.hotkeys.redetect_requested.connect(lambda: self.trigger_auto_detect(user_triggered=True))
        self.hotkeys.new_game_requested.connect(self.on_new_game)
        self.hotkeys.toggle_live_requested.connect(self._on_hotkey_toggle_live)

        self._auto_detect_finished.connect(self._on_auto_detect_finished)
        self._watcher_event_received.connect(self._on_watcher_event)
        self._analysis_finished.connect(self._on_analysis_finished)
        self._analysis_failed.connect(self._on_analysis_failed)

    def _persist_config(self) -> None:
        with self._state_lock:
            region = self.region
            perspective = self.perspective
            speed_profile = self.speed_profile
            play_style = self.play_style
            human_mode = self.human_mode
            language = self.language
            sf_path = self.stockfish_path
        try:
            save_app_config(
                region=region,
                perspective=perspective,
                speed_profile=speed_profile,
                play_style=play_style,
                language=language,
                stockfish_path=sf_path,
                human_mode=human_mode,
                config_path=self.config_path,
                preserve_unspecified=False,
            )
        except OSError:
            pass

    def _capture_region_safe(self, region: BoardRegion):
        """Capture `region` once safely, returning BGR array or None on error."""
        try:
            frame = self.detector.capture_board(region)
            if frame is not None and frame.size > 0:
                return frame
        except Exception:
            pass
        return None

    def _check_region_currently_visible(self, region: BoardRegion) -> bool:
        """Capture `region` once and verify an actual 8x8 chessboard is on screen."""
        frame = self._capture_region_safe(region)
        return frame is not None and is_valid_chessboard_frame(frame)

    def start(self) -> None:
        """Initialize permissions, load config.json, verify board visibility, and sync immediately."""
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
        saved_human_mode = bool(cfg.human_mode)
        saved_lang = normalize_language(cfg.language)
        saved_sf = cfg.stockfish_path or self.stockfish_path

        self.engine.set_speed_profile(saved_speed)
        self.engine.set_play_style(saved_style)
        if hasattr(self.engine, "set_human_mode"):
            self.engine.set_human_mode(saved_human_mode)

        with self._state_lock:
            self.perspective = saved_perspective
            self.speed_profile = saved_speed
            self.play_style = saved_style
            self.human_mode = saved_human_mode
            self.language = saved_lang
            self.stockfish_path = saved_sf
            self.region = saved_region
            self.board_visible = False

        self.panel.set_language(saved_lang)
        self.calibration.set_language(saved_lang)
        self.panel.set_perspective(saved_perspective)
        self.panel.set_play_style(saved_style)
        self.panel.set_speed_profile(saved_speed)
        self.panel.set_human_mode(saved_human_mode)
        self.panel.set_arrows_visible(self.arrows_visible)
        self.panel.set_live_watching(self.live_watching)
        self.overlay.set_arrows_visible(self.arrows_visible)
        self.overlay.clear_arrows()

        self.watcher.set_perspective(saved_perspective, reset_reference=True)
        self.watcher.sync_board(self.board, reset_reference=True)
        self.watcher.set_paused(not self.live_watching)

        if saved_region is not None:
            self.overlay.cover_board_monitor(saved_region)

            # Smart visibility guard at startup: NEVER draw ghost arrows if no board is currently on screen!
            startup_frame = None
            visible_now = False
            if self._verify_region_on_start:
                if perm_ok:
                    startup_frame = self._capture_region_safe(saved_region)
                    visible_now = startup_frame is not None and is_valid_chessboard_frame(startup_frame)
            else:
                visible_now = True

            with self._state_lock:
                self.board_visible = visible_now

            self.watcher.set_region(
                saved_region,
                reset_reference=True,
                initially_visible=visible_now,
                force_sync=(not visible_now or startup_frame is None),
            )
            if visible_now:
                sync_event = self.watcher.force_sync_frame(startup_frame) if startup_frame is not None else None
                if self._auto_start_watcher:
                    self.watcher.start()
                if sync_event is not None:
                    self._on_watcher_event(sync_event)
                else:
                    self.panel.set_board_status(True)
                    self._update_game_info()
                    self.schedule_analysis()
            else:
                if self._auto_start_watcher:
                    self.watcher.start()
                self.overlay.clear_arrows()
                self.panel.set_board_status(False)
                self._update_game_info()
        else:
            self.panel.set_board_status(False)
            if self._auto_start_watcher:
                self.watcher.start()
            self._update_game_info()
            if perm_ok:
                self.trigger_auto_detect(user_triggered=False)

    # --- Live watcher event callback ---

    @pyqtSlot(object)
    def _on_watcher_event(self, event: WatcherEvent) -> None:
        if self._shutting_down or event is None:
            return

        if event.kind == "board_lost":
            with self._state_lock:
                self.board_visible = False
                self._analysis_seq += 1
                self._pending_analysis = None
            self.overlay.clear_arrows()
            self.panel.set_board_status(False)
            self._update_game_info()
            return

        if event.kind == "board_found":
            persp_changed = False
            with self._state_lock:
                self.board_visible = True
                if event.perspective in ("w", "b") and event.perspective != self.perspective:
                    self.perspective = event.perspective
                    persp_changed = True
                if event.board is not None and (
                    event.board.board_fen() != self.board.board_fen()
                    or event.board.turn != self.board.turn
                ):
                    self.board = event.board.copy(stack=False)
                    self.last_suggestions = []
                    self._last_suggestions_key = None
                self._clear_locked_gambit_if_side_mismatch_unlocked()
                board_snap = self.board.copy(stack=False)
                cache_key = self._current_analysis_cache_key_unlocked(board_snap)
                cached_human = self._lookup_human_cache_unlocked(cache_key)
                if cached_human is not None:
                    self.last_suggestions = cached_human
                    self._last_suggestions_key = cache_key
                same_pos_cached = (
                    bool(self.last_suggestions)
                    and self._last_suggestions_key == cache_key
                )
                users_turn = board_snap.turn == self._color_for_perspective(self.perspective)
                new_persp = self.perspective
            if persp_changed:
                self.panel.set_perspective(new_persp)
                self._persist_config()
            self.panel.set_board_status(True)
            self._update_game_info()
            if not users_turn:
                with self._state_lock:
                    self._analysis_seq += 1
                    self._pending_analysis = None
                self.overlay.clear_arrows()
            elif same_pos_cached and not event.force_analyze:
                self._refresh_overlay_from_cache()
            else:
                self.schedule_analysis()
            return

        if event.kind == "moves":
            if not event.moves:
                return
            applied = 0
            with self._state_lock:
                self.board_visible = True
                for move in event.moves:
                    if move not in self.board.legal_moves:
                        break
                    self.board.push(move)
                    applied += 1
                if applied == 0:
                    return
                self.last_suggestions = []
                self._last_suggestions_key = None
            self.panel.set_board_status(True)
            self._update_game_info()
            self.schedule_analysis()
            return

        if event.kind == "new_game":
            new_persp = event.perspective if event.perspective in ("w", "b") else self.perspective
            with self._state_lock:
                was_hidden = not self.board_visible
                had_prior_game = (
                    self.board.ply() > 0 or self.board.board_fen() != chess.STARTING_BOARD_FEN
                )
                self.board_visible = True
                if (
                    not was_hidden
                    and not event.force_analyze
                    and not had_prior_game
                    and self.perspective == new_persp
                    and self.locked_gambit_id is None
                ):
                    return
                self.board = chess.Board()
                self.perspective = new_persp
                self.last_suggestions = []
                self._last_suggestions_key = None
                self._human_position_cache.clear()
                if had_prior_game:
                    self.locked_gambit_id = None
                    self._locked_gambit_in_book = True
                    self._locked_gambit_note = ""
                else:
                    # Preserve a pre-locked gambit at startpos if it matches the detected side
                    self._clear_locked_gambit_if_side_mismatch_unlocked()
                region = self.region

            self.panel.set_board_status(True)
            self.panel.set_perspective(new_persp)
            if region is not None:
                self._persist_config()
            self._update_game_info()
            self.schedule_analysis()
            return

        if event.kind == "resync_fen" and event.board is not None:
            persp_changed = False
            with self._state_lock:
                was_hidden = not self.board_visible
                self.board_visible = True
                if event.perspective in ("w", "b") and event.perspective != self.perspective:
                    self.perspective = event.perspective
                    persp_changed = True
                if (
                    not was_hidden
                    and not event.force_analyze
                    and not persp_changed
                    and event.board.board_fen() == self.board.board_fen()
                    and event.board.turn == self.board.turn
                ):
                    return
                returning_to_start = (
                    self.board.board_fen() != chess.STARTING_BOARD_FEN
                    and event.board.board_fen() == chess.STARTING_BOARD_FEN
                    and event.board.turn == chess.WHITE
                )
                self.board = event.board.copy(stack=False)
                self.last_suggestions = []
                self._last_suggestions_key = None
                if returning_to_start:
                    self._human_position_cache.clear()
                    self.locked_gambit_id = None
                    self._locked_gambit_in_book = True
                    self._locked_gambit_note = ""
                else:
                    self._clear_locked_gambit_if_side_mismatch_unlocked()
                new_persp = self.perspective
                region = self.region
            self.panel.set_board_status(True)
            if persp_changed:
                self.panel.set_perspective(new_persp)
                if region is not None:
                    self._persist_config()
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
                self.panel.set_status_key("status_no_screen_perm", is_error=True)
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
            visible = self.board_visible

        if not has_existing or not visible:
            self.overlay.clear_arrows()
            self.panel.set_board_status(False)
        if user_triggered:
            self.panel.set_status_key("status_board_not_found", is_error=True)
        else:
            self._update_game_info()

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

        if save:
            self._persist_config()

        self.overlay.cover_board_monitor(region)
        self.watcher.set_perspective(perspective, reset_reference=False)
        self.watcher.sync_board(board_snap, reset_reference=True)

        # Immediately capture & force-sync the live board so user never has to click "New Game"
        frame = self._capture_region_safe(region) if has_screen_recording_permission() else None
        if frame is not None:
            if is_valid_chessboard_frame(frame):
                with self._state_lock:
                    self.board_visible = True
                self.watcher.set_region(region, reset_reference=True, initially_visible=True, force_sync=False)
                sync_event = self.watcher.force_sync_frame(frame)
                if self._auto_start_watcher:
                    self.watcher.start()
                if sync_event is not None:
                    self._on_watcher_event(sync_event)
                    return
            else:
                with self._state_lock:
                    self.board_visible = False
                    self._analysis_seq += 1
                self.overlay.clear_arrows()
                self.watcher.set_region(region, reset_reference=True, initially_visible=False, force_sync=True)
                if self._auto_start_watcher:
                    self.watcher.start()
                self.panel.set_board_status(False)
                self._update_game_info()
                return
        else:
            with self._state_lock:
                self.board_visible = True
            self.watcher.set_region(region, reset_reference=True, initially_visible=True, force_sync=True)
            if self._auto_start_watcher:
                self.watcher.start()

        with self._state_lock:
            self._clear_locked_gambit_if_side_mismatch_unlocked()
            perspective = self.perspective
            board_snap = self.board.copy(stack=False)
            cache_key = self._current_analysis_cache_key_unlocked(board_snap)
            cached_human = self._lookup_human_cache_unlocked(cache_key)
            if cached_human is not None:
                self.last_suggestions = cached_human
                self._last_suggestions_key = cache_key
            same_pos_cached = (
                bool(self.last_suggestions)
                and self._last_suggestions_key == cache_key
            )
            users_turn = board_snap.turn == self._color_for_perspective(perspective)

        self.panel.set_board_status(True)
        self._update_game_info()

        if not users_turn:
            with self._state_lock:
                self._analysis_seq += 1
                self._pending_analysis = None
            self.overlay.clear_arrows()
        elif same_pos_cached:
            self._refresh_overlay_from_cache()
        else:
            self.schedule_analysis()

    # --- Perspective, visibility, live-watching, language & game actions ---

    @pyqtSlot(str)
    def on_perspective_changed(self, perspective: str) -> None:
        with self._state_lock:
            self.perspective = perspective
            self._clear_locked_gambit_if_side_mismatch_unlocked()
            region = self.region
            visible = self.board_visible
            board_snap = self.board.copy(stack=False)
            cache_key = self._current_analysis_cache_key_unlocked(board_snap)
            cached_human = self._lookup_human_cache_unlocked(cache_key)
            if cached_human is not None:
                self.last_suggestions = cached_human
                self._last_suggestions_key = cache_key
            same_pos_cached = (
                bool(self.last_suggestions)
                and self._last_suggestions_key == cache_key
            )
            users_turn = board_snap.turn == self._color_for_perspective(perspective)

        if region is not None:
            self._persist_config()

        self.watcher.set_perspective(perspective, reset_reference=True)
        self._update_game_info()

        if not visible or not users_turn:
            with self._state_lock:
                self._analysis_seq += 1
                self._pending_analysis = None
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
            self._last_suggestions_key = None
            has_region = self.region is not None
            visible = self.board_visible
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
        self.engine.set_play_style(norm)
        self._persist_config()
        if has_region and visible and users_turn:
            self.schedule_analysis()

    @pyqtSlot(str)
    def on_speed_profile_changed(self, profile: str) -> None:
        norm = normalize_speed_profile(profile)
        with self._state_lock:
            self.speed_profile = norm
            self.last_suggestions = []
            self._last_suggestions_key = None
            has_region = self.region is not None
            visible = self.board_visible
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
        self.engine.set_speed_profile(norm)
        self._persist_config()
        if has_region and visible and users_turn:
            self.schedule_analysis()

    @pyqtSlot(bool)
    def on_human_mode_changed(self, enabled: bool) -> None:
        flag = bool(enabled)
        with self._analysis_cond:
            self.human_mode = flag
            self._analysis_seq += 1
            self._pending_analysis = None
            self.last_suggestions = []
            self._last_suggestions_key = None
            has_region = self.region is not None
            visible = self.board_visible
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
        if hasattr(self.engine, "set_human_mode"):
            self.engine.set_human_mode(flag)
        self._persist_config()
        if has_region and visible and users_turn:
            self.schedule_analysis()
        else:
            self.overlay.clear_arrows()

    @pyqtSlot(str)
    def on_language_changed(self, language: str) -> None:
        norm = normalize_language(language)
        with self._state_lock:
            self.language = norm
        self.panel.set_language(norm)
        self.calibration.set_language(norm)
        self._persist_config()
        self._update_game_info()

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
            self._last_suggestions_key = None
            self._human_position_cache.clear()
            self.locked_gambit_id = None
            self._locked_gambit_in_book = True
            self._locked_gambit_note = ""
            board_snap = self.board.copy(stack=False)

        self.watcher.sync_board(board_snap, reset_reference=True)
        self._update_game_info()
        self.schedule_analysis()

    @pyqtSlot(object)
    def on_gambit_lock_changed(self, gambit_id: object) -> None:
        cleaned = str(gambit_id) if gambit_id else None
        with self._state_lock:
            if cleaned is not None:
                gambit_side = get_gambit_side(cleaned)
                if gambit_side is None:
                    cleaned = None
                elif self.region is not None and self.board_visible:
                    player_side = self._side_name_for_perspective(self.perspective)
                    if gambit_side != player_side:
                        cleaned = None
            self.locked_gambit_id = cleaned
            self._locked_gambit_in_book = True
            self._locked_gambit_note = ""
            self.last_suggestions = []
            self._last_suggestions_key = None

        self._refresh_gambit_ui()
        self.schedule_analysis()

    @pyqtSlot()
    def on_undo(self) -> None:
        with self._state_lock:
            if not self.board.move_stack:
                self.panel.set_status_key("status_no_undo", is_error=False)
                return
            self.board.pop()
            self.last_suggestions = []
            self._last_suggestions_key = None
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
                self._last_suggestions_key = None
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

    # --- Background Stockfish analysis (Hybrid Gambit Book + Latest-Only Worker) ---

    def schedule_analysis(self) -> None:
        if self._shutting_down:
            return

        instant_book_payload = None
        delayed_book_payload = None
        out_of_book_gambit: Optional[str] = None
        clear_before_delay = False

        with self._analysis_cond:
            self._analysis_seq += 1
            request_id = self._analysis_seq
            board_snapshot = self.board.copy(stack=1)
            has_region = self.region is not None
            visible = self.board_visible
            region = self.region
            perspective = self.perspective
            user_color = self._color_for_perspective(perspective)
            locked_id = self.locked_gambit_id
            human_mode = self.human_mode

            if not is_sane_chess_position(board_snapshot):
                self._pending_analysis = None
                self.overlay.clear_arrows()
                return

            if board_snapshot.is_game_over():
                self._pending_analysis = None
                self.last_suggestions = []
                self._last_suggestions_key = None
                game_result = board_snapshot.result()
                self.overlay.clear_arrows()
                self.panel.set_status_key("status_game_over", is_error=False, result=game_result)
                return

            if not has_region or not visible or board_snapshot.turn != user_color:
                self._pending_analysis = None
                self.overlay.clear_arrows()
                return

            cache_key = self._current_analysis_cache_key_unlocked(board_snapshot)

            # Reuse already-chosen suggestion for the exact same position in Human Mode
            # so a single position's arrow never jumps around or re-waits on cache hits.
            raw_cached_hit = self._lookup_human_cache_unlocked(cache_key)
            cached_hit = (
                filter_valid_user_suggestions(board_snapshot, user_color, raw_cached_hit)
                if raw_cached_hit is not None
                else []
            )
            cached_book_gambit: Optional[Tuple[str, str]] = None
            if cached_hit:
                self._pending_analysis = None
                self.last_suggestions = list(cached_hit)
                self._last_suggestions_key = cache_key
                cached_suggestions = list(cached_hit)
                cached_region = region
                cached_persp = perspective
                if locked_id is not None and cached_hit[0].is_gambit_book:
                    self._locked_gambit_in_book = True
                    self._locked_gambit_note = cached_hit[0].tag
                    cached_book_gambit = (locked_id, cached_hit[0].tag)
            else:
                cached_suggestions = None
                cached_region = None
                cached_persp = perspective

            if cached_suggestions is None:
                # Hybrid Locked Gambit Flow: instant (or short-delay in Human Mode) golden book arrow
                if locked_id is not None:
                    raw_book_sugg = gambit_book_suggestion(locked_id, board_snapshot)
                    valid_book = (
                        filter_valid_user_suggestions(board_snapshot, user_color, [raw_book_sugg])
                        if raw_book_sugg is not None
                        else []
                    )
                    book_sugg = valid_book[0] if valid_book else None
                    if book_sugg is not None:
                        self._pending_analysis = None
                        self._locked_gambit_in_book = True
                        self._locked_gambit_note = book_sugg.tag
                        if human_mode:
                            clear_before_delay = True
                            delayed_book_payload = (
                                request_id,
                                cache_key,
                                locked_id,
                                book_sugg,
                                board_snapshot,
                            )
                        else:
                            self.last_suggestions = [book_sugg]
                            self._last_suggestions_key = cache_key
                            instant_book_payload = (locked_id, book_sugg, region, perspective)
                    else:
                        self._locked_gambit_in_book = False
                        self._locked_gambit_note = ""
                        out_of_book_gambit = locked_id
                        if human_mode:
                            clear_before_delay = True
                        self._pending_analysis = (
                            request_id,
                            board_snapshot,
                            locked_id,
                            cache_key,
                            human_mode,
                        )
                        self._analysis_cond.notify()
                else:
                    if human_mode:
                        clear_before_delay = True
                    # Latest-only overwrite: drops any older queued request immediately before Stockfish runs it
                    self._pending_analysis = (
                        request_id,
                        board_snapshot,
                        None,
                        cache_key,
                        human_mode,
                    )
                    self._analysis_cond.notify()

        if cached_suggestions is not None:
            if cached_book_gambit is not None:
                self.panel.set_locked_gambit_state(
                    cached_book_gambit[0],
                    in_book=True,
                    note=cached_book_gambit[1],
                )
            if cached_region is not None:
                arrows = suggestions_to_arrows(cached_suggestions, cached_region, perspective=cached_persp)
                self.overlay.set_arrows(arrows)
            return

        if clear_before_delay:
            self.overlay.clear_arrows()

        if instant_book_payload is not None:
            g_id, book_sugg, reg, persp = instant_book_payload
            self.panel.set_locked_gambit_state(g_id, in_book=True, note=book_sugg.tag)
            if reg is not None:
                arrows = suggestions_to_arrows([book_sugg], reg, perspective=persp)
                self.overlay.set_arrows(arrows)
            return

        if delayed_book_payload is not None:
            req_id, ck, g_id, book_sugg, board_snap = delayed_book_payload
            self.panel.set_locked_gambit_state(g_id, in_book=True, note=book_sugg.tag)
            self._schedule_delayed_arrows(
                request_id=req_id,
                cache_key=ck,
                suggestions=[book_sugg],
                board_snapshot=board_snap,
            )
            return

        if out_of_book_gambit is not None:
            self.panel.set_locked_gambit_state(out_of_book_gambit, in_book=False, note="")

    def _analysis_worker_loop(self) -> None:
        while True:
            with self._analysis_cond:
                while not self._stop_event.is_set() and self._pending_analysis is None:
                    self._analysis_cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                item = self._pending_analysis
                self._pending_analysis = None
                if item is None:
                    continue
                request_id, board_snapshot, locked_id, cache_key, human_mode = item
                if request_id != self._analysis_seq:
                    continue

            self._run_analysis_job(request_id, board_snapshot, locked_id, cache_key, human_mode)

    def _run_analysis_job(
        self,
        request_id: int,
        board_snapshot: chess.Board,
        locked_gambit_id: Optional[str] = None,
        cache_key: Optional[tuple] = None,
        human_mode: bool = False,
    ) -> None:
        with self._state_lock:
            if request_id != self._analysis_seq or self._stop_event.is_set():
                return
            user_color = self._color_for_perspective(self.perspective)
            if not self.board_visible or self.region is None or board_snapshot.turn != user_color:
                return
        try:
            analyze_kwargs: dict[str, object] = {
                "multipv": DEFAULT_MULTIPV,
                "play_style": "aggressive" if locked_gambit_id else None,
                "locked_gambit_id": locked_gambit_id,
            }
            if human_mode or hasattr(self.engine, "set_human_mode"):
                analyze_kwargs["human_mode"] = human_mode
            suggestions = self.engine.analyze(board_snapshot, **analyze_kwargs)
        except Exception as exc:
            with self._state_lock:
                stale = request_id != self._analysis_seq or self._stop_event.is_set()
            if not stale:
                self._analysis_failed.emit(request_id, str(exc))
            return

        with self._state_lock:
            if request_id != self._analysis_seq or self._stop_event.is_set():
                return

        # Deliver strictly via GUI-thread queued signal so generation ID check is serialized
        # with golden book arrows, board_lost, and perspective/move changes (zero race window).
        self._analysis_finished.emit(request_id, cache_key, list(suggestions))

    def _schedule_delayed_arrows(
        self,
        request_id: int,
        cache_key: tuple,
        suggestions: List[MoveSuggestion],
        board_snapshot: chess.Board,
        last_move_to: Optional[int] = None,
    ) -> None:
        """Schedule non-blocking GUI-thread arrow display after a complexity-based human delay."""
        delay_sec = compute_human_arrow_delay(
            board_snapshot,
            suggestions,
            last_move_to=last_move_to,
        )
        delay_ms = max(1, int(round(delay_sec * 1000.0)))
        QTimer.singleShot(
            delay_ms,
            lambda rid=request_id, ck=cache_key, suggs=list(suggestions): self._commit_delayed_arrows(
                rid, ck, suggs
            ),
        )

    def _commit_delayed_arrows(
        self,
        request_id: int,
        cache_key: tuple,
        suggestions: List[MoveSuggestion],
    ) -> None:
        """Re-validate generation ID, visibility, turn, and Human Mode before drawing delayed arrows."""
        if self._shutting_down or self._stop_event.is_set():
            return
        with self._state_lock:
            if request_id != self._analysis_seq:
                return
            if not self.human_mode:
                return
            if not self.board_visible or self.region is None:
                self.overlay.clear_arrows()
                return
            user_color = self._color_for_perspective(self.perspective)
            if self.board.turn != user_color:
                self.overlay.clear_arrows()
                return
            if cache_key != self._current_analysis_cache_key_unlocked():
                return
            valid_suggestions = filter_valid_user_suggestions(self.board, user_color, suggestions)
            if not valid_suggestions:
                self.overlay.clear_arrows()
                return
            self.last_suggestions = list(valid_suggestions)
            self._last_suggestions_key = cache_key
            self._store_human_cache_unlocked(cache_key, valid_suggestions)
            region = self.region
            perspective = self.perspective

        if region is not None and valid_suggestions:
            arrows = suggestions_to_arrows(valid_suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

    @pyqtSlot(int, object, object)
    def _on_analysis_finished(self, request_id: int, cache_key: object, suggestions_obj: object) -> None:
        if self._shutting_down or self._stop_event.is_set():
            return
        suggestions = list(suggestions_obj) if isinstance(suggestions_obj, list) else []

        with self._state_lock:
            if request_id != self._analysis_seq:
                return
            if not self.board_visible or self.region is None:
                self.overlay.clear_arrows()
                return
            user_color = self._color_for_perspective(self.perspective)
            if self.board.turn != user_color:
                self.overlay.clear_arrows()
                return
            current_key = self._current_analysis_cache_key_unlocked()
            if cache_key is not None and cache_key != current_key:
                return
            valid_suggestions = filter_valid_user_suggestions(self.board, user_color, suggestions)
            human_mode = self.human_mode
            board_snap = self.board.copy(stack=1)
            last_move_to = self.board.peek().to_square if self.board.move_stack else None
            region = self.region
            perspective = self.perspective
            if not human_mode:
                self.last_suggestions = list(valid_suggestions)
                self._last_suggestions_key = current_key if valid_suggestions else None

        if human_mode:
            if valid_suggestions:
                self._schedule_delayed_arrows(
                    request_id=request_id,
                    cache_key=current_key,
                    suggestions=valid_suggestions,
                    board_snapshot=board_snap,
                    last_move_to=last_move_to,
                )
            else:
                self.overlay.clear_arrows()
            return

        if region is not None and valid_suggestions:
            arrows = suggestions_to_arrows(valid_suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

    @pyqtSlot(int, str)
    def _on_analysis_failed(self, request_id: int, error_text: str) -> None:
        if self._shutting_down or self._stop_event.is_set():
            return
        with self._state_lock:
            if request_id != self._analysis_seq:
                return
        self.panel.set_status_key("status_engine_error", is_error=True, error=error_text)

    def _refresh_overlay_from_cache(self) -> None:
        with self._analysis_cond:
            self._analysis_seq += 1
            self._pending_analysis = None
            region = self.region
            visible = self.board_visible
            perspective = self.perspective
            user_color = self._color_for_perspective(perspective)
            valid_suggestions = filter_valid_user_suggestions(
                self.board,
                user_color,
                self.last_suggestions,
            )

        if region is not None and visible and valid_suggestions:
            arrows = suggestions_to_arrows(valid_suggestions, region, perspective=perspective)
            self.overlay.set_arrows(arrows)
        else:
            self.overlay.clear_arrows()

    def _refresh_gambit_ui(self) -> None:
        """Sync the ControlPanel Gambits tab (lit/dimmed + locked live status) with current board."""
        with self._state_lock:
            board_snap = self.board.copy(stack=False)
            perspective = self.perspective
            has_region = self.region is not None
            visible = self.board_visible
            locked_id = self.locked_gambit_id
            prev_in_book = self._locked_gambit_in_book
            prev_note = self._locked_gambit_note

        if not has_region:
            # No board calibrated yet: keep all gambits lit/selectable
            statuses = get_gambit_statuses(chess.Board(), player_side=None)
            self.panel.set_gambit_statuses(statuses)
            if locked_id is not None:
                self.panel.set_locked_gambit_state(locked_id, in_book=True, note="")
            else:
                self.panel.set_locked_gambit_state(None, in_book=True, note="")
            return

        player_side = self._side_name_for_perspective(perspective)
        if not visible:
            # Temporary board_lost during an active game: keep side filter and preserve book/out-of-book state
            statuses = get_gambit_statuses(board_snap, player_side=player_side)
            self.panel.set_gambit_statuses(statuses)
            self.panel.set_locked_gambit_state(
                locked_id,
                in_book=prev_in_book if locked_id is not None else True,
                note=prev_note if locked_id is not None else "",
            )
            return

        statuses = get_gambit_statuses(board_snap, player_side=player_side)
        self.panel.set_gambit_statuses(statuses)

        if locked_id is None:
            self.panel.set_locked_gambit_state(None, in_book=True, note="")
            return

        status_map = {item["id"]: item for item in statuses}
        locked_info = status_map.get(locked_id)
        users_turn = board_snap.turn == self._color_for_perspective(perspective)

        in_book = False
        note = ""
        if locked_info is not None and locked_info.get("side") == player_side:
            if users_turn:
                book_move = get_gambit_move(locked_id, board_snap)
                if book_move is not None:
                    in_book = True
                    note = book_move.get("note", "")
            else:
                in_book = bool(locked_info.get("available", False))

        with self._state_lock:
            if self.locked_gambit_id == locked_id:
                self._locked_gambit_in_book = in_book
                self._locked_gambit_note = note

        self.panel.set_locked_gambit_state(locked_id, in_book=in_book, note=note)

    def _update_game_info(self) -> None:
        with self._state_lock:
            turn_white = self.board.turn == chess.WHITE
            users_turn = self.board.turn == self._color_for_perspective(self.perspective)
            has_region = self.region is not None
            visible = self.board_visible

        if not has_region:
            self.panel.set_status_key("status_no_board", is_error=False)
        elif not visible:
            self.panel.set_status_key("status_waiting_board", is_error=False)
        elif users_turn:
            self.panel.set_status_key("status_your_turn", is_error=False, side_white=turn_white)
        else:
            self.panel.set_status_key("status_opponent_turn", is_error=False, side_white=turn_white)

        self._refresh_gambit_ui()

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
        with self._analysis_cond:
            self._analysis_seq += 1
            self._pending_analysis = None
            self._analysis_cond.notify_all()
        if self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=1.0)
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


def _find_app_icon_path() -> Optional[Path]:
    """Locate bundled or workspace assets/icon.png for Qt window/dock/taskbar icon."""
    candidates: List[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "icon.png")
    candidates.append(Path(__file__).resolve().parent.parent / "assets" / "icon.png")
    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def main() -> int:
    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app.setApplicationName("Chessinyo")

    icon_path = _find_app_icon_path()
    if icon_path is not None:
        app.setWindowIcon(QIcon(str(icon_path)))

    qt_screens = _collect_qt_screens(app)
    primary = app.primaryScreen()
    dpr = float(primary.devicePixelRatio()) if primary is not None else 1.0

    config_path = get_config_path()
    cfg = load_full_config(config_path=config_path, qt_screens=qt_screens)

    engine = resolve_stockfish_engine(config_path=config_path, prompt_if_missing=True)
    if engine is None:
        return 0

    detector = BoardDetector(device_pixel_ratio=dpr, qt_screens=qt_screens)
    overlay = ArrowOverlay()
    panel = ControlPanel(language=cfg.language)
    calibration = BoardCalibrationOverlay(language=cfg.language)

    controller = AppController(
        overlay=overlay,
        panel=panel,
        calibration=calibration,
        detector=detector,
        engine=engine,
        qt_screens=qt_screens,
        config_path=config_path,
        templates_path=get_templates_path(),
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
