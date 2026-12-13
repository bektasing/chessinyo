"""Unit tests for board-reading stability debounce, legal transition validation, and turn/side locks."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
import numpy as np
from PyQt6.QtWidgets import QApplication

from chessinyo.app import AppController, filter_valid_user_suggestions
from chessinyo.board_detector import BoardDetector, BoardRegion, ScreenInfo
from chessinyo.control_panel import BoardCalibrationOverlay, ControlPanel
from chessinyo.engine import MoveSuggestion
from chessinyo.move_watcher import (
    DEFAULT_DEBOUNCE_FRAMES,
    DEFAULT_MIN_STABLE_SEC,
    DEFAULT_RESYNC_HOLD_SEC,
    MoveDetectorState,
    WatcherEvent,
    build_board_from_visual_fen,
    extract_border_lab_colors,
)
from chessinyo.overlay import ArrowOverlay
from chessinyo.piece_recognizer import BoardReadResult


_QAPP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _QAPP
    app = QApplication.instance()
    if app is None:
        _QAPP = QApplication([])
        return _QAPP
    return app  # type: ignore[return-value]


def _pump_events(cycles: int = 6) -> None:
    app = _ensure_qapp()
    for _ in range(cycles):
        app.processEvents()


def _make_board_image(seed_val: int = 0) -> np.ndarray:
    """Create a clean 256x256 synthetic 8x8 checkerboard BGR image (optional pixel perturbation)."""
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    for r in range(8):
        for c in range(8):
            color = (230, 236, 238) if (r + c) % 2 == 0 else (118, 150, 86)
            img[r * 32 : (r + 1) * 32, c * 32 : (c + 1) * 32] = color
    if seed_val:
        # Perturb a square's interior strongly enough to simulate active dragging / piece animation
        r = (seed_val % 4) + 2
        c = ((seed_val * 3) % 4) + 2
        img[r * 32 + 6 : (r + 1) * 32 - 6, c * 32 + 6 : (c + 1) * 32 - 6] = (
            (30 + seed_val * 37) % 255,
            (80 + seed_val * 53) % 255,
            (140 + seed_val * 71) % 255,
        )
    return img


def _read_result_from_board(board: chess.Board, min_conf: float = 0.85) -> BoardReadResult:
    squares = {sq: piece.symbol() for sq, piece in board.piece_map().items()}
    return BoardReadResult(
        board_fen=board.board_fen(),
        squares=squares,
        confidences=np.full(64, min_conf, dtype=np.float32),
        min_confidence=min_conf,
        mean_confidence=min_conf,
        elapsed_ms=5.0,
    )


class _ScriptedRecognizer:
    """Deterministic stub PieceRecognizer returning scripted BoardReadResult values."""

    def __init__(self, initial_result: BoardReadResult) -> None:
        self.active_theme_id = "test_theme"
        self.current_result = initial_result
        self.startpos_perspective: str | None = None

    def select_profile_for_board(self, bgr: np.ndarray) -> str:
        return self.active_theme_id

    def has_matching_profile(self, bgr: np.ndarray) -> bool:
        return True

    def read_board_state(
        self,
        bgr: np.ndarray,
        perspective: str = "w",
        auto_select_theme: bool = False,
    ) -> BoardReadResult:
        return self.current_result

    def detect_starting_position(self, bgr: np.ndarray) -> str | None:
        return self.startpos_perspective

    def calibrate_from_starting_board(self, bgr: np.ndarray, perspective: str = "w", save: bool = True) -> None:
        pass


class _ControllableStubEngine:
    """Stub engine returning configurable suggestions (including deliberately invalid/ghost ones)."""

    def __init__(self) -> None:
        self.path = "/fake/stockfish"
        self.play_style = "normal"
        self.speed_profile = "balanced"
        self.human_mode = False
        self.calls: list[dict] = []
        self._event = threading.Event()
        self.custom_suggestions: list[MoveSuggestion] | None = None

    def set_play_style(self, style: str) -> None:
        self.play_style = style

    def set_speed_profile(self, profile: str) -> None:
        self.speed_profile = profile

    def set_human_mode(self, enabled: bool) -> None:
        self.human_mode = bool(enabled)

    def close(self) -> None:
        pass

    def reset_calls(self) -> None:
        self.calls.clear()
        self._event.clear()

    def wait_for_call(self, timeout: float = 1.5) -> bool:
        return self._event.wait(timeout=timeout)

    def analyze(
        self,
        board: chess.Board,
        time_limit=None,
        multipv=None,
        play_style=None,
        locked_gambit_id=None,
        human_mode=None,
    ) -> list[MoveSuggestion]:
        self.calls.append({"fen": board.fen(), "turn": board.turn})
        if self.custom_suggestions is not None:
            res = list(self.custom_suggestions)
        else:
            move = next(iter(board.legal_moves))
            res = [
                MoveSuggestion(
                    rank=1,
                    move=move,
                    uci=move.uci(),
                    san=board.san(move),
                    from_square=chess.square_name(move.from_square),
                    to_square=chess.square_name(move.to_square),
                    score_cp=25,
                    kind="normal",
                )
            ]
        self._event.set()
        return res


class TestStabilityDebounceAndDragFilter(unittest.TestCase):
    """Verify single-frame & active-drag noise never triggers false board changes or analysis."""

    def test_single_frame_and_active_drag_noise_do_not_trigger_event(self) -> None:
        start_board = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_san("e4")

        rec = _ScriptedRecognizer(_read_result_from_board(start_board))
        state = MoveDetectorState(
            recognizer=rec,
            debounce_frames=DEFAULT_DEBOUNCE_FRAMES,
            min_stable_sec=DEFAULT_MIN_STABLE_SEC,
            resync_hold_sec=DEFAULT_RESYNC_HOLD_SEC,
            check_board_visibility=False,
            verbose=False,
        )

        static_img = _make_board_image(0)
        # Seed baseline
        self.assertIsNone(state.process_frame_event(static_img, start_board, perspective="w", now=0.0))

        # 1. Single-frame FEN glitch (e.g. piece briefly hovered) -> MUST return None
        rec.current_result = _read_result_from_board(after_e4)
        self.assertIsNone(state.process_frame_event(static_img, start_board, perspective="w", now=0.10))

        # 2. Second frame only (< 3 frames / < 180ms) -> STILL None
        self.assertIsNone(state.process_frame_event(static_img, start_board, perspective="w", now=0.19))

        # 3. Revert to original board (user cancelled drag) -> zero events emitted
        rec.current_result = _read_result_from_board(start_board)
        self.assertIsNone(state.process_frame_event(static_img, start_board, perspective="w", now=0.28))

        # 4. Active dragging (pixels moving every frame even if recognizer reads after_e4) -> NEVER triggers
        rec.current_result = _read_result_from_board(after_e4)
        for idx in range(1, 7):
            moving_img = _make_board_image(seed_val=idx)
            ev = state.process_frame_event(moving_img, start_board, perspective="w", now=0.40 + idx * 0.10)
            self.assertIsNone(ev, f"Active drag frame {idx} falsely triggered event: {ev}")

        # 5. Once drag stops (identical static pixels for 3 frames >= 180ms), legal 1-ply move confirms
        settled_img = _make_board_image(seed_val=99)
        self.assertIsNone(state.process_frame_event(settled_img, start_board, perspective="w", now=1.20))
        self.assertIsNone(state.process_frame_event(settled_img, start_board, perspective="w", now=1.30))
        ev_confirmed = state.process_frame_event(settled_img, start_board, perspective="w", now=1.40)
        self.assertIsNotNone(ev_confirmed)
        assert ev_confirmed is not None
        self.assertEqual(ev_confirmed.kind, "moves")
        self.assertEqual([m.uci() for m in ev_confirmed.moves], ["e2e4"])

    def test_cold_reference_never_accepts_single_frame_jump(self) -> None:
        start_board = chess.Board()
        after_e4 = chess.Board()
        after_e4.push_san("e4")

        # Recognizer immediately reports after_e4 on the very first frame when _stable_fen is None
        rec = _ScriptedRecognizer(_read_result_from_board(after_e4))
        state = MoveDetectorState(
            recognizer=rec,
            debounce_frames=3,
            min_stable_sec=0.18,
            check_board_visibility=False,
            verbose=False,
        )
        img = _make_board_image(0)
        self.assertIsNone(state.process_frame_event(img, start_board, perspective="w", now=0.0))
        self.assertIsNone(state.process_frame_event(img, start_board, perspective="w", now=0.09))
        ev = state.process_frame_event(img, start_board, perspective="w", now=0.20)
        self.assertIsNotNone(ev)
        assert ev is not None
        self.assertEqual(ev.kind, "moves")
        self.assertEqual([m.uci() for m in ev.moves], ["e2e4"])


class TestLegalTransitionAndGhostPieceGuards(unittest.TestCase):
    """Verify illegal/ghost FENs are rejected as noise and empty-square arrows are impossible."""

    def test_ghost_piece_and_illegal_mid_drag_fen_rejected_until_long_resync_hold(self) -> None:
        board = chess.Board()
        board.push_san("e4")
        board.push_san("e5")

        # A. Ghost piece appears on empty square d4 without any piece leaving (piece count increases)
        ghost_squares = {sq: p.symbol() for sq, p in board.piece_map().items()}
        ghost_squares[chess.D4] = "P"
        ghost_board = board.copy(stack=False)
        ghost_board.set_piece_at(chess.D4, chess.Piece.from_symbol("P"))
        ghost_res = BoardReadResult(
            board_fen=ghost_board.board_fen(),
            squares=ghost_squares,
            confidences=np.full(64, 0.90, dtype=np.float32),
            min_confidence=0.90,
            mean_confidence=0.90,
            elapsed_ms=4.0,
        )

        rec = _ScriptedRecognizer(_read_result_from_board(board))
        state = MoveDetectorState(
            recognizer=rec,
            debounce_frames=3,
            min_stable_sec=0.18,
            resync_hold_sec=1.6,
            check_board_visibility=False,
            verbose=False,
        )
        img = _make_board_image(0)
        self.assertIsNone(state.process_frame_event(img, board, perspective="w", now=0.0))

        # Ghost piece persists for 3 seconds -> MUST ALWAYS be rejected (piece count increased!)
        rec.current_result = ghost_res
        for step in range(1, 25):
            ev = state.process_frame_event(img, board, perspective="w", now=step * 0.15)
            self.assertIsNone(ev, f"Ghost piece read falsely accepted at t={step * 0.15:.2f}s")

        # B. Mid-drag missing piece (White Knight on g1 picked up / vanished -> illegal non-move FEN)
        missing_board = board.copy(stack=False)
        missing_board.remove_piece_at(chess.G1)
        rec.current_result = _read_result_from_board(missing_board, min_conf=0.85)

        # Even across 1.2s (well past 3 frames / 180ms), illegal FEN must be rejected as noise
        for step in range(1, 13):
            ev = state.process_frame_event(img, board, perspective="w", now=5.0 + step * 0.10)
            self.assertIsNone(ev, f"Illegal mid-drag FEN accepted prematurely at +{step * 0.10:.2f}s")

        # Only after continuous static hold >= 1.6s does fallback resync_fen trigger
        ev_resync = state.process_frame_event(img, board, perspective="w", now=6.80)
        self.assertIsNotNone(ev_resync)
        assert ev_resync is not None
        self.assertEqual(ev_resync.kind, "resync_fen")
        self.assertIsNotNone(ev_resync.board)

    def test_one_ply_and_two_ply_legal_transitions_derive_turn_accurately(self) -> None:
        # 1. 1-ply transition: startpos (White) -> 1. e4 (Black)
        b0 = chess.Board()
        b1 = chess.Board()
        b1.push_san("e4")

        rec = _ScriptedRecognizer(_read_result_from_board(b0))
        state = MoveDetectorState(
            recognizer=rec,
            debounce_frames=3,
            min_stable_sec=0.18,
            check_board_visibility=False,
            verbose=False,
        )
        img = _make_board_image(0)
        self.assertIsNone(state.process_frame_event(img, b0, perspective="w", now=0.0))

        rec.current_result = _read_result_from_board(b1)
        self.assertIsNone(state.process_frame_event(img, b0, perspective="w", now=0.10))
        self.assertIsNone(state.process_frame_event(img, b0, perspective="w", now=0.20))
        ev1 = state.process_frame_event(img, b0, perspective="w", now=0.30)
        self.assertIsNotNone(ev1)
        assert ev1 is not None
        self.assertEqual(ev1.kind, "moves")
        self.assertEqual([m.uci() for m in ev1.moves], ["e2e4"])

        # Advance board with ev1 -> turn is deterministically Black
        for mv in ev1.moves:
            b0.push(mv)
        self.assertEqual(b0.turn, chess.BLACK)

        # 2. 2-ply skipped-frame transition: after 1. e4 (Black) -> 1... e5 2. Nf3 (Black)
        b2 = b0.copy(stack=False)
        b2.push_san("e5")
        b2.push_san("Nf3")

        rec.current_result = _read_result_from_board(b2)
        self.assertIsNone(state.process_frame_event(img, b0, perspective="w", now=0.50))
        self.assertIsNone(state.process_frame_event(img, b0, perspective="w", now=0.60))
        ev2 = state.process_frame_event(img, b0, perspective="w", now=0.70)
        self.assertIsNotNone(ev2)
        assert ev2 is not None
        self.assertEqual(ev2.kind, "moves")
        self.assertEqual([m.uci() for m in ev2.moves], ["e7e5", "g1f3"])

        for mv in ev2.moves:
            b0.push(mv)
        self.assertEqual(b0.turn, chess.BLACK)
        self.assertEqual(b0.board_fen(), b2.board_fen())

    def test_build_board_from_visual_fen_preserves_opponent_turn_on_ambiguous_highlights(self) -> None:
        # After 1. e4, it is Black's turn while user plays White ('w')
        prev = chess.Board()
        prev.push_san("e4")
        res = _read_result_from_board(prev)
        img = _make_board_image(0)  # No highlights -> ambiguous highlight case
        borders = extract_border_lab_colors(img, perspective="w")

        rebuilt = build_board_from_visual_fen(res, borders, perspective="w", prev_board=prev)
        self.assertIsNotNone(rebuilt)
        assert rebuilt is not None
        # Must preserve Black's turn instead of falsely flipping to White (user_color)
        self.assertEqual(rebuilt.turn, chess.BLACK)

    def test_filter_valid_user_suggestions_blocks_empty_square_opponent_piece_and_illegal_moves(self) -> None:
        board = chess.Board()  # White to move

        # 1. Valid White move e2e4 -> accepted
        valid_sugg = MoveSuggestion(
            rank=1, move=chess.Move.from_uci("e2e4"), uci="e2e4", san="e4", from_square="e2", to_square="e4"
        )
        # 2. Ghost move from empty square e4 -> e5 -> REJECTED
        empty_sq_sugg = MoveSuggestion(
            rank=1, move=chess.Move.from_uci("e4e5"), uci="e4e5", san="e5", from_square="e4", to_square="e5"
        )
        # 3. Opponent (Black) piece move e7e5 -> REJECTED
        opp_piece_sugg = MoveSuggestion(
            rank=1, move=chess.Move.from_uci("e7e5"), uci="e7e5", san="e5", from_square="e7", to_square="e5"
        )
        # 4. Illegal move of White piece (e2e5) -> REJECTED
        illegal_sugg = MoveSuggestion(
            rank=1, move=chess.Move.from_uci("e2e5"), uci="e2e5", san="e5", from_square="e2", to_square="e5"
        )

        kept = filter_valid_user_suggestions(
            board,
            chess.WHITE,
            [empty_sq_sugg, opp_piece_sugg, illegal_sugg, valid_sugg],
        )
        self.assertEqual([s.uci for s in kept], ["e2e4"])

        # When user is Black while it is White's turn -> ALL rejected
        self.assertEqual(filter_valid_user_suggestions(board, chess.BLACK, [valid_sugg]), [])


class TestTurnAndSideLockInAppController(unittest.TestCase):
    """Verify AppController enforces turn/piece/legality guards and cancels work on opponent's turn."""

    def setUp(self) -> None:
        _ensure_qapp()
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self._tmpdir.name)
        self.overlay = ArrowOverlay(initial_geometry=(0, 0, 1000, 800))
        self.panel = ControlPanel(language="en")
        self.calibration = BoardCalibrationOverlay(language="en")
        self.detector = BoardDetector(device_pixel_ratio=1.0, qt_screens=[])
        self.stub_engine = _ControllableStubEngine()
        screen = ScreenInfo(left=0, top=0, width=1000, height=800, device_pixel_ratio=1.0)
        self.region = BoardRegion.from_logical_rect(x=100, y=100, width=400, height=400, screen=screen)
        self.controller = AppController(
            overlay=self.overlay,
            panel=self.panel,
            calibration=self.calibration,
            detector=self.detector,
            engine=self.stub_engine,  # type: ignore[arg-type]
            qt_screens=[screen],
            config_path=tmp / "config.json",
            templates_path=tmp / "templates.npz",
            start_watcher=False,
            start_hotkeys=False,
            verify_region_on_start=False,
        )
        with self.controller._state_lock:
            self.controller.region = self.region
            self.controller.board_visible = True
            self.controller.perspective = "w"

    def tearDown(self) -> None:
        self.controller.shutdown()
        self.panel.close()
        self.overlay.close()
        self.calibration.close()
        _pump_events()
        self._tmpdir.cleanup()

    def test_opponent_turn_clears_arrows_cancels_delay_and_never_starts_analysis(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        # 1. Start in Human Mode on White's turn -> timer scheduled
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(True)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=1.5))
            time.sleep(0.04)
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        _, pending_cb = scheduled[0]
        seq_before = self.controller._analysis_seq

        # 2. User plays 1. e4 -> turn becomes Black (opponent's turn!)
        self.stub_engine.reset_calls()
        self.controller._on_watcher_event(
            WatcherEvent(kind="moves", moves=(chess.Move.from_uci("e2e4"),))
        )
        _pump_events()

        # Sequence incremented (cancelling pending timer), arrows cleared, and engine NOT called
        self.assertGreater(self.controller._analysis_seq, seq_before)
        self.assertEqual(self.controller.board.turn, chess.BLACK)
        self.assertEqual(self.overlay.get_visible_arrows(), [])
        time.sleep(0.06)
        _pump_events()
        self.assertEqual(len(self.stub_engine.calls), 0)

        # Firing the old timer callback must NOT draw any arrow on opponent's turn
        pending_cb()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Calling schedule_analysis directly while it is opponent's turn must NOT call engine
        self.controller.schedule_analysis()
        time.sleep(0.06)
        _pump_events()
        self.assertEqual(len(self.stub_engine.calls), 0)
        self.assertEqual(self.overlay.get_visible_arrows(), [])

    def test_ghost_empty_square_suggestion_from_engine_is_never_drawn(self) -> None:
        # Engine returns a bogus move originating from an empty square (e4 -> e5 on startpos)
        self.stub_engine.custom_suggestions = [
            MoveSuggestion(
                rank=1,
                move=chess.Move.from_uci("e4e5"),
                uci="e4e5",
                san="e5",
                from_square="e4",
                to_square="e5",
                score_cp=50,
            ),
            MoveSuggestion(
                rank=2,
                move=chess.Move.from_uci("e7e5"),  # Opponent's piece!
                uci="e7e5",
                san="e5",
                from_square="e7",
                to_square="e5",
                score_cp=40,
            ),
        ]
        self.controller.schedule_analysis()
        self.assertTrue(self.stub_engine.wait_for_call(timeout=1.5))
        time.sleep(0.05)
        _pump_events()

        # Neither ghost arrow nor opponent-piece arrow may be drawn
        self.assertEqual(self.overlay.get_visible_arrows(), [])

    def test_two_ply_transition_returns_turn_to_user_and_analyzes_cleanly(self) -> None:
        self.stub_engine.reset_calls()
        self.controller._on_watcher_event(
            WatcherEvent(
                kind="moves",
                moves=(chess.Move.from_uci("e2e4"), chess.Move.from_uci("e7e5")),
            )
        )
        self.assertTrue(self.stub_engine.wait_for_call(timeout=1.5))
        time.sleep(0.05)
        _pump_events()

        self.assertEqual(self.controller.board.turn, chess.WHITE)
        self.assertEqual(len(self.stub_engine.calls), 1)
        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        drawn_move = chess.Move.from_uci(arrows[0].uci)
        self.assertIn(drawn_move, self.controller.board.legal_moves)
        piece = self.controller.board.piece_at(drawn_move.from_square)
        self.assertIsNotNone(piece)
        assert piece is not None
        self.assertEqual(piece.color, chess.WHITE)


if __name__ == "__main__":
    unittest.main()
