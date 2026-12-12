"""Unit tests for Phase 2: Gambits UI tab, Golden Amber overlay arrow, and hybrid book/engine flow."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
from PyQt6.QtWidgets import QApplication

from chessinyo.app import AppController
from chessinyo.board_detector import BoardDetector, BoardRegion, ScreenInfo
from chessinyo.control_panel import BoardCalibrationOverlay, ControlPanel
from chessinyo.engine import (
    MoveSuggestion,
    StockfishEngine,
    gambit_book_suggestion,
)
from chessinyo.move_watcher import WatcherEvent
from chessinyo.overlay import ArrowOverlay, SPECIAL_KIND_STYLES, suggestions_to_arrows


_QAPP: QApplication | None = None


def _ensure_qapp() -> QApplication:
    global _QAPP
    app = QApplication.instance()
    if app is None:
        _QAPP = QApplication([])
        return _QAPP
    return app  # type: ignore[return-value]


def _pump_events(cycles: int = 5) -> None:
    app = _ensure_qapp()
    for _ in range(cycles):
        app.processEvents()


def _board_from_sans(*sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


class _RecordingStubEngine:
    """Thread-safe stub StockfishEngine recording every analyze() call and effective play_style."""

    def __init__(self) -> None:
        self.path = "/fake/stockfish"
        self.play_style = "normal"
        self.speed_profile = "balanced"
        self.calls: list[dict] = []
        self._event = threading.Event()

    def set_play_style(self, style: str) -> None:
        self.play_style = style

    def set_speed_profile(self, profile: str) -> None:
        self.speed_profile = profile

    def close(self) -> None:
        pass

    def reset_calls(self) -> None:
        self.calls.clear()
        self._event.clear()

    def wait_for_call(self, timeout: float = 2.0) -> bool:
        return self._event.wait(timeout=timeout)

    def analyze(
        self,
        board: chess.Board,
        time_limit=None,
        multipv=None,
        play_style=None,
        locked_gambit_id=None,
    ) -> list[MoveSuggestion]:
        effective_style = "aggressive" if locked_gambit_id else (play_style or self.play_style)
        self.calls.append(
            {
                "fen": board.fen(),
                "play_style": play_style,
                "effective_style": effective_style,
                "locked_gambit_id": locked_gambit_id,
            }
        )
        move = next(iter(board.legal_moves))
        suggestion = MoveSuggestion(
            rank=1,
            move=move,
            uci=move.uci(),
            san=board.san(move),
            from_square=chess.square_name(move.from_square),
            to_square=chess.square_name(move.to_square),
            score_cp=35,
            mate=None,
            kind="normal",
            tag="",
            is_gambit_book=False,
        )
        self._event.set()
        return [suggestion]


class TestOverlayGoldenBookArrow(unittest.TestCase):
    """Verify #F59E0B Golden Amber styling and ArrowSpec flags for gambit book moves."""

    def setUp(self) -> None:
        _ensure_qapp()
        screen = ScreenInfo(left=0, top=0, width=1440, height=900, device_pixel_ratio=1.0)
        self.region = BoardRegion.from_logical_rect(x=100, y=100, width=400, height=400, screen=screen)

    def test_gambit_book_arrow_uses_golden_amber_hex(self) -> None:
        fill_color, _outline, _shaft, _head = SPECIAL_KIND_STYLES["gambit_book"]
        self.assertEqual((fill_color.red(), fill_color.green(), fill_color.blue()), (0xF5, 0x9E, 0x0B))

    def test_suggestions_to_arrows_marks_gambit_book_and_motor_separately(self) -> None:
        board = _board_from_sans("e4", "c6")
        book_sugg = gambit_book_suggestion("alien_gambit", board)
        self.assertIsNotNone(book_sugg)
        assert book_sugg is not None
        self.assertTrue(book_sugg.is_gambit_book)
        self.assertEqual(book_sugg.kind, "gambit_book")
        self.assertEqual(book_sugg.uci, "d2d4")

        book_arrows = suggestions_to_arrows([book_sugg], self.region, perspective="w")
        self.assertEqual(len(book_arrows), 1)
        self.assertEqual(book_arrows[0].kind, "gambit_book")
        self.assertTrue(book_arrows[0].is_gambit_book)

        motor_move = chess.Move.from_uci("g1f3")
        motor_sugg = MoveSuggestion(
            rank=1,
            move=motor_move,
            uci="g1f3",
            san="Nf3",
            from_square="g1",
            to_square="f3",
            kind="normal",
            is_gambit_book=False,
        )
        motor_arrows = suggestions_to_arrows([motor_sugg], self.region, perspective="w")
        self.assertEqual(motor_arrows[0].kind, "normal")
        self.assertFalse(motor_arrows[0].is_gambit_book)

    def test_overlay_paints_golden_arrow_offscreen_without_error(self) -> None:
        overlay = ArrowOverlay(initial_geometry=(0, 0, 800, 600))
        try:
            board = _board_from_sans("e4", "c6")
            sugg = gambit_book_suggestion("alien_gambit", board)
            assert sugg is not None
            overlay.set_arrows(suggestions_to_arrows([sugg], self.region, perspective="w"))
            _pump_events()
            visible = overlay.get_visible_arrows()
            self.assertEqual(len(visible), 1)
            self.assertTrue(visible[0].is_gambit_book)
            overlay.repaint()
            _pump_events()
        finally:
            overlay.close()


class TestControlPanelGambitTab(unittest.TestCase):
    """Verify Gambits tab layout, lit/dimmed updates, locking, EN/TR switching, and Mini Bar safety."""

    def setUp(self) -> None:
        _ensure_qapp()
        self.panel = ControlPanel(language="en")
        self.panel.show()
        _pump_events()

    def tearDown(self) -> None:
        self.panel.close()
        _pump_events()

    def test_no_board_all_gambits_lit_and_minibar_toggle_safe(self) -> None:
        self.assertEqual(len(self.panel._gambit_buttons), 10)
        for gid, btn in self.panel._gambit_buttons.items():
            self.assertTrue(self.panel.is_gambit_available(gid))
            self.assertTrue(btn.isEnabled())
            self.assertEqual(btn.objectName(), "gambitBtnLit")

        # Toggle drawer, switch tabs, collapse back to Mini Bar without crashing
        self.assertEqual(self.panel.height(), ControlPanel.MINI_BAR_HEIGHT)
        self.panel.set_drawer_open(True)
        _pump_events()
        self.panel.set_drawer_tab("gambits")
        _pump_events()
        self.assertEqual(self.panel.active_drawer_tab, "gambits")
        self.assertGreater(self.panel.height(), ControlPanel.MINI_BAR_HEIGHT)

        self.panel.set_drawer_tab("settings")
        _pump_events()
        self.assertEqual(self.panel.active_drawer_tab, "settings")

        self.panel.set_drawer_open(False)
        _pump_events()
        self.assertEqual(self.panel.height(), ControlPanel.MINI_BAR_HEIGHT)

    def test_lit_and_dimmed_after_1_e4_c6(self) -> None:
        board = _board_from_sans("e4", "c6")
        self.panel.update_gambits_for_board(board, player_side="white")
        _pump_events()

        self.assertTrue(self.panel.is_gambit_available("alien_gambit"))
        self.assertEqual(self.panel._gambit_buttons["alien_gambit"].objectName(), "gambitBtnLit")
        self.assertTrue(self.panel._gambit_buttons["alien_gambit"].isEnabled())

        for dimmed_id in ("danish_gambit", "vienna_gambit", "fried_liver", "smith_morra", "stafford_gambit"):
            self.assertFalse(self.panel.is_gambit_available(dimmed_id))
            self.assertEqual(self.panel._gambit_buttons[dimmed_id].objectName(), "gambitBtnDimmed")
            self.assertFalse(self.panel._gambit_buttons[dimmed_id].isEnabled())

    def test_lock_unlock_and_instant_en_tr_translation(self) -> None:
        emitted: list[object] = []
        self.panel.gambit_lock_changed.connect(emitted.append)

        # Lock Alien Gambit via click
        self.panel._gambit_buttons["alien_gambit"].click()
        _pump_events()
        self.assertEqual(self.panel.locked_gambit_id, "alien_gambit")
        self.assertEqual(emitted[-1], "alien_gambit")
        self.assertEqual(self.panel._gambit_buttons["alien_gambit"].objectName(), "gambitBtnLocked")

        # Update with Win note and verify EN -> TR live re-translation (zero hardcoded English)
        self.panel.set_locked_gambit_state("alien_gambit", in_book=True, note="Win 64% (1.2k games)")
        _pump_events()
        self.assertIn("Alien Gambit • In Book", self.panel.gambit_status_text)
        self.assertIn("Win 64%", self.panel.gambit_status_text)
        self.assertEqual(
            self.panel._gambit_status_label.toolTip(),
            "Alien Gambit • In Book · Win 64% (1.2k games)",
        )

        self.panel.set_language("tr")
        _pump_events()
        self.assertEqual(self.panel._tab_buttons["gambits"].text(), "Gambitler")
        self.assertEqual(self.panel._white_group_header.text(), "BEYAZ")
        self.assertEqual(self.panel._black_group_header.text(), "SİYAH")
        self.assertEqual(self.panel._gambit_clear_btn.text(), "Temizle")
        self.assertIn("Alien Gambiti • Kitap", self.panel.gambit_status_text)
        self.assertIn("Kazanma %64", self.panel.gambit_status_text)
        self.assertNotIn("Win ", self.panel.gambit_status_text)
        self.assertEqual(
            self.panel._gambit_status_label.toolTip(),
            "Alien Gambiti • Kitap · Kazanma %64 (1.2k oyun)",
        )

        # Out-of-book status in TR and EN (including longest gambit name elision check)
        self.panel.set_locked_gambit_state("blackburne_shilling", in_book=False, note="")
        _pump_events()
        self.assertIn("Kitap bitti (Agresif Motor)", self.panel.gambit_status_text)
        self.assertEqual(self.panel._gambit_buttons["blackburne_shilling"].objectName(), "gambitBtnLockedOut")
        self.assertLessEqual(self.panel.width(), ControlPanel.PANEL_WIDTH)

        self.panel.set_language("en")
        _pump_events()
        self.assertIn("Out of Book (Aggressive Engine)", self.panel.gambit_status_text)
        self.assertLessEqual(self.panel.width(), ControlPanel.PANEL_WIDTH)

        # Mini Bar collapsed shows slim locked strip safely without position drift
        pos_before = self.panel.pos()
        self.panel.set_drawer_open(False)
        _pump_events()
        self.assertTrue(self.panel._mini_gambit_bar.isVisible())
        self.assertEqual(
            self.panel.height(),
            ControlPanel.MINI_BAR_HEIGHT + ControlPanel.MINI_GAMBIT_BAR_HEIGHT,
        )
        self.assertEqual(self.panel.pos(), pos_before)

        # Clear button unlocks cleanly
        self.panel._gambit_clear_btn.click()
        _pump_events()
        self.assertIsNone(self.panel.locked_gambit_id)
        self.assertEqual(emitted[-1], None)
        self.assertFalse(self.panel._mini_gambit_bar.isVisible())
        self.assertEqual(self.panel.height(), ControlPanel.MINI_BAR_HEIGHT)
        self.assertEqual(self.panel.pos(), pos_before)

    def test_drawer_tab_switch_never_bloats_settings_height(self) -> None:
        self.panel.set_drawer_open(True)
        self.panel.set_drawer_tab("settings")
        _pump_events()
        settings_h_before = self.panel.height()

        self.panel.set_drawer_tab("gambits")
        _pump_events()
        gambits_h = self.panel.height()
        self.assertGreater(gambits_h, settings_h_before)

        self.panel.set_drawer_tab("settings")
        _pump_events()
        settings_h_after = self.panel.height()
        self.assertEqual(settings_h_after, settings_h_before)

    def test_corrupt_gambits_json_graceful_empty_fallback(self) -> None:
        from chessinyo import gambit_book

        real_json = Path(__file__).resolve().parent.parent / "assets" / "gambits" / "gambits.json"
        with tempfile.TemporaryDirectory() as tmpdir:
            corrupt = Path(tmpdir) / "gambits.json"
            corrupt.write_text("{corrupt json!!!", encoding="utf-8")
            try:
                gambit_book.reload_gambits(corrupt)
                self.assertEqual(gambit_book.list_gambits(), [])
                empty_panel = ControlPanel(language="en")
                try:
                    empty_panel.show()
                    empty_panel.set_drawer_open(True)
                    empty_panel.set_drawer_tab("gambits")
                    _pump_events()
                    self.assertTrue(empty_panel._gambit_empty_label.isVisible())
                    self.assertFalse(empty_panel._white_group_header.isVisible())
                finally:
                    empty_panel.close()
            finally:
                gambit_book.reload_gambits(real_json)


class TestHybridBookAndAggressiveEngineFlow(unittest.TestCase):
    """Verify instant golden book arrows, automatic Aggressive fallback, and New Game reset."""

    def setUp(self) -> None:
        _ensure_qapp()
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self._tmpdir.name)
        self.overlay = ArrowOverlay(initial_geometry=(0, 0, 1000, 800))
        self.panel = ControlPanel(language="en")
        self.calibration = BoardCalibrationOverlay(language="en")
        self.detector = BoardDetector(device_pixel_ratio=1.0, qt_screens=[])
        self.stub_engine = _RecordingStubEngine()
        screen = ScreenInfo(left=0, top=0, width=1000, height=800, device_pixel_ratio=1.0)
        self.region = BoardRegion.from_logical_rect(x=100, y=100, width=400, height=400, screen=screen)
        self.controller = AppController(
            overlay=self.overlay,
            panel=self.panel,
            calibration=self.calibration,
            detector=self.detector,
            engine=self.stub_engine,  # type: ignore[arg-type]
            qt_screens=[ScreenInfo(left=0, top=0, width=1000, height=800, device_pixel_ratio=1.0)],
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
            self.controller.play_style = "normal"

    def tearDown(self) -> None:
        self.controller.shutdown()
        self.panel.close()
        self.overlay.close()
        self.calibration.close()
        _pump_events()
        self._tmpdir.cleanup()

    def test_locked_gambit_instant_book_then_aggressive_fallback_and_reset(self) -> None:
        # 1. Reach 1. e4 c6 and lock Alien Gambit while in Normal mode
        b_ck = _board_from_sans("e4", "c6")
        with self.controller._state_lock:
            self.controller.board = b_ck.copy(stack=False)
        self.controller._update_game_info()
        _pump_events()

        self.assertTrue(self.panel.is_gambit_available("alien_gambit"))
        self.assertFalse(self.panel.is_gambit_available("danish_gambit"))

        self.stub_engine.reset_calls()
        self.controller.on_gambit_lock_changed("alien_gambit")
        _pump_events()

        # Instant book arrow: Stockfish was NOT called, arrow is Golden Amber (gambit_book)
        self.assertEqual(len(self.stub_engine.calls), 0)
        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].uci, "d2d4")
        self.assertEqual(arrows[0].kind, "gambit_book")
        self.assertTrue(arrows[0].is_gambit_book)
        self.assertIn("In Book", self.panel.gambit_status_text)

        # 2. Opponent deviates (1. e4 e5 — out of Alien Gambit book!)
        self.stub_engine.reset_calls()
        b_dev = _board_from_sans("e4", "e5")
        self.controller._on_watcher_event(WatcherEvent(kind="resync_fen", board=b_dev, force_analyze=True))
        self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
        time.sleep(0.05)
        _pump_events()

        # Stockfish called in Aggressive mode despite user being in Normal mode
        self.assertEqual(len(self.stub_engine.calls), 1)
        self.assertEqual(self.stub_engine.calls[0]["play_style"], "aggressive")
        self.assertEqual(self.stub_engine.calls[0]["locked_gambit_id"], "alien_gambit")
        self.assertIn("Out of Book (Aggressive Engine)", self.panel.gambit_status_text)

        # Arrow switched off golden book color back to engine color
        motor_arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(motor_arrows), 1)
        self.assertFalse(motor_arrows[0].is_gambit_book)
        self.assertNotEqual(motor_arrows[0].kind, "gambit_book")

        # 3. New game cleanly resets locked gambit and lights up all White gambits again
        self.stub_engine.reset_calls()
        self.controller._on_watcher_event(WatcherEvent(kind="new_game", perspective="w", force_analyze=True))
        _pump_events()
        self.assertIsNone(self.controller.locked_gambit_id)
        self.assertIsNone(self.panel.locked_gambit_id)
        self.assertTrue(self.panel.is_gambit_available("alien_gambit"))
        self.assertTrue(self.panel.is_gambit_available("danish_gambit"))
        self.assertTrue(self.panel.is_gambit_available("vienna_gambit"))

    def test_no_board_and_board_lost_safe_without_ghost_arrows(self) -> None:
        with self.controller._state_lock:
            self.controller.region = None
            self.controller.board_visible = False

        self.controller._update_game_info()
        self.controller.on_gambit_lock_changed("alien_gambit")
        self.panel.set_drawer_open(True)
        self.panel.set_drawer_tab("gambits")
        self.panel.set_drawer_open(False)
        _pump_events()

        # No ghost arrows when board is not detected, and all gambits remain bright
        self.assertEqual(self.overlay.get_visible_arrows(), [])
        self.assertTrue(self.panel.is_gambit_available("alien_gambit"))
        self.assertTrue(self.panel.is_gambit_available("stafford_gambit"))

        # Board lost clears arrows cleanly without crashing
        self.controller._on_watcher_event(WatcherEvent(kind="board_lost"))
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

    def test_stale_stockfish_result_cannot_overwrite_golden_book_arrow(self) -> None:
        """Race-condition guard: slow earlier Stockfish job must never overwrite instant golden arrow."""
        started = threading.Event()
        release = threading.Event()
        orig_analyze = self.stub_engine.analyze

        def _slow_first_analyze(board, **kwargs):
            started.set()
            release.wait(timeout=3.0)
            return orig_analyze(board, **kwargs)

        self.stub_engine.analyze = _slow_first_analyze  # type: ignore[method-assign]

        # 1. Trigger a normal Stockfish job on startpos (request_id = 1) that blocks inside worker
        with self.controller._state_lock:
            self.controller.board = chess.Board()
        self.controller.schedule_analysis()
        self.assertTrue(started.wait(timeout=2.0), "Worker thread did not start slow analyze()")

        # 2. While worker is still running, transition to 1. e4 c6 and lock Alien Gambit -> instant golden d2d4
        with self.controller._state_lock:
            self.controller.board = _board_from_sans("e4", "c6")
        self.controller.on_gambit_lock_changed("alien_gambit")
        _pump_events()

        golden = self.overlay.get_visible_arrows()
        self.assertEqual(len(golden), 1)
        self.assertEqual(golden[0].uci, "d2d4")
        self.assertEqual(golden[0].kind, "gambit_book")
        self.assertTrue(golden[0].is_gambit_book)

        # 3. Release the stale worker so it finishes and emits _analysis_finished(stale_id)
        release.set()
        time.sleep(0.08)
        _pump_events(cycles=10)

        # Golden book arrow MUST still be intact (not overwritten by stale Stockfish result)
        after_stale = self.overlay.get_visible_arrows()
        self.assertEqual(len(after_stale), 1)
        self.assertEqual(after_stale[0].uci, "d2d4")
        self.assertEqual(after_stale[0].kind, "gambit_book")
        self.assertTrue(after_stale[0].is_gambit_book)

    def test_side_mismatch_rejected_and_auto_cleared_on_flip(self) -> None:
        # Playing White with visible board: locking a Black gambit is rejected
        self.controller.on_gambit_lock_changed("stafford_gambit")
        _pump_events()
        self.assertIsNone(self.controller.locked_gambit_id)
        self.assertIsNone(self.panel.locked_gambit_id)

        # Lock a White gambit, then flip side to Black -> auto-clears lock
        self.controller.on_gambit_lock_changed("alien_gambit")
        _pump_events()
        self.assertEqual(self.controller.locked_gambit_id, "alien_gambit")

        self.controller.on_perspective_changed("b")
        _pump_events()
        self.assertIsNone(self.controller.locked_gambit_id)
        self.assertIsNone(self.panel.locked_gambit_id)

        # Pre-lock Black gambit when no board is calibrated, then board_found as White -> auto-clears
        with self.controller._state_lock:
            self.controller.region = None
            self.controller.board_visible = False
        self.controller.on_gambit_lock_changed("stafford_gambit")
        _pump_events()
        self.assertEqual(self.controller.locked_gambit_id, "stafford_gambit")

        with self.controller._state_lock:
            self.controller.region = self.region
        self.controller._on_watcher_event(
            WatcherEvent(kind="board_found", board=chess.Board(), perspective="w", force_analyze=True)
        )
        _pump_events()
        self.assertIsNone(self.controller.locked_gambit_id)

    def test_user_self_deviation_and_temporary_board_lost_preserve_out_of_book(self) -> None:
        # Lock Alien Gambit on 1. e4 c6, then USER deviates with 2. Nf3 instead of 2. d4
        with self.controller._state_lock:
            self.controller.board = _board_from_sans("e4", "c6")
        self.controller.on_gambit_lock_changed("alien_gambit")
        _pump_events()
        self.assertIn("In Book", self.panel.gambit_status_text)

        # User plays 2. Nf3 (self-deviation) -> opponent's turn -> immediately Out of Book
        self.controller._on_watcher_event(WatcherEvent(kind="moves", moves=(chess.Move.from_uci("g1f3"),)))
        _pump_events()
        self.assertIn("Out of Book (Aggressive Engine)", self.panel.gambit_status_text)
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Opponent replies 2... d5 -> White's turn -> falls back to Aggressive Stockfish
        self.stub_engine.reset_calls()
        self.controller._on_watcher_event(WatcherEvent(kind="moves", moves=(chess.Move.from_uci("d7d5"),)))
        self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
        time.sleep(0.05)
        _pump_events()
        self.assertEqual(self.stub_engine.calls[0]["play_style"], "aggressive")
        self.assertFalse(self.overlay.get_visible_arrows()[0].is_gambit_book)

        # Temporary board_lost mid-game preserves Out of Book status (does NOT revert to golden In Book)
        self.controller._on_watcher_event(WatcherEvent(kind="board_lost"))
        _pump_events()
        self.assertIn("Out of Book (Aggressive Engine)", self.panel.gambit_status_text)

    def test_e2e_alien_ng5_h6_nxf7_and_stafford_black_golden_flows(self) -> None:
        # Alien Gambit: 1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Nf6 5. Ng5 h6 -> instant golden Nxf7
        b_alien = _board_from_sans("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5")
        with self.controller._state_lock:
            self.controller.perspective = "w"
            self.controller.board = b_alien.copy(stack=False)
        self.controller.on_gambit_lock_changed("alien_gambit")
        _pump_events()

        self.stub_engine.reset_calls()
        self.controller._on_watcher_event(WatcherEvent(kind="moves", moves=(chess.Move.from_uci("h7h6"),)))
        _pump_events()
        self.assertEqual(len(self.stub_engine.calls), 0)
        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].uci, "g5f7")
        self.assertTrue(arrows[0].is_gambit_book)

        # Stafford Gambit (Black): 1. e4 e5 2. Nf3 Nf6 3. Nxe5 -> instant golden Nc6
        b_stafford = _board_from_sans("e4", "e5", "Nf3", "Nf6", "Nxe5")
        with self.controller._state_lock:
            self.controller.perspective = "b"
            self.controller.board = b_stafford.copy(stack=False)
            self.controller.locked_gambit_id = None
        self.stub_engine.reset_calls()
        self.controller.on_gambit_lock_changed("stafford_gambit")
        _pump_events()

        self.assertEqual(len(self.stub_engine.calls), 0)
        s_arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(s_arrows), 1)
        self.assertEqual(s_arrows[0].uci, "b8c6")
        self.assertEqual(s_arrows[0].kind, "gambit_book")
        self.assertTrue(s_arrows[0].is_gambit_book)

    def test_stockfish_engine_analyze_hybrid_book_and_aggressive_fallback(self) -> None:
        engine = StockfishEngine(stockfish_path="/fake/stockfish", play_style="normal")

        # In-book position returns instantly without even starting Stockfish UCI process
        b_book = _board_from_sans("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "h6")
        res_book = engine.analyze(b_book, locked_gambit_id="alien_gambit")
        self.assertEqual(len(res_book), 1)
        self.assertEqual(res_book[0].uci, "g5f7")
        self.assertTrue(res_book[0].is_gambit_book)
        self.assertEqual(res_book[0].kind, "gambit_book")
        self.assertIsNone(engine._engine)

        # Out-of-book position forces active_style='aggressive' on _analyze_unlocked
        engine._engine = MagicMock()
        captured_kwargs: dict = {}

        def _fake_analyze_unlocked(**kwargs):
            captured_kwargs.update(kwargs)
            m = chess.Move.from_uci("g1f3")
            return [
                MoveSuggestion(
                    rank=1,
                    move=m,
                    uci="g1f3",
                    san="Nf3",
                    from_square="g1",
                    to_square="f3",
                    kind="normal",
                    is_gambit_book=False,
                )
            ]

        engine._analyze_unlocked = _fake_analyze_unlocked  # type: ignore[method-assign]
        b_out = _board_from_sans("e4", "e5")
        res_out = engine.analyze(b_out, locked_gambit_id="alien_gambit")
        self.assertEqual(len(res_out), 1)
        self.assertFalse(res_out[0].is_gambit_book)
        self.assertEqual(captured_kwargs["active_style"], "aggressive")
        self.assertFalse(captured_kwargs["allow_legacy_gambit"])


if __name__ == "__main__":
    unittest.main()
