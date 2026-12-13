"""Unit tests for Human Mode (v1.2.0): UI toggle, natural move selection, dynamic delay, and race guards."""

from __future__ import annotations

import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import chess
import chess.engine
from PyQt6.QtGui import QFontMetrics
from PyQt6.QtWidgets import QApplication

from chessinyo.app import (
    HUMAN_DELAY_BOOK,
    HUMAN_DELAY_COMPLEX,
    HUMAN_DELAY_NORMAL,
    HUMAN_DELAY_SIMPLE,
    AppController,
    classify_position_complexity,
    compute_human_arrow_delay,
)
from chessinyo.board_detector import (
    AppConfig,
    BoardDetector,
    BoardRegion,
    ScreenInfo,
    load_full_config,
    save_app_config,
)
from chessinyo.control_panel import BoardCalibrationOverlay, ControlPanel
from chessinyo.engine import (
    HUMAN_MODE_MULTIPV,
    MoveSuggestion,
    StockfishEngine,
    _RawCandidate,
    compute_win_percent,
    filter_human_candidates,
    score_move_naturalness,
    select_human_candidate,
    try_find_stockfish_path,
)
from chessinyo.move_watcher import WatcherEvent
from chessinyo.overlay import ArrowOverlay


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


def _board_from_sans(*sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


def _make_raw_candidate(
    board: chess.Board,
    san_or_uci: str,
    pov_cp: int | None = None,
    pov_mate: int | None = None,
) -> _RawCandidate:
    try:
        move = board.parse_san(san_or_uci)
    except ValueError:
        move = chess.Move.from_uci(san_or_uci)
    white_cp = pov_cp if board.turn == chess.WHITE else (-pov_cp if pov_cp is not None else None)
    white_mate = pov_mate if board.turn == chess.WHITE else (-pov_mate if pov_mate is not None else None)
    return _RawCandidate(
        move=move,
        uci=move.uci(),
        san=board.san(move),
        white_cp=white_cp,
        white_mate=white_mate,
        pov_cp=pov_cp,
        pov_mate=pov_mate,
    )


class _HumanStubEngine:
    """Thread-safe stub engine recording human_mode flag and returning configurable suggestions."""

    def __init__(self) -> None:
        self.path = "/fake/stockfish"
        self.play_style = "normal"
        self.speed_profile = "balanced"
        self.human_mode = False
        self.calls: list[dict] = []
        self._event = threading.Event()
        self.next_top_win_gap: float | None = 2.0
        self.next_close_count: int = 2
        self.next_move_uci: str | None = None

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

    def wait_for_call(self, timeout: float = 2.0) -> bool:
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
        eff_human = bool(human_mode) if human_mode is not None else self.human_mode
        self.calls.append(
            {
                "fen": board.fen(),
                "human_mode": eff_human,
                "locked_gambit_id": locked_gambit_id,
            }
        )
        if self.next_move_uci:
            move = chess.Move.from_uci(self.next_move_uci)
            if move not in board.legal_moves:
                move = next(iter(board.legal_moves))
        else:
            move = next(iter(board.legal_moves))
        suggestion = MoveSuggestion(
            rank=1,
            move=move,
            uci=move.uci(),
            san=board.san(move),
            from_square=chess.square_name(move.from_square),
            to_square=chess.square_name(move.to_square),
            score_cp=30,
            mate=None,
            kind="normal",
            tag="",
            is_gambit_book=False,
            top_win_gap=self.next_top_win_gap,
            close_candidate_count=self.next_close_count,
        )
        self._event.set()
        return [suggestion]


class TestHumanModeEngine(unittest.TestCase):
    """Verify Win% calculation, <= 9% filter, forced-move selection, naturalness, and MultiPV=4."""

    def test_compute_win_percent_formula_and_mates(self) -> None:
        self.assertAlmostEqual(compute_win_percent(0), 50.0, places=6)
        expected_100 = 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-0.00368208 * 100.0)) - 1.0)
        self.assertAlmostEqual(compute_win_percent(100), expected_100, places=6)
        self.assertAlmostEqual(compute_win_percent(-100), 100.0 - expected_100, places=6)
        self.assertEqual(compute_win_percent(None, pov_mate=3), 100.0)
        self.assertEqual(compute_win_percent(None, pov_mate=-2), 0.0)

    def test_win_loss_filter_keeps_within_9_percent_and_rejects_blunders_and_missed_mates(self) -> None:
        board = chess.Board()
        # At cp=0 (50.0% Win):
        #  -45 cp -> ~45.9% Win (loss ~4.1% <= 9%) -> accepted
        #  -80 cp -> ~42.7% Win (loss ~7.3%, in 5%-9% light human inaccuracy band) -> accepted
        # -115 cp -> ~39.6% Win (loss ~10.4% > 9%) -> rejected
        # -250 cp -> ~28.5% Win (loss ~21.5% > 9%, blunder) -> rejected
        c1 = _make_raw_candidate(board, "e4", pov_cp=0)
        c2 = _make_raw_candidate(board, "d4", pov_cp=-45)
        c3 = _make_raw_candidate(board, "Nf3", pov_cp=-80)
        c4 = _make_raw_candidate(board, "c4", pov_cp=-115)
        c5 = _make_raw_candidate(board, "g4", pov_cp=-250)

        loss_c3 = compute_win_percent(0) - compute_win_percent(-80)
        loss_c4 = compute_win_percent(0) - compute_win_percent(-115)
        self.assertGreater(loss_c3, 5.0)
        self.assertLessEqual(loss_c3, 9.0)
        self.assertGreater(loss_c4, 9.0)

        valid, top_gap = filter_human_candidates([c1, c2, c3, c4, c5])
        self.assertEqual([c.uci for c in valid], ["e2e4", "d2d4", "g1f3"])
        self.assertAlmostEqual(top_gap, compute_win_percent(0) - compute_win_percent(-45), places=4)

        # Missing forced mate (top is M7, second is +1200 cp which would otherwise be ~98.8% Win)
        m1 = _make_raw_candidate(board, "e4", pov_mate=7)
        m2 = _make_raw_candidate(board, "d4", pov_cp=1200)
        valid_mate, _ = filter_human_candidates([m1, m2])
        self.assertEqual([c.uci for c in valid_mate], ["e2e4"])

        # Walking into forced mate even in an already-losing position (-900 cp -> 3.5% Win vs M-2 -> 0% Win)
        d1 = _make_raw_candidate(board, "e4", pov_cp=-900)
        d2 = _make_raw_candidate(board, "d4", pov_mate=-2)
        valid_def, _ = filter_human_candidates([d1, d2])
        self.assertEqual([c.uci for c in valid_def], ["e2e4"])

    def test_softened_weights_allow_reasonable_picks_of_light_inaccuracy_natural_moves(self) -> None:
        board = _board_from_sans("e4", "e5", "Nf3", "Nc6")
        # 1st best (Bb5, +20 cp), 2nd (Bc4, -55 cp -> ~6.9% Win% loss), 3rd (Nc3, -65 cp -> ~7.8% Win% loss)
        c1 = _make_raw_candidate(board, "Bb5", pov_cp=20)
        c2 = _make_raw_candidate(board, "Bc4", pov_cp=-55)
        c3 = _make_raw_candidate(board, "Nc3", pov_cp=-65)
        c4 = _make_raw_candidate(board, "Na3", pov_cp=-180)  # > 9% Win% loss -> filtered out

        rng = random.Random(2026)
        picks = [select_human_candidate(board, [c1, c2, c3, c4], rng=rng)[0].uci for _ in range(300)]
        self.assertNotIn(c4.uci, picks)
        best_count = picks.count(c1.uci)
        inaccuracy_count = picks.count(c2.uci) + picks.count(c3.uci)
        # 1st move shouldn't dominate overwhelmingly; natural 5%-9% alternatives get meaningful share
        self.assertGreater(best_count, 60)
        self.assertLess(best_count, 240)
        self.assertGreater(inaccuracy_count, 60)

    def test_forced_move_always_selects_best_move_directly(self) -> None:
        board = _board_from_sans("e4", "e5", "Nf3", "Nc6")
        # 2nd move loses > 9% Win% -> forced best move must always be selected (even if it looks unusual)
        c1 = _make_raw_candidate(board, "a3", pov_cp=130)
        c2 = _make_raw_candidate(board, "Bb5", pov_cp=0)
        c3 = _make_raw_candidate(board, "Bc4", pov_cp=-60)

        rng = random.Random(42)
        for _ in range(30):
            chosen, top_gap, close_count = select_human_candidate(board, [c1, c2, c3], rng=rng)
            self.assertEqual(chosen.uci, c1.uci)
            self.assertEqual(close_count, 1)
            self.assertGreater(top_gap, 9.0)

    def test_naturalness_prefers_castling_and_development_over_robotic_prophylaxis(self) -> None:
        # Italian position where White can castle (O-O), develop (Nc3), or play prophylactic a3/h3/Kf1
        board = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5")
        s_castle = score_move_naturalness(board, board.parse_san("O-O"))
        s_dev = score_move_naturalness(board, board.parse_san("Nc3"))
        s_h3 = score_move_naturalness(board, board.parse_san("h3"))
        s_a3 = score_move_naturalness(board, board.parse_san("a3"))
        s_kf1 = score_move_naturalness(board, board.parse_san("Kf1"))

        self.assertGreater(s_castle, s_h3)
        self.assertGreater(s_castle, s_a3)
        self.assertGreater(s_castle, s_kf1)
        self.assertGreater(s_dev, s_h3)
        self.assertGreater(s_dev, s_kf1)

        # In a close eval position, weighted selection should strongly prefer O-O over passive Kh1
        board_castled = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4", "Bc5", "O-O", "Nf6")
        c_kh1 = _make_raw_candidate(board_castled, "Kh1", pov_cp=15)
        c_nc3 = _make_raw_candidate(board_castled, "Nc3", pov_cp=10)
        c_d4 = _make_raw_candidate(board_castled, "d4", pov_cp=10)
        rng = random.Random(123)
        picks = [select_human_candidate(board_castled, [c_kh1, c_nc3, c_d4], rng=rng)[0].uci for _ in range(200)]
        natural_picks = sum(1 for u in picks if u in (c_nc3.uci, c_d4.uci))
        self.assertGreater(natural_picks, 170)

    def test_stockfish_engine_uses_multipv_4_and_preserves_locked_gambit_book(self) -> None:
        engine = StockfishEngine(stockfish_path="/fake/stockfish", play_style="normal", human_mode=True)

        # Locked gambit book move ALWAYS returns golden book move immediately even in Human Mode
        b_book = _board_from_sans("e4", "c6")
        res_book = engine.analyze(b_book, locked_gambit_id="alien_gambit", human_mode=True)
        self.assertEqual(len(res_book), 1)
        self.assertEqual(res_book[0].uci, "d2d4")
        self.assertTrue(res_book[0].is_gambit_book)
        self.assertIsNone(engine._engine)

        # Normal Stockfish analysis with human_mode=True must request multipv=4
        mock_uci = MagicMock()
        board = chess.Board()
        mock_uci.analyse.return_value = [
            {"multipv": 1, "pv": [chess.Move.from_uci("e2e4")], "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE)},
            {"multipv": 2, "pv": [chess.Move.from_uci("d2d4")], "score": chess.engine.PovScore(chess.engine.Cp(25), chess.WHITE)},
            {"multipv": 3, "pv": [chess.Move.from_uci("g1f3")], "score": chess.engine.PovScore(chess.engine.Cp(20), chess.WHITE)},
            {"multipv": 4, "pv": [chess.Move.from_uci("a2a3")], "score": chess.engine.PovScore(chess.engine.Cp(-120), chess.WHITE)},
        ]
        engine._engine = mock_uci

        suggestions = engine.analyze(board, human_mode=True)
        _, call_kwargs = mock_uci.analyse.call_args
        self.assertEqual(call_kwargs["multipv"], HUMAN_MODE_MULTIPV)
        self.assertEqual(len(suggestions), 1)
        self.assertIn(suggestions[0].uci, ("e2e4", "d2d4", "g1f3"))
        self.assertNotEqual(suggestions[0].uci, "a2a3")
        self.assertEqual(suggestions[0].close_candidate_count, 3)

    def test_multipv_resets_cleanly_when_human_mode_turned_off_and_nonblocking_toggle(self) -> None:
        # 1. Mock UCI verification: Human ON (MultiPV=4) -> Human OFF (MultiPV=1, zero leak)
        engine = StockfishEngine(stockfish_path="/fake/stockfish", multipv=1, play_style="normal")
        mock_uci = MagicMock()
        board = chess.Board()
        mock_uci.analyse.return_value = [
            {"multipv": 1, "pv": [chess.Move.from_uci("e2e4")], "score": chess.engine.PovScore(chess.engine.Cp(30), chess.WHITE)},
        ]
        engine._engine = mock_uci

        engine.set_human_mode(True)
        engine.analyze(board)
        self.assertEqual(mock_uci.analyse.call_args.kwargs["multipv"], HUMAN_MODE_MULTIPV)

        engine.set_human_mode(False)
        engine.analyze(board)
        self.assertEqual(mock_uci.analyse.call_args.kwargs["multipv"], 1)

        # 2. set_human_mode must NOT block behind an active Stockfish search holding _lock
        with engine._lock:
            done = threading.Event()

            def _toggle() -> None:
                engine.set_human_mode(True)
                done.set()

            t = threading.Thread(target=_toggle)
            t.start()
            self.assertTrue(done.wait(timeout=0.5), "set_human_mode blocked on engine._lock!")
            t.join(timeout=0.5)

        # 3. Real Stockfish UCI check (if installed on host): MultiPV resets from 4 back to 1
        sf_path = try_find_stockfish_path(search_system=True)
        if sf_path is not None:
            with StockfishEngine(stockfish_path=sf_path, multipv=1, play_style="normal") as real_eng:
                real_eng.set_human_mode(True)
                real_eng.analyze(board, time_limit=0.05)
                self.assertEqual(real_eng._engine.protocol.config.get("MultiPV"), HUMAN_MODE_MULTIPV)

                real_eng.set_human_mode(False)
                real_eng.analyze(board, time_limit=0.05)
                self.assertEqual(real_eng._engine.protocol.config.get("MultiPV"), 1)


class TestHumanModeUIAndConfig(unittest.TestCase):
    """Verify Settings tab Human Mode toggle, EN/TR switching, and config persistence."""

    def setUp(self) -> None:
        _ensure_qapp()
        self.panel = ControlPanel(language="en")
        self.panel.show()
        _pump_events()

    def tearDown(self) -> None:
        self.panel.close()
        _pump_events()

    def test_settings_toggle_default_off_click_and_instant_en_tr(self) -> None:
        self.assertFalse(self.panel.human_mode)
        self.assertFalse(self.panel._human_mode_btn.isChecked())
        self.assertEqual(self.panel._human_mode_label.text(), "Human Mode")
        self.assertEqual(
            self.panel._human_mode_btn.toolTip(),
            "Natural move selection & human-like arrow delay",
        )
        self.assertEqual(self.panel._human_mode_btn.text(), "OFF")

        emitted: list[bool] = []
        self.panel.human_mode_toggled.connect(emitted.append)

        self.panel._human_mode_btn.click()
        _pump_events()
        self.assertTrue(self.panel.human_mode)
        self.assertTrue(self.panel._human_mode_btn.isChecked())
        self.assertEqual(emitted, [True])
        self.assertEqual(self.panel._human_mode_btn.objectName(), "humanPillOn")
        self.assertEqual(self.panel._human_mode_btn.text(), "ON")

        # Instant EN -> TR translation updates title, description/tooltip, and ON label
        self.panel.set_language("tr")
        _pump_events()
        self.assertEqual(self.panel._human_mode_label.text(), "Doğal Mod")
        self.assertEqual(
            self.panel._human_mode_btn.toolTip(),
            "Doğal hamle seçimi ve insansı ok gecikmesi",
        )
        self.assertEqual(self.panel._human_mode_btn.text(), "AÇIK")
        self.assertLessEqual(self.panel.width(), ControlPanel.PANEL_WIDTH)

        # Toggle OFF in Turkish
        self.panel._human_mode_btn.click()
        _pump_events()
        self.assertFalse(self.panel.human_mode)
        self.assertEqual(emitted, [True, False])
        self.assertEqual(self.panel._human_mode_btn.objectName(), "humanPillOff")
        self.assertEqual(self.panel._human_mode_btn.text(), "KAPALI")

    def test_settings_human_mode_row_fits_342px_without_clipping_en_tr(self) -> None:
        self.panel.set_drawer_open(True)
        self.panel.set_drawer_tab("settings")
        _pump_events()

        btn_widths: set[int] = set()
        for lang, expected_desc in (
            ("en", "Natural move selection & human-like arrow delay"),
            ("tr", "Doğal hamle seçimi ve insansı ok gecikmesi"),
        ):
            self.panel.set_language(lang)
            for enabled in (False, True):
                self.panel.set_human_mode(enabled)
                _pump_events()
                self.assertEqual(self.panel.width(), ControlPanel.PANEL_WIDTH)
                self.assertEqual(self.panel._human_mode_desc.text(), expected_desc)
                self.assertNotIn("…", self.panel._human_mode_desc.text())

                fm_desc = QFontMetrics(self.panel._human_mode_desc.font())
                fm_btn = QFontMetrics(self.panel._human_mode_btn.font())
                self.assertLessEqual(
                    fm_desc.horizontalAdvance(expected_desc),
                    self.panel._human_mode_desc.width(),
                )
                self.assertLessEqual(
                    fm_btn.horizontalAdvance(self.panel._human_mode_btn.text()) + 12,
                    self.panel._human_mode_btn.width(),
                )
                btn_widths.add(self.panel._human_mode_btn.width())

        # Fixed toggle button width prevents horizontal shift between ON/OFF and AÇIK/KAPALI
        self.assertEqual(len(btn_widths), 1)

    def test_config_persists_human_mode_and_defaults_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = Path(tmpdir) / "config.json"
            self.assertFalse(load_full_config(config_path=cfg_path).human_mode)

            save_app_config(
                region=None,
                perspective="w",
                speed_profile="balanced",
                play_style="normal",
                language="tr",
                human_mode=True,
                config_path=cfg_path,
                preserve_unspecified=False,
            )
            loaded = load_full_config(config_path=cfg_path)
            self.assertTrue(loaded.human_mode)
            self.assertEqual(loaded.language, "tr")

            # Corrupt non-bool value falls back safely to False
            cfg_path.write_text('{"human_mode": "false"}', encoding="utf-8")
            self.assertFalse(load_full_config(config_path=cfg_path).human_mode)


class TestHumanModeAppFlow(unittest.TestCase):
    """Verify dynamic complexity delays, 0 delay when OFF, cache stability, and race-condition guards."""

    def setUp(self) -> None:
        _ensure_qapp()
        self._tmpdir = tempfile.TemporaryDirectory()
        tmp = Path(self._tmpdir.name)
        self.overlay = ArrowOverlay(initial_geometry=(0, 0, 1000, 800))
        self.panel = ControlPanel(language="en")
        self.calibration = BoardCalibrationOverlay(language="en")
        self.detector = BoardDetector(device_pixel_ratio=1.0, qt_screens=[])
        self.stub_engine = _HumanStubEngine()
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
            self.controller.play_style = "normal"

    def tearDown(self) -> None:
        self.controller.shutdown()
        self.panel.close()
        self.overlay.close()
        self.calibration.close()
        _pump_events()
        self._tmpdir.cleanup()

    def test_complexity_delay_ranges(self) -> None:
        rng = random.Random(7)

        # 1. Book move -> 0.3s - 0.8s
        b_start = chess.Board()
        m_e4 = chess.Move.from_uci("e2e4")
        book_sugg = MoveSuggestion(
            rank=1, move=m_e4, uci="e2e4", san="e4", from_square="e2", to_square="e4",
            kind="gambit_book", is_gambit_book=True,
        )
        self.assertEqual(classify_position_complexity(b_start, [book_sugg]), "book")
        for _ in range(20):
            d = compute_human_arrow_delay(b_start, [book_sugg], rng=rng)
            self.assertGreaterEqual(d, HUMAN_DELAY_BOOK[0])
            self.assertLessEqual(d, HUMAN_DELAY_BOOK[1])

        # 2. Simple (forced single legal move & big Win% gap) -> 0.4s - 0.9s
        b_one_legal = chess.Board("k7/8/2K5/8/8/8/8/R7 b - - 0 1")  # Ra1 checks a8, only Kb8!
        self.assertEqual(b_one_legal.legal_moves.count(), 1)
        only_move = next(iter(b_one_legal.legal_moves))
        simple_sugg = MoveSuggestion(
            rank=1, move=only_move, uci=only_move.uci(), san=b_one_legal.san(only_move),
            from_square=chess.square_name(only_move.from_square),
            to_square=chess.square_name(only_move.to_square),
            top_win_gap=100.0, close_candidate_count=1,
        )
        self.assertEqual(classify_position_complexity(b_one_legal, [simple_sugg]), "simple")
        for _ in range(20):
            d = compute_human_arrow_delay(b_one_legal, [simple_sugg], rng=rng)
            self.assertGreaterEqual(d, HUMAN_DELAY_SIMPLE[0])
            self.assertLessEqual(d, HUMAN_DELAY_SIMPLE[1])

        # Big Win% gap on normal board -> also simple
        gap_sugg = MoveSuggestion(
            rank=1, move=m_e4, uci="e2e4", san="e4", from_square="e2", to_square="e4",
            top_win_gap=18.5, close_candidate_count=1,
        )
        self.assertEqual(classify_position_complexity(b_start, [gap_sugg]), "simple")

        # 3. Normal position -> 1.0s - 2.2s
        norm_sugg = MoveSuggestion(
            rank=1, move=m_e4, uci="e2e4", san="e4", from_square="e2", to_square="e4",
            top_win_gap=1.5, close_candidate_count=3,
        )
        self.assertEqual(classify_position_complexity(b_start, [norm_sugg]), "normal")
        for _ in range(20):
            d = compute_human_arrow_delay(b_start, [norm_sugg], rng=rng)
            self.assertGreaterEqual(d, HUMAN_DELAY_NORMAL[0])
            self.assertLessEqual(d, HUMAN_DELAY_NORMAL[1])

        # 4. Complex middlegame position (many legal moves + multiple close candidates) -> 2.0s - 4.2s
        b_complex = _board_from_sans(
            "e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Ba4", "Nf6", "O-O", "Be7",
            "Re1", "b5", "Bb3", "d6", "c3", "O-O", "h3", "Nb8", "d4", "Nbd7",
        )
        self.assertGreaterEqual(b_complex.legal_moves.count(), 30)
        cm = next(iter(b_complex.legal_moves))
        complex_sugg = MoveSuggestion(
            rank=1, move=cm, uci=cm.uci(), san=b_complex.san(cm),
            from_square=chess.square_name(cm.from_square),
            to_square=chess.square_name(cm.to_square),
            top_win_gap=1.0, close_candidate_count=3,
        )
        self.assertEqual(classify_position_complexity(b_complex, [complex_sugg]), "complex")
        for _ in range(20):
            d = compute_human_arrow_delay(b_complex, [complex_sugg], rng=rng)
            self.assertGreaterEqual(d, HUMAN_DELAY_COMPLEX[0])
            self.assertLessEqual(d, HUMAN_DELAY_COMPLEX[1])

    def test_human_mode_off_has_zero_delay(self) -> None:
        self.assertFalse(self.controller.human_mode)
        self.stub_engine.next_move_uci = "e2e4"
        with patch("chessinyo.app.QTimer.singleShot") as mock_timer:
            self.controller.schedule_analysis()
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
            mock_timer.assert_not_called()

        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].uci, "e2e4")

    def test_stale_delayed_arrow_blocked_when_request_id_changes_or_board_lost_or_mode_disabled(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        self.stub_engine.next_move_uci = "e2e4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(True)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()

        # Timer was scheduled, but arrow must NOT be visible yet
        self.assertEqual(len(scheduled), 1)
        delay_ms, stale_cb = scheduled[0]
        self.assertGreaterEqual(delay_ms, int(HUMAN_DELAY_NORMAL[0] * 1000))
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Scenario A: Board changes (new move -> increments _analysis_seq) BEFORE timer fires
        self.controller._on_watcher_event(
            WatcherEvent(kind="moves", moves=(chess.Move.from_uci("e2e4"),))
        )
        _pump_events()
        stale_cb()  # Fire stale timer callback manually
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Scenario B: New position for White, schedule timer, then board_lost BEFORE timer fires
        scheduled.clear()
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "g1f3"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller._on_watcher_event(
                WatcherEvent(kind="moves", moves=(chess.Move.from_uci("e7e5"),))
            )
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()

        self.assertEqual(len(scheduled), 1)
        _, board_lost_cb = scheduled[0]
        self.controller._on_watcher_event(WatcherEvent(kind="board_lost"))
        _pump_events()
        board_lost_cb()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Scenario C: Board returns, timer scheduled, user turns OFF Human Mode BEFORE timer fires
        scheduled.clear()
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "d2d4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller._on_watcher_event(
                WatcherEvent(kind="board_found", board=_board_from_sans("e4", "e5"), perspective="w", force_analyze=True)
            )
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()

        self.assertEqual(len(scheduled), 1)
        _, human_off_cb = scheduled[0]
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Turn Human Mode OFF -> immediately re-analyzes with 0 delay and draws fresh move (b1c3)
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "b1c3"
        self.controller.on_human_mode_changed(False)
        self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
        time.sleep(0.04)
        _pump_events()

        arrows_now = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows_now), 1)
        self.assertEqual(arrows_now[0].uci, "b1c3")

        # Now fire the old Human Mode timer callback -> MUST NOT overwrite b1c3 with stale d2d4
        human_off_cb()
        _pump_events()
        arrows_after = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows_after), 1)
        self.assertEqual(arrows_after[0].uci, "b1c3")

    def test_valid_delayed_arrow_draws_and_caches_per_human_mode_without_jumping(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        self.stub_engine.next_move_uci = "e2e4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(True)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()

        self.assertEqual(len(scheduled), 1)
        _, cb = scheduled[0]
        cb()
        _pump_events()

        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].uci, "e2e4")

        # Repeated schedule_analysis on the exact same position in Human Mode reuses cache (no jump / no Stockfish re-roll)
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "d2d4"
        self.controller.schedule_analysis()
        _pump_events()
        self.assertEqual(len(self.stub_engine.calls), 0)
        self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "e2e4")

    def test_locked_gambit_book_uses_short_delay_in_human_mode_and_respects_stale_guard(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        with self.controller._state_lock:
            self.controller.board = _board_from_sans("e4", "c6")
            self.controller.human_mode = True

        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_gambit_lock_changed("alien_gambit")
            _pump_events()

        self.assertEqual(len(self.stub_engine.calls), 0)
        self.assertEqual(len(scheduled), 1)
        delay_ms, book_cb = scheduled[0]
        self.assertGreaterEqual(delay_ms, int(HUMAN_DELAY_BOOK[0] * 1000))
        self.assertLessEqual(delay_ms, int(HUMAN_DELAY_BOOK[1] * 1000))
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        book_cb()
        _pump_events()
        arrows = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows), 1)
        self.assertEqual(arrows[0].uci, "d2d4")
        self.assertTrue(arrows[0].is_gambit_book)

    def test_cache_hit_draws_immediately_without_rewaiting_or_overlapping_timers(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        # 1. Initial Human Mode analysis & commit on startpos -> caches e2e4
        self.stub_engine.next_move_uci = "e2e4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(True)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        scheduled[0][1]()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "e2e4")

        # 2. Board scrolled away (board_lost) and back (board_found) -> instant redraw, 0 timer, 0 Stockfish
        scheduled.clear()
        self.stub_engine.reset_calls()
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller._on_watcher_event(WatcherEvent(kind="board_lost"))
            _pump_events()
            self.assertEqual(self.overlay.get_visible_arrows(), [])

            self.controller._on_watcher_event(
                WatcherEvent(kind="board_found", board=chess.Board(), perspective="w", force_analyze=False)
            )
            _pump_events()

        self.assertEqual(len(scheduled), 0)
        self.assertEqual(len(self.stub_engine.calls), 0)
        self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "e2e4")

        # 3. Toggle Human Mode OFF (instant full-strength d2d4), then toggle back ON on same position -> instant cached e2e4
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "d2d4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(False)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
            self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "d2d4")
            self.assertFalse(self.stub_engine.calls[-1]["human_mode"])

            self.stub_engine.reset_calls()
            self.stub_engine.next_move_uci = "g1f3"
            self.controller.on_human_mode_changed(True)
            _pump_events()

        self.assertEqual(len(scheduled), 0)
        self.assertEqual(len(self.stub_engine.calls), 0)
        self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "e2e4")

        # 4. New game clears Human Mode cache -> fresh analysis + delay runs again
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "g1f3"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_new_game()
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        self.assertEqual(len(self.stub_engine.calls), 1)

    def test_race_guards_on_new_game_perspective_flip_and_gambit_toggle(self) -> None:
        scheduled: list[tuple[int, object]] = []

        def _capture_timer(ms: int, callback) -> None:
            scheduled.append((ms, callback))

        # A. Perspective flip during pending Human Mode delay -> stale callback ignored
        self.stub_engine.next_move_uci = "e2e4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(True)
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        _, flip_stale_cb = scheduled[0]

        self.controller.on_perspective_changed("b")
        _pump_events()
        flip_stale_cb()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # B. New game during pending Human Mode delay -> old mid-game callback ignored
        scheduled.clear()
        self.stub_engine.reset_calls()
        self.controller.on_perspective_changed("w")
        with self.controller._state_lock:
            self.controller.board = _board_from_sans("e4", "e5")
        self.stub_engine.next_move_uci = "g1f3"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.schedule_analysis()
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        _, new_game_stale_cb = scheduled[0]

        scheduled.clear()
        self.stub_engine.reset_calls()
        self.stub_engine.next_move_uci = "d2d4"
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_new_game()
            self.assertTrue(self.stub_engine.wait_for_call(timeout=2.0))
            time.sleep(0.04)
            _pump_events()

        # Fire stale mid-game callback -> must NOT draw g1f3 on the new game's startpos
        new_game_stale_cb()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # C. Locked gambit in book: Human Mode ON schedules short delay -> turning OFF draws golden book arrow IMMEDIATELY
        scheduled.clear()
        with self.controller._state_lock:
            self.controller.board = _board_from_sans("e4", "c6")
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_gambit_lock_changed("alien_gambit")
            _pump_events()
        self.assertEqual(len(scheduled), 1)
        _, book_stale_cb = scheduled[0]
        self.assertEqual(self.overlay.get_visible_arrows(), [])

        # Toggle Human Mode OFF while book timer is pending -> golden d2d4 draws immediately with 0 delay
        scheduled.clear()
        with patch("chessinyo.app.QTimer.singleShot", side_effect=_capture_timer):
            self.controller.on_human_mode_changed(False)
            _pump_events()
        self.assertEqual(len(scheduled), 0)
        arrows_off = self.overlay.get_visible_arrows()
        self.assertEqual(len(arrows_off), 1)
        self.assertEqual(arrows_off[0].uci, "d2d4")
        self.assertTrue(arrows_off[0].is_gambit_book)

        # Stale book timer firing after Human Mode OFF causes no error and leaves golden arrow intact
        book_stale_cb()
        _pump_events()
        self.assertEqual(self.overlay.get_visible_arrows()[0].uci, "d2d4")
        self.assertTrue(self.overlay.get_visible_arrows()[0].is_gambit_book)


if __name__ == "__main__":
    unittest.main()
