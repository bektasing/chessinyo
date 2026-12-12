"""Unit tests for the hybrid Study PGN + Priority BFS + Stockfish Blunder Filter builder."""

from __future__ import annotations

import io
from pathlib import Path
import unittest

import chess
import chess.pgn

import scripts.build_gambits as bg


class _FakeBlunderFilter:
    """Deterministic stub StockfishBlunderFilter for unit testing candidate rejection."""

    available = True

    def __init__(self, evals: dict[str, tuple[int | None, int | None]], min_cp: int = -250) -> None:
        self._evals = evals
        self._min_cp = min_cp

    def evaluate_move(self, board: chess.Board, move: chess.Move, side: str):
        return self._evals.get(move.uci(), (0, None))

    def is_blunder(self, pov_cp, pov_mate) -> bool:
        if pov_mate is not None:
            return pov_mate < 0
        if pov_cp is not None:
            return pov_cp < self._min_cp
        return False

    @staticmethod
    def score_sort_key(pov_cp, pov_mate) -> int:
        return bg.StockfishBlunderFilter.score_sort_key(pov_cp, pov_mate)


class TestStudyCleanerAndMatcher(unittest.TestCase):
    """Verify Lichess Study tag stripping, chapter auto-matching, and mainline-priority merging."""

    def test_clean_study_comment_strips_visual_and_clock_tags(self) -> None:
        raw = "Bye-bye bishop! [%cal Ge5f7,Ge5g4] [%csl Rf7] [%clk 0:05:00] [%eval +3.4]"
        self.assertEqual(bg.clean_study_comment(raw), "Bye-bye bishop!")
        self.assertEqual(bg.clean_study_comment("[%cal Ge2e4] [%csl Re4]"), "")

    def test_all_ten_study_files_exist_clean_and_match_correctly(self) -> None:
        studies_dir = Path(__file__).resolve().parent.parent / "assets" / "gambits" / "studies"
        for spec in bg.GAMBIT_SPECS:
            path = studies_dir / f"{spec.id}.pgn"
            self.assertTrue(path.is_file(), f"Missing normalized study PGN: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertNotIn("[%cal", content)
            self.assertNotIn("[%csl", content)
            self.assertNotIn("[%clk", content)
            chapters, errors = bg.read_pgn_chapters(path)
            self.assertEqual(errors, [])
            self.assertGreater(len(chapters), 0)
            detected = bg.detect_gambit_id_from_chapters(chapters)
            self.assertEqual(detected, spec.id, f"Study {path.name} misdetected as {detected}")

    def test_merge_study_chapters_prioritizes_mainline_and_skips_gambit_blunder_nag(self) -> None:
        pgn = (
            '[Event "Ch 1"]\n'
            '[Result "*"]\n\n'
            '1. e4 e5 2. d4 exd4 3. c3 dxc3 4. Bc4 { Mainline trap } ( 4. Qa4?? { Bad side line } ) '
            '4... cxb2 5. Bxb2 *\n\n'
            '[Event "Ch 2"]\n'
            '[Result "*"]\n\n'
            '1. e4 e5 2. d4 exd4 3. c3 dxc3 4. Nxc3 { Conflicting alt } *\n'
        )
        chapters = []
        fh = io.StringIO(pgn)
        while True:
            g = chess.pgn.read_game(fh)
            if g is None:
                break
            chapters.append(g)

        spec = next(s for s in bg.GAMBIT_SPECS if s.id == "danish_gambit")
        moves: dict[str, dict[str, str]] = {}
        reachable: set[str] = set()
        edges: dict[str, list] = {}
        frontiers: dict[str, tuple] = {}

        count = bg.merge_study_chapters(spec, chapters, moves, reachable, edges, frontiers)
        self.assertGreaterEqual(count, 4)

        b = chess.Board()
        for san in ("e4", "e5", "d4", "exd4", "c3", "dxc3"):
            b.push_san(san)
        chosen = moves[bg.normalize_fen(b)]
        # Chapter 1 mainline 4. Bc4 wins over both 4. Qa4?? and Chapter 2's 4. Nxc3.
        self.assertEqual(chosen["san"], "Bc4")
        self.assertIn("Mainline trap", chosen["note"])


class TestTieredExpansionAndBlunderFilter(unittest.TestCase):
    """Verify tiered width rules, <30 games cutoff, and Stockfish hope-chess rejection."""

    def test_tiered_branch_policy_and_data_drought_cutoff(self) -> None:
        self.assertEqual(bg.tiered_branch_policy(0), (7, 0.02))
        self.assertEqual(bg.tiered_branch_policy(4), (7, 0.02))
        self.assertEqual(bg.tiered_branch_policy(6), (4, 0.06))
        self.assertEqual(bg.tiered_branch_policy(10), (4, 0.06))
        self.assertEqual(bg.tiered_branch_policy(12), (2, 0.15))
        self.assertEqual(bg.tiered_branch_policy(18), (2, 0.15))

        board = chess.Board()
        sparse_data = {
            "white": 10,
            "draws": 2,
            "black": 12,  # total 24 < 30 -> must cut off
            "moves": [{"uci": "e2e4", "san": "e4", "white": 10, "draws": 2, "black": 12}],
        }
        self.assertEqual(
            bg.select_opponent_replies(board, sparse_data, max_branches=7, min_share=0.02),
            [],
        )

    def test_stockfish_blunder_filter_rejects_hope_chess_and_picks_next_sharpest(self) -> None:
        board = chess.Board()
        board.push_san("e4")
        board.push_san("e5")
        data = {
            "white": 600,
            "draws": 40,
            "black": 360,
            "moves": [
                # Highest win-rate (80%) but hangs forced mate -> MUST BE REJECTED
                {"uci": "d1h5", "san": "Qh5", "white": 80, "draws": 0, "black": 20},
                # Second highest win-rate (70%) but drops to -3.2 pawns -> MUST BE REJECTED
                {"uci": "f2f3", "san": "f3", "white": 70, "draws": 0, "black": 30},
                # Third highest win-rate (64%) and sound (+0.2 pawns) -> MUST BE SELECTED
                {"uci": "g1f3", "san": "Nf3", "white": 128, "draws": 12, "black": 60},
            ],
        }
        fake_sf = _FakeBlunderFilter(
            {
                "d1h5": (None, -3),  # forced mate against White
                "f2f3": (-320, None),  # -3.2 pawns < -2.5 threshold
                "g1f3": (20, None),  # +0.2 pawns -> clean
            }
        )
        choice, rejected = bg.select_gambit_reply(board, data, "white", sf_filter=fake_sf)
        self.assertEqual(rejected, 2)
        self.assertIsNotNone(choice)
        assert choice is not None
        move, san, note = choice
        self.assertEqual(move.uci(), "g1f3")
        self.assertEqual(san, "Nf3")
        self.assertIn("Win 64%", note)


if __name__ == "__main__":
    unittest.main()
