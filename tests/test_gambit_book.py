"""Unit tests for the offline Lichess gambit database and chessinyo.gambit_book API."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import chess
import chess.pgn

from chessinyo import gambit_book


REPO_ROOT = Path(__file__).resolve().parent.parent
GAMBITS_DIR = REPO_ROOT / "assets" / "gambits"
GAMBITS_JSON = GAMBITS_DIR / "gambits.json"


def _board_from_sans(*sans: str) -> chess.Board:
    board = chess.Board()
    for san in sans:
        board.push_san(san)
    return board


class TestGambitDatabaseIntegrity(unittest.TestCase):
    """Verify generated JSON and PGN artifacts are complete, valid, and legal."""

    @classmethod
    def setUpClass(cls) -> None:
        gambit_book.reload_gambits(GAMBITS_JSON)

    def test_ten_gambits_with_complete_metadata(self) -> None:
        gambits = gambit_book.list_gambits()
        self.assertEqual(len(gambits), 10)

        expected_white = {
            "alien_gambit",
            "danish_gambit",
            "vienna_gambit",
            "fried_liver",
            "smith_morra",
        }
        expected_black = {
            "stafford_gambit",
            "rousseau_gambit",
            "blackburne_shilling",
            "englund_gambit",
            "icelandic_gambit",
        }

        white_ids = {g["id"] for g in gambits if g["side"] == "white"}
        black_ids = {g["id"] for g in gambits if g["side"] == "black"}
        self.assertEqual(white_ids, expected_white)
        self.assertEqual(black_ids, expected_black)

        required_keys = {
            "id",
            "name_en",
            "name_tr",
            "side",
            "eco",
            "desc_en",
            "desc_tr",
            "seed_line",
            "position_count",
        }
        for item in gambits:
            self.assertTrue(required_keys.issubset(item.keys()))
            self.assertTrue(item["name_en"])
            self.assertTrue(item["name_tr"])
            self.assertTrue(item["eco"])
            self.assertGreaterEqual(item["position_count"], 35, f"Too few positions for {item['id']}")

    def test_every_json_move_is_strictly_legal(self) -> None:
        self.assertTrue(GAMBITS_JSON.is_file(), "assets/gambits/gambits.json is missing")
        raw = json.loads(GAMBITS_JSON.read_text(encoding="utf-8"))
        for record in raw["gambits"]:
            gambit_id = record["id"]
            expected_turn = chess.WHITE if record["side"] == "white" else chess.BLACK
            reachable = set(record["reachable_fens"])
            for fen_key, move_info in record["moves"].items():
                board = chess.Board(f"{fen_key} 0 1")
                self.assertEqual(board.turn, expected_turn, f"Wrong turn in {gambit_id} at {fen_key}")
                move = chess.Move.from_uci(move_info["uci"])
                self.assertIn(move, board.legal_moves, f"Illegal move in {gambit_id}: {move_info}")
                self.assertEqual(board.san(move), move_info["san"], f"SAN mismatch in {gambit_id}")
                self.assertIn(fen_key, reachable, f"Missing reachable FEN in {gambit_id}: {fen_key}")

    def test_all_pgn_files_exist_and_parse_cleanly(self) -> None:
        for item in gambit_book.list_gambits():
            pgn_path = GAMBITS_DIR / f"{item['id']}.pgn"
            self.assertTrue(pgn_path.is_file(), f"Missing PGN file: {pgn_path}")
            content = pgn_path.read_text(encoding="utf-8")
            game = chess.pgn.read_game(io.StringIO(content))
            self.assertIsNotNone(game, f"Failed to parse PGN: {pgn_path}")
            assert game is not None
            self.assertEqual(game.errors, [], f"PGN parse errors in {pgn_path}: {game.errors}")
            self.assertGreater(len(game.variations), 0, f"Empty PGN tree in {pgn_path}")


class TestGambitBookAPI(unittest.TestCase):
    """Verify repertoire lookup, transposition handling, statuses, and fallbacks."""

    @classmethod
    def setUpClass(cls) -> None:
        gambit_book.reload_gambits(GAMBITS_JSON)

    def test_alien_gambit_main_line_and_branches(self) -> None:
        # 1. e4 c6 2. d4 d5 3. Nc3 dxe4 4. Nxe4 Nf6 5. Ng5 h6 6. Nxf7
        steps = [
            ((), "e4", "e2e4"),
            (("e4", "c6"), "d4", "d2d4"),
            (("e4", "c6", "d4", "d5"), "Nc3", "b1c3"),
            (("e4", "c6", "d4", "d5", "Nc3", "dxe4"), "Nxe4", "c3e4"),
            (("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6"), "Ng5", "e4g5"),
            (("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "h6"), "Nxf7", "g5f7"),
        ]
        for setup, expected_san, expected_uci in steps:
            board = _board_from_sans(*setup)
            res = gambit_book.get_gambit_move("alien_gambit", board)
            self.assertIsNotNone(res, f"Missing Alien Gambit move after {setup}")
            assert res is not None
            self.assertEqual(res["san"], expected_san)
            self.assertEqual(res["uci"], expected_uci)
            self.assertEqual(res["gambit_id"], "alien_gambit")

        # After 6. Nxf7 Kxf7, White must have a Lichess-expanded sharp continuation.
        after_kxf7 = _board_from_sans(
            "e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "h6", "Nxf7", "Kxf7"
        )
        follow_up = gambit_book.get_gambit_move("alien_gambit", after_kxf7)
        self.assertIsNotNone(follow_up)
        assert follow_up is not None
        self.assertIn(chess.Move.from_uci(follow_up["uci"]), after_kxf7.legal_moves)
        self.assertIn("Win", follow_up["note"])

        # Side branches 5... Bf5, 5... e6, 5... Qd5 must all have continuations.
        for fifth_reply in ("Bf5", "e6", "Qd5"):
            branch_board = _board_from_sans(
                "e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", fifth_reply
            )
            branch_move = gambit_book.get_gambit_move("alien_gambit", branch_board)
            self.assertIsNotNone(branch_move, f"Missing Alien Gambit response to 5... {fifth_reply}")
            assert branch_move is not None
            self.assertIn(chess.Move.from_uci(branch_move["uci"]), branch_board.legal_moves)

    def test_alien_gambit_transposition(self) -> None:
        # 1. d4 d5 2. e4 c6 transposes directly into 1. e4 c6 2. d4 d5.
        board = _board_from_sans("d4", "d5", "e4", "c6")
        res = gambit_book.get_gambit_move("alien_gambit", board)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res["san"], "Nc3")
        self.assertEqual(res["uci"], "b1c3")

        statuses = {s["id"]: s for s in gambit_book.get_gambit_statuses(board)}
        self.assertTrue(statuses["alien_gambit"]["available"])
        self.assertTrue(statuses["alien_gambit"]["in_book"])
        self.assertFalse(statuses["danish_gambit"]["available"])

    def test_statuses_after_1_e4_c6(self) -> None:
        board = _board_from_sans("e4", "c6")
        statuses = {s["id"]: s for s in gambit_book.get_gambit_statuses(board)}

        self.assertTrue(statuses["alien_gambit"]["available"])
        self.assertTrue(statuses["alien_gambit"]["in_book"])
        self.assertFalse(statuses["danish_gambit"]["available"])
        self.assertFalse(statuses["danish_gambit"]["in_book"])
        self.assertFalse(statuses["vienna_gambit"]["available"])
        self.assertFalse(statuses["vienna_gambit"]["in_book"])
        self.assertFalse(statuses["stafford_gambit"]["available"])

    def test_statuses_respect_player_side(self) -> None:
        start = chess.Board()
        white_statuses = {s["id"]: s for s in gambit_book.get_gambit_statuses(start, player_side="white")}
        self.assertTrue(white_statuses["alien_gambit"]["available"])
        self.assertTrue(white_statuses["danish_gambit"]["available"])
        self.assertFalse(white_statuses["stafford_gambit"]["available"])
        self.assertFalse(white_statuses["englund_gambit"]["available"])

        after_d4 = _board_from_sans("d4")
        black_statuses = {s["id"]: s for s in gambit_book.get_gambit_statuses(after_d4, player_side="black")}
        self.assertTrue(black_statuses["englund_gambit"]["available"])
        self.assertFalse(black_statuses["stafford_gambit"]["available"])

        with self.assertRaises(ValueError):
            gambit_book.get_gambit_statuses(start, player_side="purple")

    def test_black_gambits_return_valid_moves(self) -> None:
        # Stafford Gambit: 1. e4 e5 2. Nf3 Nf6 3. Nxe5 -> 3... Nc6, then after 4. Nxc6 -> reply
        stafford_seed = _board_from_sans("e4", "e5", "Nf3", "Nf6", "Nxe5")
        m1 = gambit_book.get_gambit_move("stafford_gambit", stafford_seed)
        self.assertIsNotNone(m1)
        assert m1 is not None
        self.assertEqual(m1["san"], "Nc6")
        self.assertEqual(m1["uci"], "b8c6")

        stafford_next = _board_from_sans("e4", "e5", "Nf3", "Nf6", "Nxe5", "Nc6", "Nxc6")
        m1_next = gambit_book.get_gambit_move("stafford_gambit", stafford_next)
        self.assertIsNotNone(m1_next)
        assert m1_next is not None
        self.assertIn(chess.Move.from_uci(m1_next["uci"]), stafford_next.legal_moves)

        # Blackburne Shilling: 1. e4 e5 2. Nf3 Nc6 3. Bc4 -> 3... Nd4, then after 4. Nxe5 -> reply
        bs_seed = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4")
        m2 = gambit_book.get_gambit_move("blackburne_shilling", bs_seed)
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2["san"], "Nd4")
        self.assertEqual(m2["uci"], "c6d4")

        bs_next = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4", "Nd4", "Nxe5")
        m2_next = gambit_book.get_gambit_move("blackburne_shilling", bs_next)
        self.assertIsNotNone(m2_next)
        assert m2_next is not None
        self.assertIn(chess.Move.from_uci(m2_next["uci"]), bs_next.legal_moves)

        # Englund Gambit: 1. d4 -> 1... e5, then after 2. dxe5 -> reply
        englund_seed = _board_from_sans("d4")
        m3 = gambit_book.get_gambit_move("englund_gambit", englund_seed)
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual(m3["san"], "e5")
        self.assertEqual(m3["uci"], "e7e5")

        englund_next = _board_from_sans("d4", "e5", "dxe5")
        m3_next = gambit_book.get_gambit_move("englund_gambit", englund_next)
        self.assertIsNotNone(m3_next)
        assert m3_next is not None
        self.assertIn(chess.Move.from_uci(m3_next["uci"]), englund_next.legal_moves)

        # Rousseau & Icelandic smoke checks
        rousseau_seed = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4")
        m4 = gambit_book.get_gambit_move("rousseau_gambit", rousseau_seed)
        self.assertIsNotNone(m4)
        assert m4 is not None
        self.assertEqual(m4["san"], "f5")

        icelandic_seed = _board_from_sans("e4", "d5", "exd5", "Nf6", "c4")
        m5 = gambit_book.get_gambit_move("icelandic_gambit", icelandic_seed)
        self.assertIsNotNone(m5)
        assert m5 is not None
        self.assertEqual(m5["san"], "e6")

    def test_other_white_gambits_return_valid_moves(self) -> None:
        danish = _board_from_sans("e4", "e5", "d4", "exd4")
        self.assertEqual(gambit_book.get_gambit_move("danish_gambit", danish)["san"], "c3")

        vienna = _board_from_sans("e4", "e5", "Nc3", "Nf6")
        self.assertEqual(gambit_book.get_gambit_move("vienna_gambit", vienna)["san"], "f4")

        fried = _board_from_sans("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "d5", "exd5", "Nxd5")
        self.assertEqual(gambit_book.get_gambit_move("fried_liver", fried)["san"], "Nxf7")

        smith = _board_from_sans("e4", "c5", "d4", "cxd4")
        self.assertEqual(gambit_book.get_gambit_move("smith_morra", smith)["san"], "c3")

    def test_out_of_book_and_turn_guards_return_none(self) -> None:
        # Random out-of-book position
        weird = _board_from_sans("a3", "h5", "Nh3", "a5", "Rg1", "Ra6")
        for item in gambit_book.list_gambits():
            self.assertIsNone(gambit_book.get_gambit_move(item["id"], weird))
        for st in gambit_book.get_gambit_statuses(weird):
            self.assertFalse(st["available"])
            self.assertFalse(st["in_book"])

        # Wrong side's turn
        after_e4 = _board_from_sans("e4")
        self.assertIsNone(gambit_book.get_gambit_move("alien_gambit", after_e4))
        self.assertIsNone(gambit_book.get_gambit_move("stafford_gambit", chess.Board()))

        # Unknown gambit ID
        self.assertIsNone(gambit_book.get_gambit_move("nonexistent_gambit", chess.Board()))

    def test_legacy_aggressive_mode_compatibility(self) -> None:
        self.assertIsNone(gambit_book.lookup_gambit(chess.Board()))

        kg = gambit_book.lookup_gambit(_board_from_sans("e4", "e5"))
        self.assertIsNotNone(kg)
        assert kg is not None
        self.assertEqual(kg.uci, "f2f4")
        self.assertEqual(kg.name, "King's Gambit")

        alien_sac = gambit_book.lookup_gambit(
            _board_from_sans("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "h6")
        )
        self.assertIsNotNone(alien_sac)
        assert alien_sac is not None
        self.assertEqual(alien_sac.uci, "g5f7")

    def test_pyinstaller_meipass_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bundled = Path(tmpdir) / "assets" / "gambits" / "gambits.json"
            bundled.parent.mkdir(parents=True, exist_ok=True)
            bundled.write_text('{"version": 1, "gambits": []}\n', encoding="utf-8")

            with patch.dict("os.environ", {}, clear=False), patch.object(
                sys, "_MEIPASS", tmpdir, create=True
            ):
                resolved = gambit_book.resolve_gambits_json_path()
                self.assertEqual(resolved, bundled)


if __name__ == "__main__":
    unittest.main()
