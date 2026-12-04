"""Lightweight aggressive gambit opening book for Phase 4 (Show / Aggressive Mode)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import chess


@dataclass(frozen=True)
class GambitEntry:
    """Single aggressive opening book recommendation."""

    uci: str
    name: str


# (Display name, setup UCI moves from startpos, recommended gambit UCI move)
# Covers White & Black sharp/trappy blitz gambits in the first 6-8 plies.
_GAMBIT_LINES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    # --- WHITE GAMBITS ---
    # 1. King's Gambit (Şah Gambiti): 1. e4 e5 2. f4
    ("Şah Gambiti", ("e2e4", "e7e5"), "f2f4"),
    ("Şah Gambiti", ("e2e4", "e7e5", "f2f4", "e5f4"), "g1f3"),
    ("Şah Gambiti", ("e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"), "f1c4"),
    ("Şah Gambiti", ("e2e4", "e7e5", "f2f4", "d7d5"), "e4d5"),

    # 2. Danish Gambit (Danimarka Gambiti): 1. e4 e5 2. d4 exd4 3. c3
    ("Danimarka Gambiti", ("e2e4", "e7e5", "d2d4", "e5d4"), "c2c3"),
    ("Danimarka Gambiti", ("e2e4", "e7e5", "d2d4", "e5d4", "c2c3", "d4c3"), "f1c4"),
    ("Danimarka Gambiti", ("e2e4", "e7e5", "d2d4", "e5d4", "c2c3", "d4c3", "f1c4", "c3b2"), "c1b2"),

    # 3. Fried Liver / Italian Attack: 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5
    ("Fried Liver Saldırısı", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"), "f3g5"),
    ("Fried Liver Saldırısı", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5"), "e4d5"),
    ("Fried Liver Fedası", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5"), "g5f7"),
    ("İtalyan Saldırısı", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"), "b2b4"),  # Evans Gambit bonus!

    # 4. Vienna Gambit (Viyana Gambiti): 1. e4 e5 2. Nc3 Nf6 3. f4
    ("Viyana Gambiti", ("e2e4", "e7e5", "b1c3", "g8f6"), "f2f4"),
    ("Viyana Gambiti", ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "e5f4"), "e4e5"),
    ("Viyana Gambiti", ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "d7d5"), "f4e5"),

    # 5. Smith-Morra Gambit: 1. e4 c5 2. d4 cxd4 3. c3
    ("Smith-Morra Gambiti", ("e2e4", "c7c5"), "d2d4"),
    ("Smith-Morra Gambiti", ("e2e4", "c7c5", "d2d4", "c5d4"), "c2c3"),
    ("Smith-Morra Gambiti", ("e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "d4c3"), "b1c3"),

    # --- BLACK GAMBITS ---
    # 6. Stafford Gambit: 1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6
    ("Stafford Gambiti", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5"), "b8c6"),
    ("Stafford Gambiti", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6"), "d7c6"),
    ("Stafford Gambiti", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6", "d2d3"), "f8c5"),
    ("Stafford Gambiti", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6", "b1c3"), "f8c5"),

    # 7. Englund Gambit: 1. d4 e5
    ("Englund Gambiti", ("d2d4",), "e7e5"),
    ("Englund Gambiti", ("d2d4", "e7e5", "d4e5"), "b8c6"),
    ("Englund Gambiti", ("d2d4", "e7e5", "d4e5", "b8c6", "g1f3"), "d8e7"),

    # 8. Albin Countergambit (Albin Karşı Gambiti): 1. d4 d5 2. c4 e5
    ("Albin Karşı Gambiti", ("d2d4", "d7d5", "c2c4"), "e7e5"),
    ("Albin Karşı Gambiti", ("d2d4", "d7d5", "c2c4", "e7e5", "d4e5"), "d5d4"),
)


def _build_gambit_book() -> Dict[Tuple[str, bool], GambitEntry]:
    book: Dict[Tuple[str, bool], GambitEntry] = {}
    for name, setup_ucis, gambit_uci in _GAMBIT_LINES:
        board = chess.Board()
        for uci in setup_ucis:
            board.push_uci(uci)
        move = chess.Move.from_uci(gambit_uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal gambit book move {gambit_uci} in line {name}")
        key = (board.board_fen(), board.turn)
        # Keep first defined line when multiple share a position
        book.setdefault(key, GambitEntry(uci=gambit_uci, name=name))
    return book


_GAMBIT_BOOK: Dict[Tuple[str, bool], GambitEntry] = _build_gambit_book()


def lookup_gambit(board: chess.Board) -> Optional[GambitEntry]:
    """Return a legal aggressive gambit move for `board` if present in the opening book."""
    entry = _GAMBIT_BOOK.get((board.board_fen(), board.turn))
    if entry is None:
        return None
    move = chess.Move.from_uci(entry.uci)
    if move not in board.legal_moves:
        return None
    return entry
