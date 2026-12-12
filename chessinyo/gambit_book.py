"""Offline gambit repertoire database and aggressive opening book for Chessinyo.

Loads the precompiled Lichess human-game gambit trees from ``assets/gambits/gambits.json``
(resolving paths safely across source checkouts and PyInstaller ``sys._MEIPASS`` bundles)
and provides:

- Repertoire API: ``list_gambits``, ``get_gambit_statuses``, ``get_gambit_move``.
- Backwards-compatible Aggressive Mode API: ``GambitEntry``, ``lookup_gambit``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, FrozenSet, List, Optional, Tuple

import chess


@dataclass(frozen=True)
class GambitEntry:
    """Single aggressive opening book recommendation (legacy Aggressive Mode API)."""

    uci: str
    name: str


@dataclass(frozen=True)
class _LoadedGambit:
    """Immutable in-memory representation of one gambit repertoire."""

    id: str
    name_en: str
    name_tr: str
    side: str  # "white" | "black"
    eco: str
    desc_en: str
    desc_tr: str
    seed_line: str
    moves: Dict[str, Dict[str, str]]
    reachable_fens: FrozenSet[str]

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "name_en": self.name_en,
            "name_tr": self.name_tr,
            "side": self.side,
            "eco": self.eco,
            "desc_en": self.desc_en,
            "desc_tr": self.desc_tr,
            "seed_line": self.seed_line,
            "position_count": len(self.moves),
        }


# Legacy Aggressive Mode opening lines retained for full backwards compatibility
# (includes King's Gambit, Evans Gambit, Albin Countergambit alongside core gambits).
_LEGACY_GAMBIT_LINES: Tuple[Tuple[str, Tuple[str, ...], str], ...] = (
    # --- WHITE GAMBITS ---
    # 1. King's Gambit: 1. e4 e5 2. f4
    ("King's Gambit", ("e2e4", "e7e5"), "f2f4"),
    ("King's Gambit", ("e2e4", "e7e5", "f2f4", "e5f4"), "g1f3"),
    ("King's Gambit", ("e2e4", "e7e5", "f2f4", "e5f4", "g1f3", "g7g5"), "f1c4"),
    ("King's Gambit", ("e2e4", "e7e5", "f2f4", "d7d5"), "e4d5"),
    # 2. Danish Gambit: 1. e4 e5 2. d4 exd4 3. c3
    ("Danish Gambit", ("e2e4", "e7e5", "d2d4", "e5d4"), "c2c3"),
    ("Danish Gambit", ("e2e4", "e7e5", "d2d4", "e5d4", "c2c3", "d4c3"), "f1c4"),
    ("Danish Gambit", ("e2e4", "e7e5", "d2d4", "e5d4", "c2c3", "d4c3", "f1c4", "c3b2"), "c1b2"),
    # 3. Fried Liver / Italian Attack: 1. e4 e5 2. Nf3 Nc6 3. Bc4 Nf6 4. Ng5
    ("Fried Liver Attack", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"), "f3g5"),
    ("Fried Liver Attack", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5"), "e4d5"),
    ("Fried Liver Sacrifice", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "f3g5", "d7d5", "e4d5", "f6d5"), "g5f7"),
    ("Evans Gambit", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"), "b2b4"),
    # 4. Vienna Gambit: 1. e4 e5 2. Nc3 Nf6 3. f4
    ("Vienna Gambit", ("e2e4", "e7e5", "b1c3", "g8f6"), "f2f4"),
    ("Vienna Gambit", ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "e5f4"), "e4e5"),
    ("Vienna Gambit", ("e2e4", "e7e5", "b1c3", "g8f6", "f2f4", "d7d5"), "f4e5"),
    # 5. Smith-Morra Gambit: 1. e4 c5 2. d4 cxd4 3. c3
    ("Smith-Morra Gambit", ("e2e4", "c7c5"), "d2d4"),
    ("Smith-Morra Gambit", ("e2e4", "c7c5", "d2d4", "c5d4"), "c2c3"),
    ("Smith-Morra Gambit", ("e2e4", "c7c5", "d2d4", "c5d4", "c2c3", "d4c3"), "b1c3"),
    # --- BLACK GAMBITS ---
    # 6. Stafford Gambit: 1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6
    ("Stafford Gambit", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5"), "b8c6"),
    ("Stafford Gambit", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6"), "d7c6"),
    ("Stafford Gambit", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6", "d2d3"), "f8c5"),
    ("Stafford Gambit", ("e2e4", "e7e5", "g1f3", "g8f6", "f3e5", "b8c6", "e5c6", "d7c6", "b1c3"), "f8c5"),
    # 7. Englund Gambit: 1. d4 e5
    ("Englund Gambit", ("d2d4",), "e7e5"),
    ("Englund Gambit", ("d2d4", "e7e5", "d4e5"), "b8c6"),
    ("Englund Gambit", ("d2d4", "e7e5", "d4e5", "b8c6", "g1f3"), "d8e7"),
    # 8. Albin Countergambit: 1. d4 d5 2. c4 e5
    ("Albin Countergambit", ("d2d4", "d7d5", "c2c4"), "e7e5"),
    ("Albin Countergambit", ("d2d4", "d7d5", "c2c4", "e7e5", "d4e5"), "d5d4"),
)


def normalize_fen(board: chess.Board) -> str:
    """Return the transposition-normalized 4-field FEN (no move counters)."""
    return " ".join(board.fen().split()[:4])


def _normalize_side(side: Optional[str]) -> Optional[str]:
    if side is None:
        return None
    cleaned = side.strip().lower()
    if cleaned in ("white", "w"):
        return "white"
    if cleaned in ("black", "b"):
        return "black"
    raise ValueError(f"Invalid player_side {side!r}; expected 'white', 'black', or None.")


def resolve_gambits_json_path() -> Optional[Path]:
    """Locate ``assets/gambits/gambits.json`` across env override, PyInstaller, and source tree."""
    candidates: List[Path] = []

    env_override = os.environ.get("CHESSINYO_GAMBITS_JSON")
    if env_override:
        candidates.append(Path(env_override).expanduser())

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "assets" / "gambits" / "gambits.json")

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        candidates.append(exe_dir / "assets" / "gambits" / "gambits.json")
        candidates.append(exe_dir.parent / "Resources" / "assets" / "gambits" / "gambits.json")
        candidates.append(exe_dir.parent / "Frameworks" / "assets" / "gambits" / "gambits.json")

    repo_root = Path(__file__).resolve().parent.parent
    candidates.append(repo_root / "assets" / "gambits" / "gambits.json")

    for path in candidates:
        if path.is_file():
            return path
    return None


def _build_legacy_book() -> Dict[Tuple[str, bool], GambitEntry]:
    book: Dict[Tuple[str, bool], GambitEntry] = {}
    for name, setup_ucis, gambit_uci in _LEGACY_GAMBIT_LINES:
        board = chess.Board()
        for uci in setup_ucis:
            board.push_uci(uci)
        move = chess.Move.from_uci(gambit_uci)
        if move not in board.legal_moves:
            raise ValueError(f"Illegal gambit book move {gambit_uci} in line {name}")
        key = (board.board_fen(), board.turn)
        book.setdefault(key, GambitEntry(uci=gambit_uci, name=name))
    return book


_LEGACY_GAMBIT_BOOK: Dict[Tuple[str, bool], GambitEntry] = _build_legacy_book()
_STARTPOS_NORM_FEN = normalize_fen(chess.Board())

_LOADED_GAMBITS: Tuple[_LoadedGambit, ...] = ()
_GAMBITS_BY_ID: Dict[str, _LoadedGambit] = {}
_UNIQUE_DEEP_BOOK: Dict[str, GambitEntry] = {}
_IS_LOADED: bool = False


def reload_gambits(json_path: Optional[Path] = None) -> None:
    """Load (or reload) the offline gambit database from ``gambits.json`` with graceful fallback."""
    global _LOADED_GAMBITS, _GAMBITS_BY_ID, _UNIQUE_DEEP_BOOK, _IS_LOADED

    target = json_path if json_path is not None else resolve_gambits_json_path()
    loaded: List[_LoadedGambit] = []

    if target is not None and target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            print(f"[GambitBook] Warning: could not read {target}: {exc}", file=sys.stderr)
            raw = None

        raw_gambits = raw.get("gambits", []) if isinstance(raw, dict) else []
        if isinstance(raw_gambits, list):
            for item in raw_gambits:
                if not isinstance(item, dict) or not item.get("id"):
                    continue
                try:
                    side = _normalize_side(item.get("side"))
                except ValueError:
                    continue
                if side is None:
                    continue

                raw_moves = item.get("moves")
                moves_map: Dict[str, Dict[str, str]] = {}
                if isinstance(raw_moves, dict):
                    for fen_key, move_info in raw_moves.items():
                        if not isinstance(move_info, dict) or not move_info.get("uci"):
                            continue
                        moves_map[str(fen_key)] = {
                            "uci": str(move_info["uci"]),
                            "san": str(move_info.get("san", "")),
                            "note": str(move_info.get("note", "")),
                        }

                raw_reachable = item.get("reachable_fens")
                reachable_seq = raw_reachable if isinstance(raw_reachable, (list, tuple, set)) else ()
                reachable = frozenset(str(f) for f in reachable_seq) | frozenset(moves_map.keys())
                loaded.append(
                    _LoadedGambit(
                        id=str(item["id"]),
                        name_en=str(item.get("name_en", item["id"])),
                        name_tr=str(item.get("name_tr", item.get("name_en", item["id"]))),
                        side=side,
                        eco=str(item.get("eco", "")),
                        desc_en=str(item.get("desc_en", "")),
                        desc_tr=str(item.get("desc_tr", "")),
                        seed_line=str(item.get("seed_line", "")),
                        moves=moves_map,
                        reachable_fens=reachable,
                    )
                )

    # Build a disambiguated deep-book index for legacy Aggressive Mode fallback:
    # only include positions that uniquely belong to a single gambit (and skip startpos)
    # so generic move-1 positions don't override normal engine play.
    fen_owners: Dict[str, List[Tuple[_LoadedGambit, Dict[str, str]]]] = {}
    for gambit in loaded:
        for fen_key, move_info in gambit.moves.items():
            if fen_key == _STARTPOS_NORM_FEN:
                continue
            fen_owners.setdefault(fen_key, []).append((gambit, move_info))

    unique_deep: Dict[str, GambitEntry] = {}
    for fen_key, owners in fen_owners.items():
        if len(owners) == 1:
            gambit, move_info = owners[0]
            unique_deep[fen_key] = GambitEntry(uci=move_info["uci"], name=gambit.name_en)

    _LOADED_GAMBITS = tuple(loaded)
    _GAMBITS_BY_ID = {g.id: g for g in loaded}
    _UNIQUE_DEEP_BOOK = unique_deep
    _IS_LOADED = True


def _ensure_loaded() -> None:
    if not _IS_LOADED:
        reload_gambits()


def list_gambits() -> List[Dict[str, Any]]:
    """Return metadata dictionaries for all gambits in the offline database."""
    _ensure_loaded()
    return [g.to_metadata_dict() for g in _LOADED_GAMBITS]


def get_gambit_side(gambit_id: str) -> Optional[str]:
    """Return ``'white'`` or ``'black'`` for ``gambit_id``, or ``None`` if unknown."""
    _ensure_loaded()
    gambit = _GAMBITS_BY_ID.get(gambit_id)
    return gambit.side if gambit is not None else None


def get_gambit_statuses(
    board: chess.Board,
    player_side: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return reachability and book status for every gambit at ``board``.

    Each item contains the gambit metadata plus:
        - ``in_book`` (bool): True if ``board`` lies on a known active path of the gambit tree.
        - ``available`` (bool): True if ``in_book`` is True and the gambit matches ``player_side``
          (when ``player_side`` is specified as ``"white"`` or ``"black"``).
    """
    _ensure_loaded()
    side_filter = _normalize_side(player_side)
    fen_key = normalize_fen(board)

    statuses: List[Dict[str, Any]] = []
    for gambit in _LOADED_GAMBITS:
        in_book = fen_key in gambit.reachable_fens
        side_ok = (side_filter is None) or (gambit.side == side_filter)
        available = side_ok and in_book

        entry = gambit.to_metadata_dict()
        entry["available"] = available
        entry["in_book"] = in_book
        statuses.append(entry)
    return statuses


def get_gambit_move(gambit_id: str, board: chess.Board) -> Optional[Dict[str, str]]:
    """Return the locked gambit's book move for ``board``, or ``None`` if out of book.

    Returns ``{"uci", "san", "note", "gambit_id"}`` only when:
      1. ``gambit_id`` exists in the database,
      2. it is currently that gambit side's turn on ``board``,
      3. the normalized position exists in the gambit's move table, and
      4. the stored move is legal on ``board``.
    """
    _ensure_loaded()
    gambit = _GAMBITS_BY_ID.get(gambit_id)
    if gambit is None:
        return None

    expected_turn = chess.WHITE if gambit.side == "white" else chess.BLACK
    if board.turn != expected_turn:
        return None

    move_info = gambit.moves.get(normalize_fen(board))
    if move_info is None:
        return None

    try:
        move = chess.Move.from_uci(move_info["uci"])
    except ValueError:
        return None

    if move not in board.legal_moves:
        return None

    return {
        "uci": move.uci(),
        "san": board.san(move),
        "note": move_info.get("note", ""),
        "gambit_id": gambit.id,
    }


def lookup_gambit(board: chess.Board) -> Optional[GambitEntry]:
    """Return a legal aggressive gambit move for ``board`` (Aggressive Mode compatibility)."""
    entry = _LEGACY_GAMBIT_BOOK.get((board.board_fen(), board.turn))
    if entry is not None:
        move = chess.Move.from_uci(entry.uci)
        if move in board.legal_moves:
            return entry

    _ensure_loaded()
    deep_entry = _UNIQUE_DEEP_BOOK.get(normalize_fen(board))
    if deep_entry is None:
        return None
    try:
        move = chess.Move.from_uci(deep_entry.uci)
    except ValueError:
        return None
    if move not in board.legal_moves:
        return None
    return deep_entry
