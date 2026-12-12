#!/usr/bin/env python3
"""Hybrid Study PGN + Lichess Opening Explorer + Stockfish Blunder-Filtered Gambit Builder.

Builds Chessinyo's deep offline gambit repertoire database by combining:
  1. Handcrafted Lichess Study PGNs under ``assets/gambits/studies/`` (auto-matched by
     moves, cleaned of ``[%cal]/[%csl]/[%clk]`` tags, and merged with mainline priority).
  2. Priority-queue (most-played human position first) tiered-width Lichess Opening
     Explorer expansion up to +18 plies beyond each core gambit line, including critical
     early entry sidelines and a <30 games data-drought cutoff.
  3. Local Stockfish (``depth=10``) blunder filtering on API-discovered candidates
     (rejecting hope-chess moves with eval < -2.5 pawns or forced mate against us while
     preserving handcrafted Study lines and core gambit sacrifices).

Outputs:
    - ``assets/gambits/studies/<gambit_id>.pgn``: Cleaned, normalized multi-chapter Study PGNs.
    - ``assets/gambits/<gambit_id>.pgn``: Unified startpos-rooted PGN trees.
    - ``assets/gambits/gambits.json``: Fast offline database consumed by ``chessinyo.gambit_book``.

Usage:
    LICHESS_TOKEN=lip_... python scripts/build_gambits.py
    python scripts/build_gambits.py --organize-only
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import heapq
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import chess
import chess.engine
import chess.pgn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from chessinyo.engine import try_find_stockfish_path

EXPLORER_URL = "https://explorer.lichess.ovh/lichess"
DEFAULT_RATINGS = "0,1000,1200,1400"
DEFAULT_SPEEDS = "bullet,blitz,rapid"
DEFAULT_DELAY_SECONDS = 2.0
MIN_429_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_EXTRA_PLIES = 18
DEFAULT_MAX_MOVES = 365
STUDY_TOPUP_EXTRA_MOVES = 25
STUDY_TOPUP_MAX_OPP_EXPANSIONS = 30
DATA_DROUGHT_MIN_GAMES = 30
MIN_GAMBIT_MOVE_GAMES = 15
CACHE_FLUSH_INTERVAL = 10
STOCKFISH_FILTER_DEPTH = 10
STOCKFISH_BLUNDER_CP = -250
STOCKFISH_TOP_CANDIDATES = 3
USER_AGENT = "ChessinyoGambitBuilder/2.0 (https://github.com/bektasing/chessinyo)"

_PGN_TAG_RE = re.compile(r"\[%[a-zA-Z0-9_]+[^\]]*\]")
_BAD_GAMBIT_NAGS = frozenset({chess.pgn.NAG_MISTAKE, chess.pgn.NAG_BLUNDER})


@dataclass(frozen=True)
class GambitSpec:
    """Metadata, core seed lines, and early entry-sideline branch plies for one gambit."""

    id: str
    name_en: str
    name_tr: str
    side: str  # "white" | "black"
    eco: str
    desc_en: str
    desc_tr: str
    seed_lines: Tuple[Tuple[str, ...], ...]
    # Opponent-turn ply indices along seed_lines[0] where early sidelines should also expand
    # so premature opponent deviations (e.g. 4... Bf5 in Alien, 4... Bc5/5... Na5 in Fried Liver)
    # are still covered without breaking move-1/move-2 gambit isolation.
    entry_branch_plies: Tuple[int, ...] = ()


GAMBIT_SPECS: Tuple[GambitSpec, ...] = (
    # --- WHITE GAMBITS (5) ---
    GambitSpec(
        id="alien_gambit",
        name_en="Alien Gambit",
        name_tr="Alien Gambiti",
        side="white",
        eco="B15",
        desc_en=(
            "Ultra-sharp Caro-Kann knight sacrifice (5. Ng5 h6 6. Nxf7) tearing open "
            "Black's king for relentless tactical initiative."
        ),
        desc_tr=(
            "Caro-Kann'a karşı siyah şahı açığa çıkaran keskin at fedası "
            "(5. Ng5 h6 6. Nxf7) ve aralıksız taktik saldırı."
        ),
        seed_lines=(
            ("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "h6", "Nxf7"),
            ("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "Bf5"),
            ("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "e6"),
            ("e4", "c6", "d4", "d5", "Nc3", "dxe4", "Nxe4", "Nf6", "Ng5", "Qd5"),
        ),
        entry_branch_plies=(5, 7, 9),  # after 3. Nc3, 4. Nxe4, 5. Ng5
    ),
    GambitSpec(
        id="danish_gambit",
        name_en="Danish Gambit",
        name_tr="Danimarka Gambiti",
        side="white",
        eco="C21",
        desc_en=(
            "Classic double-pawn sacrifice (1. e4 e5 2. d4 exd4 3. c3) unleashing "
            "raking bishops and explosive central development."
        ),
        desc_tr=(
            "Klasik piyon fedası (1. e4 e5 2. d4 exd4 3. c3) ile fillerin önünü açan "
            "ve hızlı gelişim sağlayan agresif açılış."
        ),
        seed_lines=(("e4", "e5", "d4", "exd4", "c3"),),
        entry_branch_plies=(3,),  # after 2. d4 (e.g. 2... d6, 2... Nc6)
    ),
    GambitSpec(
        id="vienna_gambit",
        name_en="Vienna Gambit",
        name_tr="Viyana Gambiti",
        side="white",
        eco="C29",
        desc_en=(
            "Venomous kingside strike (1. e4 e5 2. Nc3 Nf6 3. f4) seizing the center "
            "and punishing passive or greedy replies."
        ),
        desc_tr=(
            "Merkezi ele geçiren ve dikkatsiz cevapları hızla cezalandıran keskin "
            "şah kanadı saldırısı (1. e4 e5 2. Nc3 Nf6 3. f4)."
        ),
        seed_lines=(("e4", "e5", "Nc3", "Nf6", "f4"),),
        entry_branch_plies=(3,),  # after 2. Nc3 (e.g. 2... Nc6, 2... Bc5)
    ),
    GambitSpec(
        id="fried_liver",
        name_en="Fried Liver Attack",
        name_tr="Kızarmış Ciğer Saldırısı",
        side="white",
        eco="C57",
        desc_en=(
            "Brutal f7 knight sacrifice (4. Ng5 d5 5. exd5 Nxd5 6. Nxf7) dragging "
            "Black's king into the center under crossfire."
        ),
        desc_tr=(
            "Siyah şahı merkeze çekip çapraz ateşe alan sert f7 at fedası "
            "(4. Ng5 d5 5. exd5 Nxd5 6. Nxf7)."
        ),
        seed_lines=(
            ("e4", "e5", "Nf3", "Nc6", "Bc4", "Nf6", "Ng5", "d5", "exd5", "Nxd5", "Nxf7"),
        ),
        entry_branch_plies=(7, 9),  # after 4. Ng5 (Traxler 4... Bc5) & 5. exd5 (5... Na5/Nd4/b5)
    ),
    GambitSpec(
        id="smith_morra",
        name_en="Smith-Morra Gambit",
        name_tr="Smith-Morra Gambiti",
        side="white",
        eco="B21",
        desc_en=(
            "Dynamic anti-Sicilian pawn sacrifice (1. e4 c5 2. d4 cxd4 3. c3) trading "
            "a pawn for open lines and crushing piece activity."
        ),
        desc_tr=(
            "Sicilya Savunması'na karşı açık hatlar ve hızlı taş gelişimi için "
            "oynanan dinamik piyon fedası (1. e4 c5 2. d4 cxd4 3. c3)."
        ),
        seed_lines=(("e4", "c5", "d4", "cxd4", "c3"),),
        entry_branch_plies=(3,),  # after 2. d4 (if Black declines 2... cxd4)
    ),
    # --- BLACK GAMBITS (5) ---
    GambitSpec(
        id="stafford_gambit",
        name_en="Stafford Gambit",
        name_tr="Stafford Gambiti",
        side="black",
        eco="C42",
        desc_en=(
            "Notorious Petrov trap repertoire (1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6) packed "
            "with instant mating nets and queen traps."
        ),
        desc_tr=(
            "Anlık mat ağları ve vezir tuzaklarıyla dolu ünlü Petrov gambiti "
            "(1. e4 e5 2. Nf3 Nf6 3. Nxe5 Nc6)."
        ),
        seed_lines=(("e4", "e5", "Nf3", "Nf6", "Nxe5", "Nc6"),),
        entry_branch_plies=(4,),  # after 2... Nf6 (e.g. 3. Nc3, 3. d4, 3. Bc4)
    ),
    GambitSpec(
        id="rousseau_gambit",
        name_en="Rousseau Gambit",
        name_tr="Rousseau Gambiti",
        side="black",
        eco="C50",
        desc_en=(
            "Fierce Italian countergambit (1. e4 e5 2. Nf3 Nc6 3. Bc4 f5) flipping the "
            "attack onto White's center and kingside."
        ),
        desc_tr=(
            "İtalyan Açılışı'nda inisiyatifi ele alan keskin karşı gambit "
            "(1. e4 e5 2. Nf3 Nc6 3. Bc4 f5)."
        ),
        seed_lines=(("e4", "e5", "Nf3", "Nc6", "Bc4", "f5"),),
        entry_branch_plies=(),
    ),
    GambitSpec(
        id="blackburne_shilling",
        name_en="Blackburne Shilling Gambit",
        name_tr="Blackburne Shilling Gambiti",
        side="black",
        eco="C50",
        desc_en=(
            "Devious Italian trap (1. e4 e5 2. Nf3 Nc6 3. Bc4 Nd4) luring White into "
            "snatching e5 and falling into lethal g2/f3 tactics."
        ),
        desc_tr=(
            "Beyazı e5 piyonunu almaya kışkırtıp ölümcül g2/f3 taktiklerine çeken "
            "kurnaz İtalyan tuzağı (1. e4 e5 2. Nf3 Nc6 3. Bc4 Nd4)."
        ),
        seed_lines=(("e4", "e5", "Nf3", "Nc6", "Bc4", "Nd4"),),
        entry_branch_plies=(),
    ),
    GambitSpec(
        id="englund_gambit",
        name_en="Englund Gambit",
        name_tr="Englund Gambiti",
        side="black",
        eco="A40",
        desc_en=(
            "Aggressive 1. d4 e5 counterattack dragging queen's pawn players straight "
            "into chaotic tactical traps."
        ),
        desc_tr=(
            "1. d4 oyuncularını alışık olmadıkları kaotik taktik tuzaklara sürükleyen "
            "agresif karşı saldırı (1. d4 e5)."
        ),
        seed_lines=(("d4", "e5"),),
        entry_branch_plies=(),
    ),
    GambitSpec(
        id="icelandic_gambit",
        name_en="Icelandic Gambit",
        name_tr="İzlanda Gambiti",
        side="black",
        eco="B01",
        desc_en=(
            "Razor-sharp Scandinavian sacrifice (1. e4 d5 2. exd5 Nf6 3. c4 e6) aiming "
            "for blistering piece activity and e-file tactics."
        ),
        desc_tr=(
            "İskandinav Savunması'nda hızlı taş gelişimi ve e-dikeyinde ani taktikler "
            "sunan keskin gambit (1. e4 d5 2. exd5 Nf6 3. c4 e6)."
        ),
        seed_lines=(("e4", "d5", "exd5", "Nf6", "c4", "e6"),),
        entry_branch_plies=(4,),  # after 2... Nf6 (e.g. 3. d4, 3. Bb5+, 3. Nc3)
    ),
)


def normalize_fen(board: chess.Board) -> str:
    """Return the transposition-normalized 4-field FEN (no move counters)."""
    return " ".join(board.fen().split()[:4])


def clean_study_comment(raw: str, max_len: int = 84) -> str:
    """Strip Lichess Study [%cal]/[%csl]/[%clk]/[%eval] tags and return concise prose."""
    if not raw:
        return ""
    stripped = _PGN_TAG_RE.sub("", raw)
    collapsed = " ".join(stripped.split()).strip()
    if not collapsed:
        return ""
    if len(collapsed) <= max_len:
        return collapsed
    # Prefer cutting at sentence boundary if concise, otherwise clean word boundary.
    for sep in (". ", "! ", "? "):
        idx = collapsed.find(sep)
        if 12 <= idx < max_len:
            return collapsed[: idx + 1].strip()
    cut = collapsed[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{cut}…" if cut else collapsed[: max_len - 1] + "…"


def format_game_count(count: int) -> str:
    """Format an integer game count compactly (e.g. ``1.2k``, ``2.4M``, ``420``)."""
    if count >= 1_000_000:
        val = f"{count / 1_000_000:.1f}".rstrip("0").rstrip(".")
        return f"{val}M"
    if count >= 1_000:
        val = f"{count / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{val}k"
    return str(count)


def format_win_note(win_rate: float, games: int) -> str:
    """Format a compact win-rate summary string for JSON and PGN comments."""
    pct = round(win_rate * 100)
    return f"Win {pct}% ({format_game_count(games)} games)"


# ---------------------------------------------------------------------------
# 1. Study PGN Automatic Matching, Cleaning & Multi-Chapter Parsing
# ---------------------------------------------------------------------------

def _build_signature_fens(specs: Sequence[GambitSpec]) -> Dict[str, Tuple[str, Dict[str, int]]]:
    """Build weighted defining FEN signatures for move-based Study auto-detection."""
    signatures: Dict[str, Tuple[str, Dict[str, int]]] = {}
    for spec in specs:
        board = chess.Board()
        weights: Dict[str, int] = {}
        for ply_idx, san in enumerate(spec.seed_lines[0], start=1):
            board.push_san(san)
            # Only positions from ply >= 2 onward are informative; deeper positions
            # receive sharply higher weight, and the final defining move gets top weight.
            if ply_idx >= 2:
                weights[normalize_fen(board)] = ply_idx * ply_idx
        defining_fen = normalize_fen(board)
        weights[defining_fen] = max(weights.get(defining_fen, 0), 500)
        # Also include defining move of extra seed branches (e.g. Alien 5. Ng5).
        for branch in spec.seed_lines[1:]:
            b2 = chess.Board()
            for ply_idx, san in enumerate(branch, start=1):
                b2.push_san(san)
                if ply_idx >= 4:
                    weights[normalize_fen(b2)] = max(weights.get(normalize_fen(b2), 0), ply_idx * ply_idx)
        signatures[spec.id] = (defining_fen, weights)
    return signatures


def read_pgn_chapters(path: Path) -> Tuple[List[chess.pgn.Game], List[str]]:
    """Read all chapters from a multi-game PGN file using ``chess.pgn.read_game()``."""
    chapters: List[chess.pgn.Game] = []
    errors: List[str] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            while True:
                game = chess.pgn.read_game(fh)
                if game is None:
                    break
                if game.errors:
                    errors.extend(str(e) for e in game.errors)
                chapters.append(game)
    except OSError as exc:
        errors.append(str(exc))
    return chapters, errors


def _collect_game_fens(games: Sequence[chess.pgn.Game]) -> Set[str]:
    """Collect every normalized FEN visited across all chapters and variations."""
    visited: Set[str] = set()
    for game in games:
        stack: List[Tuple[chess.pgn.GameNode, chess.Board]] = [(game, game.board())]
        while stack:
            node, board = stack.pop()
            visited.add(normalize_fen(board))
            for child in node.variations:
                if child.move in board.legal_moves:
                    b2 = board.copy(stack=False)
                    b2.push(child.move)
                    stack.append((child, b2))
    return visited


def detect_gambit_id_from_chapters(
    games: Sequence[chess.pgn.Game],
    specs: Sequence[GambitSpec] = GAMBIT_SPECS,
) -> Optional[str]:
    """Detect which of the 10 gambits a multi-chapter Study PGN belongs to by per-chapter moves."""
    if not games:
        return None

    signatures = _build_signature_fens(specs)
    chapter_fen_sets = [_collect_game_fens([g]) for g in games]
    chapter_fen_sets = [s for s in chapter_fen_sets if len(s) > 1]
    if not chapter_fen_sets:
        return None

    best_id: Optional[str] = None
    best_score = 0

    for spec in specs:
        defining_fen, weights = signatures[spec.id]
        defining_hits = 0
        weighted_hits = 0
        for fens in chapter_fen_sets:
            if defining_fen in fens:
                defining_hits += 1
            chapter_w = sum(w for fen, w in weights.items() if fen in fens)
            weighted_hits += chapter_w

        # Prioritize how many chapters hit the defining gambit position (handles e.g.
        # Englund studies where 1 declined chapter transposes to Danish while 24 hit 1. d4 e5).
        score = defining_hits * 2000 + weighted_hits
        if score > best_score:
            best_score = score
            best_id = spec.id

    if best_score < 20:
        return None
    return best_id


def _clean_game_comments_inplace(game: chess.pgn.Game) -> None:
    """Strip Lichess visual/clock tags ([%cal]/[%csl]/[%clk]/etc.) from all nodes in-place."""
    stack: List[chess.pgn.GameNode] = [game]
    while stack:
        node = stack.pop()
        if node.comment:
            node.comment = clean_study_comment(node.comment, max_len=160)
        for child in node.variations:
            stack.append(child)


def organize_study_pgns(
    studies_dir: Path,
    specs: Sequence[GambitSpec] = GAMBIT_SPECS,
) -> Dict[str, Any]:
    """Scan ``studies_dir/*.pgn``, auto-match to the 10 gambits, clean tags, and rename to ``<id>.pgn``."""
    report: Dict[str, Any] = {
        "matched": {},     # gambit_id -> {"source": str, "target": str, "chapters": int}
        "unmatched": [],   # list[str]
        "corrupt": [],     # list[str]
    }
    if not studies_dir.is_dir():
        return report

    spec_ids = {s.id for s in specs}
    pgn_files = sorted(studies_dir.glob("*.pgn"))

    # Process files so raw files and already-named <gambit_id>.pgn files both work idempotently.
    matched_games: Dict[str, List[Tuple[Path, List[chess.pgn.Game]]]] = {}

    for path in pgn_files:
        chapters, errors = read_pgn_chapters(path)
        if not chapters:
            report["corrupt"].append(f"{path.name}: no readable games ({'; '.join(errors) or 'empty'})")
            continue
        if errors:
            report["corrupt"].append(f"{path.name}: parse errors ({'; '.join(errors[:3])})")

        detected_id = detect_gambit_id_from_chapters(chapters, specs)
        if detected_id is None or detected_id not in spec_ids:
            report["unmatched"].append(path.name)
            continue

        matched_games.setdefault(detected_id, []).append((path, chapters))

    for gambit_id, entries in sorted(matched_games.items()):
        target_path = studies_dir / f"{gambit_id}.pgn"
        all_chapters: List[chess.pgn.Game] = []
        source_names: List[str] = []

        # Prefer already-normalized file first if multiple files matched, then others.
        entries.sort(key=lambda pair: (pair[0].name != target_path.name, pair[0].name))
        for src_path, chapters in entries:
            source_names.append(src_path.name)
            for game in chapters:
                _clean_game_comments_inplace(game)
                all_chapters.append(game)

        # Export cleaned multi-game PGN cleanly via atomic write.
        parts: List[str] = []
        for game in all_chapters:
            exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
            parts.append(game.accept(exporter).strip())
        cleaned_text = "\n\n".join(parts) + "\n"

        tmp_path = target_path.with_suffix(".pgn.tmp")
        tmp_path.write_text(cleaned_text, encoding="utf-8")
        os.replace(tmp_path, target_path)

        # Remove old raw filenames once safely migrated to <gambit_id>.pgn.
        for src_path, _ in entries:
            if src_path.resolve() != target_path.resolve() and src_path.exists():
                src_path.unlink()

        report["matched"][gambit_id] = {
            "sources": source_names,
            "target": str(target_path),
            "chapters": len(all_chapters),
        }

    return report


# ---------------------------------------------------------------------------
# 2. Local Stockfish Blunder Filter (depth=10, >= -2.5 pawns, no mate against us)
# ---------------------------------------------------------------------------

class StockfishBlunderFilter:
    """Fast local Stockfish filter rejecting hope-chess blunders on API-discovered moves."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        *,
        depth: int = STOCKFISH_FILTER_DEPTH,
        min_cp: int = STOCKFISH_BLUNDER_CP,
    ) -> None:
        self._path = stockfish_path or try_find_stockfish_path()
        self._depth = depth
        self._min_cp = min_cp
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self._eval_cache: Dict[Tuple[str, str], Tuple[Optional[int], Optional[int]]] = {}

    @property
    def available(self) -> bool:
        return self._path is not None

    def start(self) -> None:
        if self._engine is not None or not self._path:
            return
        eng = chess.engine.SimpleEngine.popen_uci(self._path)
        cfg: Dict[str, int] = {}
        if "Threads" in eng.options:
            cfg["Threads"] = 2
        if "Hash" in eng.options:
            cfg["Hash"] = 64
        if cfg:
            eng.configure(cfg)
        self._engine = eng

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def evaluate_move(
        self,
        board: chess.Board,
        move: chess.Move,
        side: str,
    ) -> Tuple[Optional[int], Optional[int]]:
        """Evaluate ``move`` on ``board`` at ``depth=10`` from ``side``'s POV.

        Returns ``(pov_cp, pov_mate)`` where ``pov_mate < 0`` means forced mate against us.
        """
        key = (normalize_fen(board), move.uci())
        cached = self._eval_cache.get(key)
        if cached is not None:
            return cached

        if self._engine is None:
            self.start()
        if self._engine is None:
            return (0, None)

        gambit_color = chess.WHITE if side == "white" else chess.BLACK
        after = board.copy(stack=False)
        after.push(move)

        if after.is_checkmate():
            result = (None, 1)
            self._eval_cache[key] = result
            return result
        if after.is_stalemate() or after.is_insufficient_material():
            result = (0, None)
            self._eval_cache[key] = result
            return result

        info = self._engine.analyse(after, chess.engine.Limit(depth=self._depth))
        score = info.get("score")
        if score is None:
            result = (0, None)
        else:
            pov = score.pov(gambit_color)
            if pov.is_mate():
                result = (None, pov.mate())
            else:
                result = (pov.score(), None)
        self._eval_cache[key] = result
        return result

    def is_blunder(self, pov_cp: Optional[int], pov_mate: Optional[int]) -> bool:
        """Return True if the move allows forced mate against us or drops below -2.5 pawns."""
        if pov_mate is not None:
            return pov_mate < 0
        if pov_cp is not None:
            return pov_cp < self._min_cp
        return False

    @staticmethod
    def score_sort_key(pov_cp: Optional[int], pov_mate: Optional[int]) -> int:
        if pov_mate is not None:
            return (100_000 - pov_mate) if pov_mate > 0 else (-100_000 - pov_mate)
        return pov_cp if pov_cp is not None else 0


# ---------------------------------------------------------------------------
# 3. Lichess Opening Explorer Client (2.0s pace, >=5s 429 backoff, atomic disk cache)
# ---------------------------------------------------------------------------

class LichessExplorerClient:
    """Rate-limited, disk- and memory-cached HTTP client for the Lichess Opening Explorer API."""

    def __init__(
        self,
        token: str,
        *,
        ratings: str = DEFAULT_RATINGS,
        speeds: str = DEFAULT_SPEEDS,
        delay: float = DEFAULT_DELAY_SECONDS,
        cache_path: Optional[Path] = None,
        timeout: float = 20.0,
    ) -> None:
        self._token = token
        self._ratings = ratings
        self._speeds = speeds
        self._delay = max(0.0, delay)
        self._timeout = timeout
        self._cache_path = cache_path
        self._cache: Dict[str, Dict[str, Any]] = {}
        self._dirty_entries: int = 0
        self._last_request_end: float = 0.0
        self.network_requests: int = 0
        self.cache_hits: int = 0
        self.rate_limit_hits: int = 0
        self._load_disk_cache()

    def _cache_key(self, board: chess.Board) -> str:
        return f"{self._ratings}|{self._speeds}|{normalize_fen(board)}"

    def _load_disk_cache(self) -> None:
        if self._cache_path is None or not self._cache_path.is_file():
            return
        try:
            raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._cache = {str(k): v for k, v in raw.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError) as exc:
            print(
                f"  [cache] Could not load {self._cache_path} ({exc}); starting with empty cache.",
                file=sys.stderr,
                flush=True,
            )

    def save_disk_cache(self, *, force: bool = False) -> None:
        """Persist fetched FEN responses to the local JSON cache atomically."""
        if self._cache_path is None:
            return
        if not force and self._dirty_entries == 0:
            return
        self._cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._cache_path.with_suffix(self._cache_path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(self._cache, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        os.replace(tmp_path, self._cache_path)
        self._dirty_entries = 0

    def query(self, board: chess.Board) -> Dict[str, Any]:
        """Fetch Opening Explorer statistics for ``board``, using memory + disk FEN caching."""
        key = self._cache_key(board)
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        params = urllib.parse.urlencode(
            {
                "variant": "standard",
                "speeds": self._speeds,
                "ratings": self._ratings,
                "moves": 12,
                "topGames": 0,
                "recentGames": 0,
                "fen": board.fen(),
            }
        )
        url = f"{EXPLORER_URL}?{params}"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        }

        max_attempts = 6
        for attempt in range(max_attempts):
            if self._last_request_end > 0.0 and self._delay > 0.0:
                elapsed = time.monotonic() - self._last_request_end
                if elapsed < self._delay:
                    time.sleep(self._delay - elapsed)

            req = urllib.request.Request(url, headers=headers, method="GET")
            try:
                with urllib.request.urlopen(req, timeout=self._timeout) as resp:
                    raw = resp.read().decode("utf-8")
                    data = json.loads(raw)
                self._last_request_end = time.monotonic()
                self.network_requests += 1
                self._cache[key] = data
                self._dirty_entries += 1
                if self._dirty_entries >= CACHE_FLUSH_INTERVAL:
                    self.save_disk_cache()
                return data
            except urllib.error.HTTPError as exc:
                self._last_request_end = time.monotonic()
                if exc.code in (401, 403):
                    raise RuntimeError(
                        f"Lichess API rejected authentication (HTTP {exc.code}). "
                        "Verify your LICHESS_TOKEN is valid."
                    ) from None
                if exc.code == 429:
                    self.rate_limit_hits += 1
                    retry_after = exc.headers.get("Retry-After")
                    retry_val = float(retry_after) if retry_after and retry_after.isdigit() else 0.0
                    exp_wait = MIN_429_BACKOFF_SECONDS * (2**attempt)
                    wait_s = min(max(MIN_429_BACKOFF_SECONDS, retry_val, exp_wait), 90.0)
                    print(
                        f"  [rate-limit] HTTP 429; waiting {wait_s:.1f}s "
                        f"(attempt {attempt + 1}/{max_attempts})",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                if exc.code >= 500 and attempt < max_attempts - 1:
                    wait_s = min(MIN_429_BACKOFF_SECONDS * (2**attempt), 40.0)
                    print(
                        f"  [server-error] HTTP {exc.code}; retrying in {wait_s:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Lichess API error HTTP {exc.code}: {exc.reason}") from None
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                self._last_request_end = time.monotonic()
                if attempt < max_attempts - 1:
                    wait_s = min(2.0 * (2**attempt), 20.0)
                    print(
                        f"  [network] {type(exc).__name__}; retrying in {wait_s:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"Failed to query Lichess API after {max_attempts} attempts: {exc}") from None

        raise RuntimeError("Exhausted retries querying Lichess Opening Explorer API.")


# ---------------------------------------------------------------------------
# 4. Tiered Opponent Branching & Stockfish-Filtered Sharp Move Selection
# ---------------------------------------------------------------------------

def _move_total(entry: Dict[str, Any]) -> int:
    return int(entry.get("white", 0)) + int(entry.get("draws", 0)) + int(entry.get("black", 0))


def _win_rate_for_side(entry: Dict[str, Any], side: str) -> float:
    total = _move_total(entry)
    if total <= 0:
        return 0.0
    wins = int(entry.get("white", 0)) if side == "white" else int(entry.get("black", 0))
    return wins / total


def tiered_branch_policy(extra_plies: int, is_entry_sideline: bool = False) -> Tuple[int, float]:
    """Return ``(max_branches, min_share)`` according to the tiered depth schedule.

    - Early entry sidelines (before core gambit completes): top 3 replies (>= 5%).
    - Plies 0..4 after core line: top 6-7 replies (>= 2%).
    - Plies 5..10 after core line: top 3-4 replies (>= 6%).
    - Plies 11..18 after core line: top 1-2 mainlines (>= 15%).
    """
    if is_entry_sideline:
        return (3, 0.05)
    if extra_plies <= 4:
        return (7, 0.02)
    if extra_plies <= 10:
        return (4, 0.06)
    return (2, 0.15)


def select_opponent_replies(
    board: chess.Board,
    data: Dict[str, Any],
    *,
    max_branches: int,
    min_share: float,
    min_pos_games: int = DATA_DROUGHT_MIN_GAMES,
    min_reply_games: int = 10,
) -> List[Tuple[chess.Move, int]]:
    """Select human opponent replies subject to data-drought (<30 games) and tiered share rules."""
    raw_moves = data.get("moves") or []
    if not raw_moves:
        return []

    pos_total = _move_total(data)
    if pos_total <= 0:
        pos_total = sum(_move_total(m) for m in raw_moves)
    if pos_total < min_pos_games:
        return []

    legal_candidates: List[Tuple[chess.Move, int]] = []
    for item in raw_moves:
        uci = item.get("uci")
        if not uci:
            continue
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        games = _move_total(item)
        if games > 0:
            legal_candidates.append((move, games))

    if not legal_candidates:
        return []

    legal_candidates.sort(key=lambda pair: pair[1], reverse=True)
    selected = [
        (move, games)
        for move, games in legal_candidates
        if (games / pos_total) >= min_share and games >= min_reply_games
    ][:max_branches]

    # If a valid position (>=30 games) has one dominant move slightly under min_reply_games, keep top 1.
    if not selected and legal_candidates[0][1] >= 5:
        selected = [legal_candidates[0]]

    return selected


def select_gambit_reply(
    board: chess.Board,
    data: Dict[str, Any],
    side: str,
    *,
    sf_filter: Optional[StockfishBlunderFilter] = None,
    min_games: int = MIN_GAMBIT_MOVE_GAMES,
    min_pos_games: int = DATA_DROUGHT_MIN_GAMES,
) -> Tuple[Optional[Tuple[chess.Move, str, str]], int]:
    """Select the sharpest non-blunder reply for the gambit side from Lichess stats.

    Checks the top 3 win-rate candidates with local Stockfish (depth=10) when ``sf_filter``
    is provided, rejecting hope-chess blunders (eval < -2.5 pawns or forced mate against us).
    Returns ``((move, san, note) | None, blunders_rejected_count)``.
    """
    raw_moves = data.get("moves") or []
    if not raw_moves:
        return None, 0

    pos_total = _move_total(data)
    if pos_total <= 0:
        pos_total = sum(_move_total(m) for m in raw_moves)
    if pos_total < min_pos_games:
        return None, 0

    candidates: List[Tuple[chess.Move, int, float]] = []
    for item in raw_moves:
        uci = item.get("uci")
        if not uci:
            continue
        try:
            move = chess.Move.from_uci(uci)
        except ValueError:
            continue
        if move not in board.legal_moves:
            continue
        games = _move_total(item)
        if games <= 0:
            continue
        win_rate = _win_rate_for_side(item, side)
        candidates.append((move, games, win_rate))

    if not candidates:
        return None, 0

    adaptive_min = max(min_games, int(pos_total * 0.005)) if pos_total >= 5_000 else min_games
    qualified = [c for c in candidates if c[1] >= adaptive_min]
    if not qualified:
        qualified = [c for c in candidates if c[1] >= min_games]

    if qualified:
        ranked = sorted(qualified, key=lambda c: (c[2], c[1]), reverse=True)
    else:
        ranked = sorted(candidates, key=lambda c: (c[1], c[2]), reverse=True)

    blunders_rejected = 0
    chosen: Optional[Tuple[chess.Move, int, float]] = None

    if sf_filter is not None and sf_filter.available:
        top_three = ranked[:STOCKFISH_TOP_CANDIDATES]
        evaluated: List[Tuple[int, Tuple[chess.Move, int, float], bool]] = []
        for cand in top_three:
            move, _games, _wr = cand
            pov_cp, pov_mate = sf_filter.evaluate_move(board, move, side)
            is_bad = sf_filter.is_blunder(pov_cp, pov_mate)
            sort_score = sf_filter.score_sort_key(pov_cp, pov_mate)
            evaluated.append((sort_score, cand, is_bad))
            if not is_bad:
                chosen = cand
                break
            blunders_rejected += 1

        # If all top-3 win-rate candidates failed -2.5 (e.g. already down material after a
        # deep sacrifice), check remaining qualified moves for a clean move, else take the
        # least-bad Stockfish evaluation among the top-3 rather than picking a worse hope-chess trap.
        if chosen is None:
            for cand in ranked[STOCKFISH_TOP_CANDIDATES:6]:
                pov_cp, pov_mate = sf_filter.evaluate_move(board, cand[0], side)
                if not sf_filter.is_blunder(pov_cp, pov_mate):
                    chosen = cand
                    break
        if chosen is None and evaluated:
            best_score, best_cand, _ = max(evaluated, key=lambda t: t[0])
            # Never play a move that walks directly into forced mate if avoidable.
            if best_score > -90_000:
                chosen = best_cand
            else:
                return None, blunders_rejected
    else:
        chosen = ranked[0]

    if chosen is None:
        return None, blunders_rejected

    best_move, best_games, best_wr = chosen
    san = board.san(best_move)
    note = format_win_note(best_wr, best_games)
    return (best_move, san, note), blunders_rejected


# ---------------------------------------------------------------------------
# 5. Hybrid Study + Priority BFS Tree Builder & Unified PGN Exporter
# ---------------------------------------------------------------------------

def _format_seed_line(sans: Sequence[str]) -> str:
    board = chess.Board()
    parts: List[str] = []
    for san in sans:
        move = board.parse_san(san)
        canon_san = board.san(move)
        if board.turn == chess.WHITE:
            parts.append(f"{board.fullmove_number}. {canon_san}")
        else:
            parts.append(f"{board.fullmove_number}... {canon_san}" if not parts else canon_san)
        board.push(move)
    return " ".join(parts)


def _record_edge(
    edges: Dict[str, List[Tuple[chess.Move, str]]],
    fen_key: str,
    move: chess.Move,
    note: str = "",
) -> None:
    """Record a directed move edge for unified startpos-rooted PGN reconstruction."""
    bucket = edges.setdefault(fen_key, [])
    for idx, (existing_move, existing_note) in enumerate(bucket):
        if existing_move == move:
            if note and not existing_note:
                bucket[idx] = (existing_move, note)
            return
    bucket.append((move, note))


def merge_study_chapters(
    spec: GambitSpec,
    chapters: Sequence[chess.pgn.Game],
    moves: Dict[str, Dict[str, str]],
    reachable_fens: Set[str],
    edges: Dict[str, List[Tuple[chess.Move, str]]],
    study_opp_frontiers: Dict[str, Tuple[chess.Board, int]],
) -> int:
    """Merge multi-chapter Study PGN into ``moves`` / ``reachable_fens`` with mainline priority.

    Returns the number of unique gambit-side moves contributed by the Study.
    """
    gambit_turn = chess.WHITE if spec.side == "white" else chess.BLACK
    study_fens: Set[str] = set()

    def _walk_node(node: chess.pgn.GameNode, board: chess.Board, *, mainline_only: bool) -> bool:
        """Walk Study tree; return True if this subtree reaches/contains a gambit-side move."""
        fen_key = normalize_fen(board)
        variations = list(node.variations[:1] if mainline_only else node.variations)
        if not variations:
            return fen_key in moves

        any_valid = False
        if board.turn == gambit_turn:
            # Mainline priority: if fen_key already has a seed/mainline move, keep it and only
            # follow that chosen variation (unless mainline_only=False and an alternate study
            # branch starts from an unseen position).
            existing = moves.get(fen_key)
            if existing is not None:
                chosen_uci = existing["uci"]
                for child in variations:
                    if child.move in board.legal_moves and child.move.uci() == chosen_uci:
                        cleaned = clean_study_comment(child.comment)
                        if cleaned and existing.get("note") in ("", "Main line", "Gambit sideline"):
                            existing["note"] = cleaned
                        study_fens.add(fen_key)
                        reachable_fens.add(fen_key)
                        _record_edge(edges, fen_key, child.move, existing.get("note", ""))
                        b2 = board.copy(stack=False)
                        b2.push(child.move)
                        _walk_node(child, b2, mainline_only=mainline_only)
                        if not b2.is_game_over():
                            opp_fen = normalize_fen(b2)
                            study_opp_frontiers.setdefault(opp_fen, (b2, b2.ply()))
                        return True
                return True

            # Pick first legal variation that is NOT marked as a blunder/mistake on our turn.
            selected_child: Optional[chess.pgn.ChildNode] = None
            for child in variations:
                if child.move not in board.legal_moves:
                    continue
                if child.nags & _BAD_GAMBIT_NAGS:
                    continue
                selected_child = child
                break

            if selected_child is None:
                return False

            canon_san = board.san(selected_child.move)
            cleaned = clean_study_comment(selected_child.comment) or "Study line"
            moves[fen_key] = {
                "uci": selected_child.move.uci(),
                "san": canon_san,
                "note": cleaned,
            }
            study_fens.add(fen_key)
            reachable_fens.add(fen_key)
            _record_edge(edges, fen_key, selected_child.move, cleaned)

            b2 = board.copy(stack=False)
            b2.push(selected_child.move)
            _walk_node(selected_child, b2, mainline_only=mainline_only)
            if not b2.is_game_over():
                opp_fen = normalize_fen(b2)
                study_opp_frontiers.setdefault(opp_fen, (b2, b2.ply()))
            return True

        # Opponent's turn: explore all opponent variations (including opponent ?? traps!).
        for child in variations:
            if child.move not in board.legal_moves:
                continue
            b2 = board.copy(stack=False)
            b2.push(child.move)
            if _walk_node(child, b2, mainline_only=mainline_only):
                any_valid = True
                reachable_fens.add(fen_key)
                _record_edge(edges, fen_key, child.move, "")
        return any_valid

    # Pass 1: all chapter mainlines first (guarantees mainline priority on conflicts).
    for game in chapters:
        _walk_node(game, game.board(), mainline_only=True)

    # Pass 2: all sub-variations across all chapters.
    for game in chapters:
        _walk_node(game, game.board(), mainline_only=False)

    return len(study_fens)


def _export_unified_pgn(
    spec: GambitSpec,
    moves: Dict[str, Dict[str, str]],
    edges: Dict[str, List[Tuple[chess.Move, str]]],
) -> Tuple[str, int]:
    """Reconstruct a single clean startpos-rooted PGN tree from the merged edge graph.

    Returns ``(pgn_text, max_ply_from_startpos)``.
    """
    game = chess.pgn.Game()
    game.headers["Event"] = f"Chessinyo Gambit Book: {spec.name_en}"
    game.headers["Site"] = f"Study + Lichess Explorer (Elo {DEFAULT_RATINGS}, {DEFAULT_SPEEDS})"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["Round"] = "-"
    game.headers["White"] = spec.name_en if spec.side == "white" else "Human Repertoire"
    game.headers["Black"] = spec.name_en if spec.side == "black" else "Human Repertoire"
    game.headers["Result"] = "*"
    game.headers["ECO"] = spec.eco
    game.headers["Opening"] = spec.name_en

    gambit_turn = chess.WHITE if spec.side == "white" else chess.BLACK
    visited_expanded: Set[str] = set()
    max_ply = 0

    def _build_node(pgn_node: chess.pgn.GameNode, board: chess.Board, depth_guard: int = 0) -> None:
        nonlocal max_ply
        max_ply = max(max_ply, board.ply())
        if depth_guard > 120 or board.is_game_over():
            return

        fen_key = normalize_fen(board)
        if fen_key in visited_expanded:
            return
        visited_expanded.add(fen_key)

        if board.turn == gambit_turn:
            entry = moves.get(fen_key)
            if entry is None:
                return
            move = chess.Move.from_uci(entry["uci"])
            if move not in board.legal_moves:
                return
            child = pgn_node.add_variation(move)
            if entry.get("note"):
                child.comment = entry["note"]
            b2 = board.copy(stack=False)
            b2.push(move)
            _build_node(child, b2, depth_guard + 1)
            return

        # Opponent turn: follow recorded edges that lead into valid moves.
        opp_edges = edges.get(fen_key, [])
        seen_moves: Set[str] = set()
        for move, _ in opp_edges:
            uci = move.uci()
            if uci in seen_moves or move not in board.legal_moves:
                continue
            b2 = board.copy(stack=False)
            b2.push(move)
            if normalize_fen(b2) not in moves:
                continue
            seen_moves.add(uci)
            child = pgn_node.add_variation(move)
            _build_node(child, b2, depth_guard + 1)

    _build_node(game, chess.Board())

    exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
    pgn_text = game.accept(exporter).strip() + "\n"
    parsed = chess.pgn.read_game(io.StringIO(pgn_text))
    if parsed is None or parsed.errors:
        errors = parsed.errors if parsed is not None else ["Failed to parse PGN"]
        raise ValueError(f"Generated invalid PGN for {spec.id}: {errors}")
    return pgn_text, max_ply


def _compute_max_ply_from_startpos(
    spec: GambitSpec,
    moves: Dict[str, Dict[str, str]],
    edges: Dict[str, List[Tuple[chess.Move, str]]],
) -> int:
    """Compute true maximum ply reachable from startpos in the merged book graph."""
    gambit_turn = chess.WHITE if spec.side == "white" else chess.BLACK
    best_ply: Dict[str, int] = {}
    q: deque[Tuple[chess.Board, int]] = deque([(chess.Board(), 0)])
    max_ply = 0

    while q:
        board, ply = q.popleft()
        fen = normalize_fen(board)
        if best_ply.get(fen, -1) >= ply:
            continue
        best_ply[fen] = ply
        max_ply = max(max_ply, ply)
        if ply >= 120 or board.is_game_over():
            continue

        if board.turn == gambit_turn:
            entry = moves.get(fen)
            if entry is None:
                continue
            mv = chess.Move.from_uci(entry["uci"])
            if mv in board.legal_moves:
                b2 = board.copy(stack=False)
                b2.push(mv)
                max_ply = max(max_ply, ply + 1)
                q.append((b2, ply + 1))
        else:
            for mv, _ in edges.get(fen, []):
                if mv in board.legal_moves:
                    b2 = board.copy(stack=False)
                    b2.push(mv)
                    if normalize_fen(b2) in moves:
                        q.append((b2, ply + 1))
    return max_ply


def build_gambit_tree(
    spec: GambitSpec,
    client: LichessExplorerClient,
    *,
    studies_dir: Path,
    sf_filter: Optional[StockfishBlunderFilter] = None,
    max_extra_plies: int = DEFAULT_MAX_EXTRA_PLIES,
    max_moves: int = DEFAULT_MAX_MOVES,
) -> Tuple[Dict[str, Any], str, Dict[str, int]]:
    """Build the hybrid Study + Priority BFS + Stockfish-filtered tree for ``spec``."""
    gambit_turn = chess.WHITE if spec.side == "white" else chess.BLACK
    seed_base_ply = len(spec.seed_lines[0])

    moves: Dict[str, Dict[str, str]] = {}
    reachable_fens: Set[str] = set()
    edges: Dict[str, List[Tuple[chess.Move, str]]] = {}
    study_opp_frontiers: Dict[str, Tuple[chess.Board, int]] = {}
    expanded_opponent_fens: Set[str] = set()
    blunders_filtered = 0

    # Priority queue items: (-priority_games, extra_plies, seq, is_entry_sideline, board)
    pq: List[Tuple[int, int, int, bool, chess.Board]] = []
    pq_seq = 0

    def _push_frontier(board: chess.Board, extra_plies: int, priority_games: int, is_entry: bool = False) -> None:
        nonlocal pq_seq
        if board.is_game_over():
            return
        if extra_plies > max_extra_plies - 2:
            return
        pq_seq += 1
        heapq.heappush(pq, (-int(priority_games), int(extra_plies), pq_seq, bool(is_entry), board.copy(stack=False)))

    # 1. Seed core lines first (protected core gambit sacrifices — exempt from blunder filter).
    for line_idx, seed_sans in enumerate(spec.seed_lines):
        board = chess.Board()
        for ply_idx, san_str in enumerate(seed_sans):
            move = board.parse_san(san_str)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal seed move {san_str} in {spec.id}")
            canon_san = board.san(move)
            fen_key = normalize_fen(board)
            reachable_fens.add(fen_key)

            # Enqueue configured early entry-sideline opponent nodes (only along main seed line).
            if line_idx == 0 and ply_idx in spec.entry_branch_plies and board.turn != gambit_turn:
                _push_frontier(board, extra_plies=0, priority_games=4_000_000 - ply_idx * 1000, is_entry=True)

            if board.turn == gambit_turn:
                if fen_key not in moves:
                    note = "Main line" if line_idx == 0 else "Gambit sideline"
                    moves[fen_key] = {
                        "uci": move.uci(),
                        "san": canon_san,
                        "note": note,
                    }
                _record_edge(edges, fen_key, move, moves[fen_key]["note"])
            else:
                _record_edge(edges, fen_key, move, "")
            board.push(move)

        if board.is_game_over():
            continue

        if board.turn != gambit_turn:
            _push_frontier(board, extra_plies=0, priority_games=20_000_000 - line_idx * 10_000, is_entry=False)

    # 2. Load & merge handcrafted Lichess Study PGN (exempt from Stockfish blunder filter).
    study_path = studies_dir / f"{spec.id}.pgn"
    study_moves_count = 0
    if study_path.is_file():
        chapters, _ = read_pgn_chapters(study_path)
        study_moves_count = merge_study_chapters(
            spec, chapters, moves, reachable_fens, edges, study_opp_frontiers
        )

    # Also resolve any seed branch that ended on gambit side's turn (e.g. Alien 5... Bf5/e6/Qd5)
    # if the Study did not already supply a handcrafted reply.
    for line_idx, seed_sans in enumerate(spec.seed_lines[1:], start=1):
        board = chess.Board()
        for san_str in seed_sans:
            board.push_san(san_str)
        if board.is_game_over() or board.turn != gambit_turn:
            continue
        fen_key = normalize_fen(board)
        if fen_key in moves:
            b2 = board.copy(stack=False)
            b2.push(chess.Move.from_uci(moves[fen_key]["uci"]))
            _push_frontier(b2, extra_plies=2, priority_games=15_000_000 - line_idx * 10_000)
            continue
        data = client.query(board)
        choice, rejected = select_gambit_reply(board, data, spec.side, sf_filter=sf_filter)
        blunders_filtered += rejected
        if choice is None:
            continue
        reply_move, reply_san, reply_note = choice
        moves[fen_key] = {"uci": reply_move.uci(), "san": reply_san, "note": reply_note}
        reachable_fens.add(fen_key)
        _record_edge(edges, fen_key, reply_move, reply_note)
        b2 = board.copy(stack=False)
        b2.push(reply_move)
        _push_frontier(b2, extra_plies=2, priority_games=15_000_000 - line_idx * 10_000)

    # Enqueue Study opponent-turn frontiers ONLY from core-gambit depth onward (or explicit
    # entry_branch_plies) so ply 0/1/2 positions like 1. e4 never leak unrelated openings
    # (e.g. 1. e4 e5 inside Alien Gambit or 1. e4 c6 inside Danish Gambit).
    for _opp_fen, (opp_board, ply) in sorted(study_opp_frontiers.items(), key=lambda kv: kv[1][1]):
        if ply < seed_base_ply and ply not in spec.entry_branch_plies:
            continue
        extra = max(0, ply - seed_base_ply)
        if extra <= max_extra_plies - 2:
            init_prio = max(50_000, 10_000_000 - extra * 400_000)
            _push_frontier(opp_board, extra_plies=extra, priority_games=init_prio, is_entry=(ply < seed_base_ply))

    # Effective move budget: keep ALL Study moves intact, and if Study already exceeded
    # max_moves (e.g. Smith-Morra), allow a bounded early top-up for missing popular human replies.
    study_exceeded_budget = len(moves) >= max_moves
    effective_max_moves = (len(moves) + STUDY_TOPUP_EXTRA_MOVES) if study_exceeded_budget else max_moves
    opp_expansions = 0

    # 3. Priority-Queue Tiered-Width Expansion (+18 plies, <30 games cutoff, Stockfish filter).
    while pq and len(moves) < effective_max_moves:
        if study_exceeded_budget and opp_expansions >= STUDY_TOPUP_MAX_OPP_EXPANSIONS:
            break
        neg_prio, extra_plies, _seq, is_entry, opp_board = heapq.heappop(pq)
        if opp_board.is_game_over():
            continue
        if extra_plies > max_extra_plies - 2:
            continue

        opp_fen = normalize_fen(opp_board)
        if opp_fen in expanded_opponent_fens:
            continue
        expanded_opponent_fens.add(opp_fen)
        opp_expansions += 1

        opp_data = client.query(opp_board)
        pos_total = _move_total(opp_data)
        if pos_total < DATA_DROUGHT_MIN_GAMES:
            continue

        max_branches, min_share = tiered_branch_policy(extra_plies, is_entry_sideline=is_entry)
        opp_replies = select_opponent_replies(
            opp_board,
            opp_data,
            max_branches=max_branches,
            min_share=min_share,
            min_pos_games=DATA_DROUGHT_MIN_GAMES,
        )
        if not opp_replies:
            continue

        any_reply_added = False
        for opp_move, opp_games in opp_replies:
            if len(moves) >= effective_max_moves:
                break

            ours_board = opp_board.copy(stack=False)
            ours_board.push(opp_move)
            if ours_board.is_game_over():
                continue

            ours_fen = normalize_fen(ours_board)
            if ours_fen in moves:
                # Already covered by Study/Seed/Transposition: link edge & push its post-reply
                # opponent board with true popularity so deep Study continuations get prioritized.
                any_reply_added = True
                reachable_fens.add(ours_fen)
                _record_edge(edges, opp_fen, opp_move, "")
                existing_uci = moves[ours_fen]["uci"]
                existing_mv = chess.Move.from_uci(existing_uci)
                if existing_mv in ours_board.legal_moves:
                    next_opp = ours_board.copy(stack=False)
                    next_opp.push(existing_mv)
                    next_extra = extra_plies + 2
                    if next_extra <= max_extra_plies - 2 and normalize_fen(next_opp) not in expanded_opponent_fens:
                        _push_frontier(next_opp, extra_plies=next_extra, priority_games=opp_games, is_entry=False)
                continue

            # Query Lichess for our turn & run Stockfish depth=10 blunder filter on top 3 win-rate moves.
            ours_data = client.query(ours_board)
            choice, rejected = select_gambit_reply(
                ours_board,
                ours_data,
                spec.side,
                sf_filter=sf_filter,
                min_games=MIN_GAMBIT_MOVE_GAMES,
                min_pos_games=DATA_DROUGHT_MIN_GAMES,
            )
            blunders_filtered += rejected
            if choice is None:
                continue

            reply_move, reply_san, reply_note = choice
            moves[ours_fen] = {
                "uci": reply_move.uci(),
                "san": reply_san,
                "note": reply_note,
            }
            reachable_fens.add(ours_fen)
            _record_edge(edges, opp_fen, opp_move, "")
            _record_edge(edges, ours_fen, reply_move, reply_note)
            any_reply_added = True

            next_opp_board = ours_board.copy(stack=False)
            next_opp_board.push(reply_move)
            next_extra = extra_plies + 2
            if not next_opp_board.is_game_over() and next_extra <= max_extra_plies - 2:
                _push_frontier(next_opp_board, extra_plies=next_extra, priority_games=opp_games, is_entry=False)

        if any_reply_added:
            reachable_fens.add(opp_fen)

    # 4. Strictly validate every single stored move on chess.Board().
    _validate_gambit_record(spec, moves, reachable_fens)

    # 5. Export unified startpos-rooted PGN and compute max ply.
    pgn_text, pgn_max_ply = _export_unified_pgn(spec, moves, edges)
    graph_max_ply = _compute_max_ply_from_startpos(spec, moves, edges)
    max_ply = max(pgn_max_ply, graph_max_ply)

    record: Dict[str, Any] = {
        "id": spec.id,
        "name_en": spec.name_en,
        "name_tr": spec.name_tr,
        "side": spec.side,
        "eco": spec.eco,
        "desc_en": spec.desc_en,
        "desc_tr": spec.desc_tr,
        "seed_line": _format_seed_line(spec.seed_lines[0]),
        "moves": moves,
        "reachable_fens": sorted(reachable_fens),
    }
    stats = {
        "study_moves": study_moves_count,
        "total_moves": len(moves),
        "reachable_fens": len(reachable_fens),
        "max_ply": max_ply,
        "blunders_filtered": blunders_filtered,
    }
    return record, pgn_text, stats


def _validate_gambit_record(
    spec: GambitSpec,
    moves: Dict[str, Dict[str, str]],
    reachable_fens: Set[str],
) -> None:
    """Strictly verify all moves and FENs in a gambit record using python-chess."""
    expected_turn = chess.WHITE if spec.side == "white" else chess.BLACK

    for fen_key, entry in moves.items():
        board = chess.Board(f"{fen_key} 0 1")
        if board.turn != expected_turn:
            raise ValueError(f"[{spec.id}] Turn mismatch at {fen_key}: expected {spec.side}")
        move = chess.Move.from_uci(entry["uci"])
        if move not in board.legal_moves:
            raise ValueError(f"[{spec.id}] Illegal move {entry['uci']} at {fen_key}")
        expected_san = board.san(move)
        if entry["san"] != expected_san:
            raise ValueError(
                f"[{spec.id}] SAN mismatch at {fen_key}: got {entry['san']!r}, expected {expected_san!r}"
            )
        if fen_key not in reachable_fens:
            raise ValueError(f"[{spec.id}] Move FEN {fen_key} missing from reachable_fens")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Chessinyo's deep hybrid Study + Lichess + Stockfish gambit database."
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Lichess personal API token (defaults to LICHESS_TOKEN env var).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "assets" / "gambits",
        help="Output directory for unified PGN files and gambits.json.",
    )
    parser.add_argument(
        "--studies-dir",
        type=Path,
        default=REPO_ROOT / "assets" / "gambits" / "studies",
        help="Directory containing Lichess Study PGN files.",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=REPO_ROOT / ".cache" / "lichess_cache.json",
        help="Local JSON cache file for Lichess FEN responses (gitignored).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help=f"Polite delay between Lichess requests in seconds (default: {DEFAULT_DELAY_SECONDS}).",
    )
    parser.add_argument(
        "--max-extra-plies",
        type=int,
        default=DEFAULT_MAX_EXTRA_PLIES,
        help=f"Maximum half-moves to expand beyond seed lines (default: {DEFAULT_MAX_EXTRA_PLIES}).",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=DEFAULT_MAX_MOVES,
        help=f"Target book move budget per gambit (default: {DEFAULT_MAX_MOVES}).",
    )
    parser.add_argument(
        "--stockfish-path",
        default=None,
        help="Optional explicit path to Stockfish binary for depth=10 blunder filtering.",
    )
    parser.add_argument(
        "--no-stockfish",
        action="store_true",
        help="Disable local Stockfish blunder filtering.",
    )
    parser.add_argument(
        "--organize-only",
        action="store_true",
        help="Only auto-match, clean, and rename assets/gambits/studies/*.pgn without querying Lichess.",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated gambit IDs to build.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    # Step 1: Always auto-match, clean, and normalize Study PGNs first.
    study_report = organize_study_pgns(args.studies_dir, GAMBIT_SPECS)
    print(
        f"Study PGN scan ({args.studies_dir}): "
        f"{len(study_report['matched'])} matched, "
        f"{len(study_report['unmatched'])} unmatched, "
        f"{len(study_report['corrupt'])} corrupt.",
        flush=True,
    )
    for gid, info in sorted(study_report["matched"].items()):
        print(f"  [study] {gid:<20} <- {', '.join(info['sources'])} ({info['chapters']} chapters)", flush=True)
    for bad in study_report["unmatched"]:
        print(f"  [study-unmatched] {bad}", file=sys.stderr, flush=True)
    for bad in study_report["corrupt"]:
        print(f"  [study-corrupt]   {bad}", file=sys.stderr, flush=True)

    if args.organize_only:
        return 0

    token = (args.token or os.environ.get("LICHESS_TOKEN") or "").strip()
    if not token:
        print(
            "Error: Lichess Opening Explorer requires a personal API token.\n"
            "Create a free token at https://lichess.org/account/oauth/token (no scopes needed)\n"
            "and run: LICHESS_TOKEN=lip_... python scripts/build_gambits.py",
            file=sys.stderr,
        )
        return 1

    specs = list(GAMBIT_SPECS)
    if args.only:
        wanted = {item.strip() for item in args.only.split(",") if item.strip()}
        specs = [s for s in specs if s.id in wanted]
        if not specs:
            print(f"Error: no matching gambit IDs in --only={args.only!r}", file=sys.stderr)
            return 1

    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    client = LichessExplorerClient(
        token=token,
        ratings=DEFAULT_RATINGS,
        speeds=DEFAULT_SPEEDS,
        delay=args.delay,
        cache_path=args.cache_file,
    )

    sf_filter: Optional[StockfishBlunderFilter] = None
    if not args.no_stockfish:
        sf_filter = StockfishBlunderFilter(
            stockfish_path=args.stockfish_path,
            depth=STOCKFISH_FILTER_DEPTH,
            min_cp=STOCKFISH_BLUNDER_CP,
        )
        if sf_filter.available:
            sf_filter.start()
            print(
                f"Stockfish blunder filter active: depth={STOCKFISH_FILTER_DEPTH}, "
                f"threshold={STOCKFISH_BLUNDER_CP / 100.0:+.1f} pawns.",
                flush=True,
            )
        else:
            print("Warning: Stockfish binary not found; blunder filter disabled.", file=sys.stderr, flush=True)
            sf_filter = None

    records: List[Dict[str, Any]] = []
    summary_rows: List[Tuple[str, Dict[str, int]]] = []
    started = time.monotonic()

    print(
        f"\nBuilding {len(specs)} deep gambit trees "
        f"(extra_plies=+{args.max_extra_plies}, budget={args.max_moves}, "
        f"ratings={DEFAULT_RATINGS}, speeds={DEFAULT_SPEEDS}, pace={args.delay:.1f}s, "
        f"cached_fens={len(client._cache)})...",
        flush=True,
    )

    try:
        for idx, spec in enumerate(specs, start=1):
            t0 = time.monotonic()
            req_before = client.network_requests
            hits_before = client.cache_hits
            record, pgn_text, stats = build_gambit_tree(
                spec,
                client,
                studies_dir=args.studies_dir,
                sf_filter=sf_filter,
                max_extra_plies=args.max_extra_plies,
                max_moves=args.max_moves,
            )
            pgn_path = output_dir / f"{spec.id}.pgn"
            pgn_path.write_text(pgn_text, encoding="utf-8")
            client.save_disk_cache()
            records.append(record)
            summary_rows.append((spec.id, stats))

            dt = time.monotonic() - t0
            req_delta = client.network_requests - req_before
            hit_delta = client.cache_hits - hits_before
            print(
                f"[{idx}/{len(specs)}] {spec.id} done: {stats['total_moves']} moves "
                f"(study={stats['study_moves']}, max_ply={stats['max_ply']}, "
                f"filtered={stats['blunders_filtered']}, reachable={stats['reachable_fens']}, "
                f"{req_delta} api, {hit_delta} cache, {dt:.1f}s)",
                flush=True,
            )
    finally:
        client.save_disk_cache()
        if sf_filter is not None:
            sf_filter.close()

    database = {
        "version": 2,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "api": EXPLORER_URL,
            "ratings": DEFAULT_RATINGS,
            "speeds": DEFAULT_SPEEDS,
            "studies": "assets/gambits/studies/*.pgn",
            "stockfish_filter": f"depth={STOCKFISH_FILTER_DEPTH}, min_cp={STOCKFISH_BLUNDER_CP}",
        },
        "gambits": records,
    }

    json_path = output_dir / "gambits.json"
    json_path.write_text(
        json.dumps(database, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_time = time.monotonic() - started
    total_moves = sum(s["total_moves"] for _, s in summary_rows)
    total_study = sum(s["study_moves"] for _, s in summary_rows)
    total_filtered = sum(s["blunders_filtered"] for _, s in summary_rows)
    print(
        f"\nDone in {total_time:.1f}s! Wrote {len(records)} PGN files and {json_path}\n"
        f"Summary: {total_moves} total moves ({total_study} from studies), "
        f"{total_filtered} hope-chess blunders filtered, "
        f"{client.network_requests} HTTP requests, {client.cache_hits} cache hits, "
        f"{client.rate_limit_hits} rate-limit waits.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
