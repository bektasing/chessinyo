#!/usr/bin/env python3
"""Automated Lichess Opening Explorer gambit tree builder for Chessinyo.

Queries the Lichess Opening Explorer API (``https://explorer.lichess.ovh/lichess``)
for human games in the 0-1400 Elo bracket (bullet, blitz, rapid) and builds deep,
transposition-aware trap trees for 10 White and Black gambits.

Outputs:
    - ``assets/gambits/<gambit_id>.pgn``: Human-readable PGN trees with win-rate notes.
    - ``assets/gambits/gambits.json``: Fast offline database consumed by ``chessinyo.gambit_book``.

Usage:
    LICHESS_TOKEN=lip_... python scripts/build_gambits.py
    python scripts/build_gambits.py --token lip_...
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import chess
import chess.pgn

EXPLORER_URL = "https://explorer.lichess.ovh/lichess"
DEFAULT_RATINGS = "0,1000,1200,1400"
DEFAULT_SPEEDS = "bullet,blitz,rapid"
DEFAULT_DELAY_SECONDS = 2.0
MIN_429_BACKOFF_SECONDS = 5.0
DEFAULT_MAX_EXTRA_PLIES = 6
DEFAULT_TARGET_MIN_MOVES = 60
DEFAULT_MAX_MOVES = 85
MIN_OPPONENT_SHARE = 0.05
MIN_OPPONENT_GAMES = 20
MAX_OPPONENT_BRANCHES = 4
MIN_GAMBIT_MOVE_GAMES = 15
CACHE_FLUSH_INTERVAL = 10
USER_AGENT = "ChessinyoGambitBuilder/1.0 (https://github.com/bektasing/chessinyo)"


@dataclass(frozen=True)
class GambitSpec:
    """Metadata and seed lines defining a single gambit repertoire."""

    id: str
    name_en: str
    name_tr: str
    side: str  # "white" | "black"
    eco: str
    desc_en: str
    desc_tr: str
    seed_lines: Tuple[Tuple[str, ...], ...]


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
    ),
)


def normalize_fen(board: chess.Board) -> str:
    """Return the transposition-normalized 4-field FEN (no move counters)."""
    return " ".join(board.fen().split()[:4])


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
                self._cache = {
                    str(k): v for k, v in raw.items() if isinstance(v, dict)
                }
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


def _move_total(entry: Dict[str, Any]) -> int:
    return int(entry.get("white", 0)) + int(entry.get("draws", 0)) + int(entry.get("black", 0))


def _win_rate_for_side(entry: Dict[str, Any], side: str) -> float:
    total = _move_total(entry)
    if total <= 0:
        return 0.0
    wins = int(entry.get("white", 0)) if side == "white" else int(entry.get("black", 0))
    return wins / total


def select_opponent_replies(
    board: chess.Board,
    data: Dict[str, Any],
    *,
    max_branches: int = MAX_OPPONENT_BRANCHES,
    min_share: float = MIN_OPPONENT_SHARE,
    min_games: int = MIN_OPPONENT_GAMES,
) -> List[Tuple[chess.Move, int]]:
    """Select the top 3-4 most popular human opponent replies with sufficient sample size."""
    raw_moves = data.get("moves") or []
    if not raw_moves:
        return []

    pos_total = _move_total(data)
    if pos_total <= 0:
        pos_total = sum(_move_total(m) for m in raw_moves)
    if pos_total <= 0:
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
        if (games / pos_total) >= min_share and games >= min_games
    ][:max_branches]

    # If a deep tactical position has fewer than min_games per branch, still keep the most
    # popular human reply when the position has a meaningful sample (>= 15 games total).
    if not selected and pos_total >= 15:
        top_move, top_games = legal_candidates[0]
        if top_games >= 5:
            selected = [(top_move, top_games)]

    return selected


def select_gambit_reply(
    board: chess.Board,
    data: Dict[str, Any],
    side: str,
    *,
    min_games: int = MIN_GAMBIT_MOVE_GAMES,
) -> Optional[Tuple[chess.Move, str, str]]:
    """Select the highest win-rate sharp reply for the gambit side from Lichess stats.

    Returns ``(move, san, note)`` or ``None`` if no legal moves exist in the response.
    """
    raw_moves = data.get("moves") or []
    if not raw_moves:
        return None

    pos_total = _move_total(data)
    if pos_total <= 0:
        pos_total = sum(_move_total(m) for m in raw_moves)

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
        return None

    # Require >= min_games AND (for very popular positions) at least 0.5% play share
    # so statistical micro-noise does not beat genuine high-winrate gambit traps.
    adaptive_min = max(min_games, int(pos_total * 0.005)) if pos_total >= 5_000 else min_games
    qualified = [c for c in candidates if c[1] >= adaptive_min]
    if not qualified:
        qualified = [c for c in candidates if c[1] >= min_games]

    if qualified:
        best_move, best_games, best_wr = max(qualified, key=lambda c: (c[2], c[1]))
    else:
        # Fallback to most popular human move when sample size is small.
        best_move, best_games, best_wr = max(candidates, key=lambda c: (c[1], c[2]))

    san = board.san(best_move)
    note = format_win_note(best_wr, best_games)
    return best_move, san, note


def _ensure_pgn_child(parent: chess.pgn.GameNode, move: chess.Move) -> chess.pgn.ChildNode:
    """Return existing child variation for ``move`` or append a new variation."""
    for child in parent.variations:
        if child.move == move:
            return child
    return parent.add_variation(move)


def _format_seed_line(sans: Sequence[str]) -> str:
    """Format a SAN sequence from startpos into readable numbered PGN notation."""
    board = chess.Board()
    parts: List[str] = []
    for san in sans:
        move = board.parse_san(san)
        canon_san = board.san(move)
        if board.turn == chess.WHITE:
            parts.append(f"{board.fullmove_number}. {canon_san}")
        else:
            if not parts:
                parts.append(f"{board.fullmove_number}... {canon_san}")
            else:
                parts.append(canon_san)
        board.push(move)
    return " ".join(parts)


def build_gambit_tree(
    spec: GambitSpec,
    client: LichessExplorerClient,
    *,
    max_extra_plies: int = DEFAULT_MAX_EXTRA_PLIES,
    target_min_moves: int = DEFAULT_TARGET_MIN_MOVES,
    max_moves: int = DEFAULT_MAX_MOVES,
) -> Tuple[Dict[str, Any], str]:
    """Build the validated gambit tree (JSON record + PGN string) for ``spec``."""
    gambit_turn = chess.WHITE if spec.side == "white" else chess.BLACK

    game = chess.pgn.Game()
    game.headers["Event"] = f"Chessinyo Gambit Book: {spec.name_en}"
    game.headers["Site"] = f"Lichess Opening Explorer (Elo {DEFAULT_RATINGS}, {DEFAULT_SPEEDS})"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["Round"] = "-"
    game.headers["White"] = spec.name_en if spec.side == "white" else "Human Repertoire"
    game.headers["Black"] = spec.name_en if spec.side == "black" else "Human Repertoire"
    game.headers["Result"] = "*"
    game.headers["ECO"] = spec.eco
    game.headers["Opening"] = spec.name_en

    moves: Dict[str, Dict[str, str]] = {}
    reachable_fens: Set[str] = set()
    expanded_opponent_fens: Set[str] = set()

    # Queue entries: (board_at_opponent_turn, pgn_node, extra_plies_used, priority_games)
    queue: Deque[Tuple[chess.Board, chess.pgn.GameNode, int, int]] = deque()

    # 1. Seed all predefined core lines into the PGN tree and moves map.
    for line_idx, seed_sans in enumerate(spec.seed_lines):
        board = chess.Board()
        node: chess.pgn.GameNode = game
        for move_idx, san_str in enumerate(seed_sans):
            move = board.parse_san(san_str)
            if move not in board.legal_moves:
                raise ValueError(f"Illegal seed move {san_str} in {spec.id}")
            canon_san = board.san(move)
            fen_key = normalize_fen(board)
            reachable_fens.add(fen_key)

            child = _ensure_pgn_child(node, move)
            if board.turn == gambit_turn:
                if fen_key not in moves:
                    note = "Main line" if line_idx == 0 else "Gambit sideline"
                    moves[fen_key] = {
                        "uci": move.uci(),
                        "san": canon_san,
                        "note": note,
                    }
                    if not child.comment:
                        child.comment = note
            board.push(move)
            node = child

        if board.is_game_over():
            continue

        # If a seed branch ended on the gambit side's turn (e.g. Alien 5... Bf5/e6/Qd5),
        # immediately pick the best sharp Lichess response so the frontier is at opponent's turn.
        if board.turn == gambit_turn:
            fen_key = normalize_fen(board)
            data = client.query(board)
            choice = select_gambit_reply(board, data, spec.side)
            if choice is None:
                continue
            reply_move, reply_san, reply_note = choice
            if fen_key not in moves:
                moves[fen_key] = {
                    "uci": reply_move.uci(),
                    "san": reply_san,
                    "note": reply_note,
                }
            reachable_fens.add(fen_key)
            child = _ensure_pgn_child(node, reply_move)
            if not child.comment:
                child.comment = reply_note
            board.push(reply_move)
            if not board.is_game_over():
                # 1 ply was already spent selecting our response after the opponent's seed branch.
                queue.append((board.copy(), child, 2, 10_000_000 - line_idx))
        else:
            queue.append((board.copy(), node, 0, 10_000_000 - line_idx))

    # 2. Breadth-first atomic 2-ply expansion (opponent reply -> gambit sharp response).
    # Allow one extra 2-ply wave (up to max_extra_plies + 2) if forced opponent replies
    # (e.g. Fried Liver 6... Kxf7) kept the tree below target_min_moves.
    hard_ply_limit = max_extra_plies + 2

    while queue and len(moves) < max_moves:
        # Process the current depth frontier sorted by popularity so the most common
        # human lines always receive priority when approaching max_moves.
        current_depth = queue[0][2]
        level_items: List[Tuple[chess.Board, chess.pgn.GameNode, int, int]] = []
        while queue and queue[0][2] == current_depth:
            level_items.append(queue.popleft())

        # Stop extending beyond max_extra_plies once we reached our target size.
        if current_depth >= max_extra_plies and len(moves) >= target_min_moves:
            break
        if current_depth >= hard_ply_limit:
            break

        level_items.sort(key=lambda item: item[3], reverse=True)

        for opp_board, opp_node, extra_plies, _ in level_items:
            if len(moves) >= max_moves:
                break
            if opp_board.is_game_over():
                continue

            opp_fen = normalize_fen(opp_board)
            if opp_fen in expanded_opponent_fens:
                continue
            expanded_opponent_fens.add(opp_fen)

            opp_data = client.query(opp_board)
            branch_cap = MAX_OPPONENT_BRANCHES if extra_plies < 4 else 3
            opp_replies = select_opponent_replies(opp_board, opp_data, max_branches=branch_cap)
            if not opp_replies:
                continue

            any_reply_added = False
            for opp_move, opp_games in opp_replies:
                if len(moves) >= max_moves:
                    break

                ours_board = opp_board.copy()
                ours_board.push(opp_move)
                if ours_board.is_game_over():
                    continue

                ours_fen = normalize_fen(ours_board)
                opp_child = _ensure_pgn_child(opp_node, opp_move)

                if ours_fen in moves:
                    # Position already solved via transposition; keep link in reachable_fens
                    # without duplicating expansion.
                    any_reply_added = True
                    reachable_fens.add(ours_fen)
                    continue

                ours_data = client.query(ours_board)
                choice = select_gambit_reply(ours_board, ours_data, spec.side)
                if choice is None:
                    # Cleanly detach dead variation if Lichess has no continuation data.
                    if opp_child in opp_node.variations and not opp_child.variations:
                        opp_node.remove_variation(opp_move)
                    continue

                reply_move, reply_san, reply_note = choice
                moves[ours_fen] = {
                    "uci": reply_move.uci(),
                    "san": reply_san,
                    "note": reply_note,
                }
                reachable_fens.add(ours_fen)
                any_reply_added = True

                ours_child = _ensure_pgn_child(opp_child, reply_move)
                if not ours_child.comment:
                    ours_child.comment = reply_note

                next_opp_board = ours_board.copy()
                next_opp_board.push(reply_move)
                next_depth = extra_plies + 2
                if not next_opp_board.is_game_over() and next_depth < hard_ply_limit:
                    queue.append((next_opp_board, ours_child, next_depth, opp_games))

            if any_reply_added:
                reachable_fens.add(opp_fen)

    # 3. Validate every single stored move on a fresh chess.Board() (zero illegal moves).
    _validate_gambit_record(spec, moves, reachable_fens)

    # 4. Export and round-trip validate PGN.
    exporter = chess.pgn.StringExporter(headers=True, variations=True, comments=True)
    pgn_text = game.accept(exporter).strip() + "\n"
    parsed_game = chess.pgn.read_game(io.StringIO(pgn_text))
    if parsed_game is None or parsed_game.errors:
        errors = parsed_game.errors if parsed_game is not None else ["Failed to parse PGN"]
        raise ValueError(f"Generated invalid PGN for {spec.id}: {errors}")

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
    return record, pgn_text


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
            raise ValueError(
                f"[{spec.id}] Turn mismatch at {fen_key}: expected {spec.side}"
            )
        move = chess.Move.from_uci(entry["uci"])
        if move not in board.legal_moves:
            raise ValueError(
                f"[{spec.id}] Illegal move {entry['uci']} at {fen_key}"
            )
        expected_san = board.san(move)
        if entry["san"] != expected_san:
            raise ValueError(
                f"[{spec.id}] SAN mismatch at {fen_key}: got {entry['san']!r}, expected {expected_san!r}"
            )
        if fen_key not in reachable_fens:
            raise ValueError(
                f"[{spec.id}] Move FEN {fen_key} missing from reachable_fens"
            )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Build Chessinyo's offline gambit database from Lichess Opening Explorer."
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Lichess personal API token (defaults to LICHESS_TOKEN env var).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "assets" / "gambits",
        help="Output directory for PGN files and gambits.json.",
    )
    parser.add_argument(
        "--cache-file",
        type=Path,
        default=repo_root / ".cache" / "lichess_cache.json",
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
        "--target-min-moves",
        type=int,
        default=DEFAULT_TARGET_MIN_MOVES,
        help=f"Target minimum unique book moves per gambit (default: {DEFAULT_TARGET_MIN_MOVES}).",
    )
    parser.add_argument(
        "--max-moves",
        type=int,
        default=DEFAULT_MAX_MOVES,
        help=f"Maximum unique book moves per gambit (default: {DEFAULT_MAX_MOVES}).",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="Optional comma-separated gambit IDs to build (for testing).",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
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

    records: List[Dict[str, Any]] = []
    started = time.monotonic()

    print(
        f"Building {len(specs)} gambit trees from Lichess Opening Explorer "
        f"(ratings={DEFAULT_RATINGS}, speeds={DEFAULT_SPEEDS}, pace={args.delay:.1f}s, "
        f"cached_fens={len(client._cache)})...",
        flush=True,
    )

    try:
        for idx, spec in enumerate(specs, start=1):
            t0 = time.monotonic()
            req_before = client.network_requests
            hits_before = client.cache_hits
            record, pgn_text = build_gambit_tree(
                spec,
                client,
                max_extra_plies=args.max_extra_plies,
                target_min_moves=args.target_min_moves,
                max_moves=args.max_moves,
            )
            pgn_path = output_dir / f"{spec.id}.pgn"
            pgn_path.write_text(pgn_text, encoding="utf-8")
            client.save_disk_cache()
            records.append(record)

            dt = time.monotonic() - t0
            req_delta = client.network_requests - req_before
            hit_delta = client.cache_hits - hits_before
            print(
                f"[{idx}/{len(specs)}] {spec.id} done: {len(record['moves'])} moves "
                f"({len(record['reachable_fens'])} reachable, {req_delta} api, "
                f"{hit_delta} cache, {dt:.1f}s)",
                flush=True,
            )
    finally:
        client.save_disk_cache()

    database = {
        "version": 1,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": {
            "api": EXPLORER_URL,
            "ratings": DEFAULT_RATINGS,
            "speeds": DEFAULT_SPEEDS,
        },
        "gambits": records,
    }

    json_path = output_dir / "gambits.json"
    json_path.write_text(
        json.dumps(database, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_time = time.monotonic() - started
    total_moves = sum(len(r["moves"]) for r in records)
    print(
        f"\nDone in {total_time:.1f}s! Wrote {len(records)} PGN files and {json_path} "
        f"({total_moves} total book positions, {client.network_requests} HTTP requests, "
        f"{client.cache_hits} cache hits, {client.rate_limit_hits} rate-limit waits).",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
