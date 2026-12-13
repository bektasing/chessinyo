"""Stockfish UCI engine manager with Blitz speed profiles, forced-mate, brilliant, and gambit logic."""

from __future__ import annotations

import math
import os
import random
import shutil
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import chess.engine

from .gambit_book import get_gambit_move, lookup_gambit


STOCKFISH_DOWNLOAD_URL: str = "https://stockfishchess.org/download/"

DEFAULT_TIME_LIMIT: float = 0.25
DEFAULT_MULTIPV: int = 3
HUMAN_MODE_MULTIPV: int = 4
AGGRESSIVE_FAST_MULTIPV: int = 4
AGGRESSIVE_MULTIPV: int = 5
DEFAULT_THREADS: int = 2
DEFAULT_HASH_MB: int = 64
DEFAULT_SPEED_PROFILE: str = "balanced"
DEFAULT_PLAY_STYLE: str = "normal"
DEFAULT_HUMAN_MODE: bool = False
HUMAN_MAX_WIN_LOSS_PCT: float = 9.0
WIN_PROB_COEFF: float = 0.00368208

# Blitz analysis speed profiles: key -> (default label, Stockfish time limit in seconds)
SPEED_PROFILES: dict[str, tuple[str, float]] = {
    "fast": ("Fast", 0.15),
    "balanced": ("Balanced", 0.25),
    "deep": ("Deep", 0.50),
}

PLAY_STYLES: Tuple[str, ...] = ("normal", "aggressive")

PIECE_VALUES: Dict[int, int] = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 100,
}

COMMON_STOCKFISH_PATHS: Tuple[str, ...] = (
    "/opt/homebrew/bin/stockfish",
    "/usr/local/bin/stockfish",
    str(Path.home() / ".local" / "bin" / "stockfish"),
    "/opt/local/bin/stockfish",
    "/usr/games/stockfish",
    "/usr/bin/stockfish",
)


def _windows_stockfish_candidates() -> List[str]:
    if sys.platform != "win32":
        return []
    candidates: List[str] = []
    for env_key in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA", "USERPROFILE"):
        base = os.environ.get(env_key)
        if not base:
            continue
        candidates.append(str(Path(base) / "Stockfish" / "stockfish.exe"))
        candidates.append(str(Path(base) / "stockfish" / "stockfish.exe"))
    return candidates


def normalize_speed_profile(profile: Optional[str]) -> str:
    """Return a valid speed profile key ('fast', 'balanced', or 'deep')."""
    if isinstance(profile, str):
        key = profile.strip().lower()
        if key in SPEED_PROFILES:
            return key
    return DEFAULT_SPEED_PROFILE


def speed_profile_time(profile: Optional[str]) -> float:
    """Return the Stockfish time limit in seconds for a speed profile key."""
    return SPEED_PROFILES[normalize_speed_profile(profile)][1]


def normalize_play_style(style: Optional[str]) -> str:
    """Return a valid play style ('normal' or 'aggressive')."""
    if isinstance(style, str):
        key = style.strip().lower()
        if key in PLAY_STYLES:
            return key
    return DEFAULT_PLAY_STYLE


@dataclass(frozen=True)
class MoveSuggestion:
    """Single ranked move suggestion returned by Stockfish / tactical prioritizer."""

    rank: int
    move: chess.Move
    uci: str
    san: str
    from_square: str
    to_square: str
    score_cp: Optional[int] = None
    mate: Optional[int] = None
    kind: str = "normal"  # "normal" | "mate" | "brilliant" | "gambit" | "gambit_book"
    tag: str = ""
    is_gambit_book: bool = False
    top_win_gap: Optional[float] = None
    close_candidate_count: int = 1

    def format_score(self) -> str:
        """Human-readable score string for terminal diagnostics (never shown on overlay)."""
        if self.mate is not None:
            sign = "+" if self.mate > 0 else "-"
            return f"M{sign}{abs(self.mate)}"
        if self.score_cp is not None:
            return f"{self.score_cp / 100.0:+.2f}"
        return "—"


def gambit_book_suggestion(gambit_id: str, board: chess.Board) -> Optional[MoveSuggestion]:
    """Return an instant locked-gambit book MoveSuggestion if ``board`` is in book."""
    if not gambit_id:
        return None
    entry = get_gambit_move(gambit_id, board)
    if entry is None:
        return None
    move = chess.Move.from_uci(entry["uci"])
    if move not in board.legal_moves:
        return None
    return MoveSuggestion(
        rank=1,
        move=move,
        uci=move.uci(),
        san=entry.get("san") or board.san(move),
        from_square=chess.square_name(move.from_square),
        to_square=chess.square_name(move.to_square),
        score_cp=None,
        mate=None,
        kind="gambit_book",
        tag=entry.get("note", ""),
        is_gambit_book=True,
    )


def _engine_popen_kwargs() -> Dict[str, Any]:
    """Return platform-specific popen_uci kwargs (hides console window on Windows GUI builds)."""
    if sys.platform == "win32":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def _bundled_stockfish_candidates() -> List[str]:
    """Return candidate Stockfish paths bundled inside a frozen PyInstaller / macOS .app / Windows .exe package."""
    candidates: List[str] = []
    names = ("stockfish.exe", "stockfish") if sys.platform == "win32" else ("stockfish",)

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        base = Path(meipass)
        for name in names:
            candidates.append(str(base / "bin" / name))
            candidates.append(str(base / name))

    if getattr(sys, "frozen", False) or meipass:
        exe_dir = Path(sys.executable).resolve().parent
        contents_dir = exe_dir.parent
        for name in names:
            if sys.platform == "darwin":
                candidates.append(str(contents_dir / "Resources" / "bin" / name))
                candidates.append(str(contents_dir / "Frameworks" / "bin" / name))
            candidates.append(str(exe_dir / "bin" / name))
            candidates.append(str(exe_dir / name))

    return candidates


def _ensure_executable_file(path_str: str) -> bool:
    """Return True if `path_str` is an executable file, adding +x on POSIX if needed."""
    if not os.path.isfile(path_str):
        return False
    if sys.platform == "win32":
        return True
    if os.access(path_str, os.X_OK):
        return True
    try:
        mode = os.stat(path_str).st_mode
        os.chmod(path_str, mode | 0o111)
        return os.access(path_str, os.X_OK)
    except OSError:
        return False


def _is_executable_file(path_str: str) -> bool:
    if not os.path.isfile(path_str):
        return False
    if sys.platform == "win32":
        return True
    return os.access(path_str, os.X_OK)


def try_find_stockfish_path(
    custom_path: Optional[str] = None,
    search_system: bool = True,
) -> Optional[str]:
    """Return the first executable Stockfish path found, prioritizing bundled app binaries."""
    # 1. Bundled Stockfish inside packaged app (PyInstaller _MEIPASS / macOS .app bundle)
    seen_bundled: set[str] = set()
    for candidate in _bundled_stockfish_candidates():
        expanded = str(Path(candidate).expanduser())
        if expanded in seen_bundled:
            continue
        seen_bundled.add(expanded)
        if _ensure_executable_file(expanded):
            return expanded

    # 2. Fallback: saved config.json path -> env/PATH/Homebrew/common paths
    candidates: List[str] = []

    if custom_path:
        candidates.append(custom_path)

    if search_system:
        env_path = os.environ.get("STOCKFISH_PATH")
        if env_path:
            candidates.append(env_path)

        for binary_name in ("stockfish", "stockfish.exe"):
            which_path = shutil.which(binary_name)
            if which_path:
                candidates.append(which_path)

        candidates.extend(COMMON_STOCKFISH_PATHS)
        candidates.extend(_windows_stockfish_candidates())

    seen: set[str] = set()
    for candidate in candidates:
        expanded = str(Path(candidate).expanduser())
        if expanded in seen:
            continue
        seen.add(expanded)
        if _is_executable_file(expanded):
            return expanded

    return None


def find_stockfish_path(custom_path: Optional[str] = None) -> str:
    """Auto-detect the local Stockfish binary path, raising FileNotFoundError if missing."""
    found = try_find_stockfish_path(custom_path=custom_path, search_system=True)
    if found is not None:
        return found

    raise FileNotFoundError(
        "Stockfish binary not found. Install via 'brew install stockfish' (macOS), "
        "download from https://stockfishchess.org/download/, or set STOCKFISH_PATH."
    )


def validate_stockfish_binary(path: str) -> Tuple[bool, str]:
    """Verify that `path` points to a launchable UCI chess engine binary."""
    expanded = str(Path(path).expanduser())
    if not _is_executable_file(expanded):
        return (False, "File does not exist or is not executable.")

    engine: Optional[chess.engine.SimpleEngine] = None
    try:
        engine = chess.engine.SimpleEngine.popen_uci(expanded, **_engine_popen_kwargs())
        return (True, expanded)
    except Exception as exc:
        return (False, str(exc))
    finally:
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass


def evaluate_brilliant_tactic(board: chess.Board, move: chess.Move) -> int:
    """Return a positive tactical brilliance score if `move` is a sacrifice or sharp king-ring assault, else 0."""
    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return 0

    moved_val = PIECE_VALUES.get(moving_piece.piece_type, 0)
    if moved_val < 3 or moving_piece.piece_type == chess.KING:
        return 0

    if board.is_en_passant(move):
        cap_val = 1
    else:
        cap_piece = board.piece_at(move.to_square)
        cap_val = PIECE_VALUES.get(cap_piece.piece_type, 0) if cap_piece is not None else 0

    mover = board.turn
    after = board.copy(stack=False)
    after.push(move)
    opp = after.turn

    opp_attackers = after.attackers(opp, move.to_square)
    if not opp_attackers:
        return 0

    gives_check = after.is_check()
    is_defended = after.is_attacked_by(mover, move.to_square)
    attacker_vals = [
        PIECE_VALUES.get(after.piece_at(sq).piece_type, 100)
        for sq in opp_attackers
        if after.piece_at(sq) is not None
    ]
    min_attacker_val = min(attacker_vals) if attacker_vals else 100

    # Criterion 1: Genuine piece sacrifice (moved piece > captured piece and recapturable)
    if moved_val > cap_val:
        net_sac = moved_val - cap_val
        if (not is_defended) or (min_attacker_val < moved_val) or (net_sac >= 2 and gives_check):
            return net_sac * 10 + (6 if gives_check else 0) + (4 if not is_defended else 0)

    # Criterion 2: Sharp direct check right inside enemy king shelter while under attack
    opp_king_sq = after.king(opp)
    if opp_king_sq is not None and gives_check and chess.square_distance(move.to_square, opp_king_sq) <= 2:
        return 8 + moved_val

    return 0


def _allows_mate_in_one(board: chess.Board, move: chess.Move) -> bool:
    """Fast O(legal_moves) guard ensuring a gambit does not hang immediate mate-in-1."""
    after = board.copy(stack=False)
    after.push(move)
    if after.is_game_over():
        return False
    for reply in after.legal_moves:
        after.push(reply)
        if after.is_checkmate():
            return True
        after.pop()
    return False


@dataclass(frozen=True)
class _RawCandidate:
    move: chess.Move
    uci: str
    san: str
    white_cp: Optional[int]
    white_mate: Optional[int]
    pov_cp: Optional[int]
    pov_mate: Optional[int]


_CORE_CENTER_SQUARES = frozenset((chess.D4, chess.D5, chess.E4, chess.E5))
_CORNER_KING_SQUARES = frozenset((chess.A1, chess.H1, chess.A8, chess.H8))


def compute_win_percent(pov_cp: Optional[int], pov_mate: Optional[int] = None) -> float:
    """Compute standard Lichess/Stockfish Win% in [0.0, 100.0] from side-to-move POV."""
    if pov_mate is not None:
        return 100.0 if pov_mate > 0 else 0.0
    if pov_cp is None:
        return 50.0
    clamped_cp = max(-10_000.0, min(10_000.0, float(pov_cp)))
    return 50.0 + 50.0 * (2.0 / (1.0 + math.exp(-WIN_PROB_COEFF * clamped_cp)) - 1.0)


def filter_human_candidates(
    candidates: Sequence[_RawCandidate],
    max_win_loss_pct: float = HUMAN_MAX_WIN_LOSS_PCT,
) -> Tuple[List[_RawCandidate], float]:
    """Filter MultiPV candidates keeping only moves within `max_win_loss_pct` Win% of best.

    Strictly rejects blunders and moves that miss a forced mate or walk into one.
    Returns ``(valid_candidates, top_win_gap)``.
    """
    if not candidates:
        return ([], 0.0)

    top = candidates[0]
    best_win = compute_win_percent(top.pov_cp, top.pov_mate)
    if len(candidates) == 1:
        top_win_gap = 100.0
    else:
        second_win = compute_win_percent(candidates[1].pov_cp, candidates[1].pov_mate)
        top_win_gap = max(0.0, best_win - second_win)

    top_has_winning_mate = top.pov_mate is not None and top.pov_mate > 0
    top_getting_mated = top.pov_mate is not None and top.pov_mate < 0

    valid: List[_RawCandidate] = []
    for cand in candidates:
        if top_has_winning_mate:
            if cand.pov_mate is None or cand.pov_mate <= 0:
                continue
            if top.pov_mate is not None and cand.pov_mate > top.pov_mate + 2:
                continue
        elif not top_getting_mated and cand.pov_mate is not None and cand.pov_mate < 0:
            continue

        cand_win = compute_win_percent(cand.pov_cp, cand.pov_mate)
        if (best_win - cand_win) <= max_win_loss_pct:
            valid.append(cand)

    if not valid:
        valid = [top]
    return (valid, top_win_gap)


def score_move_naturalness(
    board: chess.Board,
    move: chess.Move,
    last_move_to: Optional[int] = None,
) -> float:
    """Score how natural/human-like a legal move looks (positive = natural, negative = robotic)."""
    piece = board.piece_at(move.from_square)
    if piece is None:
        return 0.0

    color = board.turn
    is_capture = board.is_capture(move)
    is_castling = board.is_castling(move)
    gives_check = board.gives_check(move)

    from_file = chess.square_file(move.from_square)
    from_rank = chess.square_rank(move.from_square)
    to_file = chess.square_file(move.to_square)
    to_rank = chess.square_rank(move.to_square)
    back_rank = 0 if color == chess.WHITE else 7

    no_queens = (
        len(board.pieces(chess.QUEEN, chess.WHITE)) == 0
        and len(board.pieces(chess.QUEEN, chess.BLACK)) == 0
    )
    non_pawn_pieces = sum(
        len(board.pieces(pt, c))
        for c in (chess.WHITE, chess.BLACK)
        for pt in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN)
    )
    is_endgame = no_queens and non_pawn_pieces <= 4

    score = 0.0

    # 1. Castling
    if is_castling:
        score += 2.6

    # 2. Promotion
    if move.promotion is not None:
        score += 2.2 if move.promotion == chess.QUEEN else 1.2

    # 3. Captures / recaptures
    if is_capture:
        moved_val = PIECE_VALUES.get(piece.piece_type, 1)
        if board.is_en_passant(move):
            cap_val = 1
        else:
            cap_piece = board.piece_at(move.to_square)
            cap_val = PIECE_VALUES.get(cap_piece.piece_type, 1) if cap_piece is not None else 1

        if last_move_to is not None and move.to_square == last_move_to:
            score += 2.2
        elif cap_val >= moved_val:
            score += 1.6
        else:
            score += 0.6

    # 4. Piece development
    if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
        if from_rank == back_rank and to_rank != back_rank:
            score += 1.8 if 1 <= to_file <= 6 else 0.5
    elif piece.piece_type == chess.ROOK and to_file in (2, 3, 4, 5) and from_file != to_file:
        friendly_pawns_on_file = any(
            chess.square_file(sq) == to_file for sq in board.pieces(chess.PAWN, color)
        )
        score += 0.8 if not friendly_pawns_on_file else 0.3

    # 5. Centralization
    dist_from = abs(from_file - 3.5) + abs(from_rank - 3.5)
    dist_to = abs(to_file - 3.5) + abs(to_rank - 3.5)
    improvement = dist_from - dist_to
    if piece.piece_type != chess.KING or is_endgame:
        if improvement > 0:
            score += min(1.0, 0.35 * improvement)
        if move.to_square in _CORE_CENTER_SQUARES:
            score += 0.55

    # 6. Checks
    if gives_check:
        score += 1.2

    # 7. Mild penalties for typical computer prophylaxis
    if not is_capture and not gives_check and move.promotion is None:
        if piece.piece_type == chess.PAWN and from_file in (0, 7):
            is_classic_edge_prophylaxis = abs(to_rank - from_rank) == 1 and (
                (color == chess.WHITE and to_rank == 2) or (color == chess.BLACK and to_rank == 5)
            )
            is_advanced_passed = (color == chess.WHITE and to_rank >= 5) or (
                color == chess.BLACK and to_rank <= 2
            )
            if is_classic_edge_prophylaxis:
                score -= 1.8
            elif not is_advanced_passed:
                score -= 0.9

        if piece.piece_type == chess.KING and not is_castling and not is_endgame and not board.is_check():
            if move.to_square in _CORNER_KING_SQUARES or to_rank == back_rank:
                score -= 2.2
            else:
                score -= 1.4

    return score


def select_human_candidate(
    board: chess.Board,
    candidates: Sequence[_RawCandidate],
    max_win_loss_pct: float = HUMAN_MAX_WIN_LOSS_PCT,
    last_move_to: Optional[int] = None,
    rng: Optional[random.Random] = None,
) -> Tuple[_RawCandidate, float, int]:
    """Choose a natural human-like move from MultiPV candidates without blundering.

    Returns ``(chosen_candidate, top_win_gap, close_candidate_count)``.
    """
    valid, top_win_gap = filter_human_candidates(candidates, max_win_loss_pct=max_win_loss_pct)
    if len(valid) == 1:
        return (valid[0], top_win_gap, 1)

    best_win = compute_win_percent(valid[0].pov_cp, valid[0].pov_mate)
    utilities: List[float] = []
    for cand in valid:
        cand_win = compute_win_percent(cand.pov_cp, cand.pov_mate)
        win_loss = max(0.0, best_win - cand_win)
        nat_score = score_move_naturalness(board, cand.move, last_move_to=last_move_to)
        utilities.append(nat_score - 0.22 * win_loss)

    max_u = max(utilities)
    temperature = 1.6
    weights = [math.exp((u - max_u) / temperature) for u in utilities]
    chooser = rng if rng is not None else random
    chosen = chooser.choices(valid, weights=weights, k=1)[0]
    return (chosen, top_win_gap, len(valid))


def is_sane_chess_position(board: chess.Board) -> bool:
    """Validate both python-chess legality AND realistic piece counts so Stockfish never crashes."""
    if not board.is_valid():
        return False

    for color in (chess.WHITE, chess.BLACK):
        pawns = len(board.pieces(chess.PAWN, color))
        knights = len(board.pieces(chess.KNIGHT, color))
        bishops = len(board.pieces(chess.BISHOP, color))
        rooks = len(board.pieces(chess.ROOK, color))
        queens = len(board.pieces(chess.QUEEN, color))
        kings = len(board.pieces(chess.KING, color))

        total = pawns + knights + bishops + rooks + queens + kings
        if kings != 1 or pawns > 8 or total > 16:
            return False

        # Extra promoted pieces cannot exceed the number of missing pawns
        extra_promoted = (
            max(0, queens - 1)
            + max(0, rooks - 2)
            + max(0, bishops - 2)
            + max(0, knights - 2)
        )
        if extra_promoted > (8 - pawns):
            return False

    return True


def _is_recoverable_engine_error(exc: Exception) -> bool:
    """Return True if `exc` indicates a crashed/dead Stockfish process or asyncio event loop."""
    if isinstance(
        exc,
        (
            chess.engine.EngineTerminatedError,
            chess.engine.EngineError,
            BrokenPipeError,
            EOFError,
            OSError,
        ),
    ):
        return True
    msg = str(exc).lower()
    return (
        "engine event loop dead" in msg
        or "event loop" in msg
        or "terminated" in msg
        or "broken pipe" in msg
    )


class StockfishEngine:
    """Thread-safe wrapper around python-chess SimpleEngine with auto-recovery on engine crash."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        time_limit: float = DEFAULT_TIME_LIMIT,
        multipv: int = DEFAULT_MULTIPV,
        play_style: str = DEFAULT_PLAY_STYLE,
        human_mode: bool = DEFAULT_HUMAN_MODE,
        threads: Optional[int] = None,
        hash_mb: int = DEFAULT_HASH_MB,
    ) -> None:
        self.path: str = find_stockfish_path(stockfish_path)
        self.time_limit: float = time_limit
        self.multipv: int = multipv
        self.speed_profile: str = DEFAULT_SPEED_PROFILE
        self.play_style: str = normalize_play_style(play_style)
        self.human_mode: bool = bool(human_mode)
        cpu_count = os.cpu_count() or DEFAULT_THREADS
        self._threads = max(1, int(threads)) if threads is not None else min(DEFAULT_THREADS, max(1, cpu_count))
        self._hash_mb = max(16, int(hash_mb))
        self._lock = threading.Lock()
        self._config_lock = threading.Lock()
        self._engine: Optional[chess.engine.SimpleEngine] = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._engine is not None

    def configure(self, options: Dict[str, object]) -> None:
        """Thread-safely apply UCI engine options (auto-recovering if the engine died)."""
        if not options:
            return
        with self._lock:
            for attempt in range(2):
                try:
                    if self._engine is None:
                        self._start_unlocked()
                    assert self._engine is not None
                    valid_opts = {k: v for k, v in options.items() if k in self._engine.options}
                    if valid_opts:
                        self._engine.configure(valid_opts)
                    return
                except Exception as exc:
                    if attempt == 0 and _is_recoverable_engine_error(exc):
                        self._restart_engine_unlocked()
                        continue
                    raise

    def restart(self) -> None:
        """Thread-safely close and restart the underlying Stockfish UCI process."""
        with self._lock:
            self._restart_engine_unlocked()

    def set_time_limit(self, time_limit: float) -> float:
        """Thread-safely update the default Stockfish analysis time limit."""
        clamped = max(0.05, float(time_limit))
        with self._lock:
            self.time_limit = clamped
        return clamped

    def set_speed_profile(self, profile: str) -> float:
        """Apply a named Blitz speed profile ('fast', 'balanced', 'deep') and return its time limit."""
        norm = normalize_speed_profile(profile)
        limit = speed_profile_time(norm)
        with self._lock:
            self.speed_profile = norm
            self.time_limit = max(0.05, float(limit))
            return self.time_limit

    def set_play_style(self, style: str) -> str:
        """Thread-safely update play style ('normal' or 'aggressive')."""
        norm = normalize_play_style(style)
        with self._lock:
            self.play_style = norm
        return norm

    def set_human_mode(self, enabled: bool) -> bool:
        """Thread-safely toggle Human Mode without blocking behind an active Stockfish search."""
        flag = bool(enabled)
        with self._config_lock:
            self.human_mode = flag
        return flag

    def start(self) -> None:
        """Start the underlying Stockfish UCI process if not already running."""
        with self._lock:
            if self._engine is not None:
                return
            self._start_unlocked()

    def close(self) -> None:
        """Cleanly terminate the Stockfish UCI process."""
        with self._lock:
            self._close_unlocked()

    def _close_unlocked(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            finally:
                self._engine = None

    def _restart_engine_unlocked(self) -> None:
        """Silently tear down a dead/stale engine instance and launch a fresh Stockfish process."""
        self._close_unlocked()
        self._start_unlocked()

    def analyze(
        self,
        board: chess.Board,
        time_limit: Optional[float] = None,
        multipv: Optional[int] = None,
        play_style: Optional[str] = None,
        locked_gambit_id: Optional[str] = None,
        human_mode: Optional[bool] = None,
    ) -> List[MoveSuggestion]:
        """Return ranked move suggestions with locked-gambit book priority and crash recovery."""
        last_move_to = board.peek().to_square if board.move_stack else None
        position = board.copy(stack=False)

        # Strict guard: never send invalid or impossible-piece-count positions to Stockfish
        if not is_sane_chess_position(position):
            return []
        if position.is_game_over():
            return []

        legal_count = position.legal_moves.count()
        if legal_count == 0:
            return []

        # Hybrid Locked Gambit Flow: instant book reply without waiting for Stockfish
        if locked_gambit_id:
            book_hit = gambit_book_suggestion(locked_gambit_id, position)
            if book_hit is not None:
                return [book_hit]

        with self._lock:
            if locked_gambit_id:
                # Opponent left the locked gambit book -> keep attacking spirit via Aggressive Engine
                active_style = "aggressive"
            else:
                active_style = normalize_play_style(play_style if play_style is not None else self.play_style)
            if human_mode is not None:
                eff_human_mode = bool(human_mode)
            else:
                with self._config_lock:
                    eff_human_mode = self.human_mode
            eff_time = time_limit if time_limit is not None else self.time_limit
            display_count = min(multipv or self.multipv, legal_count)
            is_fast = (self.speed_profile == "fast" and time_limit is None) or (eff_time <= 0.18)
            if eff_human_mode:
                search_multipv = min(HUMAN_MODE_MULTIPV, legal_count)
            elif active_style == "aggressive":
                agg_multipv = AGGRESSIVE_FAST_MULTIPV if is_fast else AGGRESSIVE_MULTIPV
                search_multipv = min(agg_multipv, legal_count)
            else:
                search_multipv = display_count

            for attempt in range(2):
                try:
                    if self._engine is None:
                        self._start_unlocked()
                    return self._analyze_unlocked(
                        position=position,
                        active_style=active_style,
                        eff_time=eff_time,
                        display_count=display_count,
                        search_multipv=search_multipv,
                        allow_legacy_gambit=(locked_gambit_id is None),
                        human_mode=eff_human_mode,
                        last_move_to=last_move_to,
                    )
                except Exception as exc:
                    if attempt == 0 and _is_recoverable_engine_error(exc):
                        print(
                            f"[Engine] Stockfish interrupted ({exc}) — restarting automatically...",
                            flush=True,
                        )
                        self._restart_engine_unlocked()
                        continue
                    raise
            return []

    def _analyze_unlocked(
        self,
        position: chess.Board,
        active_style: str,
        eff_time: float,
        display_count: int,
        search_multipv: int,
        allow_legacy_gambit: bool = True,
        human_mode: bool = False,
        last_move_to: Optional[int] = None,
    ) -> List[MoveSuggestion]:
        assert self._engine is not None

        limit = chess.engine.Limit(time=eff_time)
        raw_infos = self._engine.analyse(position, limit, multipv=search_multipv)

        candidates = self._parse_candidates(position, raw_infos)
        if not candidates:
            return []

        # 1. Forced Mate (M1..M5 in favor of side to move) -> single purple/gold arrow in ALL modes
        mate_candidates = [
            c for c in candidates
            if c.pov_mate is not None and 1 <= c.pov_mate <= 5
        ]
        if mate_candidates:
            mate_candidates.sort(key=lambda c: c.pov_mate or 999)
            best_mate = mate_candidates[0]
            top_win_gap: Optional[float] = None
            close_count = 1
            if human_mode:
                valid, top_win_gap = filter_human_candidates(candidates)
                close_count = len(valid)
            return [
                self._to_suggestion(
                    best_mate,
                    rank=1,
                    kind="mate",
                    tag=f"M{best_mate.pov_mate}",
                    top_win_gap=top_win_gap,
                    close_candidate_count=close_count,
                )
            ]

        # 1b. Human Mode: MultiPV=4 natural move selection within <= 9% Win% loss
        if human_mode:
            chosen, top_win_gap, close_count = select_human_candidate(
                position,
                candidates,
                last_move_to=last_move_to,
            )
            return [
                self._to_suggestion(
                    chosen,
                    rank=1,
                    kind="normal",
                    top_win_gap=top_win_gap,
                    close_candidate_count=close_count,
                )
            ]

        # 2. Aggressive Mode: Brilliant sacrifice (within 50 cp of best, non-losing)
        if active_style == "aggressive":
            brilliant = self._select_brilliant(position, candidates)
            if brilliant is not None:
                others = [c for c in candidates if c.uci != brilliant.uci][: max(0, display_count - 1)]
                result = [self._to_suggestion(brilliant, rank=1, kind="brilliant", tag="!!")]
                for idx, cand in enumerate(others, start=2):
                    result.append(self._to_suggestion(cand, rank=idx, kind="normal"))
                return result

            # 3. Aggressive Mode: Gambit book move (when it does not allow immediate forced mate)
            gambit_entry = lookup_gambit(position) if allow_legacy_gambit else None
            if gambit_entry is not None:
                gambit_move = chess.Move.from_uci(gambit_entry.uci)
                if not _allows_mate_in_one(position, gambit_move):
                    gambit_cand = next((c for c in candidates if c.uci == gambit_entry.uci), None)
                    safe_gambit = True
                    if gambit_cand is not None:
                        if gambit_cand.pov_mate is not None and gambit_cand.pov_mate < 0 and abs(gambit_cand.pov_mate) <= 3:
                            safe_gambit = False
                    else:
                        probe_info = self._engine.analyse(
                            position,
                            chess.engine.Limit(time=0.04),
                            root_moves=[gambit_move],
                        )
                        probe_list = self._parse_candidates(position, probe_info)
                        if probe_list:
                            gambit_cand = probe_list[0]
                            if gambit_cand.pov_mate is not None and gambit_cand.pov_mate < 0 and abs(gambit_cand.pov_mate) <= 3:
                                safe_gambit = False

                    if safe_gambit:
                        if gambit_cand is None:
                            gambit_cand = _RawCandidate(
                                move=gambit_move,
                                uci=gambit_move.uci(),
                                san=position.san(gambit_move),
                                white_cp=None,
                                white_mate=None,
                                pov_cp=None,
                                pov_mate=None,
                            )
                        others = [c for c in candidates if c.uci != gambit_cand.uci][: max(0, display_count - 1)]
                        result = [
                            self._to_suggestion(gambit_cand, rank=1, kind="gambit", tag=gambit_entry.name)
                        ]
                        for idx, cand in enumerate(others, start=2):
                            result.append(self._to_suggestion(cand, rank=idx, kind="normal"))
                        return result

        # 4. Normal ranked suggestions (Green / Yellow / Red)
        return [
            self._to_suggestion(cand, rank=idx, kind="normal")
            for idx, cand in enumerate(candidates[:display_count], start=1)
        ]

    @staticmethod
    def _parse_candidates(position: chess.Board, raw_infos) -> List[_RawCandidate]:
        infos = [raw_infos] if isinstance(raw_infos, dict) else list(raw_infos)
        infos.sort(key=lambda info: info.get("multipv", 999))

        candidates: List[_RawCandidate] = []
        seen_ucis: set[str] = set()
        for info in infos:
            pv = info.get("pv")
            if not pv:
                continue
            move: chess.Move = pv[0]
            uci = move.uci()
            if uci in seen_ucis or move not in position.legal_moves:
                continue
            seen_ucis.add(uci)

            white_cp: Optional[int] = None
            white_mate: Optional[int] = None
            pov_cp: Optional[int] = None
            pov_mate: Optional[int] = None

            score = info.get("score")
            if score is not None:
                ws = score.white()
                if ws.is_mate():
                    white_mate = ws.mate()
                else:
                    white_cp = ws.score()

                ps = score.pov(position.turn)
                if ps.is_mate():
                    pov_mate = ps.mate()
                else:
                    pov_cp = ps.score()

            candidates.append(
                _RawCandidate(
                    move=move,
                    uci=uci,
                    san=position.san(move),
                    white_cp=white_cp,
                    white_mate=white_mate,
                    pov_cp=pov_cp,
                    pov_mate=pov_mate,
                )
            )
        return candidates

    @staticmethod
    def _select_brilliant(position: chess.Board, candidates: List[_RawCandidate]) -> Optional[_RawCandidate]:
        """Select a brilliant sacrifice/assault candidate within 50 cp of best when not losing."""
        if not candidates:
            return None

        top = candidates[0]
        if top.pov_mate is not None and top.pov_mate < 0:
            return None
        if top.pov_mate is None and (top.pov_cp is None or top.pov_cp < -150):
            return None

        best_val = 10_000 if (top.pov_mate is not None and top.pov_mate > 0) else (top.pov_cp or 0)

        best_choice: Optional[Tuple[int, _RawCandidate]] = None
        for cand in candidates:
            if cand.pov_mate is not None and cand.pov_mate < 0:
                continue

            if cand.pov_mate is not None and cand.pov_mate > 0:
                cp_gap = 0
            else:
                if cand.pov_cp is None or cand.pov_cp < -150:
                    continue
                if top.pov_mate is not None and top.pov_mate > 0:
                    continue
                cp_gap = best_val - cand.pov_cp

            if cp_gap > 50:
                continue

            tactic_score = evaluate_brilliant_tactic(position, cand.move)
            if tactic_score <= 0:
                continue

            rank_score = tactic_score * 10 - cp_gap
            if best_choice is None or rank_score > best_choice[0]:
                best_choice = (rank_score, cand)

        return best_choice[1] if best_choice is not None else None

    @staticmethod
    def _to_suggestion(
        cand: _RawCandidate,
        rank: int,
        kind: str = "normal",
        tag: str = "",
        top_win_gap: Optional[float] = None,
        close_candidate_count: int = 1,
    ) -> MoveSuggestion:
        return MoveSuggestion(
            rank=rank,
            move=cand.move,
            uci=cand.uci,
            san=cand.san,
            from_square=chess.square_name(cand.move.from_square),
            to_square=chess.square_name(cand.move.to_square),
            score_cp=cand.white_cp,
            mate=cand.white_mate,
            kind=kind,
            tag=tag,
            top_win_gap=top_win_gap,
            close_candidate_count=close_candidate_count,
        )

    def _start_unlocked(self) -> None:
        engine = chess.engine.SimpleEngine.popen_uci(self.path, **_engine_popen_kwargs())
        config: dict[str, int] = {}
        if "Threads" in engine.options:
            config["Threads"] = self._threads
        if "Hash" in engine.options:
            config["Hash"] = self._hash_mb
        if config:
            engine.configure(config)
        self._engine = engine

    def __enter__(self) -> "StockfishEngine":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
