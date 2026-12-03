"""Stockfish UCI engine manager for Chess Analysis Overlay Assistant."""

from __future__ import annotations

import os
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import chess
import chess.engine


DEFAULT_TIME_LIMIT: float = 0.25
DEFAULT_MULTIPV: int = 3
DEFAULT_SPEED_PROFILE: str = "balanced"

# Blitz analysis speed profiles: key -> (UI label, Stockfish time limit in seconds)
SPEED_PROFILES: dict[str, tuple[str, float]] = {
    "fast": ("Hızlı", 0.15),
    "balanced": ("Dengeli", 0.25),
    "deep": ("Derin", 0.50),
}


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

COMMON_STOCKFISH_PATHS = (
    "/opt/homebrew/bin/stockfish",
    "/usr/local/bin/stockfish",
    str(Path.home() / ".local" / "bin" / "stockfish"),
    "/opt/local/bin/stockfish",
    "/usr/games/stockfish",
)


@dataclass(frozen=True)
class MoveSuggestion:
    """Single ranked move suggestion returned by Stockfish."""

    rank: int
    move: chess.Move
    uci: str
    san: str
    from_square: str
    to_square: str
    score_cp: Optional[int] = None
    mate: Optional[int] = None

    def format_score(self) -> str:
        """Human-readable score string for terminal diagnostics (not shown on overlay)."""
        if self.mate is not None:
            sign = "+" if self.mate > 0 else "-"
            return f"M{sign}{abs(self.mate)}"
        if self.score_cp is not None:
            return f"{self.score_cp / 100.0:+.2f}"
        return "—"


def find_stockfish_path(custom_path: Optional[str] = None) -> str:
    """Auto-detect the local Stockfish binary path."""
    candidates: List[str] = []

    if custom_path:
        candidates.append(custom_path)

    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(env_path)

    which_path = shutil.which("stockfish")
    if which_path:
        candidates.append(which_path)

    candidates.extend(COMMON_STOCKFISH_PATHS)

    seen: set[str] = set()
    for candidate in candidates:
        expanded = str(Path(candidate).expanduser())
        if expanded in seen:
            continue
        seen.add(expanded)
        if os.path.isfile(expanded) and os.access(expanded, os.X_OK):
            return expanded

    raise FileNotFoundError(
        "Stockfish binary bulunamadı. macOS'ta 'brew install stockfish' ile kurabilir "
        "veya STOCKFISH_PATH ortam değişkeniyle dosya yolunu belirtebilirsiniz."
    )


class StockfishEngine:
    """Thread-safe wrapper around python-chess SimpleEngine for blitz analysis."""

    def __init__(
        self,
        stockfish_path: Optional[str] = None,
        time_limit: float = DEFAULT_TIME_LIMIT,
        multipv: int = DEFAULT_MULTIPV,
        threads: Optional[int] = None,
        hash_mb: int = 64,
    ) -> None:
        self.path: str = find_stockfish_path(stockfish_path)
        self.time_limit: float = time_limit
        self.multipv: int = multipv
        self._threads = threads if threads is not None else max(1, min(4, (os.cpu_count() or 2) // 2))
        self._hash_mb = hash_mb
        self._lock = threading.Lock()
        self._engine: Optional[chess.engine.SimpleEngine] = None

    @property
    def is_running(self) -> bool:
        return self._engine is not None

    def set_time_limit(self, time_limit: float) -> float:
        """Thread-safely update the default Stockfish analysis time limit."""
        clamped = max(0.05, float(time_limit))
        with self._lock:
            self.time_limit = clamped
        return clamped

    def set_speed_profile(self, profile: str) -> float:
        """Apply a named Blitz speed profile ('fast', 'balanced', 'deep') and return its time limit."""
        return self.set_time_limit(speed_profile_time(profile))

    def start(self) -> None:
        """Start the underlying Stockfish UCI process if not already running."""
        with self._lock:
            if self._engine is not None:
                return
            engine = chess.engine.SimpleEngine.popen_uci(self.path)
            config: dict[str, int] = {}
            if "Threads" in engine.options:
                config["Threads"] = self._threads
            if "Hash" in engine.options:
                config["Hash"] = self._hash_mb
            if config:
                engine.configure(config)
            self._engine = engine

    def close(self) -> None:
        """Cleanly terminate the Stockfish UCI process."""
        with self._lock:
            if self._engine is not None:
                try:
                    self._engine.quit()
                except Exception:
                    pass
                finally:
                    self._engine = None

    def analyze(
        self,
        board: chess.Board,
        time_limit: Optional[float] = None,
        multipv: Optional[int] = None,
    ) -> List[MoveSuggestion]:
        """Return up to `multipv` best moves for the given board position.

        Safe to call from a background worker thread.
        """
        # Copy the board so concurrent UI/CLI edits cannot race with engine analysis.
        position = board.copy(stack=False)
        if position.is_game_over():
            return []

        legal_count = position.legal_moves.count()
        if legal_count == 0:
            return []

        target_multipv = min(multipv or self.multipv, legal_count)
        limit = chess.engine.Limit(time=time_limit if time_limit is not None else self.time_limit)

        with self._lock:
            if self._engine is None:
                self._start_unlocked()
            assert self._engine is not None
            raw_infos = self._engine.analyse(position, limit, multipv=target_multipv)

        infos = [raw_infos] if isinstance(raw_infos, dict) else list(raw_infos)
        infos.sort(key=lambda info: info.get("multipv", 999))

        suggestions: List[MoveSuggestion] = []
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

            score_cp: Optional[int] = None
            mate: Optional[int] = None
            pov_score = info.get("score")
            if pov_score is not None:
                white_score = pov_score.white()
                if white_score.is_mate():
                    mate = white_score.mate()
                else:
                    score_cp = white_score.score()

            suggestions.append(
                MoveSuggestion(
                    rank=len(suggestions) + 1,
                    move=move,
                    uci=uci,
                    san=position.san(move),
                    from_square=chess.square_name(move.from_square),
                    to_square=chess.square_name(move.to_square),
                    score_cp=score_cp,
                    mate=mate,
                )
            )
            if len(suggestions) >= target_multipv:
                break

        return suggestions

    def _start_unlocked(self) -> None:
        engine = chess.engine.SimpleEngine.popen_uci(self.path)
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
