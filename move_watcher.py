"""Live background move watcher using frame-diff stability debounce and python-chess legal matching."""

from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from board_detector import BoardDetector, BoardRegion, _open_mss
from overlay import ArrowSpec


DEFAULT_POLL_INTERVAL: float = 0.14  # ~7.1 FPS (within 120-150 ms blitz target)
DEFAULT_INSET_RATIO: float = 0.14    # Crop 14% outer margin per square
DEFAULT_PATCH_SIZE: int = 24
DEFAULT_DEBOUNCE_FRAMES: int = 2     # Require 2 consecutive stable frames (~150-280 ms)


def _grid_to_square(row: int, col: int, perspective: str) -> int:
    """Convert visual 8x8 grid (row 0..7 top->bottom, col 0..7 left->right) to chess.Square."""
    if perspective == "w":
        file_idx = col
        rank_idx = 7 - row
    else:
        file_idx = 7 - col
        rank_idx = row
    return chess.square(file_idx, rank_idx)


def extract_square_patches(
    bgr: np.ndarray,
    perspective: str = "w",
    inset: float = DEFAULT_INSET_RATIO,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> np.ndarray:
    """Slice an 8x8 board image into margin-cropped (64, patch_size, patch_size, 3) float32 patches.

    Indexed by python-chess square index (0=a1 .. 63=h8).
    """
    h, w = bgr.shape[:2]
    cell_h = h / 8.0
    cell_w = w / 8.0
    patches = np.empty((64, patch_size, patch_size, 3), dtype=np.float32)

    for r in range(8):
        y0 = int(round((r + inset) * cell_h))
        y1 = max(y0 + 1, int(round((r + 1.0 - inset) * cell_h)))
        y0 = max(0, min(y0, h - 1))
        y1 = max(y0 + 1, min(y1, h))
        for c in range(8):
            x0 = int(round((c + inset) * cell_w))
            x1 = max(x0 + 1, int(round((c + 1.0 - inset) * cell_w)))
            x0 = max(0, min(x0, w - 1))
            x1 = max(x0 + 1, min(x1, w))

            crop = bgr[y0:y1, x0:x1]
            resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
            sq = _grid_to_square(r, c, perspective)
            patches[sq] = resized.astype(np.float32)

    return patches


def extract_border_lab_colors(bgr: np.ndarray, perspective: str = "w") -> np.ndarray:
    """Extract piece-avoiding corner LAB colors for each of the 64 squares (for optional highlight cue)."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h, w = lab.shape[:2]
    cell_h = h / 8.0
    cell_w = w / 8.0
    colors = np.zeros((64, 3), dtype=np.float32)

    for r in range(8):
        cy0 = r * cell_h
        ya0 = max(0, int(round(cy0 + 0.08 * cell_h)))
        ya1 = min(h, max(ya0 + 1, int(round(cy0 + 0.22 * cell_h))))
        yb0 = max(0, int(round(cy0 + 0.78 * cell_h)))
        yb1 = min(h, max(yb0 + 1, int(round(cy0 + 0.92 * cell_h))))

        for c in range(8):
            cx0 = c * cell_w
            xa0 = max(0, int(round(cx0 + 0.08 * cell_w)))
            xa1 = min(w, max(xa0 + 1, int(round(cx0 + 0.22 * cell_w))))
            xb0 = max(0, int(round(cx0 + 0.78 * cell_w)))
            xb1 = min(w, max(xb0 + 1, int(round(cx0 + 0.92 * cell_w))))

            corners = (
                lab[ya0:ya1, xa0:xa1],
                lab[ya0:ya1, xb0:xb1],
                lab[yb0:yb1, xa0:xa1],
                lab[yb0:yb1, xb0:xb1],
            )
            meds = [np.median(p.reshape(-1, 3), axis=0) for p in corners if p.size > 0]
            if len(meds) >= 2:
                # Average the two closest corners to avoid coordinate labels or piece overlap
                best_pair = (meds[0], meds[1])
                best_d = float("inf")
                for i in range(len(meds)):
                    for j in range(i + 1, len(meds)):
                        d = float(np.linalg.norm(meds[i] - meds[j]))
                        if d < best_d:
                            best_d = d
                            best_pair = (meds[i], meds[j])
                col_lab = 0.5 * (best_pair[0] + best_pair[1])
            elif meds:
                col_lab = meds[0]
            else:
                col_lab = np.zeros(3, dtype=np.float32)

            sq = _grid_to_square(r, c, perspective)
            colors[sq] = col_lab

    return colors


def compute_highlight_gain(
    curr_borders: np.ndarray,
    ref_borders: np.ndarray,
) -> np.ndarray:
    """Detect squares that gained a theme-independent last-move highlight in `curr_borders`.

    Compares each square's corner LAB color against the median color of its checkerboard parity
    (light vs dark squares), so yellow, orange, green, or blue highlights all register cleanly,
    while boards without highlights simply return ~0 for all 64 squares.
    """
    parity = np.array([(chess.square_file(sq) + chess.square_rank(sq)) % 2 for sq in range(64)])

    def _anomaly(borders: np.ndarray) -> np.ndarray:
        anom = np.zeros(64, dtype=np.float32)
        for p_val in (0, 1):
            mask = parity == p_val
            med = np.median(borders[mask], axis=0)
            anom[mask] = np.linalg.norm(borders[mask] - med, axis=1)
        return anom

    curr_anom = _anomaly(curr_borders)
    ref_anom = _anomaly(ref_borders)
    # Positive gain where a square became distinctly highlighted relative to board theme
    gain = np.maximum(0.0, curr_anom - np.maximum(12.0, ref_anom))
    return np.minimum(gain, 40.0)


def build_arrow_valid_mask(
    board_shape: Tuple[int, int],
    region: BoardRegion,
    arrows: Sequence[ArrowSpec],
    perspective: str = "w",
    inset: float = DEFAULT_INSET_RATIO,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> Optional[np.ndarray]:
    """Build a per-square boolean mask (64, patch_size, patch_size) excluding overlay arrow pixels.

    Used ONLY as a safe fallback when OS capture exclusion (NSWindowSharingNone) is unavailable.
    """
    if not arrows or region.width <= 0 or region.height <= 0:
        return None

    h, w = board_shape
    arrow_mask = np.zeros((h, w), dtype=np.uint8)
    sx_ratio = w / float(region.width)
    sy_ratio = h / float(region.height)

    for arrow in arrows:
        p1 = (int(round((arrow.start_x - region.x) * sx_ratio)), int(round((arrow.start_y - region.y) * sy_ratio)))
        p2 = (int(round((arrow.end_x - region.x) * sx_ratio)), int(round((arrow.end_y - region.y) * sy_ratio)))
        thickness = max(6, int(round(arrow.square_size * 0.28 * max(sx_ratio, sy_ratio))))
        cv2.line(arrow_mask, p1, p2, 255, thickness=thickness, lineType=cv2.LINE_AA)
        head_r = max(8, int(round(arrow.square_size * 0.26 * max(sx_ratio, sy_ratio))))
        cv2.circle(arrow_mask, p2, head_r, 255, -1)

    cell_h = h / 8.0
    cell_w = w / 8.0
    valid = np.ones((64, patch_size, patch_size), dtype=bool)

    for r in range(8):
        y0 = max(0, int(round((r + inset) * cell_h)))
        y1 = min(h, max(y0 + 1, int(round((r + 1.0 - inset) * cell_h))))
        for c in range(8):
            x0 = max(0, int(round((c + inset) * cell_w)))
            x1 = min(w, max(x0 + 1, int(round((c + 1.0 - inset) * cell_w))))
            crop = arrow_mask[y0:y1, x0:x1]
            resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)
            sq = _grid_to_square(r, c, perspective)
            sq_valid = resized == 0
            # Keep full patch if arrow completely covers >75% of a square so we never divide by 0
            if float(np.mean(sq_valid)) >= 0.25:
                valid[sq] = sq_valid

    return valid


def compute_square_textures(
    patches: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return per-square spatial std (texture/piece energy) across all 64 squares.

    Empty squares (even on wood-grain themes) have low spatial std compared to squares
    containing a chess piece. This lets us verify that `from_square` truly became empty
    (filtering out click highlights, hover rings, and legal-move preview dots).
    """
    if valid_mask is None:
        return np.mean(np.std(patches, axis=(1, 2)), axis=1).astype(np.float32)

    textures = np.zeros(64, dtype=np.float32)
    for sq in range(64):
        pix = patches[sq][valid_mask[sq]]
        if pix.size > 0:
            textures[sq] = float(np.mean(np.std(pix, axis=0)))
    return textures


def compute_square_diffs(
    curr_patches: np.ndarray,
    ref_patches: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-square (raw_diff, struct_diff) across all 64 squares.

    `struct_diff` subtracts each patch's mean BGR color before differencing, which suppresses
    flat highlight color changes (e.g. previous move highlight disappearing on Chess.com)
    while strongly preserving piece arrivals, departures, and captures.
    """
    if valid_mask is None:
        raw_diff = np.mean(np.abs(curr_patches - ref_patches), axis=(1, 2, 3))

        curr_centered = curr_patches - np.mean(curr_patches, axis=(1, 2), keepdims=True)
        ref_centered = ref_patches - np.mean(ref_patches, axis=(1, 2), keepdims=True)
        struct_diff = np.mean(np.abs(curr_centered - ref_centered), axis=(1, 2, 3))
        return raw_diff.astype(np.float32), struct_diff.astype(np.float32)

    raw_diff = np.zeros(64, dtype=np.float32)
    struct_diff = np.zeros(64, dtype=np.float32)
    for sq in range(64):
        m = valid_mask[sq]
        c_pix = curr_patches[sq][m]
        r_pix = ref_patches[sq][m]
        raw_diff[sq] = float(np.mean(np.abs(c_pix - r_pix)))
        c_cent = c_pix - np.mean(c_pix, axis=0, keepdims=True)
        r_cent = r_pix - np.mean(r_pix, axis=0, keepdims=True)
        struct_diff[sq] = float(np.mean(np.abs(c_cent - r_cent)))
    return raw_diff, struct_diff


def move_square_roles(
    board: chess.Board,
    move: chess.Move,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Return (affected_squares, vacated_squares, newly_occupied_squares) for a legal move."""
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from = chess.square(7, rank)
            rook_to = chess.square(5, rank)
        else:
            rook_from = chess.square(0, rank)
            rook_to = chess.square(3, rank)
        affected = (move.from_square, move.to_square, rook_from, rook_to)
        vacated = (move.from_square, rook_from)
        arrived = (move.to_square, rook_to)
        return affected, vacated, arrived

    if board.is_en_passant(move):
        captured_sq = chess.square(
            chess.square_file(move.to_square),
            chess.square_rank(move.from_square),
        )
        return (move.from_square, move.to_square, captured_sq), (move.from_square, captured_sq), (move.to_square,)

    if board.is_capture(move):
        return (move.from_square, move.to_square), (move.from_square,), ()

    return (move.from_square, move.to_square), (move.from_square,), (move.to_square,)


def move_affected_squares(board: chess.Board, move: chess.Move) -> Tuple[int, ...]:
    """Return the exact chess squares whose piece occupancy changes for a legal move."""
    affected, _, _ = move_square_roles(board, move)
    return affected


def match_move_from_diffs(
    board: chess.Board,
    raw_diff: np.ndarray,
    struct_diff: np.ndarray,
    highlight_gain: Optional[np.ndarray] = None,
    curr_textures: Optional[np.ndarray] = None,
    ref_textures: Optional[np.ndarray] = None,
    min_square_change: float = 6.0,
    struct_noise_floor: float = 5.0,
) -> Optional[chess.Move]:
    """Match observed 64-square diffs against `board.legal_moves`.

    Handles normal moves, captures, kingside/queenside castling (4 squares),
    en passant (3 squares), and defaults pawn promotions to Queen.
    Verifies occupancy transitions (`from_square` vacated, quiet `to_square` occupied)
    so click-to-move highlights, legal-move dots, and previous-move de-highlights never misfire.
    """
    if board.is_game_over():
        return None

    hl = highlight_gain if highlight_gain is not None else np.zeros(64, dtype=np.float32)
    combined = 0.72 * struct_diff + 0.28 * raw_diff + 0.10 * hl

    # Per-square occupancy delta (near 0 when only a flat background highlight is added/removed!)
    if curr_textures is not None and ref_textures is not None:
        tex_delta = np.abs(curr_textures - ref_textures)
        # An outside square only counts as a genuine unexplained piece change if BOTH structure AND
        # either occupancy changed OR (capture-like) structure change is massive without being a
        # simple tint shift behind an unmoved piece.
        outside_piece_energy = np.where(
            tex_delta >= 7.0,
            struct_diff,
            np.maximum(0.0, struct_diff - 26.0),
        )
    else:
        outside_piece_energy = struct_diff

    # Deduplicate promotions by (from_square, to_square), choosing Queen by default
    candidate_moves: Dict[Tuple[int, int], chess.Move] = {}
    for move in board.legal_moves:
        key = (move.from_square, move.to_square)
        if move.promotion is None:
            candidate_moves[key] = move
        elif move.promotion == chess.QUEEN or key not in candidate_moves:
            candidate_moves[key] = move

    scored: List[Tuple[float, chess.Move]] = []

    for move in candidate_moves.values():
        affected, vacated, arrived = move_square_roles(board, move)
        aff_idx = np.array(affected, dtype=int)

        aff_comb = combined[aff_idx]
        aff_raw = raw_diff[aff_idx]
        aff_struct = struct_diff[aff_idx]

        # Every affected square must genuinely show a visual change
        min_comb = float(np.min(aff_comb))
        min_raw = float(np.min(aff_raw))
        min_struct = float(np.min(aff_struct))
        if min_comb < min_square_change or min_raw < 5.0 or min_struct < 4.0:
            continue

        # Occupancy invariants (when texture features are available)
        if curr_textures is not None and ref_textures is not None:
            occupancy_ok = True
            for vsq in vacated:
                # Vacated square MUST lose its piece (sharp texture drop)
                r_t = float(ref_textures[vsq])
                c_t = float(curr_textures[vsq])
                if r_t >= 12.0 and not (c_t <= r_t * 0.62 and (r_t - c_t) >= 8.0):
                    occupancy_ok = False
                    break
            if not occupancy_ok:
                continue

            for asq in arrived:
                # Newly occupied square MUST gain a piece (sharp texture jump)
                r_t = float(ref_textures[asq])
                c_t = float(curr_textures[asq])
                if not ((c_t - r_t) >= 8.0 and c_t >= 10.0):
                    occupancy_ok = False
                    break
            if not occupancy_ok:
                continue

        # Verify no major unexplained piece changes occurred outside this move's affected squares
        outside_mask = np.ones(64, dtype=bool)
        outside_mask[aff_idx] = False
        outside_energy = outside_piece_energy[outside_mask]
        max_outside = float(np.max(outside_energy))
        outside_excess = np.maximum(0.0, outside_energy - struct_noise_floor)
        total_outside_excess = float(np.sum(outside_excess))
        total_inside_struct = float(np.sum(aff_struct))

        if max_outside > max(12.0, 0.72 * min_struct):
            continue
        if total_outside_excess > 0.55 * total_inside_struct:
            continue

        mean_in = float(np.mean(aff_comb))
        sum_in = float(np.sum(aff_comb))
        fitness = mean_in + 0.15 * sum_in - 1.5 * total_outside_excess
        scored.append((fitness, move))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)
    best_fitness, best_move = scored[0]
    if best_fitness < min_square_change:
        return None

    # Guard against ambiguous ties
    if len(scored) >= 2:
        second_fitness = scored[1][0]
        if best_fitness - second_fitness < 2.5 and best_fitness < second_fitness * 1.12:
            return None

    return best_move


class MoveDetectorState:
    """Stateful frame-by-frame move detector with stability debounce (offline-testable)."""

    def __init__(
        self,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        change_threshold: float = 6.5,
        stability_eps: float = 3.0,
        inset: float = DEFAULT_INSET_RATIO,
        patch_size: int = DEFAULT_PATCH_SIZE,
    ) -> None:
        self.debounce_frames = max(1, debounce_frames)
        self.change_threshold = change_threshold
        self.stability_eps = stability_eps
        self.inset = inset
        self.patch_size = patch_size

        self._ref_patches: Optional[np.ndarray] = None
        self._ref_borders: Optional[np.ndarray] = None
        self._pending_patches: Optional[np.ndarray] = None
        self._stable_streak: int = 0
        self._last_unmatched_patches: Optional[np.ndarray] = None

    @property
    def has_reference(self) -> bool:
        return self._ref_patches is not None

    def reset_reference(
        self,
        bgr: Optional[np.ndarray] = None,
        perspective: str = "w",
    ) -> None:
        """Clear pending animation state and optionally seed a fresh reference frame immediately."""
        self._pending_patches = None
        self._stable_streak = 0
        self._last_unmatched_patches = None
        if bgr is not None and bgr.size > 0:
            self._ref_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
            self._ref_borders = extract_border_lab_colors(bgr, perspective)
        else:
            self._ref_patches = None
            self._ref_borders = None

    def process_frame(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str = "w",
        valid_mask: Optional[np.ndarray] = None,
    ) -> Optional[chess.Move]:
        """Process a captured board frame and return a confirmed legal chess.Move if detected."""
        if bgr.size == 0 or bgr.shape[0] < 32 or bgr.shape[1] < 32:
            return None

        curr_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
        curr_borders = extract_border_lab_colors(bgr, perspective)

        if self._ref_patches is None or self._ref_borders is None:
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            return None

        raw_diff, struct_diff = compute_square_diffs(curr_patches, self._ref_patches, valid_mask=valid_mask)
        if float(np.max(raw_diff)) < self.change_threshold and float(np.max(struct_diff)) < self.change_threshold * 0.75:
            # Matches current stable reference; clear pending state
            self._pending_patches = None
            self._stable_streak = 0
            self._last_unmatched_patches = None
            return None

        # A visual change occurred — wait for `debounce_frames` consecutive stable frames
        if self._pending_patches is None:
            self._pending_patches = curr_patches
            self._stable_streak = 1
            return None

        step_raw, _ = compute_square_diffs(curr_patches, self._pending_patches, valid_mask=valid_mask)
        if float(np.max(step_raw)) > self.stability_eps:
            # Still animating or dragging a piece
            self._pending_patches = curr_patches
            self._stable_streak = 1
            self._last_unmatched_patches = None
            return None

        self._stable_streak += 1
        if self._stable_streak < self.debounce_frames:
            return None

        # Avoid repeatedly matching the exact same unmatched frame (e.g. end-game modal or click dot)
        if self._last_unmatched_patches is not None:
            unmatched_step, _ = compute_square_diffs(curr_patches, self._last_unmatched_patches, valid_mask=valid_mask)
            if float(np.max(unmatched_step)) <= self.stability_eps:
                return None

        highlight_gain = compute_highlight_gain(curr_borders, self._ref_borders)
        curr_textures = compute_square_textures(curr_patches, valid_mask=valid_mask)
        ref_textures = compute_square_textures(self._ref_patches, valid_mask=valid_mask)
        move = match_move_from_diffs(
            board=board,
            raw_diff=raw_diff,
            struct_diff=struct_diff,
            highlight_gain=highlight_gain,
            curr_textures=curr_textures,
            ref_textures=ref_textures,
        )

        if move is not None:
            # Confirmed legal move: advance reference frame cleanly
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            self._pending_patches = None
            self._stable_streak = 0
            self._last_unmatched_patches = None
            return move

        # No legal move matched — preserve existing stable reference (safe against new game / popups)
        self._last_unmatched_patches = curr_patches
        return None


class MoveWatcher:
    """Background thread polling `BoardDetector.capture_board()` to auto-detect moves in real time."""

    def __init__(
        self,
        detector: BoardDetector,
        on_move_detected: Callable[[chess.Move], None],
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        get_fallback_arrows: Optional[Callable[[], Sequence[ArrowSpec]]] = None,
    ) -> None:
        self.detector = detector
        self.on_move_detected = on_move_detected
        self.poll_interval = max(0.05, poll_interval)
        self._get_fallback_arrows = get_fallback_arrows

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._region: Optional[BoardRegion] = None
        self._perspective: str = "w"
        self._board: chess.Board = chess.Board()
        self._paused: bool = False
        self._pending_reset: bool = True

        self._state = MoveDetectorState(debounce_frames=debounce_frames)

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="move-watcher", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            was_paused = self._paused
            self._paused = bool(paused)
            if was_paused and not self._paused:
                # Re-anchor reference cleanly when resuming live watch
                self._pending_reset = True

    def set_region(self, region: Optional[BoardRegion], reset_reference: bool = True) -> None:
        with self._lock:
            self._region = region
            if reset_reference:
                self._pending_reset = True

    def set_perspective(self, perspective: str, reset_reference: bool = True) -> None:
        with self._lock:
            self._perspective = "b" if perspective.lower().startswith("b") else "w"
            if reset_reference:
                self._pending_reset = True

    def sync_board(self, board: chess.Board, reset_reference: bool = False) -> None:
        """Synchronize watcher's board position (e.g. after New Game, manual move, or Undo)."""
        with self._lock:
            self._board = board.copy(stack=False)
            if reset_reference:
                self._pending_reset = True

    def request_reference_reset(self) -> None:
        with self._lock:
            self._pending_reset = True

    def _run_loop(self) -> None:
        with _open_mss() as sct:
            while not self._stop_event.is_set():
                t0 = time.perf_counter()

                with self._lock:
                    paused = self._paused
                    region = self._region
                    perspective = self._perspective
                    board_snap = self._board.copy(stack=False)
                    need_reset = self._pending_reset
                    self._pending_reset = False

                if need_reset:
                    self._state.reset_reference()

                if not paused and region is not None and not board_snap.is_game_over():
                    try:
                        frame = self.detector.capture_board(region, sct=sct)
                        valid_mask = None
                        if self._get_fallback_arrows is not None:
                            arrows = self._get_fallback_arrows()
                            if arrows:
                                valid_mask = build_arrow_valid_mask(
                                    board_shape=(frame.shape[0], frame.shape[1]),
                                    region=region,
                                    arrows=arrows,
                                    perspective=perspective,
                                    inset=self._state.inset,
                                    patch_size=self._state.patch_size,
                                )

                        move = self._state.process_frame(
                            bgr=frame,
                            board=board_snap,
                            perspective=perspective,
                            valid_mask=valid_mask,
                        )
                        if move is not None:
                            # Advance local board snapshot immediately so next tick won't re-detect
                            with self._lock:
                                if not self._pending_reset and move in self._board.legal_moves:
                                    self._board.push(move)
                                    emit_move = move
                                else:
                                    emit_move = None
                            if emit_move is not None:
                                self.on_move_detected(emit_move)
                    except Exception:
                        # Resilient against transient capture/display glitches
                        pass

                elapsed = time.perf_counter() - t0
                sleep_time = max(0.01, self.poll_interval - elapsed)
                self._stop_event.wait(sleep_time)
