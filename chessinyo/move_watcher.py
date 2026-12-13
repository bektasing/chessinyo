"""Visual-FEN-primary move watcher with smart board visibility, multi-theme support, and cold-start fallback."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import chess
import cv2
import numpy as np

from .board_detector import BoardDetector, BoardRegion, _open_mss, is_valid_chessboard_frame
from .engine import is_sane_chess_position
from .overlay import ArrowSpec
from .piece_recognizer import BoardReadResult, PieceRecognizer


DEFAULT_POLL_INTERVAL: float = 0.09   # ~90 ms per poll
DEFAULT_INSET_RATIO: float = 0.14     # Crop 14% outer margin per square (cold-start frame diff)
DEFAULT_PATCH_SIZE: int = 24
DEFAULT_DEBOUNCE_FRAMES: int = 3      # 3 consecutive static identical reads (~180-250 ms)
DEFAULT_MIN_STABLE_SEC: float = 0.18  # Minimum static dwell time before accepting a board change
DEFAULT_RESYNC_HOLD_SEC: float = 1.6  # >1.5s continuous static dwell required for non-legal FEN resync
DEFAULT_MOTION_EPS: float = 4.0       # Max per-square pixel delta allowed for a static (non-dragging) frame
DEFAULT_BOARD_LOST_FRAMES: int = 2    # 2 consecutive non-board frames -> hide arrows immediately


@dataclass(frozen=True)
class WatcherEvent:
    """Structured event emitted by MoveWatcher to AppController."""

    kind: str  # "moves" | "new_game" | "resync_fen" | "board_lost" | "board_found"
    moves: Tuple[chess.Move, ...] = ()
    board: Optional[chess.Board] = None
    perspective: Optional[str] = None
    force_analyze: bool = False


def _build_patch_weights(patch_size: int = DEFAULT_PATCH_SIZE) -> np.ndarray:
    """Spatial weight map suppressing Chess.com badges and Chess.com/Lichess corner coordinates."""
    w = np.ones((patch_size, patch_size), dtype=np.float32)

    # Top-right: Chess.com eval badges & Lichess right-edge rank digits (1-8)
    tr_y = max(1, int(round(patch_size * 0.36)))
    tr_x = max(0, int(round(patch_size * 0.64)))
    w[:tr_y, tr_x:] = 0.08

    # Remaining corners: Chess.com (top-left, bottom-right) & Lichess (bottom-left a-h)
    c_sz = max(1, int(round(patch_size * 0.22)))
    w[:c_sz, :c_sz] = 0.45
    w[-c_sz:, -c_sz:] = 0.45
    w[-c_sz:, :c_sz] = 0.45
    return w


_DEFAULT_PATCH_WEIGHTS = _build_patch_weights(DEFAULT_PATCH_SIZE)


def _grid_to_square(row: int, col: int, perspective: str) -> int:
    if perspective == "w":
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def extract_square_patches(
    bgr: np.ndarray,
    perspective: str = "w",
    inset: float = DEFAULT_INSET_RATIO,
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> np.ndarray:
    """Slice an 8x8 board image into margin-cropped (64, patch_size, patch_size, 3) float32 patches."""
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
    """Extract piece-, badge-, and coordinate-avoiding corner LAB colors for each of the 64 squares."""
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
                lab[yb0:yb1, xa0:xa1],
                lab[yb0:yb1, xb0:xb1],
                lab[ya0:ya1, xb0:xb1],
            )
            meds = [np.median(p.reshape(-1, 3), axis=0) for p in corners if p.size > 0]
            if len(meds) >= 2:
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


def compute_border_anomalies(borders: np.ndarray) -> np.ndarray:
    """Return LAB distance of each square's border color from its checkerboard parity median."""
    parity = np.array([(chess.square_file(sq) + chess.square_rank(sq)) % 2 for sq in range(64)])
    anom = np.zeros(64, dtype=np.float32)
    for p_val in (0, 1):
        mask = parity == p_val
        med = np.median(borders[mask], axis=0)
        anom[mask] = np.linalg.norm(borders[mask] - med, axis=1)
    return anom


def compute_highlight_gain(
    curr_borders: np.ndarray,
    ref_borders: np.ndarray,
) -> np.ndarray:
    """Detect squares that gained a theme-independent last-move highlight in `curr_borders`."""
    curr_anom = compute_border_anomalies(curr_borders)
    ref_anom = compute_border_anomalies(ref_borders)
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
    """Build a per-square boolean mask (64, patch_size, patch_size) excluding overlay arrow pixels."""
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
            if float(np.mean(sq_valid)) >= 0.25:
                valid[sq] = sq_valid

    return valid


def _weights_for_patches(patch_size: int) -> np.ndarray:
    if patch_size == DEFAULT_PATCH_SIZE:
        return _DEFAULT_PATCH_WEIGHTS
    return _build_patch_weights(patch_size)


def compute_square_textures(
    patches: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return weighted per-square spatial std (piece texture energy) across all 64 squares."""
    ps = patches.shape[1]
    base_w = _weights_for_patches(ps)

    if valid_mask is None:
        w = base_w[None, :, :, None]
        w_sum = float(np.sum(base_w))
        mean = np.sum(patches * w, axis=(1, 2), keepdims=True) / w_sum
        var = np.sum(((patches - mean) ** 2) * w, axis=(1, 2)) / w_sum
        return np.mean(np.sqrt(np.maximum(var, 0.0)), axis=1).astype(np.float32)

    textures = np.zeros(64, dtype=np.float32)
    for sq in range(64):
        w_sq = base_w * valid_mask[sq].astype(np.float32)
        w_sum = float(np.sum(w_sq))
        if w_sum <= 1e-6:
            continue
        p = patches[sq]
        w3 = w_sq[:, :, None]
        mean = np.sum(p * w3, axis=(0, 1), keepdims=True) / w_sum
        var = np.sum(((p - mean) ** 2) * w3, axis=(0, 1)) / w_sum
        textures[sq] = float(np.mean(np.sqrt(np.maximum(var, 0.0))))
    return textures


def compute_square_diffs(
    curr_patches: np.ndarray,
    ref_patches: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute weighted per-square (raw_diff, struct_diff) across all 64 squares."""
    ps = curr_patches.shape[1]
    base_w = _weights_for_patches(ps)

    if valid_mask is None:
        w = base_w[None, :, :, None]
        w_sum = float(np.sum(base_w))
        raw_diff = np.mean(np.sum(np.abs(curr_patches - ref_patches) * w, axis=(1, 2)) / w_sum, axis=1)

        c_mean = np.sum(curr_patches * w, axis=(1, 2), keepdims=True) / w_sum
        r_mean = np.sum(ref_patches * w, axis=(1, 2), keepdims=True) / w_sum
        struct_diff = np.mean(
            np.sum(np.abs((curr_patches - c_mean) - (ref_patches - r_mean)) * w, axis=(1, 2)) / w_sum,
            axis=1,
        )
        return raw_diff.astype(np.float32), struct_diff.astype(np.float32)

    raw_diff = np.zeros(64, dtype=np.float32)
    struct_diff = np.zeros(64, dtype=np.float32)
    for sq in range(64):
        w_sq = base_w * valid_mask[sq].astype(np.float32)
        w_sum = float(np.sum(w_sq))
        if w_sum <= 1e-6:
            continue
        w3 = w_sq[:, :, None]
        cp = curr_patches[sq]
        rp = ref_patches[sq]
        raw_diff[sq] = float(np.mean(np.sum(np.abs(cp - rp) * w3, axis=(0, 1)) / w_sum))
        cm = np.sum(cp * w3, axis=(0, 1), keepdims=True) / w_sum
        rm = np.sum(rp * w3, axis=(0, 1), keepdims=True) / w_sum
        struct_diff[sq] = float(np.mean(np.sum(np.abs((cp - cm) - (rp - rm)) * w3, axis=(0, 1)) / w_sum))
    return raw_diff, struct_diff


def move_square_roles(
    board: chess.Board,
    move: chess.Move,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    """Return (affected_squares, vacated_squares, newly_occupied_squares) for a 1-ply legal move."""
    if board.is_castling(move):
        rank = chess.square_rank(move.from_square)
        if chess.square_file(move.to_square) > chess.square_file(move.from_square):
            rook_from = chess.square(7, rank)
            rook_to = chess.square(5, rank)
        else:
            rook_from = chess.square(0, rank)
            rook_to = chess.square(3, rank)
        return (move.from_square, move.to_square, rook_from, rook_to), (move.from_square, rook_from), (move.to_square, rook_to)

    if board.is_en_passant(move):
        captured_sq = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        return (move.from_square, move.to_square, captured_sq), (move.from_square, captured_sq), (move.to_square,)

    if board.is_capture(move):
        return (move.from_square, move.to_square), (move.from_square,), ()

    return (move.from_square, move.to_square), (move.from_square,), (move.to_square,)


def move_affected_squares(board: chess.Board, move: chess.Move) -> Tuple[int, ...]:
    affected, _, _ = move_square_roles(board, move)
    return affected


def _dedup_legal_moves(board: chess.Board) -> List[chess.Move]:
    unique: Dict[Tuple[int, int], chess.Move] = {}
    for move in board.legal_moves:
        key = (move.from_square, move.to_square)
        if move.promotion is None:
            unique[key] = move
        elif move.promotion == chess.QUEEN or key not in unique:
            unique[key] = move
    return list(unique.values())


def _board_pair_roles(
    before: chess.Board,
    after: chess.Board,
) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
    affected: List[int] = []
    vacated: List[int] = []
    arrived: List[int] = []
    for sq in range(64):
        p0 = before.piece_at(sq)
        p2 = after.piece_at(sq)
        if p0 != p2:
            affected.append(sq)
            if p0 is not None and p2 is None:
                vacated.append(sq)
            elif p0 is None and p2 is not None:
                arrived.append(sq)
    return (tuple(affected), tuple(vacated), tuple(arrived))


def _compute_outside_piece_energy(
    struct_diff: np.ndarray,
    curr_textures: Optional[np.ndarray],
    ref_textures: Optional[np.ndarray],
) -> np.ndarray:
    if curr_textures is not None and ref_textures is not None:
        tex_delta = np.abs(curr_textures - ref_textures)
        return np.where(tex_delta >= 7.0, struct_diff, np.maximum(0.0, struct_diff - 26.0))
    return struct_diff


def _score_candidate_transition(
    affected: Tuple[int, ...],
    vacated: Tuple[int, ...],
    arrived: Tuple[int, ...],
    combined: np.ndarray,
    raw_diff: np.ndarray,
    struct_diff: np.ndarray,
    outside_piece_energy: np.ndarray,
    curr_textures: Optional[np.ndarray],
    ref_textures: Optional[np.ndarray],
    min_square_change: float,
    struct_noise_floor: float,
) -> Optional[float]:
    if not affected:
        return None

    aff_idx = np.array(affected, dtype=int)
    aff_comb = combined[aff_idx]
    aff_raw = raw_diff[aff_idx]
    aff_struct = struct_diff[aff_idx]

    min_comb = float(np.min(aff_comb))
    min_raw = float(np.min(aff_raw))
    min_struct = float(np.min(aff_struct))
    if min_comb < min_square_change or min_raw < 5.0 or min_struct < 4.0:
        return None

    if curr_textures is not None and ref_textures is not None:
        vacated_set = set(vacated)
        for vsq in vacated:
            r_t = float(ref_textures[vsq])
            c_t = float(curr_textures[vsq])
            if r_t >= 12.0 and not (c_t <= r_t * 0.62 and (r_t - c_t) >= 8.0):
                return None

        for asq in arrived:
            r_t = float(ref_textures[asq])
            c_t = float(curr_textures[asq])
            if not ((c_t - r_t) >= 8.0 and c_t >= 10.0):
                return None

        for osq in affected:
            if osq not in vacated_set and float(curr_textures[osq]) < 10.0:
                return None

    outside_mask = np.ones(64, dtype=bool)
    outside_mask[aff_idx] = False
    outside_energy = outside_piece_energy[outside_mask]
    max_outside = float(np.max(outside_energy))
    outside_excess = np.maximum(0.0, outside_energy - struct_noise_floor)
    total_outside_excess = float(np.sum(outside_excess))
    total_inside_struct = float(np.sum(aff_struct))

    if max_outside > max(12.0, 0.72 * min_struct):
        return None
    if total_outside_excess > 0.55 * total_inside_struct:
        return None

    mean_in = float(np.mean(aff_comb))
    sum_in = float(np.sum(aff_comb))
    return mean_in + 0.15 * sum_in - 1.5 * total_outside_excess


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
    """Cold-start fallback: match a single legal 1-ply move from 64-square diffs."""
    if board.is_game_over():
        return None

    hl = highlight_gain if highlight_gain is not None else np.zeros(64, dtype=np.float32)
    combined = 0.72 * struct_diff + 0.28 * raw_diff + 0.10 * hl
    outside_piece_energy = _compute_outside_piece_energy(struct_diff, curr_textures, ref_textures)

    scored: List[Tuple[float, chess.Move]] = []
    for move in _dedup_legal_moves(board):
        affected, vacated, arrived = move_square_roles(board, move)
        fitness = _score_candidate_transition(
            affected=affected,
            vacated=vacated,
            arrived=arrived,
            combined=combined,
            raw_diff=raw_diff,
            struct_diff=struct_diff,
            outside_piece_energy=outside_piece_energy,
            curr_textures=curr_textures,
            ref_textures=ref_textures,
            min_square_change=min_square_change,
            struct_noise_floor=struct_noise_floor,
        )
        if fitness is not None:
            scored.append((fitness, move))

    if not scored:
        return None

    scored.sort(key=lambda item: item[0], reverse=True)
    best_fitness, best_move = scored[0]
    if best_fitness < min_square_change:
        return None

    if len(scored) >= 2:
        second_fitness = scored[1][0]
        if best_fitness - second_fitness < 2.5 and best_fitness < second_fitness * 1.12:
            return None

    return best_move


def match_two_ply_from_diffs(
    board: chess.Board,
    raw_diff: np.ndarray,
    struct_diff: np.ndarray,
    highlight_gain: Optional[np.ndarray] = None,
    curr_textures: Optional[np.ndarray] = None,
    ref_textures: Optional[np.ndarray] = None,
    min_square_change: float = 6.0,
    struct_noise_floor: float = 5.0,
) -> Optional[Tuple[chess.Move, chess.Move]]:
    """Cold-start fallback: pruned 2-ply frame-diff matcher."""
    if board.is_game_over():
        return None

    hl = highlight_gain if highlight_gain is not None else np.zeros(64, dtype=np.float32)
    combined = 0.72 * struct_diff + 0.28 * raw_diff + 0.10 * hl
    outside_piece_energy = _compute_outside_piece_energy(struct_diff, curr_textures, ref_textures)

    hot_indices = np.where((combined >= max(5.0, min_square_change - 0.5)) & (raw_diff >= 4.5))[0]
    if len(hot_indices) < 2 or len(hot_indices) > 8:
        return None

    strong_piece_indices = np.where(outside_piece_energy >= 6.0)[0]
    if len(strong_piece_indices) > 8:
        return None

    hot_set = set(int(i) for i in hot_indices)

    m1_candidates: List[chess.Move] = []
    for m1 in _dedup_legal_moves(board):
        if m1.from_square not in hot_set:
            continue
        if m1.to_square not in hot_set and not board.is_capture(m1):
            continue
        m1_candidates.append(m1)

    if not m1_candidates:
        return None

    scored_pairs: List[Tuple[float, chess.Move, chess.Move]] = []
    scratch = board.copy(stack=False)

    for m1 in m1_candidates:
        scratch.push(m1)
        if not scratch.is_game_over():
            for m2 in _dedup_legal_moves(scratch):
                if m2.from_square not in hot_set:
                    continue
                if m2.to_square not in hot_set and not (m2.to_square == m1.to_square and scratch.is_capture(m2)):
                    continue

                scratch.push(m2)
                affected, vacated, arrived = _board_pair_roles(board, scratch)
                scratch.pop()

                if len(affected) < 2:
                    continue

                fitness = _score_candidate_transition(
                    affected=affected,
                    vacated=vacated,
                    arrived=arrived,
                    combined=combined,
                    raw_diff=raw_diff,
                    struct_diff=struct_diff,
                    outside_piece_energy=outside_piece_energy,
                    curr_textures=curr_textures,
                    ref_textures=ref_textures,
                    min_square_change=min_square_change,
                    struct_noise_floor=struct_noise_floor,
                )
                if fitness is not None:
                    m2_hl_bonus = 0.08 * float(hl[m2.from_square] + hl[m2.to_square])
                    scored_pairs.append((fitness + m2_hl_bonus, m1, m2))
        scratch.pop()

    if not scored_pairs:
        return None

    scored_pairs.sort(key=lambda item: item[0], reverse=True)
    best_fitness, best_m1, best_m2 = scored_pairs[0]
    if best_fitness < min_square_change:
        return None

    if len(scored_pairs) >= 2:
        second_fitness = scored_pairs[1][0]
        if best_fitness - second_fitness < 1.5 and best_fitness < second_fitness * 1.06:
            return None

    return (best_m1, best_m2)


def match_moves_from_diffs(
    board: chess.Board,
    raw_diff: np.ndarray,
    struct_diff: np.ndarray,
    highlight_gain: Optional[np.ndarray] = None,
    curr_textures: Optional[np.ndarray] = None,
    ref_textures: Optional[np.ndarray] = None,
    min_square_change: float = 6.0,
    struct_noise_floor: float = 5.0,
) -> List[chess.Move]:
    """Cold-start fallback: 1-ply then pruned 2-ply frame-diff matcher."""
    one_ply = match_move_from_diffs(
        board=board,
        raw_diff=raw_diff,
        struct_diff=struct_diff,
        highlight_gain=highlight_gain,
        curr_textures=curr_textures,
        ref_textures=ref_textures,
        min_square_change=min_square_change,
        struct_noise_floor=struct_noise_floor,
    )
    if one_ply is not None:
        return [one_ply]

    two_ply = match_two_ply_from_diffs(
        board=board,
        raw_diff=raw_diff,
        struct_diff=struct_diff,
        highlight_gain=highlight_gain,
        curr_textures=curr_textures,
        ref_textures=ref_textures,
        min_square_change=min_square_change,
        struct_noise_floor=struct_noise_floor,
    )
    if two_ply is not None:
        return [two_ply[0], two_ply[1]]

    return []


# --- Primary Visual-FEN Matching & Reconstruction Helpers ---


def find_moves_matching_board_fen(
    board: chess.Board,
    target_board_fen: str,
    target_squares: Optional[Dict[int, str]] = None,
) -> Optional[List[chess.Move]]:
    """Find a 1-ply or 2-ply legal move sequence from `board` producing `target_board_fen`."""
    if board.board_fen() == target_board_fen:
        return []
    if board.is_game_over():
        return None

    scratch = board.copy(stack=False)

    for m1 in list(board.legal_moves):
        scratch.push(m1)
        if scratch.board_fen() == target_board_fen:
            return [m1]
        scratch.pop()

    if target_squares is None:
        tmp = chess.Board()
        tmp.set_board_fen(target_board_fen)
        target_map = {sq: p.symbol() for sq, p in tmp.piece_map().items()}
    else:
        target_map = target_squares

    diff_squares = {
        sq for sq in range(64)
        if (board.piece_at(sq).symbol() if board.piece_at(sq) else None) != target_map.get(sq)
    }
    if not diff_squares or len(diff_squares) > 8:
        return None

    for m1 in list(board.legal_moves):
        if m1.from_square not in diff_squares and m1.to_square not in diff_squares:
            continue
        scratch.push(m1)
        if not scratch.is_game_over():
            for m2 in list(scratch.legal_moves):
                if (
                    m2.from_square not in diff_squares
                    and m2.to_square not in diff_squares
                    and m2.to_square != m1.to_square
                ):
                    continue
                scratch.push(m2)
                if scratch.board_fen() == target_board_fen:
                    return [m1, m2]
                scratch.pop()
        scratch.pop()

    return None


def _infer_moved_color_from_delta(
    prev_board: Optional[chess.Board],
    curr_squares: Dict[int, str],
) -> Optional[chess.Color]:
    """Infer which color moved if pieces of only one color changed position compared to `prev_board`."""
    if prev_board is None:
        return None
    prev_map = {sq: p.symbol() for sq, p in prev_board.piece_map().items()}
    if prev_map == curr_squares:
        return None

    changed_colors: set[chess.Color] = set()
    for sq in range(64):
        p_sym = prev_map.get(sq)
        c_sym = curr_squares.get(sq)
        if p_sym == c_sym:
            continue
        if p_sym is not None and c_sym is None:
            # Square vacated -> piece of this color moved away (or was captured)
            changed_colors.add(chess.WHITE if p_sym.isupper() else chess.BLACK)
        elif p_sym is None and c_sym is not None:
            # Piece arrived on empty square -> definite mover color
            changed_colors.add(chess.WHITE if c_sym.isupper() else chess.BLACK)
        elif p_sym is not None and c_sym is not None:
            # Capture replacement -> arriving piece is the mover
            changed_colors.add(chess.WHITE if c_sym.isupper() else chess.BLACK)

    if len(changed_colors) == 1:
        return next(iter(changed_colors))
    return None


def build_board_from_visual_fen(
    read_result: BoardReadResult,
    borders_lab: np.ndarray,
    perspective: str = "w",
    prev_board: Optional[chess.Board] = None,
) -> Optional[chess.Board]:
    """Construct a valid chess.Board directly from a visually read piece layout.

    Infers side-to-move conservatively from (1) single-color piece delta vs `prev_board`,
    (2) unambiguous last-move square highlights, or (3) `prev_board.turn` — avoiding
    spurious flips to `user_color` on ambiguous frames.
    """
    squares = read_result.squares

    white_kings = sum(1 for sym in squares.values() if sym == "K")
    black_kings = sum(1 for sym in squares.values() if sym == "k")
    if white_kings != 1 or black_kings != 1:
        return None

    for sq, sym in squares.items():
        if sym in ("P", "p") and chess.square_rank(sq) in (0, 7):
            return None

    anomalies = compute_border_anomalies(borders_lab)
    hl_squares = [int(sq) for sq in np.where(anomalies >= 14.0)[0]]
    hl_occupied_colors = {
        (chess.WHITE if squares[sq].isupper() else chess.BLACK)
        for sq in hl_squares
        if sq in squares
    }

    delta_mover = _infer_moved_color_from_delta(prev_board, squares)
    if delta_mover is not None:
        primary_turn = not delta_mover
    elif len(hl_occupied_colors) == 1:
        moved_color = next(iter(hl_occupied_colors))
        primary_turn = not moved_color
    elif prev_board is not None:
        primary_turn = prev_board.turn
    else:
        primary_turn = chess.WHITE if perspective == "w" else chess.BLACK

    castling_parts: List[str] = []
    if squares.get(chess.E1) == "K":
        if squares.get(chess.H1) == "R":
            castling_parts.append("K")
        if squares.get(chess.A1) == "R":
            castling_parts.append("Q")
    if squares.get(chess.E8) == "k":
        if squares.get(chess.H8) == "r":
            castling_parts.append("k")
        if squares.get(chess.A8) == "r":
            castling_parts.append("q")
    castling_str = "".join(castling_parts) or "-"

    for turn in (primary_turn, not primary_turn):
        turn_char = "w" if turn == chess.WHITE else "b"
        fen = f"{read_result.board_fen} {turn_char} {castling_str} - 0 1"
        try:
            candidate = chess.Board(fen)
        except ValueError:
            continue
        if is_sane_chess_position(candidate):
            return candidate

    return None


def _looks_upside_down(board: chess.Board) -> bool:
    """Return True if White pieces/king sit on Black's starting half and vice versa (inverted perspective)."""
    wp = [chess.square_rank(sq) for sq in board.pieces(chess.PAWN, chess.WHITE)]
    bp = [chess.square_rank(sq) for sq in board.pieces(chess.PAWN, chess.BLACK)]
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    if wk is not None and bk is not None:
        wk_r = chess.square_rank(wk)
        bk_r = chess.square_rank(bk)
        if wk_r >= 5 and bk_r <= 2:
            if not wp or not bp or (sum(wp) / len(wp) > sum(bp) / len(bp)):
                return True
    if len(wp) >= 4 and len(bp) >= 4:
        if (sum(wp) / len(wp)) - (sum(bp) / len(bp)) >= 2.0:
            return True
    return False


class MoveDetectorState:
    """Visual-FEN-primary move detector with smart 8x8 visibility guard and multi-theme caching."""

    def __init__(
        self,
        recognizer: Optional[PieceRecognizer] = None,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        min_stable_sec: float = DEFAULT_MIN_STABLE_SEC,
        resync_hold_sec: float = DEFAULT_RESYNC_HOLD_SEC,
        motion_eps: float = DEFAULT_MOTION_EPS,
        board_lost_frames: int = DEFAULT_BOARD_LOST_FRAMES,
        check_board_visibility: bool = True,
        initial_board_visible: bool = True,
        change_threshold: float = 6.5,
        stability_eps: float = 3.0,
        inset: float = DEFAULT_INSET_RATIO,
        patch_size: int = DEFAULT_PATCH_SIZE,
        self_heal_delay: float = 0.0,
        verbose: bool = True,
    ) -> None:
        self.recognizer = recognizer
        self.debounce_frames = max(1, debounce_frames)
        self.min_stable_sec = max(0.0, float(min_stable_sec))
        self.resync_hold_sec = max(self.min_stable_sec, float(resync_hold_sec))
        self.motion_eps = max(0.5, float(motion_eps))
        self.board_lost_frames = max(1, board_lost_frames)
        self.check_board_visibility = check_board_visibility
        self.change_threshold = change_threshold
        self.stability_eps = stability_eps
        self.inset = inset
        self.patch_size = patch_size
        self.self_heal_delay = max(0.0, self_heal_delay)
        self.verbose = verbose

        # Board visibility state (prevents ghost arrows)
        self._board_visible: bool = bool(initial_board_visible)
        self._missing_streak: int = 0
        self._last_theme_id: Optional[str] = None

        # Primary Visual-FEN state
        self._stable_fen: Optional[str] = None
        self._pending_fen: Optional[str] = None
        self._pending_since: Optional[float] = None
        self._visual_streak: int = 0
        self._last_unmatched_fen: Optional[str] = None
        self._last_visual_patches: Optional[np.ndarray] = None

        # Cold-start Frame-Diff fallback state
        self._ref_patches: Optional[np.ndarray] = None
        self._ref_borders: Optional[np.ndarray] = None
        self._pending_patches: Optional[np.ndarray] = None
        self._diff_streak: int = 0
        self._last_unmatched_patches: Optional[np.ndarray] = None

    @property
    def has_reference(self) -> bool:
        return self._stable_fen is not None or self._ref_patches is not None

    @property
    def is_board_visible(self) -> bool:
        return self._board_visible

    def set_board_visible(self, visible: bool) -> None:
        self._board_visible = bool(visible)
        self._missing_streak = 0

    def _clear_pending_only(self) -> None:
        self._pending_fen = None
        self._pending_since = None
        self._visual_streak = 0
        self._pending_patches = None
        self._diff_streak = 0

    def reset_reference(
        self,
        bgr: Optional[np.ndarray] = None,
        perspective: str = "w",
    ) -> None:
        """Clear pending debounce state and optionally seed a fresh reference from `bgr`."""
        self._stable_fen = None
        self._pending_fen = None
        self._pending_since = None
        self._visual_streak = 0
        self._last_unmatched_fen = None
        self._last_visual_patches = None

        self._ref_patches = None
        self._ref_borders = None
        self._pending_patches = None
        self._diff_streak = 0
        self._last_unmatched_patches = None

        if bgr is not None and bgr.size > 0:
            if self.recognizer is not None and self.recognizer.select_profile_for_board(bgr) is not None:
                res = self.recognizer.read_board_state(bgr, perspective=perspective, auto_select_theme=False)
                if res is not None:
                    self._stable_fen = res.board_fen
            self._ref_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
            self._ref_borders = extract_border_lab_colors(bgr, perspective)
            self._last_visual_patches = self._ref_patches

    def process_frame(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str = "w",
        valid_mask: Optional[np.ndarray] = None,
        now: Optional[float] = None,
    ) -> List[chess.Move]:
        """Backwards-compatible wrapper returning confirmed legal moves (0, 1, or 2 plies)."""
        event = self.process_frame_event(bgr, board, perspective=perspective, valid_mask=valid_mask, now=now)
        if event is not None and event.kind == "moves":
            return list(event.moves)
        return []

    def force_sync_frame(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str = "w",
        now: Optional[float] = None,
    ) -> Optional[WatcherEvent]:
        """Immediately read and synchronize `bgr` without waiting for a move change or New Game click.

        - Starting position -> auto-calibrates theme if needed & emits `new_game` (with detected perspective).
        - Mid-game position -> emits `moves` (1-2 ply) or `resync_fen` (with inferred turn & perspective).
        - Already synced / uncalibrated -> emits `board_found` with `force_analyze=True`.
        """
        if bgr is None or bgr.size == 0 or bgr.shape[0] < 32 or bgr.shape[1] < 32:
            return None
        if self.check_board_visibility and not is_valid_chessboard_frame(bgr):
            return None

        self._board_visible = True
        self._missing_streak = 0
        self.reset_reference()

        # Always seed cold-start reference so frame-diff fallback works immediately if uncalibrated
        self._ref_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
        self._ref_borders = extract_border_lab_colors(bgr, perspective)
        self._last_visual_patches = self._ref_patches

        if self.recognizer is not None:
            # 1. Template-independent starting-position check (works on any theme & perspective)
            start_persp = self.recognizer.detect_starting_position(bgr)
            if start_persp is not None:
                if not self.recognizer.has_matching_profile(bgr):
                    self.recognizer.calibrate_from_starting_board(bgr, perspective=start_persp, save=True)
                self._last_theme_id = self.recognizer.active_theme_id
                self._commit_visual_fen(chess.Board().board_fen())
                if self.verbose:
                    side_en = "White" if start_persp == "w" else "Black"
                    print(f"[Watcher] Instant sync -> New game ({side_en})", flush=True)
                return WatcherEvent(
                    kind="new_game",
                    board=chess.Board(),
                    perspective=start_persp,
                    force_analyze=True,
                )

            # 2. Mid-game direct Visual-FEN sync using matched theme profile
            matched_theme = self.recognizer.select_profile_for_board(bgr)
            if matched_theme is not None:
                self._last_theme_id = matched_theme
                read_res = self.recognizer.read_board_state(bgr, perspective=perspective, auto_select_theme=False)
                rebuilt = None
                if read_res is not None:
                    # Check 1-ply / 2-ply legal continuation first
                    moves = find_moves_matching_board_fen(board, read_res.board_fen, target_squares=read_res.squares)
                    if moves:
                        self._commit_visual_fen(read_res.board_fen)
                        if self.verbose:
                            chain = " -> ".join(m.uci() for m in moves)
                            print(f"[Watcher] Instant sync -> Move: {chain}", flush=True)
                        return WatcherEvent(kind="moves", moves=tuple(moves), force_analyze=True)

                    # Direct full-board FEN reconstruction (with conservative turn inference)
                    if read_res.min_confidence >= 0.50:
                        borders_lab = extract_border_lab_colors(bgr, perspective=perspective)
                        rebuilt = build_board_from_visual_fen(
                            read_res,
                            borders_lab,
                            perspective=perspective,
                            prev_board=board,
                        )

                # Only auto-flip perspective when `rebuilt` itself is valid AND clearly upside-down
                # (never flip to opponent's perspective merely because a transient frame had rebuilt is None).
                if rebuilt is not None and _looks_upside_down(rebuilt):
                    alt_persp = "b" if perspective == "w" else "w"
                    alt_res = self.recognizer.read_board_state(bgr, perspective=alt_persp, auto_select_theme=False)
                    if alt_res is not None and alt_res.min_confidence >= 0.55:
                        alt_borders = extract_border_lab_colors(bgr, perspective=alt_persp)
                        alt_rebuilt = build_board_from_visual_fen(
                            alt_res,
                            alt_borders,
                            perspective=alt_persp,
                        )
                        if alt_rebuilt is not None and not _looks_upside_down(alt_rebuilt):
                            self._commit_visual_fen(alt_res.board_fen)
                            if self.verbose:
                                print(f"[Watcher] Instant sync ({alt_persp}) -> FEN: {alt_rebuilt.fen()}", flush=True)
                            return WatcherEvent(
                                kind="resync_fen",
                                board=alt_rebuilt,
                                perspective=alt_persp,
                                force_analyze=True,
                            )

                if rebuilt is not None and read_res is not None:
                    self._commit_visual_fen(read_res.board_fen)
                    if rebuilt.board_fen() == board.board_fen() and rebuilt.turn == board.turn:
                        return WatcherEvent(
                            kind="board_found",
                            board=rebuilt,
                            perspective=perspective,
                            force_analyze=True,
                        )
                    if self.verbose:
                        print(f"[Watcher] Instant sync -> FEN: {rebuilt.fen()}", flush=True)
                    return WatcherEvent(
                        kind="resync_fen",
                        board=rebuilt,
                        perspective=perspective,
                        force_analyze=True,
                    )

        if self.verbose:
            print("[Watcher] Board visible — resuming tracking", flush=True)
        return WatcherEvent(kind="board_found", force_analyze=True)

    def process_frame_event(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str = "w",
        valid_mask: Optional[np.ndarray] = None,
        now: Optional[float] = None,
        force_sync: bool = False,
    ) -> Optional[WatcherEvent]:
        """Process a captured board frame, enforcing 8x8 visibility and immediate sync on board_found."""
        if bgr is None or bgr.size == 0 or bgr.shape[0] < 32 or bgr.shape[1] < 32:
            return self._handle_missing_board_frame()

        if self.check_board_visibility:
            if not is_valid_chessboard_frame(bgr):
                return self._handle_missing_board_frame()

            self._missing_streak = 0
            if not self._board_visible:
                # Board just appeared / returned -> read & sync immediately without waiting for a move!
                return self.force_sync_frame(bgr, board, perspective=perspective, now=now)

        if force_sync:
            return self.force_sync_frame(bgr, board, perspective=perspective, now=now)

        ts = now if now is not None else time.monotonic()

        # Multi-theme check: select cached profile matching this exact board's colors (Chess.com / Lichess)
        if self.recognizer is not None:
            matched_theme = self.recognizer.select_profile_for_board(bgr)
            if matched_theme is not None:
                if self._last_theme_id is not None and matched_theme != self._last_theme_id:
                    # User switched between Chess.com / Lichess themes -> sync immediately
                    if self.verbose:
                        print(f"[Recognizer] Switched theme profile -> {matched_theme}", flush=True)
                    return self.force_sync_frame(bgr, board, perspective=perspective, now=now)
                self._last_theme_id = matched_theme
                return self._process_visual_fen(bgr, board, perspective, ts)

        # Uncalibrated (either fresh install OR newly encountered theme like Lichess Brown)
        return self._process_cold_start_diff(bgr, board, perspective, valid_mask, ts)

    def _handle_missing_board_frame(self) -> Optional[WatcherEvent]:
        self._missing_streak += 1
        self._clear_pending_only()
        if self._board_visible and self._missing_streak >= self.board_lost_frames:
            self._board_visible = False
            self.reset_reference()
            if self.verbose:
                print("[Watcher] Board no longer visible — hiding arrows", flush=True)
            return WatcherEvent(kind="board_lost")
        return None

    # --- Primary Path: Direct Visual FEN (motion-gated 3-frame stability + legal transition validator) ---

    def _process_visual_fen(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str,
        ts: float,
    ) -> Optional[WatcherEvent]:
        assert self.recognizer is not None

        curr_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
        frame_motion = 0.0
        if self._last_visual_patches is not None:
            step_raw, _ = compute_square_diffs(curr_patches, self._last_visual_patches)
            frame_motion = float(np.max(step_raw))
        self._last_visual_patches = curr_patches

        read_res = self.recognizer.read_board_state(bgr, perspective=perspective, auto_select_theme=False)
        if read_res is None:
            self._clear_pending_only()
            return None

        curr_fen = read_res.board_fen

        # Seed stable reference without ever accepting a single-frame board jump
        if self._stable_fen is None:
            if curr_fen == board.board_fen():
                self._stable_fen = curr_fen
                self._clear_pending_only()
                return None
            self._stable_fen = board.board_fen()

        # Active drag / animation filter: while board pixels are actively moving, preserve current valid board
        if frame_motion > self.motion_eps:
            if curr_fen == self._stable_fen:
                self._clear_pending_only()
            else:
                self._pending_fen = curr_fen
                self._pending_since = ts
                self._visual_streak = 1
                self._last_unmatched_fen = None
            return None

        if curr_fen == self._stable_fen:
            self._pending_fen = None
            self._pending_since = None
            self._visual_streak = 0
            self._last_unmatched_fen = None
            return None

        if curr_fen != self._pending_fen:
            self._pending_fen = curr_fen
            self._pending_since = ts
            self._visual_streak = 1
            self._last_unmatched_fen = None
            return None

        self._visual_streak += 1
        dwell_sec = max(0.0, ts - (self._pending_since if self._pending_since is not None else ts))
        if self._visual_streak < self.debounce_frames or dwell_sec < self.min_stable_sec:
            return None

        if curr_fen == self._last_unmatched_fen:
            return None

        elapsed_ms = max(
            int(round(read_res.elapsed_ms)),
            int(round(dwell_sec * 1000.0)),
        )

        # 1. Clean new-game reset when returning to standard starting position
        start_persp = self._maybe_detect_startpos(bgr, read_res)
        if start_persp is not None:
            self._commit_visual_fen(chess.Board().board_fen())
            if board.ply() > 0 or start_persp != perspective:
                return self._emit_new_game(bgr, start_persp, refresh_templates=(start_persp != perspective))
            return None

        if curr_fen == board.board_fen():
            self._commit_visual_fen(curr_fen)
            return None

        # 2. Legal 1-ply / 2-ply transition validator (strictly derives board.turn)
        event, should_mark_unmatched = self._resolve_visual_fen(
            bgr,
            read_res,
            board,
            perspective,
            elapsed_ms=elapsed_ms,
            dwell_sec=dwell_sec,
        )
        if event is not None:
            self._commit_visual_fen(curr_fen)
            return event

        if should_mark_unmatched:
            self._last_unmatched_fen = curr_fen
        return None

    def _maybe_detect_startpos(self, bgr: np.ndarray, read_res: BoardReadResult) -> Optional[str]:
        assert self.recognizer is not None
        if len(read_res.squares) != 32:
            return None
        return self.recognizer.detect_starting_position(bgr)

    def _emit_new_game(self, bgr: np.ndarray, persp: str, refresh_templates: bool = False) -> WatcherEvent:
        assert self.recognizer is not None
        if refresh_templates or not self.recognizer.has_matching_profile(bgr):
            self.recognizer.calibrate_from_starting_board(bgr, perspective=persp, save=True)
            self._last_theme_id = self.recognizer.active_theme_id
        if self.verbose:
            side_en = "White" if persp == "w" else "Black"
            print(f"[Watcher] New game detected ({side_en})", flush=True)
        return WatcherEvent(kind="new_game", board=chess.Board(), perspective=persp)

    def _resolve_visual_fen(
        self,
        bgr: np.ndarray,
        read_res: BoardReadResult,
        board: chess.Board,
        perspective: str,
        elapsed_ms: int,
        dwell_sec: float = 0.0,
    ) -> Tuple[Optional[WatcherEvent], bool]:
        """Validate a stable visual FEN against `board`.

        Returns ``(event, mark_as_permanently_unmatched)``.
        - Legal 1-ply / 2-ply transitions are accepted immediately once debounced.
        - Non-legal / ghost-piece readings are rejected as noise unless the exact same static,
          sane, high-confidence layout persists continuously for >= `self.resync_hold_sec` (>1.5s).
        """
        moves = find_moves_matching_board_fen(board, read_res.board_fen, target_squares=read_res.squares)
        if moves:
            if self.verbose:
                chain = " -> ".join(m.uci() for m in moves)
                print(f"[Watcher] Move: {chain} ({elapsed_ms}ms)", flush=True)
            return (WatcherEvent(kind="moves", moves=tuple(moves)), False)

        # Hard chess invariant (legal-move dot / ghost piece guard):
        # Outside a verified new_game starting board, total piece count can NEVER increase.
        existing_map = board.piece_map()
        if len(read_res.squares) > len(existing_map):
            return (None, False)

        # If pieces only appeared on empty squares without any piece leaving, reject as artifact.
        added_on_empty = sum(1 for sq in read_res.squares if sq not in existing_map)
        removed_from_occ = sum(1 for sq in existing_map if sq not in read_res.squares)
        if added_on_empty > 0 and removed_from_occ == 0:
            return (None, False)

        # Reject transient non-legal / mid-drag FENs until held static continuously for >1.5s
        if dwell_sec < self.resync_hold_sec:
            return (None, False)

        if read_res.min_confidence >= 0.55:
            borders_lab = extract_border_lab_colors(bgr, perspective=perspective)
            rebuilt = build_board_from_visual_fen(
                read_res,
                borders_lab,
                perspective=perspective,
                prev_board=board,
            )
            if rebuilt is not None and rebuilt.board_fen() != board.board_fen():
                if self.verbose:
                    print(f"[Watcher] FEN Resync: {rebuilt.fen()} ({elapsed_ms}ms)", flush=True)
                return (WatcherEvent(kind="resync_fen", board=rebuilt, perspective=perspective), False)

        return (None, True)

    def _commit_visual_fen(self, fen: str) -> None:
        self._stable_fen = fen
        self._pending_fen = None
        self._pending_since = None
        self._visual_streak = 0
        self._last_unmatched_fen = None

    # --- Cold-Start Fallback Path (before current board's theme is calibrated) ---

    def _process_cold_start_diff(
        self,
        bgr: np.ndarray,
        board: chess.Board,
        perspective: str,
        valid_mask: Optional[np.ndarray],
        ts: float,
    ) -> Optional[WatcherEvent]:
        if self.recognizer is not None:
            start_persp = self.recognizer.detect_starting_position(bgr)
            if start_persp is not None:
                self.recognizer.calibrate_from_starting_board(bgr, perspective=start_persp, save=True)
                self._last_theme_id = self.recognizer.active_theme_id
                if self.verbose:
                    side_en = "White" if start_persp == "w" else "Black"
                    print(
                        f"[Recognizer] Calibrated theme '{self._last_theme_id}' ({side_en})",
                        flush=True,
                    )
                self._commit_visual_fen(chess.Board().board_fen())
                return WatcherEvent(
                    kind="new_game",
                    board=chess.Board(),
                    perspective=start_persp,
                    force_analyze=True,
                )

        curr_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
        curr_borders = extract_border_lab_colors(bgr, perspective)

        if self._ref_patches is None or self._ref_borders is None:
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            return None

        raw_diff, struct_diff = compute_square_diffs(curr_patches, self._ref_patches, valid_mask=valid_mask)
        if float(np.max(raw_diff)) < self.change_threshold and float(np.max(struct_diff)) < self.change_threshold * 0.75:
            self._pending_patches = None
            self._pending_since = None
            self._diff_streak = 0
            self._last_unmatched_patches = None
            return None

        if self._pending_patches is None:
            self._pending_patches = curr_patches
            self._pending_since = ts
            self._diff_streak = 1
            return None

        step_raw, _ = compute_square_diffs(curr_patches, self._pending_patches, valid_mask=valid_mask)
        if float(np.max(step_raw)) > self.stability_eps:
            self._pending_patches = curr_patches
            self._pending_since = ts
            self._diff_streak = 1
            self._last_unmatched_patches = None
            return None

        self._diff_streak += 1
        dwell_sec = max(0.0, ts - (self._pending_since if self._pending_since is not None else ts))
        if self._diff_streak < self.debounce_frames or dwell_sec < self.min_stable_sec:
            return None

        if self._last_unmatched_patches is not None:
            unmatched_step, _ = compute_square_diffs(curr_patches, self._last_unmatched_patches, valid_mask=valid_mask)
            if float(np.max(unmatched_step)) <= self.stability_eps:
                return None

        highlight_gain = compute_highlight_gain(curr_borders, self._ref_borders)
        curr_textures = compute_square_textures(curr_patches, valid_mask=valid_mask)
        ref_textures = compute_square_textures(self._ref_patches, valid_mask=valid_mask)

        moves = match_moves_from_diffs(
            board=board,
            raw_diff=raw_diff,
            struct_diff=struct_diff,
            highlight_gain=highlight_gain,
            curr_textures=curr_textures,
            ref_textures=ref_textures,
        )
        if moves:
            elapsed_ms = max(1, int(round((ts - (self._pending_since or ts)) * 1000.0)))
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            self._pending_patches = None
            self._pending_since = None
            self._diff_streak = 0
            self._last_unmatched_patches = None
            if self.verbose:
                chain = " -> ".join(m.uci() for m in moves)
                print(f"[Watcher] Move: {chain} ({elapsed_ms}ms)", flush=True)
            return WatcherEvent(kind="moves", moves=tuple(moves))

        self._last_unmatched_patches = curr_patches
        return None


class MoveWatcher:
    """Background thread polling `BoardDetector.capture_board()` via direct Visual FEN."""

    def __init__(
        self,
        detector: BoardDetector,
        on_event: Optional[Callable[[WatcherEvent], None]] = None,
        on_moves_detected: Optional[Callable[[List[chess.Move]], None]] = None,
        recognizer: Optional[PieceRecognizer] = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        board_lost_frames: int = DEFAULT_BOARD_LOST_FRAMES,
        get_fallback_arrows: Optional[Callable[[], Sequence[ArrowSpec]]] = None,
        verbose: bool = True,
    ) -> None:
        self.detector = detector
        self.on_event = on_event
        self.on_moves_detected = on_moves_detected
        self.recognizer = recognizer if recognizer is not None else PieceRecognizer()
        self.poll_interval = max(0.05, poll_interval)
        self._get_fallback_arrows = get_fallback_arrows

        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._region: Optional[BoardRegion] = None
        self._perspective: str = "w"
        self._board: chess.Board = chess.Board()
        self._paused: bool = False
        self._pending_reset: bool = True
        self._pending_force_sync: bool = False
        self._pending_visibility: Optional[bool] = None

        self._state = MoveDetectorState(
            recognizer=self.recognizer,
            debounce_frames=debounce_frames,
            board_lost_frames=board_lost_frames,
            check_board_visibility=True,
            initial_board_visible=False,
            verbose=verbose,
        )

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
                self._pending_reset = True
                self._pending_force_sync = True

    def set_region(
        self,
        region: Optional[BoardRegion],
        reset_reference: bool = True,
        initially_visible: Optional[bool] = None,
        force_sync: bool = True,
    ) -> None:
        with self._lock:
            self._region = region
            if reset_reference:
                self._pending_reset = True
            if force_sync and region is not None:
                self._pending_force_sync = True
            if initially_visible is not None:
                self._pending_visibility = bool(initially_visible)

    def request_force_sync(self) -> None:
        """Schedule an immediate full-board read & sync on the next watcher poll."""
        with self._lock:
            self._pending_force_sync = True

    def force_sync_frame(self, bgr: np.ndarray) -> Optional[WatcherEvent]:
        """Synchronously read `bgr` and return the resulting sync event without waiting for a move."""
        with self._lock:
            perspective = self._perspective
            board_snap = self._board.copy(stack=False)
            self._pending_reset = False
            self._pending_force_sync = False
            self._pending_visibility = None

        with self._state_lock:
            event = self._state.force_sync_frame(bgr, board_snap, perspective=perspective)

        if event is None:
            return None

        with self._lock:
            if event.kind == "moves":
                applied: List[chess.Move] = []
                for mv in event.moves:
                    if mv in self._board.legal_moves:
                        self._board.push(mv)
                        applied.append(mv)
                    else:
                        break
                if not applied:
                    return None
                return WatcherEvent(kind="moves", moves=tuple(applied), force_analyze=event.force_analyze)
            if event.kind == "new_game":
                self._board = chess.Board()
                if event.perspective in ("w", "b"):
                    self._perspective = event.perspective
                return event
            if event.kind == "resync_fen" and event.board is not None:
                self._board = event.board.copy(stack=False)
                if event.perspective in ("w", "b"):
                    self._perspective = event.perspective
                return event
            return event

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
                    need_force_sync = self._pending_force_sync
                    self._pending_force_sync = False
                    pending_vis = self._pending_visibility
                    self._pending_visibility = None

                with self._state_lock:
                    if pending_vis is not None:
                        self._state.set_board_visible(pending_vis)

                    if need_reset:
                        self._state.reset_reference()

                    if not paused and region is not None:
                        try:
                            frame = self.detector.capture_board(region, sct=sct)
                            valid_mask = None
                            if self._get_fallback_arrows is not None and not self.recognizer.has_matching_profile(frame):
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

                            event = self._state.process_frame_event(
                                bgr=frame,
                                board=board_snap,
                                perspective=perspective,
                                valid_mask=valid_mask,
                                force_sync=need_force_sync,
                            )
                            if event is not None:
                                self._dispatch_event(event)
                        except Exception:
                            pass

                elapsed = time.perf_counter() - t0
                sleep_time = max(0.01, self.poll_interval - elapsed)
                self._stop_event.wait(sleep_time)

    def _dispatch_event(self, event: WatcherEvent) -> None:
        emitted: Optional[WatcherEvent] = None
        with self._lock:
            if self._pending_reset and not event.force_analyze and event.kind not in ("board_lost", "board_found"):
                return
            if event.kind == "moves":
                applied: List[chess.Move] = []
                for mv in event.moves:
                    if mv in self._board.legal_moves:
                        self._board.push(mv)
                        applied.append(mv)
                    else:
                        break
                if applied:
                    emitted = WatcherEvent(kind="moves", moves=tuple(applied), force_analyze=event.force_analyze)
            elif event.kind == "new_game":
                self._board = chess.Board()
                if event.perspective in ("w", "b"):
                    self._perspective = event.perspective
                emitted = event
            elif event.kind == "resync_fen" and event.board is not None:
                self._board = event.board.copy(stack=False)
                if event.perspective in ("w", "b"):
                    self._perspective = event.perspective
                emitted = event
            elif event.kind in ("board_lost", "board_found"):
                emitted = event

        if emitted is None:
            return

        if self.on_event is not None:
            self.on_event(emitted)
        elif emitted.kind == "moves" and self.on_moves_detected is not None:
            self.on_moves_detected(list(emitted.moves))
