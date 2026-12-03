"""Live background move watcher with 1-ply / 2-ply matching, badge masking, and stability debounce."""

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


def _build_patch_weights(patch_size: int = DEFAULT_PATCH_SIZE) -> np.ndarray:
    """Spatial weight map (patch_size, patch_size) suppressing Chess.com top-right eval badges.

    Chess.com renders move-quality badges (checkmark, ?, !, blunder) in the top-right corner
    of squares, and coordinate labels in the top-left / bottom-right corners. Down-weighting
    those corner pixels keeps center piece silhouettes dominant while preventing badge noise.
    """
    w = np.ones((patch_size, patch_size), dtype=np.float32)

    # Strongly down-weight top-right corner (~35% width x 35% height) for Chess.com badges
    tr_y = max(1, int(round(patch_size * 0.36)))
    tr_x = max(0, int(round(patch_size * 0.64)))
    w[:tr_y, tr_x:] = 0.08

    # Soften remaining outer corners slightly for coordinate characters ('a'-'h', '1'-'8')
    c_sz = max(1, int(round(patch_size * 0.22)))
    w[:c_sz, :c_sz] = 0.45
    w[-c_sz:, -c_sz:] = 0.45
    return w


_DEFAULT_PATCH_WEIGHTS = _build_patch_weights(DEFAULT_PATCH_SIZE)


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
    """Extract piece- and badge-avoiding corner LAB colors for each of the 64 squares."""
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

            # Sample 3 non-badge corners (TL, BL, BR) plus TR as backup; choosing the
            # 2 closest corners naturally rejects any badge or coordinate character.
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


def compute_highlight_gain(
    curr_borders: np.ndarray,
    ref_borders: np.ndarray,
) -> np.ndarray:
    """Detect squares that gained a theme-independent last-move highlight in `curr_borders`."""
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
    base_w = _weights_for_patches(ps)  # (ps, ps)

    if valid_mask is None:
        w = base_w[None, :, :, None]  # (1, ps, ps, 1)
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
    """Compute weighted per-square (raw_diff, struct_diff) across all 64 squares.

    Applies badge-suppressing spatial weights and subtracts each patch's weighted mean BGR
    before computing `struct_diff`, suppressing flat highlight changes and top-right badges.
    """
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


def _dedup_legal_moves(board: chess.Board) -> List[chess.Move]:
    """Return legal moves deduplicating pawn promotions to Queen by default."""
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
    """Compute exact net (affected, vacated, newly_occupied) squares between any two board states."""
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
    """Suppress stationary-piece background highlight removals from outside-square penalties."""
    if curr_textures is not None and ref_textures is not None:
        tex_delta = np.abs(curr_textures - ref_textures)
        return np.where(
            tex_delta >= 7.0,
            struct_diff,
            np.maximum(0.0, struct_diff - 26.0),
        )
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
    """Validate and score a candidate square-change transition (shared by 1-ply and 2-ply)."""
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

        # Any affected square that is NOT vacated (e.g. capture target) MUST still hold a piece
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
    """Match a single legal 1-ply move from 64-square diffs."""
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
    """Pruned 2-ply matcher for rapid bot replies or premoves completed within a single debounce window.

    Only explores candidate first moves and second moves intersecting high-diff squares, keeping
    runtime under a few milliseconds while accurately handling normal pairs (4 squares),
    recaptures / overlaps (3 squares), same-piece recaptures (2 vacated squares), and castling pairs.
    """
    if board.is_game_over():
        return None

    hl = highlight_gain if highlight_gain is not None else np.zeros(64, dtype=np.float32)
    combined = 0.72 * struct_diff + 0.28 * raw_diff + 0.10 * hl
    outside_piece_energy = _compute_outside_piece_energy(struct_diff, curr_textures, ref_textures)

    # Identify active squares with significant visual change; reject full-board resets (>8 changed squares)
    hot_indices = np.where((combined >= max(5.0, min_square_change - 0.5)) & (raw_diff >= 4.5))[0]
    if len(hot_indices) < 2 or len(hot_indices) > 8:
        return None

    # Also verify we have a plausible 2-ply change count (typically 3-4 squares, up to 6 with castling)
    strong_piece_indices = np.where(outside_piece_energy >= 6.0)[0]
    if len(strong_piece_indices) > 8:
        return None

    hot_set = set(int(i) for i in hot_indices)

    # Prune first-ply moves: from_square must be hot; quiet moves also need to_square hot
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

                # Reject degenerate cases; real 2-ply changes at least 2 squares (typically 3 or 4)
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
                    # Slight tie-breaker favoring m2 matching Chess.com's active last-move highlight
                    m2_hl_bonus = 0.08 * float(hl[m2.from_square] + hl[m2.to_square])
                    scored_pairs.append((fitness + m2_hl_bonus, m1, m2))
        scratch.pop()

    if not scored_pairs:
        return None

    scored_pairs.sort(key=lambda item: item[0], reverse=True)
    best_fitness, best_m1, best_m2 = scored_pairs[0]
    if best_fitness < min_square_change:
        return None

    # Disambiguation check against runner-up pair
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
    """Attempt 1-ply match first; fall back to pruned 2-ply match for rapid bot/premove replies."""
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


def _format_top_changed_squares(raw_diff: np.ndarray, struct_diff: np.ndarray, top_k: int = 4) -> str:
    """Format top-K changed squares for concise single-line terminal diagnostics."""
    score = 0.72 * struct_diff + 0.28 * raw_diff
    order = np.argsort(score)[::-1][:top_k]
    parts = [
        f"{chess.square_name(int(sq))}(s:{struct_diff[sq]:.1f},r:{raw_diff[sq]:.1f})"
        for sq in order
    ]
    return ", ".join(parts)


class MoveDetectorState:
    """Stateful frame-by-frame move detector (1-ply & 2-ply) with stability debounce."""

    def __init__(
        self,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        change_threshold: float = 6.5,
        stability_eps: float = 3.0,
        inset: float = DEFAULT_INSET_RATIO,
        patch_size: int = DEFAULT_PATCH_SIZE,
        verbose: bool = True,
    ) -> None:
        self.debounce_frames = max(1, debounce_frames)
        self.change_threshold = change_threshold
        self.stability_eps = stability_eps
        self.inset = inset
        self.patch_size = patch_size
        self.verbose = verbose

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
    ) -> List[chess.Move]:
        """Process a captured board frame and return confirmed legal move(s) (0, 1, or 2 plies)."""
        if bgr.size == 0 or bgr.shape[0] < 32 or bgr.shape[1] < 32:
            return []

        curr_patches = extract_square_patches(bgr, perspective, self.inset, self.patch_size)
        curr_borders = extract_border_lab_colors(bgr, perspective)

        if self._ref_patches is None or self._ref_borders is None:
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            return []

        raw_diff, struct_diff = compute_square_diffs(curr_patches, self._ref_patches, valid_mask=valid_mask)
        if float(np.max(raw_diff)) < self.change_threshold and float(np.max(struct_diff)) < self.change_threshold * 0.75:
            self._pending_patches = None
            self._stable_streak = 0
            self._last_unmatched_patches = None
            return []

        if self._pending_patches is None:
            self._pending_patches = curr_patches
            self._stable_streak = 1
            return []

        step_raw, _ = compute_square_diffs(curr_patches, self._pending_patches, valid_mask=valid_mask)
        if float(np.max(step_raw)) > self.stability_eps:
            self._pending_patches = curr_patches
            self._stable_streak = 1
            self._last_unmatched_patches = None
            return []

        self._stable_streak += 1
        if self._stable_streak < self.debounce_frames:
            return []

        if self._last_unmatched_patches is not None:
            unmatched_step, _ = compute_square_diffs(curr_patches, self._last_unmatched_patches, valid_mask=valid_mask)
            if float(np.max(unmatched_step)) <= self.stability_eps:
                return []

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
            self._ref_patches = curr_patches
            self._ref_borders = curr_borders
            self._pending_patches = None
            self._stable_streak = 0
            self._last_unmatched_patches = None
            if self.verbose:
                if len(moves) == 1:
                    print(f"[Watcher] 1-ply: {moves[0].uci()}", flush=True)
                else:
                    print(f"[Watcher] 2-ply: {moves[0].uci()} -> {moves[1].uci()}", flush=True)
            return moves

        # No legal move matched — preserve reference and log concise top-4 changed squares once
        self._last_unmatched_patches = curr_patches
        if self.verbose:
            top4 = _format_top_changed_squares(raw_diff, struct_diff, top_k=4)
            print(f"[Watcher] Eşleşme yok | top4: {top4}", flush=True)
        return []


class MoveWatcher:
    """Background thread polling `BoardDetector.capture_board()` to auto-detect 1-ply & 2-ply moves."""

    def __init__(
        self,
        detector: BoardDetector,
        on_moves_detected: Callable[[List[chess.Move]], None],
        poll_interval: float = DEFAULT_POLL_INTERVAL,
        debounce_frames: int = DEFAULT_DEBOUNCE_FRAMES,
        get_fallback_arrows: Optional[Callable[[], Sequence[ArrowSpec]]] = None,
        verbose: bool = True,
    ) -> None:
        self.detector = detector
        self.on_moves_detected = on_moves_detected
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

        self._state = MoveDetectorState(debounce_frames=debounce_frames, verbose=verbose)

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

                        moves = self._state.process_frame(
                            bgr=frame,
                            board=board_snap,
                            perspective=perspective,
                            valid_mask=valid_mask,
                        )
                        if moves:
                            applied: List[chess.Move] = []
                            with self._lock:
                                if not self._pending_reset:
                                    for mv in moves:
                                        if mv in self._board.legal_moves:
                                            self._board.push(mv)
                                            applied.append(mv)
                                        else:
                                            break
                            if applied:
                                self.on_moves_detected(applied)
                    except Exception:
                        pass

                elapsed = time.perf_counter() - t0
                sleep_time = max(0.01, self.poll_interval - elapsed)
                self._stop_event.wait(sleep_time)
