"""Theme-adaptive visual chess piece recognizer (self-calibrating from starting board)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import cv2
import numpy as np


DEFAULT_TEMPLATES_PATH = Path(__file__).resolve().parent / "templates.npz"
TEMPLATE_SIZE: int = 32
SQUARE_INSET: float = 0.08

PIECE_SYMBOLS: Tuple[str, ...] = (
    "P", "N", "B", "R", "Q", "K",
    "p", "n", "b", "r", "q", "k",
)

# Visual row/col -> piece symbol in standard starting position when White is at bottom
WHITE_BOTTOM_BACK_RANK: Tuple[str, ...] = ("R", "N", "B", "Q", "K", "B", "N", "R")
BLACK_TOP_BACK_RANK: Tuple[str, ...] = ("r", "n", "b", "q", "k", "b", "n", "r")


def _build_recognition_weights(size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Spatial weight map zeroing out Chess.com top-right eval badges and softening coord corners."""
    w = np.ones((size, size), dtype=np.float32)
    # Zero out top-right corner where Chess.com renders ?!, !, ?, checkmark badges
    tr_y = int(round(size * 0.36))
    tr_x = int(round(size * 0.64))
    w[:tr_y, tr_x:] = 0.0

    # Soften top-left and bottom-right corners where rank/file coordinate letters appear
    c = int(round(size * 0.22))
    w[:c, :c] = 0.12
    w[-c:, -c:] = 0.12
    return w


def _build_bg_ring_mask(size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Mask selecting pure square-background perimeter pixels (avoiding pieces, badges, and coords)."""
    m = np.zeros((size, size), dtype=bool)
    # Left mid-strip (below rank digit, beside piece)
    m[int(size * 0.25) : int(size * 0.72), : max(2, int(size * 0.10))] = True
    # Right lower-mid strip (below top-right badge, above bottom-right file letter)
    m[int(size * 0.42) : int(size * 0.74), int(size * 0.90) :] = True
    # Top-left-center strip (right of rank digit, left of top-right badge, above piece crown)
    m[: max(2, int(size * 0.10)), int(size * 0.22) : int(size * 0.56)] = True
    return m


def _build_center_body_mask(size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Central interior box covering the solid body of every chess piece."""
    m = np.zeros((size, size), dtype=bool)
    m[int(size * 0.28) : int(size * 0.84), int(size * 0.28) : int(size * 0.72)] = True
    return m


_RECOG_WEIGHTS = _build_recognition_weights(TEMPLATE_SIZE)
_BG_RING_MASK = _build_bg_ring_mask(TEMPLATE_SIZE)
_CENTER_BODY_MASK = _build_center_body_mask(TEMPLATE_SIZE)


def _grid_to_square(row: int, col: int, perspective: str) -> int:
    if perspective == "w":
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def _squares_to_board_fen(squares: Dict[int, str]) -> str:
    """Convert {chess.Square: symbol} into standard FEN piece placement string."""
    ranks: List[str] = []
    for rank in range(7, -1, -1):
        empty_run = 0
        parts: List[str] = []
        for file_idx in range(8):
            sym = squares.get(chess.square(file_idx, rank))
            if sym is None:
                empty_run += 1
            else:
                if empty_run > 0:
                    parts.append(str(empty_run))
                    empty_run = 0
                parts.append(sym)
        if empty_run > 0:
            parts.append(str(empty_run))
        ranks.append("".join(parts))
    return "/".join(ranks)


@dataclass(frozen=True)
class BoardReadResult:
    """Result of reading all 64 squares from a board screenshot."""

    board_fen: str
    squares: Dict[int, str]
    confidences: np.ndarray  # shape (64,) indexed by chess.Square
    min_confidence: float
    mean_confidence: float
    elapsed_ms: float


class _SquareBatchFeatures:
    """Vectorized features for all 64 visual cells (row*8 + col)."""

    __slots__ = (
        "grad_vecs",
        "sil_vecs",
        "grad_energy",
        "fg_coverage",
        "center_luma",
        "fg_luma",
    )

    def __init__(
        self,
        grad_vecs: np.ndarray,
        sil_vecs: np.ndarray,
        grad_energy: np.ndarray,
        fg_coverage: np.ndarray,
        center_luma: np.ndarray,
        fg_luma: np.ndarray,
    ) -> None:
        self.grad_vecs = grad_vecs          # (64, D) L2-normalized masked gradient magnitude
        self.sil_vecs = sil_vecs            # (64, D) L2-normalized background-removed foreground silhouette
        self.grad_energy = grad_energy      # (64,) mean masked gradient magnitude (empty vs occupied)
        self.fg_coverage = fg_coverage      # (64,) fraction of high-weight foreground pixels
        self.center_luma = center_luma      # (64,) median gray luminance in center body (White vs Black)
        self.fg_luma = fg_luma              # (64,) 75th-percentile foreground gray luminance


def _extract_visual_features(bgr: np.ndarray) -> _SquareBatchFeatures:
    """Extract badge-immune, background-invariant features for all 64 visual cells in ~3-5 ms."""
    h, w = bgr.shape[:2]
    cell_h = h / 8.0
    cell_w = w / 8.0
    sz = TEMPLATE_SIZE
    dim = sz * sz

    grad_vecs = np.zeros((64, dim), dtype=np.float32)
    sil_vecs = np.zeros((64, dim), dtype=np.float32)
    grad_energy = np.zeros(64, dtype=np.float32)
    fg_coverage = np.zeros(64, dtype=np.float32)
    center_luma = np.zeros(64, dtype=np.float32)
    fg_luma = np.zeros(64, dtype=np.float32)

    weights_flat = _RECOG_WEIGHTS.reshape(-1)
    w_sum = float(np.sum(_RECOG_WEIGHTS))
    valid_weight_mask = _RECOG_WEIGHTS > 0.5
    valid_weight_count = max(1, int(np.sum(valid_weight_mask)))

    for r in range(8):
        y0 = max(0, min(h - 1, int(round((r + SQUARE_INSET) * cell_h))))
        y1 = max(y0 + 1, min(h, int(round((r + 1.0 - SQUARE_INSET) * cell_h))))
        for c in range(8):
            x0 = max(0, min(w - 1, int(round((c + SQUARE_INSET) * cell_w))))
            x1 = max(x0 + 1, min(w, int(round((c + 1.0 - SQUARE_INSET) * cell_w))))

            idx = r * 8 + c
            crop = bgr[y0:y1, x0:x1]
            patch = cv2.resize(crop, (sz, sz), interpolation=cv2.INTER_AREA).astype(np.float32)
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)

            # 1. Gradient magnitude (invariant to light/dark/yellow square background)
            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            gmag_weighted = gmag * _RECOG_WEIGHTS
            grad_energy[idx] = float(np.sum(gmag_weighted)) / w_sum

            gv = gmag_weighted.reshape(-1)
            gnorm = float(np.linalg.norm(gv))
            if gnorm > 1e-5:
                grad_vecs[idx] = gv / gnorm

            # 2. Per-square background color estimation & foreground silhouette
            ring_bgr = patch[_BG_RING_MASK]
            bg_bgr = np.median(ring_bgr, axis=0)
            fg_dist = np.linalg.norm(patch - bg_bgr, axis=2)
            fg_soft = np.clip((fg_dist - 14.0) / 40.0, 0.0, 1.0) * _RECOG_WEIGHTS
            fg_coverage[idx] = float(np.sum((fg_dist >= 22.0) & valid_weight_mask)) / valid_weight_count

            sv = fg_soft.reshape(-1)
            snorm = float(np.linalg.norm(sv))
            if snorm > 1e-5:
                sil_vecs[idx] = sv / snorm

            # 3. Piece color cues (White vs Black): median foreground body luminance ignores rim outlines
            body_pixels = gray[_CENTER_BODY_MASK]
            center_luma[idx] = float(np.median(body_pixels))

            fg_body = gray[(fg_dist >= 20.0) & _CENTER_BODY_MASK]
            if fg_body.size >= 8:
                fg_luma[idx] = float(np.median(fg_body))
            else:
                fg_luma[idx] = float(np.median(body_pixels))

    return _SquareBatchFeatures(
        grad_vecs=grad_vecs,
        sil_vecs=sil_vecs,
        grad_energy=grad_energy,
        fg_coverage=fg_coverage,
        center_luma=center_luma,
        fg_luma=fg_luma,
    )


class PieceRecognizer:
    """Self-calibrating visual piece recognizer with templates.npz caching."""

    def __init__(self, templates_path: Path = DEFAULT_TEMPLATES_PATH) -> None:
        self.templates_path = Path(templates_path)

        # Prototype tables: arrays aligned by prototype index (up to 24 prototypes: 12 pieces x light/dark)
        self._proto_symbols: List[str] = []
        self._proto_grad: Optional[np.ndarray] = None        # (M, D)
        self._proto_sil: Optional[np.ndarray] = None         # (M, D)
        self._proto_color: Optional[np.ndarray] = None       # (M,) combined piece luma
        self._proto_is_white: Optional[np.ndarray] = None    # (M,) bool

        # Calibrated empty vs occupied & White vs Black thresholds
        self._empty_grad_thr: float = 18.0
        self._empty_cov_thr: float = 0.08
        self._color_split_luma: float = 155.0

        self.load_templates()

    @property
    def is_calibrated(self) -> bool:
        return (
            self._proto_grad is not None
            and len(self._proto_symbols) >= 12
        )

    def detect_starting_position(self, bgr: np.ndarray) -> Optional[str]:
        """Detect whether `bgr` shows the standard starting position without needing prior templates.

        Returns:
            'w' if White pieces are at the bottom, 'b' if Black pieces are at the bottom, or None.
        """
        if bgr.size == 0 or bgr.shape[0] < 64 or bgr.shape[1] < 64:
            return None

        feats = _extract_visual_features(bgr)
        ge = feats.grad_energy.reshape(8, 8)
        cov = feats.fg_coverage.reshape(8, 8)

        occ_rows = np.concatenate([ge[0:2].reshape(-1), ge[6:8].reshape(-1)])
        emp_rows = ge[2:6].reshape(-1)

        min_occ = float(np.min(occ_rows))
        max_emp = float(np.max(emp_rows))
        med_occ = float(np.median(occ_rows))
        med_emp = float(np.median(emp_rows))

        # Strict occupancy separation: all 32 piece squares occupied, all 32 middle squares empty
        if med_occ < 28.0 or min_occ < max(16.0, max_emp * 1.8):
            return None
        if max_emp > min(32.0, med_occ * 0.40) or med_emp > 12.0:
            return None

        # Foreground coverage check: middle rows must have negligible foreground
        if float(np.percentile(cov[2:6], 90)) > 0.10:
            return None
        if float(np.min(np.concatenate([cov[0:2].reshape(-1), cov[6:8].reshape(-1)]))) < 0.06:
            return None

        # Verify pawn rows (row 1 and row 6) have strong self-similarity (8 identical pawns each)
        for pawn_row in (1, 6):
            row_vecs = feats.grad_vecs[pawn_row * 8 : (pawn_row + 1) * 8]
            # Compare even-col pawns with each other and odd-col pawns with each other
            even_sims = row_vecs[0::2] @ row_vecs[0::2].T
            odd_sims = row_vecs[1::2] @ row_vecs[1::2].T
            if float(np.mean(even_sims)) < 0.72 or float(np.mean(odd_sims)) < 0.72:
                return None

        # Verify symmetric outer back-rank pieces (Rooks col 0/7, Knights col 1/6, Bishops col 2/5)
        # Note: col c_a and c_b lie on opposite square colors, so use silhouette + gradient similarity.
        for back_row in (0, 7):
            base = back_row * 8
            for c_a, c_b in ((0, 7), (1, 6), (2, 5)):
                g_sim = float(np.dot(feats.grad_vecs[base + c_a], feats.grad_vecs[base + c_b]))
                s_sim = float(np.dot(feats.sil_vecs[base + c_a], feats.sil_vecs[base + c_b]))
                if max(g_sim, s_sim) < 0.50:
                    return None

        # Determine perspective from bottom vs top piece luminance
        top_luma = float(np.median(feats.center_luma[0:16]))
        bot_luma = float(np.median(feats.center_luma[48:64]))
        if bot_luma - top_luma >= 35.0:
            return "w"
        if top_luma - bot_luma >= 35.0:
            return "b"

        # Fallback to fg_luma if center_luma was close on a high-contrast custom piece set
        top_fg = float(np.median(feats.fg_luma[0:16]))
        bot_fg = float(np.median(feats.fg_luma[48:64]))
        if bot_fg - top_fg >= 30.0:
            return "w"
        if top_fg - bot_fg >= 30.0:
            return "b"
        return None

    def calibrate_from_starting_board(
        self,
        bgr: np.ndarray,
        perspective: Optional[str] = None,
        save: bool = True,
    ) -> Optional[str]:
        """Extract all 12 piece templates + empty thresholds from a starting-position board image.

        Returns the detected/used perspective ('w' or 'b'), or None if board is invalid.
        """
        detected_persp = self.detect_starting_position(bgr)
        if perspective is None:
            if detected_persp is None:
                return None
            persp = detected_persp
        else:
            persp = "b" if perspective.lower().startswith("b") else "w"

        feats = _extract_visual_features(bgr)

        # Build exact visual (row, col) -> piece symbol map for the starting position
        # Note: when Black is at bottom, row 0 = rank 1 (h1..a1), row 7 = rank 8 (h8..a8)
        board0 = chess.Board()
        buckets: Dict[Tuple[str, int], List[int]] = {}  # (symbol, square_parity 0/1) -> [visual_idx]

        for r in range(8):
            for c in range(8):
                sq = _grid_to_square(r, c, persp)
                piece = board0.piece_at(sq)
                if piece is None:
                    continue
                parity = (r + c) % 2
                buckets.setdefault((piece.symbol(), parity), []).append(r * 8 + c)

        proto_symbols: List[str] = []
        proto_grad_list: List[np.ndarray] = []
        proto_sil_list: List[np.ndarray] = []
        proto_color_list: List[float] = []
        proto_white_list: List[bool] = []

        white_lumas: List[float] = []
        black_lumas: List[float] = []

        for sym in PIECE_SYMBOLS:
            is_white = sym.isupper()
            for parity in (0, 1):
                indices = buckets.get((sym, parity))
                if not indices:
                    continue

                g_mean = np.mean(feats.grad_vecs[indices], axis=0)
                gn = float(np.linalg.norm(g_mean))
                if gn > 1e-5:
                    g_mean = g_mean / gn

                s_mean = np.mean(feats.sil_vecs[indices], axis=0)
                sn = float(np.linalg.norm(s_mean))
                if sn > 1e-5:
                    s_mean = s_mean / sn

                col_val = float(np.mean(0.65 * feats.center_luma[indices] + 0.35 * feats.fg_luma[indices]))
                if is_white:
                    white_lumas.append(col_val)
                else:
                    black_lumas.append(col_val)

                proto_symbols.append(sym)
                proto_grad_list.append(g_mean.astype(np.float32))
                proto_sil_list.append(s_mean.astype(np.float32))
                proto_color_list.append(col_val)
                proto_white_list.append(is_white)

        if len(set(proto_symbols)) < 12:
            return None

        # Calibrate empty vs occupied thresholds from middle 32 squares vs outer 32 squares
        ge = feats.grad_energy.reshape(8, 8)
        cov = feats.fg_coverage.reshape(8, 8)
        occ_ge = np.concatenate([ge[0:2].reshape(-1), ge[6:8].reshape(-1)])
        emp_ge = ge[2:6].reshape(-1)
        occ_cov = np.concatenate([cov[0:2].reshape(-1), cov[6:8].reshape(-1)])
        emp_cov = cov[2:6].reshape(-1)

        max_emp_ge = float(np.max(emp_ge))
        min_occ_ge = float(np.min(occ_ge))
        self._empty_grad_thr = max(14.0, max_emp_ge + 0.32 * max(8.0, min_occ_ge - max_emp_ge))

        max_emp_cov = float(np.max(emp_cov))
        min_occ_cov = float(np.min(occ_cov))
        self._empty_cov_thr = max(0.05, max_emp_cov + 0.28 * max(0.04, min_occ_cov - max_emp_cov))

        self._color_split_luma = 0.5 * (float(np.median(white_lumas)) + float(np.median(black_lumas)))
        self._proto_symbols = proto_symbols
        self._proto_grad = np.stack(proto_grad_list, axis=0)
        self._proto_sil = np.stack(proto_sil_list, axis=0)
        self._proto_color = np.array(proto_color_list, dtype=np.float32)
        self._proto_is_white = np.array(proto_white_list, dtype=bool)

        if save:
            self.save_templates()

        return persp

    def save_templates(self, path: Optional[Path] = None) -> None:
        """Persist calibrated templates to local templates.npz."""
        if not self.is_calibrated:
            return
        target = Path(path) if path is not None else self.templates_path
        np.savez_compressed(
            target,
            symbols=np.array(self._proto_symbols, dtype="U2"),
            grad=self._proto_grad,
            sil=self._proto_sil,
            color=self._proto_color,
            is_white=self._proto_is_white,
            thresholds=np.array(
                [self._empty_grad_thr, self._empty_cov_thr, self._color_split_luma],
                dtype=np.float32,
            ),
        )

    def load_templates(self, path: Optional[Path] = None) -> bool:
        """Load cached templates from templates.npz if present and valid."""
        target = Path(path) if path is not None else self.templates_path
        if not target.is_file():
            return False
        try:
            data = np.load(target, allow_pickle=False)
            symbols = [str(s) for s in data["symbols"].tolist()]
            grad = np.asarray(data["grad"], dtype=np.float32)
            sil = np.asarray(data["sil"], dtype=np.float32)
            color = np.asarray(data["color"], dtype=np.float32)
            is_white = np.asarray(data["is_white"], dtype=bool)
            thresholds = np.asarray(data["thresholds"], dtype=np.float32)

            if len(symbols) < 12 or grad.ndim != 2 or grad.shape[1] != TEMPLATE_SIZE * TEMPLATE_SIZE:
                return False

            self._proto_symbols = symbols
            self._proto_grad = grad
            self._proto_sil = sil
            self._proto_color = color
            self._proto_is_white = is_white
            self._empty_grad_thr = float(thresholds[0])
            self._empty_cov_thr = float(thresholds[1])
            self._color_split_luma = float(thresholds[2])
            return True
        except Exception:
            return False

    def read_board_state(
        self,
        bgr: np.ndarray,
        perspective: str = "w",
    ) -> Optional[BoardReadResult]:
        """Classify all 64 squares in `bgr` into a piece-placement FEN in < 15 ms."""
        if not self.is_calibrated or bgr.size == 0 or bgr.shape[0] < 64 or bgr.shape[1] < 64:
            return None

        t0 = time.perf_counter()
        persp = "b" if perspective.lower().startswith("b") else "w"
        feats = _extract_visual_features(bgr)

        assert self._proto_grad is not None
        assert self._proto_sil is not None
        assert self._proto_color is not None
        assert self._proto_is_white is not None

        # Vectorized cosine similarity across all 64 visual squares x M prototypes
        grad_sim = feats.grad_vecs @ self._proto_grad.T  # (64, M)
        sil_sim = feats.sil_vecs @ self._proto_sil.T     # (64, M)

        sq_color = 0.65 * feats.center_luma + 0.35 * feats.fg_luma  # (64,)
        color_diff = np.abs(sq_color[:, None] - self._proto_color[None, :])
        color_sim = np.exp(-((color_diff / 48.0) ** 2))

        # Strong color-polarity guard (White pieces cannot match Black prototypes and vice versa)
        sq_is_white = sq_color >= self._color_split_luma
        polarity_mismatch = sq_is_white[:, None] != self._proto_is_white[None, :]
        # Soften guard only very close to the boundary (within 10 luma units)
        uncertain_color = np.abs(sq_color - self._color_split_luma) < 10.0
        penalty = np.where(polarity_mismatch & (~uncertain_color[:, None]), 0.32, 0.0)

        total_score = 0.44 * grad_sim + 0.36 * sil_sim + 0.20 * color_sim - penalty

        squares: Dict[int, str] = {}
        confidences = np.zeros(64, dtype=np.float32)

        for r in range(8):
            for c in range(8):
                idx = r * 8 + c
                sq = _grid_to_square(r, c, persp)
                ge = float(feats.grad_energy[idx])
                cov = float(feats.fg_coverage[idx])

                # Empty square check (robust to highlights, badges, and coordinates)
                if ge < self._empty_grad_thr and cov < self._empty_cov_thr * 1.6:
                    confidences[sq] = min(1.0, max(0.5, 1.0 - ge / max(self._empty_grad_thr, 1.0)))
                    continue

                if ge < self._empty_grad_thr * 0.72:
                    confidences[sq] = 0.85
                    continue

                best_proto = int(np.argmax(total_score[idx]))
                best_score = float(total_score[idx, best_proto])

                # If even the best piece template matches poorly and gradient is low, treat as empty
                if best_score < 0.36 and ge < self._empty_grad_thr * 1.35:
                    confidences[sq] = 0.65
                    continue

                squares[sq] = self._proto_symbols[best_proto]
                confidences[sq] = max(0.0, min(1.0, best_score))

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        board_fen = _squares_to_board_fen(squares)
        return BoardReadResult(
            board_fen=board_fen,
            squares=squares,
            confidences=confidences,
            min_confidence=float(np.min(confidences)),
            mean_confidence=float(np.mean(confidences)),
            elapsed_ms=elapsed_ms,
        )
