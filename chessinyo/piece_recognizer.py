"""Multi-theme visual chess piece recognizer with Chess.com & Lichess template caching."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import cv2
import numpy as np

from .paths import get_templates_path


DEFAULT_TEMPLATES_PATH = get_templates_path()
TEMPLATE_SIZE: int = 32
SQUARE_INSET: float = 0.08
THEME_MATCH_MAX_DIST: float = 18.0  # OpenCV LAB distance threshold between same-theme frames

PIECE_SYMBOLS: Tuple[str, ...] = (
    "P", "N", "B", "R", "Q", "K",
    "p", "n", "b", "r", "q", "k",
)

WHITE_BOTTOM_BACK_RANK: Tuple[str, ...] = ("R", "N", "B", "Q", "K", "B", "N", "R")
BLACK_TOP_BACK_RANK: Tuple[str, ...] = ("r", "n", "b", "q", "k", "b", "n", "r")


def _build_recognition_weights(size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Spatial weight map masking Chess.com eval badges and Chess.com/Lichess coordinate corners."""
    w = np.ones((size, size), dtype=np.float32)
    # Zero out top-right corner (Chess.com eval badges AND Lichess right-edge 1-8 rank digits)
    tr_y = int(round(size * 0.36))
    tr_x = int(round(size * 0.64))
    w[:tr_y, tr_x:] = 0.0

    # Soften remaining 3 corners:
    # - top-left & bottom-right: Chess.com coordinates (1-8, a-h)
    # - bottom-left: Lichess bottom-edge file coordinates (a-h)
    c = int(round(size * 0.22))
    w[:c, :c] = 0.12
    w[-c:, -c:] = 0.12
    w[-c:, :c] = 0.12
    return w


def _build_bg_ring_mask(size: int = TEMPLATE_SIZE) -> np.ndarray:
    """Mask selecting pure square-background perimeter pixels (avoiding pieces, badges, and coords)."""
    m = np.zeros((size, size), dtype=bool)
    # Left mid-strip (below top-left digit, above bottom-left Lichess file letter)
    m[int(size * 0.25) : int(size * 0.72), : max(2, int(size * 0.10))] = True
    # Right lower-mid strip (below top-right badge/Lichess rank, above bottom-right file letter)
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


def extract_board_theme_colors(bgr: np.ndarray) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Extract canonical (light_lab, dark_lab) square colors (each shape (3,) float32) from a board image.

    Piece-, highlight-, badge-, and coordinate-invariant via 4-corner closest-pair sampling
    and checkerboard parity medians.
    """
    if bgr is None or bgr.size == 0 or bgr.ndim != 3:
        return None
    h, w = bgr.shape[:2]
    if h < 64 or w < 64:
        return None

    sample = bgr
    if max(h, w) > 280:
        sample = cv2.resize(bgr, (256, 256), interpolation=cv2.INTER_AREA)

    lab = cv2.cvtColor(sample, cv2.COLOR_BGR2LAB).astype(np.float32)
    sh, sw = lab.shape[:2]
    cell_h = sh / 8.0
    cell_w = sw / 8.0

    even_list: List[np.ndarray] = []
    odd_list: List[np.ndarray] = []

    for r in range(8):
        cy0 = r * cell_h
        ya0 = int(round(cy0 + 0.08 * cell_h))
        ya1 = max(ya0 + 1, int(round(cy0 + 0.22 * cell_h)))
        yb0 = int(round(cy0 + 0.78 * cell_h))
        yb1 = max(yb0 + 1, int(round(cy0 + 0.92 * cell_h)))

        for c in range(8):
            cx0 = c * cell_w
            xa0 = int(round(cx0 + 0.08 * cell_w))
            xa1 = max(xa0 + 1, int(round(cx0 + 0.22 * cell_w)))
            xb0 = int(round(cx0 + 0.78 * cell_w))
            xb1 = max(xb0 + 1, int(round(cx0 + 0.92 * cell_w)))

            patches = (
                lab[ya0:ya1, xa0:xa1],
                lab[ya0:ya1, xb0:xb1],
                lab[yb0:yb1, xa0:xa1],
                lab[yb0:yb1, xb0:xb1],
            )
            meds = [np.median(p.reshape(-1, 3), axis=0) for p in patches if p.size > 0]
            if len(meds) < 2:
                continue

            best_pair = (meds[0], meds[1])
            best_dist = float("inf")
            for i in range(len(meds)):
                for j in range(i + 1, len(meds)):
                    d = float(np.linalg.norm(meds[i] - meds[j]))
                    if d < best_dist:
                        best_dist = d
                        best_pair = (meds[i], meds[j])
            col_lab = 0.5 * (best_pair[0] + best_pair[1])
            if (r + c) % 2 == 0:
                even_list.append(col_lab)
            else:
                odd_list.append(col_lab)

    if len(even_list) < 16 or len(odd_list) < 16:
        return None

    med_even = np.median(np.stack(even_list, axis=0), axis=0).astype(np.float32)
    med_odd = np.median(np.stack(odd_list, axis=0), axis=0).astype(np.float32)

    # Order consistently: brighter L* first (light square), darker L* second (dark square)
    if float(med_even[0]) >= float(med_odd[0]):
        return (med_even, med_odd)
    return (med_odd, med_even)


def compute_theme_signature(bgr: np.ndarray) -> Optional[str]:
    """Compute a deterministic quantized theme signature string from a board's light & dark square colors."""
    colors = extract_board_theme_colors(bgr)
    if colors is None:
        return None
    light_lab, dark_lab = colors

    # Quantize LAB channels to coarse 12-unit buckets for stable, human-readable profile IDs
    def _q(vec: np.ndarray) -> str:
        vals = [int(round(float(v) / 12.0)) * 12 for v in vec]
        return f"{vals[0]:03d}_{vals[1]:03d}_{vals[2]:03d}"

    return f"L{_q(light_lab)}_D{_q(dark_lab)}"


def _theme_distance(
    colors_a: Tuple[np.ndarray, np.ndarray],
    colors_b: Tuple[np.ndarray, np.ndarray],
) -> float:
    """Return max LAB distance across light and dark square theme colors."""
    d_light = float(np.linalg.norm(colors_a[0] - colors_b[0]))
    d_dark = float(np.linalg.norm(colors_a[1] - colors_b[1]))
    return max(d_light, d_dark)


@dataclass
class ThemeProfile:
    """Calibrated piece templates & thresholds for a single site/board theme."""

    theme_id: str
    theme_lab: np.ndarray           # shape (2, 3) float32: [light_lab, dark_lab] (or zeros for legacy v1)
    proto_symbols: List[str]
    proto_grad: np.ndarray          # (M, D) float32
    proto_sil: np.ndarray           # (M, D) float32
    proto_color: np.ndarray         # (M,) float32
    proto_is_white: np.ndarray      # (M,) bool
    empty_grad_thr: float
    empty_cov_thr: float
    color_split_luma: float
    has_theme_colors: bool = True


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
        self.grad_vecs = grad_vecs
        self.sil_vecs = sil_vecs
        self.grad_energy = grad_energy
        self.fg_coverage = fg_coverage
        self.center_luma = center_luma
        self.fg_luma = fg_luma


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

            gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
            gmag = np.sqrt(gx * gx + gy * gy)
            gmag_weighted = gmag * _RECOG_WEIGHTS
            grad_energy[idx] = float(np.sum(gmag_weighted)) / w_sum

            gv = gmag_weighted.reshape(-1)
            gnorm = float(np.linalg.norm(gv))
            if gnorm > 1e-5:
                grad_vecs[idx] = gv / gnorm

            ring_bgr = patch[_BG_RING_MASK]
            bg_bgr = np.median(ring_bgr, axis=0)
            fg_dist = np.linalg.norm(patch - bg_bgr, axis=2)
            fg_soft = np.clip((fg_dist - 14.0) / 40.0, 0.0, 1.0) * _RECOG_WEIGHTS
            fg_coverage[idx] = float(np.sum((fg_dist >= 22.0) & valid_weight_mask)) / valid_weight_count

            sv = fg_soft.reshape(-1)
            snorm = float(np.linalg.norm(sv))
            if snorm > 1e-5:
                sil_vecs[idx] = sv / snorm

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
    """Self-calibrating multi-theme visual piece recognizer with templates.npz caching."""

    def __init__(self, templates_path: Optional[Path] = None) -> None:
        self.templates_path = Path(templates_path) if templates_path is not None else get_templates_path()

        # Multi-theme cache: theme_id -> ThemeProfile
        self._profiles: Dict[str, ThemeProfile] = {}
        self._active_theme_id: Optional[str] = None

        # Active prototype fields (mirrored from active profile for fast vectorized access)
        self._proto_symbols: List[str] = []
        self._proto_grad: Optional[np.ndarray] = None
        self._proto_sil: Optional[np.ndarray] = None
        self._proto_color: Optional[np.ndarray] = None
        self._proto_is_white: Optional[np.ndarray] = None
        self._empty_grad_thr: float = 18.0
        self._empty_cov_thr: float = 0.08
        self._color_split_luma: float = 155.0

        self.load_templates()

    @property
    def is_calibrated(self) -> bool:
        return self._proto_grad is not None and len(self._proto_symbols) >= 12

    @property
    def active_theme_id(self) -> Optional[str]:
        return self._active_theme_id

    @property
    def cached_theme_ids(self) -> Tuple[str, ...]:
        return tuple(self._profiles.keys())

    def _activate_profile(self, profile: ThemeProfile) -> None:
        self._active_theme_id = profile.theme_id
        self._proto_symbols = list(profile.proto_symbols)
        self._proto_grad = profile.proto_grad
        self._proto_sil = profile.proto_sil
        self._proto_color = profile.proto_color
        self._proto_is_white = profile.proto_is_white
        self._empty_grad_thr = profile.empty_grad_thr
        self._empty_cov_thr = profile.empty_cov_thr
        self._color_split_luma = profile.color_split_luma

    def select_profile_for_board(self, bgr: np.ndarray) -> Optional[str]:
        """Match `bgr`'s board colors against cached theme profiles and activate the closest match.

        Returns the matched `theme_id` if a cached profile matches within `THEME_MATCH_MAX_DIST`,
        or `None` if no cached profile matches the board's current theme.
        """
        if not self._profiles:
            return None

        colors = extract_board_theme_colors(bgr)
        if colors is None:
            return None

        best_profile: Optional[ThemeProfile] = None
        best_dist = float("inf")
        legacy_fallback: Optional[ThemeProfile] = None

        for prof in self._profiles.values():
            if not prof.has_theme_colors:
                legacy_fallback = prof
                continue
            dist = _theme_distance(colors, (prof.theme_lab[0], prof.theme_lab[1]))
            if dist < best_dist:
                best_dist = dist
                best_profile = prof

        if best_profile is not None and best_dist <= THEME_MATCH_MAX_DIST:
            if self._active_theme_id != best_profile.theme_id:
                self._activate_profile(best_profile)
            return best_profile.theme_id

        # If only a legacy v1 profile (no stored theme colors) exists, allow using it
        if legacy_fallback is not None and len(self._profiles) == 1:
            if self._active_theme_id != legacy_fallback.theme_id:
                self._activate_profile(legacy_fallback)
            return legacy_fallback.theme_id

        return None

    def has_matching_profile(self, bgr: np.ndarray) -> bool:
        """Return True if a cached template profile matches `bgr`'s board theme."""
        return self.select_profile_for_board(bgr) is not None

    def detect_starting_position(self, bgr: np.ndarray) -> Optional[str]:
        """Detect whether `bgr` shows the standard starting position without needing prior templates.

        Returns 'w' if White is at the bottom, 'b' if Black is at the bottom, or None.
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

        if med_occ < 28.0 or min_occ < max(16.0, max_emp * 1.8):
            return None
        if max_emp > min(32.0, med_occ * 0.40) or med_emp > 12.0:
            return None

        if float(np.percentile(cov[2:6], 90)) > 0.10:
            return None
        if float(np.min(np.concatenate([cov[0:2].reshape(-1), cov[6:8].reshape(-1)]))) < 0.06:
            return None

        for pawn_row in (1, 6):
            row_vecs = feats.grad_vecs[pawn_row * 8 : (pawn_row + 1) * 8]
            even_sims = row_vecs[0::2] @ row_vecs[0::2].T
            odd_sims = row_vecs[1::2] @ row_vecs[1::2].T
            if float(np.mean(even_sims)) < 0.72 or float(np.mean(odd_sims)) < 0.72:
                return None

        for back_row in (0, 7):
            base = back_row * 8
            for c_a, c_b in ((0, 7), (1, 6), (2, 5)):
                g_sim = float(np.dot(feats.grad_vecs[base + c_a], feats.grad_vecs[base + c_b]))
                s_sim = float(np.dot(feats.sil_vecs[base + c_a], feats.sil_vecs[base + c_b]))
                if max(g_sim, s_sim) < 0.50:
                    return None

        top_luma = float(np.median(feats.center_luma[0:16]))
        bot_luma = float(np.median(feats.center_luma[48:64]))
        if bot_luma - top_luma >= 35.0:
            return "w"
        if top_luma - bot_luma >= 35.0:
            return "b"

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
        """Extract all 12 piece templates + empty thresholds for the board's current theme profile."""
        detected_persp = self.detect_starting_position(bgr)
        if perspective is None:
            if detected_persp is None:
                return None
            persp = detected_persp
        else:
            persp = "b" if perspective.lower().startswith("b") else "w"

        feats = _extract_visual_features(bgr)
        board0 = chess.Board()
        buckets: Dict[Tuple[str, int], List[int]] = {}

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

                col_val = float(np.mean(0.30 * feats.center_luma[indices] + 0.70 * feats.fg_luma[indices]))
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

        ge = feats.grad_energy.reshape(8, 8)
        cov = feats.fg_coverage.reshape(8, 8)
        occ_ge = np.concatenate([ge[0:2].reshape(-1), ge[6:8].reshape(-1)])
        emp_ge = ge[2:6].reshape(-1)
        occ_cov = np.concatenate([cov[0:2].reshape(-1), cov[6:8].reshape(-1)])
        emp_cov = cov[2:6].reshape(-1)

        max_emp_ge = float(np.max(emp_ge))
        min_occ_ge = float(np.min(occ_ge))
        empty_grad_thr = max(18.0, max_emp_ge + 0.45 * max(12.0, min_occ_ge - max_emp_ge))

        max_emp_cov = float(np.max(emp_cov))
        min_occ_cov = float(np.min(occ_cov))
        empty_cov_thr = max(0.08, max_emp_cov + 0.45 * max(0.06, min_occ_cov - max_emp_cov))

        color_split_luma = 0.5 * (float(np.median(white_lumas)) + float(np.median(black_lumas)))

        # Compute theme signature & LAB color pair; update existing near-identical theme if present
        theme_colors = extract_board_theme_colors(bgr)
        theme_id = compute_theme_signature(bgr) or "default"
        has_theme_colors = theme_colors is not None
        if theme_colors is not None:
            theme_lab = np.stack([theme_colors[0], theme_colors[1]], axis=0).astype(np.float32)
            # Reuse existing profile key if already within tight matching distance
            for existing_id, existing_prof in self._profiles.items():
                if existing_prof.has_theme_colors:
                    d = _theme_distance(theme_colors, (existing_prof.theme_lab[0], existing_prof.theme_lab[1]))
                    if d <= THEME_MATCH_MAX_DIST * 0.6:
                        theme_id = existing_id
                        break
        else:
            theme_lab = np.zeros((2, 3), dtype=np.float32)

        profile = ThemeProfile(
            theme_id=theme_id,
            theme_lab=theme_lab,
            proto_symbols=proto_symbols,
            proto_grad=np.stack(proto_grad_list, axis=0),
            proto_sil=np.stack(proto_sil_list, axis=0),
            proto_color=np.array(proto_color_list, dtype=np.float32),
            proto_is_white=np.array(proto_white_list, dtype=bool),
            empty_grad_thr=empty_grad_thr,
            empty_cov_thr=empty_cov_thr,
            color_split_luma=color_split_luma,
            has_theme_colors=has_theme_colors,
        )

        # Drop legacy colorless placeholder once a real theme profile is calibrated
        if has_theme_colors and "legacy" in self._profiles:
            del self._profiles["legacy"]

        self._profiles[theme_id] = profile
        self._activate_profile(profile)

        if save:
            self.save_templates()

        return persp

    def save_templates(self, path: Optional[Path] = None) -> None:
        """Persist all calibrated theme profiles into a single multi-theme templates.npz archive."""
        if not self._profiles:
            return
        target = Path(path) if path is not None else self.templates_path
        target.parent.mkdir(parents=True, exist_ok=True)

        payload: Dict[str, np.ndarray] = {
            "format_version": np.array([2], dtype=np.int32),
            "profile_ids": np.array(list(self._profiles.keys()), dtype="U64"),
            "active_theme_id": np.array([self._active_theme_id or ""], dtype="U64"),
        }
        for idx, prof in enumerate(self._profiles.values()):
            prefix = f"p{idx}_"
            payload[f"{prefix}id"] = np.array([prof.theme_id], dtype="U64")
            payload[f"{prefix}theme_lab"] = prof.theme_lab.astype(np.float32)
            payload[f"{prefix}has_theme"] = np.array([1 if prof.has_theme_colors else 0], dtype=np.int8)
            payload[f"{prefix}symbols"] = np.array(prof.proto_symbols, dtype="U2")
            payload[f"{prefix}grad"] = prof.proto_grad.astype(np.float32)
            payload[f"{prefix}sil"] = prof.proto_sil.astype(np.float32)
            payload[f"{prefix}color"] = prof.proto_color.astype(np.float32)
            payload[f"{prefix}is_white"] = prof.proto_is_white.astype(bool)
            payload[f"{prefix}thresholds"] = np.array(
                [prof.empty_grad_thr, prof.empty_cov_thr, prof.color_split_luma],
                dtype=np.float32,
            )

        np.savez_compressed(target, **payload)

    def load_templates(self, path: Optional[Path] = None) -> bool:
        """Load cached multi-theme (v2) or legacy single-theme (v1) templates.npz."""
        target = Path(path) if path is not None else self.templates_path
        if not target.is_file():
            return False
        try:
            data = np.load(target, allow_pickle=False)
            files = set(data.files)

            if "format_version" in files and int(data["format_version"][0]) >= 2:
                profile_ids = [str(x) for x in data["profile_ids"].tolist()]
                loaded: Dict[str, ThemeProfile] = {}
                for idx in range(len(profile_ids)):
                    prefix = f"p{idx}_"
                    if f"{prefix}symbols" not in files:
                        continue
                    tid = str(data[f"{prefix}id"][0])
                    symbols = [str(s) for s in data[f"{prefix}symbols"].tolist()]
                    grad = np.asarray(data[f"{prefix}grad"], dtype=np.float32)
                    sil = np.asarray(data[f"{prefix}sil"], dtype=np.float32)
                    color = np.asarray(data[f"{prefix}color"], dtype=np.float32)
                    is_white = np.asarray(data[f"{prefix}is_white"], dtype=bool)
                    thresholds = np.asarray(data[f"{prefix}thresholds"], dtype=np.float32)
                    theme_lab = np.asarray(data[f"{prefix}theme_lab"], dtype=np.float32)
                    has_theme = bool(int(data[f"{prefix}has_theme"][0])) if f"{prefix}has_theme" in files else True

                    if len(symbols) < 12 or grad.ndim != 2 or grad.shape[1] != TEMPLATE_SIZE * TEMPLATE_SIZE:
                        continue

                    loaded[tid] = ThemeProfile(
                        theme_id=tid,
                        theme_lab=theme_lab,
                        proto_symbols=symbols,
                        proto_grad=grad,
                        proto_sil=sil,
                        proto_color=color,
                        proto_is_white=is_white,
                        empty_grad_thr=float(thresholds[0]),
                        empty_cov_thr=float(thresholds[1]),
                        color_split_luma=float(thresholds[2]),
                        has_theme_colors=has_theme,
                    )

                if not loaded:
                    return False

                self._profiles = loaded
                saved_active = str(data["active_theme_id"][0]) if "active_theme_id" in files else ""
                if saved_active in loaded:
                    self._activate_profile(loaded[saved_active])
                else:
                    self._activate_profile(next(iter(loaded.values())))
                return True

            # Backwards-compatible legacy v1 format
            symbols = [str(s) for s in data["symbols"].tolist()]
            grad = np.asarray(data["grad"], dtype=np.float32)
            sil = np.asarray(data["sil"], dtype=np.float32)
            color = np.asarray(data["color"], dtype=np.float32)
            is_white = np.asarray(data["is_white"], dtype=bool)
            thresholds = np.asarray(data["thresholds"], dtype=np.float32)

            if len(symbols) < 12 or grad.ndim != 2 or grad.shape[1] != TEMPLATE_SIZE * TEMPLATE_SIZE:
                return False

            prof = ThemeProfile(
                theme_id="legacy",
                theme_lab=np.zeros((2, 3), dtype=np.float32),
                proto_symbols=symbols,
                proto_grad=grad,
                proto_sil=sil,
                proto_color=color,
                proto_is_white=is_white,
                empty_grad_thr=float(thresholds[0]),
                empty_cov_thr=float(thresholds[1]),
                color_split_luma=float(thresholds[2]),
                has_theme_colors=False,
            )
            self._profiles = {"legacy": prof}
            self._activate_profile(prof)
            return True
        except Exception:
            return False

    def read_board_state(
        self,
        bgr: np.ndarray,
        perspective: str = "w",
        auto_select_theme: bool = True,
    ) -> Optional[BoardReadResult]:
        """Classify all 64 squares in `bgr` into a piece-placement FEN in < 15 ms."""
        if bgr.size == 0 or bgr.shape[0] < 64 or bgr.shape[1] < 64:
            return None

        if auto_select_theme and self._profiles:
            self.select_profile_for_board(bgr)

        if not self.is_calibrated:
            return None

        t0 = time.perf_counter()
        persp = "b" if perspective.lower().startswith("b") else "w"
        feats = _extract_visual_features(bgr)

        assert self._proto_grad is not None
        assert self._proto_sil is not None
        assert self._proto_color is not None
        assert self._proto_is_white is not None

        grad_sim = feats.grad_vecs @ self._proto_grad.T
        sil_sim = feats.sil_vecs @ self._proto_sil.T

        sq_color = 0.30 * feats.center_luma + 0.70 * feats.fg_luma
        color_diff = np.abs(sq_color[:, None] - self._proto_color[None, :])
        color_sim = np.exp(-((color_diff / 48.0) ** 2))

        sq_is_white = sq_color >= self._color_split_luma
        polarity_mismatch = sq_is_white[:, None] != self._proto_is_white[None, :]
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

                # 1. Clearly empty square (low gradient energy and small foreground area)
                if ge < self._empty_grad_thr and cov < self._empty_cov_thr * 1.35:
                    confidences[sq] = min(1.0, max(0.5, 1.0 - ge / max(self._empty_grad_thr, 1.0)))
                    continue

                # 2. Legal-move dot guard: either edge energy OR foreground pixel area is far below any real piece
                if ge < self._empty_grad_thr * 0.80 or cov < self._empty_cov_thr * 0.78:
                    confidences[sq] = 0.85
                    continue

                best_proto = int(np.argmax(total_score[idx]))
                best_score = float(total_score[idx, best_proto])
                shape_score = float(0.55 * grad_sim[idx, best_proto] + 0.45 * sil_sim[idx, best_proto])

                # 3. Semi-transparent centered dot / UI artifact guard (low shape match + modest energy/area)
                if (ge < self._empty_grad_thr * 1.85 or cov < self._empty_cov_thr * 1.85) and shape_score < 0.54:
                    confidences[sq] = 0.82
                    continue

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
