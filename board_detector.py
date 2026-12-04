"""Automatic 8x8 chessboard detector using mss + OpenCV with macOS HiDPI support."""

from __future__ import annotations

import ctypes
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import mss
import numpy as np


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "config.json"


def has_screen_recording_permission() -> bool:
    """Return True if the current process has macOS Screen Recording permission (always True on other OSes)."""
    if sys.platform != "darwin":
        return True
    try:
        cg = ctypes.cdll.LoadLibrary(
            "/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics"
        )
        cg.CGPreflightScreenCaptureAccess.restype = ctypes.c_bool
        return bool(cg.CGPreflightScreenCaptureAccess())
    except Exception:
        # Fail-open if CoreGraphics symbol is unavailable on a future macOS build
        return True


@dataclass(frozen=True)
class ScreenInfo:
    """Logical screen geometry and HiDPI scale factor reported by Qt (QScreen)."""

    left: int
    top: int
    width: int
    height: int
    device_pixel_ratio: float = 1.0


def _open_mss():
    """Open an mss capture context without triggering mss>=10 deprecation warnings."""
    factory = getattr(mss, "MSS", mss.mss)
    return factory()


@dataclass(frozen=True)
class BoardRegion:
    """Detected chessboard boundaries in both logical (Qt/OS) and physical (capture) pixels."""

    # Logical screen coordinates (matching PyQt6 global coordinates on macOS Retina / HiDPI)
    x: float
    y: float
    width: float
    height: float

    # Monitor metadata in logical screen coordinates
    monitor_index: int
    monitor_left: int
    monitor_top: int
    monitor_width: int
    monitor_height: int

    # Capture-buffer-to-logical pixel ratio (e.g. 2.0 for physical Retina buffers, 1.0 for logical buffers)
    scale_x: float
    scale_y: float

    # Exact pixel coordinates within the captured monitor frame (useful for Phase 2)
    physical_x: int
    physical_y: int
    physical_width: int
    physical_height: int

    device_pixel_ratio: float = 1.0
    confidence: float = 0.0

    @property
    def square_size(self) -> float:
        """Average logical pixel size of a single chess square."""
        return (self.width + self.height) / 16.0

    @property
    def logical_bbox(self) -> Tuple[float, float, float, float]:
        """Return (x, y, width, height) in logical screen coordinates."""
        return (self.x, self.y, self.width, self.height)

    @property
    def monitor_bbox(self) -> Tuple[int, int, int, int]:
        """Return (left, top, width, height) of the host monitor in logical coordinates."""
        return (self.monitor_left, self.monitor_top, self.monitor_width, self.monitor_height)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize board region into a JSON-compatible dictionary."""
        return {
            "x": round(self.x, 2),
            "y": round(self.y, 2),
            "width": round(self.width, 2),
            "height": round(self.height, 2),
            "monitor_index": self.monitor_index,
            "monitor_left": self.monitor_left,
            "monitor_top": self.monitor_top,
            "monitor_width": self.monitor_width,
            "monitor_height": self.monitor_height,
            "scale_x": self.scale_x,
            "scale_y": self.scale_y,
            "physical_x": self.physical_x,
            "physical_y": self.physical_y,
            "physical_width": self.physical_width,
            "physical_height": self.physical_height,
            "device_pixel_ratio": self.device_pixel_ratio,
            "confidence": round(self.confidence, 4),
        }

    @classmethod
    def from_logical_rect(
        cls,
        x: float,
        y: float,
        width: float,
        height: float,
        screen: Optional[ScreenInfo] = None,
        monitor_index: int = 1,
        confidence: float = 1.0,
    ) -> "BoardRegion":
        """Construct a BoardRegion from manual calibration logical screen coordinates."""
        if width <= 0 or height <= 0:
            raise ValueError("Tahta genişliği ve yüksekliği pozitif olmalıdır.")

        mon_left = screen.left if screen is not None else 0
        mon_top = screen.top if screen is not None else 0
        mon_w = screen.width if screen is not None else max(1, int(round(x + width)))
        mon_h = screen.height if screen is not None else max(1, int(round(y + height)))
        dpr = float(screen.device_pixel_ratio) if screen is not None else 1.0

        return cls(
            x=float(x),
            y=float(y),
            width=float(width),
            height=float(height),
            monitor_index=monitor_index,
            monitor_left=mon_left,
            monitor_top=mon_top,
            monitor_width=mon_w,
            monitor_height=mon_h,
            scale_x=1.0,
            scale_y=1.0,
            physical_x=int(round(x - mon_left)),
            physical_y=int(round(y - mon_top)),
            physical_width=int(round(width)),
            physical_height=int(round(height)),
            device_pixel_ratio=dpr,
            confidence=confidence,
        )

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        qt_screens: Optional[Sequence[ScreenInfo]] = None,
    ) -> Optional["BoardRegion"]:
        """Deserialize BoardRegion from config.json payload, validating basic bounds."""
        try:
            x = float(data["x"])
            y = float(data["y"])
            width = float(data["width"])
            height = float(data["height"])
        except (KeyError, TypeError, ValueError):
            return None

        if width < 64.0 or height < 64.0:
            return None

        # Resolve host monitor from current Qt screens when available
        matched_screen: Optional[ScreenInfo] = None
        if qt_screens:
            cx = x + width * 0.5
            cy = y + height * 0.5
            for scr in qt_screens:
                if scr.left <= cx <= scr.left + scr.width and scr.top <= cy <= scr.top + scr.height:
                    matched_screen = scr
                    break
            if matched_screen is None:
                matched_screen = qt_screens[0]

        mon_left = int(data.get("monitor_left", matched_screen.left if matched_screen else 0))
        mon_top = int(data.get("monitor_top", matched_screen.top if matched_screen else 0))
        mon_w = int(data.get("monitor_width", matched_screen.width if matched_screen else int(round(x + width))))
        mon_h = int(data.get("monitor_height", matched_screen.height if matched_screen else int(round(y + height))))
        dpr = float(data.get("device_pixel_ratio", matched_screen.device_pixel_ratio if matched_screen else 1.0))
        scale_x = float(data.get("scale_x", 1.0))
        scale_y = float(data.get("scale_y", 1.0))

        return cls(
            x=x,
            y=y,
            width=width,
            height=height,
            monitor_index=int(data.get("monitor_index", 1)),
            monitor_left=mon_left,
            monitor_top=mon_top,
            monitor_width=max(1, mon_w),
            monitor_height=max(1, mon_h),
            scale_x=scale_x,
            scale_y=scale_y,
            physical_x=int(data.get("physical_x", round((x - mon_left) * scale_x))),
            physical_y=int(data.get("physical_y", round((y - mon_top) * scale_y))),
            physical_width=int(data.get("physical_width", round(width * scale_x))),
            physical_height=int(data.get("physical_height", round(height * scale_y))),
            device_pixel_ratio=dpr,
            confidence=float(data.get("confidence", 1.0)),
        )


@dataclass(frozen=True)
class AppConfig:
    """Persisted user configuration loaded from config.json."""

    region: Optional[BoardRegion] = None
    perspective: str = "w"
    speed_profile: str = "balanced"
    play_style: str = "normal"


def save_app_config(
    region: Optional[BoardRegion],
    perspective: str = "w",
    speed_profile: str = "balanced",
    play_style: str = "normal",
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> None:
    """Persist board coordinates, perspective, speed profile, and play style to config.json."""
    valid_speed = speed_profile if speed_profile in ("fast", "balanced", "deep") else "balanced"
    valid_style = play_style if play_style in ("normal", "aggressive") else "normal"
    payload: Dict[str, Any] = {
        "perspective": _normalize_perspective(perspective),
        "speed_profile": valid_speed,
        "play_style": valid_style,
    }
    if region is not None:
        payload["board"] = region.to_dict()
    config_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def save_board_config(
    region: BoardRegion,
    perspective: str = "w",
    config_path: Path = DEFAULT_CONFIG_PATH,
    speed_profile: Optional[str] = None,
    play_style: Optional[str] = None,
) -> None:
    """Persist board coordinates and perspective to config.json (preserving existing settings if omitted)."""
    existing = load_full_config(config_path=config_path)
    save_app_config(
        region=region,
        perspective=perspective,
        speed_profile=speed_profile if speed_profile is not None else existing.speed_profile,
        play_style=play_style if play_style is not None else existing.play_style,
        config_path=config_path,
    )


def load_full_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    qt_screens: Optional[Sequence[ScreenInfo]] = None,
) -> AppConfig:
    """Load persisted AppConfig (board, perspective, speed_profile, play_style) from config.json."""
    if not config_path.is_file():
        return AppConfig()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return AppConfig()

    if not isinstance(raw, dict):
        return AppConfig()

    board_data = raw.get("board")
    region = BoardRegion.from_dict(board_data, qt_screens=qt_screens) if isinstance(board_data, dict) else None
    raw_persp = raw.get("perspective", "w")
    try:
        perspective = _normalize_perspective(raw_persp)
    except ValueError:
        perspective = "w"

    raw_speed = str(raw.get("speed_profile", "balanced")).strip().lower()
    speed_profile = raw_speed if raw_speed in ("fast", "balanced", "deep") else "balanced"

    raw_style = str(raw.get("play_style", "normal")).strip().lower()
    play_style = raw_style if raw_style in ("normal", "aggressive") else "normal"

    return AppConfig(
        region=region,
        perspective=perspective,
        speed_profile=speed_profile,
        play_style=play_style,
    )


def load_app_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    qt_screens: Optional[Sequence[ScreenInfo]] = None,
) -> Tuple[Optional[BoardRegion], str, str]:
    """Load persisted (board_region, perspective, speed_profile) from config.json."""
    cfg = load_full_config(config_path=config_path, qt_screens=qt_screens)
    return (cfg.region, cfg.perspective, cfg.speed_profile)


def load_board_config(
    config_path: Path = DEFAULT_CONFIG_PATH,
    qt_screens: Optional[Sequence[ScreenInfo]] = None,
) -> Tuple[Optional[BoardRegion], str]:
    """Load persisted board region and perspective from config.json if present and valid."""
    cfg = load_full_config(config_path=config_path, qt_screens=qt_screens)
    return (cfg.region, cfg.perspective)


PerspectiveType = Union[str, bool]
SquareType = Union[str, int]


def _normalize_perspective(perspective: PerspectiveType) -> str:
    if isinstance(perspective, bool):
        return "w" if perspective else "b"
    p = perspective.strip().lower()
    if p in ("w", "white"):
        return "w"
    if p in ("b", "black"):
        return "b"
    raise ValueError(f"Geçersiz taraf (perspective): {perspective!r}. 'w' veya 'b' bekleniyor.")


def _parse_square(square: SquareType) -> Tuple[int, int]:
    """Return (file_idx 0..7 for a..h, rank_idx 0..7 for 1..8)."""
    if isinstance(square, int):
        if not 0 <= square <= 63:
            raise ValueError(f"Geçersiz kare indeksi: {square}")
        return square % 8, square // 8

    sq = square.strip().lower()
    if len(sq) != 2 or sq[0] not in "abcdefgh" or sq[1] not in "12345678":
        raise ValueError(f"Geçersiz satranç karesi: {square!r}")
    return ord(sq[0]) - ord("a"), int(sq[1]) - 1


def square_to_screen(
    square: SquareType,
    board_region: BoardRegion,
    perspective: PerspectiveType = "w",
) -> Tuple[float, float]:
    """Convert a chess square (e.g. 'e2', 'g1', or square index) to logical screen center (x, y).

    Args:
        square: Algebraic square name ('a1'..'h8') or python-chess square index (0..63).
        board_region: Detected BoardRegion in logical screen coordinates.
        perspective: 'w'/'white'/True when White is at the bottom; 'b'/'black'/False for Black.

    Returns:
        (center_x, center_y) in logical screen coordinates suitable for PyQt6 drawing.
    """
    file_idx, rank_idx = _parse_square(square)
    side = _normalize_perspective(perspective)

    if side == "w":
        col = file_idx
        row = 7 - rank_idx
    else:
        col = 7 - file_idx
        row = rank_idx

    cell_w = board_region.width / 8.0
    cell_h = board_region.height / 8.0
    cx = board_region.x + (col + 0.5) * cell_w
    cy = board_region.y + (row + 0.5) * cell_h
    return (cx, cy)


class BoardDetector:
    """Finds an 8x8 chessboard on screen via mss capture and OpenCV grid+checkerboard verification."""

    def __init__(
        self,
        min_board_logical_px: int = 180,
        work_max_dim: int = 1440,
        device_pixel_ratio: Optional[float] = None,
        qt_screens: Optional[Sequence[ScreenInfo]] = None,
    ) -> None:
        self.min_board_logical_px = min_board_logical_px
        self.work_max_dim = work_max_dim
        self.device_pixel_ratio = device_pixel_ratio
        self.qt_screens: List[ScreenInfo] = list(qt_screens) if qt_screens else []

    def _resolve_logical_monitor(
        self,
        mon: Dict[str, int],
        img_w: int,
        img_h: int,
    ) -> Tuple[int, int, int, int, float, float, float]:
        """Reconcile mss monitor geometry, captured buffer dimensions, and Qt QScreen HiDPI info.

        Returns:
            (logical_left, logical_top, logical_w, logical_h, scale_x, scale_y, dpr)
        """
        mon_left = int(mon["left"])
        mon_top = int(mon["top"])
        mon_w = max(1, int(mon["width"]))
        mon_h = max(1, int(mon["height"]))

        # Try matching a Qt QScreen (either directly in logical coords or via devicePixelRatio)
        matched: Optional[ScreenInfo] = None
        for scr in self.qt_screens:
            # Exact logical match (standard on macOS where mss reports logical points)
            if (
                abs(scr.left - mon_left) <= 2
                and abs(scr.top - mon_top) <= 2
                and abs(scr.width - mon_w) <= 2
                and abs(scr.height - mon_h) <= 2
            ):
                matched = scr
                break
            # Physical-rect match (e.g., platforms where mss reports physical pixels = logical * dpr)
            if (
                abs(scr.width * scr.device_pixel_ratio - mon_w) <= 4
                and abs(scr.height * scr.device_pixel_ratio - mon_h) <= 4
            ):
                matched = scr
                break

        if matched is not None:
            logical_left = matched.left
            logical_top = matched.top
            logical_w = max(1, matched.width)
            logical_h = max(1, matched.height)
            dpr = float(matched.device_pixel_ratio)
        else:
            logical_left = mon_left
            logical_top = mon_top
            logical_w = mon_w
            logical_h = mon_h
            dpr = float(self.device_pixel_ratio) if self.device_pixel_ratio is not None else (img_w / float(mon_w))

        # Exact capture-pixel to logical-coordinate ratio:
        # - On macOS Retina with mss 10.x returning logical buffer (1470x956): scale = 1.0
        # - On macOS Retina returning 2x physical buffer (2940x1912): scale = 2.0
        # - On HiDPI displays where mss reports physical monitor rect: scale = dpr
        scale_x = img_w / float(logical_w)
        scale_y = img_h / float(logical_h)
        return (logical_left, logical_top, logical_w, logical_h, scale_x, scale_y, dpr)

    def detect(self, monitor_index: Optional[int] = None) -> Optional[BoardRegion]:
        """Capture monitor(s) with mss and return the highest-confidence detected chessboard."""
        best_region: Optional[BoardRegion] = None

        with _open_mss() as sct:
            if len(sct.monitors) <= 1:
                return None

            indices = (
                [monitor_index]
                if monitor_index is not None and 1 <= monitor_index < len(sct.monitors)
                else list(range(1, len(sct.monitors)))
            )

            for idx in indices:
                mon = sct.monitors[idx]
                shot = sct.grab(mon)
                bgr = np.asarray(shot, dtype=np.uint8)[:, :, :3]
                if bgr.size == 0:
                    continue

                img_h, img_w = bgr.shape[:2]
                logical_left, logical_top, logical_w, logical_h, scale_x, scale_y, dpr = (
                    self._resolve_logical_monitor(mon, img_w, img_h)
                )

                candidate = self.detect_in_image(
                    bgr=bgr,
                    scale_x=scale_x,
                    scale_y=scale_y,
                    monitor_index=idx,
                    monitor_left=logical_left,
                    monitor_top=logical_top,
                    monitor_width=logical_w,
                    monitor_height=logical_h,
                    device_pixel_ratio=dpr,
                )
                if candidate is not None:
                    if best_region is None or candidate.confidence > best_region.confidence:
                        best_region = candidate

        return best_region

    def capture_board(self, region: BoardRegion, sct: Optional[Any] = None) -> np.ndarray:
        """Capture only the detected board region as a BGR numpy array."""
        capture_rect = {
            "left": int(round(region.x)),
            "top": int(round(region.y)),
            "width": max(1, int(round(region.width))),
            "height": max(1, int(round(region.height))),
        }
        if sct is not None:
            shot = sct.grab(capture_rect)
            return np.asarray(shot, dtype=np.uint8)[:, :, :3].copy()
        with _open_mss() as session:
            shot = session.grab(capture_rect)
            return np.asarray(shot, dtype=np.uint8)[:, :, :3].copy()

    def detect_in_image(
        self,
        bgr: np.ndarray,
        scale_x: float = 1.0,
        scale_y: float = 1.0,
        monitor_index: int = 1,
        monitor_left: int = 0,
        monitor_top: int = 0,
        monitor_width: Optional[int] = None,
        monitor_height: Optional[int] = None,
        device_pixel_ratio: Optional[float] = None,
    ) -> Optional[BoardRegion]:
        """Detect an 8x8 chessboard inside a BGR image (testable offline without screen capture)."""
        full_h, full_w = bgr.shape[:2]
        if full_h < 64 or full_w < 64:
            return None

        mon_w = monitor_width if monitor_width is not None else int(round(full_w / max(scale_x, 1e-6)))
        mon_h = monitor_height if monitor_height is not None else int(round(full_h / max(scale_y, 1e-6)))

        # Downscale for fast candidate discovery; final refinement uses full-res pixels.
        max_dim = max(full_w, full_h)
        ds = min(1.0, self.work_max_dim / float(max_dim))
        if ds < 0.99:
            work = cv2.resize(bgr, (int(round(full_w * ds)), int(round(full_h * ds))), interpolation=cv2.INTER_AREA)
        else:
            ds = 1.0
            work = bgr

        min_board_work = max(80, int(round(self.min_board_logical_px * min(scale_x, scale_y) * ds)))
        gx_w, gy_w = self._channel_max_gradients(work)

        raw_candidates: List[Tuple[float, float, float, float]] = []
        raw_candidates.extend(self._candidates_from_line_progressions(gx_w, gy_w, min_board_work))
        raw_candidates.extend(self._candidates_from_grid_components(gx_w, gy_w, min_board_work))
        raw_candidates.extend(self._candidates_from_contours(work, gx_w, gy_w, min_board_work))

        deduped = self._deduplicate_candidates(raw_candidates)
        if not deduped:
            return None

        # Verify & refine candidates in full resolution.
        best_result: Optional[Tuple[float, float, float, float, float]] = None
        for cx, cy, cw, ch in deduped:
            px = cx / ds
            py = cy / ds
            pw = cw / ds
            ph = ch / ds

            refined = self._verify_and_refine(bgr, px, py, pw, ph)
            if refined is None:
                continue
            if best_result is None or refined[4] > best_result[4]:
                best_result = refined

        if best_result is None:
            return None

        rx, ry, rw, rh, score = best_result
        eff_dpr = float(device_pixel_ratio) if device_pixel_ratio is not None else float(scale_x)
        return BoardRegion(
            x=monitor_left + rx / scale_x,
            y=monitor_top + ry / scale_y,
            width=rw / scale_x,
            height=rh / scale_y,
            monitor_index=monitor_index,
            monitor_left=monitor_left,
            monitor_top=monitor_top,
            monitor_width=mon_w,
            monitor_height=mon_h,
            scale_x=scale_x,
            scale_y=scale_y,
            physical_x=int(round(rx)),
            physical_y=int(round(ry)),
            physical_width=int(round(rw)),
            physical_height=int(round(rh)),
            device_pixel_ratio=eff_dpr,
            confidence=score,
        )

    @staticmethod
    def _channel_max_gradients(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Compute max absolute Sobel X/Y response across BGR channels for theme independence."""
        sobel_x = cv2.Sobel(bgr, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(bgr, cv2.CV_32F, 0, 1, ksize=3)
        gx = np.max(np.abs(sobel_x), axis=2)
        gy = np.max(np.abs(sobel_y), axis=2)
        return gx, gy

    def _candidates_from_line_progressions(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        min_board_px: int,
    ) -> List[Tuple[float, float, float, float]]:
        """Find axis-aligned regular 8-step vertical/horizontal line grids via Hough segments."""
        h, w = gx.shape
        v_mask, h_mask = self._extract_straight_line_masks(gx, gy, min_board_px)

        min_seg = max(24, int(min_board_px * 0.25))
        max_gap = max(8, int(min_board_px * 0.08))

        v_lines = self._cluster_axis_lines(v_mask, axis="v", min_len=min_seg, max_gap=max_gap)
        h_lines = self._cluster_axis_lines(h_mask, axis="h", min_len=min_seg, max_gap=max_gap)

        if len(v_lines) < 7 or len(h_lines) < 7:
            return []

        min_step = min_board_px / 8.0
        max_step = min(w, h) / 7.5

        v_progs = self._find_arithmetic_progressions(v_lines, min_step, max_step)
        h_progs = self._find_arithmetic_progressions(h_lines, min_step, max_step)

        candidates: List[Tuple[float, float, float, float]] = []
        for vx0, vstep, v_span_min, v_span_max, v_count in v_progs:
            v_boxes = self._progression_to_extents(vx0, vstep, v_count, limit=w)
            for hy0, hstep, h_span_min, h_span_max, h_count in h_progs:
                ratio = vstep / max(hstep, 1e-6)
                if not (0.93 <= ratio <= 1.07):
                    continue

                h_boxes = self._progression_to_extents(hy0, hstep, h_count, limit=h)
                for bx, bw in v_boxes:
                    # Ensure horizontal line spans actually overlap the board X-interval
                    overlap_x = min(bx + bw, h_span_max) - max(bx, h_span_min)
                    if overlap_x < bw * 0.35:
                        continue
                    for by, bh in h_boxes:
                        overlap_y = min(by + bh, v_span_max) - max(by, v_span_min)
                        if overlap_y < bh * 0.35:
                            continue
                        candidates.append((bx, by, bw, bh))

        return candidates

    @staticmethod
    def _extract_straight_line_masks(
        gx: np.ndarray,
        gy: np.ndarray,
        min_board_px: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Highlight straight vertical and horizontal edges while suppressing curved piece edges."""
        vx_thr = max(24.0, float(np.percentile(gx, 92)))
        hy_thr = max(24.0, float(np.percentile(gy, 92)))

        v_bin = (gx >= vx_thr).astype(np.uint8) * 255
        h_bin = (gy >= hy_thr).astype(np.uint8) * 255

        klen = max(13, min(35, int(min_board_px * 0.10)))
        v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, klen))
        h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1))

        v_mask = cv2.morphologyEx(v_bin, cv2.MORPH_OPEN, v_kernel)
        h_mask = cv2.morphologyEx(h_bin, cv2.MORPH_OPEN, h_kernel)
        return v_mask, h_mask

    @staticmethod
    def _cluster_axis_lines(
        mask: np.ndarray,
        axis: str,
        min_len: int,
        max_gap: int,
    ) -> List[Tuple[float, float, float, float]]:
        """Cluster Hough line segments into (coord, span_min, span_max, total_len)."""
        raw = cv2.HoughLinesP(
            mask,
            rho=1,
            theta=np.pi / 180.0,
            threshold=max(20, min_len // 2),
            minLineLength=min_len,
            maxLineGap=max_gap,
        )
        if raw is None:
            return []

        segments: List[Tuple[float, float, float, float]] = []
        for seg in raw.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            if axis == "v":
                if abs(x2 - x1) > 3.0:
                    continue
                coord = 0.5 * (x1 + x2)
                smin, smax = min(y1, y2), max(y1, y2)
            else:
                if abs(y2 - y1) > 3.0:
                    continue
                coord = 0.5 * (y1 + y2)
                smin, smax = min(x1, x2), max(x1, x2)
            length = smax - smin
            if length >= min_len:
                segments.append((coord, smin, smax, length))

        if not segments:
            return []

        segments.sort(key=lambda item: item[0])
        clusters: List[List[Tuple[float, float, float, float]]] = [[segments[0]]]
        for seg in segments[1:]:
            if abs(seg[0] - clusters[-1][-1][0]) <= 3.0:
                clusters[-1].append(seg)
            else:
                clusters.append([seg])

        merged: List[Tuple[float, float, float, float]] = []
        for cl in clusters:
            total_w = sum(item[3] for item in cl)
            avg_coord = sum(item[0] * item[3] for item in cl) / max(total_w, 1e-6)
            smin = min(item[1] for item in cl)
            smax = max(item[2] for item in cl)
            merged.append((avg_coord, smin, smax, total_w))

        # Keep strongest lines if screen is noisy
        if len(merged) > 80:
            merged.sort(key=lambda item: item[3], reverse=True)
            merged = sorted(merged[:80], key=lambda item: item[0])

        return merged

    @staticmethod
    def _find_arithmetic_progressions(
        lines: Sequence[Tuple[float, float, float, float]],
        min_step: float,
        max_step: float,
    ) -> List[Tuple[float, float, float, float, int]]:
        """Find arithmetic progressions of 7..9 equally spaced lines with overlapping spans.

        Returns list of (start_coord, step, span_min, span_max, count).
        """
        n = len(lines)
        coords = np.array([ln[0] for ln in lines], dtype=np.float64)
        results: List[Tuple[float, float, float, float, int]] = []
        seen_keys: set[Tuple[int, int, int]] = set()

        for i in range(n):
            for j in range(i + 1, n):
                diff = coords[j] - coords[i]
                if diff < min_step * 0.9:
                    continue
                if diff > max_step * 2.1:
                    break

                # Consider direct step (d=1) and skipped-line step (d=2)
                for div in (1, 2):
                    step = diff / div
                    if not (min_step <= step <= max_step):
                        continue

                    tol = max(2.5, step * 0.055)
                    matched_indices: List[int] = [i]
                    k = 1
                    while len(matched_indices) < 9:
                        target = coords[i] + k * step
                        pos = int(np.searchsorted(coords, target))
                        best_idx = -1
                        best_err = tol + 1.0
                        for cand_idx in (pos - 1, pos):
                            if 0 <= cand_idx < n:
                                err = abs(coords[cand_idx] - target)
                                if err <= tol and err < best_err:
                                    best_err = err
                                    best_idx = cand_idx
                        if best_idx == -1:
                            break
                        matched_indices.append(best_idx)
                        k += 1

                    count = len(matched_indices)
                    if count < 7:
                        continue

                    # Refine step & origin via linear regression over matched lines
                    ks = np.arange(count, dtype=np.float64)
                    xs = coords[matched_indices]
                    fit_step, fit_origin = np.polyfit(ks, xs, 1)
                    residuals = np.abs(xs - (fit_origin + ks * fit_step))
                    if float(np.max(residuals)) > max(3.0, fit_step * 0.06):
                        continue

                    # Verify that the lines share a common perpendicular span
                    span_mins = [lines[idx][1] for idx in matched_indices]
                    span_maxs = [lines[idx][2] for idx in matched_indices]
                    span_min = float(np.median(span_mins))
                    span_max = float(np.median(span_maxs))
                    if (span_max - span_min) < fit_step * 3.0:
                        continue

                    key = (int(round(fit_origin / 4.0)), int(round(fit_step / 2.0)), count)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        results.append((float(fit_origin), float(fit_step), span_min, span_max, count))

        return results

    @staticmethod
    def _progression_to_extents(
        origin: float,
        step: float,
        count: int,
        limit: int,
    ) -> List[Tuple[float, float]]:
        """Map a progression of 7, 8, or 9 lines into candidate outer [start, 8*step] extents."""
        length = 8.0 * step
        extents: List[Tuple[float, float]] = []
        if count >= 9:
            starts = [origin]
        elif count == 8:
            # Either outer-left + 7 internals, OR 7 internals + outer-right
            starts = [origin, origin - step]
        else:
            # 7 internal lines -> outer edges are 1 step outside both ends
            starts = [origin - step]

        for s in starts:
            if s >= -step * 0.25 and (s + length) <= limit + step * 0.25:
                extents.append((max(0.0, s), min(length, limit - max(0.0, s))))
        return extents

    def _candidates_from_grid_components(
        self,
        gx: np.ndarray,
        gy: np.ndarray,
        min_board_px: int,
    ) -> List[Tuple[float, float, float, float]]:
        """Find connected components formed by intersecting horizontal & vertical straight lines."""
        h, w = gx.shape
        v_mask, h_mask = self._extract_straight_line_masks(gx, gy, min_board_px)
        grid = cv2.bitwise_or(v_mask, h_mask)
        grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(grid, connectivity=8)
        candidates: List[Tuple[float, float, float, float]] = []

        for label in range(1, num_labels):
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            bw = int(stats[label, cv2.CC_STAT_WIDTH])
            bh = int(stats[label, cv2.CC_STAT_HEIGHT])
            if bw < min_board_px or bh < min_board_px:
                continue

            ratio = bw / float(bh)
            if 0.85 <= ratio <= 1.18:
                candidates.append((float(x), float(y), float(bw), float(bh)))

            # If an attached eval bar or sidebar widened/heightened the component,
            # also check square sub-crops snapped to the dominant side.
            if 1.03 < ratio <= 1.65 and bh >= min_board_px:
                candidates.append((float(x), float(y), float(bh), float(bh)))
                candidates.append((float(x + bw - bh), float(y), float(bh), float(bh)))
            elif 0.60 <= ratio < 0.97 and bw >= min_board_px:
                candidates.append((float(x), float(y), float(bw), float(bw)))
                candidates.append((float(x), float(y + bh - bw), float(bw), float(bw)))

        # Clamp within image
        clamped: List[Tuple[float, float, float, float]] = []
        for cx, cy, cw, ch in candidates:
            x0 = max(0.0, cx)
            y0 = max(0.0, cy)
            x1 = min(float(w), cx + cw)
            y1 = min(float(h), cy + ch)
            if (x1 - x0) >= min_board_px and (y1 - y0) >= min_board_px:
                clamped.append((x0, y0, x1 - x0, y1 - y0))
        return clamped

    @staticmethod
    def _candidates_from_contours(
        work: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        min_board_px: int,
    ) -> List[Tuple[float, float, float, float]]:
        """Find approximately square bounding contours from multi-channel edge maps."""
        mag = np.clip(np.maximum(gx, gy), 0, 255).astype(np.uint8)
        edges_mag = cv2.Canny(mag, 40, 120)

        gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
        edges_gray = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), 30, 100)

        candidates: List[Tuple[float, float, float, float]] = []
        for edge_map in (edges_mag, edges_gray):
            contours, _ = cv2.findContours(edge_map, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contours:
                x, y, bw, bh = cv2.boundingRect(cnt)
                if bw < min_board_px or bh < min_board_px:
                    continue
                ratio = bw / float(bh)
                if 0.88 <= ratio <= 1.14:
                    candidates.append((float(x), float(y), float(bw), float(bh)))

        return candidates

    @staticmethod
    def _deduplicate_candidates(
        candidates: Sequence[Tuple[float, float, float, float]],
    ) -> List[Tuple[float, float, float, float]]:
        """Remove near-duplicate bounding boxes to keep full-res verification fast."""
        deduped: List[Tuple[float, float, float, float]] = []
        for cand in candidates:
            cx, cy, cw, ch = cand
            duplicate = False
            for ex, ey, ew, eh in deduped:
                tol = max(6.0, 0.025 * max(ew, eh))
                if (
                    abs(cx - ex) <= tol
                    and abs(cy - ey) <= tol
                    and abs(cw - ew) <= tol
                    and abs(ch - eh) <= tol
                ):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(cand)
        return deduped

    def _verify_and_refine(
        self,
        bgr: np.ndarray,
        px: float,
        py: float,
        pw: float,
        ph: float,
    ) -> Optional[Tuple[float, float, float, float, float]]:
        """Verify 8x8 internal grid + checkerboard parity and snap outer borders to sub-pixel precision."""
        full_h, full_w = bgr.shape[:2]
        cell_est = 0.5 * (pw + ph) / 8.0
        if cell_est < 16.0:
            return None

        pad = int(round(cell_est * 0.25))
        rx0 = max(0, int(np.floor(px)) - pad)
        ry0 = max(0, int(np.floor(py)) - pad)
        rx1 = min(full_w, int(np.ceil(px + pw)) + pad)
        ry1 = min(full_h, int(np.ceil(py + ph)) + pad)
        if (rx1 - rx0) < 64 or (ry1 - ry0) < 64:
            return None

        roi = bgr[ry0:ry1, rx0:rx1]
        gx, gy = self._channel_max_gradients(roi)

        # Restrict projections to the candidate's interior vertical/horizontal span
        ix0 = max(0, int(round(px - rx0)))
        iy0 = max(0, int(round(py - ry0)))
        ix1 = min(roi.shape[1], int(round(px + pw - rx0)))
        iy1 = min(roi.shape[0], int(round(py + ph - ry0)))
        if (ix1 - ix0) < 64 or (iy1 - iy0) < 64:
            return None

        # Trim 2% margin so outer border artifacts don't dominate internal line projections
        my = max(2, int((iy1 - iy0) * 0.02))
        mx = max(2, int((ix1 - ix0) * 0.02))
        prof_x = np.mean(gx[iy0 + my : iy1 - my, :], axis=0)
        prof_y = np.mean(gy[:, ix0 + mx : ix1 - mx], axis=1)

        fit_x = self._fit_internal_7_lines(prof_x, px - rx0, pw / 8.0)
        fit_y = self._fit_internal_7_lines(prof_y, py - ry0, ph / 8.0)
        if fit_x is None or fit_y is None:
            return None

        x0_local, cell_w, grid_score_x = fit_x
        y0_local, cell_h, grid_score_y = fit_y

        # True chess squares must be square
        aspect = cell_w / max(cell_h, 1e-6)
        if not (0.96 <= aspect <= 1.04):
            return None

        board_x = rx0 + x0_local
        board_y = ry0 + y0_local
        board_w = 8.0 * cell_w
        board_h = 8.0 * cell_h

        # Must lie cleanly inside the image
        if board_x < -2.0 or board_y < -2.0 or (board_x + board_w) > full_w + 2.0 or (board_y + board_h) > full_h + 2.0:
            return None
        board_x = max(0.0, board_x)
        board_y = max(0.0, board_y)
        board_w = min(board_w, full_w - board_x)
        board_h = min(board_h, full_h - board_y)

        # Verify 8x8 checkerboard color alternation using square corner patches (robust to pieces!)
        checker_score = self._score_checkerboard_parity(bgr, board_x, board_y, board_w, board_h)
        if checker_score is None:
            return None

        grid_score = min(grid_score_x, grid_score_y)
        # Prefer verified high-consistency boards; slight bonus for cleaner resolution
        confidence = checker_score * 0.65 + min(grid_score / 6.0, 1.0) * 0.35
        return (board_x, board_y, board_w, board_h, confidence)

    @staticmethod
    def _fit_internal_7_lines(
        profile: np.ndarray,
        est_origin: float,
        est_step: float,
    ) -> Optional[Tuple[float, float, float]]:
        """Locate the 7 internal grid lines k=1..7 in a 1D gradient profile and fit x(k)=x0+k*step."""
        n = len(profile)
        search_r = max(3, int(round(est_step * 0.16)))
        baseline = float(np.median(profile)) + 1e-3

        peaks_k: List[float] = []
        peaks_pos: List[float] = []
        ratios: List[float] = []
        mid_energies: List[float] = []

        for k in range(1, 8):
            expected = est_origin + k * est_step
            lo = max(0, int(round(expected)) - search_r)
            hi = min(n, int(round(expected)) + search_r + 1)
            if hi <= lo:
                return None

            window = profile[lo:hi]
            rel_idx = int(np.argmax(window))
            peak_idx = lo + rel_idx
            peak_val = float(window[rel_idx])

            # Sub-pixel parabolic refinement around peak_idx
            sub_pos = float(peak_idx)
            if 0 < peak_idx < n - 1:
                y_l = float(profile[peak_idx - 1])
                y_c = float(profile[peak_idx])
                y_r = float(profile[peak_idx + 1])
                denom = (y_l - 2.0 * y_c + y_r)
                if abs(denom) > 1e-6:
                    delta = 0.5 * (y_l - y_r) / denom
                    if abs(delta) <= 0.75:
                        sub_pos += delta

            peaks_k.append(float(k))
            peaks_pos.append(sub_pos)
            ratios.append(peak_val / baseline)

            # Sample mid-cell gradient energy to guard against 16x16 sub-grids
            mid_pos = int(round(expected - 0.5 * est_step))
            if 1 <= mid_pos < n - 1:
                mid_energies.append(float(np.mean(profile[mid_pos - 1 : mid_pos + 2])))

        # Require at least 6 of 7 internal lines to be significantly stronger than baseline
        strong_count = sum(1 for r in ratios if r >= 1.75)
        if strong_count < 6:
            return None

        # Fit linear spacing; if 1 peak is an outlier, refit on the best 6 inliers
        ks = np.array(peaks_k, dtype=np.float64)
        ps = np.array(peaks_pos, dtype=np.float64)
        step, origin = np.polyfit(ks, ps, 1)
        residuals = np.abs(ps - (origin + ks * step))

        max_allowed = max(2.0, step * 0.045)
        if float(np.max(residuals)) > max_allowed:
            inliers = residuals <= max_allowed
            if int(np.sum(inliers)) < 6:
                return None
            step, origin = np.polyfit(ks[inliers], ps[inliers], 1)
            residuals = np.abs(ps[inliers] - (origin + ks[inliers] * step))
            if float(np.max(residuals)) > max_allowed:
                return None

        # Check that internal lines clearly beat mid-cell energy
        if mid_energies:
            mean_peak = float(np.median([profile[int(round(p))] for p in ps if 0 <= int(round(p)) < n]))
            mean_mid = float(np.median(mid_energies)) + 1e-3
            if mean_peak / mean_mid < 1.35:
                return None

        grid_score = float(np.median(ratios))
        return (float(origin), float(step), grid_score)

    @staticmethod
    def _score_checkerboard_parity(
        bgr: np.ndarray,
        board_x: float,
        board_y: float,
        board_w: float,
        board_h: float,
    ) -> Optional[float]:
        """Verify 8x8 alternating light/dark square colors using piece-avoiding corner patches."""
        x0 = int(round(board_x))
        y0 = int(round(board_y))
        x1 = int(round(board_x + board_w))
        y1 = int(round(board_y + board_h))
        crop = bgr[y0:y1, x0:x1]
        if crop.shape[0] < 64 or crop.shape[1] < 64:
            return None

        lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
        ch_h, ch_w = lab.shape[:2]
        cell_w = ch_w / 8.0
        cell_h = ch_h / 8.0

        colors = np.zeros((8, 8, 3), dtype=np.float32)

        # Sample 4 corner patches per cell (inset 8%..22% from square edges) to avoid both
        # center pieces and edge antialiasing. Choosing the 2 closest corner patches also
        # ignores coordinate labels ('a'-'h', '1'-'8') drawn in a single corner.
        for r in range(8):
            cy0 = r * cell_h
            py_a0 = int(round(cy0 + 0.08 * cell_h))
            py_a1 = max(py_a0 + 1, int(round(cy0 + 0.22 * cell_h)))
            py_b0 = int(round(cy0 + 0.78 * cell_h))
            py_b1 = max(py_b0 + 1, int(round(cy0 + 0.92 * cell_h)))

            for c in range(8):
                cx0 = c * cell_w
                px_a0 = int(round(cx0 + 0.08 * cell_w))
                px_a1 = max(px_a0 + 1, int(round(cx0 + 0.22 * cell_w)))
                px_b0 = int(round(cx0 + 0.78 * cell_w))
                px_b1 = max(px_b0 + 1, int(round(cx0 + 0.92 * cell_w)))

                patches = (
                    lab[py_a0:py_a1, px_a0:px_a1],
                    lab[py_a0:py_a1, px_b0:px_b1],
                    lab[py_b0:py_b1, px_a0:px_a1],
                    lab[py_b0:py_b1, px_b0:px_b1],
                )
                meds = [np.median(p.reshape(-1, 3), axis=0) for p in patches if p.size > 0]
                if len(meds) < 2:
                    return None

                # Average the pair of corner patches with smallest LAB distance
                best_pair = (meds[0], meds[1])
                best_dist = float("inf")
                for idx_a in range(len(meds)):
                    for idx_b in range(idx_a + 1, len(meds)):
                        dist = float(np.linalg.norm(meds[idx_a] - meds[idx_b]))
                        if dist < best_dist:
                            best_dist = dist
                            best_pair = (meds[idx_a], meds[idx_b])
                colors[r, c] = 0.5 * (best_pair[0] + best_pair[1])

        even_mask = np.fromfunction(lambda r, c: (r + c) % 2 == 0, (8, 8), dtype=int)
        even_colors = colors[even_mask]
        odd_colors = colors[~even_mask]

        med_even = np.median(even_colors, axis=0)
        med_odd = np.median(odd_colors, axis=0)
        separation = float(np.linalg.norm(med_even - med_odd))
        if separation < 12.0:
            return None

        # Classify every cell against med_even vs med_odd
        d_to_even = np.linalg.norm(colors - med_even, axis=2)
        d_to_odd = np.linalg.norm(colors - med_odd, axis=2)

        max_intra = max(14.0, separation * 0.42)
        even_ok = (d_to_even < d_to_odd) & (d_to_even <= max_intra)
        odd_ok = (d_to_odd < d_to_even) & (d_to_odd <= max_intra)
        cell_ok = np.where(even_mask, even_ok, odd_ok)

        even_acc = float(np.mean(cell_ok[even_mask]))
        odd_acc = float(np.mean(cell_ok[~even_mask]))
        if even_acc < 0.78 or odd_acc < 0.78:
            return None

        # Crucial anti-shift check: all 4 outer borders must independently match parity
        # (prevents off-by-one square shifts that include an eval bar or browser margin).
        border_accs = (
            float(np.mean(cell_ok[0, :])),
            float(np.mean(cell_ok[7, :])),
            float(np.mean(cell_ok[:, 0])),
            float(np.mean(cell_ok[:, 7])),
        )
        if min(border_accs) < 0.75:
            return None

        # Check adjacent contrast vs diagonal similarity
        horiz_diff = float(np.median(np.linalg.norm(colors[:, :-1] - colors[:, 1:], axis=2)))
        vert_diff = float(np.median(np.linalg.norm(colors[:-1, :] - colors[1:, :], axis=2)))
        diag_diff = float(np.median(np.linalg.norm(colors[:-1, :-1] - colors[1:, 1:], axis=2)))
        if min(horiz_diff, vert_diff) < max(10.0, diag_diff * 2.5):
            return None

        overall_acc = float(np.mean(cell_ok))
        sep_bonus = min(1.0, separation / 45.0)
        return overall_acc * 0.8 + sep_bonus * 0.2
