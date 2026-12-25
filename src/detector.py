"""Classical computer vision detector: zero-click anchor localization, 3D occupancy, and Lab matching."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

import cv2
import numpy as np

from .board_layout import (
    CROWN_SLOT,
    TURTLE_SLOTS,
    TURTLE_SLOT_SET,
    BoardGeometry,
    Slot,
    get_uncovered_tiles,
)
from .config import (
    ANCHOR_ALIGN_Y_TOL_PX,
    ANCHOR_MATCH_THRESHOLD,
    ANCHOR_SCALE_MAX,
    ANCHOR_SCALE_MIN,
    ANCHOR_SCALE_STEPS,
    ANCHOR_SPECS,
    BATCH_REFINEMENT_HIGH,
    BATCH_REFINEMENT_LOW,
    CROP_H,
    CROP_W,
    FACE_MAD_RELAXED,
    FACE_MAD_THRESHOLD,
    FACE_NCC_MAX,
    LAB_CHROMA_WEIGHT,
    MICRO_SHIFT_SCORE_HIGH,
    MICRO_SHIFT_SCORE_LOW,
    MIN_QUAD_MASK_PIXELS,
    MIN_VALID_MASK_PIXELS,
    QUAD_DIST_SQ_MAX,
    RATIO_OX,
    RATIO_OY,
    RATIO_TH,
    RATIO_TW,
    RELAXED_MAX_MDE,
    RELAXED_MIN_NCC,
    RELAXED_MIN_SCORE,
    STABLE_DIFF_THRESHOLD,
    STABLE_INTERVAL_SEC,
    STABLE_MAX_WAIT_SEC,
    STABLE_REQUIRED_FRAMES,
    STRICT_MAX_MDE,
    STRICT_MIN_NCC,
    STRICT_MIN_SCORE,
    TEMPLATES_DIR,
    TILE_BRIGHT_S_MAX,
    TILE_BRIGHT_V_MIN,
    TILE_OCCUPANCY_RATIO_MIN,
    TILE_P90_V_MIN,
    TILE_VIVID_S_MIN,
    TILE_VIVID_V_MIN,
)

try:
    import mss

    HAS_MSS = True
except ImportError:
    mss = None  # type: ignore[assignment]
    HAS_MSS = False

try:
    from PIL import ImageGrab

    HAS_PIL_GRAB = True
except ImportError:
    ImageGrab = None  # type: ignore[assignment]
    HAS_PIL_GRAB = False


def _contiguous_true_runs(mask_1d: np.ndarray, min_len: int = 1) -> list[tuple[int, int]]:
    """Return list of (start_idx, end_idx_exclusive) for contiguous True runs."""
    idx = np.flatnonzero(mask_1d)
    if idx.size == 0:
        return []
    splits = np.flatnonzero(np.diff(idx) > 1) + 1
    runs: list[tuple[int, int]] = []
    for group in np.split(idx, splits):
        s, e = int(group[0]), int(group[-1]) + 1
        if e - s >= min_len:
            runs.append((s, e))
    return runs


def _bilinear_sample(gray: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized bilinear interpolation of 2D float32 image `gray` at (xs, ys)."""
    h, w = gray.shape
    xs_c = np.clip(xs, 0.0, w - 1.001)
    ys_c = np.clip(ys, 0.0, h - 1.001)
    x0 = np.floor(xs_c).astype(np.int32)
    y0 = np.floor(ys_c).astype(np.int32)
    fx = xs_c - x0
    fy = ys_c - y0
    x1 = x0 + 1
    y1 = y0 + 1
    return (
        gray[y0, x0] * (1.0 - fx) * (1.0 - fy)
        + gray[y0, x1] * fx * (1.0 - fy)
        + gray[y1, x0] * (1.0 - fx) * fy
        + gray[y1, x1] * fx * fy
    )


class ScreenCapturer:
    """Thread-local mss screen capture wrapper with Pillow ImageGrab fallback."""

    def __init__(self) -> None:
        self._local = threading.local()

    def _get_sct(self):
        if not HAS_MSS or mss is None:
            return None
        sct = getattr(self._local, "sct", None)
        if sct is None:
            sct = mss.mss()
            self._local.sct = sct
        return sct

    def __enter__(self) -> "ScreenCapturer":
        self._get_sct()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        sct = getattr(self._local, "sct", None)
        if sct is not None:
            try:
                sct.close()
            except Exception:
                pass
            self._local.sct = None

    def grab_region(self, left: int, top: int, width: int, height: int) -> np.ndarray:
        sct = self._get_sct()
        if sct is not None:
            mon = {"left": int(left), "top": int(top), "width": int(width), "height": int(height)}
            shot = sct.grab(mon)
            bgra = np.asarray(shot, dtype=np.uint8)
            return np.ascontiguousarray(bgra[:, :, :3])
        if HAS_PIL_GRAB and ImageGrab is not None:
            rgb = np.asarray(ImageGrab.grab(bbox=(left, top, left + width, top + height)))
            return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        raise RuntimeError("No screen capture backend available (install mss or pillow).")

    def grab_primary_monitor(self) -> tuple[np.ndarray, tuple[int, int]]:
        sct = self._get_sct()
        if sct is not None:
            monitors = sct.monitors
            mon = monitors[1] if len(monitors) > 1 else monitors[0]
            shot = sct.grab(mon)
            bgra = np.asarray(shot, dtype=np.uint8)
            return np.ascontiguousarray(bgra[:, :, :3]), (int(mon["left"]), int(mon["top"]))
        if HAS_PIL_GRAB and ImageGrab is not None:
            rgb = np.asarray(ImageGrab.grab())
            return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)), (0, 0)
        raise RuntimeError("No screen capture backend available (install mss or pillow).")


def tile_visibility_score(bgr_img: np.ndarray, geom: BoardGeometry, slot: Slot) -> float:
    """Return continuous bright/vivid tile face ratio (0.0..1.0) inside `slot`'s core."""
    h, w = bgr_img.shape[:2]
    x0, y0, x1, y1 = geom.tile_rect_img(slot)
    ix0 = max(0, int(round(x0 + 0.16 * geom.tw)))
    ix1 = min(w, int(round(x0 + 0.84 * geom.tw)))
    iy0 = max(0, int(round(y0 + 0.16 * geom.th)))
    iy1 = min(h, int(round(y0 + 0.84 * geom.th)))
    if ix1 - ix0 < 4 or iy1 - iy0 < 4:
        return 0.0

    crop = bgr_img[iy0:iy1, ix0:ix1]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    bright_face = float(np.mean((v_ch > TILE_BRIGHT_V_MIN) & (s_ch < TILE_BRIGHT_S_MAX)))
    vivid = float(np.mean((s_ch > TILE_VIVID_S_MIN) & (v_ch > TILE_VIVID_V_MIN)))
    p90_v = float(np.percentile(v_ch, 90))
    if p90_v < TILE_P90_V_MIN:
        return 0.0
    return min(1.0, bright_face + vivid)


def tile_present(bgr_img: np.ndarray, geom: BoardGeometry, slot: Slot) -> bool:
    """Return True if an unoccluded cream/icon tile face occupies `slot`."""
    return tile_visibility_score(bgr_img, geom, slot) >= TILE_OCCUPANCY_RATIO_MIN


def _detect_panel_forest(
    bgr_img: np.ndarray, screen_origin: tuple[int, int]
) -> BoardGeometry | None:
    """Tier-2 fallback: detect olive board panel framed by forest-green side borders."""
    h, w = bgr_img.shape[:2]
    if w < 300 or h < 180:
        return None

    bgr_i = bgr_img.astype(np.int16)
    b, g, r = bgr_i[:, :, 0], bgr_i[:, :, 1], bgr_i[:, :, 2]
    forest = ((g - r) >= 26) & ((g - b) >= 10) & (r <= 48) & (g >= 40) & (g <= 130)

    row_forest_cnt = forest.sum(axis=1)
    y_runs = _contiguous_true_runs(row_forest_cnt >= max(20, int(0.03 * w)), min_len=int(0.22 * h))
    if not y_runs:
        return None

    best_candidate: tuple[int, int, int, int] | None = None
    best_area = -1

    for y_env0, y_env1 in y_runs:
        env_h = y_env1 - y_env0
        ym0 = y_env0 + int(0.22 * env_h)
        ym1 = y_env0 + int(0.78 * env_h)
        if ym1 <= ym0:
            continue

        col_forest = forest[ym0:ym1, :].mean(axis=0) >= 0.35
        f_runs = _contiguous_true_runs(col_forest, min_len=max(10, int(0.015 * w)))
        if len(f_runs) < 2:
            continue

        for i in range(len(f_runs) - 1):
            x0 = f_runs[i][1]
            x1 = f_runs[i + 1][0]
            pw = x1 - x0
            if pw < 260:
                continue

            xm0 = x0 + int(0.03 * pw)
            xm1 = x0 + int(0.17 * pw)
            if xm1 <= xm0:
                continue

            l0, l1 = f_runs[i]
            r0, r1 = f_runs[i + 1]
            both_forest = (forest[y_env0:y_env1, l0:l1].mean(axis=1) > 0.25) & (
                forest[y_env0:y_env1, r0:r1].mean(axis=1) > 0.25
            )
            both_runs = _contiguous_true_runs(both_forest, min_len=int(0.30 * env_h))
            if not both_runs:
                continue
            by0, by1 = max(both_runs, key=lambda span: span[1] - span[0])
            yb0 = y_env0 + by0
            yb1 = y_env0 + by1

            strip_non_forest = (~forest[yb0:yb1, xm0:xm1]).mean(axis=1) >= 0.65
            panel_y_runs = _contiguous_true_runs(strip_non_forest, min_len=140)
            if not panel_y_runs:
                continue
            py0_rel, py1_rel = max(panel_y_runs, key=lambda span: span[1] - span[0])
            y0 = yb0 + py0_rel
            y1 = yb0 + py1_rel
            ph = y1 - y0
            if ph < 150:
                continue

            ratio = pw / float(ph)
            if not (1.50 <= ratio <= 2.02):
                continue

            area = pw * ph
            if area > best_area:
                best_area = area
                best_candidate = (x0, y0, x1, y1)

    if best_candidate is None:
        return None
    return BoardGeometry.from_panel_rect(best_candidate, screen_origin=screen_origin)


def _detect_panel_by_tiles(
    bgr_img: np.ndarray, screen_origin: tuple[int, int]
) -> BoardGeometry | None:
    """Tier-3 fallback: connected-component bounding box of cream tile faces."""
    h, w = bgr_img.shape[:2]
    hsv = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    cream = ((hsv[:, :, 2] > 195) & (hsv[:, :, 1] < 50)).astype(np.uint8) * 255

    k_size = max(3, int(round(min(w, h) * 0.010)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    closed = cv2.morphologyEx(cream, cv2.MORPH_CLOSE, kernel)

    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    best_bbox: tuple[int, int, int, int] | None = None
    best_area = 0
    for lbl in range(1, num_labels):
        bx, by, bw, bh, area = stats[lbl]
        if bw < 200 or bh < 120:
            continue
        ratio = bw / float(bh)
        if 1.15 <= ratio <= 1.90 and area > best_area:
            best_area = int(area)
            best_bbox = (int(bx), int(by), int(bx + bw), int(by + bh))

    if best_bbox is None:
        return None

    tx0, ty0, tx1, ty1 = best_bbox
    bw = tx1 - tx0
    bh = ty1 - ty0
    ox = float(tx0 - 1)
    oy = float(ty0 - 1)
    tw = (bw - 3.0) / 15.0
    th = (bh - 1.0) / 8.0
    pw = tw / RATIO_TW
    ph = th / RATIO_TH
    px0 = int(round(ox - RATIO_OX * pw))
    py0 = int(round(oy - RATIO_OY * ph))
    px1 = int(round(px0 + pw))
    py1 = int(round(py0 + ph))
    return BoardGeometry.from_panel_rect((px0, py0, px1, py1), screen_origin=screen_origin).with_grid(
        ox=ox, oy=oy, tw=tw, th=th
    )


def refine_grid(bgr_img: np.ndarray, geom: BoardGeometry) -> BoardGeometry:
    """Snap (ox, oy, tw, th) sub-pixel accurately onto visible dark tile outlines."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    anchor_slots = [s for s in TURTLE_SLOTS if s[0] == 0 and tile_present(bgr_img, geom, s)]
    if len(anchor_slots) < 6:
        return geom

    # Exclude Layer-0 slots shadowed by Layer-1 bevel overhangs
    top_anchors = [s for s in anchor_slots if not (8 <= s[1] <= 18 and 2 <= s[2] <= 14)]
    left_anchors = [s for s in anchor_slots if not (8 <= s[1] <= 20 and 2 <= s[2] <= 12)]
    if len(top_anchors) < 3:
        top_anchors = anchor_slots
    if len(left_anchors) < 3:
        left_anchors = anchor_slots

    t_gx = np.array([s[1] * 0.5 for s in top_anchors], dtype=np.float32)[:, None]
    t_gy = np.array([s[2] * 0.5 for s in top_anchors], dtype=np.float32)[:, None]
    l_gx = np.array([s[1] * 0.5 for s in left_anchors], dtype=np.float32)[:, None]
    l_gy = np.array([s[2] * 0.5 for s in left_anchors], dtype=np.float32)[:, None]
    fracs = np.linspace(0.25, 0.75, 5, dtype=np.float32)[None, :]

    def objective(ox: float, oy: float, tw: float, th: float) -> float:
        in_dx = min(2.6, 0.11 * tw)
        in_dy = min(2.6, 0.09 * th)
        tx = (ox + (t_gx + fracs) * tw).ravel()
        ty_line = np.broadcast_to(oy + t_gy * th, (len(top_anchors), 5)).ravel()
        s_top = float(np.mean(_bilinear_sample(gray, tx, ty_line + in_dy) - _bilinear_sample(gray, tx, ty_line)))

        ly = (oy + (l_gy + fracs) * th).ravel()
        lx_line = np.broadcast_to(ox + l_gx * tw, (len(left_anchors), 5)).ravel()
        s_left = float(np.mean(_bilinear_sample(gray, lx_line + in_dx, ly) - _bilinear_sample(gray, lx_line, ly)))
        return s_top + s_left

    ox, oy, tw, th = geom.ox, geom.oy, geom.tw, geom.th
    base_tw, base_th = tw, th
    best_sc = objective(ox, oy, tw, th)
    init_sc = best_sc

    step_ox_base = max(0.8, 0.04 * tw)
    step_oy_base = max(0.8, 0.04 * th)
    for scale_div in (1.0, 3.0, 8.0):
        sox = step_ox_base / scale_div
        soy = step_oy_base / scale_div
        stw = (0.012 * base_tw) / scale_div
        sth = (0.012 * base_th) / scale_div

        improved = True
        while improved:
            improved = False
            for dox in (-sox, 0.0, sox):
                for dtw in (-stw, 0.0, stw):
                    if dox == 0.0 and dtw == 0.0:
                        continue
                    ntw = tw + dtw
                    if abs(ntw - base_tw) > 0.06 * base_tw:
                        continue
                    nox = ox + dox
                    if abs(nox - geom.ox) > 0.35 * base_tw:
                        continue
                    sc = objective(nox, oy, ntw, th)
                    if sc > best_sc + 0.05:
                        best_sc = sc
                        ox, tw = nox, ntw
                        improved = True

        improved = True
        while improved:
            improved = False
            for doy in (-soy, 0.0, soy):
                for dth in (-sth, 0.0, sth):
                    if doy == 0.0 and dth == 0.0:
                        continue
                    nth = th + dth
                    if abs(nth - base_th) > 0.06 * base_th:
                        continue
                    noy = oy + doy
                    if abs(noy - geom.oy) > 0.35 * base_th:
                        continue
                    sc = objective(ox, noy, tw, nth)
                    if sc > best_sc + 0.05:
                        best_sc = sc
                        oy, th = noy, nth
                        improved = True

    if best_sc > init_sc:
        return geom.with_grid(ox=ox, oy=oy, tw=tw, th=th)
    return geom


def is_start_screen(bgr_img: np.ndarray, geom: BoardGeometry) -> bool:
    """Return True if the instructions/start modal currently occludes the board."""
    h, w = bgr_img.shape[:2]
    bx0 = max(0, int(round(geom.ox)))
    by0 = max(0, int(round(geom.oy)))
    bx1 = min(w, int(round(geom.ox + 15.0 * geom.tw)))
    by1 = min(h, int(round(geom.oy + 8.0 * geom.th)))
    if bx1 - bx0 < 20 or by1 - by0 < 20:
        return False

    board_roi = bgr_img[by0:by1, bx0:bx1]
    hsv = cv2.cvtColor(board_roi, cv2.COLOR_BGR2HSV)
    vivid_ratio = float(np.mean((hsv[:, :, 1] > 110) & (hsv[:, :, 2] > 100)))

    px0, py0, px1, py1 = geom.panel_rect
    pw, ph = px1 - px0, py1 - py0
    mx0 = max(0, int(round(px0 + 0.25 * pw)))
    mx1 = min(w, int(round(px0 + 0.75 * pw)))
    my0 = max(0, int(round(py0 + 0.22 * ph)))
    my1 = min(h, int(round(py0 + 0.68 * ph)))
    if mx1 <= mx0 or my1 <= my0:
        return False
    modal_roi = bgr_img[my0:my1, mx0:mx1]
    mhsv = cv2.cvtColor(modal_roi, cv2.COLOR_BGR2HSV)
    stone_ratio = float(np.mean((mhsv[:, :, 1] < 45) & (mhsv[:, :, 2] > 115) & (mhsv[:, :, 2] < 235)))

    row0_present = sum(1 for gx in range(2, 25, 2) if tile_present(bgr_img, geom, (0, gx, 0)))
    return vivid_ratio < 0.035 and stone_ratio > 0.35 and row0_present < 2


def _slot_border_alignment(
    gray: np.ndarray,
    geom: BoardGeometry,
    slot: Slot,
    higher_occupied: set[Slot],
) -> float:
    """Measure how sharply `slot`'s unoccluded edges match dark tile outlines."""
    x0, y0, x1, y1 = geom.tile_rect_img(slot)
    tw, th = geom.tw, geom.th
    z = slot[0]

    top_ok = bottom_ok = left_ok = right_ok = True
    for s2 in higher_occupied:
        if s2[0] <= z:
            continue
        ax0, ay0, ax1, ay1 = geom.tile_rect_img(s2)
        bx0, by0 = ax0 - 0.08 * tw, ay0 - 0.08 * th
        bx1, by1 = ax1 + 0.26 * tw, ay1 + 0.30 * th
        if bx0 < x1 and bx1 > x0:
            if by0 <= y0 <= by1:
                top_ok = False
            if by0 <= y1 <= by1:
                bottom_ok = False
        if by0 < y1 and by1 > y0:
            if bx0 <= x0 <= bx1:
                left_ok = False
            if bx0 <= x1 <= bx1:
                right_ok = False

    fracs = np.linspace(0.25, 0.75, 5, dtype=np.float32)
    in_dx = min(2.4, 0.10 * tw)
    in_dy = min(2.4, 0.08 * th)
    scores: list[float] = []

    if top_ok:
        xs = (x0 + fracs * tw).astype(np.float32)
        ys = np.full(5, y0, dtype=np.float32)
        scores.append(float(np.mean(_bilinear_sample(gray, xs, ys + in_dy) - _bilinear_sample(gray, xs, ys))))
    if bottom_ok:
        xs = (x0 + fracs * tw).astype(np.float32)
        ys = np.full(5, y1, dtype=np.float32)
        scores.append(float(np.mean(_bilinear_sample(gray, xs, ys - in_dy) - _bilinear_sample(gray, xs, ys))))
    if left_ok:
        xs = np.full(5, x0, dtype=np.float32)
        ys = (y0 + fracs * th).astype(np.float32)
        scores.append(float(np.mean(_bilinear_sample(gray, xs + in_dx, ys) - _bilinear_sample(gray, xs, ys))))
    if right_ok:
        xs = np.full(5, x1, dtype=np.float32)
        ys = (y0 + fracs * th).astype(np.float32)
        scores.append(float(np.mean(_bilinear_sample(gray, xs - in_dx, ys) - _bilinear_sample(gray, xs, ys))))

    return float(np.mean(scores)) if scores else 0.0


def _is_crown_present(bgr_img: np.ndarray, gray: np.ndarray, geom: BoardGeometry) -> bool:
    """Detect whether the Layer-4 crown tile is still present."""
    if not tile_present(bgr_img, geom, CROWN_SLOT):
        return False
    sc4 = _slot_border_alignment(gray, geom, CROWN_SLOT, set())
    if sc4 < 45.0:
        return False
    sc3_avg = float(
        np.mean([_slot_border_alignment(gray, geom, (3, gx, gy), set()) for gx in (12, 14) for gy in (6, 8)])
    )
    return sc4 >= sc3_avg - 15.0 or sc4 > 70.0


def detect_occupancy(bgr_img: np.ndarray, geom: BoardGeometry) -> set[Slot]:
    """Reconstruct the full 3D set of currently occupied slots in the 5-layer layout."""
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY).astype(np.float32)

    full_set = set(TURTLE_SLOT_SET)
    initial_uncovered = get_uncovered_tiles(full_set)
    present_uncov = sum(1 for s in initial_uncovered if tile_present(bgr_img, geom, s))
    if present_uncov >= 80 and _is_crown_present(bgr_img, gray, geom):
        return full_set

    occupied: set[Slot] = set()

    if _is_crown_present(bgr_img, gray, geom):
        occupied.add(CROWN_SLOT)
        for z in range(4):
            for gx in (12, 14):
                for gy in (6, 8):
                    if (z, gx, gy) in TURTLE_SLOT_SET:
                        occupied.add((z, gx, gy))

    for z in (3, 2, 1, 0):
        layer_slots = [s for s in TURTLE_SLOTS if s[0] == z and s not in occupied]
        for s in layer_slots:
            if not tile_present(bgr_img, geom, s):
                continue
            sc_z = _slot_border_alignment(gray, geom, s, occupied)
            if z > 0 and (z - 1, s[1], s[2]) in TURTLE_SLOT_SET:
                sc_below = _slot_border_alignment(gray, geom, (z - 1, s[1], s[2]), occupied)
                if sc_z < sc_below - 8.0 and sc_below > 35.0:
                    continue
                if sc_z < 20.0 and sc_below > 25.0:
                    continue

            occupied.add(s)
            for z_low in range(z):
                s_low = (z_low, s[1], s[2])
                if s_low in TURTLE_SLOT_SET:
                    occupied.add(s_low)

    return occupied


class BoardDetector:
    """Zero-click multi-tier board detector with thread-local screen capture."""

    def __init__(self) -> None:
        self.anchors: dict[str, np.ndarray] = {}
        self._load_anchors()

    def _load_anchors(self) -> None:
        for name, spec in ANCHOR_SPECS.items():
            path = TEMPLATES_DIR / spec["file"]
            if path.exists():
                tpl = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if tpl is not None and tpl.size > 0:
                    self.anchors[name] = tpl

    def _match_anchor_multiscale(
        self,
        gray_img: np.ndarray,
        tpl_gray: np.ndarray,
        threshold: float = ANCHOR_MATCH_THRESHOLD,
    ) -> dict[str, Any] | None:
        ih, iw = gray_img.shape[:2]
        th, tw = tpl_gray.shape[:2]
        best_val = -1.0
        best_info: dict[str, Any] | None = None

        for scale in np.linspace(ANCHOR_SCALE_MIN, ANCHOR_SCALE_MAX, ANCHOR_SCALE_STEPS):
            sw = int(round(tw * scale))
            sh = int(round(th * scale))
            if sw < 12 or sh < 8 or sw >= iw or sh >= ih:
                continue
            resized = cv2.resize(tpl_gray, (sw, sh), interpolation=cv2.INTER_LINEAR)
            res = cv2.matchTemplate(gray_img, resized, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(res)
            if max_val > best_val:
                best_val = float(max_val)
                best_info = {
                    "loc": (int(max_loc[0]), int(max_loc[1])),
                    "scale": float(scale),
                    "score": float(max_val),
                    "w": int(sw),
                    "h": int(sh),
                }

        if best_info is not None and best_info["score"] >= threshold:
            return best_info
        return None

    def auto_detect_board_with_report(
        self,
        bgr_img: np.ndarray,
        screen_origin: tuple[int, int] = (0, 0),
    ) -> tuple[BoardGeometry | None, dict[str, Any]]:
        """Locate the 5-layer panel using 3 zero-click tiers and return a diagnostic report."""
        t0 = time.perf_counter()
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        anchor_hits: dict[str, dict[str, Any]] = {}

        # Tier 1: Multi-scale static UI anchor matching
        for name, tpl in self.anchors.items():
            hit = self._match_anchor_multiscale(gray, tpl, threshold=0.0)
            if hit is not None:
                anchor_hits[name] = hit

        t_hit = anchor_hits.get("timer_label")
        s_hit = anchor_hits.get("score_label")
        r_hit = anchor_hits.get("restart_btn")

        if (
            t_hit is not None
            and s_hit is not None
            and t_hit["score"] >= ANCHOR_MATCH_THRESHOLD
            and s_hit["score"] >= ANCHOR_MATCH_THRESHOLD
        ):
            dx = float(s_hit["loc"][0] - t_hit["loc"][0])
            dy = abs(float(s_hit["loc"][1] - t_hit["loc"][1]))
            rel_dx = ANCHOR_SPECS["score_label"]["rel_x"] - ANCHOR_SPECS["timer_label"]["rel_x"]
            if dx > 80.0 and dy <= ANCHOR_ALIGN_Y_TOL_PX:
                est_pw = dx / rel_dx
                # Consistent aspect ratio from the verified panel geometry
                est_ph = est_pw / (740.0 / 417.0)
                est_px0 = t_hit["loc"][0] - ANCHOR_SPECS["timer_label"]["rel_x"] * est_pw
                est_py0 = t_hit["loc"][1] - ANCHOR_SPECS["timer_label"]["rel_y"] * est_ph
                # Cross-check restart_btn when visible
                if r_hit is not None and r_hit["score"] >= ANCHOR_MATCH_THRESHOLD:
                    r_cx_exp = est_px0 + (ANCHOR_SPECS["restart_btn"]["rel_x"] + 0.5 * ANCHOR_SPECS["restart_btn"]["rel_w"]) * est_pw
                    r_cx_obs = r_hit["loc"][0] + 0.5 * r_hit["w"]
                    r_ok = abs(r_cx_obs - r_cx_exp) <= 0.05 * est_pw
                else:
                    r_ok = True

                if r_ok and est_pw >= 260.0 and est_ph >= 150.0:
                    panel_rect = (
                        int(round(est_px0)),
                        int(round(est_py0)),
                        int(round(est_px0 + est_pw)),
                        int(round(est_py0 + est_ph)),
                    )
                    geom = BoardGeometry.from_panel_rect(panel_rect, screen_origin=screen_origin)
                    return geom, {
                        "method": "ui_anchors",
                        "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                        "anchors": anchor_hits,
                    }

        # Tier 2: Forest-green viewport border segmentation (works on start modal too)
        geom_forest = _detect_panel_forest(bgr_img, screen_origin=screen_origin)
        if geom_forest is not None:
            return geom_forest, {
                "method": "forest_borders",
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "anchors": anchor_hits,
            }

        # Tier 3: Cream tile cluster bounding box (zoomed/tight crops)
        geom_tiles = _detect_panel_by_tiles(bgr_img, screen_origin=screen_origin)
        if geom_tiles is not None:
            return geom_tiles, {
                "method": "tile_cluster",
                "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
                "anchors": anchor_hits,
            }

        return None, {
            "method": "not_found",
            "elapsed_ms": (time.perf_counter() - t0) * 1000.0,
            "anchors": anchor_hits,
        }

    def auto_detect_board(
        self,
        bgr_img: np.ndarray,
        screen_origin: tuple[int, int] = (0, 0),
    ) -> BoardGeometry | None:
        geom, _ = self.auto_detect_board_with_report(bgr_img, screen_origin=screen_origin)
        return geom


class TileMatcher:
    """Shadow-masked 32x40 weighted CIE-Lab tile matcher with occlusion rejection."""

    CROP_W = CROP_W
    CROP_H = CROP_H

    def __init__(self, bgr_img: np.ndarray, geom: BoardGeometry, occupied: set[Slot]) -> None:
        self.bgr_img = bgr_img
        self.geom = geom
        self.occupied = occupied
        self._labs: dict[Slot, np.ndarray] = {}
        self._masks: dict[Slot, np.ndarray] = {}
        self._quads: dict[Slot, list[np.ndarray | None]] = {}
        self._higher_by_z: dict[int, list[Slot]] = {
            z: [s for s in occupied if s[0] > z] for z in range(5)
        }

        ih, iw = bgr_img.shape[:2]
        tw, th = geom.tw, geom.th
        self._sx = self.CROP_W / tw
        self._sy = self.CROP_H / th

        bx0 = max(0, int(np.floor(geom.ox + 4.0 * geom.ldx - 4.0)))
        by0 = max(0, int(np.floor(geom.oy + 4.0 * geom.ldy - 4.0)))
        bx1 = min(iw, int(np.ceil(geom.ox + 15.0 * tw + 6.0)))
        by1 = min(ih, int(np.ceil(geom.oy + 8.0 * th + 6.0)))
        self._bx0 = bx0
        self._by0 = by0

        if bx1 - bx0 >= 16 and by1 - by0 >= 16:
            roi = bgr_img[by0:by1, bx0:bx1]
            cw = max(1, int(round((bx1 - bx0) * self._sx)))
            ch = max(1, int(round((by1 - by0) * self._sy)))
            scaled = cv2.resize(roi, (cw, ch), interpolation=cv2.INTER_LINEAR)
            blur = cv2.GaussianBlur(scaled, (5, 5), 1.1)
            lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
            lab[:, :, 1] *= LAB_CHROMA_WEIGHT
            lab[:, :, 2] *= LAB_CHROMA_WEIGHT
            self._roi_lab: np.ndarray | None = lab
        else:
            self._roi_lab = None

    def _prepare_slot(self, slot: Slot) -> None:
        if slot in self._labs:
            return
        w, h = self.CROP_W, self.CROP_H
        x0, y0, _, _ = self.geom.tile_rect_img(slot)
        tw, th = self.geom.tw, self.geom.th

        lab = None
        if self._roi_lab is not None:
            rx0 = int(round((x0 - self._bx0) * self._sx))
            ry0 = int(round((y0 - self._by0) * self._sy))
            rh, rw = self._roi_lab.shape[:2]
            if rx0 >= 0 and ry0 >= 0 and rx0 + w <= rw and ry0 + h <= rh:
                lab = self._roi_lab[ry0 : ry0 + h, rx0 : rx0 + w]

        if lab is None:
            ih, iw = self.bgr_img.shape[:2]
            px0 = max(0, int(x0) - 2)
            py0 = max(0, int(y0) - 2)
            px1 = min(iw, int(x0 + tw) + 3)
            py1 = min(ih, int(y0 + th) + 3)
            if px1 <= px0 or py1 <= py0:
                lab = np.zeros((h, w, 3), dtype=np.float32)
            else:
                patch = self.bgr_img[py0:py1, px0:px1]
                mat = np.array(
                    [[self._sx, 0.0, -(x0 - px0) * self._sx], [0.0, self._sy, -(y0 - py0) * self._sy]],
                    dtype=np.float32,
                )
                bgr = cv2.warpAffine(patch, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                bgr_blur = cv2.GaussianBlur(bgr, (5, 5), 1.1)
                lab = cv2.cvtColor(bgr_blur, cv2.COLOR_BGR2LAB).astype(np.float32)
                lab[:, :, 1] *= LAB_CHROMA_WEIGHT
                lab[:, :, 2] *= LAB_CHROMA_WEIGHT

        mask = np.zeros((h, w), dtype=bool)
        mask[4 : h - 4, 4 : w - 4] = True

        # Reject heavily occluded / non-tile regions explicitly (None / empty mask)
        if not tile_present(self.bgr_img, self.geom, slot):
            mask[:, :] = False
        else:
            z, gx, gy = slot
            for s2 in self._higher_by_z[z]:
                if abs(s2[1] - gx) > 3 or abs(s2[2] - gy) > 3:
                    continue
                ax0, ay0, ax1, ay1 = self.geom.tile_rect_img(s2)
                ox0 = (ax0 - 0.10 * tw - x0) * self._sx
                oy0 = (ay0 - 0.10 * th - y0) * self._sy
                ox1 = (ax1 + 0.30 * tw - x0) * self._sx
                oy1 = (ay1 + 0.34 * th - y0) * self._sy
                ix0 = max(0, int(np.floor(ox0)))
                iy0 = max(0, int(np.floor(oy0)))
                ix1 = min(w, int(np.ceil(ox1)))
                iy1 = min(h, int(np.ceil(oy1)))
                if ix1 > ix0 and iy1 > iy0:
                    mask[iy0:iy1, ix0:ix1] = False

        self._labs[slot] = lab
        self._masks[slot] = mask

        quads: list[np.ndarray | None] = []
        for qy0, qy1 in ((4, 20), (20, 36)):
            for qx0, qx1 in ((4, 16), (16, 28)):
                qm = mask[qy0:qy1, qx0:qx1]
                if int(qm.sum()) > MIN_QUAD_MASK_PIXELS:
                    quads.append(lab[qy0:qy1, qx0:qx1][qm].mean(axis=0))
                else:
                    quads.append(None)
        self._quads[slot] = quads

    def get_slot_debug_patch(self, slot: Slot) -> dict[str, Any]:
        """Return raw crop, canonical 32x40 patch, unoccluded mask, Lab & quadrant descriptors."""
        self._prepare_slot(slot)
        ih, iw = self.bgr_img.shape[:2]
        x0, y0, x1, y1 = self.geom.tile_rect_img(slot)
        rx0, ry0 = max(0, int(round(x0))), max(0, int(round(y0)))
        rx1, ry1 = min(iw, int(round(x1))), min(ih, int(round(y1)))
        raw_bgr = self.bgr_img[ry0:ry1, rx0:rx1].copy()
        canonical_bgr = cv2.resize(raw_bgr, (self.CROP_W, self.CROP_H), interpolation=cv2.INTER_LINEAR)
        mask = self._masks[slot].copy()
        return {
            "slot": slot,
            "raw_bgr": raw_bgr,
            "canonical_bgr": canonical_bgr,
            "mask": mask,
            "valid_pixels": int(mask.sum()),
            "lab": self._labs[slot].copy(),
            "quads": [None if q is None else q.copy() for q in self._quads[slot]],
        }

    def _eval_shift(
        self, a: np.ndarray, b: np.ndarray, m1: np.ndarray, m2: np.ndarray, dx: int, dy: int
    ) -> tuple[float, float, float]:
        w, h = self.CROP_W, self.CROP_H
        y1a, y1b = max(0, dy), h + min(0, dy)
        x1a, x1b = max(0, dx), w + min(0, dx)
        y2a, y2b = max(0, -dy), h + min(0, -dy)
        x2a, x2b = max(0, -dx), w + min(0, -dx)

        vm = m1[y1a:y1b, x1a:x1b] & m2[y2a:y2b, x2a:x2b]
        if int(vm.sum()) < MIN_VALID_MASK_PIXELS:
            return (-999.0, 0.0, 999.0)

        va = a[y1a:y1b, x1a:x1b][vm]
        vb = b[y2a:y2b, x2a:x2b][vm]

        ca = va - va.mean(axis=0, keepdims=True)
        cb = vb - vb.mean(axis=0, keepdims=True)
        denom = float(np.sqrt(np.sum(ca * ca) * np.sum(cb * cb)))
        ncc = float(np.sum(ca * cb) / denom) if denom > 1e-6 else 0.0
        diff = va - vb
        mean_de = float(np.sqrt(np.sum(diff * diff, axis=1)).mean())
        return (ncc - 0.015 * mean_de, ncc, mean_de)

    def compare(self, s1: Slot, s2: Slot) -> tuple[float, float, float]:
        """Return (score, ncc, mean_delta_e) for two slots."""
        self._prepare_slot(s1)
        self._prepare_slot(s2)

        q1 = self._quads[s1]
        q2 = self._quads[s2]
        for k in range(4):
            v1, v2 = q1[k], q2[k]
            if v1 is not None and v2 is not None:
                dq = v1 - v2
                if float(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2]) > QUAD_DIST_SQ_MAX:
                    return (-1.0, 0.0, 999.0)

        a = self._labs[s1]
        b = self._labs[s2]
        m1 = self._masks[s1]
        m2 = self._masks[s2]
        best = self._eval_shift(a, b, m1, m2, 0, 0)
        if MICRO_SHIFT_SCORE_LOW <= best[0] < MICRO_SHIFT_SCORE_HIGH:
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    cand = self._eval_shift(a, b, m1, m2, dx, dy)
                    if cand[0] > best[0]:
                        best = cand
        return best

    def find_matching_pairs(
        self,
        free_tiles: list[Slot],
        strict: bool = True,
        blacklisted: set[tuple[Slot, Slot]] | None = None,
    ) -> tuple[list[tuple[Slot, Slot, float, float, float]], dict[Slot, int]]:
        """Find all matching free pairs and return Union-Find cluster sizes."""
        min_score = STRICT_MIN_SCORE if strict else RELAXED_MIN_SCORE
        min_ncc = STRICT_MIN_NCC if strict else RELAXED_MIN_NCC
        max_mde = STRICT_MAX_MDE if strict else RELAXED_MAX_MDE

        n = len(free_tiles)
        if n < 2:
            return [], {s: 1 for s in free_tiles}

        for s in free_tiles:
            self._prepare_slot(s)

        valid_mask = [int(self._masks[s].sum()) >= MIN_VALID_MASK_PIXELS for s in free_tiles]
        arr_a = np.stack([self._labs[s][4:36, 4:28].reshape(-1, 3) for s in free_tiles], axis=0)
        arr_m = np.stack([self._masks[s][4:36, 4:28].reshape(-1) for s in free_tiles], axis=0)
        iu, ju = np.triu_indices(n, k=1)

        arr_q = np.zeros((n, 4, 3), dtype=np.float32)
        arr_qv = np.zeros((n, 4), dtype=bool)
        for i, s in enumerate(free_tiles):
            for k, q in enumerate(self._quads[s]):
                if q is not None:
                    arr_q[i, k] = q
                    arr_qv[i, k] = True

        both_q = arr_qv[iu] & arr_qv[ju]
        q_dist = np.sum((arr_q[iu] - arr_q[ju]) ** 2, axis=2)
        keep = np.all((~both_q) | (q_dist <= QUAD_DIST_SQ_MAX), axis=1)
        iu_k, ju_k = iu[keep], ju[keep]

        pairs: list[tuple[Slot, Slot, float, float, float]] = []
        parent = list(range(n))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if iu_k.size > 0:
            m_ab = (arr_m[iu_k] & arr_m[ju_k]).astype(np.float32)
            cnt = m_ab.sum(axis=1)
            ok_c = cnt >= MIN_VALID_MASK_PIXELS
            iu_k, ju_k = iu_k[ok_c], ju_k[ok_c]

            if iu_k.size > 0:
                m_ab = m_ab[ok_c][:, :, None]
                cnt_v = cnt[ok_c][:, None, None]
                ab_a = arr_a[iu_k]
                ab_b = arr_a[ju_k]

                mu_a = (ab_a * m_ab).sum(axis=1, keepdims=True) / cnt_v
                mu_b = (ab_b * m_ab).sum(axis=1, keepdims=True) / cnt_v
                ca = (ab_a - mu_a) * m_ab
                cb = (ab_b - mu_b) * m_ab
                denom = np.sqrt(np.sum(ca * ca, axis=(1, 2)) * np.sum(cb * cb, axis=(1, 2)))
                ncc_arr = np.where(denom > 1e-6, np.sum(ca * cb, axis=(1, 2)) / np.maximum(denom, 1e-6), 0.0)
                diff = (ab_a - ab_b) * m_ab
                mde_arr = np.sqrt(np.sum(diff * diff, axis=2)).sum(axis=1) / cnt_v[:, 0, 0]
                score_arr = ncc_arr - 0.015 * mde_arr

                for k in range(len(iu_k)):
                    idx_i = int(iu_k[k])
                    idx_j = int(ju_k[k])
                    if not (valid_mask[idx_i] and valid_mask[idx_j]):
                        continue
                    s1 = free_tiles[idx_i]
                    s2 = free_tiles[idx_j]
                    if blacklisted and ((s1, s2) in blacklisted or (s2, s1) in blacklisted):
                        continue

                    sc = float(score_arr[k])
                    nc = float(ncc_arr[k])
                    md = float(mde_arr[k])
                    if BATCH_REFINEMENT_LOW <= sc < BATCH_REFINEMENT_HIGH:
                        sc, nc, md = self.compare(s1, s2)
                    if sc >= min_score and nc >= min_ncc and md <= max_mde:
                        pairs.append((s1, s2, sc, nc, md))
                        ri, rj = find(idx_i), find(idx_j)
                        if ri != rj:
                            parent[ri] = rj

        pairs.sort(key=lambda item: item[2], reverse=True)

        cluster_members: dict[int, list[int]] = {}
        for i in range(n):
            cluster_members.setdefault(find(i), []).append(i)
        cluster_counts: dict[Slot, int] = {}
        for members in cluster_members.values():
            cnt_m = len(members)
            for idx in members:
                cluster_counts[free_tiles[idx]] = cnt_m

        return pairs, cluster_counts

    def rejected_slots(self, free_tiles: list[Slot]) -> list[Slot]:
        """Return free slots rejected as occluded/unknown (< MIN_VALID_MASK_PIXELS)."""
        out: list[Slot] = []
        for s in free_tiles:
            self._prepare_slot(s)
            if int(self._masks[s].sum()) < MIN_VALID_MASK_PIXELS:
                out.append(s)
        return out


def _slot_removed(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    geom: BoardGeometry,
    slot: Slot,
) -> tuple[bool, float]:
    if not tile_present(after_bgr, geom, slot):
        return True, 99.0

    h, w = before_bgr.shape[:2]
    x0, y0, x1, y1 = geom.tile_rect_img(slot)
    ix0 = max(0, int(round(x0 + 0.16 * geom.tw)))
    ix1 = min(w, int(round(x0 + 0.84 * geom.tw)))
    iy0 = max(0, int(round(y0 + 0.16 * geom.th)))
    iy1 = min(h, int(round(y0 + 0.84 * geom.th)))
    if ix1 - ix0 < 4 or iy1 - iy0 < 4:
        return False, 0.0

    pa = before_bgr[iy0:iy1, ix0:ix1].astype(np.float32)
    pb = after_bgr[iy0:iy1, ix0:ix1].astype(np.float32)
    face_mad = float(np.mean(np.abs(pa - pb)))

    ca = pa - pa.mean(axis=(0, 1), keepdims=True)
    cb = pb - pb.mean(axis=(0, 1), keepdims=True)
    denom = float(np.linalg.norm(ca) * np.linalg.norm(cb))
    face_ncc = float(np.sum(ca * cb) / denom) if denom > 1e-6 else 1.0

    removed = (face_mad > FACE_MAD_THRESHOLD) or (face_mad > FACE_MAD_RELAXED and face_ncc < FACE_NCC_MAX)
    return removed, face_mad


def verify_pair_removed(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    geom: BoardGeometry,
    s1: Slot,
    s2: Slot,
) -> tuple[bool, dict[str, Any]]:
    """Verify whether both tiles in a dispatched pair disappeared or changed cleanly."""
    r1, mad1 = _slot_removed(before_bgr, after_bgr, geom, s1)
    r2, mad2 = _slot_removed(before_bgr, after_bgr, geom, s2)
    return (r1 and r2), {"r1": r1, "r2": r2, "mad1": round(mad1, 2), "mad2": round(mad2, 2)}


def wait_until_stable(
    capture_fn: Callable[[], np.ndarray],
    panel_rect: tuple[int, int, int, int] | None = None,
    diff_threshold: float = STABLE_DIFF_THRESHOLD,
    required_frames: int = STABLE_REQUIRED_FRAMES,
    interval_sec: float = STABLE_INTERVAL_SEC,
    max_wait_sec: float = STABLE_MAX_WAIT_SEC,
    abort_check: Callable[[], bool] | None = None,
) -> tuple[np.ndarray, bool]:
    """Wait until `required_frames` consecutive captures have low mean pixel difference."""
    def _crop(frame: np.ndarray) -> np.ndarray:
        if panel_rect is None:
            return frame
        h, w = frame.shape[:2]
        x0 = max(0, min(w - 1, panel_rect[0]))
        y0 = max(0, min(h - 1, panel_rect[1]))
        x1 = max(x0 + 1, min(w, panel_rect[2]))
        y1 = max(y0 + 1, min(h, panel_rect[3]))
        return frame[y0:y1, x0:x1]

    prev = capture_fn()
    prev_crop = _crop(prev).astype(np.float32)
    stable_streak = 0
    deadline = time.perf_counter() + max_wait_sec

    while time.perf_counter() < deadline:
        if abort_check is not None and abort_check():
            return prev, False
        time.sleep(min(interval_sec, max(0.005, deadline - time.perf_counter())))
        if abort_check is not None and abort_check():
            return prev, False
        curr = capture_fn()
        curr_crop = _crop(curr).astype(np.float32)
        if curr_crop.shape == prev_crop.shape:
            mad = float(np.mean(np.abs(curr_crop - prev_crop)))
            if mad < diff_threshold:
                stable_streak += 1
                if stable_streak >= required_frames:
                    return curr, True
            else:
                stable_streak = 0
        prev = curr
        prev_crop = curr_crop

    return prev, False


def draw_debug_overlay(
    bgr_img: np.ndarray,
    geom: BoardGeometry,
    occupied: set[Slot],
    free_tiles: list[Slot],
    pairs: list[tuple[Slot, Slot, float, float, float]],
    best_move: dict[str, Any] | None = None,
) -> np.ndarray:
    """Draw diagnostic overlay of panel, free tiles, matched edges, and top candidate."""
    vis = bgr_img.copy()
    x0, y0, x1, y1 = geom.panel_rect
    cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 255), 2)

    free_set = set(free_tiles)
    for s in get_uncovered_tiles(occupied):
        tx0, ty0, tx1, ty1 = geom.tile_rect_img(s)
        pt0 = (int(round(tx0)), int(round(ty0)))
        pt1 = (int(round(tx1)), int(round(ty1)))
        if s in free_set:
            cv2.rectangle(vis, pt0, pt1, (0, 230, 0), 2)
            cx, cy = geom.tile_click_img(s, occupied)
            cv2.circle(vis, (int(round(cx)), int(round(cy))), 2, (0, 255, 255), -1)
        else:
            cv2.rectangle(vis, pt0, pt1, (160, 160, 160), 1)

    for s1, s2, _, _, _ in pairs:
        p1 = geom.tile_click_img(s1, occupied)
        p2 = geom.tile_click_img(s2, occupied)
        cv2.line(
            vis,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            (255, 220, 0),
            1,
            cv2.LINE_AA,
        )

    if best_move is not None:
        bs1, bs2 = best_move["s1"], best_move["s2"]
        for s in (bs1, bs2):
            tx0, ty0, tx1, ty1 = geom.tile_rect_img(s)
            cv2.rectangle(vis, (int(round(tx0)), int(round(ty0))), (int(round(tx1)), int(round(ty1))), (0, 215, 255), 3)
        p1 = geom.tile_click_img(bs1, occupied)
        p2 = geom.tile_click_img(bs2, occupied)
        cv2.line(
            vis,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            (0, 140, 255),
            3,
            cv2.LINE_AA,
        )

    return vis


# Warm up OpenCV blur/Lab pipeline once at module load
_WARMUP = np.zeros((16, 16, 3), dtype=np.uint8)
cv2.cvtColor(cv2.GaussianBlur(_WARMUP, (5, 5), 1.1), cv2.COLOR_BGR2LAB)
del _WARMUP
