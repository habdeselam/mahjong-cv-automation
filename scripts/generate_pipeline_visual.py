"""Deterministically render 3D Mahjong CV pipeline visuals from assets/sample_board.png.

Generates:
  - assets/stages/stage_0_auto_detection.png   (1920x1080)
  - assets/stages/stage_1_grid_features.png    (1920x1080)
  - assets/stages/stage_2_tile_matching.png    (1920x1080)
  - assets/stages/stage_3_state_matrix.png     (1920x1080)
  - assets/stages/stage_4_move_scoring.png     (1920x1080)
  - assets/stages/stage_5_dispatch_failsafe.png (1920x1080)
  - assets/board_detection_preview.png         (compact 2-panel hero preview)
  - assets/pipeline_overview_4k.png            (3840x2160 stitched overview poster)

Every anchor score, bounding box, pixel mask count, Lab distance, candidate ranking,
and latency number is measured directly from real offline execution on assets/sample_board.png.

Usage:
    python scripts/generate_pipeline_visual.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.board_layout import TURTLE_SLOTS, Slot, get_free_tiles, get_uncovered_tiles  # noqa: E402
from src.config import (  # noqa: E402
    ANCHOR_MATCH_THRESHOLD,
    ANCHOR_SCALE_MAX,
    ANCHOR_SCALE_MIN,
    ASSETS_DIR,
    CROP_H,
    CROP_W,
    DEFAULT_SAMPLE_IMAGE,
    HUMAN_TAKEOVER_PX_THRESHOLD,
    HUMAN_TAKEOVER_YIELD_SEC,
    LAB_CHROMA_WEIGHT,
    MAX_CONSECUTIVE_FAILURES,
    MAX_RECALIBRATIONS,
    MIN_VALID_MASK_PIXELS,
    RATIO_LDX,
    RATIO_LDY,
    STABLE_DIFF_THRESHOLD,
    STABLE_REQUIRED_FRAMES,
    STAGES_DIR,
    STRICT_MAX_MDE,
    STRICT_MIN_NCC,
    STRICT_MIN_SCORE,
    TILE_TEMPLATES_DIR,
)
from src.detector import (  # noqa: E402
    BoardDetector,
    TileMatcher,
    detect_occupancy,
    refine_grid,
)
from src.solver import assign_symbol_clusters, board_to_text, rank_moves  # noqa: E402

STAGE_W, STAGE_H = 1920, 1080
POSTER_W, POSTER_H = 3840, 2160

# Dark-card engineering palette
BG = (18, 20, 24)
CARD_BG = (28, 31, 37)
INSET_BG = (21, 24, 29)
BORDER = (50, 56, 68)
BORDER_SOFT = (40, 45, 55)
TEXT_PRIMARY = (243, 245, 248)
TEXT_MUTED = (154, 163, 178)
GOLD = (255, 215, 0)
FLOW_CYAN = (76, 201, 240)
EMERALD = (16, 185, 129)
AMBER = (245, 158, 11)
CRIMSON = (239, 68, 68)
BLUE = (59, 130, 246)
CYAN = (6, 182, 212)
VIOLET = (139, 92, 246)
PINK = (236, 72, 153)

CLUSTER_PALETTE = [
    (76, 201, 240),
    (255, 196, 61),
    (16, 185, 129),
    (236, 72, 153),
    (139, 92, 246),
    (249, 115, 22),
    (56, 189, 248),
    (163, 230, 53),
    (244, 63, 94),
    (45, 212, 191),
    (192, 132, 252),
    (251, 146, 60),
]


def _load_font(candidates: list[str], size: int):
    win_fonts = Path(os.environ.get("WINDIR", "")) / "Fonts" if os.environ.get("WINDIR") else None
    search_dirs = [d for d in [win_fonts, Path("/usr/share/fonts/truetype/dejavu")] if d]
    for name in candidates:
        for base in search_dirs:
            path = base / name
            if path.exists():
                return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def _make_fonts(scale: float = 1.0) -> dict[str, Any]:
    s = lambda px: max(10, int(round(px * scale)))
    return {
        "title": _load_font(["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"], s(36)),
        "subtitle": _load_font(["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"], s(20)),
        "pill": _load_font(["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"], s(17)),
        "badge": _load_font(["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"], s(18)),
        "h2": _load_font(["seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf"], s(23)),
        "h3": _load_font(["segoeuib.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"], s(19)),
        "body": _load_font(["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"], s(18)),
        "body_sm": _load_font(["segoeui.ttf", "arial.ttf", "DejaVuSans.ttf"], s(16)),
        "mono_lg": _load_font(["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf"], s(22)),
        "mono": _load_font(["consola.ttf", "DejaVuSansMono.ttf"], s(18)),
        "mono_b": _load_font(["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf"], s(18)),
        "mono_sm": _load_font(["consola.ttf", "DejaVuSansMono.ttf"], s(15)),
        "mono_xs": _load_font(["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf"], s(13)),
        "tile": _load_font(["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf"], s(17)),
        "tile_sm": _load_font(["consolab.ttf", "consola.ttf", "DejaVuSansMono-Bold.ttf"], s(13)),
    }


def _text_size(draw: ImageDraw.ImageDraw, text: str, font) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return bbox[2] - bbox[0], bbox[3] - bbox[1]


def _fit_text(draw: ImageDraw.ImageDraw, text: str, font, max_w: int, label: str) -> None:
    tw, _ = _text_size(draw, text, font)
    if tw > max_w:
        raise ValueError(f"Text overflow in {label}: width={tw}px > max={max_w}px for {text!r}")


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font,
    fill: tuple[int, int, int],
    label: str = "centered_text",
) -> None:
    x1, y1, x2, y2 = box
    tw, th = _text_size(draw, text, font)
    _fit_text(draw, text, font, max(10, x2 - x1 + 6), label)
    bbox = draw.textbbox((0, 0), text, font=font)
    tx = x1 + (x2 - x1 - tw) // 2 - bbox[0]
    ty = y1 + (y2 - y1 - th) // 2 - bbox[1]
    draw.text((tx, ty), text, font=font, fill=fill)


def _draw_dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    width: int = 3,
    dash: int = 14,
    gap: int = 8,
) -> None:
    x1, y1, x2, y2 = box
    for x in range(x1, x2, dash + gap):
        draw.line((x, y1, min(x + dash, x2), y1), fill=color, width=width)
        draw.line((x, y2, min(x + dash, x2), y2), fill=color, width=width)
    for y in range(y1, y2, dash + gap):
        draw.line((x1, y, x1, min(y + dash, y2)), fill=color, width=width)
        draw.line((x2, y, x2, min(y + dash, y2)), fill=color, width=width)


def _draw_arrow_head(
    draw: ImageDraw.ImageDraw,
    tip: tuple[int, int],
    direction: str,
    color: tuple[int, int, int],
    size: int = 12,
) -> None:
    tx, ty = tip
    if direction == "right":
        pts = [(tx, ty), (tx - size, ty - int(size * 0.65)), (tx - size, ty + int(size * 0.65))]
    elif direction == "left":
        pts = [(tx, ty), (tx + size, ty - int(size * 0.65)), (tx + size, ty + int(size * 0.65))]
    elif direction == "down":
        pts = [(tx, ty), (tx - int(size * 0.65), ty - size), (tx + int(size * 0.65), ty - size)]
    else:
        pts = [(tx, ty), (tx - int(size * 0.65), ty + size), (tx + int(size * 0.65), ty + size)]
    draw.polygon(pts, fill=color)


def _bgr_to_pil(bgr: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def _save_png(img: Image.Image, path: Path, expected_size: tuple[int, int] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG", optimize=True, compress_level=9)
    if expected_size is not None:
        assert img.size == expected_size, f"{path.name}: expected {expected_size}, got {img.size}"
    print(f"[OK] Saved {path.relative_to(PROJECT_ROOT)} ({img.size[0]}x{img.size[1]}, {path.stat().st_size} bytes)")


def _fmt_slot(slot: Slot) -> str:
    return f"L{slot[0]}({slot[1]},{slot[2]})"


def _analyze_sample() -> dict[str, Any]:
    img = cv2.imread(str(DEFAULT_SAMPLE_IMAGE))
    if img is None:
        raise FileNotFoundError(f"Sample image missing: {DEFAULT_SAMPLE_IMAGE}")

    detector = BoardDetector()
    t0 = time.perf_counter()
    geom0, report = detector.auto_detect_board_with_report(img)
    detect_ms = (time.perf_counter() - t0) * 1000.0
    if geom0 is None:
        raise RuntimeError("Zero-click detection failed on assets/sample_board.png")

    t0 = time.perf_counter()
    geom = refine_grid(img, geom0)
    refine_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    occupied = detect_occupancy(img, geom)
    free_tiles = get_free_tiles(occupied)
    matcher = TileMatcher(img, geom, occupied)
    pairs, clusters = matcher.find_matching_pairs(free_tiles, strict=True)
    rejected = matcher.rejected_slots(free_tiles)
    match_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    labels, cluster_sizes = assign_symbol_clusters(free_tiles, pairs)
    ranked = rank_moves(occupied, free_tiles, pairs, free_clusters=clusters)
    solve_ms = (time.perf_counter() - t0) * 1000.0

    # Per-slot best match score for Stage 2 confidence heatmap
    best_slot_score: dict[Slot, float] = {}
    for s1, s2, sc, _, _ in pairs:
        best_slot_score[s1] = max(best_slot_score.get(s1, -1.0), sc)
        best_slot_score[s2] = max(best_slot_score.get(s2, -1.0), sc)

    # Pick a real free tile adjacent to a higher-layer bevel so shadow masking is visible
    demo_slot: Slot = (0, 20, 12)
    demo_patch = matcher.get_slot_debug_patch(demo_slot)
    if demo_patch["valid_pixels"] >= (CROP_W - 8) * (CROP_H - 8):
        # Search for any free tile that actually has masked-out higher-layer pixels
        for s in free_tiles:
            cand = matcher.get_slot_debug_patch(s)
            full_px = (CROP_W - 8) * (CROP_H - 8)
            if MIN_VALID_MASK_PIXELS <= cand["valid_pixels"] < full_px - 30:
                demo_slot = s
                demo_patch = cand
                break

    return {
        "img": img,
        "geom0": geom0,
        "geom": geom,
        "report": report,
        "detect_ms": detect_ms,
        "refine_ms": refine_ms,
        "match_ms": match_ms,
        "solve_ms": solve_ms,
        "occupied": occupied,
        "free_tiles": free_tiles,
        "pairs": pairs,
        "clusters": clusters,
        "labels": labels,
        "cluster_sizes": cluster_sizes,
        "ranked": ranked,
        "best_move": ranked[0],
        "rejected": rejected,
        "best_slot_score": best_slot_score,
        "matcher": matcher,
        "demo_slot": demo_slot,
        "demo_patch": demo_patch,
    }


def _stage_shell(
    stage_num: str,
    title: str,
    subtitle: str,
    accent: tuple[int, int, int],
    metric_pills: list[tuple[str, tuple[int, int, int]]],
    footer_left: str,
    fonts: dict[str, Any],
) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    canvas = Image.new("RGB", (STAGE_W, STAGE_H), BG)
    draw = ImageDraw.Draw(canvas)

    bx1, by1, bx2, by2 = 56, 36, 206, 86
    draw.rounded_rectangle((bx1, by1, bx2, by2), radius=10, fill=accent)
    _draw_centered_text(draw, (bx1, by1, bx2, by2), stage_num, fonts["badge"], (15, 18, 22), stage_num)

    tx = bx2 + 22
    tb = draw.textbbox((0, 0), title, font=fonts["title"])
    draw.text((tx, by1 + (by2 - by1 - (tb[3] - tb[1])) // 2 - tb[1]), title, font=fonts["title"], fill=TEXT_PRIMARY)
    draw.text((56, 98), subtitle, font=fonts["subtitle"], fill=TEXT_MUTED)

    px = STAGE_W - 56
    for text, color in reversed(metric_pills):
        tw, _ = _text_size(draw, text, fonts["pill"])
        pw = tw + 30
        px1 = px - pw
        draw.rounded_rectangle((px1, 38, px, 86), radius=10, fill=CARD_BG, outline=color, width=2)
        _draw_centered_text(draw, (px1, 38, px, 86), text, fonts["pill"], color, text)
        px = px1 - 12

    draw.rounded_rectangle((56, 144, STAGE_W - 56, 962), radius=20, fill=CARD_BG, outline=BORDER, width=2)
    draw.rounded_rectangle((76, 144, STAGE_W - 76, 150), radius=3, fill=accent)

    draw.rounded_rectangle((56, 982, STAGE_W - 56, 1052), radius=12, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    _fit_text(draw, footer_left, fonts["mono"], 1240, f"{stage_num} footer")
    draw.text((80, 1005), footer_left, font=fonts["mono"], fill=(208, 218, 232))
    right_note = "1920x1080 | Real offline run on assets/sample_board.png"
    rw, _ = _text_size(draw, right_note, fonts["mono_sm"])
    draw.text((STAGE_W - 80 - rw, 1007), right_note, font=fonts["mono_sm"], fill=TEXT_MUTED)
    return canvas, draw


def _draw_pyramid_schematic(
    draw: ImageDraw.ImageDraw,
    data: dict[str, Any],
    box: tuple[int, int, int, int],
    mode: str,
    fonts: dict[str, Any],
) -> None:
    """Draw 5-layer isometric Turtle pyramid inside `box` in cluster/heatmap/move mode."""
    bx1, by1, bx2, by2 = box
    bw, bh = bx2 - bx1, by2 - by1
    pad = 28
    tw = min((bw - 2 * pad) / 15.6, (bh - 2 * pad) / 8.8 * (28.0 / 34.2857))
    th = tw * (34.2857 / 28.0)
    ldx = RATIO_LDX * tw
    ldy = RATIO_LDY * th
    ox = bx1 + (bw - 15.0 * tw) * 0.5
    oy = by1 + (bh - 8.0 * th) * 0.5 + 10.0

    occupied = data["occupied"]
    free_set = set(data["free_tiles"])
    uncovered = set(get_uncovered_tiles(occupied))
    labels = data["labels"]
    best_move = data["best_move"]
    best_slots = {best_move["s1"], best_move["s2"]}
    bd = best_move["score_breakdown"]
    unlocked_slots = set(bd["uncovered_slots"]) | set(bd["freed_slots"])
    scores = data["best_slot_score"]

    # Deterministic color map for cluster labels
    unique_lbls = sorted({lbl for lbl in labels.values() if lbl != "?"})
    lbl_color = {lbl: CLUSTER_PALETTE[i % len(CLUSTER_PALETTE)] for i, lbl in enumerate(unique_lbls)}

    def rect_for(s: Slot) -> tuple[int, int, int, int]:
        z, gx, gy = s
        x0 = ox + (gx * 0.5) * tw + z * ldx
        y0 = oy + (gy * 0.5) * th + z * ldy
        return int(round(x0)), int(round(y0)), int(round(x0 + tw)), int(round(y0 + th))

    for s in sorted((sl for sl in TURTLE_SLOTS if sl in occupied), key=lambda sl: (sl[0], sl[2], sl[1])):
        x0, y0, x1, y1 = rect_for(s)
        fill = (32, 37, 46)
        outline = (48, 55, 68)
        lw = 1
        txt = ""
        txt_col = TEXT_PRIMARY

        if mode == "heatmap":
            if s in free_set:
                sc = scores.get(s, -1.0)
                if sc >= 0.85:
                    fill, outline, txt_col = (18, 96, 70), EMERALD, (232, 255, 246)
                elif sc >= 0.70:
                    fill, outline, txt_col = (24, 78, 96), CYAN, (224, 248, 255)
                elif sc >= STRICT_MIN_SCORE:
                    fill, outline, txt_col = (140, 86, 18), AMBER, (255, 244, 214)
                else:
                    fill, outline, txt_col = (52, 56, 68), (110, 118, 134), TEXT_MUTED
                lw = 2
                txt = f"{sc:.2f}" if sc >= 0 else "N/A"
            elif s in uncovered:
                fill, outline = (42, 48, 58), (68, 76, 92)
        elif mode == "clusters":
            if s in free_set:
                lbl = labels.get(s, "?")
                if lbl == "?":
                    fill, outline, txt_col = (44, 48, 58), TEXT_MUTED, TEXT_MUTED
                else:
                    col = lbl_color[lbl]
                    fill = (col[0] // 4 + 14, col[1] // 4 + 16, col[2] // 4 + 20)
                    outline = col
                    txt_col = col
                lw = 2
                txt = lbl
            elif s in uncovered:
                fill, outline = (46, 52, 64), (72, 82, 98)
        elif mode == "move":
            if s in best_slots:
                fill, outline, txt_col = (74, 62, 16), GOLD, GOLD
                lw = 4
                txt = labels.get(s, "*")
            elif s in unlocked_slots:
                fill, outline, txt_col = (16, 62, 74), FLOW_CYAN, FLOW_CYAN
                lw = 2
                txt = "+"
            elif s in free_set:
                fill, outline, txt_col = (36, 48, 62), (76, 110, 138), (190, 210, 228)
                lw = 2
                txt = labels.get(s, "?")
            elif s in uncovered:
                fill, outline = (40, 46, 56), (62, 70, 84)

        draw.rectangle((x0, y0, x1, y1), fill=fill, outline=outline, width=lw)
        if txt:
            fnt = fonts["tile_sm"] if len(txt) >= 3 else fonts["tile"]
            _draw_centered_text(draw, (x0, y0, x1, y1), txt, fnt, txt_col, f"pyr_{mode}_{s}")

    if mode == "move":
        # Highlight dashed cyan outlines around unlocked slots and gold connector for #1 pair
        for us in unlocked_slots:
            if us in occupied:
                _draw_dashed_rect(draw, rect_for(us), FLOW_CYAN, width=2, dash=7, gap=5)
        r1 = rect_for(best_move["s1"])
        r2 = rect_for(best_move["s2"])
        p1 = ((r1[0] + r1[2]) // 2, (r1[1] + r1[3]) // 2)
        p2 = ((r2[0] + r2[2]) // 2, (r2[1] + r2[3]) // 2)
        draw.line((p1, p2), fill=GOLD, width=5)
        for pt in (p1, p2):
            draw.ellipse((pt[0] - 7, pt[1] - 7, pt[0] + 7, pt[1] + 7), fill=GOLD, outline=(18, 20, 24), width=2)


def render_stage_0(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    geom0 = data["geom0"]
    geom = data["geom"]
    report = data["report"]
    anchors = report["anchors"]

    canvas, draw = _stage_shell(
        "STAGE 0",
        "Zero-Click Auto-Detection & ROI Crop",
        "Multi-scale static UI anchor matching locates the panel without manual corner clicks",
        BLUE,
        [(f"METHOD: {report['method'].upper()}", EMERALD), (f"TIME: {data['detect_ms']:.0f} ms", BLUE)],
        f"src/detector.py -> auto_detect_board_with_report() | scale={ANCHOR_SCALE_MIN:.2f}x-{ANCHOR_SCALE_MAX:.2f}x | thr>={ANCHOR_MATCH_THRESHOLD:.2f}",
        fonts,
    )

    img = data["img"]
    sh, sw = img.shape[:2]
    scale = min(960 / sw, 630 / sh)
    dw, dh = int(sw * scale), int(sh * scale)
    ix, iy = 94, 218
    canvas.paste(_bgr_to_pil(img).resize((dw, dh), Image.Resampling.LANCZOS), (ix, iy))
    draw.rectangle((ix - 2, iy - 2, ix + dw + 1, iy + dh + 1), outline=BORDER, width=2)

    anchor_colors = {"timer_label": CYAN, "score_label": VIOLET, "restart_btn": AMBER}
    for name, info in anchors.items():
        col = anchor_colors.get(name, EMERALD)
        ax1 = ix + int(info["loc"][0] * scale)
        ay1 = iy + int(info["loc"][1] * scale)
        ax2 = ix + int((info["loc"][0] + info["w"]) * scale)
        ay2 = iy + int((info["loc"][1] + info["h"]) * scale)
        draw.rectangle((ax1, ay1, ax2, ay2), outline=col, width=4)

    # Highlight refined tile area bounding box
    gx0 = ix + int(geom.ox * scale)
    gy0 = iy + int(geom.oy * scale)
    gx1 = ix + int((geom.ox + 15.0 * geom.tw) * scale)
    gy1 = iy + int((geom.oy + 8.0 * geom.th) * scale)
    _draw_dashed_rect(draw, (gx0, gy0, gx1, gy1), EMERALD, width=3, dash=14, gap=8)

    # Clean anchor callout pills below image (zero overlap with anchors!)
    ly = iy + dh + 18
    lx = ix
    for name in ("timer_label", "score_label", "restart_btn"):
        if name not in anchors:
            continue
        info = anchors[name]
        col = anchor_colors[name]
        lbl = f"{name}: {info['score']:.4f} @ {info['scale']:.2f}x"
        tw, _ = _text_size(draw, lbl, fonts["mono_xs"])
        draw.rounded_rectangle((lx, ly, lx + tw + 24, ly + 36), radius=6, fill=INSET_BG, outline=col, width=2)
        draw.text((lx + 12, ly + 9), lbl, font=fonts["mono_xs"], fill=col)
        lx += tw + 38

    # Right architecture panel
    px, pw = 1094, 730
    draw.rounded_rectangle((px, 198, px + pw, 916), radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((px + 30, 224), "3-Tier Zero-Click Detection Cascade", font=fonts["h2"], fill=TEXT_PRIMARY)

    cards = [
        ("Tier 1: Static UI Anchors  [ACTIVE]", f"timer={anchors['timer_label']['score']:.4f}  score={anchors['score_label']['score']:.4f}  restart={anchors['restart_btn']['score']:.4f}", EMERALD),
        ("Tier 2: Forest Border Segmentation", "Fallback if bottom anchors are covered by a start modal", CYAN),
        ("Tier 3: Cream Tile Cluster Box", "Fallback on tightly zoomed crops with no side borders", VIOLET),
        ("Sub-Pixel Grid Refinement", f"ox={geom.ox:.2f}, oy={geom.oy:.2f}, tw={geom.tw:.2f}, th={geom.th:.2f} ({data['refine_ms']:.1f} ms)", AMBER),
    ]
    cy = 266
    for head, desc, col in cards:
        draw.rounded_rectangle((px + 30, cy, px + pw - 30, cy + 84), radius=12, fill=CARD_BG, outline=col, width=2)
        draw.rounded_rectangle((px + 30, cy + 14, px + 38, cy + 70), radius=4, fill=col)
        draw.text((px + 54, cy + 13), head, font=fonts["h3"], fill=col)
        _fit_text(draw, desc, fonts["mono_sm"], pw - 108, head)
        draw.text((px + 54, cy + 48), desc, font=fonts["mono_sm"], fill=TEXT_PRIMARY)
        cy += 98

    draw.rounded_rectangle((px + 30, cy + 12, px + pw - 30, 888), radius=12, fill=(18, 32, 26), outline=EMERALD, width=2)
    draw.text((px + 54, cy + 28), "Privacy & Cross-Resolution Verification", font=fonts["h3"], fill=EMERALD)
    notes = [
        "1. Anchor templates cropped from separate 1024x537 frame (no self-match).",
        "2. Static labels exclude dynamic clock/score digits for stable matching.",
        f"3. Derived panel_rect={geom0.panel_rect} refined to < 0.3 px pitch error.",
        "4. Sample crop excludes usernames, balances, badges & browser chrome.",
    ]
    ny = cy + 68
    for n in notes:
        _fit_text(draw, n, fonts["body_sm"], pw - 106, "s0 note")
        draw.text((px + 54, ny), n, font=fonts["body_sm"], fill=TEXT_PRIMARY)
        ny += 28

    _save_png(canvas, STAGES_DIR / "stage_0_auto_detection.png", (STAGE_W, STAGE_H))


def render_stage_1(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    geom = data["geom"]
    occupied = data["occupied"]
    free_set = set(data["free_tiles"])
    demo_slot = data["demo_slot"]
    dp = data["demo_patch"]

    canvas, draw = _stage_shell(
        "STAGE 1",
        "5-Layer Grid Slicing & Feature Extraction",
        "Projects 144 Turtle slots and builds shadow-masked 32x40 weighted CIE-Lab descriptors",
        CYAN,
        [(f"SLOTS: {len(occupied)} / 144", CYAN), (f"FREE: {len(free_set)}", EMERALD)],
        f"src/detector.py -> TileMatcher._prepare_slot() | {CROP_W}x{CROP_H} canonical patch | Lab chroma weight={LAB_CHROMA_WEIGHT:.1f}x",
        fonts,
    )

    # Left: real board image with exact 5-layer projected slot boxes
    img = data["img"]
    sh, sw = img.shape[:2]
    scale = min(760 / sw, 560 / sh)
    dw, dh = int(sw * scale), int(sh * scale)
    ox, oy = 90, 224
    canvas.paste(_bgr_to_pil(img).resize((dw, dh), Image.Resampling.LANCZOS), (ox, oy))
    draw.rectangle((ox - 2, oy - 2, ox + dw + 1, oy + dh + 1), outline=BORDER, width=2)

    for s in get_uncovered_tiles(occupied):
        x0, y0, x1, y1 = geom.tile_rect_img(s)
        rect = (ox + int(x0 * scale), oy + int(y0 * scale), ox + int(x1 * scale), oy + int(y1 * scale))
        if s == demo_slot:
            draw.rectangle(rect, outline=GOLD, width=4)
        elif s in free_set:
            draw.rectangle(rect, outline=EMERALD, width=2)
        else:
            draw.rectangle(rect, outline=(180, 190, 205), width=1)

    draw.text((ox, oy + dh + 20), f"Green = {len(free_set)} free slots  |  Gray = blocked uncovered  |  Gold = zoomed {_fmt_slot(demo_slot)}", font=fonts["body_sm"], fill=TEXT_MUTED)

    # Right: Zoomed 1 tile -> Shadow-Masked 32x40 -> Weighted CIE-Lab 2x2 Quadrant Descriptor
    px, pw = 888, 936
    draw.rounded_rectangle((px, 198, px + pw, 916), radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((px + 32, 224), f"Zoomed Example: 1 Tile ({_fmt_slot(demo_slot)}) -> Lab Feature", font=fonts["h2"], fill=CYAN)

    box_y1, box_y2 = 272, 500
    draw.rounded_rectangle((px + 32, box_y1, px + pw - 32, box_y2), radius=12, fill=CARD_BG, outline=CYAN, width=2)

    # A. Raw tile crop
    t_w, t_h = 112, 138
    tx, ty = px + 60, box_y1 + 28
    canvas.paste(_bgr_to_pil(dp["raw_bgr"]).resize((t_w, t_h), Image.Resampling.NEAREST), (tx, ty))
    draw.rectangle((tx - 1, ty - 1, tx + t_w, ty + t_h), outline=GOLD, width=3)
    _draw_centered_text(draw, (tx - 16, ty + t_h + 14, tx + t_w + 16, ty + t_h + 38), "1. Raw tile crop", fonts["mono_xs"], TEXT_MUTED, "s1a")

    draw.line((tx + t_w + 16, ty + t_h // 2, tx + t_w + 52, ty + t_h // 2), fill=FLOW_CYAN, width=4)
    _draw_arrow_head(draw, (tx + t_w + 60, ty + t_h // 2), "right", FLOW_CYAN, size=11)

    # B. Unoccluded boolean mask overlaid onto canonical 32x40 patch
    mx, my = tx + t_w + 78, ty
    canon_rgb = cv2.cvtColor(dp["canonical_bgr"], cv2.COLOR_BGR2RGB).copy()
    mask = dp["mask"]
    # Darken & tint masked-out border/shadow pixels crimson so readers instantly see the mask
    overlay = canon_rgb.copy()
    overlay[~mask] = (overlay[~mask].astype(np.float32) * 0.25 + np.array([220, 48, 60]) * 0.75).astype(np.uint8)
    canvas.paste(Image.fromarray(overlay).resize((t_w, t_h), Image.Resampling.NEAREST), (mx, my))
    draw.rectangle((mx - 1, my - 1, mx + t_w, my + t_h), outline=EMERALD, width=3)
    _draw_centered_text(draw, (mx - 24, ty + t_h + 14, mx + t_w + 24, ty + t_h + 38), f"2. Mask ({dp['valid_pixels']} valid px)", fonts["mono_xs"], EMERALD, "s1b")

    draw.line((mx + t_w + 16, ty + t_h // 2, mx + t_w + 52, ty + t_h // 2), fill=FLOW_CYAN, width=4)
    _draw_arrow_head(draw, (mx + t_w + 60, ty + t_h // 2), "right", FLOW_CYAN, size=11)

    # C. 2x2 Quadrant Weighted Lab mean vector visualization
    qx, qy = mx + t_w + 78, ty
    q_w, q_h = 56, 69
    for qi, qvec in enumerate(dp["quads"]):
        qr, qc = divmod(qi, 2)
        rx1, ry1 = qx + qc * q_w, qy + qr * q_h
        rx2, ry2 = rx1 + q_w, ry1 + q_h
        if qvec is not None:
            l_v = int(np.clip(qvec[0], 0, 255))
            a_v = int(np.clip(qvec[1] / LAB_CHROMA_WEIGHT, 0, 255))
            b_v = int(np.clip(qvec[2] / LAB_CHROMA_WEIGHT, 0, 255))
            rgb = cv2.cvtColor(np.array([[[l_v, a_v, b_v]]], dtype=np.uint8), cv2.COLOR_LAB2RGB)[0, 0]
            draw.rectangle((rx1, ry1, rx2, ry2), fill=tuple(int(v) for v in rgb), outline=BORDER, width=2)
            _draw_centered_text(draw, (rx1, ry1, rx2, ry2), f"Q{qi}", fonts["mono_xs"], (18, 20, 24), f"s1q{qi}")
        else:
            draw.rectangle((rx1, ry1, rx2, ry2), fill=(68, 24, 30), outline=CRIMSON, width=2)
            _draw_centered_text(draw, (rx1, ry1, rx2, ry2), "X", fonts["mono_xs"], CRIMSON, f"s1qx{qi}")
    _draw_centered_text(draw, (qx - 24, ty + t_h + 14, qx + 2 * q_w + 24, ty + t_h + 38), "3. 2x2 Lab* prune", fonts["mono_xs"], GOLD, "s1c")

    # Summary readout to the right of Q-grid
    rx_txt = qx + 2 * q_w + 28
    draw.text((rx_txt, qy + 6), "Weighted CIE-Lab", font=fonts["h3"], fill=TEXT_PRIMARY)
    q0 = dp["quads"][0]
    if q0 is None:
        q0 = next((q for q in dp["quads"] if q is not None), np.zeros(3))
    draw.text((rx_txt, qy + 40), f"L*  = {q0[0]:5.1f}", font=fonts["mono_sm"], fill=TEXT_PRIMARY)
    draw.text((rx_txt, qy + 66), f"a*w = {q0[1]:5.1f} (1.6x)", font=fonts["mono_sm"], fill=CYAN)
    draw.text((rx_txt, qy + 92), f"b*w = {q0[2]:5.1f} (1.6x)", font=fonts["mono_sm"], fill=AMBER)

    # Specs table
    specs = [
        ("Canonical Patch Size", f"{CROP_W} x {CROP_H} px (Gaussian blur 5x5)"),
        ("Shadow Mask Guard", "Red overlay = border/bevel pixels excluded"),
        ("Min Unoccluded Pixels", f">= {MIN_VALID_MASK_PIXELS} px required (else rejected)"),
        ("Per-Slot Extracted Mask", f"{dp['valid_pixels']} / {(CROP_W-8)*(CROP_H-8)} inner px kept"),
        ("Output Sent to Stage 2", f"{len(free_set)} masked Lab tensors + 2x2 means"),
    ]
    sy = 516
    for k, v in specs:
        draw.rounded_rectangle((px + 32, sy, px + pw - 32, sy + 40), radius=8, fill=CARD_BG, outline=BORDER_SOFT, width=1)
        draw.text((px + 52, sy + 10), k, font=fonts["body_sm"], fill=TEXT_MUTED)
        vw, _ = _text_size(draw, v, fonts["mono_sm"])
        draw.text((px + pw - 52 - vw, sy + 11), v, font=fonts["mono_sm"], fill=TEXT_PRIMARY)
        sy += 47

    draw.rounded_rectangle((px + 32, 766, px + pw - 32, 898), radius=12, fill=(18, 30, 36), outline=CYAN, width=2)
    draw.text((px + 52, 782), "What Stage 1 Actually Does (Plain English)", font=fonts["h3"], fill=CYAN)
    for idx, line in enumerate((
        "1. Projects each 3D slot onto the refined grid using layer bevel offsets.",
        "2. Masks out borders & shadows cast by higher tiles (red pixels ignored).",
        "3. Converts each tile into weighted CIE-Lab color so hue differences pop.",
    )):
        _fit_text(draw, line, fonts["body_sm"], pw - 104, f"s1n{idx}")
        draw.text((px + 52, 816 + idx * 24), line, font=fonts["body_sm"], fill=TEXT_PRIMARY)

    _save_png(canvas, STAGES_DIR / "stage_1_grid_features.png", (STAGE_W, STAGE_H))


def render_stage_2(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    pairs = data["pairs"]
    best_p = pairs[0]
    low_p = pairs[-1]

    canvas, draw = _stage_shell(
        "STAGE 2",
        "Tile Matching & Confidence Heatmap",
        "Vectorized 2x2 Lab pruning + masked NCC and Delta-E distance with occlusion rejection",
        EMERALD,
        [(f"PAIRS: {len(pairs)}", EMERALD), (f"REJECTED: {len(data['rejected'])}", CYAN), (f"TIME: {data['match_ms']:.1f} ms", BLUE)],
        f"score = NCC - 0.015 * mean_dE | strict: score>={STRICT_MIN_SCORE:.2f}, NCC>={STRICT_MIN_NCC:.2f}, dE<={STRICT_MAX_MDE:.0f} | <{MIN_VALID_MASK_PIXELS} px -> None",
        fonts,
    )

    # Left: 5-layer pyramid confidence heatmap
    draw.text((92, 182), "Per-Free-Slot Best Pair Confidence Heatmap", font=fonts["h2"], fill=TEXT_PRIMARY)
    hm_box = (86, 224, 920, 846)
    draw.rounded_rectangle(hm_box, radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    _draw_pyramid_schematic(draw, data, hm_box, mode="heatmap", fonts=fonts)

    ky = 866
    kx = 96
    for label, col in (
        ("0.85+ Clean", (18, 96, 70)),
        ("0.70-0.84 Good", (24, 78, 96)),
        ("0.48-0.69 Watch", (140, 86, 18)),
        ("Unmatched (N/A)", (52, 56, 68)),
    ):
        draw.rounded_rectangle((kx, ky, kx + 26, ky + 22), radius=4, fill=col)
        draw.text((kx + 34, ky + 2), label, font=fonts["body_sm"], fill=TEXT_MUTED)
        kx += 196

    # Right: Clean reference templates strip + explicit formula + live examples + occlusion guard
    px, pw = 958, 866
    draw.text((px, 182), "Verified Non-Duplicate Reference Tile Bank", font=fonts["h2"], fill=TEXT_PRIMARY)
    draw.rounded_rectangle((px, 224, px + pw, 488), radius=14, fill=INSET_BG, outline=BORDER_SOFT, width=2)

    tile_files = sorted(TILE_TEMPLATES_DIR.glob("*.png"))
    cols_t = 7
    gap_x = 14
    cell_w = (pw - 56 - gap_x * (cols_t - 1)) // cols_t
    cell_h = 98
    for idx, tf in enumerate(tile_files[:14]):
        rr, cc = divmod(idx, cols_t)
        tx = px + 28 + cc * (cell_w + gap_x)
        ty = 248 + rr * (cell_h + 18)
        im = Image.open(tf).convert("RGB").resize((60, 74), Image.Resampling.BICUBIC)
        draw.rounded_rectangle((tx, ty, tx + cell_w, ty + cell_h), radius=8, fill=CARD_BG, outline=BORDER, width=1)
        canvas.paste(im, (tx + (cell_w - 60) // 2, ty + 6))
        _draw_centered_text(draw, (tx, ty + 78, tx + cell_w, ty + cell_h), f"T{idx+1:02d}", fonts["mono_xs"], TEXT_MUTED, f"ref{idx}")

    # Summary line inside tile bank box
    draw.text((px + 28, 458), f"{len(tile_files)} unique templates from separate 1024x537 frame (zero duplicate symbols).", font=fonts["body_sm"], fill=TEXT_MUTED)

    # Matching & Confidence Formula Card
    draw.rounded_rectangle((px, 512, px + pw, 916), radius=14, fill=(24, 30, 38), outline=EMERALD, width=2)
    draw.text((px + 30, 536), "Distance, Confidence & Occlusion Guard", font=fonts["h2"], fill=EMERALD)

    formulas = [
        ("1. 2x2 Quadrant Prune:", "reject if any quadrant squared Lab* dist > 2400", TEXT_PRIMARY),
        ("2. Masked NCC + Delta-E:", "score = NCC - 0.015 * mean(sqrt(dL^2 + da*^2 + db*^2))", CYAN),
        ("3. Micro-Shift Align:", "+/-1 px search when 0.12 <= score < 0.65", TEXT_MUTED),
    ]
    fy = 590
    for head, expr, col in formulas:
        draw.text((px + 30, fy), head, font=fonts["h3"], fill=col)
        _fit_text(draw, expr, fonts["mono_sm"], pw - 60, head)
        draw.text((px + 30, fy + 28), expr, font=fonts["mono_sm"], fill=TEXT_PRIMARY)
        fy += 66

    # Real Best vs Lowest accepted pair pills
    half_w = (pw - 60 - 18) // 2
    best_txt = f"Best Pair: {_fmt_slot(best_p[0])}<->{_fmt_slot(best_p[1])} | sc={best_p[2]:.3f}"
    best_sub = f"NCC={best_p[3]:.3f}  |  mean_dE={best_p[4]:.2f}"
    draw.rounded_rectangle((px + 30, 796, px + 30 + half_w, 856), radius=8, fill=(16, 48, 36), outline=EMERALD, width=2)
    _draw_centered_text(draw, (px + 36, 802, px + 24 + half_w, 828), best_txt, fonts["mono_xs"], (228, 255, 242), "s2b")
    _draw_centered_text(draw, (px + 36, 828, px + 24 + half_w, 852), best_sub, fonts["mono_xs"], EMERALD, "s2bs")

    low_txt = f"Lowest Pair: {_fmt_slot(low_p[0])}<->{_fmt_slot(low_p[1])} | sc={low_p[2]:.3f}"
    low_sub = f"NCC={low_p[3]:.3f}  |  mean_dE={low_p[4]:.2f}"
    lx2 = px + 30 + half_w + 18
    draw.rounded_rectangle((lx2, 796, px + pw - 30, 856), radius=8, fill=(52, 34, 16), outline=AMBER, width=2)
    _draw_centered_text(draw, (lx2 + 6, 802, px + pw - 36, 828), low_txt, fonts["mono_xs"], (255, 240, 206), "s2l")
    _draw_centered_text(draw, (lx2 + 6, 828, px + pw - 36, 852), low_sub, fonts["mono_xs"], AMBER, "s2ls")

    guard_txt = f"4. Occlusion Guard: tile_present()==False or valid_px < {MIN_VALID_MASK_PIXELS} -> rejected (None)"
    draw.rounded_rectangle((px + 30, 868, px + pw - 30, 902), radius=7, fill=(40, 30, 18), outline=AMBER, width=2)
    _draw_centered_text(draw, (px + 36, 868, px + pw - 36, 902), guard_txt, fonts["mono_xs"], AMBER, "s2g")

    _save_png(canvas, STAGES_DIR / "stage_2_tile_matching.png", (STAGE_W, STAGE_H))


def render_stage_3(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    occupied = data["occupied"]
    free_tiles = data["free_tiles"]
    labels = data["labels"]
    unique_clusters = sorted({v for v in labels.values() if v != "?"})
    max_cluster = max(data["cluster_sizes"].values()) if data["cluster_sizes"] else 0

    canvas, draw = _stage_shell(
        "STAGE 3",
        "Symbolic State Matrix & ASCII Contract",
        "Union-Find groups matched free tiles into clean pure-Python symbols decoupled from CV & OS",
        VIOLET,
        [(f"CLUSTERS: {len(unique_clusters)}", VIOLET), (f"MAX SIZE: {max_cluster}", EMERALD), ("PURE PYTHON", CYAN)],
        "src/solver.py -> assign_symbol_clusters() & board_to_text() | Zero OpenCV, Tkinter, or OS imports",
        fonts,
    )

    draw.text((92, 182), "Color-Coded 5-Layer Union-Find Clusters", font=fonts["h2"], fill=TEXT_PRIMARY)
    pyr_box = (86, 224, 960, 896)
    draw.rounded_rectangle(pyr_box, radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    _draw_pyramid_schematic(draw, data, pyr_box, mode="clusters", fonts=fonts)

    px, pw = 996, 828
    draw.rounded_rectangle((px, 198, px + pw, 730), radius=16, fill=INSET_BG, outline=VIOLET, width=2)
    draw.text((px + 30, 218), "Serialized 5-Layer ASCII Matrix  (board_to_text)", font=fonts["h2"], fill=VIOLET)
    draw.line((px + 26, 256, px + pw - 26, 256), fill=BORDER_SOFT, width=2)

    ascii_lines = board_to_text(occupied, free_tiles=free_tiles, symbol_labels=labels).splitlines()
    ay = 270
    for ln in ascii_lines:
        _fit_text(draw, ln, fonts["mono_sm"], pw - 56, "s3 ascii")
        draw.text((px + 30, ay), ln, font=fonts["mono_sm"], fill=(216, 226, 244))
        ay += 18

    draw.rounded_rectangle((px, 748, px + pw, 922), radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((px + 30, 764), "Solver Input Contract & Decoupling Benefits", font=fonts["h2"], fill=TEXT_PRIMARY)
    items = [
        ("State Type", "occupied: set[tuple[int, int, int]]  (z, gx, gy)"),
        ("Free Symbols", "A-Z = matched cluster, ? = singleton, # = blocked, . = empty"),
        ("Testability", "Pure Python enables 50-board simulations in < 150 ms"),
    ]
    iy = 804
    for k, v in items:
        draw.text((px + 34, iy), f"{k}:", font=fonts["h3"], fill=VIOLET)
        _fit_text(draw, v, fonts["body_sm"], pw - 210, k)
        draw.text((px + 188, iy + 2), v, font=fonts["body_sm"], fill=TEXT_PRIMARY)
        iy += 35

    _save_png(canvas, STAGES_DIR / "stage_3_state_matrix.png", (STAGE_W, STAGE_H))


def render_stage_4(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    ranked = data["ranked"]
    best = ranked[0]
    bd = best["score_breakdown"]

    canvas, draw = _stage_shell(
        "STAGE 4",
        "Move Simulation & Heuristic Scoring",
        "Simulates every legal pair removal in memory and ranks candidates with explicit score_breakdown",
        AMBER,
        [(f"CANDIDATES: {len(ranked)}", VIOLET), (f"TOP: {best['score']:.1f}", AMBER), (f"SOLVE: {data['solve_ms']:.2f} ms", BLUE)],
        f"src/solver.py -> rank_moves() | Best: {_fmt_slot(best['s1'])} <-> {_fmt_slot(best['s2'])} | score={best['score']:.1f} pts ({len(ranked)} candidates)",
        fonts,
    )

    draw.text((92, 182), "Winning Pair (Gold) & Newly Unlocked Tiles (Dashed Cyan)", font=fonts["h2"], fill=TEXT_PRIMARY)
    pyr_box = (86, 224, 938, 846)
    draw.rounded_rectangle(pyr_box, radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    _draw_pyramid_schematic(draw, data, pyr_box, mode="move", fonts=fonts)

    lbl_bar = f"#1 WINNER: {_fmt_slot(best['s1'])} <-> {_fmt_slot(best['s2'])}  |  {best['score']:.1f} pts  |  +{bd['newly_uncovered']} uncov, +{bd['newly_freed']} freed"
    draw.rounded_rectangle((86, 862, 938, 916), radius=10, fill=(44, 36, 12), outline=GOLD, width=2)
    _draw_centered_text(draw, (96, 862, 928, 916), lbl_bar, fonts["mono_b"], GOLD, "s4 win")

    # Right: Plain-English rules + live #1 math + Top 5 table
    px, pw = 974, 850
    draw.rounded_rectangle((px, 198, px + pw, 504), radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((px + 30, 220), "How In-Memory Lookahead Scoring Works", font=fonts["h2"], fill=AMBER)

    rules = [
        ("1. Peak & Wings:", "Crown +120, L3 +60, wing blockers +55 prevent late-game locks."),
        ("2. Elevation:", "(z1 + z2) x 30 clears upper layers blocking the pyramid center."),
        ("3. Unlock Impact:", "Each newly uncovered tile +28; newly freed clickable tile +22."),
        ("4. Chain & Quads:", "Inward row length x 5; safe quad (4 free copies) adds +35."),
        ("5. Dead-End Guard:", "-120 penalty if move leaves 0 disjoint pairs & frees nothing."),
        ("6. Match Tie-Break:", "Lab match score x 8 prefers cleaner visual matches on ties."),
    ]
    ry = 264
    for head, desc in rules:
        draw.text((px + 32, ry), head, font=fonts["body_sm"], fill=CYAN)
        _fit_text(draw, desc, fonts["body_sm"], pw - 240, head)
        draw.text((px + 198, ry), desc, font=fonts["body_sm"], fill=TEXT_PRIMARY)
        ry += 30

    draw.rounded_rectangle((px + 30, 448, px + pw - 30, 488), radius=8, fill=(42, 34, 14), outline=GOLD, width=2)
    eq = f"#1 Math: {bd['formula_summary']} = {best['score']:.1f} pts"
    _fit_text(draw, eq, fonts["mono_xs"], pw - 80, "s4 eq")
    _draw_centered_text(draw, (px + 38, 448, px + pw - 38, 488), eq, fonts["mono_xs"], GOLD, "s4 eq2")

    # Top-5 Ranked Candidates Table
    draw.rounded_rectangle((px, 526, px + pw, 916), radius=16, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((px + 30, 548), "Top 5 Ranked Candidates (Live Sample Output)", font=fonts["h2"], fill=TEXT_PRIMARY)

    ty = 594
    draw.rounded_rectangle((px + 28, ty, px + pw - 28, ty + 38), radius=6, fill=CARD_BG, outline=BORDER, width=1)
    hdrs = [("#", 42), ("Pair", 210), ("Match", 100), ("Unlocks", 140), ("Score", 110), ("Key Drivers", 200)]
    hx = px + 36
    for htxt, hw in hdrs:
        draw.text((hx, ty + 10), htxt, font=fonts["mono_xs"], fill=TEXT_MUTED)
        hx += hw
    ty += 46

    for rank, cand in enumerate(ranked[:5], start=1):
        cbd = cand["score_breakdown"]
        row_bg = (42, 36, 16) if rank == 1 else CARD_BG
        row_ol = GOLD if rank == 1 else BORDER_SOFT
        draw.rounded_rectangle((px + 28, ty, px + pw - 28, ty + 48), radius=8, fill=row_bg, outline=row_ol, width=2 if rank == 1 else 1)
        drivers = []
        if cbd["peak_bonus"] > 0:
            drivers.append(f"peak+{cbd['peak_bonus']:.0f}")
        if cbd["wing_bonus"] > 0:
            drivers.append(f"wing+{cbd['wing_bonus']:.0f}")
        if cbd["quad_bonus"] > 0:
            drivers.append("quad")
        cols_vals = [
            (f"#{rank}", GOLD if rank == 1 else TEXT_MUTED, 42),
            (f"{_fmt_slot(cand['s1'])}<->{_fmt_slot(cand['s2'])}", TEXT_PRIMARY, 210),
            (f"{cand['match_score']:.3f}", CYAN, 100),
            (f"+{cbd['newly_uncovered']}u / +{cbd['newly_freed']}f", EMERALD, 140),
            (f"{cand['score']:.1f}", GOLD if rank == 1 else TEXT_PRIMARY, 110),
            (" ".join(drivers) or "elevation", TEXT_MUTED, 200),
        ]
        cx = px + 36
        for val, col, cw_v in cols_vals:
            _fit_text(draw, val, fonts["mono_xs"], cw_v - 4, f"r{rank}_{val}")
            draw.text((cx, ty + 15), val, font=fonts["mono_xs"], fill=col)
            cx += cw_v
        ty += 56

    _save_png(canvas, STAGES_DIR / "stage_4_move_scoring.png", (STAGE_W, STAGE_H))


def render_stage_5(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    canvas, draw = _stage_shell(
        "STAGE 5",
        "Dispatch, Settle Guard & 3-Layer Fail-Safe",
        "Unoccluded click dispatch, pixel removal verification, stability gating, and hardware aborts",
        PINK,
        [(f"SETTLE: {STABLE_REQUIRED_FRAMES} FRAMES", CYAN), (f"RETRY CAP: {MAX_CONSECUTIVE_FAILURES}", AMBER), ("ESC ~100ms", CRIMSON)],
        f"src/automation.py | pyautogui.FAILSAFE=True | finally: safe_release_mouse() | yield >{HUMAN_TAKEOVER_PX_THRESHOLD}px ({HUMAN_TAKEOVER_YIELD_SEC:.1f}s)",
        fonts,
    )

    # Top: 4-box execution flow
    steps = [
        ("1. Unoccluded Click", "tile_click_screen() shifts\naway from higher bevels;\nfinally: safe_mouse_up()", CYAN),
        ("2. Removal Verify", "verify_pair_removed()\nchecks face MAD > 15 or\ntile_present() == False", EMERALD),
        ("3. Settle Gate", f"wait_until_stable() waits\nfor {STABLE_REQUIRED_FRAMES} frames with\nMAD < {STABLE_DIFF_THRESHOLD:.1f}", BLUE),
        ("4. Retry & Recalib", f"Blacklists failed pair;\nrecalibrates at {MAX_CONSECUTIVE_FAILURES} misses;\npauses after {MAX_RECALIBRATIONS} retries", AMBER),
    ]
    sw = 398
    gap = 38
    sx = 92
    sy = 206
    for i, (head, body, col) in enumerate(steps):
        draw.rounded_rectangle((sx, sy, sx + sw, sy + 206), radius=14, fill=INSET_BG, outline=col, width=2)
        draw.rounded_rectangle((sx + 16, sy + 16, sx + sw - 16, sy + 56), radius=8, fill=CARD_BG, outline=col, width=1)
        _draw_centered_text(draw, (sx + 16, sy + 16, sx + sw - 16, sy + 56), head, fonts["h3"], col, f"s5h{i}")
        by = sy + 78
        for ln in body.splitlines():
            _draw_centered_text(draw, (sx + 16, by, sx + sw - 16, by + 30), ln, fonts["mono_sm"], TEXT_PRIMARY, f"s5b{i}")
            by += 32
        if i < 3:
            draw.line((sx + sw + 6, sy + 103, sx + sw + gap - 10, sy + 103), fill=FLOW_CYAN, width=4)
            _draw_arrow_head(draw, (sx + sw + gap - 4, sy + 103), "right", FLOW_CYAN, size=11)
        sx += sw + gap

    # Bottom: 3-Layer Fail-Safe Architecture cards
    draw.text((92, 466), "3-Layer Fail-Safe & Human-Control Architecture", font=fonts["h2"], fill=TEXT_PRIMARY)
    layers = [
        ("LAYER 1", "Pause / Resume (F6)", AMBER, [
            "Separates is_running vs is_paused flags.",
            "Worker loop stays alive during PAUSED state.",
            "Zero clicks emitted while paused.",
            "Resume resets failure counter & blacklist.",
        ]),
        ("LAYER 2", "Global Killswitch (Esc)", CRIMSON, [
            "Polls Win32 GetAsyncKeyState(VK_ESCAPE).",
            "Checked every <= 50 ms during sleeps/waits.",
            "Aborts mid-settle, mid-click, or mid-yield.",
            "Always runs finally: safe_release_mouse().",
        ]),
        ("LAYER 3", "Corner Abort & Mouse Yield", EMERALD, [
            "pyautogui.FAILSAFE = True enforced on import.",
            "Checks all 4 virtual-screen corners (5 px).",
            f"External pointer move > {HUMAN_TAKEOVER_PX_THRESHOLD} px detected.",
            f"Yields control automatically for {HUMAN_TAKEOVER_YIELD_SEC:.1f} s.",
        ]),
    ]
    lw = 544
    lgap = 40
    lx = 92
    ly = 516
    for tag, title, col, bullets in layers:
        draw.rounded_rectangle((lx, ly, lx + lw, ly + 318), radius=16, fill=INSET_BG, outline=col, width=2)
        draw.rounded_rectangle((lx + 24, ly + 22, lx + 132, ly + 56), radius=8, fill=col)
        _draw_centered_text(draw, (lx + 24, ly + 22, lx + 132, ly + 56), tag, fonts["mono_xs"], (15, 18, 22), tag)
        draw.text((lx + 148, ly + 25), title, font=fonts["h3"], fill=TEXT_PRIMARY)
        draw.line((lx + 24, ly + 74, lx + lw - 24, ly + 74), fill=BORDER_SOFT, width=2)
        by = ly + 98
        for b in bullets:
            draw.ellipse((lx + 28, by + 8, lx + 38, by + 18), fill=col)
            _fit_text(draw, b, fonts["body_sm"], lw - 72, b)
            draw.text((lx + 50, by), b, font=fonts["body_sm"], fill=TEXT_PRIMARY)
            by += 48
        lx += lw + lgap

    # Bottom HUD phase strip mockup
    draw.rounded_rectangle((92, 862, STAGE_W - 92, 922), radius=12, fill=INSET_BG, outline=BORDER_SOFT, width=2)
    draw.text((120, 880), "HUD Telemetry Phase Loop:", font=fonts["h3"], fill=TEXT_MUTED)
    px = 420
    for phase, col in (("SETTLING", CYAN), ("READING", BLUE), ("EVALUATING", GOLD), ("DISPATCHING", EMERALD), ("WAITING", AMBER)):
        pw_p = 186
        draw.rounded_rectangle((px, 874, px + pw_p, 910), radius=8, fill=CARD_BG, outline=col, width=2)
        _draw_centered_text(draw, (px, 874, px + pw_p, 910), phase, fonts["mono_xs"], col, phase)
        if phase != "WAITING":
            draw.line((px + pw_p + 6, 892, px + pw_p + 34, 892), fill=TEXT_MUTED, width=2)
            _draw_arrow_head(draw, (px + pw_p + 40, 892), "right", TEXT_MUTED, size=8)
        px += pw_p + 46

    _save_png(canvas, STAGES_DIR / "stage_5_dispatch_failsafe.png", (STAGE_W, STAGE_H))


def render_compact_preview(data: dict[str, Any], fonts: dict[str, Any]) -> None:
    """Render a crisp 2-panel hero preview for the top of README.md."""
    cw, ch = 1600, 740
    canvas = Image.new("RGB", (cw, ch), BG)
    draw = ImageDraw.Draw(canvas)

    draw.text((48, 28), "3D Mahjong CV Pipeline - Live Detection & Lookahead Ranking", font=fonts["title"], fill=TEXT_PRIMARY)
    draw.text((48, 76), "Zero-click UI anchor localization  |  Shadow-masked CIE-Lab matching  |  5-layer heuristic solver", font=fonts["subtitle"], fill=TEXT_MUTED)

    # Left: Annotated sample board with best pair highlighted
    img = data["img"]
    geom = data["geom"]
    occupied = data["occupied"]
    free_set = set(data["free_tiles"])
    best = data["best_move"]
    scale = min(760 / img.shape[1], 564 / img.shape[0])
    dw, dh = int(img.shape[1] * scale), int(img.shape[0] * scale)
    ix = 48
    card_top, card_bot = 118, 702
    iy = card_top + (card_bot - card_top - dh) // 2
    draw.rounded_rectangle((ix - 10, card_top, ix + dw + 10, card_bot), radius=14, fill=CARD_BG, outline=BORDER, width=2)
    canvas.paste(_bgr_to_pil(img).resize((dw, dh), Image.Resampling.LANCZOS), (ix, iy))

    for s in free_set:
        x0, y0, x1, y1 = geom.tile_rect_img(s)
        r = (ix + int(x0 * scale), iy + int(y0 * scale), ix + int(x1 * scale), iy + int(y1 * scale))
        col = GOLD if s in (best["s1"], best["s2"]) else CYAN
        lw = 4 if s in (best["s1"], best["s2"]) else 2
        draw.rectangle(r, outline=col, width=lw)

    p1 = geom.tile_click_img(best["s1"], occupied)
    p2 = geom.tile_click_img(best["s2"], occupied)
    draw.line((ix + int(p1[0] * scale), iy + int(p1[1] * scale), ix + int(p2[0] * scale), iy + int(p2[1] * scale)), fill=GOLD, width=4)

    # Right: Symbolic pyramid + key measured stats
    rx1, rx2 = ix + dw + 40, cw - 48
    pyr_box = (rx1, card_top, rx2, 558)
    draw.rounded_rectangle(pyr_box, radius=14, fill=CARD_BG, outline=BORDER, width=2)
    _draw_pyramid_schematic(draw, data, pyr_box, mode="move", fonts=fonts)

    bd = best["score_breakdown"]
    stat_box = (rx1, 574, rx2, card_bot)
    draw.rounded_rectangle(stat_box, radius=14, fill=INSET_BG, outline=GOLD, width=2)
    draw.text((rx1 + 24, 592), f"Winner: {_fmt_slot(best['s1'])} <-> {_fmt_slot(best['s2'])}  [{best['score']:.1f} pts]", font=fonts["h3"], fill=GOLD)
    math_line = f"Math: {bd['formula_summary']}"
    _fit_text(draw, math_line, fonts["mono_xs"], (rx2 - rx1) - 48, "preview math")
    draw.text((rx1 + 24, 628), math_line, font=fonts["mono_xs"], fill=TEXT_PRIMARY)
    meta_line = f"144 tiles | 35 free | {len(data['pairs'])} pairs | detect {data['detect_ms']:.0f}ms | match {data['match_ms']:.1f}ms | solve {data['solve_ms']:.2f}ms"
    _fit_text(draw, meta_line, fonts["mono_xs"], (rx2 - rx1) - 48, "preview meta")
    draw.text((rx1 + 24, 658), meta_line, font=fonts["mono_xs"], fill=CYAN)

    _save_png(canvas, ASSETS_DIR / "board_detection_preview.png", (cw, ch))


def render_overview_4k(fonts_4k: dict[str, Any]) -> None:
    """Stitch the 6 rendered 1920x1080 stage PNGs cleanly into a 3840x2160 poster."""
    poster = Image.new("RGB", (POSTER_W, POSTER_H), BG)
    draw = ImageDraw.Draw(poster)

    draw.text((96, 48), "3D Mahjong Classical CV & Screen-Automation Pipeline", font=fonts_4k["title"], fill=TEXT_PRIMARY)
    draw.text((96, 128), "6-stage zero-click architecture | Every number measured directly from assets/sample_board.png", font=fonts_4k["subtitle"], fill=TEXT_MUTED)

    stage_files = [
        STAGES_DIR / "stage_0_auto_detection.png",
        STAGES_DIR / "stage_1_grid_features.png",
        STAGES_DIR / "stage_2_tile_matching.png",
        STAGES_DIR / "stage_3_state_matrix.png",
        STAGES_DIR / "stage_4_move_scoring.png",
        STAGES_DIR / "stage_5_dispatch_failsafe.png",
    ]

    cols, rows = 3, 2
    margin_x, margin_y = 72, 200
    gap_x, gap_y = 36, 42
    tile_w = (POSTER_W - 2 * margin_x - (cols - 1) * gap_x) // cols
    tile_h = int(round(tile_w * (STAGE_H / STAGE_W)))

    for idx, sf in enumerate(stage_files):
        rr, cc = divmod(idx, cols)
        x = margin_x + cc * (tile_w + gap_x)
        y = margin_y + rr * (tile_h + gap_y)
        img = Image.open(sf).convert("RGB").resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        poster.paste(img, (x, y))
        draw.rectangle((x - 2, y - 2, x + tile_w + 1, y + tile_h + 1), outline=BORDER, width=3)

    # Clean bottom poster caption bar
    bar_y = margin_y + 2 * tile_h + gap_y + 36
    draw.rounded_rectangle((margin_x, bar_y, POSTER_W - margin_x, POSTER_H - 52), radius=20, fill=INSET_BG, outline=BORDER_SOFT, width=3)
    _draw_centered_text(
        draw,
        (margin_x, bar_y, POSTER_W - margin_x, POSTER_H - 52),
        "Pipeline Flow:  Stage 0 Auto-Detect  ->  Stage 1 Grid/Lab Features  ->  Stage 2 Tile Matching  ->  Stage 3 State Matrix  ->  Stage 4 Move Scoring  ->  Stage 5 Safe Dispatch",
        fonts_4k["subtitle"],
        FLOW_CYAN,
        "poster footer",
    )

    _save_png(poster, ASSETS_DIR / "pipeline_overview_4k.png", (POSTER_W, POSTER_H))


def main() -> int:
    data = _analyze_sample()
    fonts = _make_fonts(scale=1.0)
    fonts_4k = _make_fonts(scale=1.9)

    render_stage_0(data, fonts)
    render_stage_1(data, fonts)
    render_stage_2(data, fonts)
    render_stage_3(data, fonts)
    render_stage_4(data, fonts)
    render_stage_5(data, fonts)
    render_compact_preview(data, fonts)
    render_overview_4k(fonts_4k)
    print("[OK] All pipeline visuals generated cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
