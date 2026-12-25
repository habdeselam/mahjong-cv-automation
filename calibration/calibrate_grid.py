"""Optional calibration helper: zero-click auto-detection default, 2-point manual fallback.

Usage:
    python -m calibration.calibrate_grid --auto
    python -m calibration.calibrate_grid --manual
"""

from __future__ import annotations

import argparse

import pyautogui

from src.board_layout import BoardGeometry, get_free_tiles
from src.config import RATIO_OX, RATIO_OY, RATIO_TH, RATIO_TW, load_settings, save_settings
from src.detector import BoardDetector, ScreenCapturer, detect_occupancy
from src.solver import board_to_text


def compute_geometry_from_corners(
    p1: tuple[float, float],
    p2: tuple[float, float],
    screen_origin: tuple[int, int] = (0, 0),
) -> BoardGeometry:
    """Derive BoardGeometry from Layer-0 tile centers (0, 2, 0) and (0, 24, 14).

    In half-grid coordinates, gx spans 2..24 (11 tile pitches horizontally)
    and gy spans 0..14 (7 tile pitches vertically).
    """
    x1, x2 = min(float(p1[0]), float(p2[0])), max(float(p1[0]), float(p2[0]))
    y1, y2 = min(float(p1[1]), float(p2[1])), max(float(p1[1]), float(p2[1]))
    if (x2 - x1) < 55.0 or (y2 - y1) < 35.0:
        raise ValueError("Selected corner points must span a non-trivial board region.")

    tw = (x2 - x1) / 11.0
    th = (y2 - y1) / 7.0
    # Tile (0, 2, 0) center is at ox + 1.5*tw, oy + 0.5*th
    ox = x1 - 1.5 * tw
    oy = y1 - 0.5 * th
    pw = tw / RATIO_TW
    ph = th / RATIO_TH
    px0 = int(round(ox - RATIO_OX * pw))
    py0 = int(round(oy - RATIO_OY * ph))
    px1 = int(round(px0 + pw))
    py1 = int(round(py0 + ph))
    return BoardGeometry.from_panel_rect((px0, py0, px1, py1), screen_origin=screen_origin).with_grid(
        ox=ox, oy=oy, tw=tw, th=th
    )


def run_manual_calibration() -> BoardGeometry:
    """Prompt for two Layer-0 corner tile centers as an optional fallback."""
    print("\nManual 2-point fallback calibration:")
    input("  1. Hover over the CENTER of top-left Layer-0 tile (0, 2, 0) and press ENTER...")
    p1 = pyautogui.position()
    print(f"     Recorded top-left center: ({p1.x}, {p1.y})")

    input("  2. Hover over the CENTER of bottom-right Layer-0 tile (0, 24, 14) and press ENTER...")
    p2 = pyautogui.position()
    print(f"     Recorded bottom-right center: ({p2.x}, {p2.y})")
    return compute_geometry_from_corners((p1.x, p1.y), (p2.x, p2.y))


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate 5-layer Mahjong board panel bounds")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--auto", action="store_true", help="Zero-click automatic panel detection (default)")
    mode.add_argument("--manual", action="store_true", help="Optional 2-point manual fallback")
    parser.add_argument("--no-preview", action="store_true", help="Skip single-frame preview check")
    args = parser.parse_args()

    detector = BoardDetector()
    geom: BoardGeometry | None = None
    frame = None

    if args.manual:
        geom = run_manual_calibration()
    else:
        print("[*] Running zero-click automatic detection...")
        with ScreenCapturer() as cap:
            frame, origin = cap.grab_primary_monitor()
        geom, report = detector.auto_detect_board_with_report(frame, screen_origin=origin)
        if geom is not None:
            print(f"[OK] Auto-detected panel_rect={geom.panel_rect} via {report['method']}")
        elif args.auto:
            print("[ERROR] Auto-detection failed. Re-run with --manual.")
            return 1
        else:
            print("[!] Auto-detection did not match; falling back to 2-point calibration.")
            geom = run_manual_calibration()

    settings = load_settings()
    settings["panel_rect"] = list(geom.panel_rect)
    if save_settings(settings):
        print(f"[OK] Saved panel_rect={list(geom.panel_rect)} to settings.json")
    else:
        print("[ERROR] Failed to write settings.json")
        return 1

    if not args.no_preview:
        if frame is None:
            with ScreenCapturer() as cap:
                frame, _ = cap.grab_primary_monitor()
        occupied = detect_occupancy(frame, geom)
        free_tiles = get_free_tiles(occupied)
        print(f"\nPreview: {len(occupied)} occupied tiles, {len(free_tiles)} free.")
        print(board_to_text(occupied, free_tiles=free_tiles))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
