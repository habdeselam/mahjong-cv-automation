"""Unified entry point supporting offline --test, headless --cli, and Always-On-Top HUD."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2

from .automation import AutomationController, is_esc_down
from .board_layout import get_free_tiles
from .config import DEFAULT_SAMPLE_IMAGE, load_settings
from .detector import (
    BoardDetector,
    ScreenCapturer,
    TileMatcher,
    detect_occupancy,
    is_start_screen,
    refine_grid,
)
from .solver import assign_symbol_clusters, board_to_text, rank_moves


def run_offline_test(image_path: Path | str = DEFAULT_SAMPLE_IMAGE) -> int:
    """Validate zero-click detection, 3D occupancy, matching, and solver on a static image."""
    target = Path(image_path)
    print("=" * 68)
    print("3D MAHJONG CV PIPELINE - OFFLINE SELF-TEST")
    print("=" * 68)

    if not target.exists():
        print(f"[ERROR] Sample image not found: {target}")
        return 1

    img = cv2.imread(str(target))
    if img is None:
        print(f"[ERROR] Could not decode image: {target}")
        return 1
    print(f"Loaded image: {target.name} ({img.shape[1]}x{img.shape[0]} px)")

    detector = BoardDetector()
    t0 = time.perf_counter()
    geom0, report = detector.auto_detect_board_with_report(img)
    detect_ms = (time.perf_counter() - t0) * 1000.0
    if geom0 is None:
        print("[ERROR] Automatic board detection failed on sample image.")
        return 1

    print(f"[OK] Zero-click detect: method={report['method']} panel_rect={geom0.panel_rect} ({detect_ms:.1f} ms)")
    for name, info in sorted(report["anchors"].items()):
        print(f"     Anchor {name:12s}: score={info['score']:.4f} @ {info['scale']:.2f}x loc={info['loc']}")

    if is_start_screen(img, geom0):
        print("[OK] Start/instructions modal detected cleanly.")
        return 0

    t0 = time.perf_counter()
    geom = refine_grid(img, geom0)
    refine_ms = (time.perf_counter() - t0) * 1000.0
    print(
        f"[OK] Refined grid: ox={geom.ox:.2f}, oy={geom.oy:.2f}, "
        f"tw={geom.tw:.2f}, th={geom.th:.2f} ({refine_ms:.2f} ms)"
    )

    t0 = time.perf_counter()
    occupied = detect_occupancy(img, geom)
    free_tiles = get_free_tiles(occupied)
    matcher = TileMatcher(img, geom, occupied)
    pairs, clusters = matcher.find_matching_pairs(free_tiles, strict=True)
    rejected = matcher.rejected_slots(free_tiles)
    match_ms = (time.perf_counter() - t0) * 1000.0
    max_cluster = max(clusters.values()) if clusters else 0
    print(
        f"[OK] Occupancy & Lab match: {len(occupied)} tiles, {len(free_tiles)} free, "
        f"{len(pairs)} strict pairs, max_cluster={max_cluster}, rejected={len(rejected)} ({match_ms:.2f} ms)"
    )

    t0 = time.perf_counter()
    labels, _ = assign_symbol_clusters(free_tiles, pairs)
    ranked = rank_moves(occupied, free_tiles, pairs, free_clusters=clusters)
    solve_ms = (time.perf_counter() - t0) * 1000.0
    if not ranked:
        print("[ERROR] No matching pairs found on sample image.")
        return 1

    print(f"[OK] Solver ranked {len(ranked)} candidates ({solve_ms:.2f} ms)")
    best = ranked[0]
    bd = best["score_breakdown"]
    print(
        f"\nTop Candidate: {best['s1']} <-> {best['s2']} | "
        f"match={best['match_score']:.3f} | score={best['score']:.1f}"
    )
    print(f"Breakdown: {bd['formula_summary']}")
    print("\nTop 5 Candidates:")
    for idx, cand in enumerate(ranked[:5], start=1):
        print(
            f"  #{idx}: {cand['s1']} <-> {cand['s2']} | "
            f"match={cand['match_score']:.3f} | score={cand['score']:.1f} | "
            f"{cand['score_breakdown']['formula_summary']}"
        )

    print("\nSymbolic 5-Layer State Matrix:")
    print(board_to_text(occupied, free_tiles=free_tiles, symbol_labels=labels))
    print("\n[OK] Offline pipeline check passed.")
    return 0


def run_cli(use_saved: bool = False, countdown: int = 3) -> int:
    """Run headless automation loop with zero-click auto-detection by default."""
    settings = load_settings()
    detector = BoardDetector()
    controller = AutomationController(
        detector=detector,
        on_log_callback=lambda msg: print(f"[{time.strftime('%H:%M:%S')}] {msg}"),
    )
    controller.apply_settings(settings)

    if use_saved and controller.geom is not None:
        print(f"[OK] Using saved panel_rect from settings.json: {controller.geom.panel_rect}")
    else:
        print("[*] Scanning screen automatically (zero-click detection)...")
        with ScreenCapturer() as cap:
            frame, origin = cap.grab_primary_monitor()
        geom, report = detector.auto_detect_board_with_report(frame, screen_origin=origin)
        if geom is not None:
            controller.geom = geom
            print(f"[OK] Auto-detected panel_rect={geom.panel_rect} via {report['method']}")
        elif controller.geom is not None:
            print(f"[!] Auto-detect missed; using saved panel_rect={controller.geom.panel_rect}")
        else:
            print(
                "[ERROR] Could not locate board panel. Ensure target window is visible "
                "or run 'python -m calibration.calibrate_grid --manual'."
            )
            return 1

    if countdown > 0:
        print(f"[*] Starting in {countdown}s (press Esc or Ctrl+C to cancel)...")
        for sec in range(countdown, 0, -1):
            if is_esc_down():
                print("[*] Cancelled before start.")
                return 0
            print(f"    {sec}...")
            time.sleep(1.0)

    print("[*] Running. Press [Esc], Ctrl+C, or move cursor to a corner to abort.")
    controller.start()
    try:
        while controller.is_running:
            if is_esc_down():
                print("\n[*] [Esc] detected. Stopping...")
                controller.stop()
                break
            time.sleep(0.05)
    except KeyboardInterrupt:
        print("\n[*] KeyboardInterrupt received. Stopping...")
        controller.stop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="3D Mahjong Computer Vision Pipeline & Screen-Automation Controller"
    )
    parser.add_argument("--test", action="store_true", help="Run offline CV & solver self-test")
    parser.add_argument(
        "--image",
        type=str,
        default=str(DEFAULT_SAMPLE_IMAGE),
        help="Sample image path for --test (default: assets/sample_board.png)",
    )
    parser.add_argument("--cli", action="store_true", help="Run headless CLI automation loop")
    parser.add_argument(
        "--use-saved",
        action="store_true",
        help="Use saved panel_rect from settings.json instead of live auto-detection",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Seconds to wait before starting --cli loop (default: 3)",
    )
    args = parser.parse_args()

    if args.test:
        return run_offline_test(args.image)
    if args.cli:
        return run_cli(use_saved=args.use_saved, countdown=max(0, args.countdown))

    from .gui import launch_gui

    launch_gui()
    return 0
