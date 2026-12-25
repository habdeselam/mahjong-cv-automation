"""Live cursor coordinate, RGB/BGR, and weighted CIE-Lab pixel color inspector.

Usage:
    python -m calibration.find_coords

Press Esc or Ctrl+C to exit.
"""

from __future__ import annotations

import argparse
import sys
import time

import cv2
import numpy as np

from src.automation import is_esc_down
from src.config import LAB_CHROMA_WEIGHT
from src.detector import ScreenCapturer
from src.win32_io import get_cursor_pos


def sample_cursor_pixel(capturer: ScreenCapturer) -> tuple[int, int, tuple[int, int, int], tuple[float, float, float]]:
    """Return (x, y, (b, g, r), (L, weighted_a, weighted_b)) under the cursor."""
    pos = get_cursor_pos()
    if pos is None:
        raise RuntimeError("Cursor position unavailable on this platform.")
    x, y = pos
    crop = capturer.grab_region(max(0, x), max(0, y), 1, 1)
    b, g, r = (int(v) for v in crop[0, 0])
    lab_px = cv2.cvtColor(np.array([[[b, g, r]]], dtype=np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    l_val = float(lab_px[0])
    a_val = float(lab_px[1]) * LAB_CHROMA_WEIGHT
    b_val = float(lab_px[2]) * LAB_CHROMA_WEIGHT
    return x, y, (b, g, r), (l_val, a_val, b_val)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live cursor coordinate & color inspector")
    parser.add_argument(
        "--interval",
        type=float,
        default=0.20,
        help="Polling interval in seconds (default: 0.20)",
    )
    args = parser.parse_args()

    print("Coordinate & Color Inspector - move cursor over any tile.")
    print("Press Ctrl+C (or hold Esc) to exit.\n")
    with ScreenCapturer() as capturer:
        try:
            while True:
                if is_esc_down():
                    print("\n[Esc] detected. Exiting.")
                    break
                try:
                    x, y, (b, g, r), (lv, av, bv) = sample_cursor_pixel(capturer)
                    line = (
                        f"({x:4d}, {y:4d}) | RGB=({r:3d},{g:3d},{b:3d}) | "
                        f"BGR=({b:3d},{g:3d},{r:3d}) | Lab*=({lv:5.1f},{av:5.1f},{bv:5.1f})"
                    )
                except Exception as exc:
                    line = f"Capture warning: {exc}"
                sys.stdout.write(f"\r{line:<88}")
                sys.stdout.flush()
                time.sleep(max(0.05, args.interval))
        except KeyboardInterrupt:
            print("\nInterrupted. Exiting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
