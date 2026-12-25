"""Centralized paths, geometry constants, CV thresholds, solver weights, and settings I/O."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Repository-relative paths (zero hardcoded machine directories)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
STAGES_DIR = ASSETS_DIR / "stages"
TEMPLATES_DIR = PROJECT_ROOT / "templates"
TILE_TEMPLATES_DIR = TEMPLATES_DIR / "tiles"
DEFAULT_SAMPLE_IMAGE = ASSETS_DIR / "sample_board.png"
SETTINGS_PATH = PROJECT_ROOT / "settings.json"
SETTINGS_EXAMPLE_PATH = PROJECT_ROOT / "settings.example.json"

# Normalized 5-layer Turtle layout ratios relative to outer panel_rect (x0, y0, x1, y1)
RATIO_OX = 173.0 / 740.0
RATIO_OY = 18.0 / 417.0
RATIO_TW = 28.0 / 740.0
RATIO_TH = 34.2857 / 417.0
RATIO_LDX = -2.5 / 28.0
RATIO_LDY = -2.5 / 34.2857
PANEL_ASPECT_RATIO = 740.0 / 417.0

# Static UI anchor specs measured relative to outer panel_rect (rel_x, rel_y, rel_w, rel_h)
ANCHOR_SPECS: dict[str, dict[str, Any]] = {
    "timer_label": {
        "file": "timer_label.png",
        "rel_x": 0.25846,
        "rel_y": 0.91190,
        "rel_w": 0.16373,
        "rel_h": 0.05000,
    },
    "score_label": {
        "file": "score_label.png",
        "rel_x": 0.56834,
        "rel_y": 0.91190,
        "rel_w": 0.16644,
        "rel_h": 0.05000,
    },
    "restart_btn": {
        "file": "restart_btn.png",
        "rel_x": 0.43978,
        "rel_y": 0.85714,
        "rel_w": 0.10961,
        "rel_h": 0.04762,
    },
}

ANCHOR_SCALE_MIN = 0.65
ANCHOR_SCALE_MAX = 2.25
ANCHOR_SCALE_STEPS = 33
ANCHOR_MATCH_THRESHOLD = 0.78
ANCHOR_ALIGN_Y_TOL_PX = 18.0

# Perceptual CIE-Lab tile matching & occlusion rejection thresholds
CROP_W = 32
CROP_H = 40
LAB_CHROMA_WEIGHT = 1.6
QUAD_DIST_SQ_MAX = 2400.0
MIN_VALID_MASK_PIXELS = 80
MIN_QUAD_MASK_PIXELS = 10

STRICT_MIN_SCORE = 0.48
STRICT_MIN_NCC = 0.74
STRICT_MAX_MDE = 26.0

RELAXED_MIN_SCORE = 0.38
RELAXED_MIN_NCC = 0.68
RELAXED_MAX_MDE = 30.0

MICRO_SHIFT_SCORE_LOW = 0.12
MICRO_SHIFT_SCORE_HIGH = 0.65
BATCH_REFINEMENT_LOW = 0.22
BATCH_REFINEMENT_HIGH = 0.52

# Tile presence & removal verification thresholds
TILE_BRIGHT_V_MIN = 185
TILE_BRIGHT_S_MAX = 60
TILE_VIVID_S_MIN = 100
TILE_VIVID_V_MIN = 110
TILE_OCCUPANCY_RATIO_MIN = 0.22
TILE_P90_V_MIN = 195.0

FACE_MAD_THRESHOLD = 15.0
FACE_MAD_RELAXED = 11.0
FACE_NCC_MAX = 0.88

# Frame-stability settle guard & fail-safe automation thresholds
STABLE_REQUIRED_FRAMES = 2
STABLE_DIFF_THRESHOLD = 3.5
STABLE_INTERVAL_SEC = 0.08
STABLE_MAX_WAIT_SEC = 1.5

HUMAN_TAKEOVER_PX_THRESHOLD = 40
HUMAN_TAKEOVER_YIELD_SEC = 1.5
MAX_CONSECUTIVE_FAILURES = 3
MAX_RECALIBRATIONS = 3
INTERRUPT_SLICE_SEC = 0.05
CORNER_FAILSAFE_PX = 5

SPEED_PRESETS: dict[str, dict[str, int]] = {
    "safe": {
        "click_hold_ms": 24,
        "click_gap_ms": 55,
        "poll_interval_ms": 35,
        "max_verify_ms": 380,
    },
    "fast": {
        "click_hold_ms": 18,
        "click_gap_ms": 38,
        "poll_interval_ms": 25,
        "max_verify_ms": 260,
    },
    "ultra": {
        "click_hold_ms": 14,
        "click_gap_ms": 25,
        "poll_interval_ms": 20,
        "max_verify_ms": 200,
    },
}

# Pure-Python lookahead heuristic weights
SOLVER_WEIGHTS: dict[str, float] = {
    "crown_peak": 120.0,
    "layer3_peak": 60.0,
    "wing_blocker": 55.0,
    "layer_height": 30.0,
    "newly_uncovered": 28.0,
    "newly_freed": 22.0,
    "inward_chain": 5.0,
    "safe_quad": 35.0,
    "match_confidence": 8.0,
    "dead_end_penalty": -120.0,
}

DEFAULT_SETTINGS: dict[str, Any] = {
    "panel_rect": None,
    "window_title_keywords": [],
    "speed_preset": "fast",
    "auto_stabilize": True,
    "auto_start_modal": True,
    "auto_restart_on_clear": False,
    "human_yield_enabled": True,
    "always_on_top": True,
    "hotkey_toggle": "f6",
    "hotkey_stop": "esc",
}


def load_settings(path: Path | None = None) -> dict[str, Any]:
    """Load local settings JSON merged cleanly over DEFAULT_SETTINGS."""
    target = path or SETTINGS_PATH
    merged = dict(DEFAULT_SETTINGS)
    if target.exists():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                merged.update(raw)
        except Exception:
            pass
    if merged.get("speed_preset") not in SPEED_PRESETS:
        merged["speed_preset"] = "fast"
    return merged


def save_settings(settings: dict[str, Any], path: Path | None = None) -> bool:
    """Persist settings dict to local JSON (gitignored)."""
    target = path or SETTINGS_PATH
    try:
        target.write_text(json.dumps(settings, indent=4) + "\n", encoding="utf-8")
        return True
    except Exception:
        return False
