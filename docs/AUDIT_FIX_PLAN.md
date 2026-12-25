# Portfolio Audit & Remediation Plan

Engineering audit conducted before publishing this 5-layer tile-matching computer vision and GUI screen-automation project under **Side Experiments / Classical Computer Vision & Screen-Automation**.

> Personal filesystem paths, account handles, balances, browser chrome, and legacy directory identifiers are intentionally redacted so this document is safe to commit.

---

## Executive Summary

- **Legacy state:** Flat folder of 9 scripts and 1 `.bat` launcher with hardcoded user paths in the offline test script, raw execution log containing window titles and timestamps, informal automation terminology, missing `pyautogui.FAILSAFE` integration, no `finally: safe_mouse_up()` release guarantee, no human mouse-takeover yield, no pause-vs-stop loop separation, no frame-stability settle guard, unguarded Win32 `ctypes.WinDLL` imports, no `.gitignore`, and no unit tests.
- **Refactored state:** Clean modular package (`src/`, `calibration/`, `templates/`, `assets/`, `scripts/`, `tests/`, `docs/`), untouched original files archived in `_legacy_backup/` (excluded by `.gitignore`), privacy-safe cropped sample image (`assets/sample_board.png`), cross-scale static anchor templates, zero-click 3-tier auto-detection, explicit solver `score_breakdown`, 3-layer fail-safe controller, and compact always-on-top Live Explainer HUD.

---

## Priority Fix Matrix

### Tier 1 - Privacy, Hardcoded Paths, Reframing & Safety Guards

| Finding | Legacy Location | Status | Remediation |
|---|---|---|---|
| Hardcoded local user paths (`<user-home>/...`) | Legacy `test_offline.py:29-30` | **Fixed** | Replaced with repo-relative `DEFAULT_SAMPLE_IMAGE` (`assets/sample_board.png`) in `src/config.py`. |
| Hardcoded target window title keywords | Legacy `win32_io.py:263` | **Fixed** | `find_target_window(keywords=())` accepts user-supplied `window_title_keywords` from gitignored `settings.json`; defaults to empty (zero hardcoded titles). |
| Account handle, balance, notification badges & browser chrome in screenshots | Legacy external captures | **Fixed** | Cropped cleanly to `assets/sample_board.png` (`1121x742`) keeping only the symmetric board panel and static UI anchors. Visually verified. |
| Raw execution log in repo root | Legacy `bot.log` | **Fixed** | Archived in `_legacy_backup/` and excluded via `*.log` in `.gitignore`. |
| Legacy parent directory and folder naming | Outside / legacy folder | **Fixed** | Repository renamed/copied cleanly to `mahjong-cv-automation`; `git init -b main` executed strictly inside the repo folder (never parent). |
| Informal automation framing across comments, UI, and `.bat` | All legacy scripts | **Fixed** | Reframed consistently around classical computer vision, CIE-Lab tile matching, heuristic lookahead evaluation, and GUI RPA automation. |
| Missing `pyautogui.FAILSAFE = True` & 4-corner check | Legacy `win32_io.py:456` | **Fixed** | Enforced `pyautogui.FAILSAFE = True` in `src/automation.py` and checked all 4 virtual-screen corners (`CORNER_FAILSAFE_PX = 5`). |
| Missing `finally: safe_mouse_up()` release guarantee | Legacy `win32_io.py:434-449` | **Fixed** | Wrapped mouse click dispatch in `try ... finally: safe_mouse_up()` and `safe_release_mouse()`. |
| Missing human mouse-takeover yield | Legacy `bot_engine.py` | **Fixed** | Added `check_human_mouse_takeover()` yielding interruptibly for `1.5 s` when pointer moves `> 40 px` from last dispatched point. |
| Missing pause-vs-stop loop separation | Legacy `bot_engine.py` | **Fixed** | Separated `is_running` vs `is_paused`; pause keeps worker thread alive, resume clears `blacklisted` and `consecutive_failures`. |
| Unguarded Windows-only `ctypes.WinDLL` calls at import time | Legacy `win32_io.py:85-88` | **Fixed** | Guarded all Win32 bindings behind `if sys.platform == "win32":` with safe stubs off-Windows. |

### Tier 2 - Detection Robustness, Reliability & Code Hygiene

| Finding | Legacy Location | Status | Remediation |
|---|---|---|---|
| No cross-resolution UI anchor templates | Legacy `vision.py` | **Fixed** | Extracted 3 static UI anchors (`timer_label.png`, `score_label.png`, `restart_btn.png`) from a separate `1024x537` capture; zero-click Tier-1 matcher runs multi-scale `TM_CCOEFF_NORMED` (`0.65x-2.25x`) with Tier-2 forest and Tier-3 tile-cluster fallbacks. |
| No deduplicated reference tile templates | Legacy root | **Fixed** | Extracted 13 clean, unoccluded, non-duplicate tile templates into `templates/tiles/` (max pairwise score `0.088`). |
| No frame-stability settle guard | Legacy `bot_engine.py` | **Fixed** | Added `wait_until_stable()` requiring `2` consecutive frames with `mean_abs_diff < 3.5` before reading. |
| No explicit occlusion / unknown-cell rejection telemetry | Legacy `vision.py` | **Fixed** | Added `tile_visibility_score()` and `TileMatcher.rejected_slots()`, rejecting slots with `< 80` valid unoccluded pixels or failed presence checks. |
| Solver returned opaque float tuple | Legacy `solver.py` | **Fixed** | Refactored into `rank_moves()` returning full `score_breakdown` dicts plus `assign_symbol_clusters()` Union-Find labels. |
| Magic numbers & unused imports | Legacy `vision.py`, `solver.py`, `bot_engine.py` | **Fixed** | Centralized all geometry ratios, thresholds, and weights in `src/config.py`; removed unused imports. |
| Missing `root.after(0, ...)` safety & Settings drawer | Legacy `gui.py` | **Fixed** | Built compact `430 px` Always-On-Top Live Explainer HUD with thread-safe `root.after(0, ...)` marshaling, live 5-layer preview, score-math card, Top 3 table, phase telemetry bar, and collapsible `Settings & Log` drawer. |
| Missing offline test suite | Legacy `test_offline.py` | **Fixed** | Created `tests/test_pipeline.py` (unittest) covering geometry, anchors, multi-scale stress, mid-game erasure, occlusion guard, solver math, 50-board sim, safety checks, and headless Tkinter HUD smoke test. |

### Tier 3 - Visual Assets & Portfolio Documentation

| Item | Status | Notes |
|---|---|---|
| Per-stage `1920x1080` dark-card PNGs (`assets/stages/`) | **Fixed** | Generated deterministically by `scripts/generate_pipeline_visual.py` from live offline execution on `assets/sample_board.png`. |
| Combined `3840x2160` poster (`assets/pipeline_overview_4k.png`) | **Fixed** | Stitched cleanly from all 6 stage PNGs and visually inspected. |
| Compact 2-panel hero preview (`assets/board_detection_preview.png`) | **Fixed** | Clean unannotated board overlay + symbolic cluster summary. |
| Live desktop screen recording (`assets/demo.gif`, `assets/demo.mp4`) | **Fixed** | Trimmed (`8.5-65.5 s`), cropped (`1440x744`, zero PII/chrome/badges), muted (`demo.mp4`, `1.73 MB`), and exported as `1080x558` `3.0x` palette GIF (`demo.gif`, `19.0 s`, `3.06 MB`). Raw capture archived in gitignored `_legacy_backup/`. |

---

## Pre-Push Checklist

See [LIVE_VERIFICATION.md](LIVE_VERIFICATION.md) for exact interactive desktop checks.

- [ ] `git rev-parse --show-toplevel` points strictly to `mahjong-cv-automation` (never parent directory).
- [ ] `settings.json`, `_legacy_backup/`, `*.log`, and `__pycache__/` are absent from `git status`.
- [ ] Zero local paths, PII, account balances, badges, or legacy names appear in tracked files.
- [ ] `python main.py --test` exits `0` and `python -m unittest discover -s tests -v` passes all tests.
- [ ] Complete all `[MANUAL LIVE CHECK REQUIRED]` desktop safety checks before pushing.
