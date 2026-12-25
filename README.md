# 3D Mahjong CV Pipeline & Screen-Automation HUD

A local classical computer-vision and GUI screen-automation (RPA) experiment in Python for a 5-layer 144-slot Turtle Mahjong layout. It **automatically locates** the board panel with zero manual corner clicks via multi-scale static UI anchor matching, projects the 3D pyramid grid, matches free tiles with shadow-masked weighted CIE-Lab perceptual similarity, ranks moves via an in-memory lookahead heuristic with explicit `score_breakdown`, and optionally dispatches clicks under a 3-layer fail-safe architecture.

![3D Mahjong CV live screen-automation demo](assets/demo.gif)

*Live zero-click auto-detection, always-on-top explainer HUD, and full 144-tile clear (`1080x558`, `19.0 s` at `3.0x` timelapse, `12.5 fps`, `3.06 MB`) - [Full real-time 30 fps HD MP4](assets/demo.mp4) (`1440x744`, `57.0 s`, `1.73 MB`).*

---

## How It Works

```text
Screen Capture (thread-local mss / Pillow fallback)
        |
        v
3-Tier Zero-Click Detection (UI anchors -> forest borders -> tile cluster)
        |
        v
Sub-Pixel Grid Refinement & 5-Layer 3D Occupancy Reconstruction
        |
        v
Shadow-Masked 32x40 Weighted CIE-Lab Matching (2x2 prune + NCC & Delta-E)
        |
        v
Pure-Python Lookahead Heuristic Solver (explicit score_breakdown)
        |
        v
Safety-Guarded Dispatch + Removal Verify + 2-Frame Settle Gate
```

---

## Key Technical Features

- **Zero-Click 3-Tier Board Detection:** Pressing **START (`F6`)** or running `--cli` automatically locates the panel via static multi-scale normalized cross-correlation (`timer_label.png`, `score_label.png`, `restart_btn.png`, `0.65x-2.25x`), falling back cleanly to forest-border segmentation (works during start modals) and cream tile-cluster connected components (works on tightly cropped views). Manual 2-point calibration is kept strictly as an optional fallback.
- **3D Occupancy & Shadow-Masked CIE-Lab Matching:** Projects all `144` Turtle slots (`87 + 36 + 16 + 4 + 1`) with layer bevel offsets, snaps `(ox, oy, tw, th)` sub-pixel accurately onto dark tile outlines, masks out border/shadow pixels cast by higher layers, and compares free tiles in weighted CIE-Lab space (`a*, b* x 1.6`) using vectorized `2x2` quadrant pruning, masked NCC, and Delta-E (`+/-1 px` micro-shift refinement). Slots failing presence checks or `< 80` valid unoccluded pixels are explicitly rejected.
- **Transparent Lookahead Heuristic Solver:** Pure-Python solver (`src/solver.py`, zero OpenCV/Tkinter/OS imports) simulates every matched free pair in memory and returns full `score_breakdown` dicts covering peak/crown priority, wing blockers, elevation, newly uncovered/freed tiles, horizontal chains, safe quads, dead-end penalties, and visual match tie-breaks.
- **3-Layer Fail-Safe Input Control:**
  - `pyautogui.FAILSAFE = True` + 4-corner virtual-screen check aborts immediately on corner slam.
  - Global `Esc` killswitch polled in `<= 50 ms` slices during settle waits, click gaps, and human-yield pauses.
  - `finally: safe_release_mouse()` guarantees the left mouse button is never left stuck down.
  - Pause-vs-stop loop separation (`F6` keeps the worker alive; resuming resets `consecutive_failures` and `blacklisted`).
  - Human mouse-takeover yield pauses interruptibly for `1.5 s` whenever external pointer movement exceeds `40 px`.
- **Always-On-Top Live Explainer HUD (`430 px`):** Compact dark-themed companion window pinned above the target window (`-topmost` toggleable and persisted) showing a live 5-layer isometric canvas preview, plain-English **How It Chose This Move** formula card, **Top 3 Ranked Candidates**, live phase telemetry (`SETTLING` -> `READING` -> `EVALUATING` -> `DISPATCHING`), and a collapsible **Settings & Log** drawer.

---

## Demo & Previews (Step-by-Step)

Every stage below is rendered at `1920 x 1080` directly from real offline execution on [assets/sample_board.png](assets/sample_board.png) (plus a combined `3840 x 2160` poster). Regenerate deterministically anytime with:

```bash
python scripts/generate_pipeline_visual.py
```

### Stage 0 - Zero-Click Auto-Detection & ROI Crop

![Stage 0: Zero-click multi-scale UI anchor detection and ROI crop](assets/stages/stage_0_auto_detection.png)

- Scans the frame with three **static** UI anchor templates extracted from a separate `1024 x 537` capture (no dynamic clock/score digits and no self-matching): `timer_label.png` (`0.9579` @ `1.85x`), `score_label.png` (`0.9520` @ `1.90x`), and `restart_btn.png` (`0.8519` @ `1.90x`).
- Derives the initial `panel_rect` automatically with zero manual corner clicking, then refines `(ox, oy, tw, th)` onto dark tile outlines to sub-pixel precision (`ox=166.19, oy=13.36, tw=52.61, th=64.24`).
- Falls back to Tier 2 (forest-border segmentation) when anchors are covered by a modal, or Tier 3 (cream tile-cluster bounding box) on tightly zoomed crops.

### Stage 1 - 5-Layer Grid Slicing & Feature Extraction

![Stage 1: 5-layer slot projection and zoomed shadow-masked CIE-Lab feature extraction](assets/stages/stage_1_grid_features.png)

- Projects all `144` Turtle pyramid slots onto the refined grid using normalized per-layer bevel offsets, separating `35` selectable free slots from blocked uncovered slots.
- Extracts a canonical `32 x 40 px` blurred patch for each free tile and builds a boolean unoccluded mask that **excludes border pixels and shadows cast by higher layers** (shown in red on the zoomed `L0(20,12)` tile example: `672 / 768` valid inner pixels kept).
- Converts pixels to weighted CIE-Lab (`L*, 1.6a*, 1.6b*`) and precomputes `2 x 2` quadrant color means for ultra-fast pruning in Stage 2.

### Stage 2 - Tile Matching & Confidence Heatmap

![Stage 2: Per-slot confidence heatmap, non-duplicate reference tile bank, and matching formula](assets/stages/stage_2_tile_matching.png)

- Prunes incompatible free-tile pairs when any `2 x 2` quadrant squared CIE-Lab distance exceeds `2400`, then scores remaining candidates with `score = NCC - 0.015 * mean_dE` (applying `+/-1 px` micro-shift alignment on borderline scores).
- Accepts **`33` strict pairs** (`score >= 0.48`, `NCC >= 0.74`, `mean_dE <= 26`) with zero false positives and **`0` rejected slots** on the sample board (best pair `L1(18,2) <-> L1(8,8)` at `0.940`; lowest accepted pair `L1(18,4) <-> L4(13,7)` at `0.703`).
- Explicit **Occlusion / Unknown-Cell Guard:** Any tile failing `tile_present()` or having `< 80` valid unoccluded mask pixels is rejected instead of guessed.

### Stage 3 - Symbolic State Matrix & ASCII Contract

![Stage 3: Color-coded Union-Find clusters and pure-Python 5-layer ASCII output](assets/stages/stage_3_state_matrix.png)

- Runs Union-Find over accepted free pairs to assign deterministic readable cluster letters (`A-J` for `10` matched groups, `?` for unmatched singletons, `#` for blocked tiles, `.` for empty slots).
- Exposes a clean pure-Python `occupied: set[tuple[int, int, int]]` state contract with **zero OpenCV, Tkinter, or OS imports**, enabling fast deterministic unit testing and full-game simulations.

### Stage 4 - Move Simulation & Heuristic Scoring

![Stage 4: In-memory lookahead simulation, scoring rules, winning pair math, and Top-5 ranking](assets/stages/stage_4_move_scoring.png)

- Simulates removing every matched free pair in memory (`occ_after = occupied - {s1, s2}`) and evaluates six rules: crown/peak & wing blockers (`+120 / +60 / +55`), elevation `(z1 + z2) x 30`, newly uncovered/freed tiles (`+28 / +22`), inward horizontal chain length (`x 5`), safe-quad bonus (`+35` when 4 free copies match), dead-end penalty (`-120`), and visual match tie-break (`x 8`).
- On the sample board, `#1` winner **`L1(8,6) <-> L4(13,7)`** clears the Layer-4 crown tile: `elev 150 + peak +120 + uncov +140 + free +88 + chain +25 + quad +35 + match +6.1 = 564.1 pts`, beating `#2` `L1(18,4) <-> L4(13,7)` (`563.6 pts`) on cleaner match confidence.

### Stage 5 - Dispatch, Settle Guard & 3-Layer Fail-Safe

![Stage 5: Unoccluded click dispatch, settle gate, retry cap, and 3-layer fail-safe architecture](assets/stages/stage_5_dispatch_failsafe.png)

- Maps each winning slot to an unoccluded interior click coordinate (`tile_click_screen`), dispatches via Win32 `SendInput` wrapped in `finally: safe_release_mouse()`, verifies disappearance (`face MAD > 15` or `tile_present() == False`), and waits for `2` consecutive low-difference frames (`MAD < 3.5`) before reading the next state.
- Blacklists unverified pairs, recalibrates after `3` consecutive misses, and enforces **3 independent fail-safe layers**: `F6` Pause/Resume, `Esc` global killswitch (`<= 50 ms` slice polling), and `pyautogui.FAILSAFE` 4-corner abort plus `> 40 px` human mouse-takeover yield (`1.5 s`).

### Compact 2-Panel Preview & Combined 4K Overview

![3D Mahjong CV pipeline live detection and lookahead preview](assets/board_detection_preview.png)

![Combined 3840x2160 overview of all 6 pipeline stages](assets/pipeline_overview_4k.png)

### Live Automation Demo

[Watch full real-time cropped HD recording (MP4)](assets/demo.mp4) *(`1440x744`, `57.0 s`, `30 fps`, muted, `1.73 MB` - raw uncropped capture excluded via `.gitignore`).*

---

## Measured Offline Performance

All figures below were measured directly offline on [assets/sample_board.png](assets/sample_board.png) (`1121 x 742 px`) via `python main.py --test` and `python -m unittest discover -s tests -v`. Live click throughput depends on target animation cadence and OS display latency.

| Metric | Measured Value | Source |
|---|---|---|
| Anchor `timer_label.png` (cross-res `1024x537` -> `1920x1008`) | `0.9579` @ `1.85x` | `python main.py --test` |
| Anchor `score_label.png` (cross-res `1024x537` -> `1920x1008`) | `0.9520` @ `1.90x` | `python main.py --test` |
| Anchor `restart_btn.png` (cross-res `1024x537` -> `1920x1008`) | `0.8519` @ `1.90x` | `python main.py --test` |
| Zero-click 3-tier detection latency (`ui_anchors`) | `1943.9 ms` | `python main.py --test` |
| Sub-pixel grid refinement latency | `40.48 ms` | `python main.py --test` |
| 3D occupancy + shadow-masked Lab matching (`144` tiles, `35` free, `33` pairs) | `35.98 ms` | `python main.py --test` |
| Pure-Python solver ranking (`33` candidates, top `564.1 pts`) | `1.65 ms` | `python main.py --test` |
| Offline unit test suite (`10` tests) | `15.000 s` (10/10 passed) | `python -m unittest discover -s tests -v` |

---

## Project Structure

```text
.
├── src/
│   ├── __init__.py
│   ├── config.py              # Relative paths, ratios, thresholds, weights, settings I/O
│   ├── board_layout.py        # 144-slot 5-layer Turtle geometry & unoccluded click math
│   ├── win32_io.py            # Platform-guarded Win32 SendInput, DPI & corner checks
│   ├── detector.py            # Thread-local mss, 3-tier detector, occupancy & Lab matcher
│   ├── solver.py              # Pure-Python lookahead solver with score_breakdown
│   ├── automation.py          # Fail-safe controller, settle gate, pause/stop separation
│   ├── gui.py                 # 430 px always-on-top live explainer HUD + Settings drawer
│   └── runner.py              # Unified GUI / --cli / --test entry point
├── calibration/
│   ├── __init__.py
│   ├── calibrate_grid.py      # Zero-click auto default + optional 2-point fallback
│   └── find_coords.py         # Live cursor (x, y), RGB/BGR & weighted CIE-Lab inspector
├── templates/
│   ├── timer_label.png        # Static UI anchor (no dynamic digits)
│   ├── score_label.png        # Static UI anchor (no dynamic digits)
│   ├── restart_btn.png        # Static UI anchor
│   └── tiles/                 # 13 clean, unoccluded, non-duplicate reference tiles
├── assets/
│   ├── demo.gif                       # Crisp 1080x558 inline README demo (3.06 MB)
│   ├── demo.mp4                       # Real-time cropped HD recording (1.73 MB)
│   ├── sample_board.png               # Clean privacy-safe sample crop (1121x742)
│   ├── board_detection_preview.png    # Compact 2-panel hero preview (1600x740)
│   ├── pipeline_overview_4k.png       # Combined 3840x2160 poster
│   └── stages/                        # 6 separate 1920x1080 dark-card stage PNGs
├── scripts/
│   └── generate_pipeline_visual.py    # Deterministic stage & poster renderer
├── tests/
│   └── test_pipeline.py               # Offline unit tests + headless HUD smoke test
├── docs/
│   ├── AUDIT_FIX_PLAN.md      # Tiered audit findings & remediation matrix
│   └── LIVE_VERIFICATION.md   # Interactive desktop safety verification checklist
├── main.py                    # Root entry point
├── run.bat                    # Windows HUD launcher
├── settings.example.json      # Clean template (copy to settings.json if needed)
├── requirements.txt           # Minimum Python dependencies
└── .gitignore                 # Excludes settings.json, backups, logs, caches
```

---

## Quick Start

### 1. Install Dependencies

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Verify Offline Pipeline & Tests (No Target Window Required)

```bash
python main.py --test
python -m unittest discover -s tests -v
```

### 3. Launch (Zero-Click Auto-Detection Default)

Review [docs/LIVE_VERIFICATION.md](docs/LIVE_VERIFICATION.md) before running unattended against a live desktop window.

- **Always-On-Top Live Explainer HUD (recommended):**
  ```bash
  python main.py
  ```
  *(Windows shortcut: double-click `run.bat`.)*
- **Headless CLI loop:**
  ```bash
  python main.py --cli
  ```

### 4. Optional Manual Calibration Fallback

Only needed if static UI anchors are hidden or restyled:

```bash
copy settings.example.json settings.json
python -m calibration.calibrate_grid --manual
python -m calibration.find_coords
```

### Controls & Emergency Abort

| Input | Action |
|---|---|
| `F6` | Start / Pause / Resume (worker loop stays alive while paused) |
| `Esc` | Immediate global killswitch |
| Cursor to any screen corner | Hardware emergency abort (`pyautogui.FAILSAFE`) |
| External mouse move `> 40 px` | Automatic `1.5 s` human-takeover yield |
| `Ctrl+C` | Stop CLI loop / coordinate inspector |

---

## Known Limitations & Failure Modes

- **UI theme & layout coupling:** Tier-1 static anchors and normalized Turtle ratios are calibrated to a specific 5-layer skin; different tile sets or aspect ratios require updated anchors or the 2-point fallback.
- **Transient occlusion & animation flashes:** Floating overlays, particles, or incomplete fade-outs can cause `tile_present()` to reject a slot temporarily or trigger a stale read if `wait_until_stable()` hits `max_wait_sec`.
- **Single-ply heuristic lookahead:** The solver evaluates immediate unlocks, peaks, wings, and quads rather than deep game-tree search; rare unsolvable shuffles or deceptive pairs can still deadlock.
- **Display scaling & gamma shifts:** Windows DPI scaling (`125%`/`150%`), Night Light/f.lux color filters, or elevated target windows can affect pointer coordinates or CIE-Lab thresholds (`Per-Monitor V2` awareness and a relaunch-elevated button are included).

---

## Scope & Disclaimer

This repository is an educational classical computer-vision and GUI screen-automation (RPA) experiment built solely with visual screen capture and standard OS pointer/keyboard APIs. It performs no memory inspection or injection, packet tampering, binary patching, or access-control bypass.
