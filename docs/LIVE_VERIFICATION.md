# Live Window & Safety Verification Checklist

All offline computer vision, solver, occlusion, safety-contract, and headless Tkinter HUD checks are automated in `tests/test_pipeline.py` and `python main.py --test`. Because interactive desktop dispatch cannot be validated without a live target window, every check below is marked **`[MANUAL LIVE CHECK REQUIRED]`**. Run them on Windows before pushing or recording a live demo GIF.

---

## Automated Offline Baseline

```bash
python main.py --test
python -m unittest discover -s tests -v
```

Expected: exit code `0`, `144` occupied tiles, `35` free tiles, `>= 25` strict pairs on `assets/sample_board.png`, `timer_label` and `score_label` anchor scores `> 0.90`, and all unit tests passing.

---

## 1. Zero-Click Live Auto-Detection - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/gui.py`, `src/runner.py`, `src/detector.py`, `calibration/calibrate_grid.py`

```bash
python main.py          # Click Scan or START (F6) directly
python main.py --cli    # Auto-detects board panel on start
```

*(Optional manual fallback only if UI anchors are occluded: `python -m calibration.calibrate_grid --manual`.)*

- **Pass criteria:**
  - Log reports `Auto-detected panel (...) via ui_anchors` (or `forest_borders` / `tile_cluster`) without manual corner clicks.
  - Saved `settings.json` stays untracked under `git status`.
  - Live 5-layer HUD preview matches the visible tile pyramid layer-for-layer.

---

## 2. `F6` Pause/Resume & Failure-Counter Reset - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/gui.py`, `src/automation.py`

1. Start automation with `F6`.
2. Press `F6` once mid-loop while the phase strip reads `SETTLING` or `READING`.
3. Wait 3 seconds and confirm zero clicks happen.
4. Press `F6` again to resume.
5. Temporarily occlude the board for 3 consecutive verification cycles (triggering auto-pause), uncover it, and press `F6`.

- **Pass criteria:**
  - First `F6` switches badge from **`RUNNING`** to **`PAUSED`** (never `STOPPED`).
  - Zero pointer clicks occur during the pause.
  - Second `F6` resumes cleanly (`PAUSED` -> `RUNNING`) with `consecutive_failures` and `blacklisted` cleared.

---

## 3. `Esc` Emergency Killswitch (~100 ms) - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/automation.py`, `src/win32_io.py`

1. Start automation in both GUI (`python main.py`) and CLI (`python main.py --cli`).
2. Hold **`Esc`** during a settle wait and again immediately after the first tile click.

- **Pass criteria:**
  - Log prints `[Esc/Corner] Killswitch triggered. Halting.` and status flips to **`STOPPED`**.
  - Cursor stops moving within `~50-150 ms` with no subsequent clicks dispatched.

---

## 4. 4-Corner `PyAutoGUI FailSafe` & Safe Button Release - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/automation.py` (`pyautogui.FAILSAFE = True`, `finally: safe_release_mouse()`)

1. Start automation and swiftly move the cursor into the top-left corner `(0, 0)`.
2. Repeat with another screen corner (`bottom-left` or `top-right`).

- **Pass criteria:**
  - Automation halts immediately to **`STOPPED`**.
  - Left mouse button is **not** stuck held down afterward.

---

## 5. Human Mouse-Takeover Yield (`> 40 px`) - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/automation.py` (`check_human_mouse_takeover`)

1. Start automation and manually nudge the mouse cursor `> 40 px` away from the board.

- **Pass criteria:**
  - Log prints `External pointer movement detected (dx=...px, dy=...px). Yielding for 1.5s...`.
  - Phase strip displays `WAITING` for ~1.5 s before resuming once the pointer stays still.

---

## 6. Always-On-Top Live Explainer HUD Layout - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/gui.py`

1. Launch `python main.py`, position in the left screen margin alongside the target window, and click inside the target window multiple times.
2. Start automation (`F6`) and verify 3-5 moves.
3. Toggle **Always On Top** off and back on, and open/close **Settings & Log**.

- **Pass criteria:**
  - The `430 px` dark HUD stays pinned above the target window without overlapping the board or static bottom anchors.
  - Every move refreshes the 5-layer preview (gold pair + cyan free tiles), `HOW IT CHOSE THIS MOVE` math card, Top 3 table, and bottom phase strip (`SETTLING` -> `READING` -> `EVALUATING` -> `DISPATCHING`).
  - **Settings & Log** drawer opens cleanly with buffered logs, speed presets, safety toggles, and 2-point fallback.

---

## 7. DPI Scaling & Privilege Elevation Check - `[MANUAL LIVE CHECK REQUIRED]`

**Files:** `src/win32_io.py`, `calibration/find_coords.py`

1. Test pointer alignment at `100%` display scaling (and verify `Per-Monitor V2` awareness if using `125%`/`150%`).
2. If the target window runs elevated (Administrator), confirm the **Relaunch Elevated** button in **Settings & Log** restores click delivery cleanly.
