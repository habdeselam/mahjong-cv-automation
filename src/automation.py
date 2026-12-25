"""Safety-guarded GUI automation controller with pause/stop separation and live telemetry."""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

import pyautogui

from .board_layout import BoardGeometry, Slot, get_free_tiles
from .config import (
    HUMAN_TAKEOVER_PX_THRESHOLD,
    HUMAN_TAKEOVER_YIELD_SEC,
    INTERRUPT_SLICE_SEC,
    MAX_CONSECUTIVE_FAILURES,
    MAX_RECALIBRATIONS,
    SPEED_PRESETS,
)
from .detector import (
    BoardDetector,
    ScreenCapturer,
    TileMatcher,
    detect_occupancy,
    is_start_screen,
    refine_grid,
    tile_present,
    verify_pair_removed,
    wait_until_stable,
)
from .solver import assign_symbol_clusters, rank_moves
from .win32_io import (
    WindowInfo,
    bring_to_front,
    find_target_window,
    get_cursor_pos,
    is_corner_failsafe_triggered,
    is_current_process_elevated,
    is_esc_down as win32_is_esc_down,
    safe_mouse_up,
    send_mouse_click,
    send_mouse_move,
)

# Enforce PyAutoGUI corner fail-safe unconditionally
pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.0


def is_esc_down() -> bool:
    """Return True if Escape is held or cursor sits in a screen corner."""
    return win32_is_esc_down()


def safe_release_mouse() -> None:
    """Best-effort mouse button release via Win32 and PyAutoGUI without masking aborts."""
    safe_mouse_up()
    try:
        pyautogui.mouseUp()
    except Exception:
        pass


class AutomationController:
    """Thread-safe RPA loop with 3-layer fail-safe controls and live explainer telemetry."""

    def __init__(
        self,
        detector: BoardDetector | None = None,
        on_status_change: Callable[[str], None] | None = None,
        on_phase_callback: Callable[[str], None] | None = None,
        on_decision_callback: Callable[[dict[str, Any]], None] | None = None,
        on_log_callback: Callable[[str], None] | None = None,
    ) -> None:
        self.detector = detector or BoardDetector()
        self.on_status_change = on_status_change
        self.on_phase_callback = on_phase_callback
        self.on_decision_callback = on_decision_callback
        self.on_log_callback = on_log_callback

        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.is_running = False
        self.is_paused = False
        self.pairs_cleared = 0
        self.consecutive_failures = 0
        self.blacklisted: set[tuple[Slot, Slot]] = set()
        self.geom: BoardGeometry | None = None
        self._last_auto_pos: tuple[int, int] | None = None
        self._start_ts = 0.0

        # Configurable runtime flags
        self.window_keywords: list[str] = []
        self.speed_preset = "fast"
        self.auto_stabilize = True
        self.auto_start_modal = True
        self.auto_restart_on_clear = False
        self.human_yield_enabled = True

    def apply_settings(self, settings: dict[str, Any]) -> None:
        raw_rect = settings.get("panel_rect")
        if isinstance(raw_rect, list) and len(raw_rect) == 4:
            self.geom = BoardGeometry.from_panel_rect(tuple(int(v) for v in raw_rect))
        self.window_keywords = list(settings.get("window_title_keywords") or [])
        preset = str(settings.get("speed_preset", "fast"))
        self.speed_preset = preset if preset in SPEED_PRESETS else "fast"
        self.auto_stabilize = bool(settings.get("auto_stabilize", True))
        self.auto_start_modal = bool(settings.get("auto_start_modal", True))
        self.auto_restart_on_clear = bool(settings.get("auto_restart_on_clear", False))
        self.human_yield_enabled = bool(settings.get("human_yield_enabled", True))

    def _log(self, msg: str) -> None:
        if self.on_log_callback is not None:
            try:
                self.on_log_callback(msg)
            except Exception:
                pass

    def _set_status(self, status: str) -> None:
        if self.on_status_change is not None:
            try:
                self.on_status_change(status)
            except Exception:
                pass

    def _set_phase(self, phase: str) -> None:
        if self.on_phase_callback is not None:
            try:
                self.on_phase_callback(phase)
            except Exception:
                pass

    def _emit_decision(self, payload: dict[str, Any]) -> None:
        if self.on_decision_callback is not None:
            try:
                self.on_decision_callback(payload)
            except Exception:
                pass

    def elapsed_sec(self) -> float:
        if not self.is_running or self._start_ts <= 0.0:
            return 0.0
        return time.perf_counter() - self._start_ts

    def _check_abort(self) -> bool:
        if not self.is_running or self.is_paused:
            return True
        if is_esc_down() or is_corner_failsafe_triggered():
            self._log("[Esc/Corner] Killswitch triggered. Halting.")
            self.is_running = False
            self.is_paused = False
            return True
        return False

    def _sleep_interruptible(self, seconds: float) -> bool:
        """Sleep up to `seconds` in <= 50ms slices; return True if aborted or paused."""
        end_t = time.perf_counter() + max(0.0, seconds)
        while time.perf_counter() < end_t:
            if self._check_abort():
                return True
            remaining = end_t - time.perf_counter()
            time.sleep(min(INTERRUPT_SLICE_SEC, max(0.005, remaining)))
        return self._check_abort()

    def check_human_mouse_takeover(self, threshold_px: int = HUMAN_TAKEOVER_PX_THRESHOLD) -> bool:
        """Return True if the user moved the mouse more than `threshold_px` from last dispatch."""
        if not self.human_yield_enabled or self._last_auto_pos is None:
            return False
        pos = get_cursor_pos()
        if pos is None:
            return False
        dx = pos[0] - self._last_auto_pos[0]
        dy = pos[1] - self._last_auto_pos[1]
        dist = math.hypot(dx, dy)
        if dist > float(threshold_px):
            self._log(
                f"External pointer movement detected (dx={dx}px, dy={dy}px). "
                f"Yielding for {HUMAN_TAKEOVER_YIELD_SEC:.1f}s..."
            )
            self._last_auto_pos = None
            return True
        return False

    def _dispatch_move(self, x: int, y: int) -> None:
        if is_corner_failsafe_triggered():
            raise pyautogui.FailSafeException("Pointer reached corner fail-safe zone.")
        send_mouse_move(x, y)
        self._last_auto_pos = (int(x), int(y))

    def _dispatch_click(self, x: int, y: int, hold_ms: int) -> None:
        if is_corner_failsafe_triggered():
            raise pyautogui.FailSafeException("Pointer reached corner fail-safe zone.")
        try:
            send_mouse_click(x, y, hold_ms=hold_ms)
            self._last_auto_pos = (int(x), int(y))
        finally:
            safe_release_mouse()

    def _capture_target(
        self, capturer: ScreenCapturer, win_info: WindowInfo | None
    ) -> tuple[Any, tuple[int, int]]:
        if win_info is not None and win_info.width >= 200 and win_info.height >= 150 and not win_info.is_iconic:
            img = capturer.grab_region(win_info.left, win_info.top, win_info.width, win_info.height)
            return img, (win_info.left, win_info.top)
        return capturer.grab_primary_monitor()

    def _locate_board(
        self, capturer: ScreenCapturer, win_info: WindowInfo | None
    ) -> tuple[Any, BoardGeometry | None, WindowInfo | None, dict[str, Any]]:
        active_win = win_info
        img, origin = self._capture_target(capturer, active_win)
        geom, report = self.detector.auto_detect_board_with_report(img, screen_origin=origin)
        if geom is None and active_win is not None:
            active_win = None
            img, origin = capturer.grab_primary_monitor()
            geom, report = self.detector.auto_detect_board_with_report(img, screen_origin=origin)
        if geom is not None and not is_start_screen(img, geom):
            geom = refine_grid(img, geom)
        return img, geom, active_win, report

    def build_decision_payload(
        self,
        occupied: set[Slot],
        free_tiles: list[Slot],
        pairs: list[tuple[Slot, Slot, float, float, float]],
        ranked: list[dict[str, Any]],
        labels: dict[Slot, str],
        detect_method: str,
        read_ms: float,
        solve_ms: float,
        rejected_count: int = 0,
    ) -> dict[str, Any]:
        return {
            "occupied": set(occupied),
            "free_tiles": list(free_tiles),
            "pairs_count": len(pairs),
            "best_move": ranked[0] if ranked else None,
            "top_candidates": ranked[:5],
            "symbol_labels": dict(labels),
            "detect_method": detect_method,
            "read_ms": round(read_ms, 2),
            "solve_ms": round(solve_ms, 2),
            "rejected_count": rejected_count,
            "pairs_cleared": self.pairs_cleared,
            "elapsed_sec": self.elapsed_sec(),
        }

    def scan_once(self) -> dict[str, Any]:
        """Run non-destructive zero-click detection, matching, and move ranking once."""
        self._set_phase("READING")
        win_info = find_target_window(self.window_keywords)
        with ScreenCapturer() as capturer:
            img, geom, active_win, report = self._locate_board(capturer, win_info)
        if geom is None:
            self._set_phase("IDLE")
            return {"ok": False, "state": "not_found", "message": "Board panel not found on screen."}

        self.geom = geom
        if is_start_screen(img, geom):
            self._set_phase("IDLE")
            return {
                "ok": True,
                "state": "start_screen",
                "detect_method": report["method"],
                "message": "Detected start instructions modal.",
            }

        t_read = time.perf_counter()
        occupied = detect_occupancy(img, geom)
        free_tiles = get_free_tiles(occupied)
        matcher = TileMatcher(img, geom, occupied)
        pairs, clusters = matcher.find_matching_pairs(free_tiles, strict=True)
        if not pairs:
            pairs, clusters = matcher.find_matching_pairs(free_tiles, strict=False)
        rejected = matcher.rejected_slots(free_tiles)
        read_ms = (time.perf_counter() - t_read) * 1000.0

        self._set_phase("EVALUATING")
        t_solve = time.perf_counter()
        labels, _ = assign_symbol_clusters(free_tiles, pairs)
        ranked = rank_moves(occupied, free_tiles, pairs, free_clusters=clusters)
        solve_ms = (time.perf_counter() - t_solve) * 1000.0

        payload = self.build_decision_payload(
            occupied=occupied,
            free_tiles=free_tiles,
            pairs=pairs,
            ranked=ranked,
            labels=labels,
            detect_method=report["method"],
            read_ms=read_ms,
            solve_ms=solve_ms,
            rejected_count=len(rejected),
        )
        self._emit_decision(payload)
        self._set_phase("IDLE")
        return {
            "ok": True,
            "state": "board",
            "tiles_left": len(occupied),
            "free_count": len(free_tiles),
            "pair_count": len(pairs),
            "detect_method": report["method"],
            "window_found": active_win is not None,
            "payload": payload,
            "message": (
                f"Detected {len(occupied)} tiles, {len(free_tiles)} free, "
                f"{len(pairs)} pairs via {report['method']}."
            ),
        }

    def execute_single_step(self) -> tuple[bool, str]:
        """Execute a single safe matched pair click without starting the continuous loop."""
        scan = self.scan_once()
        if not scan.get("ok") or scan.get("state") != "board":
            return False, str(scan.get("message", "No active board found."))
        payload = scan["payload"]
        best = payload.get("best_move")
        if best is None or self.geom is None:
            return False, "No valid matching pairs available."
        preset = SPEED_PRESETS.get(self.speed_preset, SPEED_PRESETS["fast"])
        occupied = payload["occupied"]
        p1 = self.geom.tile_click_screen(best["s1"], occupied)
        p2 = self.geom.tile_click_screen(best["s2"], occupied)
        nx, ny = self.geom.neutral_point_screen()
        self._set_phase("DISPATCHING")
        try:
            self._dispatch_click(p1[0], p1[1], hold_ms=preset["click_hold_ms"])
            time.sleep(preset["click_gap_ms"] / 1000.0)
            self._dispatch_click(p2[0], p2[1], hold_ms=preset["click_hold_ms"])
            self._dispatch_move(nx, ny)
        except pyautogui.FailSafeException:
            self._set_phase("STOPPED")
            return False, "PyAutoGUI corner fail-safe triggered during single step."
        finally:
            safe_release_mouse()
        self._set_phase("IDLE")
        return True, f"Dispatched {best['s1']} <-> {best['s2']} ({best['score']:.1f} pts)."

    def start(self) -> bool:
        with self._lock:
            if self.is_running:
                if self.is_paused:
                    self.is_paused = False
                    self.consecutive_failures = 0
                    self.blacklisted.clear()
                    self._last_auto_pos = None
                    self._log("Resumed (cleared failure counter and blacklist).")
                    self._set_status("RUNNING")
                    return True
                return False
            self.is_running = True
            self.is_paused = False
            self.pairs_cleared = 0
            self.consecutive_failures = 0
            self.blacklisted.clear()
            self._last_auto_pos = None
            self._start_ts = time.perf_counter()

        self._set_status("RUNNING")
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True

    def pause(self) -> None:
        """Toggle pause without terminating the worker thread."""
        with self._lock:
            if not self.is_running:
                return
            if self.is_paused:
                self.is_paused = False
                self.consecutive_failures = 0
                self.blacklisted.clear()
                self._last_auto_pos = None
                self._log("Resumed automation (failure counter reset).")
                self._set_status("RUNNING")
            else:
                self.is_paused = True
                self._log("Paused automation.")
                self._set_status("PAUSED")
                self._set_phase("PAUSED")

    def stop(self) -> None:
        with self._lock:
            self.is_running = False
            self.is_paused = False
        safe_release_mouse()
        self._set_status("STOPPED")
        self._set_phase("STOPPED")

    def _run_loop(self) -> None:
        preset = SPEED_PRESETS.get(self.speed_preset, SPEED_PRESETS["fast"])
        hold_ms = preset["click_hold_ms"]
        gap_sec = preset["click_gap_ms"] / 1000.0
        poll_sec = preset["poll_interval_ms"] / 1000.0
        max_verify_sec = preset["max_verify_ms"] / 1000.0

        self._log(f"Pipeline started (preset={self.speed_preset}, stabilize={self.auto_stabilize}).")
        try:
            win_info = find_target_window(self.window_keywords)
            if win_info is not None:
                if win_info.target_elevated is not False and not is_current_process_elevated():
                    self._log("Target window appears elevated. Relaunch with matching privileges.")
                    return
                bring_to_front(win_info.hwnd)
                if self._sleep_interruptible(0.18):
                    return
                win_info = find_target_window(self.window_keywords) or win_info

            with ScreenCapturer() as capturer:
                img, geom, win_info, report = self._locate_board(capturer, win_info)
                if geom is None:
                    if self.geom is not None:
                        geom = self.geom
                        detect_method = "saved_fallback"
                        self._log("Auto-detect missed; using saved panel_rect fallback.")
                    else:
                        self._log("Board panel not found on screen. Open target window first.")
                        return
                else:
                    self.geom = geom
                    detect_method = report["method"]
                    self._log(f"Auto-detected panel {geom.panel_rect} via {detect_method}.")

                nx, ny = geom.neutral_point_screen()
                self._dispatch_move(nx, ny)
                occupied: set[Slot] | None = None
                recalibrations = 0

                while self.is_running:
                    # Pause check never terminates the worker loop
                    if self.is_paused:
                        self._set_phase("PAUSED")
                        if is_esc_down() or is_corner_failsafe_triggered():
                            self._log("[Esc/Corner] Killswitch triggered while paused. Stopping.")
                            break
                        time.sleep(INTERRUPT_SLICE_SEC)
                        continue

                    if self._check_abort():
                        break

                    if self.check_human_mouse_takeover():
                        self._set_phase("WAITING")
                        if self._sleep_interruptible(HUMAN_TAKEOVER_YIELD_SEC):
                            continue
                        continue

                    if self.auto_stabilize:
                        self._set_phase("SETTLING")
                        before_bgr, _ = wait_until_stable(
                            lambda: self._capture_target(capturer, win_info)[0],
                            panel_rect=geom.panel_rect,
                            abort_check=self._check_abort,
                        )
                    else:
                        before_bgr, _ = self._capture_target(capturer, win_info)

                    if not self.is_running:
                        break
                    if self.is_paused:
                        continue

                    if is_start_screen(before_bgr, geom):
                        occupied = None
                        if self.auto_start_modal:
                            self._set_phase("DISPATCHING")
                            sx, sy = geom.start_button_screen()
                            self._dispatch_click(sx, sy, hold_ms=hold_ms)
                            self._dispatch_move(nx, ny)
                            deadline = time.perf_counter() + 4.0
                            while time.perf_counter() < deadline:
                                if self._sleep_interruptible(0.15):
                                    break
                                probe, _ = self._capture_target(capturer, win_info)
                                if not is_start_screen(probe, geom):
                                    geom = refine_grid(probe, geom)
                                    self.geom = geom
                                    self.blacklisted.clear()
                                    self.consecutive_failures = 0
                                    break
                            continue
                        self._set_phase("WAITING")
                        self._sleep_interruptible(0.30)
                        continue

                    self._set_phase("READING")
                    t_read = time.perf_counter()
                    if occupied is None:
                        occupied = detect_occupancy(before_bgr, geom)
                    if len(occupied) == 0:
                        self._log(f"Board cleared! pairs_cleared={self.pairs_cleared}")
                        if self.auto_restart_on_clear:
                            if self._sleep_interruptible(1.2):
                                continue
                            rx, ry = geom.restart_button_screen()
                            self._dispatch_click(rx, ry, hold_ms=hold_ms)
                            self._dispatch_move(nx, ny)
                            occupied = None
                            self.blacklisted.clear()
                            self.consecutive_failures = 0
                            self._sleep_interruptible(0.6)
                            continue
                        break

                    free_tiles = get_free_tiles(occupied)
                    matcher = TileMatcher(before_bgr, geom, occupied)
                    pairs, clusters = matcher.find_matching_pairs(
                        free_tiles, strict=True, blacklisted=self.blacklisted
                    )
                    if not pairs:
                        pairs, clusters = matcher.find_matching_pairs(
                            free_tiles, strict=False, blacklisted=self.blacklisted
                        )
                    rejected = matcher.rejected_slots(free_tiles)
                    read_ms = (time.perf_counter() - t_read) * 1000.0

                    if not pairs:
                        if self._sleep_interruptible(0.22):
                            continue
                        retry_bgr, _ = self._capture_target(capturer, win_info)
                        occupied = detect_occupancy(retry_bgr, geom)
                        if not occupied:
                            continue
                        free_tiles = get_free_tiles(occupied)
                        matcher = TileMatcher(retry_bgr, geom, occupied)
                        pairs, clusters = matcher.find_matching_pairs(
                            free_tiles, strict=False, blacklisted=self.blacklisted
                        )
                        before_bgr = retry_bgr

                    if not pairs:
                        if self.blacklisted and recalibrations < MAX_RECALIBRATIONS:
                            self.blacklisted.clear()
                            occupied = None
                            recalibrations += 1
                            _, new_geom, win_info, rep2 = self._locate_board(capturer, win_info)
                            if new_geom is not None:
                                geom = new_geom
                                self.geom = geom
                                detect_method = rep2["method"]
                                nx, ny = geom.neutral_point_screen()
                            continue
                        self._log(f"No valid pairs left ({len(occupied)} tiles remaining).")
                        break

                    self._set_phase("EVALUATING")
                    t_solve = time.perf_counter()
                    labels, _ = assign_symbol_clusters(free_tiles, pairs)
                    ranked = rank_moves(occupied, free_tiles, pairs, free_clusters=clusters)
                    solve_ms = (time.perf_counter() - t_solve) * 1000.0
                    best = ranked[0]
                    s1, s2 = best["s1"], best["s2"]

                    self._emit_decision(
                        self.build_decision_payload(
                            occupied=occupied,
                            free_tiles=free_tiles,
                            pairs=pairs,
                            ranked=ranked,
                            labels=labels,
                            detect_method=detect_method,
                            read_ms=read_ms,
                            solve_ms=solve_ms,
                            rejected_count=len(rejected),
                        )
                    )

                    self._set_phase("DISPATCHING")
                    p1 = geom.tile_click_screen(s1, occupied)
                    p2 = geom.tile_click_screen(s2, occupied)
                    self._dispatch_click(p1[0], p1[1], hold_ms=hold_ms)
                    if self._sleep_interruptible(gap_sec):
                        continue
                    self._dispatch_click(p2[0], p2[1], hold_ms=hold_ms)
                    self._dispatch_move(nx, ny)

                    removed = False
                    v_deadline = time.perf_counter() + max_verify_sec
                    while time.perf_counter() < v_deadline:
                        if self._sleep_interruptible(poll_sec):
                            break
                        after_bgr, _ = self._capture_target(capturer, win_info)
                        removed, _ = verify_pair_removed(before_bgr, after_bgr, geom, s1, s2)
                        if removed:
                            break

                    if not self.is_running or self.is_paused:
                        continue

                    if removed:
                        occupied.discard(s1)
                        occupied.discard(s2)
                        self.pairs_cleared += 1
                        self.consecutive_failures = 0
                        self.blacklisted.clear()
                    else:
                        self.consecutive_failures += 1
                        self._dispatch_click(nx, ny, hold_ms=hold_ms)
                        if self._sleep_interruptible(0.05):
                            continue
                        chk_bgr, _ = self._capture_target(capturer, win_info)
                        _, chk_info = verify_pair_removed(before_bgr, chk_bgr, geom, s1, s2)
                        s1_here = tile_present(chk_bgr, geom, s1)
                        s2_here = tile_present(chk_bgr, geom, s2)
                        if not s1_here and not s2_here:
                            occupied.discard(s1)
                            occupied.discard(s2)
                            self.pairs_cleared += 1
                            self.consecutive_failures = 0
                            self.blacklisted.clear()
                            continue
                        if chk_info["r1"] and s1_here:
                            self._dispatch_click(p1[0], p1[1], hold_ms=hold_ms)
                            self._dispatch_move(nx, ny)
                        elif chk_info["r2"] and s2_here:
                            self._dispatch_click(p2[0], p2[1], hold_ms=hold_ms)
                            self._dispatch_move(nx, ny)

                        self.blacklisted.add((s1, s2))
                        self._log(
                            f"Pair unverified {s1}<->{s2} (failure {self.consecutive_failures}/{MAX_CONSECUTIVE_FAILURES})."
                        )
                        if self.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                            recalibrations += 1
                            if recalibrations > MAX_RECALIBRATIONS:
                                self._log("Auto-paused after repeated verification failures.")
                                self.is_paused = True
                                self._set_status("PAUSED")
                                self._set_phase("PAUSED")
                                continue
                            _, new_geom, win_info, rep2 = self._locate_board(capturer, win_info)
                            if new_geom is not None:
                                geom = new_geom
                                self.geom = geom
                                detect_method = rep2["method"]
                                nx, ny = geom.neutral_point_screen()
                            occupied = None
                            self.blacklisted.clear()
                            self.consecutive_failures = 0
        except pyautogui.FailSafeException:
            self._log("PyAutoGUI corner fail-safe triggered. Halting.")
        except Exception as exc:
            self._log(f"Unhandled automation error: {exc}")
        finally:
            safe_release_mouse()
            self.is_running = False
            self.is_paused = False
            self._set_status("STOPPED")
            self._set_phase("STOPPED")
