"""Offline unit test suite covering CV detection, solver math, safety guards, and HUD."""

from __future__ import annotations

import ctypes
import random
import sys
import tkinter as tk
import unittest

import cv2
import numpy as np
import pyautogui

from calibration.calibrate_grid import compute_geometry_from_corners
from src import win32_io
from src.automation import AutomationController
from src.board_layout import (
    CROWN_SLOT,
    TURTLE_SLOTS,
    TURTLE_SLOT_SET,
    BoardGeometry,
    Slot,
    get_free_tiles,
    get_uncovered_tiles,
)
from src.config import DEFAULT_SAMPLE_IMAGE, SPEED_PRESETS
from src.detector import (
    BoardDetector,
    TileMatcher,
    detect_occupancy,
    is_start_screen,
    refine_grid,
    tile_present,
    verify_pair_removed,
    wait_until_stable,
)
from src.gui import MahjongLiveHUD
from src.solver import assign_symbol_clusters, board_to_text, choose_best_move, rank_moves


def _canonical_pair(a: Slot, b: Slot) -> tuple[Slot, Slot]:
    return (a, b) if a <= b else (b, a)


def _generate_solvable_turtle_board(rng: random.Random) -> dict[Slot, int]:
    """Reverse-construct a guaranteed-solvable 144-tile board (18 symbols x 8 copies)."""
    pair_symbols = [sym for sym in range(18) for _ in range(4)]
    rng.shuffle(pair_symbols)
    remaining = set(TURTLE_SLOTS)
    assignment: dict[Slot, int] = {}
    for sym in pair_symbols:
        free = get_free_tiles(remaining)
        if len(free) < 2:
            return _generate_solvable_turtle_board(rng)
        s1, s2 = rng.sample(free, 2)
        assignment[s1] = sym
        assignment[s2] = sym
        remaining.remove(s1)
        remaining.remove(s2)
    return assignment


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        img = cv2.imread(str(DEFAULT_SAMPLE_IMAGE))
        assert img is not None, f"Missing sample image: {DEFAULT_SAMPLE_IMAGE}"
        cls.sample_img = img
        cls.detector = BoardDetector()
        geom0, report = cls.detector.auto_detect_board_with_report(img)
        assert geom0 is not None, "Zero-click detection failed on sample image"
        cls.report = report
        cls.geom = refine_grid(img, geom0)
        cls.occupied = detect_occupancy(img, cls.geom)
        cls.free_tiles = get_free_tiles(cls.occupied)
        cls.matcher = TileMatcher(img, cls.geom, cls.occupied)
        cls.pairs, cls.clusters = cls.matcher.find_matching_pairs(cls.free_tiles, strict=True)

        # Build equivalence classes from strict ground-truth pairs on sample image
        parent: dict[Slot, Slot] = {s: s for s in cls.free_tiles}

        def find(u: Slot) -> Slot:
            while parent[u] != u:
                parent[u] = parent[parent[u]]
                u = parent[u]
            return u

        for s1, s2, _, _, _ in cls.pairs:
            r1, r2 = find(s1), find(s2)
            if r1 != r2:
                parent[r1] = r2

        cls.valid_gt_pairs: set[tuple[Slot, Slot]] = set()
        for i in range(len(cls.free_tiles)):
            for j in range(i + 1, len(cls.free_tiles)):
                if find(cls.free_tiles[i]) == find(cls.free_tiles[j]):
                    cls.valid_gt_pairs.add(_canonical_pair(cls.free_tiles[i], cls.free_tiles[j]))

    def test_01_turtle_geometry_invariants(self) -> None:
        self.assertEqual(len(TURTLE_SLOTS), 144)
        self.assertEqual(len(TURTLE_SLOT_SET), 144)
        counts = {z: sum(1 for s in TURTLE_SLOTS if s[0] == z) for z in range(5)}
        self.assertEqual(counts, {0: 87, 1: 36, 2: 16, 3: 4, 4: 1})
        self.assertEqual(len(get_uncovered_tiles(TURTLE_SLOT_SET)), 84)
        self.assertEqual(len(get_free_tiles(TURTLE_SLOT_SET)), 35)
        # Ensure unoccluded click offset stays inside the slot face rectangle
        for s in self.free_tiles:
            x0, y0, x1, y1 = self.geom.tile_rect_img(s)
            cx, cy = self.geom.tile_click_img(s, self.occupied)
            self.assertGreaterEqual(cx, x0)
            self.assertLessEqual(cx, x1)
            self.assertGreaterEqual(cy, y0)
            self.assertLessEqual(cy, y1)

    def test_02_corner_calibration_math(self) -> None:
        p1 = self.geom.tile_center_img((0, 2, 0))
        p2 = self.geom.tile_center_img((0, 24, 14))
        derived = compute_geometry_from_corners(p1, p2)
        self.assertAlmostEqual(derived.tw, self.geom.tw, delta=0.5)
        self.assertAlmostEqual(derived.th, self.geom.th, delta=0.5)
        self.assertAlmostEqual(derived.ox, self.geom.ox, delta=0.5)
        self.assertAlmostEqual(derived.oy, self.geom.oy, delta=0.5)
        with self.assertRaises(ValueError):
            compute_geometry_from_corners((100.0, 100.0), (105.0, 105.0))

    def test_03_zero_click_anchor_detection(self) -> None:
        self.assertEqual(self.report["method"], "ui_anchors")
        self.assertGreater(self.report["anchors"]["timer_label"]["score"], 0.90)
        self.assertGreater(self.report["anchors"]["score_label"]["score"], 0.90)
        self.assertGreater(self.report["anchors"]["restart_btn"]["score"], 0.80)
        self.assertFalse(is_start_screen(self.sample_img, self.geom))
        self.assertEqual(len(self.occupied), 144)
        self.assertEqual(len(self.free_tiles), 35)
        self.assertGreaterEqual(len(self.pairs), 25)
        self.assertLessEqual(max(self.clusters.values()), 8)

    def test_04_multiscale_and_tight_crop_stress(self) -> None:
        base = self.sample_img
        bh, bw = base.shape[:2]

        canvas = np.full((1080, 1920, 3), (24, 28, 34), dtype=np.uint8)
        canvas[120 : 120 + bh, 360 : 360 + bw] = base

        # Tight board-only crop removes bottom anchors & olive margins (triggers tile_cluster fallback)
        tight_crop = base[8:540, 160:960].copy()

        scenarios = [
            ("upscale_1600", cv2.resize(base, (1600, 1059), interpolation=cv2.INTER_LINEAR)),
            ("downscale_800", cv2.resize(base, (800, 530), interpolation=cv2.INTER_AREA)),
            ("embedded_1920x1080", canvas),
            ("tight_board_only", tight_crop),
        ]
        for name, frame in scenarios:
            g0, _ = self.detector.auto_detect_board_with_report(frame)
            self.assertIsNotNone(g0, f"{name}: detection returned None")
            g = refine_grid(frame, g0)
            occ = detect_occupancy(frame, g)
            free = get_free_tiles(occ)
            m = TileMatcher(frame, g, occ)
            pairs, _ = m.find_matching_pairs(free, strict=True)
            if len(pairs) < 15:
                pairs, _ = m.find_matching_pairs(free, strict=False)
            false_pos = [
                (s1, s2) for s1, s2, _, _, _ in pairs if _canonical_pair(s1, s2) not in self.valid_gt_pairs
            ]
            self.assertGreaterEqual(len(pairs), 15, f"{name}: too few pairs ({len(pairs)})")
            self.assertEqual(len(false_pos), 0, f"{name}: false positives {false_pos}")

    def test_05_midgame_erasure_and_removal_verification(self) -> None:
        ox, oy, tw, th = self.geom.ox, self.geom.oy, self.geom.tw, self.geom.th
        olive_src = self.sample_img[int(oy + 10) : int(oy + 10 + th + 10), int(ox - 110) : int(ox - 30)]
        erased = [
            (0, 0, 7),
            (0, 26, 7),
            (0, 28, 7),
            (0, 2, 0),
            (0, 24, 0),
            (0, 2, 14),
            (0, 24, 14),
            (0, 4, 4),
            (0, 22, 4),
            (0, 2, 6),
            (0, 24, 6),
            (0, 24, 8),
        ]
        mid_img = self.sample_img.copy()
        for s in erased:
            x0, y0, x1, y1 = self.geom.tile_rect_img(s)
            px0 = max(0, int(round(x0 - 3)))
            py0 = max(0, int(round(y0 - 3)))
            px1 = min(mid_img.shape[1], int(round(x1 + 9)))
            py1 = min(mid_img.shape[0], int(round(y1 + 10)))
            mid_img[py0:py1, px0:px1] = cv2.resize(olive_src, (px1 - px0, py1 - py0))

        occ_mid = detect_occupancy(mid_img, self.geom)
        self.assertLessEqual(len(occ_mid), 132)
        for s in erased:
            self.assertNotIn(s, occ_mid)

        ok_rem, _ = verify_pair_removed(self.sample_img, mid_img, self.geom, (0, 2, 0), (0, 24, 0))
        ok_same, _ = verify_pair_removed(self.sample_img, mid_img, self.geom, CROWN_SLOT, (1, 18, 6))
        self.assertTrue(ok_rem)
        self.assertFalse(ok_same)

    def test_06_occlusion_and_unknown_cell_rejection(self) -> None:
        occluded = self.sample_img.copy()
        target = (0, 2, 0)
        x0, y0, x1, y1 = self.geom.tile_rect_img(target)
        # Paint dark opaque modal overlay over target tile
        occluded[int(y0) : int(y1), int(x0) : int(x1)] = (25, 25, 28)
        self.assertFalse(tile_present(occluded, self.geom, target))
        m_occ = TileMatcher(occluded, self.geom, self.occupied)
        pairs, _ = m_occ.find_matching_pairs(self.free_tiles, strict=True)
        self.assertIn(target, m_occ.rejected_slots(self.free_tiles))
        self.assertFalse(any(target in (s1, s2) for s1, s2, _, _, _ in pairs))

    def test_07_solver_score_breakdown_and_ascii_contract(self) -> None:
        labels, sizes = assign_symbol_clusters(self.free_tiles, self.pairs)
        ranked = rank_moves(self.occupied, self.free_tiles, self.pairs, free_clusters=sizes)
        self.assertGreater(len(ranked), 0)
        best = ranked[0]
        self.assertIn(CROWN_SLOT, (best["s1"], best["s2"]))
        bd = best["score_breakdown"]
        sum_parts = (
            bd["peak_bonus"]
            + bd["wing_bonus"]
            + bd["layer_score"]
            + bd["uncover_bonus"]
            + bd["unlock_bonus"]
            + bd["chain_bonus"]
            + bd["quad_bonus"]
            + bd["dead_end_penalty"]
            + bd["match_bonus"]
        )
        self.assertAlmostEqual(sum_parts, best["score"], delta=0.05)

        # Dead-end penalty triggers on a single remaining disjoint pair with 0 unlocks
        dead_occ = {(0, 2, 0), (0, 24, 0), (0, 2, 14), (0, 24, 14)}
        dead_free = list(dead_occ)
        dead_pairs = [((0, 2, 0), (0, 24, 0), 0.90, 0.95, 4.0)]
        dead_best = choose_best_move(dead_occ, dead_free, dead_pairs)
        self.assertIsNotNone(dead_best)
        self.assertEqual(dead_best["score_breakdown"]["dead_end_penalty"], -120.0)

        txt = board_to_text(self.occupied, free_tiles=self.free_tiles, symbol_labels=labels)
        self.assertIn("L4 (1/1 crown):", txt)
        self.assertIn("L0 (base + wings):", txt)

    def test_08_solver_50_board_simulation(self) -> None:
        rng = random.Random(42)
        wins = 0
        elapsed_total = 0.0
        for _ in range(50):
            board = _generate_solvable_turtle_board(rng)
            occ = set(TURTLE_SLOTS)
            import time

            t0 = time.perf_counter()
            while occ:
                free = get_free_tiles(occ)
                by_sym: dict[int, list[Slot]] = {}
                for s in free:
                    by_sym.setdefault(board[s], []).append(s)
                pairs: list[tuple[Slot, Slot, float, float, float]] = []
                clusters: dict[Slot, int] = {}
                for grp in by_sym.values():
                    cnt = len(grp)
                    for s in grp:
                        clusters[s] = cnt
                    for i in range(cnt):
                        for j in range(i + 1, cnt):
                            pairs.append((grp[i], grp[j], 0.95, 0.99, 2.0))
                if not pairs:
                    break
                best = choose_best_move(occ, free, pairs, free_clusters=clusters)
                if best is None:
                    break
                occ.remove(best["s1"])
                occ.remove(best["s2"])
            elapsed_total += time.perf_counter() - t0
            if not occ:
                wins += 1

        avg_ms = (elapsed_total / 50.0) * 1000.0
        win_rate = (wins / 50.0) * 100.0
        self.assertGreaterEqual(win_rate, 85.0)
        self.assertLess(avg_ms, 150.0)

    def test_09_safety_guards_and_stability_gate(self) -> None:
        self.assertTrue(pyautogui.FAILSAFE)
        self.assertEqual(set(SPEED_PRESETS.keys()), {"safe", "fast", "ultra"})
        if sys.platform == "win32":
            self.assertEqual(ctypes.sizeof(win32_io.INPUT), 40)

        # Pause/resume separates state and clears failure counters
        ctrl = AutomationController(detector=self.detector)
        ctrl.is_running = True
        ctrl.is_paused = False
        ctrl.consecutive_failures = 2
        ctrl.blacklisted.add(((0, 2, 0), (0, 24, 0)))
        ctrl.pause()
        self.assertTrue(ctrl.is_running)
        self.assertTrue(ctrl.is_paused)
        ctrl.pause()
        self.assertTrue(ctrl.is_running)
        self.assertFalse(ctrl.is_paused)
        self.assertEqual(ctrl.consecutive_failures, 0)
        self.assertEqual(len(ctrl.blacklisted), 0)

        # wait_until_stable settles on identical synthetic frames
        static = np.full((64, 64, 3), 120, dtype=np.uint8)
        _, stable = wait_until_stable(
            lambda: static,
            required_frames=2,
            interval_sec=0.01,
            max_wait_sec=0.25,
        )
        self.assertTrue(stable)

    def test_10_headless_tkinter_hud_smoke(self) -> None:
        root = tk.Tk()
        root.withdraw()
        hud = MahjongLiveHUD(root)
        try:
            labels, sizes = assign_symbol_clusters(self.free_tiles, self.pairs)
            ranked = rank_moves(self.occupied, self.free_tiles, self.pairs, free_clusters=sizes)
            payload = hud.controller.build_decision_payload(
                occupied=self.occupied,
                free_tiles=self.free_tiles,
                pairs=self.pairs,
                ranked=ranked,
                labels=labels,
                detect_method=self.report["method"],
                read_ms=35.0,
                solve_ms=1.2,
            )
            hud._apply_decision_ui(payload)
            hud._apply_status_ui("RUNNING")
            hud._apply_phase_ui("EVALUATING")
            hud.toggle_settings_drawer()
            root.update_idletasks()
            self.assertIsNotNone(hud._settings_window)
            self.assertIn("pts", hud.lbl_headline.cget("text"))
            self.assertEqual(hud.lbl_phase.cget("text"), "EVALUATING")
            hud.toggle_settings_drawer()
            self.assertIsNone(hud._settings_window)
        finally:
            hud._on_close()


if __name__ == "__main__":
    unittest.main()
