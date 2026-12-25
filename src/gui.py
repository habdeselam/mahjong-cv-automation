"""Compact dark-themed Always-On-Top Live Explainer HUD for 5-layer Mahjong CV."""

from __future__ import annotations

from collections import deque
import os
import time
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from calibration.calibrate_grid import compute_geometry_from_corners

from .automation import AutomationController
from .board_layout import TURTLE_SLOTS, Slot, get_uncovered_tiles
from .config import RATIO_LDX, RATIO_LDY, SPEED_PRESETS, load_settings, save_settings
from .detector import BoardDetector
from .win32_io import enable_dpi_awareness, is_current_process_elevated, relaunch_as_admin

try:
    import keyboard

    HAS_KEYBOARD = True
except ImportError:
    keyboard = None  # type: ignore[assignment]
    HAS_KEYBOARD = False

# Cohesive dark-card HUD palette
BG = "#14161B"
CARD = "#1D2129"
INSET = "#161920"
BORDER = "#2C323E"
TEXT_PRIMARY = "#F2F4F8"
TEXT_MUTED = "#9AA4B2"
GOLD = "#FFD700"
CYAN = "#4CC9F0"
EMERALD = "#43B581"
AMBER = "#FAA61A"
CRIMSON = "#EF4444"
BLUE = "#3B82F6"
SLATE_TILE = "#343B47"
LAYER_FILLS = {
    0: "#2E3542",
    1: "#364152",
    2: "#3F4E63",
    3: "#4B5E78",
    4: "#59708F",
}


def _fmt_slot(slot: Slot) -> str:
    return f"L{slot[0]}({slot[1]},{slot[2]})"


class MahjongLiveHUD:
    """Compact 430 px always-on-top live vision & reasoning companion window."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("3D Mahjong CV Live HUD")
        self.root.geometry("430x830+16+56")
        self.root.minsize(400, 680)
        self.root.configure(bg=BG)

        self.settings = load_settings()
        self.always_on_top = bool(self.settings.get("always_on_top", True))
        self.root.attributes("-topmost", self.always_on_top)

        self.detector = BoardDetector()
        self.controller = AutomationController(
            detector=self.detector,
            on_status_change=self._on_status_update,
            on_phase_callback=self._on_phase_update,
            on_decision_callback=self._on_decision_update,
            on_log_callback=self.log,
        )
        self.controller.apply_settings(self.settings)

        self.last_payload: dict[str, Any] | None = None
        self._hotkey_handles: list[Any] = []
        self._log_buffer: deque[str] = deque(maxlen=200)
        self._settings_window: tk.Toplevel | None = None
        self._txt_log: tk.Text | None = None
        self._lbl_roi_drawer: tk.Label | None = None
        self._cmb_speed: ttk.Combobox | None = None

        self._var_topmost = tk.BooleanVar(value=self.always_on_top)
        self._var_stabilize = tk.BooleanVar(value=self.controller.auto_stabilize)
        self._var_auto_start = tk.BooleanVar(value=self.controller.auto_start_modal)
        self._var_auto_restart = tk.BooleanVar(value=self.controller.auto_restart_on_clear)
        self._var_human_yield = tk.BooleanVar(value=self.controller.human_yield_enabled)

        self._configure_styles()
        self._build_ui()
        self._setup_hotkeys()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.log(
            "HUD initialized (Always-On-Top enabled)."
            if self.always_on_top
            else "HUD initialized."
        )

    def _configure_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.TCheckbutton",
            background=CARD,
            foreground=TEXT_PRIMARY,
            font=("Segoe UI", 9),
        )
        style.map(
            "Dark.TCheckbutton",
            background=[("active", CARD)],
            foreground=[("active", TEXT_PRIMARY)],
        )

    def _build_ui(self) -> None:
        # 1. Header Bar
        header = tk.Frame(self.root, bg=CARD, padx=10, pady=8, highlightbackground=BORDER, highlightthickness=1)
        header.pack(fill=tk.X, padx=8, pady=(8, 6))

        top_row = tk.Frame(header, bg=CARD)
        top_row.pack(fill=tk.X)

        tk.Label(
            top_row,
            text="3D Mahjong CV Live HUD",
            font=("Segoe UI", 12, "bold"),
            fg=TEXT_PRIMARY,
            bg=CARD,
        ).pack(side=tk.LEFT)

        self.status_badge = tk.Label(
            top_row,
            text="STOPPED",
            font=("Segoe UI", 8, "bold"),
            fg=CRIMSON,
            bg=INSET,
            padx=8,
            pady=2,
            highlightbackground=CRIMSON,
            highlightthickness=1,
        )
        self.status_badge.pack(side=tk.RIGHT)

        sub_row = tk.Frame(header, bg=CARD)
        sub_row.pack(fill=tk.X, pady=(6, 0))

        ttk.Checkbutton(
            sub_row,
            text="Always On Top",
            variable=self._var_topmost,
            command=self._on_topmost_toggle,
            style="Dark.TCheckbutton",
        ).pack(side=tk.LEFT)

        self.btn_settings = tk.Button(
            sub_row,
            text="Settings & Log",
            font=("Segoe UI", 8, "bold"),
            bg=INSET,
            fg=TEXT_PRIMARY,
            activebackground=BORDER,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            padx=10,
            pady=3,
            cursor="hand2",
            highlightbackground=BORDER,
            highlightthickness=1,
            command=self.toggle_settings_drawer,
        )
        self.btn_settings.pack(side=tk.RIGHT)

        # 2. Single-row Action Controls
        actions = tk.Frame(self.root, bg=BG)
        actions.pack(fill=tk.X, padx=8, pady=(0, 6))

        self.btn_start = tk.Button(
            actions,
            text="START (F6)",
            font=("Segoe UI", 9, "bold"),
            bg=EMERALD,
            fg="#FFFFFF",
            activebackground="#36996B",
            activeforeground="#FFFFFF",
            relief=tk.FLAT,
            pady=6,
            cursor="hand2",
            command=self.toggle_run,
        )
        self.btn_start.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))

        for label, cmd, fg_col in (
            ("Step", self.action_single_step, TEXT_PRIMARY),
            ("Scan", self.action_scan, CYAN),
            ("Stop", self.action_stop, CRIMSON),
        ):
            tk.Button(
                actions,
                text=label,
                font=("Segoe UI", 9, "bold"),
                bg=CARD,
                fg=fg_col,
                activebackground=BORDER,
                activeforeground=fg_col,
                relief=tk.FLAT,
                padx=12,
                pady=6,
                cursor="hand2",
                highlightbackground=BORDER,
                highlightthickness=1,
                command=cmd,
            ).pack(side=tk.LEFT, padx=(0, 4) if label != "Stop" else 0)

        # 3. Hero Panel: Live 5-Layer Vision & Move Preview
        preview_card = tk.Frame(self.root, bg=CARD, padx=8, pady=8, highlightbackground=BORDER, highlightthickness=1)
        preview_card.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 6))

        p_hdr = tk.Frame(preview_card, bg=CARD)
        p_hdr.pack(fill=tk.X, pady=(0, 4))
        tk.Label(
            p_hdr,
            text="LIVE VISION & MOVE PREVIEW",
            font=("Segoe UI", 8, "bold"),
            fg=CYAN,
            bg=CARD,
        ).pack(side=tk.LEFT)
        tk.Label(
            p_hdr,
            text="Gold: Pick  |  Cyan: Free",
            font=("Segoe UI", 8),
            fg=TEXT_MUTED,
            bg=CARD,
        ).pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(preview_card, bg=INSET, width=380, height=300, highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _e: self._draw_preview())

        # 4. Hero Panel: Plain-English Move Reasoning Card
        calc_card = tk.Frame(self.root, bg=CARD, padx=10, pady=8, highlightbackground=BORDER, highlightthickness=1)
        calc_card.pack(fill=tk.X, padx=8, pady=(0, 6))

        tk.Label(
            calc_card,
            text="HOW IT CHOSE THIS MOVE",
            font=("Segoe UI", 8, "bold"),
            fg=GOLD,
            bg=CARD,
        ).pack(anchor=tk.W, pady=(0, 4))

        self.lbl_headline = tk.Label(
            calc_card,
            text="Press START (F6) or Scan to inspect board.",
            font=("Segoe UI", 10, "bold"),
            fg=TEXT_PRIMARY,
            bg=CARD,
            anchor=tk.W,
            justify=tk.LEFT,
        )
        self.lbl_headline.pack(fill=tk.X, pady=(0, 4))

        formula_box = tk.Frame(calc_card, bg=INSET, padx=8, pady=6, highlightbackground=BORDER, highlightthickness=1)
        formula_box.pack(fill=tk.X, pady=(0, 6))

        self.lbl_formula_top = tk.Label(
            formula_box,
            text="Score Math:  -",
            font=("Consolas", 8),
            fg=CYAN,
            bg=INSET,
            anchor=tk.W,
            wraplength=375,
            justify=tk.LEFT,
        )
        self.lbl_formula_top.pack(fill=tk.X)

        self.lbl_formula_unlock = tk.Label(
            formula_box,
            text="Unlocks:     -",
            font=("Consolas", 8),
            fg=EMERALD,
            bg=INSET,
            anchor=tk.W,
        )
        self.lbl_formula_unlock.pack(fill=tk.X, pady=(2, 0))

        self.lbl_formula_meta = tk.Label(
            formula_box,
            text="Decision:    Zero-click auto-detect ready",
            font=("Consolas", 8),
            fg=TEXT_MUTED,
            bg=INSET,
            anchor=tk.W,
        )
        self.lbl_formula_meta.pack(fill=tk.X, pady=(2, 0))

        tk.Label(
            calc_card,
            text="TOP 3 RANKED CANDIDATES",
            font=("Segoe UI", 7, "bold"),
            fg=TEXT_MUTED,
            bg=CARD,
        ).pack(anchor=tk.W, pady=(0, 2))

        self.lbl_top3 = tk.Label(
            calc_card,
            text="  (No candidates evaluated yet)",
            font=("Consolas", 8),
            fg=TEXT_PRIMARY,
            bg=INSET,
            anchor=tk.W,
            justify=tk.LEFT,
            padx=8,
            pady=5,
            highlightbackground=BORDER,
            highlightthickness=1,
        )
        self.lbl_top3.pack(fill=tk.X)

        # 5. Live Pipeline Phase & Telemetry Strip
        telemetry = tk.Frame(self.root, bg=INSET, padx=10, pady=6, highlightbackground=BORDER, highlightthickness=1)
        telemetry.pack(fill=tk.X, padx=8, pady=(0, 8))

        self.lbl_phase = tk.Label(
            telemetry,
            text="IDLE",
            font=("Consolas", 8, "bold"),
            fg=BLUE,
            bg=CARD,
            padx=8,
            pady=2,
            highlightbackground=BLUE,
            highlightthickness=1,
        )
        self.lbl_phase.pack(side=tk.LEFT)

        self.lbl_telemetry = tk.Label(
            telemetry,
            text="Clr: 0 | Left: - | Free: - | Pairs: -",
            font=("Consolas", 8),
            fg=TEXT_MUTED,
            bg=INSET,
        )
        self.lbl_telemetry.pack(side=tk.RIGHT)

    def _setup_hotkeys(self) -> None:
        if HAS_KEYBOARD and keyboard is not None:
            try:
                h1 = keyboard.add_hotkey("f6", lambda: self.root.after(0, self.toggle_run))
                h2 = keyboard.add_hotkey("esc", lambda: self.root.after(0, self.action_stop))
                self._hotkey_handles.extend([h1, h2])
                self.log("Global hotkeys registered: [F6] Start/Pause | [Esc] Stop")
            except Exception as exc:
                self.log(f"Global hotkeys unavailable ({exc}). Using window bindings.")
        else:
            self.log("Optional package 'keyboard' missing; using window bindings.")
        self.root.bind("<F6>", lambda _e: self.toggle_run())
        self.root.bind("<Escape>", lambda _e: self.action_stop())

    def _on_close(self) -> None:
        self.controller.stop()
        if HAS_KEYBOARD and keyboard is not None:
            for handle in self._hotkey_handles:
                try:
                    keyboard.remove_hotkey(handle)
                except Exception:
                    pass
            self._hotkey_handles.clear()
        if self._settings_window is not None and self._settings_window.winfo_exists():
            self._settings_window.destroy()
        self.root.destroy()

    def _on_topmost_toggle(self) -> None:
        self.always_on_top = bool(self._var_topmost.get())
        self.root.attributes("-topmost", self.always_on_top)
        if self._settings_window is not None and self._settings_window.winfo_exists():
            self._settings_window.attributes("-topmost", self.always_on_top)
        self.settings["always_on_top"] = self.always_on_top
        save_settings(self.settings)

    def toggle_settings_drawer(self) -> None:
        if self._settings_window is not None and self._settings_window.winfo_exists():
            self._settings_window.destroy()
            self._settings_window = None
            self._txt_log = None
            self._lbl_roi_drawer = None
            return

        win = tk.Toplevel(self.root)
        win.title("Settings & Activity Log")
        win.geometry("410x540")
        win.minsize(360, 440)
        win.configure(bg=BG)
        win.attributes("-topmost", self.always_on_top)
        win.protocol("WM_DELETE_WINDOW", self.toggle_settings_drawer)
        self._settings_window = win

        # Calibration section
        calib = tk.Frame(win, bg=CARD, padx=10, pady=10, highlightbackground=BORDER, highlightthickness=1)
        calib.pack(fill=tk.X, padx=10, pady=(10, 6))
        tk.Label(calib, text="BOARD CALIBRATION (ZERO-CLICK DEFAULT)", font=("Segoe UI", 8, "bold"), fg=CYAN, bg=CARD).pack(anchor=tk.W)
        self._lbl_roi_drawer = tk.Label(calib, text="", font=("Consolas", 8), fg=TEXT_MUTED, bg=CARD)
        self._lbl_roi_drawer.pack(anchor=tk.W, pady=(4, 6))
        self._update_roi_label()

        btns = tk.Frame(calib, bg=CARD)
        btns.pack(fill=tk.X)
        tk.Button(
            btns, text="Auto-Detect", font=("Segoe UI", 9, "bold"),
            bg=INSET, fg=EMERALD, relief=tk.FLAT, pady=4, cursor="hand2",
            highlightbackground=BORDER, highlightthickness=1, command=self.action_scan,
        ).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 4))
        tk.Button(
            btns, text="2-Point Fallback", font=("Segoe UI", 9, "bold"),
            bg=INSET, fg=TEXT_PRIMARY, relief=tk.FLAT, pady=4, cursor="hand2",
            highlightbackground=BORDER, highlightthickness=1, command=self.action_manual_calibrate,
        ).pack(side=tk.RIGHT, expand=True, fill=tk.X, padx=(4, 0))

        # Timing & safety controls
        timing = tk.Frame(win, bg=CARD, padx=10, pady=10, highlightbackground=BORDER, highlightthickness=1)
        timing.pack(fill=tk.X, padx=10, pady=(0, 6))
        tk.Label(timing, text="TIMING & DISPATCH", font=("Segoe UI", 8, "bold"), fg=AMBER, bg=CARD).pack(anchor=tk.W, pady=(0, 4))

        tk.Label(timing, text="Speed Preset:", font=("Segoe UI", 8), fg=TEXT_MUTED, bg=CARD).pack(anchor=tk.W)
        self._cmb_speed = ttk.Combobox(timing, values=list(SPEED_PRESETS.keys()), state="readonly")
        self._cmb_speed.set(self.controller.speed_preset)
        self._cmb_speed.bind("<<ComboboxSelected>>", self._on_speed_change)
        self._cmb_speed.pack(fill=tk.X, pady=(2, 6))

        for label, var in (
            ("Frame-stability settle guard", self._var_stabilize),
            ("Auto-dismiss start modal", self._var_auto_start),
            ("Auto-restart when board cleared", self._var_auto_restart),
            ("Human mouse-takeover yield (>40 px)", self._var_human_yield),
        ):
            ttk.Checkbutton(
                timing,
                text=label,
                variable=var,
                command=self._sync_toggle_settings,
                style="Dark.TCheckbutton",
            ).pack(anchor=tk.W, pady=1)

        if not is_current_process_elevated():
            tk.Button(
                timing, text="Relaunch Elevated (if target is Administrator)",
                font=("Segoe UI", 8), bg=INSET, fg=TEXT_MUTED, relief=tk.FLAT, pady=3,
                highlightbackground=BORDER, highlightthickness=1, command=self._on_relaunch_admin,
            ).pack(fill=tk.X, pady=(6, 0))

        # Activity Log
        log_card = tk.Frame(win, bg=CARD, padx=10, pady=8, highlightbackground=BORDER, highlightthickness=1)
        log_card.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))
        tk.Label(log_card, text="ACTIVITY LOG", font=("Segoe UI", 8, "bold"), fg=TEXT_MUTED, bg=CARD).pack(anchor=tk.W, pady=(0, 4))

        log_frame = tk.Frame(log_card, bg=INSET)
        log_frame.pack(fill=tk.BOTH, expand=True)
        scroll = tk.Scrollbar(log_frame)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        txt = tk.Text(
            log_frame,
            font=("Consolas", 8),
            bg=INSET,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            wrap=tk.WORD,
            relief=tk.FLAT,
            yscrollcommand=scroll.set,
        )
        txt.pack(fill=tk.BOTH, expand=True)
        scroll.config(command=txt.yview)
        self._txt_log = txt
        for entry in self._log_buffer:
            txt.insert(tk.END, entry)
        txt.see(tk.END)

    def _on_speed_change(self, _event=None) -> None:
        if self._cmb_speed is None:
            return
        preset = self._cmb_speed.get()
        if preset in SPEED_PRESETS:
            self.controller.speed_preset = preset
            self.settings["speed_preset"] = preset
            save_settings(self.settings)
            self.log(f"Speed preset updated: {preset}")

    def _sync_toggle_settings(self) -> None:
        self.controller.auto_stabilize = bool(self._var_stabilize.get())
        self.controller.auto_start_modal = bool(self._var_auto_start.get())
        self.controller.auto_restart_on_clear = bool(self._var_auto_restart.get())
        self.controller.human_yield_enabled = bool(self._var_human_yield.get())
        self.settings.update(
            {
                "auto_stabilize": self.controller.auto_stabilize,
                "auto_start_modal": self.controller.auto_start_modal,
                "auto_restart_on_clear": self.controller.auto_restart_on_clear,
                "human_yield_enabled": self.controller.human_yield_enabled,
            }
        )
        save_settings(self.settings)

    def _on_relaunch_admin(self) -> None:
        entry = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "main.py"))
        if relaunch_as_admin(entry):
            self._on_close()
        else:
            messagebox.showerror("Elevation Failed", "Could not relaunch elevated.")

    def _update_roi_label(self) -> None:
        if self._lbl_roi_drawer is None or not self._lbl_roi_drawer.winfo_exists():
            return
        if self.controller.geom is not None:
            self._lbl_roi_drawer.config(
                text=f"panel_rect: {self.controller.geom.panel_rect}", fg=EMERALD
            )
        else:
            self._lbl_roi_drawer.config(
                text="Auto-detects on START (F6) or Scan", fg=TEXT_MUTED
            )

    def log(self, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {message}\n"

        def _append() -> None:
            self._log_buffer.append(line)
            if self._txt_log is not None and self._txt_log.winfo_exists():
                self._txt_log.insert(tk.END, line)
                self._txt_log.see(tk.END)

        self.root.after(0, _append)

    def _on_status_update(self, status: str) -> None:
        self.root.after(0, lambda: self._apply_status_ui(status))

    def _apply_status_ui(self, status: str) -> None:
        if status == "RUNNING":
            self.status_badge.config(text="RUNNING", fg=EMERALD, highlightbackground=EMERALD)
            self.btn_start.config(text="PAUSE (F6)", bg=AMBER, activebackground="#D98F14")
        elif status == "PAUSED":
            self.status_badge.config(text="PAUSED", fg=AMBER, highlightbackground=AMBER)
            self.btn_start.config(text="RESUME (F6)", bg=EMERALD, activebackground="#36996B")
        else:
            self.status_badge.config(text="STOPPED", fg=CRIMSON, highlightbackground=CRIMSON)
            self.btn_start.config(text="START (F6)", bg=EMERALD, activebackground="#36996B")

    def _on_phase_update(self, phase: str) -> None:
        self.root.after(0, lambda: self._apply_phase_ui(phase))

    def _apply_phase_ui(self, phase: str) -> None:
        colors = {
            "IDLE": BLUE,
            "SETTLING": CYAN,
            "READING": BLUE,
            "EVALUATING": GOLD,
            "DISPATCHING": EMERALD,
            "WAITING": AMBER,
            "PAUSED": AMBER,
            "STOPPED": CRIMSON,
        }
        col = colors.get(phase, BLUE)
        self.lbl_phase.config(text=phase, fg=col, highlightbackground=col)

    def _on_decision_update(self, payload: dict[str, Any]) -> None:
        self.root.after(0, lambda: self._apply_decision_ui(payload))

    def _apply_decision_ui(self, payload: dict[str, Any]) -> None:
        self.last_payload = payload
        occupied = payload.get("occupied", set())
        free_tiles = payload.get("free_tiles", [])
        pairs_count = int(payload.get("pairs_count", 0))
        pairs_cleared = int(payload.get("pairs_cleared", self.controller.pairs_cleared))
        best = payload.get("best_move")
        top_cands = payload.get("top_candidates") or []
        read_ms = float(payload.get("read_ms", 0.0))
        solve_ms = float(payload.get("solve_ms", 0.0))
        method = str(payload.get("detect_method", "auto"))

        self.lbl_telemetry.config(
            text=f"Clr: {pairs_cleared} | Left: {len(occupied)} | Free: {len(free_tiles)} | Pairs: {pairs_count}"
        )

        if best:
            s1, s2 = best["s1"], best["s2"]
            bd = best["score_breakdown"]
            self.lbl_headline.config(
                text=f"Clear {_fmt_slot(s1)}  <->  {_fmt_slot(s2)}   [{best['score']:.1f} pts]",
                fg=TEXT_PRIMARY,
            )
            self.lbl_formula_top.config(text=f"Score Math:  {bd['formula_summary']}")
            self.lbl_formula_unlock.config(
                text=(
                    f"Unlocks:     {bd['newly_uncovered']} uncovered | "
                    f"{bd['newly_freed']} freed | quad={bd['cluster_size']}"
                )
            )
            self.lbl_formula_meta.config(
                text=f"Decision:    {method} | CV {read_ms:.1f}ms | Solve {solve_ms:.1f}ms"
            )
            lines = []
            for rank, cand in enumerate(top_cands[:3], start=1):
                tag = "*" if rank == 1 else " "
                lines.append(
                    f"{tag}#{rank}  {_fmt_slot(cand['s1'])}<->{_fmt_slot(cand['s2'])}  "
                    f"m={cand['match_score']:.2f}  {cand['score']:5.1f} pts"
                )
            self.lbl_top3.config(text="\n".join(lines), fg=TEXT_PRIMARY)
        else:
            self.lbl_headline.config(text="No valid pairs on current frame.", fg=AMBER)
            self.lbl_formula_top.config(text="Score Math:  -")
            self.lbl_formula_unlock.config(text="Unlocks:     -")
            self.lbl_formula_meta.config(
                text=f"Decision:    {method} | CV {read_ms:.1f}ms | Solve {solve_ms:.1f}ms"
            )
            self.lbl_top3.config(text="  Waiting for active board...", fg=TEXT_MUTED)

        self._update_roi_label()
        self._draw_preview()

    def action_scan(self) -> None:
        res = self.controller.scan_once()
        self.log(str(res.get("message", "Scan complete.")))

    def action_single_step(self) -> None:
        _, msg = self.controller.execute_single_step()
        self.log(msg)

    def toggle_run(self) -> None:
        if not self.controller.is_running:
            self.controller.start()
        else:
            self.controller.pause()

    def action_stop(self) -> None:
        if self.controller.is_running:
            self.controller.stop()
            self.log("Stop signal dispatched.")

    def action_manual_calibrate(self) -> None:
        """Optional 2-point fallback overlay for top-left (0,2,0) and bottom-right (0,24,14)."""
        overlay = tk.Toplevel(self.root)
        overlay.attributes("-fullscreen", True)
        overlay.attributes("-alpha", 0.35)
        overlay.attributes("-topmost", True)
        overlay.lift()
        overlay.focus_force()
        overlay.config(cursor="crosshair", bg="#000000")

        info = tk.Label(
            overlay,
            text="FALLBACK 1/2: Click center of top-left Layer-0 tile (0, 2, 0)\n(ESC to cancel)",
            font=("Segoe UI", 13, "bold"),
            fg=GOLD,
            bg=CARD,
            padx=22,
            pady=12,
        )
        info.pack(pady=48)
        clicks: list[tuple[int, int]] = []

        def on_click(event) -> None:
            clicks.append((event.x_root, event.y_root))
            if len(clicks) == 1:
                info.config(
                    text="FALLBACK 2/2: Click center of bottom-right Layer-0 tile (0, 24, 14)",
                    fg=EMERALD,
                )
            elif len(clicks) == 2:
                overlay.destroy()
                try:
                    geom = compute_geometry_from_corners(clicks[0], clicks[1])
                except ValueError as exc:
                    self.log(f"Manual calibration aborted: {exc}")
                    messagebox.showwarning("Calibration Invalid", str(exc))
                    return
                self.controller.geom = geom
                self.settings["panel_rect"] = list(geom.panel_rect)
                save_settings(self.settings)
                self._update_roi_label()
                self.log(f"Saved manual fallback panel_rect={geom.panel_rect}")

        overlay.bind("<Button-1>", on_click)
        overlay.bind("<Escape>", lambda _e: overlay.destroy())

    def _draw_preview(self) -> None:
        self.canvas.delete("all")
        w = self.canvas.winfo_width()
        h = self.canvas.winfo_height()
        if w < 60 or h < 60:
            return

        payload = self.last_payload
        if payload is None:
            self.canvas.create_text(
                w // 2,
                h // 2,
                text="Press Scan or START (F6)\nfor live 5-layer CV preview",
                fill=TEXT_MUTED,
                font=("Segoe UI", 10),
                justify=tk.CENTER,
            )
            return

        occupied: set[Slot] = payload.get("occupied", set())
        free_set = set(payload.get("free_tiles", []))
        labels: dict[Slot, str] = payload.get("symbol_labels", {})
        best = payload.get("best_move")
        best_slots = {best["s1"], best["s2"]} if best else set()

        # Fit 15x8 tile span comfortably inside canvas
        pad = 22.0
        tw = min((w - 2 * pad) / 15.6, (h - 2 * pad) / 8.6 * (28.0 / 34.2857))
        th = tw * (34.2857 / 28.0)
        ldx = RATIO_LDX * tw
        ldy = RATIO_LDY * th
        ox = (w - 15.0 * tw) * 0.5
        oy = (h - 8.0 * th) * 0.5 + 8.0

        def rect_for(s: Slot) -> tuple[float, float, float, float]:
            z, gx, gy = s
            x0 = ox + (gx * 0.5) * tw + z * ldx
            y0 = oy + (gy * 0.5) * th + z * ldy
            return x0, y0, x0 + tw, y0 + th

        uncovered = set(get_uncovered_tiles(occupied))
        # Draw bottom-to-top for accurate 3D stacking
        for s in sorted((sl for sl in TURTLE_SLOTS if sl in occupied), key=lambda sl: (sl[0], sl[2], sl[1])):
            x0, y0, x1, y1 = rect_for(s)
            if s in best_slots:
                fill = "#4A3E10"
                outline = GOLD
                width = 3
            elif s in free_set:
                fill = "#123442"
                outline = CYAN
                width = 2
            elif s in uncovered:
                fill = LAYER_FILLS.get(s[0], SLATE_TILE)
                outline = "#5A6577"
                width = 1
            else:
                fill = "#20242C"
                outline = "#2C323E"
                width = 1
            self.canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline=outline, width=width)
            if s in free_set:
                lbl = labels.get(s, "?")
                self.canvas.create_text(
                    0.5 * (x0 + x1),
                    0.5 * (y0 + y1),
                    text=lbl,
                    fill=GOLD if s in best_slots else TEXT_PRIMARY,
                    font=("Consolas", max(7, int(tw * 0.42)), "bold"),
                )

        if best:
            r1 = rect_for(best["s1"])
            r2 = rect_for(best["s2"])
            self.canvas.create_line(
                0.5 * (r1[0] + r1[2]),
                0.5 * (r1[1] + r1[3]),
                0.5 * (r2[0] + r2[2]),
                0.5 * (r2[1] + r2[3]),
                fill=GOLD,
                width=2,
                dash=(5, 3),
            )


def launch_gui() -> None:
    enable_dpi_awareness()
    root = tk.Tk()
    MahjongLiveHUD(root)
    root.mainloop()
