"""Exact 5-layer Turtle layout topology, occlusion rules, and coordinate geometry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from .config import RATIO_LDX, RATIO_LDY, RATIO_OX, RATIO_OY, RATIO_TH, RATIO_TW

Slot = tuple[int, int, int]  # (layer z, half-grid gx, half-grid gy)


def _build_turtle_slots() -> tuple[Slot, ...]:
    slots: list[Slot] = []
    # Layer 0 (87 tiles)
    for gx in range(2, 25, 2):
        slots.append((0, gx, 0))
    for gx in range(6, 21, 2):
        slots.append((0, gx, 2))
    for gx in range(4, 23, 2):
        slots.append((0, gx, 4))
    for gx in range(2, 25, 2):
        slots.append((0, gx, 6))
    for gx in range(2, 25, 2):
        slots.append((0, gx, 8))
    for gx in range(4, 23, 2):
        slots.append((0, gx, 10))
    for gx in range(6, 21, 2):
        slots.append((0, gx, 12))
    for gx in range(2, 25, 2):
        slots.append((0, gx, 14))
    slots.extend([(0, 0, 7), (0, 26, 7), (0, 28, 7)])

    # Layer 1 (36 tiles: 6x6)
    for gy in range(2, 13, 2):
        for gx in range(8, 19, 2):
            slots.append((1, gx, gy))

    # Layer 2 (16 tiles: 4x4)
    for gy in range(4, 11, 2):
        for gx in range(10, 17, 2):
            slots.append((2, gx, gy))

    # Layer 3 (4 tiles: 2x2)
    for gy in range(6, 9, 2):
        for gx in range(12, 15, 2):
            slots.append((3, gx, gy))

    # Layer 4 (1 tile: crown)
    slots.append((4, 13, 7))
    return tuple(slots)


TURTLE_SLOTS: tuple[Slot, ...] = _build_turtle_slots()
TURTLE_SLOT_SET: frozenset[Slot] = frozenset(TURTLE_SLOTS)
CROWN_SLOT: Slot = (4, 13, 7)
WING_SLOTS: frozenset[Slot] = frozenset({(0, 0, 7), (0, 26, 7), (0, 28, 7)})

# Precomputed O(1) adjacency maps
ABOVE_MAP: dict[Slot, tuple[Slot, ...]] = {}
BELOW_MAP: dict[Slot, tuple[Slot, ...]] = {}
LEFT_MAP: dict[Slot, tuple[Slot, ...]] = {}
RIGHT_MAP: dict[Slot, tuple[Slot, ...]] = {}

for _s in TURTLE_SLOTS:
    _z, _gx, _gy = _s
    ABOVE_MAP[_s] = tuple(
        s2 for s2 in TURTLE_SLOTS
        if s2[0] > _z and abs(s2[1] - _gx) < 2 and abs(s2[2] - _gy) < 2
    )
    BELOW_MAP[_s] = tuple(
        s2 for s2 in TURTLE_SLOTS
        if s2[0] < _z and abs(s2[1] - _gx) < 2 and abs(s2[2] - _gy) < 2
    )
    LEFT_MAP[_s] = tuple(
        s2 for s2 in TURTLE_SLOTS
        if s2[0] == _z and s2[1] == _gx - 2 and abs(s2[2] - _gy) < 2
    )
    RIGHT_MAP[_s] = tuple(
        s2 for s2 in TURTLE_SLOTS
        if s2[0] == _z and s2[1] == _gx + 2 and abs(s2[2] - _gy) < 2
    )


def is_covered(slot: Slot, occupied: set[Slot] | frozenset[Slot]) -> bool:
    """Return True if any occupied tile sits directly above `slot`."""
    return any(s2 in occupied for s2 in ABOVE_MAP[slot])


def is_free(slot: Slot, occupied: set[Slot] | frozenset[Slot]) -> bool:
    """Return True if `slot` is occupied, uncovered, and open on left or right."""
    if slot not in occupied or is_covered(slot, occupied):
        return False
    blocked_left = any(s2 in occupied for s2 in LEFT_MAP[slot])
    blocked_right = any(s2 in occupied for s2 in RIGHT_MAP[slot])
    return not (blocked_left and blocked_right)


def get_uncovered_tiles(occupied: Iterable[Slot]) -> list[Slot]:
    """Return all occupied tiles with no tile directly above them."""
    occ = occupied if isinstance(occupied, (set, frozenset)) else set(occupied)
    return [s for s in TURTLE_SLOTS if s in occ and not is_covered(s, occ)]


def get_free_tiles(occupied: Iterable[Slot]) -> list[Slot]:
    """Return all selectable (uncovered and horizontally open) occupied tiles."""
    occ = occupied if isinstance(occupied, (set, frozenset)) else set(occupied)
    return [s for s in TURTLE_SLOTS if is_free(s, occ)]


@dataclass(frozen=True)
class BoardGeometry:
    """Image-space and screen-space coordinate mapping for the 5-layer panel."""

    screen_origin_x: int
    screen_origin_y: int
    panel_rect: tuple[int, int, int, int]  # (x0, y0, x1, y1) in image coords
    ox: float
    oy: float
    tw: float
    th: float
    ldx: float
    ldy: float

    @classmethod
    def from_panel_rect(
        cls,
        panel_rect: tuple[int, int, int, int],
        screen_origin: tuple[int, int] = (0, 0),
    ) -> "BoardGeometry":
        x0, y0, x1, y1 = panel_rect
        pw = float(x1 - x0)
        ph = float(y1 - y0)
        tw = RATIO_TW * pw
        th = RATIO_TH * ph
        return cls(
            screen_origin_x=int(screen_origin[0]),
            screen_origin_y=int(screen_origin[1]),
            panel_rect=(int(x0), int(y0), int(x1), int(y1)),
            ox=x0 + RATIO_OX * pw,
            oy=y0 + RATIO_OY * ph,
            tw=tw,
            th=th,
            ldx=RATIO_LDX * tw,
            ldy=RATIO_LDY * th,
        )

    def with_grid(self, ox: float, oy: float, tw: float, th: float) -> "BoardGeometry":
        return BoardGeometry(
            screen_origin_x=self.screen_origin_x,
            screen_origin_y=self.screen_origin_y,
            panel_rect=self.panel_rect,
            ox=ox,
            oy=oy,
            tw=tw,
            th=th,
            ldx=RATIO_LDX * tw,
            ldy=RATIO_LDY * th,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "screen_origin_x": self.screen_origin_x,
            "screen_origin_y": self.screen_origin_y,
            "panel_rect": list(self.panel_rect),
            "ox": round(self.ox, 3),
            "oy": round(self.oy, 3),
            "tw": round(self.tw, 3),
            "th": round(self.th, 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BoardGeometry":
        pr = tuple(int(v) for v in data["panel_rect"])
        origin = (int(data.get("screen_origin_x", 0)), int(data.get("screen_origin_y", 0)))
        geom = cls.from_panel_rect(pr, screen_origin=origin)
        if all(k in data for k in ("ox", "oy", "tw", "th")):
            return geom.with_grid(
                ox=float(data["ox"]),
                oy=float(data["oy"]),
                tw=float(data["tw"]),
                th=float(data["th"]),
            )
        return geom

    def tile_rect_img(self, slot: Slot) -> tuple[float, float, float, float]:
        z, gx, gy = slot
        x0 = self.ox + (gx / 2.0) * self.tw + z * self.ldx
        y0 = self.oy + (gy / 2.0) * self.th + z * self.ldy
        return (x0, y0, x0 + self.tw, y0 + self.th)

    def tile_center_img(self, slot: Slot) -> tuple[float, float]:
        x0, y0, x1, y1 = self.tile_rect_img(slot)
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def tile_click_img(
        self, slot: Slot, occupied: set[Slot] | frozenset[Slot] | None = None
    ) -> tuple[float, float]:
        """Compute safe click point inside the unoccluded face core of `slot`."""
        x0, y0, x1, y1 = self.tile_rect_img(slot)
        left = x0 + 0.18 * self.tw
        right = x1 - 0.18 * self.tw
        top = y0 + 0.18 * self.th
        bottom = y1 - 0.18 * self.th

        if occupied:
            z = slot[0]
            for s2 in occupied:
                if s2[0] <= z:
                    continue
                ax0, ay0, ax1, ay1 = self.tile_rect_img(s2)
                # Higher tile face plus its 3D bevel overhang
                bx0 = ax0 - 0.08 * self.tw
                by0 = ay0 - 0.08 * self.th
                bx1 = ax1 + 0.25 * self.tw
                by1 = ay1 + 0.28 * self.th
                if bx1 <= left or bx0 >= right or by1 <= top or by0 >= bottom:
                    continue
                if bx0 <= left < bx1 and (right - bx1) >= 0.22 * self.tw:
                    left = bx1
                if bx0 < right <= bx1 and (bx0 - left) >= 0.22 * self.tw:
                    right = bx0
                if by0 <= top < by1 and (bottom - by1) >= 0.22 * self.th:
                    top = by1
                if by0 < bottom <= by1 and (by0 - top) >= 0.22 * self.th:
                    bottom = by0

        return (0.5 * (left + right), 0.5 * (top + bottom))

    def to_screen(self, img_x: float, img_y: float) -> tuple[int, int]:
        return (
            int(round(self.screen_origin_x + img_x)),
            int(round(self.screen_origin_y + img_y)),
        )

    def tile_click_screen(
        self, slot: Slot, occupied: set[Slot] | frozenset[Slot] | None = None
    ) -> tuple[int, int]:
        ix, iy = self.tile_click_img(slot, occupied)
        return self.to_screen(ix, iy)

    def start_button_img(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.panel_rect
        return (x0 + 0.500 * (x1 - x0), y0 + 0.755 * (y1 - y0))

    def start_button_screen(self) -> tuple[int, int]:
        return self.to_screen(*self.start_button_img())

    def restart_button_img(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.panel_rect
        return (x0 + 0.495 * (x1 - x0), y0 + 0.880 * (y1 - y0))

    def restart_button_screen(self) -> tuple[int, int]:
        return self.to_screen(*self.restart_button_img())

    def neutral_point_img(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.panel_rect
        return (x0 + 0.065 * (x1 - x0), y0 + 0.140 * (y1 - y0))

    def neutral_point_screen(self) -> tuple[int, int]:
        return self.to_screen(*self.neutral_point_img())
