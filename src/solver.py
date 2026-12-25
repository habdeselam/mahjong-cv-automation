"""Pure-Python heuristic lookahead solver with explicit score_breakdown reporting."""

from __future__ import annotations

from typing import Any

from .board_layout import (
    BELOW_MAP,
    CROWN_SLOT,
    LEFT_MAP,
    RIGHT_MAP,
    WING_SLOTS,
    Slot,
    is_covered,
    is_free,
)
from .config import SOLVER_WEIGHTS

MatchPair = tuple[Slot, Slot, float, float, float]  # (s1, s2, score, ncc, mean_delta_e)


def _inward_chain_length(slot: Slot, occupied: set[Slot]) -> int:
    """Count contiguous horizontal neighbor chain attached inward from `slot`."""
    total = 0
    for neighbor_map in (LEFT_MAP, RIGHT_MAP):
        cur = slot
        steps = 0
        while True:
            nxt = next((cand for cand in neighbor_map[cur] if cand in occupied), None)
            if nxt is None or steps > 16:
                break
            steps += 1
            cur = nxt
        total += steps
    return total


def assign_symbol_clusters(
    free_tiles: list[Slot],
    matching_pairs: list[MatchPair],
) -> tuple[dict[Slot, str], dict[Slot, int]]:
    """Assign readable cluster letters (A..Z) via Union-Find over matched free pairs."""
    if not free_tiles:
        return {}, {}

    idx_of = {s: i for i, s in enumerate(free_tiles)}
    parent = list(range(len(free_tiles)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for s1, s2, _, _, _ in matching_pairs:
        if s1 in idx_of and s2 in idx_of:
            r1, r2 = find(idx_of[s1]), find(idx_of[s2])
            if r1 != r2:
                parent[r1] = r2

    groups: dict[int, list[Slot]] = {}
    for i, s in enumerate(free_tiles):
        groups.setdefault(find(i), []).append(s)

    # Sort multi-tile clusters deterministically by size desc then top-most slot
    matched_groups = sorted(
        (g for g in groups.values() if len(g) >= 2),
        key=lambda g: (-len(g), min(g)),
    )
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    labels: dict[Slot, str] = {}
    sizes: dict[Slot, int] = {}

    for g_idx, members in enumerate(matched_groups):
        lbl = alphabet[g_idx % len(alphabet)] if g_idx < len(alphabet) else f"G{g_idx + 1}"
        cnt = len(members)
        for s in members:
            labels[s] = lbl
            sizes[s] = cnt

    for members in groups.values():
        if len(members) < 2:
            for s in members:
                labels[s] = "?"
                sizes[s] = 1

    return labels, sizes


def rank_moves(
    occupied: set[Slot],
    free_tiles: list[Slot],
    matching_pairs: list[MatchPair],
    free_clusters: dict[Slot, int] | None = None,
) -> list[dict[str, Any]]:
    """Simulate every matched free pair in memory and return candidates sorted best-first."""
    if not matching_pairs:
        return []

    w = SOLVER_WEIGHTS
    free_set = set(free_tiles)
    ranked: list[dict[str, Any]] = []

    for s1, s2, match_score, ncc, mean_de in matching_pairs:
        occ_after = occupied - {s1, s2}

        # 1. Peak & high-layer priority
        peak_bonus = 0.0
        for s in (s1, s2):
            if s == CROWN_SLOT:
                peak_bonus += w["crown_peak"]
            elif s[0] == 3:
                peak_bonus += w["layer3_peak"]

        # 2. Horizontal wing blockers
        wing_bonus = sum(w["wing_blocker"] for s in (s1, s2) if s in WING_SLOTS)

        # 3. General elevation height
        layer_score = (s1[0] + s2[0]) * w["layer_height"]

        # 4. Newly uncovered tiles directly beneath removed pair
        below_cands = set(BELOW_MAP[s1]) | set(BELOW_MAP[s2])
        uncovered_slots = [
            b for b in below_cands if b in occ_after and not is_covered(b, occ_after)
        ]
        newly_uncovered = len(uncovered_slots)
        uncover_bonus = newly_uncovered * w["newly_uncovered"]

        # 5. Newly freed selectable tiles
        affected = (
            set(BELOW_MAP[s1])
            | set(BELOW_MAP[s2])
            | set(LEFT_MAP[s1])
            | set(RIGHT_MAP[s1])
            | set(LEFT_MAP[s2])
            | set(RIGHT_MAP[s2])
        )
        freed_slots = [
            t for t in affected if t not in free_set and is_free(t, occ_after)
        ]
        newly_freed = len(freed_slots)
        unlock_bonus = newly_freed * w["newly_freed"]

        # 6. Contiguous row-breaking incentive
        chain_steps = _inward_chain_length(s1, occupied) + _inward_chain_length(s2, occupied)
        chain_bonus = chain_steps * w["inward_chain"]

        # 7. Safe quad bonus (clearing 2 of 4 visible copies leaves 2 safe)
        cluster_size = (
            max(free_clusters.get(s1, 0), free_clusters.get(s2, 0))
            if free_clusters is not None
            else 0
        )
        quad_bonus = w["safe_quad"] if cluster_size >= 4 else 0.0

        # 8. Dead-end avoidance penalty
        remaining_disjoint = sum(
            1
            for o1, o2, _, _, _ in matching_pairs
            if o1 != s1 and o1 != s2 and o2 != s1 and o2 != s2
        )
        dead_end_penalty = (
            w["dead_end_penalty"]
            if (remaining_disjoint == 0 and len(occ_after) > 0 and newly_freed == 0)
            else 0.0
        )

        # 9. Visual match confidence tie-breaker
        match_bonus = w["match_confidence"] * float(match_score)

        total_score = (
            peak_bonus
            + wing_bonus
            + layer_score
            + uncover_bonus
            + unlock_bonus
            + chain_bonus
            + quad_bonus
            + dead_end_penalty
            + match_bonus
        )

        terms = [
            f"elev {layer_score:.0f}",
        ]
        if peak_bonus > 0:
            terms.append(f"peak +{peak_bonus:.0f}")
        if wing_bonus > 0:
            terms.append(f"wing +{wing_bonus:.0f}")
        if uncover_bonus > 0:
            terms.append(f"uncov +{uncover_bonus:.0f}")
        if unlock_bonus > 0:
            terms.append(f"free +{unlock_bonus:.0f}")
        if chain_bonus > 0:
            terms.append(f"chain +{chain_bonus:.0f}")
        if quad_bonus > 0:
            terms.append(f"quad +{quad_bonus:.0f}")
        if dead_end_penalty < 0:
            terms.append(f"deadend {dead_end_penalty:.0f}")
        terms.append(f"match +{match_bonus:.1f}")

        ranked.append(
            {
                "s1": s1,
                "s2": s2,
                "match_score": float(match_score),
                "ncc": float(ncc),
                "mean_de": float(mean_de),
                "score": float(total_score),
                "score_breakdown": {
                    "peak_bonus": peak_bonus,
                    "wing_bonus": wing_bonus,
                    "layer_score": layer_score,
                    "uncover_bonus": uncover_bonus,
                    "unlock_bonus": unlock_bonus,
                    "chain_bonus": chain_bonus,
                    "quad_bonus": quad_bonus,
                    "dead_end_penalty": dead_end_penalty,
                    "match_bonus": round(match_bonus, 3),
                    "newly_uncovered": newly_uncovered,
                    "newly_freed": newly_freed,
                    "chain_steps": chain_steps,
                    "cluster_size": cluster_size,
                    "remaining_disjoint": remaining_disjoint,
                    "uncovered_slots": sorted(uncovered_slots),
                    "freed_slots": sorted(freed_slots),
                    "formula_summary": " + ".join(terms),
                },
            }
        )

    ranked.sort(key=lambda item: (item["score"], item["match_score"]), reverse=True)
    return ranked


def choose_best_move(
    occupied: set[Slot],
    free_tiles: list[Slot],
    matching_pairs: list[MatchPair],
    free_clusters: dict[Slot, int] | None = None,
) -> dict[str, Any] | None:
    """Return the highest-ranked candidate move dict with score_breakdown, or None."""
    ranked = rank_moves(occupied, free_tiles, matching_pairs, free_clusters=free_clusters)
    return ranked[0] if ranked else None


def board_to_text(
    occupied: set[Slot],
    free_tiles: list[Slot] | None = None,
    symbol_labels: dict[Slot, str] | None = None,
) -> str:
    """Serialize the 5-layer Turtle state matrix into clean ASCII text."""
    free_set = set(free_tiles) if free_tiles is not None else None
    labels = symbol_labels or {}
    lines: list[str] = []

    def _cell_char(slot: Slot) -> str:
        if slot not in occupied:
            return "."
        if free_set is not None and slot in free_set:
            lbl = labels.get(slot, "*")
            return lbl[0] if lbl else "*"
        return "#"

    # Compact top-down summary by layer
    lines.append(f"L4 (1/1 crown):   {_cell_char(CROWN_SLOT)}")

    l3_rows = [[_cell_char((3, gx, gy)) for gx in (12, 14)] for gy in (6, 8)]
    lines.append("L3 (2x2):         " + " / ".join(" ".join(r) for r in l3_rows))

    lines.append("L2 (4x4):")
    for gy in (4, 6, 8, 10):
        lines.append("  " + " ".join(_cell_char((2, gx, gy)) for gx in (10, 12, 14, 16)))

    lines.append("L1 (6x6):")
    for gy in range(2, 13, 2):
        lines.append("  " + " ".join(_cell_char((1, gx, gy)) for gx in range(8, 19, 2)))

    lines.append("L0 (base + wings):")
    l0_grid = {
        0: list(range(2, 25, 2)),
        2: list(range(6, 21, 2)),
        4: list(range(4, 23, 2)),
        6: list(range(2, 25, 2)),
        8: list(range(2, 25, 2)),
        10: list(range(4, 23, 2)),
        12: list(range(6, 21, 2)),
        14: list(range(2, 25, 2)),
    }
    for gy in (0, 2, 4, 6, 8, 10, 12, 14):
        valid_gx = set(l0_grid[gy])
        row_tokens = []
        for gx in range(0, 29, 2):
            if gx in valid_gx:
                row_tokens.append(_cell_char((0, gx, gy)))
            elif gy == 6 and gx in (0, 26, 28):
                # Show wing slots on row 6/7
                row_tokens.append(_cell_char((0, gx, 7)))
            else:
                row_tokens.append(" ")
        lines.append("  " + " ".join(row_tokens).rstrip())
    return "\n".join(lines)
