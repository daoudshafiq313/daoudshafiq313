"""
strategy.py — Sampling strategy and budget management for Astar Island / NM i AI.

Budget: 50 queries per round, shared across all 5 seeds.

Allocation plan (40×40 map):
    Phase 1: Full map coverage seed 0  →  9 queries  (3×3 grid of 15×15 tiles)
    Phase 2: Full map coverage seed 1  →  9 queries  (cross-seed validation)
    Phase 3: Settlement focus seed 2   →  3 queries
    Phase 4: Settlement focus seed 3   →  3 queries
    Phase 5: Settlement focus seed 4   →  3 queries
    Phase 6: High-uncertainty zones    → 10 queries  (repeat dynamic cells)
    Reserve                            →  3 queries
    ─────────────────────────────────────────────────
    Total planned                      → 40 queries
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


@dataclass
class BudgetTracker:
    queries_max: int = 50
    queries_used: int = 0

    def update(self, simulate_result: dict) -> None:
        self.queries_used = simulate_result.get("queries_used", self.queries_used + 1)

    @property
    def remaining(self) -> int:
        return self.queries_max - self.queries_used

    def can_query(self, n: int = 1) -> bool:
        return self.remaining >= n


# ── Tile generators ──────────────────────────────────────────────────────────


def full_coverage_tiles(
    map_w: int,
    map_h: int,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Return (vx, vy) pairs that tile the full map with overlapping viewports.
    For 40×40 / 15×15: returns 9 tiles in reading order (left→right, top→down).
    """
    xs = list(range(0, map_w, vp_w))
    ys = list(range(0, map_h, vp_h))
    return [(x, y) for y in ys for x in xs]


def settlement_tiles(
    settlements: list,
    map_w: int,
    map_h: int,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Return viewports centred on each alive settlement (clamped to map bounds).
    Deduplicates identical (vx, vy) pairs.
    """
    seen: set[tuple[int, int]] = set()
    tiles: list[tuple[int, int]] = []
    for s in settlements:
        if not s.get("alive", True):
            continue
        vx = max(0, min(map_w - vp_w, s["x"] - vp_w // 2))
        vy = max(0, min(map_h - vp_h, s["y"] - vp_h // 2))
        if (vx, vy) not in seen:
            seen.add((vx, vy))
            tiles.append((vx, vy))
    return tiles


def high_uncertainty_tiles(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
    map_w: int,
    map_h: int,
    n_tiles: int = 10,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Return (vx, vy) tiles ranked by the number of unobserved dynamic-zone cells.

    Cells with zero observations across all seeds are considered uncertain.
    """
    total_obs = obs_counts.sum(axis=(0, 3))  # (H, W) — total obs per cell
    unobserved = (total_obs == 0).astype(np.float32)  # 1 where never seen

    # Score each possible tile by sum of unobserved cells within it
    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, 5):
        for vx in range(0, map_w - vp_w + 1, 5):
            score = unobserved[vy : vy + vp_h, vx : vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])
    return [tile for _, tile in scored[:n_tiles]]


# ── Full sampling plan ───────────────────────────────────────────────────────


@dataclass
class SamplingPlan:
    """
    Ordered list of (seed_index, vx, vy) observations to execute.
    Built once from round detail; consumed by pipeline.py.
    """
    items: list[tuple[int, int, int]] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        round_detail: dict,
        obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
        budget: BudgetTracker,
    ) -> "SamplingPlan":
        W   = round_detail["map_width"]
        H   = round_detail["map_height"]
        N   = round_detail["seeds_count"]
        init = round_detail["initial_states"]

        items: list[tuple[int, int, int]] = []

        # Phase 1–2: full map coverage for seeds 0 and 1
        base_tiles = full_coverage_tiles(W, H)
        for seed_idx in range(min(2, N)):
            for vx, vy in base_tiles:
                if budget.can_query(len(items) + 1):
                    items.append((seed_idx, vx, vy))

        # Phase 3–5: settlement focus for seeds 2–4
        for seed_idx in range(2, min(5, N)):
            settlements = init[seed_idx].get("settlements", [])
            for vx, vy in settlement_tiles(settlements, W, H):
                if budget.can_query(len(items) + 1):
                    items.append((seed_idx, vx, vy))

        # Phase 6: high-uncertainty repeat queries on seed 0
        for vx, vy in high_uncertainty_tiles(obs_counts, W, H, n_tiles=10):
            if budget.can_query(len(items) + 1):
                items.append((0, vx, vy))

        return cls(items=items)
