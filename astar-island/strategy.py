"""
strategy.py — Sampling strategy and budget management for Astar Island / NM i AI.

Budget: 50 queries per round, shared across all 5 seeds.

Improved allocation (40×40 map):
    Phase 1: Full coverage seed 0         →  9 queries  (3×3 grid of 15×15)
    Phase 2: Full coverage seed 1         →  9 queries  (cross-seed validation)
    Phase 3: Dynamic re-observation s0    → 10 queries  (same dynamic zones × 2–3 obs)
    Phase 4: Dynamic re-observation s1    →  5 queries  (variance estimation)
    Phase 5: Settlement focus seeds 2–4   →  9 queries  (3 per seed)
    Reserve                               →  8 queries
    ─────────────────────────────────────────────────────────
    Total planned                         → 42 queries

Key insight: observing the SAME dynamic cell multiple times across stochastic runs
estimates the true probability distribution directly (variance ↓ with more obs).
Cross-seed pooling means every additional observation improves ALL seed predictions.
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field


# ── Budget tracker ────────────────────────────────────────────────────────────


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


# ── Tile generators ───────────────────────────────────────────────────────────


def full_coverage_tiles(
    map_w: int,
    map_h: int,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    (vx, vy) pairs that tile the full map.
    For 40×40 / 15×15: 9 tiles in reading order.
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
    Viewports centred on each alive settlement (clamped, deduplicated).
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


def dynamic_priority_tiles(
    initial_grid: np.ndarray,   # (H, W) int terrain codes
    map_w: int,
    map_h: int,
    n_tiles: int = 10,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Rank tiles by density of initial dynamic terrain (codes 1, 2, 3).
    High-ranked tiles contain the most Settlement/Port/Ruin cells — the cells
    that score the highest in the competition (highest entropy).
    """
    from scipy.ndimage import uniform_filter
    dynamic_mask = np.isin(initial_grid, [1, 2, 3]).astype(np.float32)

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, 5):
        for vx in range(0, map_w - vp_w + 1, 5):
            score = dynamic_mask[vy: vy + vp_h, vx: vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])
    # Deduplicate: keep unique tiles
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []
    for _, tile in scored:
        if tile not in seen:
            seen.add(tile)
            result.append(tile)
        if len(result) >= n_tiles:
            break
    return result


def high_uncertainty_tiles(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
    map_w: int,
    map_h: int,
    n_tiles: int = 10,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Tiles ranked by count of cells with zero total observations (never seen).
    Used for gap-filling after initial coverage passes.
    """
    total_obs   = obs_counts.sum(axis=(0, 3))           # (H, W)
    unobserved  = (total_obs == 0).astype(np.float32)   # 1 = never seen

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, 5):
        for vx in range(0, map_w - vp_w + 1, 5):
            score = unobserved[vy: vy + vp_h, vx: vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])
    return [tile for _, tile in scored[:n_tiles]]


def variance_tiles(
    obs_counts: np.ndarray,     # (N_SEEDS, H, W, N_CLASS)
    initial_grid: np.ndarray,   # (H, W) for this seed
    map_w: int,
    map_h: int,
    n_tiles: int = 5,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """
    Prioritise re-observing cells that are dynamic AND have been seen at least once —
    additional observations on these cells directly reduce prediction variance
    (empirical average converges to true probability).
    """
    dynamic_mask   = np.isin(initial_grid, [1, 2, 3]).astype(np.float32)
    total_obs      = obs_counts.sum(axis=(0, 3))                # (H, W)
    already_seen   = (total_obs > 0).astype(np.float32)
    # Score: dynamic cells that have been seen (useful to observe again)
    variance_score = dynamic_mask * already_seen

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, 5):
        for vx in range(0, map_w - vp_w + 1, 5):
            score = variance_score[vy: vy + vp_h, vx: vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []
    for _, tile in scored:
        if tile not in seen:
            seen.add(tile)
            result.append(tile)
        if len(result) >= n_tiles:
            break
    return result


# ── Full sampling plan ────────────────────────────────────────────────────────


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
        W    = round_detail["map_width"]
        H    = round_detail["map_height"]
        N    = round_detail["seeds_count"]
        init = round_detail["initial_states"]

        initial_grids = [np.array(s["grid"], dtype=np.int32) for s in init]
        items: list[tuple[int, int, int]] = []

        def _add(seed_idx: int, tiles: list[tuple[int, int]]) -> None:
            for vx, vy in tiles:
                if len(items) < budget.remaining:
                    items.append((seed_idx, vx, vy))

        # Phase 1: Full map coverage — seed 0 (9 queries for 40×40)
        _add(0, full_coverage_tiles(W, H))

        # Phase 2: Full map coverage — seed 1 (cross-seed validation, 9 queries)
        if N > 1:
            _add(1, full_coverage_tiles(W, H))

        # Phase 3: Dynamic zone re-observation on seed 0 (~10 queries)
        # Observing same dynamic cell multiple times estimates true prob distribution
        _add(0, dynamic_priority_tiles(initial_grids[0], W, H, n_tiles=10))

        # Phase 4: Dynamic zone re-observation on seed 1 (~5 queries)
        if N > 1:
            _add(1, dynamic_priority_tiles(initial_grids[1], W, H, n_tiles=5))

        # Phase 5: Settlement-centred viewports for seeds 2–4 (≤3 each)
        for seed_idx in range(2, min(5, N)):
            settlements = init[seed_idx].get("settlements", [])
            s_tiles = settlement_tiles(settlements, W, H)[:3]
            _add(seed_idx, s_tiles)

        # Phase 6: Gap-fill with remaining budget (unobserved cells)
        if budget.remaining - len(items) > 0:
            _add(0, high_uncertainty_tiles(obs_counts, W, H, n_tiles=8))

        return cls(items=items)
