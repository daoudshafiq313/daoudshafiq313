"""
strategy.py — Sampling strategy and budget management for Astar Island / NM i AI.

v3 strategy — maximise observations on HIGH-ENTROPY cells:

Problem with v2: spending 18/50 queries on full-map coverage including static cells
(Ocean, Mountain, stable Forest) that never change and don't need observations.

Key insight:
  * Static cells (ocean, mountain)   → domain prior is essentially perfect, 0 queries needed
  * Stable cells (forest, plains)    → 1 observation confirms the prior
  * Dynamic cells (settlement/port/ruin + border zones) → NEED many observations to
    estimate the true stochastic distribution P(final | initial, hidden_params)

New allocation (40×40 map, 50 queries):
    Phase 1: One full map sweep on seed 0            →  9 queries  (baseline obs)
    Phase 2: Dynamic-focus sweep, rotating seeds     → 41 queries  (4-6 obs/dyn cell)
    ─────────────────────────────────────────────────────────────────────────────
    Total                                            → 50 queries

Phase 2 rotates across seeds 0-4 so each seed gets ~8 extra queries. Combined with
cross-seed pooling (all seeds share hidden params), each dynamic cell accumulates
~15-20 observations across all seeds → empirical accuracy ≈ ±7%.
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
    Non-overlapping tiles covering the full map.
    For 40×40 / 15×15: 9 tiles (3×3 grid).
    """
    xs = list(range(0, map_w, vp_w))
    ys = list(range(0, map_h, vp_h))
    return [(x, y) for y in ys for x in xs]


def dynamic_focus_tiles(
    initial_grid: np.ndarray,   # (H, W) int terrain codes
    map_w: int,
    map_h: int,
    n_tiles: int = 15,
    vp_w: int = 15,
    vp_h: int = 15,
    step: int = 3,
) -> list[tuple[int, int]]:
    """
    Rank all possible viewport positions by dynamic-cell density.
    Returns top-n tiles, sorted by count of Settlement/Port/Ruin cells (codes 1/2/3).

    step=3 gives fine-grained search over tile positions.
    """
    dynamic_mask = np.isin(initial_grid, [1, 2, 3]).astype(np.float32)

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, step):
        for vx in range(0, map_w - vp_w + 1, step):
            score = dynamic_mask[vy: vy + vp_h, vx: vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])

    # Return unique top-n tiles
    seen: set[tuple[int, int]] = set()
    result: list[tuple[int, int]] = []
    for _, tile in scored:
        if tile not in seen:
            seen.add(tile)
            result.append(tile)
        if len(result) >= n_tiles:
            break
    return result


def settlement_tiles(
    settlements: list,
    map_w: int,
    map_h: int,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """Viewports centred on each alive settlement (clamped, deduplicated)."""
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
    n_tiles: int = 5,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """Tiles ranked by unobserved cell count (gap-filling)."""
    total_obs  = obs_counts.sum(axis=(0, 3))           # (H, W)
    unobserved = (total_obs == 0).astype(np.float32)

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, 5):
        for vx in range(0, map_w - vp_w + 1, 5):
            score = unobserved[vy: vy + vp_h, vx: vx + vp_w].sum()
            scored.append((score, (vx, vy)))

    scored.sort(key=lambda t: -t[0])
    return [tile for _, tile in scored[:n_tiles]]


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
        obs_counts: np.ndarray,   # (N_SEEDS, H, W, N_CLASS)
        budget: BudgetTracker,
    ) -> "SamplingPlan":
        W    = round_detail["map_width"]
        H    = round_detail["map_height"]
        N    = round_detail["seeds_count"]
        init = round_detail["initial_states"]

        initial_grids = [np.array(s["grid"], dtype=np.int32) for s in init]
        items: list[tuple[int, int, int]] = []
        capacity = budget.remaining  # plan up to remaining budget

        def _add(seed_idx: int, tiles: list[tuple[int, int]]) -> None:
            for vx, vy in tiles:
                if len(items) < capacity:
                    items.append((seed_idx, vx, vy))

        # ── Phase 1: Full map baseline on seed 0 (9 queries for 40×40) ──────
        # Gives 1 observation per cell → primes the transition matrix
        _add(0, full_coverage_tiles(W, H))

        # ── Phase 2: Dynamic-focus cycling across all seeds ──────────────────
        # Remaining budget after phase 1: focus every query on dynamic zones.
        # We cycle seeds 0→4 so cross-seed pooling benefits all seeds equally.
        #
        # Compute the top dynamic tiles for each seed's initial grid.
        # (In practice these are nearly identical since terrain grid is shared.)
        remaining_after_phase1 = capacity - len(items)
        if remaining_after_phase1 <= 0:
            return cls(items=items)

        # Use seed 0's initial grid to rank dynamic tiles (shared terrain)
        top_dynamic = dynamic_focus_tiles(
            initial_grids[0], W, H, n_tiles=remaining_after_phase1 * 2
        )

        # Cycle through seeds to distribute observations
        seed_cycle_idx = 0
        for tile in top_dynamic:
            if len(items) >= capacity:
                break
            seed_idx = seed_cycle_idx % N
            items.append((seed_idx, tile[0], tile[1]))
            seed_cycle_idx += 1

        # ── Phase 3: Gap-fill if there's budget left ─────────────────────────
        if len(items) < capacity:
            _add(0, high_uncertainty_tiles(obs_counts, W, H, n_tiles=capacity - len(items)))

        return cls(items=items)
