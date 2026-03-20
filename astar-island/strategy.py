"""
strategy.py — Sampling strategy and budget management for Astar Island / NM i AI.

Budget: 50 queries, recommended to spend 40 and keep 10 in reserve.

Allocation (from CLAUDE.md + confirmed benchmarks):
    Phase 1: Full map coverage seed 0  →  9 queries  (baseline, every cell seen once)
    Phase 2: Full map coverage seed 1  →  9 queries  (cross-seed validation)
    Phase 3: Settlement focus seed 2   →  3 queries
    Phase 4: Settlement focus seed 3   →  3 queries
    Phase 5: Settlement focus seed 4   →  3 queries
    Phase 6: Dynamic re-observation    → 10 queries  (repeat dynamic cells for variance)
    Reserve                            → 10 queries  (kept back, not planned)
    ──────────────────────────────────────────────────────────────
    Total planned                      → 37 queries

Why reserve 10 queries?
    - CLAUDE.md recommends keeping 3+ reserve; we keep 10 to be safe and allow
      manual refinement if the first submission is low.
    - Phase 6 dynamic re-observation gives 2nd+ samples on Settlement/Port/Ruin cells,
      reducing variance in empirical estimates (key for score improvement).

Key insight on dynamic re-observation:
    With prior_strength=10, you need ~10 pooled observations before empirical
    data dominates the Bayesian posterior. Phase 6 targets these cells specifically
    to get 3-5 total observations = meaningful empirical weight (~25-35%).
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


def settlement_tiles(
    settlements: list,
    map_w: int,
    map_h: int,
    vp_w: int = 15,
    vp_h: int = 15,
    max_tiles: int = 3,
) -> list[tuple[int, int]]:
    """
    Viewports centred on alive settlements (clamped, deduplicated).
    Returns at most max_tiles tiles.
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
        if len(tiles) >= max_tiles:
            break
    return tiles


def dynamic_focus_tiles(
    initial_grid: np.ndarray,   # (H, W) int terrain codes
    map_w: int,
    map_h: int,
    n_tiles: int = 10,
    vp_w: int = 15,
    vp_h: int = 15,
    step: int = 5,
) -> list[tuple[int, int]]:
    """
    Rank viewport positions by density of dynamic terrain (codes 1/2/3 — Settlement/Port/Ruin).
    These cells have the highest entropy → highest scoring weight → most valuable to observe.

    step=5 gives a coarse but fast scan over tile positions.
    """
    dynamic_mask = np.isin(initial_grid, [1, 2, 3]).astype(np.float32)

    scored: list[tuple[float, tuple[int, int]]] = []
    for vy in range(0, map_h - vp_h + 1, step):
        for vx in range(0, map_w - vp_w + 1, step):
            score = dynamic_mask[vy: vy + vp_h, vx: vx + vp_w].sum()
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


def high_uncertainty_tiles(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
    map_w: int,
    map_h: int,
    n_tiles: int = 5,
    vp_w: int = 15,
    vp_h: int = 15,
) -> list[tuple[int, int]]:
    """Gap-filling: tiles ranked by count of never-observed cells."""
    total_obs  = obs_counts.sum(axis=(0, 3))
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
    Ordered (seed_index, vx, vy) list to execute, respecting budget cap.
    """
    items: list[tuple[int, int, int]] = field(default_factory=list)

    @classmethod
    def build(
        cls,
        round_detail: dict,
        obs_counts: np.ndarray,   # (N_SEEDS, H, W, N_CLASS)
        budget: BudgetTracker,
        reserve: int = 10,        # keep this many queries back
    ) -> "SamplingPlan":
        W    = round_detail["map_width"]
        H    = round_detail["map_height"]
        N    = round_detail["seeds_count"]
        init = round_detail["initial_states"]

        initial_grids = [np.array(s["grid"], dtype=np.int32) for s in init]
        items: list[tuple[int, int, int]] = []
        capacity = max(0, budget.remaining - reserve)  # respect reserve

        def _add(seed_idx: int, tiles: list[tuple[int, int]]) -> bool:
            """Append tiles until capacity is reached. Returns True if any added."""
            added = False
            for vx, vy in tiles:
                if len(items) >= capacity:
                    return added
                items.append((seed_idx, vx, vy))
                added = True
            return added

        # Phase 1: Full map coverage — seed 0 (9 queries for 40×40)
        _add(0, full_coverage_tiles(W, H))

        # Phase 2: Full map coverage — seed 1 (cross-seed: same hidden params)
        if N > 1:
            _add(1, full_coverage_tiles(W, H))

        # Phase 3–5: Settlement-centred viewports for seeds 2–4 (≤3 each)
        for seed_idx in range(2, min(5, N)):
            settlements = init[seed_idx].get("settlements", [])
            _add(seed_idx, settlement_tiles(settlements, W, H, max_tiles=3))

        # Phase 6: Dynamic re-observation — repeat high-entropy zones on seed 0
        # Getting 2nd/3rd obs on dynamic cells reduces posterior variance
        _add(0, dynamic_focus_tiles(initial_grids[0], W, H, n_tiles=10))

        # Phase 7 (optional): If budget still available, focus dynamic zones on seed 1
        if len(items) < capacity and N > 1:
            _add(1, dynamic_focus_tiles(initial_grids[1], W, H, n_tiles=5))

        # Phase 8 (optional): Gap-fill unobserved cells
        if len(items) < capacity:
            _add(0, high_uncertainty_tiles(obs_counts, W, H, n_tiles=capacity - len(items)))

        return cls(items=items)
