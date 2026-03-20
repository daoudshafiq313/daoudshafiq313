"""
model.py — Prior builder and prediction model for Astar Island / NM i AI.

Architecture:
    initial_grid → build_prior() → blend with obs_counts → floor + renorm
                                                         → spatial_smooth
                                                         → H×W×6 tensor
"""

import numpy as np
from scipy.ndimage import gaussian_filter

# ── Constants ────────────────────────────────────────────────────────────────

N_CLASS = 6

TERRAIN_TO_CLASS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 0, 11: 0}
STATIC_TERRAIN   = {10, 5}    # Ocean, Mountain
STABLE_TERRAIN   = {11, 0, 4} # Plains, Empty, Forest
DYNAMIC_TERRAIN  = {1, 2, 3}  # Settlement, Port, Ruin

# ── Distance helper ──────────────────────────────────────────────────────────


def _settlement_distance_map(
    H: int, W: int, settlements: list
) -> np.ndarray:
    """
    Return (H, W) array with Chebyshev distance to nearest alive settlement.
    Returns all-inf if no alive settlements.
    """
    dist = np.full((H, W), np.inf, dtype=np.float32)
    for s in settlements:
        if not s.get("alive", True):
            continue
        sx, sy = s["x"], s["y"]
        ys = np.arange(H)
        xs = np.arange(W)
        d = np.maximum(np.abs(ys[:, None] - sy), np.abs(xs[None, :] - sx))
        dist = np.minimum(dist, d)
    return dist


# ── Prior builder ────────────────────────────────────────────────────────────


def build_prior(
    initial_grid: np.ndarray,  # (H, W) int terrain codes
    settlements: list,         # from detail["initial_states"][seed_idx]["settlements"]
) -> np.ndarray:
    """
    Build a domain-knowledge prior: (H, W, N_CLASS) float32, sums to 1 per cell.

    Probabilities are based on CLAUDE.md domain insights.
    """
    H, W = initial_grid.shape
    prior = np.zeros((H, W, N_CLASS), dtype=np.float32)

    dist = _settlement_distance_map(H, W, settlements)

    for y in range(H):
        for x in range(W):
            code = int(initial_grid[y, x])
            p = np.zeros(N_CLASS, dtype=np.float32)

            if code in (10,):  # Ocean — never changes
                p[0] = 0.96
                p[1:] = 0.008

            elif code == 5:  # Mountain — never changes
                p[5] = 0.96
                p[:5] = 0.008

            elif code in (11, 0):  # Plains / Empty
                d = dist[y, x]
                if d < 3:   # colonisation zone
                    p[0] = 0.50
                    p[1] = 0.25
                    p[2] = 0.10
                    p[3] = 0.05
                    p[4] = 0.05
                    p[5] = 0.05
                else:        # stable
                    p[0] = 0.80
                    p[4] = 0.10
                    p[1:4] = 0.025
                    p[5] = 0.025

            elif code == 4:  # Forest
                d = dist[y, x]
                if d < 5:
                    p[4] = 0.60
                    p[0] = 0.20
                    p[1] = 0.10
                    p[3] = 0.05
                    p[2] = 0.025
                    p[5] = 0.025
                else:
                    p[4] = 0.85
                    p[0] = 0.08
                    p[3] = 0.04
                    p[1:3] = 0.015
                    p[5] = 0.010

            elif code == 1:  # Settlement
                p[1] = 0.55
                p[2] = 0.12
                p[3] = 0.20
                p[0] = 0.07
                p[4] = 0.05
                p[5] = 0.01

            elif code == 2:  # Port
                p[2] = 0.50
                p[1] = 0.20
                p[3] = 0.18
                p[0] = 0.07
                p[4] = 0.04
                p[5] = 0.01

            elif code == 3:  # Ruin
                d = dist[y, x]
                if d < 5:
                    p[3] = 0.35
                    p[1] = 0.25
                    p[4] = 0.20
                    p[0] = 0.10
                    p[2] = 0.07
                    p[5] = 0.03
                else:
                    p[4] = 0.45
                    p[3] = 0.30
                    p[0] = 0.15
                    p[1] = 0.05
                    p[2] = 0.03
                    p[5] = 0.02

            else:
                p[:] = 1.0 / N_CLASS  # unknown code — uniform

            p = np.maximum(p, 1e-6)
            prior[y, x] = p / p.sum()

    return prior


# ── Observation accumulator ──────────────────────────────────────────────────


def accumulate_obs(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS) — modified in-place
    seed_idx: int,
    simulate_result: dict,
) -> None:
    """Update obs_counts from one simulate() response."""
    vp   = simulate_result["viewport"]
    vx, vy, vw, vh = vp["x"], vp["y"], vp["w"], vp["h"]
    grid = np.array(simulate_result["grid"])  # (vh, vw)
    for dy in range(vh):
        for dx in range(vw):
            code = int(grid[dy, dx])
            cls  = TERRAIN_TO_CLASS.get(code, 0)
            obs_counts[seed_idx, vy + dy, vx + dx, cls] += 1


# ── Prediction builder ───────────────────────────────────────────────────────


def build_prediction(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
    prior: np.ndarray,       # (H, W, N_CLASS)
    seed_idx: int,
    *,
    blend_threshold: float = 3.0,
    smooth_sigma: float = 1.2,
    floor: float = 0.01,
) -> np.ndarray:
    """
    Blend empirical observations with the prior, apply floor, renorm, smooth.

    Returns (H, W, N_CLASS) float32, each cell sums to 1, min value >= floor.
    """
    H, W = prior.shape[:2]
    counts = obs_counts[seed_idx]       # (H, W, N_CLASS)
    n_obs  = counts.sum(axis=-1)        # (H, W)

    pred = np.zeros((H, W, N_CLASS), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            n = n_obs[y, x]
            if n > 0:
                weight = min(n / blend_threshold, 1.0)
                empirical = counts[y, x] / n
                pred[y, x] = weight * empirical + (1.0 - weight) * prior[y, x]
            else:
                pred[y, x] = prior[y, x]

    # Spatial smoothing — propagates info to unobserved neighbours
    for c in range(N_CLASS):
        pred[:, :, c] = gaussian_filter(pred[:, :, c], sigma=smooth_sigma)

    # Floor + renorm (CRITICAL)
    pred = np.maximum(pred, floor)
    pred = pred / pred.sum(axis=-1, keepdims=True)

    return pred.astype(np.float32)
