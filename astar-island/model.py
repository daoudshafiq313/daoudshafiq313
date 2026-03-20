"""
model.py — Prior builder, transition matrix, and Bayesian prediction model.

Key design decisions (v3 — fixes for 7.3 → target 50+):

1.  NO gaussian smoothing — it destroys crisp static-cell predictions by bleeding
    Forest/Settlement probabilities across terrain boundaries.

2.  Cross-seed weight = 1.0 — all seeds share hidden parameters AND the same initial
    terrain grid, so observations from any seed are equally informative.

3.  Dirichlet posterior: alpha = prior × prior_strength
                                + trans_matrix × trans_strength
                                + pooled_obs (all seeds summed)
    This lets empirical data dominate after ~5 observations per cell.

4.  Static cells (ocean code 10, mountain code 5) always get hard-coded near-certain
    priors regardless of observations — they NEVER change.
"""

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter

# ── Constants ────────────────────────────────────────────────────────────────

N_CLASS = 6

TERRAIN_TO_CLASS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 0, 11: 0}
STATIC_TERRAIN   = {10, 5}     # Ocean, Mountain — never change
STABLE_TERRAIN   = {11, 0, 4}  # Plains, Empty, Forest — rarely change
DYNAMIC_TERRAIN  = {1, 2, 3}   # Settlement, Port, Ruin — always interesting

_KNOWN_CODES  = [0, 1, 2, 3, 4, 5, 10, 11]
_CODE_TO_TIDX = {c: i for i, c in enumerate(_KNOWN_CODES)}
N_TIDX        = len(_KNOWN_CODES)

# ── Spatial feature helpers ───────────────────────────────────────────────────


def _settlement_distance_map(H: int, W: int, settlements: list) -> np.ndarray:
    """Chebyshev distance to nearest alive settlement. Returns inf where no settlement."""
    dist = np.full((H, W), np.inf, dtype=np.float32)
    for s in settlements:
        if not s.get("alive", True):
            continue
        sx, sy = s["x"], s["y"]
        ys = np.arange(H)
        xs = np.arange(W)
        d  = np.maximum(np.abs(ys[:, None] - sy), np.abs(xs[None, :] - sx))
        dist = np.minimum(dist, d)
    return dist


def _ocean_distance_map(initial_grid: np.ndarray) -> np.ndarray:
    """Euclidean distance to nearest ocean cell (code 10)."""
    is_ocean = (initial_grid == 10)
    if not is_ocean.any():
        return np.full(initial_grid.shape, 999.0, dtype=np.float32)
    return distance_transform_edt(~is_ocean).astype(np.float32)


def _sigmoid(x: np.ndarray, x0: float, k: float = 1.0) -> np.ndarray:
    """Logistic: ~1.0 when x << x0, ~0.0 when x >> x0."""
    return 1.0 / (1.0 + np.exp(k * (x - x0)))


# ── Prior builder ─────────────────────────────────────────────────────────────


def build_prior(
    initial_grid: np.ndarray,  # (H, W) int terrain codes
    settlements: list,         # from initial_states[seed]["settlements"]
) -> np.ndarray:
    """
    Domain-knowledge prior: (H, W, N_CLASS) float32, each row sums to 1.

    Uses:
    * Terrain type (primary signal)
    * Sigmoid distance decay to nearest alive settlement
    * Coastal proximity (distance to ocean) for port probability
    """
    H, W = initial_grid.shape
    prior = np.zeros((H, W, N_CLASS), dtype=np.float32)

    dist_sett  = _settlement_distance_map(H, W, settlements)
    dist_ocean = _ocean_distance_map(initial_grid)

    # w_near  ∈ [0,1]: 1.0 very close to settlement, 0.0 far away
    # w_coast ∈ [0,1]: 1.0 right on coast, 0.0 far from ocean
    w_near  = _sigmoid(dist_sett,  x0=5.0, k=0.7)
    w_coast = _sigmoid(dist_ocean, x0=3.0, k=1.0)

    for y in range(H):
        for x in range(W):
            code = int(initial_grid[y, x])
            p    = np.zeros(N_CLASS, dtype=np.float32)
            wn   = float(w_near[y, x])
            wc   = float(w_coast[y, x])

            if code == 10:  # Ocean — STATIC
                p[0] = 0.990
                p[1] = p[2] = p[3] = p[4] = p[5] = 0.002

            elif code == 5:  # Mountain — STATIC
                p[5] = 0.990
                p[0] = p[1] = p[2] = p[3] = p[4] = 0.002

            elif code in (11, 0):  # Plains / Empty
                p[0] = 0.85 - 0.45 * wn
                p[1] = 0.05 + 0.22 * wn * (1.0 - 0.5 * wc)  # inland settlement
                p[2] = 0.02 + 0.20 * wn * wc                  # coastal → port
                p[3] = 0.02 + 0.05 * wn                       # raided → ruin
                p[4] = 0.04 + 0.02 * (1.0 - wn)               # forest reclaim
                p[5] = 0.02

            elif code == 4:  # Forest
                p[4] = 0.85 - 0.30 * wn
                p[0] = 0.05 + 0.10 * (1.0 - wn)
                p[1] = 0.03 + 0.12 * wn * (1.0 - 0.5 * wc)
                p[2] = 0.01 + 0.08 * wn * wc
                p[3] = 0.04 + 0.04 * wn
                p[5] = 0.02

            elif code == 1:  # Settlement
                port_bonus = wc * 0.18
                p[1] = 0.60 - port_bonus
                p[2] = 0.10 + port_bonus
                p[3] = 0.18
                p[0] = 0.06
                p[4] = 0.04
                p[5] = 0.02

            elif code == 2:  # Port
                p[2] = 0.52
                p[1] = 0.20
                p[3] = 0.18
                p[0] = 0.06
                p[4] = 0.03
                p[5] = 0.01

            elif code == 3:  # Ruin
                p[1] = 0.05 + 0.22 * wn * (1.0 - 0.4 * wc)
                p[2] = 0.02 + 0.10 * wn * wc
                p[3] = 0.35 - 0.08 * wn
                p[4] = 0.35 - 0.08 * wn + 0.10 * (1.0 - wn)
                p[0] = 0.14 + 0.02 * (1.0 - wn)
                p[5] = 0.02

            else:
                p[:] = 1.0 / N_CLASS  # unknown code → uniform

            p = np.maximum(p, 1e-6)
            prior[y, x] = p / p.sum()

    return prior


# ── Transition matrix ─────────────────────────────────────────────────────────


def build_transition_matrix(
    obs_counts: np.ndarray,  # (N_SEEDS, H, W, N_CLASS)
    initial_grids: list,     # list of (H, W) int arrays
) -> np.ndarray:
    """
    Learn P(final_class | initial_terrain_code) from pooled observations.

    Uses Laplace smoothing (0.5 pseudo-counts per class).
    Returns (N_TIDX, N_CLASS) float32 normalised.
    """
    trans = np.full((N_TIDX, N_CLASS), 0.5, dtype=np.float64)

    for seed_idx, grid in enumerate(initial_grids):
        H, W = grid.shape
        counts = obs_counts[seed_idx]  # (H, W, N_CLASS)
        for y in range(H):
            for x in range(W):
                tidx = _CODE_TO_TIDX.get(int(grid[y, x]))
                if tidx is None:
                    continue
                cell_total = counts[y, x].sum()
                if cell_total > 0:
                    trans[tidx] += counts[y, x]

    trans /= trans.sum(axis=-1, keepdims=True)
    return trans.astype(np.float32)


# ── Observation accumulator ───────────────────────────────────────────────────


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


# ── Prediction builder ────────────────────────────────────────────────────────


def build_prediction(
    obs_counts: np.ndarray,            # (N_SEEDS, H, W, N_CLASS)
    prior: np.ndarray,                 # (H, W, N_CLASS) for this seed
    seed_idx: int,
    initial_grid: np.ndarray = None,   # (H, W) terrain codes (for static override + trans)
    trans_matrix: np.ndarray = None,   # (N_TIDX, N_CLASS) learned from observations
    *,
    prior_strength: float = 10.0,      # CRITICAL: domain prior worth ~10 observations.
                                        # With prior_strength=2, just 2 noisy obs override
                                        # a good prior → catastrophic score loss.
                                        # At 10: need 10+ pooled obs to trust empirical.
    trans_strength: float = 3.0,       # transition matrix pseudo-count weight
    floor: float = 0.01,
) -> np.ndarray:
    """
    Bayesian posterior: alpha = prior×k + trans×t + pooled_obs (all seeds equally).

    Design principles (v3):
    - NO gaussian smoothing (destroys crisp terrain boundaries)
    - Cross-seed weight = 1.0 (same hidden params → equally informative)
    - Static cells (ocean/mountain): hard prior, observations ignored
    - prior_strength=10: prior dominates until ~10 pooled observations,
      protecting against noisy single-sample empirical estimates
    """
    H, W = prior.shape[:2]

    # Pool ALL seeds equally — same hidden params → equally informative
    pooled = obs_counts.sum(axis=0)  # (H, W, N_CLASS)

    pred = np.empty((H, W, N_CLASS), dtype=np.float32)

    for y in range(H):
        for x in range(W):
            # Static cells: ocean and mountain NEVER change — hard prior, ignore obs
            if initial_grid is not None:
                code = int(initial_grid[y, x])
                if code == 10:   # Ocean
                    pred[y, x] = prior[y, x]
                    continue
                elif code == 5:  # Mountain
                    pred[y, x] = prior[y, x]
                    continue

            # 1. Prior pseudo-counts
            alpha = prior[y, x] * prior_strength

            # 2. Transition matrix signal (data-driven correction to prior)
            if trans_matrix is not None and initial_grid is not None:
                tidx = _CODE_TO_TIDX.get(int(initial_grid[y, x]))
                if tidx is not None:
                    alpha = alpha + trans_matrix[tidx] * trans_strength

            # 3. Pooled observations (all seeds, equal weight)
            n_pool = pooled[y, x].sum()
            if n_pool > 0:
                alpha = alpha + pooled[y, x]

            pred[y, x] = alpha / alpha.sum()

    # Floor + renorm (CRITICAL — never assign 0.0)
    pred = np.maximum(pred, floor)
    pred = pred / pred.sum(axis=-1, keepdims=True)

    return pred.astype(np.float32)
