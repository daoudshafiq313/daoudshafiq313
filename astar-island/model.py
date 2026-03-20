"""
model.py — Prior builder, transition matrix, and Bayesian prediction model.

ML pipeline:
    1. build_prior()             — domain-knowledge prior with coastal + sigmoid features
    2. build_transition_matrix() — learns P(final|initial_code) from pooled observations
    3. build_prediction()        — Dirichlet posterior: prior + trans_matrix + cross-seed obs
"""

import numpy as np
from scipy.ndimage import gaussian_filter, distance_transform_edt, uniform_filter

# ── Constants ────────────────────────────────────────────────────────────────

N_CLASS = 6

TERRAIN_TO_CLASS = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 10: 0, 11: 0}
STATIC_TERRAIN   = {10, 5}     # Ocean, Mountain — never change
STABLE_TERRAIN   = {11, 0, 4}  # Plains, Empty, Forest — rarely change
DYNAMIC_TERRAIN  = {1, 2, 3}   # Settlement, Port, Ruin — always interesting

# Terrain codes we track in the transition matrix (Laplace-smoothed Bayesian table)
_KNOWN_CODES = [0, 1, 2, 3, 4, 5, 10, 11]
_CODE_TO_TIDX = {c: i for i, c in enumerate(_KNOWN_CODES)}
N_TIDX = len(_KNOWN_CODES)

# ── Spatial feature maps ──────────────────────────────────────────────────────


def _settlement_distance_map(H: int, W: int, settlements: list) -> np.ndarray:
    """
    Chebyshev distance to nearest alive settlement. (H, W) float32.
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


def _ocean_distance_map(initial_grid: np.ndarray) -> np.ndarray:
    """Euclidean distance from each cell to nearest ocean tile (code 10). (H, W) float32."""
    is_ocean = (initial_grid == 10)
    if not is_ocean.any():
        return np.full(initial_grid.shape, 999.0, dtype=np.float32)
    return distance_transform_edt(~is_ocean).astype(np.float32)


def _local_density(grid: np.ndarray, codes: set, radius: int = 4) -> np.ndarray:
    """
    (H, W) count of cells matching `codes` within a square neighbourhood of `radius`.
    Uses uniform_filter for speed (O(H*W) regardless of radius).
    """
    mask = np.isin(grid, list(codes)).astype(np.float32)
    size = 2 * radius + 1
    return uniform_filter(mask, size=size) * size * size


def _sigmoid(x: np.ndarray, x0: float, k: float = 1.0) -> np.ndarray:
    """Logistic function: ~1 near x0, ~0 far away."""
    return 1.0 / (1.0 + np.exp(k * (x - x0)))


# ── Prior builder ─────────────────────────────────────────────────────────────


def build_prior(
    initial_grid: np.ndarray,  # (H, W) int terrain codes
    settlements: list,         # from detail["initial_states"][seed]["settlements"]
) -> np.ndarray:
    """
    Domain-knowledge prior: (H, W, N_CLASS) float32, each cell sums to 1.

    Improvements over v1:
    * Continuous sigmoid distance decay instead of hard thresholds.
    * Coastal proximity boosts port probability for nearby terrain.
    * Local settlement density modulates colonisation probability.
    """
    H, W = initial_grid.shape
    prior = np.zeros((H, W, N_CLASS), dtype=np.float32)

    dist_sett  = _settlement_distance_map(H, W, settlements)
    dist_ocean = _ocean_distance_map(initial_grid)

    # w_near ∈ [0,1]: ~1 when dist_sett < 3, ~0 when dist_sett > 8
    w_near    = _sigmoid(dist_sett,  x0=5.0, k=0.7)
    # w_coastal ∈ [0,1]: ~1 when dist_ocean < 2, ~0 when dist_ocean > 5
    w_coastal = _sigmoid(dist_ocean, x0=3.0, k=1.0)

    for y in range(H):
        for x in range(W):
            code = int(initial_grid[y, x])
            p    = np.zeros(N_CLASS, dtype=np.float32)
            wn   = float(w_near[y, x])
            wc   = float(w_coastal[y, x])

            if code == 10:  # Ocean — static
                p[0] = 0.96
                p[1] = p[2] = p[3] = p[4] = p[5] = 0.008

            elif code == 5:  # Mountain — static
                p[5] = 0.96
                p[0] = p[1] = p[2] = p[3] = p[4] = 0.008

            elif code in (11, 0):  # Plains / Empty
                # Far from settlement → mostly stays empty/forest
                # Near settlement → likely colonised
                # Near coast + near settlement → port likely
                p[0] = 0.85 - 0.45 * wn
                p[1] = 0.05 + 0.22 * wn * (1.0 - 0.5 * wc)  # inland settlement
                p[2] = 0.02 + 0.20 * wn * wc                  # coastal → port
                p[3] = 0.02 + 0.05 * wn                       # raided → ruin
                p[4] = 0.04 + 0.02 * (1.0 - wn)               # forest reclaim far away
                p[5] = 0.02

            elif code == 4:  # Forest
                # Near settlement: can be cleared for farming/expansion
                # Far: mostly stable; old ruins near forest → forest takes over
                p[4] = 0.85 - 0.30 * wn
                p[0] = 0.05 + 0.10 * (1.0 - wn)
                p[1] = 0.03 + 0.12 * wn * (1.0 - 0.5 * wc)
                p[2] = 0.01 + 0.08 * wn * wc
                p[3] = 0.04 + 0.04 * wn
                p[5] = 0.02

            elif code == 1:  # Settlement
                # ~55% survival, ~12-15% port (if coastal), ~20% collapse
                port_bonus = wc * 0.18
                p[1] = 0.60 - port_bonus
                p[2] = 0.10 + port_bonus
                p[3] = 0.18
                p[0] = 0.06
                p[4] = 0.04
                p[5] = 0.02

            elif code == 2:  # Port
                # ~50% keeps port, ~20% loses port but survives, ~18% collapses
                p[2] = 0.52
                p[1] = 0.20
                p[3] = 0.18
                p[0] = 0.06
                p[4] = 0.03
                p[5] = 0.01

            elif code == 3:  # Ruin
                # Near settlement: likely rebuilt; far: forest takes over
                p[1] = 0.05 + 0.22 * wn * (1.0 - 0.4 * wc)
                p[2] = 0.02 + 0.10 * wn * wc
                p[3] = 0.35 - 0.08 * wn
                p[4] = 0.30 - 0.08 * wn + 0.10 * (1.0 - wn)
                p[0] = 0.14 + 0.02 * (1.0 - wn)
                p[5] = 0.02

            else:
                p[:] = 1.0 / N_CLASS  # unknown code → uniform

            p = np.maximum(p, 1e-6)
            prior[y, x] = p / p.sum()

    return prior


# ── Transition matrix (learned from observations) ─────────────────────────────


def build_transition_matrix(
    obs_counts: np.ndarray,   # (N_SEEDS, H, W, N_CLASS)
    initial_grids: list,      # list of (H, W) int arrays, one per seed
) -> np.ndarray:
    """
    Estimate P(final_class | initial_terrain_code) via Bayesian posterior.

    Uses Laplace (add-0.5) smoothing.  Returns (N_TIDX, N_CLASS) float32.
    Call after all observations are done.
    """
    # Pseudo-count prior (Laplace smoothing with 0.5)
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
    obs_counts: np.ndarray,        # (N_SEEDS, H, W, N_CLASS)
    prior: np.ndarray,             # (H, W, N_CLASS) for this seed
    seed_idx: int,
    initial_grid: np.ndarray = None,  # (H, W) for transition matrix lookup
    trans_matrix: np.ndarray = None,  # (N_TIDX, N_CLASS) or None
    *,
    prior_strength: float = 3.0,      # Dirichlet prior pseudo-count weight
    trans_strength: float = 2.0,      # pseudo-count weight of transition matrix signal
    cross_seed_weight: float = 0.4,   # downweight for pooled cross-seed observations
    smooth_sigma: float = 1.2,
    floor: float = 0.01,
) -> np.ndarray:
    """
    Bayesian posterior prediction combining four information sources:

    1. Domain prior           — build_prior() → Dirichlet alpha (prior_strength)
    2. Transition matrix      — P(final|initial_code), learned from ALL observations
    3. Own-seed observations  — direct simulate() calls for this seed (full weight)
    4. Cross-seed observations — same map, different stochastic run (downweighted)

    Returns (H, W, N_CLASS) float32, each cell sums to 1, min >= floor.
    """
    H, W = prior.shape[:2]

    own_counts   = obs_counts[seed_idx]                       # (H, W, N_CLASS)
    other_counts = obs_counts.sum(axis=0) - own_counts        # (H, W, N_CLASS)

    pred = np.empty((H, W, N_CLASS), dtype=np.float32)

    for y in range(H):
        for x in range(W):
            # 1. Prior as Dirichlet alpha
            alpha = prior[y, x] * prior_strength

            # 2. Transition matrix signal (data-driven prior)
            if trans_matrix is not None and initial_grid is not None:
                tidx = _CODE_TO_TIDX.get(int(initial_grid[y, x]))
                if tidx is not None:
                    alpha = alpha + trans_matrix[tidx] * trans_strength

            # 3. Direct observations for this seed
            n_own = own_counts[y, x].sum()
            if n_own > 0:
                alpha = alpha + own_counts[y, x]

            # 4. Pooled cross-seed observations (downweighted)
            n_other = other_counts[y, x].sum()
            if n_other > 0:
                alpha = alpha + other_counts[y, x] * cross_seed_weight

            pred[y, x] = alpha / alpha.sum()

    # Spatial smoothing — propagates signal to unobserved neighbours
    for c in range(N_CLASS):
        pred[:, :, c] = gaussian_filter(pred[:, :, c], sigma=smooth_sigma)

    # Floor + renorm (CRITICAL — never 0.0)
    pred = np.maximum(pred, floor)
    pred = pred / pred.sum(axis=-1, keepdims=True)

    return pred.astype(np.float32)
