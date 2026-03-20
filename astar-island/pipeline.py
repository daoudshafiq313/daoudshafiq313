"""
pipeline.py — Main entry point for a full Astar Island round.

Run:
    python pipeline.py

Requires:
    .env file with AINM_TOKEN=<your_jwt>
    pip install requests python-dotenv numpy scipy
"""

import json
import numpy as np
from pathlib import Path

from client import (
    get_active_round,
    get_round_detail,
    get_budget,
    simulate,
    submit,
)
from model import (
    N_CLASS,
    STATIC_TERRAIN,
    TERRAIN_TO_CLASS,
    _KNOWN_CODES,
    _CODE_TO_TIDX,
    build_prior,
    build_transition_matrix,
    accumulate_obs,
    build_prediction,
)
from strategy import BudgetTracker, SamplingPlan

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)


# ── Helpers ───────────────────────────────────────────────────────────────────


def _save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2))
    print(f"  saved → {path.name}")


def _load_obs_counts(round_id: str, N: int, H: int, W: int) -> np.ndarray:
    path = DATA_DIR / f"obs_counts_round_{round_id}.npy"
    if path.exists():
        arr = np.load(str(path))
        if arr.shape == (N, H, W, N_CLASS):
            print(f"  resumed obs_counts from {path.name}")
            return arr.astype(np.float32)
    return np.zeros((N, H, W, N_CLASS), dtype=np.float32)


def _save_obs_counts(obs_counts: np.ndarray, round_id: str) -> None:
    path = DATA_DIR / f"obs_counts_round_{round_id}.npy"
    np.save(str(path), obs_counts)


def _obs_summary(obs_counts: np.ndarray, initial_grids: list) -> str:
    """Report obs coverage for static vs dynamic cells."""
    pooled  = obs_counts.sum(axis=0)          # (H, W, N_CLASS)
    n_total = pooled.sum(axis=-1)             # (H, W)

    grid0 = initial_grids[0]
    H, W  = grid0.shape
    n_cells = H * W

    dyn_mask  = np.isin(grid0, [1, 2, 3])
    stat_mask = np.isin(grid0, [10, 5])
    other_mask = ~dyn_mask & ~stat_mask

    def _stats(mask):
        if not mask.any():
            return "0 cells"
        counts = n_total[mask]
        covered = (counts > 0).sum()
        median  = float(np.median(counts))
        return f"{covered}/{mask.sum()} covered, median {median:.0f} obs"

    return (
        f"Dynamic (1/2/3): {_stats(dyn_mask)}  |  "
        f"Stable terrain:  {_stats(other_mask)}  |  "
        f"Static (ocean/mountain): {_stats(stat_mask)}"
    )


# ── Main pipeline ─────────────────────────────────────────────────────────────


def run_round() -> None:
    print("=== Astar Island Pipeline (v3 — dynamic-focus) ===\n")

    # 1. Active round
    active   = get_active_round()
    round_id = active["id"]
    print(f"Active round: {round_id}")

    detail = get_round_detail(round_id)
    _save_json(detail, DATA_DIR / f"round_{round_id}_detail.json")

    W    = detail["map_width"]
    H    = detail["map_height"]
    N    = detail["seeds_count"]
    init = detail["initial_states"]
    print(f"Map: {W}×{H}, seeds: {N}")

    # 2. Initial grids and settlements (FREE — full map)
    initial_grids   = [np.array(s["grid"], dtype=np.int32) for s in init]
    all_settlements = [s.get("settlements", []) for s in init]

    # Count terrain types for info
    g0 = initial_grids[0]
    n_dyn  = int(np.isin(g0, [1, 2, 3]).sum())
    n_stat = int(np.isin(g0, [10, 5]).sum())
    n_other = H * W - n_dyn - n_stat
    print(f"Initial terrain: {n_dyn} dynamic (1/2/3), {n_other} stable, {n_stat} static (ocean/mountain)")

    # 3. Build domain priors
    print("\nBuilding domain priors...")
    priors = [
        build_prior(initial_grids[i], all_settlements[i]) for i in range(N)
    ]

    # 4. Load / init observation counts
    obs_counts = _load_obs_counts(round_id, N, H, W)

    # 5. Budget
    budget_info = get_budget()
    budget = BudgetTracker(
        queries_max=budget_info.get("queries_max", 50),
        queries_used=budget_info.get("queries_used", 0),
    )
    print(f"Budget: {budget.queries_used}/{budget.queries_max} ({budget.remaining} remaining)")

    # 6. Sampling plan
    plan = SamplingPlan.build(detail, obs_counts, budget)
    print(f"Sampling plan: {len(plan.items)} queries\n")

    # Print phase breakdown
    seed_counts = {}
    for seed_idx, vx, vy in plan.items:
        seed_counts[seed_idx] = seed_counts.get(seed_idx, 0) + 1
    print(f"  Queries per seed: {seed_counts}")

    # 7. Execute observations
    for i, (seed_idx, vx, vy) in enumerate(plan.items):
        if not budget.can_query():
            print("Budget exhausted — stopping early.")
            break
        print(
            f"  [{i+1:2d}/{len(plan.items)}] seed={seed_idx} vp=({vx:2d},{vy:2d})"
            f" [{budget.remaining} left]",
            end=" ",
        )
        try:
            result = simulate(round_id, seed_idx, vx, vy)
            budget.update(result)
            accumulate_obs(obs_counts, seed_idx, result)
            print(f"→ q={result['queries_used']}")
            _save_obs_counts(obs_counts, round_id)
        except Exception as exc:
            print(f"ERROR: {exc}")
            break

    print(f"\n{_obs_summary(obs_counts, initial_grids)}")

    # 8. Transition matrix from ALL pooled observations
    print("\nBuilding transition matrix...")
    trans_matrix = build_transition_matrix(obs_counts, initial_grids)

    label = {
        0: "Empty", 1: "Settl", 2: "Port", 3: "Ruin",
        4: "Forest", 5: "Mount", 10: "Ocean", 11: "Plains"
    }
    print("  P(final_class | initial_code) — dynamic terrain:")
    for code in [1, 2, 3]:
        tidx = _CODE_TO_TIDX.get(code)
        if tidx is not None:
            row = trans_matrix[tidx]
            top2 = row.argsort()[-2:][::-1]
            print(f"    {label[code]:7s}: {row.round(3).tolist()}  top2={top2.tolist()}")

    # 9. Build + submit predictions for all seeds
    print("\nBuilding predictions and submitting...")
    for seed_idx in range(N):
        pred = build_prediction(
            obs_counts,
            priors[seed_idx],
            seed_idx,
            initial_grid=initial_grids[seed_idx],
            trans_matrix=trans_matrix,
        )

        # Validate
        assert pred.shape == (H, W, N_CLASS), f"Wrong shape: {pred.shape}"
        assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01), "Probability sums off"
        assert pred.min() >= 0.0, "Negative probability"

        # Save locally
        np.save(str(DATA_DIR / f"predictions_seed{seed_idx}.npy"), pred)

        # Stats
        dyn_pred = pred[np.isin(initial_grids[seed_idx], [1, 2, 3])]
        dyn_conf = float(dyn_pred.max(axis=-1).mean()) if len(dyn_pred) > 0 else 0.0

        print(
            f"  seed {seed_idx}: min={pred.min():.4f} avg_conf={pred.max(axis=-1).mean():.3f}"
            f" dyn_conf={dyn_conf:.3f}",
            end=" ",
        )
        resp = submit(round_id, seed_idx, pred)
        print(f"→ {resp}")

    print("\nDone! Check scores at https://app.ainm.no")


if __name__ == "__main__":
    run_round()
