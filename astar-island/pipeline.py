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
    session,
    BASE,
    get_active_round,
    get_round_detail,
    get_budget,
    simulate,
    submit,
)
from model import (
    TERRAIN_TO_CLASS,
    N_CLASS,
    build_prior,
    accumulate_obs,
    build_prediction,
)
from strategy import BudgetTracker, full_coverage_tiles, settlement_tiles, SamplingPlan

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ── Helpers ──────────────────────────────────────────────────────────────────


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


# ── Main pipeline ────────────────────────────────────────────────────────────


def run_round() -> None:
    print("=== Astar Island Pipeline ===\n")

    # 1. Load active round
    active = get_active_round()
    round_id = active["id"]
    print(f"Active round: {round_id}")

    detail = get_round_detail(round_id)
    _save_json(detail, DATA_DIR / f"round_{round_id}_detail.json")

    W   = detail["map_width"]
    H   = detail["map_height"]
    N   = detail["seeds_count"]
    init = detail["initial_states"]
    print(f"Map: {W}×{H}, seeds: {N}")

    # 2. Initial state (free — full map for all seeds)
    initial_grids = [np.array(s["grid"], dtype=np.int32) for s in init]
    all_settlements = [s.get("settlements", []) for s in init]

    # 3. Build priors
    print("\nBuilding domain priors...")
    priors = [
        build_prior(initial_grids[i], all_settlements[i]) for i in range(N)
    ]

    # 4. Load or init observation counts
    obs_counts = _load_obs_counts(round_id, N, H, W)

    # 5. Query budget
    budget_info = get_budget()
    budget = BudgetTracker(
        queries_max=budget_info.get("queries_max", 50),
        queries_used=budget_info.get("queries_used", 0),
    )
    print(f"Budget: {budget.queries_used}/{budget.queries_max} used")

    # 6. Build sampling plan
    plan = SamplingPlan.build(detail, obs_counts, budget)
    print(f"Sampling plan: {len(plan.items)} queries scheduled\n")

    # 7. Execute observations
    for i, (seed_idx, vx, vy) in enumerate(plan.items):
        if not budget.can_query():
            print("Budget exhausted — stopping early.")
            break
        print(
            f"  [{i+1}/{len(plan.items)}] seed={seed_idx} vp=({vx},{vy}) "
            f"[{budget.remaining} remaining]",
            end=" ",
        )
        try:
            result = simulate(round_id, seed_idx, vx, vy)
            budget.update(result)
            accumulate_obs(obs_counts, seed_idx, result)
            print(f"→ queries_used={result['queries_used']}")
            _save_obs_counts(obs_counts, round_id)
        except Exception as exc:
            print(f"ERROR: {exc}")
            break

    # 8. Build and submit predictions for all seeds
    print("\nBuilding predictions and submitting...")
    for seed_idx in range(N):
        # Use shared obs_counts across seeds (shared hidden params)
        pred = build_prediction(obs_counts, priors[seed_idx], seed_idx)

        # Save locally
        pred_path = DATA_DIR / f"predictions_seed{seed_idx}.npy"
        np.save(str(pred_path), pred)

        # Validate shape and sums
        assert pred.shape == (H, W, N_CLASS), f"Wrong shape: {pred.shape}"
        sums = pred.sum(axis=-1)
        assert np.allclose(sums, 1.0, atol=0.01), "Probability sums off"
        assert pred.min() >= 0.0, "Negative probability"

        print(f"  seed {seed_idx}: min={pred.min():.4f} max={pred.max():.4f}", end=" ")
        resp = submit(round_id, seed_idx, pred)
        print(f"→ submitted")

    print("\nDone! Check leaderboard at https://app.ainm.no")


if __name__ == "__main__":
    run_round()
