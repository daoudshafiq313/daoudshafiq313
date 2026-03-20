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


def _obs_summary(obs_counts: np.ndarray) -> str:
    total = obs_counts.sum(axis=(0, 3))   # (H, W) total obs per cell
    n_cells = total.shape[0] * total.shape[1]
    covered = (total > 0).sum()
    multi   = (total >= 3).sum()
    return f"{covered}/{n_cells} cells covered, {multi} cells ≥3 obs (variance-rich)"


# ── Main pipeline ─────────────────────────────────────────────────────────────


def run_round() -> None:
    print("=== Astar Island Pipeline (v2 — ML enhanced) ===\n")

    # 1. Load active round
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

    # 2. Initial grids and settlements (free, full map, all seeds)
    initial_grids   = [np.array(s["grid"], dtype=np.int32) for s in init]
    all_settlements = [s.get("settlements", []) for s in init]

    # 3. Build domain priors
    print("\nBuilding domain priors (coastal + sigmoid features)...")
    priors = [
        build_prior(initial_grids[i], all_settlements[i]) for i in range(N)
    ]

    # 4. Load or initialise observation counts
    obs_counts = _load_obs_counts(round_id, N, H, W)

    # 5. Query budget
    budget_info = get_budget()
    budget = BudgetTracker(
        queries_max=budget_info.get("queries_max", 50),
        queries_used=budget_info.get("queries_used", 0),
    )
    print(f"Budget: {budget.queries_used}/{budget.queries_max} used ({budget.remaining} remaining)")

    # 6. Build sampling plan
    plan = SamplingPlan.build(detail, obs_counts, budget)
    print(f"Sampling plan: {len(plan.items)} queries scheduled\n")

    # 7. Execute observations
    for i, (seed_idx, vx, vy) in enumerate(plan.items):
        if not budget.can_query():
            print("Budget exhausted — stopping early.")
            break
        print(
            f"  [{i+1}/{len(plan.items)}] seed={seed_idx} vp=({vx},{vy})"
            f" [{budget.remaining} remaining]",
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

    print(f"\nObs summary: {_obs_summary(obs_counts)}")

    # 8. Build transition matrix from pooled observations across all seeds
    print("\nBuilding transition matrix from pooled observations...")
    trans_matrix = build_transition_matrix(obs_counts, initial_grids)
    # Log learned transitions for key terrain types
    from model import _KNOWN_CODES, _CODE_TO_TIDX
    label = {0: "Empty", 1: "Settl", 2: "Port", 3: "Ruin", 4: "Forest", 5: "Mount", 10: "Ocean", 11: "Plains"}
    print("  Learned P(final | initial_code):")
    for code in [1, 2, 3, 4, 11]:
        tidx = _CODE_TO_TIDX.get(code)
        if tidx is not None:
            row = trans_matrix[tidx]
            dominant = row.argmax()
            print(f"    {label.get(code, code):7s}: {row.round(3).tolist()} → argmax={dominant}")

    # 9. Build and submit predictions for all seeds
    print("\nBuilding predictions and submitting...")
    for seed_idx in range(N):
        pred = build_prediction(
            obs_counts,
            priors[seed_idx],
            seed_idx,
            initial_grid=initial_grids[seed_idx],
            trans_matrix=trans_matrix,
        )

        pred_path = DATA_DIR / f"predictions_seed{seed_idx}.npy"
        np.save(str(pred_path), pred)

        assert pred.shape == (H, W, N_CLASS), f"Wrong shape: {pred.shape}"
        assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01), "Probability sums off"
        assert pred.min() >= 0.0, "Negative probability"

        argmax = pred.argmax(axis=-1)
        confidence = pred.max(axis=-1).mean()
        print(
            f"  seed {seed_idx}: min={pred.min():.4f} max={pred.max():.4f} "
            f"avg_conf={confidence:.3f}",
            end=" ",
        )
        resp = submit(round_id, seed_idx, pred)
        print(f"→ submitted: {resp}")

    print("\nDone! Check leaderboard at https://app.ainm.no")


if __name__ == "__main__":
    run_round()
