"""
pipeline.py — Main entry point for a full Astar Island round.

Run:
    python pipeline.py

Requires:
    .env file with AINM_TOKEN=<your_jwt>
    pip install requests python-dotenv numpy scipy

Resubmit strategy (from CLAUDE.md):
    T+0:00  Submit domain prior for all 5 seeds immediately (25-40 score guaranteed)
    T+0:10  Observe with all 40 planned queries (50 budget, 10 reserve)
    T+1:00  Build real predictions using Dirichlet posterior, resubmit all 5 seeds
    T+2:30  If time allows, squeeze more queries on dynamic cells, resubmit again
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
    pooled = obs_counts.sum(axis=0)
    n_total = pooled.sum(axis=-1)
    grid0 = initial_grids[0]

    dyn_mask  = np.isin(grid0, [1, 2, 3])
    stat_mask = np.isin(grid0, [10, 5])
    other_mask = ~dyn_mask & ~stat_mask

    def _stats(mask):
        if not mask.any():
            return "0 cells"
        counts = n_total[mask]
        covered = int((counts > 0).sum())
        med = float(np.median(counts))
        return f"{covered}/{int(mask.sum())} covered, median {med:.0f} obs"

    return (
        f"  Dynamic (1/2/3): {_stats(dyn_mask)}\n"
        f"  Stable terrain:  {_stats(other_mask)}\n"
        f"  Static (10/5):   {_stats(stat_mask)}"
    )


def _submit_predictions(
    round_id: str,
    N: int,
    H: int,
    W: int,
    obs_counts: np.ndarray,
    priors: list,
    initial_grids: list,
    trans_matrix,
    label: str = "",
) -> None:
    """Build and submit predictions for all N seeds. Shared by safety + final submit."""
    print(f"\nSubmitting predictions ({label})...")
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
        assert np.allclose(pred.sum(axis=-1), 1.0, atol=0.01), "Prob sums off"
        assert pred.min() >= 0.0, "Negative probability"

        np.save(str(DATA_DIR / f"predictions_seed{seed_idx}.npy"), pred)

        dyn_cells = pred[np.isin(initial_grids[seed_idx], [1, 2, 3])]
        dyn_conf  = float(dyn_cells.max(axis=-1).mean()) if len(dyn_cells) > 0 else 0.0

        print(
            f"  seed {seed_idx}: min={pred.min():.4f}"
            f" avg_conf={pred.max(axis=-1).mean():.3f}"
            f" dyn_conf={dyn_conf:.3f}",
            end=" ",
        )
        resp = submit(round_id, seed_idx, pred)
        print(f"→ {resp}")


# ── Main pipeline ─────────────────────────────────────────────────────────────


def run_round() -> None:
    print("=== Astar Island Pipeline (v3 — resubmit strategy) ===\n")

    # 1. Active round
    active   = get_active_round()
    round_id = active["id"]
    print(f"Active round: {active.get('round_number', round_id)} (id={round_id})")

    detail = get_round_detail(round_id)
    _save_json(detail, DATA_DIR / f"round_{round_id}_detail.json")

    W    = detail["map_width"]
    H    = detail["map_height"]
    N    = detail["seeds_count"]
    init = detail["initial_states"]
    print(f"Map: {W}×{H}, seeds: {N}")

    # 2. Initial grids and settlements (FREE — full map, all seeds)
    initial_grids   = [np.array(s["grid"], dtype=np.int32) for s in init]
    all_settlements = [s.get("settlements", []) for s in init]

    g0 = initial_grids[0]
    n_dyn  = int(np.isin(g0, [1, 2, 3]).sum())
    n_stat = int(np.isin(g0, [10, 5]).sum())
    print(f"Terrain: {n_dyn} dynamic, {H*W - n_dyn - n_stat} stable, {n_stat} static")

    # 3. Build domain priors
    print("\nBuilding domain priors...")
    priors = [build_prior(initial_grids[i], all_settlements[i]) for i in range(N)]

    # 4. Load / init observation counts
    obs_counts = _load_obs_counts(round_id, N, H, W)

    # 5. Budget
    budget_info = get_budget()
    budget = BudgetTracker(
        queries_max=budget_info.get("queries_max", 50),
        queries_used=budget_info.get("queries_used", 0),
    )
    print(f"Budget: {budget.queries_used}/{budget.queries_max} ({budget.remaining} remaining)")

    # ─────────────────────────────────────────────────────────────────────────
    # SAFETY SUBMIT: domain prior predictions immediately (25-40 score baseline)
    # If something goes wrong later, we still have a non-zero score.
    # ─────────────────────────────────────────────────────────────────────────
    _submit_predictions(
        round_id, N, H, W, obs_counts, priors, initial_grids,
        trans_matrix=None,
        label="SAFETY — domain prior only",
    )

    # 6. Sampling plan
    plan = SamplingPlan.build(detail, obs_counts, budget)
    seed_counts = {}
    for s, _, _ in plan.items:
        seed_counts[s] = seed_counts.get(s, 0) + 1
    print(f"\nSampling plan: {len(plan.items)} queries | per-seed: {seed_counts}")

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

    print(f"\nObservation summary:\n{_obs_summary(obs_counts, initial_grids)}")

    # 8. Transition matrix from ALL pooled observations
    print("\nBuilding transition matrix...")
    trans_matrix = build_transition_matrix(obs_counts, initial_grids)

    label_map = {0: "Empty", 1: "Settl", 2: "Port", 3: "Ruin",
                 4: "Forest", 5: "Mount", 10: "Ocean", 11: "Plains"}
    for code in [1, 2, 3]:
        tidx = _CODE_TO_TIDX.get(code)
        if tidx is not None:
            row = trans_matrix[tidx]
            top2 = row.argsort()[-2:][::-1]
            print(f"  {label_map[code]:7s}: {row.round(3).tolist()} → top2_cls={top2.tolist()}")

    # 9. FINAL submit with Dirichlet posterior (Bayesian blend of prior + observations)
    _submit_predictions(
        round_id, N, H, W, obs_counts, priors, initial_grids,
        trans_matrix=trans_matrix,
        label="FINAL — Bayesian posterior",
    )

    print(f"\nDone! Budget used: {budget.queries_used}/{budget.queries_max}")
    print("Check scores at https://app.ainm.no")


if __name__ == "__main__":
    run_round()
