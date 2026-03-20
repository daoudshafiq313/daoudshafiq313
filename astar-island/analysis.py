"""
analysis.py — Post-round ground truth comparison and calibration.

Run after round status == 'completed':
    python analysis.py <round_id>
"""

import sys
import numpy as np
from pathlib import Path

from client import get_analysis, get_my_rounds
from model import TERRAIN_TO_CLASS, N_CLASS

DATA_DIR = Path(__file__).parent / "data"


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Compute KL(p || q) per cell. p, q: (N_CLASS,)"""
    p = np.maximum(p, 1e-10)
    q = np.maximum(q, 1e-10)
    return (p * np.log(p / q)).sum(axis=-1)


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy per cell. p: (..., N_CLASS)"""
    p = np.maximum(p, 1e-10)
    return -(p * np.log(p)).sum(axis=-1)


def weighted_kl(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    """Compute weighted KL divergence matching the competition scoring formula."""
    H, W = ground_truth.shape[:2]
    kl   = kl_divergence(ground_truth.reshape(-1, N_CLASS), prediction.reshape(-1, N_CLASS))
    ent  = entropy(ground_truth.reshape(-1, N_CLASS))
    denom = ent.sum()
    if denom == 0:
        return 0.0
    return float((ent * kl).sum() / denom)


def score_from_wkl(wkl: float) -> float:
    import math
    return max(0.0, min(100.0, 100.0 * math.exp(-3.0 * wkl)))


def analyse_round(round_id: str) -> None:
    print(f"=== Post-round Analysis: {round_id} ===\n")
    N_SEEDS = 5
    total_score = 0.0

    for seed_idx in range(N_SEEDS):
        print(f"Seed {seed_idx}:")
        try:
            data = get_analysis(round_id, seed_idx)
        except Exception as exc:
            print(f"  ERROR fetching analysis: {exc}")
            continue

        H, W = data["height"], data["width"]

        gt   = np.array(data["ground_truth"], dtype=np.float32)   # (H, W, N_CLASS)
        pred = np.array(data["prediction"],   dtype=np.float32)   # (H, W, N_CLASS)

        # Save ground truth
        gt_path = DATA_DIR / f"ground_truth_seed{seed_idx}.npy"
        np.save(str(gt_path), gt)

        wkl   = weighted_kl(gt, pred)
        score = score_from_wkl(wkl)
        total_score += score
        print(f"  weighted_kl={wkl:.4f}  score={score:.1f}")

        # Per-terrain breakdown
        init_grid = np.array(data.get("initial_grid", []), dtype=np.int32)
        if init_grid.shape == (H, W):
            _print_terrain_breakdown(init_grid, gt, pred)

    avg = total_score / N_SEEDS
    print(f"\nRound avg score: {avg:.1f} / 100")


def _print_terrain_breakdown(
    init_grid: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
) -> None:
    label_map = {0: "Static/Empty", 1: "Settlement", 2: "Port", 3: "Ruin", 4: "Forest", 5: "Mountain"}
    H, W = init_grid.shape

    kl  = kl_divergence(gt.reshape(-1, N_CLASS), pred.reshape(-1, N_CLASS)).reshape(H, W)
    ent = entropy(gt.reshape(-1, N_CLASS)).reshape(H, W)

    class_kl: dict[int, list[float]] = {c: [] for c in range(N_CLASS)}
    for y in range(H):
        for x in range(W):
            code = int(init_grid[y, x])
            cls  = TERRAIN_TO_CLASS.get(code, 0)
            if ent[y, x] > 0.01:  # skip near-zero entropy (static cells)
                class_kl[cls].append(kl[y, x])

    print("  Terrain breakdown (avg KL, dynamic cells only):")
    for cls, vals in class_kl.items():
        if vals:
            print(f"    {label_map[cls]:12s}: mean_kl={np.mean(vals):.4f}  n={len(vals)}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python analysis.py <round_id>")
        print("\nRecent rounds:")
        for r in get_my_rounds():
            print(f"  {r['id']}  status={r.get('status')}  score={r.get('score')}")
        sys.exit(1)
    analyse_round(sys.argv[1])
