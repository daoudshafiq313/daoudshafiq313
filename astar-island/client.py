"""
client.py — Session, auth, and API helpers for Astar Island / NM i AI.

Usage:
    from client import session, BASE, simulate, submit, get_active_round, get_budget
"""

import os
import time
import requests
from dotenv import load_dotenv

load_dotenv()

BASE = "https://api.ainm.no"

session = requests.Session()
session.headers.update(
    {
        "Authorization": f"Bearer {os.getenv('AINM_TOKEN', '')}",
        "Content-Type": "application/json",
    }
)

# ── Round helpers ────────────────────────────────────────────────────────────


def get_active_round() -> dict:
    """Return the currently active round dict."""
    rounds = session.get(f"{BASE}/astar-island/rounds").json()
    active = next((r for r in rounds if r["status"] == "active"), None)
    if active is None:
        raise RuntimeError("No active round found.")
    return active


def get_round_detail(round_id: str) -> dict:
    return session.get(f"{BASE}/astar-island/rounds/{round_id}").json()


def get_budget() -> dict:
    return session.get(f"{BASE}/astar-island/budget").json()


# ── Core endpoint ────────────────────────────────────────────────────────────


def simulate(
    round_id: str,
    seed_index: int,
    viewport_x: int = 0,
    viewport_y: int = 0,
    viewport_w: int = 15,
    viewport_h: int = 15,
    *,
    rate_sleep: float = 0.21,
) -> dict:
    """
    POST /astar-island/simulate — costs 1 query.

    Returns the simulate result dict with keys:
        grid, settlements, viewport, width, height, queries_used, queries_max
    """
    payload = {
        "round_id": round_id,
        "seed_index": seed_index,
        "viewport_x": viewport_x,
        "viewport_y": viewport_y,
        "viewport_w": viewport_w,
        "viewport_h": viewport_h,
    }
    resp = session.post(f"{BASE}/astar-island/simulate", json=payload)
    resp.raise_for_status()
    time.sleep(rate_sleep)
    return resp.json()


def submit(
    round_id: str,
    seed_index: int,
    prediction,  # np.ndarray H×W×6 or list
    *,
    rate_sleep: float = 0.6,
) -> dict:
    """
    POST /astar-island/submit — prediction[y][x][class], all probs sum to 1.

    Always apply floor(0.01) + renorm before calling this function.
    Resubmitting overwrites previous. Only last submission counts.
    """
    if hasattr(prediction, "tolist"):
        prediction = prediction.tolist()
    resp = session.post(
        f"{BASE}/astar-island/submit",
        json={
            "round_id": round_id,
            "seed_index": seed_index,
            "prediction": prediction,
        },
    )
    resp.raise_for_status()
    time.sleep(rate_sleep)
    return resp.json()


# ── Post-round helpers ───────────────────────────────────────────────────────


def get_my_rounds() -> list:
    return session.get(f"{BASE}/astar-island/my-rounds").json()


def get_my_predictions(round_id: str) -> dict:
    return session.get(f"{BASE}/astar-island/my-predictions/{round_id}").json()


def get_analysis(round_id: str, seed_index: int) -> dict:
    """Only available after round status == 'completed'."""
    return session.get(
        f"{BASE}/astar-island/analysis/{round_id}/{seed_index}"
    ).json()


def get_leaderboard() -> list:
    return session.get(f"{BASE}/astar-island/leaderboard").json()
