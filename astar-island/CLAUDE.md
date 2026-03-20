# CLAUDE.md — Astar Island / NM i AI

This file contains everything Claude Code needs to work on the Astar Island challenge at
Norges Mesterskap i AI (ainm.no). Read this fully before writing any code.

## Project Overview

Astar Island is a machine learning competition. You observe a black-box Norse civilisation
simulator through a limited viewport and predict the final world state.

* **Platform:** app.ainm.no
* **API base:** `https://api.ainm.no/astar-island`
* **Auth:** Bearer token via `AINM_TOKEN` env variable (`.env` file)
* **Task:** Predict a W×H×6 probability tensor for each of 5 seeds per round
* **Score:** entropy-weighted KL divergence → converted to 0–100 scale

## Authentication

```python
import requests, os
from dotenv import load_dotenv

load_dotenv()
session = requests.Session()
session.headers.update({
    "Authorization": f"Bearer {os.getenv('AINM_TOKEN')}",
    "Content-Type": "application/json"
})
```

Token is obtained from: DevTools → Application → Cookies → app.ainm.no → `access_token`

## MCP HTTP Auth (Claude Code Integration)

Instead of raw `session.post()` calls, Claude Code can use the MCP server directly:

```bash
# One-time setup — stores auth header permanently
claude mcp add --transport http nmiai https://mcp-docs.ainm.no/mcp \
  --header "Authorization: Bearer $AINM_TOKEN"
```

Or via `.claude/settings.json` (token resolved from env at runtime):

```json
{
  "mcpServers": {
    "nmiai": {
      "type": "http",
      "url": "https://mcp-docs.ainm.no/mcp",
      "headers": {
        "Authorization": "Bearer ${AINM_TOKEN}"
      }
    }
  }
}
```

## Terrain System

Internal codes → prediction class index

| Code | Terrain    | Class | Notes                                  |
|------|-----------|-------|----------------------------------------|
| 10   | Ocean      | 0     | STATIC — never changes                 |
| 11   | Plains     | 0     | Nearly static                          |
| 0    | Empty      | 0     | Nearly static                          |
| 1    | Settlement | 1     | DYNAMIC — grows, raids, collapses      |
| 2    | Port       | 2     | DYNAMIC — coastal settlement           |
| 3    | Ruin       | 3     | DYNAMIC — collapsed settlement         |
| 4    | Forest     | 4     | Mostly static, reclaims ruins          |
| 5    | Mountain   | 5     | STATIC — never changes                 |

```python
TERRAIN_TO_CLASS = {0:0, 1:1, 2:2, 3:3, 4:4, 5:5, 10:0, 11:0}
STATIC_TERRAIN   = {10, 5}      # Ocean, Mountain — never change
STABLE_TERRAIN   = {11, 0, 4}   # Plains, Empty, Forest — rarely change
DYNAMIC_TERRAIN  = {1, 2, 3}    # Settlement, Port, Ruin — always interesting
N_CLASS          = 6
```

## API Endpoints

### GET /astar-island/rounds

List all rounds. Find the active one:

```python
rounds = session.get(f"{BASE}/astar-island/rounds").json()
active = next(r for r in rounds if r["status"] == "active")
round_id = active["id"]
```

Round status values: `pending` → `active` → `scoring` → `completed`

### GET /astar-island/rounds/{round_id}

Returns map dimensions, seeds count, and free full initial state for all 5 seeds:

```python
detail = session.get(f"{BASE}/astar-island/rounds/{round_id}").json()
# detail keys:
#   map_width: int          (default 40)
#   map_height: int         (default 40)
#   seeds_count: int        (default 5)
#   initial_states: list    (one per seed)
#     └── grid: int[][]     (H×W terrain codes — FULL MAP, free)
#     └── settlements: list
#           └── x, y: int
#           └── has_port: bool
#           └── alive: bool
#   NOTE: population, food, wealth, defense NOT exposed in initial_states
```

### GET /astar-island/budget

```python
budget = session.get(f"{BASE}/astar-island/budget").json()
# { round_id, queries_used, queries_max (50), active }
```

### POST /astar-island/simulate ← CORE ENDPOINT

Costs 1 query (50 total per round, shared across all 5 seeds). Each call runs a NEW
stochastic simulation — same map, different random outcome.

```python
result = session.post(f"{BASE}/astar-island/simulate", json={
    "round_id":   round_id,
    "seed_index": 0,           # 0–4
    "viewport_x": 10,          # left edge
    "viewport_y": 5,           # top edge
    "viewport_w": 15,          # 5–15 (default 15)
    "viewport_h": 15,          # 5–15 (default 15)
}).json()
# result keys:
#   grid: int[][]              (viewport_h × viewport_w — terrain AFTER 50 years)
#   settlements: list          (only settlements within viewport)
#     └── x, y, population, food, wealth, defense, has_port, alive, owner_id
#   viewport: {x, y, w, h}    (actual bounds, clamped to map edges)
#   width, height: int         (full map dims)
#   queries_used: int
#   queries_max: int (50)
```

Rate limit: 5 requests/second per team (use `time.sleep(0.21)` between calls).

### POST /astar-island/submit

Submit prediction for ONE seed. Call 5 times (once per seed).

```python
resp = session.post(f"{BASE}/astar-island/submit", json={
    "round_id":   round_id,
    "seed_index": seed_idx,    # 0–4
    "prediction": pred.tolist() # H×W×6 list — prediction[y][x][class]
})
# Resubmitting overwrites previous. Only last submission counts.
```

Rate limit: 2 requests/second per team.

Prediction validation rules:

* Shape must be exactly H × W × 6
* Each cell's 6 values must sum to 1.0 (±0.01 tolerance)
* All values must be non-negative
* **NEVER use 0.0** — KL divergence → ∞ if ground truth has p > 0 at that class

### GET /astar-island/my-rounds

Team scores, ranks, query budget across all rounds. Use after scoring.

### GET /astar-island/my-predictions/{round_id}

Your submitted predictions with `argmax_grid` and `confidence_grid` (post-submission).

### GET /astar-island/analysis/{round_id}/{seed_index}

Only available after round is completed. Returns your prediction vs ground truth side by side.
Use this for model improvement.

```python
data = session.get(f"{BASE}/astar-island/analysis/{round_id}/{seed_idx}").json()
# data keys: prediction, ground_truth, score, width, height, initial_grid
```

### GET /astar-island/leaderboard

Public. `weighted_score = best round_score × round_weight` across all rounds.

## Scoring Formula

Ground truth is computed by the organizers running the simulation hundreds of times with
the true hidden parameters → produces a probability distribution per cell.

```
KL(p || q) = Σ pᵢ × log(pᵢ / qᵢ)   p = ground truth, q = your prediction

entropy(cell) = -Σ pᵢ × log(pᵢ)

weighted_kl = Σ [entropy(cell) × KL(p_cell, q_cell)] / Σ entropy(cell)

score = max(0, min(100, 100 × exp(-3 × weighted_kl)))
```

Static cells (ocean, mountain) have near-zero entropy → excluded from scoring.
Dynamic cells (settlements, ports, ruins, border zones) have high entropy → weighted more.

| weighted_kl | Score |
|------------|-------|
| 0.00       | 100   |
| 0.10       | 74    |
| 0.20       | 55    |
| 0.50       | 22    |
| 1.00       | 5     |

Round score = average of 5 seed scores. Missing seed = 0. Always submit all 5.

## Critical Rules

```python
# RULE 1: Never assign 0.0 to any class — destroys entire cell score
prediction = np.maximum(prediction, 0.01)
prediction = prediction / prediction.sum(axis=-1, keepdims=True)

# RULE 2: Always submit all 5 seeds — missing seed = 0 points

# RULE 3: Respect rate limits
# simulate: time.sleep(0.21) between calls
# submit:   time.sleep(0.6)  between calls

# RULE 4: queries_used is returned by simulate — use it as ground truth
# (do not rely on a local counter alone)
```

## Simulation Mechanics (World Rules)

The simulator runs 50 years. Each year cycles through:

1. **Growth** — settlements produce food from adjacent terrain, grow population, develop
   ports on coastlines, build longships, found new settlements nearby.
2. **Conflict** — settlements raid each other (longships extend range). Desperate settlements
   (low food) raid more aggressively. Conquered settlements can switch faction allegiance.
3. **Trade** — ports within range and not at war trade, generating wealth + food.
   Technology diffuses between trading partners.
4. **Winter** — all settlements lose food. Collapse from starvation, raids, or harsh
   winter → becomes Ruin → disperses population to nearby friendly settlements.
5. **Environment** — ruins near thriving settlements get reclaimed (→ Settlement or Port).
   Unreclaimed ruins → overtaken by Forest or fade to Plains.

## Key Domain Insights for Prediction

* **Ocean (10), Mountain (5):** Never change. Use p=0.96 for their class.
* **Forest (4):** Stable far from settlements. Near settlements: can be cleared. Reclaims ruins far from active settlements.
* **Plains/Empty (11, 0):** Near settlements (d < 3): high chance of colonisation. Far from settlements: stays empty.
* **Settlement (1):** ~55% survives, ~20% collapses to Ruin, ~12% develops Port.
* **Port (2):** ~50% keeps port, ~20% loses port but survives, ~18% collapses.
* **Ruin (3):** Near settlements: ~35% stays ruin, ~25% rebuilt as Settlement, ~20% Forest takes over. Far from settlements: ~45% becomes Forest.
* **Hidden parameters are IDENTICAL across all 5 seeds in a round.** Observations from any seed inform your model for all seeds.

## Budget Strategy (50 queries)

Recommended allocation for a 40×40 map:

```
Fase 1: Full kartdekning seed 0    →  9 queries  (3×3 grid of 15×15 tiles)
Fase 2: Full kartdekning seed 1    →  9 queries  (cross-seed validation)
Fase 3: Bosetningsfokus seed 2     →  3 queries  (center viewports on alive settlements)
Fase 4: Bosetningsfokus seed 3     →  3 queries
Fase 5: Bosetningsfokus seed 4     →  3 queries
Fase 6: High-uncertainty zones     → 10 queries  (repeat observations on dynamic cells)
Reserve                            →  3 queries
─────────────────────────────────────────────────
Total planned                      → 40 queries
```

Full coverage tiles for 40×40 with 15×15 viewports (9 tiles, 3×3 grid):

```python
tiles = [(x, y) for y in range(0, 40, 15) for x in range(0, 40, 15)]
# [(0,0),(15,0),(30,0),(0,15),(15,15),(30,15),(0,30),(15,30),(30,30)]
```

## Prediction Model Architecture

```
Initial terrain (free, full map)
        │
        ▼
build_prior(seed_idx)           ← domain knowledge from simulation mechanics
        │
        ▼
obs_counts accumulation         ← from simulate() calls
        │
        ▼
blend(empirical, prior)         ← weight = min(n_obs / 3.0, 1.0)
        │
        ▼
apply_floor(0.01) + renorm      ← CRITICAL: never 0.0
        │
        ▼
spatial_smoothing(sigma=1.2)    ← propagate info to unobserved neighbours
        │
        ▼
submit H×W×6 tensor
```

Observation accumulator:

```python
obs_counts = np.zeros((N_SEEDS, H, W, N_CLASS), dtype=np.float32)

# After each simulate() call:
grid = np.array(result["grid"])  # (vh, vw)
for dy in range(vh):
    for dx in range(vw):
        cls = TERRAIN_TO_CLASS[grid[dy, dx]]
        obs_counts[seed_idx, vy+dy, vx+dx, cls] += 1
```

Blending logic:

```python
# Observed cells: blend empirical + prior (trust empirical more with more obs)
weight    = min(n_obs / 3.0, 1.0)
pred[y,x] = weight * empirical + (1 - weight) * prior

# Unobserved cells: pure domain prior
pred[y,x] = prior[y,x]

# Always apply floor and renorm last
pred = np.maximum(pred, 0.01)
pred = pred / pred.sum(axis=-1, keepdims=True)
```

## File Structure (Recommended)

```
astar-island/
├── .env                    # AINM_TOKEN=your_jwt_here
├── CLAUDE.md               # this file
├── client.py               # session + auth + simulate + submit helpers
├── strategy.py             # sampling strategy and budget management
├── model.py                # prior builder + prediction model
├── pipeline.py             # main entry point — runs full round
├── analysis.py             # post-round ground truth comparison
└── data/
    ├── round_{id}_detail.json
    ├── obs_counts_round_{id}.npy    # (5, H, W, 6) accumulated observations
    ├── ground_truth_seed{i}.npy     # saved after round completes
    └── predictions_seed{i}.npy
```

## Quick Start for a New Round

```python
# 1. Load round
rounds  = session.get(f"{BASE}/astar-island/rounds").json()
active  = next(r for r in rounds if r["status"] == "active")
detail  = session.get(f"{BASE}/astar-island/rounds/{active['id']}").json()

# 2. Extract initial state
W, H    = detail["map_width"], detail["map_height"]
seeds   = detail["seeds_count"]
init    = np.array([s["grid"] for s in detail["initial_states"]])  # (5,H,W)

# 3. Observe
for vx, vy in tiles:
    result = simulate(seed_index=0, vx=vx, vy=vy)

# 4. Predict
for seed_idx in range(seeds):
    pred = build_prediction(seed_idx)   # → (H, W, 6), floor applied

# 5. Submit
for seed_idx in range(seeds):
    session.post(f"{BASE}/astar-island/submit", json={
        "round_id": active["id"],
        "seed_index": seed_idx,
        "prediction": pred.tolist()
    })
```

## Improvement Roadmap (Priority Order)

1. **Transition matrix** — estimate P(final_class | initial_class) from observations
2. **Distance-based settlement model** — logistic regression on distance + port features
3. **Post-round calibration** — use `/analysis` endpoint to tune priors between rounds
4. **Multi-observation variance** — observe same cell multiple times to estimate stochasticity
5. **Cross-seed parameter inference** — since hidden params are shared, pool all observations
   to infer global parameters, then apply per-seed
6. **Spatial GP / CNN model** — train on (initial_grid → final_distribution) pairs

## Error Reference

| Status | Endpoint        | Meaning                                     |
|--------|----------------|---------------------------------------------|
| 400    | simulate       | Round not active, or invalid seed_index     |
| 403    | any team ep    | Not on a team                               |
| 404    | rounds/{id}    | Round not found                             |
| 429    | simulate       | Budget exhausted (50/50) or rate limit      |
| 429    | submit         | Rate limit (max 2 req/sec)                  |
| 400    | submit         | Wrong tensor shape or probabilities ≠ 1.0   |

```bash
cd astar-island/
echo "AINM_TOKEN=din_token_her" > .env
claude  # Claude Code leser CLAUDE.md automatisk
```
