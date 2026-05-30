# 3D UAV Detailed Route Planning Experimental Prototype

Research prototype for detailed 3D UAV route generation in communication-denied environments.

## Description

This prototype implements detailed geometric route generation for UAV mission execution based on a predefined high-level connectivity-aware route.

**Implemented functionality:**
- 3D A* path planning
- 3D RRT* path planning
- segment-by-segment detailed route generation
- runtime measurement
- trajectory visualization

**Input:**
- predefined high-level route with reconnection points

**Output:**
- detailed executable 3D UAV trajectories
- per-segment runtime statistics
- visualization results

## Structure

```
myresults/
├── README.md
├── requirements.txt
├── run_experiment.py      ← main experiment script
├── make_plots.py          ← generates PNG comparison charts
├── astar_3d.py            ← 3D A* algorithm
├── rrt_star.py            ← RRT* algorithm
├── test/                  ← input data (provided separately by user)
│   ├── map/
│   │   ├── dangerous_environment.json
│   │   └── wifi_connection_map.json
│   ├── v1/
│   │   ├── route_sampled_points.json
│   │   └── uav_cod_cost_config.json
│   ├── v3/  (same structure)
│   ├── v4/  (same structure)
│   └── v5/  (same structure)
└── results/               ← generated outputs
    ├── v1/
    │   ├── 3D/
    │   │   ├── detailed_route_3d_astar.json
    │   │   └── detailed_route_3d_rrt.json
    │   └── comparison_3d_routes_v1.png
    ├── v3/  (same structure)
    ├── v4/  (same structure)
    └── v5/  (same structure)
```

## Run

```bash
pip install -r requirements.txt

# Step 1 — build detailed routes (~5–10 min, RRT* is slow)
python run_experiment.py

# Step 2 — generate PNG comparison charts (~30 sec)
python make_plots.py
```

> If `results/` already contains JSON files, Step 1 can be skipped —
> run `make_plots.py` directly to regenerate the charts.

> **Note:** Input data (`test/` folder) must be placed in the project root manually.
> The folder is not included in the repository.

## Parameters

| Parameter | A* | RRT* |
|---|---|---|
| Grid resolution | 1 cell/unit | continuous |
| Neighborhood | 26-connected | step_size=1.5 |
| Environment | 100×100×20 cells | same |
| Iterations | — | 2500 (retry 5000) |
| Goal sample rate | — | 0.3 |
| Goal threshold | — | 3.0 cells |
| Seed | 42 | 42 / 7 (retry) |

## Results Summary

| Version | Route | A* Total(s) | A* Segs | RRT* Total(s) | RRT* Segs |
|---|---|---|---|---|---|
| V1 | S→RP_057→RP_058→RP_101→RP_029→RP_022→RP_045→G | 0.593 | 7/7 | 35.6 | 7/7 |
| V3 | S→RP_058→RP_101→RP_022→RP_046→G | 0.829 | 5/5 | 63.9 | 5/5 |
| V4 | S→RP_058→RP_101→RP_022→RP_046→G | 0.911 | 5/5 | 64.8 | 5/5 |
| V5 | S→RP_064→RP_062→RP_102→RP_024→RP_046→RP_038→RP_039→G | 0.522 | 8/8 | 46.0 | 8/8 |

All segments succeeded (100%) for both algorithms across all versions.

## Notes

- **Obstacle snapping**: RP points whose coordinates fall inside an obstacle cell
  are automatically snapped to the nearest free cell (≤8 cell radius).
- **RRT* retry**: if the first attempt (2500 iterations) fails, a second attempt
  runs with 5000 iterations and seed=7.
- **Point coordinates**: grid cells [x, y, z]; first/last point of each segment
  is set exactly to the RP/S/G coordinates from the source files.
- **RRT* is stochastic**: runtime may vary between runs (~35–65 s per version).
  3D A* is deterministic — results are always identical.

## Author

**Maksym Mitkov**

Contribution: Implementation of detailed 3D routing algorithms, experimental evaluation, and visualization.

## Research Context

Developed as part of collaborative research on connectivity-aware UAV path planning in communication-denied environments.
