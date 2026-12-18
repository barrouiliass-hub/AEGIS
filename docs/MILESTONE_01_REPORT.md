# Milestone 01 completion report

Date: 2026-12-05. Milestone 01 implementation and available integrated checks complete.
The remaining verification/physical-model limitations are explicit below. Milestone 02
is ready to begin; no machine learning model or trained controller is represented as done.

## Delivered
- Modular Python engine independent of graphics; validated configuration and fixed ticks.
- Seeded 40x40 forest, smooth hills/valleys, density/moisture/fuel fields, river, bridges,
  connected roads, three deployment positions and two reachable water stations.
- Eight-neighbor bounded stochastic fire with wind, moisture, fuel, density and slope;
  fuel decay, protected noncombustible cells, temporary suppression and persistent history.
- Three operational engines with A*, hazard replanning, water use, autonomous station
  return/refill, assignments, paths, statuses and actual suppression statistics.
- Competent greedy traditional baseline and no-intervention mode, both tested headlessly.
- Native interactive Panda3D application: batched forest, terrain, vehicles, stations,
  lighting, pooled animated flames/smoke, orbit/pan/zoom, selection and unit focus.
- Dark command center with start/pause/reset/step/rate, weather controls, seeded
  regeneration, manual ignition placement, mode switching, live metrics and event log.
- Bounded compressed history, detached historical inspection and saved recording viewer.
- Prediction and learned-policy Protocols; proposed five-step risk horizon, nine-sector
  observation and exact 34-action semantics documented without dummy AI outputs.
- Automated tests, reproducible environment pins, CLI, scripts and educational guides.

## Architecture and files
`aegis/simulation`: terrain, state, weather, fire_model, environment.
`aegis/agents`: pathfinding, firefighter, controller, baseline.
`aegis/visualization`: application, geometry, terrain_renderer, vehicle_renderer,
fire_renderer, camera, dashboard (vegetation batching lives in terrain_renderer).
`aegis/timeline`: recorder, replay. `aegis/evaluation`: metrics.
`aegis/prediction` and `aegis/reinforcement`: future contracts only.
Root: AGENTS.md, README.md, main.py, pyproject.toml, requirements.txt/full lock.
`config`: simulation, graphics and future-training settings. `tests/test_simulation.py`
holds regression/integration checks. `tools`: probe, extended benchmark and evidence
report assembly. `docs`: blueprint, technical/learning guides, log, validation and report.
All visible assets are original procedural geometry; no external asset downloads.

Key decisions: use available Python 3.12.16 with Panda3D 1.10.16; independent seeded
terrain/fire streams; array-authoritative synchronous updates; operational local autonomy
separate from allocation; JSON-native detached snapshots; fixed simulation ticks with
interpolated display positions; chunks and pooled effects for integrated graphics.

## Actual verification results
**45 automated tests passed**, zero failures/errors (13.92s JUnit).
Compileall passed. Two 2,000-step runs completed with dynamic weather/ignitions and a
bounded 300-state recorder. Headless rates: 157.6 ticks/s
without intervention, 156.0 traditional; process RSS about
50.1/49.2 MiB respectively at tick 2000.
Native-window Intel Iris Xe measurements: low 135.1, medium
66.2, high 56.8 mean FPS, with periodic engine updates.
These measurements are diagnostic, not publication-grade benchmarks. See
VALIDATION_REPORT.md for frame counts, p95, startup, memory, exact commands and caveats.
Screenshots: output/aegis_low.png, aegis_medium.png, aegis_high.png. GUI command
verification and visual review were executed; human mouse usability remains unverified.
The saved-history CLI was separately executed with tools/replay_check.py and passed
historical isolation, live restart and recording-order assertions in a native window.

## Run commands (PowerShell, repository root)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --quality low --seed 7
.\.venv\Scripts\python.exe main.py --headless --seed 42 --mode traditional --steps 200 --record output\mission.aegis
.\.venv\Scripts\python.exe main.py --replay output\mission.aegis
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py --graphics-check --onscreen --quality medium --frames 1800
.\.venv\Scripts\python.exe tools\benchmark.py
```
On this computer `.venv` already exists and is ready. The py launcher has no registered
Python; the initial venv was created using the available bundled Codex Python executable.
The installation line is for a fresh machine with Python registered; see README.

## Problems resolved and remaining limitations
Resolved native dependency download restrictions by approved retry; font/path errors,
PNG capture, packed-color channel swapping, offscreen input handling, damaged-tree
initialization, replay coordinate serialization and GUI startup moisture mutation.

The fire model is uncalibrated; spatial/wind/time units are abstract. River surfaces
follow stylized terrain. No vehicle collisions, steep-slope exclusion, vehicle damage,
ember spotting or fluid water model. The baseline searches at most 24 fire candidates
per available unit and is greedy. A unit caught by newly igniting terrain evacuates
on the next tick if a safe route exists; it waits if surrounded.
Effects are capped to quality pool size; metrics/simulation always include all fires.
Recording keeps the latest 300 states and repeats static arrays within compression.
Historical inspection cannot resume an old RNG state. Offline replay's Live starts a
fresh initial scenario rather than continuing history. No hours-long soak or human
pointer trial was completed. These are transparent prototype boundaries.

## Readiness for Milestone 02
Start from `Environment.step/reset`, Controller/Predictor/Policy contracts and the
action decoder. First define features and ignition-within-five-ticks labels under a
documented intervention policy; generate seed-separated training/validation/test data.
Implement Logistic Regression and Random Forest, then Gymnasium observation/action
validation, reward and CPU DQN. Keep operational safety/refill logic. Add real model
artifacts and evaluation before exposing new GUI modes. Preserve the working traditional
baseline; scientific multi-seed comparisons and presentation polish remain Milestone 03.
