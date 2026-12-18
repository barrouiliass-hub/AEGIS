# Project file map

## AEGIS 2.0 additions

`prediction/horizons.py` loads the 5/15/30-tick models. `agents/fleet.py` builds and
scores fleet plans. `agents/fleet_controller.py` dispatches, arbitrates and logs.
`reinforcement/hybrid.py` exposes the strategy environment and masked learned policy.
`visualization/strategy_explorer.py` displays the saved decision evidence. `tools/m04_*`
run training, evaluation, reporting and graphics checks. See `CORE_CODE_GUIDE.md` for
the important inputs, outputs and execution order.

| File or package | What to follow |
| --- | --- |
| `main.py`, `RUN_AEGIS.bat` | Startup, preset configuration, GUI or headless ticks and replay |
| `aegis/config.py`, `aegis/simulation/presets.py` | Data validation, controller IDs and six reproducible demos |
| `aegis/simulation/environment.py` | Authoritative state, terrain/fire RNG separation and tick ordering |
| `aegis/simulation/terrain.py`, `state.py`, `fire_model.py` | Initial arrays, fire states, synchronous ignition and fuel updates |
| `aegis/agents/baseline.py` | Competent rule-based allocation |
| `aegis/agents/firefighter.py`, `pathfinding.py` | Safe execution, travel, replanning, refill, suppress and wetting |
| `aegis/prediction/dataset.py`, `features.py`, `models.py`, `service.py` | Detached future labels, shared 34-column schema, fitted predictors and cached probabilities |
| `aegis/reinforcement/options.py` | Versioned feasible commands, Dijkstra, execution and 384-value features |
| `aegis/reinforcement/mission.py` | Gymnasium wrapper, paired schedules, reward, outcomes and measurements |
| `aegis/reinforcement/final_policy.py` | Validated saved model, policy distribution, inspector and deployment |
| `aegis/reinforcement/{deployment,gym_env,training,strategic}.py` | Preserved Milestone 02 inference and training |
| `aegis/visualization/application.py` | Scene ownership, input, synchronized comparison, forecast scheduling and replay |
| `aegis/visualization/{dashboard,ai_overlay,tactical,benchmark_view}.py` | Mission/presentation UI and actual scientific overlays |
| `aegis/visualization/{terrain_renderer,geometry,fire_renderer,vehicle_renderer}.py` | Procedural scene meshes, fire/smoke and labelled vehicles |
| `aegis/timeline/recorder.py` | Bounded compressed snapshots and detached historical access |
| `tools/m03_diagnose.py`, `tools/m03_train.py`, `tools/m03_benchmark.py` | Original policy diagnosis, versioned training and frozen validation selection |
| `tools/m03_results.py`, `tools/m03_graphics.py` | Real plots, offline benchmark view and native scripted evidence |
| `tests/test_milestone03.py` | Mask/execution, real PPO fit, reward, wetting, data partitions, presets and statistical tests |
| `models/m03/deployment.json` | Deployed checkpoint paths, digests, policy schemas and training identity |
| `experiments/m03/` | Candidate and final run evidence, saved comparison, plots and HTML |

The main flow is `Application.advance → Environment.step → policy selection → vehicle
ticks → wildfire transition → snapshot → rendering`. Gymnasium executes the same
vehicle/fire transitions headlessly. The rendering code reads observations from snapshots.
