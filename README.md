# AEGIS

**Predict the fire. Plan the response. Protect the forest.**

AEGIS (Autonomous Environmental Guard and Intervention System) is an interactive wildfire simulation and autonomous intervention research prototype. It lets you change conditions in a 3D forest, inspect how three firefighting vehicles respond, and compare classical dispatch, trained policies, and a Monte Carlo planner under matched scenarios.

<p align="center">
  <img src="output/m04b/forecast-and-fleet.png" alt="AEGIS native 3D forest with active wildfire, a 30-tick ignition risk overlay, and firefighting fleet telemetry" width="100%">
</p>

<table>
<tr>
<td width="50%"><img src="output/m04b/strategy-explorer.png" alt="Strategy Explorer with actual counterfactual rollout scores and vehicle orders"><br><strong>Strategy Explorer</strong> · Compare candidate plans and inspect the selected strategy.</td>
<td width="50%"><img src="output/m04b/paired-live.png" alt="Live comparison across three controllers sharing the same scenario"><br><strong>Live comparison</strong> · Follow matched runs in a single 3D viewport.</td>
</tr>
</table>

[Run AEGIS](#run-on-windows) · [Benchmark results](#benchmark-results) · [Classroom walkthrough](docs/DEMO_SCRIPT.md) · [Development roadmap](ROADMAP.md)

## What AEGIS does

- Generates terrain with elevation, vegetation, roads and water. A probabilistic grid simulates fire spread as fuel, moisture and wind change.
- Dispatches three autonomous engines to suppress fire or wet threatened areas. Vehicles use A* for operational navigation, replan around blocked terrain, and return to refill.
- Predicts ignition risk at 5, 15 and 30 ticks. The interface shows the forecast horizon, model, assumptions and simulation timestamp alongside the observed fire.
- Compares greedy traditional dispatch, coordinated allocation, Monte Carlo rollout planning, and learned DQN and Maskable PPO policies. The Strategy Explorer shows actual candidate objectives, actor probabilities, vehicle orders and subsequent outcomes.
- Supports interactive weather changes, manual ignitions, replay, and an offline benchmark center with paired results and uncertainty.

## System architecture

```mermaid
graph TD
    SIM["Environment simulation<br/>terrain, weather, fire grid"]
    FEATURES["Feature extraction<br/>34 present-state predictors"]
    RISK["Risk prediction<br/>5, 15 and 30 ticks"]
    DECISION["Strategic decision-making<br/>dispatch, allocation, rollout or policy"]
    VEHICLE["Autonomous vehicle execution<br/>navigation, suppression and refill"]
    EVAL["Performance evaluation<br/>matched scenarios and telemetry"]
    VIEW["Panda3D visualization<br/>3D map, explorer and replay"]

    SIM --> FEATURES
    FEATURES --> RISK
    RISK --> DECISION
    SIM --> DECISION
    DECISION --> VEHICLE
    VEHICLE --> SIM
    SIM --> EVAL
    SIM --> VIEW
    RISK --> VIEW
    DECISION --> VIEW
    EVAL --> VIEW
```

The simulation and controllers run independently of Panda3D. The UI renders state snapshots, and the headless entry point runs experiments without importing the graphics engine. See the [architecture guide](docs/AEGIS_SIMPLIFIED_ARCHITECTURE.md) and [core source guide](docs/CORE_CODE_GUIDE.md).

## How the controllers work

| Approach | AEGIS implementation and library role |
| --- | --- |
| Supervised learning | AEGIS generates ignition labels and trains scikit-learn Logistic Regression models for all three horizons. AEGIS also trains a compact strategy selector by cloning expert choices with PyTorch cross-entropy. |
| Reinforcement learning | AEGIS defines the Gymnasium environments, observations, rewards, candidate strategies and feasibility masks. Stable-Baselines3 supplies DQN and SB3 Contrib supplies Maskable PPO. All shipped policy weights were trained for AEGIS on CPU. |
| Classical algorithms | AEGIS implements greedy dispatch and operational A* pathfinding. Its coordinated planner builds a vehicle–target score matrix and uses SciPy's assignment solver to give available vehicles distinct targets. |
| Probabilistic planning | AEGIS simulates detached, eight-tick futures for feasible fleet plans. The planner compares sampled damage, water use and remaining ignition threat, then periodically replans from observed state. |

See the [model card](docs/MODEL_CARD.md), [hybrid intelligence guide](docs/HYBRID_INTELLIGENCE_GUIDE.md) and [three recorded decisions](docs/DECISION_WALKTHROUGH.md).

## Synthetic data

Each observation describes an eligible forest cell at a simulation tick. The **34 input features** comprise 10 local, terrain and weather values, eight neighborhood summaries and 16 directional fire indicators. The binary target is 1 if the cell ignites within the forecast horizon and 0 otherwise. A detached fire simulation generates labels under fixed weather and with no additional suppression. Entire terrain seeds are assigned to one partition to prevent neighboring observations from crossing the split.

| Forecast data | Training | Calibration | Validation | Test |
| --- | ---: | ---: | ---: | ---: |
| Original five-tick dataset | 469,092 · 48 terrains | 98,192 · 10 | 117,406 · 12 | 156,879 · 16 |
| Multi-horizon dataset | 223,510 · 32 terrains | — | 56,023 · 8 | 84,231 · 12 |

The original dataset contains **841,569** observations. The later evaluation uses **363,764** observations with separate binary labels at all three horizons. The shipped five-tick model comes from the original experiment. AEGIS fits the 15- and 30-tick models on the newer training split. See the [34-feature glossary and generation commands](docs/DATA_CARD.md).

## Benchmark results

Mean percentage of initially combustible forest left undamaged and nominal water used over **24 reserved terrains per controller**. Eleven controllers ran on matched scenarios with shared terrain, weather and ignition conditions. [Full benchmark report](docs/AEGIS_2_BENCHMARK_REPORT.md) · [Offline benchmark center](experiments/m04b/index.html)

| Controller | Forest preserved | Water used (model units) |
| --- | ---: | ---: |
| No intervention | 65.39% | 0.0 |
| **Traditional dispatch** | **75.76%** | 616.3 |
| Standard Maskable PPO | 66.91% | 243.0 |
| Predictive Maskable PPO | 65.71% | 233.7 |
| Monte Carlo rollout planner | 75.06% | 473.3 |
| Expert-cloned strategy selector | 75.76% | 616.3 |
| Hybrid Maskable PPO | 75.76% | 616.3 |

The hybrid tied traditional dispatch and chose its strategy in all 758 audited decisions. The rollout planner used **23.2% less water** and preserved **0.69 percentage points less forest** on average (paired 95% bootstrap interval −1.46 to −0.05). Traditional dispatch is the default. This comparison measures the added value of learned decisions against a competent baseline and makes the preservation–water trade-off visible.

## Run on Windows

Use 64-bit **Python 3.12**, the verified Windows release configuration. Open PowerShell in the repository directory. Installation contacts the package indexes. The application then runs locally with a CPU, requires no paid API, and can use integrated graphics for the interactive view.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\RUN_AEGIS_2.bat
```

| To try | Command |
| --- | --- |
| Recommended controller | `.\RUN_AEGIS_2.bat` |
| Rollout planner and Strategy Explorer | `.\.venv\Scripts\python.exe main.py --mode planner_v4 --preset multiple --quality low` |
| Trained hybrid policy | `.\.venv\Scripts\python.exe main.py --mode hybrid_v4 --preset wind` |
| Headless simulation | `.\.venv\Scripts\python.exe main.py --headless --mode traditional --seed 42 --steps 200` |
| Test suite | `.\.venv\Scripts\python.exe -m pytest -q` |
| Audit the two released strategy selectors | `.\.venv\Scripts\python.exe tools/m04_benchmark.py --audit` |

The controller menu also includes `none`, the original `dqn` and `predictive` DQN modes, `standard_v3` and `predictive_v3` Maskable PPO, `reference_v4`, `coordinated_v4`, `risk_v4`, `mixed_v4`, and `clone_v4`. View all options with `main.py --help`.

The window starts paused. Press **Space** to run or pause, or use **Step**. Press **H** for risk, **J** to change horizon, **E** for the Strategy Explorer, **L** to see vehicle routes, **C** for live comparisons, and **B** for measured benchmarks. Right-drag to orbit, middle-drag to pan, and scroll to zoom. The full paired experiment and data generation commands are in the [reproducibility guide](docs/REPRODUCIBILITY.md).

## Repository guide

| Path | Contents |
| --- | --- |
| [aegis/](aegis/) | Simulation, autonomous vehicles, prediction, learning and 3D application |
| [models/](models/) | Shipped predictors, versioned policy checkpoints and selection metadata |
| [tools/](tools/) and [lab.py](lab.py) | Dataset generation, training, benchmark and graphics checks |
| [data/](data/) and [experiments/](experiments/) | Dataset manifests, selected scientific records and offline figures |
| [tests/](tests/) | Headless regression tests |
| [docs/](docs/) and [learning_examples/](learning_examples/) | Technical guides, reports and executable teaching examples |

## Scope and limitations

AEGIS is an educational research prototype with a synthetic wildfire model. The experiment measures behavior in the simulated environment. Real emergency operations require separately validated models, data and procedures. Some rollout decisions pause rendering, and the current learned policies show no advantage over traditional dispatch on the final reserve. See the [final report](docs/AEGIS_2_FINAL_REPORT.md) and [validation report](docs/AEGIS_2_VALIDATION_REPORT.md).

## Author

**Iliass Barrou**

Artificial Intelligence & Data Science Engineering Student

[Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [MIT license](LICENSE) · [Third-party acknowledgments](THIRD_PARTY_NOTICES.md)
