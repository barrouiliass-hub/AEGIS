# Changelog

## v2.0.0

First stable public release of AEGIS under the MIT license.

- Procedural wildfire simulation with a native Panda3D command center, three autonomous firefighting vehicles, and scenario replay.
- Traditional dispatch, coordinated fleet allocation, arrival-aware interception, and bounded Monte Carlo planning.
- Trained 5-, 15-, and 30-tick ignition forecasts, expert behavior cloning, and CPU-only Maskable PPO, alongside historical controllers.
- Strategy Explorer for inspecting candidate plans, observed outcomes and learned outputs, plus synchronized controller comparisons.
- A paired benchmark of eleven controllers on 24 reserved terrains. Traditional and the hybrid each preserved 75.76% of the forest. The rollout planner used 23.2% less water with a 0.69-point reduction in preservation.
- Versioned model artifacts, synthetic data generation, regression tests, and classroom guides.
