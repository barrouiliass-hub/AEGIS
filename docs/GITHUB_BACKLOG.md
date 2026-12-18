# GitHub publication backlog

Proposed repository name **AEGIS**.

> AI-powered wildfire simulation featuring autonomous agents, multi-horizon risk prediction, reinforcement learning, and Monte Carlo planning.

**Topics** · `artificial-intelligence` · `machine-learning` · `reinforcement-learning` · `autonomous-agents` · `wildfire-simulation` · `monte-carlo` · `python` · `panda3d` · `pathfinding` · `simulation` · `data-science`

## Suggested labels

| Name | Color | Use |
| --- | --- | --- |
| `simulation` | `b45309` | Fire, terrain and physical behavior |
| `geospatial` | `047857` | Geographic data, coordinates and provenance |
| `agents` | `1d4ed8` | Dispatch, roles and operational behavior |
| `learning` | `6d28d9` | Forecasts, training and learned controllers |
| `evaluation` | `0e7490` | Metrics, experiments and reproducibility |
| `visualization` | `be185d` | Panda3D interface and research displays |
| `performance` | `92400e` | CPU, memory and frame latency |
| `documentation` | `334155` | Readme, guides and project documentation |

## Issue drafts

| Milestone | Title | Labels | Acceptance criteria |
| --- | --- | --- | --- |
| A | Evaluate a wind- and slope-aware fire model | simulation, evaluation | Add deterministic slope and wind checks, preserve the current simulator as a comparator, and report paired results across a predeclared stress suite. |
| A | Prototype an offline terrain importer | geospatial, simulation | Load one openly licensed fixture with attribution, document coordinate and resampling choices, and verify road, water and elevation masks through a headless run. |
| B | Benchmark a revised reinforcement learning strategy | learning, evaluation | Record at least three training seeds, validation and held-out results, CPU time, resource use and the paired comparison with traditional dispatch and v2.0.0 PPO. |
| B | Compare two responder types under matched resources | agents, evaluation | Specify two distinct capabilities, test routing and resource safety, and compare against homogeneous engines under a documented resource budget. |
| B | Evaluate multi-agent reinforcement learning | agents, learning, evaluation | Test a CPU-bounded multi-agent method against centralized policies using common seeds, and report both performance and coordination failures. |
| C | Add efficient experimental dashboards | visualization, evaluation | Build an offline comparison driven by stored records and verify that summary values and confidence intervals match the benchmark JSON. |
| C | Reduce synchronous planning stalls | performance, evaluation | Record reference and optimized P95/P99 frame time, plan latency and RSS on a fixed native scenario. Show repeatable improvement and verify matched decisions. |
| C | Improve visualization and classroom usability | visualization, documentation | Verify legible overlay and vehicle information, document the keyboard and mouse workflow, and capture it on two representative window sizes. |

Create these issues and the three milestones after publication approval. Release notes can start from the [v2.0.0 changelog](../CHANGELOG.md).
