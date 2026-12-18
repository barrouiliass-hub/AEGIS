# AEGIS development roadmap

## Stable reference

v2.0.0 provides procedural wildfire simulation, three ground engines, multi-horizon risk prediction, traditional and coordinated dispatch, Monte Carlo planning, trained policy references, and a Panda3D command center. Its held-out results are the comparison point for future experiments. [Final benchmark](docs/AEGIS_2_BENCHMARK_REPORT.md)

## Planned milestones

The milestones below are proposals. Define experimental budgets and held-out terrain partitions before tuning. Report baseline comparisons, uncertainty, and negative results using the same scenario controls across arms.

| Milestone | Objective | Acceptance evidence |
| --- | --- | --- |
| A · Simulation and geography | Improve wildfire propagation and support optional real-world geographic inputs. | Add verification cases for wind, slope and fuel behavior. Import one openly licensed terrain fixture with documented provenance and coordinate handling. Keep procedural scenarios available offline and store a paired baseline report. |
| B · Autonomous agents and learning | Investigate stronger RL, heterogeneous responders, and Multi-Agent Reinforcement Learning. | Benchmark at least three training seeds on a reserved terrain set. Compare traditional, current PPO and new agents under matched resources. Record preservation, water, invalid actions and CPU cost. Promote a policy only against a preregistered acceptance rule. |
| C · Performance and experience | Reduce compute stalls and improve visualization, interaction and experiment dashboards. | Create a scripted benchmark on reference Intel Iris Xe or a documented equivalent. Measure median and tail latency, RSS and FPS before and after. Target 30 FPS for a defined live workload and check the dashboard against its underlying experiment records. |

Future work should run on CPU with free and open-source tooling. Include an offline path and reproducible budgets. Document hardware and software constraints for any experiment that needs more resources. See [proposed issues and labels](docs/GITHUB_BACKLOG.md).
