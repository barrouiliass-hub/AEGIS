# AEGIS final project report

AEGIS studies whether short-horizon wildfire risk helps reinforcement learning coordinate
three firefighting engines. It runs locally on CPU and renders a simulated 3D relief map
on Intel Iris Xe. Its evidence is restricted to an experimental synthetic wildfire system.

## Scientific result

On the same 32 reserved terrains, standard 65.02%, predictive 64.58%, traditional 72.92%. The paired predictive-minus-standard
difference was **-0.44 percentage points** (95% crossed-bootstrap interval
**[-2.60, +1.95]**). Evidence for a preservation benefit from the forecast remains
inconclusive. Both learned variants achieved greater mean preservation than feasible random
allocation on this sample and issued zero invalid commands. The traditional dispatcher
preserved more forest than either learned policy. Predictive PPO wetted more cells and
extinguished fewer cells than standard PPO on average.

There are two distinct successes: the learning stack trained and deployed the checkpoint
variants, and routing constraints eliminated invalid commands across the reserved episodes.
Neither result establishes improved preservation from adding predictive information.

## Architecture and data flow

The `Environment` owns independent terrain and fire RNG streams, authoritative grid arrays,
and all physical transitions. Burning neighbors contribute bounded probabilities derived
from wind, elevation, moisture and fuel. Agents update water, routes or targets before
the full grid ignition draw. Terrain and agents remain independent of Panda3D. The UI
reads detached historical or live snapshots. It renders one landscape in the interactive
paired comparison to preserve frame time.

Supervised training used 841,569 eligible cell observations grouped across 86 terrains.
Independent five-tick counterfactual branches disable further suppression and assume
constant weather. They preserve previous intervention state. Training and inference use
the same 34 current-state features and terrain-split partitions. Logistic Regression
was selected by validation AP and latency and retained its original fitted probabilities.
It has held-out AP 0.4695, Brier 0.004005,
and is the frozen predictor for both the risk overlay and predictive observation.

Both final policies use 384 normalized inputs and a shared 61-command executor. They
can dispatch a vehicle to suppress an active target, send it to wet a threatened healthy
cell, release it from an assignment, request refill or maintain allocations. A routed
stage and operational safety are evaluated against current state. The standard model
gets zero forecast fields. Maskable PPO samples from feasible options in training and
uses the mode of the same masked actor distribution at deployment. The critic and actor
run locally, and the inspector records the actual probability distribution and critic
estimate rather than generating explanations.

The base reward in `mission_reward` is
`−100ΔD/F −5ΔL/F −.0001ΔW −.0001T −.08I −.003A +5(1−D_end/F)E`.
Here `ΔD` is newly historically damaged forest, `ΔL` is fuel lost, `F` initial forest
cells, `ΔW` water use, `T` traveled grid steps, `I` invalid command, `A` assignment
replacement and `E` an episode-end indicator. It adds the shared threat potential
`γΦ(s′)−Φ(s)` with `Φ=−20Σp_i/F` using physical one-step hazards and zero terminal
potential. If the potential improves from −.4 to −.2, this contributes .202 at γ=.99.
Water and movement remain costs, and the scheme has no positive allowance per
extinguishment. See the learning guide for the derivation and examples.

## Execution and deliverables

Open `RUN_AEGIS.bat`, or run the following from the project root.

```powershell
.\.venv\Scripts\python.exe main.py --mode predictive_v3 --preset multiple --presentation
.\.venv\Scripts\python.exe -m pytest -q
```

Read the README for the exact training and reserved benchmark reproduction commands.
The project archive at `output/AEGIS_submission.zip` carries application source, pins,
the saved deployment models, original reference checkpoints, final evidence, reports
and launchers. Set up the local `.venv` from the lock file on a new machine. Large
regenerable sample data and replay buffers are excluded from the archive and retained
in the workspace. `PROJECT_DEFENSE_GUIDE.md` includes 48 questions and a presentation
explanation. `DEMO_SCRIPT.md` walks through a live mission and the experimental results.

## Limits and future experiments

The simulator's processes are simplified and uncalibrated, and its forecast horizon is
only five ticks. The short research budget and three training seeds limit generalization.
Candidate ranking within sectors is rule-based, and strategic action aggregation loses
fine spatial detail. A single benchmark comparison cannot establish real operational
benefit. Longer training, alternative prediction horizons, physical calibration and
additional independent final reserves are reasonable next experiments.

Engineering references: [Maskable PPO implementation](https://sb3-contrib.readthedocs.io/en/v2.7.1/modules/ppo_mask.html),
[invalid-action masking study](https://arxiv.org/abs/2006.14171), and
[SciPy shortest paths](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.dijkstra.html).
