# AEGIS algorithm cheat sheet

The 2.0 strategy layer uses matched vehicle–target assignment, five executable candidate
slots, eight-tick detached rollouts, masked expert cross entropy, and Maskable PPO.
See `HYBRID_INTELLIGENCE_GUIDE.md` for equations, variables and worked numerical examples.

| Concept | Equation or rule | Implementation |
| --- | --- | --- |
| Local fire probability | `pᵢ = 1 − ∏ⱼ(1 − qⱼᵢ)`, with burning neighbor hazards `qⱼᵢ` | `fire_model.ignition_probabilities` |
| Stochastic transition | `Uᵢ < pᵢ`, where each `Uᵢ` is a uniform draw | `fire_model.step`, synchronous state updates |
| Navigation | Edge cost `1 + .15 |Δz|`, Manhattan heuristic for A* | `pathfinding.astar`, SciPy Dijkstra for all strategic stage costs |
| Counterfactual label | `yᵢ = 1` if eligible cell `i` ignites during ticks `t+1…t+5` without further suppression | `dataset.future_labels` |
| Logistic probability | `σ(wᵀx+b)` with standardized current features `x` | `prediction/models.py`, selected Milestone 02 predictor |
| Forest probability | Mean of the 64 trees' terminal-leaf class probabilities | `RandomForestClassifier`, comparison only |
| Precision and recall | `TP/(TP+FP)` and `TP/(TP+FN)`, `F1=2PR/(P+R)` | `models.metrics` |
| Probability error | Brier `mean((pᵢ−yᵢ)²)` | Held-out prediction artifacts |
| DQN | `y=r+γ maxₐ Q_target(s′,a)` | Historical DQN plus revised DQN probe |
| Action mask | `π(a|s)=exp(zₐ)/Σ_feasible exp(zⱼ)` over feasible actions, zero elsewhere | `ActionOptions`, `MaskablePPO` |
| Actor/critic | Actor samples or ranks actions. Critic estimates `V(s)` in reward units | `final_policy.FinalController` |
| Generalized advantage | `δₜ=rₜ+γV(sₜ₊₁)−V(sₜ)`, `Aₜ=Σₖ(γλ)ᵏδₜ₊ₖ` | PPO rollout, `γ=.99`, `λ=.95` |
| PPO clipping | `min(ρA,clip(ρ,1−ε,1+ε)A)`, `ρ=π_new/π_old`, `ε=.2` | sb3-contrib optimization |
| Threat shaping | `γΦ(s′)−Φ(s)`, `Φ=−20 Σᵢpᵢ/F`, zero terminal potential | `mission.threat` and `mission_reward` |
| Preservation | `1−D/F`, `D` historically ignited forest cells, `F` initial forest cells | `evaluation.metrics`, final benchmark |
| Uncertainty | Resample paired training-seed rows and terrain columns, take 2.5/97.5 percentiles | `m03_benchmark.paired_summary` |

Strategic action indices retain 0–26 for suppress, 27–29 for refill, 30–32 for hold and
33 for maintain. Indices 34–60 request interception in a sector. For target commands,
use `unit=(a−offset)//9` and `sector=(a−offset)%9`, using offset 0 or 34 as appropriate.
Forecast values inform the predictive actor. The mask and physical execution are shared.
