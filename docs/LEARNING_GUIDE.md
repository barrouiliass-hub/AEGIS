# AEGIS learning and defense guide

Start with `AEGIS_SIMPLIFIED_ARCHITECTURE.md`, then use `HYBRID_INTELLIGENCE_GUIDE.md`
and the standalone `learning_examples` for the AEGIS 2.0 algorithms. The original
DQN and PPO chapters remain useful for understanding the historical controls.

## Final milestone additions

### Feasibility and action masking

Prerequisites are discrete actions, shortest paths and categorical probability. The old
agent could give a high score to a command that it could never execute. For state `s`,
`ActionOptions` computes `M(s,a)∈{0,1}` and keeps Maintain available. The actor's
probability for each valid action is `exp(z_a)/Σ_{j:M(s,j)=1} exp(z_j)`, where `z` is the
vector of logits. Invalid actions have zero probability. With logits `[0,1,2]` and mask
`[1,0,1]`, probabilities are about `[.119,0,.881]`. PPO uses this distribution during
sampling, scoring and inference. Candidate routing uses present physical state and
cannot inject predictor information into the standard model. A mask limits options,
while the actor still chooses among suppress, intercept, refill, hold and maintain.
Ask how a path can later become unsafe. It can ignite after the decision, so the
operational state machine checks each waypoint and replans before entering it.

### Actor-critic, policy gradient and PPO

Prerequisites are conditional probability, expected return, gradient descent and neural
networks. The actor `πθ(a|s)` is a distribution with trainable parameters θ, and the
critic `Vψ(s)` estimates discounted return with parameters ψ. The policy gradient weights
`∇θ log πθ(a|s)` by advantage `A`, the improvement over the critic's expectation. For
return 4 and predicted value 2.5 the sampled advantage is 1.5 before GAE adjustment.
PPO improves its surrogate using the ratio `ρ=π_new/π_old` for a sampled feasible action.
It maximizes `min(ρA, clip(ρ,1−ε,1+ε)A)`. With positive `A=2`, `ε=.2`, and probability
increasing from .2 to .3, the ratio is 1.5 and the clipped contribution is 2.4 rather
than 3. This discourages large changes on one rollout. PPO collects 512 on-policy
decisions and runs five update passes. Entropy `−Σp log p` encourages exploration over
feasible actions, using coefficient .025 here. PPO leaves no replay buffer to resume.
Ask why the display gives probabilities instead of Q values. The learned actor outputs a
distribution directly, and the separate critic estimates the whole state's expected return.

### Generalized advantage estimation

Learn the Bellman residual before GAE. For a transition at decision `t`, define
`δ_t = r_t + γV(s_{t+1}) − V(s_t)`. GAE calculates `A_t = Σ_k(γλ)^k δ_{t+k}` within a
rollout. The reward `r_t` spans several physical ticks, γ=.99 discounts a decision, and
λ=.95 controls dependence on later residuals. With `δ_t=.3, δ_{t+1}=.2`, those two
contributions total `.3+.99×.95×.2=.4881`. The approach trades bias against variation
from long Monte Carlo outcomes. AEGIS relies on SB3 Contrib for rollouts and GAE.
Ask what happens to the target when the final mission state is reached. A real terminal
state ends bootstrapping, while the library handles a time limit as truncation.

### Reward and curriculum

Prerequisites are discounted sums and state transitions. The base reward penalizes
new damage, fuel loss, water, travel, invalid choices and replacement of active
assignments. It adds forest preservation at episode end. `mission_reward` also adds
`γΦ(s′)−Φ(s)`, where `Φ(s)=−20 Σp_i(s)/F`, `p_i` is the simulator's current one-step
cell hazard, and `F` is the original forest count. The learned five-step predictor
has no role in this shared term. If Φ rises from −.4 to −.2, the shaped addition is
`.99×(−.2)−(−.4)=.202`. The discounted sum telescopes, with terminal Φ set to zero.
This algebra concerns the episodic reward and does not prove optimality for a partially
observed, approximate policy. Wetting uses water and has no standalone positive bonus.
The curriculum eases early exploration through single-fire examples, then uses full
episodes for subsequent training. The candidate experiment compares equal budgets.
Ask whether any easy episodes entered final comparison. The final run uses the frozen
full protocol on separately reserved terrain keys.

### Paired benchmarking across training seeds

Prerequisites are sampling, experimental controls and percentages. `m03_benchmark.py`
uses one matrix for each final controller, with independent training seeds as rows
and paired terrain scenarios as columns. An entry is the forest preservation fraction
at mission end. If paired entries are .65 and .68, their difference is .03, or three
percentage points. The overall estimator is the mean of the difference matrix. The
crossed bootstrap resamples row and column indices, always pairing both controllers,
and reports the 2.5th and 97.5th percentiles. Fire ticks are serially dependent and
never count as replicate samples. Three training seeds still limit precision, and a
small interval in this simulator could not establish validity under actual weather.
Ask whether a live demo proves the benchmark result. It illustrates a trajectory and
cannot replace the saved reserved paired comparison.

Read in order: state, cellular automata, stochastic spread, randomness, terrain/meshes,
navigation/agents, allocation, clocks and experiments. All concepts below are implemented
in Milestone 01 unless explicitly labeled future. Open the referenced function beside
each explanation, then change one parameter in a seeded headless run and compare outputs.
The equations describe this prototype, not experimentally validated wildfire physics.

## 1. State management
**Problem/prerequisites:** Many components must agree on which cells burn. Understand
arrays, references and enumerations. **Intuition:** The environment is the ledger;
the renderer is a view of that ledger. **Formal definition:** Let S_t be all environmental
arrays, weather and vehicle records at integer time t. A transition F gives
S_(t+1)=F(S_t,a_t,ξ_t), where a_t is the chosen intervention and ξ_t is a random sample.
Every mutable variable needed by transitions belongs to the engine.
**Example:** A unit removes .56 intensity from a .65 fire: .09 remains, so it still
burns. A second operation can extinguish it without resetting its burn-history bit.
**Why/implementation:** Explicit state prevents GUI entities from silently changing
scientific results. See `simulation/state.py`, `environment.py:snapshot()` and
`timeline/recorder.py:get()`. Snapshots copy arrays/lists and are serialized independently.
**Limits/alternatives:** Full snapshots cost more than event sourcing or immutable deltas.
**Defense:** “Can inspecting history change live fuel?” No: decoding creates detached
lists; tests mutate a historical copy and assert the live fuel remains unchanged.

## 2. Cellular automata
**Problem/prerequisites:** Simulate local spread across an entire forest. Know a grid,
discrete time and a finite set. **Intuition:** Each cell updates using its neighbors,
like a landscape of interacting small machines. **Formal definition:** For cell i,
s_i(t+1)=f(s_i(t),{s_j(t):j∈N(i)},e_i,u_i), where s is status, N(i) is the eight-cell
Moore neighborhood, e_i contains environmental features and u_i is suppression.
**Example:** A burning cell at (10,10) can influence rows 9–11 and columns 9–11 during
one spread tick. It cannot immediately light (10,12) through a newly ignited neighbor.
**Why/implementation:** Local array operations are inexpensive and interpretable on
CPU. `simulation/fire_model.py:step()` computes new ignitions before writing status.
**Limits/alternatives:** Directional grid artifacts and coarse resolution remain;
hexagonal grids, continuous fronts or PDE models offer different tradeoffs.
**Defense:** “Why synchronous?” Updating in-place cell-by-cell would let the scan order
change how far a fire travels in one step. Tests bound one-tick spread to adjacent cells.

## 3. Probabilistic wildfire propagation
**Problem/prerequisites:** Identical neighboring fires need not always ignite a cell.
Know probability, independence assumptions, vectors and exponentials. **Intuition:**
Dry dense uphill vegetation downwind receives a larger ignition hazard.
**Formal model:** For burning source j and healthy target i,
q_ji=clip(β I_j D_i F_i (1-M_i)^1.5 W_ji H_ji / d_ji,0,.95),
W_ji=exp(clip(.12 v cos θ_ji,-2,2)),
H_ji=exp(clip(.25(z_i-z_j)/d_ji,-1,1)),
p_i=1-∏_(j∈N(i))(1-q_ji).
β is spread rate; I intensity; D density; F remaining fuel; M moisture; v wind strength;
θ is the angle between wind and source-to-target displacement; z elevation; d is
neighbor distance (1 or √2); clip bounds its argument. The product assumes independent
neighbor opportunities conditional on the current state.
**Example:** Two neighbor hazards .2 and .3 yield 1-(.8×.7)=.44, not .50. With M=1,
the drying factor is zero and no new ignition occurs. A uniform sample U<p_i ignites.
**Why/implementation:** Bounded, understandable feature effects support later synthetic
data. See `fire_model.py:ignition_probabilities()`. Nonforest and protected cells get p=0.
**Limits/alternatives:** Coefficients, units and independence are heuristic; no spotting,
radiation, convection or calibrated fuel classes. Physics models require validation.
**Defense:** “Is this scientifically accurate?” It is a reproducible experimental
environment with plausible qualitative responses, not a validated forecast.

## 4. Pseudorandom number generation
**Problem/prerequisites:** Sample stochastic outcomes repeatedly and efficiently. Know
deterministic functions, integer state and uniform probabilities. **Intuition:** A PRNG
is a deterministic machine producing a sequence that behaves statistically like chance.
**Formal definition:** x_(k+1)=G(x_k), u_k=H(x_k)∈[0,1), where x is internal generator
state, G the recurrence and H a mapping to a sample. Ignition indicator B_i=1[u_i<p_i]
has Bernoulli parameter p_i under ideal uniform sampling.
**Example:** For p=.4, u=.12 ignites and u=.81 does not. Reusing the same generator state
repeats the same decisions. **Why/implementation:** NumPy default_rng supplies CPU
sampling; `Environment.rng` is the only fire RNG. Terrain and visual variation have
different Generators. No custom, weak random generator is invented.
**Limits/alternatives:** PRNGs are not true entropy and are unsuitable for cryptographic
secrets. This project needs reproducibility, not cryptographic unpredictability.
**Defense:** “Why not random draws inside rendering?” Different frame rates would consume
different numbers of draws and contaminate the fire sequence.

## 5. Reproducibility and seeds
**Problem/prerequisites:** Debug and fairly compare modes. Understand PRNG state and
configuration. **Intuition:** A seed identifies the starting point of a repeatable
random experiment. **Formal statement:** With fixed configuration C, seed s and command
sequence A, a deterministic implementation produces trajectory T(C,s,A). Resetting all
relevant state reproduces T; reusing s alone while changing A does not.
**Example:** Compare none/traditional on seed 42, moisture .22, the same initial fire,
and the same weather changes at tick 10. Both begin with identical terrain and fire RNG
streams, though intervention makes subsequent physical trajectories diverge.
**Why/implementation:** `SeedSequence(seed).spawn(2)` separates terrain and fire streams
in `environment.py:reset()`. Controller ties are deterministic. Tests compare complete
snapshots after scripted runs, not only aggregate counts.
**Limits/alternatives:** Exact cross-version floating-point/NumPy replay is not promised.
The snapshot archive omits RNG state and therefore is not a continuation checkpoint.
**Defense:** “Does one favorable seed prove superiority?” No. Use many paired seeds,
uncertainty intervals and held-out scenarios; this belongs to Milestone 03.

## 6. Procedural terrain generation
**Problem/prerequisites:** Create many maps locally without datasets. Know functions,
2D coordinates, exponentials and random sampling. **Intuition:** Add smooth hills at
random positions, then carve a repeatable river and access network.
**Equation:** z(x,y)=Σ_k A_k exp(-((x-cx_k)^2+(y-cy_k)^2)/(2σ_k²))
+ .25 sin(18x)cos(14y), followed by normalization. x,y are normalized map coordinates;
A is hill amplitude, (cx,cy) its center, σ width, k enumerates nine hills and z elevation.
**Example:** A hill A=4, σ=.1 contributes 4 at its center and about 2.43 at distance .1.
Summing hills gives valleys and ridges without hand-authored meshes.
**Why/implementation:** `terrain.py:generate()` produces co-shaped arrays; roads guarantee
station/deployment access. This makes local scenario generation cheap and seedable.
**Limits/alternatives:** Rivers follow a sinusoidal corridor and roads cut across relief;
no drainage/erosion/road grading. Perlin noise, hydraulic erosion or GIS maps are options.
**Defense:** “How do you prevent inaccessible starting vehicles?” All start on the same
connected road network as stations; tests run A* to both stations at multiple sizes.

## 7. Three-dimensional meshes
**Problem/prerequisites:** Turn elevations and procedural models into visible geometry.
Know vectors, triangles, normals and color. **Intuition:** A surface is a connected
collection of tiny triangles sent to the GPU in a batch.
**Formal definition:** A mesh M=(V,F) has vertex positions V and indexed triangular faces
F. For triangle vertices a,b,c, n=((b-a)×(c-a))/||(b-a)×(c-a)|| is the face normal; ×
denotes cross product, || || length. Normal orientation influences lighting.
**Example:** A 40×40 height field has 39×39 patches and 3,042 ground triangles. Each patch
is split on a consistent diagonal. Trees use several cone rings and small trunks.
**Why/implementation:** `visualization/geometry.py:Mesh` writes positions, normals and
float RGBA colors. `Landscape` batches forest into 5×5-cell chunks to reduce scene nodes.
**Limits/alternatives:** Duplicate triangle vertices favor simple flat shading over
memory efficiency. Indexed shared smooth normals and hardware instancing could improve
quality/performance later. **Defense:** “Why not one entity per tree?” Thousands of
independent transforms/draw calls add CPU overhead; aggregation reduces that overhead.

## 8. Coordinate systems
**Problem/prerequisites:** Align simulation, rendering and mouse picking. Know array
indices, vectors and interpolation. **Intuition:** A row is a north/south map coordinate,
not screen pixels. **Mapping:** (r,c)↦(x,y,z)=(c,r,h(c,r)), where r is row, c column and h
is piecewise triangular interpolation of elevation. Display projection then maps world
coordinates into screen coordinates via camera transforms.
**Example:** Cell (14,12) is displayed at X=12,Y=14. A point halfway along an edge with
endpoint elevations 2 and 4 has elevation 3. Mouse rays are transformed from camera to
world coordinates before comparing against h.
**Why/implementation:** A single convention avoids transposed fire/vehicle positions.
`Landscape.height()` and `Application.pick()` reuse the same mesh surface.
**Limits/alternatives:** A vertical height field cannot represent caves or overhangs.
Ray marching is approximate; an acceleration structure and triangle intersection would
be more precise. **Defense:** “Why not bilinear height?” The renderer's two triangles
are piecewise planar; bilinear interpolation can disagree with the displayed surface.

## 9. Autonomous agents
**Problem/prerequisites:** Make vehicles carry out objectives without manual waypoint
commands. Know state machines and decision rules. **Intuition:** Each vehicle follows
an operational checklist and responds to changing conditions.
**Formal definition:** A finite-state machine has states Q, inputs Σ and transition
δ:Q×Σ→Q. AEGIS Q includes Idle, Navigating, Suppressing, Returning, Refilling and
Replanning. Inputs include water level, target status, current location and blocked path.
**Example:** Navigating→Suppressing when distance<=2; water<=10 triggers Returning;
arrival triggers Refilling; four 25-unit refill ticks restore an empty 100-unit tank.
**Why/implementation:** `Firefighter.tick()` makes behavior inspectable and testable.
Water use and successful suppression are accumulated from real operations.
**Limits/alternatives:** No traffic collisions, mechanical failures or learned local
policies. Behavior trees and planning systems could scale richer operational choices.
**Defense:** “Are these trained reinforcement-learning agents?” No. They are autonomous
rule-based operational agents using A*, independent of future learned allocation.

## 10. A* pathfinding
**Problem/prerequisites:** Find safe routes around water and fire. Know graphs, priority
queues and shortest paths. **Intuition:** Expand promising locations while remembering
the cheapest route found so far. **Equation:** f(n)=g(n)+h(n), where g is accumulated
start-to-node cost, h estimated remaining cost and f queue priority. Each edge costs
1+.15|z_next-z_current|. The frontier pops minimum f and relaxes neighbors.
**Example:** A straight route crossing a water wall is invalid; A* detours around its
open endpoint. On a clear flat grid from (1,1) to (3,4), cost is five cardinal moves.
**Why/implementation:** `agents/pathfinding.py:astar()` gives optimal paths for the
specified static cost map with this consistent heuristic. Units validate the next
waypoint again because the map can change after planning.
**Limits/alternatives:** Repeated A* may be expensive in larger maps. Dijkstra, flow
fields and incremental D* methods trade preprocessing, generality and update cost.
**Defense:** “What happens if no path exists?” None is returned; assignments are cleared
and the unit replans/waits rather than walking through a blocked cell.

## 11. Heuristic functions
**Problem/prerequisites:** Guide A* efficiently without losing optimality. Know triangle
inequality and lower bounds. **Intuition:** Estimate the distance to the target while
ignoring obstacles that can only make the actual route longer.
**Definition:** h(r,c)=|r-r_goal|+|c-c_goal| is Manhattan distance. Admissibility means
h(n)<=h*(n), the true cheapest remaining cost. Consistency means
h(n)<=cost(n,m)+h(m) for every allowed edge n→m.
**Example:** From (2,2) to (5,6), h=3+4=7. A detour or hill can increase actual cost;
it cannot make seven necessary cardinal moves cost less than seven.
**Why/implementation:** Each AEGIS edge costs at least one and moves a single row or
column, establishing both properties. See the local heuristic in `astar()`.
**Limits/alternatives:** Manhattan is inappropriate for cheap diagonal movement; use
octile distance or a compatible Euclidean lower bound in that model.
**Defense:** “Could multiplying h by two be faster?” Possibly, but it can overestimate
and sacrifice shortest-path guarantees; this baseline does not do that.

## 12. Resource allocation
**Problem/prerequisites:** Three vehicles cannot cover every fire. Know constrained
choices, greedy algorithms and distances. **Intuition:** Reserve a useful reachable
objective for each unit while respecting water and existing work.
**Score:** priority(i,j)=d_Manhattan(vehicle_i,fire_j)/(.5+I_j). i indexes vehicles,
j indexes candidate fire cells and I is current intensity. Lower scores are preferred;
reachability and staging are hard feasibility checks, not implied by the score.
**Example:** A fire at distance 6, intensity 1 scores 4; distance 5, intensity .5 scores
5. The stronger fire can take priority even though it is farther away. Once reserved,
the next unit considers a different target.
**Why/implementation:** `TraditionalController.assign()` is interpretable, competent
and cheap enough for the small grid. Low-water units refill before new assignments.
**Limits/alternatives:** Greedy allocation is not a global optimum; only 24 candidates
per unit are searched. Hungarian assignment, integer programming or future DQN can be
compared fairly. **Defense:** “Why preserve an objective?” Constant switching wastes
travel; existing assignments stay valid until extinguished, blocked or interrupted.

## 13. Simulation time versus rendering time
**Problem/prerequisites:** Animation speed must not alter fire physics. Know integer
ticks, real-valued frame durations and accumulators. **Intuition:** The engine advances
a fixed page of history; graphics can draw that page any number of times.
**Equation:** A←A+Δt·v; while A>=1, step() and A←A-1. A is accumulated model time,
Δt wall-clock frame duration, v model ticks/second. Engine transitions never use Δt.
**Example:** At v=2, thirty 1/60-second frames schedule one tick. Sixty 1/120-second
frames schedule the same tick and consume the same fire random draws.
**Why/implementation:** `Application.update_frame()` schedules ticks; `Environment.step()`
owns their logic. Unit visual interpolation is presentation only.
**Limits/alternatives:** Frame deltas cap at .25 seconds, deliberately slowing catch-up
after stalls. User commands issued at different ticks create different experiments.
**Defense:** “Does FPS change the results?” For the same number of ticks and identical
tick-aligned commands, no. It can change when those ticks finish in wall-clock time.

## 14. Scientific baseline algorithms
**Problem/prerequisites:** Future learned policies need an honest reference. Know
experimental controls, sampling and metrics. **Intuition:** Compare against both doing
nothing and a reasonable traditional strategy under matching scenarios.
**Definition:** For seed k and metric L, paired difference Δ_k=L_traditional,k-L_none,k.
Mean difference Δ̄=(1/K)Σ_k Δ_k, where K is the number of paired scenarios. Variability
must be reported; a single pair is diagnostic, not statistical evidence.
**Example:** If burned counts are 100 versus 80 for one scenario, Δ=-20. That describes
one run only; it does not establish a universal 20% improvement.
**Why/implementation:** Config exposes only none and traditional; `tools/benchmark.py`
uses matching scripted ignitions/weather and records true counts/water/RSS/rate.
**Limits/alternatives:** Full-grid draws keep common random numbers aligned across modes,
but interventions change ignition eligibility and therefore trajectories. Many paired
seeds and rigorous evaluation are still necessary. No benchmark here claims a trained
policy advantage.
**Defense:** “Why not weaken the baseline?” That biases scientific comparison. Preserve
reachability, water handling, unique targets and reasonable priority scoring.

## 15. Experimental measurements and replay
**Problem/prerequisites:** Support claims with evidence and inspect how a run evolved.
Know elapsed time, memory measurements and serialization. **Intuition:** Store what the
simulation actually did, then distinguish throughput from scientific effectiveness.
**Equations:** throughput=N/T steps/s; mean FPS=F/Σ_j t_j; compression ratio=B_raw/B_saved.
N is completed ticks, T measured seconds, F rendered frames, t_j frame duration and B
byte counts. RSS is resident process memory, not total GPU allocation or a leak proof.
**Example:** 2,000 steps in 12.8 seconds is about 156 steps/s. It says nothing by itself
about fire containment quality. A 300-frame ring drops older states as new ones arrive.
**Why/implementation:** `Recorder` bounds history, `graphics_check()` measures frame
durations including periodic engine updates, and `tools/benchmark.py` samples memory
after the history fills. Screenshots come from actual framebuffers.
**Limits/alternatives:** Short GPU runs and 2,000-step CPU runs do not establish hours-long
stability. Delta compression could reduce recording CPU cost; profiling can guide it.
**Defense:** “Can replay resume an old RNG sequence?” No, current snapshots support
inspection. Exact resumption requires generator state and all operational control state.

## Future learning boundary
The previous Milestone 01 boundary has now been extended by Milestone 02. Genuine
Logistic Regression, Random Forest and two separate SB3 DQN fits are implemented;
actual empirical results and limitations are in the dedicated reports. The chapters
below explain the implementation. A trained checkpoint is not evidence of convergence
or superiority. No real-world operational forecasting claim is made.

## Milestone 02 — 1. Supervised machine learning
Prerequisites: arrays, functions, probability and optimization. Problem/intution: replace
handwritten risk scores with a function fitted to examples. Formally a dataset contains
pairs (x_i,y_i), feature vector x and ignition indicator y∈{0,1}; fitting minimizes
(1/m)Σ_i ℓ(f_θ(x_i),y_i), where m is example count, ℓ loss, θ parameters and f prediction.
Example: a cell with nearby fire and low moisture can receive p=.4; many such outcomes
teach a statistical relationship rather than certainty for that cell. AEGIS shares
`features.extract()` between `dataset.generate()` and `PredictionService.predict()`.
Why appropriate: synthetic outcomes are available locally and CPU fitting is feasible.
Limits/alternative: the model learns the simulator, not nature; real-world transfer
requires external validation. Professor: “Where do labels come from?” Independent
five-step rollouts of the authoritative simulator, with additional suppression disabled.

## Milestone 02 — 2. Classification and probability prediction
Prerequisites: Bernoulli probability and thresholds. Problem: distinguish a useful
probability forecast from a yes/no alarm. Formally p(x)=P(Y=1|X=x), while a classifier
uses ŷ=1[p(x)>=τ], with threshold τ and binary prediction ŷ. Example: p=.30 is positive
at τ=.267 but negative at τ=.5; the underlying probability is unchanged. AEGIS chooses
τ using validation F1 in `prediction/models.py`, while the heatmap and RL observations
use unthresholded probabilities. This preserves information for strategic allocation.
Limit: a high probability can still correspond to a negative stochastic future.
Alternatives include cost-sensitive thresholds or direct utility optimization.
Professor: “Does a red cell definitely ignite?” No; it expresses a conditional learned
probability under the stated no-additional-suppression and constant-weather assumptions.

## Milestone 02 — 3. Synthetic datasets
Prerequisites: simulation, seeds and experimental controls. Problem: produce labeled
data without external datasets. A synthetic sample is x_t=φ(S_t) and
y_t=1[∃k∈{1..5}: status_(t+k)=BURNING], restricted to eligible healthy cells.
S is authoritative state, φ the shared extractor and t the observation tick. Example:
a cell healthy at t that ignites at t+4 is positive; an already-burning cell is excluded.
`dataset.future_labels()` copies state/weather and uses a separate RNG. It does not
advance live vehicles, consume live fire samples or erase protection already present.
Why appropriate: it yields reproducible controlled experiments cheaply. Limit: simulator
bias and stochastic label noise. Alternative: multiple future rollouts estimate a
lower-variance target probability. Professor: “Can the final observation lack a full
horizon?” No: the pipeline simulates the complete horizon or rejects an incomplete one.

## Milestone 02 — 4. Feature engineering
Prerequisites: gradients, neighborhoods and vector components. Problem: make relevant
current information accessible to compact models. φ(S) contains fuel, moisture,
elevation/8, gradients/4, distance-to-fire/20, wind vectors and spatial fire context.
A neighborhood mean is μ_k(i)=Σ_(j in square_k(i)) B_j/k², with B burning indicator and
k window width. Example: one burning cell in a 3×3 window gives 1/9≈.111. Windows of
3,7,11 and directional offsets at distances1/3 describe multi-step spread context.
See `features.py:extract`, NAMES and SCHEMA. Why: Logistic Regression needs explicit
spatial context; a forest benefits too. Limits: summaries lose exact front geometry;
CNNs or graph models are alternatives requiring more complexity. Professor: “Why no
future wind?” It is unavailable; this forecast explicitly assumes constant current wind.

## Milestone 02 — 5. Data leakage
Prerequisites: causality, train/test roles. Problem: avoid impressive but invalid scores
caused by future or correlated information. A valid feature satisfies x_t=φ(S_t), not
φ(S_(t+5),y_t). Example: including whether burn_history changes after five ticks would
reveal the answer directly. Reusing neighboring cells from one scenario across training
and testing leaks shared terrain/fire structure even without an explicit label column.
AEGIS has no future feature inputs and partitions complete seed groups; tests mutate
counterfactual RNG use and confirm extracted current features remain identical.
Files: `dataset.py`, `features.py`, `tests/test_ai.py`. Limits: overlapping generated
map families still constrain external validity. Alternatives: stronger spatial/domain
holdouts. Professor: “Is random cell splitting adequate?” No; correlated cells and
multiple snapshots of the same map must remain in one partition.

## Milestone 02 — 6. Train/validation/test splitting
Prerequisites: sampling and model selection. Problem: tune without reporting tuning
performance as generalization. Training fits parameters; calibration fits probability
correction on separate scenarios; validation chooses model/calibration/threshold and
RL checkpoints; final test estimates held-out performance. Formally disjoint seed sets
T∩V=T∩E=V∩E=∅, with calibration also disjoint. Example: terrain1000 cannot contribute
any row to test5000. Exact seed ranges are in `AI_ARCHITECTURE.md` and the dataset
manifest. Why: entire-scenario splitting limits spatial/temporal leakage. Limits: only
one particular partition and limited test scenarios; grouped cross-validation is an
alternative for later work. Professor: “Can you choose a better checkpoint after seeing
test results?” Doing so turns test into validation; a new untouched test set is needed.

## Milestone 02 — 7. Logistic Regression
Prerequisites: linear algebra, logarithms, differentiation. Problem: fit an interpretable
nonlinear probability using a linear feature score. z=wᵀx+b and p=σ(z)=1/(1+e^-z),
where w are learned coefficients, b intercept and x standardized current features.
Binary log loss is -[y log p+(1-y)log(1-p)], with L2 regularization controlled by C=1.
Example: z=0 gives p=.5; z=-2 gives .119. `models.train_models()` uses StandardScaler
and sklearn LogisticRegression(max_iter=400). Scaling is learned on training only.
Why: transparent, compact and fast; validation evidence selected it over the tested
forests. Limits: linear log odds miss interactions unless engineered; boosted trees
are alternatives outside this approved model comparison. Professor: “Why deploy the
simpler model?” Its actual validation AP and measured latency supported that choice.

## Milestone 02 — 8. Decision trees
Prerequisites: conditional rules and partitions. Problem: learn nonlinear feature
interactions automatically. A tree recursively splits a feature region; Gini impurity
G=1-Σ_c p_c², with class proportion p_c. Example: a node with half positives has G=.5;
a pure node has G=0. A split can separate near-front dry cells from distant wet cells.
Leaves output class frequencies as probabilities. AEGIS uses trees inside
RandomForestClassifier, not hand-coded risk branches. Why: interpretable local
nonlinear structure. Limits: deep trees overfit correlated synthetic cells and yield
unstable probabilities; depth12 and minimum leaf12 limit complexity. Professor:
“Does a tree leaf with p=.8 prove physical risk is .8?” No; it estimates the training
distribution frequency, and calibration/held-out evaluation must check that estimate.

## Milestone 02 — 9. Random Forest
Prerequisites: decision trees, averaging and bootstrap samples. Problem: reduce the
variance of a single tree. p_RF(x)=(1/B)Σ_b p_b(x), where B=64 trees and p_b is each
tree's leaf probability. Example: three trees output .1,.4,.7, averaging .4.
`models.py` controls max_depth12, min_samples_leaf12, max_features .7, random_state42
and n_jobs2. Natural and balanced-subsample variants are genuinely fitted. Why: handles
feature interactions on CPU without a large neural predictor. Limits: correlated
training cells, model size and inference overhead; more trees are not automatically
better. Alternative: Logistic Regression was faster and slightly better on validation.
Professor: “Why isn't Random Forest the deployment model?” Preference was conditional
on evidence; its measured performance/latency did not beat the selected logistic model.

## Milestone 02 — 10. Class imbalance
Prerequisites: prevalence and conditional probability. Problem: most eligible forest
cells do not ignite within five ticks. Prevalence π=N_positive/N; example: 7 positives
among1,000 cells means π=.007, so always-negative accuracy is99.3% yet recall is0.
AEGIS retains natural prevalence in all partitions and tests a balanced forest candidate;
it does not downsample validation/test. Class weights change the fitted objective and
can distort natural probability calibration. `train_models()` compares weighted and
unweighted candidates, including held-out sigmoid calibration. Why: investigate rather
than assume balancing helps. Limits: rare positives still limit regional precision.
Alternatives: carefully corrected negative sampling or focal losses. Professor:
“Why not report accuracy?” It can conceal a predictor that never identifies ignition.

## Milestone 02 — 11. Confusion matrices
Prerequisites: binary truth and a fixed threshold. Problem: distinguish false alarms
from missed fires. A 2×2 matrix [[TN,FP],[FN,TP]] counts negative/positive truth against
negative/positive predictions. Example: [[90,5],[2,3]] has five false alarms and two
missed ignitions. `models.metrics()` fixes label order [0,1], and classification uses
the validation-selected threshold for final test. Spatial plots mark false alarms and
misses for the first reserved example seeds rather than selected best cases. Why: raw
error counts complement scalar scores. Limits: cost and spatial location of errors
are not represented in the matrix. Alternative: spatial/event-based metrics.
Professor: “Is every false alarm unreasonable?” A probabilistic forecast can be
well-calibrated while some high-risk stochastic outcomes remain negative.

## Milestone 02 — 12. Precision, recall and F1
Prerequisites: confusion counts. Problem: compare positive detection under imbalance.
Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2PR/(P+R), where P/R denote precision/recall.
Example: TP=30,FP=20,FN=10 yields P=.6,R=.75,F1≈.667. AEGIS searches validation
precision-recall thresholds for maximum F1 and freezes that threshold before test.
Files: `models.metrics/train_models`. Why: balances false alarms and misses transparently.
Limits: F1 ignores true negatives and does not measure calibration or strategic utility.
Alternative: a cost-sensitive operating point reflecting intervention capacity.
Professor: “Why not always lower the threshold?” Recall generally rises while precision
can collapse; deployment needs an explicit tradeoff, not a single flattering metric.

## Milestone 02 — 13. ROC-AUC and precision-recall curves
Prerequisites: thresholds and ranking. Problem: evaluate ordering independent of one
chosen alarm threshold. TPR=TP/(TP+FN), FPR=FP/(FP+TN); ROC varies TPR versus FPR.
PR varies precision versus recall. Average precision AP=Σ_n (R_n-R_(n-1))P_n, using
ordered recall/precision points. Example: random ranking with π=.007 has expected AP
near.007 even though ROC-AUC is near.5. `models.py` reports both; `plots.py` exports
actual reserved-test curves. Why: PR highlights rare-positive usefulness. Limits:
ROC-AUC can look excellent despite modest precision under extreme imbalance. Neither
proves calibration. Professor: “Why AP≈.47 and ROC≈.99 together?” Many easy negatives
produce low FPR while the much smaller near-front positive class remains difficult.

## Milestone 02 — 14. Probability calibration
Prerequisites: probability prediction and reliability. Problem: make a probability
correspond to observed frequency. Brier=(1/N)Σ_i(p_i-y_i)², with prediction p, binary y
and count N. Example: a positive predicted.8 contributes.04; predicted.2 contributes.64.
Reliability bins compare mean prediction with mean observed label. Sigmoid calibration
fits a logistic correction on distinct calibration seeds via FrozenEstimator, then
validation Brier chooses calibrated versus original. Balanced forest calibration is
investigated explicitly. Files: `models.py`, `plots.py`. Limits: low prevalence can
make global Brier look good while high-risk calibration remains imperfect; quantile bins
may merge many zero forest predictions. Alternative: more positive-stratified reliability
analysis. Professor: “Does higher F1 imply calibration?” No; ranking/classification and
probability reliability are different properties.

## Milestone 02 — 15. Reinforcement learning
Prerequisites: sequential decisions, rewards and probability. Problem: choose allocations
whose consequences include later fire damage, travel and water depletion. An agent
observes o_t, selects action a_t and receives r_t after an environment transition.
Its objective is E[Σ_t γ^t r_t], with discount γ and episode rewards r. Example: assigning
an engine can cost water now but prevent larger later damage. AEGIS uses
`WildfireEnv` and separately fitted standard/predictive DQNs. Why: allocation has delayed
effects and competing objectives. Limits: learning success is empirical; executing an
optimizer does not establish a competent policy. Alternatives include planning or the
preserved traditional baseline. Professor: “Is A* the reinforcement learner?” No;
A* executes navigation after the centralized learned policy chooses a strategic command.

## Milestone 02 — 16. Markov decision processes
Prerequisites: conditional probabilities and state transitions. Problem: formalize
sequential control. An MDP is (S,A,P,R,γ): state space S, actions A, transition kernel
P(s'|s,a), reward R and discount γ. Markov means the next state depends on the current
complete state/action, not older history. Example: current water and fuel affect future
feasible suppression; omitting them loses relevant state. AEGIS's simulator has explicit
state, but its 143-value sector observation compresses geometry and is partially
observable. `gym_env.py`/`observation.py` implement that practical approximation.
Why: compact CPU training. Limits: two distinct maps can share the same summaries.
Alternative: recurrent policies or richer spatial observations. Professor: “Is your
observation exactly Markov?” No; that is a documented limitation, not an assumed guarantee.

## Milestone 02 — 17. States, observations and actions
Prerequisites: the MDP vocabulary and array shapes. Problem: separate all simulator
information from what the policy receives and what it can control. o=φ(S)∈[0,1]^143,
a∈{0..33}; φ aggregates nine sectors, weather and three vehicle records. Example:
action14 assigns engine1 (zero-based) to sector5 because14//9=1 and14%9=5.
`observation.py` fixes order/normalization; `strategic.py` safely executes the decoder.
The standard mode sets eighteen risk channels to zero; predictive uses learned risk,
keeping network dimension identical. Why: controlled comparison. Limits: assignments
to empty/unreachable sectors become invalid no-ops; standard DQN has no arbitrary
action masking here. Professor: “Do rules choose a different sector after a bad
policy action?” No. Safety rejects it; the next strategic choice is still the policy's.

## Milestone 02 — 18. Rewards and returns
Prerequisites: sums, costs and episodes. Problem: encode forest preservation instead
of rewarding suppression activity for its own sake. Return G_t=Σ_(k=0)^(T-t-1) γ^k r_(t+k),
with final decision T. AEGIS penalizes new damaged cells, small later fuel loss,
water/travel, invalid actions and reassignment, plus terminal preservation reward.
Example: saving a cell prevents a damage penalty; extinguishing the same cell repeatedly
does not produce a positive activity reward. `reward.py` defines every component;
`AI_ARCHITECTURE.md` gives coefficients and a numerical calculation. Why: measurable
environmental objective. Limits: endpoint travel misses intermediate detours; passive
behavior can still score well on easy missions. Professor: “Can full forest burnout
earn a big containment bonus?” No; terminal preservation is zero when all forest is damaged.

## Milestone 02 — 19. Discounted future rewards
Prerequisites: geometric series and returns. Problem: balance immediate costs with
delayed benefits and stabilize bootstrapping. γ=.98 per strategic decision, so a reward
ten decisions away has multiplier γ^10≈.817. At four ticks per decision, those ten
decisions correspond to forty model ticks. This differs from discounting every physical
tick. `training.py` configures gamma=.98 identically for both DQNs. Why: later damage
matters while nearer consequences retain more weight. Limits: changing decision interval
without adjusting γ changes the effective real-time planning horizon. Alternative:
match γ_interval=γ_tick^interval in an interval-ablation study. Professor: “Is .98 a
physical constant?” No; it is a learning design choice requiring sensitivity analysis.

## Milestone 02 — 20. Bellman equations
Prerequisites: conditional expectation and discounted returns. Problem: relate a long
future return to the next transition. Q*(s,a)=E[r+γ max_(a')Q*(s',a')], where Q* is
optimal action value, r immediate reward and s' successor state. Example: r=-.2, γ=.98
and best next Q=3 gives target2.74. For a genuine terminal transition, no future value
is bootstrapped. AEGIS delegates this update to SB3 DQN and exposes actual network
Q-values through the inspector. Why: bootstrapping estimates delayed consequences
without complete future rollouts at every choice. Limits: approximate observations,
finite data and maximization bias violate ideal convergence assumptions. Professor:
“Is an estimated Q=3 a 75% success probability?” No; it is an estimated discounted return
in this reward system and may be inaccurate.

## Milestone 02 — 21. Q-learning
Prerequisites: Bellman targets and step-size updates. Problem: improve action-value
estimates from experience. Tabular Q-learning uses Q(s,a)←Q(s,a)+α[y-Q(s,a)], where
y=r+γmax Q(s',·), α is learning rate and bracket is temporal-difference error.
Example: Q=1,y=2,α=.1 gives1.1. AEGIS uses the neural DQN extension, optimizing network
parameters rather than a table; SB3 provides off-policy updates. Why: experience can
be reused even when exploratory actions differ from the current greedy policy.
Limits: the tabular convergence theorem does not automatically apply to nonlinear
function approximation with compressed observations. Alternative: SARSA or policy-gradient
methods. Professor: “Does every update improve mission quality?” No; noisy TD targets
and generalization can degrade policies, which is why held-out checkpoint selection exists.

## Milestone 02 — 22. Neural networks
Prerequisites: matrix multiplication, derivatives and gradient descent. Problem: map a
continuous 143-dimensional observation to34 action values. A hidden layer computes
h=ReLU(Wx+b), with learned matrix W, bias b and ReLU(z)=max(0,z). Example:
ReLU([-2,3])=[0,3]. AEGIS uses two64-unit hidden layers and a linear34-output layer.
`training.py` sets net_arch=[64,64]; `deployment.py` evaluates q_net under no_grad.
Why: a compact network is CPU-friendly and can represent interactions. Limits: network
weights are not a natural-language explanation and Q-values can generalize badly.
Alternatives: smaller MLPs, recurrent architectures or explicit planning. Professor:
“Are the two controller files copies?” No; independent model instances are fitted on
their respective observation streams, and tests verify actual parameter updates.

## Milestone 02 — 23. Deep Q-Networks
Prerequisites: Q-learning and neural networks. Problem: combine action-value learning
with continuous observations. DQN minimizes a robust temporal-difference loss between
Q_θ(o,a) and y=r+γmax Q_θminus(o',a'), with online parameters θ and target θminus.
Example: predicted Q=-1 and target-.5 produce a positive TD error and an update toward
-.5. SB3 uses its DQN implementation, compact MLP, Adam and a controlled CPU thread
budget. `training.py` saves independent policies; `deployment.py` uses their actual
argmax action. Why:34 discrete strategic commands fit DQN directly. Limits: this is
vanilla DQN, not Double/Dueling DQN or prioritized replay. Professor: “Why isn't a
training run proof of success?” Parameter changes establish optimization execution;
held-out returns and preservation establish, or fail to establish, usefulness.

## Milestone 02 — 24. Experience replay
Prerequisites: transitions and minibatch learning. Problem: reduce consecutive-sample
correlation and reuse expensive simulation experience. A replay buffer stores tuples
(o,a,r,o',done); a minibatch of64 uniformly sampled transitions updates the network.
Example: transition100 can be sampled again after transition1000 rather than discarded.
AEGIS bounds the buffer at20,000 transitions and trains once per four decisions.
`training.py` saves replay.pkl for continuation, with the trusted-local-file restriction.
Why: memory stays practical on16GB RAM while improving data reuse. Limits: old
experience can reflect outdated behavior; uniform replay does not focus on rare useful
events. Alternative: prioritized replay, which is not implemented. Professor: “Does
loading weights restore replay?” No; weights and the buffer are separate saved artifacts.

## Milestone 02 — 25. Target networks
Prerequisites: Bellman targets and neural parameter updates. Problem: avoid chasing a
target that changes after every online update. Target parameters θminus are copied from
θ every500 RL decisions (hard updates). For example, between decisions1000 and1499,
the target network remains fixed while the online network trains. `training.py` sets
target_update_interval=500; SB3 handles synchronization. Why: reduces one source of
feedback instability. Limits: targets become stale between copies and can still be
biased; stable targets do not guarantee stable policy quality. Alternatives: soft
Polyak averaging or Double DQN, neither claimed here. Professor: “Does the inspector
show the target network?” No; it displays the online action-value network used for
the actual deployed greedy action.

## Milestone 02 — 26. Epsilon-greedy exploration
Prerequisites: random sampling and greedy maximization. Problem: gather experience
beyond the current preferred action. With probability ε choose a random action;
otherwise choose argmax_a Q(o,a). Example: ε=.2 gives approximately20% random choices.
AEGIS starts at1, linearly approaches.05 over60% of a training run, then retains.05.
SB3 implements the schedule; deterministic evaluation/deployment uses greedy actions.
Why: all34 commands can be explored without pretending invalid actions are masked.
Limits: random exploration often chooses empty sectors and may miss long coordinated
strategies. Alternatives: curriculum or structured exploration, requiring controlled
comparisons. Professor: “Does a checkpoint's exploratory action explain the deployed
action?” No; evaluation is deterministic, and the inspector shows the greedy action/Qs.

## Milestone 02 — 27. Training convergence
Prerequisites: noisy measurements and held-out validation. Problem: distinguish running
an optimizer from learning a stable effective policy. Convergence means some specified
quantity stabilizes, such as expected validation return; finite noisy curves cannot
prove global optimality. Example: improving at10k decisions and worsening at12k shows
instability, so the latest checkpoint need not be deployed. `EvidenceCallback` evaluates
reserved validation scenarios every2k decisions and selects the best mean return.
`plots.py` draws actual training/validation curves. Why: guards against optimistic
reporting from one lucky training episode. Limits: only four validation scenarios and
one training seed per controller; overfitting checkpoint choice remains possible.
Professor: “Did both policies converge?” Read RL_TRAINING_REPORT; no convergence is
claimed solely because the configured decision budget completed.

## Milestone 02 — 28. Reward engineering
Prerequisites: sequential control and failure modes. Problem: align learned behavior
with forest preservation without accidental incentives. The documented reward uses
new damage as the dominant penalty, not extinguishment counts. Example: adding1000
to the statistics counter gives exactly zero additional reward in a test. At complete
burnout the preservation bonus is zero, so waiting for all fuel to disappear cannot
earn a fake large containment bonus. `reward_components()` tests finite costs and
invalid-action penalties. Why: explicit components support auditing. Limits: the
policy can still favor inaction or inefficient repeated refills; empirical action and
water statistics expose this. Alternatives: potential-based shaping with a justified
potential. Professor: “Why not reward every suppression?” That risks farming repeated
extinguishment/reignition rather than preventing environmental damage.

## Milestone 02 — 29. Centralized strategic control
Prerequisites: state machines, planning and RL. Problem: coordinate limited resources
without teaching a neural network basic safe movement. A policy π(o) selects one34-way
command per interval; each unit's operational state machine executes it for multiple
ticks. Example: action5 assigns engine0 to sector5, then A* moves through accessible
cells while water/refill rules remain mandatory. `strategic.execute()` is shared
between Gym and deployment; the traditional allocator is disabled in learned training.
Why: separates interpretable safety from learned allocation. Limits: issuing one command
per interval can delay coordinating three units; independent multi-agent learning is a
different design. Professor: “Is this multi-agent RL?” No. It is one centralized learned
strategic policy controlling three autonomous rule-based operational agents.

## Milestone 02 — 30. Scientific benchmarking
Prerequisites: controls, means, variation and leakage prevention. Problem: assess whether
prediction actually helps allocation. For each held-out seed k compute a paired
difference Δ_k=preservation_predictive,k-preservation_standard,k. Mean Δ̄=(1/K)ΣΔ_k;
sample SD=sqrt(Σ(Δ_k-Δ̄)²/(K-1)), with K scenario count. Example: differences .02,-.01,.00
average.0033, insufficient alone to claim robust superiority. `controllers.compare()`
runs none/traditional/random/standard/predictive under identical starting resources,
weather/ignitions and full-grid fire draws. It reports means, SDs, water, action validity,
travel, rewards and containment. Why: avoids one-demo conclusions. Limits: one training
seed per DQN, small synthetic scenario family, exploratory budgets and partial observation.
Professor: “What if traditional wins?” Report it. A negative result is valid evidence;
Milestone03 should expand training-seed/scenario replication before making superiority claims.

## Primary implementation references
The graphics implementation follows Panda3D's documentation for
[procedural vertex data](https://docs.panda3d.org/1.10/python/programming/internal-structures/procedural-generation/creating-vertex-data)
and [geometry storage](https://docs.panda3d.org/1.10/python/reference/panda3d.core.Geom).
The numerical coefficients and scenario rules above are original prototype design
choices documented for reproducibility, not values attributed to a physical study.
