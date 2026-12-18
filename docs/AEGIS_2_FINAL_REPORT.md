# AEGIS 2.0 final project report

**Recommended controller: Traditional.** On 24 reserved terrains, traditional dispatch,
the behavior clone and hybrid PPO each preserved **75.76%**.
The explicit rollout planner preserved **75.06%**. Replaying the
chosen policies reproduced every primary outcome and logged 758
hybrid decisions, all selecting Traditional dispatch, with 0 fallbacks.
The actor parameters changed in both training seeds. Fine-tuning did not change greedy behavior or
improve preservation. The simpler controller avoids the extra candidate construction and inference.

AEGIS is a local synthetic wildfire research system. An authoritative stochastic grid controls fire and
vehicle state. Logistic models learn future ignition without additional suppression. An assignment solver
coordinates vehicles, a simulator planner evaluates sampled futures, and a separate expert-initialized
actor experiments with selecting complete fleet strategies. This release trained 3,072 actual PPO
decisions across two CPU seeds. The project keeps the earlier checkpoints and documented evidence intact.

The main scientific lesson is that improved expressiveness and genuine optimizer updates did not yield a
measurable advantage over the strongest baseline here. The hybrid reproduced the reference's behavior.
Use the rollout planner for transparent counterfactual demos and the hybrid to explain why an actual
neural policy can favor a classical strategy. Use the traditional reference for normal operation.

## Teaching and reproducibility

Read `AEGIS_SIMPLIFIED_ARCHITECTURE.md` and `CORE_CODE_GUIDE.md` for a first pass, and
`DECISION_WALKTHROUGH.md` for three measured decisions, including a response followed by substantial damage.
Use `HYBRID_INTELLIGENCE_GUIDE.md` and `learning_examples` to work through the arithmetic.
`AEGIS_2_BENCHMARK_REPORT.md` provides paired outcomes and uncertainty. `AEGIS_2_VALIDATION_REPORT.md`
contains tests, timing and environmental limits. This simulator is uncalibrated for real emergency use.


```powershell
.\RUN_AEGIS_2.bat
.\.venv\Scripts\python.exe main.py --mode planner_v4 --preset multiple --quality low
.\.venv\Scripts\python.exe main.py --mode hybrid_v4 --preset wind
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\m04b-final.xml
.\.venv\Scripts\python.exe tools\m04_graphics.py --frames 1500
.\.venv\Scripts\python.exe tools\m04_graphics.py --quality low --frames 1800 --frames-per-tick 30 --timing-only
.\.venv\Scripts\python.exe tools\m04_benchmark.py --audit
```

For a fresh experiment in a separate copy, run `tools/m04_forecasts.py`,
`tools/m04_benchmark.py --foundation`, `tools/m04_benchmark.py --foundation --continuation`,
`tools/m04_learn.py`, and finally `tools/m04_benchmark.py`, using the project Python.
Existing final records and checkpoints are reserved for reproducibility and verification.


The separate submission archive is `output/AEGIS_2_submission.zip`. It includes runtime checkpoints,
procedural assets, source, pinned dependencies, launchers, learning examples, screenshots and experiment data.
