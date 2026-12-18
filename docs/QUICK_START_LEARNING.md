# Understand AEGIS in three sessions

1. **Run it and follow one tick (30 minutes).** Open `RUN_AEGIS.bat`. Step once,
   toggle the forecast and inspect a vehicle. Read the first four chapters of
   `LEARNING_GUIDE.md`, then follow `Environment.step` to `fire_model.step`.
   Explain why fire cannot jump twice in a single tick and why water cells cannot burn.
2. **Follow one learned decision (45 minutes).** Read `DATASET_REPORT.md`, the final
   section of `TECHNICAL_GUIDE.md`, and the action table in `ALGORITHM_CHEAT_SHEET.md`.
   Use the AI inspector to identify the action, its feasible alternatives, the target
   and the eventual vehicle response. Trace `ActionOptions → FinalController → Firefighter.tick`.
3. **Defend the evidence (45 minutes).** Open the benchmark center. Contrast the
   historical scores, candidate validation and reserved final evaluation. Compute one
   paired difference in percentage points. Read `FINAL_BENCHMARK_REPORT.md`, then rehearse
   the one-minute explanation and five unfamiliar questions from `PROJECT_DEFENSE_GUIDE.md`.

Before presenting, run through `DEMO_SCRIPT.md`. Your goal is to explain the inputs,
outputs and assumptions of each subsystem and interpret the measured comparison.
