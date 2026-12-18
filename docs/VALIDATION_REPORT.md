# Validation report — 2026-12-05

The AEGIS 2.0 full-suite, headless, native graphics and educational verification is recorded in
[AEGIS_2_VALIDATION_REPORT.md](AEGIS_2_VALIDATION_REPORT.md).

The final milestone's measurements, executed failures, fixes and limits are in
`FINAL_VALIDATION_REPORT.md`. The original milestone evidence remains below.

## Environment actually inspected
Windows build 26300; Python 3.12.16 (64-bit bundled Codex runtime),
12 logical CPUs, 15.68 GiB physical RAM.
CPU identifier: Intel64 Family 6 Model 186 Stepping 3, GenuineIntel. CIM queries were blocked, so the precise
commercial CPU model was not verified. `py -0p` found no registered interpreter.
An isolated .venv uses this available Python 3.12, rather than unavailable 3.11.
Graphics: Intel / Intel(R) Iris(R) Xe Graphics, OpenGL 4.6.0 - Build 32.0.101.7088.
Installed package versions are pinned in requirements.lock.txt. No GPU ML packages.

## Automated regression tests
Executed from repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\tests.xml
.\.venv\Scripts\python.exe -m compileall -q aegis main.py tools
```

Observed **45 passed, 0 failed, 0 errors**; JUnit suite time
13.922 seconds. Compileall
completed without syntax errors. Evidence: output/tests.xml.
Coverage includes reproducible arrays/maps; three map sizes; connected deployments
and stations; bounded probabilities; water/road invariants; fuel exhaustion; suppression
and protection expiry; burn history; synchronous spread; moisture/wind effects; boundary
handling; shortest A* routes, obstacles, unreachable and same-cell paths; valid unique
assignments; suppression consumption; autonomous refill transitions; dynamic hazard
replanning and evacuation; no-intervention behavior; eight 100-step paired deterministic
episodes across four seeds/two modes with weather and ignition edits; reset; bounded
history, independent replay and file round-trip; headless subprocess without Panda3D;
proposed action decoding; invalid config/weather rejection.

## Integrated headless execution and extended runs
Executed:

```powershell
.\.venv\Scripts\python.exe main.py --headless --steps 100 --output output\initial_headless.json
.\.venv\Scripts\python.exe tools\benchmark.py
.\.venv\Scripts\python.exe main.py --headless --mode none --steps 200 --record output\cli_test.aegis --output output\cli_final.json
```

The benchmark runs seed 42, 40x40, 2,000 ticks per mode, with weather changes and four
attempted ignitions every 100 ticks. The same script is used in both modes. Recording
is enabled and fills at 300 snapshots. No graphics imports occurred.

| Mode | Ticks | Seconds | Ticks/s | RSS MiB at 300 → 2000 | Water used | Extinguishments |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| none | 2000 | 12.691 | 157.59 | 47.6 → 50.1 | 0 | 0 |
| traditional | 2000 | 12.824 | 155.95 | 48.9 → 49.2 | 544 | 33 |

The retained history is approximately 12 MB compressed per scenario. Memory sampling
after the ring fills supports bounded storage in these runs; it is not proof of hours-long
leak-free operation. These diagnostics do not establish statistical firefighting
effectiveness. The early benchmark overlapped briefly with a graphics check, so rates
are indicative and should be rerun under controlled background load for publication.
The final standalone CLI record/export run completed all 200 ticks and wrote its files.
The zero-step headless edge case also returned valid initial metrics. After the replay
CLI change, the headless subprocess regression was rerun: 1 passed, 44 deselected.

Saved-history CLI verification was executed with:
```powershell
.\.venv\Scripts\python.exe tools\replay_check.py
```
Observed PASS: the actual CLI branch created a native replay viewer, displayed step 200,
inspected step 199 without changing the fresh live environment, captured replay_view.png,
returned Live with a clean step-0 recorder and stepped to 1 with chronological history.
The script replaces only the unbounded run loop with bounded assertions and cleanup.

## Graphics compatibility, controls and performance
Executed actual graphics commands, including an initial offscreen probe and later native
windows (all at 1280x720):

```powershell
.\.venv\Scripts\python.exe tools\graphics_probe.py
.\.venv\Scripts\python.exe main.py --graphics-check --quality medium --frames 180
.\.venv\Scripts\python.exe main.py --graphics-check --onscreen --quality low --frames 600
.\.venv\Scripts\python.exe main.py --graphics-check --onscreen --quality medium --frames 1800
.\.venv\Scripts\python.exe main.py --graphics-check --onscreen --quality high --frames 600
```

| Quality | Output | Frames | Mean FPS | p95 frame ms | Startup s | RSS MiB before → after |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| low | onscreen | 600 | 135.12 | 14.28 | 0.844 | 205.5 → 200.8 |
| medium | onscreen | 1800 | 66.24 | 22.91 | 1.191 | 218.8 → 212.0 |
| high | onscreen | 600 | 56.79 | 25.16 | 1.511 | 215.8 → 218.4 |

Measured FPS = frame count / total timed duration, including an engine step and scene
update every 30 frames. Runs use an active fire scene, animated flames/smoke, units and
GUI. New ignition attempts occur every 300 frames. Screenshot is captured before the
timing loop at step 13. Medium has a longer 60-step rendered workload; low/high have
20 timed simulation steps. Frame-rate targets are met under these tested conditions;
this does not promise every seed, map size, prolonged workload or background load.
Normal interactive mode limits rendering to 60 FPS; benchmarks run without that cap.
RSS excludes GPU allocations. Short-run renderer memory changes are not a soak test.

Scripted verification exercises the actual command callbacks for step, weather, rate,
unit focus, camera overview/reset, historical inspection, live return, save, reset,
mode switch and regeneration. The final medium run additionally asserts GUI warmup
leaves engine state unchanged and checks start/pause and ignition-arm toggles.
Saved replay decoding/isolation is separately tested by pytest. Native windows rendered
successfully despite occasional Windows SetForegroundWindow warnings.

## Visual inspection and actual artifacts
Inspected actual framebuffer captures output/aegis_medium.png (1280x720). Verified the
dark dashboard, forest geometry, mountain relief, river, routes, stations, visible
vehicles, orange flame effects, smoke, selection ring and telemetry. Low/high captures
and metrics JSON files are generated separately. Source artifacts are reproducible;
output/ is intentionally gitignored, while this report retains the measured values.

## Discovered defects and corrections
- First probe used an unavailable Panda sample model: replaced with procedural geometry.
- Native PNG file writes failed: encode to StringStream, write via Python pathlib.
- Font loader rejected a Filename object: pass normalized path string.
- Empty tree cells could reference an uninitialized damage flag: initialize per cell.
- Offscreen windows lack a mouse watcher: input handlers now accept its absence.
- JSON replay returned lists while live snapshots returned tuples: normalize snapshots.
- Packed mesh colors appeared red/blue swapped: explicit float RGBA vertex data fixed it.
- Initial camera cropped too much terrain: increased default orbit distance.
- Moisture slider could alter the engine during GUI startup: initialize from actual mean,
  synchronize reset controls and assert no mutation during warmup.
- Tree RNG consumption depended on damage: draw shading consistently to keep tree locations
  stable when chunks rebuild. No meaningful test assertion was removed.
- Returning Live from a loaded file retained old history: now starts a fresh recorder,
  verified through the real saved-history CLI path.

## Verification limits
Mouse orbit/pan/zoom bindings and terrain ray picking are implemented, but no human
pointer usability trial was performed. Scripted focus, overview and reset were verified.
The main native-window rendering path was executed, not only an offscreen renderer.
No hours-long graphical soak, maximum-size stress run, calibrated physical validation,
trained AI evaluation or statistical controller superiority claim is included.

## Milestone 02 verification — 2026-12-05

Baseline before changes:45 tests passed in17.13s; recoverable source checkpoint
checkpoints/milestone01_before_milestone02.zip (52 files). Python3.12.16,15.68GiB RAM,
12 logical CPUs. Installed pinned CPU learning libraries in existing .venv and retained
NumPy/Panda3D versions. pip check reports no broken requirements; lock includes CPU index.

Final full suite: **61 passed, 0 failures/errors**, JUnit duration
37.316s. Command:
`.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\milestone02_tests.xml`.
All45 Milestone01 tests remain. Added meaningful checks for data determinism/seed groups,
counterfactual/RNG isolation, incomplete horizons/re-ignition labels, shared features,
prediction masking/cache/serialization/schema, both environment checkers, observations,
safe invalid actions, policy assignments, reward hacking, termination/truncation,
genuine neural updates/checkpoints/resume, finite Qs, both deployed controllers and
detached recorded and direct AI snapshots. Compileall and dependency checks executed.

Supervised fits and two12k-decision DQNs completed with real artifacts/metrics. Final
paired60-episode comparison completed; prediction artifacts were independently reloaded
and reevaluated. Headless predictive CLI completed40ticks with recording and no Panda3D.

Native1280x720 Intel Iris Xe graphical integration (heatmap, inspector, periodic steps):

| Mode | Frames | Mean FPS | p95 ms | Constructor startup s | RSS MiB before → after |
| --- | ---: | ---: | ---: | ---: | --- |
| traditional | 900 | 42.61 | 23.32 | 1.76 | 440.3 → 446.2 |
| dqn | 900 | 41.47 | 24.70 | 7.93 | 534.4 → 526.9 |
| predictive | 900 | 43.98 | 24.38 | 9.67 | 532.4 → 528.7 |

These short measurements include one simulation step each30 frames; normal interactive
rendering caps at60FPS. Constructor time excludes earlier Python/import startup.
H toggling, actual Q inspector, all four mode transitions, reset and historical-state
isolation are asserted in tools/ai_graphics_check.py. Native captures output/ai_*.png
were inspected; spatial plots include real false alarms/misses. Windows focus warnings
did not prevent rendering. Manual human pointer trials and hours-long soak remain
unverified. No real-world physical validation or operational-emergency claim.

Integration fixes: Windows c10.dll1114 after GL context resolved by importing CPU torch
before Panda initialization; cached GUI text avoids repeated layout; AI snapshots deep
copy nested data; decision-clock offset aligned between Gym/deployment; forecast invalidation
on weather/ignition; trained policy predictor digest checked; saved replay remains detached.
No meaningful assertion or original test was removed. Scientific findings remain negative
or inconclusive rather than reclassified as model success.
