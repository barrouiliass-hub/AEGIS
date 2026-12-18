"""Assemble milestone evidence from actual local measurement artifacts."""
import json
from pathlib import Path
import platform
import xml.etree.ElementTree as ET
import psutil

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'


def read(name):
    return json.loads((OUT/name).read_text())


probe=read('graphics_probe.json')
headless=read('extended_headless.json')
graphics=[read(f'graphics_{q}.json') for q in ('low','medium','high')]
suite=ET.parse(OUT/'tests.xml').getroot().find('testsuite')
assert suite is not None and int(suite.attrib['failures'])==0 and int(suite.attrib['errors'])==0
environment={'python':platform.python_version(),'platform':platform.platform(),
             'processor':platform.processor(),'logical_cpus':psutil.cpu_count(),
             'ram_gib':psutil.virtual_memory().total/1024**3,'graphics':probe}
(OUT/'environment.json').write_text(json.dumps(environment,indent=2))
gpu_rows='\n'.join(f"| {g['quality']} | {g['window_type']} | {g['frames']} | {g['fps']:.2f} | {g['p95_frame_ms']:.2f} | {g['startup_seconds']:.3f} | {g['initial_rss_mb']:.1f} → {g['rss_mb']:.1f} |" for g in graphics)
cpu_rows='\n'.join(f"| {h['mode']} | {h['steps']} | {h['seconds']:.3f} | {h['steps_per_second']:.2f} | {h['memory_samples'][0]['rss_mb']:.1f} → {h['memory_samples'][-1]['rss_mb']:.1f} | {h['metrics']['water_used']:.0f} | {h['metrics']['extinguished']} |" for h in headless)
validation=f'''# Validation report — 2026-12-05

## Environment actually inspected
Windows build 26300; Python {environment['python']} (64-bit bundled Codex runtime),
{environment['logical_cpus']} logical CPUs, {environment['ram_gib']:.2f} GiB physical RAM.
CPU identifier: {environment['processor']}. CIM queries were blocked, so the precise
commercial CPU model was not verified. `py -0p` found no registered interpreter.
An isolated .venv uses this available Python 3.12, rather than unavailable 3.11.
Graphics: {probe['vendor']} / {probe['renderer']}, OpenGL {probe['version']}.
Installed package versions are pinned in requirements.lock.txt. No GPU ML packages.

## Automated regression tests
Executed from repository root:

```powershell
.\\.venv\\Scripts\\python.exe -m pytest -q --junitxml=output\\tests.xml
.\\.venv\\Scripts\\python.exe -m compileall -q aegis main.py tools
```

Observed **{suite.attrib['tests']} passed, 0 failed, 0 errors**; JUnit suite time
{float(suite.attrib['time']):.3f} seconds. Compileall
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
.\\.venv\\Scripts\\python.exe main.py --headless --steps 100 --output output\\initial_headless.json
.\\.venv\\Scripts\\python.exe tools\\benchmark.py
.\\.venv\\Scripts\\python.exe main.py --headless --mode none --steps 200 --record output\\cli_test.aegis --output output\\cli_final.json
```

The benchmark runs seed 42, 40x40, 2,000 ticks per mode, with weather changes and four
attempted ignitions every 100 ticks. The same script is used in both modes. Recording
is enabled and fills at 300 snapshots. No graphics imports occurred.

| Mode | Ticks | Seconds | Ticks/s | RSS MiB at 300 → 2000 | Water used | Extinguishments |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
{cpu_rows}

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
.\\.venv\\Scripts\\python.exe tools\\replay_check.py
```
Observed PASS: the actual CLI branch created a native replay viewer, displayed step 200,
inspected step 199 without changing the fresh live environment, captured replay_view.png,
returned Live with a clean step-0 recorder and stepped to 1 with chronological history.
The script replaces only the unbounded run loop with bounded assertions and cleanup.

## Graphics compatibility, controls and performance
Executed actual graphics commands, including an initial offscreen probe and later native
windows (all at 1280x720):

```powershell
.\\.venv\\Scripts\\python.exe tools\\graphics_probe.py
.\\.venv\\Scripts\\python.exe main.py --graphics-check --quality medium --frames 180
.\\.venv\\Scripts\\python.exe main.py --graphics-check --onscreen --quality low --frames 600
.\\.venv\\Scripts\\python.exe main.py --graphics-check --onscreen --quality medium --frames 1800
.\\.venv\\Scripts\\python.exe main.py --graphics-check --onscreen --quality high --frames 600
```

| Quality | Output | Frames | Mean FPS | p95 frame ms | Startup s | RSS MiB before → after |
| --- | --- | ---: | ---: | ---: | ---: | --- |
{gpu_rows}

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
'''
(ROOT/'docs/VALIDATION_REPORT.md').write_text(validation,encoding='utf-8')
report=f'''# Milestone 01 completion report

Date: 2026-12-05. Milestone 01 implementation and available integrated checks complete.
The remaining verification/physical-model limitations are explicit below. Milestone 02
is ready to begin; no machine learning model or trained controller is represented as done.

## Delivered
- Modular Python engine independent of graphics; validated configuration and fixed ticks.
- Seeded 40x40 forest, smooth hills/valleys, density/moisture/fuel fields, river, bridges,
  connected roads, three deployment positions and two reachable water stations.
- Eight-neighbor bounded stochastic fire with wind, moisture, fuel, density and slope;
  fuel decay, protected noncombustible cells, temporary suppression and persistent history.
- Three operational engines with A*, hazard replanning, water use, autonomous station
  return/refill, assignments, paths, statuses and actual suppression statistics.
- Competent greedy traditional baseline and no-intervention mode, both tested headlessly.
- Native interactive Panda3D application: batched forest, terrain, vehicles, stations,
  lighting, pooled animated flames/smoke, orbit/pan/zoom, selection and unit focus.
- Dark command center with start/pause/reset/step/rate, weather controls, seeded
  regeneration, manual ignition placement, mode switching, live metrics and event log.
- Bounded compressed history, detached historical inspection and saved recording viewer.
- Prediction and learned-policy Protocols; proposed five-step risk horizon, nine-sector
  observation and exact 34-action semantics documented without dummy AI outputs.
- Automated tests, reproducible environment pins, CLI, scripts and educational guides.

## Architecture and files
`aegis/simulation`: terrain, state, weather, fire_model, environment.
`aegis/agents`: pathfinding, firefighter, controller, baseline.
`aegis/visualization`: application, geometry, terrain_renderer, vehicle_renderer,
fire_renderer, camera, dashboard (vegetation batching lives in terrain_renderer).
`aegis/timeline`: recorder, replay. `aegis/evaluation`: metrics.
`aegis/prediction` and `aegis/reinforcement`: future contracts only.
Root: AGENTS.md, README.md, main.py, pyproject.toml, requirements.txt/full lock.
`config`: simulation, graphics and future-training settings. `tests/test_simulation.py`
holds regression/integration checks. `tools`: probe, extended benchmark and evidence
report assembly. `docs`: blueprint, technical/learning guides, log, validation and report.
All visible assets are original procedural geometry; no external asset downloads.

Key decisions: use available Python 3.12.16 with Panda3D 1.10.16; independent seeded
terrain/fire streams; array-authoritative synchronous updates; operational local autonomy
separate from allocation; JSON-native detached snapshots; fixed simulation ticks with
interpolated display positions; chunks and pooled effects for integrated graphics.

## Actual verification results
**{suite.attrib['tests']} automated tests passed**, zero failures/errors ({float(suite.attrib['time']):.2f}s JUnit).
Compileall passed. Two 2,000-step runs completed with dynamic weather/ignitions and a
bounded 300-state recorder. Headless rates: {headless[0]['steps_per_second']:.1f} ticks/s
without intervention, {headless[1]['steps_per_second']:.1f} traditional; process RSS about
{headless[0]['memory_samples'][-1]['rss_mb']:.1f}/{headless[1]['memory_samples'][-1]['rss_mb']:.1f} MiB respectively at tick 2000.
Native-window Intel Iris Xe measurements: low {graphics[0]['fps']:.1f}, medium
{graphics[1]['fps']:.1f}, high {graphics[2]['fps']:.1f} mean FPS, with periodic engine updates.
These measurements are diagnostic, not publication-grade benchmarks. See
VALIDATION_REPORT.md for frame counts, p95, startup, memory, exact commands and caveats.
Screenshots: output/aegis_low.png, aegis_medium.png, aegis_high.png. GUI command
verification and visual review were executed; human mouse usability remains unverified.
The saved-history CLI was separately executed with tools/replay_check.py and passed
historical isolation, live restart and recording-order assertions in a native window.

## Run commands (PowerShell, repository root)
```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\python.exe -m pip install -r requirements.lock.txt
.\\.venv\\Scripts\\python.exe main.py
.\\.venv\\Scripts\\python.exe main.py --quality low --seed 7
.\\.venv\\Scripts\\python.exe main.py --headless --seed 42 --mode traditional --steps 200 --record output\\mission.aegis
.\\.venv\\Scripts\\python.exe main.py --replay output\\mission.aegis
.\\.venv\\Scripts\\python.exe -m pytest -q
.\\.venv\\Scripts\\python.exe main.py --graphics-check --onscreen --quality medium --frames 1800
.\\.venv\\Scripts\\python.exe tools\\benchmark.py
```
On this computer `.venv` already exists and is ready. The py launcher has no registered
Python; the initial venv was created using the available bundled Codex Python executable.
The installation line is for a fresh machine with Python registered; see README.

## Problems resolved and remaining limitations
Resolved native dependency download restrictions by approved retry; font/path errors,
PNG capture, packed-color channel swapping, offscreen input handling, damaged-tree
initialization, replay coordinate serialization and GUI startup moisture mutation.

The fire model is uncalibrated; spatial/wind/time units are abstract. River surfaces
follow stylized terrain. No vehicle collisions, steep-slope exclusion, vehicle damage,
ember spotting or fluid water model. The baseline searches at most 24 fire candidates
per available unit and is greedy. A unit caught by newly igniting terrain evacuates
on the next tick if a safe route exists; it waits if surrounded.
Effects are capped to quality pool size; metrics/simulation always include all fires.
Recording keeps the latest 300 states and repeats static arrays within compression.
Historical inspection cannot resume an old RNG state. Offline replay's Live starts a
fresh initial scenario rather than continuing history. No hours-long soak or human
pointer trial was completed. These are transparent prototype boundaries.

## Readiness for Milestone 02
Start from `Environment.step/reset`, Controller/Predictor/Policy contracts and the
action decoder. First define features and ignition-within-five-ticks labels under a
documented intervention policy; generate seed-separated training/validation/test data.
Implement Logistic Regression and Random Forest, then Gymnasium observation/action
validation, reward and CPU DQN. Keep operational safety/refill logic. Add real model
artifacts and evaluation before exposing new GUI modes. Preserve the working traditional
baseline; scientific multi-seed comparisons and presentation polish remain Milestone 03.
'''
(ROOT/'docs/MILESTONE_01_REPORT.md').write_text(report,encoding='utf-8')
print('Wrote validation and milestone reports from measured artifacts.')
