# Final validation report

## Executed and passed

- Baseline pytest before changes had 61 passes. Full final pytest had **70 passes**, zero failures/errors,
  in 55.16 s as recorded in `output/m03-final.xml`.
- Both Gymnasium and SB3 checkers ran. Tests exercised real PPO optimizer updates,
  reload, zero probabilities on masked actions, digest rejection, reward, partitions,
  reproducible presets, benchmark parsing, and all prior tests.
- `pip check` and `compileall` passed. The Windows launcher executed a 24-tick
  headless predictive mission and recorded 1 actual preventive wetting.
- Native 1280×720 windows verified the heatmap, true policy probabilities, projected terrain
  picking, ignition callback, repeated resets, synchronized comparisons, presentation layout,
  actual water discharge, benchmark display, and historical isolation. The older 40-tick
  Milestone 02 recording was also loaded and inspected through its Q-value view.

## Measured graphics and stability

| Quality | Frames | Timed sim ticks | FPS | p50 frame ms | p95 ms | p99 ms | Startup s | Sampled RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| low | 900 | 30 | 82.77 | 7.67 | 19.42 | 133.75 | 11.50 | 513.9–518.1 |
| medium | 3,600 | 120 | 50.36 | 13.16 | 32.22 | 193.83 | 10.56 | 522.3–533.1 |
| high | 900 | 30 | 41.71 | 17.96 | 41.23 | 239.32 | 11.90 | 524.5–539.3 |

Renderer is Intel(R) Iris(R) Xe Graphics. Frame timings include a real simulation tick
every 30 frames, periodic weather changes, active forecasts, and visible effects and
inspector. Medium trial ran 71.5 seconds without monotonic
growth in sampled working memory. It did show frame-time spikes during tick updates.
The native figures are specific to this workload. Milestone 02's roughly 44 FPS arose
from a different workload. Process RSS is sampled and excludes graphics allocations.
Media are real frame captures in `output/m03`, including the prior application capture.

| Headless controller | Ticks | Ticks/s | Environment startup s | RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| traditional | 900 | 441.7 | 0.003 | 262.2 |
| standard_v3 | 900 | 181.9 | 2.909 | 326.4 |
| predictive_v3 | 900 | 141.5 | 0.030 | 370.2 |

Headless predictive deployment included a median prepared policy time of
14.30 ms and separately timed batched
feature extraction/inference of 4.58 ms across
20 uncached snapshots.
The inference preparation includes reachability and observation, whereas the network-only
comparison is in the benchmark report. Existing predictor model-only batch median was
1.771 ms on 1,600 rows.

## Executed failures and corrections

- Initial training probes could not write NumPy terminal observations added by SB3. Training
  now records scalar/JSON-native transition evidence. The three candidates were rerun.
- Initial wetting test targeted a cell outside the source's one-tick neighborhood. The
  corrected test validates pre/post modeled hazard for an adjacent cell.
- An offscreen startup failed to load Windows' font because the returned path had incorrect
  case for Panda3D's file resolver. Canonicalization and a fallback handle both cases.
- Visual review flagged vertically cropped presentation/compare views. The viewport now
  derives horizontal FOV from its aspect while retaining vertical FOV. The benchmark
  backdrop now covers the controls that it replaces. Geometry updates reuse vertex formats,
  preallocate rows and compute scalar terrain heights without allocating arrays.
- Windows emitted a focus warning in the sandbox. Captures and engine checks completed.

## Unverified and environmental limits

Human mouse usability, an hours-long soak, alternate operating systems and other graphics
hardware were not verified. Short frame tests do not establish lifetime memory stability.
Results concern a synthetic model with uncalibrated weather and fuel. A longer prediction
horizon and independent real-world validation are outside the executed experiments.

## Commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=output\m03-final.xml
.\.venv\Scripts\python.exe -m compileall -q aegis tools main.py lab.py
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality medium --frames 3600 --captures
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality low --frames 900
.\.venv\Scripts\python.exe tools\m03_graphics.py --quality high --frames 900
.\.venv\Scripts\python.exe tools\m03_runtime.py
.\.venv\Scripts\python.exe tools\m03_runtime.py --legacy
```
