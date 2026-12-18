# AEGIS 2.0 validation report

- Baseline before modifications: 70 tests passed. Final full run: **77 tests passed**, no failures/errors.
- Verified `pip check`, `compileall`, and the Windows launcher in a 12-tick CPU headless run.
- Verified scenario partitions, cumulative labels, ineligible-cell masks, planning state/RNG isolation, joint
  plan safety, numerical budget, fallback, checkpoint compatibility, expert data and actor parameter updates.
- The actual native window exercised three forecast horizons, Strategy Explorer rollout scores, learned
  probabilities, synchronized comparison, broadcast weather, asset-backed benchmark, and replay isolation.
- All six standalone Python learning examples executed. Output is in `output/m04b/learning-examples.txt`.

## Native planning workload

The Intel(R) Iris(R) Xe Graphics rendered 1,500 frames at 1280×720 with a real simulation step every
20 frames, active forecasting and bounded planning. Average **19.5 FPS** over
76.9 s and 75 timed ticks. Frame P95 175.8 ms,
P99 615.6 ms. Planner P50 191.6 ms, P95
423.8 ms. Startup 7.0 s. Process RSS samples ranged
from 587.7 to 594.2 MiB. The preceding medium run measured
36.4 FPS and P99 278.9 ms. Medium quality fell below the 30 FPS target
on repeat. The measurements include variability from the desktop and synchronous rollout work.

## Lower-cost classroom workload

With Low quality and one simulation tick every 30 rendered frames, the timing-only
run averaged **75.0 FPS** (uncapped) across 1,800 frames and 60 ticks.
Frame P95 was 28.5 ms and P99 was 113.7 ms. Planner P95 was
290.0 ms. RSS ranged from 428.9 to 439.1 MiB.
The scientific planner, horizon and draw count are unchanged. Use Low and a slower rate or step manually
during the classroom demonstration. Occasional pauses remain. These are bounded scripted checks.
Human usability and long-duration stability were outside the measured run.

Native outputs and inspected captures are in `output/m04b`. Windows reported a foreground-focus warning
during the sandbox graphics test, and the renderer still produced valid frames. Foundation and final tests
address simulation effectiveness only. No real-world operational validation has been run.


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
