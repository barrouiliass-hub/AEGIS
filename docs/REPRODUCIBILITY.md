# Reproducing AEGIS v2.0.0

Use the 64-bit Python 3.12 Windows environment documented in the [README](../README.md). The lock file lists the release dependency versions and the PyTorch CPU wheel index. Commands below use the environment's Python.

## Verify the release locally

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py --recommended-v4 --headless --preset multiple --steps 12
.\.venv\Scripts\python.exe tools\m04_benchmark.py --audit
```

The audit reruns both final learned selectors across their existing reserve, checks each preservation result and reports action counts, fallbacks and actor parameter changes. It requires no retraining. The [versioned benchmark](../experiments/m04b/final.json) captures the 264 final episodes.

## Rerun the paired benchmark

Run in a separate checkout of the same commit using its own virtual environment. The benchmark script protects the saved JSON from replacement. Move the reference result aside **in the reproduction checkout** before running the command.

```powershell
Move-Item -LiteralPath experiments\m04b\final.json -Destination experiments\m04b\reference-final.json
.\.venv\Scripts\python.exe tools\m04_benchmark.py
```

Keep the shipped trained models and frozen-selection file in place for this comparison. The runner saves a new `final.json`. Compare episode-level results by terrain seed and controller. Timings and resident memory depend on the machine. Read how the terrain reserve, metrics and paired estimates were defined in the [benchmark report](AEGIS_2_BENCHMARK_REPORT.md).

## Generate synthetic data

```powershell
.\.venv\Scripts\python.exe lab.py dataset --train 4 --calibration 2 --validation 2 --test 2 --output output\dataset-smoke.npz
.\.venv\Scripts\python.exe lab.py dataset
```

The smoke command generates a smaller dataset with its own local output. The default command generates the original-size data. Run `tools/m04_forecasts.py` in a separate copy to regenerate the multi-horizon dataset and refit the long-horizon models. Keep published checkpoints and their paired predictors together for inference. The [data card](DATA_CARD.md) describes split sizes and labels. The [04B milestones](MILESTONE_04B_REPORT.md) and [technical guide](TECHNICAL_GUIDE.md) record the staged expert and PPO workflow.

## Native verification

```powershell
.\.venv\Scripts\python.exe main.py --graphics-check --onscreen --quality low --frames 120
.\.venv\Scripts\python.exe tools\m04_graphics.py --frames 1500
```

The longer check writes screenshots and telemetry to `output/m04b`. Use a reproduction checkout to keep the archived captures intact. Performance commands and prior measured results are in the [validation report](AEGIS_2_VALIDATION_REPORT.md).
