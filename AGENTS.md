# AEGIS engineering instructions

Current authorized assignment is AEGIS 2.0 Milestone 04B. The prior workspace lacked
04A artifacts. Treat reconstructed foundation experiments as new evidence. Preserve original model artifacts,
reports and evaluation data. Use versioned policies and independent scenario partitions.
Preserve Milestone 01 features. Never represent rules or untrained policies as learned AI.
Split prediction data by complete terrain seeds; reserve validation/test seeds. Labels
estimate new ignition within 5, 15 or 30 ticks without additional suppression under fixed weather.
Keep counterfactual rollouts detached; no future information or live RNG consumption.
Record real training budgets, checkpoint selection, evaluation and negative results.

Keep simulation/agents/timeline independent of Panda3D. NumPy arrays are authoritative.
Use synchronous fire transitions, bounded probabilities and independent seeded random
streams. Protect water/roads, preserve burn history, and distinguish suppression from
total fuel loss. Vehicles cannot enter active fire or inaccessible terrain.

All work stays local, CPU friendly, offline after dependency installation. No external
APIs, datasets, CUDA, paid services or unrelated system changes. Use .venv and pinned
dependencies. Prefer 3.11 when available, otherwise a compatible discovered runtime.

Maintain docs/PROJECT_BLUEPRINT.md, TECHNICAL_GUIDE.md, LEARNING_GUIDE.md,
DEVELOPMENT_LOG.md, VALIDATION_REPORT.md and MILESTONE_01_REPORT.md. Document decisions
before significant changes and actual verification afterwards. Do not fabricate test,
FPS, memory, screenshot or scientific evidence. Run pytest and integrated headless and
graphics checks before declaring completion. Mark environmental limits explicitly.
Maintain DATASET_REPORT, PREDICTION_REPORT, RL_TRAINING_REPORT, AI_ARCHITECTURE and
MILESTONE_02_REPORT. Use trusted local artifacts and strict schema/version checks.

Follow the architecture and acceptance matrix in docs.
Keep the 04B frozen selection, role of the learned actor, fallback trace and unseen reserve explicit.
