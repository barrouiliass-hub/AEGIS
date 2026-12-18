# Contributing to AEGIS

Keep `main` as the stable branch. Start feature and research branches from `develop`, and open pull requests into `develop`. Merge a verified release from `develop` into `main` and create the annotated release tag from that commit. Use a reviewable hotfix branch for urgent release repairs.

Use Python 3.12 and the pinned Windows CPU setup in the [README](README.md). Run `python -m pytest -q` and a headless CLI check before requesting review. UI changes should include the affected controls, a native smoke check, and screenshots where they clarify behavior.

For controller, fire-model or forecast changes, describe the hypothesis, independent terrain groups, comparable baseline, resource budget, and success threshold before tuning. Report paired outcomes and limitations. Keep deployment artifacts and their metadata together. Reproduce shipped experiments in a separate checkout as described in the [reproducibility guide](docs/REPRODUCIBILITY.md).

Use the [roadmap](ROADMAP.md) to identify a milestone. Include a reproducible scenario seed, command or example in relevant issues. Keep credentials, caches, local logs, new checkpoints, large generated data and machine-specific paths outside Git. Contributions follow the project's [MIT license](LICENSE).
