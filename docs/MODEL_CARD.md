# AEGIS v2.0.0 model card

| Artifact | Origin | Intended use |
| --- | --- | --- |
| 5-tick deployed Logistic Regression | Original five-tick synthetic ignition dataset | Estimate new ignition within five simulation ticks. |
| 15- and 30-tick Logistic Regression | Independent fits on newer terrain-separated data | Supply conditional risk maps and arrival-aware candidate ranking. |
| Legacy standard and predictive DQN | Earlier AEGIS policy training | Compare historical learned methods. |
| Standard and Predictive Maskable PPO | Milestone 03, independent terrain partitions | Compare versioned strategic controllers under matched missions. |
| Expert clone and Hybrid Maskable PPO | Milestone 04B, compact actor over five coordinated strategies | Study expert imitation and bounded CPU fine-tuning. |

Forecast inputs are current simulation features. Their assumptions are constant weather and no new suppression. The hybrid receives 64 present-state features and a feasible-action mask, then selects among five strategies. The rollout planner and traditional dispatch run without a learned strategy actor. Models are trained for AEGIS and the CPU artifact paths are exercised by the release smoke checks.

The new actor training budget was 1,536 actual PPO decisions per seed across two seeds. Validation selected the shipped strategy checkpoint. The selected hybrid tied traditional dispatch on 24 reserved terrains and chose the traditional strategy on every audited decision. Masks and archive digests help check compatibility. Use project-supplied model files from a trusted checkout, since Joblib and SB3 model formats can deserialize executable Python objects.

[Forecast evidence](MULTI_HORIZON_PREDICTION.md) · [Historical policy training](MILESTONE_03_REPORT.md) · [Hybrid training and outcomes](MILESTONE_04B_REPORT.md) · [Deployment metadata](../models/m04b/deployment.json)
