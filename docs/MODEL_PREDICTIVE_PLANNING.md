# Receding-horizon rollout planning

Plan generation is shared with the hybrid. For sampling, copy the mission and use two common exogenous
random-stream seeds across each candidate. Run eight fire and vehicle ticks per branch. Score mean new
damage, water use and one-tick residual ignition hazard. Replan after six live ticks. Report estimates and
variance as samples. If the deterministic budget is exhausted, use reference orders and record the reason.
See HYBRID_INTELLIGENCE_GUIDE for the objective, examples and the continuation experiment.
