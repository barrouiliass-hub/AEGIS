# Why the original learned policies intervened too little

The Milestone 02 evaluation remains in `experiments/controllers.json`. We replayed the
two original selected DQN checkpoints on twelve separate validation terrains, 42000–42011.
`tools/m03_diagnose.py` saved the action, decoded command, acceptance, unit paths and
positions, reward terms, water and damage at each decision in
`experiments/m03/historical_diagnosis.json`. These terrains are separate from the final
test reserve. The diagnostic used the original executor before the Milestone 03 vehicle
changes. Episode paths are illustrative and remain tied to their terrain seed.

| Measured diagnostic | Standard DQN | Predictive DQN |
| --- | ---: | ---: |
| Decisions | 759 | 799 |
| Assign command selections | 654 | 237 |
| Accepted assign selections, including repeats | 287 | 40 |
| Hold selections | 0 | 562 |
| Maintain selections | 9 | 0 |
| Refill selections | 96 | 0 |
| Rejected with no unreserved reachable fire | 320 | 196 |
| Rejected by mandatory water operation | 47 | 1 |
| Mean water use, simulation units | 162.67 | 30.67 |
| Mean old net displacement | 85.25 | 5.25 |
| Mean mission ticks | 252.17 | 265.50 |
| Mean forest damage | 35.00% | 34.86% |

An unavailable assignment could win the Q argmax. The same command then reached
`strategic.execute`, which correctly rejected it. A Hold was legal on an idle unit
and could also interrupt an assigned unit. A successful assignment could be repeated
without making a new objective, so the accepted count is an upper bound on new
assignments. The historical simulator allowed only burning-cell targets. A learned
risk signal for a nearby healthy cell could not itself trigger a protective effect.
These are confirmed restrictions. A log saying no fire remained also could not show
whether responders contained it or existing fuels simply ran out.

Both saved replay buffers contained 12,000 transitions. Observed values respected the
declared [0,1] scale. Median interval reward was −0.527 for standard and −0.526 for
predictive. The full distributions and exploration samples are in the trace. Training
logs retained epsilon and returns but had no historical per-update neural losses.
The broad sector summary lacked exact executable routes and did not flag valid
choices. A four-tick decision span delayed feedback on long routes, and resource costs
could make passivity attractive in several states. Those are plausible contributors,
with no claim that one explains the full deficit. Safety rejection itself is correct.

The revised system computes reachable candidates before selection, uses identical masks
for both learned policies, and keeps a separate interception action with a real water
cost and temporary protection. Hold is available when a unit has work to cancel.
Refill is available at or below 65% of capacity if a station is reachable. Maintain is
always available. Shared route cost, candidate state, and feasibility are observable.
Only the predictive variant receives forecast inputs. See the benchmark report for the
equal-budget DQN and PPO probes and the reserved results.
