# Three real AEGIS decisions

Recorded from the native demo in `output/m04b/decisions.json`. The planner columns are hypothetical eight-tick rollouts with two paired draws. The observed columns are actual six-tick live intervals.

## Planner response with effective suppression

**Preset seed 64, decision T018, observed T024.**
Before selection there were 98 active cells and 102 historically affected cells.
Wind was 140° at 7.0, with mean moisture 0.150.
The recorded 15-tick model example used cell (23, 14) with fuel 0.988,
moisture 0.150, density 0.967, and scaled fire distance
0.050. Its actual logistic score was `z=7.52580`, so `sigmoid(z)=0.99946`
and the recorded masked map contained `0.99946`. This inspected cell is the 15-tick map maximum.

| Candidate | Estimated new damage | Estimated water | Final threat | Mean objective ± sample SD | Actor probability |
| --- | ---: | ---: | ---: | --- | ---: |
| Traditional dispatch | 59.5 | 104.0 | 7.98 | 63.54 ± 5.22 | — |
| Coordinated suppression | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Risk-prioritized suppression | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Mixed suppression / interception | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Maintain assignments | 61.5 | 8.0 | 8.34 | 64.52 ± 5.21 | — |

The system selected **Traditional dispatch**. Fallback: none.
The actual transmitted orders and observed physical changes were:

- Engine 01: suppress, target (14, 13), 0 route steps. Position (12, 13) → (13, 13), water 52 → 12 u.
- Engine 02: Returning for water, target none, 6 route steps. Position (13, 5) → (10, 2), water 100 → 100 u.
- Engine 03: suppress, target (23, 9), 0 route steps. Position (22, 9) → (22, 8), water 84 → 44 u.

Actual outcome over the next six ticks: **51 new affected cells**, **6 extinguishments**, **0 wettings**, and **80 water units used**.

## Planner decision followed by substantial damage

**Preset seed 64, decision T012, observed T018.**
Before selection there were 43 active cells and 43 historically affected cells.
Wind was 35° at 2.0, with mean moisture 0.161.
The recorded 15-tick model example used cell (21, 15) with fuel 0.971,
moisture 0.093, density 0.917, and scaled fire distance
0.050. Its actual logistic score was `z=6.53744`, so `sigmoid(z)=0.99855`
and the recorded masked map contained `0.99855`. This inspected cell is the 15-tick map maximum.

| Candidate | Estimated new damage | Estimated water | Final threat | Mean objective ± sample SD | Actor probability |
| --- | ---: | ---: | ---: | --- | ---: |
| Traditional dispatch | 65.5 | 84.0 | 7.67 | 69.19 ± 5.61 | — |
| Coordinated suppression | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Risk-prioritized suppression | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Mixed suppression / interception | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Maintain assignments | — | — | — | Same executable fleet orders as an earlier candidate | — |

The system selected **Traditional dispatch**. Fallback: none.
The actual transmitted orders and observed physical changes were:

- Engine 01: suppress, target (14, 12), 0 route steps. Position (12, 12) → (12, 13), water 92 → 52 u.
- Engine 02: Returning for water, target none, 12 route steps. Position (13, 11) → (13, 5), water 100 → 100 u.
- Engine 03: suppress, target (24, 9), 4 route steps. Position (18, 9) → (22, 9), water 100 → 84 u.

Actual outcome over the next six ticks: **58 new affected cells**, **4 extinguishments**, **0 wettings**, and **56 water units used**.
This response left substantial fire growth. Short stochastic rollouts did not remove the active
front, and limited vehicle availability and travel constrained the alternatives. The records show
what happened under the selected plan. They cannot establish the observed outcome of a different plan.

## Learned strategy selection

**Preset seed 64, decision T000, observed T006.**
Before selection there were 4 active cells and 4 historically affected cells.
Wind was 35° at 2.0, with mean moisture 0.161.
The recorded 15-tick model example used cell (24, 18) with fuel 0.934,
moisture 0.066, density 0.813, and scaled fire distance
0.050. Its actual logistic score was `z=2.41697`, so `sigmoid(z)=0.91811`
and the recorded masked map contained `0.91811`. This inspected cell is the 15-tick map maximum.

| Candidate | Estimated new damage | Estimated water | Final threat | Mean objective ± sample SD | Actor probability |
| --- | ---: | ---: | ---: | --- | ---: |
| Traditional dispatch | — | — | — | Network inference | 80.87% |
| Coordinated suppression | — | — | — | Network inference | 5.32% |
| Risk-prioritized suppression | — | — | — | Same executable fleet orders as an earlier candidate | — |
| Mixed suppression / interception | — | — | — | Network inference | 6.88% |
| Maintain assignments | — | — | — | Network inference | 6.92% |

The system selected **Traditional dispatch**. Fallback: none.
The actual transmitted orders and observed physical changes were:

- Engine 01: suppress, target (14, 12), 11 route steps. Position (10, 3) → (12, 7), water 100 → 100 u.
- Engine 02: suppress, target (18, 14), 16 route steps. Position (10, 4) → (13, 7), water 100 → 100 u.
- Engine 03: suppress, target (24, 9), 16 route steps. Position (10, 5) → (13, 8), water 100 → 100 u.

Actual outcome over the next six ticks: **16 new affected cells**, **0 extinguishments**, **0 wettings**, and **0 water units used**.
