# Arrival-aware predictive heuristic

The route estimate picks the first available trained horizon covering the predicted arrival tick. When the
target already burns, candidate urgency uses the largest risk among nearby eligible cells. When the target
is healthy, the interception candidate uses its own probability and remaining fuel, then normalizes by route
cost. Routes, deadlines and execution use the live physical state. The held-out comparison to coordinated
nonpredictive suppression provides the controlled forecast-ranking contrast.
