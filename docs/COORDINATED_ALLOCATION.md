# Coordinated fleet allocation

`fleet.coordinated` uses `ActionOptions` route graphs to construct vehicle–target edges. It assigns one
target per available unit using maximum-weight bipartite matching, with a zero-value dummy option for each
unit. Existing assignments and mandatory return-to-water states are protected. `apply_plan` rejects
duplicate targets or new paths containing inaccessible segments before mutating a unit. Each individual
vehicle still checks hazards before moving and can replan. The recorded experiment isolates coordination
with the periodic traditional dispatcher. See the 04A and 04B benchmark tables.
