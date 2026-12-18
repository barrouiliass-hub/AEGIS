"""Two independent neighbor hazards should yield one ignition probability of 0.44."""
from math import prod

hazards = [.20,.30]
survivals = [1-hazard for hazard in hazards]
risk = 1-prod(survivals)
print(f'Neighbor survival factors {survivals}; combined ignition risk {risk:.2f}')
for uniform_draw in (.25,.52):
    print(f'Draw {uniform_draw:.2f} ignites: {uniform_draw < risk}')
assert abs(risk-.44)<1e-10
