"""Enumerate the two assignments that Hungarian optimization solves at full scale."""
from itertools import permutations

score=((9,8),(7,2))
values={}
for targets in permutations(range(2)):
    values[targets]=sum(score[unit][target] for unit,target in enumerate(targets))
    print('Unit-to-target index assignment',targets,'total',values[targets])
winner=max(values,key=values.get)
assert winner==(1,0)
print('Optimal total is 15, compared with 11 from dispatching unit 0 greedily.')
