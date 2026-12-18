"""Use two common random draws to compare fleet plans under the same conditions."""
from random import Random
from statistics import mean,pstdev

for name,risk,water in (('suppress',.4,8),('wait',.65,0)):
    samples=[]
    for seed in (2,3):
        draws=Random(seed)
        damage=sum(draws.random()<risk for _ in range(4))
        score=damage+.012*water+.35*risk
        print(f'{name}, sample {seed}, new damage {damage}, objective {score:.3f}')
        samples.append(score)
    print(f'{name}: mean {mean(samples):.3f}, SD {pstdev(samples):.3f}')

# Each candidate sees the same draws per seed. The lower mean is the planner's choice.
