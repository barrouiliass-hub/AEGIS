"""Use identical standardized features with two illustrative fitted coefficient vectors."""
from math import exp

fuel,moisture=.7,.2
standardized=((fuel-.5)/.2,(moisture-.3)/.1)
for horizon,bias,weights in ((5,-2,(.7,-.35)),(15,-1.2,(1,-.45))):
    z=bias+sum(weight*value for weight,value in zip(weights,standardized))
    probability=1/(1+exp(-z))
    print(f'{horizon:2} ticks: standardized {tuple(round(x,2) for x in standardized)}, z={z:+.2f}, p={probability:.3f}')

# Expected probabilities are approximately .279 and .562.
