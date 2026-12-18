"""Show the feasible softmax, expert cross entropy and PPO clipping arithmetic."""
from math import exp,log

logits=[0.,2.,1.]
mask=[True,False,True]
numerator=[exp(z) if valid else 0 for z,valid in zip(logits,mask)]
probabilities=[mass/sum(numerator) for mass in numerator]
print('Feasible probabilities', [round(p,3) for p in probabilities])
expert=2
print('Clone loss',round(-log(probabilities[expert]),3))
ratio,advantage,epsilon=1.5,2.,.2
unclipped=ratio*advantage
clipped=max(1-epsilon,min(1+epsilon,ratio))*advantage
print('PPO surrogate',min(unclipped,clipped),'from candidate terms',unclipped,clipped)
assert probabilities[1]==0 and abs(min(unclipped,clipped)-2.4)<1e-10
