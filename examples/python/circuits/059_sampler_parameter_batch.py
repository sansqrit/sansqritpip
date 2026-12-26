"""Sample several parameter values in one Sampler call.
Angles 0 and pi give deterministic opposite outcomes.
"""
import math
from sansqrit import CircuitIR, Parameter, Sampler

theta = Parameter("theta")
c = CircuitIR(1, 1).rx(theta, 0).measure(0, 0)
result = Sampler(seed=2).run([c, c, c], [[0.0], [math.pi], [math.pi / 2]], shots=1000)
zero, one, half = result.counts

assert zero == {"0": 1000} and one == {"1": 1000}
assert 420 < half["1"] < 580
quasi = result.quasi_dists()
assert abs(sum(quasi[2].values()) - 1.0) < 1e-12
print(half)
