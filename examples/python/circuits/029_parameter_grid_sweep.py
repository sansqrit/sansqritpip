"""Expand one template over a grid of parameter values.
The sweep gives the Cartesian product of the values in order.
"""
import numpy as np
from sansqrit import CircuitIR, Parameter

a, b = Parameter("a"), Parameter("b")
c = CircuitIR(2).ry(a, 0).ry(b, 1)
grid = {a: [0.0, np.pi], b: [0.0, np.pi / 2, np.pi]}
circuits = c.sweep(grid)

assert len(circuits) == 6
p1 = sorted(round(sum(p for k, p in x.probabilities().items() if k[0] == "1"), 6) for x in circuits)
assert p1 == [0.0, 0.0, 0.5, 0.5, 1.0, 1.0]
print(len(circuits), "bound circuits")
