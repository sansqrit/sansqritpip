"""Gate angles can be formulas of a parameter.
The value of 2*theta + pi/4 and of cos(theta) is checked against NumPy.
"""
import numpy as np
from sansqrit import CircuitIR, Parameter
from sansqrit.quantum import parameters as P

theta = Parameter("theta")
c = CircuitIR(1).ry(2 * theta + np.pi / 4, 0).p(P.cos(theta), 0)
x = 0.35
first, second = c.bind({theta: x})

assert np.isclose(first.numeric_params()[0], 2 * x + np.pi / 4)
assert np.isclose(second.numeric_params()[0], np.cos(x))
print(first.numeric_params(), second.numeric_params())
