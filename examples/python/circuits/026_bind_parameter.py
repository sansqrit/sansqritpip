"""Leave a rotation angle symbolic and bind it later.
The same template is evaluated at two points without rebuilding it.
"""
import numpy as np
from sansqrit import CircuitIR, Parameter

theta = Parameter("theta")
template = CircuitIR(1).rx(theta, 0)
assert not template.is_bound() and template.num_parameters == 1

bound = template.bind({theta: np.pi / 3})
assert bound.is_bound()
assert np.isclose(bound.probabilities()["1"], 0.25)
assert np.isclose(template.bind({"theta": np.pi / 2}).probabilities()["0"], 0.5)
print(template.parameters)
