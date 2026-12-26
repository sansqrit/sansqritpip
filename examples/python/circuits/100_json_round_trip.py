"""Save a parametrised circuit as JSON and load it again.
Symbolic parameters and measurements are preserved.
"""
import numpy as np
from sansqrit import CircuitIR, Parameter

theta = Parameter("theta")
c = CircuitIR(2, 2, name="ansatz").ry(2 * theta, 0).cx(0, 1).measure_all()
c.save("ansatz.json")
back = CircuitIR.load("ansatz.json")

assert back.name == "ansatz" and back.num_parameters == 1
assert back.to_dict() == c.to_dict()
p = back.bind({"theta": np.pi / 2}).count_ops()
assert p == c.count_ops()
print(back.draw())
