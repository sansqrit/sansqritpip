"""The quantum natural gradient rescales by the geometry of states.

For two independent Ry rotations the Fubini-Study metric is I/4, so the step is four times the gradient.
"""
import numpy as np

from sansqrit.quantum import CircuitIR, Parameter, PauliSum
from sansqrit.quantum.derivatives import gradient, natural_gradient, quantum_metric

a, b = Parameter("a"), Parameter("b")
circuit = CircuitIR(2).ry(a, 0).ry(b, 1)
H = PauliSum(2, {"IZ": 1.0, "ZI": 2.0})
x = [0.4, 1.2]

metric = quantum_metric(circuit, x)["metric"]
plain = gradient(circuit, H, x).gradient
natural = natural_gradient(circuit, H, x, regularization=1e-9)["direction"]

assert np.allclose(metric, np.eye(2) / 4, atol=1e-6)
assert np.allclose(plain, [-np.sin(0.4), -2 * np.sin(1.2)])
assert np.allclose(natural, 4 * plain, atol=1e-5)
print("plain", np.round(plain, 3).tolist(), "natural", np.round(natural, 3).tolist())
