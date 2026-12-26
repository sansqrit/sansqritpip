"""Adjoint differentiation needs one pass, whatever the number of parameters.

Its result agrees with parameter shift and finite differences on a 36-parameter circuit.
"""
import numpy as np

from sansqrit.quantum import PauliSum, finite_difference_gradient, hardware_efficient_ansatz, parameter_shift_gradient
from sansqrit.quantum.advanced import adjoint_gradient

circuit = hardware_efficient_ansatz(3, 5)
H = PauliSum(3, {"ZZI": 1.0, "IXX": 0.5, "YIY": -0.3})
x = np.random.default_rng(100).uniform(-np.pi, np.pi, circuit.num_parameters)

adjoint = adjoint_gradient(circuit, H, x)
shift = parameter_shift_gradient(circuit, H, x)
finite = finite_difference_gradient(circuit, H, x)

assert np.allclose(adjoint.gradient, shift.gradient)
assert np.allclose(adjoint.gradient, finite.gradient, atol=1e-5)
print("evaluations: adjoint %d, parameter shift %d" % (adjoint.evaluations, shift.evaluations))
