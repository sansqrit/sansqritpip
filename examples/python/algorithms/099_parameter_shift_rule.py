"""The parameter-shift rule gives exact gradients.

A circuit with a shared, scaled parameter is differentiated and compared with the analytic derivative.
"""
import math

from sansqrit.quantum import CircuitIR, Parameter, PauliSum, parameter_shift_gradient

theta = Parameter("theta")
circuit = CircuitIR(2).ry(theta, 0).ry(2 * theta, 1)
observable = PauliSum(2, {"ZZ": 1.0})
x = 0.37

result = parameter_shift_gradient(circuit, observable, [x])
# <ZZ> = cos(x) cos(2x)
exact = -math.sin(x) * math.cos(2 * x) - 2 * math.cos(x) * math.sin(2 * x)

assert math.isclose(result.gradient[0], exact, rel_tol=1e-10)
assert result.method == "parameter_shift" and result.evaluations == 4
print("gradient %.8f, exact %.8f" % (result.gradient[0], exact))
