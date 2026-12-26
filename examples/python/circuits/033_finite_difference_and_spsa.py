"""Compare three gradient estimators on a shared parameter.
The parameter appears in two gates, so the chain rule sums both: d/dt cos(2t).
"""
import numpy as np
from sansqrit import CircuitIR, Parameter, PauliSum
from sansqrit.quantum.gradients import finite_difference_gradient, parameter_shift_gradient, spsa_gradient

t = Parameter("t")
c = CircuitIR(1).ry(t, 0).ry(t, 0)
z = PauliSum.from_dict({"Z": 1.0})
exact = -2 * np.sin(2 * 0.3)

assert np.isclose(parameter_shift_gradient(c, z, {t: 0.3}).gradient[0], exact)
assert np.isclose(finite_difference_gradient(c, z, {t: 0.3}).gradient[0], exact, atol=1e-5)
assert np.isclose(spsa_gradient(c, z, {t: 0.3}, c=0.001, samples=4, seed=2).gradient[0], exact, atol=1e-4)
print(round(exact, 6))
