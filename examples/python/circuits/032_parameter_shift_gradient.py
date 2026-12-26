"""Get an exact gradient with the parameter-shift rule.
For <Z> after Ry(a) Rx(b) the answer is known: cos(a)cos(b).
"""
import numpy as np
from sansqrit import CircuitIR, Parameter, PauliSum
from sansqrit.quantum.gradients import parameter_shift_gradient

a, b = Parameter("a"), Parameter("b")
c = CircuitIR(1).ry(a, 0).rx(b, 0)
result = parameter_shift_gradient(c, PauliSum.from_dict({"Z": 1.0}), {a: 0.4, b: 1.1})

exact = {"a": -np.sin(0.4) * np.cos(1.1), "b": -np.cos(0.4) * np.sin(1.1)}
assert np.allclose(result.gradient, [exact[p.name] for p in result.parameters])
print(result.method, result.evaluations, "evaluations")
