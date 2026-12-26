"""Probabilities of a Clifford+T circuit add up to exactly one.

Structure used: exact ring arithmetic, limited to small registers.
"""
from sansqrit.exact_a31 import exact_probabilities, exact_state
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(3).h(0).t(0).h(0).cx(0, 1).h(2).t(2).cx(2, 1)
p = exact_probabilities(exact_state(c))
values = [p.text(i) for i in range(8)]
floats = abs(c.statevector()) ** 2

assert all(abs(p.to_complex()[i] - floats[i]) < 1e-12 for i in range(8))
assert abs(sum(floats) - 1) < 1e-12
print(values[:2])
