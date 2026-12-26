"""250 independent Bell pairs: 500 qubits, 500 stored amplitudes.

Structure used: the register falls apart into groups that no gate connects.
"""
from sansqrit.lower_a27 import SeparableState
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(500)
for q in range(0, 500, 2):
    c.h(q).cx(q, q + 1)
state = SeparableState(c)
shots = state.sample(5, seed=4)

assert len(state.groups) == 250 and state.stored == 500
assert abs(state.probability("0" * 500) / 0.5**250 - 1) < 1e-9
assert state.probability("10" + "0" * 498) == 0
assert (shots[:, 0::2] == shots[:, 1::2]).all()
print("stored amplitudes:", state.stored)
