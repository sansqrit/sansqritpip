"""Rotated pairs on 500 qubits, stored pair by pair.

Structure used: the state is a product of 250 two-qubit states.
"""
import math
from sansqrit.factor_backend import FactorState
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(500)
for q in range(0, 500, 2):
    c.ry(0.02 * (q // 2 % 5 + 1), q).cx(q, q + 1)
state = FactorState.from_circuit(c)
expected = math.prod(math.cos(0.01 * (k % 5 + 1)) for k in range(250))

assert abs(state.amplitude(0) - expected) < 1e-12
assert abs(state.amplitude(0b11) - expected * math.tan(0.01)) < 1e-12
assert state.amplitude(0b01) == 0
assert state.stored_amplitudes <= 1000
print("amplitude of all zeros:", round(expected, 6))
