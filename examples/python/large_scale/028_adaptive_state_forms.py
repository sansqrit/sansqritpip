"""A state that keeps each part in the smallest form, on 60 qubits.

Structure used: a GHZ block of 30 qubits and 30 untouched qubits.
"""
from sansqrit.adaptive_a35 import AdaptiveState
from sansqrit.quantum.circuit_ir import CircuitIR

c = CircuitIR(60).h(0)
for q in range(29):
    c.cx(q, q + 1)
state = AdaptiveState(60)
state.run(c)
forms = state.forms()

assert len(forms) == 31
assert max(qubits for _, qubits, _ in forms) == 30
assert abs(state.amplitude(2**30 - 1) - 2**-0.5) < 1e-12
assert state.amplitude(2**45) == 0
assert state.bytes < 10_000
print("parts:", len(forms), "bytes:", state.bytes)
