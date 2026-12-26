"""Check the defining operators of a graph state on a 200-qubit ring.

Structure used: graph states are stabilizer states.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sampler_a29 import StabilizerState

n = 200
c = CircuitIR(n)
for q in range(n):
    c.h(q)
for q in range(n):
    c.cz(q, (q + 1) % n)
state = StabilizerState.from_circuit(c)

for q in (0, 57, 199):
    assert state.expectation({(q - 1) % n: "Z", q: "X", (q + 1) % n: "Z"}) == 1
assert state.expectation({3: "Z"}) == 0
assert state.expectation({3: "X"}) == 0
print("ring operators are all +1")
