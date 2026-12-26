"""Ask a stabilizer state for exact Pauli expectation values.
For a Bell pair XX = 1, YY = -1, ZZ = 1 and single-qubit values vanish.
"""
from sansqrit import CircuitIR, StabilizerState

state = StabilizerState.from_circuit(CircuitIR(2).h(0).cx(0, 1))

assert state.expectation({0: "X", 1: "X"}) == 1
assert state.expectation({0: "Y", 1: "Y"}) == -1
assert state.expectation({0: "Z", 1: "Z"}) == 1
assert state.expectation({0: "Z"}) == 0
print("Bell stabilizers verified")
