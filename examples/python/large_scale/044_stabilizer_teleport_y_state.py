"""Teleport the +i state with controlled corrections.

Structure used: all gates are Clifford; measurements are replaced by controls.
"""
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sampler_a29 import StabilizerState

c = CircuitIR(3).h(0).s(0)        # message
c.h(1).cx(1, 2)                   # shared pair
c.cx(0, 1).h(0)                   # sender
c.cx(1, 2).cz(0, 2)               # corrections
state = StabilizerState.from_circuit(c)

assert state.expectation({2: "Y"}) == 1
assert state.expectation({2: "X"}) == 0
assert state.expectation({2: "Z"}) == 0
assert state.expectation({0: "Y"}) == 0  # the sender no longer has it
print("Y on the receiver: +1")
