"""Limit: the tableau cannot hold a T gate.

A typed error is raised instead of an approximation.
"""
from sansqrit.errors import SansqritError
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.sampler_a29 import StabilizerState

c = CircuitIR(100).h(0).t(0)
try:
    StabilizerState.from_circuit(c)
    message = ""
except SansqritError as error:
    message = f"{type(error).__name__}: {error}"

assert message
assert StabilizerState.from_circuit(CircuitIR(100).h(0).s(0)).expectation({0: "Y"}) == 1
print(message[:70])
