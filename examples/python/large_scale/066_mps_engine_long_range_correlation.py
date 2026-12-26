"""Correlation between the ends of a 120-qubit chain in an MPS simulator.

Structure used: low entanglement across every cut.
"""
from sansqrit.mps import MPSEngine

engine = MPSEngine(120, seed=1)
engine.H(0)
for q in range(119):
    engine.CNOT(q, q + 1)

assert abs(engine.expectation_zz(0, 119) - 1) < 1e-9
assert abs(engine.expectation_z(60)) < 1e-9
assert engine.max_current_bond == 2
assert engine.dropped_weight < 1e-12
print("bond:", engine.max_current_bond)
