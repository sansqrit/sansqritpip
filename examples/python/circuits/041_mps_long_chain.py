"""Use the matrix product state backend for a low-entanglement chain.
A 40-qubit GHZ state needs only bond dimension 2.
"""
from sansqrit.mps import MPSEngine

engine = MPSEngine(40, max_bond_dim=8, seed=1)
engine.H(0)
for q in range(39):
    engine.CNOT(q, q + 1)

assert engine.max_current_bond == 2
assert abs(engine.expectation_zz(0, 39) - 1.0) < 1e-9
assert abs(engine.expectation_z(20)) < 1e-9
print("bond dimension", engine.max_current_bond)
