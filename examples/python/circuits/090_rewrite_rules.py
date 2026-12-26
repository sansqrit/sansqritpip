"""Simplify with proven rewrite rules that keep the global phase.
Gates separated by a commuting gate still cancel.
"""
import numpy as np
from sansqrit import CircuitIR, rewrite_circuit

c = CircuitIR(2).s(0).cz(0, 1).s(0).cx(0, 1).z(0).cx(0, 1)
better, report = rewrite_circuit(c)

assert len(better) < len(c)
assert np.allclose(better.unitary_matrix(), c.unitary_matrix())
print(len(c), "->", len(better), "gates")
