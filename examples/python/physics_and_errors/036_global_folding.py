"""Unitary folding stretches a circuit without changing what it computes.

The folded circuit U (U^dagger U)^k has three or five times the gates and the same output state.
"""
import numpy as np
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.science_a17 import fold_global

circuit = CircuitIR(3).h(0).cx(0, 1).ry(0.7, 2).cz(2, 1).rx(-0.4, 0)
for scale in (3, 5):
    folded = fold_global(circuit, scale)
    assert len(folded) == scale * len(circuit)
    assert np.allclose(folded.unitary_matrix(), circuit.unitary_matrix())
print("gates:", len(circuit), "->", len(fold_global(circuit, 5)))
