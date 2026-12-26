"""SWAP equals three alternating CNOTs.
The exact unitaries agree, and a marked state really moves between wires.
"""
import numpy as np
from sansqrit import CircuitIR

swap = CircuitIR(2).swap(0, 1)
three = CircuitIR(2).cx(0, 1).cx(1, 0).cx(0, 1)

assert np.allclose(swap.unitary_matrix(), three.unitary_matrix())
moved = CircuitIR(2).x(0).swap(0, 1)
assert moved.probabilities() == {"10": 1.0}
print("SWAP = CX CX CX")
