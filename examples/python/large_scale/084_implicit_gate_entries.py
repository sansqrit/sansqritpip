"""Entries of a 500-wire gate that is never written out.

Structure used: a two-qubit gate is the identity on all other wires.
"""
from sansqrit.matrix_engine import MatrixEngine

cnot = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
gate = MatrixEngine().implicit_gate(500, [499, 0], cnot)  # control 499, target 0
control, other = 1 << 499, 1 << 250

assert gate.entry(control | other | 1, control | other) == 1
assert gate.entry(other, other) == 1
assert gate.entry(other | 1, other) == 0
assert gate.entry(control | 1, control | other) == 0
assert gate.apply({control: 0.6, 0: 0.8}) == {control | 1: 0.6, 0: 0.8}
print("side of the matrix: 2**500")
