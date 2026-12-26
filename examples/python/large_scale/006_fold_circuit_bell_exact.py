"""The matrix of the Bell circuit with exact square roots.

Structure used: Clifford+T gates have entries in an exact number ring.
"""
from fractions import Fraction
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

m = MatrixEngine().fold_circuit(CircuitIR(2).h(0).cx(0, 1), exact=True)
top, bottom = m.entry(0, 0), m.entry(3, 0)

assert top == bottom
assert top * top == Fraction(1, 2)
assert abs(complex(top) - 2**-0.5) < 1e-15
assert m.entry(1, 0) == 0 and m.entry(2, 0) == 0
print("amplitude squared: 1/2")
