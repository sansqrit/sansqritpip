"""The full unitary of a 30-qubit GHZ circuit, exact.

Structure used: the circuit is Clifford with a very regular matrix.
"""
from fractions import Fraction
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import ghz_circuit

m = MatrixEngine().fold_circuit(ghz_circuit(30), exact=True)
ends = [m.entry(0, 0), m.entry(2**30 - 1, 0)]

assert all(a * a == Fraction(1, 2) for a in ends)
assert m.entry(1, 0) == 0
assert m.nnz == 2 * 2**30  # two entries in every column of H times a permutation
assert m.node_count < 300
print("nodes:", m.node_count)
