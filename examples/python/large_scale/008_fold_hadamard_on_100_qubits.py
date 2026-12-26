"""Hadamard on all of 100 qubits, built factor by factor.

Structure used: a tensor product of one small matrix with itself.
"""
from fractions import Fraction
from sansqrit.exactforms_a35 import Cyclo
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

engine = MatrixEngine()
h = engine.fold_circuit(CircuitIR(1).h(0), exact=True)
big = h
for _ in range(99):
    big = engine.tensor_product(big, h)

assert big.node_count == 100
assert big.entry(0, 0) == Cyclo(1, [Fraction(1, 2**50)])
assert big @ big == engine.folds(exact=True).identity(100)
print("H on 100 qubits is its own inverse")
