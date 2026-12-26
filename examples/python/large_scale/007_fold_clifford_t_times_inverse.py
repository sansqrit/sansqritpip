"""A Clifford+T circuit times its inverse is exactly the identity.

Structure used: exact folding, so no rounding residue can remain off the diagonal.
"""
from sansqrit.matrix_engine import MatrixEngine
from sansqrit.quantum.circuit_ir import CircuitIR

engine = MatrixEngine()
c = CircuitIR(3).h(0).t(0).cx(0, 1).t(1).h(2).cx(1, 2).tdg(2)
forward = engine.fold_circuit(c, exact=True)
back = engine.fold_circuit(c.inverse(), exact=True)
product = back @ forward

assert product == engine.folds(exact=True).identity(3)
assert product.node_count == 3
assert forward != engine.folds(exact=True).identity(3)
print("exact identity")
