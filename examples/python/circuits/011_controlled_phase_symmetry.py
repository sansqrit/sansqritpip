"""Controlled phase marks only the |11> state and is symmetric in its qubits.
Half angles of CP and CNOTs rebuild it exactly, a standard decomposition.
"""
import numpy as np
from sansqrit import CircuitIR

t = 0.77
direct = CircuitIR(2).cp(t, 0, 1).unitary_matrix()
built = CircuitIR(2).p(t / 2, 0).p(t / 2, 1).cx(0, 1).p(-t / 2, 1).cx(0, 1)

assert np.allclose(direct, np.diag([1, 1, 1, np.exp(1j * t)]))
assert np.allclose(built.unitary_matrix(), direct)
assert np.allclose(CircuitIR(2).cp(t, 1, 0).unitary_matrix(), direct)
print("CP(t) decomposed into 2 CNOT and 3 phases")
