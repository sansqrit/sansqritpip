"""A QUBO written as a diagonal Pauli operator.

The diagonal of the matrix must equal the QUBO energies.
"""
import numpy as np
import sansqrit as sq

q = sq.QUBO([[1.0, -2.0, 0.0], [0.0, 3.0, 1.5], [0.0, 0.0, -1.0]], offset=0.5)
op = q.to_pauli_sum()

matrix = np.asarray(op.to_matrix())
assert np.allclose(matrix, np.diag(np.diag(matrix)))
energies = sorted(q.energy([(k >> i) & 1 for i in range(3)]) for k in range(8))
assert np.allclose(sorted(np.diag(matrix).real), energies)
assert abs(np.diag(matrix).real.min() - q.brute_force()[1]) < 1e-9
print(np.round(np.diag(matrix).real, 2).tolist())
