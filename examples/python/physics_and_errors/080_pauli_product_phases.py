"""Multiply Pauli words and keep the phase.

X times Z equals -iY on one qubit, and two anticommuting letter pairs make words commute.
"""
import numpy as np
from sansqrit.faults_a36 import commute, pauli, product, word_text

x, y, z = pauli("X0"), pauli("Y0"), pauli("Z0")
xz = product(x, z)
assert xz[:2] == y[:2] and (xz[2] - y[2]) % 4 == 3
assert not commute(x, z)
assert commute(pauli("X0 X1"), pauli("Z0 Z1"))
matrix_x, matrix_y, matrix_z = np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
assert np.allclose(matrix_x @ matrix_z, -1j * matrix_y)
assert word_text(pauli("X0 Z3")) == "X0 Z3"
print(word_text(xz), "with phase", (xz[2] - y[2]) % 4)
