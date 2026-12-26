"""Grover's two reflections as matrices.

The oracle is a diagonal of signs and the diffuser equals 2|s><s| - I up to a global sign.
"""
import numpy as np

from sansqrit.quantum.textbook import grover_diffusion, grover_oracle

n, N = 3, 8
oracle = grover_oracle(n, [2, 5]).unitary_matrix()
diffuser = grover_diffusion(n).unitary_matrix()

signs = np.ones(N)
signs[[2, 5]] = -1
uniform = np.full(N, 1 / np.sqrt(N))
reflection = 2 * np.outer(uniform, uniform) - np.eye(N)

assert np.allclose(oracle, np.diag(signs))
assert np.allclose(diffuser, -reflection)
print("oracle diagonal:", np.real(np.diag(oracle)).astype(int).tolist())
