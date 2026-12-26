"""Why order finding can start from |1>.

|1> is the equal superposition of the eigenvectors of modular multiplication with phases s/r.
"""
import numpy as np

N, a, r = 15, 2, 4
U = np.zeros((16, 16))
for x in range(16):
    U[(a * x) % N if x < N else x, x] = 1

eigenvectors = []
for s in range(r):
    v = sum(np.exp(-2j * np.pi * s * k / r) * np.eye(16)[pow(a, k, N)] for k in range(r)) / np.sqrt(r)
    assert np.allclose(U @ v, np.exp(2j * np.pi * s / r) * v)
    eigenvectors.append(v)

assert np.allclose(sum(eigenvectors) / np.sqrt(r), np.eye(16)[1])
print("|1> = sum of", r, "eigenvectors with phases", [s / r for s in range(r)])
