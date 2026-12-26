"""Long's exact Grover search.

Replacing both sign flips by a smaller matched phase reaches the marked item with probability exactly 1.
"""
import math

import numpy as np

from sansqrit.quantum import CircuitIR

n, N, target = 5, 32, 19
beta = math.asin(1 / math.sqrt(N))
iterations = math.ceil((math.pi / 2 - beta) / (2 * beta))
phi = 2 * math.asin(math.sin(math.pi / (4 * iterations + 2)) / math.sin(beta))

oracle = np.diag(np.where(np.arange(N) == target, np.exp(1j * phi), 1))
uniform = np.full(N, 1 / math.sqrt(N))
diffuser = np.eye(N) - (1 - np.exp(1j * phi)) * np.outer(uniform, uniform)

c = CircuitIR(n)
for q in range(n):
    c.h(q)
for _ in range(iterations):
    c.unitary(oracle, range(n - 1, -1, -1))
    c.unitary(diffuser, range(n - 1, -1, -1))

probability = abs(c.statevector()[target]) ** 2
assert abs(probability - 1) < 1e-10
print("found item", target, "with probability %.12f in %d rounds" % (probability, iterations))
