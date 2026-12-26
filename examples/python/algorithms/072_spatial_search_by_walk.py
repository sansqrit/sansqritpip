"""Childs-Goldstone search: a walk on the complete graph finds a marked vertex.

With hopping 1/N and an energy on the target, probability one is reached at time pi*sqrt(N)/2.
"""
import math

import numpy as np

from sansqrit.quantum.advanced import continuous_quantum_walk

N, marked = 64, 17
H = -np.full((N, N), 1 / N)
H[marked, marked] -= 1
uniform = np.full(N, 1 / math.sqrt(N))

# the Hamiltonian is not started from one vertex, so sum the walks from all of them
time = math.pi * math.sqrt(N) / 2
amplitude = sum(uniform[s] * continuous_quantum_walk(H, time, start=s)["state"][marked] for s in range(N))

assert abs(abs(amplitude) ** 2 - 1) < 1e-9
print("marked vertex probability %.6f at t = %.2f" % (abs(amplitude) ** 2, time))
