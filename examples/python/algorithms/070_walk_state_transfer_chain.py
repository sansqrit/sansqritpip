"""Perfect state transfer on a three-site chain.

A walker starting at one end arrives at the other with certainty at time pi/sqrt(2).
"""
import math

import numpy as np

from sansqrit.quantum.advanced import continuous_quantum_walk

chain = [[0, 1, 0], [1, 0, 1], [0, 1, 0]]
arrive = continuous_quantum_walk(chain, math.pi / math.sqrt(2), start=0)
half = continuous_quantum_walk(chain, math.pi / (2 * math.sqrt(2)), start=0)

assert np.allclose(arrive["probabilities"], [0, 0, 1])
assert np.allclose(half["probabilities"], [0.25, 0.5, 0.25])
print("half way:", np.round(half["probabilities"], 3).tolist())
