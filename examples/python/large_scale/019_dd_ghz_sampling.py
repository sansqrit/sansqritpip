"""Build a GHZ state gate by gate in a decision diagram and sample it.

Structure used: the state has two equal amplitudes, one path each.
"""
import numpy as np
from sansqrit.weighted_dd import DDManager

n = 24
manager = DDManager()
h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
cnot = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
state = manager.embed(n, h, [0]) @ manager.zero_state(n)
for q in range(n - 1):
    state = manager.embed(n, cnot, [q, q + 1]) @ state
counts = manager.sample_column(state, 200, seed=1)

assert set(counts) == {"0" * n, "1" * n}
assert abs(state.entry(2**n - 1, 0) - 2**-0.5) < 1e-12
print(sorted(counts.values()))
