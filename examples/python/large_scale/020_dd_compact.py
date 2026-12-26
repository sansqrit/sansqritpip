"""Dropping the history of a diagram store with compact.

Structure used: after many gates only a few nodes are still reachable.
"""
import numpy as np
from sansqrit.weighted_dd import DDManager

manager = DDManager()
h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
state = manager.zero_state(16)
for q in range(16):
    state = manager.embed(16, h, [q]) @ state
small = manager.compact(state)

assert small.manager is not manager
assert len(small.manager.nodes) - 1 == small.node_count == 16
assert len(manager.nodes) > 2 * len(small.manager.nodes)
assert abs(small.entry(999, 0) - 2**-8) < 1e-12
print("before:", len(manager.nodes) - 1, "after:", small.node_count)
