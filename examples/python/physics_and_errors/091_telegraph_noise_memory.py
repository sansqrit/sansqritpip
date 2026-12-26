"""Jumping frequency noise with and without memory.

Slow jumps make the coherence revive; fast jumps only let it decay.
"""
import numpy as np
from sansqrit.open_a33 import telegraph

times = np.linspace(0, 6, 61)
slow = telegraph(2.0, 0.2, times, samples=20000, seed=5)
fast = telegraph(0.3, 3.0, times, samples=20000, seed=5)
for result in (slow, fast):
    assert np.all(np.abs(np.asarray(result["mean"]) - np.asarray(result["exact"])) < 0.05)
assert slow["memory"] > 0.1
assert fast["memory"] < 1e-9
print("memory:", round(float(slow["memory"]), 3), float(fast["memory"]))
