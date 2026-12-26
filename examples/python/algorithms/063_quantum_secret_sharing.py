"""Share a secret bit among several parties with GHZ states.

All receivers together recover every bit; any group with one member missing sees noise.
"""
import numpy as np

from sansqrit.qkd_a34 import share_secret

result = share_secret(4, 20000, seed=63)
bits, y = result["bits"], result["directions"]

assert result["error"] == 0.0
assert np.array_equal(result["recovered"], bits[:, 0])
partial = (bits[:, 1:-1].sum(axis=1) + y.sum(axis=1) // 2) % 2  # one share missing
assert abs(np.mean(partial == bits[:, 0]) - 0.5) < 0.02
print("kept", result["kept"], "rounds; missing one share gives", round(float(np.mean(partial == bits[:, 0])), 3))
