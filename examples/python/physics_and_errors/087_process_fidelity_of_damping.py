"""Process tomography of a damping channel against the identity.

The process fidelity of amplitude damping is (1 + sqrt(1 - g))^2 / 4.
"""
import math
import numpy as np
from sansqrit.quantum.information import amplitude_damping
from sansqrit.tomography_a34 import process_tomography

g = 0.2
result = process_tomography(amplitude_damping(g), target=np.eye(2), shots=240000, seed=2)
truth = (1 + math.sqrt(1 - g)) ** 2 / 4
assert abs(result["exact"] - truth) < 1e-9
assert abs(result["process_fidelity"] - truth) < 0.01
assert result["distance"] < 0.02
print("process fidelity:", round(result["process_fidelity"], 4), "exact:", round(truth, 4))
