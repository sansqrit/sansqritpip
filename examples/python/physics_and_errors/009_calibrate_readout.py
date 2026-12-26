"""Estimate an assignment matrix from calibration counts.

Preparing 0 and 1 and counting the outcomes gives each column of the matrix, with error intervals.
"""
import numpy as np
from sansqrit.noise_a11 import calibrate_readout

result = calibrate_readout({0: {"0": 980, "1": 20}, 1: {"0": 70, "1": 930}})
assignment = np.array(result["assignment"])
assert np.allclose(assignment, [[0.98, 0.07], [0.02, 0.93]])
assert np.allclose(assignment.sum(axis=0), 1)
assert result["error_intervals"]
print(assignment)
