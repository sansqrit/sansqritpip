"""Sum-product decoding of a parity check graph.

On a chain of checks the converged answer is the single bit that explains the syndrome.
"""
import numpy as np
from sansqrit.qec_a7 import belief_propagation

checks = np.zeros((6, 7), int)
for i in range(6):
    checks[i, i:i + 2] = 1
for bad in range(7):
    error = np.zeros(7, int)
    error[bad] = 1
    result = belief_propagation(checks, checks @ error % 2, [0.05] * 7)
    assert result["converged"]
    assert np.array_equal(result["correction"], error)
print("all single errors located")
