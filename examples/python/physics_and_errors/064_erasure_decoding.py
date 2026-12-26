"""Recover erased bits by solving linear equations over GF(2).

When the erased positions support a codeword the answer is flagged as ambiguous.
"""
import numpy as np
from sansqrit.qec_a7 import erasure_decode

hamming = np.array([[int(j >> k & 1) for j in range(1, 8)] for k in range(3)])
error = np.zeros(7, int)
error[[1, 4]] = 1
easy = erasure_decode(hamming, hamming @ error % 2, [1, 4])
assert easy["success"] and not easy["ambiguous"]
assert np.array_equal(easy["correction"], error)
hard = erasure_decode(hamming, hamming @ error % 2, [0, 1, 2, 4])
assert hard["success"] and hard["ambiguous"]
print("unique with 2 erasures, ambiguous with 4")
