"""Transposition is positive but not completely positive.

Its Choi matrix is the swap operator, which has a negative eigenvalue, so no Kraus form exists.
"""
import numpy as np
from sansqrit.errors import ValidationError
from sansqrit.quantum.information import choi_to_kraus

swap = np.eye(4)[[0, 2, 1, 3]]
assert np.isclose(np.linalg.eigvalsh(swap).min(), -1)
try:
    choi_to_kraus(swap)
except ValidationError as error:
    refused = str(error)
else:
    raise AssertionError("a non-positive Choi matrix was accepted")
print("refused:", refused)
