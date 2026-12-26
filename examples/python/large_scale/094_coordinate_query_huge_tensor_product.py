"""Entries of a tensor product of side 2**40.

Structure used: each entry is a product of 40 small entries.
"""
import numpy as np
from sansqrit.matrix_a9 import kron, matrix
from sansqrit.matrix_engine import MatrixEngine

h = matrix(np.array([[1, 1], [1, -1]]) / 2**0.5)
operator = h
for _ in range(39):
    operator = kron(operator, h)
places = [(0, 0), (2**40 - 1, 2**40 - 1), (2**39 + 5, 7)]
answer = MatrixEngine().coordinate_query().query(operator, places)


def sign(i, j):
    return (-1) ** bin(i & j).count("1")


assert all(abs(answer["values"][i, j] - sign(i, j) * 2.0**-20) < 1e-18 for i, j in places)
print("entries asked:", len(places), "work:", answer["work"])
