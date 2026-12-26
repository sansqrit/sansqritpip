"""Folded product of a matrix of fractions.

Structure used: exact rational entries, no floating point anywhere.
"""
from fractions import Fraction as F
import numpy as np
from sansqrit.matrix_engine import MatrixEngine

a = np.array([[F(1, 3), F(1, 7)], [F(0), F(1)]], dtype=object)
engine = MatrixEngine()
folded = engine.fold(a)
power = folded @ folded @ folded

# upper right of A**3 is b * (x**2 + x + 1) for x = 1/3, b = 1/7
assert power.entry(0, 1) == F(1, 7) * (F(1, 9) + F(1, 3) + 1)
assert power.entry(0, 0) == F(1, 27)
assert power.entry(1, 0) == 0
print("upper right:", F(1, 7) * F(13, 9))
