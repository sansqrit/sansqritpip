"""The bond of a tensor train measures entanglement across cuts.

Structure used: product states need bond 1, GHZ states bond 2.
"""
import numpy as np
from sansqrit.structures_a29 import Train

product = np.ones(1)
for k in range(12):
    product = np.kron(product, [np.cos(k), np.sin(k)])
ghz = np.zeros(2**12)
ghz[[0, -1]] = 2**-0.5
a = Train.from_dense(product, tolerance=1e-12)  # tolerance 0 would keep rounding noise
b = Train.from_dense(ghz, tolerance=1e-12)

assert a.report()["max_bond"] == 1
assert b.report()["max_bond"] == 2
assert abs(a.entry(1234) - product[1234]) < 1e-12
assert a.report()["bytes"] < product.nbytes / 50
print("bonds:", a.report()["max_bond"], b.report()["max_bond"])
