"""A truncated train reports an error that covers the real one.

Structure used: a smooth function plus noise, cut to bond 3.
"""
import numpy as np
from sansqrit.structures_a29 import Train

x = np.linspace(0, 1, 2**10)
v = np.exp(-3 * x) + 0.01 * np.random.default_rng(6).normal(size=x.size)
small = Train.from_dense(v, max_bond=3)
real_error = np.linalg.norm(small.to_dense() - v)
report = small.report()

assert report["max_bond"] <= 3
assert 0 < real_error <= report["error"] * (1 + 1e-9)
print("real:", round(float(real_error), 4), "reported:", round(float(report["error"]), 4))
