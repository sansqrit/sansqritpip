"""The swap test compares two unknown states.

The ancilla statistics give |<a|b>|^2 without knowing either state.
"""
import numpy as np

from sansqrit.quantum.textbook import swap_test

rng = np.random.default_rng(40)
a = rng.normal(size=4) + 1j * rng.normal(size=4)
b = rng.normal(size=4) + 1j * rng.normal(size=4)
overlap = abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)

result = swap_test(a, b, shots=40000, seed=40)
same = swap_test(a, a, shots=1000, seed=40)

assert abs(result.answer - overlap) < 0.02
assert same.answer == 1.0
print("overlap %.3f, swap test %.3f" % (overlap, result.answer))
