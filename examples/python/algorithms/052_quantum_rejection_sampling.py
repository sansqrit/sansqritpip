"""Quantum rejection sampling turns one distribution into another.

A uniform state is filtered into a binomial one, amplified with far fewer uses than classical rejection.
"""
from math import comb

import numpy as np

from sansqrit.algorithms_a36 import rejection_sampling

have = np.full(16, 1 / 16)
want = np.array([comb(15, k) for k in range(16)]) / 2**15
result = rejection_sampling(have, want, seed=52)

assert np.allclose(result["distribution"], want, atol=1e-8)
assert np.isclose(result["success_probability"], result["predicted_probability"])
assert result["uses"] < result["classical_draws"]
print("uses %d, classical draws %.1f" % (result["uses"], result["classical_draws"]))
