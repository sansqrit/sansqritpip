"""From noisy raw bits to an identical key.

Cascade corrects the differences and a Toeplitz hash shortens the key for privacy.
"""
import numpy as np

from sansqrit.qkd_a34 import binary_entropy, compress, correct_errors

rng = np.random.default_rng(62)
alice = rng.integers(0, 2, 4000)
bob = alice ^ (rng.random(4000) < 0.03)

fixed = correct_errors(alice, bob, 0.03, seed=62)
key_a = compress(alice, 1000, seed=9)
key_b = compress(fixed["bits"], 1000, seed=9)

assert np.array_equal(fixed["bits"], alice)
assert fixed["told"] >= 4000 * binary_entropy(np.mean(alice != bob))  # Shannon limit
assert np.array_equal(key_a, key_b) and len(key_a) == 1000
print("revealed %d parity bits for %d errors" % (fixed["told"], int((alice != bob).sum())))
