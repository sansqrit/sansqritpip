"""Blocks saved on disk and found again by their digest.

Structure used: content addressing of small blocks.
"""
import numpy as np
from sansqrit.matrix_a16 import BlockStore

m = np.arange(16).reshape(4, 4) * (1 + 1j)
first = BlockStore("blocks.db")
key, stored = first.intern(m)
second = BlockStore("blocks.db")
key_again, _ = second.intern(m.copy())

assert key == key_again
assert np.array_equal(second.get(key), m)
assert first.stats()["misses"] == 1 and second.stats()["hits"] >= 1
assert second.stats()["entries"] == 1
print("digest:", key[:16])
