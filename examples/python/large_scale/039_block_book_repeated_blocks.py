"""Blocks that are multiples or transposes of each other are stored once.

Structure used: a block matrix built from one 4 x 4 block in several forms.
"""
import numpy as np
from sansqrit.exactforms_a35 import BlockBook

b = np.arange(16.0).reshape(4, 4) + 1
m = np.block([[b, 2 * b], [b.T, -b]])
book = BlockBook(4)
stored = book.store(m)
v = np.arange(8.0)

assert len(book.blocks) == 1
assert np.array_equal(stored.dense(), m.astype(complex))
assert np.allclose(stored @ v, m @ v)
print("blocks stored:", len(book.blocks), "of 4")
