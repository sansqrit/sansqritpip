"""A matrix stored as positions plus small codes for its few values.

Structure used: a three-qubit Hadamard has only two different values.
"""
import numpy as np
from sansqrit.exactforms_a35 import Cyclo, ValueBook

h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
m = np.kron(np.kron(h, h), h)
book = ValueBook.of(m)

assert len(book.values) == 2
assert np.array_equal(book.dense(), m.astype(complex))
assert book.known()
assert any(number == Cyclo.sqrt(2) / 4 for number in book.numbers)
assert np.allclose(book @ np.ones(8), m @ np.ones(8))
print("distinct values:", len(book.values))
