"""A token never carries a matrix, only the name of stored content.

Without the store it is useless; with it the same matrix comes back.
"""
import sansqrit as sq
from sansqrit.errors import ValidationError
from sansqrit.store_a27 import BlobStore, from_token, to_token

matrix = sq.SparseMatrix.from_entries((1000, 1000), {(i, (7 * i) % 1000): 1 + i % 3 for i in range(300)})
store = BlobStore("blobs")
text, size = to_token(matrix, store=store)
back = from_token(text, store=store)

refused = 0
for action in (lambda: to_token(matrix), lambda: from_token(text),
               lambda: from_token(text, store=BlobStore("empty"))):
    try:
        action()
    except ValidationError:
        refused += 1

assert back.shape == matrix.shape and back.entries == matrix.entries
assert size["binary_bytes"] == 33
assert refused == 3
print(len(text), "letters stand for", matrix.nnz, "entries")
