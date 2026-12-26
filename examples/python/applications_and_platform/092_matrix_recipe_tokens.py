"""Short text tokens that describe a structured matrix.

The token is rebuilt into the matrix, and a damaged one is refused.
"""
import numpy as np

from sansqrit.errors import ValidationError
from sansqrit.store_a27 import from_token, to_token

X, Z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])
text, size = to_token({"kind": "pauli", "word": "XZ"})
phase = from_token(to_token({"kind": "phase", "size": 4, "step": 1})[0]).to_dense()

assert text.startswith("SQ1:") and size["text_bytes"] == len(text) < 100
assert np.array_equal(np.asarray(from_token(text).to_dense()), np.kron(X, Z))
assert np.allclose(phase, np.diag([1, 1j, -1, -1j]))
damaged = text[:-1] + ("0" if text[-1] != "0" else "1")
try:
    from_token(damaged)
except ValidationError as exc:
    why = exc.message
else:
    raise AssertionError("a damaged token was read")
print(text, "->", why)
