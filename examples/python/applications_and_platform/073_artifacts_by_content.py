"""Stored files are named by their SHA-256 and checked when read.

Equal content is kept once, and a damaged file is refused.
"""
import gzip
import hashlib
from pathlib import Path

from sansqrit.errors import VerificationError
from sansqrit.jobs import ArtifactStore

store = ArtifactStore("cas")
a = store.put_json({"plan": [1, 2, 3], "site": "depot"})
b = store.put_json({"site": "depot", "plan": [1, 2, 3]})
c = store.put_bytes(b"other")

assert a == b != c
assert c == hashlib.sha256(b"other").hexdigest()
assert sorted(store) == sorted([a, c])
assert store.get_json(a)["plan"] == [1, 2, 3]

Path("cas", c[:2], c[2:] + ".gz").write_bytes(gzip.compress(b"tampered"))
try:
    store.get_bytes(c)
except VerificationError as exc:
    print(exc.message)
else:
    raise AssertionError("damaged content was returned")
