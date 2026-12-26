"""Read a small window of a matrix file without unpacking the whole file.

Structure used: a banded matrix stored in parts.
"""
from sansqrit.matrix_engine import SparseMatrix
from sansqrit.smx_a27 import SmxFile, encode_smx

n = 20_000
band = SparseMatrix.from_entries((n, n), {(i, i): i % 7 + 1 for i in range(n)})
data, _ = encode_smx(band, part_entries=1000)
f = SmxFile(data)
window = f.window(10_000, 10_004, 0, n)

assert window == {(i, i): i % 7 + 1 for i in range(10_000, 10_004)}
assert f.entry(19_999, 19_999) == 19_999 % 7 + 1
assert f.entry(3, 4) == 0
assert f.stats["bytes_unpacked"] < n * 16 / 4  # a few parts, not the whole file
print("file bytes:", len(data))
