"""Exact decoding corrects every error up to half the distance.

All two-qubit X errors on a distance-5 patch are decoded without a logical fault.
"""
from itertools import combinations
import numpy as np
from sansqrit.qec import SurfaceCodeDecoder, surface_code
from sansqrit.qec_a22 import from_stabilizers

code = surface_code(5)
css = from_stabilizers(code)
decoder = SurfaceCodeDecoder()
z_rows = iter(css.hz)
order = [next(z_rows) if s.startswith("Z") else None for s in code.stabilizers]
count = 0
for pair in combinations(range(code.n), 2):
    error = np.zeros(code.n, int)
    error[list(pair)] = 1
    syndrome = [0 if row is None else int(row @ error % 2) for row in order]
    for _, q in decoder.decode(code, syndrome):
        error[q] ^= 1
    assert not (css.hz @ error % 2).any()
    assert not (css.lz @ error % 2).any()
    count += 1
print("corrected patterns:", count)
