"""Exact enumeration refuses a QUBO that is too large for it.

The size of a travelling-salesman QUBO shows how fast this happens.
"""
import numpy as np
import sansqrit as sq
from sansqrit.errors import ResourceLimitExceeded
from sansqrit.preflight import qubo_qubits_for_tsp

sizes = {n: qubo_qubits_for_tsp(n) for n in (4, 6, 10)}
assert all(q in ((n - 1) ** 2, n * n) for n, q in sizes.items())

q = sq.QUBO(np.eye(sizes[6]))
try:
    q.brute_force()
except ResourceLimitExceeded as exc:
    message = exc.message
else:
    raise AssertionError("a QUBO beyond the limit was enumerated")

assert sq.QUBO(np.eye(sizes[4])).brute_force()[1] == 0
print(sizes, "-", message)
