"""Two circuits with a common beginning share the work for it.

Structure used: the same first gates in the same order.
"""
import numpy as np
from sansqrit.cache_a31 import SubgraphCache
from sansqrit.quantum.circuit_ir import CircuitIR


def circuit(last):
    c = CircuitIR(10)
    for q in range(9):
        c.h(q).cx(q, q + 1)
    return c.rz(last, 9)


cache = SubgraphCache(10)
first = cache.matrix(circuit(0.1))
before = cache.stats["gates_multiplied"]
second = cache.matrix(circuit(0.2))
extra = cache.stats["gates_multiplied"] - before
phase = second.entry(0, 0) / first.entry(0, 0)

assert before == 19 and extra == 1
assert cache.stats["gates_reused"] == 18
assert abs(abs(phase) - 1) < 1e-9 and abs(phase - np.exp(-0.05j)) < 1e-9
print("gates multiplied again:", extra)
