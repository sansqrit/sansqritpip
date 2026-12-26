"""Build a quantum code from two classical ones.

The product of two length-3 repetition codes is the [[13,1,3]] surface code.
"""
from sansqrit.qec_a22 import certify_distance, hypergraph_code

repetition = [[1, 1, 0], [0, 1, 1]]
code = hypergraph_code(repetition, repetition)
assert (code.n, code.k) == (3 * 3 + 2 * 2, 1)
assert not ((code.hx.astype(int) @ code.hz.T) % 2).any()
assert certify_distance(code, 3) and not certify_distance(code, 4)
print("n =", code.n, "k =", code.k)
