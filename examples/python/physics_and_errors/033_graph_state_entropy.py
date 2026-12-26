"""Entanglement of a graph state equals a matrix rank over GF(2).

The entropy of a region is the rank of the adjacency block that connects it to the rest.
"""
from sansqrit.qec_a22 import gf2_rank
from sansqrit.quantum.info_a7 import graph_state
from sansqrit.quantum.information import entropy, partial_trace

edges = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (0, 2)]
region, rest = [0, 1], [2, 3, 4]
block = [[int((a, b) in edges or (b, a) in edges) for b in rest] for a in region]
state = graph_state(5, edges).statevector()
value = entropy(partial_trace(state, region))
assert abs(value - gf2_rank(block)) < 1e-9
print("region entropy:", round(float(value), 3), "bits")
