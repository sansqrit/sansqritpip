"""Splitting a network into two groups with the most links between them.

The reported cut value is recounted and compared with all 64 splits.
"""
import itertools

import sansqrit as sq

edges = [(0, 1, 2), (0, 2, 1), (1, 2, 3), (1, 3, 1), (2, 4, 2), (3, 4, 4), (3, 5, 1), (4, 5, 2)]
r = sq.run("optimization.maxcut", edges=edges, n_nodes=6)


def cut(side):
    return sum(w for a, b, w in edges if side[a] != side[b])


side = r.solution["partition"]  # the group, 0 or 1, of every node
best = max(cut(bits) for bits in itertools.product((0, 1), repeat=6))
assert cut(side) == r.solution["cut_value"] == best
print(side, best)
