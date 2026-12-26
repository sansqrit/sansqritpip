"""Assigning radio channels so that neighbouring masts do not interfere.

Every interfering pair gets different channels and the value is maximal.
"""
import itertools

import sansqrit as sq

links = [(0, 1), (1, 2), (2, 0), (2, 3)]
value = [[5, 4, 1], [6, 2, 1], [5, 4, 3], [7, 3, 2]]
r = sq.run("telecom.spectrum_assignment", vertices=4, channels=3,
           interference_edges=links, channel_values=value)

ch = r.solution["channels"]
assert all(ch[a] != ch[b] for a, b in links)
best = max(sum(value[v][c] for v, c in enumerate(p)) for p in itertools.product(range(3), repeat=4)
           if all(p[a] != p[b] for a, b in links))
assert sum(value[v][c] for v, c in enumerate(ch)) == best
print(ch, best)
