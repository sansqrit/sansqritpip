"""Covering every flight exactly once with candidate crew duties.

The cheapest exact cover is confirmed by trying all subsets.
"""
import itertools

import sansqrit as sq

duties = [[0, 1], [2, 3], [0, 2], [1, 3], [3], [0, 1, 2]]
cost = [8, 7, 6, 6, 3, 10]
covers = [[int(f in d) for d in duties] for f in range(4)]
r = sq.run("aerospace.crew_scheduling", covers=covers, candidate_cost=cost,
           resource_limits=[3], resource_usage=[[1] * 6])

chosen = r.solution["selected_candidates"]
assert sorted(f for i in chosen for f in duties[i]) == [0, 1, 2, 3]
best = min(sum(cost[i] for i in s) for k in range(1, 4) for s in itertools.combinations(range(6), k)
           if sorted(f for i in s for f in duties[i]) == [0, 1, 2, 3])
assert sum(cost[i] for i in chosen) == best
print(chosen, best)
