"""Placing emergency stations to reach the most residents within budget.

Coverage is recounted and compared with every set of sites.
"""
import itertools

import sansqrit as sq

reach = [[1, 0, 0, 1], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 0], [0, 0, 1, 1]]  # area x site
residents, price = [500, 300, 800, 400, 200], [4, 3, 5, 3]
r = sq.run("public.emergency_resource_placement", coverage=reach, costs=price,
           weights=residents, budget=8)


def people(sites):
    return sum(n for row, n in zip(reach, residents) if any(row[s] for s in sites))


sites = r.solution["selected_sites"]
best = max(people(s) for k in range(5) for s in itertools.combinations(range(4), k)
           if sum(price[i] for i in s) <= 8)
assert sum(price[s] for s in sites) <= 8
assert people(sites) == best == sum(residents[i] for i in r.solution["covered"])
print(sites, best)
