"""Picking the products for a shelf with limited space and budget.

Profit of the chosen set is compared with every possible assortment.
"""
import itertools

import sansqrit as sq

margin = [12, 9, 15, 7, 11, 6]
use = [[3, 2, 5, 1, 4, 2], [40, 25, 55, 15, 30, 20]]  # shelf slots, purchase cost
limit = [9, 100]
r = sq.run("retail.assortment_optimization", values=margin, resource_use=use, capacities=limit)

chosen = r.solution["selected"]
assert all(sum(row[i] for i in chosen) <= cap for row, cap in zip(use, limit))
best = max(sum(m for m, p in zip(margin, pick) if p)
           for pick in itertools.product((0, 1), repeat=6)
           if all(sum(u * p for u, p in zip(row, pick)) <= cap for row, cap in zip(use, limit)))
assert sum(margin[i] for i in chosen) == best
print(chosen, best)
