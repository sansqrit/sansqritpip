"""A small integer program checked by enumeration.

Rounding the relaxed answer would be wrong; the solver branches instead.
"""
import itertools

import sansqrit as sq

r = sq.run("optimization.linear_program", c=[5, 4], A_ub=[[6, 4], [1, 2]], b_ub=[23, 6],
           integrality=[1, 1], sense="max")

best = max(5 * a + 4 * b for a, b in itertools.product(range(8), repeat=2)
           if 6 * a + 4 * b <= 23 and a + 2 * b <= 6)
values = list(r.solution["x"].values())
assert all(abs(v - round(v)) < 1e-6 for v in values)
assert abs(r.objective - best) < 1e-6
print(values, best)
