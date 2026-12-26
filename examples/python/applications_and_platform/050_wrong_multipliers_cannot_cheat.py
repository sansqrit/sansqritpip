"""Weak duality: any multipliers give a true bound, only weaker.

A solver's prices therefore do not have to be trusted.
"""
from sansqrit.decide_a26 import dual_bound
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("feed", sense="min")
for name in ("grain", "hay"):
    p.add_variable(name, lb=0, ub=100, vtype="continuous")
p.set_objective({"grain": 3, "hay": 2})
p.add_constraint("fibre", {"grain": 1, "hay": 2}, ">=", 10)
p.add_constraint("calories", {"grain": 3, "hay": 1}, ">=", 15)

optimum = 3 * 4 + 2 * 3  # both rules tight at grain=4, hay=3
good = dual_bound(p, {"fibre": 0.6, "calories": 0.8})
rough = dual_bound(p, {"fibre": 1.0, "calories": 0.0})
silly = dual_bound(p, {"fibre": 9.0, "calories": 9.0})

assert abs(good - optimum) < 1e-9
assert rough <= optimum and silly <= optimum
assert rough < good
assert p.check({"grain": 4, "hay": 3}).objective == optimum
print(good, rough, silly)
