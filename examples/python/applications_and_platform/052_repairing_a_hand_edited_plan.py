"""Fixing a plan that a person changed by hand, keeping their pin.

The repaired plan obeys every rule and moves as little as possible.
"""
import itertools

from sansqrit.decide_a26 import repair
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("rota", sense="min")
for name in ("mon", "tue", "wed"):
    p.add_variable(name, lb=0, ub=6, vtype="integer")
p.set_objective({"mon": 1, "tue": 1, "wed": 1})
p.add_constraint("week", {"mon": 1, "tue": 1, "wed": 1}, ">=", 10)
p.add_constraint("early", {"mon": 1, "tue": 1}, "<=", 7)

edited = {"mon": 5, "tue": 5, "wed": 1}
out = repair(p, edited, pins={"mon": 5})
plan = out["solution"]

assert not out["feasible_before"] and p.check(plan).feasible
assert plan["mon"] == 5
closest = min(abs(t - 5) + abs(w - 1) for t, w in itertools.product(range(7), repeat=2)
              if 5 + t + w >= 10 and 5 + t <= 7)
assert abs(out["distance"] - closest) < 1e-6
print(out["before"], "->", plan)
