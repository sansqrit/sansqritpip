"""A diet model written as a ProblemIR and passed to the decision function.

The answer is checked against the model's own rules.
"""
import sansqrit as sq
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("diet", sense="min")
for food in ("oats", "beans"):
    p.add_variable(food, lb=0, ub=20, vtype="continuous")
p.set_objective({"oats": 2.0, "beans": 3.0})
p.add_constraint("protein", {"oats": 1.0, "beans": 3.0}, ">=", 12)
p.add_constraint("energy", {"oats": 4.0, "beans": 2.0}, ">=", 18)

r = sq.run("optimization.linear_program", problem=p)
report = p.check(r.solution["x"])
assert report.feasible
assert abs(report.objective - r.objective) < 1e-6
assert abs(r.objective - 15.0) < 1e-6  # both rules tight at oats=3, beans=3
print(r.solution["x"])
