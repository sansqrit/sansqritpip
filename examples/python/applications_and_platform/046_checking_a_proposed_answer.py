"""Checking an answer that did not come from a solver.

Each broken rule is named, and a correct answer passes.
"""
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("shift plan", sense="min")
for name in ("early", "late", "night"):
    p.add_variable(name, lb=0, ub=10, vtype="integer")
p.set_objective({"early": 100, "late": 110, "night": 150})
p.add_constraint("cover_day", {"early": 1, "late": 1}, ">=", 7)
p.add_constraint("cover_night", {"night": 1}, ">=", 2)
p.add_constraint("payroll", {"early": 1, "late": 1, "night": 1}, "<=", 10)

wrong = p.check({"early": 3, "late": 3, "night": 5})
right = p.check({"early": 7, "late": 0, "night": 2})

broken = str(wrong.violations)
assert not wrong.feasible
assert "cover_day" in broken and "payroll" in broken and "cover_night" not in broken
assert right.feasible and right.violations == []
assert right.objective == 7 * 100 + 2 * 150
print(len(wrong.violations), "rules broken; good plan costs", right.objective)
