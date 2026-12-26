"""Rules that may be broken at a price, next to rules that may not.

The penalty is reported apart from the objective.
"""
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("meetings", sense="max")
p.add_variable("talks", lb=0, ub=12, vtype="integer")
p.set_objective({"talks": 1})
p.add_constraint("room", {"talks": 1}, "<=", 10)
p.add_constraint("lunch", {"talks": 1}, "<=", 8, hard=False, weight=3.0)

calm, busy, over = (p.check({"talks": n}) for n in (8, 10, 11))
assert calm.feasible and calm.soft_penalty == 0
assert busy.feasible and busy.soft_penalty > 0
assert busy.objective == 10
assert not over.feasible
print("penalty at 10 talks:", busy.soft_penalty)
