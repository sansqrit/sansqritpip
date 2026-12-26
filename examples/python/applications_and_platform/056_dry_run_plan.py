"""A dry run: which solver, how large and what cost, without solving.

The plan is read before any work is done.
"""
import sansqrit as sq

n = 14
plan = sq.plan("optimization.knapsack", values=list(range(1, n + 1)), weights=[2] * n, capacity=9)
text = plan.explain()

assert plan.solver == "highs" and plan.baseline_solver == "exact-enumeration"
assert plan.resources.variables == n and plan.resources.constraints == 1
assert plan.resources.qubits == 0
assert plan.cost.amount == 0 and not plan.cost.approval_required
assert "optimization.knapsack" in text and "solver: highs" in text
assert not hasattr(plan, "solution")
print(text)
