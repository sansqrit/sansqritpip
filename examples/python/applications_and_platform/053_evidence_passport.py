"""Every result carries a passport with its checks and provenance.

The listed checks passed, and the hash depends on the inputs.
"""
import sansqrit as sq

a = sq.run("optimization.knapsack", values=[4, 5], weights=[2, 3], capacity=4)
same = sq.run("optimization.knapsack", values=[4, 5], weights=[2, 3], capacity=4)
other = sq.run("optimization.knapsack", values=[4, 5], weights=[2, 3], capacity=5)

card = a.passport
assert card.verified
assert card.checks and all(c["passed"] for c in card.checks)
assert card.input_hash == same.passport.input_hash != other.passport.input_hash
assert card.fallback_used is False
assert "sansqrit" in card.versions
assert card.solver != card.baseline_solver
assert abs(a.objective - card.baseline_objective) < 1e-9
print(card.solver, "checked by", card.baseline_solver, [c["name"] for c in card.checks])
