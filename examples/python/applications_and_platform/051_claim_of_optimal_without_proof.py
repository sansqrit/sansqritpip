"""A solver that says "optimal" is not believed without a bound.

The certificate marks the claim as unproven until a bound is given.
"""
from sansqrit.decide_a26 import certify
from sansqrit.problem.ir import ProblemIR
from sansqrit.solvers.base import SolveOutcome

p = ProblemIR("crates", sense="max")
p.add_variable("n", lb=0, ub=20, vtype="integer")
p.set_objective({"n": 3})
p.add_constraint("lorry", {"n": 2}, "<=", 17)

boast = certify(p, SolveOutcome("mine", "optimal", {"n": 6.0}, 18.0))
proven = certify(p, SolveOutcome("mine", "optimal", {"n": 8.0}, 24.0, 24.0))
broken = certify(p, SolveOutcome("mine", "optimal", {"n": 9.0}, 27.0))

assert boast["feasible"] and not boast["optimal"] and boast["claim_without_proof"]
assert proven["optimal"] and proven["gap"] == 0 and not proven["claim_without_proof"]
assert not broken["feasible"] and broken["objective"] is None and broken["violations"]
print(boast["basis"], "|", proven["basis"])
