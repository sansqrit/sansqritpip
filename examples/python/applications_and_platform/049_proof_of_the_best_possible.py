"""A bound that no feasible plan can beat, with its certificate.

Every whole-number plan is enumerated to confirm the claim.
"""
import itertools

from sansqrit.problem.ir import ProblemIR
from sansqrit.proofs_a42 import check_proof, prove_bound

p = ProblemIR("vans", sense="max")
for name in ("small", "large"):
    p.add_variable(name, lb=0, ub=9, vtype="integer")
p.set_objective({"small": 4, "large": 7})
p.add_constraint("drivers", {"small": 1, "large": 1}, "<=", 6)
p.add_constraint("fuel", {"small": 2, "large": 5}, "<=", 21)

cert = prove_bound(p)
values = [4 * s + 7 * l for s, l in itertools.product(range(10), repeat=2)
          if s + l <= 6 and 2 * s + 5 * l <= 21]
assert cert["status"] == "bounded"
assert check_proof(p, cert)
assert max(values) <= cert["bound"] + 1e-9
assert cert["bound"] == max(values)
print("no plan earns more than", cert["bound"])
