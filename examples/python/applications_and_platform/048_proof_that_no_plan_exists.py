"""A checkable proof that a set of rules cannot be met.

A separate checker accepts the proof and rejects an altered one.
"""
import itertools

from sansqrit.errors import VerificationError
from sansqrit.problem.ir import ProblemIR
from sansqrit.proofs_a42 import check_proof, prove_infeasible

p = ProblemIR("staffing")
for name in ("x", "y"):
    p.add_variable(name, lb=0, ub=10, vtype="integer")
p.add_constraint("demand", {"x": 1, "y": 1}, ">=", 8)
p.add_constraint("budget", {"x": 1, "y": 1}, "<=", 5)

proof = prove_infeasible(p)
assert proof["status"] == "infeasible"
assert check_proof(p, proof)
assert not any(x + y >= 8 and x + y <= 5 for x, y in itertools.product(range(11), repeat=2))

forged = dict(proof, tree={"infeasible": [[0, "1"]]})
try:
    accepted = check_proof(p, forged)
except VerificationError:
    accepted = False
assert not accepted
print(proof["tree"])
