"""Turning a constrained yes/no model into a QUBO with penalties.

The QUBO minimum, decoded, is feasible and equals the constrained optimum.
"""
import itertools

from sansqrit.problem.ir import ProblemIR

gain = {"a": 7, "b": 5, "c": 4, "d": 3}
size = {"a": 4, "b": 3, "c": 2, "d": 1}
p = ProblemIR("pack", sense="max")
for name in gain:
    p.add_variable(name, vtype="binary")
p.set_objective(gain)
p.add_constraint("room", size, "<=", 6)

q = p.to_qubo(penalty=20)
bits = q.brute_force()[0]
chosen = {n: int(bits[q.names.index(n)]) for n in gain}
report = p.check(chosen)

best = max(sum(gain[n] for n in s) for k in range(5) for s in itertools.combinations(gain, k)
           if sum(size[n] for n in s) <= 6)
assert report.feasible
assert report.objective == best
assert len(q.names) > len(gain)  # slack bits carry the unused room
print(chosen, best, "slack bits:", len(q.names) - len(gain))
