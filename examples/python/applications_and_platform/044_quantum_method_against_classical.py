"""An honest comparison of a quantum-inspired method with a classical result.

It reports qubits and execution mode, and claims no advantage.
"""
from sansqrit.evidence import quantum_comparison
from sansqrit.problem.ir import ProblemIR

p = ProblemIR("seats", sense="max")
for name in ("x", "y", "z"):
    p.add_variable(name, vtype="binary")
p.set_objective({"x": 5, "y": 4, "z": 3})
p.add_constraint("two", {"x": 1, "y": 1, "z": 1}, "<=", 2)

out = quantum_comparison(p, classical_objective=9.0, method="simulated-annealing")
assert out["ran"] and out["feasible"]
assert out["objective"] == 9.0
assert out["execution_mode"].startswith("classical")
assert out["qubits"] >= 3
assert "not evidence of quantum advantage" in out["verdict"]
print(out["qubits"], "qubits,", out["execution_mode"])
