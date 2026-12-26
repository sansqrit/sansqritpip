"""The QAOA statevector path on four qubits, judged against the exact answer.

A quantum-style method can match the minimum but never go below it.
"""
import sansqrit as sq
from sansqrit.solvers.qubo_solvers import solve_qubo

Q = [[-2, 3, 0, 0], [0, -2, 3, 0], [0, 0, -2, 3], [0, 0, 0, -2]]
exact = solve_qubo(sq.QUBO(Q), "exact-enumeration")
qaoa = solve_qubo(sq.QUBO(Q), "qaoa-statevector", p=1, restarts=1, shots=256, seed=3)


def energy(bits):
    return sum(Q[i][j] * bits[i] * bits[j] for i in range(4) for j in range(4))


bits = [int(qaoa.x[f"x{i}"]) for i in range(4)]
assert exact.objective == -4
assert abs(energy(bits) - qaoa.objective) < 1e-9
assert qaoa.objective >= exact.objective - 1e-9
assert qaoa.extra["qubits"] == 4 and qaoa.extra["execution_mode"] == "simulator"
assert qaoa.extra["expected_energy"] >= exact.objective - 1e-9
print(bits, qaoa.objective, "expected", round(qaoa.extra["expected_energy"], 3))
