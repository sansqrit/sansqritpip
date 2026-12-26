import math
from sansqrit.quantum import (CircuitIR, Parameter, PauliSum, Estimator, parameter_shift_gradient, vqe,
                              h2_hamiltonian_sto3g, hardware_efficient_ansatz, qaoa_maxcut, grover_search, simon)

t = Parameter("theta")
c = CircuitIR(2).rx(2 * t + math.pi / 4, 0).cx(0, 1)
H = PauliSum(2, {"ZZ": 1.0, "XI": 0.5})
print("E =", Estimator().run(c, H, [0.3]).values[0], "dE/dtheta =", parameter_shift_gradient(c, H, [0.3]).gradient)
print(c.to_qasm3())

r = vqe(h2_hamiltonian_sto3g(), hardware_efficient_ansatz(2, 1))
print(f"VQE H2: {r.energy:.6f} Ha, exact {r.exact_energy:.6f}, converged={r.converged}")
q = qaoa_maxcut(5, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0)], p=2)
print("QAOA cut", -q.best_cost, "exact", -q.exact_optimum)
print("Grover found", grover_search(5, [19], seed=1).answer, "Simon secret", simon("1011", seed=1).answer)
