"""Real-time Krylov method for a ground-state energy.

Overlaps from Hadamard-test circuits form a small eigenvalue problem solved classically.
"""
from sansqrit.evolution_a22 import quantum_krylov
from sansqrit.quantum import PauliSum

H = PauliSum(2, {"ZZ": -1.0, "XI": -0.6, "IX": -0.6})
start = [1, 0, 0, 0]
result = quantum_krylov(H, start, dimension=3, time=0.6, trotter_steps=4)

assert abs(result["ground_energy"] - H.ground_energy()) < 1e-10
assert abs(result["energy"] - result["ground_energy"]) < 0.01
assert H.expectation(start) - result["energy"] > 0.5  # far better than the start state
print("Krylov %.4f, exact %.4f" % (result["energy"], result["ground_energy"]))
