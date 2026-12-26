"""ADAPT-VQE grows the circuit one operator at a time.

The operator with the largest energy gradient is added until the exact ground energy is reached.
"""
from sansqrit.quantum import PauliSum
from sansqrit.quantum.algorithms_a7 import adapt_vqe

H = PauliSum(2, {"ZZ": 1.0, "XI": 0.5, "IX": 0.5})
result = adapt_vqe(H, ["YI", "IY", "XY", "YX", "ZY", "YZ"], max_steps=6)

assert result["error"] < 1e-5
assert abs(result["reference"] - H.ground_energy()) < 1e-10
assert result["history"][-1]["energy"] <= result["history"][0]["energy"]
print("operators chosen:", result["operators"], "energy %.6f" % result["energy"])
