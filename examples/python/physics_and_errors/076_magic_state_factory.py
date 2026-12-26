"""Plan the factories that feed a program with T states.

More T gates demand a smaller error per state, which means a larger footprint.
"""
from sansqrit.qec_a22 import magic_state_plan

small = magic_state_plan(1000)
large = magic_state_plan(10 ** 9)
for plan in (small, large):
    assert plan["output_error"] <= plan["target_error_per_state"]
    assert abs(plan["target_error_per_state"] * plan["t_count"] - 0.01) < 1e-12
assert large["physical_qubits"] > small["physical_qubits"]
assert len(large["rounds"]) >= len(small["rounds"])
print("qubits:", small["physical_qubits"], "->", large["physical_qubits"])
