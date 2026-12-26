"""A written rule decides whether mitigation is worth its shots.

The same noise leads to different choices when the data are fresh, stale or the budget is tiny.
"""
from sansqrit.cancel_a33 import MitigationPolicy, depolarizing
from sansqrit.quantum.circuit_ir import ghz_circuit

circuit = ghz_circuit(4)
errors = depolarizing(circuit, 0.005, 0.03)
policy = MitigationPolicy(allowed=("none", "cancellation"))
fresh = policy.decide(circuit, errors, shots=100000, target=0.02, age_hours=2)
stale = policy.decide(circuit, errors, shots=100000, target=0.02, age_hours=200)
assert fresh["use"] == "cancellation"
assert stale["use"] == "refuse" and "old" in stale["reason"]
assert MitigationPolicy.from_json(policy.to_json()) == policy
print(fresh["use"], "/", stale["use"])
