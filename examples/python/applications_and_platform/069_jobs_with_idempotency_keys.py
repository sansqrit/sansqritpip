"""Submitting the same job twice with one key runs it once.

Reusing the key for other inputs is refused.
"""
import sansqrit as sq
from sansqrit.errors import ValidationError
from sansqrit.jobs import ArtifactStore, JobManager, StateStore
from sansqrit.registry import REGISTRY

state = StateStore("jobs.db")
jobs = JobManager(state, ArtifactStore("blobs", state=state))
ask = REGISTRY.build_request("optimization.knapsack", {"values": [3, 4], "weights": [1, 2], "capacity": 2})
one = jobs.run(ask, idempotency_key="order-77")
two = jobs.run(ask, idempotency_key="order-77")

other = REGISTRY.build_request("optimization.knapsack", {"values": [3, 9], "weights": [1, 2], "capacity": 2})
try:
    jobs.run(other, idempotency_key="order-77")
except ValidationError:
    refused = True
else:
    refused = False

assert one.job_id == two.job_id and one.objective == two.objective == 4
assert len(jobs.list()) == 1
assert refused
print(one.job_id, [h["to_state"] for h in jobs.get(one.job_id).history])
state.close()
