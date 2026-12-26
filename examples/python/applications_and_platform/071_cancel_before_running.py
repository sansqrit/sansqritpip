"""Cancelling a job that has not started, and what is refused after.

A cancelled or finished job cannot be moved again.
"""
from sansqrit.errors import JobStateError
from sansqrit.jobs import ArtifactStore, JobManager, StateStore
from sansqrit.registry import REGISTRY

state = StateStore("jobs.db")
jobs = JobManager(state, ArtifactStore("blobs", state=state))
ask = REGISTRY.build_request("optimization.maxcut", {"edges": [[0, 1], [1, 2]], "n_nodes": 3})
job_id = jobs.create(ask, idempotency_key="cut-1")
cancelled = jobs.cancel(job_id)

refused = []
for action in (lambda: jobs.cancel(job_id), lambda: jobs.run(ask, idempotency_key="cut-1"),
               lambda: jobs.abandon(job_id)):
    try:
        action()
    except JobStateError as exc:
        refused.append(exc.code)

assert cancelled.state.value == "cancelled" and cancelled.result is None
assert refused == ["SQ-600"] * 3
assert [r["state"] for r in jobs.list()] == ["cancelled"]
print(cancelled.state.value, refused)
state.close()
