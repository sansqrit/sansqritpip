"""Retrying a job whose process disappeared half way.

While it looks busy it is refused; once marked failed, the same key runs it again.
"""
from sansqrit.errors import JobStateError
from sansqrit.jobs import ArtifactStore, JobManager, StateStore
from sansqrit.registry import REGISTRY

state = StateStore("jobs.db")
jobs = JobManager(state, ArtifactStore("blobs", state=state))
ask = REGISTRY.build_request("optimization.linear_program",
                             {"c": [1, 1], "A_ub": [[1, 2]], "b_ub": [4], "sense": "max"})
job_id = jobs.create(ask, idempotency_key="nightly")
state.update_job(job_id, state="validated", from_state="created")  # the process stops here

try:
    jobs.run(ask, idempotency_key="nightly")
except JobStateError as exc:
    busy = exc.message
else:
    busy = ""

assert "another caller" in busy
assert jobs.abandon(job_id, note="host restarted").state.value == "failed"
result = jobs.run(ask, idempotency_key="nightly")
history = [(h["to_state"], h["note"]) for h in jobs.get(job_id).history]

assert result.job_id == job_id and result.objective == 4
assert jobs.get(job_id).state.value == "succeeded"
assert ("queued", "retry") in history
print([s for s, _ in history])
state.close()
