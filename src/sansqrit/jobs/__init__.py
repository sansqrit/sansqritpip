"""Job lifecycle with local state, artifact and audit stores."""
from .manager import ALLOWED, TERMINAL, Job, JobManager, result_from_dict
from .store import ArtifactStore, StateStore, sansqrit_home

__all__ = ["ALLOWED", "TERMINAL", "Job", "JobManager", "result_from_dict", "ArtifactStore", "StateStore", "sansqrit_home"]


def submit(name, data=None, *, idempotency_key=None, **kwargs):
    """Run a function as a tracked job (state, artifacts, audit). Returns the Result with job_id set."""
    from ..registry import REGISTRY
    return REGISTRY.run(name, data, store=True, idempotency_key=idempotency_key, **kwargs)


def get(job_id):
    return JobManager.default().get(job_id)


def list_jobs(**kwargs):
    return JobManager.default().list(**kwargs)


def cancel(job_id):
    return JobManager.default().cancel(job_id)


def replay(job_id):
    return JobManager.default().replay(job_id)
