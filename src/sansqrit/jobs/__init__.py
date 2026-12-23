"""Job lifecycle with local state, artifact and audit stores."""
from .manager import ALLOWED, TERMINAL, Job, JobManager, result_from_dict
from .store import ArtifactStore, StateStore, sansqrit_home

__all__ = ["ALLOWED", "TERMINAL", "Job", "JobManager", "result_from_dict", "ArtifactStore", "StateStore", "sansqrit_home", "JobQueue"]


def __getattr__(name):
    if name == "JobQueue":
        from .queue_a24 import JobQueue
        return JobQueue
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


def abandon(job_id, *, note="its process ended"):
    """Mark an unfinished job whose process is gone as failed, so that its key can be used again."""
    return JobManager.default().abandon(job_id, note=note)


def replay(job_id):
    return JobManager.default().replay(job_id)
