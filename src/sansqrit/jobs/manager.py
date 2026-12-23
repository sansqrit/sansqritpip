"""Job lifecycle (unified spec section 7; gaps G-01, G-12; register V2-155, GL-027, API-031).

States: created -> validated -> planned -> [awaiting_approval] -> queued -> running -> verifying ->
succeeded | failed | cancelled | rejected. Illegal transitions raise :class:`JobStateError`.
Local mode runs in-process; the same contract would back a service queue later (G-13).
"""
from __future__ import annotations

import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..contracts import ErrorInfo, ExecutionRequest, JobState, Result, to_jsonable
from ..errors import BudgetExceededError, JobStateError, SansqritError, ValidationError
from .store import ArtifactStore, StateStore

ALLOWED: dict[JobState, set[JobState]] = {
    JobState.CREATED: {JobState.VALIDATED, JobState.REJECTED, JobState.CANCELLED, JobState.FAILED},
    JobState.VALIDATED: {JobState.PLANNED, JobState.REJECTED, JobState.CANCELLED, JobState.FAILED},
    JobState.PLANNED: {JobState.AWAITING_APPROVAL, JobState.QUEUED, JobState.REJECTED, JobState.CANCELLED, JobState.FAILED},
    JobState.AWAITING_APPROVAL: {JobState.QUEUED, JobState.REJECTED, JobState.CANCELLED},
    JobState.QUEUED: {JobState.RUNNING, JobState.CANCELLED, JobState.FAILED},
    JobState.RUNNING: {JobState.VERIFYING, JobState.FAILED, JobState.CANCELLED},
    JobState.VERIFYING: {JobState.SUCCEEDED, JobState.FAILED},
    JobState.SUCCEEDED: set(), JobState.FAILED: {JobState.QUEUED}, JobState.CANCELLED: set(), JobState.REJECTED: set(),
}
TERMINAL = {JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED, JobState.REJECTED}


@dataclass
class Job:
    id: str
    function: str
    state: JobState
    request: dict[str, Any]
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    history: list[dict[str, Any]] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.state in TERMINAL


class JobManager:
    """Runs requests as tracked jobs with persistent state, artifacts and an audit trail."""

    _default: "JobManager | None" = None
    _lock = threading.Lock()

    def __init__(self, state: StateStore | None = None, artifacts: ArtifactStore | None = None) -> None:
        self.state = state or StateStore()
        self.artifacts = artifacts or ArtifactStore(state=self.state)

    @classmethod
    def default(cls) -> "JobManager":
        with cls._lock:
            if cls._default is None:
                cls._default = JobManager()
            return cls._default

    @classmethod
    def reset_default(cls) -> None:
        with cls._lock:
            cls._default = None

    def _transition(self, job_id: str, current: JobState, new: JobState, note: str = "", **fields: Any) -> JobState:
        if new not in ALLOWED[current]:
            raise JobStateError(f"job {job_id}: illegal transition {current.value} -> {new.value}")
        self.state.update_job(job_id, state=new.value, from_state=current.value, note=note, **fields)
        return new

    def create(self, request: ExecutionRequest, *, idempotency_key: str | None = None) -> str:
        existing = self._existing(request, idempotency_key)
        if existing:
            return existing["id"]
        job_id = "job_" + uuid.uuid4().hex[:16]
        try:
            self.state.insert_job(job_id, request.function, JobState.CREATED.value, idempotency_key=idempotency_key,
                                  input_hash=request.input_hash(), request=request.to_dict())
        except sqlite3.IntegrityError:  # another caller used the key a moment ago
            existing = self._existing(request, idempotency_key)
            if not existing:
                raise
            return existing["id"]
        self.state.audit("job.created", subject=job_id, detail={"function": request.function, "mode": request.mode.value})
        return job_id

    def _existing(self, request: ExecutionRequest, key: str | None) -> dict[str, Any] | None:
        row = self.state.find_by_idempotency_key(key) if key else None
        if row and (row["function"] != request.function or row["input_hash"] != request.input_hash()):
            raise ValidationError(f"idempotency key {key!r} already belongs to job {row['id']} with a different function or inputs",
                                  remediation="Use a new key for a new request.")
        return row

    def run(self, request: ExecutionRequest, *, idempotency_key: str | None = None) -> Result:
        """Create (or reuse by idempotency key) and execute a job synchronously.

        Of several callers with the same key one runs the job. The others get its result if it has finished, or a
        ``JobStateError`` while it is running.
        """
        from ..registry import REGISTRY
        existing = self._existing(request, idempotency_key)
        if existing and existing["state"] == JobState.SUCCEEDED.value:
            return result_from_dict(existing["result"], job_id=existing["id"])
        job_id = self.create(request, idempotency_key=idempotency_key)
        row = self.state.get_job(job_id)
        cur = JobState(row["state"])  # type: ignore[index]
        if cur == JobState.SUCCEEDED:
            return result_from_dict(row["result"], job_id=job_id)  # type: ignore[index]
        if cur in TERMINAL and cur != JobState.FAILED:
            raise JobStateError(f"job {job_id} is already {cur.value}")
        if cur not in {JobState.CREATED, JobState.FAILED}:
            raise JobStateError(f"job {job_id} is {cur.value} in another caller",
                                remediation=f"Wait for it. If its process has ended, call sq.jobs.abandon({job_id!r}) and submit again.")
        if cur == JobState.FAILED:
            cur = self._transition(job_id, cur, JobState.QUEUED, "retry")
        state = {"cur": cur}

        def on_state(name: str, note: str) -> None:
            target = JobState(name)
            c = state["cur"]
            if target == JobState.RUNNING and c == JobState.PLANNED:
                c = self._transition(job_id, c, JobState.QUEUED, "local in-process queue")
            if c == JobState.QUEUED and target in {JobState.VALIDATED, JobState.PLANNED}:
                return  # retry path: validation already happened
            state["cur"] = self._transition(job_id, c, target, note)

        try:
            result = REGISTRY.execute_request(request, on_state=on_state)
        except BudgetExceededError as exc:
            c = state["cur"]
            if c == JobState.PLANNED:
                c = self._transition(job_id, c, JobState.AWAITING_APPROVAL, exc.message, error_json=exc.to_dict())
            self.state.audit("job.awaiting_approval", subject=job_id, detail=exc.to_dict())
            raise
        except SansqritError as exc:
            self._fail(job_id, state["cur"], exc)
            raise
        except Exception as exc:  # unexpected: record a stable code
            self._fail(job_id, state["cur"], exc)
            raise
        c = self._transition(job_id, state["cur"], JobState.VERIFYING, "independent verification")
        verified = bool(result.passport and result.passport.verified)
        art_ids = [self.artifacts.put_json(result.to_dict(), kind="result", job_id=job_id)]
        if result.passport:
            art_ids.append(self.artifacts.put_json(result.passport.to_dict(), kind="passport", job_id=job_id))
            result.passport.artifact_ids = art_ids
        result.job_id = job_id
        final = JobState.SUCCEEDED if (verified or result.feasible is not False) else JobState.FAILED
        self._transition(job_id, c, final, "verified" if verified else "verification did not pass",
                         result_json=result.to_dict(), plan_json=None)
        self.state.audit(f"job.{final.value}", subject=job_id, detail={"objective": result.objective, "verified": verified})
        return result

    def _fail(self, job_id: str, cur: JobState, exc: BaseException) -> None:
        info = ErrorInfo.from_exception(exc).to_dict()
        target = JobState.REJECTED if cur in {JobState.CREATED, JobState.VALIDATED, JobState.PLANNED} else JobState.FAILED
        if target not in ALLOWED[cur]:
            target = JobState.FAILED
        self.state.update_job(job_id, state=target.value, from_state=cur.value, note=info["message"][:200], error_json=info)
        self.state.audit(f"job.{target.value}", subject=job_id, detail=info)

    def abandon(self, job_id: str, *, note: str = "its process ended") -> Job:
        """Mark an unfinished job as failed, so that its key can be used again. Only for jobs whose process is gone."""
        j = self.get(job_id)
        if j.done or j.state == JobState.AWAITING_APPROVAL:
            raise JobStateError(f"job {job_id} is {j.state.value}; only unfinished jobs can be abandoned")
        self._transition(job_id, j.state, JobState.FAILED, f"abandoned: {note}")
        self.state.audit("job.abandoned", subject=job_id, detail={"from": j.state.value, "note": note})
        return self.get(job_id)

    def cancel(self, job_id: str) -> Job:
        j = self.get(job_id)
        self._transition(job_id, j.state, JobState.CANCELLED, "cancelled by user")
        self.state.audit("job.cancelled", subject=job_id)
        return self.get(job_id)

    def approve(self, job_id: str, *, max_cost: float) -> Result:
        """Approve a job that stopped at its spend cap: re-runs it with the raised cap."""
        j = self.get(job_id)
        if j.state != JobState.AWAITING_APPROVAL:
            raise JobStateError(f"job {job_id} is {j.state.value}, not awaiting approval")
        self._transition(job_id, j.state, JobState.REJECTED, f"superseded by approved re-run (cap {max_cost})")
        self.state.audit("job.approved", subject=job_id, detail={"max_cost": max_cost})
        return self.run(request_from_dict({**j.request, "max_cost": max_cost}))

    def get(self, job_id: str) -> Job:
        row = self.state.get_job(job_id)
        if row is None:
            raise JobStateError(f"no job {job_id}")
        return Job(row["id"], row["function"], JobState(row["state"]), row["request"] or {}, row["result"], row["error"],
                   row["plan"], self.state.transitions(job_id))

    def list(self, **kwargs: Any) -> list[dict[str, Any]]:
        return [{k: v for k, v in r.items() if k in {"id", "function", "state", "created_at", "updated_at"}}
                for r in self.state.list_jobs(**kwargs)]

    def replay(self, job_id: str) -> dict[str, Any]:
        j = self.get(job_id)
        if not j.result:
            raise JobStateError(f"job {job_id} has no result to replay")
        from ..evidence import replay
        return replay(j.result)


def request_from_dict(d: dict[str, Any]) -> ExecutionRequest:
    """The stored request with every option it was made with."""
    from ..registry import REGISTRY
    options = {k: d[k] for k in ("mode", "solver", "seed", "time_limit", "max_cost", "max_memory_bytes", "compare_quantum", "allow_fallback", "tags") if k in d}
    return REGISTRY.build_request(d["function"], d.get("inputs"), **options)


def result_from_dict(d: dict[str, Any], *, job_id: str | None = None) -> Result:
    from ..contracts import CostQuote, EvidencePassport
    p = d.get("passport")
    passport = None
    if p:
        p = dict(p)
        p.pop("schema_version", None)
        cost = p.pop("cost", None) or {}
        passport = EvidencePassport(**{**p, "cost": CostQuote(**cost)})
    err = ErrorInfo(**d["error"]) if d.get("error") else None
    return Result(d["function"], d["status"], d.get("solution"), d.get("objective"), d.get("feasible"), passport,
                  d.get("report") or {}, d.get("quantum"), job_id or d.get("job_id"), err)


def to_dict(job: Job) -> dict[str, Any]:
    return to_jsonable(job.__dict__)
