"""Running the service: regions, service levels, backup with restore drills, release and rollback, and traces for OpenTelemetry.

    residency = Residency("eu-west", {"acme": ("eu-west", "eu-north")})        # who may be served from here
    report = service_levels(gate, Objective(availability=0.995, seconds=30))   # error budget and alerts
    backup(gate, "backups/monday"); drill("backups/monday", key)               # restores into an empty folder and checks everything
    releases = Releases("service/releases.db"); releases.activate("optimization.knapsack", "1.1.0", by="ana", reason="faster solver")
    releases.rollback("optimization.knapsack", by="ana", reason="worse results")
    otlp(gate.spans())                                                         # the JSON form that OpenTelemetry collectors take

The region is what the operator states about the computer; a program cannot find out where it stands.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
import shutil
import sqlite3
import tempfile
import time
import urllib.request
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit

from .errors import SecurityError, ValidationError
from .governance_a25 import _name, denied


# ------------------------------------------------------------------ regions
class Residency:
    """Which tenants may have their data processed in which regions. A tenant without an entry is refused."""

    def __init__(self, region: str, tenants: Mapping[str, Sequence[str]]):
        self.region = _name(region, "a region")
        if any(isinstance(v, str) for v in tenants.values()):
            raise ValidationError("give a list of regions for every tenant")
        self.tenants = {_name(t, "a tenant"): tuple(_name(r, "a region") for r in v) for t, v in tenants.items()}

    def place(self, tenant: str, wanted: str | None = None) -> str:
        """The region of a job on this service, or a refusal. ``wanted`` is the region that the caller asks for."""
        self.check(tenant, self.region)
        if wanted is not None and wanted != self.region:
            raise denied(f"the job is to run in {wanted}; this service stands in {self.region}")
        return self.region

    def check(self, tenant: str, region: str) -> str:
        """For everything that leaves the service, such as a job for a provider or a backup."""
        if region not in self.tenants.get(tenant, ()):
            raise denied(f"data of {tenant} may not be processed in {region}")
        return region


# ------------------------------------------------------------------ service levels
@dataclass(frozen=True)
class Objective:
    """``availability``: share of jobs that must not fail because of the service; ``seconds``: time within which ``share`` of the jobs must end."""

    availability: float = 0.99
    seconds: float = 60.0
    share: float = 0.95

    def __post_init__(self):
        if not 0 < self.availability < 1 or not 0 < self.share < 1 or not self.seconds > 0:
            raise ValidationError("shares lie between 0 and 1 and the time is positive")


#: Errors for which the service is responsible: time limit, lost process, unexpected error, failed check of a result.
SERVICE_FAULTS = ("SQ-601", "SQ-602", "SQ-999", "SQ-501")


def service_levels(gateway: Any, objective: Objective, *, now: float | None = None, days: float = 28.0, tenant: str | None = None) -> dict[str, Any]:
    """Availability and speed of the last days against the objective, with the part of the error budget that is used.

    Jobs that fail because of their inputs do not count against the service, and neither do cancelled ones. An alert is raised
    if the budget is burned fast in a long and a short window at once, so that it starts soon and ends soon after the repair.
    """
    now = time.time() if now is None else now
    rows = gateway._query("SELECT c.id, c.created, c.ended, c.outcome, q.error_json FROM calls c JOIN queue q ON q.id=c.id WHERE c.created>=? AND c.created<=? AND (? IS NULL OR c.tenant=?) ORDER BY c.created", now - days * 86400, now, tenant, tenant)
    jobs = []
    for r in rows:
        code = json.loads(r["error_json"]).get("code") if r["error_json"] else None
        if r["ended"] is None:
            if now - r["created"] <= objective.seconds:
                continue  # it can still be in time
            jobs.append((r["created"], True, None))
        elif r["outcome"] != "cancelled":
            jobs.append((r["created"], r["outcome"] == "done" or code not in SERVICE_FAULTS, r["ended"] - r["created"]))
    allowed = 1 - objective.availability

    def window(hours: float) -> dict[str, Any]:
        part = [ok for at, ok, _ in jobs if at >= now - hours * 3600]
        bad = sum(not ok for ok in part)
        return {"hours": hours, "jobs": len(part), "failed": bad, "burn_rate": bad / len(part) / allowed if part else 0.0}
    windows = {h: window(h) for h in (0.5, 1, 6, 24, 72)}
    alerts = [{"level": level, "long": windows[a], "short": windows[b]} for level, a, b, limit in (("page", 1, 0.5, 14.4), ("page", 6, 0.5, 6.0), ("ticket", 72, 6, 1.0)) if min(windows[a]["burn_rate"], windows[b]["burn_rate"]) > limit]
    n, failed = len(jobs), sum(not ok for _, ok, _ in jobs)
    times = sorted(math.inf if t is None else t for _, ok, t in jobs if ok)
    fast = sum(t <= objective.seconds for t in times)
    at = lambda q: None if not times or math.isinf(times[max(0, math.ceil(q * len(times)) - 1)]) else times[max(0, math.ceil(q * len(times)) - 1)]  # noqa: E731
    return {"jobs": n, "failed_by_service": failed, "availability": 1 - failed / n if n else None, "available_enough": None if not n else failed <= allowed * n + 1e-12, "budget_used": failed / (allowed * n) if n else 0.0,
            "in_time": fast / len(times) if times else None, "fast_enough": None if not times else fast >= objective.share * len(times) - 1e-12, "median_seconds": at(0.5), "p95_seconds": at(0.95), "alerts": alerts, "windows": list(windows.values())}


# ------------------------------------------------------------------ backup
_BASES = ("jobs.db", "usage.db", "workspace.db", "releases.db")
_FOLDERS = ("artifacts", "workspace.db.files")


def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def _seal(key: bytes, files: Mapping[str, str], at: float) -> str:
    return hmac.new(hmac.new(key, b"backup", hashlib.sha256).digest(), json.dumps([dict(files), at], sort_keys=True).encode(), hashlib.sha256).hexdigest()


def backup(gateway: Any, folder, *, region: str | None = None) -> dict[str, Any]:
    """Copy a running service into a new folder. The key is not copied: keep it somewhere else, or the backup can be read by whoever finds it.

    The jobs are copied first. Whatever happens during the copy is then at most missing in the jobs, never in the accounts or
    in the audit record, and a job that is missing its end is simply run again after a restore without a second charge.
    """
    folder, home, start = Path(folder), Path(gateway.home), time.time()
    if folder.exists() and any(folder.iterdir()):
        raise ValidationError("the folder for the backup must be empty")
    if gateway.residency is not None:
        for t in {r["tenant"] for r in gateway._query("SELECT DISTINCT tenant FROM calls")}:
            gateway.residency.check(t, region or gateway.residency.region)
    folder.mkdir(parents=True, exist_ok=True)
    for name in _BASES:
        if (home / name).exists():
            with closing(sqlite3.connect(home / name, timeout=30)) as a, closing(sqlite3.connect(folder / name)) as b:
                a.backup(b)
        if name == "jobs.db" and (home / "artifacts").is_dir():
            shutil.copytree(home / "artifacts", folder / "artifacts", ignore=shutil.ignore_patterns("*.part", "*.tmp"))
    if (home / "workspace.db.files").is_dir():
        shutil.copytree(home / "workspace.db.files", folder / "workspace.db.files")
    files = {p.relative_to(folder).as_posix(): _digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}
    record = {"format": 1, "at": start, "files": files, "seal": _seal(gateway.workspace._key, files, start)}
    (folder / "backup.json").write_text(json.dumps(record, sort_keys=True, indent=1), encoding="utf-8")
    return {"at": start, "files": len(files), "bytes": sum((folder / f).stat().st_size for f in files), "seconds": time.time() - start}


def check_backup(folder, key: bytes) -> dict[str, Any]:
    """Refuse a backup that is incomplete, was changed or belongs to another key."""
    folder = Path(folder)
    try:
        record = json.loads((folder / "backup.json").read_text(encoding="utf-8"))
        files, at, seal = dict(record["files"]), record["at"], record["seal"]
    except (OSError, ValueError, KeyError, TypeError):
        raise SecurityError("the folder holds no readable backup", code="SQ-706") from None
    if record.get("format") != 1 or not isinstance(seal, str) or not hmac.compare_digest(seal, _seal(key, files, at)):
        raise SecurityError("the backup was changed or belongs to another key", code="SQ-706")
    found = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {"backup.json"}
    if found != set(files):
        raise SecurityError(f"files are missing or were added: {sorted(found ^ set(files))[:5]}", code="SQ-706")
    for name, digest in files.items():
        if _digest(folder / name) != digest:
            raise SecurityError(f"the file {name} was changed", code="SQ-706")
    return record


def restore(folder, home, key: bytes) -> dict[str, Any]:
    """Put a checked backup into an empty folder. Start the service there with the same key."""
    start, home = time.time(), Path(home)
    record = check_backup(folder, key)
    if home.exists() and any(p.name != "service.key" for p in home.iterdir()):
        raise ValidationError("restore into an empty folder; the damaged one is still needed to find the cause")
    home.mkdir(parents=True, exist_ok=True)
    for name in record["files"]:
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(Path(folder) / name, home / name)
    return {"backup_from": record["at"], "files": len(record["files"]), "seconds": time.time() - start}


def drill(folder, key: bytes, *, max_age_hours: float = 24.0, max_restore_seconds: float = 600.0) -> dict[str, Any]:
    """Restore a backup into a temporary folder and check that it is usable: every audit chain, every stored file, every result, every account.

    ``lost_seconds`` is how old the backup is, which is what a loss of the service now would cost.
    """
    from .gateway_a39 import Gateway
    start, problems = time.time(), []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
        home = Path(t) / "service"
        info = restore(folder, home, key)
        tariffs = [r[0] for r in _read(home / "usage.db", "SELECT DISTINCT tariff FROM jobs")]
        with Gateway(home, key, workers=0) as g:
            tenants = [r[0] for r in _read(home / "workspace.db", "SELECT DISTINCT tenant FROM audit ORDER BY tenant")]
            entries = 0
            for tenant in tenants:
                last = ""
                with closing(g.workspace._db()) as db:
                    for n, row in enumerate(db.execute("SELECT tenant, seq, at, actor, event, subject, details, mac FROM audit WHERE tenant=? ORDER BY seq", (tenant,)), 1):
                        text = json.dumps([last, *row[:7]], sort_keys=True, separators=(",", ":"))
                        if row[1] != n or not hmac.compare_digest(g.workspace._mac("audit", tenant, text), row[7]):
                            problems.append(f"the audit record of {tenant} breaks at entry {n}")
                            break
                        last, entries = row[7], entries + 1
            results = 0
            for c in g._query("SELECT c.id, c.tenant, c.call FROM calls c JOIN queue q ON q.id=c.id WHERE q.state='done'"):
                try:
                    g.queue.result(c["id"])
                    results += 1
                except Exception as exc:
                    problems.append(f"the result of {c['id']} is not readable ({type(exc).__name__})")
            files = g._query("SELECT id FROM artifacts ORDER BY id")
            for a in files:
                try:
                    g.queue.artifacts.get_bytes(a["id"])
                except Exception as exc:
                    problems.append(f"the stored file {a['id'][:12]} is not readable ({type(exc).__name__})")
            for c in g._query("SELECT id, tenant, call FROM calls"):
                try:
                    g.usage.job(c["tenant"], c["call"])
                except ValidationError:
                    problems.append(f"the job {c['id']} has no account")
            health = g.health()["status"]
    now = time.time()
    lost, took = now - info["backup_from"], now - start
    if lost > max_age_hours * 3600:
        problems.append(f"the backup is {lost / 3600:.1f} hours old, allowed are {max_age_hours:g}")
    if took > max_restore_seconds:
        problems.append(f"the restore took {took:.0f} seconds, allowed are {max_restore_seconds:g}")
    return {"usable": not problems and health == "ready", "problems": problems, "lost_seconds": lost, "restore_seconds": took, "tenants": len(tenants), "audit_entries": entries, "results": results, "stored_files": len(files), "tariffs": tariffs}


def _read(path: Path, sql: str) -> list[tuple]:
    with closing(sqlite3.connect(path)) as db:
        return db.execute(sql).fetchall()


# ------------------------------------------------------------------ releases
class Releases:
    """Which version of each function answers. Every change is kept, and a rollback goes to the state before the last change.

    A release also notes the versions of the numerical packages. ``check`` says when the installed ones differ: going back to an
    older function does not bring back an older solver, and nobody should believe that it did.
    """

    def __init__(self, path):
        self.path = str(path)
        with closing(self._db()) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS releases(seq INTEGER PRIMARY KEY AUTOINCREMENT, function TEXT NOT NULL, version TEXT NOT NULL, model TEXT, packages TEXT NOT NULL, actor TEXT NOT NULL, reason TEXT NOT NULL, at REAL NOT NULL, undoes INTEGER)")

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    @staticmethod
    def packages() -> dict[str, str]:
        from .contracts import environment_versions
        out = {k: v for k, v in environment_versions().items() if k not in ("python", "platform", "sansqrit")}
        try:
            import highspy
            out["highspy"] = str(getattr(highspy, "__version__", "installed"))
        except ImportError:
            pass
        return out

    def _add(self, db, function, version, model, packages, by, reason, undoes=None) -> dict[str, Any]:
        if not isinstance(reason, str) or len(reason.split()) < 2:
            raise ValidationError("give a reason of at least two words")
        db.execute("INSERT INTO releases(function, version, model, packages, actor, reason, at, undoes) VALUES(?,?,?,?,?,?,?,?)", (function, version, model, packages, _name(by, "an actor name"), reason[:500], time.time(), undoes))
        return self._current(db, function)

    def _current(self, db, function: str) -> dict[str, Any] | None:
        r = db.execute("SELECT * FROM releases WHERE function=? ORDER BY seq DESC LIMIT 1", (function,)).fetchone()
        return {**dict(r), "packages": json.loads(r["packages"])} if r else None

    def activate(self, function: str, version: str, *, by: str, reason: str, model: bytes | None = None) -> dict[str, Any]:
        """Let this version answer from now on. ``model`` is the content of a trained model that belongs to it."""
        from .registry import REGISTRY
        about = REGISTRY.describe(f"{function}@{version}")
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            return self._add(db, about["name"], version, hashlib.sha256(model).hexdigest() if model is not None else None, json.dumps(self.packages(), sort_keys=True), by, reason)

    def rollback(self, function: str, *, by: str, reason: str) -> dict[str, Any]:
        """Back to the release before the active one. A second rollback goes one further back."""
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT * FROM releases WHERE function=? ORDER BY seq", (function,)).fetchall()
            stack: list[sqlite3.Row] = []
            for r in rows:
                if r["undoes"] is None:
                    stack.append(r)
                else:
                    stack.pop()
            if len(stack) < 2:
                raise ValidationError(f"there is no earlier release of {function}")
            old = stack[-2]
            return self._add(db, function, old["version"], old["model"], old["packages"], by, reason, undoes=stack[-1]["seq"])

    def active(self, function: str) -> dict[str, Any] | None:
        with closing(self._db()) as db:
            return self._current(db, function)

    def history(self, function: str) -> list[dict[str, Any]]:
        with closing(self._db()) as db:
            return [{**dict(r), "packages": json.loads(r["packages"])} for r in db.execute("SELECT * FROM releases WHERE function=? ORDER BY seq", (function,))]

    def check(self, function: str, *, model: bytes | None = None) -> dict[str, Any]:
        """Whether the active release runs with the packages and the model with which it was released."""
        r = self.active(function)
        if r is None:
            raise ValidationError(f"no release of {function} is active")
        now = self.packages()
        changed = {k: (v, now.get(k)) for k, v in r["packages"].items() if now.get(k) != v}
        same = r["model"] is None and model is None or r["model"] is not None and model is not None and hmac.compare_digest(r["model"], hashlib.sha256(model).hexdigest())
        return {"function": function, "version": r["version"], "packages_changed": changed, "model_is_the_released_one": same, "as_released": same and not changed}


# ------------------------------------------------------------------ OpenTelemetry
def otlp(spans: Sequence[Mapping[str, Any]], *, service: str = "sansqrit", environment: str = "production") -> dict[str, Any]:
    """Spans of ``Gateway.spans`` as an OTLP request in its JSON form (trace service, protocol version 1)."""
    from . import __version__

    def value(v: Any) -> dict[str, Any]:
        if isinstance(v, bool):
            return {"boolValue": v}
        if isinstance(v, int):
            return {"intValue": str(v)}
        if isinstance(v, float):
            return {"doubleValue": v}
        if isinstance(v, (list, tuple)):
            return {"arrayValue": {"values": [value(x) for x in v]}}
        return {"stringValue": str(v)}
    pairs = lambda d: [{"key": k, "value": value(v)} for k, v in d.items() if v is not None]  # noqa: E731
    out = [{"traceId": s["trace"], "spanId": s["span"], **({"parentSpanId": s["parent"]} if s["parent"] else {}), "name": s["name"], "kind": 2 if s["name"].startswith("job ") else 1, "startTimeUnixNano": str(int(s["start"] * 1e9)), "endTimeUnixNano": str(int(s["end"] * 1e9)),
            "attributes": pairs({f"sansqrit.{k}": v for k, v in s["about"].items()}), "status": {"code": 1 if s["ok"] else 2}} for s in spans]
    return {"resourceSpans": [{"resource": {"attributes": pairs({"service.name": service, "service.version": __version__, "deployment.environment.name": environment})}, "scopeSpans": [{"scope": {"name": "sansqrit.gateway", "version": __version__}, "spans": out}]}]}


def send_spans(gateway: Any, url: str, *, after: int = 0, headers: Mapping[str, str] | None = None, timeout: float = 10.0, batch: int = 500) -> int:
    """Send finished spans to a collector, such as ``http://127.0.0.1:4318/v1/traces``, and return the number of the last one sent.

    Nothing is sent unless the operator calls this. The spans hold tenant, project, function, cost and artifact ids, no inputs.
    """
    u = urlsplit(url)
    if u.scheme != "https" and not (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost", "::1")):
        raise SecurityError("spans are only sent over https, or to this computer")
    while spans := gateway.spans(after=after)[:batch]:
        request = urllib.request.Request(url, json.dumps(otlp(spans)).encode(), {"Content-Type": "application/json", **(headers or {})})
        with urllib.request.urlopen(request, timeout=timeout) as r:
            answer = json.loads(r.read() or b"{}")
        rejected = int((answer.get("partialSuccess") or {}).get("rejectedSpans", 0))
        if rejected:
            raise ValidationError(f"the collector refused {rejected} spans: {re.sub(r'[^ -~]', ' ', str(answer['partialSuccess'].get('errorMessage')))[:200]}")
        after = spans[-1]["seq"]
    return after


__all__ = ["Residency", "Objective", "SERVICE_FAULTS", "service_levels", "backup", "check_backup", "restore", "drill", "Releases", "otlp", "send_spans"]
