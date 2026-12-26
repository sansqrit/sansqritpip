"""The registered functions as a service for several tenants: rights, limits, budgets, jobs, audit record and traces.

    gate = Gateway("service", key, tariff=Tariff("2026-01", {"job": "0.01", "second": "0.002"}))
    token = gate.workspace.add_actor("acme", "ana", ["planner"])
    gate.usage.set_budget("acme", "50")

    ana = gate.sign_in(token)
    job = gate.submit(ana, "optimization.knapsack", {"inputs": {"values": [6, 5], "weights": [3, 2], "capacity": 4}}, key="order-17")
    gate.wait(ana, job["id"], 30)
    gate.result(ana, job["id"])["solution"]

This part knows nothing about HTTP. ``gateway_server_a39`` puts the REST interface and the MCP tools in front of it, and both
call the methods below, so they cannot differ in what they allow. The answers have the form given in ``contract_a39``.

A job is checked against the contract, planned, compared with the limits and priced before it is stored. Planning happens in
another process with limits of its own (``admission_a39``). The highest possible price is held in the budget until the job
ends; then the seconds of the successful attempt are charged at the prices of the day of the order. Failed jobs are free.
"""
from __future__ import annotations

import hashlib
import hmac
import importlib
import json
import logging
import re
import secrets
import threading
import time
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .admission_a39 import Planner, TooManyRequests
from .contract_a39 import CONTRACT_VERSION, OPTIONS, check, check_inputs, decode_inputs, inputs_schema
from . import errors
from .contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan, to_jsonable
from .errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SansqritError, UnknownFunctionError, ValidationError, WorkerLostError
from .governance_a25 import Session, Workspace, denied
from .identity_a39 import Identity, IdentityProvider, allows
from .jobs.queue_a24 import JobQueue
from .jobs.store import add_tenant
from .registry import REGISTRY, DecisionFunction
from .usage_a39 import Tariff, UsageBook, money

_CALL = "service.call"
_STATES = {"waiting": "waiting", "leased": "running", "done": "done", "dead": "failed", "cancelled": "cancelled"}
_TRACE = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-[0-9a-f]{2}")
_SCHEMA = """
CREATE TABLE IF NOT EXISTS calls(call TEXT PRIMARY KEY, id TEXT UNIQUE NOT NULL, tenant TEXT NOT NULL, actor TEXT NOT NULL, function TEXT NOT NULL, version TEXT NOT NULL, project TEXT NOT NULL, region TEXT NOT NULL, digest TEXT NOT NULL, quote INTEGER NOT NULL,
                                 tariff TEXT NOT NULL, prices TEXT NOT NULL, created REAL NOT NULL, trace TEXT NOT NULL, parent TEXT, ended REAL, outcome TEXT);
CREATE INDEX IF NOT EXISTS calls_tenant ON calls(tenant, created);
CREATE TABLE IF NOT EXISTS service_format(only_row INTEGER PRIMARY KEY CHECK (only_row = 1), number INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS service_tariff(only_row INTEGER PRIMARY KEY CHECK (only_row = 1), tariff TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS scopes(tenant TEXT, actor TEXT, source TEXT, scopes TEXT NOT NULL, PRIMARY KEY(tenant, actor, source));
CREATE TABLE IF NOT EXISTS spans(seq INTEGER PRIMARY KEY AUTOINCREMENT, trace TEXT NOT NULL, span TEXT NOT NULL, parent TEXT, name TEXT NOT NULL, start REAL NOT NULL, end REAL NOT NULL, ok INTEGER NOT NULL, about TEXT NOT NULL);
"""
# gives rows without a tenant the one of their call; jobs of attempts are found by the key "<queued job>:<lease>"
_OWNED = tuple(f"UPDATE {table} SET tenant = COALESCE((SELECT tenant FROM {source} LIMIT 1), '') WHERE tenant = ''" for table, source in (
    ("queue", "calls WHERE calls.id = queue.id"),
    ("queue_events", "queue WHERE queue.id = queue_events.id"),
    ("jobs", "queue WHERE jobs.idempotency_key >= queue.id || ':' AND jobs.idempotency_key < queue.id || ';'"),
    ("transitions", "jobs WHERE jobs.id = transitions.job_id"),
    ("artifacts", "jobs WHERE jobs.id = artifacts.job_id"),
    ("audit", "jobs WHERE jobs.id = audit.subject"),
    ("spans", "calls WHERE calls.id = json_extract(spans.about, '$.job')")))
FORMAT = 1  # of the service folder; raised when an older program could misread it
_START_SECONDS = 15.0  # that the process of a job may take before the work begins; the charge never exceeds the quote
log = logging.getLogger("sansqrit.service")
_in_job = False  # True only in the process of an attempt


class _Call(DecisionFunction):
    """Runs in the process of an attempt: turns the stored JSON inputs into Python values and runs the function itself."""

    manifest = FunctionManifest(name=_CALL, version="1.0.0", title="Run a function for the service", description="Internal", domain="service", inputs=(ParameterSpec("function", "str"), ParameterSpec("inputs", "dict"), ParameterSpec("options", "dict"), ParameterSpec("memory", "int")))

    def plan(self, inputs, request):
        return Plan(function=_CALL, function_version="1.0.0", mode=ExecutionMode.CLASSICAL, solver="service", baseline_solver=None)

    def execute(self, inputs, request, plan):
        from .isolation_a22 import cap_memory
        if _in_job:  # the estimate of the plan can be wrong
            cap_memory(inputs["memory"])
        try:
            return REGISTRY.run(inputs["function"], decode_inputs(inputs["function"], inputs["inputs"]), **inputs["options"])
        except MemoryError:
            raise ResourceLimitExceeded(f"the job needed more than {inputs['memory'] >> 20} MiB", remediation="Make the problem smaller.") from None


def register() -> None:
    """Make the internal function known in this process. Only the service and its workers call this."""
    if _CALL not in REGISTRY.names():
        REGISTRY.register(_Call())


def register_job() -> None:
    """``register`` for the process of one attempt, where the memory limit is applied."""
    global _in_job
    register()
    _in_job = True


def offered() -> list[str]:
    """The functions that the service offers: all available ones, without internal ones."""
    return [n for n in REGISTRY.names() if not n.startswith(("service.", "compiler."))]


def _content(result: Any) -> str:
    """What a result says, without times and ids, in one spelling."""
    return json.dumps({k: json.loads(json.dumps(to_jsonable(getattr(result, k)))) for k in ("solution", "objective", "feasible")}, sort_keys=True)


@dataclass(frozen=True)
class Limits:
    """What a single caller may ask for."""

    seconds: float = 120.0  # per job
    qubits: int = 20
    memory_bytes: int = 2 << 30
    variables: int = 20_000
    waiting: int = 100  # jobs of one tenant that are not finished
    per_minute: int = 300  # calls of one person

    def __post_init__(self):
        if min(self.seconds, self.qubits, self.memory_bytes, self.variables, self.waiting, self.per_minute) <= 0 or self.seconds > 3600:
            raise ValidationError("limits must be positive, and a job has at most 3600 seconds")


class Gateway:
    """The service without its network part. Several may share one folder; ``workers=0`` takes jobs but leaves the work to others.

    A ``tariff`` is kept in the folder and used by later starts that name none. Jobs keep the prices under which they were ordered.

    ``imports`` names functions such as ``"mycompany.models:register"`` that add own functions to the registry, here and in
    the process of every job. They must be safe to call more than once.
    """

    def __init__(self, home, key: bytes, *, tariff: Tariff | None = None, limits: Limits | None = None, identity: IdentityProvider | None = None, residency: Any = None, releases: Any = None, workers: int = 1, targets: Mapping[str, Any] | None = None, imports: tuple[str, ...] = ()):
        if type(workers) is not int or not 0 <= workers <= 32:
            raise ValidationError("give 0 to 32 workers")
        register()
        for name in imports:
            module, _, function = name.partition(":")
            getattr(importlib.import_module(module), function)()
        self.home = Path(home)
        self.home.mkdir(parents=True, exist_ok=True)
        self.workspace = Workspace(self.home / "workspace.db", key, targets=targets)
        if tariff is not None and set(tariff.prices) != {"job", "second"}:
            raise ValidationError("the tariff of the service needs prices for job and second")
        self.queue = JobQueue(self.home / "jobs.db", imports=("sansqrit.gateway_a39:register_job", *imports))
        self.limits, self.identity, self.residency, self.releases = limits or Limits(), identity, residency, releases
        self._planner = Planner(imports)
        self._health: tuple[float, dict[str, Any]] | None = None
        self._stop, self._rate, self._rate_lock = threading.Event(), {}, threading.Lock()
        with self.queue.state._lock:
            self.queue.state._conn.executescript(_SCHEMA)
        with self.queue.state._write():
            db = self.queue.state._conn
            add_tenant(db, "spans")
            for owner in _OWNED:  # rows written by an older version
                db.execute(owner)
            self.queue.state._conn.execute("INSERT OR IGNORE INTO service_format VALUES(1,?)", (FORMAT,))
            found = self.queue.state._conn.execute("SELECT number FROM service_format").fetchone()[0]
        if found > FORMAT:
            self.queue.state.close()
            raise JobStateError(f"the service folder has format {found}, this version knows up to {FORMAT}", remediation="Install the newer version again, or restore the backup from before the upgrade into an empty folder.")
        if tariff is not None:
            with self.queue.state._write():
                self.queue.state._conn.execute("INSERT OR REPLACE INTO service_tariff VALUES(1,?)", (json.dumps([tariff.name, dict(tariff.prices), tariff.currency]),))
        else:
            kept = self._query("SELECT tariff FROM service_tariff")
            tariff = Tariff(*json.loads(kept[0]["tariff"])) if kept else Tariff("free", {"job": "0", "second": "0"})
        self.usage = UsageBook(self.home / "usage.db", tariff=tariff)
        self._recover()
        self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        for t in self._threads:
            t.start()

    def close(self) -> None:
        """Finish running jobs and stop. Waiting jobs stay in the folder."""
        self._stop.set()
        for t in self._threads:
            t.join()
        self._planner.close()
        self.queue.state.close()

    def __enter__(self) -> "Gateway":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _query(self, sql: str, *values: Any) -> list[dict[str, Any]]:
        with self.queue.state._lock:
            return [dict(r) for r in self.queue.state._conn.execute(sql, values).fetchall()]

    def _work(self) -> None:
        ended = swept = time.monotonic()
        while not self._stop.is_set():
            try:
                now = time.monotonic()
                if now - ended > 2:  # jobs that ended without a worker here, for example because theirs was lost
                    ended = now
                    self._close_accounts()
                if now - swept > 60:
                    swept = now
                    self._free_unused()
                done = self.queue.work_one()
                if done is None:
                    self._stop.wait(0.05)
                elif done["state"] in ("done", "dead", "cancelled"):
                    self._finish(done["id"])
            except Exception as exc:  # a worker must survive a full disk or a locked file and try again
                log.error("worker: %s", type(exc).__name__)
                self._stop.wait(1.0)

    def _recover(self) -> None:
        """After a crash: close the accounts of ended jobs, and free amounts held for jobs that were never stored."""
        self._close_accounts()
        self._free_unused()

    def _close_accounts(self) -> None:
        for r in self._query("SELECT c.id FROM calls c JOIN queue q ON q.id=c.id WHERE c.ended IS NULL AND q.state IN ('done','dead','cancelled')"):
            self._finish(r["id"])

    def _free_unused(self) -> None:
        wanted = "SELECT 1 AS x FROM queue q WHERE q.key=? AND (q.state IN ('waiting','leased') OR EXISTS (SELECT 1 FROM calls c WHERE c.id=q.id))"
        for tenant, call in self.usage.open_jobs(older_than=300):
            # other programs may keep their own reservations in the same book, for example hybrid runs
            if re.fullmatch(r"c_[0-9a-f]{40}", call) and not self._query(wanted, call):
                self.usage.release(tenant, call, reason="never stored")
                if self._query(wanted, call):  # stored in this very moment by a repeated request
                    c = self.usage.job(tenant, call)
                    held = [e["reserved"] for e in self.usage.entries(tenant, call) if e["kind"] == "reserved"][-1]
                    self.usage.reserve(tenant, call, held, project=c["project"], function=c["function"])

    # -------------------------------------------------------------- people
    def sign_in(self, token: str) -> Session:
        """A session for a token of the workspace or, if a provider is configured, of a company account."""
        if isinstance(token, str) and token.startswith("sqt_") or self.identity is None:
            return self.workspace.sign_in(token)
        return self._enter(self.identity.verify(token))

    def _enter(self, who: Identity) -> Session:
        """The rights of a company account are taken from its groups at every sign-in. An account switched off here stays off."""
        ws = self.workspace
        with closing(ws._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row, roles = db.execute("SELECT id, roles, active FROM actors WHERE tenant=? AND name=?", (who.tenant, who.actor)).fetchone(), ",".join(who.roles)
            if row is None:
                row = (secrets.token_hex(8), roles, 1)
                db.execute("INSERT INTO actors VALUES(?,?,?,?,?,1)", (row[0], who.tenant, who.actor, ws._hash(secrets.token_urlsafe(32)), roles))
                ws._audit(db, who.tenant, "identity provider", "actor added", who.actor, roles=list(who.roles))
            elif not row[2]:
                raise denied("this account is switched off here")
            elif row[1] != roles:
                db.execute("UPDATE actors SET roles=? WHERE id=?", (roles, row[0]))
                ws._audit(db, who.tenant, "identity provider", "roles changed", who.actor, roles=list(who.roles))
        self._store_scopes(who.tenant, who.actor, "identity provider", who.scopes)
        s = Session(ws, row[0], who.tenant, who.actor)
        s._end = min(s._end, time.monotonic() + max(0.0, who.expires - time.time()))
        return s

    def _store_scopes(self, tenant: str, actor: str, source: str, scopes: Any) -> None:
        text = json.dumps(scopes)
        if self._query("SELECT 1 AS x FROM scopes WHERE tenant=? AND actor=? AND source=? AND scopes=?", tenant, actor, source, text):
            return  # signing in happens at every call
        with self.queue.state._write():
            self.queue.state._conn.execute("INSERT OR REPLACE INTO scopes VALUES(?,?,?,?)", (tenant, actor, source, text))

    def set_scope(self, admin: Session, actor: str, *, functions: tuple[str, ...] = ("*",), projects: tuple[str, ...] = ("*",)) -> None:
        """Limit which functions and projects a person of the own tenant may use. For administrators.

        For a company account this comes on top of the limits of its groups: both must allow a job.
        """
        if isinstance(functions, str) or isinstance(projects, str):
            raise ValidationError("functions and projects are lists of patterns")
        with closing(self.workspace._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            admin._allow(db, "admin")
            if not db.execute("SELECT 1 FROM actors WHERE tenant=? AND name=? AND active=1", (admin.tenant, actor)).fetchone():
                raise ValidationError("there is no such active actor")
            admin._log(db, "scope changed", actor, functions=list(functions), projects=list(projects))
        self._store_scopes(admin.tenant, actor, "administrator", [[list(functions), list(projects)]])

    def _may(self, who: Session, *roles: str, event: str | None = None, subject: str = "", **details: Any) -> None:
        with closing(self.workspace._db()) as db, db:
            if event:
                db.execute("BEGIN IMMEDIATE")
            who._allow(db, *roles)
            if event:
                who._log(db, event, subject, **details)

    def _record(self, tenant: str, actor: str, event: str, id: str, **details: Any) -> None:
        """An audit entry that a job has only once. Safe to repeat, so that an entry lost in a crash is written later."""
        with closing(self.workspace._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute("SELECT 1 FROM audit WHERE tenant=? AND subject=? AND event=? LIMIT 1", (tenant, id, event)).fetchone():
                self.workspace._audit(db, tenant, actor, event, id, **details)

    def _accepted(self, c: Mapping[str, Any]) -> None:
        self._record(c["tenant"], c["actor"], "job accepted", c["id"], function=c["function"], version=c["version"], project=c["project"], region=c["region"], request_digest=self.workspace._mac("inputs", c["tenant"], self.queue._row(c["id"])["request_json"]), price=money(c["quote"]))

    def _refused(self, who: Session, function: str, exc: SansqritError) -> None:
        with closing(self.workspace._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            who._log(db, "job refused", function[:100], code=exc.code, kind=type(exc).__name__)

    def count(self, who: Session) -> None:
        """One call of a person against the limit per minute. The network part does this for every call."""
        now, name = time.monotonic(), (who.tenant, who.actor)
        with self._rate_lock:
            if len(self._rate) > 10_000:
                self._rate = {k: v for k, v in self._rate.items() if now - v[1] < 60}
            left, last = self._rate.get(name, (float(self.limits.per_minute), now))
            left = min(self.limits.per_minute, left + (now - last) * self.limits.per_minute / 60)
            if left < 1:
                self._rate[name] = (left, now)
                raise TooManyRequests(f"at most {self.limits.per_minute} calls per minute", details={"retry_after": max(1, round((1 - left) * 60 / self.limits.per_minute + 0.5))})
            self._rate[name] = (left - 1, now)

    # -------------------------------------------------------------- functions
    def versions(self) -> tuple[str, ...] | None:
        """``name@version`` of every offered function as it is released here, or None if nothing is pinned."""
        return None if self.releases is None else tuple(self._exact(n) for n in offered())

    def _exact(self, function: str) -> str:
        chosen = self.releases.active(function) if self.releases is not None else None
        return f"{function}@{chosen['version'] if chosen else REGISTRY.describe(function)['version']}"

    def functions(self, who: Session) -> dict[str, Any]:
        self._may(who)
        out = []
        for n in offered():
            m = REGISTRY.describe(self._exact(n))
            out.append({"name": n, "version": m["version"], "title": m["title"], "description": m["description"], "maturity": m["maturity"], "inputs": inputs_schema(m)})
        return {"functions": out}

    def _prepare(self, who: Session, function: str, body: Any) -> dict[str, Any]:
        """Everything that can be said about a request without storing or running it."""
        if function not in offered():
            raise UnknownFunctionError(f"no function {function[:100]!r}")
        if not isinstance(body, dict) or "inputs" not in body or set(body) - {"inputs", "options"}:
            raise ValidationError("a request has inputs and may have options", code="SQ-207", details={"at": "body"})
        options = body.get("options", {})
        check(options, OPTIONS, "options")
        exact = self._exact(function)
        check_inputs(exact, body["inputs"])  # wrong and oversized inputs are refused here, before they go anywhere
        project, region = options.get("project", "default"), options.get("region")
        scopes = self._query("SELECT scopes FROM scopes WHERE tenant=? AND actor=?", who.tenant, who.actor)
        if not all(allows(json.loads(s["scopes"]), function, project) for s in scopes):
            raise denied(f"your rights do not cover {function} in the project {project}")
        where = self.residency.place(who.tenant, region) if self.residency is not None else "local"
        if self.residency is None and region not in (None, "local"):
            raise ValidationError(f"this service has no region {region!r}", code="SQ-207", details={"at": "options.region"})
        run = {k: options[k] for k in ("mode", "solver", "seed", "compare_quantum") if k in options}
        seconds = min(float(options.get("time_limit", self.limits.seconds)), self.limits.seconds)
        if REGISTRY.takes_time_limit(exact, run):  # so that a solver can stop in time with the best answer it has
            run["time_limit"] = seconds
        plan = self._planner.plan((who.tenant, who.actor), exact, body["inputs"], run)
        r = plan["resources"]
        for name, used, most in (("qubits", r["qubits"], self.limits.qubits), ("bytes of memory", r["memory_bytes"], self.limits.memory_bytes), ("variables", r["variables"], self.limits.variables)):
            if used > most:
                raise ResourceLimitExceeded(f"the job needs {used} {name}; this service allows {most}", details={"needed": used, "allowed": most})
        if plan["cost"]["amount"]:
            raise BudgetExceededError("this service does not start jobs that cost money elsewhere")
        price = self.usage.tariff.price({"job": 1, "second": seconds})
        if "max_price" in options and money(price) > options["max_price"]:
            raise BudgetExceededError(f"the job may cost {money(price):.6g}, which is above the given limit of {options['max_price']:.6g}", details={"price": money(price)})
        version = exact.split("@")[1]
        return {"function": function, "version": version, "plan": plan, "run": run, "seconds": seconds, "price": price, "project": project, "region": where}

    def _quote(self, price: int, tariff: str, seconds: float | None = None) -> dict[str, Any]:
        return {"price": money(price), "currency": self.usage.tariff.currency, "basis": "highest price" + (f", for {seconds:g} seconds" if seconds else ""), "tariff": tariff}

    def plan(self, who: Session, function: str, body: Any) -> dict[str, Any]:
        """Solver, size and highest price of a request, without running it."""
        self._may(who, "planner")
        p = self._prepare(who, function, body)
        d = p["plan"]
        return {"function": function, "version": p["version"], "mode": d["mode"], "solver": d["solver"], "resources": d["resources"], "reasons": d["reasons"], "warnings": d["warnings"], "quote": self._quote(p["price"], self.usage.tariff.name, p["seconds"])}

    # -------------------------------------------------------------- jobs
    def submit(self, who: Session, function: str, body: Any, *, key: str | None = None, trace: str | None = None) -> dict[str, Any]:
        """Store a job and return at once. The same ``key`` with the same request gives the same job and costs nothing more."""
        self._may(who, "planner")
        if key is not None and (not isinstance(key, str) or not re.fullmatch(r"[!-~]{1,200}", key)):
            raise ValidationError("a key has 1 to 200 visible characters", code="SQ-207", details={"at": "Idempotency-Key"})
        start, taken = time.time(), JobStateError(f"the key {key!r} was already used for another request", remediation="Use a new key for a new request.")
        try:
            call = "c_" + (hashlib.sha256(json.dumps([who.tenant, who.actor, key]).encode()).hexdigest()[:40] if key else secrets.token_hex(20))
            asked = [function, body.get("inputs"), body.get("options") or {}] if isinstance(body, dict) else body
            digest = hashlib.sha256(json.dumps(asked, sort_keys=True).encode()).hexdigest()
            old = self._query("SELECT * FROM calls WHERE call=?", call) if key else []
            if old:  # looked up first: the job exists, whatever prices, versions and limits are today
                if old[0]["digest"] != digest:
                    raise taken
                self._accepted(old[0])
                return self.job(who, old[0]["id"])
            p = self._prepare(who, function, body)
            if self._query("SELECT COUNT(*) AS n FROM calls c JOIN queue q ON q.id=c.id WHERE c.tenant=? AND q.state IN ('waiting','leased')", who.tenant)[0]["n"] >= self.limits.waiting:
                raise TooManyRequests(f"{self.limits.waiting} jobs of your organisation are not finished yet", details={"retry_after": 5})
            hold = lambda: self.usage.reserve(who.tenant, call, money(p["price"]), project=p["project"], function=function, actor=who.actor)  # noqa: E731
            try:
                hold()
            except ValidationError:  # another amount is held under this key
                if self._query("SELECT 1 AS x FROM queue WHERE key=?", call):
                    raise taken from None
                if (who.tenant, call) not in self.usage.open_jobs(older_than=30):
                    raise TooManyRequests("another request with this key is being stored", details={"retry_after": 5}) from None
                self.usage.release(who.tenant, call, reason="never stored")  # left by a crash, under other prices or limits
                hold()
        except SansqritError as exc:
            self._refused(who, function, exc)
            raise
        try:
            id = self.queue.submit(_CALL, {"function": f"{function}@{p['version']}", "inputs": body["inputs"], "options": {"mode": "auto", **p["run"]}, "memory": self.limits.memory_bytes}, key=call, timeout=p["seconds"] + _START_SECONDS, max_attempts=3, tenant=who.tenant)
        except BaseException as exc:
            # with a key, another request may be using the same held amount at this moment; what nobody uses is freed by _free_unused
            if key is None:
                self.usage.release(who.tenant, call, reason="not stored")
            elif isinstance(exc, ValidationError):
                self._refused(who, function, taken)
                raise taken from None
            raise
        try:
            hold()  # changes nothing, except if the amount was freed between the two steps
        except SansqritError:
            self.queue.cancel(id)
            raise
        m = _TRACE.fullmatch(trace or "")
        with self.queue.state._write():
            self.queue.state._conn.execute("INSERT OR IGNORE INTO calls VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL)", (call, id, who.tenant, who.actor, function, p["version"], p["project"], p["region"], digest, p["price"], self.usage.tariff.name, json.dumps(self.usage.tariff.prices), start,
                                                                                                                                 m[1] if m and set(m[1]) != {"0"} else secrets.token_hex(16), m[2] if m else None))
        self._accepted(self._query("SELECT * FROM calls WHERE id=?", id)[0])
        return self.job(who, id)

    def _own(self, who: Session, id: str, roles: tuple[str, ...] = ("admin", "auditor")) -> dict[str, Any]:
        """The record of a job, for its owner and for the given roles of the same tenant."""
        rows = self._query("SELECT * FROM calls WHERE id=? AND tenant=?", str(id), who.tenant)
        if not rows:
            raise KeyError(id)
        if rows[0]["actor"] != who.actor:
            try:
                self._may(who, *roles)
            except SansqritError:
                raise KeyError(id) from None  # do not tell that somebody else has such a job
        return rows[0]

    def _view(self, c: Mapping[str, Any]) -> dict[str, Any]:
        q = self.queue._row(c["id"])
        if q["state"] in ("done", "dead", "cancelled") and c["ended"] is None:
            self._finish(c["id"])
        book = self.usage.job(c["tenant"], c["call"])
        error = json.loads(q["error_json"]) if q["error_json"] and q["state"] == "dead" else None
        if error and error["code"] == WorkerLostError.code:  # it ends with the last output of the process, which is for the operator
            error = {**error, "message": "the process of the job ended before it had a result", "details": {}}
        elif error and not isinstance(getattr(errors, error["type"], None), type) and re.search(r"[\\/]", error["message"]):
            error = {**error, "message": "the function failed"}  # messages of other packages can name files of this computer
        return {"id": c["id"], "function": c["function"], "version": c["version"], "state": _STATES[q["state"]], "attempts": q["attempts"], "created": c["created"], "project": c["project"], "region": c["region"],
                "quote": self._quote(c["quote"], c["tariff"]), "charged": book["charged"] if book["state"] != "open" else None, "error": error}

    def job(self, who: Session, id: str) -> dict[str, Any]:
        self._may(who)
        return self._view(self._own(who, id))

    def jobs(self, who: Session, *, after: str | None = None, limit: int = 50) -> dict[str, Any]:
        """Own jobs, newest first; administrators and auditors see those of the whole tenant."""
        if type(limit) is not int or not 1 <= limit <= 200:
            raise ValidationError("limit must be 1 to 200", code="SQ-207", details={"at": "limit"})
        self._may(who)
        try:
            self._may(who, "admin", "auditor")
            mine, args = "", [who.tenant]
        except SansqritError:
            mine, args = " AND actor=?", [who.tenant, who.actor]
        if after is not None:
            mark = self._query(f"SELECT rowid AS n FROM calls WHERE tenant=?{mine} AND id=?", *args, after)
            if not mark:
                raise ValidationError("after must be one of your jobs", code="SQ-207", details={"at": "after"})
            mine, args = mine + " AND rowid<?", [*args, mark[0]["n"]]
        rows = self._query(f"SELECT * FROM calls WHERE tenant=?{mine} ORDER BY rowid DESC LIMIT ?", *args, limit + 1)
        return {"jobs": [self._view(r) for r in rows[:limit]], "next": rows[limit - 1]["id"] if len(rows) > limit else None}

    def result(self, who: Session, id: str) -> dict[str, Any]:
        self._may(who)
        c = self._own(who, id)
        j = self._view(c)
        if j["state"] != "done":
            raise JobStateError(f"job {c['id']} is {j['state']}", details={"error": j["error"]})
        r = self.queue.result(c["id"]).to_dict()
        return {"job": id, "function": c["function"], "version": c["version"], "status": r["status"], "solution": r["solution"], "objective": r["objective"], "feasible": r["feasible"], "passport": r["passport"] or {}}

    def cancel(self, who: Session, id: str) -> dict[str, Any]:
        """Stop a job of your own; administrators can stop every job of the tenant. The seconds used until then are charged."""
        self._may(who)
        c = self._own(who, id, ("admin",))
        self.queue.cancel(c["id"])
        self._may(who, event="cancel requested", subject=id)
        return self._view(c)

    def wait(self, who: Session, id: str, seconds: float) -> dict[str, Any]:
        """The job as soon as it has ended, or as it is after the given time."""
        end, pause = time.monotonic() + seconds, 0.02
        while True:
            j = self.job(who, id)
            if j["state"] in ("done", "failed", "cancelled") or time.monotonic() >= end:
                return j
            time.sleep(min(pause, max(0.0, end - time.monotonic())))
            pause = min(0.25, pause * 1.2)

    def _finish(self, id: str) -> None:
        """Charge or free the held amount and write audit entry, trace and log line. Safe to repeat and to run twice at once."""
        c, s = self._query("SELECT * FROM calls WHERE id=?", id), self.queue.status(id)
        if not c:  # the job ended before submit() wrote its record; the next look at the job comes here again
            return
        c = c[0]
        times = [(e["event"], e["at"], json.loads(e["detail"]) if e["detail"].startswith("{") else {}) for e in s["events"]]
        started = [t for e, t, _ in times if e == "started"]
        ended, last = times[-1][1], max((k for k, x in enumerate(times) if x[0] == "started"), default=None)
        # seconds of the attempt that was running at the end: nothing after a failed attempt, and nothing for a lost worker
        running = last is not None and all(e != "retry" for e, _, _ in times[last:]) and times[-1][2].get("code") != WorkerLostError.code
        used = max(0.0, ended - started[-1]) if running else 0.0
        book = self.usage.job(c["tenant"], c["call"])
        if book["state"] != "open":  # ended before, for example by another process or before a restore; the first account counts
            pass
        elif s["state"] == "done" or s["state"] == "cancelled" and used:  # work that was done for a cancelled job is charged by the second
            price = Tariff(c["tariff"], json.loads(c["prices"])).price({"job": int(s["state"] == "done"), "second": used})
            book = self.usage.settle(c["tenant"], c["call"], charge=money(min(price, c["quote"])))
        else:
            book = self.usage.release(c["tenant"], c["call"], reason=s["state"])
        artifacts = [a["id"] for a in self.queue.state.artifacts_for(s["job_id"])] if s["job_id"] else []
        about = {"job": id, "tenant": c["tenant"], "project": c["project"], "function": c["function"], "version": c["version"], "state": _STATES[s["state"]], "attempts": s["attempts"], "charged": book["charged"], "currency": book["currency"], "artifacts": artifacts}
        if c["ended"] is not None:
            return
        # the audit entries come first: if this fails in between, the job still counts as open and is looked at again
        self._accepted(c)
        self._record(c["tenant"], "service", "job ended", id, state=_STATES[s["state"]], charged=book["charged"], artifacts=artifacts, trace=c["trace"],
                     **({"result_digest": self.workspace._mac("result", c["tenant"], _content(self.queue.result(id)))} if s["state"] == "done" else {}))
        with self.queue.state._write():
            db = self.queue.state._conn
            if not db.execute("UPDATE calls SET ended=?, outcome=? WHERE id=? AND ended IS NULL", (ended, s["state"], id)).rowcount:
                return
            root = secrets.token_hex(8)
            spans = [(c["trace"], root, c["parent"], f"job {c['function']}", c["created"], ended, s["state"] == "done", about)]
            for k, t in enumerate(started):
                stop = next((x for e, x, _ in times if x >= t and e in ("retry", "done", "dead", "cancelled")), ended)
                spans.append((c["trace"], secrets.token_hex(8), root, f"attempt {k + 1}", t, stop, s["state"] == "done" and k == len(started) - 1, {"job": id, "charged": book["charged"] if k == len(started) - 1 else 0.0, "artifacts": artifacts if k == len(started) - 1 else []}))
            db.executemany("INSERT INTO spans(trace, span, parent, name, start, end, ok, about, tenant) VALUES(?,?,?,?,?,?,?,?,?)", [(*x[:6], int(x[6]), json.dumps(x[7]), c["tenant"]) for x in spans])
        log.info("%s", json.dumps({"event": "job ended", "trace": c["trace"], "seconds": round(ended - c["created"], 3), **about}, sort_keys=True))

    def replay(self, who: Session, id: str) -> dict[str, Any]:
        """Run a finished job again with its recorded version and compare request and result with the audit record. For auditors and administrators.

        It runs in the calling process and is not offered over the network. Functions that stop after a time limit can end differently.
        """
        self._may(who, "auditor", "admin")
        c, stored = self._own(who, id), self.queue._row(id)
        with closing(self.workspace._db()) as db:
            found = {e: json.loads(d) for e, d in db.execute("SELECT event, details FROM audit WHERE tenant=? AND subject=? AND event IN ('job accepted', 'job ended') ORDER BY seq DESC", (who.tenant, id))}
        if len(found) < 2 or "result_digest" not in found["job ended"]:
            raise JobStateError("the audit record has no finished run of this job")
        same_request = hmac.compare_digest(self.workspace._mac("inputs", who.tenant, stored["request_json"]), found["job accepted"]["request_digest"]) and found["job accepted"]["version"] == c["version"]
        asked = json.loads(stored["request_json"])["inputs"]
        result = REGISTRY.run(asked["function"], decode_inputs(asked["function"], asked["inputs"]), **asked["options"])
        out = {"id": id, "version": c["version"], "same_request": same_request, "same_result": hmac.compare_digest(self.workspace._mac("result", who.tenant, _content(result)), found["job ended"]["result_digest"])}
        self._may(who, event="job replayed", subject=id, same_request=same_request, same_result=out["same_result"])
        return out

    # -------------------------------------------------------------- numbers
    def usage_report(self, who: Session) -> dict[str, Any]:
        """Budget and cost of the current month of the own tenant, without names of people."""
        self._may(who, "planner", "admin", "auditor")
        r = self.usage.report(who.tenant)
        return {k: r[k] for k in ("period", "currency", "budget", "charged", "reserved", "rows")}

    def health(self) -> dict[str, Any]:
        """Whether the service can take and run jobs. Holds no data of tenants, because everybody may ask."""
        from . import __version__
        now, known = time.monotonic(), self._health
        if known is not None and now - known[0] < 1.0:  # it writes to the file, and anybody can ask
            return known[1]
        checks: dict[str, Any] = {}
        try:
            with self.queue.state._write():
                self.queue.state._conn.execute("DELETE FROM spans WHERE seq < 0")
            checks["storage"] = True
        except Exception:
            checks["storage"] = False
        checks["workers"] = all(t.is_alive() for t in self._threads) and not self._stop.is_set()
        out = {"status": "ready" if all(checks.values()) else "not ready", "contract": CONTRACT_VERSION, "version": __version__, "checks": checks}
        self._health = (now, out)
        return out

    def spans(self, *, trace: str | None = None, after: int = 0) -> list[dict[str, Any]]:
        """Finished spans with cost and artifacts, for the operator. ``operations_a39.otlp`` turns them into OpenTelemetry."""
        return [{**r, "ok": bool(r["ok"]), "about": json.loads(r["about"])} for r in self._query("SELECT * FROM spans WHERE seq>? AND (? IS NULL OR trace=?) ORDER BY seq", after, trace, trace)]


__all__ = ["Gateway", "Limits", "TooManyRequests", "offered", "register", "register_job"]
