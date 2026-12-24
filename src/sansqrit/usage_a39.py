"""What jobs cost, for whom, and whether they may start.

    book = UsageBook("usage.db", tariff=Tariff("2026-01", {"second": "0.002", "job": "0.01"}))
    book.set_budget("acme", "50")                                  # per month
    book.reserve("acme", "job-1", "0.60", project="depot", function="logistics.vehicle_routing", actor="ana")
    book.settle("acme", "job-1", {"job": 1, "second": 12.5})       # the real amount; the rest of the reservation is free again
    book.refund("acme", "job-1", "0.01", reason="late result")
    book.report("acme")
    book.reconcile("provider-x", receipts)                         # which receipts match, differ, are missing or unknown

A reservation is made before the work starts and counts against the budget at once, so parallel jobs cannot pass the budget
together. Amounts are kept as whole millionths of the currency. Entries are only added, never changed; the balance is their sum.

The tariff is what the operator of the service charges. It is not the price list of any provider.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from dataclasses import dataclass, field
from decimal import ROUND_CEILING, ROUND_HALF_EVEN, Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Iterable, Mapping

from .errors import BudgetExceededError, JobStateError, ValidationError
from .governance_a25 import _name

MICRO = 1_000_000
_SCHEMA = """
CREATE TABLE IF NOT EXISTS budgets(tenant TEXT, project TEXT, micros INTEGER NOT NULL, PRIMARY KEY(tenant, project));
CREATE TABLE IF NOT EXISTS jobs(tenant TEXT, job TEXT, project TEXT NOT NULL, function TEXT NOT NULL, actor TEXT NOT NULL, period TEXT NOT NULL, state TEXT NOT NULL, tariff TEXT NOT NULL, provider TEXT, provider_job TEXT, amounts TEXT, PRIMARY KEY(tenant, job));
CREATE UNIQUE INDEX IF NOT EXISTS provider_jobs ON jobs(provider, provider_job) WHERE provider_job IS NOT NULL;
CREATE TABLE IF NOT EXISTS entries(seq INTEGER PRIMARY KEY AUTOINCREMENT, tenant TEXT NOT NULL, job TEXT NOT NULL, period TEXT NOT NULL, at REAL NOT NULL, kind TEXT NOT NULL, reserved INTEGER NOT NULL, charged INTEGER NOT NULL, note TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS entries_period ON entries(tenant, period);
"""


def micros(amount: Any, *, up: bool = False) -> int:
    """An amount of money as whole millionths. Texts and Decimals are exact; ``up`` rounds away from zero cost."""
    if isinstance(amount, bool) or not isinstance(amount, (str, int, float, Decimal)):
        raise ValidationError("an amount is a number or a text such as '0.25'")
    try:
        d = Decimal(repr(amount) if isinstance(amount, float) else amount) * MICRO
    except InvalidOperation:
        raise ValidationError(f"{amount!r} is not an amount") from None
    if not d.is_finite() or not 0 <= d <= 10 ** 15:
        raise ValidationError("an amount must be between 0 and a billion")
    return int(d.to_integral_value(ROUND_CEILING if up else ROUND_HALF_EVEN))


def money(m: int) -> float:
    return m / MICRO


@dataclass(frozen=True)
class Tariff:
    """Prices of the units that jobs use. The name goes into every record, so an old bill can be explained."""

    name: str
    prices: Mapping[str, Any] = field(default_factory=dict)
    currency: str = "USD"

    def __post_init__(self):
        _name(self.name, "a tariff name")
        object.__setattr__(self, "prices", {_name(k, "a unit"): str(v) for k, v in self.prices.items()})
        for v in self.prices.values():
            micros(v)

    def price(self, amounts: Mapping[str, float]) -> int:
        """Millionths for the used units, rounded up once at the end."""
        unknown = set(amounts) - set(self.prices)
        if unknown:
            raise ValidationError(f"the tariff {self.name} has no price for {sorted(unknown)}")
        total = Decimal(0)
        for unit, n in amounts.items():
            if isinstance(n, bool) or not isinstance(n, (int, float, Decimal)) or not 0 <= n < 1e15:
                raise ValidationError(f"the amount of {unit} must be a number of at least 0")
            total += Decimal(self.prices[unit]) * Decimal(repr(n) if isinstance(n, float) else n)
        return micros(total, up=True)


def period(at: float | None = None) -> str:
    return time.strftime("%Y-%m", time.gmtime(at))


class UsageBook:
    """Budgets, reservations, charges and refunds of all tenants in one SQLite file."""

    def __init__(self, path, *, tariff: Tariff | None = None):
        self.path, self.tariff = str(path), tariff or Tariff("free", {"job": "0", "second": "0"})
        with closing(self._db()) as db, db:
            db.executescript(_SCHEMA)

    def _db(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    # -------------------------------------------------------------- budgets
    def set_budget(self, tenant: str, amount: Any | None, *, project: str | None = None) -> None:
        """Limit per calendar month (UTC), for the tenant or for one of its projects. ``None`` removes it."""
        tenant, project = _name(tenant, "a tenant"), _name(project, "a project") if project else ""
        with closing(self._db()) as db, db:
            if amount is None:
                db.execute("DELETE FROM budgets WHERE tenant=? AND project=?", (tenant, project))
            else:
                db.execute("INSERT OR REPLACE INTO budgets VALUES(?,?,?)", (tenant, project, micros(amount)))

    def _held(self, db, tenant: str, month: str, project: str | None = None) -> tuple[int, int]:
        more, args = (" AND j.project=?", (project,)) if project is not None else ("", ())
        r = db.execute(f"SELECT COALESCE(SUM(e.reserved),0) AS r, COALESCE(SUM(e.charged),0) AS c FROM entries e JOIN jobs j ON j.tenant=e.tenant AND j.job=e.job WHERE e.tenant=? AND e.period=?{more}", (tenant, month, *args)).fetchone()
        return r["r"], r["c"]

    def _write(self, db, row, kind: str, reserved: int, charged: int, note: str = "") -> None:
        db.execute("INSERT INTO entries(tenant, job, period, at, kind, reserved, charged, note) VALUES(?,?,?,?,?,?,?,?)", (row["tenant"], row["job"], row["period"], time.time(), kind, reserved, charged, note[:500]))

    # -------------------------------------------------------------- jobs
    def reserve(self, tenant: str, job: str, amount: Any, *, project: str = "default", function: str = "", actor: str = "") -> dict[str, Any]:
        """Hold an amount for a job. Refused if it does not fit into the budgets; repeating the same call changes nothing."""
        tenant, project, want = _name(tenant, "a tenant"), _name(project, "a project"), micros(amount, up=True)
        if not isinstance(job, str) or not 1 <= len(job) <= 200:
            raise ValidationError("a job id has 1 to 200 characters")
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT * FROM jobs WHERE tenant=? AND job=?", (tenant, job)).fetchone()
            if old and old["state"] != "released":
                last = db.execute("SELECT reserved FROM entries WHERE tenant=? AND job=? AND kind='reserved' ORDER BY seq DESC LIMIT 1", (tenant, job)).fetchone()
                if (old["project"], old["function"], last["reserved"]) != (project, function, want):
                    raise ValidationError(f"job {job!r} already has another reservation")
                return self._job(db, tenant, job)
            month = period()
            for p, what in (("", "the budget of the month"), (project, f"the budget of the project {project}")):
                limit = db.execute("SELECT micros FROM budgets WHERE tenant=? AND project=?", (tenant, p)).fetchone()
                held = sum(self._held(db, tenant, month, p or None))
                if limit and held + want > limit["micros"]:
                    raise BudgetExceededError(f"{what} has {money(max(0, limit['micros'] - held)):.6g} {self.tariff.currency} left and the job may cost {money(want):.6g}", details={"left": money(max(0, limit["micros"] - held)), "needed": money(want)},
                                                remediation="Ask for a larger budget, or wait for running jobs to end: what they do not use becomes free again.")
            # a job whose reservation was freed, for example because the queue was full, may try again
            db.execute("INSERT OR REPLACE INTO jobs VALUES(?,?,?,?,?,?,'open',?,NULL,NULL,NULL)", (tenant, job, project, function, actor, month, self.tariff.name))
            row = db.execute("SELECT * FROM jobs WHERE tenant=? AND job=?", (tenant, job)).fetchone()
            self._write(db, row, "reserved", want, 0)
            return self._job(db, tenant, job)

    def _row(self, db, tenant: str, job: str):
        row = db.execute("SELECT * FROM jobs WHERE tenant=? AND job=?", (tenant, job)).fetchone()
        if row is None:
            raise ValidationError(f"no reservation for job {job!r}")
        return row

    def _job(self, db, tenant: str, job: str) -> dict[str, Any]:
        row = self._row(db, tenant, job)
        s = db.execute("SELECT SUM(reserved) AS r, SUM(charged) AS c FROM entries WHERE tenant=? AND job=?", (tenant, job)).fetchone()
        return {"job": job, "state": row["state"], "project": row["project"], "function": row["function"], "period": row["period"], "tariff": row["tariff"], "amounts": json.loads(row["amounts"]) if row["amounts"] else None, "reserved": money(s["r"]), "charged": money(s["c"]), "currency": self.tariff.currency}

    def known(self, tenant: str, job: str) -> bool:
        with closing(self._db()) as db:
            return db.execute("SELECT 1 FROM jobs WHERE tenant=? AND job=?", (tenant, job)).fetchone() is not None

    def job(self, tenant: str, job: str) -> dict[str, Any]:
        with closing(self._db()) as db:
            return self._job(db, tenant, job)

    def sent(self, tenant: str, job: str, provider: str, provider_job: str) -> None:
        """Note the id under which a provider runs the job; receipts are matched by it."""
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, tenant, job)
            if row["provider_job"] and (row["provider"], row["provider_job"]) != (provider, provider_job):
                raise ValidationError("the job already has another provider id")
            try:
                db.execute("UPDATE jobs SET provider=?, provider_job=? WHERE tenant=? AND job=?", (_name(provider, "a provider"), str(provider_job), tenant, job))
            except sqlite3.IntegrityError:
                raise ValidationError(f"{provider_job!r} belongs to another job") from None

    def settle(self, tenant: str, job: str, amounts: Mapping[str, float] | None = None, *, charge: Any | None = None) -> dict[str, Any]:
        """End a job with what it used, or with a given charge. The same call again changes nothing.

        A charge above the reservation is recorded as it is, because the work was done; the report marks such jobs.
        """
        if (amounts is None) == (charge is None):
            raise ValidationError("give the used amounts or a charge")
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, tenant, job)
            if amounts is not None and row["tariff"] != self.tariff.name:
                raise ValidationError(f"the job was started under the tariff {row['tariff']}, not {self.tariff.name}")
            cost = micros(charge) if amounts is None else self.tariff.price(amounts)
            if row["state"] == "settled":
                before = db.execute("SELECT charged FROM entries WHERE tenant=? AND job=? AND kind='charged'", (tenant, job)).fetchone()
                if before["charged"] != cost:
                    raise JobStateError(f"job {job!r} is already settled with another amount")
                return self._job(db, tenant, job)
            if row["state"] != "open":
                raise JobStateError(f"job {job!r} is {row['state']}")
            held = db.execute("SELECT SUM(reserved) AS r FROM entries WHERE tenant=? AND job=?", (tenant, job)).fetchone()["r"]
            self._write(db, row, "charged", -held, cost, "above the reservation" if cost > held else "")
            db.execute("UPDATE jobs SET state='settled', amounts=? WHERE tenant=? AND job=?", (json.dumps(dict(amounts)) if amounts is not None else None, tenant, job))
            return self._job(db, tenant, job)

    def release(self, tenant: str, job: str, *, reason: str = "not run") -> dict[str, Any]:
        """Free the reservation of a job that was not run. Repeating it changes nothing."""
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = self._row(db, tenant, job)
            if row["state"] == "settled":
                raise JobStateError("the job was charged; use refund")
            if row["state"] == "open":
                held = db.execute("SELECT SUM(reserved) AS r FROM entries WHERE tenant=? AND job=?", (tenant, job)).fetchone()["r"]
                self._write(db, row, "released", -held, 0, reason)
                db.execute("UPDATE jobs SET state='released' WHERE tenant=? AND job=?", (tenant, job))
            return self._job(db, tenant, job)

    def refund(self, tenant: str, job: str, amount: Any, *, reason: str, key: str = "") -> dict[str, Any]:
        """Give back part of a charge, at most all of it. With a ``key`` the same refund is not given twice."""
        back = micros(amount)
        if not back or not isinstance(reason, str) or not reason.strip():
            raise ValidationError("a refund needs an amount above 0 and a reason")
        with closing(self._db()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row, note = self._row(db, tenant, job), json.dumps({"reason": reason[:300], "key": key})
            if key:
                for e in db.execute("SELECT charged, note FROM entries WHERE tenant=? AND job=? AND kind='refund'", (tenant, job)):
                    if json.loads(e["note"])["key"] == key:
                        if e["charged"] != -back:
                            raise ValidationError(f"the key {key!r} was used for another amount")
                        return self._job(db, tenant, job)
            charged = db.execute("SELECT SUM(charged) AS c FROM entries WHERE tenant=? AND job=?", (tenant, job)).fetchone()["c"]
            if back > charged:
                raise ValidationError(f"only {money(charged):.6g} {self.tariff.currency} of this job can be given back")
            self._write(db, row, "refund", 0, -back, note)
            return self._job(db, tenant, job)

    # -------------------------------------------------------------- reports
    def report(self, tenant: str, month: str | None = None, *, by: Iterable[str] = ("project", "function")) -> dict[str, Any]:
        """Charged and reserved amounts of one tenant in one month, split by project, function or actor."""
        by, month = tuple(by), month or period()
        if not by or not set(by) <= {"project", "function", "actor", "provider"}:
            raise ValidationError("split by project, function, actor or provider")
        cols = ", ".join(f"j.{c}" for c in by)
        with closing(self._db()) as db:
            db.execute("BEGIN")
            rows = [dict(r) for r in db.execute(f"SELECT {cols}, COUNT(DISTINCT e.job) AS jobs, SUM(e.reserved) AS reserved, SUM(e.charged) AS charged FROM entries e JOIN jobs j ON j.tenant=e.tenant AND j.job=e.job WHERE e.tenant=? AND e.period=? GROUP BY {cols} ORDER BY {cols}", (tenant, month))]
            reserved, charged = self._held(db, tenant, month)
            limits = {r["project"]: money(r["micros"]) for r in db.execute("SELECT project, micros FROM budgets WHERE tenant=?", (tenant,))}
            above = [r["job"] for r in db.execute("SELECT job FROM entries WHERE tenant=? AND period=? AND note='above the reservation' ORDER BY seq", (tenant, month))]
        assert sum(r["charged"] for r in rows) == charged  # every millionth belongs to one line
        return {"tenant": tenant, "period": month, "currency": self.tariff.currency, "budget": limits.pop("", None), "project_budgets": limits, "charged": money(charged), "reserved": money(reserved),
                "rows": [{**r, "reserved": money(r["reserved"]), "charged": money(r["charged"])} for r in rows], "above_reservation": above}

    def entries(self, tenant: str, job: str | None = None) -> list[dict[str, Any]]:
        with closing(self._db()) as db:
            return [{**dict(r), "reserved": money(r["reserved"]), "charged": money(r["charged"])} for r in db.execute("SELECT seq, job, period, at, kind, reserved, charged, note FROM entries WHERE tenant=? AND (? IS NULL OR job=?) ORDER BY seq", (tenant, job, job))]

    def open_jobs(self, *, older_than: float = 0.0) -> list[tuple[str, str]]:
        """Reservations without an end, for the clean-up after a crash."""
        with closing(self._db()) as db:
            return [(r["tenant"], r["job"]) for r in db.execute("SELECT j.tenant, j.job FROM jobs j JOIN entries e ON e.tenant=j.tenant AND e.job=j.job AND e.kind='reserved' WHERE j.state='open' GROUP BY j.tenant, j.job HAVING MAX(e.at)<=? ORDER BY MAX(e.seq)", (time.time() - older_than,))]

    def reconcile(self, provider: str, receipts: Iterable[Mapping[str, Any]], *, month: str | None = None, tolerance: Any = "0") -> dict[str, Any]:
        """Compare the charges with receipts ``{"id": provider job, "amount": ..., "currency": ...}`` of a provider for one month. Nothing is changed.

        Receipts with the same id are added up, as providers send corrections as further lines. The amounts are compared with
        the charges before refunds to customers, which are a decision of this service.
        """
        month, slack, paid, lines = month or period(), micros(tolerance), {}, 0
        for r in receipts:
            if not {"id", "amount", "currency"} <= set(r):
                raise ValidationError("a receipt has id, amount and currency")
            if r["currency"] != self.tariff.currency:
                raise ValidationError(f"the receipt {r['id']!r} is in {r['currency']}, the book in {self.tariff.currency}")
            a = r["amount"]
            negative = str(a).strip().startswith("-")
            paid[str(r["id"])] = paid.get(str(r["id"]), 0) + (-micros(str(a).strip()[1:]) if negative else micros(a))
            lines += 1
        with closing(self._db()) as db:
            rows = db.execute("SELECT j.tenant, j.job, j.provider_job, j.state, SUM(CASE WHEN e.kind='charged' THEN e.charged ELSE 0 END) AS charged FROM jobs j JOIN entries e ON e.tenant=j.tenant AND e.job=j.job WHERE j.provider=? AND j.period=? GROUP BY j.tenant, j.job ORDER BY j.tenant, j.job", (provider, month)).fetchall()
            known = {r["provider_job"] for r in db.execute("SELECT provider_job FROM jobs WHERE provider=?", (provider,))}
        matched, differ, missing, free = [], [], [], []
        for r in rows:
            p = paid.get(r["provider_job"])
            item = {"tenant": r["tenant"], "job": r["job"], "provider_job": r["provider_job"], "state": r["state"], "charged": money(r["charged"]), "receipt": None if p is None else money(p)}
            if p is None and not r["charged"] and r["state"] != "open":
                free.append(item)  # sent, but failed or cancelled: neither side asks for money
            else:
                (missing if p is None else matched if abs(p - r["charged"]) <= slack else differ).append(item)
        ours = {r["provider_job"] for r in rows}
        return {"provider": provider, "period": month, "receipt_lines": lines, "matched": matched, "different": differ, "without_receipt": missing, "free": free,
                "other_period": sorted(k for k in paid if k in known and k not in ours), "unknown_receipts": [{"id": k, "amount": money(v)} for k, v in sorted(paid.items()) if k not in known],
                "charged": money(sum(r["charged"] for r in rows)), "received": money(sum(paid.values())), "agrees": not differ and not missing and set(paid) <= ours}


def read_receipts(path, *, id: str = "id", amount: str = "amount", currency: str = "currency") -> list[dict[str, str]]:
    """Receipts from a CSV file with a header. The three names say which columns to use."""
    import csv
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {id, amount, currency} <= set(reader.fieldnames or ()):
            raise ValidationError(f"the file has the columns {reader.fieldnames}")
        return [{"id": r[id], "amount": r[amount], "currency": r[currency]} for r in reader]


__all__ = ["Tariff", "UsageBook", "micros", "money", "period", "read_receipts"]
