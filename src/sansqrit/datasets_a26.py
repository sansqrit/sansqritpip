"""Data sets with licence, version, splits and digest; time series and weighted scenarios; choosing an encoding; job limits; a private funnel.

    reg = DatasetRegistry("datasets")
    reg.add("demand", "1", rows, license="CC-BY-4.0", source="https://...", splits={"train": 0.7, "test": 0.3})
    reg.load("demand", "1", split="test")          # the digest is checked at every load
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .errors import BudgetExceededError, ResourceLimitExceeded, SecurityError, ValidationError


def _json(x: Any) -> str:
    try:
        return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        raise ValidationError("rows must be JSON data with finite numbers") from None


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------ data sets
def _demand(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Daily demand with a weekly pattern and a trend."""
    return [{"day": k, "weekday": k % 7, "demand": max(0, round(100 + 0.1 * k + 20 * math.sin(2 * math.pi * k / 7) + rng.gauss(0, 8)))} for k in range(n)]


def _customers(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Customers in clusters with a demand, for routing."""
    centres = [(rng.uniform(0, 100), rng.uniform(0, 100)) for _ in range(4)]
    out = []
    for k in range(n):
        x, y = centres[rng.randrange(4)]
        out.append({"customer": k, "x": round(rng.gauss(x, 8), 3), "y": round(rng.gauss(y, 8), 3), "demand": rng.randint(1, 9)})
    return out


def _parity(rng: random.Random, n: int) -> list[dict[str, Any]]:
    """Bits whose class is the parity of three of six columns, with 5% wrong labels."""
    out = []
    for _ in range(n):
        b = [rng.randrange(2) for _ in range(6)]
        out.append({**{f"b{i}": v for i, v in enumerate(b)}, "label": (b[0] ^ b[2] ^ b[5]) ^ (rng.random() < 0.05)})
    return out


SYNTHETIC: dict[str, Callable[[random.Random, int], list[dict[str, Any]]]] = {"demand": _demand, "customers": _customers, "parity": _parity}


class DatasetRegistry:
    """Data sets in a folder. A version never changes; each has a licence, a source, disjoint splits and a digest.

    The registry records the licence you state. Whether your use is allowed is for you to check.
    """

    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str, version: str) -> Path:
        for x, what in ((name, "name"), (version, "version")):
            if not isinstance(x, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,60}", x) or x.endswith("."):
                raise ValidationError(f"the {what} may use small letters, digits, dots, dashes and underscores")
        return self.folder / f"{name}@{version}.json"

    def add(self, name: str, version: str, rows: Sequence[Mapping[str, Any]], *, license: str, source: str, splits: Mapping[str, float | Sequence[int]] | None = None, seed: int = 0, group: str | None = None,
            description: str = "", expected_digest: str | None = None, _generator: dict[str, Any] | None = None) -> dict[str, Any]:
        """Store a new version. ``splits`` gives a share or the row numbers of each part; the parts are disjoint and cover all rows.

        With ``group``, rows with the same value of this column stay in the same part, so that no customer or patient is in both
        training and test. Equal rows also stay together. ``expected_digest`` refuses other content than the publisher's.
        """
        path = self._path(name, version)
        for x, what in ((license, "license"), (source, "source")):
            if not isinstance(x, str) or not x.strip():
                raise ValidationError(f"state the {what}; write 'unknown' if you do not know it")
        rows = [dict(r) for r in rows]
        if not rows:
            raise ValidationError("a data set needs rows")
        lines = [_json(r) for r in rows]
        digest = _sha("\n".join(lines))
        if expected_digest is not None and digest != expected_digest.lower():
            raise SecurityError(f"the content has the digest {digest}, not the expected one")
        if group is not None and any(group not in r for r in rows):
            raise ValidationError(f"every row needs the column {group!r}")
        parts = self._split(lines, [_json(r[group]) if group else line for r, line in zip(rows, lines)], splits or {"all": 1.0}, seed)
        meta = {"name": name, "version": version, "license": license.strip(), "source": source.strip(), "description": description, "rows": len(rows), "columns": sorted({k for r in rows for k in r}), "digest": digest,
                "splits": parts, "split_digest": _sha(_json(parts)), "group": group, "seed": seed, "generator": _generator}
        text = _json({"meta": meta, "meta_digest": _sha(_json(meta)), "rows": rows})
        temp = path.with_suffix(f".{os.getpid()}.tmp")
        temp.write_text(text, encoding="utf-8", newline="\n")
        try:
            os.link(temp, path)  # fails if the version exists, also when two processes add it
        except FileExistsError:
            if json.loads(path.read_text(encoding="utf-8"))["meta"] != json.loads(_json(meta)):
                raise ValidationError(f"{name} {version} exists with other content; use a new version") from None
        finally:
            temp.unlink()
        return self.info(name, version)

    @staticmethod
    def _split(lines: list[str], keys: list[str], splits: Mapping[str, Any], seed: int) -> dict[str, list[int]]:
        n = len(lines)
        if not splits or any(not isinstance(k, str) or not k for k in splits):
            raise ValidationError("splits need names")
        shares = [isinstance(v, (int, float)) and not isinstance(v, bool) for v in splits.values()]
        if all(shares):
            if any(not v > 0 for v in splits.values()) or not math.isclose(sum(splits.values()), 1.0, abs_tol=1e-9):
                raise ValidationError("shares must be positive and add up to 1")
            groups: dict[str, list[int]] = {}
            for i, k in enumerate(keys):
                groups.setdefault(k, []).append(i)
            order = sorted(groups.values(), key=lambda g: hashlib.sha256(f"{seed}:{keys[g[0]]}".encode()).digest())
            names, out = list(splits), {k: [] for k in splits}
            for g in order:  # the part that lacks most compared with its share gets the next group
                name = max(names, key=lambda k: splits[k] * n - len(out[k]))
                out[name] += g
            if any(not v for v in out.values()):
                raise ValidationError("a part would be empty; there are too few rows or groups")
            return {k: sorted(v) for k, v in out.items()}
        if any(shares):
            raise ValidationError("give shares or row numbers, not both")
        out = {k: [int(i) for i in v] for k, v in splits.items()}
        if sorted(i for v in out.values() for i in v) != list(range(n)):
            raise ValidationError("the parts must contain every row exactly once")
        where: dict[str, str] = {}
        for name, v in out.items():
            for i in v:
                if where.setdefault(keys[i], name) != name:
                    raise ValidationError(f"row {i} belongs to the same group as a row of part {where[keys[i]]!r}, or equals it")
        return out

    def add_synthetic(self, kind: str, version: str, *, rows: int, seed: int, splits: Mapping[str, float] | None = None) -> dict[str, Any]:
        """Generate one of the ``SYNTHETIC`` sets. The same arguments give the same digest."""
        if kind not in SYNTHETIC or type(rows) is not int or not 1 <= rows <= 1_000_000 or type(seed) is not int:
            raise ValidationError(f"kinds are {sorted(SYNTHETIC)}, with 1 to 1,000,000 rows and a whole number as seed")
        return self.add(kind, version, SYNTHETIC[kind](random.Random(seed), rows), license="CC0-1.0", source="generated by sansqrit; not real data", splits=splits, seed=seed, description=SYNTHETIC[kind].__doc__ or "",
                        _generator={"kind": kind, "rows": rows, "seed": seed})

    def _read(self, name: str, version: str) -> dict[str, Any]:
        path = self._path(name, version)
        if not path.is_file():
            raise ValidationError(f"there is no data set {name} {version}")
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            ok = d["meta_digest"] == _sha(_json(d["meta"])) and d["meta"]["digest"] == _sha("\n".join(map(_json, d["rows"]))) and (d["meta"]["name"], d["meta"]["version"]) == (name, version)
        except (ValueError, KeyError, TypeError, AttributeError):
            ok = False
        if not ok:
            raise SecurityError(f"the file of {name} {version} was changed or is damaged", code="SQ-706")
        return d

    def info(self, name: str, version: str) -> dict[str, Any]:
        m = self._read(name, version)["meta"]
        return m | {"splits": {k: len(v) for k, v in m["splits"].items()}}

    def list(self) -> list[dict[str, Any]]:
        return [self.info(*p.stem.split("@")) for p in sorted(self.folder.glob("*@*.json"))]

    def load(self, name: str, version: str, *, split: str | None = None) -> list[dict[str, Any]]:
        d = self._read(name, version)
        if split is None:
            return d["rows"]
        if split not in d["meta"]["splits"]:
            raise ValidationError(f"parts are {sorted(d['meta']['splits'])}")
        return [d["rows"][i] for i in d["meta"]["splits"][split]]


# ------------------------------------------------------------------ time series and scenarios
@dataclass(frozen=True)
class TimeSeries:
    """Values with a unit at times that name their time zone, in order and without repetition."""
    times: tuple[datetime, ...]
    values: tuple[float | None, ...]
    unit: str

    def __post_init__(self):
        if not self.unit or len(self.times) != len(self.values) or not self.times:
            raise ValidationError("a series needs a unit and as many values as times")
        if any(t.tzinfo is None for t in self.times):
            raise ValidationError("every time needs a time zone, such as 2025-03-30T02:00:00+01:00")
        if any(b <= a for a, b in zip(self.times, self.times[1:])):
            raise ValidationError("times must increase; one is repeated or out of order")
        if any(v is not None and (isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)) for v in self.values):
            raise ValidationError("values must be finite numbers, or None where a measurement is missing")

    @classmethod
    def from_rows(cls, rows: Iterable[Mapping[str, Any]], *, time: str, value: str, unit: str) -> "TimeSeries":
        times, values = [], []
        for i, r in enumerate(rows):
            t = r.get(time)
            try:
                times.append(t if isinstance(t, datetime) else datetime.fromisoformat(re.sub(r"Z$", "+00:00", t)))
            except (TypeError, ValueError):
                raise ValidationError(f"row {i}: {t!r} is not a time in ISO format") from None
            values.append(r.get(value))
        return cls(tuple(times), tuple(values), unit)

    def to_rows(self) -> list[dict[str, Any]]:
        return [{"time": t.isoformat(), "value": v, "unit": self.unit} for t, v in zip(self.times, self.values)]

    def interval(self) -> timedelta:
        """The sampling interval: the most common distance, which must divide all others."""
        d = [b - a for a, b in zip(self.times, self.times[1:])]
        if not d:
            raise ValidationError("one value has no interval")
        step = max(sorted(set(d)), key=d.count)
        if any(x % step for x in d):
            raise ValidationError(f"the times do not follow the interval {step}")
        return step

    def gaps(self) -> list[tuple[str, str]]:
        """First and last missing time of each gap."""
        step = self.interval()
        return [((a + step).isoformat(), (b - step).isoformat()) for a, b in zip(self.times, self.times[1:]) if b - a > step]

    def convert(self, unit: str) -> "TimeSeries":
        from .data_io import convert_units
        return TimeSeries(self.times, tuple(None if v is None else convert_units(v, self.unit, unit) for v in self.values), unit)

    def resample(self, step: timedelta, *, how: str) -> "TimeSeries":
        """Join values into longer intervals that start at whole multiples of ``step`` since 1970 in UTC.

        ``how`` is "sum" for amounts, "mean" for levels such as power. An interval with a missing value is missing.
        """
        old = self.interval()
        if how not in ("sum", "mean") or step < old or step % old:
            raise ValidationError("how must be 'sum' or 'mean', and the new interval a multiple of the old one")
        zero = datetime(1970, 1, 1, tzinfo=timezone.utc)
        bins: dict[int, list[float | None]] = {}
        for t, v in zip(self.times, self.values):
            bins.setdefault((t - zero) // step, []).append(v)
        need = step // old
        zone = self.times[0].tzinfo
        times, values = [], []
        for k in range(min(bins), max(bins) + 1):
            v = bins.get(k, [])
            times.append((zero + k * step).astimezone(zone))
            values.append(None if len(v) != need or None in v else math.fsum(v) / (need if how == "mean" else 1))
        return TimeSeries(tuple(times), tuple(values), self.unit)


@dataclass(frozen=True)
class ScenarioSet:
    """Possible futures with weights. All series share the same times and the same unit."""
    series: Mapping[str, TimeSeries]
    weights: Mapping[str, float]

    def __post_init__(self):
        if not self.series or set(self.series) != set(self.weights):
            raise ValidationError("every scenario needs a series and a weight")
        if any(isinstance(w, bool) or not isinstance(w, (int, float)) or not 0 < w <= 1 for w in self.weights.values()) or not math.isclose(math.fsum(self.weights.values()), 1.0, abs_tol=1e-9):
            raise ValidationError("weights must be positive and add up to 1")
        first = next(iter(self.series.values()))
        if any(s.times != first.times or s.unit != first.unit for s in self.series.values()):
            raise ValidationError("the scenarios have different times or units")

    def expected(self) -> TimeSeries:
        first = next(iter(self.series.values()))
        columns = zip(*(self.series[k].values for k in self.series))
        w = [self.weights[k] for k in self.series]
        return TimeSeries(first.times, tuple(None if None in c else math.fsum(a * b for a, b in zip(w, c)) for c in columns), first.unit)

    def run(self, function: str, inputs: Callable[[TimeSeries], Mapping[str, Any]], **options: Any) -> dict[str, Any]:
        """Solve ``function`` for each scenario with ``inputs(series)``; report objectives, weights, expectation and worst cases.

        These are separate decisions for each future, not one decision that is good for all of them.
        """
        from .registry import REGISTRY
        rows = {k: REGISTRY.run(function, dict(inputs(s)), **options) for k, s in self.series.items()}
        bad = [k for k, r in rows.items() if not r.ok or r.objective is None]
        if bad:
            raise ValidationError(f"no result for the scenarios {bad}")
        values = {k: float(r.objective) for k, r in rows.items()}
        return {"objective": values, "weight": dict(self.weights), "expected": math.fsum(self.weights[k] * v for k, v in values.items()), "lowest": min(values, key=values.get), "highest": max(values, key=values.get), "results": rows}

    def to_json(self) -> str:
        return _json({"weights": dict(self.weights), "series": {k: s.to_rows() for k, s in self.series.items()}})

    @classmethod
    def from_json(cls, text: str) -> "ScenarioSet":
        try:
            d = json.loads(text)
            units = {k: {r["unit"] for r in rows} for k, rows in d["series"].items()}
            if any(len(u) != 1 for u in units.values()):
                raise ValueError
            return cls({k: TimeSeries.from_rows(rows, time="time", value="value", unit=units[k].pop()) for k, rows in d["series"].items()}, d["weights"])
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            if isinstance(exc, ValidationError):
                raise
            raise ValidationError("this is not a set of scenarios") from None


# ------------------------------------------------------------------ encodings and limits
def choose_encoding(values: Sequence[float], *, max_qubits: int = 20, max_two_qubit_gates: int | None = None, keep_scale: bool = False) -> dict[str, Any]:
    """Build the possible circuits that load one row of numbers, count their gates and choose the one with the fewest two-qubit gates.

    ``basis`` needs zeros and ones. ``angle`` needs values from 0 to pi, because larger ones cannot be told apart. ``amplitude``
    uses few qubits but many gates and loses the length of the row, so ``keep_scale=True`` excludes it. Every circuit is
    simulated and compared with the state it should prepare, up to 12 qubits. Nothing is said about the use for learning.
    """
    from .quantum.circuit_ir import CircuitIR
    from .synthesis_a22 import lower_to_cnot, prepare_state
    v = np.asarray(values)
    if v.ndim != 1 or not len(v):
        raise ValidationError(f"one row of numbers is needed, not the shape {v.shape}")
    if v.dtype.kind not in "biuf" or not np.isfinite(v).all():
        raise ValidationError("the values must be finite real numbers")
    v = v.astype(float)
    options: dict[str, dict[str, Any]] = {}
    refused: dict[str, str] = {}

    def offer(name: str, circuit: CircuitIR, want: Callable[[], np.ndarray], note: str) -> None:
        low = lower_to_cnot(circuit)
        two = low.count_ops().get("CNOT", 0)
        if max_two_qubit_gates is not None and two > max_two_qubit_gates:
            refused[name] = f"needs {two} two-qubit gates, more than {max_two_qubit_gates}"
            return
        checked = circuit.n_qubits <= 12
        if checked and abs(np.vdot(want(), circuit.statevector())) ** 2 < 1 - 1e-9:
            raise ValidationError(f"the {name} circuit does not prepare the state")  # pragma: no cover - a defect, never expected
        options[name] = {"qubits": circuit.n_qubits, "two_qubit_gates": two, "one_qubit_gates": sum(low.count_ops().values()) - two, "depth": low.depth(), "checked": checked, "note": note, "circuit": circuit}

    def product(rows: list[tuple[float, float]]) -> np.ndarray:
        s = np.ones(1)
        for r in rows:  # qubit 0 is the lowest bit
            s = np.kron(np.array(r), s)
        return s

    if len(v) > max_qubits:
        refused["basis"] = refused["angle"] = f"needs {len(v)} qubits, more than {max_qubits}"
    else:
        if np.isin(v, (0, 1)).all():
            c = CircuitIR(len(v))
            for q in np.flatnonzero(v):
                c.x(int(q))
            offer("basis", c, lambda: product([(1 - x, x) for x in v]), "exact for zeros and ones")
        else:
            refused["basis"] = "the values are not only zeros and ones"
        if v.min() >= 0 and v.max() <= math.pi:
            c = CircuitIR(len(v))
            for q, x in enumerate(v):
                c.ry(float(x), q)
            offer("angle", c, lambda: product([(math.cos(x / 2), math.sin(x / 2)) for x in v]), "one qubit per value")
        else:
            refused["angle"] = "values outside 0 to pi; scale them first and keep the scale"
    size = max(1, math.ceil(math.log2(len(v))))
    norm = float(np.linalg.norm(v))
    if keep_scale:
        refused["amplitude"] = "it loses the length of the row"
    elif not 0 < norm < math.inf:
        refused["amplitude"] = "a row of zeros has no direction"
    elif size > min(max_qubits, 12):
        refused["amplitude"] = f"needs {size} qubits, more than {min(max_qubits, 12)}"
    else:
        state = np.zeros(1 << size)
        state[:len(v)] = v / norm
        offer("amplitude", prepare_state(state)[0], lambda: state, f"length {norm:.6g} is lost" + (f"; filled up with {len(state) - len(v)} zeros" if len(state) > len(v) else ""))
    if not options:
        raise ValidationError("no encoding fits: " + "; ".join(f"{k}: {r}" for k, r in refused.items()), details=refused)
    best = min(options, key=lambda k: (options[k]["two_qubit_gates"], options[k]["depth"], options[k]["qubits"]))
    return {"choice": best, "options": options, "refused": refused}


@dataclass(frozen=True)
class JobLimits:
    """The largest job that may start. ``None`` means no limit for this item."""
    qubits: int | None = None
    two_qubit_gates: int | None = None
    depth: int | None = None
    shots: int | None = None
    memory_bytes: int | None = None
    price: float | None = None


def plan_job(circuit: Any, limits: JobLimits, *, shots: int = 1000, tasks: int = 1, provider: str = "local", device: str = "", minutes: float | None = None) -> dict[str, Any]:
    """What a job needs, checked against the limits before anything runs. All exceeded limits are named together.

    Gates are counted after rewriting everything as CNOT and one-qubit gates, without routing for a device. Memory applies to
    local simulation only; the price comes from the dated tariff table.
    """
    from .preflight import estimate_circuit_resources, quote
    from .synthesis_a22 import lower_to_cnot
    if type(shots) is not int or type(tasks) is not int or shots < 1 or tasks < 1:
        raise ValidationError("shots and tasks must be positive whole numbers")
    if not circuit.is_bound():
        raise ValidationError("bind every parameter first")
    local = provider in ("local", "simulator", "classical")
    if limits.qubits is not None and circuit.n_qubits > limits.qubits:  # before any larger computation
        raise ResourceLimitExceeded(f"the job needs {circuit.n_qubits} qubits (limit {limits.qubits})", details={"exceeded": {"qubits": [circuit.n_qubits, limits.qubits]}})
    low = lower_to_cnot(circuit)
    ops = {k: n for k, n in low.count_ops().items() if k not in ("measure", "barrier", "reset")}
    two = ops.get("CNOT", 0)
    need = {"qubits": circuit.n_qubits, "two_qubit_gates": two, "depth": low.depth(), "shots": shots * tasks, "memory_bytes": estimate_circuit_resources(circuit).memory_bytes if local else 0,
            "price": quote(provider, device, shots=shots, tasks=tasks, minutes=minutes, one_qubit_gates=sum(ops.values()) - two, two_qubit_gates=two).amount}
    over = {k: [n, getattr(limits, k)] for k, n in need.items() if getattr(limits, k) is not None and n > getattr(limits, k)}
    if over:
        kind = BudgetExceededError if set(over) == {"price"} else ResourceLimitExceeded
        raise kind("the job is larger than allowed: " + ", ".join(f"{k} {a:,} (limit {b:,})" for k, (a, b) in over.items()), details={"exceeded": over, "needs": need})
    return need


# ------------------------------------------------------------------ onboarding funnel
class Funnel:
    """Counts how many users reach each step of a first session, on this computer, and only after they agreed.

    A step is one of the fixed names; anything else is refused, so that no data can slip in. Stored are the step, the day and a
    random number per user that changes with the file. Nothing is sent anywhere; ``export`` gives totals to pass on by hand.
    """

    def __init__(self, path, steps: Sequence[str]):
        if not steps or len(set(steps)) != len(steps) or any(not isinstance(s, str) or not re.fullmatch(r"[a-z][a-z_]{0,30}", s) for s in steps):
            raise ValidationError("steps are different names of small letters and underscores")
        self.path, self.steps = Path(path), tuple(steps)

    def _read(self) -> dict[str, Any]:
        return json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {"users": {}}

    def _write(self, d: dict[str, Any]) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(_json(d), encoding="utf-8")
        os.replace(temp, self.path)

    def agree(self) -> str:
        """Call this only after the user said yes. Returns the random number under which their steps are stored."""
        import secrets
        user, d = secrets.token_hex(8), self._read()
        d["users"][user] = {}
        self._write(d)
        return user

    def withdraw(self, user: str) -> None:
        """Delete everything stored for this user."""
        d = self._read()
        d["users"].pop(user, None)
        self._write(d)

    def reached(self, user: str | None, step: str) -> bool:
        """Store that a step was reached. False, and nothing is stored, without agreement."""
        if step not in self.steps:
            raise ValidationError("this is not one of the fixed steps")  # the text is not repeated: it may hold data
        d = self._read()
        if user not in d["users"]:
            return False
        d["users"][user].setdefault(step, date.today().isoformat())
        self._write(d)
        return True

    def export(self, *, smallest: int = 5) -> dict[str, Any]:
        """Users per step who also reached all earlier steps. Numbers below ``smallest`` are withheld, as they may point to a person."""
        users = list(self._read()["users"].values())
        counts = [sum(all(s in u for s in self.steps[:k + 1]) for u in users) for k in range(len(self.steps))]
        return {"steps": {s: n if n == 0 or n >= smallest else f"fewer than {smallest}" for s, n in zip(self.steps, counts)}, "agreed": len(users) if len(users) >= smallest or not users else f"fewer than {smallest}"}


__all__ = ["SYNTHETIC", "DatasetRegistry", "TimeSeries", "ScenarioSet", "choose_encoding", "JobLimits", "plan_job", "Funnel"]
