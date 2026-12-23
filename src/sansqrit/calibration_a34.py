"""Calibration data of devices: read them, see what is missing or old, keep every version, and check a model against measured results.

    cal, warnings = from_ibm(properties)              # also from_braket(...) and from_rows(...)
    book = CalibrationBook("lab.calibrations"); digest = book.add(cal)
    book.history("t1", (0,)); book.change("t1", (0,))  # with uncertainty
    record, assumed = to_record(cal, [0, 1, 2])        # a model that can run circuits
    twin_report(record, held_out, counts)              # where the model and the measurement differ

All values are in seconds or chances. A value that the provider did not give is missing, never filled in silently.
"""
from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from statistics import fmean
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.stats import chi2

from .device_a24 import DeviceRecord, _time, emulate_device
from .device_profile import DeviceProfile
from .errors import FeatureNotAvailableError, ValidationError, VerificationError
from .quantum.circuit_ir import INSTRUCTION_SET, CircuitIR, canonical_name

SCHEMA = "sansqrit.calibration/1"
_UNITS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ns": 1e-9, "": 1.0}
_CHANCES = ("reads_1_for_0", "reads_0_for_1", "reading_error", "gate_error")
_TIMES = ("t1", "t2", "gate_time", "reading_time")


def _seconds(value: Any, unit: str) -> float:
    if unit.lower() not in _UNITS or not unit:
        raise ValidationError(f"unknown unit of time {unit!r}")
    return float(value) * _UNITS[unit.lower()]


@dataclass(frozen=True)
class Reading:
    """One value: ``error`` is its standard error if known, ``at`` the time of measurement."""

    value: float
    error: float | None = None
    at: str | None = None


class Calibration:
    """Values by quantity and qubits: "t1", "t2", "reads_1_for_0", "reads_0_for_1", "reading_error", "reading_time", and "gate_error:CZ", "gate_time:CZ" and so on."""

    def __init__(self, device: str, version: str, qubits: int, values: Mapping[tuple[str, tuple[int, ...]], Reading], *, source: str = "", at: str | None = None):
        if not device or not isinstance(qubits, int) or not 1 <= qubits <= 100_000:
            raise ValidationError("a device name and a number of qubits are needed")
        self.device, self.version, self.qubits, self.source, self.at = str(device), str(version), qubits, str(source), at
        if at is not None:
            _time(at)
        self.values: dict[tuple[str, tuple[int, ...]], Reading] = {}
        for (name, wires), r in values.items():
            base = name.partition(":")[0]
            wires = tuple(int(q) for q in wires)
            if base not in _CHANCES + _TIMES or (":" in name) != base.startswith("gate_") or not wires or len(set(wires)) != len(wires) or not all(0 <= q < qubits for q in wires):
                raise ValidationError(f"{name} on {wires} is not a calibration value of this device")
            if not math.isfinite(r.value) or r.value < 0 or (base in _CHANCES and r.value > 1) or (r.error is not None and not (math.isfinite(r.error) and r.error >= 0)):
                raise ValidationError(f"{name} on {wires} has the impossible value {r.value}")
            if r.at is not None:
                _time(r.at)
            self.values[name, wires] = r

    def get(self, name: str, *qubits: int) -> Reading | None:
        return self.values.get((name, qubits))

    def gates(self) -> dict[str, list[tuple[int, ...]]]:
        """Gates of the device and where they can be used."""
        out: dict[str, set] = {}
        for name, wires in self.values:
            if ":" in name:
                out.setdefault(name.partition(":")[2], set()).add(wires)
        return {g: sorted(w) for g, w in sorted(out.items())}

    def missing(self) -> list[str]:
        """What a noise model would need and the provider did not give."""
        out = []
        for q in range(self.qubits):
            out += [f"{n} of qubit {q}" for n in ("t1", "t2") if (n, (q,)) not in self.values]
            if ("reads_1_for_0", (q,)) not in self.values or ("reads_0_for_1", (q,)) not in self.values:
                out.append(f"reading errors of qubit {q} are {'given only together' if ('reading_error', (q,)) in self.values else 'missing'}")
        for g, places in self.gates().items():
            for kind in ("gate_error", "gate_time"):
                lost = [w for w in places if (f"{kind}:{g}", w) not in self.values]
                if lost:
                    out.append(f"{kind.replace('_', ' ')} of {g} on {', '.join('-'.join(map(str, w)) for w in lost[:5])}{f' and {len(lost) - 5} more' if len(lost) > 5 else ''}")
        if self.at is None:
            out.append("time of the calibration")
        return out

    def to_dict(self) -> dict[str, Any]:
        rows = [[n, list(w), r.value, r.error, r.at] for (n, w), r in sorted(self.values.items())]
        body = {"schema": SCHEMA, "device": self.device, "version": self.version, "qubits": self.qubits, "source": self.source, "at": self.at, "values": rows}
        return {**body, "sha256": sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()}

    @property
    def digest(self) -> str:
        return self.to_dict()["sha256"]

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Calibration":
        try:
            out = cls(d["device"], d["version"], d["qubits"], {(n, tuple(w)): Reading(v, e, at) for n, w, v, e, at in d["values"]}, source=d["source"], at=d["at"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"unreadable calibration: {exc}") from None
        if out.to_dict() != dict(d):
            raise ValidationError("the calibration was changed after it was written, or has an unknown layout")
        return out


# ------------------------------------------------------------------ readers
_IBM = {"id": "I", "rz": "Rz", "sx": "SX", "x": "X", "cx": "CNOT", "cz": "CZ", "ecr": "ECR", "rzz": "RZZ", "rx": "Rx", "u1": "U1", "u2": "U2", "u3": "U3", "p": "Phase", "u": "U3"}


def from_ibm(properties: Mapping[str, Any]) -> tuple[Calibration, list[str]]:
    """The "properties" answer of IBM Quantum. Gate errors are average infidelities; an error of 1 marks a broken gate, which is left out."""
    values, warnings, n = {}, [], len(properties.get("qubits") or [])
    names = {"T1": "t1", "T2": "t2", "prob_meas1_prep0": "reads_1_for_0", "prob_meas0_prep1": "reads_0_for_1", "readout_error": "reading_error", "readout_length": "reading_time"}
    try:
        for q, rows in enumerate(properties["qubits"]):
            for x in rows:
                if x["name"] in names:
                    name = names[x["name"]]
                    values[name, (q,)] = Reading(_seconds(x["value"], x["unit"]) if name in _TIMES else float(x["value"]), None, x.get("date"))
        broken, unknown = [], set()
        for g in properties["gates"]:
            wires, p = tuple(g["qubits"]), {x["name"]: x for x in g["parameters"]}
            if g["gate"] not in _IBM:
                unknown.add(g["gate"])
                continue
            if p.get("gate_error", {}).get("value", 0) >= 1 or p.get("operational", {}).get("value", 1) == 0:
                broken.append(g.get("name", g["gate"]))
                continue
            for key, kind in (("gate_error", "gate_error"), ("gate_length", "gate_time")):
                if key in p:
                    v = _seconds(p[key]["value"], p[key]["unit"]) if kind == "gate_time" else float(p[key]["value"])
                    values[f"{kind}:{_IBM[g['gate']]}", wires] = Reading(v, None, p[key].get("date"))
        out = Calibration(properties["backend_name"], properties.get("backend_version", ""), n, values, source="IBM Quantum properties", at=str(properties["last_update_date"]) if properties.get("last_update_date") else None)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValidationError(f"this is not a properties answer of IBM Quantum: {exc}") from None
    if broken:
        warnings.append(f"broken gates left out: {', '.join(broken[:8])}{f' and {len(broken) - 8} more' if len(broken) > 8 else ''}")
    if unknown:
        warnings.append(f"ignored: {', '.join(sorted(unknown))}")
    return out, warnings + _unreadable(out) + ["missing: " + x for x in out.missing()]


def _unreadable(cal: Calibration) -> list[str]:
    """Qubits whose result says nothing: the two reading errors add up to 1 or more, or the mean error is one half or more."""
    out = []
    for q in range(cal.qubits):
        pair = [cal.get(n, q) for n in ("reads_1_for_0", "reads_0_for_1")]
        total = sum(r.value for r in pair) if None not in pair else 2 * cal.get("reading_error", q).value if cal.get("reading_error", q) else 0.0
        if total >= 1:
            out.append(f"qubit {q} cannot be read: its reading errors add up to {total:.2f}")
    return out


def from_braket(properties: Mapping[str, Any], device: str, *, at: str | None = None) -> tuple[Calibration, list[str]]:
    """The "standardized gate model properties" of Amazon Braket, versions 1 to 3. Qubits are numbered again without gaps; the old numbers are in the warnings.

    Errors are 1 minus the stated fidelity. If a value was measured in several ways, simultaneous benchmarking is preferred, then the first one."""
    head = properties.get("braketSchemaHeader") or {}
    if head.get("name") != "braket.device_schema.standardized_gate_model_qpu_device_properties" or str(head.get("version")) not in ("1", "2", "3"):
        raise ValidationError("this is not a standardized properties document of Amazon Braket")
    warnings: list[str] = []
    try:
        one, two = properties["oneQubitProperties"], properties.get("twoQubitProperties") or {}
        labels = sorted({int(q) for q in one} | {int(q) for k in two for q in k.split("-")})
        number, values = {q: k for k, q in enumerate(labels)}, {}
        if labels != list(range(len(labels))):
            warnings.append(f"numbered again: {', '.join(f'{k} was {q}' for k, q in enumerate(labels) if k != q)}")

        def kind(f):
            return f["fidelityType"]["name"].upper()

        def reading(f):
            return Reading(1 - float(f["fidelity"]), f.get("standardError"), at)
        for q, p in one.items():
            w = (number[int(q)],)
            for key, name in (("T1", "t1"), ("T2", "t2")):
                if p.get(key) and p[key].get("value"):
                    e = p[key].get("standardError")
                    values[name, w] = Reading(_seconds(p[key]["value"], p[key]["unit"]), None if e is None else _seconds(e, p[key]["unit"]), at)
            gate = [f for f in p["oneQubitFidelity"] if "BENCHMARKING" in kind(f)]
            for f in sorted(gate, key=lambda f: "SIMULTANEOUS" not in kind(f))[:1]:
                values["gate_error:U3", w] = reading(f)
            read = {kind(f): f for f in p["oneQubitFidelity"] if "READOUT" in kind(f)}
            if "READOUT" in read:
                values["reading_error", w] = reading(read["READOUT"])
            for f in read.values():
                text = kind(f) + " " + (f["fidelityType"].get("description") or "")
                if "0->1" in text or "0_TO_1" in text:
                    values["reads_1_for_0", w] = Reading(float(f["fidelity"]), f.get("standardError"), at)
                elif "1->0" in text or "1_TO_0" in text:
                    values["reads_0_for_1", w] = Reading(float(f["fidelity"]), f.get("standardError"), at)
        unknown = set()
        for key, p in two.items():
            seen: set[str] = set()
            for f in sorted(p["twoQubitGateFidelity"], key=lambda f: "SIMULTANEOUS" not in kind(f)):
                name = {"ISWAP": "iSWAP", "CPHASESHIFT": "CP", "XX_PLUS_YY": "", "XY": ""}.get(f["gateName"].upper(), f["gateName"])
                name = canonical_name(name) if name else name
                if name not in INSTRUCTION_SET:
                    unknown.add(f["gateName"])
                elif name not in seen:
                    seen.add(name)
                    d = f.get("direction")
                    pair = (d["control"], d["target"]) if d else key.split("-")
                    values[f"gate_error:{name}", tuple(number[int(q)] for q in pair)] = reading(f)
        out = Calibration(device, f"standardized properties {head['version']}", len(labels), values, source="Amazon Braket", at=at)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        if isinstance(exc, ValidationError):
            raise
        raise ValidationError(f"unreadable properties: {exc!r}") from None
    if unknown:
        warnings.append(f"ignored: {', '.join(sorted(unknown))}")
    return out, warnings + _unreadable(out) + ["missing: " + x for x in out.missing()]


def from_rows(rows: Iterable[Mapping[str, Any]], device: str, version: str = "") -> tuple[Calibration, list[str]]:
    """Rows of any table with the columns quantity, qubits ("0" or "0-1"), value, unit, and optionally error and at."""
    values, times = {}, []
    for k, r in enumerate(rows, 1):
        try:
            name, wires = str(r["quantity"]).strip(), tuple(int(q) for q in re.split(r"[-, ]+", str(r["qubits"]).strip()))
            timed = name.partition(":")[0] in _TIMES
            f = lambda x: _seconds(x, str(r.get("unit") or "").strip()) if timed else float(x)
            at = str(r["at"]).strip() if r.get("at") else None
            key = name, wires
            if key in values:
                raise ValidationError("the value is given twice")
            values[key] = Reading(f(r["value"]), f(r["error"]) if r.get("error") not in (None, "") else None, at)
            times += [at] if at else []
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"row {k}: {exc}") from None
    if not values:
        raise ValidationError("the table is empty")
    out = Calibration(device, version, 1 + max(q for _, w in values for q in w), values, source="table", at=max(times, key=_time) if times else None)
    return out, _unreadable(out) + ["missing: " + x for x in out.missing()]


def compare_constraints(a: Calibration, b: Calibration) -> dict[str, Any]:
    """What a circuit for ``a`` would meet on ``b``: gates and links that only one of them has, and how the values that both have differ."""
    ga, gb = ({(g, w) for g, places in c.gates().items() for w in places} for c in (a, b))
    ratio: dict[str, list[float]] = {}
    for key in a.values.keys() & b.values.keys():
        if a.values[key].value > 0 and b.values[key].value > 0:
            ratio.setdefault(key[0], []).append(b.values[key].value / a.values[key].value)
    return {"qubits": (a.qubits, b.qubits), "only_first": sorted(ga - gb), "only_second": sorted(gb - ga), "gates_only_first": sorted({g for g, _ in ga} - {g for g, _ in gb}), "gates_only_second": sorted({g for g, _ in gb} - {g for g, _ in ga}),
            "second_over_first": {k: {"median": float(np.median(v)), "low": min(v), "high": max(v), "values": len(v)} for k, v in sorted(ratio.items())}}


# ------------------------------------------------------------------ age
def expired(cal: Calibration, limits: Mapping[str, float], *, now: datetime | None = None) -> list[str]:
    """Values older than the limit in seconds for their quantity ("t1", "gate_error", ...; "" for all others). A value without a time counts as expired.

    A useful limit is the time in which the value drifts too far, see ``drift_a32.recalibrate_after``."""
    if any(not v >= 0 for v in limits.values()):
        raise ValidationError("limits are seconds, at least 0")
    now, out = now or datetime.now(timezone.utc), []
    if now.tzinfo is None:
        raise ValidationError("now needs a time zone")
    for (name, wires), r in cal.values.items():
        limit = limits.get(name, limits.get(name.partition(":")[0], limits.get("")))
        if limit is None:
            continue
        at, where = r.at or cal.at, f"{name} on {'-'.join(map(str, wires))}"
        if at is None:
            out.append(f"{where} has no time")
            continue
        age = (now - _time(at)).total_seconds()
        if age < 0:
            out.append(f"{where} is dated in the future")
        elif age > limit:
            out.append(f"{where} is {age / 3600:.1f} hours old, limit {limit / 3600:.1f}")
    return out


def require_fresh(cal: Calibration, limits: Mapping[str, float], *, qubits: Sequence[int] | None = None, now: datetime | None = None) -> None:
    """Refuse to go on with expired values. Only values of ``qubits`` count, if given."""
    if qubits is not None:
        keep = set(qubits)
        cal = Calibration(cal.device, cal.version, cal.qubits, {k: r for k, r in cal.values.items() if set(k[1]) <= keep}, at=cal.at)
    old = expired(cal, limits, now=now)
    if old:
        raise ValidationError(f"the calibration of {cal.device} is not usable: {'; '.join(old[:5])}{f' and {len(old) - 5} more' if len(old) > 5 else ''}", remediation="Fetch a new calibration.")


# ------------------------------------------------------------------ a model that runs
def to_record(cal: Calibration, qubits: Sequence[int], *, fill: Mapping[str, float] | None = None) -> tuple[DeviceRecord, list[str]]:
    """A device model of some qubits, renumbered 0, 1, ... Returns it with the list of everything that was assumed.

    The model has one error and one duration per kind of gate: the mean over the chosen qubits. Missing values stop the conversion unless ``fill`` gives them."""
    qubits, fill, assumed = [int(q) for q in qubits], dict(fill or {}), []
    if not qubits or len(set(qubits)) != len(qubits) or not all(0 <= q < cal.qubits for q in qubits):
        raise ValidationError("different qubits of the device are needed")
    place = {q: k for k, q in enumerate(qubits)}

    def one(name, q):
        r = cal.get(name, q)
        if r is not None:
            return r.value
        if name.startswith("reads_") and cal.get("reading_error", q) is not None:
            assumed.append(f"qubit {q}: both reading errors are equal")
            return cal.get("reading_error", q).value
        if name in fill:
            assumed.append(f"qubit {q}: {name} = {fill[name]:g} was given by the caller")
            return fill[name]
        raise ValidationError(f"{name} of qubit {q} is missing", remediation=f"Pass fill={{'{name}': value}} or leave this qubit out.")
    t1 = [one("t1", q) for q in qubits]
    t2 = []
    for q, a in zip(qubits, t1):
        b = one("t2", q)
        if b > 2 * a:
            assumed.append(f"qubit {q}: T2 lowered from {b:g} s to twice T1, the largest possible value")
            b = 2 * a
        t2.append(b)
    basis, links, errors, times = [], set(), {}, {}
    for g, places in cal.gates().items():
        here = [w for w in places if set(w) <= set(place)]
        size = INSTRUCTION_SET.get(g, (None,))[0]
        if not here or (size == 1 and len(here) < len(qubits)):
            continue
        for kind, target in (("gate_error", errors), ("gate_time", times)):
            v = [cal.get(f"{kind}:{g}", *w).value for w in here if cal.get(f"{kind}:{g}", *w) is not None]
            if len(v) < len(here) and f"{kind}:{g}" not in fill:
                raise ValidationError(f"{kind.replace('_', ' ')} of {g} is missing", remediation=f"Pass fill={{'{kind}:{g}': value}}.")
            if len(v) < len(here):
                assumed.append(f"{kind} of {g} = {fill[f'{kind}:{g}']:g} was given by the caller")
                v += [fill[f"{kind}:{g}"]] * (len(here) - len(v))
            target[g] = fmean(v)
            if max(v) > min(v):
                assumed.append(f"{kind} of {g}: mean {target[g]:.3g} of {len(v)} values from {min(v):.3g} to {max(v):.3g}")
        times[g] = times[g] or 1e-12  # a gate without duration, made in software
        basis.append(g)
        if size == 2:
            links |= {(place[a], place[b]) for a, b in here}
    if not basis:
        raise ValidationError("no gate works on all of these qubits")
    directed = any((b, a) not in links for a, b in links)
    profile = DeviceProfile(cal.device, len(qubits), tuple(basis), tuple(sorted(links if directed else {tuple(sorted(e)) for e in links})), times, tuple(t1), tuple(t2), gate_errors=errors, synthetic=cal.at is None, calibrated_at=cal.at, directed=directed)
    return DeviceRecord(cal.source or "unknown", cal.digest[:16], profile, tuple((one("reads_1_for_0", q), one("reads_0_for_1", q)) for q in qubits)), assumed


def negotiate_native(circuit: CircuitIR, devices: Mapping[str, tuple[Calibration, Sequence[int]]], *, limits: Mapping[str, float] | None = None, now: datetime | None = None, fill: Mapping[str, float] | None = None, max_error: float = 1.0) -> dict[str, dict[str, Any]]:
    """What every device can do with a circuit, from its calibration. ``devices`` maps names to (calibration, qubits to use). Nothing is sent.

    ``as_written``: every gate is native. ``translated``: an equal circuit of native gates. ``refused``: with all reasons, among them values older than
    ``limits`` (see ``expired``) and an estimated error above ``max_error``. The estimate is 1 minus the product of all stated gate and reading fidelities; waiting is not in it."""
    from .devices_a32 import device_findings, require_device, route_for
    out: dict[str, dict[str, Any]] = {}
    for name, (cal, qubits) in devices.items():
        reasons: list[str] = []
        if limits is not None:
            try:
                require_fresh(cal, limits, qubits=qubits, now=now)
            except ValidationError as exc:
                reasons.append(str(exc))
        try:
            record, assumed = to_record(cal, qubits, fill=fill)
        except ValidationError as exc:
            out[name] = {"answer": "refused", "reasons": [*reasons, str(exc)]}
            continue
        found = device_findings(circuit, record.profile)
        native = circuit
        if found:
            try:
                native = route_for(circuit, record.profile)
                require_device(native, record.profile)
            except (ValidationError, FeatureNotAvailableError, VerificationError) as exc:
                reasons += [f["problem"] for f in found] + [str(exc)]
        if reasons:
            out[name] = {"answer": "refused", "reasons": reasons}
            continue
        keep, read = 1.0, {q for x in native if x.name == "measure" for q in x.qubits} or set(range(native.n_qubits))
        for x in native:
            keep *= 1 - record.profile.gate_errors.get(x.name, 0.0) if x.is_gate else 1
        for q in read:
            keep *= 1 - sum(record.readout[q]) / 2
        if 1 - keep > max_error:
            out[name] = {"answer": "refused", "reasons": [f"the estimated error {1 - keep:.3g} is above {max_error:g}"]}
        else:
            out[name] = {"answer": "translated" if found else "as_written", "circuit": native, "native_gates": record.profile.basis, "changes": [f["problem"] for f in found], "estimated_error": 1 - keep, "assumed": assumed, "calibration": cal.digest}
    return out


# ------------------------------------------------------------------ every version is kept
class CalibrationBook:
    """A folder with one file per calibration, named by its content, and one per run. Files are never changed."""

    def __init__(self, folder: str | os.PathLike):
        self.folder = Path(folder)
        (self.folder / "runs").mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _keep(path: Path, body: Mapping[str, Any]) -> None:
        try:
            with open(path, "x", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(body, sort_keys=True, allow_nan=False))
        except FileExistsError:
            pass  # the name is the content

    def add(self, cal: Calibration) -> str:
        self._keep(self.folder / f"{cal.digest}.json", cal.to_dict())
        return cal.digest

    def get(self, digest: str) -> Calibration:
        if not re.fullmatch(r"[0-9a-f]{64}", digest) or not (self.folder / f"{digest}.json").is_file():
            raise ValidationError(f"there is no calibration {digest[:16]}")
        out = Calibration.from_dict(json.loads((self.folder / f"{digest}.json").read_text(encoding="utf-8")))
        if out.digest != digest:
            raise ValidationError(f"calibration {digest[:16]} was changed")
        return out

    def all(self, device: str | None = None) -> list[Calibration]:
        found = [self.get(p.stem) for p in self.folder.glob("*.json")]
        return sorted((c for c in found if device in (None, c.device)), key=lambda c: (_time(c.at) if c.at else datetime.min.replace(tzinfo=timezone.utc), c.digest))

    def history(self, name: str, qubits: Sequence[int], *, device: str | None = None) -> list[dict[str, Any]]:
        """All kept readings of one value, oldest first. A reading that several calibrations repeat counts once."""
        out, seen = [], set()
        for c in self.all(device):
            r = c.get(name, *qubits)
            if r is not None and (r.at or c.at, r.value) not in seen:
                seen.add((r.at or c.at, r.value))
                out.append({"at": r.at or c.at, "value": r.value, "error": r.error, "digest": c.digest})
        return sorted(out, key=lambda x: _time(x["at"]) if x["at"] else datetime.min.replace(tzinfo=timezone.utc))

    def change(self, name: str, qubits: Sequence[int], *, device: str | None = None) -> dict[str, Any]:
        """Does the value drift? ``spread`` is the standard deviation of the true value between calibrations, with a 95% range, after the counting errors are taken out.

        Without standard errors nothing can be separated: then ``spread`` is ``None`` and only the total scatter is given."""
        rows = self.history(name, qubits, device=device)
        v = np.array([r["value"] for r in rows])
        if len(v) < 3:
            raise ValidationError("at least three readings are needed")
        out: dict[str, Any] = {"readings": len(v), "mean": float(v.mean()), "scatter": float(v.std(ddof=1)), "spread": None}
        if any(not r["error"] for r in rows):
            return {**out, "note": "readings without a standard error: drift and counting errors cannot be separated"}
        e2 = np.array([r["error"] for r in rows]) ** 2

        def q(s2):  # falls with s2; follows a chi-square distribution at the true value
            w = 1 / (e2 + s2)
            return float(np.sum(w * (v - np.sum(w * v) / w.sum()) ** 2))
        n, top = len(v) - 1, 100 * float(v.var(ddof=1) + e2.max()) * len(v)
        solve = lambda goal: 0.0 if q(0.0) <= goal else math.sqrt(brentq(lambda s: q(s) - goal, 0.0, top))
        return {**out, "spread": solve(n), "low": solve(chi2.ppf(0.975, n)), "high": solve(chi2.ppf(0.025, n)), "chance_without_drift": float(chi2.sf(q(0.0), n))}

    def run(self, circuit: CircuitIR, digest: str, qubits: Sequence[int], *, shots: int, seed: int, fill: Mapping[str, float] | None = None) -> str:
        """Run a circuit on the model of one calibration and keep everything that is needed to repeat it. Returns the name of the run."""
        body = {"schema": "sansqrit.calibrated-run/1", "circuit": circuit.to_dict(), "calibration": digest, "qubits": [int(q) for q in qubits], "shots": int(shots), "seed": int(seed), "fill": dict(fill or {})}
        body["counts"] = self._compute(body)
        name = sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()
        self._keep(self.folder / "runs" / f"{name}.json", body)
        return name

    def _compute(self, body: Mapping[str, Any]) -> dict[str, int]:
        cal = self.get(body["calibration"])
        record, _ = to_record(cal, body["qubits"], fill=body["fill"])
        now = _time(cal.at) if cal.at else None  # the run belongs to the time of its calibration
        p = emulate_device(CircuitIR.from_dict(body["circuit"]), record, now=now)["probabilities"]
        keys = sorted(p)
        q = np.round([p[k] for k in keys], 12)
        return {k: int(n) for k, n in zip(keys, np.random.default_rng(body["seed"]).multinomial(body["shots"], q / q.sum())) if n}

    def replay(self, name: str) -> dict[str, Any]:
        """Repeat a run with its own calibration, however old, and compare the counts."""
        path = self.folder / "runs" / f"{name}.json"
        if not re.fullmatch(r"[0-9a-f]{64}", name) or not path.is_file():
            raise ValidationError(f"there is no run {name[:16]}")
        body = json.loads(path.read_text(encoding="utf-8"))
        if sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest() != name:
            raise ValidationError(f"run {name[:16]} was changed")
        again = self._compute(body)
        return {"same": again == body["counts"], "counts": body["counts"], "again": again, "calibration": body["calibration"], "at": self.get(body["calibration"]).at}


# ------------------------------------------------------------------ model against measurement
def twin_report(record: DeviceRecord, circuits: Mapping[str, CircuitIR], counts: Mapping[str, Mapping[str, int]], *, used_before: Iterable[str] = (), draws: int = 2000, risk: float = 0.01, seed: int = 0, **options: Any) -> dict[str, Any]:
    """Distance between the model and measured counts for circuits that were not used to build the model.

    Counts of a perfect model differ from it too, so every distance is compared with ``draws`` experiments of the model. ``distance`` is half the sum of
    absolute differences; ``without_chance`` subtracts what the number of shots explains on average. That no difference is found says only that these shots
    do not show one. It does not make the model equal to the device."""
    held = set(circuits)
    reused = held & set(used_before)
    if reused:
        raise ValidationError(f"{', '.join(sorted(reused))} was used to build the model and cannot test it")
    if not held or held != set(counts):
        raise ValidationError("the same names are needed for circuits and counts")
    rng, rows = np.random.default_rng(seed), []
    for name in sorted(held):
        p = emulate_device(circuits[name], record, **options)["probabilities"]
        keys = sorted(set(p) | {k for k, v in counts[name].items() if v})
        q, k = np.array([p.get(x, 0.0) for x in keys]), np.array([counts[name].get(x, 0) for x in keys])
        n = int(k.sum())
        if n < 1:
            raise ValidationError(f"{name} has no counts")
        distance = float(abs(k / n - q).sum() / 2)
        chance = abs(rng.multinomial(n, q / q.sum(), size=draws) / n - q).sum(axis=1) / 2
        rows.append({"circuit": name, "shots": n, "distance": distance, "by_chance": float(chance.mean()), "without_chance": max(0.0, distance - float(chance.mean())), "p_value": float((1 + np.sum(chance >= distance)) / (draws + 1))})
    limit = risk / len(rows)  # all circuits together
    differs = [r["circuit"] for r in rows if r["p_value"] <= limit]
    if 1 / (draws + 1) > limit:
        raise ValidationError(f"{draws} draws cannot show a risk of {limit:g}; use at least {math.ceil(1 / limit)}")
    return {"circuits": rows, "shots": sum(r["shots"] for r in rows), "largest_distance": max(r["distance"] for r in rows), "mean_distance": fmean(r["distance"] for r in rows), "differs": differs, "record": record.manifest()["sha256"], "calibration": record.kind,
            "conclusion": f"the model differs from the measurement in {len(differs)} of {len(rows)} circuits" if differs else "these shots show no difference between model and measurement; this does not prove that they are equal"}


__all__ = ["Reading", "Calibration", "from_ibm", "from_braket", "from_rows", "compare_constraints", "expired", "require_fresh", "to_record", "negotiate_native", "CalibrationBook", "twin_report"]
