"""Device records with calibration age, a device emulator built from them, and filtering of backends by capability, price and queue."""
from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
from typing import Any, Iterable

import numpy as np

from .device_profile import DeviceProfile, thermal_relaxation
from .errors import FeatureNotAvailableError, ResourceLimitExceeded, SansqritError, ValidationError
from .provider_contracts import ProviderCapability, local_capabilities
from .quantum.circuit_ir import CircuitIR

MAX_EMULATED_QUBITS = 8


class CalibrationWarning(UserWarning):
    """Calibration data are older than the caller allows."""


def _time(text: str) -> datetime:
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        t = None
    if t is None or t.tzinfo is None:
        raise ValidationError(f"{text!r} is not an ISO 8601 time with a time zone")
    return t


def _age(text: str, now: datetime | None, limit: float, on_stale: str, what: str) -> float:
    if on_stale not in {"refuse", "warn"} or not math.isfinite(limit) or limit < 0:
        raise ValidationError("on_stale must be 'refuse' or 'warn', and the age limit a non-negative number of seconds")
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValidationError("now needs a time zone")
    age = (now - _time(text)).total_seconds()
    if age < 0:
        raise ValidationError(f"{what} is dated in the future")
    if age > limit:
        message = f"{what} is {age / 3600:.1f} hours old; the limit is {limit / 3600:.1f} hours"
        if on_stale == "refuse":
            raise ValidationError(message, remediation="Fetch a newer calibration, or pass on_stale='warn' to use this one knowingly.")
        warnings.warn(message, CalibrationWarning, stacklevel=3)
    return age


@dataclass(frozen=True)
class DeviceRecord:
    """A device profile with its provider, version and readout errors.

    ``readout`` holds, for each qubit, the probability of reading 1 for a prepared 0 and of reading 0 for a prepared 1.
    ``profile.gate_errors`` are average gate infidelities that already include relaxation during the gate.
    """

    provider: str
    version: str
    profile: DeviceProfile
    readout: tuple[tuple[float, float], ...]

    def __post_init__(self):
        if any(not isinstance(x, str) or not x.strip() for x in (self.provider, self.version)):
            raise ValidationError("a device record needs a provider and a version")
        if len(self.readout) != self.profile.qubits or any(len(r) != 2 or any(not math.isfinite(x) or not 0 <= x <= 1 for x in r) for r in self.readout):
            raise ValidationError("readout needs two error probabilities for each qubit")

    @property
    def kind(self) -> str:
        return "synthetic" if self.profile.synthetic else "measured"

    def manifest(self) -> dict[str, Any]:
        body = {"schema": "sansqrit.device-record/1", "kind": self.kind, "provider": self.provider, "version": self.version, "readout": [list(r) for r in self.readout], "profile": json.loads(self.profile.to_json())}
        return {**body, "sha256": sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()}

    @classmethod
    def from_manifest(cls, data: dict[str, Any]) -> "DeviceRecord":
        try:
            out = cls(data["provider"], data["version"], DeviceProfile.from_json(json.dumps(data["profile"])), tuple(tuple(r) for r in data["readout"]))
        except (KeyError, TypeError) as exc:
            raise ValidationError(f"unreadable device record: {exc}") from None
        if out.manifest() != data:
            raise ValidationError("the device record was changed after it was written, or has an unknown layout")
        return out

    def check_age(self, *, max_age_seconds: float, now: datetime | None = None, on_stale: str = "refuse") -> float | None:
        """Age of a measured calibration in seconds. Too old: an error, or a ``CalibrationWarning``. Synthetic records have no age."""
        if self.profile.synthetic:
            return None
        return _age(self.profile.calibrated_at, now, max_age_seconds, on_stale, f"the calibration of {self.profile.name}")

    def gate_channel(self, name: str, qubits: tuple[int, ...]) -> list[np.ndarray]:
        """Kraus operators applied after a gate: relaxation of its qubits, plus depolarizing noise up to the stated error."""
        from .quantum.information import kraus_to_choi
        p, d = self.profile, 1 << len(qubits)
        t = p.durations_seconds.get(name, 0.0)
        local = [thermal_relaxation(t, p.t1_seconds[q], p.t2_seconds[q]) for q in qubits]
        relax = [k for k in (_kron(ks) for ks in product(*local)) if np.linalg.norm(k) > 1e-15]
        process = sum(abs(np.trace(k)) ** 2 for k in relax) / d ** 2
        wanted = 1 - p.gate_errors.get(name, 0.0) * (d + 1) / d  # process fidelity that belongs to the average infidelity
        mix = min(max((process - wanted) / (process - 1 / d ** 2), 0.0), 1.0) if name in p.gate_errors and process > wanted else 0.0
        paulis = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
        out = [math.sqrt(1 - mix) * k for k in relax] + ([math.sqrt(mix) / d * _kron(ks) for ks in product(paulis, repeat=len(qubits))] if mix else [])
        kraus_to_choi(out)  # raises unless the channel is complete, so also completely positive and trace preserving
        return out


def _kron(factors) -> np.ndarray:
    out = np.eye(1, dtype=complex)
    for f in factors:
        out = np.kron(out, f)
    return out


def _apply(rho: np.ndarray, n: int, operators, qubits) -> np.ndarray:
    from .quantum.simulator import apply_matrix
    total = np.zeros_like(rho)
    for m in operators:
        half = np.column_stack([apply_matrix(rho[:, j], n, m, qubits) for j in range(len(rho))])
        total += np.column_stack([apply_matrix(row, n, m, qubits) for row in half.conj()]).conj().T
    return total


def emulate_device(circuit: CircuitIR, device: DeviceRecord, *, max_age_seconds: float = 86400.0, now: datetime | None = None, on_stale: str = "refuse", compile: bool = True) -> dict[str, Any]:
    """Exact density-matrix run with the device's gate errors, relaxation during gates and idle time, and readout errors.

    The model has no crosstalk, leakage or drift, so agreement with the real device is not implied, even with measured data.
    """
    from .quantum.simulator import instruction_matrix
    from .routing_a22 import timeline
    age = device.check_age(max_age_seconds=max_age_seconds, now=now, on_stale=on_stale)
    if not circuit.is_bound():
        raise ValidationError("bind every parameter first")
    if circuit.has_mid_circuit_measurement() or any(i.name == "reset" or i.condition for i in circuit):
        raise FeatureNotAvailableError("the device emulator runs circuits with measurement at the end only")
    n = circuit.n_qubits
    if n > min(MAX_EMULATED_QUBITS, device.profile.qubits):
        raise ResourceLimitExceeded(f"the device emulator is limited to {min(MAX_EMULATED_QUBITS, device.profile.qubits)} qubits here")
    c = device.profile.compile(circuit).circuit if compile else circuit
    gates = CircuitIR(n)
    for i in c:
        if i.name == "barrier":
            gates.instructions.append(i)
        elif i.is_gate:
            if i.name not in device.profile.basis:
                raise ValidationError(f"{i.name} is not a gate of {device.profile.name}")
            gates.instructions.append(i)
    plan = timeline(gates, device.profile.durations_seconds)
    rho = np.zeros((1 << n, 1 << n), dtype=complex)
    rho[0, 0] = 1
    for s in plan["segments"]:
        q = tuple(s.qubits)
        if s.kind == "idle":
            rho = _apply(rho, n, thermal_relaxation(s.duration, device.profile.t1_seconds[q[0]], device.profile.t2_seconds[q[0]]), q)
        elif s.instruction.name != "barrier":
            rho = _apply(rho, n, [instruction_matrix(s.instruction)], q)
            rho = _apply(rho, n, device.gate_channel(s.instruction.name, q), q)
    p = np.clip(np.real(np.diag(rho)), 0, None)
    index = np.arange(1 << n)
    for q in range(n):
        up, down = device.readout[q]
        one = (index >> q & 1).astype(bool)
        flipped = p[index ^ (1 << q)]
        p = np.where(one, p * (1 - down) + flipped * up, p * (1 - up) + flipped * down)
    wires = {b: q for i in c if i.name == "measure" for q, b in zip(i.qubits, i.clbits)} or {q: q for q in range(n)}
    width = circuit.n_clbits if any(i.name == "measure" for i in c) else n
    out: dict[str, float] = {}
    for k in np.flatnonzero(p > 1e-15):
        key = "".join(str(k >> wires[b] & 1) if b in wires else "0" for b in reversed(range(width)))
        out[key] = out.get(key, 0.0) + float(p[k])
    return {"probabilities": out, "density_matrix": rho, "device": device.profile.name, "calibration": device.kind, "calibration_age_seconds": age, "record": device.manifest()["sha256"],
            "duration_seconds": plan["duration"], "operations": sum(i.is_gate for i in gates), "scope": "model of a synthetic device" if device.kind == "synthetic" else "model from measured calibration; not a device run"}


# ------------------------------------------------------------------ choosing a backend
@dataclass(frozen=True)
class BackendOffer:
    """What a backend can run, what it costs and how long its queue is. ``None`` means unknown, never zero."""

    provider: str
    capability: ProviderCapability
    price_per_task: float | None = None
    price_per_shot: float | None = None
    currency: str = "USD"
    queue_seconds: float | None = None
    observed_at: str | None = None
    source: str = "unspecified"
    device: DeviceRecord | None = None

    def __post_init__(self):
        if any(x is not None and (not math.isfinite(x) or x < 0) for x in (self.price_per_task, self.price_per_shot, self.queue_seconds)):
            raise ValidationError("prices and queue times cannot be negative")
        if not self.capability.local and self.observed_at is None and (self.price_per_task, self.price_per_shot, self.queue_seconds) != (None, None, None):
            raise ValidationError("the price and queue of a remote backend need the time they were observed")
        if self.observed_at is not None:
            _time(self.observed_at)

    def cost(self, shots: int) -> float | None:
        if self.price_per_task is None or self.price_per_shot is None:
            return None
        return self.price_per_task + shots * self.price_per_shot

    def manifest(self) -> dict[str, Any]:
        return {**{k: v for k, v in asdict(self).items() if k not in {"capability", "device"}}, "capability": self.capability.snapshot(), "device": self.device.manifest() if self.device else None}


def local_offers() -> list[BackendOffer]:
    """The simulators of this package. Running them is free of charges; the cost of the own computer is not counted."""
    return [BackendOffer("sansqrit", c, 0.0, 0.0, queue_seconds=0.0, source="built in") for c in local_capabilities()]


def choose_backend(circuit: CircuitIR, offers: Iterable[BackendOffer], *, shots: int = 1024, max_cost: float | None = 0.0, currency: str = "USD", max_wait_seconds: float | None = None,
                   max_age_seconds: float = 86400.0, now: datetime | None = None) -> dict[str, Any]:
    """Split offers into those that can run the circuit within the limits, cheapest first, and those that cannot, each with every reason.

    An unknown price or queue fails a limit that depends on it. Nothing is submitted.
    """
    good, bad = [], []
    for o in offers:
        reasons = []
        try:
            c = o.device.profile.compile(circuit).circuit if o.device else circuit
            o.capability.validate(c, shots=shots)
        except SansqritError as exc:
            reasons.append(str(exc))
        cost = o.cost(shots)
        if max_cost is not None:
            if cost is None:
                reasons.append("the price is unknown")
            elif cost and o.currency != currency:
                reasons.append(f"the price is in {o.currency}, the limit in {currency}")
            elif cost > max_cost:
                reasons.append(f"costs {cost:g} {o.currency}, the limit is {max_cost:g}")
        if max_wait_seconds is not None and (o.queue_seconds is None or o.queue_seconds > max_wait_seconds):
            reasons.append("the queue is unknown" if o.queue_seconds is None else f"queue of {o.queue_seconds:g} s, the limit is {max_wait_seconds:g} s")
        for text, what in ((o.observed_at, "the price and queue"), (o.device.profile.calibrated_at if o.device and not o.device.profile.synthetic else None, "the calibration")):
            if text is not None:
                try:
                    _age(text, now, max_age_seconds, "refuse", what)
                except ValidationError as exc:
                    reasons.append(str(exc))
        row = {"provider": o.provider, "backend": o.capability.name, "cost": cost, "currency": o.currency, "queue_seconds": o.queue_seconds, "source": o.source}
        if reasons:
            bad.append({**row, "reasons": reasons})
        else:
            good.append(row)
    unknown = float("inf")
    good.sort(key=lambda r: (unknown if r["cost"] is None else r["cost"], unknown if r["queue_seconds"] is None else r["queue_seconds"], r["backend"]))
    return {"accepted": good, "rejected": bad, "shots": shots, "limits": {"max_cost": max_cost, "currency": currency, "max_wait_seconds": max_wait_seconds, "max_age_seconds": max_age_seconds}}


__all__ = ["CalibrationWarning", "DeviceRecord", "emulate_device", "BackendOffer", "local_offers", "choose_backend"]
