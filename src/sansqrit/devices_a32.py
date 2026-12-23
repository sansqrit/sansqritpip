"""Work with devices: what a circuit may not contain, who can run it, a queue for one device, and the same job on several backends.

    device_findings(circuit, profile)            # every gate the device cannot run, with a way out
    negotiate(circuit, targets, shots=1000)      # who can run it, before anything is sent
    queue = DeviceQueue("lab.db", record); job = queue.submit(circuit, shots=1000); queue.work(); queue.result(job)
    job = pack_job(circuit, shots=2000); replay_job(job, ["dense", "aer"])

``DeviceQueue`` runs a model of a device on this computer. Its results are not measurements of a real device.
"""
from __future__ import annotations

import json
import os
import re
from collections import deque
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan, Result
from .device_a24 import DeviceRecord, emulate_device
from .device_profile import DeviceProfile
from .errors import FeatureNotAvailableError, JobStateError, ResourceLimitExceeded, SansqritError, ValidationError, VerificationError
from .jobs.queue_a24 import JobQueue
from .provider_contracts import ProviderCapability
from .quantum.circuit_ir import CircuitIR
from .registry import REGISTRY, DecisionFunction

_digest = lambda d: sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


# ------------------------------------------------------------------ what the device does not allow
def _path(profile: DeviceProfile, a: int, b: int) -> list[int] | None:
    near: dict[int, set[int]] = {q: set() for q in range(profile.qubits)}
    for x, y in profile.coupling:
        near[x].add(y)
        near[y].add(x)
    came, todo = {a: a}, deque([a])
    while todo:
        q = todo.popleft()
        if q == b:
            out = [b]
            while out[-1] != a:
                out.append(came[out[-1]])
            return out[::-1]
        for r in sorted(near[q] - set(came)):
            came[r] = q
            todo.append(r)
    return None


def device_findings(circuit: Any, profile: DeviceProfile) -> list[dict[str, Any]]:
    """Every instruction the device cannot run as written: ``index``, ``instruction``, ``problem``, ``suggestion`` and, for a pair without a link, ``path``."""
    from .interop import as_ir
    c, out = as_ir(circuit), []
    if c.n_qubits > profile.qubits:
        out.append({"index": None, "instruction": None, "problem": f"the circuit has {c.n_qubits} qubits and {profile.name} has {profile.qubits}", "suggestion": "Use a larger device or cut the circuit with partition_a31."})
    links = {tuple(e) for e in profile.coupling}
    for k, i in enumerate(c):
        if not i.is_gate:
            continue
        name = f"{i.name} {', '.join(f'q{q}' for q in i.qubits)}"
        add = lambda problem, suggestion, **more: out.append({"index": k, "instruction": name, "problem": problem, "suggestion": suggestion, **more})
        if max(i.qubits) >= profile.qubits:
            add("the device has no such qubit", "Use a larger device.")
            continue
        if i.name not in profile.basis:
            add(f"{i.name} is not a gate of {profile.name}", f"Compile it into {', '.join(profile.basis)} with route_for.")
        if len(i.qubits) == 2 and tuple(i.qubits) not in links:
            a, b = i.qubits
            if (b, a) in links:
                if profile.directed and i.name not in {"CZ", "SWAP", "RZZ", "iSWAP"}:
                    add(f"the link works from q{b} to q{a} only", "Turn the gate round with H on both qubits before and after it, or use route_for.", path=[a, b])
                continue
            path = _path(profile, a, b)
            if path is None:
                add(f"q{a} and q{b} are not connected at all", "Place the circuit on other qubits.")
            else:
                swaps = [f"SWAP q{x}, q{y}" for x, y in zip(path, path[1:-1])]
                add(f"q{a} and q{b} are not neighbours", f"Move q{a} next to q{b} with {' and '.join(swaps)}, or use route_for.", path=path)
    return out


def require_device(circuit: Any, profile: DeviceProfile) -> None:
    """Raise unless the device runs the circuit exactly as written. The error names the first problem; all are in ``details``."""
    found = device_findings(circuit, profile)
    if found:
        f, where = found[0], "" if found[0]["index"] is None else f"instruction {found[0]['index']} ({found[0]['instruction']}): "
        rest = f" ({len(found) - 1} more)" if len(found) > 1 else ""
        raise ValidationError(f"{where}{f['problem']}{rest}", remediation=f["suggestion"], details={"findings": found})


def route_for(circuit: Any, profile: DeviceProfile) -> CircuitIR:
    """An equal circuit that passes ``require_device``. Qubits end where they started. Up to 10 qubits the equality is calculated."""
    from .interop import as_ir
    c = as_ir(circuit)
    done = profile.compile(c, verify=c.is_bound() and c.n_qubits <= 10 and all(i.is_gate or i.name == "barrier" for i in c)).circuit
    require_device(done, profile)
    return done


# ------------------------------------------------------------------ agree before sending
@dataclass(frozen=True)
class RunTarget:
    """A place that runs circuits. ``prepare`` turns a circuit into what is sent, or raises; ``send`` gets that and the shots."""

    name: str
    capability: ProviderCapability
    send: Callable[[Any, int], Any]
    prepare: Callable[[CircuitIR], Any] | None = None


def unmet_needs(circuit: Any, capability: ProviderCapability, *, shots: int) -> list[str]:
    """Everything a circuit needs and a backend does not have. Empty if it can run."""
    from .interop import as_ir
    c, out = as_ir(circuit), []
    if type(shots) is not int or shots < 1:
        raise ValidationError("shots must be a whole number from 1")
    for have, limit, what in ((c.n_qubits, capability.max_qubits, "qubits"), (len(c), capability.max_operations, "operations"), (shots, capability.max_shots, "shots")):
        if have > limit:
            out.append(f"{have} {what}, the limit is {limit}")
    if not capability.symbolic and not c.is_bound():
        out.append("parameters without a value")
    if not capability.dynamic:
        plain = c.copy()
        plain.instructions = [replace(i, condition=None) for i in plain.instructions if i.name != "reset"]
        out += [t for t, yes in (("a measurement in the middle", plain.has_mid_circuit_measurement()), ("a reset", any(i.name == "reset" for i in c)), ("a gate that depends on a measured bit", any(i.condition is not None for i in c))) if yes]
    gates = [i for i in c if i.is_gate]
    if not capability.unitary and any(i.name == "unitary" for i in gates):
        out.append("a gate given as a matrix")
    unknown = sorted({i.name for i in gates if i.name != "unitary"} - set(capability.gates))
    if unknown:
        out.append(f"the gate{'s' if len(unknown) > 1 else ''} {', '.join(unknown)}")
    wide = max((len(i.qubits) for i in gates), default=0)
    if wide > capability.max_gate_wires:
        out.append(f"a gate on {wide} qubits, the limit is {capability.max_gate_wires}")
    return out


def negotiate(circuit: Any, targets: Iterable[RunTarget], *, shots: int = 1024) -> dict[str, Any]:
    """Ask every target, in the given order, whether it can run the circuit. Nothing is sent.

    ``accepted`` maps names to what would be sent, ``refused`` maps names to all reasons.
    """
    from .interop import as_ir
    c, accepted, refused = as_ir(circuit), {}, {}
    targets = list(targets)
    if len({t.name for t in targets}) != len(targets):
        raise ValidationError("two targets have the same name")
    for t in targets:
        reasons = unmet_needs(c, t.capability, shots=shots)
        if not reasons:
            try:
                accepted[t.name] = t.prepare(c.copy()) if t.prepare else c.copy()
                continue
            except SansqritError as exc:
                reasons = [exc.message]
        refused[t.name] = reasons
    return {"accepted": accepted, "refused": refused, "shots": shots, "capabilities": {t.name: t.capability.snapshot()["digest"] for t in targets}}


def send_to_first(circuit: Any, targets: Iterable[RunTarget], *, shots: int = 1024) -> dict[str, Any]:
    """Send to the first target that can run the circuit. If none can, an error lists the reasons of each and nothing is sent.

    A target that accepts the circuit and then fails while sending raises its own error. No other target is tried, because the first may have got the job.
    """
    targets = list(targets)
    answer = negotiate(circuit, targets, shots=shots)
    for t in targets:
        if t.name in answer["accepted"]:
            return {"target": t.name, "answer": t.send(answer["accepted"][t.name], shots), "refused": answer["refused"], "shots": shots}
    raise FeatureNotAvailableError("no target can run this circuit: " + "; ".join(f"{k}: needs {', '.join(v)}" for k, v in answer["refused"].items()), details={"refused": answer["refused"]})


def ibm_target(client: Any, backend: str, **options: Any) -> RunTarget:
    """An IBM Quantum device as a target. ``client`` is an ``IBMQuantum``; the answer of ``send`` contains the job number."""
    from .ibm_a32 import to_ibm
    from .quantum.circuit_ir import INSTRUCTION_SET
    device = client.device(backend)
    can = ProviderCapability(device.name, "ibm-runtime", device.qubits, 100_000, device.max_shots, tuple(INSTRUCTION_SET), dynamic=device.conditions, symbolic=False, unitary=True, local=False)

    def prepare(c: CircuitIR) -> CircuitIR:
        to_ibm(c, device)  # raises for everything the device cannot take
        return c
    return RunTarget(device.name, can, lambda c, shots: client.submit(c, backend=device.name, shots=shots, **options), prepare)


# ------------------------------------------------------------------ one job, several backends
def _sansqrit(engine: str) -> Callable[[CircuitIR, int, int], dict[str, int]]:
    def run(c: CircuitIR, shots: int, seed: int) -> dict[str, int]:
        from .planner_a31 import execute
        return execute(c, "counts", engine=engine, shots=shots, seed=seed).value
    return run


def _other(name: str) -> Callable[[CircuitIR, int, int], dict[str, int]]:
    def run(c: CircuitIR, shots: int, seed: int) -> dict[str, int]:
        from . import sdk_a21
        return (sdk_a21.run_braket_local(c, shots=shots) if name == "run_braket_local" else getattr(sdk_a21, name)(c, shots=shots, seed=seed))["counts"]
    return run


REPLAY_BACKENDS: dict[str, Callable[[CircuitIR, int, int], dict[str, int]]] = {
    **{e: _sansqrit(e) for e in ("dense", "basis", "stabilizer", "factor", "diagram")}, "aer": _other("run_aer"), "cirq": _other("run_cirq"), "braket": _other("run_braket_local"), "stim": _other("run_stim")}


def pack_job(circuit: Any, *, shots: int = 1024, seed: int = 0, name: str = "job") -> dict[str, Any]:
    """A job as plain data that any supported backend can run: circuit, shots, seed and a checksum. Store it with ``json.dumps``."""
    from .interop import as_ir
    c = as_ir(circuit).copy()
    if not c.is_bound() or type(shots) is not int or not 1 <= shots <= 1_000_000 or type(seed) is not int or not 0 <= seed < 1 << 31 or not isinstance(name, str) or not 1 <= len(name) <= 100:
        raise ValidationError("a job needs a circuit with all values, 1 to 1,000,000 shots, a seed from 0 and a name")
    if not any(i.name == "measure" for i in c):
        c.n_clbits = max(c.n_clbits, c.n_qubits)
        c.measure(list(range(c.n_qubits)), list(range(c.n_qubits)))
    body = {"schema": "sansqrit.job/1", "name": name, "circuit": json.loads(c.to_json()), "shots": shots, "seed": seed}
    return {**body, "sha256": _digest(body)}


def _same_source(a: Mapping[str, int], b: Mapping[str, int]) -> float:
    """Chance of a difference at least this large if both counts come from one distribution (chi-square, rare results together)."""
    from scipy.stats import chi2
    keys = sorted(set(a) | set(b), key=lambda k: -(a.get(k, 0) + b.get(k, 0)))
    na, nb = sum(a.values()), sum(b.values())
    rows, rest = [], [0, 0]
    for k in keys:
        x, y = a.get(k, 0), b.get(k, 0)
        if min(na, nb) * (x + y) / (na + nb) >= 5:
            rows.append((x, y))
        else:
            rest = [rest[0] + x, rest[1] + y]
    if sum(rest):
        rows.append(tuple(rest))
    if len(rows) < 2:
        return 1.0
    t = np.array(rows, float)
    want = np.outer(t.sum(1), t.sum(0)) / t.sum()
    return float(chi2.sf(((t - want) ** 2 / want).sum(), len(rows) - 1))


def replay_job(job: Mapping[str, Any], backends: Sequence[str], *, limit: float = 1e-6) -> dict[str, Any]:
    """Run a packed job on each backend and compare the counts in pairs.

    ``agree`` is true if at least two backends ran it and no pair differs more than chance explains (``limit`` is the smallest accepted chance).
    A backend that is not installed or cannot run the circuit is listed in ``refused`` with its reason.
    """
    body = {k: v for k, v in job.items() if k != "sha256"} if isinstance(job, Mapping) else {}
    if body.get("schema") != "sansqrit.job/1" or job.get("sha256") != _digest(body):
        raise ValidationError("this is not a packed job, or it was changed after packing")
    unknown = [b for b in backends if b not in REPLAY_BACKENDS]
    if unknown or len(set(backends)) != len(backends) or not backends or not 0 < limit < 0.5:
        raise ValidationError(f"name backends from {', '.join(REPLAY_BACKENDS)}, each once")
    circuit, counts, refused = CircuitIR.from_dict(body["circuit"]), {}, {}
    for b in backends:
        try:
            got = {k: int(v) for k, v in REPLAY_BACKENDS[b](circuit.copy(), body["shots"], body["seed"]).items() if v}
        except SansqritError as exc:
            refused[b] = exc.message
            continue
        if sum(got.values()) != body["shots"] or any(len(k) != circuit.n_clbits for k in got):
            raise VerificationError(f"{b} returned counts that do not fit the job")
        counts[b] = got
    ran = list(counts)
    chance = {f"{a} / {b}": _same_source(counts[a], counts[b]) for k, a in enumerate(ran) for b in ran[k + 1:]}
    return {"job": job["sha256"], "counts": counts, "refused": refused, "chance": chance, "agree": bool(chance) and min(chance.values()) > limit}


# ------------------------------------------------------------------ the queue of a device
_FUNCTION = "devices.emulate"
#: what may follow each state of a job
TRANSITIONS = {"queued": ("running", "cancelled"), "running": ("done", "failed", "queued", "cancelled"), "failed": ("queued",), "done": (), "cancelled": ()}
_EVENTS = {"submitted": "queued", "started": "running", "retry": "queued", "requeued": "queued", "done": "done", "dead": "failed", "cancelled": "cancelled"}


def device_run(circuit: Any, device: DeviceRecord, *, shots: int = 1024, seed: int = 0, max_age_seconds: float = 86400.0) -> dict[str, Any]:
    """Run the model of a device and return a document with counts, 95% intervals, the exact values of the model and of a perfect device, and a checksum.

    The gate ``I`` is a wait: a circuit that contains it is translated for the device without being simplified.
    """
    from .interop import as_ir
    from .qec_a9 import wilson
    c = as_ir(circuit)
    if type(shots) is not int or not 1 <= shots <= 1_000_000 or type(seed) is not int or not 0 <= seed < 1 << 31:
        raise ValidationError("give 1 to 1,000,000 shots and a seed from 0")
    if any(i.name == "I" for i in c):  # I is a wait on purpose; the optimizer would remove it
        r = emulate_device(device.profile.compile(c, optimize=False).circuit, device, max_age_seconds=max_age_seconds, compile=False)
    else:
        r = emulate_device(c, device, max_age_seconds=max_age_seconds)
    keys = sorted(r["probabilities"])
    p = np.array([r["probabilities"][k] for k in keys])
    drawn = np.random.default_rng(seed).multinomial(shots, p / p.sum())
    wires = {b: q for i in c if i.name == "measure" for q, b in zip(i.qubits, i.clbits)} or {q: q for q in range(c.n_qubits)}
    gates = CircuitIR(c.n_qubits, 0, [i for i in c if i.is_gate])
    ideal: dict[str, float] = {}
    for key, v in gates.probabilities().items():
        k = "".join(key[c.n_qubits - 1 - wires[b]] if b in wires else "0" for b in reversed(range(len(keys[0]))))
        ideal[k] = ideal.get(k, 0.0) + v
    rows = [{"bits": k, "count": int(n), "share": n / shots, "interval": list(wilson(int(n), shots)), "model": float(x / p.sum()), "perfect": ideal.get(k, 0.0)} for k, n, x in zip(keys, drawn, p)]
    body = {"schema": "sansqrit.device-run/1", "device": device.manifest(), "circuit": json.loads(c.to_json()), "shots": shots, "seed": seed, "results": rows, "confidence": 0.95,
            "duration_seconds": r["duration_seconds"], "operations": r["operations"], "scope": r["scope"]}
    return {**body, "sha256": _digest(body)}


class _EmulateDevice(DecisionFunction):
    manifest = FunctionManifest(name=_FUNCTION, version="1.0.0", title="Run a device model", description="Run a circuit on the model of a device and return counts with intervals.", domain="devices",
                                inputs=(ParameterSpec("circuit", "dict"), ParameterSpec("device", "dict"), ParameterSpec("shots", "int"), ParameterSpec("max_age_seconds", "float")))

    def plan(self, inputs, request):
        return Plan(function=_FUNCTION, function_version="1.0.0", mode=ExecutionMode.CLASSICAL, solver="density matrix", baseline_solver=None)

    def execute(self, inputs, request, plan):
        out = device_run(CircuitIR.from_dict(inputs["circuit"]), DeviceRecord.from_manifest(inputs["device"]), shots=inputs["shots"], seed=request.seed or 0, max_age_seconds=inputs["max_age_seconds"])
        return Result(function=_FUNCTION, status="ok", solution=out, feasible=True)


def register() -> None:
    """Make the device function known in this process. Only the queue and its workers call this."""
    if _FUNCTION not in REGISTRY.names():
        REGISTRY.register(_EmulateDevice())


class _DeviceJobs(JobQueue):
    def _may_start(self) -> bool:
        db = self.state._conn
        return bool(db.execute("SELECT online FROM device").fetchone()[0]) and not db.execute("SELECT COUNT(*) FROM queue WHERE state = 'leased'").fetchone()[0]


class DeviceQueue:
    """Jobs for the model of one device: one at a time, in the order of arrival, each in its own process.

    The file keeps jobs and results when the program ends. ``pause`` takes the device out of service; waiting jobs stay in the queue.
    With ``device=None`` every job brings its own device.
    """

    def __init__(self, path: str | os.PathLike, device: DeviceRecord | None, *, seconds: float = 300.0, max_waiting: int = 1000, max_age_seconds: float = 86400.0):
        if not (device is None or isinstance(device, DeviceRecord)) or type(max_waiting) is not int or max_waiting < 1:
            raise ValidationError("a queue needs a DeviceRecord and room for at least one job")
        register()
        self.device, self.seconds, self.max_waiting, self.max_age_seconds = device, float(seconds), max_waiting, max_age_seconds
        self._queue = _DeviceJobs(path, imports=("sansqrit.devices_a32:register",))
        self.database = db = self._queue.state
        mine = device.manifest()["sha256"] if device else ""
        with db._write():
            db._conn.execute("CREATE TABLE IF NOT EXISTS device (only_row INTEGER PRIMARY KEY CHECK (only_row = 1), sha256 TEXT NOT NULL, online INTEGER NOT NULL)")
            db._conn.execute("INSERT OR IGNORE INTO device VALUES (1, ?, 1)", (mine,))
            row = db._conn.execute("SELECT sha256 FROM device").fetchone()
        if row["sha256"] != mine:
            db.close()
            raise ValidationError("this file belongs to another device, or to another calibration of it", remediation="Use a new file for a new calibration, so that every result keeps its device.")

    def close(self) -> None:
        self._queue.state.close()

    def __enter__(self) -> "DeviceQueue":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _one(self, sql: str, *values: Any) -> Any:
        with self._queue.state._lock:
            return self._queue.state._conn.execute(sql, values).fetchone()[0]

    @property
    def online(self) -> bool:
        return bool(self._one("SELECT online FROM device"))

    def pause(self) -> None:
        """No new job starts. A running one is finished."""
        with self._queue.state._write():
            self._queue.state._conn.execute("UPDATE device SET online = 0")

    def resume(self) -> None:
        with self._queue.state._write():
            self._queue.state._conn.execute("UPDATE device SET online = 1")

    def submit(self, circuit: Any, *, shots: int = 1024, seed: int = 0, key: str | None = None, device: DeviceRecord | None = None) -> str:
        """Check the circuit, put it into the queue and return its number. The same ``key`` and job give the same number again."""
        from .interop import as_ir
        c = as_ir(circuit)
        if (device is None) == (self.device is None):
            raise ValidationError("this queue has its own device" if self.device else "give the device of this job")
        device = device or self.device
        if c.n_qubits > device.profile.qubits:
            require_device(c, device.profile)
        if not c.is_bound():
            raise ValidationError("give every parameter a value first")
        if type(shots) is not int or not 1 <= shots <= 1_000_000:
            raise ValidationError("give 1 to 1,000,000 shots")
        if self._one("SELECT COUNT(*) FROM queue WHERE state = 'waiting'") >= self.max_waiting:
            raise ResourceLimitExceeded(f"{self.max_waiting} jobs are waiting already")
        return self._queue.submit(_FUNCTION, {"circuit": json.loads(c.to_json()), "device": device.manifest(), "shots": shots, "max_age_seconds": self.max_age_seconds}, key=key, timeout=self.seconds, max_attempts=2, seed=seed)

    def status(self, job: str) -> dict[str, Any]:
        """State, place in the queue (1 is next), error, and every change of state with its time."""
        s = self._queue.status(job)
        history = [{"state": _EVENTS[e["event"]], "at": e["at"]} for e in s["events"] if e["event"] in _EVENTS]
        check_history([h["state"] for h in history])
        state = history[-1]["state"]
        place = 1 + self._one("SELECT COUNT(*) FROM queue WHERE state = 'waiting' AND seq < (SELECT seq FROM queue WHERE id = ?)", job) if state == "queued" else None
        return {"job": job, "state": state, "place": place, "history": history, "attempts": s["attempts"], "error": s["error"] if state == "failed" else None}

    def cancel(self, job: str) -> dict[str, Any]:
        """Take a waiting job out of the queue, or stop a running one. Its process is ended by the worker, usually within a second."""
        self._queue.cancel(job)
        return self.status(job)

    def result(self, job: str) -> dict[str, Any]:
        """The document of ``device_run``, after its checksum was compared."""
        out = self._queue.result(job).solution
        if out["sha256"] != _digest({k: v for k, v in out.items() if k != "sha256"}):
            raise VerificationError("the stored result was changed")
        return out

    def work_one(self) -> dict[str, Any] | None:
        """Run the next job if the device is online and free. Returns its new status, or None."""
        done = self._queue.work_one()
        return None if done is None else self.status(done["id"])

    def work(self) -> int:
        """Run waiting jobs until none is ready. Returns how many runs were made."""
        count = 0
        while self.work_one() is not None:
            count += 1
        return count


def check_history(states: Sequence[str]) -> None:
    """Raise unless a job may go through these states in this order."""
    if not states or states[0] != "queued":
        raise JobStateError("a job starts in the queue")
    for a, b in zip(states, states[1:]):
        if b not in TRANSITIONS[a]:
            raise JobStateError(f"a job cannot go from {a} to {b}")


__all__ = ["device_findings", "require_device", "route_for", "RunTarget", "unmet_needs", "negotiate", "send_to_first", "ibm_target", "REPLAY_BACKENDS", "pack_job", "replay_job",
           "TRANSITIONS", "check_history", "device_run", "DeviceQueue"]
