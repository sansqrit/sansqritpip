"""The device lab of the local service: set up the model of a device, choose a circuit, run it, and keep every run with its uncertainty.

    POST /v1/lab/runs   {"device": {"qubits": 3, "links": "line", "t1_us": 100, "t2_us": 80, "one_qubit_error": 0.0003, "two_qubit_error": 0.01,
                                    "reads_1_for_0": 0.01, "reads_0_for_1": 0.02},
                         "circuit": {"preset": "ghz"}, "shots": 2000, "seed": 0}

The circuit can also be a compiled program: ``{"file": "bell.sq", "version": 1}``. All values describe an invented device; nothing here is a measurement of a real one.
"""
from __future__ import annotations

import math
import os
import threading
import time
from typing import Any, Callable

from .device_a24 import MAX_EMULATED_QUBITS, DeviceRecord
from .device_profile import DeviceProfile
from .devices_a32 import DeviceQueue
from .errors import ValidationError
from .quantum.circuit_ir import CircuitIR

#: name: (smallest, largest, value on the page)
CONTROLS: dict[str, tuple[float, float, float]] = {
    "t1_us": (1.0, 1e6, 100.0), "t2_us": (1.0, 2e6, 80.0), "one_qubit_error": (0.0, 0.5, 0.0003), "two_qubit_error": (0.0, 0.7, 0.01), "reads_1_for_0": (0.0, 0.5, 0.01), "reads_0_for_1": (0.0, 0.5, 0.02)}
LINKS: dict[str, Callable[[int], list[tuple[int, int]]]] = {
    "line": lambda n: [(q, q + 1) for q in range(n - 1)], "ring": lambda n: [(q, q + 1) for q in range(n - 1)] + ([(n - 1, 0)] if n > 2 else []), "all": lambda n: [(a, b) for a in range(n) for b in range(a + 1, n)]}


def _number(value: Any, low: float, high: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
        raise ValidationError(f"{what} must be a number from {low:g} to {high:g}")
    return float(value)


def _whole(value: Any, low: int, high: int, what: str) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValidationError(f"{what} must be a whole number from {low} to {high}")
    return value


def lab_device(settings: Any) -> DeviceRecord:
    """A synthetic device from the values of the page. Missing values get the ones shown there."""
    if not isinstance(settings, dict) or set(settings) - {"qubits", "links", *CONTROLS}:
        raise ValidationError(f"a device has qubits, links, {', '.join(CONTROLS)}")
    n = _whole(settings.get("qubits", 3), 1, MAX_EMULATED_QUBITS, "qubits")
    v = {k: _number(settings.get(k, shown), low, high, k) for k, (low, high, shown) in CONTROLS.items()}
    if settings.get("links", "line") not in LINKS:
        raise ValidationError(f"links must be one of {', '.join(LINKS)}")
    if v["t2_us"] > 2 * v["t1_us"]:
        raise ValidationError("t2_us cannot be more than twice t1_us")
    durations = {"Rz": 1e-12, "SX": 3e-8, "X": 3e-8, "I": 1e-6, "CNOT": 3e-7}  # Rz only changes the phase of the next pulse
    profile = DeviceProfile("lab device", n, tuple(durations), tuple(LINKS[settings.get("links", "line")](n)), durations, (v["t1_us"] * 1e-6,) * n, (v["t2_us"] * 1e-6,) * n,
                            {"SX": v["one_qubit_error"], "X": v["one_qubit_error"], "CNOT": v["two_qubit_error"]})
    return DeviceRecord("device lab", "1", profile, ((v["reads_1_for_0"], v["reads_0_for_1"]),) * n)


def lab_circuit(settings: Any, qubits: int) -> CircuitIR:
    """``ghz``: all qubits 0 or all 1. ``fourier``: a Fourier transform and back, which gives 1 on a perfect device. ``wait``: one qubit loses its phase for ``wait_us``."""
    if not isinstance(settings, dict) or set(settings) - {"preset", "wait_us"}:
        raise ValidationError("a circuit has preset, or file and version")
    c = CircuitIR(qubits, qubits, name=str(settings.get("preset")))
    match settings.get("preset"):
        case "ghz":
            c.h(0)
            for q in range(qubits - 1):
                c.cx(q, q + 1)
        case "fourier":
            one = CircuitIR(qubits)
            for q in reversed(range(qubits)):
                one.h(q)
                for k in range(q):
                    one.append("CP", [k, q], [math.pi / 2 ** (q - k)])
            c.x(0)
            c = c.compose(one).barrier(*range(qubits)).compose(one.inverse())
        case "wait":
            c.h(0)
            for _ in range(_whole(settings.get("wait_us", 20), 0, 200, "wait_us")):
                c.append("I", [0])
            c.h(0)
        case _:
            raise ValidationError("preset must be ghz, fourier or wait")
    return c.measure(list(range(qubits)), list(range(qubits)))


class DeviceLab:
    """Runs of the lab in one file, worked off by one thread. Every run keeps its device, circuit, seed and results."""

    def __init__(self, path: str | os.PathLike, *, max_waiting: int = 50):
        self.queue = DeviceQueue(path, None, max_waiting=max_waiting)
        db = self.queue.database
        with db._write():
            db._conn.execute("CREATE TABLE IF NOT EXISTS lab_runs (job TEXT PRIMARY KEY, circuit TEXT NOT NULL, qubits INTEGER NOT NULL, shots INTEGER NOT NULL, at REAL NOT NULL)")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def _work(self) -> None:
        while not self._stop.is_set():
            if self.queue.work_one() is None:
                self._stop.wait(0.05)

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        self.queue.close()

    def submit(self, body: Any, document: Callable[[str, int], dict[str, Any]] | None = None) -> dict[str, Any]:
        if not isinstance(body, dict) or set(body) - {"device", "circuit", "shots", "seed"} or not isinstance(body.get("circuit"), dict):
            raise ValidationError("a run has device, circuit, shots and seed")
        device, wanted = lab_device(body.get("device", {})), body["circuit"]
        if "file" in wanted:
            if set(wanted) != {"file", "version"} or not isinstance(wanted["file"], str) or type(wanted["version"]) is not int or document is None:
                raise ValidationError("a program is given by file and version")
            circuit, name = CircuitIR.from_dict(document(wanted["file"], wanted["version"])["circuit"]), f"{wanted['file']}, version {wanted['version']}"
        else:
            circuit = lab_circuit(wanted, device.profile.qubits)
            name = circuit.name
        shots = _whole(body.get("shots", 1000), 1, 1_000_000, "shots")
        job = self.queue.submit(circuit, shots=shots, seed=_whole(body.get("seed", 0), 0, (1 << 31) - 1, "seed"), device=device)
        db = self.queue.database
        with db._write():
            db._conn.execute("INSERT OR IGNORE INTO lab_runs VALUES (?,?,?,?,?)", (job, name, device.profile.qubits, shots, time.time()))
        return self.run(job)

    def _rows(self, more: str = "", *values: Any) -> list[dict[str, Any]]:
        db = self.queue.database
        with db._lock:
            return [dict(r) for r in db._conn.execute("SELECT * FROM lab_runs " + more, values).fetchall()]

    def run(self, job: str) -> dict[str, Any]:
        row = self._rows("WHERE job = ?", job)
        if not row:
            raise KeyError(job)
        s = self.queue.status(job)
        return {**row[0], "state": s["state"], "place": s["place"], "error": s["error"], "history": s["history"]}

    def use(self, method: str, parts: tuple[str, ...], body: Any = None, document: Any = None) -> dict[str, Any]:
        """The calls of the page."""
        match (method, *parts):
            case ("POST",):
                return self.submit(body, document)
            case ("GET",):
                return {"runs": [{k: v for k, v in self.run(r["job"]).items() if k != "history"} for r in self._rows("ORDER BY at DESC LIMIT 50")]}
            case ("GET", job):
                out = self.run(job)
                return {**out, "result": self.queue.result(job)} if out["state"] == "done" else out
            case ("DELETE", job):
                self.run(job)
                self.queue.cancel(job)
                return self.run(job)
        raise KeyError


__all__ = ["CONTROLS", "lab_device", "lab_circuit", "DeviceLab"]
