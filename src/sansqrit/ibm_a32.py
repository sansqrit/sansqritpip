"""Run circuits on IBM Quantum computers with your own account.

    from sansqrit.ibm_a32 import IBMQuantum
    ibm = IBMQuantum()                              # key and instance from the environment or the saved account
    job = ibm.submit(circuit, shots=1024)["job"]    # least busy real device; returns as soon as IBM has accepted the job
    ibm.status(job)                                 # {"state": "queued", ...}
    await ibm.wait(job)                             # or ibm.result(job, timeout=600) without asyncio

It talks to the Qiskit Runtime REST API with the standard library alone. The circuit is placed on working qubits of the chosen
device, rewritten into its own gates and links, checked against the device description, and sent as OpenQASM 3 to the sampler.

The API key is read from ``IBM_QUANTUM_API_KEY`` or from the saved account, goes to IBM's sign-in address only, and is never part of
a job record, an error or a log line. A job uses quantum time of the account it runs on; ``max_seconds`` limits it.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import http.client
import io
import json
import math
import os
import re
import secrets
import sqlite3
import ssl
import threading
import time
import urllib.error
import urllib.request
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence
from urllib.parse import quote, urlencode, urlsplit

import numpy as np

from .errors import JobStateError, JobTimeoutError, SansqritError, SecurityError, UnboundParameterError, ValidationError
from .quantum.circuit_ir import CircuitIR

API_VERSION = "2026-04-15"
SIGN_IN = "https://iam.cloud.ibm.com/identity/token"
KEY_VARIABLE, INSTANCE_VARIABLE = "IBM_QUANTUM_API_KEY", "IBM_QUANTUM_INSTANCE_CRN"
_GATES = {"cz": "CZ", "ecr": "ECR", "cx": "CNOT", "rz": "Rz", "sx": "SX", "x": "X", "id": "I"}
_NAMES = {v: k for k, v in _GATES.items()}
_PAIRS = ("cz", "ecr", "cx")
_AGAIN = {500, 502, 503, 504, 520, 521, 522, 523, 524}
_MAX_ANSWER = 256 << 20
_CRN = re.compile(r"crn:v1:[a-z0-9-]+:[a-z0-9-]+:quantum-computing:([a-z]{2}-[a-z]{2,12}(?:-\d)?):a/[0-9A-Za-z]{1,64}:[0-9A-Za-z-]{1,64}::")
_JOB = re.compile(r"[A-Za-z0-9_-]{1,100}")


# ------------------------------------------------------------------ errors
class IBMQuantumError(SansqritError):
    """IBM Quantum refused a request or answered in an unexpected way. ``details`` has IBM's code if there is one."""
    code = "SQ-710"
    default_remediation = "See details['ibm_code'] and https://quantum.cloud.ibm.com/docs/en/guides/errors."


class IBMCredentialsError(IBMQuantumError):
    """The API key or the instance is missing, wrong, or not allowed to do this."""
    code = "SQ-711"
    default_remediation = "Create a key at https://cloud.ibm.com/iam/apikeys, copy the instance CRN from https://quantum.cloud.ibm.com/instances and save both again."


class IBMProgramError(IBMQuantumError):
    """The circuit does not fit the device, or IBM could not read or run it."""
    code = "SQ-712"
    default_remediation = "Choose a device with enough qubits, or simplify the circuit; to_ibm(...) shows the program that would be sent."


class IBMLimitError(IBMQuantumError):
    """The account has used its quantum time, has too many jobs waiting, or asked too often."""
    code = "SQ-713"
    default_remediation = "Wait, or raise the limit of the instance in the IBM Quantum dashboard."


class IBMUnavailableError(IBMQuantumError):
    """IBM Quantum could not be reached or is out of order."""
    code = "SQ-714"
    default_remediation = "Check the connection and https://quantum.cloud.ibm.com, then try again."


class IBMQueueTimeout(IBMQuantumError, JobTimeoutError):
    """The job did not finish in the time you gave it. It is still at IBM: ask for it later or cancel it."""
    code = "SQ-715"
    default_remediation = "The job goes on at IBM. Call result(job) later, or cancel(job)."


_CREDENTIAL_CODES = {1200, 1201, 1219}
_LIMIT_CODES = {1202, 1218, 1250, 4317}
_PROGRAM_CODES = {1506, 1515, 1517, 1519, 1520, 1524, 1525, 1553, 7000, 7001}


# ------------------------------------------------------------------ the saved account
def _crypt(data: bytes, protect: bool) -> bytes:
    """Windows data protection: only the same Windows user on the same computer can read the result."""
    import ctypes
    from ctypes import wintypes

    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_char))]
    buffer = ctypes.create_string_buffer(data, len(data))
    given, out = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_char))), Blob()
    crypt32, kernel32 = ctypes.WinDLL("crypt32", use_last_error=True), ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    call.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    if not call(ctypes.byref(given), None, None, None, None, 1, ctypes.byref(out)):  # 1: never open a window
        raise OSError(ctypes.get_last_error(), "Windows data protection failed")
    try:
        return ctypes.string_at(out.data, out.size)
    finally:
        kernel32.LocalFree(ctypes.cast(out.data, ctypes.c_void_p))


def check_account(api_key: Any, instance: Any) -> tuple[str, str]:
    """The key and the instance without surrounding spaces, or an error that says what is wrong with their form. The key is not repeated."""
    if not isinstance(api_key, str) or not re.fullmatch(r"[\x21-\x7e]{20,256}", api_key.strip()):
        raise IBMCredentialsError("the API key must be one word of 20 to 256 characters; copy it again from IBM Cloud")
    if not isinstance(instance, str) or not _CRN.fullmatch(instance.strip()):
        raise IBMCredentialsError("the instance must be a CRN such as crn:v1:bluemix:public:quantum-computing:us-east:a/...:...::")
    return api_key.strip(), instance.strip()


class IBMAccount:
    """The saved API key and instance: one account, kept in a file of the user until it is replaced or deleted.

    On Windows the key is encrypted for the Windows user. On other systems the file is readable by its owner only and the key in
    it is not encrypted; ``describe()["protection"]`` says which of the two applies.
    """

    def __init__(self, path: str | os.PathLike | None = None):
        if path is None:
            from .jobs.store import sansqrit_home
            path = sansqrit_home() / "ibm_quantum.json"
        self.path = Path(path)

    def save(self, api_key: str, instance: str) -> dict[str, Any]:
        """Store the account and replace the previous one. The answer describes it without the key."""
        api_key, instance = check_account(api_key, instance)
        windows = os.name == "nt"
        raw = _crypt(api_key.encode(), True) if windows else api_key.encode()
        document = {"schema": "sansqrit.ibm-account/1", "instance": instance, "key": base64.b64encode(raw).decode(), "ends_in": api_key[-4:],
                    "protection": "windows user encryption" if windows else "file permissions", "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        new = self.path.with_name(f"{self.path.name}.{secrets.token_hex(6)}.new")
        try:
            with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as f:
                json.dump(document, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(new, self.path)
        finally:
            new.unlink(missing_ok=True)
        return self.describe()

    def _read(self) -> dict[str, Any] | None:
        try:
            if os.name != "nt" and self.path.stat().st_mode & 0o077:
                raise SecurityError("other users can read the saved IBM Quantum account", remediation=f"Run chmod 600 on {self.path.name}, or save the account again.")
            d = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except ValueError:
            d = None
        if not isinstance(d, dict) or d.get("schema") != "sansqrit.ibm-account/1" or not all(isinstance(d.get(k), str) for k in ("instance", "key", "ends_in", "protection", "saved_at")):
            raise IBMCredentialsError("the saved IBM Quantum account is damaged; save it again")
        return d

    def load(self) -> tuple[str, str] | None:
        """Key and instance, or None if nothing is saved."""
        d = self._read()
        if d is None:
            return None
        try:
            raw = base64.b64decode(d["key"], validate=True)
            key = (_crypt(raw, False) if d["protection"] == "windows user encryption" else raw).decode()
        except (OSError, ValueError, AttributeError, ImportError):
            raise IBMCredentialsError("the saved IBM Quantum account belongs to another user or computer; save it again") from None
        return check_account(key, d["instance"])

    def describe(self) -> dict[str, Any]:
        """What is saved, without the key."""
        d = self._read()
        return {"saved": False} if d is None else {"saved": True, **{k: d[k] for k in ("instance", "ends_in", "protection", "saved_at")}, "region": _CRN.fullmatch(d["instance"])[1] if _CRN.fullmatch(d["instance"]) else None}

    def delete(self) -> bool:
        """Remove the saved account from this computer. The key itself stays valid until it is deleted at IBM Cloud."""
        try:
            self.path.unlink()
            return True
        except FileNotFoundError:
            return False


def find_account(account: IBMAccount | None = None) -> tuple[str, str, str]:
    """Key, instance and where they come from. Both environment variables together win over the saved account."""
    given = os.environ.get(KEY_VARIABLE, ""), os.environ.get(INSTANCE_VARIABLE, "")
    if all(given):
        return *check_account(*given), "environment"
    if any(given):
        raise IBMCredentialsError(f"set both {KEY_VARIABLE} and {INSTANCE_VARIABLE}, or neither")
    saved = (account or IBMAccount()).load()
    if saved is None:
        raise IBMCredentialsError("no IBM Quantum account is set up", remediation=f"Run 'sansqrit ibm save', use the admin page, or set {KEY_VARIABLE} and {INSTANCE_VARIABLE}.")
    return *saved, "saved account"


# ------------------------------------------------------------------ devices
@dataclass(frozen=True)
class IBMDevice:
    """What a program for a device may contain: its two-qubit gate, the links that work, and measured error rates."""

    name: str
    qubits: int
    pair: str
    links: Mapping[tuple[int, int], float | None]
    readout: Mapping[int, float | None]
    directed: bool = False
    max_shots: int = 100_000
    conditions: bool = True

    @classmethod
    def from_api(cls, configuration: Mapping[str, Any], properties: Mapping[str, Any] | None = None) -> "IBMDevice":
        """Read IBM's two device documents. Qubits and links that IBM reports as out of order are left out."""
        try:
            name, n, basis = configuration["backend_name"], configuration["n_qubits"], set(configuration["basis_gates"])
            pair = next((g for g in _PAIRS if g in basis), None)
            if not isinstance(name, str) or type(n) is not int or not 1 <= n <= 400:
                raise ValueError
            if pair is None or not {"rz", "sx", "x"} <= basis:
                raise IBMProgramError(f"{name} has the gates {', '.join(sorted(map(str, basis)))}; supported are rz, sx, x and one of cz, ecr, cx")
            own = next((g.get("coupling_map") for g in configuration.get("gates") or [] if g.get("name") == pair), None)
            links = {(int(a), int(b)) for a, b in own or configuration["coupling_map"] or []}
            bad, readout, errors = set(), {q: None for q in range(n)}, {}
            for q, rows in enumerate((properties or {}).get("qubits") or []):
                v = {r["name"]: r["value"] for r in rows}
                readout[q] = float(v["readout_error"]) if "readout_error" in v else None
                if v.get("operational", 1) == 0 or readout[q] is not None and not 0 <= readout[q] < 1:
                    bad.add(q)
            for g in (properties or {}).get("gates") or []:
                v, at = {r["name"]: r["value"] for r in g.get("parameters") or []}, tuple(g["qubits"])
                broken = v.get("operational", 1) == 0 or not 0 <= v.get("gate_error", 0) < 1
                if g["gate"] == pair and len(at) == 2:
                    errors[at] = math.inf if broken else float(v["gate_error"]) if "gate_error" in v else None
                elif g["gate"] in {"sx", "x"} and broken:
                    bad.update(at)
            directed = pair != "cz"
            keep = {}
            for a, b in sorted(links):
                e = errors.get((a, b), None if directed else errors.get((b, a)))
                if a != b and 0 <= a < n and 0 <= b < n and not {a, b} & bad and e != math.inf:
                    keep[a, b] = e
            if not directed:
                keep.update({(b, a): e for (a, b), e in list(keep.items()) if (b, a) not in links})
            allowed = configuration.get("supported_instructions")
            return cls(name, n, pair, keep, {q: e for q, e in readout.items() if q not in bad}, directed, int(configuration.get("max_shots") or 100_000), not allowed or "if_else" in allowed)
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            raise IBMQuantumError("the device description from IBM has an unexpected form") from None

    def cost(self, a: int, b: int) -> float:
        """Minus the logarithm of the chance that the link works; a typical value where IBM gives none."""
        e = self.links.get((a, b), self.links.get((b, a)))
        return -math.log1p(-(0.01 if e is None else min(e, 0.999)))

    def reading(self, q: int) -> float:
        e = self.readout.get(q)
        return -math.log1p(-(0.02 if e is None else min(e, 0.999)))

    def region(self, size: int) -> list[int]:
        """Connected working qubits with low error rates: grown from every link, best sum of errors wins."""
        near: dict[int, set[int]] = {}
        for a, b in self.links:
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
        need, best = max(2, size), None
        for a, b in sorted({(min(e), max(e)) for e in self.links}):
            chosen, total = {a, b}, self.cost(a, b) + self.reading(a) + self.reading(b)
            while len(chosen) < need:
                step = min(((self.cost(p, q) + self.reading(q), q) for p in chosen for q in near[p] - chosen), default=None)
                if step is None or best is not None and total >= best[0]:
                    break
                total, chosen = total + step[0], chosen | {step[1]}
            if len(chosen) == need and (best is None or total < best[0]):
                best = total, chosen
        if best is None:
            raise IBMProgramError(f"{self.name} has no connected group of {need} working qubits", details={"device": self.name, "qubits": size})
        return sorted(best[1])


def _angles(u: np.ndarray) -> tuple[float, float, float]:
    """(theta, phi, lam) of U3, up to global phase."""
    theta = 2 * math.atan2(abs(u[1, 0]), abs(u[0, 0]))
    if abs(u[0, 0]) < 1e-9:
        return math.pi, float(np.angle(u[1, 0])), float(np.angle(-u[0, 1]))
    if abs(u[1, 0]) < 1e-9:
        return 0.0, 0.0, float(np.angle(u[1, 1] / u[0, 0]))
    first = np.angle(u[0, 0])
    return theta, float(np.angle(u[1, 0]) - first), float(np.angle(-u[0, 1]) - first)


def _shortest(u: np.ndarray) -> list[tuple[str, tuple[float, ...]]]:
    """At most two SX for any one-qubit gate, one for a balanced one, none for a rotation about Z."""
    theta, phi, lam = _angles(u)
    if theta < 1e-9:
        row = [("Rz", phi + lam)]
    elif math.pi - theta < 1e-9:
        row = [("X", None), ("Rz", phi - lam + math.pi)]
    elif abs(theta - math.pi / 2) < 1e-9:
        row = [("Rz", lam - math.pi / 2), ("SX", None), ("Rz", phi + math.pi / 2)]
    else:
        row = [("Rz", lam), ("SX", None), ("Rz", theta + math.pi), ("SX", None), ("Rz", phi + math.pi)]
    out = []
    for name, a in row:
        a = None if a is None else math.remainder(a, 2 * math.pi)
        if a is None or abs(a) > 1e-12:
            out.append((name, () if a is None else (a,)))
    return out


def _merge(c: CircuitIR) -> CircuitIR:
    """Join neighbouring one-qubit gates. A rotation about Z directly before a measurement cannot change a result and is dropped."""
    from .synthesis_a22 import instruction_matrix
    out, waiting = CircuitIR(c.n_qubits, c.n_clbits), {}

    def flush(q, measured=False):
        row = _shortest(waiting.pop(q)) if q in waiting else []
        for name, params in row[:-1] if measured and row and row[-1][0] == "Rz" else row:
            out.append(name, [q], params)
    for i in c:
        if i.is_gate and i.condition is None and len(i.qubits) == 1:
            waiting[i.qubits[0]] = instruction_matrix(i) @ waiting.get(i.qubits[0], np.eye(2))
            continue
        for q in i.qubits:
            flush(q, i.name == "measure")
        out.append(i.name, i.qubits, i.params, clbits=i.clbits, condition=i.condition)
    for q in sorted(waiting):
        flush(q)
    return out


def to_ibm(circuit: Any, device: IBMDevice, *, seed: int = 0) -> dict[str, Any]:
    """The OpenQASM 3 program for a device: ``qasm``, the physical ``qubits`` of the circuit's qubits at the start and end, gate counts and the estimated success."""
    from .device_profile import DeviceProfile
    from .interop import as_ir
    from .pipeline_a30 import BLOCKS, REWRITE
    from .stack_a24 import DEFAULT, compile_stack
    c = as_ir(circuit)
    if not c.is_bound():
        raise UnboundParameterError("give every parameter a value before the circuit is sent to a device")
    if not any(i.name == "measure" for i in c):
        raise IBMProgramError("the circuit measures nothing, so a device has nothing to return", remediation="Add a measurement, for example circuit.measure([0, 1], [0, 1]).")
    if c.n_qubits > device.qubits:
        raise IBMProgramError(f"the circuit has {c.n_qubits} qubits and {device.name} has {device.qubits}")
    if any(i.condition for i in c) and not device.conditions:
        raise IBMProgramError(f"{device.name} does not run gates that depend on a measured bit")
    second, best = _GATES[device.pair], None
    basis = (second, "Rz", "SX", "X", "I")
    for spare in sorted({0, min(3, len(device.readout) - c.n_qubits)}):
        try:
            where = device.region(c.n_qubits + max(0, spare))
        except IBMProgramError:
            if best is None and spare == 0:
                raise
            continue
        at, n = {p: k for k, p in enumerate(where)}, len(where)
        inside = [(at[a], at[b]) for a, b in device.links if a in at and b in at]
        profile = DeviceProfile(device.name, n, basis, tuple(inside), dict.fromkeys(basis, 1e-7), (1e-4,) * n, (1e-4,) * n, directed=device.directed)
        for k in range(3 if len(c) <= 2000 else 1):
            r = compile_stack(c, profile, passes=(REWRITE, BLOCKS, REWRITE, *DEFAULT), seed=seed + k)
            native = _merge(r.circuit)
            loss = sum(device.cost(where[i.qubits[0]], where[i.qubits[1]]) if i.name == second else sum(device.reading(where[q]) for q in i.qubits) if i.name == "measure" else 2e-4 * (i.name in {"SX", "X"}) for i in native)
            if best is None or loss < best[0]:
                best = loss, native, where, r
    loss, native, where, r = best
    text = _program(native, where)
    check_isa(text, device)
    known = all(e is not None for e in device.links.values()) and all(e is not None for e in device.readout.values())
    counts = Counter(_NAMES.get(i.name, i.name) for i in native if i.name != "barrier" for _ in (i.qubits if i.name == "measure" else (0,)))
    return {"device": device.name, "qasm": text, "bits": c.n_clbits, "qubits": [where[p] for p in r.initial_layout], "final_qubits": [where[p] for p in r.final_layout],
            "gates": dict(sorted(counts.items())), "depth": native.depth(), "estimated_success": math.exp(-loss) if known else None}


def _program(c: CircuitIR, where: Sequence[int]) -> str:
    lines = ["OPENQASM 3.0;", 'include "stdgates.inc";', f"bit[{c.n_clbits}] c;"]
    for i in c:
        at = [f"${where[q]}" for q in i.qubits]
        if i.name == "measure":
            row = [f"c[{b}] = measure {q};" for q, b in zip(at, i.clbits)]
        elif i.name == "reset":
            row = [f"reset {q};" for q in at]
        elif i.name == "barrier":
            row = [f"barrier {', '.join(at)};"]
        else:
            row = [f"{_NAMES[i.name]}{'(' + ', '.join(repr(float(p)) for p in i.params) + ')' if i.params else ''} {', '.join(at)};"]
        lines += [f"if (c[{i.condition[0]}] == {i.condition[1]}) {{ {x} }}" for x in row] if i.condition else row
    return "\n".join(lines) + "\n"


def check_isa(text: str, device: IBMDevice) -> int:
    """Read a program again, independently of the writer, and refuse everything the device cannot run. Returns the number of operations."""
    lines = text.splitlines()
    head = re.fullmatch(r"bit\[(\d{1,6})\] c;", lines[2]) if len(lines) > 2 else None
    if head is None or lines[:2] != ["OPENQASM 3.0;", 'include "stdgates.inc";']:
        raise IBMProgramError("the program must start with OPENQASM 3.0, stdgates.inc and one register c")
    bits, number = int(head[1]), r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?"

    def wrong(k, why):
        raise IBMProgramError(f"line {k} of the OpenQASM program {why}", details={"line": k, "text": lines[k - 1][:200], "device": device.name})
    for k, line in enumerate(lines[3:], 4):
        inner = re.fullmatch(r"if \(c\[(\d+)\] == [01]\) \{ (.*) \}", line)
        if inner:
            if not device.conditions:
                wrong(k, "depends on a measured bit, which the device does not support")
            if int(inner[1]) >= bits:
                wrong(k, "uses a bit that does not exist")
            line = inner[2]
        m = re.fullmatch(r"c\[(\d+)\] = measure \$(\d+);", line)
        if m:
            operands, name = [int(m[2])], "measure"
            if int(m[1]) >= bits:
                wrong(k, "uses a bit that does not exist")
        else:
            m = re.fullmatch(rf"([a-z]+)(?:\(({number})\))? (\$\d+(?:, \$\d+)*);", line)
            if not m:
                wrong(k, "is not a native operation")
            name, operands = m[1], [int(q[1:]) for q in m[3].split(", ")]
            if (m[2] is not None) != (name == "rz"):
                wrong(k, "has a wrong number of angles")
            if name not in {"rz", "sx", "x", "id", "reset", "barrier", device.pair}:
                wrong(k, f"uses {name}, which {device.name} does not have")
            if name != "barrier" and len(operands) != (2 if name == device.pair else 1):
                wrong(k, "has a wrong number of qubits")
        if len(set(operands)) != len(operands) or any(q not in device.readout for q in operands):
            wrong(k, "uses a qubit that is out of order, missing or repeated")
        if name == device.pair and tuple(operands) not in device.links:
            wrong(k, "joins two qubits without a link")
    return len(lines) - 3


# ------------------------------------------------------------------ results
def _unpack(value: Any) -> np.ndarray:
    """The array inside IBM's typed JSON: base64, zlib, NumPy file."""
    if isinstance(value, Mapping) and value.get("__type__") == "ndarray":
        stream = zlib.decompressobj()
        data = stream.decompress(base64.b64decode(value["__value__"], validate=True), _MAX_ANSWER)
        if stream.unconsumed_tail:
            raise ValueError("too large")
        return np.load(io.BytesIO(data), allow_pickle=False)
    raise ValueError("not an array")


def _register(value: Any, bits: int | None) -> dict[str, Any]:
    """Counts of one classical register. The highest bit is on the left, as in every other count of this package."""
    if isinstance(value, Mapping) and value.get("__type__") == "BitArray":
        inner = value["__value__"]
        bits, a = int(inner["num_bits"]), _unpack(inner["array"])
        if a.dtype != np.uint8 or a.ndim < 2 or a.shape[-1] != (bits + 7) // 8:
            raise ValueError
        seen = Counter(int.from_bytes(row.tobytes(), "big") for row in a.reshape(-1, a.shape[-1]))
    elif isinstance(value, Mapping) and isinstance(value.get("samples"), list):
        seen = Counter(int(x, 16) if isinstance(x, str) and re.fullmatch(r"0x[0-9a-fA-F]+", x) else -1 for x in value["samples"])
        bits = int(value["num_bits"]) if type(value.get("num_bits")) is int else bits
    elif isinstance(value, Mapping) and value.get("dtype") in {"bool", "u8"} and isinstance(value.get("data"), str):
        shape, raw = [int(x) for x in value["shape"]], np.frombuffer(base64.b64decode(value["data"], validate=True), dtype=np.uint8)
        size = math.prod(shape)
        a = (np.unpackbits(raw, bitorder="little")[:size] if value["dtype"] == "bool" else raw).reshape(shape)
        if len(shape) < 2 or a.max(initial=0) > 1:
            raise ValueError
        bits = shape[-1]
        seen = Counter(sum(int(b) << k for k, b in enumerate(row)) for row in a.reshape(-1, bits))
    else:
        raise ValueError
    if bits is None:
        bits = max(1, max(seen, default=0).bit_length())
    if bits < 1 or any(v < 0 or v >> bits for v in seen):
        raise ValueError
    return {"bits": bits, "counts": {format(v, f"0{bits}b"): k for v, k in sorted(seen.items())}}


def parse_results(document: Any, bits: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """Clean counts from the answer of IBM's sampler, one entry per circuit: ``{"shots", "counts", "registers"}``.

    ``counts`` is there if the circuit has one register. ``bits`` gives the register length of each circuit, which the plain hexadecimal
    form does not contain. A form that is not known is refused; nothing is guessed.
    """
    def plain(x):
        while isinstance(x, Mapping) and x.get("__type__") in {"PrimitiveResult", "SamplerPubResult", "PubResult", "DataBin"}:
            x = x["__value__"]
        return x
    try:
        top = plain(document)
        rows = next(top[k] for k in ("results", "pub_results", "data") if isinstance(top.get(k), list))
        if bits is not None and len(bits) != len(rows):
            raise ValueError
        out = []
        for k, row in enumerate(rows):
            row = plain(row)
            data = plain(row["data"] if "data" in row else row["results"])
            data = data.get("fields", data)
            registers = {str(name): _register(v, bits[k] if bits is not None else None) for name, v in data.items()}
            shots = {sum(r["counts"].values()) for r in registers.values()}
            if len(shots) != 1:
                raise ValueError
            out.append({"shots": shots.pop(), **({"counts": next(iter(registers.values()))["counts"]} if len(registers) == 1 else {}), "registers": registers})
        return out
    except (KeyError, TypeError, ValueError, AttributeError, StopIteration, OverflowError, EOFError, zlib.error, binascii.Error):
        raise IBMQuantumError("the results from IBM have an unexpected form", remediation="raw_result(job) returns them as they came; please report the form.") from None


# ------------------------------------------------------------------ the connection
#: what IBM can do against errors while a job runs, with the names of its sampler options
SUPPRESSION: dict[str, dict[str, Any]] = {"decoupling": {"dynamical_decoupling": {"enable": True, "sequence_type": "XY4"}}, "twirling": {"twirling": {"enable_gates": True, "enable_measure": True}}}


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):
        return None  # a redirect would carry the token to another address


_STATES = {"queued": "queued", "initializing": "queued", "validating": "queued", "running": "running", "completed": "done", "done": "done", "cancelled": "cancelled", "failed": "failed", "error": "failed",
           "cancelled - ran too long": "failed"}
_FINAL = {"done", "failed", "cancelled"}
_TABLE = """CREATE TABLE IF NOT EXISTS ibm_jobs (tag TEXT PRIMARY KEY, job TEXT UNIQUE, instance TEXT NOT NULL, name TEXT NOT NULL, device TEXT NOT NULL, shots INTEGER NOT NULL,
programs TEXT NOT NULL, at TEXT NOT NULL, state TEXT NOT NULL, detail TEXT, result TEXT)"""


class IBMQuantum:
    """A connection to one IBM Quantum instance. It may be used from several threads.

    Without arguments it uses the environment or the saved account. ``jobs`` is the file that remembers the submitted jobs. ``sign_in`` and
    ``api`` replace IBM's addresses, for tests against a server on this computer.
    """

    def __init__(self, api_key: str | None = None, instance: str | None = None, *, account: IBMAccount | None = None, jobs: str | os.PathLike | None = None,
                 sign_in: str = SIGN_IN, api: str | None = None, timeout: float = 30.0, sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic):
        if (api_key is None) != (instance is None):
            raise IBMCredentialsError("give both the API key and the instance, or neither")
        if api_key is None:
            self._key, self.instance, self.source = find_account(account)
        else:
            (self._key, self.instance), self.source = check_account(api_key, instance), "arguments"
        self.region = _CRN.fullmatch(self.instance)[1]
        self._sign_in, self._api = sign_in, (api or f"https://{'' if self.region == 'us-east' else self.region + '.'}quantum.cloud.ibm.com/api/v1").rstrip("/")
        for url in (self._sign_in, self._api):
            u = urlsplit(url)
            if u.scheme != "https" and not (u.scheme == "http" and u.hostname in {"127.0.0.1", "localhost", "::1"}):
                raise SecurityError("the addresses of IBM Quantum must use https")
        self.timeout, self._sleep, self._clock = float(timeout), sleep, clock
        self._lock, self._bearer, self._until = threading.RLock(), None, 0.0
        self._open = urllib.request.build_opener(_Stay(), urllib.request.HTTPSHandler(context=ssl.create_default_context())).open
        if jobs is None:
            from .jobs.store import sansqrit_home
            jobs = sansqrit_home() / "ibm_jobs.db"
        Path(jobs).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(jobs, timeout=30, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute(_TABLE)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def __enter__(self) -> "IBMQuantum":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"IBMQuantum(region={self.region!r}, source={self.source!r})"

    def __reduce__(self):
        raise SecurityError("a connection with a credential cannot be copied or stored")

    # -------------------------------------------------------------- requests
    def _http(self, request: urllib.request.Request, repeat: bool) -> tuple[int, bytes, Mapping[str, str]]:
        for attempt in range(5):
            last = attempt == 4 or not repeat
            try:
                try:
                    with self._open(request, timeout=self.timeout) as r:
                        status, data, headers = r.status, r.read(_MAX_ANSWER + 1), r.headers
                except urllib.error.HTTPError as exc:
                    with exc:
                        status, data, headers = exc.code, exc.read(1 << 20), exc.headers
                if len(data) > _MAX_ANSWER:
                    raise IBMQuantumError("the answer from IBM is too large")
                if status not in _AGAIN or last:
                    return status, data, headers
            except (OSError, http.client.HTTPException) as exc:  # URLError, time-outs and broken connections are OSErrors
                reason = getattr(exc, "reason", exc)
                if last or isinstance(reason, ssl.SSLCertVerificationError):
                    why = "the certificate of the server is not trusted" if isinstance(reason, ssl.SSLCertVerificationError) else f"no answer ({type(reason).__name__})"
                    raise IBMUnavailableError(f"IBM Quantum could not be reached: {why}") from None
            self._sleep(min(8.0, 0.5 * 2 ** attempt))
        raise AssertionError

    def _clean(self, text: Any) -> str:
        text = " ".join(str(text).split())
        for secret in (self._key, self._bearer):
            if secret:
                text = text.replace(secret, "[removed]")
        return text[:500]

    def _fail(self, status: int, data: bytes, headers: Mapping[str, str], what: str) -> SansqritError:
        """The error for an answer that is not a success."""
        try:
            d = json.loads(data)
            rows = d.get("errors") or ([d["error"]] if isinstance(d.get("error"), dict) else []) or [{"code": d.get("errorCode"), "message": d.get("errorMessage")}]
            code, message, help_ = rows[0].get("code"), rows[0].get("message"), rows[0].get("solution") or rows[0].get("more_info")
        except (ValueError, AttributeError, KeyError, IndexError, TypeError):
            code = message = help_ = None
        number = int(code) if str(code).isdecimal() else None
        message = self._clean(message or http.client.responses.get(status, f"status {status}"))
        details = {"status": status, "ibm_code": self._clean(code) if code else None}
        kind = IBMQuantumError
        if number in _PROGRAM_CODES:
            kind = IBMProgramError
        elif status == 429 or number in _LIMIT_CODES or status == 409:
            kind = IBMLimitError
            if str(headers.get("Retry-After", "")).isdecimal():
                details["retry_after"] = int(headers["Retry-After"])
        elif status in {401, 403} or number in _CREDENTIAL_CODES:
            kind = IBMCredentialsError
        elif status >= 500:
            kind = IBMUnavailableError
        return kind(f"{what}: {message}", remediation=self._clean(help_) if help_ else None, details=details)

    def _token(self, refused: str | None = None) -> str:
        """The access token, fetched when there is none, when it is about to end, or when IBM has refused the one given."""
        with self._lock:
            if self._bearer is None or self._clock() >= self._until or self._bearer == refused:
                form = urlencode({"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": self._key}).encode()
                request = urllib.request.Request(self._sign_in, form, {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json", "User-Agent": "sansqrit"}, method="POST")
                status, data, headers = self._http(request, True)
                if status in {400, 401, 403}:
                    raise IBMCredentialsError("IBM Cloud did not accept the API key", details={"status": status})
                if status != 200:
                    raise self._fail(status, data, headers, "the sign-in failed")
                try:
                    d = json.loads(data)
                    token, seconds = d["access_token"], float(d.get("expires_in", 3600))
                    if not re.fullmatch(r"[\x21-\x7e]{1,20000}", token):
                        raise ValueError
                except (ValueError, KeyError, TypeError):
                    raise IBMQuantumError("the sign-in answer from IBM Cloud has an unexpected form") from None
                self._bearer, self._until = token, self._clock() + max(0.0, seconds - min(300.0, seconds / 5))
            return self._bearer

    def _call(self, method: str, path: str, what: str, body: Any = None, query: Mapping[str, Any] | None = None, ok: Iterable[int] = (200,), repeat: bool = True) -> tuple[int, Any]:
        url = self._api + path + ("?" + urlencode(query) if query else "")
        token = self._token()
        for again in (True, False):
            headers = {"Authorization": f"Bearer {token}", "Service-CRN": self.instance, "IBM-API-Version": API_VERSION, "Accept": "application/json", "User-Agent": "sansqrit"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            status, data, got = self._http(urllib.request.Request(url, None if body is None else json.dumps(body).encode(), headers, method=method), repeat)
            if status != 401 or not again:
                break
            token = self._token(token)
        if status not in ok:
            raise self._fail(status, data, got, what)
        if not data:
            return status, None
        try:
            return status, json.loads(data)
        except (ValueError, RecursionError):
            raise IBMQuantumError(f"{what}: the answer from IBM is not JSON", details={"status": status}) from None

    # -------------------------------------------------------------- devices
    def backends(self) -> list[dict[str, Any]]:
        """The devices of the instance: name, qubits, status, waiting jobs, expected wait in seconds, and whether it is a simulator."""
        _, d = self._call("GET", "/backends", "the list of devices", query={"fields": "wait_time_seconds"})
        out = []
        try:
            for r in d["devices"]:
                status, wait = r.get("status") or {}, r.get("wait_time_seconds") or {}
                out.append({"name": str(r["name"]), "qubits": r.get("qubits"), "status": status.get("name") if isinstance(status, dict) else status, "reason": status.get("reason") if isinstance(status, dict) else None,
                            "queue": r.get("queue_length"), "wait_seconds": wait.get("p50", wait.get("average")) if isinstance(wait, dict) else wait, "simulator": bool(r.get("is_simulator")) or r.get("class") == "mock",
                            "family": (r.get("processor_type") or {}).get("family")})
        except (KeyError, TypeError, AttributeError):
            raise IBMQuantumError("the list of devices from IBM has an unexpected form") from None
        return out

    def least_busy(self, qubits: int = 1) -> dict[str, Any]:
        """The real device that is online, has enough qubits and the fewest waiting jobs. The shorter expected wait decides between equals."""
        rows = [r for r in self.backends() if not r["simulator"] and r["status"] == "online" and (r["qubits"] or 0) >= qubits]
        if not rows:
            raise IBMQuantumError(f"no real device with {qubits} or more qubits is online for this instance", remediation="Look at backends(), or try again later.")
        far = lambda x: math.inf if x is None else x
        return min(rows, key=lambda r: (far(r["queue"]), far(r["wait_seconds"]), r["name"]))

    def device(self, name: str) -> IBMDevice:
        """Gates, links and current error rates of a device."""
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name):
            raise ValidationError("a device name has letters, digits, _ and -")
        _, configuration = self._call("GET", f"/backends/{name}/configuration", f"the description of {name}")
        _, properties = self._call("GET", f"/backends/{name}/properties", f"the error rates of {name}")
        return IBMDevice.from_api(configuration, properties)

    # -------------------------------------------------------------- jobs
    def submit(self, circuit: Any, *, backend: str | None = None, shots: int = 1024, max_seconds: int = 120, name: str = "circuit", seed: int = 0,
               suppress: Iterable[str] = ()) -> dict[str, Any]:
        """Send a circuit, or a list of circuits as one job, and return as soon as IBM has accepted it: ``{"job": id, "state": "queued", ...}``.

        Without ``backend`` the least busy real device is used. ``max_seconds`` is the quantum time after which IBM stops the job.
        ``suppress`` asks IBM to reduce errors while the job runs: ``"decoupling"`` puts pulses into waiting times, ``"twirling"`` averages over random equal circuits.
        """
        circuits = list(circuit) if isinstance(circuit, (list, tuple)) else [circuit]
        if not 1 <= len(circuits) <= 100 or type(shots) is not int or shots < 1 or type(max_seconds) is not int or not 1 <= max_seconds <= 10_800:
            raise ValidationError("give 1 to 100 circuits, at least one shot and 1 to 10,800 seconds")
        if not isinstance(name, str) or not 1 <= len(name) <= 100:
            raise ValidationError("a name has 1 to 100 characters")
        suppress = {suppress} if isinstance(suppress, str) else set(suppress)
        if suppress - set(SUPPRESSION):
            raise ValidationError(f"suppress can contain {' and '.join(SUPPRESSION)}")
        from .interop import as_ir
        circuits = [as_ir(c) for c in circuits]
        device = self.device(backend if backend is not None else self.least_busy(max(c.n_qubits for c in circuits))["name"])
        if shots > device.max_shots:
            raise ValidationError(f"{device.name} allows at most {device.max_shots} shots")
        programs = [to_ibm(c, device, seed=seed) for c in circuits]
        tag = f"sansqrit-{secrets.token_hex(6)}"
        with self._lock:  # written before the request, so that a job is never lost if the answer does not arrive
            self._db.execute("INSERT INTO ibm_jobs (tag, instance, name, device, shots, programs, at, state) VALUES (?,?,?,?,?,?,?,'sending')",
                             (tag, self.instance, name, device.name, shots, json.dumps(programs), datetime.now(timezone.utc).isoformat(timespec="seconds")))
        body = {"program_id": "sampler", "backend": device.name, "tags": [tag], "cost": max_seconds, "params": {"pubs": [[p["qasm"], None, shots] for p in programs], "options": {k: v for s in sorted(suppress) for k, v in SUPPRESSION[s].items()}, "version": 2, "support_qiskit": False}}
        try:
            _, d = self._call("POST", "/jobs", "the job was not accepted", body, ok=(200, 201), repeat=False)
            job = d["id"] if isinstance(d, dict) else None
            if not isinstance(job, str) or not _JOB.fullmatch(job):
                raise IBMUnavailableError("the answer to the job has an unexpected form")
        except IBMUnavailableError as exc:  # the job may exist although the answer was lost
            job = self._look_up(tag)
            if job is None:
                raise IBMUnavailableError(f"{exc.message}; IBM shows no such job so far", remediation="Look at jobs() before you send it again: a job that IBM did receive appears there.") from None
        except SansqritError:
            with self._lock:
                self._db.execute("DELETE FROM ibm_jobs WHERE tag = ?", (tag,))
            raise
        with self._lock:
            self._db.execute("UPDATE ibm_jobs SET job = ?, state = 'queued' WHERE tag = ?", (job, tag))
        return self._row(job)

    def _look_up(self, tag: str) -> str | None:
        try:
            _, d = self._call("GET", "/jobs", "the list of jobs", query={"tags": tag, "limit": 5, "exclude_params": "true"})
            return next((j["id"] for j in d["jobs"] if tag in (j.get("tags") or []) and _JOB.fullmatch(j["id"])), None)
        except (SansqritError, KeyError, TypeError):
            return None

    def _find(self, job: str) -> sqlite3.Row:
        with self._lock:
            row = self._db.execute("SELECT * FROM ibm_jobs WHERE job = ?", (job,)).fetchone()
        if row is None:
            raise ValidationError(f"there is no IBM job {job!r} in the records of this computer")
        if row["instance"] != self.instance:
            raise IBMCredentialsError("the job belongs to another instance than the one that is set up now")
        return row

    def _row(self, job: str) -> dict[str, Any]:
        r = self._find(job)
        return {"job": r["job"], "name": r["name"], "backend": r["device"], "shots": r["shots"], "submitted": r["at"], "state": r["state"], "error": json.loads(r["detail"]) if r["detail"] else None}

    def jobs(self) -> list[dict[str, Any]]:
        """The jobs sent from this computer with this instance, newest first, with the state that was seen last."""
        with self._lock:
            open_ = [r["tag"] for r in self._db.execute("SELECT tag FROM ibm_jobs WHERE job IS NULL AND instance = ?", (self.instance,))]
        for tag in open_[-5:]:
            job = self._look_up(tag)
            if job:
                with self._lock:
                    self._db.execute("UPDATE ibm_jobs SET job = ?, state = 'queued' WHERE tag = ?", (job, tag))
        with self._lock:
            ids = [r["job"] for r in self._db.execute("SELECT job FROM ibm_jobs WHERE job IS NOT NULL AND instance = ? ORDER BY rowid DESC", (self.instance,))]
        return [self._row(j) for j in ids]

    def status(self, job: str) -> dict[str, Any]:
        """Ask IBM for the state: queued, running, done, failed or cancelled. A final state is remembered and not asked for again."""
        row = self._row(job)
        if row["state"] in _FINAL:
            return row
        _, d = self._call("GET", f"/jobs/{quote(job, safe='')}", "the state of the job", query={"exclude_params": "true"})
        try:
            inner = d.get("state") or {}
            word = str(inner.get("status") or d["status"]).lower()
            number = inner.get("reason_code") or inner.get("reasonCode")
        except (AttributeError, KeyError, TypeError):
            raise IBMQuantumError("the state of the job has an unexpected form") from None
        state = _STATES.get(word)
        if state is None:
            raise IBMQuantumError(f"IBM reports the unknown job state {self._clean(word)!r}")
        error = None
        if state == "cancelled" and str(number) == "1305":
            state = "failed"
        if state == "failed":
            late = "too long" in word or str(number) == "1305"
            kind = IBMLimitError if late else IBMProgramError if str(number).isdecimal() and int(number) in _PROGRAM_CODES else IBMQuantumError
            solution = inner.get("reason_solution") or inner.get("reasonSolution")
            error = kind("the job used more quantum time than max_seconds allowed" if late else self._clean(inner.get("reason") or "IBM gives no reason"), remediation=self._clean(solution) if solution else None,
                         details={"job": job, "ibm_code": str(number) if number else None}).to_dict()
        with self._lock:
            self._db.execute("UPDATE ibm_jobs SET state = ?, detail = ? WHERE job = ? AND state NOT IN ('done','failed','cancelled')", (state, json.dumps(error) if error else None, job))
        return self._row(job)

    def cancel(self, job: str) -> dict[str, Any]:
        """Stop a job that has not finished. A job that has finished in the meantime stays as it is."""
        if self._row(job)["state"] not in _FINAL:
            self._call("POST", f"/jobs/{quote(job, safe='')}/cancel", "the job was not cancelled", ok=(200, 204, 409))
        return self.status(job)

    def raw_result(self, job: str) -> Any:
        """IBM's own result document."""
        self._find(job)
        status, d = self._call("GET", f"/jobs/{quote(job, safe='')}/results", "the result", ok=(200, 204))
        if status == 204 or d is None:
            raise JobStateError(f"job {job} has no result yet", details={"job": job})
        return d

    def fetch(self, job: str) -> dict[str, Any]:
        """The result of a finished job as plain JSON: ``{"job", "backend", "programs": [{"shots", "counts": {"011": 512, ...}}]}``. It is kept on this computer."""
        row = self._find(job)
        if row["result"]:
            return json.loads(row["result"])
        state = self.status(job)
        if state["state"] == "failed":
            e = state["error"] or {}
            kind = {k.code: k for k in (IBMLimitError, IBMProgramError)}.get(e.get("code"), IBMQuantumError)
            raise kind(f"the job failed: {e.get('message')}", remediation=e.get("remediation"), details=e.get("details"))
        if state["state"] != "done":
            raise JobStateError(f"job {job} is {state['state']}", details={"job": job, "state": state["state"]})
        programs = json.loads(row["programs"])
        parts = parse_results(self.raw_result(job), [p["bits"] for p in programs])
        if any(p["shots"] != row["shots"] for p in parts):
            raise IBMQuantumError("the result has another number of shots than the job", details={"job": job})
        out = {"schema": "sansqrit.ibm-result/1", "job": job, "name": row["name"], "backend": row["device"], "submitted": row["at"],
               "programs": [{"shots": r["shots"], "bits": p["bits"], "counts": r["counts"] if "counts" in r else {k: v["counts"] for k, v in r["registers"].items()}, "qubits": p["qubits"]} for r, p in zip(parts, programs)]}
        with self._lock:
            self._db.execute("UPDATE ibm_jobs SET result = ? WHERE job = ?", (json.dumps(out), job))
        return out

    def _poll(self, job: str, timeout: float | None, on_state: Callable[[dict[str, Any]], Any] | None) -> Iterator[float]:
        """Yields the seconds to wait before the next question; ends when the job is over. Questions become rarer, from 2 to 30 seconds."""
        if timeout is not None and not timeout >= 0:
            raise ValidationError("timeout must be zero or more seconds")
        start, pause, seen = self._clock(), 2.0, None
        while True:
            row = self.status(job)
            if row["state"] != seen:
                seen = row["state"]
                if on_state is not None:
                    on_state(row)
            if seen in _FINAL:
                return
            left = math.inf if timeout is None else timeout - (self._clock() - start)
            if left <= 0:
                raise IBMQueueTimeout(f"job {job} is still {seen} after {timeout:g} seconds", details={"job": job, "state": seen, "backend": row["backend"]})
            yield min(pause, left)
            pause = min(30.0, pause * 1.5)

    def result(self, job: str, *, timeout: float | None = None, on_state: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
        """Wait for the job and return its counts. After ``timeout`` seconds ``IBMQueueTimeout`` is raised and the job goes on."""
        for pause in self._poll(job, timeout, on_state):
            self._sleep(pause)
        return self.fetch(job)

    async def wait(self, job: str, *, timeout: float | None = None, on_state: Callable[[dict[str, Any]], Any] | None = None) -> dict[str, Any]:
        """The same for asyncio: other tasks go on while this one waits for IBM."""
        steps, end = self._poll(job, timeout, on_state), object()
        while (pause := await asyncio.to_thread(next, steps, end)) is not end:
            await asyncio.sleep(pause)
        return await asyncio.to_thread(self.fetch, job)

    def check(self) -> dict[str, Any]:
        """Sign in and list the devices. Uses no quantum time."""
        rows = self.backends()
        return {"region": self.region, "source": self.source, "devices": len(rows), "online": sum(r["status"] == "online" and not r["simulator"] for r in rows)}


__all__ = ["IBMQuantum", "IBMAccount", "IBMDevice", "find_account", "check_account", "to_ibm", "check_isa", "parse_results",
           "IBMQuantumError", "IBMCredentialsError", "IBMProgramError", "IBMLimitError", "IBMUnavailableError", "IBMQueueTimeout"]
