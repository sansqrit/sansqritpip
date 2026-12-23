"""IBM Quantum in the command line and in the local service.

    sansqrit ibm save                            # asks for the API key (hidden) and the instance, and keeps them
    sansqrit ibm backends
    sansqrit ibm submit bell.sq --shots 1000     # prints the job id at once
    sansqrit ibm result JOB --timeout 600

In the service (``python -m sansqrit.service_a30``) the circuit editor sends compiled circuits to a device, and the admin page keeps
the account. The admin page has a token of its own: whoever has only the token of the editor can use the account but cannot see,
replace or delete it. No answer of the service contains the API key.
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .errors import ValidationError
from .ibm_a32 import INSTANCE_VARIABLE, KEY_VARIABLE, IBMAccount, IBMCredentialsError, IBMQuantum, find_account, to_ibm

_REQUEST = {"file", "version", "backend", "shots", "max_seconds"}


class IBMDesk:
    """The account and the connection of a service. A changed account is used from the next request on."""

    def __init__(self, *, account: IBMAccount | None = None, **connection: Any):
        self.account, self._options, self._lock = account or IBMAccount(), connection, threading.Lock()
        self._used: tuple[str, str, str] | None = None
        self._ibm: IBMQuantum | None = None
        self._asked: dict[str, tuple[float, dict[str, Any]]] = {}

    def connection(self) -> IBMQuantum:
        found = find_account(self.account)
        with self._lock:
            if self._ibm is None or self._used != found:
                self._ibm, self._used, self._asked = IBMQuantum(found[0], found[1], **self._options), found, {}
                self._ibm.source = found[2]
            return self._ibm

    def close(self) -> None:
        with self._lock:
            if self._ibm is not None:
                self._ibm.close()
                self._ibm = None

    def describe(self) -> dict[str, Any]:
        """For the admin page: what is saved and which account is in use. Never the key."""
        try:
            saved = self.account.describe()
        except IBMCredentialsError as exc:
            saved = {"saved": False, "problem": exc.message}
        try:
            key, instance, source = find_account(self.account)
            used = {"source": source, "instance": instance, "ends_in": key[-4:]}
        except IBMCredentialsError as exc:
            used = {"source": None, "problem": exc.message}
        return {"account": saved, "in_use": used, "variables": [KEY_VARIABLE, INSTANCE_VARIABLE]}

    def admin(self, method: str, parts: tuple[str, ...], body: Any) -> dict[str, Any]:
        """The calls of the admin page: look, save, delete, test."""
        match (method, *parts):
            case ("GET",):
                return self.describe()
            case ("PUT",):
                if not isinstance(body, dict) or set(body) != {"api_key", "instance"}:
                    raise ValidationError("send api_key and instance")
                self.account.save(body["api_key"], body["instance"])
                return self.describe()
            case ("DELETE",):
                self.account.delete()
                return self.describe()
            case ("POST", "test"):
                return self.connection().check()
        raise KeyError

    def use(self, method: str, parts: tuple[str, ...], body: Any, document: Any = None) -> dict[str, Any]:
        """The calls of the editor: devices, jobs, results. ``document(file, version)`` gives a compiled program."""
        match (method, *parts):
            case ("GET",):
                try:
                    return {"ready": True, "region": self.connection().region}
                except IBMCredentialsError as exc:
                    return {"ready": False, "message": exc.message}
            case ("GET", "backends"):
                return {"backends": self.connection().backends()}
            case ("GET", "jobs"):
                return {"jobs": self.connection().jobs()}
            case ("POST", "jobs"):
                if not isinstance(body, dict) or not {"file", "version"} <= set(body) or set(body) - _REQUEST or not isinstance(body["file"], str) or type(body["version"]) is not int:
                    raise ValidationError("a request has file and version, and may have backend, shots and max_seconds")
                from .quantum.circuit_ir import CircuitIR
                circuit = CircuitIR.from_dict(document(body["file"], body["version"])["circuit"])
                options = {k: body[k] for k in ("backend", "shots", "max_seconds") if body.get(k) is not None}
                return self.connection().submit(circuit, name=body["file"], **options)
            case ("GET", "jobs", job):
                ibm, now = self.connection(), time.monotonic()
                when, row = self._asked.get(job, (0.0, None))
                if row is None or now - when >= 2:  # several open pages must not multiply the requests to IBM
                    row = ibm.status(job)
                    self._asked[job] = now, row
                return row
            case ("GET", "jobs", job, "result"):
                return self.connection().fetch(job)
            case ("DELETE", "jobs", job):
                self._asked.pop(job, None)
                return self.connection().cancel(job)
        raise KeyError


# ------------------------------------------------------------------ command line
def _circuit(path: str) -> Any:
    from .compiler_a12 import parse_native
    from .quantum.circuit_ir import CircuitIR
    text = Path(path).read_text(encoding="utf-8")
    if path.lower().endswith(".sq"):
        return parse_native(text)
    if path.lower().endswith(".qasm"):
        return CircuitIR.from_qasm(text)
    raise ValidationError("give a .sq or .qasm file")


def _show(value: Any) -> int:
    print(json.dumps(value, indent=2, ensure_ascii=False))
    return 0


def cmd_ibm(a: argparse.Namespace) -> int:
    account = IBMAccount()
    if a.action == "save":
        if a.key_file:
            key = Path(a.key_file).read_text(encoding="utf-8")
        else:
            import getpass
            key = getpass.getpass("IBM Cloud API key (not shown): ")
        described = account.save(key, a.instance or input("Instance CRN: "))
        print("saved; checking the connection ...", file=sys.stderr)
        with IBMQuantum(key.strip(), described["instance"]) as ibm:
            return _show({**described, "check": {k: v for k, v in ibm.check().items() if k != "source"}})
    if a.action == "forget":
        return _show({"deleted": account.delete()})
    if a.action == "account":
        return _show(IBMDesk(account=account).describe())
    with IBMQuantum(account=account) as ibm:
        if a.action == "backends":
            return _show(ibm.backends())
        if a.action == "jobs":
            return _show(ibm.jobs())
        if a.action == "program":
            c = _circuit(a.target)
            r = to_ibm(c, ibm.device(a.backend or ibm.least_busy(c.n_qubits)["name"]))
            print(r["qasm"], end="")
            print(json.dumps({k: v for k, v in r.items() if k != "qasm"}), file=sys.stderr)
            return 0
        if a.action == "submit":
            return _show(ibm.submit(_circuit(a.target), backend=a.backend, shots=a.shots, max_seconds=a.max_seconds, name=Path(a.target).name[:100], suppress=a.suppress))
        if a.action == "result":
            return _show(ibm.result(a.target, timeout=a.timeout, on_state=lambda r: print(f"{r['job']}: {r['state']}", file=sys.stderr)))
        return _show(ibm.status(a.target) if a.action == "status" else ibm.cancel(a.target))


def add_ibm_command(sub: Any) -> None:
    p = sub.add_parser("ibm", help="run circuits on IBM Quantum computers with your own account")
    p.set_defaults(func=cmd_ibm)
    actions = p.add_subparsers(dest="action", required=True)
    s = actions.add_parser("save", help="save the API key and the instance for this user, or replace them")
    s.add_argument("--instance", help="CRN of the instance; asked for if left out")
    s.add_argument("--key-file", help="read the API key from this file instead of asking for it")
    for name, text in (("account", "show which account is used, without the key"), ("forget", "delete the saved account"), ("backends", "list the devices"), ("jobs", "list the jobs sent from here")):
        actions.add_parser(name, help=text)
    for name, text in (("program", "print the OpenQASM 3 program for a device without sending it"), ("submit", "send a .sq or .qasm program; prints the job id at once")):
        s = actions.add_parser(name, help=text)
        s.add_argument("target", metavar="FILE")
        s.add_argument("--backend", help="device; without it the least busy one")
        if name == "submit":
            s.add_argument("--shots", type=int, default=1024)
            s.add_argument("--max-seconds", type=int, default=120, help="quantum time after which IBM stops the job")
            s.add_argument("--suppress", action="append", default=[], choices=["decoupling", "twirling"], help="let IBM reduce errors while the job runs; can be given twice")
    for name, text in (("status", "ask for the state of a job"), ("result", "wait for a job and print its counts"), ("cancel", "stop a job")):
        s = actions.add_parser(name, help=text)
        s.add_argument("target", metavar="JOB")
        if name == "result":
            s.add_argument("--timeout", type=float, help="seconds to wait; the job goes on afterwards")


__all__ = ["IBMDesk", "cmd_ibm", "add_ibm_command"]
