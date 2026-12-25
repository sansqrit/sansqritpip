"""A small experiment workspace you host yourself: tenants, separate results, real cancellation (V2-187).

    token = new_token()                                  # give it to the tenant; the server keeps only its digest
    with Workspace("data", {"team-a": token_digest(token)}) as w:
        job = w.submit("team-a", {"qubits": 2, "gates": [["H", [0]], ["CNOT", [0, 1]]], "shots": 100, "seed": 1})
        w.wait("team-a", job)["result"]["counts"]

    python -m sansqrit.workspace_a45 serve data tenants.json          # {"team-a": "<digest>"}; loopback by default

Every job runs in its own process, so cancelling stops it. Tenants are separated by the server: they share one computer and
one operating-system user, so this is not a sandbox for hostile code. Jobs are circuits, never programs.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import multiprocessing
import os
import re
import secrets
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping

from .errors import JobStateError, ResourceLimitExceeded, ValidationError

__all__ = ["Workspace", "WorkspaceServer", "new_token", "token_digest"]

_TENANT = re.compile(r"[A-Za-z0-9_-]{1,40}")
_ID = re.compile(r"[0-9a-f]{32}")
_DONE = ("done", "failed", "cancelled")


def new_token() -> str:
    return secrets.token_urlsafe(32)


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def _check(request: Any) -> dict[str, Any]:
    if not isinstance(request, dict) or not {"qubits", "gates"} <= set(request) or set(request) - {"qubits", "gates", "shots", "seed"}:
        raise ValidationError("a request has qubits and gates, and may have shots and seed")
    qubits, gates, shots, seed = request["qubits"], request["gates"], request.get("shots", 1024), request.get("seed", 0)
    if type(qubits) is not int or not 1 <= qubits <= 24:
        raise ValidationError("qubits is a whole number from 1 to 24")
    if type(shots) is not int or not 1 <= shots <= 1_000_000 or type(seed) is not int or not 0 <= seed < 1 << 31:
        raise ValidationError("shots is 1 to 1,000,000 and seed a whole number from 0")
    if not isinstance(gates, list) or len(gates) > 100_000:
        raise ValidationError("gates is a list of at most 100,000 entries")
    from .gates import canonical_gate_name, validate_gate_arity
    for gate in gates:
        if not isinstance(gate, list) or len(gate) not in (2, 3) or not isinstance(gate[0], str) or not isinstance(gate[1], list):
            raise ValidationError("a gate is [name, [qubits]] or [name, [qubits], [angles]]")
        wires, angles = gate[1], gate[2] if len(gate) == 3 else []
        if any(type(w) is not int or not 0 <= w < qubits for w in wires) or len(set(wires)) != len(wires):
            raise ValidationError(f"{gate[0]}: the qubits must be different and below {qubits}")
        if not isinstance(angles, list) or any(type(a) not in (int, float) or not abs(a) < 1e9 for a in angles):
            raise ValidationError(f"{gate[0]}: angles are finite numbers")
        validate_gate_arity(canonical_gate_name(gate[0]), tuple(wires), tuple(angles))
    return {"qubits": qubits, "gates": gates, "shots": shots, "seed": seed}


def _run(request_file: str, result_file: str) -> None:
    """In the child process."""
    from .engine import QuantumEngine
    try:
        request = json.loads(Path(request_file).read_text(encoding="utf-8"))
        engine = QuantumEngine.create(request["qubits"], seed=request["seed"])
        for gate in request["gates"]:
            engine.apply(gate[0], *gate[1], params=gate[2] if len(gate) == 3 else ())
        answer: dict[str, Any] = {"result": {"counts": engine.measure_all(request["shots"]), "gates": len(request["gates"])}}
    except Exception as e:  # reported to the tenant who sent the job
        answer = {"error": f"{type(e).__name__}: {e}"[:500]}
    temporary = result_file + ".tmp"
    Path(temporary).write_text(json.dumps(answer), encoding="utf-8")
    os.replace(temporary, result_file)


class Workspace:
    def __init__(self, home: str | Path, tenants: Mapping[str, str], *, max_running: int = 2, max_waiting: int = 20, seconds: float = 300.0):
        if not tenants or any(not _TENANT.fullmatch(n) or not re.fullmatch(r"[0-9a-f]{64}", d) for n, d in tenants.items()):
            raise ValidationError("tenants maps a plain name to the digest of its token")
        if len(set(tenants.values())) != len(tenants) or len({n.lower() for n in tenants}) != len(tenants):
            raise ValidationError("every tenant needs its own name and token")
        if type(max_running) is not int or not 1 <= max_running <= 32:
            raise ValidationError("max_running is 1 to 32")
        self.home, self.tenants = Path(home), dict(tenants)
        self.max_running, self.max_waiting, self.seconds = max_running, max_waiting, float(seconds)
        self._lock = threading.RLock()
        self._running: dict[str, tuple[str, Any, float]] = {}
        self._queue: list[tuple[str, str]] = []
        for tenant in tenants:
            (self.home / tenant).mkdir(parents=True, exist_ok=True)
            found = sorted((json.loads(p.read_text(encoding="utf-8")) for p in (self.home / tenant).glob("*.job")), key=lambda j: j["submitted"])
            for job in found:  # what an earlier process did not finish runs again
                if job["state"] not in _DONE:
                    self._save(tenant, {**job, "state": "waiting"})
                    self._queue.append((tenant, job["job"]))
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def tenant_of(self, token: str) -> str | None:
        digest = token_digest(token)
        found = None
        for name, known in self.tenants.items():
            if hmac.compare_digest(digest, known):
                found = name
        return found

    def _path(self, tenant: str, job: str, kind: str) -> Path:
        if tenant not in self.tenants or not isinstance(job, str) or not _ID.fullmatch(job):
            raise KeyError(job)
        return self.home / tenant / f"{job}.{kind}"

    def _save(self, tenant: str, record: dict[str, Any]) -> None:
        path = self._path(tenant, record["job"], "job")
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record), encoding="utf-8")
        os.replace(temporary, path)

    def submit(self, tenant: str, request: Any) -> str:
        if tenant not in self.tenants:
            raise KeyError(tenant)
        checked = _check(request)
        with self._lock:
            if sum(t == tenant for t, _ in self._queue) >= self.max_waiting:
                raise ResourceLimitExceeded("too many of your jobs are waiting")
            job = secrets.token_hex(16)
            self._path(tenant, job, "request").write_text(json.dumps(checked), encoding="utf-8")
            self._save(tenant, {"job": job, "state": "waiting", "submitted": time.time()})
            self._queue.append((tenant, job))
        return job

    def job(self, tenant: str, job: str) -> dict[str, Any]:
        path = self._path(tenant, job, "job")
        with self._lock:
            if not path.exists():
                raise KeyError(job)
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["state"] == "done":
                record["result"] = json.loads(self._path(tenant, job, "result").read_text(encoding="utf-8"))["result"]
        return record

    def jobs(self, tenant: str) -> list[dict[str, Any]]:
        if tenant not in self.tenants:
            raise KeyError(tenant)
        with self._lock:
            found = [json.loads(p.read_text(encoding="utf-8")) for p in (self.home / tenant).glob("*.job")]
        return sorted(found, key=lambda j: j["submitted"])

    def cancel(self, tenant: str, job: str) -> dict[str, Any]:
        with self._lock:
            record = self.job(tenant, job)
            if record["state"] in _DONE:
                raise JobStateError(f"the job is already {record['state']}")
            if (tenant, job) in self._queue:
                self._queue.remove((tenant, job))
            running = self._running.pop(job, None)
            if running:
                self._kill(running[1])
            self._save(tenant, {**record, "state": "cancelled"})
        return self.job(tenant, job)

    @staticmethod
    def _kill(process) -> None:
        process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()

    def process_of(self, job: str):
        """The process of a running job, for monitoring."""
        with self._lock:
            return self._running[job][1] if job in self._running else None

    def wait(self, tenant: str, job: str, seconds: float = 60.0) -> dict[str, Any]:
        deadline = time.monotonic() + seconds
        while (record := self.job(tenant, job))["state"] not in _DONE:
            if time.monotonic() > deadline:
                raise TimeoutError(f"the job is still {record['state']}")
            time.sleep(0.02)
        return record

    def _loop(self) -> None:
        context = multiprocessing.get_context("spawn")
        while not self._stop.wait(0.02):
            with self._lock:
                for job, (tenant, process, started) in list(self._running.items()):
                    late = time.monotonic() - started > self.seconds
                    if process.is_alive() and not late:
                        continue
                    if late and process.is_alive():
                        self._kill(process)
                    del self._running[job]
                    record = json.loads(self._path(tenant, job, "job").read_text(encoding="utf-8"))
                    result = self._path(tenant, job, "result")
                    answer = json.loads(result.read_text(encoding="utf-8")) if result.exists() else \
                        {"error": "the job took too long" if late else "the worker process ended without a result"}
                    self._save(tenant, {**record, "state": "failed" if "error" in answer else "done",
                                        **({"error": answer["error"]} if "error" in answer else {})})
                while self._queue:
                    # the tenant with the fewest running jobs goes next, so that one tenant cannot hold every place
                    used = [t for t, _, _ in self._running.values()]
                    if len(used) >= self.max_running:
                        break
                    tenant, job = min(self._queue, key=lambda item: used.count(item[0]))
                    self._queue.remove((tenant, job))
                    result = self._path(tenant, job, "result")
                    result.unlink(missing_ok=True)
                    process = context.Process(target=_run, args=(str(self._path(tenant, job, "request")), str(result)), daemon=True)
                    process.start()
                    self._running[job] = (tenant, process, time.monotonic())
                    record = json.loads(self._path(tenant, job, "job").read_text(encoding="utf-8"))
                    self._save(tenant, {**record, "state": "running"})

    def close(self) -> None:
        self._stop.set()
        self._thread.join()
        with self._lock:
            for _, process, _ in self._running.values():
                self._kill(process)
            self._running.clear()

    def __enter__(self) -> "Workspace":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _Handler(BaseHTTPRequestHandler):
    server_version, sys_version, timeout = "sansqrit-workspace", "", 30

    def log_message(self, format, *args):  # noqa: A002
        pass

    def _send(self, status: int, body: Any) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(data)), "Cache-Control": "no-store",
                     "X-Content-Type-Options": "nosniff"}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _serve(self) -> None:
        workspace: Workspace = self.server.workspace
        try:
            length = self.headers.get("Content-Length", "0")
            if not length.isdecimal() or int(length) > 2 << 20:
                return self._send(413, {"error": "the body is at most 2 MB"})
            body = self.rfile.read(int(length))
            scheme, _, token = self.headers.get("Authorization", "").partition(" ")
            tenant = workspace.tenant_of(token) if scheme == "Bearer" and token else None
            if tenant is None:
                return self._send(401, {"error": "send your token as Authorization: Bearer ..."})
            parts = self.path.strip("/").split("/")
            match (self.command, *parts):
                case ("POST", "v1", "jobs"):
                    self._send(202, {"job": workspace.submit(tenant, json.loads(body))})
                case ("GET", "v1", "jobs"):
                    self._send(200, {"jobs": workspace.jobs(tenant)})
                case ("GET", "v1", "jobs", job):
                    self._send(200, workspace.job(tenant, job))
                case ("DELETE", "v1", "jobs", job):
                    self._send(200, workspace.cancel(tenant, job))
                case _:
                    self._send(404, {"error": "not found"})
        except KeyError:  # another tenant's job looks exactly like a job that does not exist
            self._send(404, {"error": "not found"})
        except JobStateError as e:
            self._send(409, {"error": str(e)})
        except ResourceLimitExceeded as e:
            self._send(429, {"error": str(e)})
        except (ValidationError, ValueError) as e:
            self._send(400, {"error": str(e)[:500]})

    do_GET = do_POST = do_DELETE = _serve


class WorkspaceServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, workspace: Workspace, host: str = "127.0.0.1", port: int = 0, *, tls: Any = None):
        if host not in ("127.0.0.1", "localhost") and tls is None:
            raise ValidationError("outside this computer the service needs TLS: pass an ssl.SSLContext as tls")
        super().__init__((host, port), _Handler)
        self.workspace = workspace
        if tls is not None:
            self.socket = tls.wrap_socket(self.socket, server_side=True)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv == ["token"]:
        token = new_token()
        print(f"token:  {token}\ndigest: {token_digest(token)}")
        return 0
    if len(argv) in (3, 4) and argv[0] == "serve":
        tenants = json.loads(Path(argv[2]).read_text(encoding="utf-8"))
        with Workspace(argv[1], tenants) as workspace, WorkspaceServer(workspace, port=int(argv[3]) if len(argv) == 4 else 8765) as server:
            print(f"listening on http://127.0.0.1:{server.server_address[1]}", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
