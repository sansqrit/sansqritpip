"""The compiler as a service for this computer, with the circuit editor.

    python -m sansqrit.service_a30 --home compiled          # prints the addresses and the access tokens

    POST   /v1/compile                                      {"file": "bell.sq", "source": "...", "device": {...}, "optimize": true, "seed": 0}
    GET    /v1/jobs/<id>                                    state, error with source line, version of the result
    DELETE /v1/jobs/<id>                                    cancel; a running compilation is stopped
    GET    /v1/programs                                     names with their newest version
    GET    /v1/programs/<file>/versions/<n>[/report|/qasm3|/sq]
    POST   /v1/canvas                                       a circuit canvas -> its .sq program
    GET    /v1/ibm[/backends|/jobs|/jobs/<id>[/result]]     IBM Quantum: account set up?, devices, jobs, counts
    POST   /v1/ibm/jobs                                     {"file": "bell.sq", "version": 1, "backend": null, "shots": 1024}; DELETE /v1/ibm/jobs/<id> cancels
    GET, POST /v1/lab/runs                                  runs on the model of a device; GET, DELETE /v1/lab/runs/<id>
    GET, PUT, DELETE /v1/admin/ibm, POST /v1/admin/ibm/test the saved IBM Quantum account; needs the admin token

It listens on the loopback address only, and every call needs the token. Only the calls under /v1/ibm and /v1/admin/ibm/test go to the internet. Each compilation runs in its own process with a time limit.
A result never changes: compiling the same program in the same way gives the same version, anything else gives a new one.
"""
from __future__ import annotations

import argparse
import hmac
import json
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .contracts import ExecutionMode, FunctionManifest, ParameterSpec, Plan, Result
from .errors import JobStateError, ResourceLimitExceeded, SansqritError, SecurityError, ValidationError
from .ibm_a32 import IBMCredentialsError, IBMLimitError, IBMProgramError, IBMQuantumError, IBMUnavailableError
from .ibm_desk_a32 import IBMDesk
from .lab_a32 import DeviceLab
from .jobs.queue_a24 import JobQueue
from .registry import REGISTRY, DecisionFunction

_FILE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,99}")
_FUNCTION = "compiler.compile_program"
_SCHEMA = """CREATE TABLE IF NOT EXISTS compiled_versions (file TEXT NOT NULL, version INTEGER NOT NULL, sha256 TEXT NOT NULL, artifact TEXT NOT NULL, at REAL NOT NULL, PRIMARY KEY (file, version));
CREATE TABLE IF NOT EXISTS compiled_jobs (job TEXT PRIMARY KEY, file TEXT NOT NULL, version INTEGER);"""
_STATES = {"waiting": "waiting", "leased": "running", "done": "done", "dead": "failed", "cancelled": "cancelled"}


class CompileProgram(DecisionFunction):
    manifest = FunctionManifest(name=_FUNCTION, version="1.0.0", title="Compile a program", description="Compile .sq text for a device and return the artifact.", domain="compiler",
                                inputs=(ParameterSpec("file", "str"), ParameterSpec("source", "str"), ParameterSpec("device", "dict", required=False), ParameterSpec("optimize", "bool", required=False)))

    def plan(self, inputs, request):
        return Plan(function=_FUNCTION, function_version="1.0.0", mode=ExecutionMode.CLASSICAL, solver="compiler", baseline_solver=None)

    def execute(self, inputs, request, plan):
        from .device_profile import DeviceProfile
        from .pipeline_a30 import compile_source
        from .report_a30 import compiled_document
        device = DeviceProfile.from_json(json.dumps(inputs["device"])) if inputs.get("device") else None
        result = compile_source(inputs["source"], device, file=inputs["file"], optimize=inputs.get("optimize", True), seed=request.seed or 0)
        return Result(function=_FUNCTION, status="ok", solution=compiled_document(result), feasible=True)


def register() -> None:
    """Make the compile function known in this process. Only the service and its workers call this."""
    if _FUNCTION not in REGISTRY.names():
        REGISTRY.register(CompileProgram())


class CompileService:
    """Jobs and versioned results in one folder. Works without the HTTP part."""

    def __init__(self, home: str | Path, *, workers: int = 1, max_waiting: int = 100, seconds: float = 120.0):
        if type(workers) is not int or not 0 <= workers <= 16 or type(max_waiting) is not int or not 1 <= max_waiting <= 10_000:
            raise ValidationError("give 0 to 16 workers and room for 1 to 10,000 waiting jobs")
        register()
        Path(home).mkdir(parents=True, exist_ok=True)
        self.queue = JobQueue(Path(home) / "service.db", imports=("sansqrit.service_a30:register",))
        self.max_waiting, self.seconds, self._stop = max_waiting, float(seconds), threading.Event()
        with self.queue.state._lock:
            self.queue.state._conn.executescript(_SCHEMA)
        self._threads = [threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
        for t in self._threads:
            t.start()

    def close(self) -> None:
        """Stop taking jobs. Running compilations are finished; waiting ones stay in the folder for the next start."""
        self._stop.set()
        for t in self._threads:
            t.join()
        self.queue.state.close()

    def _work(self) -> None:
        while not self._stop.is_set():
            if self.queue.work_one() is None:
                self._stop.wait(0.05)

    def _query(self, sql: str, *values: Any) -> list[dict[str, Any]]:
        with self.queue.state._lock:
            return [dict(r) for r in self.queue.state._conn.execute(sql, values).fetchall()]

    def submit(self, request: Any, *, key: str | None = None) -> str:
        """Check the outer form of a request and store it. Errors inside the program show up in the job."""
        if not isinstance(request, dict) or not {"file", "source"} <= set(request) or set(request) - {"file", "source", "device", "optimize", "seed"}:
            raise ValidationError("a request has file and source, and may have device, optimize and seed")
        file, source, device, seed = request["file"], request["source"], request.get("device"), request.get("seed", 0)
        if not isinstance(file, str) or not _FILE.fullmatch(file):
            raise ValidationError("file must be a plain name of 1 to 100 letters, digits or _.-")
        if not isinstance(source, str) or not source.strip() or len(source.encode("utf-8", "replace")) > 1 << 20:
            raise ValidationError("source must be program text of at most 1 MB")
        if device is not None and not isinstance(device, dict) or type(request.get("optimize", True)) is not bool or type(seed) is not int or not 0 <= seed < 1 << 31:
            raise ValidationError("device is a device profile, optimize true or false and seed a whole number from 0")
        if self._query("SELECT COUNT(*) AS n FROM queue WHERE state = 'waiting'")[0]["n"] >= self.max_waiting:
            raise ResourceLimitExceeded("too many compilations are waiting; try again later")
        job = self.queue.submit(_FUNCTION, {"file": file, "source": source, "device": device, "optimize": request.get("optimize", True)}, key=key, timeout=self.seconds, max_attempts=2, seed=seed)
        with self.queue.state._write():
            self.queue.state._conn.execute("INSERT OR IGNORE INTO compiled_jobs (job, file) VALUES (?,?)", (job, file))
        return job

    def _publish(self, job: str, file: str) -> int:
        """Give the result of a finished job its version. Safe to repeat."""
        document = self.queue.result(job).solution
        artifact = self.queue.artifacts.put_json(document, kind="compiled")
        with self.queue.state._write():
            db = self.queue.state._conn
            row = db.execute("SELECT version FROM compiled_versions WHERE file = ? AND sha256 = ?", (file, document["sha256"])).fetchone()
            version = row["version"] if row else 1 + db.execute("SELECT COALESCE(MAX(version), 0) FROM compiled_versions WHERE file = ?", (file,)).fetchone()[0]
            if row is None:
                db.execute("INSERT INTO compiled_versions VALUES (?,?,?,?,?)", (file, version, document["sha256"], artifact, time.time()))
            db.execute("UPDATE compiled_jobs SET version = ? WHERE job = ?", (version, job))
        return version

    def job(self, job: str) -> dict[str, Any]:
        own = self._query("SELECT * FROM compiled_jobs WHERE job = ?", job)
        if not own:
            raise KeyError(job)
        s, version = self.queue.status(job), own[0]["version"]
        if s["state"] == "done" and version is None:
            version = self._publish(job, own[0]["file"])
        return {"job": job, "file": own[0]["file"], "state": _STATES[s["state"]], "version": version, "attempts": s["attempts"], "error": s["error"] if s["state"] == "dead" else None}

    def cancel(self, job: str) -> dict[str, Any]:
        self.job(job)
        self.queue.cancel(job)
        return self.job(job)

    def _settle(self) -> None:
        for r in self._query("SELECT c.job, c.file FROM compiled_jobs c JOIN queue q ON q.id = c.job WHERE q.state = 'done' AND c.version IS NULL ORDER BY q.seq"):
            self._publish(r["job"], r["file"])

    def programs(self) -> list[dict[str, Any]]:
        self._settle()
        return self._query("SELECT file, MAX(version) AS version FROM compiled_versions GROUP BY file ORDER BY file")

    def versions(self, file: str) -> list[dict[str, Any]]:
        self._settle()
        rows = self._query("SELECT version, sha256, at FROM compiled_versions WHERE file = ? ORDER BY version", file)
        if not rows:
            raise KeyError(file)
        return rows

    def document(self, file: str, version: int) -> dict[str, Any]:
        """The stored artifact, after checking it against its checksum."""
        from .report_a30 import check_document
        self._settle()
        rows = self._query("SELECT artifact, sha256 FROM compiled_versions WHERE file = ? AND version = ?", file, version)
        if not rows:
            raise KeyError(file)
        document = check_document(self.queue.artifacts.get_json(rows[0]["artifact"]))
        if document["sha256"] != rows[0]["sha256"]:
            raise SansqritError("the stored artifact is not the one that was recorded")
        return document


class _Refuse(Exception):
    def __init__(self, status: int, message: str):
        self.status, self.message = status, message


class _Handler(BaseHTTPRequestHandler):
    server_version, sys_version, protocol_version, timeout = "sansqrit", "", "HTTP/1.1", 30
    max_body = 2 << 20

    def log_message(self, format, *args):  # noqa: A002 - name set by the base class
        pass

    def _send(self, status: int, body: Any, kind: str = "application/json", **headers: str) -> None:
        data = body.encode() if isinstance(body, str) else json.dumps(body, sort_keys=True).encode()
        self.send_response(status)
        policy = "default-src 'none'; style-src 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-src 'self'; form-action 'none'; base-uri 'none'; frame-ancestors 'self'"
        for k, v in {"Content-Type": f"{kind}; charset=utf-8", "Content-Length": str(len(data)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Content-Security-Policy": policy, **headers}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _body(self) -> Any:
        self._unread = False
        length = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not length.isdecimal():
            self.close_connection = True
            raise _Refuse(411, "send the length of the body")
        if int(length) > self.max_body:
            self.close_connection = True
            raise _Refuse(413, f"at most {self.max_body} bytes")
        if self.headers.get_content_type() != "application/json":
            self.close_connection = True
            raise _Refuse(415, "send application/json")
        try:
            return json.loads(self.rfile.read(int(length)).decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        except (ValueError, RecursionError):
            raise _Refuse(400, "the body is not valid JSON") from None

    def _serve(self) -> None:
        self._unread = self.headers.get("Content-Length", "0") != "0" or "Transfer-Encoding" in self.headers
        try:
            port = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host") not in hosts or self.headers.get("Origin") not in {None, *(f"http://{h}" for h in hosts)}:
                self.close_connection = True
                raise _Refuse(403, "this service answers its own page and local programs only")
            path = unquote(urlsplit(self.path).path)
            page = {"/": ("studio.html", "text/html"), "/studio.js": ("studio.js", "text/javascript"), "/admin": ("admin.html", "text/html"), "/admin.js": ("admin.js", "text/javascript"), "/lab": ("lab.html", "text/html"), "/lab.js": ("lab.js", "text/javascript")}.get(path)
            if page and self.command == "GET":
                return self._send(200, (Path(__file__).parent / "web" / page[0]).read_text(encoding="utf-8"), page[1])
            given = self.headers.get("Authorization", "").encode("utf-8", "replace")
            admin = path.startswith("/v1/admin/")
            if not hmac.compare_digest(given, b"Bearer " + (self.server.admin_token if admin else self.server.token).encode()):
                self.close_connection = True
                raise _Refuse(401, f"send the {'admin' if admin else 'access'} token as Authorization: Bearer ...")
            self._route(path.strip("/").split("/"))
        except _Refuse as exc:
            self._send(exc.status, {"error": {"message": exc.message}})
        except KeyError:
            self._send(404, {"error": {"message": "not found"}})
        except IBMQuantumError as exc:
            status = next((s for kind, s in ((IBMCredentialsError, 424), (IBMProgramError, 422), (IBMLimitError, 429), (IBMUnavailableError, 503)) if isinstance(exc, kind)), 502)
            self._send(status, {"error": exc.to_dict()})
        except SecurityError as exc:
            self._send(403, {"error": exc.to_dict()})
        except JobStateError as exc:
            self._send(409, {"error": exc.to_dict()})
        except ResourceLimitExceeded as exc:
            self._send(429, {"error": exc.to_dict()}, Retry_After="5")
        except ValidationError as exc:
            self._send(400, {"error": exc.to_dict()})
        except (ConnectionError, socket.timeout):
            self.close_connection = True
        except Exception:
            self.close_connection = True
            self._send(500, {"error": {"message": "internal error"}})
        finally:
            if self._unread:  # what was not read must not be taken for the next request
                self.close_connection = True

    do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = _serve

    def _route(self, p: list[str]) -> None:
        s: CompileService = self.server.service
        match (self.command, *p):
            case ("POST", "v1", "compile"):
                key = self.headers.get("Idempotency-Key")
                if key is not None and not 1 <= len(key) <= 200:
                    raise _Refuse(400, "a key has 1 to 200 characters")
                body = self._body()
                self._send(202, s.job(s.submit(body, key=key)))
            case ("POST", "v1", "canvas"):
                from .report_a30 import canvas_source
                self._send(200, {"source": canvas_source(self._body())})
            case ("GET", "v1", "jobs", job):
                self._send(200, s.job(job))
            case ("DELETE", "v1", "jobs", job):
                self._send(202, s.cancel(job))
            case (_, "v1", "ibm", *rest):
                self._send(202 if self.command == "POST" else 200, self.server.ibm.use(self.command, tuple(rest), self._body() if self.command == "POST" else None, s.document))
            case (_, "v1", "lab", "runs", *rest):
                self._send(202 if self.command == "POST" else 200, self.server.lab.use(self.command, tuple(rest), self._body() if self.command == "POST" else None, s.document))
            case (_, "v1", "admin", "ibm", *rest):
                body = self._body() if self.command == "PUT" else None
                self._send(200, self.server.ibm.admin(self.command, tuple(rest), body))
            case ("GET", "v1", "programs"):
                self._send(200, {"programs": s.programs()})
            case ("GET", "v1", "programs", file, "versions"):
                self._send(200, {"file": file, "versions": s.versions(file)})
            case ("GET", "v1", "programs", file, "versions", n, *part) if n.isascii() and n.isdecimal() and len(n) < 10 and len(part) < 2:
                d = s.document(file, int(n))
                self._part(d, part[0] if part else "")
            case _:
                raise KeyError

    def _part(self, d: dict[str, Any], part: str) -> None:
        tag = {"ETag": f'"{d["sha256"]}"'}
        if part == "":
            return self._send(200, d, **tag)
        if part == "report":
            from .report_a30 import explain_page
            return self._send(200, explain_page(d), "text/html", **tag)
        if part in {"qasm3", "sq"}:
            from .quantum.circuit_ir import CircuitIR
            from .stack_a24 import export_report
            r = export_report(CircuitIR.from_dict(d["circuit"]), part)
            return self._send(200, {"format": part, "payload": r["payload"], "losses": r["losses"]}, **tag)
        raise KeyError(part)


class CompileServer(ThreadingHTTPServer):
    """The HTTP part. ``with CompileServer(folder) as server`` listens in the background until the end of the block."""

    daemon_threads, allow_reuse_address = True, False

    def __init__(self, home: str | Path, *, port: int = 0, token: str | None = None, admin_token: str | None = None, ibm: IBMDesk | None = None, **options: Any):
        self.token, self.admin_token = token or secrets.token_urlsafe(24), admin_token or secrets.token_urlsafe(24)
        if any(len(t) < 16 or not t.isascii() or not t.isprintable() for t in (self.token, self.admin_token)) or self.token == self.admin_token:
            raise ValidationError("a token needs at least 16 plain characters, and the admin token must be another one")
        super().__init__(("127.0.0.1", port), _Handler)
        try:
            self.service = CompileService(home, **options)
            self.ibm = ibm or IBMDesk()
            self.lab = DeviceLab(Path(home) / "lab.db")
        except BaseException:
            self.server_close()
            raise

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    def handle_error(self, request, client_address):
        pass  # a caller that hangs up is not an error of the service

    def __enter__(self) -> "CompileServer":
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()
        self.server_close()
        self.service.close()
        self.ibm.close()
        self.lab.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sansqrit.service_a30", description="Compile service and circuit editor for this computer")
    p.add_argument("--home", required=True, help="folder for jobs and results")
    p.add_argument("--port", type=int, default=0, help="0 picks a free port")
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args(argv)
    with CompileServer(a.home, port=a.port, workers=a.workers) as server:
        print(json.dumps({"url": server.url, "token": server.token, "editor": f"{server.url}/#{server.token}", "lab": f"{server.url}/lab#{server.token}", "admin": f"{server.url}/admin#{server.admin_token}"}), flush=True)
        try:
            while True:
                time.sleep(3600)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["CompileServer", "CompileService"]
