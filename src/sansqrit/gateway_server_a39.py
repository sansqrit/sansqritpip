"""REST interface and MCP tools for ``gateway_a39``.

    python -m sansqrit.gateway_server_a39 add  --home service --tenant acme --name ana --role planner     # prints a token once
    python -m sansqrit.gateway_server_a39 serve --home service --port 8080
    SANSQRIT_TOKEN=... python -m sansqrit.gateway_server_a39 mcp --home service                           # tools over stdin and stdout

    GET /openapi.json describes every address; POST /mcp speaks the Model Context Protocol, 2026-07-28 and the versions with a
    handshake from 2025-03-26 to 2025-11-25.

Without a certificate the service listens on the loopback address only. With ``--certificate`` and ``--certificate-key`` it can
listen on an address of a private network, and ``--client-ca`` also asks callers for a certificate. It never calls out, except
to load the public keys of a configured identity provider.

The key file in the folder protects tokens and the audit record. Back it up apart from the data and let nobody else read it.
"""
from __future__ import annotations

import argparse
import functools
import ipaddress
import json
import logging
import os
import re
import secrets
import socket
import ssl
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import parse_qsl, unquote, urlsplit

from .contract_a39 import CONTRACT_VERSION, MAX_INPUT_BYTES, check, mcp_tools, openapi, tool_name
from .errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SansqritError, SecurityError, UnknownFunctionError, ValidationError
from .gateway_a39 import Gateway, Limits, TooManyRequests, offered

log = logging.getLogger("sansqrit.service")
MODERN, LEGACY = ("2026-07-28",), ("2025-03-26", "2025-06-18", "2025-11-25")
_META = "io.modelcontextprotocol/"
_PAGE = 50


@functools.lru_cache(maxsize=4)
def _document(versions: tuple[str, ...] | None) -> bytes:
    return json.dumps(openapi(versions), sort_keys=True).encode()


@functools.lru_cache(maxsize=4)
def _tools(versions: tuple[str, ...] | None) -> tuple[dict[str, Any], ...]:
    return tuple(mcp_tools(versions))


def _info() -> dict[str, str]:
    from . import __version__
    return {"name": "sansqrit", "title": "Sansqrit functions", "version": __version__}


def _finite(value: Any) -> Any:
    """JSON has no infinity; a result that holds one gives null at that place."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    return [_finite(v) for v in value] if isinstance(value, (list, tuple)) else value


def _json(value: Any) -> str:
    return json.dumps(_finite(value), sort_keys=True, allow_nan=False)


def status_of(exc: SansqritError) -> int:
    """The HTTP status of an error. One table for all addresses."""
    for kind, status in ((TooManyRequests, 429), (BudgetExceededError, 402), (UnknownFunctionError, 404), (JobStateError, 409)):
        if isinstance(exc, kind):
            return status
    if isinstance(exc, SecurityError):
        return 403 if exc.code != "SQ-707" else 503
    return 400 if exc.code == "SQ-207" else 422 if isinstance(exc, (ValidationError, ResourceLimitExceeded)) else 422


# ------------------------------------------------------------------ MCP
class RpcError(Exception):
    def __init__(self, code: int, message: str, data: Any = None, status: int = 400):
        self.code, self.message, self.data, self.status = code, message, data, status

    def body(self, id: Any = None) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": id, "error": {"code": self.code, "message": self.message, **({"data": self.data} if self.data is not None else {})}}


class McpTools:
    """The functions of a gateway as MCP tools. ``answer`` takes one message and gives the reply, or None for a notification."""

    def __init__(self, gateway: Gateway, *, wait: float = 25.0):
        self.gateway, self.wait = gateway, wait

    def answer(self, who: Any, message: Any, headers: Mapping[str, str] | None = None) -> tuple[int, dict[str, Any] | None]:
        """HTTP status and reply. ``headers`` are the HTTP headers in lower case; None means stdio, where there are none."""
        id = message.get("id") if isinstance(message, dict) else None
        try:
            if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or not isinstance(message.get("method"), str) or isinstance(id, (bool, float, dict, list)):
                raise RpcError(-32600, "one JSON-RPC 2.0 request at a time")
            method, params = message["method"], message.get("params", {})
            if "id" not in message:
                return 202, None
            if id is None:
                raise RpcError(-32600, "id must be a text or a whole number")
            if not isinstance(params, dict):
                raise RpcError(-32602, "params must be an object")
            meta = params.get("_meta") if isinstance(params.get("_meta"), dict) else {}
            modern = f"{_META}protocolVersion" in meta or bool(headers) and headers.get("mcp-protocol-version", "") in MODERN
            result = self._modern(who, method, params, meta, headers) if modern else self._legacy(who, method, params, headers)
            return 200, {"jsonrpc": "2.0", "id": id, "result": result}
        except RpcError as exc:
            return exc.status if headers is not None else 200, exc.body(id if isinstance(id, (str, int)) else None)

    def _modern(self, who, method, params, meta, headers) -> dict[str, Any]:
        version = meta.get(f"{_META}protocolVersion")
        if headers is not None:
            wanted = {"mcp-protocol-version": version, "mcp-method": method, **({"mcp-name": params.get("name")} if method == "tools/call" else {})}
            for name, value in wanted.items():
                if headers.get(name) != value:
                    raise RpcError(-32020, f"the header {name} is missing or differs from the message")
        if version not in MODERN:
            raise RpcError(-32022, "unsupported protocol version", {"supported": list(MODERN), "requested": version})
        if not isinstance(meta.get(f"{_META}clientCapabilities"), dict):
            raise RpcError(-32602, f"_meta needs {_META}clientCapabilities")
        more = {"resultType": "complete", "_meta": {f"{_META}serverInfo": _info()}}
        if method == "server/discover":
            return {**more, "supportedVersions": list(MODERN), "capabilities": {"tools": {}}, "instructions": self._about(), "ttlMs": 300_000, "cacheScope": "public"}
        if method == "tools/list":
            return {**more, **self._list(params), "ttlMs": 300_000, "cacheScope": "public"}
        if method == "tools/call":
            return {**more, **self._call(who, params)}
        raise RpcError(-32601, f"unknown method {method[:100]}", status=404)

    def _legacy(self, who, method, params, headers) -> dict[str, Any]:
        if method == "initialize":
            asked = params.get("protocolVersion")
            return {"protocolVersion": asked if asked in LEGACY else LEGACY[-1], "capabilities": {"tools": {}}, "serverInfo": _info(), "instructions": self._about()}
        given = (headers or {}).get("mcp-protocol-version")
        if given is not None and given not in LEGACY:
            raise RpcError(-32022, "unsupported protocol version", {"supported": [*MODERN, *LEGACY], "requested": given})
        if method == "ping":
            return {}
        if method == "tools/list":
            return self._list(params)
        if method == "tools/call":
            return self._call(who, params)
        raise RpcError(-32601, f"unknown method {method[:100]}", status=404 if method != "server/discover" else 400)

    def _about(self) -> str:
        return "Planning, scheduling, routing and quantum functions of Sansqrit. Every result has a passport that says how it was computed and checked."

    def _list(self, params) -> dict[str, Any]:
        cursor, tools = params.get("cursor", "0"), _tools(self.gateway.versions())
        if not isinstance(cursor, str) or not re.fullmatch(r"[0-9]{1,6}", cursor) or int(cursor) > len(tools):
            raise RpcError(-32602, "unknown cursor")
        at = int(cursor)
        return {"tools": list(tools[at:at + _PAGE]), **({"nextCursor": str(at + _PAGE)} if at + _PAGE < len(tools) else {})}

    def _call(self, who, params) -> dict[str, Any]:
        name, given = params.get("name"), params.get("arguments", {})
        tool = next((t for t in _tools(self.gateway.versions()) if t["name"] == name), None)
        if tool is None:
            raise RpcError(-32602, f"unknown tool {str(name)[:100]}")
        try:
            check(given, tool["inputSchema"], "arguments")
            g = self.gateway
            if name == "usage":
                out: Any = g.usage_report(who)
            elif name in ("job_result", "job_cancel"):
                job = g.cancel(who, given["job"]) if name == "job_cancel" else g.job(who, given["job"])
                out = {"job": job, "result": g.result(who, job["id"]) if job["state"] == "done" else None}
            else:
                function = next(f for f in offered() if tool_name(f) == name)
                job = g.wait(who, g.submit(who, function, given)["id"], self.wait)
                out = {"job": job, "result": g.result(who, job["id"]) if job["state"] == "done" else None}
                if job["state"] == "failed":
                    return self._failed(job["error"] or {"message": "the job failed"})
        except SansqritError as exc:
            return self._failed(exc.to_dict())
        except KeyError:
            return self._failed({"code": "SQ-600", "message": "there is no such job"})
        out = _finite(out)
        return {"content": [{"type": "text", "text": _json(out)}], "structuredContent": out, "isError": False}

    @staticmethod
    def _failed(error: Mapping[str, Any]) -> dict[str, Any]:
        return {"content": [{"type": "text", "text": _json({"error": dict(error)})}], "isError": True}


def serve_stdio(gateway: Gateway, token: str, *, read: Any = None, write: Any = None) -> None:
    """One message per line, for programs that start this one as their child. Ends with the end of the input."""
    read, write = read or sys.stdin.buffer, write or sys.stdout.buffer
    tools = McpTools(gateway)
    gateway.sign_in(token)
    while True:
        line = read.readline((MAX_INPUT_BYTES << 1) + 1)
        if not line:
            return
        if not line.strip():
            continue
        try:
            message = json.loads(line.decode("utf-8"))
        except (ValueError, RecursionError):
            reply: Any = RpcError(-32700, "not a line of JSON").body()
        else:
            try:
                who = gateway.sign_in(token)  # again for every message, so that a removed account stops at once
                gateway.count(who)
                reply = tools.answer(who, message)[1]
            except SansqritError as exc:
                reply = RpcError(-32603, exc.message).body(message.get("id") if isinstance(message, dict) else None)
            except Exception as exc:  # one message must not end the service for the others
                log.error("mcp: %s", type(exc).__name__)
                reply = RpcError(-32603, "internal error").body(message.get("id") if isinstance(message, dict) and isinstance(message.get("id"), (str, int)) else None)
        if reply is not None:
            write.write(_json(reply).encode() + b"\n")
            write.flush()


# ------------------------------------------------------------------ HTTP
class _Refuse(Exception):
    def __init__(self, status: int, message: str, code: str = "SQ-207", **headers: str):
        self.status, self.message, self.code, self.headers = status, message, code, headers


class _Handler(BaseHTTPRequestHandler):
    server_version, sys_version, protocol_version, timeout = "sansqrit", "", "HTTP/1.1", 30
    _id, _unread = "", False

    def log_message(self, format, *args):  # noqa: A002 - name set by the base class
        pass

    def handle(self) -> None:
        if isinstance(self.connection, ssl.SSLSocket):
            try:  # the handshake is done here, so that a slow caller holds up nobody else
                self.connection.settimeout(self.timeout)
                self._until(self.timeout)
                self.connection.do_handshake()
            except (OSError, ValueError):
                return
            finally:
                self._until(None)
        super().handle()

    def _until(self, seconds: float | None) -> None:
        """The caller has this long to send what comes next; a byte now and then does not extend it."""
        self.server.watch(self.connection, seconds)  # type: ignore[attr-defined]

    def handle_one_request(self) -> None:
        self._until(self.timeout)
        try:
            super().handle_one_request()
        finally:
            self._until(None)

    def _send(self, status: int, body: Any, **headers: str) -> None:
        data = body if isinstance(body, bytes) else b"" if body is None else _json(body).encode()
        self.send_response(status)
        origin = self.headers.get("Origin") if self.headers else None
        if origin is not None and origin in self.server.origins:  # type: ignore[attr-defined]
            headers = {"Access_Control_Allow_Origin": origin, "Vary": "Origin", "Access_Control_Expose_Headers": "Location, Retry-After, Sansqrit-Contract, X-Request-Id", **headers}
        for k, v in {**({"Content-Type": "application/json"} if data else {}), "Content-Length": str(len(data)), "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Request-Id": self._id, "Sansqrit-Contract": CONTRACT_VERSION, **headers}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _fail(self, status: int, error: Mapping[str, Any], **headers: str) -> None:
        self._send(status, {"error": dict(error), "request_id": self._id}, **headers)

    def _body(self) -> Any:
        length = self.headers.get("Content-Length", "")
        if not re.fullmatch(r"[0-9]{1,10}", length):
            raise _Refuse(411, "send the length of the body")
        if int(length) > MAX_INPUT_BYTES + 65536:
            raise _Refuse(413, f"at most {MAX_INPUT_BYTES} bytes")
        if self.headers.get_content_type() != "application/json":
            raise _Refuse(415, "send application/json")
        self._until(self.timeout)
        data = self.rfile.read(int(length))
        self._until(None)
        if len(data) != int(length):
            raise _Refuse(400, "the body ended too early")
        self._unread = False
        try:
            return json.loads(data.decode("utf-8"), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)), object_pairs_hook=_once)
        except (ValueError, RecursionError):
            raise _Refuse(400, "the body is not valid JSON") from None

    def _serve(self) -> None:
        self._until(None)
        self._id, self._unread = secrets.token_hex(8), True
        try:
            self._plain_headers()
            self._unread = self.headers.get("Content-Length", "0") != "0"
            self._route()
        except _Refuse as exc:
            self._fail(exc.status, {"code": exc.code, "message": exc.message}, **exc.headers)
        except SansqritError as exc:  # before KeyError, because an unknown function is both
            status = status_of(exc)
            self._fail(status, exc.to_dict(), **({"Retry_After": str(exc.details.get("retry_after", 5))} if status in (429, 503) else {}))
        except KeyError:
            self._fail(404, {"code": "SQ-404", "message": "not found"})
        except (ConnectionError, socket.timeout, ssl.SSLError):
            self.close_connection = True
        except Exception as exc:
            self.server.errors.append((self._id, type(exc).__name__))
            self._fail(500, {"code": "SQ-999", "message": "internal error"})
        finally:
            if self._unread:  # what was not read must not be taken for the next request
                self.close_connection = True

    do_GET = do_POST = do_DELETE = do_PUT = do_PATCH = do_HEAD = do_OPTIONS = _serve

    def _plain_headers(self) -> None:
        """Refuse everything that this service and a gateway in front of it could read in two ways."""
        h = self.headers
        if h.defects or h.get_payload() or any("\r" in v or "\n" in v for v in h.values()):
            raise _Refuse(400, "the headers are not well formed")
        if "Transfer-Encoding" in h:
            raise _Refuse(411, "send the length of the body")
        for name in ("Host", "Content-Length", "Content-Type", "Authorization", "Origin", "Idempotency-Key", "Mcp-Protocol-Version", "Mcp-Method", "Mcp-Name"):
            if len(h.get_all(name, [])) > 1:
                raise _Refuse(400, f"the header {name} is given twice")

    def _route(self) -> None:
        server: GatewayServer = self.server  # type: ignore[assignment]
        if self.headers.get("Host", "").lower() not in server.names:
            raise _Refuse(403, "this name does not belong to the service", "SQ-705")
        if self.headers.get("Origin") is not None and self.headers["Origin"] not in server.origins:
            raise _Refuse(403, "web pages of this origin may not call the service", "SQ-705")
        if self.command == "OPTIONS":  # a browser asks before it calls from one of the allowed pages; without an origin nobody asks
            if self.headers.get("Origin") is None:
                raise _Refuse(405, "only for web pages", Allow="GET, POST, DELETE")
            return self._send(204, None, Access_Control_Allow_Methods="GET, POST, DELETE", Access_Control_Allow_Headers="Authorization, Content-Type, Idempotency-Key, Mcp-Protocol-Version, Mcp-Method, Mcp-Name, traceparent", Access_Control_Max_Age="600")
        url = urlsplit(self.path)
        p = [unquote(x) for x in url.path.strip("/").split("/")]
        if p in (["openapi.json"], ["v1", "health"]):
            if self.command != "GET":
                raise _Refuse(405, "only GET", Allow="GET")
            if p == ["openapi.json"]:
                return self._send(200, _document(server.gateway.versions()))
            h = server.gateway.health()
            return self._send(200 if h["status"] == "ready" else 503, h)
        given = self.headers.get("Authorization", "")
        if not given.startswith("Bearer ") or not given.isascii():
            raise _Refuse(401, "send a token as Authorization: Bearer ...", "SQ-705", WWW_Authenticate="Bearer")
        try:
            who = server.gateway.sign_in(given[7:].strip())
        except SecurityError as exc:
            if exc.code == "SQ-707":
                raise
            raise _Refuse(401, exc.message, exc.code, WWW_Authenticate='Bearer error="invalid_token"') from None
        server.gateway.count(who)
        if p == ["mcp"]:
            return self._mcp(server, who)
        self._rest(server.gateway, who, p, dict(parse_qsl(url.query, keep_blank_values=True)))

    def _mcp(self, server: "GatewayServer", who: Any) -> None:
        if self.command != "POST":
            raise _Refuse(405, "only POST", Allow="POST")
        try:
            message = self._body()
        except _Refuse as exc:
            if exc.status != 400:
                raise
            return self._send(400, RpcError(-32700, exc.message).body())
        status, reply = server.tools.answer(who, message, {k.lower(): v for k, v in self.headers.items()})
        self._send(status, reply)

    def _rest(self, g: Gateway, who: Any, p: list[str], query: dict[str, str]) -> None:
        known = {("v1", "functions"): "GET", ("v1", "jobs"): "GET", ("v1", "usage"): "GET"}
        if query and p != ["v1", "jobs"] or set(query) - {"after", "limit"}:
            raise _Refuse(400, "unknown query parameter")
        match (self.command, *p):
            case ("GET", "v1", "functions"):
                self._send(200, g.functions(who))
            case ("POST", "v1", "functions", name, "plan"):
                self._send(200, g.plan(who, name, self._body()))
            case ("POST", "v1", "functions", name, "jobs"):
                job = g.submit(who, name, self._body(), key=self.headers.get("Idempotency-Key"), trace=self.headers.get("traceparent"))
                self._send(202, job, Location=f"/v1/jobs/{job['id']}")
            case ("GET", "v1", "jobs"):
                n = query.get("limit", "50")
                if not re.fullmatch(r"[0-9]{1,3}", n):
                    raise _Refuse(400, "limit must be 1 to 200")
                self._send(200, g.jobs(who, after=query.get("after"), limit=int(n)))
            case ("GET", "v1", "jobs", job):
                self._send(200, g.job(who, job))
            case ("DELETE", "v1", "jobs", job):
                self._send(202, g.cancel(who, job))
            case ("GET", "v1", "jobs", job, "result"):
                self._send(200, g.result(who, job))
            case ("GET", "v1", "usage"):
                self._send(200, g.usage_report(who))
            case _:
                if tuple(p) in known:
                    raise _Refuse(405, f"only {known[tuple(p)]}", Allow=known[tuple(p)])
                raise KeyError(self.path)


def _once(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Two values for one name mean different things to different programs, so such a body is refused."""
    out = dict(pairs)
    if len(out) != len(pairs):
        raise ValueError("a name is given twice")
    return out


class GatewayServer(ThreadingHTTPServer):
    """``with GatewayServer(gateway) as server`` listens in the background until the end of the block.

    ``names`` are the host names under which callers reach the service, ``origins`` the web pages that may call it.
    At most ``connections`` calls are open at once, and ``per_address`` from one address; more are hung up on. Raise the
    second number if all callers come through one gateway.
    """

    daemon_threads, allow_reuse_address = True, False

    def __init__(self, gateway: Gateway, *, host: str = "127.0.0.1", port: int = 0, names: tuple[str, ...] = (), origins: tuple[str, ...] = (), certificate: Any = None, certificate_key: Any = None, client_ca: Any = None, tool_wait: float = 25.0, connections: int = 200, per_address: int = 50):
        if min(connections, per_address) < 1:
            raise ValidationError("the service needs at least one connection")
        address = ipaddress.ip_address(host)
        if not address.is_loopback and certificate is None:
            raise SecurityError("outside of the loopback address the service needs a certificate, because tokens would be sent in the open", code="SQ-705")
        if address.is_unspecified or address.is_global:
            raise SecurityError("give one address of a private network; for the public internet put a gateway in front", code="SQ-705")
        if client_ca is not None and certificate is None:
            raise ValidationError("client certificates need a certificate of the service")
        self.address_family = socket.AF_INET6 if address.version == 6 else socket.AF_INET
        self.gateway, self.tools, self.errors, self.secure = gateway, McpTools(gateway, wait=tool_wait), [], certificate is not None
        context = None
        if certificate is not None:
            context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            context.minimum_version = ssl.TLSVersion.TLSv1_2
            context.load_cert_chain(certificate, certificate_key)
            if client_ca is not None:
                context.verify_mode = ssl.CERT_REQUIRED
                context.load_verify_locations(client_ca)
        self.connections, self.per_address, self._open, self._watched, self._gate = connections, per_address, {}, {}, threading.Lock()
        super().__init__((host, port), _Handler)
        if context:
            self.socket = context.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)
        n, shown = self.server_address[1], f"[{host}]" if address.version == 6 else host
        bases = {shown, *(("localhost",) if address.is_loopback else ()), *names}
        usual = n == (443 if context else 80)  # programs leave the usual port out of the name
        self.names = {f"{b}:{n}".lower() for b in bases} | {b.lower() for b in (bases if usual else names)}
        self.origins, self.url = set(origins), f"{'https' if context else 'http'}://{shown}:{n}"
        self._thread: threading.Thread | None = None

    # ---- limits before anybody has signed in
    def process_request(self, request, client_address):
        with self._gate:
            mine = self._open.get(client_address[0], 0)
            full = mine >= self.per_address or sum(self._open.values()) >= self.connections
            if not full:
                self._open[client_address[0]] = mine + 1
        if full:
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._left(client_address[0])
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._left(client_address[0])

    def _left(self, address: str) -> None:
        with self._gate:
            n = self._open.get(address, 1) - 1
            if n:
                self._open[address] = n
            else:
                self._open.pop(address, None)

    def watch(self, connection: Any, seconds: float | None) -> None:
        with self._gate:
            if seconds is None:
                self._watched.pop(id(connection), None)
            else:
                self._watched[id(connection)] = (time.monotonic() + seconds, connection)

    def service_actions(self) -> None:
        """Called by the loop of the server about 20 times a second: hangs up on callers whose time is over."""
        now = time.monotonic()
        with self._gate:
            late = [k for k, (end, _) in self._watched.items() if now > end]
            gone = [self._watched.pop(k)[1] for k in late]
        for c in gone:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def handle_error(self, request, client_address):
        pass  # a caller that hangs up is not an error of the service

    def __enter__(self) -> "GatewayServer":
        self._thread = threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self.shutdown()
        self.server_close()
        if self._thread:
            self._thread.join()


# ------------------------------------------------------------------ command line
def service_key(home) -> bytes:
    """The key of the service folder; made at the first start and readable by this user only, as far as the system supports it."""
    path = Path(home) / "service.key"
    Path(home).mkdir(parents=True, exist_ok=True)
    try:
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600), "wb") as f:
            f.write(secrets.token_bytes(32))
    except FileExistsError:
        pass
    key = path.read_bytes()
    if len(key) != 32:
        raise SecurityError("the key file is damaged; restore it from your backup", code="SQ-706")
    return key


def main(argv: list[str] | None = None) -> int:
    from .governance_a25 import ROLES
    from .usage_a39 import Tariff
    p = argparse.ArgumentParser(prog="python -m sansqrit.gateway_server_a39", description="Sansqrit functions over REST and MCP")
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("add", help="add a person and print the access token")
    a.add_argument("--tenant", required=True)
    a.add_argument("--name", required=True)
    a.add_argument("--role", action="append", required=True, choices=sorted(ROLES))
    b = sub.add_parser("budget", help="set the budget per month")
    b.add_argument("--tenant", required=True)
    b.add_argument("--amount", required=True)
    s = sub.add_parser("serve", help="start the service")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=0, help="0 picks a free port")
    s.add_argument("--name", action="append", default=[], help="host name under which the service is reached")
    for o in ("--certificate", "--certificate-key", "--client-ca"):
        s.add_argument(o)
    s.add_argument("--per-address", type=int, default=50, help="open connections from one address")
    m = sub.add_parser("mcp", help="MCP over stdin and stdout; the token comes from SANSQRIT_TOKEN")
    for x in (a, b, s, m):
        x.add_argument("--home", required=True, help="folder of the service")
    for x in (s, m):
        x.add_argument("--workers", type=int, default=1)
        x.add_argument("--seconds", type=float, default=120.0, help="longest time of a job")
        x.add_argument("--price-per-second", help="kept in the folder, also for later starts without prices")
        x.add_argument("--price-per-job")
    o = p.parse_args(argv)
    job, second = getattr(o, "price_per_job", None), getattr(o, "price_per_second", None)
    tariff = None if job is None and second is None else Tariff(f"job-{job or 0}-second-{second or 0}", {"job": job or "0", "second": second or "0"})
    with Gateway(o.home, service_key(o.home), workers=getattr(o, "workers", 0), tariff=tariff, limits=Limits(seconds=getattr(o, "seconds", 120.0))) as g:
        if o.command == "add":
            print(json.dumps({"tenant": o.tenant, "name": o.name, "token": g.workspace.add_actor(o.tenant, o.name, o.role)}))
        elif o.command == "budget":
            g.usage.set_budget(o.tenant, o.amount)
            print(json.dumps({"tenant": o.tenant, "budget": o.amount}))
        elif o.command == "mcp":
            serve_stdio(g, os.environ.get("SANSQRIT_TOKEN", ""))
        else:
            with GatewayServer(g, host=o.host, port=o.port, names=tuple(o.name), certificate=o.certificate, certificate_key=o.certificate_key, client_ca=o.client_ca, per_address=o.per_address, connections=max(200, o.per_address)) as server:
                print(json.dumps({"url": server.url, "openapi": f"{server.url}/openapi.json", "mcp": f"{server.url}/mcp"}), flush=True)
                try:
                    while True:
                        time.sleep(3600)
                except KeyboardInterrupt:
                    pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["GatewayServer", "McpTools", "RpcError", "serve_stdio", "service_key", "status_of", "main"]
