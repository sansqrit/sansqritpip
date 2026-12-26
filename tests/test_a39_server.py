"""Alpha 39: the service over the network: REST, the client with its repetitions, MCP, and certificates."""
import http.client
import io
import json
import os
import re
import secrets
import socket
import ssl
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import sansqrit as sq
from sansqrit.client_a39 import Client, ServiceError
from sansqrit.contract_a39 import mcp_tools, openapi
from sansqrit.errors import BudgetExceededError, JobStateError, ResourceLimitExceeded, SecurityError, UnknownFunctionError, ValidationError
from sansqrit.gateway_a39 import Gateway, Limits, offered
from sansqrit.gateway_server_a39 import GatewayServer, McpTools, serve_stdio, service_key
from sansqrit.identity_a39 import Grant, IdentityProvider
from sansqrit.registry import REGISTRY
from sansqrit.usage_a39 import Tariff

BAG = {"values": [6, 5], "weights": [3, 2], "capacity": 4}
RUN = "/v1/functions/optimization.knapsack/jobs"


@pytest.fixture(scope="module", autouse=True)
def clean_registry():
    yield
    REGISTRY._entries.pop("service.call", None)  # other tests count the registered functions


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with Gateway(tmp_path_factory.mktemp("service"), secrets.token_bytes(32), tariff=Tariff("t1", {"job": "0.01", "second": "0.01"}), limits=Limits(seconds=30, per_minute=100_000)) as g, GatewayServer(g, origins=("https://app.example",)) as s:
        s.token = g.workspace.add_actor("acme", "ana", ["planner"])
        s.other = g.workspace.add_actor("other", "eve", ["planner"])
        yield s
        assert s.errors == []


@pytest.fixture
def client(server):
    return Client(server.url, server.token, sleep=lambda s: time.sleep(min(s, 0.1)))


def ask(server, method, path, body=None, token=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", server.server_address[1], timeout=60)
    data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.request(method, path, data, {"Authorization": f"Bearer {token or server.token}", **({"Content-Type": "application/json"} if data is not None else {}), **{k.replace("_", "-"): v for k, v in headers.items()}})
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, r.headers, json.loads(raw) if raw else None


# ------------------------------------------------------------------ REST
def test_the_client_gives_what_the_library_gives(client):
    r = client.run("optimization.knapsack", **BAG)
    assert r["objective"] == sq.run("optimization.knapsack", **BAG).objective and r["passport"]
    assert client.contract == "1.0" and client.health()["status"] == "ready"
    assert [f["name"] for f in client.functions()] == offered()
    assert client.plan("optimization.knapsack", BAG)["quote"]["price"] == 0.31 and client.usage()["charged"] > 0
    assert client.jobs()[0]["state"] == "done"


def test_every_answer_has_the_promised_form(server, client):
    jsonschema = pytest.importorskip("jsonschema")
    document = json.loads(json.dumps(openapi()))
    jobs = client.submit("optimization.knapsack", BAG)["id"]
    client.wait(jobs)
    seen = 0
    for method, path, template, body in (("GET", "/v1/health", None, None), ("GET", "/v1/functions", None, None), ("GET", "/v1/jobs?limit=2", "/v1/jobs", None), ("GET", f"/v1/jobs/{jobs}", "/v1/jobs/{job}", None), ("GET", f"/v1/jobs/{jobs}/result", "/v1/jobs/{job}/result", None),
                                         ("GET", "/v1/usage", None, None), ("POST", RUN, None, {"inputs": BAG}), ("POST", RUN.replace("/jobs", "/plan"), None, {"inputs": BAG}), ("DELETE", f"/v1/jobs/{jobs}", "/v1/jobs/{job}", None),
                                         ("GET", "/v1/jobs/q_0000000000000000", "/v1/jobs/{job}", None), ("POST", RUN, None, {"inputs": {}}), ("POST", RUN, None, {"inputs": BAG, "options": {"max_price": 0}})):
        status, _, answer = ask(server, method, path, body)
        promised = document["paths"][template or path][method.lower()]["responses"]
        assert str(status) in promised, (method, path, status)
        schema = promised[str(status)]["content"]["application/json"]["schema"]
        jsonschema.Draft202012Validator({**schema, "components": document["components"]}).validate(answer)
        seen += 1
    assert seen == 12


def test_errors_arrive_as_python_exceptions(client):
    for call, kind in ((lambda: client.plan("optimization.nothing", BAG), UnknownFunctionError), (lambda: client.plan("optimization.knapsack", {"values": [1]}), ValidationError),
                       (lambda: client.submit("optimization.knapsack", BAG, max_price=0.0), BudgetExceededError), (lambda: client.submit("optimization.knapsack", {**BAG, "values": [1] * 200_001}), ResourceLimitExceeded)):
        with pytest.raises(kind) as info:
            call()
        assert info.value.details["request_id"]
    client.submit("optimization.knapsack", BAG, key="same")
    with pytest.raises(JobStateError):
        client.submit("optimization.knapsack", {**BAG, "capacity": 3}, key="same")
    with pytest.raises(ServiceError):
        client.job("q_0000000000000000")


def test_what_comes_from_outside_is_refused_at_the_door(server):
    port = server.server_address[1]
    assert ask(server, "GET", "/v1/jobs", token="sqt_wrong")[0] == 401 and ask(server, "GET", "/v1/jobs", token="a.b.c")[0] == 401
    assert ask(server, "GET", "/openapi.json", Host=f"evil.example:{port}")[0] == 403  # a web page that points its own name to this computer
    assert ask(server, "GET", "/v1/jobs", Origin="https://evil.example")[0] == 403 and ask(server, "GET", "/v1/jobs", Origin="https://app.example")[0] == 200
    assert ask(server, "PUT", "/v1/jobs")[0] == 405 and ask(server, "GET", "/v1/other")[0] == 404 and ask(server, "GET", "/v1/usage?token=x")[0] == 400 and ask(server, "GET", "/v1/jobs?limit=0")[0] == 400
    for body, status in ((b"{", 400), (b'{"inputs": {}, "inputs": {}}', 400), (b'{"inputs": NaN}', 400), (b"\xff", 400), (b"[" * 100_000, 400)):
        assert ask(server, "POST", RUN, body)[0] == status
    assert ask(server, "POST", RUN, b"{}", Content_Type="text/plain")[0] == 415
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(f"POST {RUN} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {server.token}\r\nContent-Type: application/json\r\nContent-Length: 99999999\r\n\r\n".encode())
        assert s.recv(100).startswith(b"HTTP/1.1 413")  # without reading the body
    with socket.create_connection(("127.0.0.1", port), timeout=10) as s:
        s.sendall(f"POST {RUN} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {server.token}\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nContent-Length: 5\r\n\r\n0\r\n\r\nGET /v1/jobs HTTP/1.1\r\n\r\n".encode())
        answer = b""
        while part := s.recv(4096):
            answer += part
        assert answer.startswith(b"HTTP/1.1 411") and answer.count(b"HTTP/1.1") == 1  # the rest is not taken for a second request


def test_a_job_of_another_tenant_looks_like_one_that_does_not_exist(server, client):
    id = client.submit("optimization.knapsack", BAG)["id"]
    for method, path in (("GET", f"/v1/jobs/{id}"), ("GET", f"/v1/jobs/{id}/result"), ("DELETE", f"/v1/jobs/{id}")):
        mine, none = ask(server, method, path, token=server.other), ask(server, method, path.replace(id, "q_" + "0" * 16), token=server.other)
        assert mine[0] == none[0] == 404 and mine[2]["error"] == none[2]["error"]


def test_a_new_rights_check_at_every_call(server):
    g = server.gateway
    token = g.workspace.add_actor("acme", "tom", ["planner"])
    assert ask(server, "GET", "/v1/jobs", token=token)[0] == 200
    admin = g.sign_in(g.workspace.add_actor("acme", "boss", ["admin"]))
    admin.deactivate("tom")
    assert ask(server, "GET", "/v1/jobs", token=token)[0] == 401


def test_company_accounts_over_http(tmp_path):
    jwt, ec = pytest.importorskip("jwt"), pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    private = ec.generate_private_key(ec.SECP256R1())
    public = {k: v for k, v in json.loads(jwt.algorithms.ECAlgorithm.to_jwk(private.public_key())).items() if k != "key_ops"} | {"kid": "x"}
    provider = IdentityProvider("https://i.example", audience="sansqrit", keys=[public], groups={"north": Grant("acme", ("planner",), functions=("optimization.*",)), "audit": Grant("acme", ("auditor",))})
    make = lambda groups, **c: jwt.encode({"iss": "https://i.example", "aud": "sansqrit", "sub": "u1", "iat": time.time(), "exp": time.time() + 60, "groups": groups, **c}, private, algorithm="ES256", headers={"kid": "x"})  # noqa: E731
    with Gateway(tmp_path / "s", secrets.token_bytes(32), identity=provider, workers=0) as g, GatewayServer(g) as s:
        assert ask(s, "POST", RUN, {"inputs": BAG}, token=make(["north"]))[0] == 202
        assert ask(s, "POST", RUN, {"inputs": BAG}, token=make(["audit"]))[0] == 403  # the group was taken away
        assert ask(s, "POST", "/v1/functions/health.staff_rostering/plan", {"inputs": {"staff": ["a"], "days": ["m"], "shifts": ["e"], "demand": [["m", "e", 1]]}}, token=make(["north"]))[0] == 403
        assert ask(s, "GET", "/v1/jobs", token=make(["north"], exp=time.time() - 100))[0] == 401
        auditor = g.sign_in(g.workspace.add_actor("acme", "audrey", ["auditor"]))
        assert "roles changed" in json.dumps(auditor.audit(), default=str)
        boss = g.sign_in(g.workspace.add_actor("acme", "boss", ["admin"]))
        boss.deactivate(provider.verify(make(["north"])).actor)
        assert ask(s, "GET", "/v1/jobs", token=make(["north"]))[0] == 401  # switched off here, whatever the provider says


# ------------------------------------------------------------------ repetition
class Broken(ThreadingHTTPServer):
    """Passes requests on, but fails as planned: before the service sees them, or after it has answered."""

    daemon_threads = True

    def __init__(self, target, plan):
        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def hang_up(self):
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_RDWR)

            def do(self):
                outer, body = self.server, self.rfile.read(int(self.headers.get("Content-Length", 0)))
                outer.keys.append(self.headers.get("Idempotency-Key"))
                step = outer.plan.pop(0) if outer.plan else "pass"
                if step == "drop before":
                    return self.hang_up()
                if isinstance(step, int):
                    self.send_response(step)
                    self.send_header("Retry-After", "3")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                c = http.client.HTTPConnection("127.0.0.1", outer.target)
                c.request(self.command, self.path, body or None, {k: v for k, v in self.headers.items() if k != "Host"})
                r = c.getresponse()
                data = r.read()
                if step == "drop after":
                    return self.hang_up()
                self.send_response(r.status)
                for k, v in r.headers.items():
                    if k not in ("Date", "Server"):
                        self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)
            do_GET = do_POST = do_DELETE = do
        super().__init__(("127.0.0.1", 0), H)
        self.target, self.plan, self.keys, self.url = target, plan, [], f"http://127.0.0.1:{self.server_address[1]}"
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()

    def handle_error(self, request, client_address):
        pass


@pytest.mark.parametrize("plan", [["drop before"], ["drop after"], [503, 429], ["drop after", 502, "drop before", "drop after"]])
def test_a_repeated_submission_is_one_job_and_one_charge(server, plan):
    pauses, b = [], Broken(server.server_address[1], list(plan))
    try:
        before = len(Client(server.url, server.token).jobs())
        c = Client(b.url, server.token, sleep=pauses.append)
        job = c.submit("optimization.knapsack", BAG)
        assert len(set(b.keys)) == 1 and len(b.keys) == len(plan) + 1 == len(pauses) + 1
        assert len(Client(server.url, server.token).jobs()) == before + 1 and Client(server.url, server.token).jobs()[0]["id"] == job["id"]
        if plan == [503, 429]:
            assert min(pauses) >= 3  # as the service asked
    finally:
        b.shutdown()
        b.server_close()


def test_the_client_stops_repeating_and_checks_the_contract(server, monkeypatch):
    b = Broken(server.server_address[1], [503] * 9)
    try:
        with pytest.raises(ServiceError, match="503"):
            Client(b.url, server.token, attempts=3, sleep=lambda s: None).usage()
        b.plan[:] = ["drop before"] * 9
        with pytest.raises(ServiceError, match="no answer after 3"):
            Client(b.url, server.token, attempts=3, sleep=lambda s: None).usage()
    finally:
        b.shutdown()
        b.server_close()
    import sansqrit.client_a39 as module
    monkeypatch.setattr(module, "CONTRACT_VERSION", "2.0")
    with pytest.raises(ServiceError, match="speaks contract 1.0"):
        Client(server.url, server.token).usage()
    for url, kind in (("http://planning.example", SecurityError), ("ftp://a", ValidationError), ("https://a/b", ValidationError), ("https://u:p@a", ValidationError)):
        with pytest.raises(kind):
            Client(url, "t")
    with pytest.raises(ValidationError):
        Client(server.url, "a\nb")
    assert server.token not in repr(Client(server.url, server.token))


def test_retry_after_the_limit(tmp_path):
    with Gateway(tmp_path / "s", secrets.token_bytes(32), limits=Limits(per_minute=2), workers=0) as g, GatewayServer(g) as s:
        s.token, pauses = g.workspace.add_actor("acme", "ana", ["planner"]), []
        assert [ask(s, "GET", "/v1/jobs")[0] for _ in range(3)] == [200, 200, 429]
        status, headers, _ = ask(s, "GET", "/v1/jobs")
        assert status == 429 and 1 <= int(headers["Retry-After"]) <= 60
        with pytest.raises(Exception):
            Client(s.url, s.token, attempts=2, sleep=pauses.append).usage()
        assert pauses and pauses[0] >= 1


# ------------------------------------------------------------------ MCP
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}


def rpc(server, method, params=None, *, headers=None, id=1, token=None):
    params = {**(params or {}), "_meta": META}
    h = {"MCP_Protocol_Version": "2026-07-28", "Mcp_Method": method, **({"Mcp_Name": params["name"]} if "name" in params else {}), **(headers or {})}
    return ask(server, "POST", "/mcp", {"jsonrpc": "2.0", "id": id, "method": method, "params": params}, token=token, **{k: v for k, v in h.items() if v is not None})


def test_tools_of_the_current_protocol(server):
    assert rpc(server, "server/discover")[2]["result"]["supportedVersions"] == ["2026-07-28"]
    tools, cursor = [], None
    while True:
        r = rpc(server, "tools/list", {"cursor": cursor} if cursor else {})[2]["result"]
        tools += r["tools"]
        cursor = r.get("nextCursor")
        if cursor is None:
            break
    assert tools == json.loads(json.dumps(mcp_tools())) and len(tools) == 116
    r, end = rpc(server, "tools/call", {"name": "optimization-knapsack", "arguments": {"inputs": BAG}})[2]["result"], time.monotonic() + 120
    while r["structuredContent"]["result"] is None and time.monotonic() < end:  # a busy computer: the job comes back unfinished, and one asks again
        assert r["structuredContent"]["job"]["state"] in ("waiting", "running")
        time.sleep(0.5)
        r = rpc(server, "tools/call", {"name": "job_result", "arguments": {"job": r["structuredContent"]["job"]["id"]}})[2]["result"]
    assert r["isError"] is False and r["structuredContent"]["result"]["objective"] == sq.run("optimization.knapsack", **BAG).objective and json.loads(r["content"][0]["text"]) == r["structuredContent"]
    same = rpc(server, "tools/call", {"name": "job_result", "arguments": {"job": r["structuredContent"]["job"]["id"]}})[2]["result"]
    assert same["structuredContent"]["result"] == r["structuredContent"]["result"]
    assert rpc(server, "tools/call", {"name": "job_result", "arguments": {"job": r["structuredContent"]["job"]["id"]}}, token=server.other)[2]["result"]["isError"]  # not the caller's job
    assert rpc(server, "tools/call", {"name": "usage", "arguments": {}})[2]["result"]["structuredContent"]["charged"] > 0


def test_mcp_refuses_what_does_not_fit(server):
    for name, arguments, word in (("optimization-knapsack", {"inputs": {"values": [1]}}, "SQ-207"), ("optimization-knapsack", {"inputs": {**BAG, "data": "C:/secret"}}, "SQ-207"), ("optimization-knapsack", {"inputs": BAG, "options": {"max_price": 0}}, "SQ-"), ("job_cancel", {"job": "q_" + "0" * 16}, "SQ-600")):
        r = rpc(server, "tools/call", {"name": name, "arguments": arguments})[2]["result"]
        assert r["isError"] and word in r["content"][0]["text"]
    for method, params, headers, code in (("tools/call", {"name": "nothing", "arguments": {}}, {}, -32602), ("tools/list", {"cursor": "x"}, {}, -32602), ("prompts/list", {}, {}, -32601), ("tools/list", {}, {"Mcp_Method": "tools/call"}, -32020), ("tools/list", {}, {"Mcp_Method": None}, -32020),
                                          ("tools/list", {}, {"MCP_Protocol_Version": "2025-06-18"}, -32020)):
        status, _, answer = rpc(server, method, params, headers=headers)
        assert answer["error"]["code"] == code and status >= 400, method
    assert ask(server, "GET", "/mcp")[0] == 405 and ask(server, "POST", "/mcp", {}, token="sqt_x")[0] == 401
    for body, code in ((b"{", -32700), ([], -32600), ({"jsonrpc": "1.0", "id": 1, "method": "x"}, -32600), ({"jsonrpc": "2.0", "id": None, "method": "ping"}, -32600), ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": []}, -32602)):
        assert ask(server, "POST", "/mcp", body)[2]["error"]["code"] == code
    assert ask(server, "POST", "/mcp", {"jsonrpc": "2.0", "method": "notifications/initialized"})[0] == 202


@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18", "2025-11-25", "1999-01-01"])
def test_tools_of_the_protocols_with_a_handshake(server, version):
    plain = lambda method, params=None, **h: ask(server, "POST", "/mcp", {"jsonrpc": "2.0", "id": 7, "method": method, "params": params or {}}, **h)  # noqa: E731
    agreed = plain("initialize", {"protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})[2]["result"]["protocolVersion"]
    assert agreed == (version if version != "1999-01-01" else "2025-11-25")
    assert plain("ping", MCP_Protocol_Version=agreed)[2]["result"] == {} and len(plain("tools/list", MCP_Protocol_Version=agreed)[2]["result"]["tools"]) == 50
    assert not plain("tools/call", {"name": "usage"}, MCP_Protocol_Version=agreed)[2]["result"]["isError"]
    assert plain("tools/list", MCP_Protocol_Version="1999-01-01")[2]["error"]["code"] == -32022


def test_mcp_over_lines(server):
    g = server.gateway
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}, {"jsonrpc": "2.0", "method": "notifications/initialized"}, {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "usage"}}]
    out = io.BytesIO()
    serve_stdio(g, server.token, read=io.BytesIO(b"\n".join(json.dumps(x).encode() for x in lines) + b"\nnot json\n\n"), write=out)
    answers = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [a.get("id") for a in answers] == [1, 2, None] and answers[2]["error"]["code"] == -32700
    with pytest.raises(SecurityError):
        serve_stdio(g, "sqt_wrong", read=io.BytesIO(b""), write=out)
    assert McpTools(g).answer(g.sign_in(server.token), {"jsonrpc": "2.0", "id": 1, "method": "nothing"})[0] == 200  # no HTTP status without HTTP


def test_the_official_client_of_the_protocol(server, tmp_path):
    """Another implementation, made by the authors of the protocol, reads the tools and runs one."""
    pytest.importorskip("mcp")
    program = tmp_path / "program.py"
    program.write_text('''
import asyncio, json, sys
import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

async def main(url, token, mode):
    async with httpx2.AsyncClient(headers={"Authorization": f"Bearer {token}"}, timeout=60) as http:
        async with Client(streamable_http_client(url, http_client=http), mode=mode) as c:
            tools, cursor = [], None
            while True:
                r = await c.list_tools(cursor=cursor)
                tools += r.tools
                cursor = r.next_cursor
                if not cursor:
                    break
            r = await c.call_tool("optimization-knapsack", {"inputs": {"values": [6, 5], "weights": [3, 2], "capacity": 4}})
            bad = await c.call_tool("optimization-knapsack", {"inputs": {}})
            print(json.dumps([len(tools), r.structured_content["result"]["objective"], bad.is_error]))
asyncio.run(main(*sys.argv[1:]))
''', encoding="utf-8")
    for mode in ("auto", "legacy", "2026-07-28"):
        r = subprocess.run([sys.executable, "-P", "-W", "ignore", str(program), f"{server.url}/mcp", server.token, mode], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        assert json.loads(r.stdout.splitlines()[-1]) == [116, sq.run("optimization.knapsack", **BAG).objective, True], mode


# ------------------------------------------------------------------ certificates and start
def _certificates(folder):
    x509, hashes, ser, ec = (pytest.importorskip(f"cryptography.{m}") for m in ("x509", "hazmat.primitives.hashes", "hazmat.primitives.serialization", "hazmat.primitives.asymmetric.ec"))
    import datetime
    import ipaddress
    now = datetime.datetime.now(datetime.timezone.utc)

    def make(name, issuer=None, issuer_key=None, ca=False):
        k = ec.generate_private_key(ec.SECP256R1())
        subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
        b = (x509.CertificateBuilder().subject_name(subject).issuer_name(issuer or subject).public_key(k.public_key()).serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(days=1)).not_valid_after(now + datetime.timedelta(days=1))
             .add_extension(x509.BasicConstraints(ca, None), True).add_extension(x509.SubjectKeyIdentifier.from_public_key(k.public_key()), False))
        if ca:
            b = b.add_extension(x509.KeyUsage(True, False, False, False, False, True, True, False, False), True)
        else:
            b = b.add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1")), x509.DNSName("localhost")]), False)
            b = b.add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(issuer_key.public_key()), False)
        c = b.sign(issuer_key or k, hashes.SHA256())
        (folder / f"{name}.pem").write_bytes(c.public_bytes(ser.Encoding.PEM))
        (folder / f"{name}.key").write_bytes(k.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
        return subject, k
    ca = make("ca", ca=True)
    for name in ("server", "client"):
        make(name, *ca)
    make("stranger-ca", ca=True)
    return {p.name: str(p) for p in folder.iterdir()}


def test_a_private_network_needs_certificates_on_both_sides(tmp_path):
    (tmp_path / "c").mkdir()
    f = _certificates(tmp_path / "c")
    with Gateway(tmp_path / "s", secrets.token_bytes(32), workers=0) as g, GatewayServer(g, certificate=f["server.pem"], certificate_key=f["server.key"], client_ca=f["ca.pem"]) as s:
        token = g.workspace.add_actor("acme", "ana", ["planner"])
        assert s.url.startswith("https://") and Client(s.url, token, ca=f["ca.pem"], certificate=(f["client.pem"], f["client.key"])).usage()["charged"] == 0
        with pytest.raises(ServiceError):
            Client(s.url, token, ca=f["ca.pem"], attempts=1).usage()  # without a certificate of its own
        with pytest.raises(ServiceError):
            Client(s.url, token, ca=f["ca.pem"], certificate=(f["stranger-ca.pem"], f["stranger-ca.key"]), attempts=1).usage()
        with pytest.raises(SecurityError, match="not trusted"):
            Client(s.url, token, ca=f["stranger-ca.pem"], certificate=(f["client.pem"], f["client.key"])).usage()
        old = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        old.check_hostname, old.verify_mode = False, ssl.CERT_NONE
        old.minimum_version, old.maximum_version = ssl.TLSVersion.TLSv1, ssl.TLSVersion.TLSv1_1
        with pytest.raises(OSError), socket.create_connection(s.server_address, timeout=10) as raw:
            old.wrap_socket(raw)
        with socket.create_connection(s.server_address, timeout=10):  # a caller that says nothing holds up nobody
            assert Client(s.url, token, ca=f["ca.pem"], certificate=(f["client.pem"], f["client.key"]), timeout=5).health()["status"] == "ready"


@pytest.mark.parametrize("host", ["10.0.0.1", "192.168.1.5", "0.0.0.0", "8.8.8.8"])
def test_without_a_certificate_only_this_computer_is_served(tmp_path, host):
    with Gateway(tmp_path / "s", secrets.token_bytes(32), workers=0) as g:
        with pytest.raises(SecurityError):
            GatewayServer(g, host=host)
        with pytest.raises(ValidationError):
            GatewayServer(g, client_ca="ca.pem")
        if host in ("0.0.0.0", "8.8.8.8"):
            with pytest.raises(SecurityError, match="private network"):
                GatewayServer(g, host=host, certificate="c.pem")


def test_the_programs_of_the_command_line(tmp_path):
    home, base = str(tmp_path / "s"), [sys.executable, "-W", "ignore", "-m", "sansqrit.gateway_server_a39"]
    run = lambda *a: subprocess.run([*base, *a], capture_output=True, text=True, timeout=120)  # noqa: E731
    token = json.loads(run("add", "--home", home, "--tenant", "acme", "--name", "ana", "--role", "planner").stdout)["token"]
    assert json.loads(run("budget", "--home", home, "--tenant", "acme", "--amount", "5").stdout)["budget"] == "5"
    key = service_key(home)
    assert len(key) == 32 == len(service_key(home)) and service_key(home) == key and (os.name == "nt" or (tmp_path / "s" / "service.key").stat().st_mode & 0o77 == 0)
    p = subprocess.Popen([*base, "serve", "--home", home, "--price-per-job", "0.5"], stdout=subprocess.PIPE, text=True)
    try:
        about = json.loads(p.stdout.readline())
        c = Client(about["url"], token)
        assert re.fullmatch(r"http://127\.0\.0\.1:\d+", about["url"]) and c.run("optimization.knapsack", **BAG)["feasible"] and c.usage()["charged"] == 0.5 and c.usage()["budget"] == 5
    finally:
        p.kill()
        p.wait()
    with Gateway(home, key, workers=0) as g:  # the other commands do not change the prices
        assert dict(g.usage.tariff.prices) == {"job": "0.5", "second": "0"}
    r = subprocess.run([*base, "mcp", "--home", home, "--workers", "0"], input='{"jsonrpc": "2.0", "id": 1, "method": "ping"}\n', capture_output=True, text=True, timeout=120, env={**os.environ, "SANSQRIT_TOKEN": token})
    assert json.loads(r.stdout) == {"id": 1, "jsonrpc": "2.0", "result": {}}
    (tmp_path / "s" / "service.key").write_bytes(b"short")
    with pytest.raises(SecurityError, match="damaged"):
        service_key(home)


# ------------------------------------------------------------------ what a review of the service found
def _raw(server, *lines, body=b""):
    """Everything that comes back for hand-made bytes until the service hangs up."""
    with socket.create_connection(("127.0.0.1", server.server_address[1]), timeout=20) as s:
        s.sendall("\r\n".join([*lines, "", ""]).encode() + body)
        answer = b""
        while part := s.recv(4096):
            answer += part
        return answer


@pytest.mark.parametrize("extra", ["Content-Length: 5\r\nContent-Length: 40", "Content-Length : 5", "Transfer-Encoding: chunked", "Content-Length: 5\r\nTransfer-Encoding : chunked", "X-A: 1\r\n Content-Length: 5",
                                   "Host: evil.example", "Authorization: Bearer x", "Idempotency-Key: a\r\nIdempotency-Key: b", "no colon\r\nContent-Length: 5"])
def test_a_request_that_two_programs_could_read_differently_ends_the_connection(server, extra):
    port = server.server_address[1]
    hidden = f"GET /v1/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode()
    answer = _raw(server, "GET /v1/jobs HTTP/1.1", f"Host: 127.0.0.1:{port}", f"Authorization: Bearer {server.token}", extra, body=hidden)
    assert re.match(rb"HTTP/1.1 4(00|11) ", answer) and answer.count(b"HTTP/1.1 ") == 1


def test_slow_and_too_many_callers_hold_up_nobody(server, monkeypatch):
    port = server.server_address[1]
    monkeypatch.setattr("sansqrit.gateway_server_a39._Handler.timeout", 1.0)
    with GatewayServer(server.gateway, per_address=3) as small:
        at = ("127.0.0.1", small.server_address[1])
        start, slow = time.monotonic(), [socket.create_connection(at, timeout=20) for _ in range(3)]
        time.sleep(0.2)
        with socket.create_connection(at, timeout=20) as fourth:
            try:
                assert fourth.recv(10) == b""  # hung up at once
            except ConnectionError:
                pass
        assert time.monotonic() - start < 1
        try:
            for k in range(40):  # one byte now and then; every one of them is within the time of a single read
                slow[0].sendall(b"GET /v1/health HTTP/1.1\r\nX: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"[k:k + 1])
                time.sleep(0.1)
            ended = False
        except ConnectionError:
            ended = True
        assert ended and time.monotonic() - start < 4
        for s in slow:
            s.close()
        time.sleep(0.2)
        assert small._open == {} == small._watched
        c = http.client.HTTPConnection(*at, timeout=20)
        for _ in range(2):  # the same connection answers again, also after a job that takes longer than the time for a request
            c.request("GET", "/v1/health")
            assert c.getresponse().read()
        c.close()
    assert ask(server, "GET", "/v1/health")[0] == 200 and port == server.server_address[1]


def test_an_allowed_web_page_can_call_the_service(server):
    status, headers, _ = ask(server, "OPTIONS", RUN, Origin="https://app.example", Access_Control_Request_Method="POST")
    assert status == 204 and headers["Access-Control-Allow-Origin"] == "https://app.example" and "Authorization" in headers["Access-Control-Allow-Headers"] and "POST" in headers["Access-Control-Allow-Methods"]
    assert ask(server, "GET", "/v1/jobs", Origin="https://app.example")[1]["Access-Control-Allow-Origin"] == "https://app.example"
    status, headers, _ = ask(server, "OPTIONS", RUN, Origin="https://evil.example")
    assert status == 403 and "Access-Control-Allow-Origin" not in headers and ask(server, "OPTIONS", RUN)[0] == 405
    assert "Access-Control-Allow-Origin" not in ask(server, "GET", "/v1/jobs")[1]


def test_one_bad_line_does_not_end_the_service_over_lines(server, monkeypatch):
    call = lambda n, capacity: {"jsonrpc": "2.0", "id": n, "method": "tools/call", "params": {"name": "optimization-knapsack", "arguments": {"inputs": {**BAG, "capacity": capacity}}}}  # noqa: E731
    name = next(t["name"] for t in mcp_tools() if "knapsack" in t["name"])
    lines, out = [call(1, 10 ** 400), {"jsonrpc": "2.0", "id": 2, "method": "ping"}, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}], io.BytesIO()
    lines[0]["params"]["name"] = name
    real = McpTools._list
    monkeypatch.setattr(McpTools, "_list", lambda self, params: 1 / 0)
    serve_stdio(server.gateway, server.token, read=io.BytesIO(b"\n".join(json.dumps(x).encode() for x in lines) + b"\n"), write=out)
    monkeypatch.setattr(McpTools, "_list", real)
    a, b, c = (json.loads(x) for x in out.getvalue().splitlines())
    assert a["result"]["isError"] and "too large" in a["result"]["content"][0]["text"] and b["result"] == {} and c["error"] == {"code": -32603, "message": "internal error"}


def test_requests_beside_a_huge_plan_are_answered(server):
    """Before, one such request stopped the whole service for everybody."""
    huge, out = {"staff": ["A", "B", "C"], "shifts": ["day"], "demand": 1, "days": 1_000_000_000}, []
    t = threading.Thread(target=lambda: out.append(ask(server, "POST", "/v1/functions/health.staff_rostering/plan", {"inputs": huge})))
    t.start()
    slowest = 0.0
    while t.is_alive():
        start = time.monotonic()
        assert ask(server, "GET", "/v1/jobs")[0] == 200
        slowest = max(slowest, time.monotonic() - start)
        time.sleep(0.1)
    assert out[0][0] == 422 and slowest < 5


def test_the_usual_port_may_be_left_out_of_the_name(server, monkeypatch):
    from http.server import ThreadingHTTPServer as Base
    real = Base.server_bind

    def bind(self):
        real(self)
        self.server_address = (self.server_address[0], 80)
    monkeypatch.setattr(GatewayServer, "server_bind", bind, raising=False)
    s = GatewayServer(server.gateway)
    s.server_close()
    assert {"127.0.0.1", "127.0.0.1:80", "localhost"} <= s.names
    monkeypatch.undo()
    s = GatewayServer(server.gateway)
    s.server_close()
    assert "127.0.0.1" not in s.names
