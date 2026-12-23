"""Addresses, credentials, paged services, malicious files and offline runs."""
import email.utils
import io
import json
import logging
import os
import pickle
import socket
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sansqrit.errors import ResourceLimitExceeded, SecurityError, SolverUnavailableError, ValidationError
from sansqrit.fetch_a26 import SecretStore, check_file, check_url, deployment_check, download, from_env, from_file, load_checked, offline, read_rest

PUBLIC = "93.184.216.34"


# ------------------------------------------------------------------ addresses
@pytest.mark.parametrize("url", [
    "http://api.example.com/", "ftp://api.example.com/", "file:///etc/passwd", "https://evil.example/", "https://api.example.com.evil.example/", "https://api.example.com@evil.example/",
    "https://user:pw@api.example.com/", "https://api.example.com:8443/", "https://127.0.0.1/", "https://2130706433/", "https://0x7f000001/", "https://[::1]/", "https://169.254.169.254/latest/meta-data",
    "https://api.example.com/\r\nHost: evil", "https://api.example.com\\@evil.example/", "https://localhost/", "https:///x", "https://api.example.com:99999/", "gopher://api.example.com/", "javascript:alert(1)", 5])
def test_unsafe_addresses_are_refused(url):
    with pytest.raises(SecurityError):
        check_url(url, hosts=["api.example.com", "127.0.0.1", "localhost", "2130706433", "0x7f000001", "169.254.169.254", "::1"], resolve=lambda h, p: [PUBLIC])


@pytest.mark.parametrize("address", ["127.0.0.1", "10.1.2.3", "192.168.0.1", "172.16.0.9", "169.254.169.254", "0.0.0.0", "100.64.0.1", "224.0.0.1", "::1", "fe80::1", "fc00::1", "::ffff:10.0.0.1", "64:ff9b::7f00:1", "2002:7f00:1::"])
def test_names_that_lead_inside_are_refused(address):
    with pytest.raises(SecurityError, match="not public"):
        check_url("https://api.example.com/", hosts=["api.example.com"], resolve=lambda h, p: [PUBLIC, address])


def test_allowed_addresses_are_fixed():
    calls = []
    u = check_url("https://API.Example.com/a?b=1#c", hosts=["api.example.com"], resolve=lambda h, p: calls.append(h) or [PUBLIC])
    assert (u.host, u.port, u.target, u.address) == ("api.example.com", 443, "/a?b=1", PUBLIC) and calls == ["api.example.com"]
    assert check_url("https://x.example.com/", hosts=[".example.com"], resolve=lambda h, p: [PUBLIC]).target == "/"
    with pytest.raises(SecurityError):
        check_url("https://badexample.com/", hosts=[".example.com"], resolve=lambda h, p: [PUBLIC])
    with pytest.raises(SecurityError, match="public"):
        check_url("https://api.example.com/", hosts=["api.example.com"], resolve=lambda h, p: [])


# ------------------------------------------------------------------ service
@pytest.fixture
def service():
    """A local service. ``answers`` maps a path to a list of (status, headers, body), used one after the other; the last one stays."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            server.seen.append((self.path, self.headers.get("Authorization")))
            answer = server.answers[self.path]
            status, headers, body = answer(self) if callable(answer) else answer.pop(0) if len(answer) > 1 else answer[0]
            if status == "drop":
                self.connection.close()
                return
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    server.handle_error = lambda *a: None
    server.seen, server.answers = [], {}
    server.url = f"http://127.0.0.1:{server.server_address[1]}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def read(server, path="/r", **k):
    waits = []
    k = {"key": "id", "hosts": ["127.0.0.1"], "local": True, "sleep": waits.append, "timeout": 5, **k}
    out = read_rest(server.url + path, **k)
    return [r["id"] for r in out["rows"]], out, waits


def page(ids, **more):
    return 200, {}, {"items": [{"id": i, "v": i * 10} for i in ids], **more}


def test_throttling_and_faults_leave_no_duplicates_and_no_gaps(service):
    service.answers = {
        "/r": [(429, {"Retry-After": "2"}, {}), page([1, 2, 3], next="/r?p=2")],
        "/r?p=2": [(503, {}, {}), (429, {"Retry-After": email.utils.formatdate(time.time() + 30, usegmt=True)}, {}), ("drop", {}, b""), page([3, 4, 5], next=service.url + "/r?p=3")],  # 3 appears again
        "/r?p=3": [page([6])]}
    ids, out, waits = read(service)
    assert ids == [1, 2, 3, 4, 5, 6]
    assert out["report"]["duplicates"] == 1 and out["report"]["repeated"] == 4 and out["report"]["pages"] == 3 and out["report"]["requests"] == 7
    assert waits[0] == 2 and waits[1] == 0.5 and 25 < waits[2] <= 30 and waits[3] == 2.0 and sum(waits) == out["report"]["waited"]


def test_cursor_pages_and_changed_rows(service):
    service.answers = {"/r?size=2": [page([1, 2], next="a b")], "/r?size=2&after=a+b": [(200, {}, {"items": [{"id": 2, "v": 99}, {"id": 3, "v": 30}]})]}
    with pytest.raises(ValidationError, match="different content"):
        read(service, "/r?size=2", cursor="after")
    ids, out, _ = read(service, "/r?size=2", cursor="after", on_conflict="last")
    assert ids == [1, 2, 3] and out["rows"][1]["v"] == 99 and out["report"]["updated"] == 1


def test_endless_and_wrong_services_are_stopped(service):
    service.answers = {"/busy": [(429, {"Retry-After": "100"}, {})], "/loop": [page([1], next="/loop")], "/many": lambda h: page([len(service.seen)], next=f"/many?{len(service.seen)}"), "/gone": [(404, {}, {})],
                       "/away": [(302, {"Location": "https://evil.example/"}, {})], "/out": [page([1], next="https://evil.example/x")], "/text": [(200, {}, b"<html>")], "/nokey": [(200, {}, {"items": [{"x": 1}]})],
                       "/twice": [(200, {}, b'{"items": [{"id": 1, "id": 2}]}')], "/nan": [(200, {}, b'{"items": [{"id": 1, "v": NaN}]}')]}
    with pytest.raises(ResourceLimitExceeded, match="wait"):
        read(service, "/busy", max_wait=250)
    assert len(service.seen) == 3
    with pytest.raises(ValidationError, match="circle"):
        read(service, "/loop")
    with pytest.raises(ResourceLimitExceeded):
        read(service, "/many", max_rows=0)
    for path in ("/away", "/out"):
        with pytest.raises(SecurityError):
            read(service, path)
    for path in ("/gone", "/text", "/nokey", "/twice", "/nan"):
        with pytest.raises(ValidationError):
            read(service, path)
    service.answers["/big"] = [(200, {}, b"x" * 5000)]
    with pytest.raises(ResourceLimitExceeded):
        download(check_url(service.url + "/big", hosts=["127.0.0.1"], local=True), max_bytes=1000)


# ------------------------------------------------------------------ credentials
def test_rotated_credentials_work_without_changing_the_program(service, tmp_path, monkeypatch):
    f = tmp_path / "token"
    f.write_text("first-token-123\n")
    valid = {"token": "first-token-123"}

    def guarded(h):
        return page([1]) if h.headers.get("Authorization") == f"Bearer {valid['token']}" else (401, {}, {})

    service.answers = {"/r": guarded}
    store = SecretStore({"erp": from_file(f), "env": from_env("A26_TOKEN")})
    secret = store["erp"]
    assert read(service, secret=secret)[0] == [1]
    valid["token"] = "second-token-456"
    f.write_text("second-token-456")
    assert read(service, secret=secret)[0] == [1] and store.versions("erp") == 2
    valid["token"] = "third-token-789"  # changed at the service first; the file follows while the request is under way

    def late(h):
        r = guarded(h)
        f.write_text("third-token-789")
        return r

    service.answers = {"/r": late}
    ids, out, _ = read(service, secret=secret)
    assert ids == [1] and out["report"]["requests"] == 2
    valid["token"] = "revoked-everything"
    with pytest.raises(ValidationError, match="401"):
        read(service, secret=secret)
    monkeypatch.setenv("A26_TOKEN", "from-environment")
    assert store["env"].use() == "from-environment"


def test_credentials_do_not_reach_logs_or_stored_data(tmp_path, monkeypatch):
    f = tmp_path / "token"
    f.write_text('old "secret" value')
    store = SecretStore({"erp": from_file(f)})
    s = store["erp"]
    s.use()
    f.write_text("new+secret/value=")
    s.use()
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.addFilter(store.filter())
    log = logging.getLogger("a26.secret")
    log.propagate = False
    log.addHandler(handler)
    import base64
    import urllib.parse
    forms = ["new+secret/value=", 'old "secret" value', urllib.parse.quote("new+secret/value=", safe=""), base64.b64encode(b"new+secret/value=").decode(), json.dumps('old "secret" value')[1:-1], b"new+secret/value=".hex()]
    try:
        for x in forms:
            log.warning("call with %s here", x)
        log.warning("%r %s", s, s)
        try:
            raise RuntimeError(f"refused {forms[0]}")
        except RuntimeError:
            log.exception("failed")
    finally:
        log.removeHandler(handler)
    text = stream.getvalue()
    assert not any(x in text for x in forms) and text.count("[removed]") >= len(forms) and "hidden" in text and "RuntimeError" in text
    for x in forms:
        with pytest.raises(SecurityError):
            store.check({"result": [1, {"note": f"see {x}"}]})
        with pytest.raises(SecurityError):
            store.check({x: 1})
        with pytest.raises(SecurityError):
            store.check([x.encode()])
    circle = [1]
    circle.append(circle)
    assert store.check(circle) is circle
    assert store.check({"result": 1}) == {"result": 1}
    with pytest.raises(SecurityError):
        pickle.dumps(s)
    with pytest.raises(TypeError):
        json.dumps(s)
    f.unlink()
    with pytest.raises(SecurityError) as e:
        s.use()
    assert str(f) not in str(e.value)
    f.write_text("short")
    with pytest.raises(SecurityError):
        s.use()
    with pytest.raises(ValidationError):
        store["other"]


# ------------------------------------------------------------------ files
def workbook(path, parts=(), sheet="<worksheet><sheetData/></worksheet>"):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", "<Types/>")
        z.writestr("xl/workbook.xml", "<workbook/>")
        z.writestr("xl/worksheets/sheet1.xml", sheet)
        for name, data in parts:
            z.writestr(name, data)
    return path


@pytest.mark.parametrize("name, content, reason", [
    ("a.csv", b"PK\x03\x04rest", "zip"), ("a.csv", b"MZ\x90\x00", "program"), ("a.xlsx", b"id,amount\n1,2\n", "text"), ("a.csv", b"id\n=cmd|' /C calc'!A0\n", "execute"), ("a.csv", b"id\n@SUM(A1)\n", "execute"),
    ("a.csv", b"id\n+cmd|x\n", "execute"), ("a.csv", b"a;b\n1;=1+1\n", "execute"), ("a.csv", b"id\n1\x002\n", "zero"), ("a.csv", b"id\n\xff\xfe\n", "UTF-8"), ("a.csv", b'id\n"open\n', "malformed"),
    ("a.json", b"[" * 5000 + b"]" * 5000, "deep"), ("a.json", b'{"a": 1, "a": 2}', "twice"), ("a.json", b"[NaN]", "number"), ("a.ndjson", b'{"a": 1}\n{"a": \n', "valid"), ("a.parquet", b"PAR1garbage", "damaged"),
    ("a.exe", b"MZ", "type"), ("a.xlsm", b"PK\x03\x04", "type"), ("a.xlsx", b"PK\x03\x04broken", "damaged")])
def test_malicious_text_files_are_refused(tmp_path, name, content, reason):
    p = tmp_path / name
    p.write_bytes(content)
    with pytest.raises(SecurityError, match=reason):
        check_file(p)


def test_malicious_workbooks_are_refused(tmp_path):
    p = tmp_path / "w.xlsx"
    entity = '<!DOCTYPE x [<!ENTITY a "aaaa">]><worksheet/>'
    for parts, sheet, reason in ([("xl/vbaProject.bin", b"x")], None, "macros"), ([("xl/externalLinks/externalLink1.xml", "<x/>")], None, "other files"), ([("../../evil.xml", "<x/>")], None, "unsafe names"), \
            ([], entity, "entities"), ([], " " * 65530 + entity, "entities"), ([], '<worksheet><c><f>1+1</f></c></worksheet>', "execute"), ([("xl/big.bin", b"\0" * (30 << 20))], None, "unpacks"), \
            ([("xl/other.xml", "<x/>".encode("utf-16"))], None, "UTF-8"):
        workbook(p, parts, sheet or "<worksheet/>")
        with pytest.raises(SecurityError, match=reason):
            check_file(p)
    workbook(p, [], '<worksheet><c><f>1+1</f></c></worksheet>')
    assert check_file(p, formulas="keep")["type"] == "xlsx"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("readme.txt", "x")
    with pytest.raises(SecurityError, match="not a workbook"):
        check_file(p)
    with pytest.raises(ResourceLimitExceeded):
        check_file(p, max_bytes=10)
    with pytest.raises(SecurityError):
        check_file(tmp_path / "missing.csv")


def test_ordinary_files_are_read(tmp_path, monkeypatch):
    monkeypatch.setenv("SANSQRIT_WORKSPACE", str(tmp_path))
    (tmp_path / "a.csv").write_text("id,change,note\n1,-5.5,a - b\n2,+3,-\n", encoding="utf-8")
    assert [r["change"] for r in load_checked(tmp_path / "a.csv")] == [-5.5, 3]
    (tmp_path / "a.json").write_text('[{"id": 1, "t": "[[[[ {{{"}]')
    assert load_checked(tmp_path / "a.json") == [{"id": 1, "t": "[[[[ {{{"}]
    from sansqrit.data_io import write_table
    for name in ("a.xlsx", "a.parquet"):
        try:
            write_table([{"id": 1, "v": 2.5}, {"id": 2, "v": -1.0}], tmp_path / name)
        except (SolverUnavailableError, ImportError):
            continue
        assert load_checked(tmp_path / name) == [{"id": 1, "v": 2.5}, {"id": 2, "v": -1.0}]


# ------------------------------------------------------------------ offline
def test_offline_blocks_other_computers_and_records_the_attempt(service):
    with offline() as log:
        for call in (lambda: socket.create_connection(("93.184.216.34", 80), 1), lambda: socket.getaddrinfo("example.com", 80), lambda: socket.gethostbyname("example.com"),
                     lambda: socket.socket(socket.AF_INET, socket.SOCK_DGRAM).sendto(b"x", ("8.8.8.8", 53))):
            with pytest.raises(SecurityError, match="offline"):
                call()
        errors = []
        t = threading.Thread(target=lambda: errors.append(pytest.raises(SecurityError, socket.getaddrinfo, "example.com", 80)))
        t.start()
        t.join()
        assert len(errors) == 1 and len(log) == 5
        socket.create_connection(("127.0.0.1", service.server_address[1]), 2).close()  # this computer stays reachable
        with offline() as inner:
            pass
        assert inner == [] and pytest.raises(SecurityError, socket.gethostbyname, "example.com")
    before = len(log)
    s = socket.socket()
    s.settimeout(0.01)
    try:
        s.connect(("192.0.2.1", 9))  # reserved for documentation; nobody answers, but nothing blocks the attempt
    except OSError:
        pass
    finally:
        s.close()
    assert len(log) == before


def test_reference_workload_gives_the_recorded_results_without_a_network():
    r = deployment_check()
    assert r["ok"], r
    assert r["blocked_connections"] == [] and r["different"] == []


def test_reference_workload_from_the_command_line():
    r = subprocess.run([sys.executable, "-W", "ignore", "-m", "sansqrit.fetch_a26"], capture_output=True, text=True, timeout=300, env={**os.environ, "HTTPS_PROXY": "http://192.0.2.1:9"})
    assert r.returncode == 0, r.stderr[-800:]
    assert json.loads(r.stdout)["ok"]
