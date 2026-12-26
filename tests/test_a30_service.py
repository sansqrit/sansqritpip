"""Metric streams, the compile service with real processes and HTTP, the report page and the circuit editor."""
import http.client
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

import pytest

import sansqrit
from sansqrit.compiler_a17 import visual_program
from sansqrit.device_profile import DeviceProfile
from sansqrit.errors import JobStateError, ResourceLimitExceeded, ValidationError, VerificationError
from sansqrit.metrics_a30 import MetricLog
from sansqrit.pipeline_a30 import compile_source
from sansqrit.quantum.circuit_ir import CircuitIR
from sansqrit.report_a30 import canvas_source, check_document, circuit_counts, compiled_document, explain_page, report_document

SRC = str(Path(sansqrit.__file__).resolve().parents[1])
WEB = Path(sansqrit.__file__).parent / "web"
ENV = {**os.environ, "PYTHONPATH": os.pathsep.join([SRC, *filter(None, [os.environ.get("PYTHONPATH")])])}
LINE = DeviceProfile("line", 3, ("Rz", "SX", "X", "CNOT"), ((0, 1), (1, 2)), {"Rz": 1e-9, "SX": 3e-8, "X": 3e-8, "CNOT": 3e-7, "measure": 1e-6}, (1e-4,) * 3, (1e-4,) * 3, {"CNOT": 0.01})
PROGRAM = """simulate(3) {
    q = quantum_register(3)
    c = classical_register(1)
    H(q[0])
    H(q[0])
    H(q[0])
    CNOT(q[0], q[2])
    measure(q[0], c[0])
    if c[0] == 1 { X(q[1]) }
}
"""


# ------------------------------------------------------------------ metric streams
@pytest.fixture
def log(tmp_path):
    m = MetricLog(tmp_path / "metrics.db", max_ahead=5)
    yield m
    m.close()


def test_events_are_typed_numbered_and_complete(log):
    w = log.writer("a", "job")
    assert [w.emit("loss", 0.5, step=1), w.emit("shots", 100, kind="counter"), w.emit("phase", "training", kind="state")] == [1, 2, 3]
    w.end("done")
    events = log.read("a", "job")
    assert [(e.seq, e.kind, e.name, e.value) for e in events] == [(1, "gauge", "loss", 0.5), (2, "counter", "shots", 100), (3, "state", "phase", "training"), (4, "state", "ended", "done")]
    assert [e.seq for e in log.read("a", "job", after=2)] == [3, 4] and json.dumps(events[0].to_dict())
    with pytest.raises(JobStateError):
        w.emit("loss", 0.1)
    with pytest.raises(JobStateError):
        log.writer("a", "job")
    w = log.writer("a", "other")
    for bad in ({"value": float("nan")}, {"value": "x"}, {"value": True}, {"value": -1, "kind": "counter"}, {"value": 1.5, "kind": "counter"}, {"value": 3, "kind": "state"}, {"value": 1, "kind": "odd"}, {"value": 1, "step": 1.5}):
        with pytest.raises(ValidationError):
            w.emit("x", **bad)
    with pytest.raises(ValidationError):
        w.emit("../x", 1)


def test_numbers_have_no_gaps_with_many_writers_and_readers(log):
    def work(job):
        w = log.writer("a", job)
        for k in range(60):
            w.emit("k", k, kind="counter")
        w.end()
    seen = {j: [] for j in ("x", "y", "z")}
    threads = [threading.Thread(target=work, args=(j,)) for j in seen]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for j in seen:
        seen[j] = [e.seq for e in log.follow("a", j, seconds=20)]
        assert seen[j] == list(range(1, 62))


CHILD = """
import os, sys
from sansqrit.metrics_a30 import MetricLog
w = MetricLog(sys.argv[1]).writer("a", "job")
state = w.restore() or {"k": 0, "sum": 0}
while state["k"] < 20:
    state = {"k": state["k"] + 1, "sum": state["sum"] + state["k"]}
    w.emit("sum", state["sum"], step=state["k"], kind="counter")
    if state["k"] % 5 == 0:
        w.checkpoint(state)
    if state["k"] == int(sys.argv[2]):
        os._exit(9)
w.end("done")
"""


def test_a_killed_job_goes_on_from_its_checkpoint(log):
    run = lambda stop: subprocess.run([sys.executable, "-c", CHILD, log.path, str(stop)], env=ENV, timeout=120).returncode
    assert run(13) == 9 and run(0) == 0
    events = log.read("a", "job")
    assert [e.seq for e in events] == list(range(1, len(events) + 1))
    steps = [e.step for e in events if e.name == "sum"]
    assert steps == [*range(1, 14), *range(11, 21)]  # steps 11 to 13 were not in the checkpoint and ran again
    back = next(e for e in events if e.name == "restarted")
    assert back.value == "10"  # so a reader knows that events 11 to 13 are replaced
    assert events[-2].value == sum(range(20)) and events[-1].value == "done"


def test_slow_readers_thin_out_gauges_and_hold_back_counters(log):
    w = log.writer("a", "job", patience=0.2)
    log.commit("a", "job", "slow", 0)
    numbers = [w.emit("loss", float(k)) for k in range(9)]
    assert numbers == [1, 2, 3, 4, 5, None, None, None, None]
    with pytest.raises(ResourceLimitExceeded):
        w.emit("shots", 1, kind="counter")
    log.commit("a", "job", "slow", 3)
    assert w.emit("shots", 1, kind="counter") == 7  # the last gauge goes first and says how many are missing
    held = log.read("a", "job", after=5)[0]
    assert held.value == 8.0 and held.skipped == 3
    assert sum(1 + e.skipped for e in log.read("a", "job") if e.name == "loss") == 9  # nothing disappears without being counted
    done = threading.Timer(0.3, lambda: log.commit("a", "job", "slow", 7))
    w.patience = 10
    log.commit("a", "job", "slow", 3)
    w.emit("shots", 1, kind="counter")
    done.start()
    assert w.emit("shots", 1, kind="counter") == 9  # waits until the reader has caught up
    done.join()
    with pytest.raises(ValidationError):
        log.commit("a", "job", "slow", 2)
    log.leave("a", "job", "slow")
    assert all(w.emit("loss", 0.0) for _ in range(20))


def test_cancel_takeover_and_tenants(log):
    w = log.writer("a", "job")
    w.emit("loss", 1.0)
    for f in (lambda: log.read("b", "job"), lambda: log.cancel("b", "job"), lambda: list(log.follow("b", "job")), lambda: log.commit("b", "job", "r", 0), lambda: log.position("b", "job", "r"), lambda: log.read("a", "nothing")):
        with pytest.raises(JobStateError, match="^(no job|.*no job)"):
            f()
    b = log.writer("b", "job")  # the same name belongs to another job there
    assert b.emit("loss", 2.0) == 1 and log.read("a", "job")[0].value == 1.0
    new = log.writer("a", "job")
    with pytest.raises(JobStateError, match="taken over"):
        w.emit("loss", 3.0)
    log.cancel("a", "job")
    with pytest.raises(JobStateError, match="cancelled"):
        new.emit("loss", 3.0)
    assert new.end("cancelled") == log.read("a", "job")[-1].seq and b.emit("loss", 1.0) == 2


# ------------------------------------------------------------------ report
def test_the_report_carries_its_artifact_and_true_counts():
    d = compiled_document(compile_source(PROGRAM, LINE, file="a<b>.sq"))
    page = explain_page(d)
    assert report_document(page) == d and d["sha256"] in page and d["manifest"]["circuit_sha256"] in page
    # counted from the exported text, without the functions of the report
    from sansqrit.compiler import export_circuit
    text = export_circuit(CircuitIR.from_dict({**d["circuit"], "global_phase": 0.0}), "qasm3")
    names = Counter(m[1] for m in re.finditer(r"(?:^|\{ ?)\s*(rz|sx|x|cx)\b", text, re.M))
    shown = {k: int(v) for k, v in re.findall(r'data-after="(\w+)">(\d+)<', page)}
    assert shown["two_qubit_gates"] == names["cx"] and shown["one_qubit_gates"] == names["rz"] + names["sx"] + names["x"] and shown["measurements"] == text.count("measure")
    before = {k: int(v) for k, v in re.findall(r'data-before="(\w+)">(\d+)<', page)}
    assert (before["gates"], before["two_qubit_gates"], before["measurements"]) == (5, 1, 1)
    assert "<b>" not in page.split("</style>")[1].split('<script type="application/json"')[0] and page.count("<script") == 1 and "http" not in page.split("</style>")[1].split("<script")[0].replace("http://www.w3.org/2000/svg", "").replace("http-equiv", "")
    for text in ("H(q[0])", "line 7", "removed"):
        assert text in page


def test_a_changed_report_or_document_is_refused():
    d = compiled_document(compile_source(PROGRAM))
    page = explain_page(d)
    with pytest.raises(VerificationError):
        report_document(page.replace('"depth":', '"depth": 1', 1))
    with pytest.raises(VerificationError):
        check_document({**d, "file": "other.sq"})
    with pytest.raises(ValidationError):
        report_document("<html></html>")
    evil = compiled_document(compile_source(PROGRAM.replace("simulate", "# </script><script>alert(1)</script>\nsimulate")))
    assert "<script>alert" not in explain_page(evil) and report_document(explain_page(evil)) == evil
    with pytest.raises(ResourceLimitExceeded):
        explain_page(d, max_rows=3)


def test_counts_agree_with_qiskit():
    pytest.importorskip("qiskit")
    from sansqrit.interop import to_qiskit
    c = compile_source(PROGRAM, LINE).circuit
    q, mine = to_qiskit(c), circuit_counts(c)
    ops = q.count_ops()
    assert mine["measurements"] == ops["measure"] and mine["by_name"]["CNOT"] == ops["cx"] and mine["by_name"]["Rz"] == ops["rz"]


# ------------------------------------------------------------------ editor
CANVAS = {"schema": "sansqrit.canvas/1", "qubits": 3, "clbits": 1, "operations": [
    {"id": "op1", "column": 0, "gate": "H", "wires": [0]}, {"id": "op2", "column": 1, "gate": "CNOT", "wires": [0, 2]}, {"id": "op3", "column": 1, "gate": "Rz", "wires": [1], "params": [0.1234567890123]},
    {"id": "op4", "column": 2, "gate": "measure", "wires": [0], "clbits": [0]}, {"id": "op5", "column": 3, "gate": "X", "wires": [1], "condition": [0, 1]}]}
SAME = """simulate(3) {
    q = quantum_register(3)
    c = classical_register(1)
    H(q[0])
    CNOT(q[0], q[2])
    Rz(q[1], 0.1234567890123)
    measure(q[0], c[0])
    if c[0] == 1 { X(q[1]) }
}
"""
SCRIPT = """
const S = require(process.argv[1]);
let c = S.empty(3, 1);
c = S.place(c, "H", 0, [0]);
c = S.place(c, "CNOT", 1, [0, 2]);
c = S.place(c, "Rz", 1, [1], { params: [S.angle("0.1234567890123")] });
c = S.place(c, "Y", 2, [2]);
c = S.remove(c, "op4");
c = S.place(c, "measure", 2, [0], { bit: 0 });
c = S.place(c, "X", 3, [1], { condition: [0, 1] });
const refused = [];
const wrong = [
  () => S.place(c, "X", 0, [0]), () => S.place(c, "CNOT", 5, [1, 1]), () => S.place(c, "CNOT", 5, [1]), () => S.place(c, "Rz", 5, [1]), () => S.place(c, "FOO", 5, [1]),
  () => S.place(c, "X", 5, [3]), () => S.place(c, "measure", 5, [1], { bit: 1 }), () => S.place(c, "measure", 3, [2], { bit: 0 }), () => S.resize(c, 2, 1), () => S.resize(c, 3, 0),
  () => S.angle("two"), () => S.angle(""), () => S.load({ schema: "other" })];
for (const f of wrong) { try { f(); refused.push(false); } catch (e) { refused.push(true); } }
const angles = ["pi", "-pi/4", "3*pi/2", "0.5pi", "1e-3"].map(S.angle);
console.log(JSON.stringify({ doc: S.save(c), again: S.save(S.load(JSON.parse(JSON.stringify(S.save(c))))), refused, angles, gates: S.GATES }));
"""


def test_the_canvas_and_its_program_are_the_same_circuit():
    assert canvas_source(CANVAS) == SAME
    a, b = compile_source(canvas_source(CANVAS), LINE), compile_source(SAME, LINE)
    assert a.circuit.to_dict() == b.circuit.to_dict() and a.artifact.source.to_dict() == b.artifact.source.to_dict()
    with pytest.raises(ValidationError):
        canvas_source({**CANVAS, "schema": "x"})
    with pytest.raises(ValidationError):
        canvas_source({**CANVAS, "operations": [{"id": "a", "column": 0, "gate": "H", "wires": [9]}]})


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_edits_give_the_same_circuit_as_the_written_program():
    r = subprocess.run(["node", "-e", SCRIPT, str(WEB / "studio.js")], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["refused"] == [True] * 13
    plain = lambda d: [(i.name, i.qubits, tuple(map(float, i.params)), i.clbits, i.condition) for i in visual_program(d)]
    assert plain(out["doc"]) == plain(out["again"]) == plain(CANVAS) and canvas_source(out["doc"]) == SAME
    from math import pi
    assert out["angles"] == pytest.approx([pi, -pi / 4, 3 * pi / 2, pi / 2, 1e-3], abs=1e-15)
    for gate, (wires, params) in out["gates"].items():  # every gate on offer has a program
        row = {"id": "a", "column": 0, "gate": gate, "wires": list(range(wires)), "params": [0.3] * params}
        canvas_source({"schema": "sansqrit.canvas/1", "qubits": 3, "clbits": 1, "operations": [{**row, "clbits": [0]} if gate == "measure" else row]})


def test_the_page_loads_nothing_from_elsewhere():
    text = (WEB / "studio.html").read_text(encoding="utf-8") + (WEB / "studio.js").read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text and "innerHTML" not in text and "eval(" not in text


# ------------------------------------------------------------------ service
class Client:
    def __init__(self, url, token):
        self.host, self.token = url.removeprefix("http://"), token

    def __call__(self, method, path, body=None, *, token=None, **headers):
        c = http.client.HTTPConnection(self.host, timeout=60)
        h = {"Authorization": f"Bearer {token or self.token}", **{k.replace("_", "-"): v for k, v in headers.items()}}
        if body is not None and not isinstance(body, bytes):
            body = json.dumps(body).encode()
        if body is not None:
            h.setdefault("Content-Type", "application/json")
        c.request(method, path, body, h)
        r = c.getresponse()
        text = r.read().decode("utf-8")
        self.headers = r.headers
        c.close()
        return r.status, json.loads(text) if r.headers["Content-Type"].startswith("application/json") else text

    def wait(self, job, states=("waiting", "running")):
        end = time.monotonic() + 90
        while (r := self("GET", f"/v1/jobs/{job}")[1])["state"] in states and time.monotonic() < end:
            time.sleep(0.05)
        return r


def start(home):
    p = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "sansqrit.service_a30", "--home", str(home)], env=ENV, stdout=subprocess.PIPE, text=True)
    first = json.loads(p.stdout.readline())
    return p, Client(first["url"], first["token"])


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    home = tmp_path_factory.mktemp("service")
    p, call = start(home)
    yield call
    p.kill()
    p.wait()


def test_results_have_versions_that_never_change(service):
    ask = lambda **k: service("POST", "/v1/compile", {"file": "bell.sq", "source": PROGRAM, "device": json.loads(LINE.to_json()), **k})
    status, job = ask()
    assert status == 202
    one = service.wait(job["job"])
    assert one["state"] == "done" and one["version"] == 1
    same, other = service.wait(ask()[1]["job"]), service.wait(ask(device=None)[1]["job"])
    assert (same["version"], other["version"]) == (1, 2)
    status, d = service("GET", "/v1/programs/bell.sq/versions/1")
    assert status == 200 and check_document(d) and service.headers["ETag"] == f'"{d["sha256"]}"'
    here = compile_source(PROGRAM, LINE, file="bell.sq")
    assert d["circuit"] == json.loads(json.dumps(here.circuit.to_dict())) and d == compiled_document(here)
    versions = service("GET", "/v1/programs/bell.sq/versions")[1]["versions"]
    assert [v["version"] for v in versions] == [1, 2] and versions[0]["sha256"] == d["sha256"] and {"file": "bell.sq", "version": 2} in service("GET", "/v1/programs")[1]["programs"]
    assert report_document(service("GET", "/v1/programs/bell.sq/versions/1/report")[1]) == d
    assert "OPENQASM 3" in service("GET", "/v1/programs/bell.sq/versions/1/qasm3")[1]["payload"]
    for path in ("bell.sq/versions/3", "other.sq/versions", "bell.sq/versions/x", "bell.sq/versions/1/exe", "..%2Fservice.db/versions/1"):
        assert service("GET", f"/v1/programs/{path}")[0] == 404


def test_bad_input_is_explained_and_harms_nothing(service):
    good = {"file": "x.sq", "source": PROGRAM}
    for body in ({}, [], "text", {**good, "extra": 1}, {**good, "file": "../x"}, {**good, "source": ""}, {**good, "source": 5}, {**good, "seed": -1}, {**good, "seed": True}, {**good, "optimize": "yes"}, {**good, "device": "ring"}):
        status, r = service("POST", "/v1/compile", body)
        assert status == 400 and r["error"]["message"], body
    assert service("POST", "/v1/compile", b"{not json")[0] == 400 and service("POST", "/v1/compile", b'{"a": NaN}')[0] == 400
    assert service("POST", "/v1/compile", good, Content_Type="text/plain")[0] == 415
    assert service("POST", "/v1/compile", {**good, "source": "x" * (1 << 20) + "y"})[0] == 400
    assert service("POST", "/v1/canvas", {"schema": "x"})[0] == 400
    r = service.wait(service("POST", "/v1/compile", {**good, "source": PROGRAM.replace("H(q[0])", "FOO(q[0])", 1)})[1]["job"])
    assert r["state"] == "failed" and r["attempts"] == 1 and "FOO" in r["error"]["message"] and r["error"]["details"]["line"] == 4
    r = service.wait(service("POST", "/v1/compile", {**good, "source": "import os\nos.remove('x')\n"})[1]["job"])
    assert r["state"] == "failed" and r["version"] is None
    r = service.wait(service("POST", "/v1/compile", {**good, "device": {"schema": "sansqrit.device/1", "name": "x"}})[1]["job"])
    assert r["state"] == "failed" and service("GET", "/v1/programs/x.sq/versions")[0] == 404


def test_only_the_owner_of_the_token_gets_in(service):
    for kwargs in ({"token": "x" * 32}, {"Host": "example.org"}, {"Origin": "http://example.org"}, {"Host": "127.0.0.1"}):
        for method, path in (("GET", "/v1/programs"), ("POST", "/v1/compile"), ("DELETE", "/v1/jobs/x")):
            assert service(method, path, {} if method == "POST" else None, **kwargs)[0] in (401, 403)
    assert service("GET", "/", Host="example.org")[0] == 403
    status, page = service("GET", "/", token="none-needed-for-the-page")
    assert status == 200 and "Circuit editor" in page and "script-src 'self'" in service.headers["Content-Security-Policy"] and service.token not in page
    assert [service("GET", p)[0] for p in ("/studio.js", "/studio.html", "/service.db", "/v1", "/v1/jobs/none")] == [200, 404, 404, 404, 404]
    assert service("PUT", "/v1/compile", {})[0] == 404
    c = http.client.HTTPConnection(service.host, timeout=20)
    c.putrequest("POST", "/v1/compile")
    c.putheader("Authorization", f"Bearer {service.token}")
    c.putheader("Content-Length", str(1 << 30))
    c.endheaders()
    assert c.getresponse().status == 413


def slow_program():
    """Seconds of work for the rewriter, well inside every limit on the input."""
    rows = ["    for i in range(400) {"] + [f"        {g}(q[{a}])" for a in range(5) for g in ("H", "T")] + [f"        CNOT(q[{a}], q[{(a + 1) % 5}])" for a in range(5)] + ["    }"]
    return "\n".join(["simulate(5) {", "    q = quantum_register(5)", *rows, "}", ""])


def test_waiting_and_running_jobs_can_be_cancelled(service):
    ask = lambda name, text: service("POST", "/v1/compile", {"file": name, "source": text})[1]["job"]
    running = ask("long.sq", slow_program())
    waiting = ask("next.sq", PROGRAM)
    assert service.wait(running, ("waiting",))["state"] == "running"
    assert service("DELETE", f"/v1/jobs/{waiting}")[1]["state"] == "cancelled"
    start = time.monotonic()
    assert service("DELETE", f"/v1/jobs/{running}")[0] == 202
    r = service.wait(running)
    assert r["state"] == "cancelled" and r["version"] is None and time.monotonic() - start < 15
    assert service("DELETE", f"/v1/jobs/{running}")[0] == 409 and service("DELETE", "/v1/jobs/none")[0] == 404
    assert service("GET", "/v1/programs/long.sq/versions")[0] == 404
    assert service.wait(ask("after.sq", PROGRAM))["state"] == "done"  # the service goes on


def test_keys_make_a_repeated_call_harmless(service):
    body = {"file": "key.sq", "source": PROGRAM}
    a, b = (service("POST", "/v1/compile", body, Idempotency_Key="order 7")[1]["job"] for _ in range(2))
    assert a == b and service("POST", "/v1/compile", {**body, "seed": 5}, Idempotency_Key="order 7")[0] == 400


def test_waiting_jobs_and_results_survive_a_restart(tmp_path):
    p, call = start(tmp_path)
    done = call("POST", "/v1/compile", {"file": "a.sq", "source": PROGRAM})[1]["job"]
    assert call.wait(done)["version"] == 1
    d = call("GET", "/v1/programs/a.sq/versions/1")[1]
    busy = call("POST", "/v1/compile", {"file": "b.sq", "source": PROGRAM})[1]["job"]
    p.kill()
    p.wait()
    p, call = start(tmp_path)
    try:
        assert call("GET", "/v1/programs/a.sq/versions/1")[1] == d and call.wait(busy)["state"] == "done"
        assert call("GET", "/v1/programs/b.sq/versions/1")[0] == 200
    finally:
        p.kill()
        p.wait()


def test_a_damaged_result_is_never_delivered(tmp_path):
    p, call = start(tmp_path)
    try:
        assert call.wait(call("POST", "/v1/compile", {"file": "a.sq", "source": PROGRAM})[1]["job"])["version"] == 1
        changed = 0
        for f in (tmp_path / "artifacts").rglob("*"):
            if f.is_file():
                f.chmod(0o600)
                f.write_bytes(f.read_bytes()[:-5] + b"12345")
                changed += 1
        status, r = call("GET", "/v1/programs/a.sq/versions/1")
        assert changed and status >= 400 and "circuit" not in r
    finally:
        p.kill()
        p.wait()


def _from_python(home, program):
    """Runs in another process, because the service registers its compile function for the whole process."""
    import time
    import urllib.request

    from sansqrit.service_a30 import CompileServer, CompileService
    service = CompileService(home, workers=1)
    job = service.submit({"file": "p.sq", "source": program})
    while service.job(job)["state"] in ("waiting", "running"):
        time.sleep(0.05)
    assert service.job(job)["version"] == 1 and service.versions("p.sq")[0]["version"] == 1
    here = service.document("p.sq", 1)
    service.close()
    with CompileServer(home, token="t" * 32) as server:
        ask = urllib.request.Request(server.url + "/v1/programs/p.sq/versions/1", headers={"Authorization": "Bearer " + "t" * 32})
        import json
        assert json.load(urllib.request.urlopen(ask, timeout=30)) == here
    print("fine")


def test_the_service_from_python(tmp_path):
    text = inspect.getsource(_from_python) + f"\nif __name__ == '__main__':\n    _from_python({str(tmp_path)!r}, {PROGRAM!r})\n"
    r = subprocess.run([sys.executable, "-W", "ignore", "-c", text], env=ENV, capture_output=True, text=True, timeout=120)
    assert r.stdout.strip() == "fine", r.stderr
