"""The IBM Quantum connection against a stand-in for IBM's service on this computer.

The stand-in follows the published REST description: sign-in form, headers, version date, job body, error form. It simulates the
programs it receives. Nothing here talks to IBM, so these tests show that the client keeps to the description, not that IBM accepts it.
"""
import asyncio
import base64
import copy
import http.client
import io
import json
import math
import os
import pickle
import re
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
import pytest

from sansqrit.errors import FeatureNotAvailableError, JobStateError, SecurityError, UnboundParameterError, ValidationError
from sansqrit.ibm_a32 import (IBMAccount, IBMCredentialsError, IBMDevice, IBMLimitError, IBMProgramError, IBMQuantum, IBMQuantumError, IBMQueueTimeout, IBMUnavailableError, check_isa,
                              find_account, parse_results, to_ibm, _shortest)
from sansqrit.quantum import CircuitIR, Parameter
from sansqrit.quantum.circuit_ir import qft_circuit
from sansqrit.quantum.simulator import run_counts

KEY = "not-a-real-key-" + "k" * 29  # test value, valid nowhere
CRN = "crn:v1:bluemix:public:quantum-computing:us-east:a/0123456789abcdef0123456789abcdef:11111111-2222-3333-4444-555555555555::"


def ladder(n):
    """Links of two rows of n/2 qubits."""
    h = n // 2
    return [(k, k + 1) for k in range(h - 1)] + [(k + h, k + h + 1) for k in range(h - 1)] + [(k, k + h) for k in range(0, h, 2)]


def documents(name="test_heron", n=12, pair="cz", bad_qubit=5, bad_link=(8, 9), **extra):
    links = ladder(n)
    both = links if pair == "ecr" else links + [(b, a) for a, b in links]
    configuration = {"backend_name": name, "n_qubits": n, "basis_gates": [pair, "id", "rx", "rz", "rzz", "sx", "x"], "coupling_map": both, "gates": [{"name": pair, "coupling_map": both}], "max_shots": 5000,
                     "supported_instructions": [pair, "id", "rz", "sx", "x", "measure", "reset", "if_else"], **extra}
    properties = {"qubits": [[{"name": "T1", "value": 200.0, "unit": "us"}, {"name": "readout_error", "value": 0.01 + 0.001 * q}] + ([{"name": "operational", "value": 0}] if q == bad_qubit else []) for q in range(n)],
                  "gates": [{"gate": pair, "qubits": list(e), "parameters": [{"name": "gate_error", "value": 1.0 if tuple(sorted(e)) == bad_link else 0.002 + 0.0005 * min(e)}]} for e in both]}
    return configuration, properties


class FakeIBM(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), Handler)
        self.key, self.tokens, self.seen, self.jobs, self.plan, self.form = KEY, [], [], {}, [], "hex"
        self.lifetime, self.waits, self.lock = 3600, 2, threading.Lock()
        self.devices = {c["backend_name"]: (c, p) for c, p in (documents(), documents("test_eagle", pair="ecr"), documents("test_small", n=4, bad_qubit=None, bad_link=None))}
        self.queues = {"test_heron": (7, "online"), "test_eagle": (3, "online"), "test_small": (0, "online"), "test_down": (0, "paused"), "test_simulator": (0, "online")}
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server_address[1]}"

    def options(self, tmp_path):
        return {"sign_in": f"{self.url}/identity/token", "api": f"{self.url}/api/v1", "jobs": tmp_path / "jobs.db", "sleep": lambda s: None}

    def connect(self, tmp_path, key=KEY, instance=CRN, **k):
        return IBMQuantum(key, instance, **{**self.options(tmp_path), **k})


def simulate(text, shots):
    """Counts of a program with physical qubits, as numbers."""
    qubits = sorted({int(q) for q in re.findall(r"\$(\d+)", text)})
    at = {q: k for k, q in enumerate(qubits)}
    bits = int(re.search(r"bit\[(\d+)\] c;", text)[1])
    c = CircuitIR(len(qubits), bits)
    names = {"cz": "CZ", "ecr": "ECR", "rz": "Rz", "sx": "SX", "x": "X", "id": "I", "reset": "reset", "barrier": "barrier"}
    for line in text.splitlines()[3:]:
        m = re.fullmatch(r"if \(c\[(\d+)\] == (\d)\) \{ (.*) \}", line)
        condition, line = ((int(m[1]), int(m[2])), m[3]) if m else (None, line)
        m = re.fullmatch(r"c\[(\d+)\] = measure \$(\d+);", line)
        if m:
            c.measure(at[int(m[2])], int(m[1]))
            continue
        m = re.fullmatch(r"([a-z]+)(?:\((.*)\))? (.*);", line)
        c.append(names[m[1]], [at[int(q[1:])] for q in m[3].split(", ")], [float(m[2])] if m[2] else [], condition=condition)
    return bits, [int(k, 2) for k, v in run_counts(c, shots=shots, seed=11).items() for _ in range(v)]


def wrap(kind, value):
    return {"__type__": kind, "__value__": value}


def ndarray(a):
    f = io.BytesIO()
    np.save(f, a)
    return wrap("ndarray", base64.b64encode(zlib.compress(f.getvalue())).decode())


def answer(form, rows):
    """Results in the three forms that IBM's documents and library contain."""
    if form == "hex":
        return {"results": [{"data": {"c": {"samples": [hex(v) for v in values]}}, "metadata": {}} for _, values in rows], "metadata": {"version": 2}}
    if form == "typed":
        packed = [np.array([list(v.to_bytes((bits + 7) // 8, "big")) for v in values], dtype=np.uint8) for bits, values in rows]
        return wrap("PrimitiveResult", {"metadata": {}, "pub_results": [wrap("SamplerPubResult", {"metadata": {}, "data": wrap("DataBin", {"field_names": ["c"], "field_types": ["BitArray"], "shape": [], "fields": {
            "c": wrap("BitArray", {"num_bits": bits, "array": ndarray(a)})}})}) for (bits, _), a in zip(rows, packed)]})
    out = []
    for bits, values in rows:
        a = np.array([[v >> k & 1 for k in range(bits)] for v in values], dtype=np.uint8)
        out.append({"results": {"c": {"data": base64.b64encode(np.packbits(a, bitorder="little").tobytes()).decode(), "shape": list(a.shape), "dtype": "bool"}}})
    return {"data": out, "metadata": {}}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def send(self, status, body=None, **headers):
        data = b"" if body is None else body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(data)), **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def refuse(self, status, code, message, **headers):
        self.send(status, {"trace": "t", "errors": [{"code": str(code), "message": message, "more_info": "see the documents"}]}, **headers)

    def do_GET(self):
        s, u = self.server, urlsplit(self.path)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        query = {k: v[0] for k, v in parse_qs(u.query).items()}
        with s.lock:
            s.seen.append((self.command, u.path, query, dict(self.headers), body))
            trick = next((t for t in s.plan if t[0] == self.command and re.fullmatch(t[1], u.path)), None)
            if trick:
                s.plan.remove(trick)
        if trick and trick[2] == "drop":
            self.close_connection = True
            return self.connection.close()
        if trick and trick[2] != "accept, then fail":
            return self.send(trick[2], trick[3] if len(trick) > 3 else {"errors": []}, **(trick[4] if len(trick) > 4 else {}))
        if u.path == "/identity/token":
            form = parse_qs(body.decode())
            assert self.headers["Content-Type"] == "application/x-www-form-urlencoded" and form["grant_type"] == ["urn:ibm:params:oauth:grant-type:apikey"]
            if form["apikey"] != [s.key]:
                return self.send(400, {"errorCode": "BXNIM0415E", "errorMessage": f"Provided API key {form['apikey'][0]} could not be found."})
            s.tokens.append(f"token-{len(s.tokens)}")
            return self.send(200, {"access_token": s.tokens[-1], "token_type": "Bearer", "expires_in": s.lifetime})
        if not s.tokens or self.headers.get("Authorization") != f"Bearer {s.tokens[-1]}" or self.headers.get("Service-CRN") != CRN:
            return self.refuse(401, 1200, f"The token {self.headers.get('Authorization')} is not valid")
        if not re.fullmatch(r"20\d\d-\d\d-\d\d", self.headers.get("IBM-API-Version", "")):
            return self.refuse(400, 1000, "version")
        p = u.path.removeprefix("/api/v1/").split("/")
        match (self.command, *p):
            case ("GET", "backends"):
                rows = [{"name": n, "status": {"name": state, "reason": ""}, "is_simulator": n == "test_simulator", "qubits": s.devices[n][0]["n_qubits"] if n in s.devices else 100, "queue_length": q, "processor_type": {"family": "Test"},
                         "wait_time_seconds": {"average": 60 * q, "p50": 50 * q}} for n, (q, state) in s.queues.items()]
                return self.send(200, {"devices": rows})
            case ("GET", "backends", name, "configuration" | "properties" as part) if name in s.devices:
                return self.send(200, s.devices[name][part == "properties"])
            case ("GET", "backends", *_):
                return self.refuse(404, 1216, "Backend not found")
            case ("POST", "jobs"):
                d = json.loads(body)
                assert d["program_id"] == "sampler" and d["params"]["version"] == 2 and set(d) <= {"program_id", "backend", "params", "tags", "cost"} and len(d["tags"]) <= 8
                device, rows = IBMDevice.from_api(*s.devices[d["backend"]]), []
                for text, values, shots in d["params"]["pubs"]:
                    try:
                        check_isa(text, device)
                    except IBMProgramError as exc:
                        return self.refuse(400, 1517, exc.message)
                    rows.append(simulate(text, shots))
                job = f"job{len(s.jobs)}"
                s.jobs[job] = {"id": job, "tags": d["tags"], "asked": 0, "rows": rows, "body": d, "state": {"status": "Queued"}}
                return self.send(502, {"errors": []}) if trick else self.send(200, {"id": job, "backend": d["backend"]})
            case ("GET", "jobs"):
                return self.send(200, {"jobs": [{k: j[k] for k in ("id", "tags")} for j in s.jobs.values() if query.get("tags") in j["tags"]]})
            case ("GET", "jobs", job) if job in s.jobs:
                j = s.jobs[job]
                j["asked"] += 1
                if j["state"]["status"] in {"Queued", "Running"}:
                    j["state"] = {"status": "Queued" if j["asked"] <= s.waits else "Running" if j["asked"] == s.waits + 1 else "Completed"}
                return self.send(200, {"id": job, "status": j["state"]["status"], "state": j["state"]})
            case ("GET", "jobs", job, "metrics") if job in s.jobs:
                return self.send(200, {"usage": {"quantum_seconds": 2, "seconds": 2}, "timestamps": {"created": "2026-12-26T00:00:00Z", "finished": "2026-12-26T00:00:05Z"}})
            case ("GET", "jobs", job, "results") if job in s.jobs:
                j = s.jobs[job]
                return self.send(200, answer(s.form, j["rows"])) if j["state"]["status"] == "Completed" else self.send(204)
            case ("POST", "jobs", job, "cancel") if job in s.jobs:
                if s.jobs[job]["state"]["status"] not in {"Queued", "Running"}:
                    return self.refuse(409, 1300, "The job is in a final state")
                s.jobs[job]["state"] = {"status": "Cancelled"}
                return self.send(204)
        self.refuse(404, 1291, "Not found")

    do_POST = do_DELETE = do_PUT = do_GET


@pytest.fixture
def ibm():
    s = FakeIBM()
    yield s
    s.shutdown()
    s.server_close()


@pytest.fixture(autouse=True)
def no_account(monkeypatch, tmp_path):
    for name in ("IBM_QUANTUM_API_KEY", "IBM_QUANTUM_INSTANCE_CRN"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SANSQRIT_HOME", str(tmp_path / "home"))


def bell():
    return CircuitIR(2, 2).h(0).cx(0, 1).measure([0, 1], [0, 1])


# ------------------------------------------------------------------ compiling
def distribution(c, clbits):
    """Exact distribution over the bits, with branches for measurement in the middle, reset and conditions."""
    from sansqrit.synthesis_a22 import instruction_matrix
    n, branches = c.n_qubits, [(np.eye(1, 1 << c.n_qubits, dtype=complex)[0], 0)]
    for i in c:
        new = []
        for v, b in branches:
            if i.condition and (b >> i.condition[0] & 1) != i.condition[1] or i.name == "barrier":
                new.append((v, b))
            elif i.name in {"measure", "reset"}:
                parts = [(v, b)]
                for k, q in enumerate(i.qubits):
                    split = []
                    for w, a in parts:
                        for r in (0, 1):
                            u = np.where(np.arange(1 << n) >> q & 1 == r, w, 0)
                            if np.vdot(u, u).real > 1e-14:
                                split.append((u[np.arange(1 << n) ^ (1 << q)] if i.name == "reset" and r else u, a if i.name == "reset" else a & ~(1 << i.clbits[k]) | r << i.clbits[k]))
                    parts = split
                new += parts
            else:
                m, q = instruction_matrix(i), i.qubits
                index = sum((np.arange(1 << n) >> x & 1) << k for k, x in enumerate(q))
                base = np.arange(1 << n) & ~sum(1 << x for x in q)
                new.append((sum(m[index, j] * v[base | sum((j >> k & 1) << x for k, x in enumerate(q))] for j in range(1 << len(q))), b))
        branches = new
    p = np.zeros(1 << clbits)
    for v, b in branches:
        p[b] += np.vdot(v, v).real
    return p


def read_back(text):
    """The program as a circuit on the qubits it uses."""
    qubits = sorted({int(q) for q in re.findall(r"\$(\d+)", text)})
    c, names = CircuitIR(len(qubits), int(re.search(r"bit\[(\d+)\] c;", text)[1])), {"cz": "CZ", "ecr": "ECR", "rz": "Rz", "sx": "SX", "x": "X", "reset": "reset", "barrier": "barrier"}
    for line in text.splitlines()[3:]:
        condition = re.match(r"if \(c\[(\d+)\] == (\d)\) \{ (.*) \}", line)
        line = condition[3] if condition else line
        at = [qubits.index(int(q)) for q in re.findall(r"\$(\d+)", line)]
        when = (int(condition[1]), int(condition[2])) if condition else None
        if " = measure " in line:
            c.measure(at[0], int(re.match(r"c\[(\d+)\]", line)[1]))
        else:
            angle = re.search(r"\((.*?)\)", line)
            c.append(names[re.match("[a-z]+", line)[0]], at, [float(angle[1])] if angle else [], condition=when)
    return c


def some_circuit(seed, n):
    rng, c = np.random.default_rng(seed), CircuitIR(n, n)
    for _ in range(6 * n):
        k = rng.integers(8)
        q = [int(x) for x in rng.permutation(n)]
        if k < 3:
            c.append(("Rx", "Ry", "Rz")[k], q[:1], [float(rng.uniform(-7, 7))])
        elif k < 6 and n > 1:
            c.append(("CNOT", "CP", "SWAP")[k - 3], q[:2], [float(rng.uniform(-3, 3))] if k == 4 else [])
        elif k == 6 and n > 2:
            c.ccx(*q[:3])
        else:
            c.h(q[0])
    return c


@pytest.mark.parametrize("pair", ["cz", "ecr"])
def test_programs_fit_the_device_and_give_the_same_results(pair):
    device = IBMDevice.from_api(*documents(pair=pair))
    assert 5 not in device.readout and not any(5 in e or set(e) == {8, 9} for e in device.links) and device.directed == (pair == "ecr")
    for seed, n in enumerate([1, 2, 2, 3, 3, 4, 5]):
        c = some_circuit(seed, n).measure(list(range(n)), list(range(n)))
        r = to_ibm(c, device)
        assert check_isa(r["qasm"], device) > 0 and set(r["gates"]) <= {pair, "rz", "sx", "x", "measure"} and r["gates"]["measure"] == n and 0 < r["estimated_success"] < 1
        assert np.abs(distribution(read_back(r["qasm"]), n) - distribution(c, n)).max() < 1e-9
        assert len(set(r["qubits"])) == len(set(r["final_qubits"])) == n


def test_middle_measurements_resets_and_conditions_survive():
    device = IBMDevice.from_api(*documents())
    c = CircuitIR(3, 4).ry(1.1, 0).cx(0, 1).measure(0, 0).append("Rx", [1], [0.7], condition=(0, 1)).reset(0).h(0).cx(1, 2).measure(0, 3).x(2, condition=(3, 0)).barrier().measure([1, 2], [1, 2])
    r = to_ibm(c, device)
    assert "if (c[0] == 1) {" in r["qasm"] and "reset $" in r["qasm"] and "if (c[3] == 0) { x $" in r["qasm"]
    assert np.abs(distribution(read_back(r["qasm"]), 4) - distribution(c, 4)).max() < 1e-9
    plain = IBMDevice.from_api(*documents(supported_instructions=["cz", "measure"]))
    with pytest.raises(IBMProgramError, match="measured bit"):
        to_ibm(c, plain)


def test_one_qubit_gates_need_at_most_two_pulses():
    rng = np.random.default_rng(3)
    S, X = np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]) / 2, np.array([[0, 1], [1, 0]])
    Z, H = lambda a: np.diag(np.exp([-0.5j * a, 0.5j * a])), np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    cases = [(np.linalg.qr(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))[0], 2) for _ in range(60)] + [(H, 1), (Z(.3) @ H @ Z(2), 1), (X, 1), (X @ Z(.7), 1), (Z(.7), 0), (np.eye(2), 0)]
    for u, pulses in cases:
        row, v = _shortest(u), np.eye(2)
        for name, p in row:
            v = {"SX": S, "X": X}[name] @ v if name != "Rz" else Z(*p) @ v
        assert abs(abs(np.trace(u.conj().T @ v)) - 2) < 1e-9 and sum(n != "Rz" for n, _ in row) <= pulses


def test_the_best_qubits_are_chosen():
    c, p = documents(bad_qubit=None, bad_link=None)
    for row in p["gates"]:
        row["parameters"][0]["value"] = 0.001 if set(row["qubits"]) == {9, 10} else 0.05
    device = IBMDevice.from_api(c, p)
    assert sorted(to_ibm(bell(), device)["qubits"]) == [9, 10] and device.region(2) == [9, 10]
    assert to_ibm(bell(), IBMDevice.from_api(c))["estimated_success"] is None  # nothing is claimed without calibration
    with pytest.raises(IBMProgramError, match="no connected group"):
        IBMDevice.from_api(*documents(n=4, bad_qubit=1, bad_link=(0, 2))).region(3)


def test_what_cannot_run_is_refused_before_it_is_sent():
    device = IBMDevice.from_api(*documents())
    with pytest.raises(IBMProgramError, match="measures nothing"):
        to_ibm(CircuitIR(1).h(0), device)
    with pytest.raises(UnboundParameterError):
        to_ibm(CircuitIR(1, 1).rx(Parameter("a"), 0).measure(0, 0), device)
    with pytest.raises(IBMProgramError, match="13 qubits"):
        to_ibm(CircuitIR(13, 1).h(12).measure(12, 0), device)
    with pytest.raises(IBMProgramError, match="supported are"):
        IBMDevice.from_api({**documents()[0], "basis_gates": ["u3", "swap"]})
    for broken in ({}, {"backend_name": "x"}, {**documents()[0], "n_qubits": "many"}, {**documents()[0], "gates": [{"name": "cz", "coupling_map": [5]}]}):
        with pytest.raises(IBMQuantumError):
            IBMDevice.from_api(broken)
    head = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nbit[2] c;\n'
    assert check_isa(head + "rz(1e-05) $0;\nsx $0;\ncz $0, $1;\nc[1] = measure $0;\n", device) == 4
    for line in ("h $0;", "cz $0, $3;", "sx $5;", "sx $12;", "cz $0, $0;", "cz $0;", "rz $0;", "sx(0.1) $0;", "rz(pi) $0;", "c[2] = measure $0;", "if (c[7] == 1) { x $0; }", "gate a q { }", "sx q[0];", "x $0; h $1;", "ecr $0, $1;"):
        with pytest.raises(IBMProgramError, match="line 4"):
            check_isa(head + line + "\n", device)
    eagle = IBMDevice.from_api(*documents(pair="ecr"))
    assert check_isa(head + "ecr $0, $1;\n", eagle) == 1
    with pytest.raises(IBMProgramError, match="without a link"):
        check_isa(head + "ecr $1, $0;\n", eagle)


# ------------------------------------------------------------------ jobs
def test_a_job_from_start_to_counts(ibm, tmp_path):
    with ibm.connect(tmp_path) as q:
        assert q.least_busy()["name"] == "test_small" and q.least_busy(5)["name"] == "test_eagle"  # paused devices and simulators never win
        with pytest.raises(IBMQuantumError, match="no real device"):
            q.least_busy(50)
        c = CircuitIR(3, 3).h(0).cx(0, 1).x(2).measure([0, 1, 2], [0, 1, 2])
        sent = q.submit(c, shots=400, name="ghz.sq", max_seconds=30)
        assert sent["state"] == "queued" and sent["backend"] == "test_small" and ibm.jobs[sent["job"]]["asked"] == 0  # returned without waiting
        body = ibm.jobs[sent["job"]]["body"]
        assert body["cost"] == 30 and body["params"]["support_qiskit"] is False and body["params"]["pubs"][0][1:] == [None, 400]
        with pytest.raises(JobStateError):
            q.fetch(sent["job"])
        with pytest.raises(JobStateError):
            q.raw_result(sent["job"])
        states = []
        r = q.result(sent["job"], on_state=lambda s: states.append(s["state"]))
        assert states[-1] == "done" and "running" in states and json.loads(json.dumps(r)) == r
        counts = r["programs"][0]["counts"]
        assert set(counts) == {"100", "111"} and sum(counts.values()) == 400 and min(counts.values()) > 120  # qubit 2 is the leftmost bit
        asked = len(ibm.seen)
        assert q.fetch(sent["job"]) == r and q.status(sent["job"])["state"] == "done" and len(ibm.seen) == asked  # kept, not asked for again
    with ibm.connect(tmp_path) as again:
        assert again.jobs()[0]["job"] == sent["job"] and again.fetch(sent["job"]) == r


def test_error_reduction_is_asked_for_only_when_wanted(ibm, tmp_path):
    c = CircuitIR(1, 1).h(0).measure([0], [0])
    with ibm.connect(tmp_path) as q:
        sent = [ibm.jobs[q.submit(c, shots=10, **o)["job"]]["body"]["params"]["options"] for o in ({}, {"suppress": "decoupling"}, {"suppress": ["twirling", "decoupling"]})]
        assert sent == [{}, {"dynamical_decoupling": {"enable": True, "sequence_type": "XY4"}}, {"dynamical_decoupling": {"enable": True, "sequence_type": "XY4"}, "twirling": {"enable_gates": True, "enable_measure": True}}]
        with pytest.raises(ValidationError, match="decoupling and twirling"):
            q.submit(c, suppress=["magic"])
        assert len(ibm.jobs) == 3


def test_a_device_as_target_refuses_before_sending(ibm, tmp_path):
    from sansqrit.devices_a32 import ibm_target, send_to_first
    with ibm.connect(tmp_path) as q:
        targets = [ibm_target(q, "test_small"), ibm_target(q, "test_heron", max_seconds=20)]
        posts = lambda: sum(method == "POST" and "jobs" in path for method, path, *_ in ibm.seen)
        before = posts()
        for bad in (CircuitIR(12, 12).h(0).measure([0], [0]), CircuitIR(2).h(0), CircuitIR(1, 1).append("Rx", [0], [Parameter("a")]).measure([0], [0])):
            with pytest.raises(FeatureNotAvailableError):
                send_to_first(bad, targets, shots=100)
        with pytest.raises(FeatureNotAvailableError, match="6000 shots, the limit is 5000"):
            send_to_first(CircuitIR(1, 1).measure([0], [0]), targets, shots=6000)
        assert posts() == before and not ibm.jobs
        c = CircuitIR(5, 5).h(0).cx(0, 4).measure(range(5), range(5))
        r = send_to_first(c, targets, shots=100)
        assert r["target"] == "test_heron" and list(r["refused"]) == ["test_small"] and posts() == before + 1
        assert sum(q.result(r["answer"]["job"])["programs"][0]["counts"].values()) == 100


@pytest.mark.parametrize("pair", ["cz", "ecr"])
def test_repeated_gates_reach_the_device(pair):
    from sansqrit.suppress_a32 import fold_pairs
    device, c = IBMDevice.from_api(*documents(pair=pair)), CircuitIR(3).h(0).cx(0, 1).cx(1, 2)
    count = lambda times: to_ibm(CircuitIR(3, 3, fold_pairs(c, times).instructions).measure(range(3), range(3)), device)["gates"][pair]
    assert [count(k) for k in (1, 3, 5)] == [2, 6, 10]


def test_corrected_averages_from_one_job(ibm, tmp_path):
    from sansqrit.suppress_a32 import corrected_averages, ibm_runner
    with ibm.connect(tmp_path) as q:
        r = corrected_averages(CircuitIR(2).h(0).cx(0, 1), {"ZZ": {0: "Z", 1: "Z"}, "XX": {0: "X", 1: "X"}}, ibm_runner(q, "test_small", max_shots_total=4000, suppress="twirling"), shots=500)
        assert len(ibm.jobs) == 1 and len(next(iter(ibm.jobs.values()))["body"]["params"]["pubs"]) == 8 and r["shots"]["total"] == 4000
        assert r["averages"]["ZZ"]["raw"] == {"value": 1.0, "error": pytest.approx(1 / 500)} and r["averages"]["XX"]["corrected"]["value"] == pytest.approx(1)


@pytest.mark.parametrize("form", ["hex", "typed", "tensor"])
def test_all_published_result_forms_give_the_same_counts(ibm, tmp_path, form):
    ibm.form = form
    n = 9  # more than one byte
    c = CircuitIR(n, n).x(0).x(8).h(3).measure(list(range(n)), list(range(n)))
    with ibm.connect(tmp_path) as q:
        r = q.result(q.submit([c, bell()], backend="test_heron", shots=300)["job"])
    a, b = (p["counts"] for p in r["programs"])
    assert set(a) == {"100000001", "100001001"} and set(b) == {"00", "11"} and sum(a.values()) == sum(b.values()) == 300


def test_unknown_result_forms_are_refused():
    hexa = lambda *x: {"results": [{"data": {"c": {"samples": list(x)}}}]}
    assert parse_results(hexa("0x3", "0x0", "0x3"), [3]) == [{"shots": 3, "counts": {"000": 1, "011": 2}, "registers": {"c": {"bits": 3, "counts": {"000": 1, "011": 2}}}}]
    two = parse_results({"results": [{"data": {"a": {"samples": ["0x1"], "num_bits": 1}, "b": {"samples": ["0x2"], "num_bits": 2}}}]})[0]
    assert "counts" not in two and two["registers"]["b"]["counts"] == {"10": 1}
    huge = {"results": [{"data": {"c": {"__type__": "BitArray", "__value__": {"num_bits": 9, "array": ndarray(np.zeros((4, 1), np.uint8))}}}}]}
    for bad in (None, [], {}, {"results": 5}, {"results": [{}]}, {"results": [{"data": {}}]}, hexa("7"), hexa(3), hexa("0xf"), hexa("-0x1"), huge, {"results": [{"data": {"c": {"samples": ["0x1"]}, "d": {"samples": []}}}]},
                {"results": [{"data": {"c": {"__type__": "BitArray", "__value__": {"num_bits": 2, "array": wrap("ndarray", "AAAA")}}}}]}):
        with pytest.raises(IBMQuantumError, match="unexpected form"):
            parse_results(bad, [3])
    with pytest.raises(IBMQuantumError):
        parse_results(hexa("0x1"), [1, 1])
    f = io.BytesIO()
    np.save(f, np.array([{"a": 1}], dtype=object), allow_pickle=True)
    evil = wrap("ndarray", base64.b64encode(zlib.compress(f.getvalue())).decode())
    with pytest.raises(IBMQuantumError):  # a pickled object is never loaded
        parse_results({"results": [{"data": {"c": wrap("BitArray", {"num_bits": 1, "array": evil})}}]})


def test_waiting_does_not_block_and_ends_in_time(ibm, tmp_path):
    ibm.waits = 10**9
    now = [0.0]
    with ibm.connect(tmp_path, sleep=lambda s: now.__setitem__(0, now[0] + s), clock=lambda: now[0]) as q:
        job = q.submit(bell())["job"]
        with pytest.raises(IBMQueueTimeout, match="still queued") as e:
            q.result(job, timeout=100)
        assert isinstance(e.value, TimeoutError) and e.value.details["job"] == job and "cancel" in e.value.remediation and now[0] == pytest.approx(100)
        assert ibm.jobs[job]["asked"] < 15  # questions become rarer
    ibm.waits, ibm.jobs[job]["asked"] = 1, 0

    async def both(q):
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                ticks += 1
                await asyncio.sleep(0.02)
        other = asyncio.create_task(tick())
        r = await q.wait(job, timeout=60)
        other.cancel()
        return r, ticks
    with ibm.connect(tmp_path) as q:
        r, ticks = asyncio.run(both(q))
    assert sum(r["programs"][0]["counts"].values()) == 1024 and ticks >= 20


def test_cancel(ibm, tmp_path):
    ibm.waits = 10**9
    with ibm.connect(tmp_path) as q:
        job = q.submit(bell())["job"]
        assert q.cancel(job)["state"] == "cancelled" and q.cancel(job)["state"] == "cancelled"
        with pytest.raises(JobStateError, match="cancelled"):
            q.result(job)
        ibm.waits = 0
        done = q.submit(bell())["job"]
        ibm.jobs[done]["state"] = {"status": "Completed"}
        assert q.cancel(done)["state"] == "done"  # it was faster
        with pytest.raises(ValidationError):
            q.status("job99")


@pytest.mark.parametrize("state, kind, text", [
    ({"status": "Failed", "reason": "Error parsing QASM", "reason_code": 1506}, IBMProgramError, "parsing"),
    ({"status": "Failed", "reason": "not in the target", "reasonCode": 1517, "reason_solution": "transpile"}, IBMProgramError, "target"),
    ({"status": "Cancelled - Ran too long", "reason_code": 1305}, IBMLimitError, "max_seconds"),
    ({"status": "Cancelled", "reason_code": 1305}, IBMLimitError, "max_seconds"),
    ({"status": "Failed"}, IBMQuantumError, "no reason")])
def test_failed_jobs_say_why(ibm, tmp_path, state, kind, text):
    with ibm.connect(tmp_path) as q:
        job = q.submit(bell())["job"]
        ibm.jobs[job]["state"] = state
        s = q.status(job)
        assert s["state"] == "failed" and text in s["error"]["message"]
        with pytest.raises(kind, match=text) as e:
            q.result(job)
        assert type(e.value) is kind and (state.get("reason_solution") is None or e.value.remediation == "transpile")
        other = q.submit(bell())["job"]
        ibm.jobs[other]["state"] = {"status": "Dreaming"}
        with pytest.raises(IBMQuantumError, match="unknown job state"):
            q.status(other)


# ------------------------------------------------------------------ sign-in and faults
def test_tokens_are_reused_and_renewed(ibm, tmp_path):
    now = [0.0]
    with ibm.connect(tmp_path, clock=lambda: now[0]) as q:
        q.backends(), q.backends()
        assert len(ibm.tokens) == 1
        now[0] = 3400  # five minutes before the end a new one is fetched
        q.backends()
        assert len(ibm.tokens) == 2
        ibm.tokens.append("only-this-one-counts")  # IBM withdraws the token: one new sign-in, then the call succeeds
        q.backends()
        assert len(ibm.tokens) == 4
        job = q.submit(bell())["job"]
        assert job in ibm.jobs and len(ibm.tokens) == 4
        threads = [threading.Thread(target=q.backends) for _ in range(8)]
        now[0] = 9999
        [t.start() for t in threads], [t.join() for t in threads]
        assert len(ibm.tokens) == 5
    signs = [s for s in ibm.seen if s[1] == "/identity/token"]
    assert all("Authorization" not in s[3] for s in signs) and all(KEY not in s[1] + str(s[2]) + str(s[3]) for s in ibm.seen) and all(KEY.encode() not in s[4] for s in ibm.seen if s not in signs)


def test_a_wrong_key_is_explained_and_never_repeated(ibm, tmp_path, caplog):
    wrong = "wrong-key-" + "w" * 30
    with ibm.connect(tmp_path, key=wrong) as q:
        with pytest.raises(IBMCredentialsError, match="did not accept") as e:
            q.backends()
        text = "".join(traceback.format_exception(e.value)) + repr(q) + str(e.value.to_dict()) + caplog.text
        assert wrong not in text and "apikeys" in e.value.remediation
        for f in (pickle.dumps, copy.copy, copy.deepcopy):
            with pytest.raises(SecurityError):
                f(q)
    with ibm.connect(tmp_path) as q:
        ibm.plan += [("GET", "/api/v1/backends", 403, {"errors": [{"code": "1201", "message": f"key {KEY} and token-0 may not do this"}]})]
        with pytest.raises(IBMCredentialsError) as e:
            q.backends()
        assert KEY not in e.value.message and "token-0" not in e.value.message and e.value.details["ibm_code"] == "1201"
    assert KEY.encode() not in (tmp_path / "jobs.db").read_bytes()


def test_short_faults_are_passed_over_and_long_ones_reported(ibm, tmp_path):
    path, waits = "/api/v1/backends", []
    with ibm.connect(tmp_path, sleep=waits.append) as q:
        ibm.plan += [("GET", path, 503), ("GET", path, "drop"), ("GET", path, 500)]
        assert len(q.backends()) == 5 and waits == [0.5, 1.0, 2.0]
        ibm.plan += [("GET", path, 503)] * 5
        with pytest.raises(IBMUnavailableError):
            q.backends()
        for status, body, kind in ((429, {"errors": [{"code": 1202, "message": "too many"}]}, IBMLimitError), (404, {"errors": [{"code": 1216, "message": "x"}]}, IBMQuantumError), (400, b"<html>", IBMQuantumError), (200, b"<html>", IBMQuantumError),
                                   (200, {"nothing": 1}, IBMQuantumError), (302, b"", IBMQuantumError)):
            ibm.plan += [("GET", path, status, body, {"Retry_After": "17", "Location": "http://example.org/"})]
            before = len(ibm.seen)
            with pytest.raises(kind) as e:
                q.backends()
            assert type(e.value) is kind and len(ibm.seen) == before + 1 and (status != 429 or e.value.details["retry_after"] == 17)
    ibm.shutdown()
    ibm.server_close()
    with ibm.connect(tmp_path) as q, pytest.raises(IBMUnavailableError, match="could not be reached"):
        q.backends()


def test_a_job_is_neither_sent_twice_nor_lost(ibm, tmp_path):
    posts = lambda: sum(s[:2] == ("POST", "/api/v1/jobs") for s in ibm.seen)
    with ibm.connect(tmp_path) as q:
        ibm.plan += [("POST", "/api/v1/jobs", "accept, then fail")]  # IBM has the job, the answer got lost
        assert q.submit(bell())["job"] == "job0" and posts() == 1 and len(ibm.jobs) == 1
        ibm.plan += [("POST", "/api/v1/jobs", "accept, then fail"), ("GET", "/api/v1/jobs", 404)]
        with pytest.raises(IBMUnavailableError, match="no such job so far"):
            q.submit(bell())
        assert [j["job"] for j in q.jobs()] == ["job1", "job0"]  # found again by its tag
        for status, code, kind in ((400, 1517, IBMProgramError), (409, 1218, IBMLimitError), (400, 1515, IBMProgramError)):
            ibm.plan += [("POST", "/api/v1/jobs", status, {"errors": [{"code": code, "message": "no", "solution": "do this"}]})]
            with pytest.raises(kind) as e:
                q.submit(bell())
            assert e.value.remediation == "do this"
        assert len(q.jobs()) == 2
        for bad in ({"shots": 0}, {"shots": 5001}, {"shots": True}, {"max_seconds": 0}, {"backend": "../x"}, {"name": ""}):
            with pytest.raises(ValidationError):
                q.submit(bell(), **bad)
        with pytest.raises(ValidationError):
            q.submit([])


# ------------------------------------------------------------------ the saved account
def test_the_account_is_kept_replaced_and_deleted(tmp_path, monkeypatch):
    a = IBMAccount(tmp_path / "deep" / "account.json")
    assert a.describe() == {"saved": False} and a.load() is None and a.delete() is False
    with pytest.raises(IBMCredentialsError, match="no IBM Quantum account"):
        find_account(a)
    d = a.save(f"  {KEY}\n", CRN)
    assert d["saved"] and d["ends_in"] == KEY[-4:] and d["region"] == "us-east" and KEY not in json.dumps(d) and IBMAccount(a.path).load() == (KEY, CRN)
    raw = a.path.read_bytes()
    if os.name == "nt":
        assert KEY.encode() not in raw and KEY.encode() not in base64.b64decode(json.loads(raw)["key"]) and "encryption" in d["protection"]
    else:
        assert a.path.stat().st_mode & 0o777 == 0o600 and d["protection"] == "file permissions"
        a.path.chmod(0o644)
        with pytest.raises(SecurityError):
            a.load()
        a.path.chmod(0o600)
    other = KEY[:-1] + "Z"
    a.save(other, CRN.replace("us-east", "eu-de"))
    assert a.load()[0] == other and a.describe()["region"] == "eu-de" and [p.name for p in a.path.parent.iterdir()] == ["account.json"]
    for key, crn in ((KEY, "crn:v1:x"), ("short", CRN), (KEY + "\nX", CRN), (None, CRN), (KEY, CRN.replace("us-east", "evil.example/")), (KEY, CRN.replace("quantum-computing", "kms"))):
        with pytest.raises(IBMCredentialsError) as e:
            a.save(key, crn)
        assert KEY not in str(e.value)
    assert a.load()[0] == other  # a refused value does not touch the saved one
    assert find_account(a)[2] == "saved account"
    monkeypatch.setenv("IBM_QUANTUM_API_KEY", KEY)
    with pytest.raises(IBMCredentialsError, match="both"):
        find_account(a)
    monkeypatch.setenv("IBM_QUANTUM_INSTANCE_CRN", CRN)
    assert find_account(a) == (KEY, CRN, "environment")
    for damage in ("{", "[]", '{"schema": "x"}', a.path.read_text().replace('"key": "', '"key": "AAAA')):
        a.path.write_text(damage)
        if damage.startswith('{"schema": "sansqrit') and os.name != "nt":
            continue
        with pytest.raises(IBMCredentialsError, match="save it again"):
            a.load()
    assert a.delete() and not a.path.exists()


def test_addresses(tmp_path):
    with IBMQuantum(KEY, CRN, jobs=tmp_path / "a.db") as q:
        assert q._api == "https://quantum.cloud.ibm.com/api/v1" and q._sign_in == "https://iam.cloud.ibm.com/identity/token"
    with IBMQuantum(KEY, CRN.replace("us-east", "eu-de"), jobs=tmp_path / "a.db") as q:
        assert q._api == "https://eu-de.quantum.cloud.ibm.com/api/v1"
    for k in ({"api": "http://example.org/api"}, {"sign_in": "ftp://127.0.0.1/"}):
        with pytest.raises(SecurityError):
            IBMQuantum(KEY, CRN, jobs=tmp_path / "a.db", **k)
    with pytest.raises(IBMCredentialsError):
        IBMQuantum(KEY)


# ------------------------------------------------------------------ service, pages and command line
PROGRAM = "simulate(2) {\n    q = quantum_register(2)\n    H(q[0])\n    CNOT(q[0], q[1])\n    measure_all()\n}\n"


class Caller:
    def __init__(self, server):
        self.server = server

    def __call__(self, method, path, body=None, token=None):
        c = http.client.HTTPConnection("127.0.0.1", self.server.server_address[1], timeout=60)
        token = token or (self.server.admin_token if path.startswith("/v1/admin") else self.server.token)
        c.request(method, path, None if body is None else json.dumps(body), {"Authorization": f"Bearer {token}", **({"Content-Type": "application/json"} if body is not None else {})})
        r = c.getresponse()
        text = r.read().decode()
        c.close()
        self.texts = getattr(self, "texts", "") + text
        return r.status, json.loads(text) if r.headers["Content-Type"].startswith("application/json") else text


@pytest.fixture
def service(ibm, tmp_path):
    from sansqrit.ibm_desk_a32 import IBMDesk
    from sansqrit.service_a30 import CompileServer
    desk = IBMDesk(account=IBMAccount(tmp_path / "account.json"), **ibm.options(tmp_path))
    with CompileServer(tmp_path / "service", ibm=desk) as server:
        yield Caller(server)
    from sansqrit.registry import REGISTRY
    for name in ("compiler.compile_program", "devices.emulate"):  # other tests count the registered functions
        REGISTRY._entries.pop(name, None)


def compiled(call, name="bell.sq"):
    from sansqrit.report_a30 import canvas_source
    doc = {"schema": "sansqrit.canvas/1", "qubits": 2, "clbits": 2, "operations": [{"id": "a", "gate": "H", "column": 0, "wires": [0]}, {"id": "b", "gate": "CNOT", "column": 1, "wires": [0, 1]},
                                                                                  {"id": "c", "gate": "measure", "column": 2, "wires": [0], "clbits": [0]}, {"id": "d", "gate": "measure", "column": 2, "wires": [1], "clbits": [1]}]}
    job = call("POST", "/v1/compile", {"file": name, "source": canvas_source(doc)})[1]
    while job["state"] in ("waiting", "running"):
        time.sleep(0.05)
        job = call("GET", f"/v1/jobs/{job['job']}")[1]
    assert job["state"] == "done", job
    return {"file": name, "version": job["version"]}


def test_admin_saves_and_the_editor_runs(service, ibm):
    assert service("GET", "/v1/ibm") == (200, {"ready": False, "message": "no IBM Quantum account is set up"}) and service("GET", "/v1/ibm/backends")[0] == 424
    status, d = service("PUT", "/v1/admin/ibm", {"api_key": KEY, "instance": CRN})
    assert status == 200 and d["account"]["saved"] and d["in_use"] == {"source": "saved account", "instance": CRN, "ends_in": KEY[-4:]}
    assert service("POST", "/v1/admin/ibm/test")[1] == {"region": "us-east", "source": "saved account", "devices": 5, "online": 3}
    assert service("GET", "/v1/ibm")[1] == {"ready": True, "region": "us-east"} and len(service("GET", "/v1/ibm/backends")[1]["backends"]) == 5
    status, job = service("POST", "/v1/ibm/jobs", {**compiled(service), "backend": None, "shots": 200})
    assert status == 202 and job["state"] == "queued" and service("GET", f"/v1/ibm/jobs/{job['job']}/result")[0] == 409
    server_job, asked = ibm.jobs[job["job"]], None
    for _ in range(3):
        service("GET", f"/v1/ibm/jobs/{job['job']}")
    asked = server_job["asked"]
    assert asked <= 3  # the page may ask often, IBM is asked at most every two seconds
    server_job["state"] = {"status": "Completed"}
    status, r = service("GET", f"/v1/ibm/jobs/{job['job']}/result")
    assert status == 200 and set(r["programs"][0]["counts"]) == {"00", "11"} and service("GET", "/v1/ibm/jobs")[1]["jobs"][0]["name"] == "bell.sq"
    ibm.key = other = KEY[:-1] + "Z"
    assert service("PUT", "/v1/admin/ibm", {"api_key": other, "instance": CRN})[1]["in_use"]["ends_in"] == "kkkZ" and service("POST", "/v1/admin/ibm/test")[0] == 200  # the new value is used at once
    assert service("PUT", "/v1/admin/ibm", {"api_key": KEY, "instance": CRN})[0] == 200
    status, r = service("POST", "/v1/admin/ibm/test")
    assert status == 424 and r["error"]["code"] == "SQ-711"
    assert service("DELETE", "/v1/admin/ibm")[1]["account"] == {"saved": False} and service("GET", "/v1/ibm")[1]["ready"] is False
    assert KEY not in service.texts and other not in service.texts and "token-" not in service.texts


def test_the_editor_token_cannot_touch_the_account(service):
    editor, admin = service.server.token, service.server.admin_token
    for method, path, body in (("GET", "/v1/admin/ibm", None), ("PUT", "/v1/admin/ibm", {"api_key": KEY, "instance": CRN}), ("DELETE", "/v1/admin/ibm", None), ("POST", "/v1/admin/ibm/test", None)):
        assert service(method, path, body, token=editor)[0] == 401
    assert service("GET", "/v1/programs", token=admin)[0] == 401
    for body in ({}, {"api_key": KEY}, {"api_key": KEY, "instance": CRN, "x": 1}, {"api_key": KEY, "instance": "x"}, {"api_key": 5, "instance": CRN}):
        status, r = service("PUT", "/v1/admin/ibm", body)
        assert status in (400, 424) and r["error"]["message"]
    service("PUT", "/v1/admin/ibm", {"api_key": KEY, "instance": CRN})
    for body in ({}, {"file": "a.sq"}, {"file": "a.sq", "version": "1"}, {"file": "a.sq", "version": 1, "extra": 1}):
        assert service("POST", "/v1/ibm/jobs", body)[0] == 400
    assert service("POST", "/v1/ibm/jobs", {"file": "none.sq", "version": 1})[0] == 404 and service("GET", "/v1/ibm/none")[0] == 404 and service("GET", "/v1/ibm/jobs/none")[0] == 400
    from sansqrit.service_a30 import CompileServer
    with pytest.raises(ValidationError):
        CompileServer(service.server.service.queue.state.path + ".x", token="a" * 20, admin_token="a" * 20)


def test_an_unread_body_is_not_taken_for_the_next_request(service):
    import socket
    port, token = service.server.server_address[1], service.server.token
    hidden = f"GET /v1/programs HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\n\r\n"
    for path in ("/v1/programs", "/v1/none"):
        with socket.create_connection(("127.0.0.1", port), timeout=20) as s:
            s.sendall(f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer {token}\r\nContent-Length: {len(hidden)}\r\n\r\n{hidden}".encode())
            got = b""
            try:
                while part := s.recv(65536):
                    got += part
            except ConnectionError:  # closing with unread bytes can reset the connection
                pass
        assert got.count(b"HTTP/1.1 ") <= 1


def test_the_pages_are_there_and_load_nothing_from_elsewhere(service):
    web = Path(__file__).resolve().parents[1] / "src/sansqrit/web"
    status, page = service("GET", "/admin", token="none-needed")
    assert status == 200 and 'type="password"' in page and "IBM Quantum account" in page and service.server.admin_token not in page
    script = service("GET", "/admin.js", token="none-needed")[1]
    assert not re.search(r"""(src|action)=["']?https?:""", page) and "http" not in script and "innerHTML" not in page + script and "localStorage" not in script
    assert set(re.findall(r'https://([^/"]+)', page)) == {"cloud.ibm.com", "quantum.cloud.ibm.com"} and page.count("noopener noreferrer") == page.count("https://")
    studio, code = ((web / n).read_text(encoding="utf-8") for n in ("studio.html", "studio.js"))
    for text, html in ((code, studio), (script, page)):
        assert set(re.findall(r'\$\("([A-Za-z_]+)"\)', text)) <= set(re.findall(r'id="([A-Za-z_]+)"', html))


def test_command_line(ibm, tmp_path, monkeypatch, capsys):
    import sansqrit.ibm_desk_a32 as desk
    from sansqrit.cli import main
    real = desk.IBMQuantum
    monkeypatch.setattr(desk, "IBMQuantum", lambda *a, **k: real(*a, **k, **ibm.options(tmp_path)))
    (tmp_path / "key.txt").write_text(KEY + "\n")
    (tmp_path / "bell.qasm").write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\ncreg c[2];\nh q[0];\ncx q[0],q[1];\nmeasure q -> c;\n')

    def run(*args, code=0):
        assert main(["ibm", *args]) == code
        out = capsys.readouterr()
        assert KEY not in out.out + out.err
        return out
    assert "no IBM Quantum account" in run("backends", code=1).err
    d = json.loads(run("save", "--instance", CRN, "--key-file", str(tmp_path / "key.txt")).out)
    assert d["saved"] and d["check"]["online"] == 3
    assert json.loads(run("account").out)["in_use"]["source"] == "saved account" and len(json.loads(run("backends").out)) == 5
    text = run("program", str(tmp_path / "bell.qasm"), "--backend", "test_heron").out
    assert text.startswith("OPENQASM 3.0;") and check_isa(text, IBMDevice.from_api(*documents()))
    job = json.loads(run("submit", str(tmp_path / "bell.qasm"), "--shots", "100").out)["job"]
    out = run("result", job, "--timeout", "600")
    assert sum(json.loads(out.out)["programs"][0]["counts"].values()) == 100 and "queued" in out.err
    assert json.loads(run("status", job).out)["state"] == "done" and json.loads(run("jobs").out)[0]["job"] == job
    ibm.waits = 10**9
    assert json.loads(run("cancel", json.loads(run("submit", str(tmp_path / "bell.qasm")).out)["job"]).out)["state"] == "cancelled"
    assert json.loads(run("forget").out) == {"deleted": True} and "hint" in run("jobs", code=1).err


# ------------------------------------------------------------------ the same devices as Qiskit sees them
def test_qiskit_accepts_the_programs_for_published_devices():
    fake = pytest.importorskip("qiskit_ibm_runtime.fake_provider")
    from qiskit import QuantumCircuit
    base = Path(fake.__file__).parent / "backends"
    for name, cls in (("fez", fake.FakeFez), ("sherbrooke", fake.FakeSherbrooke)):
        device = IBMDevice.from_api(*(json.loads((base / name / f"{part}_{name}.json").read_text()) for part in ("conf", "props")))
        target = cls().target
        for n in (2, 5):
            c = qft_circuit(n)
            c = CircuitIR(n, n, list(c.instructions)).measure(list(range(n)), list(range(n)))
            qc = QuantumCircuit(target.num_qubits, n)
            for line in to_ibm(c, device)["qasm"].splitlines()[3:]:
                at = [int(q) for q in re.findall(r"\$(\d+)", line)]
                if "measure" in line:
                    qc.measure(at[0], int(re.match(r"c\[(\d+)\]", line)[1]))
                else:
                    angle = re.search(r"\((.*?)\)", line)
                    getattr(qc, re.match("[a-z]+", line)[0])(*([float(angle[1])] if angle else []), *at)
            for i in qc.data:
                assert target.instruction_supported(i.operation.name, tuple(qc.find_bit(q).index for q in i.qubits)), i
