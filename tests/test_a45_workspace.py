"""V2-187: tenants see only their own jobs, cancelling stops the process, work survives a restart."""
import json
import threading
import urllib.error
import urllib.request

import pytest

from sansqrit.errors import JobStateError, ResourceLimitExceeded, ValidationError
from sansqrit.workspace_a45 import Workspace, WorkspaceServer, new_token, token_digest
from servers_a45 import until

BELL = {"qubits": 2, "gates": [["H", [0]], ["CNOT", [0, 1]]], "shots": 200, "seed": 5}
LONG = {"qubits": 16, "gates": [["H", [q]] for q in range(16)] + [["Rz", [0], [0.1]], ["H", [0]]] * 2000, "shots": 10}


def two(tmp_path, **options):
    tokens = {"a": new_token(), "b": new_token()}
    return tokens, Workspace(tmp_path, {n: token_digest(t) for n, t in tokens.items()}, **options)


def test_results_and_isolation(tmp_path):
    tokens, w = two(tmp_path)
    with w:
        job = w.submit("a", BELL)
        done = w.wait("a", job)
        assert done["state"] == "done" and sum(done["result"]["counts"].values()) == 200 and set(done["result"]["counts"]) == {"00", "11"}
        other = w.submit("b", BELL)
        assert w.wait("b", other)["result"]["counts"] == done["result"]["counts"]  # same seed
        for call in (lambda: w.job("b", job), lambda: w.cancel("b", job), lambda: w.job("a", "../b/" + other), lambda: w.job("c", job), lambda: w.jobs("c")):
            with pytest.raises(KeyError):
                call()
        assert [j["job"] for j in w.jobs("a")] == [job]
        assert w.tenant_of(tokens["a"]) == "a" and w.tenant_of("guess") is None
        with pytest.raises(JobStateError):
            w.cancel("a", job)
        assert tokens["a"] not in "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())


def test_cancelling_stops_the_process(tmp_path):
    _, w = two(tmp_path, max_running=1, max_waiting=2)
    with w:
        first = w.submit("a", LONG)
        until(lambda: w.process_of(first) or 1 / 0)
        process = w.process_of(first)
        waiting = [w.submit("a", BELL), w.submit("a", BELL)]
        with pytest.raises(ResourceLimitExceeded):
            w.submit("a", BELL)
        assert w.cancel("a", waiting[0])["state"] == "cancelled"
        assert w.cancel("a", first)["state"] == "cancelled" and not process.is_alive()
        assert w.wait("a", waiting[1])["state"] == "done" and w.job("a", first)["state"] == "cancelled"


def test_time_limit_and_restart(tmp_path):
    tokens, w = two(tmp_path, seconds=0.3)
    with w:
        slow = w.submit("a", LONG)
        assert w.wait("a", slow)["error"] == "the job took too long"
    tokens, w = two(tmp_path, max_running=1)
    interrupted = w.submit("b", BELL)
    w.close()
    _, again = two(tmp_path)
    with again:
        assert again.wait("b", interrupted)["state"] == "done"


@pytest.mark.parametrize("bad", [None, {}, {"qubits": 2}, {"qubits": 25, "gates": []}, {"qubits": 2, "gates": [["H", [2]]]},
                                 {"qubits": 2, "gates": [["NOPE", [0]]]}, {"qubits": 2, "gates": [["CNOT", [0, 0]]]},
                                 {"qubits": 2, "gates": [["Rz", [0], ["x"]]]}, {"qubits": 2, "gates": [], "shots": 0},
                                 {"qubits": 2, "gates": [], "program": "import os"}])
def test_bad_requests_are_refused_before_anything_runs(tmp_path, bad):
    _, w = two(tmp_path)
    with w:
        with pytest.raises((ValidationError, ValueError, Exception)) as refused:
            w.submit("a", bad)
        assert not isinstance(refused.value, (AssertionError, KeyError, TypeError)) and w.jobs("a") == []


def test_over_http(tmp_path):
    tokens, w = two(tmp_path)
    with w, WorkspaceServer(w) as httpd:
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{httpd.server_address[1]}/v1/jobs"

        def call(method, url, token, body=None):
            request = urllib.request.Request(url, data=None if body is None else json.dumps(body).encode(), method=method,
                                             headers={"Authorization": f"Bearer {token}"})
            try:
                with urllib.request.urlopen(request, timeout=30) as r:
                    return r.status, json.loads(r.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())

        status, made = call("POST", base, tokens["a"], BELL)
        assert status == 202
        w.wait("a", made["job"])
        assert call("GET", f"{base}/{made['job']}", tokens["a"])[1]["state"] == "done"
        assert call("GET", f"{base}/{made['job']}", tokens["b"])[0] == 404
        assert call("DELETE", f"{base}/{made['job']}", tokens["b"])[0] == 404
        assert call("GET", base, "wrong")[0] == 401 and call("GET", base, tokens["b"])[1] == {"jobs": []}
        assert call("POST", base, tokens["a"], {"qubits": 99, "gates": []})[0] == 400
        assert call("DELETE", f"{base}/{made['job']}", tokens["a"])[0] == 409
        httpd.shutdown()
    with pytest.raises(ValidationError):
        WorkspaceServer(w, host="0.0.0.0")
